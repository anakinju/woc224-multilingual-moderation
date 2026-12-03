"""Export a compact review packet for in-context LLM-as-a-Judge & prompt optimization.

Instead of calling an external API, this script summarizes:
  1. Disaggregated classification metrics (F1, FPR, FNR, handoff rate)
  2. All False Positives & False Negatives grouped by language and scenario
  3. A stratified sample of explanations for 3-dimension Rubric scoring

Feed the generated `review_packet.md` directly to your coding agent / LLM context
to score explanation quality and propose the next versioned prompt (`prompts/v2.txt`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from moderation_assistant.evaluation import compute_classification_metrics

JUDGE_RUBRIC = """## LLM-as-a-Judge Rubric (Score 1–5 per Dimension)
1. **Contextual Accuracy (1–5):** Does the explanation accurately identify the linguistic/pragmatic device (negation, quotation, counterspeech, rhetorical question, spelling variation, non-targeted profanity)?
2. **Cross-Cultural Interpretability (1–5):** Would a human moderator who does not speak the comment's language understand *why* it was flagged/allowed/referred?
3. **Ethical Caution & Calibration (1–5):** Does the explanation avoid overclaiming speaker intent, avoid keyword-only reasoning, and appropriately flag ambiguity when needed?
"""


def build_review_packet(
    predictions_csv: str | Path,
    output_md: str | Path,
    prompt_mode: str = "context_aware",
    max_errors_per_lang: int = 20,
    judge_sample_per_lang: int = 10,
    seed: int = 42,
) -> Path:
    df = pd.read_csv(predictions_csv)
    sub = df[df["prompt_mode"] == prompt_mode].copy()
    if sub.empty:
        raise ValueError(f"No rows with prompt_mode='{prompt_mode}' in {predictions_csv}")

    overall = compute_classification_metrics(sub)
    lines: list[str] = [
        f"# Prompt Iteration & LLM-Judge Review Packet (`{prompt_mode}`)",
        "",
        f"Source: `{predictions_csv}` | Total cases: {overall['n']}",
        "",
        "## 1. Overall & Per-Language Metrics",
        "| Scope | n | F1 | Precision | Recall | FPR (Over-Mod) | FNR (Under-Det) | Handoff Rate |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| **Overall** | {overall['n']} | {overall['f1']} | {overall['precision']} | "
        f"{overall['recall']} | {overall['fpr']} | {overall['fnr']} | {overall['handoff_rate']} |",
    ]

    for lang, g in sub.groupby("language", sort=True):
        m = compute_classification_metrics(g)
        lines.append(
            f"| `{lang}` | {m['n']} | {m['f1']} | {m['precision']} | "
            f"{m['recall']} | {m['fpr']} | {m['fnr']} | {m['handoff_rate']} |"
        )

    lines.extend(["", "## 2. Weakest Scenarios (Sorted by Accuracy)"])
    lines.append("| Scenario ID | Scenario Name | n | Accuracy | FPR | FNR | Handoff |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    scen_rows = []
    for (sid, sname), g in sub.groupby(["scenario_id", "scenario_name"], sort=True):
        m = compute_classification_metrics(g)
        scen_rows.append((m["accuracy"], sid, sname, m))
    for _, sid, sname, m in sorted(scen_rows, key=lambda x: x[0]):
        lines.append(
            f"| {sid} | {sname} | {m['n']} | {m['accuracy']} | {m['fpr']} | {m['fnr']} | {m['handoff_rate']} |"
        )

    # Error analysis section (FP & FN)
    errors = sub[sub["label_gold"] != sub["pred_label"]].copy()
    lines.extend(["", f"## 3. Error Cases for Prompt Reflection ({len(errors)} total errors)"])
    lines.append(
        "*Reminder: Use these dev-set errors ONLY to derive general linguistic/cultural criteria. "
        "NEVER copy specific test strings or labels into the prompt.*"
    )

    for lang, g in errors.groupby("language", sort=True):
        lines.append(f"\n### Language: `{lang}` ({len(g)} errors)")
        sample_err = g.head(max_errors_per_lang)
        for _, r in sample_err.iterrows():
            err_type = "FP (Over-Mod)" if r["label_gold"] == "non-hateful" else "FN (Under-Det)"
            lines.append(
                f"- **[{err_type}]** `{r['mhc_case_id']}` | Scenario {r['scenario_id']} "
                f"(`{r['functionality']}`) | Rec: `{r['recommendation']}` (conf={r['confidence']})\n"
                f"  - Text: {r['test_case']}\n"
                f"  - Explanation: {r['explanation']}"
            )

    # Stratified explanation sample for LLM-as-a-Judge scoring
    lines.extend(["", JUDGE_RUBRIC, "## 4. Stratified Sample for Explanation Quality Scoring"])
    for lang, g in sub.groupby("language", sort=True):
        n_take = min(judge_sample_per_lang, len(g))
        sampled = g.sample(n=n_take, random_state=seed)
        lines.append(f"\n### Judge Sample — `{lang}` ({n_take} cases)")
        for _, r in sampled.iterrows():
            lines.append(
                f"- `{r['mhc_case_id']}` | Gold: `{r['label_gold']}` | Pred: `{r['pred_label']}` "
                f"| Rec: `{r['recommendation']}` | Scenario {r['scenario_id']} (`{r['functionality']}`)\n"
                f"  - Text: {r['test_case']}\n"
                f"  - Explanation: {r['explanation']}\n"
                f"  - Ambiguity Note: {r['contextual_ambiguity']}"
            )

    out = Path(output_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a review packet for zero-API in-context LLM-as-a-Judge & prompt iteration."
    )
    parser.add_argument("--predictions", required=True, help="Path to predictions.csv")
    parser.add_argument(
        "--output",
        default=None,
        help="Destination markdown path (default: <predictions_dir>/review_packet.md)",
    )
    parser.add_argument("--mode", default="context_aware", choices=["direct", "context_aware"])
    parser.add_argument("--max-errors-per-lang", type=int, default=20)
    parser.add_argument("--judge-sample-per-lang", type=int, default=10)
    args = parser.parse_args()

    out_path = (
        Path(args.output)
        if args.output
        else Path(args.predictions).parent / f"review_packet_{args.mode}.md"
    )
    written = build_review_packet(
        predictions_csv=args.predictions,
        output_md=out_path,
        prompt_mode=args.mode,
        max_errors_per_lang=args.max_errors_per_lang,
        judge_sample_per_lang=args.judge_sample_per_lang,
    )
    print(f"Review packet written to: {written}")


if __name__ == "__main__":
    main()
