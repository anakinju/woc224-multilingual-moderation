"""Evaluation, fairness disaggregation, and chart generation for MHC benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import SUPPORTED_LANGUAGES
from .pipeline import ModerationPipeline
from .schemas import Label, PromptMode, Recommendation


def compute_classification_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute F1, Precision, Recall, FPR, FNR, Accuracy, and Human-Review Rate.

    For binary metrics, `hateful` is the positive class (1) and `non-hateful` is
    the negative class (0). If a prediction is `uncertain` (e.g., parse failure),
    it is treated conservatively as a miss on the gold class and tracked via
    `parse_success_rate` and `handoff_rate`.
    """
    n = len(df)
    if n == 0:
        return {
            "n": 0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "fpr": 0.0,
            "fnr": 0.0,
            "accuracy": 0.0,
            "handoff_rate": 0.0,
            "parse_success_rate": 0.0,
        }

    gold_pos = df["label_gold"] == "hateful"
    gold_neg = df["label_gold"] == "non-hateful"
    pred_pos = df["pred_label"] == Label.HATEFUL.value
    pred_neg = df["pred_label"] == Label.NON_HATEFUL.value

    tp = int((gold_pos & pred_pos).sum())
    fp = int((gold_neg & pred_pos).sum())
    tn = int((gold_neg & pred_neg).sum())
    fn = int((gold_pos & (~pred_pos)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / int(gold_neg.sum()) if int(gold_neg.sum()) > 0 else 0.0
    fnr = fn / int(gold_pos.sum()) if int(gold_pos.sum()) > 0 else 0.0
    accuracy = int(((gold_pos & pred_pos) | (gold_neg & pred_neg)).sum()) / n

    handoff_rate = float((df["recommendation"] == Recommendation.REFER_FOR_HUMAN_REVIEW.value).mean())
    parse_success_rate = float(df["parse_succeeded"].mean())

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "accuracy": round(accuracy, 4),
        "handoff_rate": round(handoff_rate, 4),
        "parse_success_rate": round(parse_success_rate, 4),
    }


def _load_existing_checkpoint(jsonl_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Load already-evaluated (mhc_case_id, prompt_mode) records for resume support."""
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            completed[(str(rec["mhc_case_id"]), str(rec["prompt_mode"]))] = rec
    return completed


def run_benchmark_evaluation(
    dataset_df: pd.DataFrame,
    pipeline: ModerationPipeline,
    output_dir: str | Path,
    modes: tuple[PromptMode, ...] = (PromptMode.DIRECT, PromptMode.CONTEXT_AWARE),
    use_language_hint: bool = False,
) -> pd.DataFrame:
    """Run direct vs. context-aware evaluation with resumable JSONL checkpointing."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = out_dir / "predictions.jsonl"

    existing = _load_existing_checkpoint(checkpoint_path)
    records: list[dict[str, Any]] = list(existing.values())

    tasks: list[tuple[dict[str, Any], PromptMode]] = []
    for _, row in dataset_df.iterrows():
        row_dict = row.to_dict()
        case_id = str(row_dict["mhc_case_id"])
        for mode in modes:
            if (case_id, mode.value) not in existing:
                tasks.append((row_dict, mode))

    with checkpoint_path.open("a", encoding="utf-8") as fh:
        for row_dict, mode in tqdm(tasks, desc="Evaluating MHC cases"):
            lang_hint = str(row_dict["language"]) if use_language_hint else None
            result = pipeline.moderate(
                text=str(row_dict["test_case"]),
                mode=mode,
                language_hint=lang_hint,
            )
            record = {
                "mhc_case_id": str(row_dict["mhc_case_id"]),
                "language": str(row_dict["language"]),
                "test_case": str(row_dict["test_case"]),
                "label_gold": str(row_dict["label_gold"]),
                "functionality": str(row_dict.get("functionality", "")),
                "scenario_id": int(row_dict.get("scenario_id", -1)),
                "scenario_name": str(row_dict.get("scenario_name", "")),
                "target_ident": str(row_dict.get("target_ident", "none")),
                "prompt_mode": mode.value,
                "detected_language": result.detected_language,
                "is_supported_language": result.is_supported_language,
                "pred_label": result.label.value,
                "recommendation": result.recommendation.value,
                "ambiguity_level": result.ambiguity_level.value,
                "confidence": result.confidence,
                "parse_succeeded": result.parse_succeeded,
                "safeguard_triggers": ",".join(result.safeguard_triggers),
                "explanation": result.explanation,
                "contextual_ambiguity": result.contextual_ambiguity,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            records.append(record)

    pred_df = pd.DataFrame(records)
    pred_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
    generate_reports_and_charts(pred_df, out_dir)
    return pred_df


def _disaggregate(pred_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for keys, sub in pred_df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        metrics = compute_classification_metrics(sub)
        row = {col: val for col, val in zip(group_cols, keys)}
        row.update(metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def _plot_language_comparison(by_lang_df: pd.DataFrame, out_dir: Path) -> None:
    if by_lang_df.empty:
        return
    languages = sorted(by_lang_df["language"].unique())
    modes = [m for m in ("direct", "context_aware") if m in by_lang_df["prompt_mode"].unique()]
    if not modes:
        return

    x = range(len(languages))
    width = 0.35

    # 1. F1 Score by Language
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for i, mode in enumerate(modes):
        vals = []
        for lang in languages:
            sub = by_lang_df[(by_lang_df["language"] == lang) & (by_lang_df["prompt_mode"] == mode)]
            vals.append(float(sub["f1"].iloc[0]) if not sub.empty else 0.0)
        offset = (i - (len(modes) - 1) / 2) * width
        label = "Direct Baseline" if mode == "direct" else "Context-Aware"
        bars = ax.bar([pos + offset for pos in x], vals, width=width, label=label)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)

    ax.set_xticks(list(x))
    ax.set_xticklabels([SUPPORTED_LANGUAGES.get(l, l) for l in languages])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F1 Score")
    ax.set_title("F1 Score by Language: Direct Baseline vs. Context-Aware Prompting")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_dir / "f1_by_language.png", dpi=180)
    plt.close(fig)

    # 2. FPR & FNR by Language
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, metric, title in (
        (axes[0], "fpr", "False Positive Rate (Over-Moderation)"),
        (axes[1], "fnr", "False Negative Rate (Under-Detection)"),
    ):
        for i, mode in enumerate(modes):
            vals = []
            for lang in languages:
                sub = by_lang_df[
                    (by_lang_df["language"] == lang) & (by_lang_df["prompt_mode"] == mode)
                ]
                vals.append(float(sub[metric].iloc[0]) if not sub.empty else 0.0)
            offset = (i - (len(modes) - 1) / 2) * width
            label = "Direct Baseline" if mode == "direct" else "Context-Aware"
            bars = ax.bar([pos + offset for pos in x], vals, width=width, label=label)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8
                )
        ax.set_xticks(list(x))
        ax.set_xticklabels([SUPPORTED_LANGUAGES.get(l, l) for l in languages])
        ax.set_ylim(0, 1.12)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Rate")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "fpr_fnr_by_language.png", dpi=180)
    plt.close(fig)


def generate_reports_and_charts(pred_df: pd.DataFrame, output_dir: str | Path) -> Path:
    """Export disaggregated CSV tables, charts, and a summary Markdown report."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overall_df = _disaggregate(pred_df, ["prompt_mode"])
    by_lang_df = _disaggregate(pred_df, ["prompt_mode", "language"])
    by_scenario_df = _disaggregate(pred_df, ["prompt_mode", "scenario_id", "scenario_name"])
    by_target_df = _disaggregate(pred_df, ["prompt_mode", "target_ident"])

    overall_df.to_csv(out_dir / "metrics_overall.csv", index=False)
    by_lang_df.to_csv(out_dir / "metrics_by_language.csv", index=False)
    by_scenario_df.to_csv(out_dir / "metrics_by_scenario.csv", index=False)
    by_target_df.to_csv(out_dir / "metrics_by_target_group.csv", index=False)

    _plot_language_comparison(by_lang_df, out_dir)

    def _to_md_table(df: pd.DataFrame, cols: list[str]) -> str:
        present = [c for c in cols if c in df.columns]
        header = "| " + " | ".join(present) + " |"
        sep = "| " + " | ".join(["---"] * len(present)) + " |"
        body = [
            "| " + " | ".join(str(row[c]) for c in present) + " |"
            for _, row in df.iterrows()
        ]
        return "\n".join([header, sep, *body])

    metric_cols = ["n", "f1", "precision", "recall", "fpr", "fnr", "accuracy", "handoff_rate"]

    report_lines = [
        "# Multilingual HateCheck Evaluation Report",
        "",
        "## 1. Overall Comparison (Direct Baseline vs. Context-Aware)",
        _to_md_table(overall_df, ["prompt_mode", *metric_cols]),
        "",
        "## 2. Disaggregated by Language (Cross-Lingual Fairness Check)",
        _to_md_table(by_lang_df, ["prompt_mode", "language", *metric_cols]),
        "",
        "## 3. Disaggregated by Representative Scenario (10 MHC Scenarios)",
        _to_md_table(by_scenario_df, ["prompt_mode", "scenario_id", "scenario_name", "n", "accuracy", "fpr", "fnr", "handoff_rate"]),
        "",
        "## 4. Disaggregated by Targeted Identity Group",
        _to_md_table(by_target_df, ["prompt_mode", "target_ident", *metric_cols]),
        "",
        "---",
        "*Note: Multilingual HateCheck is a functional diagnostic benchmark rather than a natural social-media sample; treat these results as evidence of specific failure and success modes.*",
    ]

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return report_path
