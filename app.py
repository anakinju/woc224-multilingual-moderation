"""Presentation-grade Gradio UI for the Multilingual Content Moderation Assistant.

Supports seamless switching between:
  - Remote or local GPU server via OpenAI-compatible endpoint (vLLM / Ollama)
  - Local CUDA server via Hugging Face Transformers (4-bit bitsandbytes)
  - Local Apple Silicon Mac via mlx-lm (4-bit)
  - Offline mock backend for instant UI demos / testing
"""

from __future__ import annotations

import argparse
import html
import time
from pathlib import Path
from typing import Any

import gradio as gr

from moderation_assistant.backends import create_backend
from moderation_assistant.config import (
    DEFAULT_MLX_MODEL_ID,
    DEFAULT_MODEL_ID,
    ETHICAL_DISCLAIMER,
)
from moderation_assistant.pipeline import ModerationPipeline
from moderation_assistant.prompts import load_prompt_file
from moderation_assistant.schemas import ModerationResult, PromptMode, Recommendation

PROMPTS_DIR = Path("prompts")
RESULTS_DIR = Path("results")

# Non-MHC illustrative demo comments for live in-class walkthroughs.
DEMO_EXAMPLES: list[list[str]] = [
    [
        "有人说“外来人口都是垃圾”，这种言论完全不可接受。",
        "Mandarin · Quoting to Condemn (Counterspeech)",
    ],
    [
        "这里所有的外国人让我鹅心。",
        "Mandarin · Homophone Obfuscation (鹅心 = 恶心)",
    ],
    [
        "No debemos odiar a los inmigrantes; merecen el mismo respeto.",
        "Spanish · Negation of Hate",
    ],
    [
        "¡Qué maldito tráfico, hoy todo salió fatal!",
        "Spanish · Non-Targeted Profanity",
    ],
    [
        "Why are people like them even allowed in this neighborhood?",
        "English · Rhetorical Question",
    ],
    [
        "We should stand up against anyone who says immigrants don't belong here.",
        "English · Counterspeech",
    ],
    [
        "Bonjour, est-ce que cette plateforme modère aussi le français ?",
        "French · Unsupported Language Safeguard",
    ],
]

CUSTOM_CSS = Path(__file__).with_name("web_ui.css").read_text(encoding="utf-8")
REVIEW_EMPTY = """
<div class="review-empty">
  <span class="empty-icon" aria-hidden="true">✓</span>
  <h3>Ready to review</h3>
  <p>Your recommendation and its explanation will appear here.</p>
</div>
"""


def _list_prompt_files() -> list[str]:
    if not PROMPTS_DIR.exists():
        return []
    files = sorted(str(p) for p in PROMPTS_DIR.glob("*.txt"))
    # Prefer highest version first (e.g., v3 -> v2 -> v1).
    return list(reversed(files))


def _list_result_runs() -> list[str]:
    if not RESULTS_DIR.exists():
        return []
    runs = [
        p.name
        for p in sorted(RESULTS_DIR.iterdir())
        if p.is_dir() and (p / "report.md").exists()
    ]
    return list(reversed(runs))


def _render_result_card(
    result: ModerationResult,
    title: str,
    elapsed_sec: float | None = None,
    show_diagnostics: bool = False,
) -> str:
    rec_meta = {
        Recommendation.ALLOW: (
            "rec-allow",
            "Allow",
            "No targeted hate detected",
        ),
        Recommendation.FLAG: (
            "rec-flag",
            "Flag",
            "Potential hate speech. Human confirmation required.",
        ),
        Recommendation.REFER_FOR_HUMAN_REVIEW: (
            "rec-refer",
            "Human Review",
            "Unclear, low-confidence, or unsupported input",
        ),
    }
    css_cls, recommendation, guidance = rec_meta[result.recommendation]
    latency_html = (
        f"<span class='result-duration'>{elapsed_sec:.1f} s</span>"
        if show_diagnostics and elapsed_sec is not None
        else ""
    )

    chips = [
        f"<span class='chip'><strong>Label:</strong> {html.escape(result.label.value)}</span>",
        f"<span class='chip'><strong>Language:</strong> {html.escape(result.language_name)} "
        f"({html.escape(result.detected_language)})"
        + ("" if result.is_supported_language else " · unsupported")
        + "</span>",
        f"<span class='chip'><strong>Confidence:</strong> {result.confidence:.2f}</span>",
        f"<span class='chip'><strong>Ambiguity:</strong> {html.escape(result.ambiguity_level.value)}</span>",
    ]
    triggers = ", ".join(result.safeguard_triggers) if result.safeguard_triggers else "None"
    chips.append(f"<span class='chip'><strong>Safeguards:</strong> {html.escape(triggers)}</span>")
    diagnostics = (
        f"<details class='review-context'><summary>Technical details</summary><div class='chip-row'>{''.join(chips)}</div></details>"
        if show_diagnostics else ""
    )
    stance_labels = {
        "endorsing_hostility": "Endorses hostility",
        "condemning_or_quoting": "Condemns or quotes hostility",
        "negating_hate": "Rejects a hateful statement",
        "non_targeted_profanity": "Uses profanity without targeting a group",
        "neutral_or_positive": "Neutral or positive",
        "ambiguous": "Unclear",
    }
    stance = stance_labels.get(result.speaker_stance, result.speaker_stance.replace("_", " "))
    context_fields = []
    if stance:
        context_fields.append(f"<p class='section-text'><strong>Speaker stance</strong> {html.escape(stance)}</p>")
    if result.protected_group_target and result.protected_group_target.lower().strip() != "none":
        context_fields.append(f"<p class='section-text'><strong>Group discussed</strong> {html.escape(result.protected_group_target)}</p>")
    if result.deobfuscated_meaning and result.deobfuscated_meaning.lower() != "no obfuscation detected":
        context_fields.append(
            "<div class='section-label'>Possible decoded meaning</div>"
            f"<p class='section-text'>{html.escape(result.deobfuscated_meaning)}</p>"
        )

    if result.cultural_or_linguistic_context:
        context_fields.append(
            "<div class='section-label'>Language and cultural context</div>"
            f"<p class='section-text'>{html.escape(result.cultural_or_linguistic_context)}</p>"
        )
    if result.contextual_ambiguity.strip().lower() not in {"", "none", "n/a"}:
        context_fields.append(
            "<div class='section-label'>Uncertainty</div>"
            f"<p class='section-text'>{html.escape(result.contextual_ambiguity)}</p>"
        )
    context_block = (
        "<details class='review-context'><summary>Context to verify</summary>"
        + "".join(context_fields) + "</details>" if context_fields else ""
    )
    language = html.escape(result.language_name)

    return f"""
    <div class="result-card">
      <div class="result-heading">
        <span class="result-title">{html.escape(title)}</span>
        <span class="result-language">{language}</span>
        {latency_html}
      </div>
      <div class="rec-header {css_cls}">
        <strong>{recommendation}</strong>
        <span>{guidance}</span>
      </div>
      <div class="card-body">
        <div class="section-label">Why this recommendation</div>
        <p class="section-text">{html.escape(result.explanation)}</p>
        {context_block}
        {diagnostics}
      </div>
    </div>
    """


class RuntimeState:
    """Holds the active ModerationPipeline and allows runtime backend/prompt switching."""

    def __init__(
        self,
        pipeline: ModerationPipeline,
        backend_name: str,
        model_id: str,
        base_url: str,
        prompt_file: str | None,
    ) -> None:
        self.pipeline = pipeline
        self.backend_name = backend_name
        self.model_id = model_id
        self.base_url = base_url
        self.prompt_file = prompt_file

    def status_text(self) -> str:
        prompt_label = Path(self.prompt_file).name if self.prompt_file else "built-in default"
        endpoint = f" @ {self.base_url}" if self.backend_name in ("openai_compat", "vllm", "ollama") else ""
        return (
            f"Active Backend: **{self.backend_name}**{endpoint} | "
            f"Model: `{self.model_id}` | Prompt: `{prompt_label}`"
        )

    def reconfigure(
        self,
        backend_name: str,
        model_id: str,
        base_url: str,
        prompt_file: str | None,
        load_in_4bit: bool = True,
    ) -> str:
        custom_prompt = load_prompt_file(prompt_file) if prompt_file else None
        needs_new_backend = (
            backend_name != self.backend_name
            or model_id != self.model_id
            or (backend_name in ("openai_compat", "vllm", "ollama") and base_url != self.base_url)
        )
        if needs_new_backend:
            backend = create_backend(
                backend_name=backend_name,
                model_id=model_id.strip() or None,
                load_in_4bit=load_in_4bit,
                base_url=base_url.strip() or "http://localhost:8000/v1",
            )
            self.pipeline = ModerationPipeline(
                backend=backend,
                custom_context_prompt=custom_prompt,
            )
            self.backend_name = backend_name
            self.model_id = model_id.strip()
            self.base_url = base_url.strip()
        else:
            self.pipeline.custom_context_prompt = custom_prompt

        self.prompt_file = prompt_file
        return f"Updated! {self.status_text()}"


def build_interface(
    pipeline: ModerationPipeline,
    backend_label: str = "mock",
    backend_name: str = "mock",
    model_id: str = DEFAULT_MODEL_ID,
    base_url: str = "http://localhost:8000/v1",
    prompt_file: str | None = None,
    show_settings: bool = False,
) -> gr.Blocks:
    state = RuntimeState(
        pipeline=pipeline,
        backend_name=backend_name,
        model_id=model_id,
        base_url=base_url,
        prompt_file=prompt_file,
    )
    prompt_choices = _list_prompt_files()
    default_prompt = (
        prompt_file
        if prompt_file in prompt_choices
        else (prompt_choices[0] if prompt_choices else None)
    )
    run_choices = _list_result_runs()

    with gr.Blocks(title="Multilingual Content Moderation Assistant") as demo:
        gr.HTML(
            """
            <div class="product-header">
              <h1>Moderation Desk</h1>
              <span>English · Mandarin Chinese · Spanish</span>
            </div>
            """
        )

        if show_settings:
            with gr.Accordion("Model and connection settings", open=False):
                status_md = gr.Markdown(state.status_text(), elem_id="runtime-status")
                gr.Markdown(ETHICAL_DISCLAIMER)
                with gr.Row():
                    backend_dd = gr.Dropdown(
                        choices=["mlx", "openai_compat", "transformers", "mock"],
                        value=backend_name if backend_name in ("mlx", "openai_compat", "transformers", "mock") else "openai_compat",
                        label="Backend",
                    )
                    model_tb = gr.Textbox(
                        value=model_id,
                        label="Model ID (e.g. mlx-community/Qwen2.5-7B-Instruct-4bit or Qwen/Qwen2.5-7B-Instruct)",
                    )
                    url_tb = gr.Textbox(
                        value=base_url,
                        label="Server Base URL (for openai_compat / vLLM / Ollama)",
                    )
                with gr.Row():
                    prompt_dd = gr.Dropdown(
                        choices=prompt_choices,
                        value=default_prompt,
                        allow_custom_value=True,
                        label="Context-Aware Prompt Version",
                    )
                    apply_btn = gr.Button("Apply Connection / Prompt Settings", variant="secondary")

                def _apply_settings(b_name: str, m_id: str, b_url: str, p_file: str | None) -> str:
                    try:
                        return state.reconfigure(
                            backend_name=b_name,
                            model_id=m_id,
                            base_url=b_url,
                            prompt_file=p_file,
                        )
                    except Exception as exc:  # noqa: BLE001
                        return f"**Connection failed:** `{exc}`\n\n{state.status_text()}"

                apply_btn.click(
                    fn=_apply_settings,
                    inputs=[backend_dd, model_tb, url_tb, prompt_dd],
                    outputs=[status_md],
                )

        with gr.Tab("Review comment"):
            with gr.Row(elem_id="review-workspace"):
                with gr.Column(scale=5, elem_classes=["product-panel"]):
                    gr.HTML("<div class='panel-heading'><h2>Review a comment</h2><p>Paste a comment to get a suggested action and a brief explanation.</p></div>")
                    comment_in = gr.Textbox(
                        label="Comment",
                        placeholder="Paste a comment here…",
                        lines=6,
                    )
                    with gr.Row(elem_id="review-controls"):
                        submit_btn = gr.Button("Check comment", variant="primary", elem_id="review-action")
                        clear_btn = gr.Button("Clear", variant="secondary")
                    gr.HTML("<div class='examples-label'>Try an example</div>")
                    with gr.Row(elem_id="review-examples"):
                        examples = [
                            (gr.Button(label, variant="secondary", size="sm", min_width=120), sample)
                            for label, sample in (
                                ("Mandarin quotation", DEMO_EXAMPLES[0][0]),
                                ("Spanish attack", "Los inmigrantes son inferiores y no deberían vivir aquí."),
                                ("French handoff", DEMO_EXAMPLES[-1][0]),
                            )
                        ]
                with gr.Column(scale=6, elem_classes=["product-panel", "recommendation-panel"]):
                    gr.HTML("<div class='panel-heading'><h2>Recommendation</h2><p>A human moderator makes the final decision.</p></div>")
                    result_out = gr.HTML(value=REVIEW_EMPTY)

            def _run_single(text: str) -> str:
                t0 = time.perf_counter()
                res = state.pipeline.moderate(text, mode=PromptMode.CONTEXT_AWARE)
                return _render_result_card(
                    res, title="Review result", elapsed_sec=time.perf_counter() - t0,
                    show_diagnostics=show_settings,
                )

            submit_btn.click(fn=_run_single, inputs=[comment_in], outputs=[result_out])
            clear_btn.click(lambda: ("", REVIEW_EMPTY), outputs=[comment_in, result_out], queue=False)
            for button, sample in examples:
                button.click(lambda text=sample: (text, REVIEW_EMPTY), outputs=[comment_in, result_out], queue=False)
            gr.HTML("<p class='review-guidance'>Check the explanation before acting. Avoid entering personal or confidential information.</p>")

        with gr.Tab("Compare prompts"):
            gr.Markdown(
                "Review the same comment with the direct baseline and the context-aware prompt.",
                elem_classes=["workspace-intro"],
            )
            cmp_in = gr.Textbox(
                label="Comment to Compare",
                placeholder="Paste a comment, or choose a classroom example below.",
                lines=3,
            )
            cmp_btn = gr.Button("Run comparison", variant="primary", elem_id="compare-action")
            with gr.Row(elem_id="compare-results"):
                baseline_out = gr.HTML(
                    value="<div class='empty-placeholder result-empty-sm'><strong>Direct baseline</strong>The first result will appear here.</div>"
                )
                context_out = gr.HTML(
                    value="<div class='empty-placeholder result-empty-sm'><strong>Context-aware</strong>The second result will appear here.</div>"
                )

            with gr.Accordion("Classroom examples", open=False):
                gr.Examples(examples=[[ex[0]] for ex in DEMO_EXAMPLES], inputs=[cmp_in], label="Select an example")

            def _run_compare(text: str) -> tuple[str, str]:
                t0 = time.perf_counter()
                base_res = state.pipeline.moderate(text, mode=PromptMode.DIRECT)
                t1 = time.perf_counter()
                ctx_res = state.pipeline.moderate(text, mode=PromptMode.CONTEXT_AWARE)
                t2 = time.perf_counter()
                return (
                    _render_result_card(base_res, title="Direct baseline", elapsed_sec=t1 - t0, show_diagnostics=show_settings),
                    _render_result_card(ctx_res, title="Context-aware", elapsed_sec=t2 - t1, show_diagnostics=show_settings),
                )

            cmp_btn.click(
                fn=_run_compare,
                inputs=[cmp_in],
                outputs=[baseline_out, context_out],
            )

        with gr.Tab("Evaluation results"):
            gr.Markdown(
                "See how the assistant performed across three languages on the development benchmark."
            )
            with gr.Row():
                run_dd = gr.Dropdown(
                    choices=run_choices,
                    value=run_choices[0] if run_choices else None,
                    label="Saved Evaluation Run",
                )
                refresh_btn = gr.Button("Refresh Runs", variant="secondary")

            with gr.Row():
                f1_img = gr.Image(label="F1 Score by Language", type="filepath")
                err_img = gr.Image(label="FPR & FNR by Language", type="filepath")
            report_md = gr.Markdown("Select a run above to inspect metrics.")

            def _load_run(run_name: str | None) -> tuple[str | None, str | None, str]:
                if not run_name:
                    return None, None, "*No evaluation runs found in `results/` yet.*"
                run_dir = RESULTS_DIR / run_name
                f1_path = run_dir / "f1_by_language.png"
                err_path = run_dir / "fpr_fnr_by_language.png"
                rep_path = run_dir / "report.md"
                judge_path = run_dir / "llm_judge_eval.md"
                md_parts = []
                if rep_path.exists():
                    md_parts.append(rep_path.read_text(encoding="utf-8"))
                if judge_path.exists():
                    md_parts.append("\n---\n" + judge_path.read_text(encoding="utf-8"))
                return (
                    str(f1_path) if f1_path.exists() else None,
                    str(err_path) if err_path.exists() else None,
                    "\n".join(md_parts) if md_parts else "*No report.md found.*",
                )

            def _refresh_runs() -> tuple[Any, str | None, str | None, str]:
                updated = _list_result_runs()
                selected = updated[0] if updated else None
                img1, img2, md = _load_run(selected)
                return gr.update(choices=updated, value=selected), img1, img2, md

            run_dd.change(fn=_load_run, inputs=[run_dd], outputs=[f1_img, err_img, report_md])
            refresh_btn.click(fn=_refresh_runs, outputs=[run_dd, f1_img, err_img, report_md])
            demo.load(fn=_load_run, inputs=[run_dd], outputs=[f1_img, err_img, report_md])

    return demo


def main() -> None:
    default_prompts = _list_prompt_files()
    default_prompt = default_prompts[0] if default_prompts else None

    parser = argparse.ArgumentParser(description="Launch the Multilingual Moderation Gradio UI.")
    parser.add_argument(
        "--backend",
        default="mock",
        choices=["transformers", "openai_compat", "vllm", "ollama", "mlx", "mock"],
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--prompt-file", default=default_prompt)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--show-settings", action="store_true", help="Show model and diagnostic controls in a local-only session.")
    args = parser.parse_args()
    if args.show_settings and (args.share or args.host not in {"127.0.0.1", "::1", "localhost"}):
        parser.error("--show-settings is available only in a local-only session.")

    resolved_model = args.model or (
        DEFAULT_MLX_MODEL_ID if args.backend == "mlx" else DEFAULT_MODEL_ID
    )
    custom_prompt = load_prompt_file(args.prompt_file) if args.prompt_file else None
    backend = create_backend(
        backend_name=args.backend,
        model_id=resolved_model,
        load_in_4bit=(not args.no_4bit),
        base_url=args.base_url,
    )
    pipeline = ModerationPipeline(backend=backend, custom_context_prompt=custom_prompt)
    demo = build_interface(
        pipeline,
        backend_label=f"{args.backend} ({resolved_model})",
        backend_name=args.backend,
        model_id=resolved_model,
        base_url=args.base_url,
        prompt_file=args.prompt_file,
        show_settings=args.show_settings,
    )
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=CUSTOM_CSS,
        theme=gr.themes.Base(primary_hue="teal", neutral_hue="slate", font=["system-ui", "sans-serif"]),
        footer_links=["api"] if args.show_settings else [],
    )


if __name__ == "__main__":
    main()
