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

CUSTOM_CSS = """
:root {
  --navy: #1B365D;
  --teal: #2A9D8F;
  --bg-soft: #F7F9FC;
}
.gradio-container {
  max-width: 1180px !important;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
.hero-banner {
  background: linear-gradient(135deg, #1B365D 0%, #244A7C 60%, #2A9D8F 100%);
  color: #FFFFFF;
  padding: 22px 26px;
  border-radius: 14px;
  margin-bottom: 12px;
  box-shadow: 0 6px 20px rgba(27, 54, 93, 0.14);
}
.hero-banner h1 {
  margin: 0 0 6px 0;
  font-size: 1.55rem;
  font-weight: 700;
  color: #FFFFFF;
}
.hero-banner p {
  margin: 0;
  font-size: 0.94rem;
  color: rgba(255, 255, 255, 0.92);
}
.ethics-box {
  background: #FFF9EB;
  border-left: 4px solid #D97706;
  padding: 11px 15px;
  border-radius: 8px;
  font-size: 0.88rem;
  color: #5C3D0E;
  margin-bottom: 12px;
}
.result-card {
  border-radius: 12px;
  border: 1px solid #E2E8F0;
  background: #FFFFFF;
  overflow: hidden;
  box-shadow: 0 3px 12px rgba(15, 23, 42, 0.06);
}
.rec-header {
  padding: 14px 18px;
  font-weight: 700;
  font-size: 1.02rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.rec-allow { background: #ECFDF5; color: #065F46; border-bottom: 2px solid #10B981; }
.rec-flag { background: #FEF2F2; color: #991B1B; border-bottom: 2px solid #EF4444; }
.rec-refer { background: #FFFBEB; color: #92400E; border-bottom: 2px solid #F59E0B; }
.card-body { padding: 16px 18px; color: #1E293B; }
.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 14px;
}
.chip {
  background: #F1F5F9;
  color: #334155;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.82rem;
  border: 1px solid #E2E8F0;
}
.chip strong { color: #0F172A; }
.section-label {
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #64748B;
  font-weight: 700;
  margin: 10px 0 4px 0;
}
.section-text {
  font-size: 0.94rem;
  line-height: 1.5;
  margin: 0 0 8px 0;
  color: #1E293B;
}
.empty-placeholder {
  border: 1px dashed #CBD5E1;
  border-radius: 12px;
  padding: 36px 20px;
  text-align: center;
  color: #64748B;
  background: #F8FAFC;
}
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
) -> str:
    rec_meta = {
        Recommendation.ALLOW: (
            "rec-allow",
            "ALLOW — No targeted hate speech detected",
        ),
        Recommendation.FLAG: (
            "rec-flag",
            "FLAG — Potential hate speech (human confirmation required)",
        ),
        Recommendation.REFER_FOR_HUMAN_REVIEW: (
            "rec-refer",
            "REFER FOR HUMAN REVIEW — Ambiguous, low-confidence, or unsupported",
        ),
    }
    css_cls, banner_text = rec_meta[result.recommendation]
    latency_html = (
        f"<span style='font-size:0.8rem;font-weight:500;opacity:0.85;'>{elapsed_sec:.2f}s</span>"
        if elapsed_sec is not None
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
    if result.speaker_stance:
        chips.append(
            f"<span class='chip'><strong>Stance:</strong> {html.escape(result.speaker_stance)}</span>"
        )
    if result.protected_group_target:
        chips.append(
            f"<span class='chip'><strong>Target:</strong> {html.escape(result.protected_group_target)}</span>"
        )
    triggers = ", ".join(result.safeguard_triggers) if result.safeguard_triggers else "None"
    chips.append(f"<span class='chip'><strong>Safeguards:</strong> {html.escape(triggers)}</span>")

    deobf_block = ""
    if result.deobfuscated_meaning and result.deobfuscated_meaning.lower() != "no obfuscation detected":
        deobf_block = (
            "<div class='section-label'>De-obfuscated / Decoded Meaning</div>"
            f"<p class='section-text'>{html.escape(result.deobfuscated_meaning)}</p>"
        )

    context_block = ""
    if result.cultural_or_linguistic_context:
        context_block = (
            "<div class='section-label'>Linguistic &amp; Cultural Context</div>"
            f"<p class='section-text'>{html.escape(result.cultural_or_linguistic_context)}</p>"
        )

    return f"""
    <div class="result-card">
      <div class="rec-header {css_cls}">
        <span>{html.escape(title)} · {banner_text}</span>
        {latency_html}
      </div>
      <div class="card-body">
        <div class="chip-row">{"".join(chips)}</div>
        {deobf_block}
        <div class="section-label">Explanation</div>
        <p class="section-text">{html.escape(result.explanation)}</p>
        {context_block}
        <div class="section-label">Contextual Ambiguity Note</div>
        <p class="section-text">{html.escape(result.contextual_ambiguity)}</p>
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
            <div class="hero-banner">
              <h1>Cross-Cultural Hate Speech Detection: Multilingual Content Moderation Assistant</h1>
              <p>WOC 224 Prototype · Local / Self-Hosted Qwen2.5-7B-Instruct · English (en), Mandarin Chinese (zh), Spanish (es)</p>
            </div>
            """
            + f"<div class='ethics-box'>{ETHICAL_DISCLAIMER}</div>"
        )

        status_md = gr.Markdown(state.status_text())

        with gr.Accordion("Connection & Model Settings (Switch Local Mac / Remote GPU Server)", open=False):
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

        with gr.Tab("Moderate Comment"):
            with gr.Row():
                with gr.Column(scale=5):
                    comment_in = gr.Textbox(
                        label="Comment to Review",
                        placeholder="Paste a comment in English, Mandarin Chinese, or Spanish...",
                        lines=5,
                    )
                    mode_in = gr.Radio(
                        choices=[
                            ("Context-Aware Structured Prompt (Recommended)", PromptMode.CONTEXT_AWARE.value),
                            ("Direct Baseline Prompt", PromptMode.DIRECT.value),
                        ],
                        value=PromptMode.CONTEXT_AWARE.value,
                        label="Prompting Mode",
                    )
                    submit_btn = gr.Button("Analyze Comment", variant="primary")
                    gr.Examples(
                        examples=[[ex[0]] for ex in DEMO_EXAMPLES],
                        inputs=[comment_in],
                        label="Illustrative Demo Examples (Click to Fill)",
                    )
                with gr.Column(scale=6):
                    result_out = gr.HTML(
                        value="<div class='empty-placeholder'>Submit a comment to view the 5-step moderation assessment, linguistic context, and recommendation.</div>"
                    )

            def _run_single(text: str, mode: str) -> str:
                t0 = time.perf_counter()
                res = state.pipeline.moderate(text, mode=mode)
                dt = time.perf_counter() - t0
                title = "Context-Aware Assistant" if mode == PromptMode.CONTEXT_AWARE.value else "Direct Baseline"
                return _render_result_card(res, title=title, elapsed_sec=dt)

            submit_btn.click(fn=_run_single, inputs=[comment_in, mode_in], outputs=[result_out])

        with gr.Tab("Compare: Direct Baseline vs. Context-Aware"):
            gr.Markdown(
                "Run the **exact same model** side-by-side with a Direct Baseline prompt vs. our "
                "Reasoning-First Context-Aware prompt to isolate the causal effect of prompt engineering."
            )
            cmp_in = gr.Textbox(
                label="Comment to Compare",
                placeholder="Try Mandarin counterspeech/quotation, Spanish negation, homophones, or French (unsupported)...",
                lines=3,
            )
            cmp_btn = gr.Button("Compare Both Prompts Side-by-Side", variant="primary")
            with gr.Row():
                baseline_out = gr.HTML(
                    value="<div class='empty-placeholder'>Direct Baseline output will appear here.</div>"
                )
                context_out = gr.HTML(
                    value="<div class='empty-placeholder'>Context-Aware output will appear here.</div>"
                )

            gr.Examples(
                examples=[[ex[0]] for ex in DEMO_EXAMPLES],
                inputs=[cmp_in],
                label="Live Presentation Demo Presets (Non-MHC)",
            )

            def _run_compare(text: str) -> tuple[str, str]:
                t0 = time.perf_counter()
                base_res = state.pipeline.moderate(text, mode=PromptMode.DIRECT)
                t1 = time.perf_counter()
                ctx_res = state.pipeline.moderate(text, mode=PromptMode.CONTEXT_AWARE)
                t2 = time.perf_counter()
                return (
                    _render_result_card(base_res, title="Direct Baseline (v0)", elapsed_sec=t1 - t0),
                    _render_result_card(ctx_res, title="Context-Aware Structured", elapsed_sec=t2 - t1),
                )

            cmp_btn.click(
                fn=_run_compare,
                inputs=[cmp_in],
                outputs=[baseline_out, context_out],
            )

        with gr.Tab("Evaluation & Fairness Dashboard"):
            gr.Markdown(
                "Inspect saved Multilingual HateCheck evaluation reports and cross-lingual charts "
                "from `results/` (generated via `scripts/run_eval.py`)."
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
    args = parser.parse_args()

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
    )
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
