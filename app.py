"""Presentation-grade Gradio UI for the Multilingual Content Moderation Assistant.

Supports seamless switching between:
  - Remote or local GPU server via OpenAI-compatible endpoint (vLLM / Ollama)
  - Local CUDA server via Hugging Face Transformers (4-bit bitsandbytes)
  - Local Apple Silicon Mac via mlx-lm (4-bit)
  - Offline mock backend for instant UI demos / testing
"""

from __future__ import annotations

import argparse
import gc
import html
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import Any, Iterator

import gradio as gr

from moderation_assistant.backends import ModelBackend, create_backend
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


class RuntimeState(ModelBackend):
    """Owns the loaded backend and serializes requests and memory changes."""

    def __init__(self, backend_name: str, model_id: str, base_url: str,
                 prompt_file: str | None, load_in_4bit: bool) -> None:
        self.backend_name = backend_name
        self.model_id = model_id
        self.base_url = base_url
        self.prompt_file = prompt_file
        self.load_in_4bit = load_in_4bit
        self.keep_loaded = False
        self._backend: ModelBackend | None = None
        self._lock = RLock()
        self.pipeline = ModerationPipeline(
            backend=self, custom_context_prompt=load_prompt_file(prompt_file) if prompt_file else None
        )

    @property
    def can_preload(self) -> bool:
        return self.backend_name in {"mlx", "transformers"}

    @property
    def load_status(self) -> str:
        if self.keep_loaded and self._backend is not None:
            return "Model preloaded. Turn this off to free model memory."
        return "On demand. Model memory is released after each request."

    def preload_status(self) -> tuple[bool, str]:
        with self._lock:
            return self.keep_loaded, self.load_status

    def _get_backend(self) -> ModelBackend:
        if self._backend is None:
            self._backend = create_backend(
                backend_name=self.backend_name, model_id=self.model_id or None,
                load_in_4bit=self.load_in_4bit, base_url=self.base_url,
            )
        return self._backend

    def _release(self) -> None:
        if self._backend is None:
            return
        self._backend = None
        if not self.can_preload:
            return
        gc.collect()
        if self.backend_name == "mlx":
            mx = sys.modules.get("mlx.core")
            if mx is not None:
                mx.synchronize()
                mx.clear_cache()
        else:
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                torch.cuda.empty_cache()

    def set_preload(self, enabled: bool) -> str:
        with self._lock:
            if enabled and self.can_preload:
                self._get_backend()
                self.keep_loaded = True
            else:
                self.keep_loaded = False
                self._release()
            return self.load_status

    @contextmanager
    def inference(self) -> Iterator[ModerationPipeline]:
        with self._lock:
            try:
                yield self.pipeline
            finally:
                if not self.keep_loaded:
                    self._release()

    def generate(self, messages: list[dict[str, str]], max_new_tokens: int = 384,
                 temperature: float = 0.0) -> str:
        return self._get_backend().generate(messages, max_new_tokens=max_new_tokens, temperature=temperature)

    def status_text(self) -> str:
        prompt_label = Path(self.prompt_file).name if self.prompt_file else "built-in default"
        endpoint = f" @ {self.base_url}" if self.backend_name in ("openai_compat", "vllm", "ollama") else ""
        return (
            f"Active Backend: **{self.backend_name}**{endpoint} | "
            f"Model: `{self.model_id}` | Prompt: `{prompt_label}`"
        )

    def reconfigure(self, backend_name: str, model_id: str, base_url: str, prompt_file: str | None) -> str:
        custom_prompt = load_prompt_file(prompt_file) if prompt_file else None
        with self._lock:
            model_id = model_id.strip()
            base_url = base_url.strip() or "http://localhost:8000/v1"
            if (backend_name, model_id, base_url) != (self.backend_name, self.model_id, self.base_url):
                self.set_preload(False)
                self.backend_name, self.model_id, self.base_url = backend_name, model_id, base_url
            self.pipeline.custom_context_prompt = custom_prompt
            self.prompt_file = prompt_file
            return f"Updated! {self.status_text()}"


def build_interface(
    state: RuntimeState,
    show_settings: bool = False,
    allow_preload: bool = True,
) -> gr.Blocks:
    prompt_choices = _list_prompt_files()
    default_prompt = (
        state.prompt_file
        if state.prompt_file in prompt_choices
        else (prompt_choices[0] if prompt_choices else None)
    )
    run_choices = _list_result_runs()

    with gr.Blocks(title="Moderation Desk · Multilingual comment review") as demo:
        gr.HTML(
            """
            <header class="masthead">
              <div class="wordmark"><i aria-hidden="true">“</i>Moderation Desk</div>
              <span>English · 中文 · Español</span>
            </header>
            """
        )

        with gr.Tab("Review comment"):
            gr.HTML("""
                <section class="product-story">
                  <div class="story-copy">
                    <h1>Words need<br><em>context.</em></h1>
                    <p>Is someone spreading hate or speaking against it?
                    Explore how a multilingual AI reads a comment, then decide for yourself.</p>
                    <a class="story-action" href="#review-workspace">Try a comment <span aria-hidden="true">↓</span></a>
                  </div>
                  <figure class="language-print">
                    <div class="print-top"><span>Spanish</span><span lang="es">Español</span></div>
                    <blockquote lang="es">“<mark>No</mark> debemos odiar a los inmigrantes<span>.”</span></blockquote>
                    <figcaption><strong>“We should not hate immigrants.”</strong>
                    <span>One word changes what the speaker stands for.</span></figcaption>
                  </figure>
                </section>
            """)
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
                    with gr.Accordion("Try an example", open=False):
                        with gr.Row(elem_id="review-examples"):
                            examples = [
                                (gr.Button(label, variant="secondary", size="sm", min_width=160), sample)
                                for sample, label in DEMO_EXAMPLES
                            ]
                with gr.Column(scale=6, elem_classes=["product-panel", "recommendation-panel"]):
                    gr.HTML("<div class='panel-heading'><h2>Recommendation</h2><p>A human moderator makes the final decision.</p></div>")
                    result_out = gr.HTML(value=REVIEW_EMPTY)

            def _run_single(text: str) -> str:
                t0 = time.perf_counter()
                with state.inference() as active_pipeline:
                    res = active_pipeline.moderate(text, mode=PromptMode.CONTEXT_AWARE)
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
                with state.inference() as active_pipeline:
                    base_res = active_pipeline.moderate(text, mode=PromptMode.DIRECT)
                    t1 = time.perf_counter()
                    ctx_res = active_pipeline.moderate(text, mode=PromptMode.CONTEXT_AWARE)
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

        with gr.Row(elem_id="model-readiness", visible=allow_preload and state.can_preload) as preload_row:
            preload_toggle = gr.Checkbox(value=False, label="Preload model", elem_id="preload-model")
            preload_status = gr.Markdown(state.load_status)

        def _set_preload(enabled: bool) -> tuple[bool, str]:
            try:
                status = state.set_preload(enabled)
            except Exception as exc:  # noqa: BLE001
                return state.keep_loaded, f"Could not change model memory: {exc}"
            return state.keep_loaded, status

        if allow_preload:
            preload_toggle.input(_set_preload, inputs=[preload_toggle], outputs=[preload_toggle, preload_status])
            demo.load(state.preload_status, outputs=[preload_toggle, preload_status])

        if show_settings:
            with gr.Accordion("Model and connection settings", open=False):
                status_md = gr.Markdown(state.status_text(), elem_id="runtime-status")
                gr.Markdown(ETHICAL_DISCLAIMER)
                with gr.Row():
                    backend_dd = gr.Dropdown(
                        choices=["mlx", "openai_compat", "transformers", "mock"],
                        value=state.backend_name if state.backend_name in ("mlx", "openai_compat", "transformers", "mock") else "openai_compat",
                        label="Backend",
                    )
                    model_tb = gr.Textbox(
                        value=state.model_id,
                        label="Model ID (e.g. mlx-community/Qwen2.5-7B-Instruct-4bit or Qwen/Qwen2.5-7B-Instruct)",
                    )
                    url_tb = gr.Textbox(
                        value=state.base_url,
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

                def _apply_settings(b_name: str, m_id: str, b_url: str, p_file: str | None) -> tuple[Any, ...]:
                    try:
                        status = state.reconfigure(
                            backend_name=b_name,
                            model_id=m_id,
                            base_url=b_url,
                            prompt_file=p_file,
                        )
                    except Exception as exc:  # noqa: BLE001
                        status = f"**Connection failed:** `{exc}`\n\n{state.status_text()}"
                    return (status, state.keep_loaded, state.load_status,
                            gr.update(visible=allow_preload and state.can_preload))

                apply_btn.click(
                    fn=_apply_settings,
                    inputs=[backend_dd, model_tb, url_tb, prompt_dd],
                    outputs=[status_md, preload_toggle, preload_status, preload_row],
                )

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
    state = RuntimeState(args.backend, resolved_model, args.base_url, args.prompt_file, not args.no_4bit)
    demo = build_interface(
        state, show_settings=args.show_settings,
        allow_preload=not args.share and args.host in {"127.0.0.1", "::1", "localhost"},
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
