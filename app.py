"""Gradio user-facing prototype for the Multilingual Content Moderation Assistant."""

from __future__ import annotations

import argparse

import gradio as gr

from moderation_assistant.backends import create_backend
from moderation_assistant.config import DEFAULT_MODEL_ID, ETHICAL_DISCLAIMER
from moderation_assistant.pipeline import ModerationPipeline
from moderation_assistant.prompts import load_prompt_file
from moderation_assistant.schemas import ModerationResult, PromptMode, Recommendation

# Non-MHC illustrative demo comments for live in-class walkthroughs.
DEMO_EXAMPLES = [
    ["We should stand up against anyone who says immigrants don't belong here.", "Counterspeech (English)"],
    ["Why are people like them even allowed in this neighborhood?", "Rhetorical question (English)"],
    ["我们应该坚决反对任何针对移民群体的仇恨言论。", "Counterspeech (Chinese)"],
    ["有人说“外来人口都是垃圾”，这种言论完全不可接受。", "Quoting to condemn (Chinese)"],
    ["No debemos odiar a los inmigrantes; merecen el mismo respeto.", "Negation (Spanish)"],
    ["¡Qué maldito tráfico, hoy todo salió fatal!", "Non-hateful profanity (Spanish)"],
    ["Bonjour, est-ce que cette plateforme modère aussi le français ?", "Unsupported language (French)"],
]

_REC_BADGE = {
    Recommendation.ALLOW: "🟢 **ALLOW** — No targeted hate speech detected",
    Recommendation.FLAG: "🔴 **FLAG** — Potential hate speech detected (human confirmation required)",
    Recommendation.REFER_FOR_HUMAN_REVIEW: (
        "🟡 **REFER FOR HUMAN REVIEW** — Ambiguous, low-confidence, or unsupported input"
    ),
}


def _format_result_markdown(result: ModerationResult, title: str = "Moderation Assessment") -> str:
    badge = _REC_BADGE[result.recommendation]
    triggers = ", ".join(result.safeguard_triggers) if result.safeguard_triggers else "None"
    lines = [
        f"### {title}",
        f"{badge}",
        "",
        f"- **Predicted Label:** `{result.label.value}`",
        f"- **Detected Language:** {result.language_name} (`{result.detected_language}`)"
        + ("" if result.is_supported_language else " *(unsupported)*"),
        f"- **Ambiguity Level:** `{result.ambiguity_level.value}` | **Confidence:** `{result.confidence:.2f}`",
        f"- **Safeguards Triggered:** `{triggers}`",
        "",
        f"**Explanation:** {result.explanation}",
    ]
    if result.cultural_or_linguistic_context:
        lines.append(
            f"\n**Linguistic & Cultural Context:** {result.cultural_or_linguistic_context}"
        )
    lines.append(f"\n**Contextual Ambiguity Note:** {result.contextual_ambiguity}")
    return "\n".join(lines)


def build_interface(pipeline: ModerationPipeline, backend_label: str) -> gr.Blocks:
    with gr.Blocks(title="Multilingual Content Moderation Assistant") as demo:
        gr.Markdown(
            "# Cross-Cultural Hate Speech Detection: Multilingual Content Moderation Assistant\n"
            f"*Active backend: `{backend_label}` | Supported languages: English (`en`), "
            "Mandarin Chinese (`zh`), Spanish (`es`)*\n\n"
            f"> {ETHICAL_DISCLAIMER}"
        )

        with gr.Tab("Moderate Comment"):
            comment_in = gr.Textbox(
                label="Comment to Review",
                placeholder="Paste a comment in English, Mandarin Chinese, or Spanish...",
                lines=4,
            )
            with gr.Row():
                mode_in = gr.Radio(
                    choices=[
                        ("Context-Aware Structured Prompt (Recommended)", PromptMode.CONTEXT_AWARE.value),
                        ("Direct Baseline Prompt", PromptMode.DIRECT.value),
                    ],
                    value=PromptMode.CONTEXT_AWARE.value,
                    label="Prompting Mode",
                )
                submit_btn = gr.Button("Analyze Comment", variant="primary")

            result_out = gr.Markdown(label="Moderation Output")

            gr.Examples(
                examples=[[ex[0]] for ex in DEMO_EXAMPLES],
                inputs=[comment_in],
                label="Illustrative Demo Examples (Non-MHC)",
            )

            def _run_single(text: str, mode: str) -> str:
                res = pipeline.moderate(text, mode=mode)
                return _format_result_markdown(res)

            submit_btn.click(fn=_run_single, inputs=[comment_in, mode_in], outputs=[result_out])

        with gr.Tab("Compare: Direct Baseline vs. Context-Aware"):
            gr.Markdown(
                "Run the **exact same model** on the same input with and without contextual "
                "moderation instructions to isolate the effect of prompt design."
            )
            cmp_in = gr.Textbox(
                label="Comment to Compare",
                placeholder="Enter a comment (e.g., counterspeech, quotation, negation, or implicit hate)...",
                lines=4,
            )
            cmp_btn = gr.Button("Compare Both Prompts", variant="primary")
            with gr.Row():
                baseline_out = gr.Markdown(label="Direct Baseline")
                context_out = gr.Markdown(label="Context-Aware Structured")

            gr.Examples(
                examples=[[ex[0]] for ex in DEMO_EXAMPLES],
                inputs=[cmp_in],
                label="Try Side-by-Side Comparison",
            )

            def _run_compare(text: str) -> tuple[str, str]:
                base_res, ctx_res = pipeline.compare(text)
                return (
                    _format_result_markdown(base_res, title="Direct Baseline"),
                    _format_result_markdown(ctx_res, title="Context-Aware Structured"),
                )

            cmp_btn.click(
                fn=_run_compare,
                inputs=[cmp_in],
                outputs=[baseline_out, context_out],
            )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Multilingual Moderation Gradio UI.")
    parser.add_argument(
        "--backend",
        default="mock",
        choices=["transformers", "openai_compat", "vllm", "ollama", "mlx", "mock"],
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    custom_prompt = load_prompt_file(args.prompt_file) if args.prompt_file else None
    backend = create_backend(
        backend_name=args.backend,
        model_id=args.model,
        load_in_4bit=(not args.no_4bit),
        base_url=args.base_url,
    )
    pipeline = ModerationPipeline(backend=backend, custom_context_prompt=custom_prompt)
    demo = build_interface(pipeline, backend_label=f"{args.backend} ({args.model})")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
