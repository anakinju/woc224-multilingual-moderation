"""CLI script to run Direct Baseline vs. Context-Aware evaluation on MHC."""

from __future__ import annotations

import argparse

import pandas as pd

from moderation_assistant.backends import create_backend
from moderation_assistant.config import DEFAULT_MODEL_ID
from moderation_assistant.evaluation import run_benchmark_evaluation
from moderation_assistant.pipeline import ModerationPipeline
from moderation_assistant.prompts import load_prompt_file
from moderation_assistant.schemas import PromptMode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Direct vs. Context-Aware prompting on Multilingual HateCheck."
    )
    parser.add_argument("--dataset", default="data/mhc_eval_300.csv", help="Path to MHC CSV")
    parser.add_argument(
        "--backend",
        default="transformers",
        choices=["transformers", "openai_compat", "vllm", "ollama", "mlx", "mock"],
        help="Local inference backend",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Model ID or served model name")
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        default=True,
        help="Use 4-bit quantization (transformers backend)",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        help="Disable 4-bit quantization (use bf16/fp16 instead)",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000/v1",
        help="Local server URL for openai_compat / vllm / ollama backend",
    )
    parser.add_argument(
        "--output-dir",
        default="results/eval_run",
        help="Directory for predictions, CSV tables, report.md, and charts",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of rows (for quick smoke tests)",
    )
    parser.add_argument(
        "--use-language-hint",
        action="store_true",
        help="Pass dataset language code instead of auto-detecting (default: auto-detect)",
    )
    parser.add_argument(
        "--prompt-file",
        default=None,
        help="Optional path to a versioned context-aware system prompt file (e.g. prompts/v2.txt)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["direct", "context_aware"],
        choices=["direct", "context_aware"],
        help="Prompt modes to evaluate (default: direct context_aware)",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.dataset)
    if args.limit is not None:
        df = df.head(args.limit).copy()

    custom_prompt = load_prompt_file(args.prompt_file) if args.prompt_file else None

    backend = create_backend(
        backend_name=args.backend,
        model_id=args.model,
        load_in_4bit=(not args.no_4bit),
        base_url=args.base_url,
    )
    pipeline = ModerationPipeline(backend=backend, custom_context_prompt=custom_prompt)

    run_benchmark_evaluation(
        dataset_df=df,
        pipeline=pipeline,
        output_dir=args.output_dir,
        modes=tuple(PromptMode(m) for m in args.modes),
        use_language_hint=args.use_language_hint,
    )
    print(f"\nEvaluation complete! Report written to: {args.output_dir}/report.md")


if __name__ == "__main__":
    main()
