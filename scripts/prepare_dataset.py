"""CLI script to download Multilingual HateCheck and create the 300-case benchmark."""

from __future__ import annotations

import argparse

from moderation_assistant.dataset import build_mhc_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the stratified 300-case Multilingual HateCheck benchmark."
    )
    parser.add_argument(
        "--output",
        default="data/mhc_eval_300.csv",
        help="Destination CSV path (default: data/mhc_eval_300.csv)",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["en", "zh", "es"],
        help="Languages to include (default: en zh es)",
    )
    parser.add_argument(
        "--per-language",
        type=int,
        default=100,
        help="Number of test cases per language (default: 100 -> 300 total for 3 languages)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible stratified sampling",
    )
    parser.add_argument(
        "--exclude-csv",
        default=None,
        help="Optional CSV whose case IDs and templates should be excluded (for disjoint dev split)",
    )
    args = parser.parse_args()

    df = build_mhc_benchmark(
        output_path=args.output,
        languages=tuple(args.languages),
        per_language=args.per_language,
        seed=args.seed,
        exclude_csv=args.exclude_csv,
    )
    print(f"Saved {len(df)} cases to {args.output}\n")
    print("Breakdown by language and gold label:")
    print(df.groupby(["language", "label_gold"]).size().unstack(fill_value=0))
    print("\nBreakdown by scenario_id and language:")
    print(df.groupby(["scenario_id", "language"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
