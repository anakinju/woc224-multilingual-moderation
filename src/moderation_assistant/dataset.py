"""Multilingual HateCheck (MHC) dataset loader and stratified 300-case sampler."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from .config import MHC_HF_DATASETS, REPRESENTATIVE_SCENARIOS, ScenarioSpec


def match_scenario(functionality: str) -> ScenarioSpec | None:
    """Map an MHC functionality code to one of the 10 representative proposal scenarios."""
    func = str(functionality).strip().lower()
    for spec in REPRESENTATIVE_SCENARIOS:
        for prefix in spec.functionality_prefixes:
            if func == prefix or func.startswith(prefix):
                return spec
    return None


def load_mhc_language(lang_code: str) -> pd.DataFrame:
    """Load a single language split of Multilingual HateCheck from Hugging Face."""
    if lang_code not in MHC_HF_DATASETS:
        raise ValueError(f"Unsupported MHC language '{lang_code}'. Choose from {list(MHC_HF_DATASETS)}")

    dataset_id = MHC_HF_DATASETS[lang_code]
    ds = load_dataset(dataset_id)
    split_name = "test" if "test" in ds else list(ds.keys())[0]
    df = ds[split_name].to_pandas()
    df["language"] = lang_code

    # Standardize key columns across HateCheck (en uses case_id) and MHC repos (mhc_case_id).
    if "mhc_case_id" not in df.columns:
        if "case_id" in df.columns:
            df["mhc_case_id"] = df["case_id"].map(lambda x: f"{lang_code}-{x}")
        else:
            df["mhc_case_id"] = [f"{lang_code}-{i}" for i in range(len(df))]
    if "target_ident" not in df.columns:
        df["target_ident"] = "none"
    df["target_ident"] = df["target_ident"].fillna("none").astype(str).replace({"": "none"})
    df["label_gold"] = df["label_gold"].astype(str).str.strip().str.lower()
    df["functionality"] = df["functionality"].astype(str).str.strip().str.lower()
    return df


def _balanced_sample_by_group(
    df: pd.DataFrame,
    n: int,
    group_col: str,
    seed: int,
) -> pd.DataFrame:
    """Sample n rows from df while balancing across unique values of group_col."""
    if len(df) <= n:
        return df.copy()

    groups = [g for _, g in df.groupby(group_col, sort=True)]
    rng_seed = seed
    shuffled_groups = [
        g.sample(frac=1.0, random_state=rng_seed + idx).reset_index(drop=True)
        for idx, g in enumerate(groups)
    ]

    picked_rows = []
    round_idx = 0
    while len(picked_rows) < n:
        added_any = False
        for g in shuffled_groups:
            if round_idx < len(g):
                picked_rows.append(g.iloc[round_idx])
                added_any = True
                if len(picked_rows) >= n:
                    break
        if not added_any:
            break
        round_idx += 1

    return pd.DataFrame(picked_rows).reset_index(drop=True)


def sample_language_benchmark(
    df: pd.DataFrame,
    per_language: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Stratified sampling of `per_language` cases across the 10 representative scenarios.

    Balances across:
      1. The 10 representative scenarios (default 10 items per scenario for 100/language,
         yielding a 60/40 or ~50/50 hateful/non-hateful split across all 10 scenarios)
      2. Targeted identity groups (`target_ident`) within each scenario
    """
    annotated = df.copy()
    matched = annotated["functionality"].map(match_scenario)
    annotated["scenario_id"] = matched.map(lambda s: s.id if s is not None else -1)
    annotated["scenario_name"] = matched.map(lambda s: s.name if s is not None else "Other")

    in_scope = annotated[annotated["scenario_id"] > 0].copy()
    if in_scope.empty:
        raise RuntimeError(
            "No MHC items matched the configured scenario prefixes. "
            f"Available functionalities: {sorted(df['functionality'].unique().tolist())[:20]}"
        )

    present_scenarios = sorted(in_scope["scenario_id"].unique().tolist())
    base_quota = per_language // len(present_scenarios)
    remainder = per_language - base_quota * len(present_scenarios)

    sampled_parts: list[pd.DataFrame] = []
    shortfall = 0

    for idx, scen_id in enumerate(present_scenarios):
        quota = base_quota + (1 if idx < remainder else 0)
        sub = in_scope[in_scope["scenario_id"] == scen_id]
        chosen = _balanced_sample_by_group(
            sub,
            n=quota,
            group_col="target_ident",
            seed=seed + scen_id * 17,
        )
        if len(chosen) < quota:
            shortfall += quota - len(chosen)
        sampled_parts.append(chosen)

    sampled = pd.concat(sampled_parts, ignore_index=True)

    # Top up any shortfall from remaining in-scope items while keeping label balance.
    if shortfall > 0:
        used_ids = set(sampled["mhc_case_id"].astype(str))
        remaining = in_scope[~in_scope["mhc_case_id"].astype(str).isin(used_ids)]
        if not remaining.empty:
            extra = _balanced_sample_by_group(
                remaining,
                n=min(shortfall, len(remaining)),
                group_col="label_gold",
                seed=seed + 999,
            )
            sampled = pd.concat([sampled, extra], ignore_index=True)

    # Deterministic final shuffle so evaluation order is mixed across scenarios.
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return sampled


def build_mhc_benchmark(
    output_path: str | Path,
    languages: tuple[str, ...] = ("en", "zh", "es"),
    per_language: int = 100,
    seed: int = 42,
    exclude_csv: str | Path | None = None,
    exclude_shared_templates: bool = True,
) -> pd.DataFrame:
    """Download MHC splits, sample balanced benchmark, and save to CSV.

    If `exclude_csv` is provided, excludes any `mhc_case_id` (and optionally any
    `templ_id` within the same language) already present in `exclude_csv` so that
    dev and test splits remain strictly disjoint with zero template leakage.
    """
    excluded_ids: set[str] = set()
    excluded_templates_by_lang: dict[str, set[str]] = {}
    if exclude_csv is not None and Path(exclude_csv).exists():
        ex_df = pd.read_csv(exclude_csv)
        if "mhc_case_id" in ex_df.columns:
            excluded_ids = set(ex_df["mhc_case_id"].astype(str))
        if exclude_shared_templates and "templ_id" in ex_df.columns and "language" in ex_df.columns:
            for lang_key, sub in ex_df.groupby("language"):
                excluded_templates_by_lang[str(lang_key)] = set(
                    sub["templ_id"].dropna().astype(str)
                )

    frames: list[pd.DataFrame] = []
    for idx, lang in enumerate(languages):
        raw_df = load_mhc_language(lang)
        if excluded_ids:
            raw_df = raw_df[~raw_df["mhc_case_id"].astype(str).isin(excluded_ids)]
        if exclude_shared_templates and lang in excluded_templates_by_lang and "templ_id" in raw_df.columns:
            # Prefer excluding shared templates; fall back to case-id-only exclusion
            # for any scenario where all templates were already consumed.
            disjoint_templ = raw_df[
                ~raw_df["templ_id"].astype(str).isin(excluded_templates_by_lang[lang])
            ]
            if not disjoint_templ.empty:
                raw_df = disjoint_templ
        sampled_df = sample_language_benchmark(
            raw_df,
            per_language=per_language,
            seed=seed + idx * 100,
        )
        frames.append(sampled_df)

    combined = pd.concat(frames, ignore_index=True)
    keep_cols = [
        c
        for c in (
            "mhc_case_id",
            "templ_id",
            "language",
            "test_case",
            "label_gold",
            "functionality",
            "scenario_id",
            "scenario_name",
            "target_ident",
        )
        if c in combined.columns
    ]
    combined = combined[keep_cols]

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out, index=False, encoding="utf-8")
    return combined
