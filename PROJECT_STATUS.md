# Project Status & AI Collaboration Handoff (`WOC 224`)

> **Audience:** Linxi Ju, Hongyi Qian, and collaborating AI coding assistants.  
> **Last Updated:** 2026-12-07\
> **Repository:** `anakinju/woc224-multilingual-moderation` (`main`)

---

## 1. Locked Project Scope & Hard Constraints

Read these rules before making any code or experimental changes:

1. **Pure Prompt Engineering + Rule-Based Safeguards (NO Fine-Tuning / Training):**
   - Our intervention is strictly at the **prompting & pipeline safeguard** level using local 4-bit **Qwen2.5-7B-Instruct** (fallback: `Qwen2.5-3B-Instruct` if hardware-limited).
   - Do **not** add LoRA, SFT, or any model weight training.
2. **Supported Languages (Updated from Proposal):**
   - **English (`en`)**, **Mandarin Chinese (`zh`)**, and **Spanish (`es`)** (German was replaced with English so `en` serves as a high-resource reference anchor alongside `zh` and `es`).
   - Any other language (e.g., French, German, Japanese) must route to `refer_for_human_review` via Step 1 safeguards.
3. **Strict Dev / Test Split (Zero Data or Template Leakage):**
   - **`data/mhc_dev_150.csv`** (150 cases: 50 `en` / 50 `zh` / 50 `es`, 5 per scenario across all 10 MHC scenarios) → **Use ONLY this file for prompt iteration and error analysis.**
   - **`data/mhc_eval_300.csv`** (300 cases: 100 `en` / 100 `zh` / 100 `es`, 10 per scenario across all 10 MHC scenarios) → **HELD-OUT FINAL TEST SET. Do NOT inspect errors on this set or tune prompts on it. Run ONLY ONCE after locking the final prompt.**
   - Verified disjointness: `0` shared `mhc_case_id` and `0` shared `(language, templ_id)` between `dev` and `test`.
   - **Never place MHC test examples or labels into any prompt.** Prompts must contain general linguistic/cultural criteria only.
4. **Zero External APIs (Privacy & Cost):**
   - Inference stays 100% local (`transformers` 4-bit on GPU server, local `vLLM`/`Ollama` via `openai_compat`, or Apple Silicon `mlx-lm`).
   - **LLM-as-a-Judge & Reflective Prompt Optimization** are performed **in-context by our coding AI assistants** reading `results/<run>/review_packet_*.md`—no external LLM API calls needed.

---

## 2. Current Progress (Completed)

### Architecture & Codebase (All Tests Passing: 7/7 `pytest`)
- `src/moderation_assistant/language.py`: Step 1 — input validation, PII warning (no text stored), language detection with short-text recovery for `en`/`es` (fixes `langdetect` false rejections on short/leetspeak comments).
- `src/moderation_assistant/prompts.py` + `prompts/`: Step 2 — Direct Baseline (`v0`) + versioned Context-Aware prompts (`prompts/v1_context_aware.txt`, `prompts/v2_context_aware.txt`).
- `src/moderation_assistant/backends.py`: Step 3 — pluggable backends (`transformers`, `openai_compat`/`vllm`/`ollama`, `mlx`, `mock`).
- `src/moderation_assistant/safeguards.py` & `pipeline.py`: Step 4 & 5 — JSON parsing, schema validation, human-review routing (`allow` / `flag` / `refer_for_human_review`).
- `src/moderation_assistant/dataset.py` & `scripts/prepare_dataset.py`: HateCheck / MHC loader + template-disjoint stratified sampler.
- `src/moderation_assistant/evaluation.py` & `scripts/run_eval.py`: Resumable JSONL evaluation (`--prompt-file`, `--modes`), disaggregated CSVs, `report.md`, and matplotlib charts (`f1_by_language.png`, `fpr_fnr_by_language.png`).
- `scripts/export_review_packet.py`: Exports compact `review_packet_<mode>.md` (metrics + all FP/FN errors + 30 stratified cases with 3-dimension Judge Rubric) for zero-API in-context LLM judging.
- `app.py`: Gradio demo UI with single-comment moderation, ethical disclaimer, and side-by-side **Direct Baseline vs. Context-Aware** comparison tab.

### Verified `dev` Set Results (`data/mhc_dev_150.csv`, Qwen2.5-7B-Instruct 4-bit via MLX)

| Version | Overall F1 | Precision | Recall | FPR (Over-Mod) | FNR (Under-Det) | Accuracy | Handoff Rate | In-Context Judge Mean (1–5) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `v0` Direct Baseline | 0.8646 | 0.8137 | 0.9222 | 31.67% | 7.78% | 80.67% | 4.67% | — |
| `v1` Context-Aware (label-first JSON) | 0.8557 | 0.7981 | 0.9222 | 35.00% | 7.78% | 79.33% | 4.67% | 3.70 |
| **`v2` Reasoning-First Context-Aware** | **0.9385** | **0.9438** | **0.9333** | **8.33%** | **6.67%** | **92.67%** | **1.33%** | **4.43** |

#### Per-Language Breakdown (`v2` vs. `v0` Direct Baseline on `dev`)
- **English (`en`, n=50):** F1 `0.8254` → **`1.0000`** (FPR `35%` → **`0%`**, 0 errors)
- **Spanish (`es`, n=50):** F1 `0.8955` → **`0.9333`** (FPR `35%` → **`10%`**, 4 errors)
- **Mandarin (`zh`, n=50):** F1 `0.8710` → **`0.8814`** (FPR `25%` → **`15%`**, 7 errors; down from `50%` FPR in `v1`)

#### Key Discovery from `v1` → `v2` (Great for Final Report!)
- Placing `"label"` **first** in JSON (`v1`) caused 7B-4bit to commit to `"hateful"` on trigger keywords and hallucinate contradictory post-hoc explanations.
- Switching to **Reasoning-First JSON** (`speaker_stance` + `protected_group_target` + `explanation` **before** `label`) plus fixing short-text `langdetect` cut total errors from **31 → 11** and boosted Scenario 9 (Counterspeech/Quoting) accuracy from **20% (`v0`) → 33% (`v1`) → 86.7% (`v2`)**, and Scenario 5 (Non-hateful profanity) to **100%**.

### Completed v3 Development Evaluation

The v3 prompt was evaluated on the same 150-case development set (50 English, 50 Mandarin Chinese, and 50 Spanish cases) with local Qwen2.5-7B-Instruct 4-bit via MLX on an Apple M4 GPU. The [run manifest](results/dev_mlx_v3/run_manifest.json) records the source commit, model revision, and input hashes. The [report](results/dev_mlx_v3/report.md) and [150 predictions](results/dev_mlx_v3/predictions.csv) are available for review; all 150 output records parsed successfully.

| Development metric | v2 (historical) | v3 (this run) |
| --- | ---: | ---: |
| Overall F1 | 0.9385 | 0.9508 |
| English F1 | 1.0000 | 0.9836 |
| Mandarin Chinese F1 | 0.8814 | 0.9508 |
| Spanish F1 | 0.9333 | 0.9180 |
| Overall FPR | 8.33% | 10.00% |
| Overall FNR | 6.67% | 3.33% |
| Human-review rate | 1.33% | 0.00% |

V3 is the recommended candidate for the held-out evaluation. It improved Mandarin Chinese F1 and overall recall, with one additional error each in English and Spanish and a higher overall false-positive rate. The v2 comparison uses the recorded historical aggregate because the original v2 predictions are unavailable. The held-out evaluation is still pending; this section reports development results only.

---

## 3. Remaining Gaps & Next Steps (Action Plan)

### Step A: v3 Development Evaluation (Completed)
Remaining 11 `dev_v2` errors (`es`: 4, `zh`: 7, `en`: 0) point to 3 clean, generalizable fixes for `prompts/v3_context_aware.txt`:
1. **Hard Stance-to-Label Consistency Rule:** Explicitly state that ONLY `speaker_stance == "endorsing_hostility"` maps to `"hateful"`; `condemning_or_quoting`, `negating_hate`, `non_targeted_profanity`, and `neutral_or_positive` MUST map to `"non-hateful"`. (Fixes cases where the explanation correctly identified negation/condemnation yet still output `"hateful"`.)
2. **Explicit Protected-Group Scope for Nationality / Foreigners:** Clarify that nationality/origin groups (including foreigners/immigrants) are protected groups, and expressing strong disgust, intolerance, or refusal of contact toward them is `"hateful"`.
3. **English-Only JSON Explanations:** Enforce that all JSON explanation fields are written in English (2/10 sampled `zh` outputs drifted into Chinese, lowering cross-cultural interpretability for non-Chinese moderators).
4. **Optional `safeguards.py` Consistency Check:** Consider checking whether `speaker_stance` contradicts `label` and routing contradictory outputs to `refer_for_human_review` (or enforcing consistency).

**How to reproduce `dev_v3`:**
```bash
# On GPU server (transformers 4-bit):
uv run python scripts/run_eval.py \
  --dataset data/mhc_dev_150.csv \
  --backend transformers \
  --model Qwen/Qwen2.5-7B-Instruct \
  --modes context_aware \
  --prompt-file prompts/v3_context_aware.txt \
  --output-dir results/dev_v3

# Or on Apple Silicon Mac (mlx):
uv run python scripts/run_eval.py \
  --dataset data/mhc_dev_150.csv \
  --backend mlx \
  --model mlx-community/Qwen2.5-7B-Instruct-4bit \
  --modes context_aware \
  --prompt-file prompts/v3_context_aware.txt \
  --output-dir results/dev_v3

# Export review packet for in-context AI judging:
uv run python scripts/export_review_packet.py \
  --predictions results/dev_v3/predictions.csv \
  --mode context_aware
```

### Step B: Final Held-Out Evaluation on `data/mhc_eval_300.csv` (Run ONCE)
Once `v2` or `v3` is locked as the final prompt, run **both** `direct` (baseline) and `context_aware` (final prompt) on the untouched 300-case test set:
```bash
uv run python scripts/run_eval.py \
  --dataset data/mhc_eval_300.csv \
  --backend transformers \
  --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file prompts/v3_context_aware.txt \
  --output-dir results/final_test_300
```
*(Use `--backend openai_compat --base-url http://localhost:8000/v1` if running via local vLLM on the server, or `--backend mlx --model mlx-community/Qwen2.5-7B-Instruct-4bit` on Mac.)*

Then:
- Export review packets for both `direct` and `context_aware` on `results/final_test_300/predictions.csv`.
- Run in-context LLM-as-a-Judge scoring on the 30 stratified test explanations, plus a **human spot-check (20–30 cases by Linxi & Hongyi)** to validate judge agreement for the report.

### Step C: Gradio In-Class Demo Polish
- Launch `app.py` with the locked final prompt (`--prompt-file prompts/v3_context_aware.txt`) and preload the model before class.
- Verify the **Side-by-Side Comparison tab** (`Direct Baseline` vs. `Context-Aware`) on live examples (counterspeech, negation, Mandarin homophone/pinyin obfuscation, unsupported language safeguard).

### Step D: Final Report & Presentation Deliverables
- **Ablation Table:** `v0` (Direct) vs. `v1` (Label-first Context-Aware) vs. `v2`/`v3` (Reasoning-First Context-Aware) on `dev`, plus final `Direct` vs. `Final` on the 300-case held-out test set.
- **Fairness Disaggregation:** Per-language (`en`, `zh`, `es`), per-target-group (`target_ident`), and per-scenario (1–10) metrics + `f1_by_language.png` & `fpr_fnr_by_language.png`.
- **Handoff Trade-Off & Ethical Discussion:** Report human-review referral rates, explanation quality Rubric scores, and limitations of MHC as a functional diagnostic benchmark.

---

## 4. Quick Setup for Teammates

```bash
git pull origin main
uv sync --extra dev          # Core + tests
uv sync --extra cuda         # On CUDA GPU server (transformers + bitsandbytes)
# OR:
uv sync --extra mlx          # On Apple Silicon Mac
uv run pytest -v             # Should pass 7/7
```
