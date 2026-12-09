# Cross-Cultural Hate Speech Detection: A Multilingual Content Moderation Assistant

**WOC 224 Project** — Linxi Ju, Hongyi Qian

> **Collaborators & AI Assistants:** See [PROJECT_STATUS.md](PROJECT_STATUS.md) for experimental progress, locked constraints, and next steps. See the [v3 development report](results/dev_mlx_v3/report.md) for the latest run.

A local-first, context-aware multilingual content moderation assistant powered by **Qwen2.5-7B-Instruct** (4-bit quantized, with support for smaller Qwen2.5 instruct fallbacks), evaluated on **HateCheck / Multilingual HateCheck (MHC)** across **English (`en`)**, **Mandarin Chinese (`zh`)**, and **Spanish (`es`)**.

The [presentation and live demo walkthrough](docs/presentation/README.md) cover the latest classroom examples. The [v3 evaluation notes](docs/evaluation_notes.md) document sampling, the development confusion matrix, per-language metrics, and the checked limitations of human-review routing.

## Architecture (5-Step Pipeline)

1. **Input Processing (`src/moderation_assistant/language.py`)**: Validates input length, checks for possible PII (without storing user text), and identifies language.
2. **Context-Aware Prompt Construction (`src/moderation_assistant/prompts.py`)**: Compares a **Direct Baseline** prompt against a **Context-Aware Structured** prompt that explicitly separates targeted hostility from negation, quotation, counterspeech, neutral identity references, non-targeted profanity, and spelling variations.
3. **Local Model Inference (`src/moderation_assistant/backends.py`)**: Pluggable local backends for GPU servers and local machines:
   - `transformers`: Direct local 4-bit quantization via `bitsandbytes` (`Qwen/Qwen2.5-7B-Instruct`)
   - `openai_compat`: Local server via `vLLM` or `Ollama` (fastest for 300-case batch evaluation)
   - `mlx`: Apple Silicon native 4-bit inference via `mlx-lm`
   - `mock`: Deterministic offline backend for unit testing and UI smoke checks
4. **Output Validation & Safeguards (`src/moderation_assistant/safeguards.py`)**: Enforces structured JSON output; automatically routes unsupported languages, malformed outputs, high ambiguity, or low-confidence cases to **`Refer for Human Review`**.
5. **User-Facing Interface (`app.py`)**: Gradio web UI displaying the predicted label, linguistic/cultural explanation, contextual ambiguity note, ethical disclaimer, and a side-by-side **Direct vs. Context-Aware** comparison tab for live demos.

## Quick Start

### 0. One-Command GPU Server Deployment (24/7 Shared UI for Teammates)

Run inside `tmux` on your GPU server so closing your laptop / SSH never stops the website:

```bash
git clone https://github.com/anakinju/woc224-multilingual-moderation.git
cd woc224-multilingual-moderation

# Start a persistent tmux session
tmux new -s moderation

# Launch 4-bit Qwen2.5-7B-Instruct with a public HTTPS Gradio link (--share)
bash scripts/start_server.sh
```

- Detach from `tmux` without stopping the server: press `Ctrl+B`, then `D`.
- Reattach later to check logs or pull new prompts: `tmux attach -t moderation`.
- **Collaborating on Prompts (`prompts/*.txt`)**:
  1. Either teammate edits/creates a new version file (e.g. `prompts/v4_context_aware.txt`) and runs `git add prompts/ && git commit -m "Add v4 prompt" && git push`.
  2. On the server (`tmux attach -t moderation`), press `Ctrl+C`, run `git pull && bash scripts/start_server.sh` — the UI automatically loads the highest-versioned prompt!

### 1. Local Installation (Mac / Windows / Linux)

```bash
# Base dependencies (dataset prep, evaluation, Gradio UI, OpenAI-compatible local server client)
uv sync

# On a CUDA GPU server (for direct 4-bit transformers inference):
uv sync --extra cuda

# On Apple Silicon Mac (optional local MLX inference):
uv sync --extra mlx

# For development / unit tests:
uv sync --extra dev
```

### 2. Datasets (Strict Dev / Test Split)

- `data/mhc_dev_150.csv` (**150 cases**, 50 per language): Used for prompt engineering iteration (`v1 -> v2 -> v3`). Strictly disjoint from the test set on both `mhc_case_id` and `templ_id`.
- `data/mhc_eval_300.csv` (**300 cases**, 100 per language): Held-out final evaluation set across all 10 MHC scenarios. Run only after locking the final prompt.

### 3. Prompt Engineering & Zero-API In-Context LLM Judge Loop

```bash
# Run v1 on the dev set (Direct Baseline + Context-Aware v1)
uv run python scripts/run_eval.py \
  --dataset data/mhc_dev_150.csv \
  --backend transformers \
  --model Qwen/Qwen2.5-7B-Instruct \
  --prompt-file prompts/v1_context_aware.txt \
  --output-dir results/dev_v1

# Export compact review packet for in-context LLM-as-a-Judge & prompt reflection
uv run python scripts/export_review_packet.py \
  --predictions results/dev_v1/predictions.csv \
  --mode context_aware

# After updating prompts/v2_context_aware.txt, test ONLY the new context_aware prompt on dev:
uv run python scripts/run_eval.py \
  --dataset data/mhc_dev_150.csv \
  --backend transformers \
  --model Qwen/Qwen2.5-7B-Instruct \
  --modes context_aware \
  --prompt-file prompts/v2_context_aware.txt \
  --output-dir results/dev_v2
```

### 4. Final Held-Out Evaluation (Server)

#### Option A: Direct 4-bit Hugging Face `transformers` on GPU Server
```bash
uv run python scripts/run_eval.py \
  --dataset data/mhc_eval_300.csv \
  --backend transformers \
  --model Qwen/Qwen2.5-7B-Instruct \
  --load-in-4bit \
  --output-dir results/qwen25_7b_4bit
```

#### Option B: Local `vLLM` Server (Fastest for Batch Eval + Demo)
Start vLLM locally on the GPU server:
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --quantization bitsandbytes --load-format bitsandbytes --port 8000
```
Then run evaluation against the local server (no external API):
```bash
uv run python scripts/run_eval.py \
  --dataset data/mhc_eval_300.csv \
  --backend openai_compat \
  --model Qwen/Qwen2.5-7B-Instruct \
  --base-url http://localhost:8000/v1 \
  --output-dir results/qwen25_7b_vllm
```

#### Option C: Smaller Fallback Model
```bash
uv run python scripts/run_eval.py \
  --dataset data/mhc_eval_300.csv \
  --backend transformers \
  --model Qwen/Qwen2.5-3B-Instruct \
  --load-in-4bit \
  --output-dir results/qwen25_3b_4bit
```

### 4. Launch the Gradio Demo

The default workspace is designed for moderators. The **Review comment** tab uses the selected context-aware prompt, **Compare prompts** runs the baseline alongside it, and **Evaluation results** shows the benchmark report. Use `--show-settings` with a localhost session when you need model switching or technical diagnostics.

The app loads locally hosted model weights on demand and releases them after each review or comparison. On a localhost session, turn on **Preload model** to keep weights ready during a demo, then turn it off to release them. Separately hosted backends manage their own memory.

```bash
# With GPU server 4-bit transformers:
uv run python app.py --backend transformers --model Qwen/Qwen2.5-7B-Instruct --load-in-4bit

# Or connecting to local vLLM / Ollama on the server:
uv run python app.py --backend openai_compat --model Qwen/Qwen2.5-7B-Instruct --base-url http://localhost:8000/v1

# Or UI smoke test without loading model weights:
uv run python app.py --backend mock
```

## Ethical & Privacy Design
- **Decision-support only**: Never deletes posts, suspends accounts, or enforces penalties.
- **Privacy by default**: Local inference only; user submissions are not logged or persisted.
- **Fairness transparency**: Reports disaggregated F1, Precision, Recall, FPR, FNR, and human-review handoff rate by language (`en`, `zh`, `es`), target identity group, and functional scenario.
