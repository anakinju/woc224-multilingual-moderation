#!/usr/bin/env bash
# One-command GPU server launcher for the Multilingual Content Moderation Assistant.
# Usage:
#   bash scripts/start_server.sh              # Default: transformers 4-bit + public --share link
#   PORT=7860 SHARE=0 bash scripts/start_server.sh   # Local/direct IP port only (no Gradio tunnel)
#   BACKEND=openai_compat BASE_URL=http://localhost:8000/v1 bash scripts/start_server.sh  # Use local vLLM

set -euo pipefail

BACKEND="${BACKEND:-transformers}"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-7860}"
SHARE="${SHARE:-1}"
BASE_URL="${BASE_URL:-http://localhost:8000/v1}"

echo "==> Syncing dependencies for backend: ${BACKEND}"
if [[ "${BACKEND}" == "transformers" ]]; then
  uv sync --extra cuda
else
  uv sync
fi

ARGS=(
  --backend "${BACKEND}"
  --model "${MODEL}"
  --host "${HOST}"
  --port "${PORT}"
)

if [[ "${BACKEND}" == "openai_compat" || "${BACKEND}" == "vllm" || "${BACKEND}" == "ollama" ]]; then
  ARGS+=(--base-url "${BASE_URL}")
fi

if [[ "${SHARE}" == "1" ]]; then
  ARGS+=(--share)
fi

echo "==> Launching Gradio UI on ${HOST}:${PORT} (share=${SHARE}) ..."
exec uv run python app.py "${ARGS[@]}"
