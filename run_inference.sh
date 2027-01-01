#!/usr/bin/env bash
# LLM4Gait-B Multi-Task Inference and Evaluation Script
# Usage:
#   bash run_inference.sh [CKPT_PATH] [BENCHMARK_DIR] [SPLIT] [OUT_JSON] [TASKS]

set -euo pipefail

CKPT_PATH="${1:-./weights/llm4gait.safetensors}"
BENCHMARK_DIR="${2:-/path/to/downstream}"
SPLIT="${3:-test}"
OUT_JSON="${4:-./runs/llm4gait/test_metrics.json}"
TASKS="${5:-}"

if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "Weight file not found locally at ${CKPT_PATH}; downloading LLM4Gait-B weights from HuggingFace..."
  mkdir -p "$(dirname "${CKPT_PATH}")"
  python -c "
import shutil
from huggingface_hub import hf_hub_download
src = hf_hub_download('wagsffg/LLM4Gait-B', 'llm4gait.safetensors')
shutil.copy2(src, '${CKPT_PATH}')
"
fi

EXTRA_ARGS=()
if [[ -n "${TASKS}" ]]; then
  EXTRA_ARGS+=(--tasks "${TASKS}")
fi

python evaluate_multitask.py --ckpt_path "${CKPT_PATH}" --benchmark_dir "${BENCHMARK_DIR}" \
  --split "${SPLIT}" --out_json "${OUT_JSON}" --eval_batch_size 64 "${EXTRA_ARGS[@]}"
