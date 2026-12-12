#!/bin/bash
# Evaluate a trained FactAgent model across all 7 QA benchmarks (Paper Table 1).
# Benchmarks:
#   Single-Hop: nq (3,610), triviaqa (11,313), popqa (14,267)
#   Multi-Hop:  hotpotqa (7,405), 2wikimultihopqa (12,576), musique (2,417), bamboogle (125)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT"

# Required paths (override via environment variables)
FLASHRAG_DATA_DIR="${FLASHRAG_DATA_DIR:-}"
MODEL_PATH="${MODEL_PATH:-}"
VERL_CKPT_DIR="${VERL_CKPT_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/results/eval_all}"

# Retriever & vLLM settings (Paper Appendix B.1: evaluation on 4x A100 GPUs)
RETRIEVER_URL="${RETRIEVER_URL:-http://127.0.0.1:8085/search}"
TP="${TP:-4}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.8}"
DATASETS="${DATASETS:-nq,triviaqa,popqa,hotpotqa,2wikimultihopqa,musique,bamboogle}"

if [ -z "$FLASHRAG_DATA_DIR" ]; then
  echo "[ERROR] Please set FLASHRAG_DATA_DIR=/path/to/FlashRAG_datasets"
  exit 1
fi

MODEL_ARGS=()
if [ -n "$VERL_CKPT_DIR" ]; then
  MODEL_ARGS+=(--verl_ckpt_dir "$VERL_CKPT_DIR")
elif [ -n "$MODEL_PATH" ]; then
  MODEL_ARGS+=(--model_path "$MODEL_PATH")
else
  echo "[ERROR] Please set either MODEL_PATH or VERL_CKPT_DIR"
  exit 1
fi

python3 "$REPO_ROOT/scripts/evaluate.py" \
  --datasets "$DATASETS" \
  --local_data_path "$FLASHRAG_DATA_DIR" \
  --retriever_url "$RETRIEVER_URL" \
  --tp "$TP" \
  --gpu_mem_util "$GPU_MEM_UTIL" \
  --max_rounds 8 \
  --agent_max_steps 8 \
  --output_dir "$OUTPUT_DIR" \
  "${MODEL_ARGS[@]}"
