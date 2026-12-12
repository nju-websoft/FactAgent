#!/bin/bash
# Start a single FastAPI retriever server with the Wiki-18 FAISS index sharded across GPUs.
#
# Required environment variables:
#   RETRIEVER_MODEL_PATH (or E5_MODEL_PATH) : Path to E5-base-v2 encoder
#   RETRIEVER_INDEX_PATH                    : Path to e5_Flat.index (Wiki-18 FAISS index)
#   RETRIEVER_CORPUS_PATH                   : Path to wiki-18.jsonl corpus

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
PORT="${PORT:-8085}"
HOST="${HOST:-0.0.0.0}"
RETRIEVER_MODEL_PATH="${RETRIEVER_MODEL_PATH:-${E5_MODEL_PATH:-}}"
RETRIEVER_INDEX_PATH="${RETRIEVER_INDEX_PATH:-}"
RETRIEVER_CORPUS_PATH="${RETRIEVER_CORPUS_PATH:-}"

RETRIEVER_SCRIPT="$REPO_ROOT/environment/retriever_server.py"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/logs/retriever}"
LOG_FILE="$LOG_DIR/retriever_sharded.log"

if [ ! -f "$RETRIEVER_SCRIPT" ]; then
  echo "[ERROR] Retriever script not found: $RETRIEVER_SCRIPT"
  exit 1
fi

if [ -z "$RETRIEVER_MODEL_PATH" ] || [ -z "$RETRIEVER_INDEX_PATH" ] || [ -z "$RETRIEVER_CORPUS_PATH" ]; then
  echo "[ERROR] Missing required retriever paths."
  echo "Please export:"
  echo "  export RETRIEVER_MODEL_PATH=/path/to/e5-base-v2"
  echo "  export RETRIEVER_INDEX_PATH=/path/to/e5_Flat.index"
  echo "  export RETRIEVER_CORPUS_PATH=/path/to/wiki-18.jsonl"
  exit 1
fi

mkdir -p "$LOG_DIR"

cleanup() {
  echo ""
  echo ">>> Stopping sharded retriever server..."
  pkill -f "retriever_server.py.*--port.*$PORT" || true
  sleep 2
  echo ">>> Sharded retriever server stopped."
  exit 0
}
trap cleanup SIGINT SIGTERM

# Guard OpenBLAS/OpenMP thread counts on high-core-count CPUs (e.g., 128-192 cores)
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-32}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-32}"
export FAISS_THREADS="${FAISS_THREADS:-32}"

# Enable multi-GPU FAISS sharding and dynamic micro-batching
export FAISS_USE_SHARDING="${FAISS_USE_SHARDING:-true}"
export RETRIEVER_DYNAMIC_BATCH="${RETRIEVER_DYNAMIC_BATCH:-1}"
export RETRIEVER_DYNAMIC_MAX_BATCH_QUERIES="${RETRIEVER_DYNAMIC_MAX_BATCH_QUERIES:-128}"
export RETRIEVER_DYNAMIC_BATCH_TIMEOUT_MS="${RETRIEVER_DYNAMIC_BATCH_TIMEOUT_MS:-15}"
export RETRIEVER_DYNAMIC_MAX_INFLIGHT="${RETRIEVER_DYNAMIC_MAX_INFLIGHT:-1}"
export RETRIEVER_DYNAMIC_RUN_TIMEOUT_S="${RETRIEVER_DYNAMIC_RUN_TIMEOUT_S:-180}"
export RETRIEVER_EXIT_ON_TIMEOUT="${RETRIEVER_EXIT_ON_TIMEOUT:-1}"
export RETRIEVER_EXIT_ON_TIMEOUT_STREAK="${RETRIEVER_EXIT_ON_TIMEOUT_STREAK:-3}"
export RETRIEVER_MAX_CONCURRENT_JOBS="${RETRIEVER_MAX_CONCURRENT_JOBS:-1}"
export RETRIEVER_JOB_ACQUIRE_TIMEOUT_S="${RETRIEVER_JOB_ACQUIRE_TIMEOUT_S:-1.0}"

echo "=========================================="
echo "Starting FactAgent Sharded Retriever Server"
echo "=========================================="
echo "Host:   $HOST:$PORT"
echo "GPUs:   $CUDA_VISIBLE_DEVICES"
echo "Model:  $RETRIEVER_MODEL_PATH"
echo "Index:  $RETRIEVER_INDEX_PATH"
echo "Corpus: $RETRIEVER_CORPUS_PATH"
echo "Log:    $LOG_FILE"
echo "=========================================="

AUTO_RESTART="${AUTO_RESTART:-1}"
while true; do
  python3 "$RETRIEVER_SCRIPT" \
    --port "$PORT" \
    --host "$HOST" \
    --gpu-id "$CUDA_VISIBLE_DEVICES" \
    --model-path "$RETRIEVER_MODEL_PATH" \
    --index-path "$RETRIEVER_INDEX_PATH" \
    --corpus-path "$RETRIEVER_CORPUS_PATH" \
    2>&1 | tee -a "$LOG_FILE"
  exit_code=${PIPESTATUS[0]}
  if [ "$AUTO_RESTART" != "1" ]; then
    exit "$exit_code"
  fi
  echo ">>> Retriever exited (code=$exit_code). Restarting in 3s..." | tee -a "$LOG_FILE"
  sleep 3
done
