#!/bin/bash
# Main RL Training Script for FactAgent (GRPO + Dense Process Supervision via Fact Utility Estimation).
#
# Default hyperparameters strictly match Paper Section 5.1 & Appendix B.1 (Table 3):
#   - Backbone: Qwen2.5-7B-Instruct (or Qwen2.5-3B-Instruct)
#   - Learning rate: 1e-5, Global steps: 500, Batch size: 128, Rollouts (G): 6, Temp: 0.7
#   - KL coef: 0.001, Clip ratio: 0.2, Max rounds: 8
#   - Clustering: Two-stage semantic clustering with E5-base (threshold=0.95)
#   - Bayesian smoothing epsilon: 0.5, Attribution alpha: 0.2, Process weight Omega: 0.5
#   - Penalties: Parse error = -0.1, Duplicate search = -0.01

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$REPO_ROOT"

# Optional virtualenv activation
VENV_PATH="${VENV_PATH:-}"
if [ -n "$VENV_PATH" ] && [ -f "$VENV_PATH" ]; then
  # shellcheck disable=SC1090
  source "$VENV_PATH"
fi

# === Paths (override via environment variables) ===
MODEL_PATH="${MODEL_PATH:-}"
E5_MODEL_PATH="${E5_MODEL_PATH:-}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/hotpotqa_nq_parquet}"
TRAIN_FILES="${TRAIN_FILES:-$DATA_DIR/train.parquet}"
VAL_FILES="${VAL_FILES:-$DATA_DIR/test.parquet}"
EXP_NAME="${EXP_NAME:-factagent_qwen2.5_7b_grpo}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$REPO_ROOT/checkpoints/$EXP_NAME}"
REWARD_FUNC_PATH="$REPO_ROOT/environment/reward_utils.py"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/logs}"
mkdir -p "$LOG_DIR"

if [ -z "$MODEL_PATH" ]; then
  echo "[ERROR] Please set MODEL_PATH=/path/to/Qwen2.5-7B-Instruct (or Qwen2.5-3B-Instruct)"
  exit 1
fi

# === Retriever settings ===
RETRIEVER_HOST="${RETRIEVER_HOST:-127.0.0.1}"
RETRIEVER_PORT="${RETRIEVER_PORT:-8085}"
RETRIEVER_WAIT_SECS="${RETRIEVER_WAIT_SECS:-1200}"

# === Hardware & Logging ===
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
N_GPUS_PER_NODE="${N_GPUS_PER_NODE:-8}"

# Prevent OpenBLAS thread-pool exhaustion on high-core-count machines
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-32}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-32}"

# Auto-detect flash_attn; fall back cleanly to SDPA if unavailable
if [ -z "${ATTN_IMPLEMENTATION:-}" ]; then
  if python3 -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('flash_attn') else 1)" 2>/dev/null; then
    ATTN_IMPLEMENTATION="flash_attention_2"
    USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-True}"
  else
    echo "[WARN] flash_attn not installed; falling back to attn_implementation=sdpa and use_remove_padding=False."
    ATTN_IMPLEMENTATION="sdpa"
    USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-False}"
  fi
else
  USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-True}"
fi

if [ -n "${WANDB_API_KEY:-}" ]; then
  export WANDB_MODE="${WANDB_MODE:-online}"
  export WANDB_PROJECT="${WANDB_PROJECT:-factagent}"
  export WANDB_NAME="${WANDB_NAME:-$EXP_NAME}"
  LOGGER_CFG="['console','wandb','file']"
else
  export WANDB_MODE="disabled"
  LOGGER_CFG="['console','file']"
fi

# === Method Hyperparameters (Paper Table 3 defaults) ===
OMEGA="${OMEGA:-0.5}"                                  # Aggregation weight \Omega
ALPHA="${ALPHA:-0.2}"                                  # Search-Assert credit attribution \alpha
WINRATE_EPS="${WINRATE_EPS:-0.5}"                      # Beta prior smoothing \epsilon
PARSE_ERROR_PENALTY="${PARSE_ERROR_PENALTY:--0.1}"     # Format/parse error penalty
DUP_SEARCH_PENALTY="${DUP_SEARCH_PENALTY:--0.01}"      # Duplicate search penalty
CLUSTER_SIM_THRESHOLD="${CLUSTER_SIM_THRESHOLD:-0.95}" # Semantic clustering threshold \sigma_sim
ENFORCE_NONEMPTY_FACT_STORE="${ENFORCE_NONEMPTY_FACT_STORE:-false}"

# Optional resume
RESUME_STEP="${RESUME_STEP:-}"
RESUME_ARGS=(trainer.resume_mode=disabled trainer.resume_from_path=null)
if [ -n "$RESUME_STEP" ]; then
  RESUME_PATH="$CHECKPOINT_DIR/global_step_${RESUME_STEP}"
  if [ ! -d "$RESUME_PATH" ]; then
    echo "[ERROR] Resume checkpoint not found: $RESUME_PATH"
    exit 1
  fi
  RESUME_ARGS=(trainer.resume_mode=resume_path trainer.resume_from_path="$RESUME_PATH")
fi

# === Retriever readiness check ===
retriever_is_up() {
  python3 - <<PY
import socket, sys
s = socket.socket()
s.settimeout(1.0)
try:
    s.connect(("$RETRIEVER_HOST", int("$RETRIEVER_PORT")))
except Exception:
    sys.exit(1)
finally:
    s.close()
sys.exit(0)
PY
}

wait_for_retriever() {
  local deadline=$((SECONDS + RETRIEVER_WAIT_SECS))
  echo ">>> Waiting for retriever at ${RETRIEVER_HOST}:${RETRIEVER_PORT} (timeout=${RETRIEVER_WAIT_SECS}s)..."
  while ! retriever_is_up; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "[ERROR] Retriever at ${RETRIEVER_HOST}:${RETRIEVER_PORT} did not become ready in time."
      echo "Start it first via: bash scripts/start_sharded_retriever.sh"
      return 1
    fi
    sleep 5
  done
  echo ">>> Retriever is ready."
}

# Optional tmux mode: set USE_TMUX=1 to auto-launch retriever + training in one tmux session
USE_TMUX="${USE_TMUX:-0}"
SAFE_EXP_NAME="${EXP_NAME//./_}"
TMUX_SESSION="${TMUX_SESSION:-factagent_${SAFE_EXP_NAME}}"
if [ "$USE_TMUX" = "1" ] && [ -z "${TMUX:-}" ]; then
  VENV_CMD="true"
  if [ -n "$VENV_PATH" ] && [ -f "$VENV_PATH" ]; then
    VENV_CMD="source \"$VENV_PATH\""
  fi
  tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
  tmux new-session -d -s "$TMUX_SESSION" -n retriever
  tmux send-keys -t "$TMUX_SESSION:retriever" "cd \"$REPO_ROOT\" && $VENV_CMD && bash scripts/start_sharded_retriever.sh" C-m
  tmux new-window -t "$TMUX_SESSION" -n train
  tmux send-keys -t "$TMUX_SESSION:train" "cd \"$REPO_ROOT\" && $VENV_CMD && (USE_TMUX=0 bash scripts/train_grpo.sh; ec=\$?; tmux wait-for -S train_done; exit \$ec)" C-m
  echo ">>> Started tmux session: $TMUX_SESSION (attach with: tmux attach -t $TMUX_SESSION)"
  tmux wait-for train_done
  tmux send-keys -t "$TMUX_SESSION:retriever" C-c
  sleep 3
  tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
  exit 0
fi

echo "=========================================="
echo "FactAgent GRPO Training Configuration"
echo "=========================================="
echo "Model:       $MODEL_PATH"
echo "E5 Encoder:  ${E5_MODEL_PATH:-<not set>}"
echo "Data:        $TRAIN_FILES"
echo "GPUs:        $N_GPUS_PER_NODE ($CUDA_VISIBLE_DEVICES)"
echo "Experiment:  $EXP_NAME"
echo "Checkpoints: $CHECKPOINT_DIR"
echo "Hyperparams: Omega=$OMEGA, Alpha=$ALPHA, Eps=$WINRATE_EPS"
echo "=========================================="

ray stop --force || true
wait_for_retriever

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.gamma=1 \
    algorithm.norm_adv_by_std_in_grpo=False \
    \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$VAL_FILES" \
    data.train_batch_size=128 \
    data.val_batch_size=256 \
    data.max_prompt_length=6144 \
    data.max_response_length=768 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.shuffle=True \
    \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    ++actor_rollout_ref.model.local_path="$MODEL_PATH" \
    ++actor_rollout_ref.model.tokenizer="$MODEL_PATH" \
    ++actor_rollout_ref.model.override_config.attn_implementation="$ATTN_IMPLEMENTATION" \
    actor_rollout_ref.model.use_remove_padding="$USE_REMOVE_PADDING" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    \
    actor_rollout_ref.actor.optim.lr=1e-5 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=96 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=12 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
    \
    actor_rollout_ref.rollout.name=fact_store \
    actor_rollout_ref.rollout.mode=sync \
    actor_rollout_ref.rollout.n=6 \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.prompt_length=6144 \
    actor_rollout_ref.rollout.response_length=768 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_retriever_base_port="$RETRIEVER_PORT" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_retriever_host="$RETRIEVER_HOST" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_use_parallel_retrievers=False \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_retriever_timeout_connect_s=5 \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_retriever_timeout_read_s=180 \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_retriever_max_retries=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.pipeline_model_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=48 \
    \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=48 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16 \
    actor_rollout_ref.actor.checkpoint.load_contents='[model]' \
    \
    trainer.logger="$LOGGER_CFG" \
    trainer.project_name="$EXP_NAME" \
    trainer.experiment_name="$EXP_NAME" \
    trainer.n_gpus_per_node="$N_GPUS_PER_NODE" \
    trainer.nnodes=1 \
    trainer.val_before_train=false \
    trainer.save_freq=20 \
    trainer.test_freq=50 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=500 \
    trainer.default_local_dir="$CHECKPOINT_DIR" \
    trainer.default_hdfs_dir=null \
    trainer.rollout_data_dir="$CHECKPOINT_DIR/rollout_data" \
    reward_model.reward_manager=precomputed \
    custom_reward_function.path="$REWARD_FUNC_PATH" \
    custom_reward_function.name=precomputed_reward_fn \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_max_rounds=8 \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_agent_max_steps=8 \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_scheme6_omega="$OMEGA" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_scheme6_parse_error_proc_adv="$PARSE_ERROR_PENALTY" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_scheme6_assert_to_search_ratio="$ALPHA" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_scheme6_winrate_eps="$WINRATE_EPS" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_scheme6_dup_search_penalty="$DUP_SEARCH_PENALTY" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_scheme6_success_threshold=1.0 \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_cluster_sim_threshold="$CLUSTER_SIM_THRESHOLD" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_reward_encoder_path="$E5_MODEL_PATH" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_enforce_nonempty_fact_store="$ENFORCE_NONEMPTY_FACT_STORE" \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_retriever_batch_size=32 \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_max_total_samples=4096 \
    ++actor_rollout_ref.rollout.engine_kwargs.fact_store_trace_dir="$CHECKPOINT_DIR/traces" \
    "${RESUME_ARGS[@]}" \
    2>&1 | tee "$LOG_DIR/${EXP_NAME}.log"

echo ""
echo "Training completed. Log: $LOG_DIR/${EXP_NAME}.log"
echo "Checkpoints saved to: $CHECKPOINT_DIR"
