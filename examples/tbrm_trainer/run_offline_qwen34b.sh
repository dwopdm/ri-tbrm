#!/usr/bin/env bash
# TBRM offline algorithm | BRM loss on a fixed dataset | Qwen3-4B | 8x H100
#
# Offline member of the Qwen3-4B controlled comparison
# (run_brm_qwen34b.sh / run_tbrm_qwen34b.sh / run_reval_qwen34b.sh /
# run_grpo_qwen34b.sh): every training hyperparameter matches
# run_brm_qwen34b.sh, and the only change is the data source —
#   * run_brm_qwen34b.sh: on-policy rollout each step + BRM loss
#   * THIS script:        fixed offline responses replayed + BRM loss
# so the comparison isolates on-policy vs off-policy.
#
# k=4 variant: the reference policy samples 4 responses per prompt ONCE, the
# responses are persisted (only non-truncated, length >= 20 samples; a prompt is
# re-sampled until it has k VALID answers), and training replays those fixed
# responses with the BRM loss. There is no on-policy rollout during training.
#
# Training volume is aligned 1:1 with examples/tbrm_trainer/run_brm_qwen34b.sh:
#   data.train_batch_size=32 prompts/step * rollout.n=4 = 128 trajectories/step
#   actor.ppo_mini_batch_size=32 * n=4 = 128 (one full-batch update per step)
#   ppo_micro_batch_size_per_gpu=16, log_prob_micro_batch_size_per_gpu=16
#   actor.ppo_max_token_len_per_gpu=24000, log_prob_max_token_len_per_gpu=24000
#   max_prompt_length=1024, max_response_length=20480, vllm_max_num_batched_tokens=24000
#   lr=1e-6, beta=0.002, n=4, val n=1 @ T=0.6, save/test every 20 steps, 400 steps
#
# Two-stage flow: run this script directly (it precomputes the offline responses
# on first launch, then trains), or precompute first with
#   OFFLINE_DATA_FILE=<path>.k4... examples/tbrm_trainer/run_ref_precompute_qwen34b.sh
# and then run this script.

set -xeuo pipefail

# ---- user-adjustable ----
# DEVICE is auto-detected by probing torch_npu; override only for special cases.
DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
INFER_BACKEND=${INFER_BACKEND:-vllm}
MODEL_PATH=${MODEL_PATH:-/workspace/models/Qwen3-4B}   # local Qwen3-4B weights (offline)
TRAIN_FILE=${TRAIN_FILE:-/workspace/1/examples/tbrm_trainer/train_qwen34b_4.parquet}   # BytedTsinghua-SIA/DAPO-Math-17k
TEST_FILE=${TEST_FILE:-/workspace/test.parquet}      # BytedTsinghua-SIA/AIME-2024 (verl format)
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

# Offline dataset: k=4 responses per prompt. Use a distinct sidecar from the
# on-policy runs so the two datasets do not clobber each other.
REF_INFER_K=${REF_INFER_K:-4}
OFFLINE_DATA_FILE=${OFFLINE_DATA_FILE:-${TRAIN_FILE}.k4.tbrm_offline_responses.pt}
REF_SIMPLE_REWARD=${REF_SIMPLE_REWARD:-True}
REF_INFER_BACKEND=${REF_INFER_BACKEND:-rollout}
# Data quality filter: truncated responses and immediate-EOS stubs shorter than
# OFFLINE_MIN_RESPONSE_LENGTH are excluded from tbrm_ref_reward_mean and from
# offline training; each prompt is re-sampled until it has k VALID answers, up to
# k * OFFLINE_MAX_ATTEMPT_FACTOR samples.
OFFLINE_MIN_RESPONSE_LENGTH=${OFFLINE_MIN_RESPONSE_LENGTH:-20}
OFFLINE_MAX_ATTEMPT_FACTOR=${OFFLINE_MAX_ATTEMPT_FACTOR:-10}
# Cache the reference log-probs of the stored responses (from the rollout engine
# when REF_INFER_BACKEND=rollout, else backfilled with the ref FSDP worker) into
# the response sidecar. Once complete, training reads ref_log_prob from the
# sidecar and does NOT build/load the reference worker.
OFFLINE_SAVE_REF_LOGPROBS=${OFFLINE_SAVE_REF_LOGPROBS:-True}

# ---- training batch sizes (aligned with run_brm_qwen34b.sh) ----
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-16}
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-16}
REF_GEN_MICRO_BATCH_SIZE=${REF_GEN_MICRO_BATCH_SIZE:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-20480}
# Token budgets: dynamic PPO batching requires max_token_len >= prompt+response
# (21504 = 1024 + 20480). 24000 fits exactly one full-length sample (same
# tuning as the TBRM/BRM/REVAL qwen34b runs).
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-24000}
LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-24000}
VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS:-24000}

ACTOR_LR=${ACTOR_LR:-1e-6}
BETA=${BETA:-0.002}          # KL coefficient (metric only, not part of the BRM loss)
REF_INFER_OVERWRITE=${REF_INFER_OVERWRITE:-False}

# n == k: each prompt replays all 4 stored responses per epoch.
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}
ROLLOUT_N=${ROLLOUT_N:-${REF_INFER_K}}
VAL_MAX_TOKENS=${VAL_MAX_TOKENS:-32768}

PROJECT_NAME=${PROJECT_NAME:-TBRM-offline-qwen34b}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-offline-k4-brm-dapo-math-17k-qwen34b_lr1e-6-beta0.002}
SAVE_FREQ=${SAVE_FREQ:-20}
TEST_FREQ=${TEST_FREQ:-20}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-50}
TOTAL_STEPS=${TOTAL_STEPS:-400}
SAVE_DIR=${SAVE_DIR:-./Offline_qwen34b_k4_n${ROLLOUT_N}}

# SwanLab monitoring (used by verl/utils/tracking.py). With no API key, set
# SWANLAB_MODE=offline (local logs in SWANLAB_LOG_DIR, view with `swanlab watch`).
SWANLAB_API_KEY=${SWANLAB_API_KEY:-6awu50XROMO4IE4D5UMZQ}
SWANLAB_MODE=${SWANLAB_MODE:-cloud}
SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-swanlog_offline_qwen34b_k4}
# swanlab cloud mode requires an API key; fall back to offline local logging
# (SWANLAB_LOG_DIR, view with `swanlab watch`) when none is set.
if [ -z "${SWANLAB_API_KEY}" ] && [ "${SWANLAB_MODE}" = "cloud" ]; then
    SWANLAB_MODE=offline
fi
export SWANLAB_API_KEY SWANLAB_MODE SWANLAB_LOG_DIR

# Model / data are local (same as the reference script): run fully offline and
# surface full hydra errors instead of the shortened one.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HYDRA_FULL_ERROR=1

# CUDA toolkit for JIT/compile probes (vLLM kernels, torch cpp_extension).
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
case ":${PATH}:" in
    *":${CUDA_HOME}/bin:"*) ;;
    *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
esac

# /dev/shm in this container is only 64M and cannot be remounted; disable the
# NCCL shared-memory transport and shrink channel buffers (bootstrap falls back
# to sockets on loopback).
export NCCL_SHM_DISABLE=1
export NCCL_BUFFSIZE=${NCCL_BUFFSIZE:-1048576}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}
rm -f /dev/shm/nccl-* /dev/shm/psm_* /dev/shm/cuda.shm.* /dev/shm/torch_* /dev/shm/sem.* 2>/dev/null || true
# Keep CUMEM enabled (the NCCL default); the 0 default only guards a
# disaggregated-mode hang that does not apply to this single-node colocated run.
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-1}

# ---- end user-adjustable ----

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        export VLLM_USE_V1=1
        export TASK_QUEUE_ENABLE=2
        export CPU_AFFINITY_CONF=1
        export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
        NGPUS_PER_NODE=16
        ROLLOUT_GPU_MEM_UTIL=0.9
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac

########################### parameter arrays ###########################

DATA=(
    data.train_files=${TRAIN_FILE}
    data.val_files=${TEST_FILE}
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.val_batch_size=640
    data.max_prompt_length=${MAX_PROMPT_LENGTH}
    data.max_response_length=${MAX_RESPONSE_LENGTH}
    data.filter_overlong_prompts=True
    data.truncation='left'
)

ALGORITHM=(
    algorithm.adv_estimator=none
    algorithm.use_kl_in_reward=False
    algorithm.ref_infer_k=${REF_INFER_K}
    algorithm.ref_infer_overwrite=${REF_INFER_OVERWRITE}
    algorithm.ref_infer_backend=${REF_INFER_BACKEND}
    algorithm.ref_simple_reward=${REF_SIMPLE_REWARD}
    # Persist (and later replay) exactly k valid responses per prompt.
    algorithm.offline_save_responses=True
    algorithm.offline_save_ref_logprobs=${OFFLINE_SAVE_REF_LOGPROBS}
    algorithm.offline_data_file=${OFFLINE_DATA_FILE}
    algorithm.offline_min_response_length=${OFFLINE_MIN_RESPONSE_LENGTH}
    algorithm.offline_max_attempt_factor=${OFFLINE_MAX_ATTEMPT_FACTOR}
    algorithm.kl_ctrl.kl_coef=${BETA}
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    # H100 precision stack: pure bf16 (native tensor cores, no GradScaler needed
    # unlike fp16). model_dtype=bf16 keeps master weights in bf16.
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True
    actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=False
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    # Offline objective: plain BRM loss on the fixed reference responses.
    
)

ROLLOUT=(
    actor_rollout_ref.rollout.dtype=bfloat16
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.max_num_batched_tokens=${VLLM_MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096
    # n == k: one stored response per session_id.
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    # Replay the offline response sidecar instead of generating.
    actor_rollout_ref.rollout.agent.default_agent_loop=offline_agent
    # AIME eval sampling (same val_kwargs as the TBRM/BRM/REVAL qwen34b runs)
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.max_tokens=${VAL_MAX_TOKENS}
    actor_rollout_ref.rollout.val_kwargs.n=8
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    actor_rollout_ref.ref.fsdp_config.forward_prefetch=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}
    +actor_rollout_ref.ref.gen_micro_batch_size=${REF_GEN_MICRO_BATCH_SIZE}
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger='["console","swanlab"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=${TEST_FREQ}
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.total_training_steps=${TOTAL_STEPS}
    trainer.val_before_train=False
    trainer.max_actor_ckpt_to_keep=16
    trainer.default_local_dir=${SAVE_DIR}
    # Select the offline trainer (verl/trainer/ppo/v1/offline_trainer.py).
    trainer.v1.trainer_mode=offline
)

EXTRA=(
    reward.reward_manager.name=dapo
    +reward.reward_kwargs.overlong_buffer_cfg.enable=False
)

########################### launch ###########################
# Env management (set VERL_USE_UV=1 for the uv.lock-managed .venv): deps are
# installed in the `tbrm` conda env, so the default is the ambient python.
# Run from the verl repo root.
LAUNCH=(python3)
RAY=(ray_kwargs.ray_init.runtime_env.py_executable=null)
if [ "${VERL_USE_UV:-0}" != 0 ] && [ "${DEVICE:-gpu}" = gpu ] && { [ "${INFER_BACKEND}" = vllm ] || [ "${INFER_BACKEND}" = sglang ]; }; then
    LAUNCH=(uv run --frozen --all-packages --extra "${INFER_BACKEND}" --extra fsdp python3)
    RAY=(ray_kwargs.ray_init.runtime_env.py_executable="uv -v run --frozen --all-packages --extra ${INFER_BACKEND} --extra fsdp")
fi
"${LAUNCH[@]}" -m verl.trainer.main_tbrm \
    "${DATA[@]}" \
    "${ALGORITHM[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}" \
    "${RAY[@]}" \
    "$@"
