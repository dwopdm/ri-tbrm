#!/usr/bin/env bash
# GRPO baseline for the TBRM vs BRM vs REVAL controlled comparison | Qwen3-8B
#
# Same run parameters as run_tbrm_qwen38b.sh / run_reval_qwen38b.sh /
# run_brm_qwen38b.sh (Qwen3-8B, bs=32 / mini=32, lr=1e-6, beta=0.002, n=4,
# prompt<=1024 / response<=20480, 400 steps, same rollout/FSDP/reward settings);
# the only change is the algorithm: GRPO with the standard clipped PPO objective
# and a low-variance KL loss (actor.use_kl_loss=True, kl_loss_coef=BETA),
# instead of the critic-free TBRM/BRM/REVAL losses.
#
# The reference policy uses the actor's initial weights and the KL coefficient is
# the same BETA as the TBRM/BRM/REVAL runs, so the comparison isolates the loss.
# ROLLOUT_N=4 is the one deviation from the n=1 comparison runs: GRPO needs a
# per-prompt group of samples to compute the group-relative advantage, and it is
# the exact rollout budget used by the Qwen3-4B GRPO baseline.
#
# Parameters: Qwen3-8B, TP=1 rollout, bs=32 / mini=32, lr=1e-6, beta=0.002,
# n=4, prompt<=1024 / response<=20480, 400 steps, ckpt to ./GRPO_qwen38b_n4,
# swanlab logging, periodic validation every 20 steps.
#
# INFER_BACKEND controls rollout backend: vllm

set -xeuo pipefail

# ---- user-adjustable ----
# DEVICE is auto-detected by probing torch_npu; override only for special cases.
DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
INFER_BACKEND=${INFER_BACKEND:-vllm}
MODEL_PATH=${MODEL_PATH:-/workspace/models/Qwen3-8B}   # local Qwen3-8B weights (offline)
TRAIN_FILE=${TRAIN_FILE:-/workspace/1/examples/tbrm_trainer/train_qwen38b_2.parquet}   # BytedTsinghua-SIA/DAPO-Math-17k, 17,917 unique problems
TEST_FILE=${TEST_FILE:-/workspace/test.parquet}      # BytedTsinghua-SIA/AIME-2024 (verl format)
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

# One update per step (actor_mini_batch_size == train_batch_size), synced with
# the TBRM/BRM/REVAL scripts so GRPO sees the same number of prompts per step.
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-16}
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-20480}
# Token budgets: dynamic PPO batching requires max_token_len >= prompt+response
# (1024+20480 = 21504). 24000 fits one full-length sample (same as the
# TBRM/BRM/REVAL qwen38b runs).
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-24000}
LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-24000}
# vLLM max_num_batched_tokens, reference: max_prompt + max_response + 1000
VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS:-24000}

ACTOR_LR=${ACTOR_LR:-1e-6}
BETA=${BETA:-0.002}         # KL coefficient (same as the TBRM/BRM/REVAL runs)

ROLLOUT_TP=${ROLLOUT_TP:-1}
# vLLM KV cache is only *slept* during the actor backward (free_cache_engine),
# so leave headroom for the actor update + vLLM wake_up.
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}
ROLLOUT_N=${ROLLOUT_N:-4}
# Validation-only generation budget (>= MAX_RESPONSE_LENGTH); the agent loop
# pads/truncates validation responses to this many tokens.
VAL_MAX_TOKENS=${VAL_MAX_TOKENS:-32768}

PROJECT_NAME=${PROJECT_NAME:-GRPO-qwen38b}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-grpo-qwen38b_lr1e-6-beta0.002-n4}
SAVE_FREQ=${SAVE_FREQ:-20}
TEST_FREQ=${TEST_FREQ:-20}     # periodic validation (synced with the other runs)
TOTAL_EPOCHS=${TOTAL_EPOCHS:-50}
# Stop right after the step-400 checkpoint is written (matches the TBRM/BRM/REVAL runs).
TOTAL_STEPS=${TOTAL_STEPS:-400}    # trainer.total_training_steps caps the run
SAVE_DIR=${SAVE_DIR:-./GRPO_qwen38b_n${ROLLOUT_N}}        # trainer.default_local_dir

# SwanLab monitoring (used by verl/utils/tracking.py). With no API key, set
# SWANLAB_MODE=offline (local logs in SWANLAB_LOG_DIR, view with `swanlab watch`).
SWANLAB_API_KEY=${SWANLAB_API_KEY:-6awu50XROMO4IE4D5UMZQ}
SWANLAB_MODE=${SWANLAB_MODE:-cloud}
SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-swanlog_cmp_grpo}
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
# The pip wheels bundle their own cu130 runtime, so this only affects
# _find_cuda_home probes.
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

# Clean leaked NCCL shared-memory segments from a previously crashed run (safe:
# no other NCCL job runs here).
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
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=${BETA}
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    # Offload per-layer activations to CPU: max_response_length=20480 makes a
    # single long sequence's transformer activations dominate the actor peak.
    actor_rollout_ref.model.enable_activation_offload=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU}
    # Standard GRPO objective: clipped PPO surrogate + low-variance KL loss.
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=${BETA}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    # max_response_length=20480 pushes the actor FSDP worker resident set high;
    # offload actor params/optimizer to CPU (same as the REVAL qwen38b run).
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    # H100 precision stack: pure bf16 (native tensor cores, no GradScaler needed
    # unlike fp16); model_dtype=bf16 keeps master weights in bf16.
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True
    # FSDP1 forces cpu_offload=None for the actor, so the offload flags above are
    # no-ops at training time. Sync gradients per micro-batch so only the sharded
    # gradient is resident instead of pinning the unsharded one.
    actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=False
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.use_dynamic_bsz=True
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
    # Sleep the rollout replicas after sampling and re-sync weights on the next
    # step; only effective with free_cache_engine=True.
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    # AIME eval sampling (same val_kwargs as the TBRM/BRM/REVAL qwen38b runs)
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.max_tokens=${VAL_MAX_TOKENS}
    actor_rollout_ref.rollout.val_kwargs.n=4
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    # bf16 weights for the ref module (H100, forward-only)
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    actor_rollout_ref.ref.fsdp_config.forward_prefetch=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768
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
    trainer.max_actor_ckpt_to_keep=8
    trainer.default_local_dir=${SAVE_DIR}
)

EXTRA=(
    # Same rule reward manager as the TBRM/BRM/REVAL runs: data_source='math_dapo'
    # dispatches to verl.utils.reward_score.math_dapo.compute_score (0 incorrect,
    # 1 correct, no length penalty).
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
"${LAUNCH[@]}" -m verl.trainer.main_ppo \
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
