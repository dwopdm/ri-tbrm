#!/usr/bin/env bash
# Rollout-anchored BRM (rollout_brm) | Qwen2.5-Math-7B
#
# Same run parameters as run_tbrm_qwenmath.sh / run_brm_qwenmath.sh; the only
# comparison variable is actor_rollout_ref.actor.tbrm_loss_type=rollout_brm.
#
# Value parameterization:
#   value = kl_coef * (v_s1_lse - v_s1_lse_at_first_rollout) + first_rollout_reward_mean
#
# Each prompt is rolled out n times per GRPO step (actor_rollout_ref.rollout.n).
# The FIRST time a prompt appears, we:
#   1. average the n rollout rewards -> reward_mean,
#   2. compute the actor's v_s1_lse on that prompt (the rollout-time policy; the
#      synchronous trainer has not updated the actor yet),
#   3. persist both into the training parquet as
#        tbrm_rollout_reward_mean / tbrm_rollout_v_s1_lse.
# Those two numbers are IMMUTABLE afterwards: later epochs/steps reuse the
# stored anchor, so only v_s1_lse moves with the current policy.
#
# Unlike brm/lambda_brm this mode does NOT run the initial-policy reference
# precompute (algorithm.ref_infer_* is ignored); the anchor is on-policy.
#
# Parameters (legacy launcher, adapted): Qwen2.5-Math-7B, TP=1 x DP=4 rollout,
# bs=128 / mini=128, lr=2e-6, beta=0.002, n=4, prompt<=1024 / response<=3072,
# val n=32 @ T=0.6, 800 steps, max_ckpt=10, swanlab logging, validation every
# 20 steps.
#
# INFER_BACKEND controls rollout backend: vllm

set -xeuo pipefail

# ---- user-adjustable ----
# DEVICE is auto-detected by probing torch_npu; override only for special cases.
DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
INFER_BACKEND=${INFER_BACKEND:-vllm}
MODEL_PATH=${MODEL_PATH:-/workspace/models/qwenmath}   # local Qwen2.5-Math-7B weights (offline)
TRAIN_FILE=${TRAIN_FILE:-/workspace/1/examples/tbrm_trainer/train_qwenmath_8.parquet}   # BytedTsinghua-SIA/DAPO-Math-17k, 17,917 unique problems
TEST_FILE=${TEST_FILE:-/workspace/test.parquet}      # BytedTsinghua-SIA/AIME-2024 (verl format)
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-4}
# Run seed. Defaults to 1234 to match the reference run
# TBRM_qwenmath_n4_seed1234; override with SEED=... .
SEED=${SEED:-1234}

# Old TBRM semantics: one full-batch update per step
# (actor_mini_batch_size == train_batch_size). Keep PPO_MINI_BATCH_SIZE equal
# to TRAIN_BATCH_SIZE for exact old-TBRM loss normalization.
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-128}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-128}
# Dynamic batching (actor.use_dynamic_bsz=True below) sizes each micro-batch by
# the token budget, so these per-GPU counts are only fallbacks; keep them large
# so they never become the bottleneck if dynamic batching is disabled.
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-8}
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-8}
# Reference generation micro-batch for the precompute (new key, added via hydra '+')
REF_GEN_MICRO_BATCH_SIZE=${REF_GEN_MICRO_BATCH_SIZE:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-2048}
# Token budgets: dynamic PPO batching requires max_token_len >= prompt+response
# (1024+3072=4096 here), otherwise the single-sequence assertion in verl fails.
# 8192 == two full-length samples, so two long sequences share one
# forward/backward batch (same tuning as run_tbrm_qwen38b.sh).
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-8192}
LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-8192}
# vLLM max_num_batched_tokens: max_prompt + max_response + 1000, rounded up so
# a full prefill plus decode tokens fit in one scheduler step.
VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS:-5120}

ACTOR_LR=${ACTOR_LR:-2e-6}
BETA=${BETA:-0.002}          # KL coefficient in the value parameterization
# The rollout_brm anchor is captured online, so the initial-policy reference
# precompute is not used. These keys are left in place only so that a run can be
# pointed at an already-precomputed dataset without changing the launch surface.
REF_INFER_K=${REF_INFER_K:-8}
REF_INFER_OVERWRITE=${REF_INFER_OVERWRITE:-False}
REF_INFER_BACKEND=${REF_INFER_BACKEND:-rollout}
REF_SIMPLE_REWARD=${REF_SIMPLE_REWARD:-True}

# DP=4 (TP=1): the 7B fits on one H100, so four independent vLLM replicas
# maximize request slots. TP must divide the 28 attention heads, so TP=8 cannot
# load this model; matches the qwenmath precompute script's layout.
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.7}    # legacy VLLMRATIO
ROLLOUT_N=${ROLLOUT_N:-4}
# Validation-only generation budget (>= MAX_RESPONSE_LENGTH); the agent loop
# pads/truncates validation responses to this many tokens.
VAL_MAX_TOKENS=${VAL_MAX_TOKENS:-3072}

PROJECT_NAME=${PROJECT_NAME:-RolloutBRM-qwenmath}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-rollout-brm-dapo-math-17k-qwen2.5math-7B_lr2e-6-beta0.002-n${ROLLOUT_N}-seed${SEED}}
SAVE_FREQ=${SAVE_FREQ:-20}
TEST_FREQ=${TEST_FREQ:-20}     # -1 disables periodic validation (legacy semantics)
TOTAL_EPOCHS=${TOTAL_EPOCHS:-50}
TOTAL_STEPS=${TOTAL_STEPS:-800}    # trainer.total_training_steps caps the run
# Keep at most this many actor checkpoints (trainer.max_actor_ckpt_to_keep).
MAX_CKPT=${MAX_CKPT:-10}
SAVE_DIR=${SAVE_DIR:-./RolloutBRM_qwenmath_n${ROLLOUT_N}_seed${SEED}}   # trainer.default_local_dir

# SwanLab monitoring (used by verl/utils/tracking.py). With no API key, set
# SWANLAB_MODE=offline (local logs in SWANLAB_LOG_DIR, view with `swanlab watch`).
SWANLAB_API_KEY=${SWANLAB_API_KEY:-6awu50XROMO4IE4D5UMZQ}
SWANLAB_MODE=${SWANLAB_MODE:-cloud}
SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-swanlog_rollout_brm}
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
# _find_cuda_home probes; without it they print a benign
# "No CUDA runtime is found" warning while falling back to this same path.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
case ":${PATH}:" in
    *":${CUDA_HOME}/bin:"*) ;;
    *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
esac

# /dev/shm in this container is only 64M and cannot be remounted; NCCL's shared
# memory transport exhausts it and hangs/crashes the workers (raylet ends up
# SIGKILLing them). Disable the SHM transport (P2P/NVLink stays enabled) and
# shrink channel buffers; bootstrap falls back to sockets on loopback.
export NCCL_SHM_DISABLE=1
export NCCL_BUFFSIZE=${NCCL_BUFFSIZE:-1048576}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-lo}

# NCCL allocates per-rank shared-memory segments (/dev/shm/nccl-*) sized in the
# tens of MB for both the FSDP training procs and the colocated vLLM engine
# procs. The /dev/shm in this container is only 64MB, so segments leaked by a
# previously crashed/killed run make every later ncclCommInitRank fail with
# "NCCL error: unhandled system error" (shmutils: No space left on device).
# Clean the leaked segments up front (safe: no other NCCL job runs here).
rm -f /dev/shm/nccl-* /dev/shm/psm_* /dev/shm/cuda.shm.* /dev/shm/torch_* /dev/shm/sem.* 2>/dev/null || true
# verl/platform's rollout_env_vars injects NCCL_CUMEM_ENABLE into the vLLM
# server procs (default 0 when unset). With NCCL 2.28.9, CUMEM-disabled comms
# eagerly grow their SHM buffer pool to ~34MB per rank (4 ranks => ~136MB),
# which exceeds this container's 64MB /dev/shm and crashes ncclCommInitRank
# during vLLM engine startup. Keep CUMEM enabled (the NCCL default); the 0
# default only guards a disaggregated-mode hang that does not apply to this
# single-node colocated run.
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
    data.seed=${SEED}
)

ALGORITHM=(
    algorithm.adv_estimator=none
    algorithm.use_kl_in_reward=False
    # Ignored by rollout_brm (no initial-policy precompute), but harmless and
    # kept so an already-precomputed dataset can be reused without edits.
    algorithm.ref_infer_k=${REF_INFER_K}
    algorithm.ref_infer_overwrite=${REF_INFER_OVERWRITE}
    algorithm.ref_infer_backend=${REF_INFER_BACKEND}
    algorithm.ref_simple_reward=${REF_SIMPLE_REWARD:-True}
    # KL coefficient used by the value parameterization.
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
    # unlike fp16). model_dtype=bf16 keeps master weights in bf16 (reference
    # semantics, halves optimizer memory); engine mixed-precision param dtype is
    # bfloat16 (engine default, set explicitly).
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16
    # FSDP1: prefetch the next forward all-gather (hides NVLink comm latency)
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True
    # FSDP1 forces cpu_offload=None for the actor, so param_offload /
    # optimizer_offload are no-ops at training time. The default (defer
    # reduce-scatter until the final micro-batch) instead pins the unsharded
    # gradient (~16 GB for 7B) across micro-batches; sync per micro-batch so
    # only the sharded gradient is resident.
    actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=False
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.data_loader_seed=${SEED}
    # Comparison variable: rollout-anchored BRM value parameterization.
    +actor_rollout_ref.actor.tbrm_loss_type=rollout_brm
)

ROLLOUT=(
    actor_rollout_ref.rollout.dtype=bfloat16
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.seed=${SEED}
    actor_rollout_ref.rollout.max_num_batched_tokens=${VLLM_MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.enforce_eager=False
    # The V1 colocated trainer sleeps the rollout replicas after sampling
    # (on_sample_end) and re-syncs weights on the next step (on_step_end); sleep
    # only takes effect with free_cache_engine=True. The legacy launcher used
    # False, which keeps the vLLM KV cache resident and leaves no room for the
    # actor update, so force True on the new framework.
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    # AIME eval sampling (legacy val_kwargs): T=0.6, n=32; inert while test_freq=-1
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.max_tokens=${VAL_MAX_TOKENS}
    actor_rollout_ref.rollout.val_kwargs.n=32
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU}
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    # bf16 weights for the ref module (H100, forward-only)
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    actor_rollout_ref.ref.fsdp_config.forward_prefetch=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}
    # Reference generation micro-batch for the precompute ('+' adds the new key)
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
    trainer.max_actor_ckpt_to_keep=${MAX_CKPT}
    trainer.default_local_dir=${SAVE_DIR}
    trainer.v1.trainer_mode=tbrm
)

EXTRA=(
    # Rule reward manager (legacy launcher: reward_model.reward_manager=prime).
    # The V1 RewardLoopManager registry only ships dapo/naive/gdpo/remote; `dapo`
    # is the functional equivalent here: it dispatches data_source='math_dapo'
    # to verl.utils.reward_score.math_dapo.compute_score via default_compute_score,
    # exactly what the old prime manager did for this dataset (0 for incorrect, 1 for correct).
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
