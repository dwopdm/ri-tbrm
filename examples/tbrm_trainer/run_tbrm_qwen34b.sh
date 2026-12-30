#!/usr/bin/env bash
# TBRM vs REVAL controlled comparison (this one: TBRM loss) | FSDP training
#
# Synced with examples/tbrm_trainer/run.sh: every run parameter is identical to
# run.sh except the comparison variable actor_rollout_ref.actor.tbrm_loss_type
# (tbrm here, reval in run_reval_qwen34b.sh). Runs on all 8 GPUs and stops after the
# step-400 checkpoint is written (TOTAL_STEPS=400).
#
# Two-stage flow (recommended): run examples/tbrm_trainer/run_ref_precompute_qwen34b.sh
# FIRST — it computes the reference statistics with the optimized inference
# pipeline (rollout-engine sampling + prompt-only v_s1_lse) and writes them into
# the training parquet — then run THIS script for the RL training.
#
# This script still works standalone: when the parquet lacks the reference
# columns, the precompute runs here before training (auto-skipped on subsequent
# runs; set algorithm.ref_infer_overwrite=True to force a re-run).
#
# Parameters (same as run.sh): Qwen3-4B, TP=1 rollout, bs=32 / mini=32,
# lr=2e-6, beta=0.002, n=1, prompt<=1024 / response<=20480, 400 steps, ckpt to
# ./CMP_TBRM, swanlab logging, periodic validation every 40 steps.
#
# TBRM is critic-free: the reference statistics (traj_level_rewards_ref /
# v_s1_lse_ref) are precomputed with algorithm.ref_infer_k samples per prompt
# BEFORE training and persisted into the training parquet files
# (tbrm_ref_reward_mean / tbrm_ref_v_s1_lse_mean columns).
#
# NOTE: the reference policy uses the actor's initial weights (standard PPO
# reference semantics). The KL term is a metric only (algorithm.kl_ctrl.kl_coef).
#
# INFER_BACKEND controls rollout backend: vllm

set -xeuo pipefail

# ---- user-adjustable ----
# DEVICE is auto-detected by probing torch_npu; override only for special cases.
DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
INFER_BACKEND=${INFER_BACKEND:-vllm}
MODEL_PATH=${MODEL_PATH:-/workspace/models/Qwen3-4B}   # local Qwen3-4B weights (offline)
TRAIN_FILE=${TRAIN_FILE:-/workspace/1/examples/tbrm_trainer/train_qwen34b_4.parquet}   # BytedTsinghua-SIA/DAPO-Math-17k, 17,917 unique problems
TEST_FILE=${TEST_FILE:-/workspace/test.parquet}      # BytedTsinghua-SIA/AIME-2024 (verl format)
NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}

# Old TBRM semantics: one full-batch update per step
# (actor_mini_batch_size == train_batch_size). Keep PPO_MINI_BATCH_SIZE equal
# to TRAIN_BATCH_SIZE for exact old-TBRM loss normalization.
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-16}
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-16}
# Reference generation micro-batch for the precompute (new key, added via hydra '+')
REF_GEN_MICRO_BATCH_SIZE=${REF_GEN_MICRO_BATCH_SIZE:-16}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-20480}
# Token budgets: dynamic PPO batching requires max_token_len >= prompt+response
# (21504 = prompt 1024 + response 20480 here), otherwise the single-sequence
# assertion in verl fails.
# Do NOT raise this to fit two full-length sequences in one forward: TBRM's
# logsumexp branch keeps the vocab logits alive and its backward materializes a
# fp32 softmax, so a 49152-token budget allocates ~26 GiB in one go and OOMs the
# first backward (25.5 GiB request, see run_tbrm_qwen34b_20260919_080216.log).
# 24000 fits exactly one full-length sample and matches the known-good REVAL
# runs (cmp_reval_run{3,6,7}.log).
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-24000}
LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-24000}
# vLLM max_num_batched_tokens, reference: max_prompt + max_response + 1000
VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS:-24000}

ACTOR_LR=${ACTOR_LR:-1e-6}
BETA=${BETA:-0.002}         # KL coefficient (metric only, not part of the TBRM loss)
REF_INFER_K=${REF_INFER_K:-4}
REF_INFER_OVERWRITE=${REF_INFER_OVERWRITE:-False}
# Only used when this run performs the precompute itself (columns missing or
# REF_INFER_OVERWRITE=True): rollout = colocated vLLM/sglang servers (fast),
# hf = HF generate on the FSDP ref worker.
REF_INFER_BACKEND=${REF_INFER_BACKEND:-rollout}
# 0/1 reward scheme for the reference statistics (wrong=0, correct=1, no length
# penalty), used whenever THIS run performs the precompute itself.
REF_SIMPLE_REWARD=${REF_SIMPLE_REWARD:-True}

ROLLOUT_TP=${ROLLOUT_TP:-1}                          # reference: TP = NGPUs
# vLLM KV cache is only *slept* during the actor backward (free_cache_engine),
# so at 0.9 (~74 GB) the actor's resident weights/grads/optimizer leave no room
# for wake_up after the step and the vLLM cumem allocator OOMs (run6 died before
# step 1). 0.8 leaves enough headroom for the actor update + vLLM wake_up.
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}    # reference: VLLMRATIO=0.7
ROLLOUT_N=${ROLLOUT_N:-4}
# Validation-only generation budget (>= MAX_RESPONSE_LENGTH); the agent loop
# pads/truncates validation responses to this many tokens.
VAL_MAX_TOKENS=${VAL_MAX_TOKENS:-32768}

PROJECT_NAME=${PROJECT_NAME:-TBRM-qwen34b}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-tbrm-qwen34b_lr1e-6-beta0.002-n4}
SAVE_FREQ=${SAVE_FREQ:-20}
TEST_FREQ=${TEST_FREQ:-20}     # periodic validation (synced with run.sh)
TOTAL_EPOCHS=${TOTAL_EPOCHS:-50}
# Stop right after the step-400 checkpoint is written (matches the REVAL script).
TOTAL_STEPS=${TOTAL_STEPS:-400}    # trainer.total_training_steps caps the run
SAVE_DIR=${SAVE_DIR:-./TBRM_qwen34b_n${ROLLOUT_N}}        # trainer.default_local_dir

# SwanLab monitoring (used by verl/utils/tracking.py). With no API key, set
# SWANLAB_MODE=offline (local logs in SWANLAB_LOG_DIR, view with `swanlab watch`).
SWANLAB_API_KEY=${SWANLAB_API_KEY:-6awu50XROMO4IE4D5UMZQ}
SWANLAB_MODE=${SWANLAB_MODE:-cloud}
SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-swanlog_cmp_tbrm}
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

# The TBRM logsumexp branch fragments the allocator badly (many large
# short-lived vocab-sized buffers); let PyTorch use expandable segments so the
# reserved-but-unallocated memory can be reused across micro-batches.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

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
#rm -f /dev/shm/nccl-*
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
)

ALGORITHM=(
    algorithm.adv_estimator=none
    algorithm.use_kl_in_reward=False
    algorithm.ref_infer_k=${REF_INFER_K}
    algorithm.ref_infer_overwrite=${REF_INFER_OVERWRITE}
    algorithm.ref_infer_backend=${REF_INFER_BACKEND}
    # 0/1 simple reward for the reference statistics precompute (wrong=0,
    # correct=1, no length penalty) — see _score_reward_simple in tbrm_trainer.
    algorithm.ref_simple_reward=${REF_SIMPLE_REWARD:-True}
    algorithm.kl_ctrl.kl_coef=${BETA}
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    # Offload per-layer activations to CPU. max_response_length=20480 makes a
    # single long sequence's transformer activations dominate the actor peak,
    # and FSDP1 ignores actor param/optimizer offload, so this is the only
    # in-engine lever that lowers it.
    actor_rollout_ref.model.enable_activation_offload=True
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
    # gradient (~16 GB for 4B) across micro-batches; sync per micro-batch so
    # only the sharded gradient is resident.
    actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=False
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    # Comparison variable: TBRM loss (see run_tbrm.sh).
    +actor_rollout_ref.actor.tbrm_loss_type=tbrm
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
    # The V1 colocated trainer sleeps the rollout replicas after sampling
    # (on_sample_end) and re-syncs weights on the next step (on_step_end); sleep
    # only takes effect with free_cache_engine=True. With False the vLLM KV
    # cache stays resident (0.7 util ~ 57 GB) and the actor backward OOMs on
    # the remaining ~21 GB.
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    # AIME eval sampling (reference val_kwargs)
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.max_tokens=${VAL_MAX_TOKENS}
    actor_rollout_ref.rollout.val_kwargs.n=1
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
    trainer.max_actor_ckpt_to_keep=8
    trainer.default_local_dir=${SAVE_DIR}
    trainer.v1.trainer_mode=tbrm
)

EXTRA=(
    # Rule reward manager (reference: reward_model.reward_manager=prime). The V1
    # RewardLoopManager registry only ships dapo/naive/gdpo/remote; `dapo` is the
    # functional equivalent here: it dispatches data_source='math_dapo' to
    # verl.utils.reward_score.math_dapo.compute_score via default_compute_score,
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
