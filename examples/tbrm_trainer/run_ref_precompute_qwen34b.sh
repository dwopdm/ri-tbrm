#!/usr/bin/env bash
# TBRM stage 1/2 | reference-statistics precompute | Qwen3-4B | 4x H100
#
# Writes the reference statistics (tbrm_ref_reward_mean / tbrm_ref_v_s1_lse_mean
# columns) into the training parquet files and exits WITHOUT training
# (algorithm.ref_infer_only=True). RL training is a separate run: stage 2 is
# examples/tbrm_trainer/run_tbrm_qwen34b.sh, which detects the columns and skips
# the precompute entirely.
#
# Every run of this script OVERWRITES the previously computed columns
# (algorithm.ref_infer_overwrite=True) — it never skips because the columns
# already exist.
#
# Inference-efficiency measures for the precompute (vs the legacy in-training
# HF-generate precompute):
#   1. Generation runs on the colocated vLLM rollout replicas (continuous
#      batching) instead of HF generate on the FSDP ref worker — orders of
#      magnitude faster and it saturates all 4 GPUs.
#   2. Parallel layout for a 4B model: TP=1 x DP=4 — four independent vLLM
#      replicas, one per H100. A 4B in bf16 (~8 GB) fits a single card, so TP
#      only adds 2 all-reduces per layer (per-token decode penalty ~1.5-2x)
#      with no capacity benefit; DP=4 gives 4x the request slots. The k samples
#      of one prompt stay on the same replica via the LB's sticky session
#      (request_id is prompt-scoped), so prefix caching still removes the
#      duplicated prefill.
#   3. v_s1_lse is computed with ONE prompt-only forward per unique prompt: the
#      logits predicting the first response token sit at the last prompt
#      position and are response-independent (causal attention), so the forward
#      processes max_prompt_length tokens instead of prompt+response, once per
#      unique prompt instead of once per sample.
#   4. The full dataset is swept (the training dataloader's drop_last tail rows
#      are no longer lost) and duplicate prompts are deduped.
#
# Memory plan (80 GB per card): generation phase = vLLM weights+KV under
# gpu_memory_utilization (0.8 => ~63 GB) + ~10 GB persistent FSDP state;
# after generation the trainer SLEEPS the replicas (free_cache_engine=True) and
# the prompt-only v_s1_lse forward gets the full card.
#
# Fallback: REF_INFER_BACKEND=hf uses HF generate on the FSDP ref worker (also
# required when re-running the precompute from a resumed training run).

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

# Precompute knobs
# REF_INFER_K is the training-set suffix (train_qwen34b_<K>.parquet => 4).
REF_INFER_K=${REF_INFER_K:-4}
REF_INFER_BACKEND=${REF_INFER_BACKEND:-rollout}     # rollout (vLLM/sglang servers) | hf (FSDP ref worker)
# Use simple 0/1 reward based on answer correctness instead of full reward manager
REF_SIMPLE_REWARD=True  # Force 0/1 reward for tbrm_ref_reward_mean recalculation
# 4 independent vLLM replicas (one per GPU) instead of one TP=4 replica: a 4B in
# bf16 fits a single card, so TP only adds per-layer all-reduce overhead while
# DP=4 multiplies the request slots. The k samples of a prompt stick to one
# replica (LB request_id), preserving the prefix cache.
ROLLOUT_TP=${ROLLOUT_TP:-1}
REF_INFER_GEN_CONCURRENCY=${REF_INFER_GEN_CONCURRENCY:-1024}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1024}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-20480}
# vLLM max_num_batched_tokens: prompt+response budget; raised vs training (4072)
# so prefill chunks stay large while decoding. Must cover prompt+response.
VLLM_MAX_NUM_BATCHED_TOKENS=${VLLM_MAX_NUM_BATCHED_TOKENS:-24000}
# Ref forward token budget for the prompt-only v_s1_lse pass (dynamic batching).
# After generation the replicas are slept and the forward gets the full card, so
# 49152 tokens (logits peak ~15 GB bf16 for the 151936 vocab) keeps the launch
# count low; safe because the replicas are asleep and the forward owns the card.
REF_V_S1_MAX_TOKEN_LEN=${REF_V_S1_MAX_TOKEN_LEN:-49152}

ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}    # ~63 GB for vLLM (weights+KV), leaves
                                                     # init-time margin next to the ~10 GB
                                                     # persistent FSDP state on each card
# REQUIRED for the precompute's memory plan: after generation the trainer sleeps
# the rollout replicas so the prompt-only v_s1_lse forward gets the full GPU
# (vLLM sleep is a no-op with free_cache_engine off, which caused
# "GPU 0 ... 130 MiB free" OOMs during the ref forward).
ROLLOUT_FREE_CACHE_ENGINE=${ROLLOUT_FREE_CACHE_ENGINE:-True}

PROJECT_NAME=${PROJECT_NAME:-TBRM-LLM}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-brm-ref-precompute-qwen34b}

# Console logging is enough for the precompute stage (no training metrics).
SWANLAB_MODE=${SWANLAB_MODE:-disabled}
SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-swanlog}
export SWANLAB_MODE SWANLAB_LOG_DIR

# Model / data are local: run fully offline and surface full hydra errors.
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HYDRA_FULL_ERROR=1

# CUDA toolkit for JIT/compile probes (vLLM kernels, torch cpp_extension).
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
case ":${PATH}:" in
    *":${CUDA_HOME}/bin:"*) ;;
    *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
esac

# NCCL allocates per-rank shared-memory segments (/dev/shm/nccl-*) sized in the
# tens of MB. This container's /dev/shm is only 64MB, so segments leaked by a
# previously crashed/killed run make every later ncclCommInitRank fail. Clean
# the leaked segments up front (safe: no other NCCL job runs here).
rm -f /dev/shm/nccl-*

# Keep NCCL CUMEM enabled (the default): CUMEM-disabled comms eagerly grow their
# SHM buffer pool past this container's 64MB /dev/shm during vLLM engine startup.
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-1}

# Reduce fragmentation across the sleep/sync/forward memory transitions of the
# colocated vLLM + FSDP processes (same setting verl applies dynamically).
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# vLLM per-step execute-model watchdog (default 300s). At a 32768-token response
# budget a single step can mix a chunked prefill with a large batch of ~32k-token
# decodes and exceed 300s, after which EngineCore declares the engine dead
# ("RPC call to sample_tokens timed out"). Widen the watchdog so a slow step does
# not abort the whole precompute.
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-1800}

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
    data.train_batch_size=128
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
    algorithm.ref_infer_backend=${REF_INFER_BACKEND}
    algorithm.ref_infer_only=True
    # Always re-run the precompute and OVERWRITE the tbrm_ref_* columns in the
    # training parquet on every run (never skip because the columns exist).
    algorithm.ref_infer_overwrite=True
    algorithm.ref_infer_gen_concurrency=${REF_INFER_GEN_CONCURRENCY}
    algorithm.ref_simple_reward=${REF_SIMPLE_REWARD:-True}
    algorithm.kl_ctrl.kl_coef=0.002
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=2e-6
    actor_rollout_ref.actor.ppo_mini_batch_size=128
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.fsdp_config.model_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.dtype=bfloat16
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=49152
    actor_rollout_ref.actor.use_dynamic_bsz=True
)

ROLLOUT=(
    actor_rollout_ref.rollout.dtype=bfloat16
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.max_num_batched_tokens=${VLLM_MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.free_cache_engine=${ROLLOUT_FREE_CACHE_ENGINE}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=49152
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096
    actor_rollout_ref.rollout.n=1
    # Use the Triton GDN prefill kernel instead of the FlashInfer one: the latter
    # is JIT-compiled and can stall a step past the engine watchdog on new shapes.
    +actor_rollout_ref.rollout.engine_kwargs.vllm.gdn_prefill_backend=triton
)

REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    # bf16 weights for the ref module (forward-only)
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    actor_rollout_ref.ref.fsdp_config.forward_prefetch=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    # Prompt-only sequences (<= MAX_PROMPT_LENGTH tokens): a larger token budget
    # means fewer, fuller forward micro-batches on each H100.
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${REF_V_S1_MAX_TOKEN_LEN}
    # Only used by the REF_INFER_BACKEND=hf fallback path.
    +actor_rollout_ref.ref.gen_micro_batch_size=16
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger='["console"]'
    trainer.project_name=${PROJECT_NAME}
    trainer.experiment_name=${EXPERIMENT_NAME}
    trainer.n_gpus_per_node=${NGPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=1
    trainer.total_training_steps=1
    trainer.val_before_train=False
    trainer.default_local_dir=./BRM
    trainer.v1.trainer_mode=tbrm
    # Do NOT auto-resume from stale checkpoints — this script always starts
    # from the pretrained weights at MODEL_PATH.  An old checkpoint in
    # default_local_dir may belong to a different model architecture (e.g.
    # Qwen2ForCausalLM vs Qwen3.5-VL), causing FSDP state_dict FQN mismatches.
    trainer.resume_mode=disable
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
