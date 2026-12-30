#!/usr/bin/env bash
set -uo pipefail

cd /workspace/1
source /workspace/anaconda3/etc/profile.d/conda.sh
conda activate tbrm

export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HYDRA_FULL_ERROR=1
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="${CUDA_HOME}/bin:${PATH}"
export NCCL_SHM_DISABLE=1
export NCCL_BUFFSIZE=1048576
export NCCL_SOCKET_IFNAME=lo
export NCCL_CUMEM_ENABLE=1

EVAL_SCRIPT=/workspace/1/eval_results/REVAL_qwenmath_n4_seed3407_step780/run_eval_val_protocol.py
AIME25_SRC=/workspace/1/eval_results/REVAL_qwenmath_n4_seed3407_step780/aime25_test.parquet
AIME24=/workspace/test.parquet

runs=(
  "TBRM_qwenmath_n4_seed3407 760"
  "BRM_qwenmath_16_n4_seed3407 760"
  "LambdaBRM_qwenmath_16_n4_lambda0.5_seed3407 800"
  "LambdaBRM_qwenmath_16_n4_lambda1.5_seed3407 800"
)

for spec in "${runs[@]}"; do
  read -r run step <<< "${spec}"
  ckpt="/workspace/1/${run}/global_step_${step}"
  out="/workspace/1/eval_results/${run}_step${step}"
  mkdir -p "${out}"
  echo "[$(date)] === ${run} step ${step} -> ${out} ==="

  if [ ! -f "${ckpt}/actor/model_world_size_4_rank_0.pt" ]; then
    echo "[$(date)] MISSING actor checkpoint: ${ckpt}/actor"
    continue
  fi

  if [ ! -f "${out}/hf_model/model.safetensors" ]; then
    echo "[$(date)] merging FSDP -> HF"
    python -m verl.model_merger merge \
      --backend fsdp \
      --local_dir "${ckpt}/actor" \
      --target_dir "${out}/hf_model" \
      > "${out}/merge.log" 2>&1
    if [ $? -ne 0 ]; then
      echo "[$(date)] MERGE FAILED ${run} ${step}, see ${out}/merge.log"
      continue
    fi
  fi

  cp "${AIME25_SRC}" "${out}/aime25_test.parquet"
  rm -f /dev/shm/nccl-* /dev/shm/psm_* /dev/shm/cuda.shm.* /dev/shm/torch_* /dev/shm/sem.* 2>/dev/null || true

  echo "[$(date)] running eval"
  python "${EVAL_SCRIPT}" \
    --model_path "${out}/hf_model" \
    --checkpoint "${ckpt}" \
    --datasets "aime2024=${AIME24}" "aime2025=${out}/aime25_test.parquet" \
    --output_dir "${out}" \
    > "${out}/eval.log" 2>&1
  if [ $? -eq 0 ]; then
    echo "[$(date)] DONE ${run} ${step}"
    python - "${out}/summary.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for k in ("aime2024", "aime2025"):
    print(f"  {k}: mean@32={d[k]['avg_accuracy']*100:.4f}% pass@32={d[k]['pass_at_32']*100:.4f}%")
PY
  else
    echo "[$(date)] EVAL FAILED ${run} ${step}, see ${out}/eval.log"
  fi
done
echo "[$(date)] ALL DONE"
