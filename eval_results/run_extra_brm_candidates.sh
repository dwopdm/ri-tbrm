#!/usr/bin/env bash
set -uo pipefail
cd /workspace/1
source /workspace/anaconda3/etc/profile.d/conda.sh
conda activate tbrm
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HYDRA_FULL_ERROR=1
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="${CUDA_HOME}/bin:${PATH}"
export NCCL_SHM_DISABLE=1 NCCL_BUFFSIZE=1048576 NCCL_SOCKET_IFNAME=lo NCCL_CUMEM_ENABLE=1

SCRIPT=/workspace/1/eval_results/run_eval_full.py
run_one() {
  local name="$1" model="$2" ckpt="$3"
  local out="/workspace/1/eval_results/$name"
  mkdir -p "$out"
  echo "[$(date)] START $name"
  rm -f /dev/shm/nccl-* /dev/shm/psm_* /dev/shm/cuda.shm.* /dev/shm/torch_* /dev/shm/sem.* 2>/dev/null || true
  python "$SCRIPT" --model_path "$model" --checkpoint "$ckpt" --output_dir "$out" \
    --aime_mode auto --seed 42 > "$out/full_eval.log" 2>&1
  if [ $? -eq 0 ]; then
    echo "[$(date)] DONE $name"
    python - "$out" <<'PY'
import json, os, sys
out=sys.argv[1]
parts=[]
for fname,label in [('aime2024_results.json','AIME24'),('aime2025_results.json','AIME25')]:
    p=os.path.join(out,fname)
    if os.path.exists(p): parts.append(f"{label}={json.load(open(p))['avg_accuracy']*100:.2f}")
p=os.path.join(out,'pass1_results.json')
if os.path.exists(p):
    d=json.load(open(p))
    for k in sorted(d): parts.append(f"{k}={d[k]['mean']*100:.2f}")
print('  ' + ' '.join(parts))
PY
  else
    echo "[$(date)] FAILED $name"
  fi
}

run_one BRM_seed42_original_step800 /workspace/1/BRM/global_step_800/hf_model /workspace/1/BRM/global_step_800
run_one BRM_qwenmath_n4_seed42_step800 /workspace/1/eval_results/BRM_qwenmath_n4_seed42_step800/hf_model /workspace/1/BRM_qwenmath_n4/global_step_800
echo "[$(date)] EXTRA BRM DONE"
