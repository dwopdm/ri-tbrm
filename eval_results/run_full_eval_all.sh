#!/usr/bin/env bash
set -uo pipefail

# Wait for the currently running seed3407 AIME evaluation job to finish so the
# single GPU is free.
while kill -0 36564 2>/dev/null; do
  sleep 15
done
sleep 5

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

SCRIPT=/workspace/1/eval_results/run_eval_full.py
OUT_ROOT=/workspace/1/eval_results

run_model() {
  local name="$1"
  local model_path="$2"
  local ckpt="$3"
  local seed="$4"
  local aime_mode="$5"
  local out="$OUT_ROOT/$name"
  mkdir -p "$out"
  echo "[$(date)] === START $name (seed=$seed aime_mode=$aime_mode) ==="

  if [ "$aime_mode" = "skip" ] && [ -f "$out/pass1_results.json" ]; then
    echo "[$(date)] SKIP $name (pass1 exists)"
    return
  fi
  if [ "$aime_mode" = "auto" ] && [ -f "$out/aime2024_results.json" ] && \
     [ -f "$out/aime2025_results.json" ] && [ -f "$out/pass1_results.json" ]; then
    echo "[$(date)] SKIP $name (all exists)"
    return
  fi

  rm -f /dev/shm/nccl-* /dev/shm/psm_* /dev/shm/cuda.shm.* /dev/shm/torch_* /dev/shm/sem.* 2>/dev/null || true
  python "$SCRIPT" \
    --model_path "$model_path" \
    --checkpoint "$ckpt" \
    --output_dir "$out" \
    --aime_mode "$aime_mode" \
    --seed "$seed" \
    > "$out/full_eval.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    echo "[$(date)] DONE $name"
    python - "$out" <<'PY'
import json, os, sys
out=sys.argv[1]
parts=[]
for fname, label in [('aime2024_results.json','AIME24'),('aime2025_results.json','AIME25')]:
    p=os.path.join(out,fname)
    if os.path.exists(p):
        d=json.load(open(p)); parts.append(f"{label}={d['avg_accuracy']*100:.2f}")
p=os.path.join(out,'pass1_results.json')
if os.path.exists(p):
    d=json.load(open(p))
    for k in sorted(d): parts.append(f"{k}={d[k]['mean']*100:.2f}")
print('  ' + ' '.join(parts))
PY
  else
    echo "[$(date)] FAILED $name rc=$rc; see $out/full_eval.log"
  fi
}

# --- seed 42 (original default-seed runs) ---
run_model TBRM_qwenmath_n4_seed42_step800  "$OUT_ROOT/TBRM_qwenmath_n4_seed42_step800/hf_model"  "/workspace/1/TBRM_qwenmath_n4/global_step_800"  42  auto
run_model REVAL_qwenmath_n4_seed42_step800 "$OUT_ROOT/REVAL_qwenmath_n4_seed42_step800/hf_model" "/workspace/1/REVAL_qwenmath_n4/global_step_800" 42  auto
run_model BRM_qwenmath_16_n4_seed42_step800 "$OUT_ROOT/BRM_qwenmath_16_n4_seed42_step800/hf_model" "/workspace/1/BRM_qwenmath_16_n4/global_step_800" 42 auto

# --- seed 1234 ---
run_model TBRM_qwenmath_n4_seed1234_step700  "/workspace/TBRM_official_eval/merged_models/TBRM_qwenmath_n4_seed1234_step700"  "/workspace/1/TBRM_qwenmath_n4_seed1234/global_step_700"  1234 auto
run_model REVAL_qwenmath_n4_seed1234_step800 "/workspace/TBRM_official_eval/merged_models/REVAL_qwenmath_n4_seed1234_step800" "/workspace/1/REVAL_qwenmath_n4_seed1234/global_step_800" 1234 auto
run_model BRM_qwenmath_16_n4_seed1234_step800 "/workspace/TBRM_official_eval/merged_models/BRM_qwenmath_16_n4_seed1234_step800" "/workspace/1/BRM_qwenmath_16_n4_seed1234/global_step_800" 1234 auto

# --- seed 3407: AIME already done, only run pass@1 benchmarks ---
run_model TBRM_qwenmath_n4_seed3407_step760 "$OUT_ROOT/TBRM_qwenmath_n4_seed3407_step760/hf_model" "/workspace/1/TBRM_qwenmath_n4_seed3407/global_step_760" 3407 skip
run_model REVAL_qwenmath_n4_seed3407_step780 "$OUT_ROOT/REVAL_qwenmath_n4_seed3407_step780/hf_model" "/workspace/1/REVAL_qwenmath_n4_seed3407/global_step_780" 3407 skip
run_model BRM_qwenmath_16_n4_seed3407_step760 "$OUT_ROOT/BRM_qwenmath_16_n4_seed3407_step760/hf_model" "/workspace/1/BRM_qwenmath_16_n4_seed3407/global_step_760" 3407 skip
run_model LambdaBRM_qwenmath_16_n4_lambda0.5_seed3407_step800 "$OUT_ROOT/LambdaBRM_qwenmath_16_n4_lambda0.5_seed3407_step800/hf_model" "/workspace/1/LambdaBRM_qwenmath_16_n4_lambda0.5_seed3407/global_step_800" 3407 skip
run_model LambdaBRM_qwenmath_16_n4_lambda1.5_seed3407_step800 "$OUT_ROOT/LambdaBRM_qwenmath_16_n4_lambda1.5_seed3407_step800/hf_model" "/workspace/1/LambdaBRM_qwenmath_16_n4_lambda1.5_seed3407/global_step_800" 3407 skip

echo "[$(date)] ALL FULL EVAL DONE"
