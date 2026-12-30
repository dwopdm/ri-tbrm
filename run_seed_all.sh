#!/usr/bin/env bash
# Re-run the BRM / REVAL / TBRM Qwen2.5-Math-7B comparison with a chosen seed.
#
# Usage:
#   SEED=3407 bash run_seed_all.sh
#
# The three jobs run sequentially because they share the same 4 GPUs.
# By default checkpoints are written directly under /workspace/1.  Set
# STORE_ROOT=/some/other/dir to keep the seed-suffixed paths in /workspace/1 as
# symlinks to that directory instead.

set -euo pipefail

cd /workspace/1

SEED=${SEED:-3407}
GPUS=${NGPUS_PER_NODE:-4}
STORE_ROOT=${STORE_ROOT:-}

source /workspace/anaconda3/etc/profile.d/conda.sh
conda activate tbrm

# SwanLab cloud needs the egress proxy in this container (direct DNS for
# api.swanlab.cn fails).  load_proxy.sh also keeps loopback/cluster ranges out
# of the proxy so Ray/vLLM traffic stays local.
source /workspace/load_proxy.sh
export no_proxy="localhost,127.0.0.1,10.0.0.0/8,10.233.0.0/16,10.51.100.0/24"
export NO_PROXY="${no_proxy}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"

mkdir -p logs

run_one() {
    local name=$1
    local script=$2
    local save_name=$3
    local log_file="logs/${name}_seed${SEED}_$(date +%Y%m%d_%H%M%S).log"

    if [ -n "${STORE_ROOT}" ]; then
        # Create the real directory first: a dangling symlink makes
        # os.makedirs fail when the trainer saves its first checkpoint.
        mkdir -p "${STORE_ROOT}/${save_name}"
        ln -sfn "${STORE_ROOT}/${save_name}" "${save_name}"
    fi

    echo "[$(date)] starting ${name} (seed=${SEED}, gpus=${GPUS}) -> ${save_name}"
    echo "[$(date)] log: ${log_file}"
    if SEED="${SEED}" NGPUS_PER_NODE="${GPUS}" SAVE_DIR="${save_name}" \
        bash "${script}" >"${log_file}" 2>&1; then
        echo "[$(date)] finished ${name}"
    else
        echo "[$(date)] FAILED ${name}; see ${log_file}" >&2
        FAILED=1
    fi
}

FAILED=0
run_one brm   examples/tbrm_trainer/run_brm_qwenmath.sh   "BRM_qwenmath_16_n4_seed${SEED}"
run_one reval examples/tbrm_trainer/run_reval_qwenmath.sh "REVAL_qwenmath_n4_seed${SEED}"
run_one tbrm  examples/tbrm_trainer/run_tbrm_qwenmath.sh  "TBRM_qwenmath_n4_seed${SEED}"

if [ "${FAILED}" -ne 0 ]; then
    echo "[$(date)] one or more runs failed"
    exit 1
fi
echo "[$(date)] all three runs finished"
