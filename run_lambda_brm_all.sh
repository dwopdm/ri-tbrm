#!/usr/bin/env bash
# Run the two lambda-BRM experiments (lambda=1.5 and lambda=0.5) sequentially.
#
# Usage:
#   SEED=3407 bash run_lambda_brm_all.sh
#
# Both jobs share the same 4 GPUs, so they run one after the other.

set -euo pipefail

cd /workspace/1

SEED=${SEED:-3407}
GPUS=${NGPUS_PER_NODE:-4}

source /workspace/anaconda3/etc/profile.d/conda.sh
conda activate tbrm

# SwanLab cloud goes through the container's egress proxy.
source /workspace/load_proxy.sh
export no_proxy="localhost,127.0.0.1,10.0.0.0/8,10.233.0.0/16,10.51.100.0/24"
export NO_PROXY="${no_proxy}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"

mkdir -p logs

run_one() {
    local name=$1
    local script=$2
    local log_file="logs/${name}_seed${SEED}_$(date +%Y%m%d_%H%M%S).log"

    echo "[$(date)] starting ${name} (seed=${SEED}, gpus=${GPUS})"
    echo "[$(date)] log: ${log_file}"
    if SEED="${SEED}" NGPUS_PER_NODE="${GPUS}" \
        bash "${script}" >"${log_file}" 2>&1; then
        echo "[$(date)] finished ${name}"
    else
        echo "[$(date)] FAILED ${name}; see ${log_file}" >&2
        FAILED=1
    fi
}

FAILED=0
run_one lambda_brm_1.5 examples/tbrm_trainer/run_lambda_brm_lambda1.5_qwenmath.sh
run_one lambda_brm_0.5 examples/tbrm_trainer/run_lambda_brm_lambda0.5_qwenmath.sh

if [ "${FAILED}" -ne 0 ]; then
    echo "[$(date)] one or more lambda-BRM runs failed"
    exit 1
fi
echo "[$(date)] both lambda-BRM runs finished"
