#!/usr/bin/env bash
# Re-run the BRM / REVAL / TBRM Qwen2.5-Math-7B comparison with a new seed.
#
# Original runs used the framework defaults (seed 42).  This launcher uses
# SEED=1234, 4 GPUs per job, and stores checkpoints under a seed-suffixed path.
# The three jobs run sequentially because they share the same 4 GPUs.
#
# Checkpoints are large (~46 GB for a 4-rank FSDP actor checkpoint) and the
# /workspace filesystem only has ~65 GB free, so the seed-suffixed directories
# in /workspace/1 are symlinks to /tmp/tbrm_seed1234.  Keep the symlinks if you
# want the canonical paths to resolve; move the targets elsewhere to relocate.

set -euo pipefail

cd /workspace/1

SEED=${SEED:-1234}
GPUS=${NGPUS_PER_NODE:-4}
STORE_ROOT=${STORE_ROOT:-/tmp/tbrm_seed${SEED}}

source /workspace/anaconda3/etc/profile.d/conda.sh
conda activate tbrm

mkdir -p "${STORE_ROOT}"
mkdir -p logs

run_one() {
    local name=$1
    local script=$2
    local save_name=$3
    local log_file="logs/${name}_seed${SEED}_$(date +%Y%m%d_%H%M%S).log"

    # Create the real directory first: a dangling symlink makes os.makedirs fail
    # when the trainer saves its first checkpoint.
    mkdir -p "${STORE_ROOT}/${save_name}"
    ln -sfn "${STORE_ROOT}/${save_name}" "${save_name}"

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
