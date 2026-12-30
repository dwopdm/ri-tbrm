#!/usr/bin/env bash
# 8小时后运行 run_reval_qwenmath.sh
set -euo pipefail

DELAY_SECONDS=$((8 * 3600))  # 8小时 = 28800秒

echo "[$(date)] 将在 ${DELAY_SECONDS} 秒后运行 run_reval_qwenmath.sh"
echo "[$(date)] 预计执行时间: $(date -d "+${DELAY_SECONDS} seconds")"

sleep "${DELAY_SECONDS}"

echo "[$(date)] 开始执行 run_reval_qwenmath.sh"
cd /workspace/1
source /workspace/anaconda3/etc/profile.d/conda.sh
conda activate tbrm
bash examples/tbrm_trainer/run_reval_qwenmath.sh
echo "[$(date)] run_reval_qwenmath.sh 结束 (exit=$?)"
