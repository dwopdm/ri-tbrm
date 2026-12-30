#!/usr/bin/env bash
# 5小时后运行 run_reval.sh
set -xeuo pipefail

DELAY_SECONDS=$((5 * 3600))  # 5小时 = 18000秒

echo "[$(date)] 将在 $DELAY_SECONDS 秒后运行 run_reval.sh"
echo "[$(date)] 预计执行时间: $(date -d "+$DELAY_SECONDS seconds")"

sleep $DELAY_SECONDS

echo "[$(date)] 开始执行 run_reval.sh"
cd /workspace/1/examples/tbrm_trainer
bash run_reval.sh
