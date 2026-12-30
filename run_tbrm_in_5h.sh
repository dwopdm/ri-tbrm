#!/usr/bin/env bash
# Schedule run.sh to execute 5 hours from now in the tbrm conda env.
#
# Usage:
#   bash /workspace/1/run_tbrm_in_5h.sh            # run.sh starts at ~05:xx
#   bash /workspace/1/run_tbrm_in_5h.sh [args...]  # forwarded to run.sh

set -euo pipefail

DELAY_SECONDS=$((5 * 3600))  # 5 hours

echo "[$(date)] Scheduling run.sh in ${DELAY_SECONDS}s (~$(date -d "+${DELAY_SECONDS}" '+%H:%M'))"

nohup bash -c "
  sleep ${DELAY_SECONDS}
  cd /workspace/1
  source /workspace/anaconda3/etc/profile.d/conda.sh
  conda activate tbrm
  bash examples/tbrm_trainer/run.sh $*
" > /workspace/1/run_tbrm_$(date +%Y%m%d_%H%M%S).log 2>&1 &

PID=$!
echo "[$(date)] Background PID: $PID"
echo "$PID" > /workspace/1/run_tbrm_scheduled.pid
echo "Log will appear in /workspace/1/run_tbrm_*.log"
echo "Kill with: kill $PID (or: kill \$(cat /workspace/1/run_tbrm_scheduled.pid))"
