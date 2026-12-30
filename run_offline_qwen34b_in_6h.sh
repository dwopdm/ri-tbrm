#!/usr/bin/env bash
# Schedule examples/tbrm_trainer/run_offline_qwen34b.sh to start 6 hours from now.
#
# Does NOT stop any running process: if the GPUs are still busy when the delay
# elapses, the offline qwen34b run will fail/queue on its own.
#
# Usage:
#   setsid bash /workspace/1/run_offline_qwen34b_in_6h.sh [args...] &
#   DELAY_SECONDS=$((6*3600)) ...
#
# Args are forwarded to run_offline_qwen34b.sh.

set -euo pipefail

DELAY_SECONDS=${DELAY_SECONDS:-21600}   # 6 hours
TB_REPO=/workspace/1
RUN_SH=${RUN_SH:-${TB_REPO}/examples/tbrm_trainer/run_offline_qwen34b.sh}
LOG=${LOG:-/workspace/1/run_offline_qwen34b_$(date +%Y%m%d_%H%M%S).log}

echo "[$(date)] scheduling $(basename "$RUN_SH") in ${DELAY_SECONDS}s (~$(date -d "+${DELAY_SECONDS} seconds" '+%F %H:%M'))" | tee -a "$LOG"

setsid bash -c "
  sleep ${DELAY_SECONDS}
  cd ${TB_REPO}
  source /workspace/anaconda3/etc/profile.d/conda.sh
  conda activate tbrm
  echo \"[\$(date)] starting ${RUN_SH}\"
  bash ${RUN_SH} $*
  echo \"[\$(date)] finished with exit code \$?\"
" >>"$LOG" 2>&1 &

echo "$!" > /workspace/1/run_offline_qwen34b_in_6h.pid
echo "[$(date)] background PID: $(cat /workspace/1/run_offline_qwen34b_in_6h.pid)"
echo "Log: ${LOG}"
echo "Cancel with: kill \$(cat /workspace/1/run_offline_qwen34b_in_6h.pid)"
