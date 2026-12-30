#!/usr/bin/env bash
# Schedule examples/tbrm_trainer/run_tbrm_qwen38b.sh to start 1 hour from now.
#
# Does NOT stop any running process: if the GPUs are still busy when the delay
# elapses, the TBRM run will fail/queue on its own.
#
# Usage:
#   setsid bash /workspace/1/run_tbrm_qwen38b_in_1h.sh [args...] &
#   DELAY_SECONDS=$((1*3600)) ...
#
# Args are forwarded to run_tbrm_qwen38b.sh.

set -euo pipefail

DELAY_SECONDS=${DELAY_SECONDS:-3600}
TB_REPO=/workspace/1
RUN_SH=${RUN_SH:-${TB_REPO}/examples/tbrm_trainer/run_tbrm_qwen38b.sh}
LOG=${LOG:-/workspace/1/run_tbrm_qwen38b_$(date +%Y%m%d_%H%M%S).log}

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

echo "$!" > /workspace/1/run_tbrm_qwen38b_in_1h.pid
echo "[$(date)] background PID: $(cat /workspace/1/run_tbrm_qwen38b_in_1h.pid)"
echo "Log: ${LOG}"
echo "Cancel with: kill \$(cat /workspace/1/run_tbrm_qwen38b_in_1h.pid)"
