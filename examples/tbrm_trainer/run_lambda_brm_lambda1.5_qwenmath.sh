#!/usr/bin/env bash
# Lambda-BRM with lambda = 1.5 | Qwen2.5-Math-7B
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAMBDA_BRM_LAMBDA=1.5 exec bash "${SCRIPT_DIR}/run_lambda_brm_qwenmath.sh" "$@"
