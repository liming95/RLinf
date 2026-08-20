#!/usr/bin/env bash
set -euo pipefail
set -x

export CUDA_DEVICE_MAX_CONNECTIONS=1
export TOKENIZERS_PARALLELISM=false
export RAY_DEDUP_LOGS=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MEGATRON_PATH="${MEGATRON_PATH:-/opt/Megatron-LM}"
export PYTHONPATH="${REPO_ROOT}:${MEGATRON_PATH}:${PYTHONPATH:-}"

CONFIG_NAME="${1:-alpamayo-grpo-fsdp}"
shift || true
python "${SCRIPT_DIR}/main_grpo.py" \
  --config-path "${SCRIPT_DIR}/config" \
  --config-name "${CONFIG_NAME}" \
  "$@"
