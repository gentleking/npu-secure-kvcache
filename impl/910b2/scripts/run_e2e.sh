#!/bin/bash
# 端到端：plain 与 encrypted 两种模式（Qwen2.5-7B-Instruct）
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
MODEL=${MODEL:-/workspace/models/Qwen2.5-7B-Instruct}
DEVICE=${DEVICE:-0}
cd /workspace/kvcache-dev

echo "========== PLAIN (ACCLLM_ENCRYPTION=0) =========="
ACCLLM_ENCRYPTION=0 $PY "$REPO_ROOT/accllm_package/code/tests/accllm-kvmonitor-e2e.py" \
  --model "$MODEL" --device "$DEVICE" --max-model-len 1024 --max-tokens 24

echo "========== ENCRYPTED (ACCLLM_ENCRYPTION=1) =========="
ACCLLM_ENCRYPTION=1 $PY "$REPO_ROOT/accllm_package/code/tests/accllm-kvmonitor-e2e.py" \
  --model "$MODEL" --device "$DEVICE" --max-model-len 1024 --max-tokens 24
