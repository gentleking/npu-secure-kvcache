#!/bin/bash
# 端到端流水线验证：
#   1) plain（无加密，pipeline 不生效）
#   2) encrypted + pipeline（默认开启，多 chunk 触发流水线）
#   3) encrypted + legacy（ACCLLM_PIPELINE=0，串行基线）
# 通过 LMCACHE_CHUNK_SIZE=128 让现有 prompt 产生多个 chunk。
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
MODEL=${MODEL:-/workspace/models/Qwen2.5-7B-Instruct}
DEVICE=${DEVICE:-0}
CHUNK=${CHUNK:-128}
MAX_TOKENS=${MAX_TOKENS:-24}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1024}
E2E="$REPO_ROOT/accllm_package/code/tests/accllm-kvmonitor-e2e.py"
cd /workspace/kvcache-dev

echo "========== PLAIN (ACCLLM_ENCRYPTION=0, CHUNK=$CHUNK) =========="
ACCLLM_ENCRYPTION=0 ACCLLM_PIPELINE=1 LMCACHE_CHUNK_SIZE="$CHUNK" \
  $PY "$E2E" --model "$MODEL" --device "$DEVICE" \
  --max-model-len "$MAX_MODEL_LEN" --max-tokens "$MAX_TOKENS"

echo "========== ENCRYPTED + PIPELINE (ACCLLM_ENCRYPTION=1, ACCLLM_PIPELINE=1, CHUNK=$CHUNK) =========="
ACCLLM_ENCRYPTION=1 ACCLLM_PIPELINE=1 LMCACHE_CHUNK_SIZE="$CHUNK" \
  $PY "$E2E" --model "$MODEL" --device "$DEVICE" \
  --max-model-len "$MAX_MODEL_LEN" --max-tokens "$MAX_TOKENS"

echo "========== ENCRYPTED + LEGACY (ACCLLM_ENCRYPTION=1, ACCLLM_PIPELINE=0, CHUNK=$CHUNK) =========="
ACCLLM_ENCRYPTION=1 ACCLLM_PIPELINE=0 LMCACHE_CHUNK_SIZE="$CHUNK" \
  $PY "$E2E" --model "$MODEL" --device "$DEVICE" \
  --max-model-len "$MAX_MODEL_LEN" --max-tokens "$MAX_TOKENS"
