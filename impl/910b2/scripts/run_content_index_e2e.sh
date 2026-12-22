#!/bin/bash
# 端到端验证：ACCLLM_ENCRYPTION=0（原 builtin hash）vs ACCLLM_ENCRYPTION=1（content index + 加密流水线）
# 使用固定 K_token / K_idx，多 chunk（chunk_size=128）触发前缀链与流水线。
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
MODEL=${MODEL:-/workspace/models/Qwen2.5-7B-Instruct}
DEVICE=${DEVICE:-0}
CHUNK=${CHUNK:-128}
MAX_TOKENS=${MAX_TOKENS:-24}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1024}
E2E="$REPO_ROOT/accllm_package/code/tests/accllm-kvmonitor-e2e.py"
export ACCLLM_TOKEN_KEY=${ACCLLM_TOKEN_KEY:-00112233445566778899aabbccddeeff}
export ACCLLM_INDEX_KEY=${ACCLLM_INDEX_KEY:-ffeeddccbbaa9988776655443322110000112233445566778899aabbccddeeff}
cd /workspace/kvcache-dev

echo "========== PLAIN (ACCLLM_ENCRYPTION=0, CHUNK=$CHUNK) =========="
ACCLLM_ENCRYPTION=0 LMCACHE_CHUNK_SIZE="$CHUNK" \
  $PY "$E2E" --model "$MODEL" --device "$DEVICE" \
  --max-model-len "$MAX_MODEL_LEN" --max-tokens "$MAX_TOKENS"

echo "========== ENCRYPTED + CONTENT INDEX + PIPELINE (ACCLLM_ENCRYPTION=1, CHUNK=$CHUNK) =========="
ACCLLM_ENCRYPTION=1 LMCACHE_CHUNK_SIZE="$CHUNK" \
  $PY "$E2E" --model "$MODEL" --device "$DEVICE" \
  --max-model-len "$MAX_MODEL_LEN" --max-tokens "$MAX_TOKENS"
