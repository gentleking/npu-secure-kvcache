#!/bin/bash
# 函数级验证：crypto 单测(4/4) + KV 加密验证(字节差异>10%)
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd /workspace/kvcache-dev
echo "===== test_aes_ctr.py (crypto) ====="
$PY "$REPO_ROOT/accllm_package/code/tests/test_aes_ctr.py"
echo "===== accllm-kvmonitor-verify.py ====="
$PY "$REPO_ROOT/accllm_package/code/tests/accllm-kvmonitor-verify.py"
