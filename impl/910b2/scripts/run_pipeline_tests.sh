#!/bin/bash
# 运行流水线相关单元测试：异步算子单测 + 流水线功能单测 + 既有 crypto 单测
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd /workspace/kvcache-dev

echo "===== test_aes_ctr_async.py ====="
$PY "$REPO_ROOT/impl/910b2/tests/test_aes_ctr_async.py"

echo "===== test_pipeline_store.py ====="
$PY "$REPO_ROOT/impl/910b2/tests/test_pipeline_store.py"

echo "===== test_aes_ctr.py (existing crypto regression) ====="
$PY "$REPO_ROOT/accllm_package/code/tests/test_aes_ctr.py"

echo "===== accllm-kvmonitor-verify.py ====="
$PY "$REPO_ROOT/accllm_package/code/tests/accllm-kvmonitor-verify.py"
