#!/bin/bash
# 运行内容索引单元测试 + 既有回归（crypto / pipeline / verify）
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd /workspace/kvcache-dev

echo "===== test_content_index.py ====="
$PY "$REPO_ROOT/impl/910b2/tests/test_content_index.py"

echo "===== test_aes_ctr_async.py ====="
$PY "$REPO_ROOT/impl/910b2/tests/test_aes_ctr_async.py"

echo "===== test_aes_ctr_concurrent.py ====="
$PY "$REPO_ROOT/impl/910b2/tests/test_aes_ctr_concurrent.py"

echo "===== test_pipeline_store.py ====="
$PY "$REPO_ROOT/impl/910b2/tests/test_pipeline_store.py"

echo "===== test_aes_ctr.py (existing crypto regression) ====="
$PY "$REPO_ROOT/impl/910b2/tests/test_aes_ctr.py"

echo "===== accllm-kvmonitor-verify.py ====="
$PY "$REPO_ROOT/impl/910b2/tests/accllm-kvmonitor-verify.py"
