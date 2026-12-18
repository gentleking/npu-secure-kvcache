#!/bin/bash
# 运行流水线性能基准（微基准阶段耗时 + legacy/pipeline 对比）
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
$PY "$REPO_ROOT/impl/910b2/tests/bench_pipeline_store.py" "$@"
