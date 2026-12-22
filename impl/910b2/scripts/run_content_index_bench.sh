#!/bin/bash
# 运行内容索引性能基准
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
$PY "$REPO_ROOT/impl/910b2/tests/bench_content_index.py" "$@"
