#!/bin/bash
# 用 modelscope 下载 Qwen2.5-7B-Instruct
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p /workspace/models
$PY - <<'PY'
from modelscope import snapshot_download
print(snapshot_download("Qwen/Qwen2.5-7B-Instruct",
      local_dir="/workspace/models/Qwen2.5-7B-Instruct"))
PY
