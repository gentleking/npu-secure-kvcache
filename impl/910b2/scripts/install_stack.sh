#!/bin/bash
# 安装运行 AccLLM 所需的软硬件依赖（幂等，已装的会跳过）
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

echo "[1/3] 安装 LMCache 0.4.5（NO_CUDA_EXT，避免 CUDA 专用依赖）"
mkdir -p /tmp/lmcache_whl
NO_CUDA_EXT=1 $PY -m pip download --no-deps --no-build-isolation lmcache==0.4.5 -d /tmp/lmcache_whl
NO_CUDA_EXT=1 $PY -m pip install --no-deps --no-build-isolation /tmp/lmcache_whl/lmcache-0.4.5.tar.gz
# 纯 Python 依赖（跳过 cufile-python/cupy-cuda13x/nixl-cu13 等 CUDA 包）
$PY -m pip install aiofile nvtx redis sortedcontainers "prometheus_client==0.24.1"

echo "[2/3] 克隆 LMCache-Ascend dsv4_support_045（含进程内 LMCacheAscendConnectorV1Dynamic）"
if [ ! -d /workspace/LMCache-Ascend/.git ]; then
  git clone --recurse-submodules -b dsv4_support_045 \
    https://github.com/LMCache/LMCache-Ascend.git /workspace/LMCache-Ascend
fi
cd /workspace/LMCache-Ascend
git checkout bbcdf0e2f5df610e5bea94b5e3e5def933ea4d23
git submodule update --init --recursive

echo "[3/3] 编译安装 LMCache-Ascend（CANN 8.5 HIXL 缺 prof_common.h → 禁用 HIXL，本地 CPU 后端不需要）"
[ -e /usr/local/Ascend/set_env.sh ] || ln -s /usr/local/Ascend/cann-8.5.1/set_env.sh /usr/local/Ascend/set_env.sh
USE_HIXL=0 $PY -m pip install -v --no-build-isolation -e .

echo "OK. soc=$( $PY -c 'import lmcache_ascend._build_info as b; print(b.__soc_version__)' )"
