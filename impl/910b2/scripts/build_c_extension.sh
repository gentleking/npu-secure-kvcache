#!/bin/bash
# 编译 AES-CTR C 扩展并修复 libcust_opapi.so 的 SONAME 冲突
set -e
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)

mkdir -p /workspace/kvcache-dev
rm -rf /workspace/kvcache-dev/aes_ctr_decrypt_op
cp -r "$REPO_ROOT/accllm_package/code/aes_ctr_decrypt_op" /workspace/kvcache-dev/

cd /workspace/kvcache-dev/aes_ctr_decrypt_op
$PY setup.py build_ext --build-lib=.
cp aes_ctr_decrypt_op/_C.cpython-311-aarch64-linux-gnu.so .
rm -rf aes_ctr_decrypt_op build

# 关键修复：custom_aes_ctr 与 vllm-ascend 的 op_api 库 SONAME 都是 libcust_opapi.so，
# vLLM EngineCore 里会互相抢占导致 AES 符号缺失。复制并改唯一 SONAME，再让 _C.so 依赖它。
mkdir -p lib
cp /usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib/libcust_opapi.so \
   lib/libcust_aes_opapi.so
patchelf --set-soname libcust_aes_opapi.so lib/libcust_aes_opapi.so
SO=_C.cpython-311-aarch64-linux-gnu.so
patchelf --replace-needed libcust_opapi.so libcust_aes_opapi.so $SO
patchelf --set-rpath '$ORIGIN/lib:/usr/local/python3.11.14/lib/python3.11/site-packages/torch_npu/lib' $SO

echo "DONE: /workspace/kvcache-dev/aes_ctr_decrypt_op"
readelf -d $SO | grep -iE 'NEEDED.*cust|RUNPATH'
