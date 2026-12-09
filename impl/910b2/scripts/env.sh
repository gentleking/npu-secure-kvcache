#!/bin/bash
# 本机统一环境：2×Ascend 910B2 / CANN 8.5.1 / Python 3.11.14 / vLLM 0.19.1
# 用法：source env.sh
export PY=/usr/local/python3.11.14/bin/python3
export SP=/usr/local/python3.11.14/lib/python3.11/site-packages

# CANN + ATB + vllm-ascend 自定义算子(aclnnAddRmsNormBias 等)
source /usr/local/Ascend/cann-8.5.1/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh 2>/dev/null
source /vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/vllm-ascend/bin/set_env.bash 2>/dev/null

# triton-ascend 需要 bisheng(-print-targets 含 hiipu64) 与 bishengir-compile 在 PATH
export PATH=/usr/local/Ascend/cann-8.5.1/aarch64-linux/bin:/usr/local/Ascend/cann-8.5.1/aarch64-linux/ccec_compiler/bin:/usr/local/python3.11.14/bin:$PATH

# triton 生成的 npu_utils.so 及 AES C 扩展需要 torch/torch_npu 运行库
export LD_LIBRARY_PATH=$SP/torch/lib:$SP/torch_npu/lib:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
# 自定义 AES-CTR AI-Core 算子 vendor
export LD_LIBRARY_PATH=/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib:$LD_LIBRARY_PATH

export PYTHONHASHSEED=${PYTHONHASHSEED:-0}
export ACCLLM_ENCRYPTION=${ACCLLM_ENCRYPTION:-0}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0}
