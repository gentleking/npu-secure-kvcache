"""
AES-CTR 加解密实现（基于 NPU 自定义算子 aclnnAesCtrDecrypt）。

API:
    aes_ctr_encrypt(tensor, key) -> tensor
        tensor: NPU torch.Tensor, dtype=float16/uint8
        key:    NPU torch.Tensor, shape [16], dtype=uint8 (AES-128)

算法:
    AES-128-CTR: 调用 Ascend C 自定义算子在 NPU AI Core 上执行。
    CTR 模式是对称的，加解密调用同一函数。

安全:
    密钥全程在 NPU 上，不拷贝到 CPU。
"""

import os
import sys

import torch

# 将自定义算子包加入路径，加载 _C.so
_op_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "..", "kvcache-dev", "aes_ctr_decrypt_op"
)
_op_dir = os.path.abspath(_op_dir)
if _op_dir not in sys.path:
    sys.path.insert(0, _op_dir)

# 设置 LD_LIBRARY_PATH 确保 libcust_opapi.so 可加载
_cust_api_lib = "/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib"
_curr_ld = os.environ.get("LD_LIBRARY_PATH", "")
if _cust_api_lib not in _curr_ld:
    os.environ["LD_LIBRARY_PATH"] = f"{_cust_api_lib}:{_curr_ld}"

from aes_ctr_decrypt_op import npu_aes_ctr_decrypt


def aes_ctr_encrypt(
    tensor: torch.Tensor,
    key: torch.Tensor,
) -> torch.Tensor:
    """AES-128-CTR 加解密（就地）。

    CTR 模式是对称的，加解密调用同一函数。

    Args:
        tensor: NPU tensor，就地修改。支持 float16 或 uint8。
        key: NPU tensor, shape [16], dtype=torch.uint8。AES-128 密钥。

    Returns:
        传入的 tensor（就地修改，device 不变）。
    """
    orig_device = tensor.device

    input_dtype = tensor.dtype
    input_bytes = tensor.view(torch.uint8)

    output_bytes = npu_aes_ctr_decrypt(input_bytes, key)

    input_bytes.view(-1).copy_(output_bytes.view(-1))

    return tensor
