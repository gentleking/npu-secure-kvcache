"""
AES-CTR 加解密实现（基于 NPU 自定义算子 aclnnAesCtrDecrypt）。

API:
    aes_ctr_encrypt(tensor, key) -> tensor
        同步加解密（就地），保留旧接口兼容性。
    aes_ctr_encrypt_out_async(tensor, key, out, workspace) -> out
        异步加解密（当前 NPU stream enqueue，不做 host 同步），输出到 out。
    aes_ctr_workspace_size(tensor, key, out) -> int
        查询 aclnn 算子所需 workspace 字节数。
    d2h_copy_async(dst_cpu, src_npu) -> None
        异步 D2H 拷贝到已注册的 host 内存（当前 NPU stream，不做 host 同步）。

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
import threading

import torch

# 将自定义算子包加入路径，加载 _C.so（910B 本机固定部署位置）
_op_dir = "/workspace/kvcache-dev"
if _op_dir not in sys.path:
    sys.path.insert(0, _op_dir)

# 设置 LD_LIBRARY_PATH 确保 libcust_opapi.so 可加载
_cust_api_lib = "/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib"
_curr_ld = os.environ.get("LD_LIBRARY_PATH", "")
if _cust_api_lib not in _curr_ld:
    os.environ["LD_LIBRARY_PATH"] = f"{_cust_api_lib}:{_curr_ld}"

_AES_OP_LOCK = threading.Lock()

from aes_ctr_decrypt_op import (
    npu_aes_ctr_decrypt,
    npu_aes_ctr_decrypt_out_async,
    npu_aes_ctr_workspace_size,
    npu_memcpy_d2h_async,
)


def aes_ctr_encrypt(
    tensor: torch.Tensor,
    key: torch.Tensor,
) -> torch.Tensor:
    """AES-128-CTR 加解密（就地，同步）。

    CTR 模式是对称的，加解密调用同一函数。

    Args:
        tensor: NPU tensor，就地修改。支持 float16 或 uint8。
        key: NPU tensor, shape [16], dtype=torch.uint8。AES-128 密钥。

    Returns:
        传入的 tensor（就地修改，device 不变）。
    """
    input_bytes = tensor.view(torch.uint8)

    with _AES_OP_LOCK:
        output_bytes = npu_aes_ctr_decrypt(input_bytes, key)

    input_bytes.view(-1).copy_(output_bytes.view(-1))

    return tensor


def aes_ctr_workspace_size(
    tensor: torch.Tensor,
    key: torch.Tensor,
    out: torch.Tensor,
) -> int:
    """查询 aclnnAesCtrDecrypt 当前 shape 所需的 workspace 字节数。"""
    with _AES_OP_LOCK:
        return int(
            npu_aes_ctr_workspace_size(
                tensor.view(torch.uint8),
                key,
                out.view(torch.uint8),
            )
        )


def aes_ctr_encrypt_out_async(
    tensor: torch.Tensor,
    key: torch.Tensor,
    out: torch.Tensor,
    workspace: torch.Tensor,
) -> torch.Tensor:
    """AES-128-CTR 异步加解密（out-of-place）。

    在当前 NPU stream 上异步 enqueue，不阻塞 host；调用方需保证 out 与
    workspace 在 stream 完成后才被复用/释放。

    Args:
        tensor: NPU tensor（输入）。
        key: NPU tensor, shape [16], dtype=torch.uint8。
        out: NPU tensor（输出），shape/dtype 与 tensor 一致。
        workspace: NPU uint8 tensor，大小 >= aes_ctr_workspace_size()。

    Returns:
        传入的 out。
    """
    with _AES_OP_LOCK:
        npu_aes_ctr_decrypt_out_async(
            tensor.view(torch.uint8),
            key,
            out.view(torch.uint8),
            workspace,
        )
    return out


def d2h_copy_async(
    dst_cpu: torch.Tensor,
    src_npu: torch.Tensor,
) -> None:
    """异步 D2H 拷贝（当前 NPU stream enqueue，不做 host 同步）。

    要求 dst_cpu 为 ACL 注册的 pinned host memory（LMCache MixedMemoryAllocator
    通过 aclrtMallocHost + aclrtHostRegister 分配），否则 ACL 可能退化为同步拷贝。
    """
    with _AES_OP_LOCK:
        npu_memcpy_d2h_async(dst_cpu, src_npu)
