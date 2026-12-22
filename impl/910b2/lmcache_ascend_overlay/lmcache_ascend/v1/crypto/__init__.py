# SPDX-License-Identifier: Apache-2.0
"""
AES-CTR 加解密接口与 AccLLM 内容索引接口。

提供 aes_ctr_encrypt()（同步）与 aes_ctr_encrypt_out_async()（异步 out）、
workspace 查询和异步 D2H 拷贝封装。
CTR 模式下加解密为同一操作（XOR with keystream），输入密文输出明文，反之亦然。

内容索引（随 ACCLLM_ENCRYPTION 开启）:
    NPU 用独立 K_token 确定性加密 token_ids 得到密文字节 C，
    CPU 用独立 K_idx 对 C + prefix_hash 等计算 HMAC-SHA256 得到 64-bit chunk_hash。
"""

from .aes_ctr import (
    aes_ctr_encrypt,
    aes_ctr_encrypt_out_async,
    aes_ctr_workspace_size,
    d2h_copy_async,
)
from .content_index import (
    compute_chunk_hash,
    encrypt_token_ids,
    hash_token_chunk,
    initial_prefix_hash,
    is_enabled as content_index_enabled,
)

__all__ = [
    "aes_ctr_encrypt",
    "aes_ctr_encrypt_out_async",
    "aes_ctr_workspace_size",
    "d2h_copy_async",
    "compute_chunk_hash",
    "encrypt_token_ids",
    "hash_token_chunk",
    "initial_prefix_hash",
    "content_index_enabled",
]
