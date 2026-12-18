# SPDX-License-Identifier: Apache-2.0
"""
AES-CTR 加解密接口。

提供 aes_ctr_encrypt()（同步）与 aes_ctr_encrypt_out_async()（异步 out）、
workspace 查询和异步 D2H 拷贝封装。
CTR 模式下加解密为同一操作（XOR with keystream），输入密文输出明文，反之亦然。
"""

from .aes_ctr import (
    aes_ctr_encrypt,
    aes_ctr_encrypt_out_async,
    aes_ctr_workspace_size,
    d2h_copy_async,
)

__all__ = [
    "aes_ctr_encrypt",
    "aes_ctr_encrypt_out_async",
    "aes_ctr_workspace_size",
    "d2h_copy_async",
]
