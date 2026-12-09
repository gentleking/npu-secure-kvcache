# SPDX-License-Identifier: Apache-2.0
"""
AES-CTR 加解密接口。

提供 aes_ctr_encrypt() 函数，对 NPU tensor 进行 AES-CTR 模式加解密。
CTR 模式下加解密为同一操作（XOR with keystream），输入密文输出明文，反之亦然。

安全说明（原型阶段）:
    当前实现使用 cryptography 库在 CPU 上生成 keystream，密钥会短暂拷贝到 CPU。
    生产环境中应替换为纯 NPU 实现（纯 PyTorch uint8 ops），确保密钥不出 NPU。
"""

from .aes_ctr import aes_ctr_encrypt

__all__ = ["aes_ctr_encrypt"]
