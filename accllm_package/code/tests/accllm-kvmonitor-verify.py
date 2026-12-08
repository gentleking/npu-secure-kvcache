"""
AccLLM KVMonitor 加密验证脚本（NPU 自定义算子版）。

验证 aes_ctr_encrypt() 对 NPU tensor 的加解密效果：
1. 原始 NPU tensor（明文）→ 加密 → CPU（密文）→ 解密 → NPU（明文）
2. 展示加密前后字节差异，确认 CPU 侧不可读
"""

import sys
import os

sys.path.insert(0, "/workspace/LMCache-Ascend")

_cust_api_lib = "/usr/local/Ascend/cann-8.5.1/opp/vendors/custom_aes_ctr/op_api/lib"
_curr_ld = os.environ.get("LD_LIBRARY_PATH", "")
if _cust_api_lib not in _curr_ld:
    os.environ["LD_LIBRARY_PATH"] = f"{_cust_api_lib}:{_curr_ld}"

import torch
import torch_npu
from lmcache_ascend.v1.crypto import aes_ctr_encrypt


def main():
    print("=" * 60)
    print("AccLLM KVMonitor: KV Cache 加密验证 (NPU Custom Op)")
    print("=" * 60)

    # AES-128 密钥（NPU 上，永不拷贝到 CPU）
    key = torch.randint(0, 256, (16,), dtype=torch.uint8, device="npu")

    # 模拟 KV cache 一个 chunk: [2, num_layers, chunk_size, hidden_dim]
    shape = (2, 28, 256, 256)
    orig = torch.randn(shape, dtype=torch.float16, device="npu")
    encrypted = orig.clone()

    # 1. 加密前（NPU 明文）
    print(f"\n1. [NPU] 原始 KV cache tensor")
    print(f"   shape: {list(shape)}, dtype: {orig.dtype}")
    print(f"   前 4 个值: {orig.flatten()[:4].cpu().tolist()}")
    print(f"   均值: {orig.mean().item():.6f}, 方差: {orig.var().item():.6f}")

    # 2. 加密后（CPU 密文）
    aes_ctr_encrypt(encrypted, key)
    enc_cpu = encrypted.cpu()
    print(f"\n2. [CPU] 加密后 KV cache tensor（写入 DRAM 的密文）")
    print(f"   shape: {list(enc_cpu.shape)}, dtype: {enc_cpu.dtype}")
    print(f"   前 4 个值: {enc_cpu.flatten()[:4].tolist()}")
    print(f"   均值: {enc_cpu.mean().item()}, 方差: {enc_cpu.var().item()}")
    print(f"   → CPU 侧不可读（浮点值已完全混乱）")

    # 3. 解密后（NPU 明文）
    decrypted = encrypted.clone()
    aes_ctr_encrypt(decrypted, key)
    dec_cpu = decrypted.cpu()
    match = torch.allclose(orig.cpu(), dec_cpu, atol=1e-3)
    print(f"\n3. [NPU] 解密后 KV cache tensor（恢复的明文）")
    print(f"   前 4 个值: {dec_cpu.flatten()[:4].tolist()}")
    print(f"   均值: {dec_cpu.mean().item():.6f}, 方差: {dec_cpu.var().item():.6f}")
    print(f"   与原始一致: {'✓' if match else '✗'}")

    # 4. 字节级别差异
    orig_bytes = orig.cpu().numpy().tobytes()
    enc_bytes = enc_cpu.numpy().tobytes()
    diff = sum(1 for a, b in zip(orig_bytes, enc_bytes) if a != b)
    total = len(orig_bytes)
    print(f"\n4. 加密前后字节差异: {diff}/{total} ({diff/total*100:.1f}%)")
    print(f"   → {'加密生效' if diff > total * 0.1 else '加密可能未生效'}")

    if match and diff > total * 0.1:
        print(f"\n{'=' * 60}")
        print("结论: ✓ KV Cache 加密验证通过")
        print("       NPU 明文 ↔ AES-128-CTR ↔ CPU 密文")
        print(f"{'=' * 60}")
        return 0
    else:
        print("\n结论: ✗ KV Cache 加密验证失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())
