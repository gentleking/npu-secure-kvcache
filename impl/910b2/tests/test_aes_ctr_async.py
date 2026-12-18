#!/usr/bin/env python3
"""Unit tests for async AES-CTR out API, workspace query, and async D2H copy."""

import ctypes
import os
import sys

sys.path.insert(0, "/workspace/LMCache-Ascend")

import numpy as np
import torch
import torch_npu

torch.npu.set_device(int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0] or 0))

import lmcache_ascend.c_ops as lmc_ops
from lmcache_ascend.v1.crypto import (
    aes_ctr_encrypt,
    aes_ctr_encrypt_out_async,
    aes_ctr_workspace_size,
    d2h_copy_async,
)


def _bytes(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def _alloc_pinned(shape, dtype):
    numel = 1
    for s in shape:
        numel *= int(s)
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    ptr = lmc_ops.alloc_pinned_ptr(nbytes, 0)
    buf = torch.frombuffer(
        (ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8
    )
    return buf.view(dtype).view(shape), ptr


def test_async_out_matches_sync():
    key = torch.tensor(
        np.random.randint(0, 256, 16, dtype=np.uint8), dtype=torch.uint8, device="npu"
    )
    configs = [
        (torch.Size([2, 28, 256, 256]), torch.float16),
        (torch.Size([16384]), torch.float16),
        (torch.Size([128]), torch.float16),
        (torch.Size([16, 16]), torch.float32),
        (torch.Size([256]), torch.uint8),
    ]
    for shape, dtype in configs:
        if dtype == torch.uint8:
            x = torch.randint(0, 256, shape, dtype=dtype, device="npu")
        else:
            x = torch.randn(shape, dtype=dtype, device="npu")

        ref = x.clone()
        aes_ctr_encrypt(ref, key)
        torch.npu.synchronize()

        out = torch.empty_like(x)
        ws_size = aes_ctr_workspace_size(x, key, out)
        workspace = torch.empty(
            max(1, ws_size), dtype=torch.uint8, device="npu"
        )
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            aes_ctr_encrypt_out_async(x, key, out, workspace)
        stream.synchronize()

        assert _bytes(ref) == _bytes(out), (
            f"async out != sync for shape={shape}, dtype={dtype}"
        )

        # roundtrip: decrypt async output with async out API
        dec = torch.empty_like(out)
        workspace2 = torch.empty(
            max(1, aes_ctr_workspace_size(out, key, dec)),
            dtype=torch.uint8,
            device="npu",
        )
        with torch.npu.stream(stream):
            aes_ctr_encrypt_out_async(out, key, dec, workspace2)
        stream.synchronize()
        assert _bytes(dec) == _bytes(x), (
            f"async roundtrip failed for shape={shape}, dtype={dtype}"
        )
        print(f"  [PASS] async out/roundtrip shape={shape}, dtype={dtype} ws={ws_size}")


def test_async_d2h_copy():
    shape = torch.Size([2, 28, 256, 256])
    src = torch.randn(shape, dtype=torch.float16, device="npu")
    dst, ptr = _alloc_pinned(shape, torch.float16)
    try:
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            d2h_copy_async(dst, src)
        stream.synchronize()
        assert _bytes(dst) == _bytes(src), "d2h_copy_async bytes mismatch"
        print("  [PASS] async D2H to pinned host memory matches")
    finally:
        del dst
        lmc_ops.free_pinned_ptr(ptr)


def main():
    print("=== Async AES-CTR / D2H Unit Tests ===\n")
    tests = [
        ("async out matches sync/roundtrip", test_async_out_matches_sync),
        ("async D2H copy", test_async_d2h_copy),
    ]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"  [FAIL] {name}: {exc}")
            import traceback

            traceback.print_exc()
    print(f"\n[{passed}/{len(tests)}] passed")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
