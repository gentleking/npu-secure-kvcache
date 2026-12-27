#!/usr/bin/env python3
"""Concurrent AES-CTR calls from sync load + async store threads (thread-safety regression)."""

import sys
import threading

sys.path.insert(0, "/workspace/LMCache-Ascend")
sys.path.insert(0, "/workspace/kvcache-dev")

import numpy as np
import torch
import torch_npu

torch.npu.set_device(0)
from lmcache_ascend.v1.crypto import (
    aes_ctr_encrypt,
    aes_ctr_encrypt_out_async,
    aes_ctr_workspace_size,
)


def main():
    nbytes = 4 * 1024 * 1024
    key = torch.tensor(np.arange(16, dtype=np.uint8), device="npu")
    x_async = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device="npu")
    out_async = torch.empty_like(x_async)
    ws_size = int(aes_ctr_workspace_size(x_async, key, out_async))
    ws_async = torch.empty(max(1, ws_size), dtype=torch.uint8, device="npu")
    x_sync = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device="npu")
    orig_sync = x_sync.clone()
    tot_threads = 2
    barrier = threading.Barrier(tot_threads)
    errors = []

    expected_async = x_async.clone()
    aes_ctr_encrypt(expected_async, key)
    torch.npu.synchronize()

    def sync_worker():
        try:
            stream = torch.npu.Stream()
            barrier.wait()
            for i in range(16):
                with torch.npu.stream(stream):
                    aes_ctr_encrypt(x_sync, key)
                    aes_ctr_encrypt(x_sync, key)
                stream.synchronize()
                if not torch.equal(x_sync, orig_sync):
                    errors.append(f"sync roundtrip mismatch iter {i}")
                    return
        except Exception as exc:
            errors.append(f"sync worker: {type(exc).__name__}: {exc}")

    def async_worker():
        try:
            stream = torch.npu.Stream()
            barrier.wait()
            for i in range(16):
                with torch.npu.stream(stream):
                    aes_ctr_encrypt_out_async(x_async, key, out_async, ws_async)
                stream.synchronize()
                if not torch.equal(out_async, expected_async):
                    errors.append(f"async mismatch iter {i}")
                    return
        except Exception as exc:
            errors.append(f"async worker: {type(exc).__name__}: {exc}")

    threads = [
        threading.Thread(target=sync_worker),
        threading.Thread(target=async_worker),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        print("FAIL:", errors)
        return 1
    print("PASS: concurrent sync load + async store AES calls are thread-safe and correct")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
