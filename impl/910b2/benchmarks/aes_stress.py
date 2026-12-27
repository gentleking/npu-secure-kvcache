#!/usr/bin/env python3
"""Standalone AES-CTR AI Core stress process for interference experiments."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/kvcache-dev")

import torch
import torch_npu

from aes_ctr_decrypt_op import (
    npu_aes_ctr_decrypt_out_async,
    npu_aes_ctr_workspace_size,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk-bytes", type=int, default=14680064)  # 14.00 MiB
    parser.add_argument("--streams", type=int, default=1)
    parser.add_argument("--priority", type=int, default=0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--stop-file", default="")
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--report-file", required=True)
    parser.add_argument("--max-duration", type=float, default=300.0)
    args = parser.parse_args()

    torch.npu.set_device(int(args.device.split(",")[0]))
    device = torch.device("npu", torch.npu.current_device())
    key = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        dtype=torch.uint8,
        device=device,
    )
    streams = [torch.npu.Stream(priority=args.priority) for _ in range(args.streams)]
    buffers = []
    for _ in range(args.streams):
        x = torch.randint(
            0, 256, (args.chunk_bytes,), dtype=torch.uint8, device=device
        )
        out = torch.empty_like(x)
        ws_size = int(npu_aes_ctr_workspace_size(x, key, out))
        ws = torch.empty(max(1, ws_size), dtype=torch.uint8, device=device)
        buffers.append((x, out, ws))

    # warmup one op on stream 0
    x0, out0, ws0 = buffers[0]
    with torch.npu.stream(streams[0]):
        npu_aes_ctr_decrypt_out_async(x0, key, out0, ws0)
    streams[0].synchronize()

    stop_file = Path(args.stop_file) if args.stop_file else None
    ready_file = Path(args.ready_file) if args.ready_file else None
    if ready_file is not None:
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        ready_file.write_text(str(os.getpid()), encoding="utf-8")

    t0 = time.perf_counter()
    cycles = 0
    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= args.max_duration:
            break
        if stop_file is not None and stop_file.exists():
            break
        for i, s in enumerate(streams):
            x, out, ws = buffers[i]
            with torch.npu.stream(s):
                npu_aes_ctr_decrypt_out_async(x, key, out, ws)
        for s in streams:
            s.synchronize()
        cycles += 1
    for s in streams:
        s.synchronize()
    elapsed = time.perf_counter() - t0
    total_ops = cycles * args.streams
    total_bytes = total_ops * args.chunk_bytes
    report = {
        "streams": args.streams,
        "priority": args.priority,
        "max_blocks": os.environ.get("ACCLLM_AES_MAX_BLOCKS", ""),
        "chunk_bytes": args.chunk_bytes,
        "cycles": cycles,
        "total_ops": total_ops,
        "elapsed_s": elapsed,
        "ops_per_s": total_ops / elapsed if elapsed > 0 else 0.0,
        "throughput_MBps": total_bytes / elapsed / (1024 * 1024) if elapsed > 0 else 0.0,
    }
    Path(args.report_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_file).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
