#!/usr/bin/env python3
"""Microbenchmark and legacy-vs-pipeline performance comparison for AccLLM store.

Reports:
1. Stage timings: KV extraction (c_ops), async AES out kernel, legacy sync AES
   wall time, and async D2H copy to pinned host memory.
2. Store latency for 1/2/4/8 chunks with ACCLLM_PIPELINE=0 vs 1, using realistic
   Qwen2.5-7B KV chunk shape [2, 28, 256, 512] fp16 (~14.0 MiB).
"""

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from types import SimpleNamespace

os.environ["ACCLLM_ENCRYPTION"] = "1"
os.environ.setdefault("ACCLLM_PIPELINE", "1")
sys.path.insert(0, "/workspace/LMCache-Ascend")

import numpy as np
import torch
import torch_npu

torch.cuda.Stream = torch.npu.Stream
torch.npu.set_device(
    int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0] or 0)
)

from lmcache.v1.memory_management import MemoryFormat

import lmcache_ascend.c_ops as lmc_ops
from lmcache_ascend.v1.crypto import (
    aes_ctr_encrypt,
    aes_ctr_encrypt_out_async,
    d2h_copy_async,
)
from lmcache_ascend.v1.npu_connector.npu_connectors import (
    VLLMPagedMemNPUConnectorV2,
)

NUM_LAYERS = 28
NUM_HEADS = 4
HEAD_SIZE = 128
HIDDEN = NUM_HEADS * HEAD_SIZE
BLOCK_SIZE = 128
CHUNK_TOKENS = 256
CHUNK_SHAPE = (2, NUM_LAYERS, CHUNK_TOKENS, HIDDEN)
CHUNK_BYTES = int(
    np.prod(CHUNK_SHAPE) * 2
)  # fp16 = 2 bytes; ~14.0 MiB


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


def _make_objs(nchunks):
    objs = []
    ptrs = []
    for _ in range(nchunks):
        tensor, ptr = _alloc_pinned(CHUNK_SHAPE, torch.float16)
        objs.append(
            SimpleNamespace(
                tensor=tensor,
                metadata=SimpleNamespace(fmt=MemoryFormat.KV_2LTD),
            )
        )
        ptrs.append(ptr)
    return objs, ptrs


def _free_objs(objs, ptrs):
    for obj in objs:
        obj.tensor = None
    del objs
    for ptr in ptrs:
        lmc_ops.free_pinned_ptr(ptr)


def _median_ms(times):
    return statistics.median(times)


def _run_store(conn, objs, starts, ends, kvcaches, slot_mapping):
    conn.batched_from_gpu(
        objs,
        starts,
        ends,
        kvcaches=kvcaches,
        slot_mapping=slot_mapping,
    )


def _measure_wall_ms(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def _measure_stages(conn, kvcaches, slot_mapping, iters=7):
    """Time extraction, async AES, legacy sync AES, and async D2H individually."""
    # Ensure pointers/key/pipeline slots are initialized.
    if conn._pipeline_slots is None:
        with torch.npu.stream(conn.store_stream):
            conn.initialize_kvcaches_ptr(kvcaches=kvcaches)
            conn._initialize_pointers(conn.kvcaches)
        conn._init_encryption_key()
        conn._ensure_store_pipeline_slots(torch.Size(CHUNK_SHAPE), torch.float16)

    slot = conn._pipeline_slots[0]
    key = conn._encryption_key
    kv_cache_pointers = conn._initialize_pointers(conn.kvcaches)
    store_stream = conn.store_stream
    copy_stream = conn._ensure_store_copy_stream()
    m = slice(0, CHUNK_TOKENS)

    # 1) extraction stage (event timing on store_stream)
    extract_times = []
    for _ in range(iters):
        e1 = torch.npu.Event(enable_timing=True)
        e2 = torch.npu.Event(enable_timing=True)
        with torch.npu.stream(store_stream):
            e1.record(store_stream)
            lmc_ops.multi_layer_kv_transfer(
                slot["plain"],
                kv_cache_pointers,
                slot_mapping[m],
                conn.kvcaches_device,
                conn.page_buffer_size,
                True,
                conn.use_mla,
                conn.kv_format.value,
                conn.kv_lora_rank,
                conn.qk_rope_head_dim,
                conn.dsa_head_dim,
            )
            e2.record(store_stream)
        store_stream.synchronize()
        extract_times.append(e1.elapsed_time(e2))

    # 2) async AES kernel (event timing)
    aes_async_times = []
    for _ in range(iters):
        e1 = torch.npu.Event(enable_timing=True)
        e2 = torch.npu.Event(enable_timing=True)
        with torch.npu.stream(store_stream):
            e1.record(store_stream)
            aes_ctr_encrypt_out_async(
                slot["plain"], key, slot["cipher"], slot["workspace"]
            )
            e2.record(store_stream)
        store_stream.synchronize()
        aes_async_times.append(e1.elapsed_time(e2))

    # 3) legacy sync AES wall time (includes output allocation/copyback + sync)
    legacy_aes_times = []
    for _ in range(iters):
        dec = slot["cipher"].clone()
        t0 = time.perf_counter()
        aes_ctr_encrypt(dec, key)
        torch.npu.synchronize()
        legacy_aes_times.append((time.perf_counter() - t0) * 1000.0)
        del dec

    # 4) async D2H to pinned host memory (event timing on copy_stream)
    host_dst, host_ptr = _alloc_pinned(CHUNK_SHAPE, torch.float16)
    d2h_times = []
    try:
        for _ in range(iters):
            e1 = torch.npu.Event(enable_timing=True)
            e2 = torch.npu.Event(enable_timing=True)
            with torch.npu.stream(copy_stream):
                e1.record(copy_stream)
                d2h_copy_async(host_dst, slot["cipher"])
                e2.record(copy_stream)
            copy_stream.synchronize()
            d2h_times.append(e1.elapsed_time(e2))
    finally:
        del host_dst
        lmc_ops.free_pinned_ptr(host_ptr)

    return {
        "extract_ms": _median_ms(extract_times),
        "aes_async_event_ms": _median_ms(aes_async_times),
        "aes_legacy_sync_wall_ms": _median_ms(legacy_aes_times),
        "d2h_event_ms": _median_ms(d2h_times),
        "samples": {
            "extract_ms": extract_times,
            "aes_async_event_ms": aes_async_times,
            "aes_legacy_sync_wall_ms": legacy_aes_times,
            "d2h_event_ms": d2h_times,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks", type=str, default="1,2,4,8")
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--output",
        type=str,
        default="/workspace/kvcache-dev/benchmark_results/pipeline_benchmark.json",
    )
    args = parser.parse_args()

    chunks_list = [int(x) for x in args.chunks.split(",") if x.strip()]
    max_chunks = max(chunks_list)
    max_tokens = max_chunks * CHUNK_TOKENS
    num_blocks = (max_tokens + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_slots = num_blocks * BLOCK_SIZE

    print("=" * 72)
    print("AccLLM Store Pipeline Benchmark")
    print("=" * 72)
    print(
        f"chunk_shape={CHUNK_SHAPE} fp16 chunk_bytes={CHUNK_BYTES} "
        f"({CHUNK_BYTES / 1024 / 1024:.2f} MiB)"
    )
    print(
        f"num_blocks={num_blocks}, block_size={BLOCK_SIZE}, "
        f"iters={args.iters}, warmup={args.warmup}"
    )

    torch.manual_seed(0)
    kvcaches = [
        torch.randn(
            2,
            num_blocks,
            BLOCK_SIZE,
            NUM_HEADS,
            HEAD_SIZE,
            dtype=torch.float16,
            device="npu",
        )
        for _ in range(NUM_LAYERS)
    ]
    slot_mapping = torch.arange(total_slots, dtype=torch.int32, device="npu")

    conn = VLLMPagedMemNPUConnectorV2(
        hidden_dim_size=HIDDEN,
        num_layers=NUM_LAYERS,
        use_gpu=False,
        use_mla=False,
    )
    conn._encryption_enabled = True
    conn._pipeline_enabled = True

    stages = _measure_stages(conn, kvcaches, slot_mapping)
    print("\n--- Stage timings (median, single chunk) ---")
    print(f"  extract              : {stages['extract_ms']:.3f} ms")
    print(f"  aes async (event)    : {stages['aes_async_event_ms']:.3f} ms")
    print(f"  aes legacy sync wall : {stages['aes_legacy_sync_wall_ms']:.3f} ms")
    print(f"  d2h async (event)    : {stages['d2h_event_ms']:.3f} ms")
    print(
        "  sum(extract+aes+d2h) : "
        f"{stages['extract_ms'] + stages['aes_async_event_ms'] + stages['d2h_event_ms']:.3f} ms"
    )

    results = []
    print("\n--- Store latency: legacy (ACCLLM_PIPELINE=0) vs pipeline (1) ---")
    print(
        f"{'chunks':>6} {'legacy_ms':>10} {'pipe_ms':>10} "
        f"{'speedup':>8} {'saved_ms':>9} {'legacy_GB/s':>11} {'pipe_GB/s':>10}"
    )
    for nchunks in chunks_list:
        objs, ptrs = _make_objs(nchunks)
        starts = [i * CHUNK_TOKENS for i in range(nchunks)]
        ends = [(i + 1) * CHUNK_TOKENS for i in range(nchunks)]
        try:
            conn._pipeline_enabled = False
            legacy_times = _measure_wall_ms(
                lambda: _run_store(
                    conn, objs, starts, ends, kvcaches, slot_mapping
                ),
                args.warmup,
                args.iters,
            )
            conn._pipeline_enabled = True
            pipe_times = _measure_wall_ms(
                lambda: _run_store(
                    conn, objs, starts, ends, kvcaches, slot_mapping
                ),
                args.warmup,
                args.iters,
            )
        finally:
            _free_objs(objs, ptrs)

        legacy_ms = _median_ms(legacy_times)
        pipe_ms = _median_ms(pipe_times)
        total_bytes = nchunks * CHUNK_BYTES
        speedup = legacy_ms / pipe_ms if pipe_ms > 0 else 0.0
        saved_ms = legacy_ms - pipe_ms
        row = {
            "chunks": nchunks,
            "tokens": nchunks * CHUNK_TOKENS,
            "total_bytes": total_bytes,
            "legacy_ms_median": legacy_ms,
            "pipeline_ms_median": pipe_ms,
            "speedup": speedup,
            "saved_ms": saved_ms,
            "legacy_GBps": total_bytes / (legacy_ms / 1000.0) / 1024**3
            if legacy_ms > 0
            else 0.0,
            "pipeline_GBps": total_bytes / (pipe_ms / 1000.0) / 1024**3
            if pipe_ms > 0
            else 0.0,
            "legacy_ms_samples": legacy_times,
            "pipeline_ms_samples": pipe_times,
        }
        results.append(row)
        print(
            f"{nchunks:>6} {legacy_ms:>10.3f} {pipe_ms:>10.3f} "
            f"{speedup:>8.3f} {saved_ms:>9.3f} "
            f"{row['legacy_GBps']:>11.3f} {row['pipeline_GBps']:>10.3f}"
        )

    payload = {
        "config": {
            "num_layers": NUM_LAYERS,
            "num_heads": NUM_HEADS,
            "head_size": HEAD_SIZE,
            "chunk_tokens": CHUNK_TOKENS,
            "chunk_shape": list(CHUNK_SHAPE),
            "chunk_bytes": CHUNK_BYTES,
            "iters": args.iters,
            "warmup": args.warmup,
            "pipeline_depth": conn._pipeline_depth,
            "env": {
                "ACCLLM_ENCRYPTION": os.environ.get("ACCLLM_ENCRYPTION"),
                "ACCLLM_PIPELINE": os.environ.get("ACCLLM_PIPELINE"),
            },
        },
        "stages_ms": stages,
        "results": results,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved JSON: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
