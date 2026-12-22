#!/usr/bin/env python3
"""Benchmark for encrypted-token content index (Layer 3 prototype).

Measures:
- NPU token_ids encryption (K_token) latency
- CPU HMAC chunk hash latency (with precomputed ciphertext)
- Full content-index path (NPU encrypt + CPU HMAC) per chunk/request
- Baseline CPU builtin hash (current LMCache fallback) for comparison
"""

import argparse
import hashlib
import hmac
import json
import os
import statistics
import sys
import time

os.environ["ACCLLM_ENCRYPTION"] = "1"
os.environ.setdefault("ACCLLM_TOKEN_KEY", "00112233445566778899aabbccddeeff")
os.environ.setdefault(
    "ACCLLM_INDEX_KEY",
    "ffeeddccbbaa9988776655443322110000112233445566778899aabbccddeeff",
)
sys.path.insert(0, "/workspace/LMCache-Ascend")

import torch
import torch_npu

torch.npu.set_device(
    int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0] or 0)
)

import lmcache_ascend
from lmcache_ascend.v1.crypto import content_index as ci

CHUNK_TOKENS = 256


def _median_ms(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times), times


def _cpu_builtin_hash_chain(chunks, prefix):
    h = prefix
    for chunk in chunks:
        h = hash((h, tuple(chunk), ()))
    return h


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--output",
        type=str,
        default="/workspace/kvcache-dev/benchmark_results/content_index_benchmark.json",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("AccLLM Encrypted Content Index Benchmark")
    print("=" * 72)
    print(
        f"keys sources={ci.get_key_sources()} chunk_tokens={CHUNK_TOKENS} "
        f"iters={args.iters} warmup={args.warmup}"
    )

    token_key = ci.make_token_key_tensor(
        bytes.fromhex(os.environ["ACCLLM_TOKEN_KEY"])
    )
    idx_key = bytes.fromhex(os.environ["ACCLLM_INDEX_KEY"])
    init_hash = ci.initial_prefix_hash(idx_key)

    single_tokens = list(range(100, 100 + CHUNK_TOKENS))
    single_cipher = ci.encrypt_token_ids(single_tokens, token_key_npu=token_key)
    single_prefix = init_hash

    encrypt_ms, encrypt_samples = _median_ms(
        lambda: ci.encrypt_token_ids(single_tokens, token_key_npu=token_key),
        args.warmup,
        args.iters,
    )
    cpu_hmac_ms, cpu_hmac_samples = _median_ms(
        lambda: ci.compute_chunk_hash(
            single_cipher, single_prefix, None, CHUNK_TOKENS, idx_key
        ),
        args.warmup,
        args.iters,
    )
    full_ms, full_samples = _median_ms(
        lambda: ci.hash_token_chunk(
            single_tokens,
            single_prefix,
            None,
            token_key_npu=token_key,
            index_key_bytes=idx_key,
        ),
        args.warmup,
        args.iters,
    )
    builtin_ms, builtin_samples = _median_ms(
        lambda: hash((single_prefix, tuple(single_tokens), ())),
        args.warmup,
        args.iters,
    )

    print("\n--- Single chunk (256 tokens) ---")
    print(f"  NPU encrypt token_ids : {encrypt_ms:.3f} ms")
    print(f"  CPU HMAC only         : {cpu_hmac_ms:.3f} ms")
    print(f"  full content index    : {full_ms:.3f} ms")
    print(f"  CPU builtin hash      : {builtin_ms:.3f} ms")

    results = []
    print("\n--- Per-request multi-chunk chain ---")
    print(
        f"{'chunks':>6} {'tokens':>7} {'content_index_ms':>17} "
        f"{'builtin_ms':>11} {'overhead_ms':>12}"
    )
    for nchunks in [1, 2, 4]:
        chunks = [
            list(range(100 + i * CHUNK_TOKENS, 100 + (i + 1) * CHUNK_TOKENS))
            for i in range(nchunks)
        ]
        total_tokens = nchunks * CHUNK_TOKENS

        def _full_chain():
            prefix = init_hash
            for chunk in chunks:
                prefix = ci.hash_token_chunk(
                    chunk,
                    prefix,
                    None,
                    token_key_npu=token_key,
                    index_key_bytes=idx_key,
                )
            return prefix

        def _builtin_chain():
            return _cpu_builtin_hash_chain(chunks, init_hash)

        ci_ms, ci_samples = _median_ms(_full_chain, args.warmup, args.iters)
        bi_ms, bi_samples = _median_ms(_builtin_chain, args.warmup, args.iters)
        row = {
            "chunks": nchunks,
            "tokens": total_tokens,
            "content_index_ms_median": ci_ms,
            "builtin_ms_median": bi_ms,
            "overhead_ms": ci_ms - bi_ms,
            "content_index_ms_samples": ci_samples,
            "builtin_ms_samples": bi_samples,
        }
        results.append(row)
        print(
            f"{nchunks:>6} {total_tokens:>7} {ci_ms:>17.3f} "
            f"{bi_ms:>11.3f} {ci_ms - bi_ms:>12.3f}"
        )

    payload = {
        "config": {
            "chunk_tokens": CHUNK_TOKENS,
            "iters": args.iters,
            "warmup": args.warmup,
            "env": {
                "ACCLLM_ENCRYPTION": os.environ.get("ACCLLM_ENCRYPTION"),
                "token_key_source": ci.get_key_sources().get("K_token"),
                "index_key_source": ci.get_key_sources().get("K_idx"),
            },
        },
        "single_chunk_ms": {
            "npu_token_encrypt_ms": encrypt_ms,
            "cpu_hmac_only_ms": cpu_hmac_ms,
            "full_content_index_ms": full_ms,
            "cpu_builtin_hash_ms": builtin_ms,
            "samples": {
                "npu_token_encrypt_ms": encrypt_samples,
                "cpu_hmac_only_ms": cpu_hmac_samples,
                "full_content_index_ms": full_samples,
                "cpu_builtin_hash_ms": builtin_samples,
            },
        },
        "multi_chunk": results,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved JSON: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
