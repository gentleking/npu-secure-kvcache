#!/usr/bin/env python3
"""Unit tests for the AccLLM store pipeline in VLLMPagedMemNPUConnectorV2.

Verifies:
1. Pipelined store ciphertext is byte-equal to the legacy per-chunk path.
2. Pipelined ciphertext decrypts to the expected plaintext KV bytes.
3. Multi-chunk shapes, chunk-count variants, shape changes, slot reuse and
   single-chunk fallback behave correctly.
4. Pipeline flag defaults to enabled and can be disabled.
"""

import ctypes
import os
import sys
from types import SimpleNamespace

os.environ["ACCLLM_ENCRYPTION"] = "1"
os.environ.setdefault("ACCLLM_PIPELINE", "1")
sys.path.insert(0, "/workspace/LMCache-Ascend")

import numpy as np
import torch
import torch_npu

# lmcache's parent connector uses torch.cuda.Stream(); vLLM-Ascend monkeypatches
# it to torch.npu.Stream at runtime. Do the same for standalone unit tests.
torch.cuda.Stream = torch.npu.Stream
torch.npu.set_device(
    int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0] or 0)
)

from lmcache.v1.memory_management import MemoryFormat

import lmcache_ascend.c_ops as lmc_ops
from lmcache_ascend.v1.crypto import aes_ctr_encrypt
from lmcache_ascend.v1.npu_connector.npu_connectors import (
    VLLMPagedMemNPUConnectorV2,
)

NUM_LAYERS = 4
NUM_HEADS = 4
HEAD_SIZE = 128
HIDDEN = NUM_HEADS * HEAD_SIZE
BLOCK_SIZE = 128
NUM_BLOCKS = 24  # 3072 slots, enough for all test cases
TOTAL_SLOTS = NUM_BLOCKS * BLOCK_SIZE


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


def _make_connector(pipeline=None, encryption=None):
    conn = VLLMPagedMemNPUConnectorV2(
        hidden_dim_size=HIDDEN,
        num_layers=NUM_LAYERS,
        use_gpu=False,
        use_mla=False,
    )
    if pipeline is not None:
        conn._pipeline_enabled = pipeline
    if encryption is not None:
        conn._encryption_enabled = encryption
    return conn


def _make_kvcaches(seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return [
        torch.randn(
            2,
            NUM_BLOCKS,
            BLOCK_SIZE,
            NUM_HEADS,
            HEAD_SIZE,
            generator=gen,
            dtype=torch.float16,
        ).to("npu")
        for _ in range(NUM_LAYERS)
    ]


def _make_objs(chunk_tokens):
    objs = []
    ptrs = []
    for nt in chunk_tokens:
        tensor, ptr = _alloc_pinned((2, NUM_LAYERS, nt, HIDDEN), torch.float16)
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


def _run_batch(conn, kvcaches, slot_mapping, chunk_tokens):
    starts = []
    ends = []
    pos = 0
    for nt in chunk_tokens:
        starts.append(pos)
        ends.append(pos + nt)
        pos += nt
    objs, ptrs = _make_objs(chunk_tokens)
    conn.batched_from_gpu(
        objs,
        starts,
        ends,
        kvcaches=kvcaches,
        slot_mapping=slot_mapping,
    )
    return objs, ptrs


def _decrypt_to_bytes(cipher_objs, key):
    result = []
    for obj in cipher_objs:
        ct = obj.tensor.to("npu")
        aes_ctr_encrypt(ct, key)
        torch.npu.synchronize()
        result.append(_bytes(ct))
    return result


def _slot_mapping():
    return torch.arange(TOTAL_SLOTS, dtype=torch.int32, device="npu")


def test_pipeline_default_on():
    conn = _make_connector()
    assert conn._encryption_enabled is True, "test requires ACCLLM_ENCRYPTION=1"
    assert conn._pipeline_enabled is True, "ACCLLM_PIPELINE default should be on"
    assert conn._pipeline_depth >= 2
    print("  [PASS] encryption and pipeline default enabled, depth >= 2")


def test_pipeline_equivalence_and_roundtrip():
    conn = _make_connector(pipeline=True, encryption=True)
    plain_conn = _make_connector(pipeline=False, encryption=False)
    kvcaches = _make_kvcaches(seed=1)
    slot_mapping = _slot_mapping()

    cases = [
        ("2 chunks", [256, 256]),
        ("3 chunks", [256, 256, 256]),
        ("4 chunks", [256, 256, 256, 256]),
        ("mixed shape", [256, 256, 128, 256, 64]),
    ]
    for name, chunk_tokens in cases:
        # Expected plaintext KV bytes (plain path, no encryption).
        plain_objs, plain_ptrs = _run_batch(
            plain_conn, kvcaches, slot_mapping, chunk_tokens
        )
        plain_bytes = [_bytes(o.tensor) for o in plain_objs]

        # Legacy encrypted path (baseline).
        conn._pipeline_enabled = False
        legacy_objs, legacy_ptrs = _run_batch(
            conn, kvcaches, slot_mapping, chunk_tokens
        )
        legacy_bytes = [_bytes(o.tensor) for o in legacy_objs]
        assert all(a != b for a, b in zip(legacy_bytes, plain_bytes)), (
            "legacy ciphertext should differ from plaintext"
        )

        # Pipeline encrypted path.
        conn._pipeline_enabled = True
        pipe_objs, pipe_ptrs = _run_batch(
            conn, kvcaches, slot_mapping, chunk_tokens
        )
        pipe_bytes = [_bytes(o.tensor) for o in pipe_objs]
        assert conn._pipeline_slots is not None, "pipeline slots should be allocated"
        for i, (lb, pb) in enumerate(zip(legacy_bytes, pipe_bytes)):
            assert lb == pb, f"{name}: chunk {i} pipeline != legacy ciphertext"
            assert pb != plain_bytes[i], f"{name}: chunk {i} ciphertext == plaintext"

        # Independent check: decrypt pipeline ciphertext -> expected plaintext.
        dec_bytes = _decrypt_to_bytes(pipe_objs, conn._encryption_key)
        for i, (db, exp) in enumerate(zip(dec_bytes, plain_bytes)):
            assert db == exp, f"{name}: chunk {i} decrypt(pipeline) != plaintext"

        print(f"  [PASS] {name}: pipeline == legacy ciphertext, decrypt matches plaintext")

        _free_objs(plain_objs, plain_ptrs)
        _free_objs(legacy_objs, legacy_ptrs)
        _free_objs(pipe_objs, pipe_ptrs)


def test_pipeline_slot_reuse_repeated_batches():
    conn = _make_connector(pipeline=True, encryption=True)
    plain_conn = _make_connector(pipeline=False, encryption=False)
    slot_mapping = _slot_mapping()
    tokens = [256, 256, 256]

    for round_idx in range(3):
        kvcaches = _make_kvcaches(seed=10 + round_idx)
        plain_objs, plain_ptrs = _run_batch(
            plain_conn, kvcaches, slot_mapping, tokens
        )
        plain_bytes = [_bytes(o.tensor) for o in plain_objs]

        conn._pipeline_enabled = True
        pipe_objs, pipe_ptrs = _run_batch(
            conn, kvcaches, slot_mapping, tokens
        )
        pipe_bytes = [_bytes(o.tensor) for o in pipe_objs]
        dec_bytes = _decrypt_to_bytes(pipe_objs, conn._encryption_key)
        for i in range(len(tokens)):
            assert pipe_bytes[i] != plain_bytes[i]
            assert dec_bytes[i] == plain_bytes[i], (
                f"round {round_idx}: chunk {i} decrypt mismatch on slot reuse"
            )
        print(f"  [PASS] repeated batch round {round_idx}: slot reuse correct")
        _free_objs(plain_objs, plain_ptrs)
        _free_objs(pipe_objs, pipe_ptrs)


def test_single_chunk_fallback():
    conn = _make_connector(pipeline=True, encryption=True)
    plain_conn = _make_connector(pipeline=False, encryption=False)
    kvcaches = _make_kvcaches(seed=20)
    slot_mapping = _slot_mapping()

    plain_objs, plain_ptrs = _run_batch(plain_conn, kvcaches, slot_mapping, [256])
    plain_bytes = [_bytes(o.tensor) for o in plain_objs]

    conn._pipeline_enabled = True
    mobjs, ptrs = _run_batch(conn, kvcaches, slot_mapping, [256])
    assert conn._pipeline_slots is None, "single chunk should fall back to legacy path"
    dec_bytes = _decrypt_to_bytes(mobjs, conn._encryption_key)
    assert dec_bytes[0] == plain_bytes[0], "single chunk fallback decrypt mismatch"
    print("  [PASS] single chunk falls back and decrypts correctly")
    _free_objs(plain_objs, plain_ptrs)
    _free_objs(mobjs, ptrs)


def test_plain_mode_unaffected():
    plain_conn = _make_connector(pipeline=True, encryption=False)
    kvcaches = _make_kvcaches(seed=30)
    slot_mapping = _slot_mapping()
    objs, ptrs = _run_batch(plain_conn, kvcaches, slot_mapping, [256, 256])
    assert plain_conn._pipeline_slots is None, "plain mode should not allocate pipeline"
    print("  [PASS] plain mode does not enter encrypted pipeline")
    _free_objs(objs, ptrs)


def main():
    print("=== Store Pipeline Unit Tests ===\n")
    tests = [
        ("pipeline default on", test_pipeline_default_on),
        ("pipeline equivalence & roundtrip", test_pipeline_equivalence_and_roundtrip),
        ("slot reuse repeated batches", test_pipeline_slot_reuse_repeated_batches),
        ("single chunk fallback", test_single_chunk_fallback),
        ("plain mode unaffected", test_plain_mode_unaffected),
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
