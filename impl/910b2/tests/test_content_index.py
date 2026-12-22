#!/usr/bin/env python3
"""Unit tests for AccLLM encrypted-token content index (Layer 3 prototype)."""

import os
import subprocess
import sys
from types import SimpleNamespace

os.environ["ACCLLM_ENCRYPTION"] = "1"
os.environ["ACCLLM_TOKEN_KEY"] = "00112233445566778899aabbccddeeff"
os.environ["ACCLLM_INDEX_KEY"] = (
    "ffeeddccbbaa9988776655443322110000112233445566778899aabbccddeeff"
)
sys.path.insert(0, "/workspace/LMCache-Ascend")

import torch
import torch_npu

torch.npu.set_device(
    int(os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0").split(",")[0] or 0)
)

import lmcache_ascend
import lmcache.v1.token_database as token_database
from lmcache_ascend.v1.crypto import content_index as ci


def test_keys_and_enable_state():
    assert ci.is_enabled() is True
    sources = ci.get_key_sources()
    assert sources.get("K_token") == "ACCLLM_TOKEN_KEY"
    assert sources.get("K_idx") == "ACCLLM_INDEX_KEY"
    # bad key length validation (pure helper)
    try:
        ci.make_token_key_tensor(b"\x00" * 15)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for 15-byte K_token")
    print("  [PASS] content index enabled and key config validated")


def test_token_encryption_determinism_and_key_separation():
    tokens = list(range(1, 257))
    key_a = ci.make_token_key_tensor(bytes(range(16)))
    key_b = ci.make_token_key_tensor(bytes(range(16, 32)))

    c1 = ci.encrypt_token_ids(tokens, token_key_npu=key_a)
    c2 = ci.encrypt_token_ids(tokens, token_key_npu=key_a)
    c3 = ci.encrypt_token_ids(tokens, token_key_npu=key_b)

    assert c1 == c2, "same tokens + same K_token must give same ciphertext"
    assert c1 != c3, "different K_token must give different ciphertext"
    assert c1 != ci.canonical_token_bytes(tokens), "ciphertext must differ from tokens"
    assert len(c1) >= 256, "ciphertext must satisfy AES op minimum size"

    # different token sequence -> different ciphertext
    c4 = ci.encrypt_token_ids(tokens[:-1] + [999], token_key_npu=key_a)
    assert c4 != c1
    print("  [PASS] token_ids encryption deterministic and K_token-sensitive")


def test_cpu_hash_semantics_and_key_separation():
    tokens = [10, 20, 30, 40, 50]
    key_a = ci.make_token_key_tensor(bytes(range(16)))
    key_b = ci.make_token_key_tensor(bytes(range(16, 32)))
    idx_a = bytes(range(32))
    idx_b = bytes(range(32, 64))

    c_a = ci.encrypt_token_ids(tokens, token_key_npu=key_a)
    c_b = ci.encrypt_token_ids(tokens, token_key_npu=key_b)

    init_a = ci.initial_prefix_hash(idx_a)
    h_a = ci.compute_chunk_hash(c_a, init_a, None, len(tokens), idx_a)
    h_a_again = ci.compute_chunk_hash(c_a, init_a, None, len(tokens), idx_a)
    assert h_a == h_a_again, "hash must be deterministic"
    assert isinstance(h_a, int) and 0 <= h_a < (1 << 64)

    # prefix=None uses deterministic initial sentinel
    h_none = ci.compute_chunk_hash(c_a, None, None, len(tokens), idx_a)
    assert h_none == h_a

    # different index key / token key / prefix / extra / token_count -> different
    assert ci.compute_chunk_hash(c_a, init_a, None, len(tokens), idx_b) != h_a
    assert ci.compute_chunk_hash(c_b, init_a, None, len(tokens), idx_a) != h_a
    assert ci.compute_chunk_hash(c_a, h_a, None, len(tokens), idx_a) == ci.compute_chunk_hash(
        c_a, h_a, None, len(tokens), idx_a
    )
    assert ci.compute_chunk_hash(c_a, h_a, None, len(tokens), idx_a) != h_a
    assert ci.compute_chunk_hash(c_a, init_a, ("tag", 1), len(tokens), idx_a) != h_a
    assert ci.compute_chunk_hash(c_a, init_a, None, len(tokens) + 1, idx_a) != h_a
    assert ci.initial_prefix_hash(idx_a) != ci.initial_prefix_hash(idx_b)
    assert ci.initial_prefix_hash(idx_a) == init_a
    print("  [PASS] CPU HMAC semantics, prefix chain inputs and key separation")


def test_token_database_integration_and_prefix_chain():
    assert getattr(token_database.TokenDatabase, "_acc_content_index_patched", False)
    assert getattr(
        token_database.ChunkedTokenDatabase, "_acc_content_index_patched", False
    )

    metadata = SimpleNamespace(
        model_name="test-model",
        world_size=1,
        worker_id=0,
        kv_dtype=torch.float16,
    )
    db = token_database.ChunkedTokenDatabase(None, metadata)
    assert db._get_init_hash() == ci.initial_prefix_hash()

    tokens = list(range(100, 100 + 300))
    # 300 tokens -> chunks [0:256] and [256:300] (config None -> save_unfull_chunk True)
    results = list(db.process_tokens(tokens, make_key=False))
    assert len(results) == 2, f"expected 2 chunks, got {len(results)}"
    (s0, e0, h0), (s1, e1, h1) = results
    assert (s0, e0) == (0, 256) and (s1, e1) == (256, 300)

    prefix = ci.initial_prefix_hash()
    exp0 = ci.hash_token_chunk(tokens[0:256], prefix)
    exp1 = ci.hash_token_chunk(tokens[256:300], exp0)
    assert h0 == exp0, "chunk0 hash mismatch"
    assert h1 == exp1, "chunk1 prefix-chained hash mismatch"
    assert db._hash_tokens(tokens[0:256], prefix) == exp0

    keyed = list(db.process_tokens(tokens, make_key=True))
    assert len(keyed) == 2
    k0 = keyed[0][2]
    assert k0.chunk_hash == exp0
    assert k0.chunk_hash_hex == f"{exp0:x}"
    assert k0.model_name == "test-model"
    assert k0.dtype == torch.float16
    print("  [PASS] TokenDatabase patch, prefix chain and CacheEngineKey integration")


def _run_subprocess(code: str, env_overrides: dict[str, str]) -> str:
    env = os.environ.copy()
    env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"subprocess failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("RESULT:")]
    assert lines, f"no RESULT line in subprocess output:\n{proc.stdout}\n{proc.stderr}"
    return lines[-1][len("RESULT:") :]


def test_cross_process_consistency_and_disable_fallback():
    local_h = ci.hash_token_chunk([1, 2, 3, 4, 5], ci.initial_prefix_hash())
    code = (
        "import sys\n"
        "sys.path.insert(0, '/workspace/LMCache-Ascend')\n"
        "import os\n"
        "os.environ.setdefault('ASCEND_RT_VISIBLE_DEVICES','0')\n"
        "import torch, torch_npu\n"
        "torch.npu.set_device(0)\n"
        "import lmcache_ascend\n"
        "from lmcache_ascend.v1.crypto import content_index as ci\n"
        "h = ci.hash_token_chunk([1,2,3,4,5], ci.initial_prefix_hash())\n"
        "print(f'RESULT:{h}')\n"
    )
    h1 = int(_run_subprocess(code, {"PYTHONHASHSEED": "1"}))
    h2 = int(_run_subprocess(code, {"PYTHONHASHSEED": "2"}))
    assert h1 == local_h and h2 == local_h, (
        f"cross-process content hash mismatch: local={local_h}, h1={h1}, h2={h2}"
    )

    disabled_code = (
        "import sys\n"
        "sys.path.insert(0, '/workspace/LMCache-Ascend')\n"
        "import lmcache_ascend\n"
        "import lmcache.v1.token_database as td\n"
        "from lmcache_ascend.v1.crypto import content_index as ci\n"
        "patched = bool(getattr(td.TokenDatabase, '_acc_content_index_patched', False))\n"
        "print(f'RESULT:{ci.is_enabled()}:{patched}')\n"
    )
    disabled = _run_subprocess(
        disabled_code,
        {"ACCLLM_ENCRYPTION": "0", "PYTHONHASHSEED": "7"},
    )
    assert disabled == "False:False", (
        f"expected content index disabled without patch, got {disabled}"
    )
    print("  [PASS] cross-process consistency and ACCLLM_ENCRYPTION=0 fallback")


def test_npu_token_hash_provider_placeholder():
    assert ci.TokenHashProvider.available() is False
    try:
        ci.TokenHashProvider.compute([1, 2, 3], None, None)
    except NotImplementedError:
        pass
    else:
        raise AssertionError("expected NotImplementedError for placeholder provider")
    print("  [PASS] NPU TokenHash provider interface placeholder documented")


def main():
    print("=== Encrypted Content Index Unit Tests ===\n")
    tests = [
        ("keys and enable state", test_keys_and_enable_state),
        (
            "token encryption determinism/key separation",
            test_token_encryption_determinism_and_key_separation,
        ),
        ("CPU hash semantics/key separation", test_cpu_hash_semantics_and_key_separation),
        (
            "TokenDatabase integration/prefix chain",
            test_token_database_integration_and_prefix_chain,
        ),
        (
            "cross-process consistency/fallback",
            test_cross_process_consistency_and_disable_fallback,
        ),
        ("NPU TokenHash provider placeholder", test_npu_token_hash_provider_placeholder),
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
