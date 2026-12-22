"""
AccLLM content-index (Layer 3) implementation.

方案（当前原型）:
    1. NPU 使用独立的 token 加密密钥 ``K_token`` 对当前 chunk 的 token_ids
       做确定性加密，得到加密后的 token 字节 ``C``；
    2. CPU 使用独立的内容索引密钥 ``K_idx`` 对规范化输入
       ``(domain, token_count, prefix_hash, C, extra_keys)`` 计算 HMAC-SHA256，
       取前 8 字节作为 64-bit int ``chunk_hash``；
    3. ``K_token`` 只用于 NPU 算子（不下发），``K_idx`` 只在 CPU 侧用于 HMAC；
       ``K_kv`` 仍为 KV Cache AES-CTR 密钥，三者职责分离。

备注（可选 NPU 哈希算子/接口）:
    NPU 侧可提供独立的哈希算子/接口来替代本模块第二步（或同时完成加密+哈希），
    例如 ``TokenHash``（ACLNN: ``aclnnTokenHashGetWorkspaceSize`` /
    ``aclnnTokenHash``；PyTorch/C extension: ``torch.ops.aes_ctr.token_hash``）：
        输入: token_ids / prefix_hash / 规范元数据 / 索引密钥（或 key slot）
        输出: 64-bit/128-bit chunk_hash（NPU tensor，D2H 仅返回 hash）
    当前实现先用现有 NPU AES-CTR 算子加密 token_ids + CPU HMAC，保持 LMCache
    ``CacheEngineKey.chunk_hash: int`` 接口兼容；后续可在
    ``TokenHashProvider`` 处替换为 NPU 哈希算子，LMCache 侧调用方式不变。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import struct
import threading
from typing import Any, Optional, Sequence

import numpy as np
import torch

from lmcache.logging import init_logger

logger = init_logger(__name__)

# 与 npu_connectors 一致：import 时读取一次，修改需重启进程
_ENABLED = os.environ.get("ACCLLM_ENCRYPTION", "0") == "1"

_DOMAIN = b"AccLLM-ContentIndex-v1"
_NONE_HASH_DOMAIN = b"AccLLM-ContentIndex-NONE-HASH-v1"
_TOKEN_KEY_SIZE = 16  # AES-128
_INDEX_KEY_SIZE = 32  # HMAC-SHA256 key
_MIN_CIPHER_BYTES = 256  # 现有 AES-CTR kernel 最小输入（128 fp16 元素）

_TOKEN_KEY_ENV = "ACCLLM_TOKEN_KEY"
_TOKEN_KEY_FILE_ENV = "ACCLLM_TOKEN_KEY_FILE"
_INDEX_KEY_ENV = "ACCLLM_INDEX_KEY"
_INDEX_KEY_FILE_ENV = "ACCLLM_INDEX_KEY_FILE"

_lock = threading.Lock()
_token_key_bytes: Optional[bytes] = None
_index_key_bytes: Optional[bytes] = None
_token_key_npu: Optional[torch.Tensor] = None
_token_key_device: Optional[torch.device] = None
_key_sources: dict[str, str] = {}


def is_enabled() -> bool:
    """内容索引是否随 ``ACCLLM_ENCRYPTION=1`` 启用。"""
    return _ENABLED


def _read_hex_key(env_name: str, file_env_name: str, size: int, label: str) -> tuple[bytes, str]:
    file_path = os.environ.get(file_env_name, "").strip()
    if file_path:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
        except OSError as exc:
            raise RuntimeError(
                f"failed to read {label} key file {file_path!r}: {exc}"
            ) from exc
        source = file_env_name
    else:
        raw = os.environ.get(env_name, "").strip()
        source = env_name if raw else "random"

    if not raw:
        return os.urandom(size), "random"

    if raw.startswith(("0x", "0X")):
        raw = raw[2:]
    try:
        key = bytes.fromhex(raw)
    except ValueError as exc:
        raise ValueError(
            f"{label} key from {source} is not valid hex"
        ) from exc
    if len(key) != size:
        raise ValueError(
            f"{label} key from {source} must be {size} bytes "
            f"({size * 2} hex chars), got {len(key)} bytes"
        )
    return key, source


def _ensure_keys() -> None:
    global _token_key_bytes, _index_key_bytes, _key_sources
    if _token_key_bytes is not None and _index_key_bytes is not None:
        return
    with _lock:
        if _token_key_bytes is None:
            key, source = _read_hex_key(
                _TOKEN_KEY_ENV, _TOKEN_KEY_FILE_ENV, _TOKEN_KEY_SIZE, "K_token"
            )
            _token_key_bytes = key
            _key_sources["K_token"] = source
            if source == "random":
                logger.warning(
                    "AccLLM content index: K_token not configured, generated random "
                    "per-process key; set ACCLLM_TOKEN_KEY/ACCLLM_TOKEN_KEY_FILE for "
                    "cross-process consistency"
                )
        if _index_key_bytes is None:
            key, source = _read_hex_key(
                _INDEX_KEY_ENV, _INDEX_KEY_FILE_ENV, _INDEX_KEY_SIZE, "K_idx"
            )
            _index_key_bytes = key
            _key_sources["K_idx"] = source
            if source == "random":
                logger.warning(
                    "AccLLM content index: K_idx not configured, generated random "
                    "per-process key; set ACCLLM_INDEX_KEY/ACCLLM_INDEX_KEY_FILE for "
                    "cross-process consistency"
                )
        if _token_key_bytes == _index_key_bytes[: _TOKEN_KEY_SIZE]:
            logger.warning(
                "AccLLM content index: K_token and K_idx look identical; "
                "keys should be independent"
            )


def get_key_sources() -> dict[str, str]:
    """返回密钥来源（仅用于诊断，不包含密钥内容）。"""
    _ensure_keys()
    return dict(_key_sources)


def make_token_key_tensor(token_key_bytes: bytes) -> torch.Tensor:
    """将 16B K_token 字节序列包装为 NPU uint8 tensor。"""
    if len(token_key_bytes) != _TOKEN_KEY_SIZE:
        raise ValueError(
            f"K_token must be {_TOKEN_KEY_SIZE} bytes, got {len(token_key_bytes)}"
        )
    arr = np.frombuffer(token_key_bytes, dtype=np.uint8).copy()
    return torch.from_numpy(arr).to(device=torch.device("npu"))


def _get_token_key_npu() -> torch.Tensor:
    global _token_key_npu, _token_key_device
    _ensure_keys()
    device = torch.device("npu", torch.npu.current_device())
    if (
        _token_key_npu is None
        or _token_key_device != device
        or _token_key_npu.device != device
    ):
        with _lock:
            _token_key_npu = make_token_key_tensor(_token_key_bytes)  # type: ignore[arg-type]
            if _token_key_npu.device != device:
                _token_key_npu = _token_key_npu.to(device=device)
            _token_key_device = device
    return _token_key_npu


def _get_index_key_bytes() -> bytes:
    _ensure_keys()
    assert _index_key_bytes is not None
    return _index_key_bytes


def canonical_token_bytes(tokens: Any) -> bytes:
    """把 token_ids 序列编码为规范小端 uint32 字节流。"""
    if isinstance(tokens, torch.Tensor):
        token_list = tokens.detach().cpu().tolist()
    elif isinstance(tokens, (list, tuple)):
        token_list = list(tokens)
    else:
        token_list = list(tokens)
    if len(token_list) == 0:
        raise ValueError("cannot hash an empty token chunk")
    for tid in token_list:
        if not isinstance(tid, int):
            raise ValueError(f"token_id must be int, got {type(tid).__name__}")
        if tid < 0 or tid > 0xFFFFFFFF:
            raise ValueError(f"token_id out of uint32 range: {tid}")
    return np.asarray(token_list, dtype="<u4").tobytes()


def _pad_token_bytes(token_bytes: bytes) -> bytes:
    # 现有 AES-CTR 算子要求至少 256B（128 fp16 元素）；同时按 16B 对齐。
    padded_len = max(
        _MIN_CIPHER_BYTES, ((len(token_bytes) + 15) // 16) * 16
    )
    return token_bytes + b"\x00" * (padded_len - len(token_bytes))


def canonical_extra_bytes(extra_keys: Any) -> bytes:
    """规范化 extra_keys，避免不同进程/类型的序列化歧义。"""
    if extra_keys is None:
        return b""
    if isinstance(extra_keys, (tuple, list)) and len(extra_keys) == 0:
        return b""
    try:
        if isinstance(extra_keys, tuple):
            extra_keys = list(extra_keys)
        return json.dumps(
            extra_keys,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")
    except Exception as exc:
        raise ValueError(f"failed to canonicalize extra_keys: {exc}") from exc


def encrypt_token_ids(
    tokens: Any,
    token_key_npu: Optional[torch.Tensor] = None,
) -> bytes:
    """用 K_token 在 NPU 上确定性加密 token_ids，返回加密后的字节 C。

    说明：当前复用现有 AES-CTR 自定义算子（固定 IV=0），相同 token 序列 +
    相同 K_token 得到相同密文；固定 IV 的已知安全限制见文档。
    """
    if token_key_npu is None:
        token_key_npu = _get_token_key_npu()
    if token_key_npu.device.type != "npu":
        raise ValueError("K_token tensor must be on NPU")
    if token_key_npu.dtype != torch.uint8 or token_key_npu.numel() != _TOKEN_KEY_SIZE:
        raise ValueError("K_token tensor must be uint8[16]")

    token_bytes = canonical_token_bytes(tokens)
    padded = _pad_token_bytes(token_bytes)
    arr = np.frombuffer(padded, dtype=np.uint8).copy()
    plain_npu = torch.from_numpy(arr).to(device=token_key_npu.device)

    # 延迟导入，避免模块 import 时加载自定义算子
    from .aes_ctr import aes_ctr_encrypt

    aes_ctr_encrypt(plain_npu, token_key_npu)
    return plain_npu.cpu().numpy().tobytes()


def initial_prefix_hash(index_key_bytes: Optional[bytes] = None) -> int:
    """返回前缀链的确定性初始 sentinel（首块 prefix_hash）。"""
    key = index_key_bytes if index_key_bytes is not None else _get_index_key_bytes()
    if len(key) != _INDEX_KEY_SIZE:
        raise ValueError(f"K_idx must be {_INDEX_KEY_SIZE} bytes")
    digest = hmac.new(key, _NONE_HASH_DOMAIN, hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big")


def compute_chunk_hash(
    ciphertext: bytes,
    prefix_hash: Optional[int],
    extra_keys: Any,
    token_count: int,
    index_key_bytes: Optional[bytes] = None,
) -> int:
    """CPU 侧：对加密后的 token_ids 字节计算 64-bit 内容索引。"""
    key = index_key_bytes if index_key_bytes is not None else _get_index_key_bytes()
    if len(key) != _INDEX_KEY_SIZE:
        raise ValueError(f"K_idx must be {_INDEX_KEY_SIZE} bytes")
    if token_count <= 0 or token_count > 0xFFFFFFFF:
        raise ValueError(f"invalid token_count: {token_count}")
    if len(ciphertext) <= 0 or len(ciphertext) > 0xFFFFFFFF:
        raise ValueError("invalid ciphertext length")

    if prefix_hash is None:
        prefix_u64 = initial_prefix_hash(index_key_bytes=key)
    else:
        if isinstance(prefix_hash, (bytes, bytearray)):
            if len(prefix_hash) != 8:
                raise ValueError("prefix_hash bytes must be 8 bytes")
            prefix_u64 = int.from_bytes(prefix_hash, "big")
        else:
            prefix_u64 = int(prefix_hash)
        if prefix_u64 < 0 or prefix_u64 > 0xFFFFFFFFFFFFFFFF:
            raise ValueError("prefix_hash must fit in uint64")

    extra = canonical_extra_bytes(extra_keys)
    header = _DOMAIN + struct.pack(
        "<IIQI",
        token_count,
        len(ciphertext),
        prefix_u64,
        len(extra),
    )
    message = header + ciphertext + extra
    digest = hmac.new(key, message, hashlib.sha256).digest()
    return int.from_bytes(digest[:8], "big")


def hash_token_chunk(
    tokens: Any,
    prefix_hash: Optional[int] = None,
    extra_keys: Any = None,
    *,
    token_key_npu: Optional[torch.Tensor] = None,
    index_key_bytes: Optional[bytes] = None,
) -> int:
    """AccLLM content index 入口：NPU 加密 token_ids → CPU HMAC。"""
    token_count = (
        int(tokens.numel())
        if isinstance(tokens, torch.Tensor)
        else len(tokens)
    )
    ciphertext = encrypt_token_ids(tokens, token_key_npu=token_key_npu)
    return compute_chunk_hash(
        ciphertext=ciphertext,
        prefix_hash=prefix_hash,
        extra_keys=extra_keys,
        token_count=token_count,
        index_key_bytes=index_key_bytes,
    )


class TokenHashProvider:
    """可选 NPU 哈希算子/接口占位。

    NPU 侧可提供 ``TokenHash``（ACLNN ``aclnnTokenHash*`` / torch op
    ``torch.ops.aes_ctr.token_hash``）：
        inputs: token_ids(NPU), prefix_hash(NPU/uint64), metadata/extra,
                index_key_or_key_slot(NPU)
        output: chunk_hash (NPU, 64/128-bit; D2H 仅返回 hash 结果)
    若启用，可由该 provider 直接返回与 ``hash_token_chunk`` 相同语义的
    chunk_hash，免去 CPU 侧接收加密 token_ids。当前默认仍使用
    ``hash_token_chunk``（NPU token 加密 + CPU HMAC）。
    """

    @staticmethod
    def available() -> bool:
        return False

    @staticmethod
    def compute(
        tokens: Any,
        prefix_hash: Optional[int],
        extra_keys: Any,
    ) -> int:
        raise NotImplementedError(
            "NPU TokenHash op/interface is not implemented in this prototype; "
            "see module docstring for the proposed interface"
        )
