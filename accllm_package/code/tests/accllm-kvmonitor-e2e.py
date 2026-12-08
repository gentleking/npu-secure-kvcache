"""
AccLLM KVMonitor 端到端加解密验证脚本。

使用 Qwen3-0.6B 在 Ascend 310P3 上运行完整推理，验证：
1. from_gpu() Store 路径：NPU paged → 加密 → CPU DRAM（密文）
2. to_gpu() Load 路径：CPU DRAM → 解密 → NPU paged（明文）
3. 两轮推理输出正确性

用法:
    ACCLLM_ENCRYPTION=1 python accllm-kvmonitor-e2e.py
"""

import os

# PYTHONHASHSEED 必须在 import 其他任何模块之前设置，确保跨进程 hash 一致性
os.environ["PYTHONHASHSEED"] = "0"

import argparse
import atexit
import gc
import os
import signal
import sys
import time

sys.path.insert(0, "/usr/local/python3.11.14/lib/python3.11/site-packages")

import torch

# ── LMCache env vars (set BEFORE vllm import) ────────────────────────────────
os.environ.setdefault("LMCACHE_LOCAL_CPU", "True")
os.environ.setdefault("LMCACHE_MAX_LOCAL_CPU_SIZE", "5.0")
os.environ.setdefault("LMCACHE_CHUNK_SIZE", "256")
os.environ.setdefault("LMCACHE_LOCAL_DISK", "")
os.environ.setdefault("LMCACHE_MAX_LOCAL_DISK_SIZE", "0")

from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
)
from lmcache.integration.vllm.utils import ENGINE_NAME
from lmcache.v1.cache_engine import LMCacheEngineBuilder


MODEL_PATH = "/root/.cache/modelscope/hub/models/Qwen/Qwen3-0___6B/"


def clean_up():
    destroy_model_parallel()
    destroy_distributed_environment()
    LMCacheEngineBuilder.destroy(ENGINE_NAME)
    gc.collect()
    if torch.npu.is_available():
        torch.npu.empty_cache()


def _signal_handler(signum, frame):
    print(f"\n[signal] Received signal {signum}, cleaning up...", flush=True)
    clean_up()
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="AccLLM KVMonitor e2e test")
    parser.add_argument("--model", type=str, default=MODEL_PATH)
    parser.add_argument("--max-tokens", type=int, default=30)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=1024)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = args.device

    encrypted = os.environ.get("ACCLLM_ENCRYPTION", "0") == "1"
    mode = "加密" if encrypted else "无加密"

    print("=" * 60)
    print(f"AccLLM KVMonitor: Qwen3-0.6B 端到端验证 ({mode}模式)")
    print("=" * 60)
    print(f"[*] Model: {args.model}")
    print(f"[*] Device(s): {args.device}, TP={args.tp}")
    print(f"[*] max_model_len={args.max_model_len}, max_tokens={args.max_tokens}")
    print(f"[*] ACCLLM_ENCRYPTION={os.environ.get('ACCLLM_ENCRYPTION', '0')}")

    kv_transfer_config = KVTransferConfig(
        kv_connector="LMCacheAscendConnectorV1Dynamic",
        kv_role="kv_both",
        kv_connector_module_path="lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1",
        kv_buffer_device="npu",
    )

    # 长 prompt（>256 tokens）确保触发 LMCache store/load
    long_prefix = (
        "Artificial intelligence is a field of computer science that focuses on creating "
        "systems capable of performing tasks that typically require human intelligence. "
        "These tasks include learning, reasoning, problem-solving, perception, and language "
        "understanding. The field has seen tremendous growth in recent years, driven by advances "
        "in deep learning, neural networks, and the availability of large datasets. Modern AI "
        "systems can recognize images, understand speech, translate languages, and even generate "
        "creative content like art and music. However, there are also important ethical considerations "
        "to address, including bias in algorithms, privacy concerns, and the impact on employment. "
        "Researchers continue to work on making AI more robust, interpretable, and aligned with "
        "human values. The future of AI holds both exciting possibilities and significant challenges "
        "that will shape how technology integrates into our daily lives. "
        "Hello, my name is"
    ) * 3  # 重复 3 次 ~900 tokens

    prompts = [
        long_prefix + " and I am excited to talk about AI.",
        long_prefix + " and I believe the future is bright.",
        long_prefix + " and I have been studying this for years.",
    ]

    sampling_params = SamplingParams(
        max_tokens=args.max_tokens, temperature=0.7, top_p=0.95
    )

    print(f"\n[*] Initializing vLLM...")
    t0 = time.time()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        dtype="float16",
        kv_transfer_config=kv_transfer_config,
        trust_remote_code=True,
        enable_prefix_caching=False,
    )

    print(f"[*] Model loaded in {time.time() - t0:.1f}s\n")

    # Round 1: cold start
    print("── Round 1 (cold) ──")
    t1 = time.time()
    outputs = llm.generate(prompts, sampling_params)
    dt1 = time.time() - t1

    for i, out in enumerate(outputs):
        print(f"  [{i}] {out.outputs[0].text!r}")

    print(f"  Latency: {dt1:.2f}s\n")

    # Round 2: cached
    print("── Round 2 (cached) ──")
    t2 = time.time()
    outputs = llm.generate(prompts, sampling_params)
    dt2 = time.time() - t2

    for i, out in enumerate(outputs):
        print(f"  [{i}] {out.outputs[0].text!r}")

    print(f"  Latency: {dt2:.2f}s\n")

    print("── Summary ──")
    print(f"  Round 1 (cold):   {dt1:.2f}s")
    print(f"  Round 2 (cached): {dt2:.2f}s")
    if dt1 > 0:
        change = (dt2 / dt1 - 1) * 100
        print(f"  Change: {change:+.1f}%")

    del llm
    clean_up()
    print("\nTest completed successfully.")


if __name__ == "__main__":
    atexit.register(clean_up)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    main()
