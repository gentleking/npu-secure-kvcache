#!/usr/bin/env python3
"""Profile offline vLLM + AccLLM workload with torch_npu.profiler (single process)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "0")
os.environ.setdefault("LMCACHE_LOCAL_CPU", "True")
os.environ.setdefault("LMCACHE_MAX_LOCAL_CPU_SIZE", "20.0")
os.environ.setdefault("LMCACHE_CHUNK_SIZE", "256")
os.environ.setdefault("LMCACHE_LOCAL_DISK", "")
os.environ.setdefault("LMCACHE_MAX_LOCAL_DISK_SIZE", "0")
os.environ.setdefault("ACCLLM_TOKEN_KEY", "00112233445566778899aabbccddeeff")
os.environ.setdefault(
    "ACCLLM_INDEX_KEY",
    "ffeeddccbbaa9988776655443322110000112233445566778899aabbccddeeff",
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch_npu
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.config import KVTransferConfig

from common import MODEL
from run_workload_matrix import PromptFactory, PromptMode

torch.npu.set_device(0)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", required=True)
    p.add_argument("--num-prompts", type=int, default=8)
    p.add_argument("--input-len", type=int, default=512)
    p.add_argument("--output-len", type=int, default=16)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--tag", default="profile")
    p.add_argument("--no-lmcache", action="store_true")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    pf = PromptFactory(tokenizer)
    mode = PromptMode(kind="unique", input_len=args.input_len)
    prompts = pf.make_prompts(mode, args.num_prompts, args.seed)
    warm_prompts = pf.make_prompts(mode, 2, args.seed + 999)

    kv_cfg = None
    if not args.no_lmcache:
        kv_cfg = KVTransferConfig(
            kv_connector="LMCacheAscendConnectorV1Dynamic",
            kv_role="kv_both",
            kv_connector_module_path="lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1",
            kv_buffer_device="npu",
        )
    print("[profile] initializing LLM ...", flush=True)
    t0 = time.time()
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=1,
        max_model_len=2048,
        enforce_eager=True,
        dtype="bfloat16",
        kv_transfer_config=kv_cfg,
        trust_remote_code=True,
        enable_prefix_caching=False,
    )
    print(f"[profile] LLM ready in {time.time()-t0:.1f}s", flush=True)
    sp_warm = SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True)
    llm.generate(warm_prompts, sp_warm, use_tqdm=False)
    print("[profile] warmup done", flush=True)

    sp = SamplingParams(max_tokens=args.output_len, temperature=0.0, ignore_eos=True)
    trace_path = outdir / f"{args.tag}_trace.json"
    prof = torch_npu.profiler.profile(
        activities=[
            torch_npu.profiler.ProfilerActivity.CPU,
            torch_npu.profiler.ProfilerActivity.NPU,
        ],
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
            str(outdir / f"{args.tag}_tb")
        ),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
    )
    prof.__enter__()
    t0 = time.time()
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    elapsed = time.time() - t0
    prof.__exit__(None, None, None)
    trace_export = outdir / f"{args.tag}_chrome_trace.json"
    try:
        prof.export_chrome_trace(str(trace_export))
    except Exception as exc:
        print(f"[profile] export_chrome_trace failed: {exc}", flush=True)
    info = {
        "tag": args.tag,
        "elapsed_s": elapsed,
        "num_prompts": args.num_prompts,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "env": {
            k: os.environ.get(k)
            for k in [
                "ACCLLM_ENCRYPTION",
                "ACCLLM_PIPELINE",
                "LMCACHE_STORE_ASYNC",
                "ACCLLM_AES_MAX_BLOCKS",
                "ACCLLM_STORE_STREAM_PRIORITY",
                "VLLM_ENABLE_V1_MULTIPROCESSING",
            ]
        },
        "outputs_first_text": outputs[0].outputs[0].text if outputs else "",
    }
    (outdir / f"{args.tag}_info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(f"[profile] done elapsed={elapsed:.2f}s outdir={outdir}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
