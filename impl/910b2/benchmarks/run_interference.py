#!/usr/bin/env python3
"""Run inference under background AES-CTR AI Core interference (W4)."""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import MODE_DEFS, MODEL, RESULT_ROOT, NpuSampler, VllmServer
from bench_client import RequestRecord, run_load, summarize_records
from run_workload_matrix import PromptFactory, PromptMode

from transformers import AutoTokenizer


STRESS_CONFIGS = [
    ("baseline", None),
    ("cap48_prio0", {"max_blocks": "48", "priority": 0, "streams": 1}),
    ("cap24_prio0", {"max_blocks": "24", "priority": 0, "streams": 1}),
    ("cap12_prio0", {"max_blocks": "12", "priority": 0, "streams": 1}),
    ("cap8_prio0", {"max_blocks": "8", "priority": 0, "streams": 1}),
    ("cap48_prio1", {"max_blocks": "48", "priority": 1, "streams": 1}),
    ("cap24_prio1", {"max_blocks": "24", "priority": 1, "streams": 1}),
]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="B0")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--port", type=int, default=18100)
    p.add_argument("--device", default="0")
    p.add_argument("--outdir", default=None)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--chunk-size", type=int, default=256)
    p.add_argument(
        "--workloads", default="w3_unique_c32,light_in512_out64"
    )
    args = p.parse_args()

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = (
        Path(args.outdir)
        if args.outdir
        else RESULT_ROOT / f"interference_{args.mode}_{timestamp}"
    )
    runs_dir = outdir / "runs"
    logs_dir = outdir / "logs"
    outdir.mkdir(parents=True, exist_ok=True)
    summary_path = outdir / "summary.json"

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompts_factory = PromptFactory(tokenizer)

    workload_specs = {
        "w3_unique_c32": (
            PromptMode(kind="unique", input_len=512),
            32,
            32,
            16,
        ),
        "light_in512_out64": (
            PromptMode(kind="unique", input_len=512),
            2,
            1,
            64,
        ),
        "w2_shared_cold_c32": (
            PromptMode(kind="shared_prefix", prefix_len=512, suffix_len=128),
            32,
            32,
            16,
        ),
    }
    workloads = [w.strip() for w in args.workloads.split(",") if w.strip()]
    for w in workloads:
        if w not in workload_specs:
            raise SystemExit(f"unknown workload {w}")

    server_log = logs_dir / f"server_{args.mode}.log"
    server = VllmServer(
        mode=args.mode,
        port=args.port,
        log_path=server_log,
        chunk_size=args.chunk_size,
        max_model_len=args.max_model_len,
        device=args.device,
    )
    print(f"[interference] starting server mode={args.mode}")
    server.start(timeout=360)
    print("[interference] server ready")
    results: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "mode": args.mode,
        "mode_label": MODE_DEFS[args.mode]["label"],
        "repeats": args.repeats,
        "workloads": workloads,
        "stress_configs": [c[0] for c in STRESS_CONFIGS],
        "runs": results,
    }
    stop_counter = 0
    try:
        for wname in workloads:
            pmode, num_prompts, conc, out_len = workload_specs[wname]
            # warmup once (untimed)
            warm_prompts = prompts_factory.make_prompts(
                pmode, num_prompts, 900000 + 7
            )
            sampler_w = NpuSampler(interval=0.5)
            asyncio.run(
                run_load(
                    port=args.port,
                    model=MODEL,
                    prompts=warm_prompts,
                    output_len=out_len,
                    max_concurrency=conc,
                    request_rate=float("inf"),
                    seed=900007,
                    timeout_s=900.0,
                )
            )
            print(f"[interference] warmed {wname}")
            for cfg_idx, (cfg_name, cfg) in enumerate(STRESS_CONFIGS):
                for rep in range(args.repeats):
                    seed = 2000 + cfg_idx * 10000 + rep * 101
                    prompts = prompts_factory.make_prompts(
                        pmode, num_prompts, seed
                    )
                    stop_counter += 1
                    stress_proc = None
                    ready_file = outdir / "tmp" / f"ready_{stop_counter}"
                    stop_file = outdir / "tmp" / f"stop_{stop_counter}"
                    stress_report = outdir / "tmp" / f"stress_{stop_counter}.json"
                    ready_file.parent.mkdir(parents=True, exist_ok=True)
                    for f in (ready_file, stop_file, stress_report):
                        if f.exists():
                            f.unlink()
                    if cfg is not None:
                        env = os.environ.copy()
                        env["PYTHONHASHSEED"] = "0"
                        env["ACCLLM_ENCRYPTION"] = "0"
                        env["ASCEND_RT_VISIBLE_DEVICES"] = args.device
                        env["ACCLLM_AES_MAX_BLOCKS"] = str(cfg["max_blocks"])
                        cmd = [
                            sys.executable,
                            str(Path(__file__).resolve().parent / "aes_stress.py"),
                            "--chunk-bytes",
                            "14680064",
                            "--streams",
                            str(cfg["streams"]),
                            "--priority",
                            str(cfg["priority"]),
                            "--device",
                            args.device,
                            "--stop-file",
                            str(stop_file),
                            "--ready-file",
                            str(ready_file),
                            "--report-file",
                            str(stress_report),
                        ]
                        stress_proc = subprocess.Popen(
                            cmd,
                            env=env,
                            cwd="/workspace/kvcache-dev",
                            stdout=open(
                                logs_dir / f"stress_{wname}_{cfg_name}_r{rep}.log",
                                "w",
                            ),
                            stderr=subprocess.STDOUT,
                        )
                        deadline = time.time() + 60
                        while time.time() < deadline and not ready_file.exists():
                            if stress_proc.poll() is not None:
                                raise RuntimeError(
                                    f"stress process exited early rc={stress_proc.returncode}"
                                )
                            time.sleep(0.1)
                        if not ready_file.exists():
                            raise TimeoutError("stress process did not become ready")
                    sampler = NpuSampler(interval=0.5)
                    sampler.start()
                    t0 = time.perf_counter()
                    try:
                        raw = asyncio.run(
                            run_load(
                                port=args.port,
                                model=MODEL,
                                prompts=prompts,
                                output_len=out_len,
                                max_concurrency=conc,
                                request_rate=float("inf"),
                                seed=seed,
                                timeout_s=900.0,
                            )
                        )
                    finally:
                        sampler.stop()
                        if stress_proc is not None:
                            stop_file.write_text("stop", encoding="utf-8")
                            try:
                                stress_proc.wait(timeout=120)
                            except subprocess.TimeoutExpired:
                                stress_proc.kill()
                                stress_proc.wait(timeout=10)
                    records: list[RequestRecord] = raw["records"]
                    row = summarize_records(
                        records,
                        wall_s=raw["wall_s"],
                        num_requests=raw["num_requests"],
                        output_len=out_len,
                        max_concurrency=conc,
                        request_rate=float("inf"),
                        seed=seed,
                    )
                    stress_info = None
                    if cfg is not None and stress_report.exists():
                        stress_info = json.loads(
                            stress_report.read_text(encoding="utf-8")
                        )
                    row.update(
                        {
                            "mode": args.mode,
                            "mode_label": MODE_DEFS[args.mode]["label"],
                            "workload": wname,
                            "stress_config": cfg_name,
                            "stress_cfg": cfg,
                            "repeat": rep,
                            "seed": seed,
                            "npu_stats": sampler.summary(),
                            "stress_report": stress_info,
                            "wall_s": time.perf_counter() - t0,
                            "records": [r.to_json() for r in records],
                        }
                    )
                    run_path = runs_dir / wname / cfg_name / f"r{rep:02d}.json"
                    run_path.parent.mkdir(parents=True, exist_ok=True)
                    run_path.write_text(json.dumps(row, indent=2), encoding="utf-8")
                    results.append({k: v for k, v in row.items() if k != "records"})
                    summary_path.write_text(
                        json.dumps(summary, indent=2), encoding="utf-8"
                    )
                    sp = (
                        f" stress_ops/s={stress_info['ops_per_s']:.2f}"
                        if stress_info
                        else ""
                    )
                    print(
                        f"[interference] {wname} {cfg_name} r{rep}: "
                        f"TTFT_med={row.get('median_ttft_ms',0):.1f}ms "
                        f"TPOT_med={row.get('median_tpot_ms',0):.1f}ms "
                        f"outTPS={row.get('output_throughput',0):.1f}{sp}",
                        flush=True,
                    )
    finally:
        server.stop()
        print("[interference] server stopped")
    print(f"[interference] done summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
