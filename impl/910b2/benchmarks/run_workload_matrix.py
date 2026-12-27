#!/usr/bin/env python3
"""Run vLLM + LMCache/AccLLM workload matrix on 910B2 with NPU sampling."""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    MODE_DEFS,
    MODEL,
    RESULT_ROOT,
    NpuSampler,
    VllmServer,
)
from bench_client import RequestRecord, run_load, summarize_records

sys.path.insert(0, "/workspace/LMCache-Ascend")

from transformers import AutoTokenizer


@dataclass
class PromptMode:
    kind: str  # unique | shared_prefix | shared_groups
    input_len: int = 512
    prefix_len: int = 512
    suffix_len: int = 128
    num_users: int = 8


@dataclass
class MatrixWorkload:
    name: str
    prompt_mode: PromptMode
    num_prompts: int
    max_concurrency: int
    output_len: int
    request_rate: float = float("inf")
    warm: bool = False
    seed_base: int = 1000
    repeats: int | None = None
    extra_env: dict[str, str] = field(default_factory=dict)


class PromptFactory:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.vocab_size = int(tokenizer.vocab_size)
        self.special = set(int(x) for x in tokenizer.all_special_ids)

    def _ids(self, rng: np.random.Generator, n: int) -> list[int]:
        out: list[int] = []
        while len(out) < n:
            # sample in chunks for speed
            batch = rng.integers(0, self.vocab_size, size=max(64, n - len(out) + 16))
            for x in batch:
                xi = int(x)
                if xi not in self.special:
                    out.append(xi)
                    if len(out) >= n:
                        break
        return out

    def text(self, rng: np.random.Generator, n_tokens: int) -> str:
        ids = self._ids(rng, n_tokens)
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def make_prompts(
        self, mode: PromptMode, num_requests: int, seed: int
    ) -> list[str]:
        rng = np.random.default_rng(seed)
        if mode.kind == "unique":
            return [self.text(rng, mode.input_len) for _ in range(num_requests)]
        if mode.kind == "shared_prefix":
            prefix = self.text(rng, mode.prefix_len)
            return [
                prefix + self.text(rng, mode.suffix_len)
                for _ in range(num_requests)
            ]
        if mode.kind == "shared_groups":
            prefixes = [
                self.text(rng, mode.prefix_len)
                for _ in range(max(1, mode.num_users))
            ]
            return [
                prefixes[i % len(prefixes)]
                + self.text(rng, mode.suffix_len)
                for i in range(num_requests)
            ]
        raise ValueError(f"unknown prompt mode {mode.kind}")


LIGHT_WORKLOADS = [
    MatrixWorkload(
        name="light_in128_out64",
        prompt_mode=PromptMode(kind="unique", input_len=128),
        num_prompts=2,
        max_concurrency=1,
        output_len=64,
    ),
    MatrixWorkload(
        name="light_in512_out64",
        prompt_mode=PromptMode(kind="unique", input_len=512),
        num_prompts=2,
        max_concurrency=1,
        output_len=64,
    ),
    MatrixWorkload(
        name="light_in1024_out64",
        prompt_mode=PromptMode(kind="unique", input_len=1024),
        num_prompts=2,
        max_concurrency=1,
        output_len=64,
    ),
    MatrixWorkload(
        name="light_in512_out128",
        prompt_mode=PromptMode(kind="unique", input_len=512),
        num_prompts=2,
        max_concurrency=1,
        output_len=128,
    ),
]


def burst_workloads() -> list[MatrixWorkload]:
    out = []
    for conc in (8, 16, 32, 64):
        out.append(
            MatrixWorkload(
                name=f"w2_shared_cold_c{conc}",
                prompt_mode=PromptMode(
                    kind="shared_prefix", prefix_len=512, suffix_len=128
                ),
                num_prompts=max(32, conc),
                max_concurrency=conc,
                output_len=16,
                warm=False,
            )
        )
    for conc in (8, 32):
        out.append(
            MatrixWorkload(
                name=f"w2_shared_warm_c{conc}",
                prompt_mode=PromptMode(
                    kind="shared_prefix", prefix_len=512, suffix_len=128
                ),
                num_prompts=max(32, conc),
                max_concurrency=conc,
                output_len=16,
                warm=True,
                seed_base=7000,
            )
        )
    return out


def multi_user_workloads() -> list[MatrixWorkload]:
    out = []
    for conc in (8, 16, 32):
        out.append(
            MatrixWorkload(
                name=f"w3_unique_c{conc}",
                prompt_mode=PromptMode(kind="unique", input_len=512),
                num_prompts=32,
                max_concurrency=conc,
                output_len=16,
                warm=False,
            )
        )
    out.append(
        MatrixWorkload(
            name="w3_shared_groups_u8_c16",
            prompt_mode=PromptMode(
                kind="shared_groups",
                prefix_len=512,
                suffix_len=128,
                num_users=8,
            ),
            num_prompts=32,
            max_concurrency=16,
            output_len=16,
            warm=False,
        )
    )
    return out


def get_suite(name: str) -> list[MatrixWorkload]:
    if name == "pilot":
        return [
            MatrixWorkload(
                name="pilot_light_in512_out16",
                prompt_mode=PromptMode(kind="unique", input_len=512),
                num_prompts=2,
                max_concurrency=1,
                output_len=16,
                repeats=1,
            ),
            MatrixWorkload(
                name="pilot_shared_c4",
                prompt_mode=PromptMode(
                    kind="shared_prefix", prefix_len=512, suffix_len=128
                ),
                num_prompts=4,
                max_concurrency=4,
                output_len=8,
                repeats=1,
            ),
        ]
    if name == "light":
        return LIGHT_WORKLOADS
    if name == "w2":
        return burst_workloads()
    if name == "w3":
        return multi_user_workloads()
    if name == "core":
        return LIGHT_WORKLOADS + burst_workloads() + multi_user_workloads()
    raise ValueError(f"unknown suite {name}")


async def run_one_workload(
    *,
    port: int,
    mode: str,
    spec: MatrixWorkload,
    repeat: int,
    seed: int,
    prompts: list[str],
) -> dict[str, Any]:
    sampler = NpuSampler(interval=0.5)
    sampler.start()
    t0 = time.perf_counter()
    try:
        raw = await run_load(
            port=port,
            model=MODEL,
            prompts=prompts,
            output_len=spec.output_len,
            max_concurrency=spec.max_concurrency,
            request_rate=spec.request_rate,
            seed=seed,
            timeout_s=900.0,
        )
    finally:
        sampler.stop()
    records: list[RequestRecord] = raw["records"]
    summary = summarize_records(
        records,
        wall_s=raw["wall_s"],
        num_requests=raw["num_requests"],
        output_len=spec.output_len,
        max_concurrency=spec.max_concurrency,
        request_rate=spec.request_rate,
        seed=seed,
    )
    summary.update(
        {
            "mode": mode,
            "mode_label": MODE_DEFS[mode]["label"],
            "workload": spec.name,
            "prompt_kind": spec.prompt_mode.kind,
            "input_len": spec.prompt_mode.input_len,
            "prefix_len": spec.prompt_mode.prefix_len,
            "suffix_len": spec.prompt_mode.suffix_len,
            "num_users": spec.prompt_mode.num_users,
            "repeat": repeat,
            "seed": seed,
            "output_len": spec.output_len,
            "prompt_text_sha256": __import__("hashlib")
            .sha256("\n".join(prompts).encode("utf-8"))
            .hexdigest(),
            "npu_stats": sampler.summary(),
            "wall_s": time.perf_counter() - t0,
            "records": [r.to_json() for r in records],
        }
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="pilot")
    parser.add_argument("--modes", default="B1")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--port", type=int, default=18100)
    parser.add_argument("--device", default="0")
    parser.add_argument("--outdir", default=None)
    parser.add_argument(
        "--extra-env",
        action="append",
        default=[],
        help="KEY=VALUE extra env for server/client",
    )
    parser.add_argument(
        "--only-workloads",
        default="",
        help="comma-separated workload name filter",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip existing per-run result json files",
    )
    parser.add_argument(
        "--server-timeout",
        type=float,
        default=360.0,
    )
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODE_DEFS:
            raise SystemExit(f"unknown mode {m}")
    extra_env = {}
    for kv in args.extra_env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            extra_env[k.strip()] = v.strip()

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = (
        Path(args.outdir)
        if args.outdir
        else RESULT_ROOT / f"{args.suite}_{timestamp}"
    )
    outdir.mkdir(parents=True, exist_ok=True)
    runs_dir = outdir / "runs"
    logs_dir = outdir / "logs"
    summary_path = outdir / "summary.json"
    config_path = outdir / "config.json"

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompts_factory = PromptFactory(tokenizer)
    workloads = get_suite(args.suite)
    if args.only_workloads:
        wanted = {x.strip() for x in args.only_workloads.split(",") if x.strip()}
        workloads = [w for w in workloads if w.name in wanted]
        if not workloads:
            raise SystemExit("no workloads matched --only-workloads")

    config = {
        "suite": args.suite,
        "modes": modes,
        "chunk_size": args.chunk_size,
        "max_model_len": args.max_model_len,
        "device": args.device,
        "extra_env": extra_env,
        "repeats": args.repeats,
        "workloads": [
            {
                "name": w.name,
                "kind": w.prompt_mode.kind,
                "num_prompts": w.num_prompts,
                "max_concurrency": w.max_concurrency,
                "output_len": w.output_len,
                "request_rate": w.request_rate,
                "warm": w.warm,
                "seed_base": w.seed_base,
            }
            for w in workloads
        ],
        "tokenizer_vocab": tokenizer.vocab_size,
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[harness] outdir={outdir}")

    summary: dict[str, Any] = {
        "config": config,
        "runs": [],
    }

    for mode in modes:
        server_log = logs_dir / f"server_{mode}.log"
        server = VllmServer(
            mode=mode,
            port=args.port,
            log_path=server_log,
            chunk_size=args.chunk_size,
            max_model_len=args.max_model_len,
            extra_env=extra_env,
            device=args.device,
        )
        print(f"[harness] starting server mode={mode} port={args.port}")
        t_start = time.perf_counter()
        server.start(timeout=args.server_timeout)
        print(
            f"[harness] server mode={mode} ready in {time.perf_counter() - t_start:.1f}s "
            f"log={server_log}"
        )
        try:
            for w in workloads:
                repeats = w.repeats if w.repeats is not None else args.repeats
                workload_dir = runs_dir / MODE_DEFS[mode]["label"] / w.name
                workload_dir.mkdir(parents=True, exist_ok=True)
                # warm populate
                if w.warm:
                    seed0 = w.seed_base
                    prompts0 = prompts_factory.make_prompts(
                        w.prompt_mode, w.num_prompts, seed0
                    )
                    print(
                        f"[harness] {mode} {w.name} populate seed={seed0}"
                    )
                    pop = asyncio.run(
                        run_one_workload(
                            port=args.port,
                            mode=mode,
                            spec=w,
                            repeat=-1,
                            seed=seed0,
                            prompts=prompts0,
                        )
                    )
                    pop_path = workload_dir / "populate.json"
                    pop_path.write_text(json.dumps(pop, indent=2), encoding="utf-8")
                # untimed warmup to trigger lazy kernel compilation/shape init
                if not w.warm:
                    warm_seed = w.seed_base + 900000
                    warm_prompts = prompts_factory.make_prompts(
                        w.prompt_mode, w.num_prompts, warm_seed
                    )
                    print(f"[harness] {mode} {w.name} warmup seed={warm_seed}")
                    asyncio.run(
                        run_one_workload(
                            port=args.port,
                            mode=mode,
                            spec=w,
                            repeat=-2,
                            seed=warm_seed,
                            prompts=warm_prompts,
                        )
                    )
                for rep in range(repeats):
                    seed = (
                        w.seed_base if w.warm else w.seed_base + rep * 101
                    )
                    result_path = workload_dir / f"r{rep:02d}.json"
                    if args.resume and result_path.exists():
                        print(f"[harness] skip existing {result_path}")
                        row = json.loads(result_path.read_text(encoding="utf-8"))
                        summary["runs"].append(
                            {k: v for k, v in row.items() if k != "records"}
                        )
                        summary_path.write_text(
                            json.dumps(summary, indent=2), encoding="utf-8"
                        )
                        continue
                    prompts = prompts_factory.make_prompts(
                        w.prompt_mode, w.num_prompts, seed
                    )
                    print(
                        f"[harness] run mode={mode} workload={w.name} "
                        f"repeat={rep}/{repeats} seed={seed} conc={w.max_concurrency}"
                    )
                    row = asyncio.run(
                        run_one_workload(
                            port=args.port,
                            mode=mode,
                            spec=w,
                            repeat=rep,
                            seed=seed,
                            prompts=prompts,
                        )
                    )
                    result_path.write_text(
                        json.dumps(row, indent=2), encoding="utf-8"
                    )
                    summary["runs"].append(
                        {k: v for k, v in row.items() if k != "records"}
                    )
                    summary_path.write_text(
                        json.dumps(summary, indent=2), encoding="utf-8"
                    )
                    print(
                        "  -> ok=%d/%d dur=%.2fs reqTPS=%.3f outTPS=%.1f "
                        "TTFT_med=%.1fms TPOT_med=%.1fms aic_mean=%.1f%% hbm_max=%sMB"
                        % (
                            row.get("completed", 0),
                            row.get("num_prompts", 0),
                            row.get("duration", 0.0),
                            row.get("request_throughput", 0.0),
                            row.get("output_throughput", 0.0),
                            row.get("median_ttft_ms") or 0.0,
                            row.get("median_tpot_ms") or 0.0,
                            row.get("npu_stats", {}).get("aicore_pct_mean", 0.0),
                            row.get("npu_stats", {}).get("hbm_used_mb_max", "?"),
                        )
                    )
        finally:
            server.stop()
            print(f"[harness] server mode={mode} stopped")
    print(f"[harness] done summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
