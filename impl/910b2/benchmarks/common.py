"""Common helpers for AccLLM AI-Core scheduling benchmarks (910B2)."""

from __future__ import annotations

import json
import os
import re
import signal
import statistics
import subprocess

import numpy as np
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

PY = os.environ.get("PY", "/usr/local/python3.11.14/bin/python3")
VLLM_BIN = os.environ.get("VLLM_BIN", "/usr/local/python3.11.14/bin/vllm")
MODEL = os.environ.get("MODEL", "/workspace/models/Qwen2.5-7B-Instruct")
TOKEN_KEY = "00112233445566778899aabbccddeeff"
INDEX_KEY = "ffeeddccbbaa9988776655443322110000112233445566778899aabbccddeeff"
WORKDIR = "/workspace/kvcache-dev"
RESULT_ROOT = Path(
    os.environ.get(
        "ACCLLM_BENCH_RESULTS",
        "/workspace/kvcache-dev/benchmark_results/ai_core_scheduling",
    )
)
KV_TRANSFER_CONFIG = {
    "kv_connector": "LMCacheAscendConnectorV1Dynamic",
    "kv_role": "kv_both",
    "kv_connector_module_path": "lmcache_ascend.integration.vllm.lmcache_ascend_connector_v1",
    "kv_buffer_device": "npu",
}

MODE_DEFS: dict[str, dict[str, Any]] = {
    "B0": {
        "label": "B0_vllm_only",
        "use_lmcache": False,
        "env": {"ACCLLM_ENCRYPTION": "0"},
    },
    "B1": {
        "label": "B1_lmcache_plain",
        "use_lmcache": True,
        "env": {"ACCLLM_ENCRYPTION": "0"},
    },
    "E0": {
        "label": "E0_encrypted_legacy",
        "use_lmcache": True,
        "env": {"ACCLLM_ENCRYPTION": "1", "ACCLLM_PIPELINE": "0"},
    },
    "E1": {
        "label": "E1_encrypted_pipeline",
        "use_lmcache": True,
        "env": {"ACCLLM_ENCRYPTION": "1", "ACCLLM_PIPELINE": "1"},
    },
    "E1_async": {
        "label": "E1_async_store",
        "use_lmcache": True,
        "env": {
            "ACCLLM_ENCRYPTION": "1",
            "ACCLLM_PIPELINE": "1",
            "LMCACHE_STORE_ASYNC": "1",
        },
    },
}


def make_env(
    mode: str,
    *,
    chunk_size: int = 256,
    extra_env: Optional[dict[str, str]] = None,
    device: str = "0",
) -> dict[str, str]:
    if mode not in MODE_DEFS:
        raise ValueError(f"unknown mode {mode}")
    env = os.environ.copy()
    env.update(
        {
            "PYTHONHASHSEED": "0",
            "ASCEND_RT_VISIBLE_DEVICES": device,
            "LMCACHE_LOCAL_CPU": "True",
            "LMCACHE_MAX_LOCAL_CPU_SIZE": "20.0",
            "LMCACHE_LOCAL_DISK": "",
            "LMCACHE_MAX_LOCAL_DISK_SIZE": "0",
            "LMCACHE_CHUNK_SIZE": str(chunk_size),
            "ACCLLM_TOKEN_KEY": TOKEN_KEY,
            "ACCLLM_INDEX_KEY": INDEX_KEY,
            "ACCLLM_ENCRYPTION": "0",
            "ACCLLM_PIPELINE": "1",
        }
    )
    env.update(MODE_DEFS[mode].get("env", {}))
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    return env


def _http_ready(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


class VllmServer:
    def __init__(
        self,
        *,
        mode: str,
        port: int,
        log_path: Path,
        chunk_size: int = 256,
        max_model_len: int = 1024,
        extra_env: Optional[dict[str, str]] = None,
        device: str = "0",
    ):
        self.mode = mode
        self.port = port
        self.log_path = Path(log_path)
        self.chunk_size = chunk_size
        self.max_model_len = max_model_len
        self.extra_env = extra_env or {}
        self.device = device
        self.proc: Optional[subprocess.Popen] = None
        self.log_file = None

    def start(self, timeout: float = 360.0) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = make_env(
            self.mode,
            chunk_size=self.chunk_size,
            extra_env=self.extra_env,
            device=self.device,
        )
        cmd = [
            PY,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--model",
            MODEL,
            "--enforce-eager",
            "--no-enable-prefix-caching",
            "--tensor-parallel-size",
            "1",
            "--trust-remote-code",
            "--block-size",
            "128",
            "--max-model-len",
            str(self.max_model_len),
            "--gpu-memory-utilization",
            "0.9",
        ]
        if MODE_DEFS[self.mode]["use_lmcache"]:
            cmd += ["--kv-transfer-config", json.dumps(KV_TRANSFER_CONFIG)]
        self.log_file = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            cwd=WORKDIR,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + timeout
        url = f"http://127.0.0.1:{self.port}/health"
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._close_log()
                tail = self._tail_log()
                raise RuntimeError(
                    f"server exited during startup rc={self.proc.returncode}\n{tail}"
                )
            if _http_ready(url):
                return
            time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"server not ready in {timeout}s; log={self.log_path}")

    def _close_log(self):
        if self.log_file is not None:
            try:
                self.log_file.flush()
                self.log_file.close()
            except Exception:
                pass
            self.log_file = None

    def _tail_log(self, lines: int = 60) -> str:
        try:
            content = self.log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            return "\n".join(content[-lines:])
        except Exception:
            return ""

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        self._close_log()


@dataclass
class WorkloadSpec:
    name: str
    dataset: str
    num_prompts: int
    max_concurrency: int
    request_rate: float = float("inf")
    output_len: int = 64
    input_len: int = 512
    random_prefix_len: int = 0
    prefix_repetition_prefix_len: int = 512
    prefix_repetition_suffix_len: int = 128
    prefix_repetition_num_prefixes: int = 1
    prefix_repetition_output_len: int = 64
    warm: bool = False  # run populate pass with same seed before timed repeats
    seed_base: int = 1000
    extra_args: list[str] = field(default_factory=list)

    def bench_args(self, *, seed: int, result_filename: str, result_dir: Path) -> list[str]:
        args = [
            VLLM_BIN,
            "bench",
            "serve",
            "--backend",
            "vllm",
            "--host",
            "127.0.0.1",
            "--model",
            MODEL,
            "--tokenizer",
            MODEL,
            "--trust-remote-code",
            "--dataset-name",
            self.dataset,
            "--num-prompts",
            str(self.num_prompts),
            "--max-concurrency",
            str(self.max_concurrency),
            "--request-rate",
            str(self.request_rate),
            "--endpoint",
            "/v1/completions",
            "--ignore-eos",
            "--disable-tqdm",
            "--seed",
            str(seed),
            "--save-result",
            "--result-dir",
            str(result_dir),
            "--result-filename",
            result_filename,
        ]
        if self.dataset == "random":
            args += [
                "--random-input-len",
                str(self.input_len),
                "--random-output-len",
                str(self.output_len),
                "--random-prefix-len",
                str(self.random_prefix_len),
            ]
        elif self.dataset == "prefix_repetition":
            args += [
                "--prefix-repetition-prefix-len",
                str(self.prefix_repetition_prefix_len),
                "--prefix-repetition-suffix-len",
                str(self.prefix_repetition_suffix_len),
                "--prefix-repetition-num-prefixes",
                str(self.prefix_repetition_num_prefixes),
                "--prefix-repetition-output-len",
                str(self.prefix_repetition_output_len),
            ]
        args += self.extra_args
        return args


@dataclass
class BenchResult:
    mode: str
    workload: str
    repeat: int
    seed: int
    result_file: str
    metrics: dict[str, Any]
    npu_stats: dict[str, Any]
    wall_s: float
    command: list[str]


def run_bench_client(
    *,
    port: int,
    workload: WorkloadSpec,
    mode: str,
    repeat: int,
    seed: int,
    result_dir: Path,
    log_dir: Path,
    timeout: float = 900.0,
) -> dict[str, Any]:
    result_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{workload.name}__r{repeat}__seed{seed}.json"
    result_file = result_dir / filename
    if result_file.exists():
        result_file.unlink()
    args = workload.bench_args(
        seed=seed, result_filename=filename, result_dir=result_dir
    )
    log_path = log_dir / f"{workload.name}__r{repeat}__seed{seed}.log"
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    host_idx = args.index("--host")
    args[host_idx + 2 : host_idx + 2] = ["--port", str(port)]
    sampler = NpuSampler(interval=0.5)
    sampler.start()
    t0 = time.perf_counter()
    try:
        with open(log_path, "w", encoding="utf-8") as lf:
            proc = subprocess.run(
                args,
                env=env,
                cwd=WORKDIR,
                stdout=lf,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        wall = time.perf_counter() - t0
        if proc.returncode != 0:
            tail = "\n".join(
                log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-80:]
            )
            raise RuntimeError(f"bench failed rc={proc.returncode}: {log_path}\n{tail}")
    finally:
        sampler.stop()
    metrics = {}
    if result_file.exists():
        metrics = json.loads(result_file.read_text(encoding="utf-8"))
    return {
        "metrics": metrics,
        "result_file": str(result_file),
        "log_file": str(log_path),
        "npu_stats": sampler.summary(),
        "wall_s": wall,
        "command": args,
    }


class NpuSampler:
    """Samples npu-smi info periodically and aggregates AICore/HBM usage."""

    _card_re = re.compile(r"^\|\s*(\d+)\s+910B2\s+\|")
    _chip_re = re.compile(
        r"^\|\s*(\d+)\s+\|\s*[0-9A-Fa-f:.]+\s*\|\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s+(\d+)\s*/\s*(\d+)\s*\|"
    )

    def __init__(self, interval: float = 0.5, timeout: float = 5.0):
        self.interval = interval
        self.timeout = timeout
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._samples: list[dict[str, Any]] = []
        self._last_card: Optional[int] = None
        self._lock = threading.Lock()

    def _sample_once(self) -> None:
        env = os.environ.copy()
        try:
            out = subprocess.check_output(
                ["npu-smi", "info"],
                env=env,
                stderr=subprocess.DEVNULL,
                timeout=self.timeout,
                text=True,
            )
        except Exception:
            return
        lines = out.splitlines()
        now = time.time()
        cur_card = None
        for line in lines:
            m = self._card_re.match(line)
            if m:
                cur_card = int(m.group(1))
                continue
            m = self._chip_re.match(line)
            if m and cur_card is not None:
                chip, aic, mem_used, mem_total, hbm_used, hbm_total = m.groups()
                rec = {
                    "t": now,
                    "npu": cur_card,
                    "chip": int(chip),
                    "aicore_pct": float(aic),
                    "mem_used_mb": int(mem_used),
                    "mem_total_mb": int(mem_total),
                    "hbm_used_mb": int(hbm_used),
                    "hbm_total_mb": int(hbm_total),
                }
                with self._lock:
                    self._samples.append(rec)
                cur_card = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval)

    def start(self) -> None:
        self._samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.timeout + 2)
            self._thread = None

    def summary(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self._samples)
        if not samples:
            return {"samples": 0}
        by_npu: dict[int, list[dict[str, Any]]] = {}
        for s in samples:
            by_npu.setdefault(s["npu"], []).append(s)
        # Choose the NPU with highest HBM usage (active model card)
        active = max(by_npu, key=lambda k: max(x["hbm_used_mb"] for x in by_npu[k]))
        rows = by_npu[active]
        aic = [x["aicore_pct"] for x in rows]
        hbm = [x["hbm_used_mb"] for x in rows]
        mem = [x["mem_used_mb"] for x in rows]
        aic_p95 = float(np.percentile(aic, 95)) if aic else 0.0
        return {
            "samples": len(samples),
            "active_npu": active,
            "per_npu_sample_counts": {str(k): len(v) for k, v in by_npu.items()},
            "aicore_pct_mean": statistics.fmean(aic),
            "aicore_pct_max": max(aic),
            "aicore_pct_p95": aic_p95,
            "hbm_used_mb_max": max(hbm),
            "hbm_used_mb_mean": statistics.fmean(hbm),
            "mem_used_mb_max": max(mem),
            "hbm_total_mb": rows[-1]["hbm_total_mb"],
            "raw_sample_count": len(rows),
        }


def extract_metrics(result: dict[str, Any]) -> dict[str, Any]:
    """Normalize vLLM bench serve result keys."""
    if not result:
        return {}
    keys = [
        "duration",
        "num_prompts",
        "request_throughput",
        "input_throughput",
        "output_throughput",
        "total_token_throughput",
        "mean_ttft_ms",
        "median_ttft_ms",
        "p90_ttft_ms",
        "p95_ttft_ms",
        "p99_ttft_ms",
        "mean_tpot_ms",
        "median_tpot_ms",
        "p90_tpot_ms",
        "p95_tpot_ms",
        "p99_tpot_ms",
        "mean_itl_ms",
        "median_itl_ms",
        "p90_itl_ms",
        "p95_itl_ms",
        "p99_itl_ms",
        "mean_e2el_ms",
        "median_e2el_ms",
        "p90_e2el_ms",
        "p95_e2el_ms",
        "p99_e2el_ms",
    ]
    out = {}
    for k in keys:
        if k in result:
            out[k] = result[k]
    return out
