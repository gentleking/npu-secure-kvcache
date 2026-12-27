"""Lightweight async OpenAI completions benchmark client (streaming TTFT/TPOT/ITL)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import aiohttp
import numpy as np


@dataclass
class RequestRecord:
    index: int
    ok: bool
    error: str = ""
    submit_t: float = 0.0
    start_t: float = 0.0
    end_t: float = 0.0
    first_token_t: Optional[float] = None
    token_times: list[float] = field(default_factory=list)
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    output_sha256: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "ok": self.ok,
            "error": self.error,
            "submit_t": self.submit_t,
            "start_t": self.start_t,
            "end_t": self.end_t,
            "first_token_t": self.first_token_t,
            "token_count_streamed": len(self.token_times),
            "token_times": self.token_times,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "output_sha256": self.output_sha256,
        }


def _pct(values: list[float], p: float) -> Optional[float]:
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return float(np.percentile(arr, p))


def _stats_ms(values_s: list[float]) -> dict[str, Optional[float]]:
    if not values_s:
        return {}
    ms = [v * 1000.0 for v in values_s]
    return {
        "mean": statistics.fmean(ms),
        "median": statistics.median(ms),
        "p90": _pct(ms, 90),
        "p95": _pct(ms, 95),
        "p99": _pct(ms, 99),
    }


async def _run_one(
    session: aiohttp.ClientSession,
    url: str,
    prompt: str,
    model: str,
    max_tokens: int,
    index: int,
    sem: asyncio.Semaphore,
    submit_t: float,
) -> RequestRecord:
    rec = RequestRecord(index=index, ok=False, submit_t=submit_t)
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        async with sem:
            rec.start_t = time.perf_counter()
            async with session.post(url, json=payload) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    rec.error = f"HTTP {resp.status}: {body[:500]}"
                    rec.end_t = time.perf_counter()
                    return rec
                text_parts: list[str] = []
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    usage = obj.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            rec.prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            rec.completion_tokens = int(usage["completion_tokens"])
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0] or {}
                    delta_text = choice.get("text")
                    if not delta_text:
                        delta = choice.get("delta")
                        if isinstance(delta, dict):
                            delta_text = delta.get("content")
                    if delta_text:
                        now = time.perf_counter()
                        if rec.first_token_t is None:
                            rec.first_token_t = now
                        rec.token_times.append(now)
                        text_parts.append(delta_text)
                rec.end_t = time.perf_counter()
                rec.ok = True
                full_text = "".join(text_parts)
                rec.output_sha256 = hashlib.sha256(
                    full_text.encode("utf-8")
                ).hexdigest()
    except Exception as exc:
        rec.error = f"{type(exc).__name__}: {exc}"
        rec.end_t = time.perf_counter()
    return rec


async def run_load(
    *,
    port: int,
    model: str,
    prompts: list[str],
    output_len: int,
    max_concurrency: int,
    request_rate: float,
    seed: int,
    timeout_s: float = 900.0,
    request_timeout_s: float = 600.0,
) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/completions"
    sem = asyncio.Semaphore(max_concurrency)
    rng = random.Random(seed)
    timeout = aiohttp.ClientTimeout(total=request_timeout_s)
    connector = aiohttp.TCPConnector(limit=max_concurrency + 8)
    async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
        tasks: list[asyncio.Task] = []
        wall_start = time.perf_counter()

        async def _schedule() -> list[RequestRecord]:
            records: list[RequestRecord] = []
            pending_time = wall_start
            for i, prompt in enumerate(prompts):
                if math.isfinite(request_rate) and request_rate > 0:
                    # exponential inter-arrival (Poisson-like, burstiness=1)
                    if i > 0:
                        pending_time += rng.expovariate(request_rate)
                        delay = pending_time - time.perf_counter()
                        if delay > 0:
                            await asyncio.sleep(delay)
                submit_t = time.perf_counter()
                tasks.append(
                    asyncio.create_task(
                        _run_one(
                            session,
                            url,
                            prompt,
                            model,
                            output_len,
                            i,
                            sem,
                            submit_t,
                        )
                    )
                )
            return await asyncio.gather(*tasks)

        try:
            records = await asyncio.wait_for(_schedule(), timeout=timeout_s)
        except asyncio.TimeoutError:
            for t in tasks:
                t.cancel()
            records = [RequestRecord(index=-1, ok=False, error="benchmark timeout")]
        wall_end = time.perf_counter()

    return {
        "records": records,
        "wall_s": wall_end - wall_start,
        "num_requests": len(prompts),
    }


def summarize_records(
    records: list[RequestRecord],
    *,
    wall_s: float,
    num_requests: int,
    output_len: int,
    max_concurrency: int,
    request_rate: float,
    seed: int,
) -> dict[str, Any]:
    ok = [r for r in records if r.ok]
    failed = [r for r in records if not r.ok]
    ttfts: list[float] = []
    tpots: list[float] = []
    itls: list[float] = []
    e2els: list[float] = []
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    total_completion = 0
    for r in ok:
        first = r.first_token_t if r.first_token_t is not None else r.end_t
        ttfts.append(max(0.0, first - r.start_t))
        e2els.append(max(0.0, r.end_t - r.start_t))
        n = (
            r.completion_tokens
            if r.completion_tokens is not None
            else len(r.token_times)
        )
        if n is None:
            n = 0
        total_completion += max(0, int(n))
        if r.prompt_tokens is not None:
            prompt_tokens.append(r.prompt_tokens)
        if n:
            completion_tokens.append(int(n))
        if len(r.token_times) >= 2:
            for a, b in zip(r.token_times, r.token_times[1:]):
                itls.append(max(0.0, b - a))
            tpots.append(
                max(0.0, (r.token_times[-1] - r.token_times[0]) / (len(r.token_times) - 1))
            )
        elif r.token_times and r.end_t > r.token_times[0]:
            tpots.append(r.end_t - r.token_times[0])
    ttft_stats = _stats_ms(ttfts)
    tpot_stats = _stats_ms(tpots)
    itl_stats = _stats_ms(itls)
    e2el_stats = _stats_ms(e2els)
    duration = max(wall_s, 1e-9)
    result = {
        "duration": wall_s,
        "num_prompts": num_requests,
        "completed": len(ok),
        "failed": len(failed),
        "max_concurrency": max_concurrency,
        "request_rate": request_rate,
        "seed": seed,
        "request_throughput": len(ok) / duration,
        "output_throughput": total_completion / duration,
        "total_token_throughput": (sum(prompt_tokens) + total_completion) / duration
        if prompt_tokens
        else None,
        "mean_output_tokens": statistics.fmean(completion_tokens)
        if completion_tokens
        else 0.0,
        "mean_prompt_tokens": statistics.fmean(prompt_tokens)
        if prompt_tokens
        else None,
        "errors": [r.error for r in failed[:10]],
    }
    for prefix, stats in [
        ("ttft_ms", ttft_stats),
        ("tpot_ms", tpot_stats),
        ("itl_ms", itl_stats),
        ("e2el_ms", e2el_stats),
    ]:
        for k, v in stats.items():
            result[f"{k}_{prefix}"] = v
    return result
