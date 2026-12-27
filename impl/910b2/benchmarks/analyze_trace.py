#!/usr/bin/env python3
"""Summarize torch_npu chrome traces: NPU kernel streams, AES/模型重叠."""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path
from typing import Any


def union_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    out = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def overlap_len(
    a: list[tuple[float, float]], b: list[tuple[float, float]]
) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            total += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def union_len(intervals: list[tuple[float, float]]) -> float:
    return sum(e - s for s, e in union_intervals(intervals))


def analyze_trace(trace_path: Path) -> dict[str, Any]:
    events = json.loads(trace_path.read_text(encoding="utf-8"))
    npu = []
    for e in events:
        if e.get("ph") != "X":
            continue
        args = e.get("args")
        if not isinstance(args, dict) or "Task Type" not in args:
            continue
        ts = float(e["ts"])
        dur = float(e.get("dur") or 0.0)
        if dur <= 0:
            continue
        npu.append(
            {
                "name": e.get("name", ""),
                "ts": ts,
                "end": ts + dur,
                "dur": dur,
                "stream": int(args.get("Physic Stream Id", -1)),
                "task_type": args.get("Task Type", ""),
                "task_id": args.get("Task Id"),
            }
        )
    if not npu:
        return {"trace": str(trace_path), "npu_events": 0}
    t0 = min(e["ts"] for e in npu)
    t1 = max(e["end"] for e in npu)
    for e in npu:
        e["ts"] -= t0
        e["end"] -= t0

    aes = [e for e in npu if "AesCtr" in e["name"]]
    aes_big = [e for e in aes if e["dur"] > 1000.0]
    aes_small = [e for e in aes if e["dur"] <= 1000.0]
    model = [
        e
        for e in npu
        if "AesCtr" not in e["name"]
        and e["task_type"].startswith("KERNEL_")
    ]
    model_iv = [(e["ts"], e["end"]) for e in model]
    model_union = union_intervals(model_iv)
    model_busy = sum(e - s for s, e in model_union)

    aes_big_iv = [(e["ts"], e["end"]) for e in aes_big]
    aes_big_union = union_intervals(aes_big_iv)
    aes_big_busy = sum(e - s for s, e in aes_big_union)
    overlap_big_model = overlap_len(aes_big_union, model_union)
    big_overlap_count = sum(
        1
        for e in aes_big
        if any(s < e["end"] and ee > e["ts"] for s, ee in model_union)
    )

    stream_counts = collections.Counter(e["stream"] for e in npu)
    model_stream_counts = collections.Counter(e["stream"] for e in model)
    name_counts = collections.Counter(e["name"] for e in model)
    top_names = []
    for n, c in name_counts.most_common(10):
        durs = [e["dur"] for e in model if e["name"] == n]
        top_names.append(
            {
                "name": n,
                "count": c,
                "dur_median_us": statistics.median(durs),
                "dur_total_us": sum(durs),
            }
        )

    def dur_stats(xs: list[float]) -> dict[str, float]:
        if not xs:
            return {}
        ys = sorted(xs)
        return {
            "count": len(xs),
            "min_us": ys[0],
            "median_us": statistics.median(ys),
            "p95_us": ys[int(0.95 * (len(ys) - 1))],
            "max_us": ys[-1],
            "sum_us": sum(ys),
        }

    summary = {
        "trace": str(trace_path),
        "npu_events": len(npu),
        "timeline_span_ms": (t1 - t0) / 1000.0,
        "npu_streams": {str(k): v for k, v in stream_counts.items()},
        "model_kernel_count": len(model),
        "model_streams": {str(k): v for k, v in model_stream_counts.items()},
        "model_busy_ms": model_busy / 1000.0,
        "model_busy_ratio": model_busy / (t1 - t0) if t1 > t0 else 0.0,
        "aes_kernel_count": len(aes),
        "aes_big_kernel_count": len(aes_big),
        "aes_small_kernel_count": len(aes_small),
        "aes_big_dur": dur_stats([e["dur"] for e in aes_big]),
        "aes_small_dur": dur_stats([e["dur"] for e in aes_small]),
        "aes_big_streams": {
            str(k): v
            for k, v in collections.Counter(
                e["stream"] for e in aes_big
            ).items()
        },
        "aes_big_busy_ms": aes_big_busy / 1000.0,
        "aes_big_first_start_ms": min((e["ts"] for e in aes_big), default=0.0) / 1000.0,
        "aes_big_last_end_ms": max((e["end"] for e in aes_big), default=0.0) / 1000.0,
        "aes_big_model_overlap_ms": overlap_big_model / 1000.0,
        "aes_big_overlap_ratio_of_aes": (
            overlap_big_model / aes_big_busy if aes_big_busy > 0 else 0.0
        ),
        "aes_big_kernels_overlapping_model": big_overlap_count,
        "top_model_kernels": top_names,
    }
    return summary


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    summaries = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            traces = sorted(path.glob("*chrome_trace.json"))
            if not traces:
                print(f"[skip] no trace in {path}")
                continue
            for t in traces:
                s = analyze_trace(t)
                summaries.append(s)
                out = t.parent / f"{t.name.replace('_chrome_trace.json', '')}_summary.json"
                out.write_text(json.dumps(s, indent=2), encoding="utf-8")
        else:
            summaries.append(analyze_trace(path))
    for s in summaries:
        print(
            f"{Path(s['trace']).parent.name}/{Path(s['trace']).name}: "
            f"span={s.get('timeline_span_ms',0):.1f}ms "
            f"model_busy={s.get('model_busy_ms',0):.1f}ms "
            f"({100*s.get('model_busy_ratio',0):.1f}%) "
            f"aes_big={s.get('aes_big_kernel_count',0)} "
            f"aes_big_med={s.get('aes_big_dur',{}).get('median_us',0)/1000:.2f}ms "
            f"aes_big_busy={s.get('aes_big_busy_ms',0):.1f}ms "
            f"overlap={s.get('aes_big_model_overlap_ms',0):.1f}ms "
            f"({100*s.get('aes_big_overlap_ratio_of_aes',0):.1f}% of AES)"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
