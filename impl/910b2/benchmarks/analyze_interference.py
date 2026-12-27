#!/usr/bin/env python3
"""Aggregate W4 synthetic AES interference results."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def med(vals):
    vals = [float(v) for v in vals if isinstance(v, (int, float))]
    return statistics.median(vals) if vals else None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("summary", nargs="+")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    runs = []
    for path in args.summary:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        mode_label = data.get("mode_label", "unknown")
        for r in data.get("runs") or []:
            r = dict(r)
            r["mode_label"] = mode_label
            runs.append(r)

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in runs:
        key = (
            r.get("mode_label", "unknown"),
            r["workload"],
            r["stress_config"],
        )
        groups.setdefault(key, []).append(r)

    out_rows = []
    for (mode_label, workload, cfg), rows in sorted(groups.items()):
        row = {
            "mode_label": mode_label,
            "workload": workload,
            "stress_config": cfg,
            "repeats": len(rows),
            "median_ttft_ms": med(r.get("median_ttft_ms") for r in rows),
            "mean_ttft_ms": med(r.get("mean_ttft_ms") for r in rows),
            "p95_ttft_ms": med(r.get("p95_ttft_ms") for r in rows),
            "median_tpot_ms": med(r.get("median_tpot_ms") for r in rows),
            "p95_tpot_ms": med(r.get("p95_tpot_ms") for r in rows),
            "request_throughput": med(r.get("request_throughput") for r in rows),
            "output_throughput": med(r.get("output_throughput") for r in rows),
            "duration": med(r.get("duration") for r in rows),
            "completed": med(r.get("completed") for r in rows),
            "aicore_pct_mean": med(
                (r.get("npu_stats") or {}).get("aicore_pct_mean") for r in rows
            ),
            "stress_ops_per_s": med(
                (r.get("stress_report") or {}).get("ops_per_s") for r in rows
            ),
            "stress_MBps": med(
                (r.get("stress_report") or {}).get("throughput_MBps") for r in rows
            ),
        }
        out_rows.append(row)

    # relative changes vs baseline
    base = {
        (r["mode_label"], r["workload"]): r
        for r in out_rows
        if r["stress_config"] == "baseline"
    }
    for r in out_rows:
        b = base.get((r["mode_label"], r["workload"]))
        if b and b.get("output_throughput"):
            r["outTPS_vs_baseline_pct"] = (
                r["output_throughput"] / b["output_throughput"] - 1.0
            ) * 100.0
        if b and b.get("median_ttft_ms"):
            r["ttft_vs_baseline_pct"] = (
                r["median_ttft_ms"] / b["median_ttft_ms"] - 1.0
            ) * 100.0

    out = {"rows": out_rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    for mode_label in sorted({r["mode_label"] for r in out_rows}):
        for workload in sorted(
            {r["workload"] for r in out_rows if r["mode_label"] == mode_label}
        ):
            print(f"\n## {mode_label} / {workload}")
            print(
                f"{'config':<18} {'TTFT_med':>9} {'TTFT%':>8} {'TPOT_med':>9} "
                f"{'outTPS':>8} {'out%':>8} {'stress_ops/s':>13}"
            )
            for r in out_rows:
                if r["mode_label"] != mode_label or r["workload"] != workload:
                    continue
                print(
                    f"{r['stress_config']:<18} "
                    f"{r['median_ttft_ms']:>9.1f} "
                    f"{r.get('ttft_vs_baseline_pct', 0):>+8.1f} "
                    f"{r['median_tpot_ms']:>9.1f} "
                    f"{r['output_throughput']:>8.1f} "
                    f"{r.get('outTPS_vs_baseline_pct', 0):>+8.1f} "
                    f"{(r.get('stress_ops_per_s') or 0):>13.2f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
