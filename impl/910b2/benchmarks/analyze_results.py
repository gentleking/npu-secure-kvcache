#!/usr/bin/env python3
"""Aggregate AI-Core scheduling benchmark results across modes."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def load_runs(mode_dir: Path) -> dict[str, dict[str, Any]]:
    """Return {(mode_label, workload): aggregated}."""
    runs_dir = mode_dir / "runs"
    out: dict[str, dict[str, Any]] = {}
    if not runs_dir.exists():
        return out
    for mode_label_dir in sorted(runs_dir.iterdir()):
        if not mode_label_dir.is_dir():
            continue
        for workload_dir in sorted(mode_label_dir.iterdir()):
            if not workload_dir.is_dir():
                continue
            reps = sorted(workload_dir.glob("r*.json"))
            if not reps:
                continue
            rows = [json.loads(p.read_text(encoding="utf-8")) for p in reps]
            work = workload_dir.name
            key = f"{mode_label_dir.name}::{work}"
            out[key] = aggregate(rows, workload=work, mode_label=mode_label_dir.name)
    return out


def _median(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
    return statistics.median(vals) if vals else None


def aggregate(
    rows: list[dict[str, Any]], *, workload: str, mode_label: str
) -> dict[str, Any]:
    def med_npu(field: str):
        vals = [
            float(r["npu_stats"][field])
            for r in rows
            if isinstance(r.get("npu_stats"), dict)
            and isinstance(r["npu_stats"].get(field), (int, float))
        ]
        return statistics.median(vals) if vals else None

    fields = [
        "duration",
        "request_throughput",
        "output_throughput",
        "completed",
        "failed",
        "num_prompts",
        "median_ttft_ms",
        "mean_ttft_ms",
        "p90_ttft_ms",
        "p95_ttft_ms",
        "p99_ttft_ms",
        "median_tpot_ms",
        "mean_tpot_ms",
        "p95_tpot_ms",
        "p99_tpot_ms",
        "median_itl_ms",
        "p95_itl_ms",
        "median_e2el_ms",
        "p95_e2el_ms",
        "p99_e2el_ms",
        "max_concurrency",
        "output_len",
        "prompt_kind",
        "mean_prompt_tokens",
        "mean_output_tokens",
    ]
    agg: dict[str, Any] = {
        "mode_label": mode_label,
        "workload": workload,
        "repeats": len(rows),
    }
    for f in fields:
        agg[f] = _median(rows, f)
    agg["aicore_pct_mean"] = med_npu("aicore_pct_mean")
    agg["aicore_pct_max"] = med_npu("aicore_pct_max")
    agg["aicore_pct_p95"] = med_npu("aicore_pct_p95")
    agg["hbm_used_mb_max"] = med_npu("hbm_used_mb_max")
    # output hashes across records for consistency check
    out_hashes = []
    for r in rows:
        recs = r.get("records") or []
        out_hashes.append(tuple(x.get("output_sha256") for x in recs))
    agg["output_hash_sets"] = out_hashes
    return agg


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode_dirs",
        nargs="+",
        help="directories containing runs/<mode_label>/<workload>/r*.json",
    )
    p.add_argument("--outdir", default=None)
    args = p.parse_args()

    all_data: dict[str, dict[str, Any]] = {}
    for d in args.mode_dirs:
        all_data.update(load_runs(Path(d)))

    # organize by workload -> mode_label
    by_workload: dict[str, dict[str, dict[str, Any]]] = {}
    for k, v in all_data.items():
        by_workload.setdefault(v["workload"], {})[v["mode_label"]] = v

    summary = {"by_workload": {}}
    for work, modes in sorted(by_workload.items()):
        summary["by_workload"][work] = {}
        for ml, agg in sorted(modes.items()):
            clean = {k: v for k, v in agg.items() if k != "output_hash_sets"}
            summary["by_workload"][work][ml] = clean
        # check output consistency across modes for this workload.
        # B0 (no LMCache) can differ by batching nondeterminism; compare
        # LMCache modes separately as plain-vs-encrypted correctness check.
        hashes = {}
        for ml, agg in modes.items():
            hashes[ml] = agg["output_hash_sets"]

        def _consistent(labels: list[str]) -> bool:
            if len(labels) < 2:
                return True
            ref = hashes[labels[0]]
            for ml in labels[1:]:
                other = hashes[ml]
                if len(ref) != len(other):
                    return False
                for a, b in zip(ref, other):
                    if a != b:
                        return False
            return True

        all_ml = sorted(hashes)
        lmc_ml = [m for m in all_ml if m != "B0_vllm_only"]
        summary["by_workload"][work]["_outputs_consistent_lmcache"] = _consistent(lmc_ml)
        summary["by_workload"][work]["_outputs_consistent_all"] = _consistent(all_ml)

    outdir = Path(args.outdir) if args.outdir else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "aggregated.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    # Print concise table
    mode_order = ["B0_vllm_only", "B1_lmcache_plain", "E0_encrypted_legacy", "E1_encrypted_pipeline", "E1_async_store"]
    for work, data in sorted(summary["by_workload"].items()):
        print(f"\n## {work}")
        print(
            f"{'mode':<26} {'reps':>4} {'TTFT_med':>9} {'TTFT_p95':>9} "
            f"{'TPOT_med':>9} {'reqTPS':>7} {'outTPS':>7} {'dur_s':>7} "
            f"{'AIC%':>6} {'AICmax':>6} {'HBM_MB':>8}"
        )
        for ml in mode_order:
            if ml not in data:
                continue
            a = data[ml]
            f = lambda k: (f"{a.get(k):.1f}" if isinstance(a.get(k), (int, float)) else "-")
            print(
                f"{ml:<26} {a.get('repeats',0):>4} {f('median_ttft_ms'):>9} "
                f"{f('p95_ttft_ms'):>9} {f('median_tpot_ms'):>9} "
                f"{f('request_throughput'):>7} {f('output_throughput'):>7} "
                f"{f('duration'):>7} {f('aicore_pct_mean'):>6} "
                f"{f('aicore_pct_max'):>6} {f('hbm_used_mb_max'):>8}"
            )
        print(
            "  outputs_consistent(lmcache):",
            data.get("_outputs_consistent_lmcache"),
            "all:",
            data.get("_outputs_consistent_all"),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
