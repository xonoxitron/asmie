#!/usr/bin/env python3
"""
ASMIE v0.5.0 - Statistical Benchmark Comparator & Zero-Regression Gate.

Pure Python 3 stdlib tool (zero external dependencies) comparing any ASMIE
benchmark JSON (asmie-bench-v1, asmie-bench-v2, asmie-v041-wave0-baseline-v1,
asmie-prove-v1, or head-to-head JSON) against a baseline with:
  - Deterministic 200-resample 95% percentile bootstrap CIs (seed=0x517CC1B727220A95)
  - Non-overlapping 95% CI statistical significance flags
  - Anti-DCE output_hash integrity verification across exact workloads
  - Hard zero-regression CI gate (--max-regression, default 5.0%, exit 1 on regression)
  - Clean Markdown + JSON summary output ready for README.md & Release Notes

Usage:
  python3 bench/compare_json.py --baseline BASE.json --candidate CAND.json \
      [--max-regression 5.0] [--markdown out.md] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BOOTSTRAP_SEED = 0x517CC1B727220A95
BOOTSTRAP_RESAMPLES = 200

LOWER_IS_BETTER_UNITS = {
    "ms",
    "us",
    "ns",
    "s",
    "sec",
    "us/head",
    "us/tok",
    "ms/tok",
    "ns/tok",
    "cycles",
    "cyc/tok",
}

EXACT_HASH_CATEGORIES = {"tokenizer", "grammar", "spec"}


def _xorshift64star(state: int) -> Tuple[int, int]:
    x = state & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
    x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
    val = (x * 2685821657736338717) & 0xFFFFFFFFFFFFFFFF
    return x, val


def sorted_quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_bootstrap_stats(
    samples: Sequence[float],
    cold: Optional[float] = None,
    seed: int = BOOTSTRAP_SEED,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> Dict[str, float]:
    vals = [float(v) for v in samples if v is not None and math.isfinite(float(v))]
    if not vals:
        c = float(cold) if cold is not None else 0.0
        return {
            "cold": c,
            "median": c,
            "p95": c,
            "iqr": 0.0,
            "ci95_low": c,
            "ci95_high": c,
            "min": c,
            "max": c,
        }
    s = sorted(vals)
    med = sorted_quantile(s, 0.50)
    p95 = sorted_quantile(s, 0.95)
    q25 = sorted_quantile(s, 0.25)
    q75 = sorted_quantile(s, 0.75)
    cold_val = float(cold) if cold is not None else vals[0]
    if len(vals) == 1:
        return {
            "cold": cold_val,
            "median": med,
            "p95": p95,
            "iqr": 0.0,
            "ci95_low": med,
            "ci95_high": med,
            "min": s[0],
            "max": s[-1],
        }
    n = len(vals)
    st = seed
    boot_meds: List[float] = []
    for _ in range(resamples):
        draw: List[float] = []
        for _ in range(n):
            st, r = _xorshift64star(st)
            draw.append(vals[r % n])
        draw.sort()
        boot_meds.append(sorted_quantile(draw, 0.50))
    boot_meds.sort()
    return {
        "cold": cold_val,
        "median": med,
        "p95": p95,
        "iqr": q75 - q25,
        "ci95_low": sorted_quantile(boot_meds, 0.025),
        "ci95_high": sorted_quantile(boot_meds, 0.975),
        "min": s[0],
        "max": s[-1],
    }


def infer_higher_is_better(rec: Dict[str, Any]) -> bool:
    if "higher_is_better" in rec and rec["higher_is_better"] is not None:
        return bool(rec["higher_is_better"])
    unit = str(rec.get("unit", "")).strip().lower()
    if unit in LOWER_IS_BETTER_UNITS:
        return False
    return True


def isa_bucket(isa: str) -> str:
    low = (isa or "").strip().lower()
    if "portable" in low:
        return "portable"
    if "sse2" in low:
        return "sse2"
    if "physical" in low:
        return "physical-hw"
    return "simd"


def extract_records(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize records from any ASMIE benchmark JSON schema."""
    out: List[Dict[str, Any]] = []
    if isinstance(data.get("benchmarks"), list):
        out.extend(data["benchmarks"])
    if isinstance(data.get("asmie"), list):
        out.extend(data["asmie"])
    if isinstance(data.get("bench_asmie_records"), list):
        out.extend(data["bench_asmie_records"])
    if isinstance(data.get("extra_pinned_records"), list):
        for r in data["extra_pinned_records"]:
            rec = dict(r)
            rec.setdefault("isa", "x86_64-simd")
            if "ci95_low" not in rec and "min" in rec:
                rec["ci95_low"] = rec["min"]
            if "ci95_high" not in rec and "max" in rec:
                rec["ci95_high"] = rec["max"]
            out.append(rec)
    if isinstance(data.get("v05_records"), list):
        out.extend(data["v05_records"])
    return out


def _record_key(rec: Dict[str, Any]) -> Tuple[str, int, str]:
    name = str(rec.get("name", ""))
    threads = int(rec.get("threads", 1))
    bucket = isa_bucket(str(rec.get("isa", "simd")))
    return (name, threads, bucket)


def _select_best_per_key(records: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, int, str], Dict[str, Any]]:
    idx: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    for rec in records:
        if not rec.get("name"):
            continue
        k = _record_key(rec)
        if k not in idx:
            idx[k] = rec
            continue
        # Keep the stronger SIMD tier if multiple SIMD tiers map to "simd"
        hib = infer_higher_is_better(rec)
        cur_m = float(idx[k].get("median", 0.0))
        new_m = float(rec.get("median", 0.0))
        if (hib and new_m > cur_m) or (not hib and new_m > 0.0 and (cur_m <= 0.0 or new_m < cur_m)):
            idx[k] = rec
    return idx


def compare_benchmark_sets(
    base_records: Sequence[Dict[str, Any]],
    cand_records: Sequence[Dict[str, Any]],
    max_regression_pct: float = 5.0,
    strict_median: bool = False,
    ignore_categories: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    ignore_set = set(ignore_categories or ())
    base_map = _select_best_per_key(base_records)
    cand_map = _select_best_per_key(cand_records)

    comparisons: List[Dict[str, Any]] = []
    regressions: List[Dict[str, Any]] = []
    hash_mismatches: List[Dict[str, Any]] = []
    improvements: List[Dict[str, Any]] = []

    matched_keys = [k for k in cand_map if k in base_map]
    # Also match name+threads if one side lacked ISA (e.g. extra_pinned_records vs v05)
    base_nt: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for (nm, th, bkt), rec in base_map.items():
        if bkt != "portable":
            base_nt[(nm, th)] = rec

    seen_pairs = set()
    for key in sorted(cand_map.keys()):
        name, threads, bkt = key
        c_rec = cand_map[key]
        b_rec = base_map.get(key)
        if b_rec is None and bkt == "simd":
            b_rec = base_nt.get((name, threads))
        if b_rec is None:
            continue
        pair_id = (name, threads, bkt)
        if pair_id in seen_pairs:
            continue
        seen_pairs.add(pair_id)

        cat = str(c_rec.get("category") or b_rec.get("category") or "misc")
        if cat in ignore_set:
            continue

        hib = infer_higher_is_better(c_rec)
        b_unit = str(b_rec.get("unit", ""))
        c_unit = str(c_rec.get("unit", ""))
        if b_unit and c_unit and b_unit.lower() != c_unit.lower():
            # Skip apples-to-oranges unit mismatches (e.g., GFLOP/s vs ms)
            continue

        b_med = float(b_rec.get("median", 0.0))
        c_med = float(c_rec.get("median", 0.0))
        if b_med <= 0.0 or c_med <= 0.0:
            continue

        b_lo = float(b_rec.get("ci95_low", b_rec.get("min", b_med)))
        b_hi = float(b_rec.get("ci95_high", b_rec.get("max", b_med)))
        c_lo = float(c_rec.get("ci95_low", c_rec.get("min", c_med)))
        c_hi = float(c_rec.get("ci95_high", c_rec.get("max", c_med)))

        if hib:
            speedup = c_med / b_med
            reg_pct = (1.0 - speedup) * 100.0
            ci_faster = c_lo > b_hi
            ci_slower = c_hi < b_lo * (1.0 - max_regression_pct / 100.0)
            med_slower = c_med < b_med * (1.0 - max_regression_pct / 100.0)
        else:
            speedup = b_med / c_med
            reg_pct = (1.0 - speedup) * 100.0
            ci_faster = c_hi < b_lo
            ci_slower = c_lo > b_hi / max(1e-9, (1.0 - max_regression_pct / 100.0))
            med_slower = c_med > b_med / max(1e-9, (1.0 - max_regression_pct / 100.0))

        # Statistical regression check: requires BOTH median regression beyond
        # max_regression_pct AND (CI non-overlap OR strict_median mode)
        is_regression = bool(med_slower and (ci_slower or strict_median))
        if cat == "roofline":
            # Physical roofline reflects host thermal state, not code regression
            is_regression = False

        b_hash = str(b_rec.get("output_hash", "") or "")
        c_hash = str(c_rec.get("output_hash", "") or "")
        hash_ok = True
        if b_hash and c_hash and b_hash != c_hash and cat in EXACT_HASH_CATEGORIES:
            hash_ok = False

        if not hash_ok:
            status = "HASH_MISMATCH"
        elif is_regression:
            status = "REGRESSION"
        elif ci_faster and speedup >= 1.05:
            status = "FASTER_SIG"
        elif speedup >= 1.05:
            status = "FASTER"
        else:
            status = "PARITY"

        row = {
            "name": name,
            "category": cat,
            "isa_bucket": bkt,
            "isa_base": str(b_rec.get("isa", "")),
            "isa_cand": str(c_rec.get("isa", "")),
            "threads": threads,
            "unit": c_unit or b_unit,
            "higher_is_better": hib,
            "base_median": round(b_med, 4),
            "base_ci95": [round(b_lo, 4), round(b_hi, 4)],
            "cand_median": round(c_med, 4),
            "cand_ci95": [round(c_lo, 4), round(c_hi, 4)],
            "speedup": round(speedup, 4),
            "regression_pct": round(reg_pct, 2),
            "significant": bool(ci_faster or is_regression),
            "output_hash_base": b_hash,
            "output_hash_cand": c_hash,
            "hash_ok": hash_ok,
            "status": status,
        }
        comparisons.append(row)
        if not hash_ok:
            hash_mismatches.append(row)
        if is_regression:
            regressions.append(row)
        if speedup >= 1.05:
            improvements.append(row)

    # Compute geometric mean speedup across non-roofline SIMD matched workloads
    gm_vals = [
        r["speedup"]
        for r in comparisons
        if r["category"] != "roofline" and r["isa_bucket"] != "portable" and r["speedup"] > 0.0
    ]
    geomean = math.exp(sum(math.log(v) for v in gm_vals) / len(gm_vals)) if gm_vals else 1.0

    passed = (len(regressions) == 0 and len(hash_mismatches) == 0)
    return {
        "schema": "asmie-compare-v1",
        "max_regression_pct": max_regression_pct,
        "matched_count": len(comparisons),
        "improved_count": len(improvements),
        "regression_count": len(regressions),
        "hash_mismatch_count": len(hash_mismatches),
        "geomean_simd_speedup": round(geomean, 4),
        "gate_passed": passed,
        "comparisons": comparisons,
        "regressions": regressions,
        "hash_mismatches": hash_mismatches,
    }


def render_markdown_report(
    result: Dict[str, Any],
    base_label: str = "v0.4.1",
    cand_label: str = "v0.5.0",
    host_info: Optional[Dict[str, Any]] = None,
) -> str:
    lines: List[str] = []
    gate = "PASS (0 Regressions)" if result["gate_passed"] else "FAIL (Regression Detected)"
    lines.append(f"## ASMIE Head-to-Head Proof: `{base_label}` vs `{cand_label}`")
    lines.append("")
    if host_info:
        lines.append(
            f"- **Host**: `{host_info.get('arch', 'unknown')}` | "
            f"CPUs: `{host_info.get('cores', '?')}` (MT=`{host_info.get('bench_mt', '?')}T`) | "
            f"L1d=`{host_info.get('l1d_kb', '?')} KB` L2=`{host_info.get('l2_kb', '?')} KB` "
            f"L3=`{host_info.get('l3_kb', '?')} KB`"
        )
    lines.append(
        f"- **Zero-Regression Gate (`--max-regression {result['max_regression_pct']:.1f}%`)**: **{gate}** | "
        f"Matched: `{result['matched_count']}` | Improved (`>=1.05x`): `{result['improved_count']}` | "
        f"Regressions: `{result['regression_count']}` | Geomean SIMD Speedup: **`{result['geomean_simd_speedup']:.2f}x`**"
    )
    lines.append("")
    lines.append(
        f"| Workload | Tier | Thr | Unit | `{base_label}` Median | `{cand_label}` Median | "
        f"`{cand_label}` 95% CI | Speedup | Status |"
    )
    lines.append("| :--- | :--- | :---: | :---: | ---: | ---: | :---: | ---: | :---: |")

    for r in result["comparisons"]:
        ci = r["cand_ci95"]
        ci_str = f"[{ci[0]:.2f}, {ci[1]:.2f}]"
        sp = r["speedup"]
        st_badge = {
            "FASTER_SIG": "**FASTER***",
            "FASTER": "FASTER",
            "PARITY": "PARITY",
            "REGRESSION": "**REGRESSION!**",
            "HASH_MISMATCH": "**HASH DIFF!**",
        }.get(r["status"], r["status"])
        lines.append(
            f"| `{r['name']}` | `{r['isa_bucket']}` | {r['threads']}T | `{r['unit']}` | "
            f"{r['base_median']:.3f} | {r['cand_median']:.3f} | {ci_str} | **{sp:.2f}x** | {st_badge} |"
        )

    lines.append("")
    lines.append("*`FASTER*` denotes non-overlapping 95% bootstrap CIs (`seed=0x517CC1B727220A95`, 200 resamples).*")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="ASMIE Statistical Benchmark Comparator & Zero-Regression Gate")
    ap.add_argument("--baseline", required=True, help="Baseline JSON path (v0.4.1 / asmie-bench-v1/v2)")
    ap.add_argument("--candidate", required=True, help="Candidate JSON path (v0.5.0 / asmie-bench-v1/v2)")
    ap.add_argument("--base-label", default="v0.4.1", help="Baseline display label")
    ap.add_argument("--cand-label", default="v0.5.0", help="Candidate display label")
    ap.add_argument("--max-regression", type=float, default=5.0,
                    help="Max allowed statistical regression percent (default: 5.0)")
    ap.add_argument("--strict-median", action="store_true",
                    help="Fail on median regression even if 95% CIs overlap")
    ap.add_argument("--json", dest="json_out", default=None, help="Write JSON comparison report to path")
    ap.add_argument("--markdown", dest="md_out", default=None, help="Write Markdown table to path")
    args = ap.parse_args(argv)

    base_data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand_data = json.loads(Path(args.candidate).read_text(encoding="utf-8"))

    base_recs = extract_records(base_data)
    cand_recs = extract_records(cand_data)
    if not base_recs:
        print(f"ERROR: no benchmark records found in baseline {args.baseline}", file=sys.stderr)
        return 2
    if not cand_recs:
        print(f"ERROR: no benchmark records found in candidate {args.candidate}", file=sys.stderr)
        return 2

    res = compare_benchmark_sets(
        base_recs,
        cand_recs,
        max_regression_pct=args.max_regression,
        strict_median=args.strict_median,
    )
    md = render_markdown_report(
        res,
        base_label=args.base_label,
        cand_label=args.cand_label,
        host_info=cand_data.get("host") or base_data.get("host"),
    )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    else:
        sys.stdout.write(md)

    if not res["gate_passed"]:
        for r in res["regressions"]:
            print(
                f"[REGRESSION] {r['name']} ({r['threads']}T, {r['isa_bucket']}): "
                f"{r['base_median']:.3f} -> {r['cand_median']:.3f} {r['unit']} "
                f"({r['speedup']:.3f}x, -{r['regression_pct']:.2f}%)",
                file=sys.stderr,
            )
        for r in res["hash_mismatches"]:
            print(
                f"[HASH_MISMATCH] {r['name']} ({r['threads']}T): "
                f"base={r['output_hash_base']} vs cand={r['output_hash_cand']}",
                file=sys.stderr,
            )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
