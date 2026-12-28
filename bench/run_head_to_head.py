#!/usr/bin/env python3
"""
ASMIE v0.5.0 - Reproducible Interleaved A/B Head-to-Head Benchmark Harness.

Zero-pip Python 3 stdlib orchestrator comparing ANY ASMIE v0.5.0 build against:
  - An intact v0.4.1 reference build (e.g. /tmp/asmie-v041-ref-build), OR
  - A saved baseline JSON (e.g. asmie_v041_baseline.json), OR
  - A clean git worktree built from --compare-git-ref (e.g. v0.4.1).

Statistical Rigor & Anti-Cheating Controls:
  - Physical-core pinning via `taskset -c <cpus>` (default: 0-5 when >= 6 cores)
  - Interleaved A/B execution (`A, B, B, A, ...`) across 5-7 warm runs to cancel
    thermal throttling and turbo-boost drift
  - Deterministic 200-resample 95% bootstrap CI (`seed=0x517CC1B727220A95`)
  - Output checksum verification (`output_hash`)
  - Hard ZERO-REGRESSION GATE (`--max-regression 5.0`, exits non-zero if ANY
    workload regresses statistically beyond threshold)
  - Emits both `asmie-bench-v2` JSON and paste-ready Markdown summary tables

Usage:
  python3 bench/run_head_to_head.py --v05-build-dir /tmp/asmie-build-bench \
      --v041-build-dir /tmp/asmie-v041-ref-build --runs 5 --max-regression 5.0 \
      --json /tmp/h2h.json --markdown /tmp/h2h.md
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from compare_json import (  # noqa: E402
    BOOTSTRAP_SEED,
    compare_benchmark_sets,
    compute_bootstrap_stats,
    extract_records,
    infer_higher_is_better,
    render_markdown_report,
)


def _git_sha(cwd: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _read_cpu_governor() -> str:
    gov = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov.is_file():
        try:
            return gov.read_text(encoding="utf-8").strip()
        except Exception:
            pass
    return "unknown"


def _read_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for ln in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.lower().startswith("model name"):
                    parts = ln.split(":", 1)
                    if len(parts) == 2:
                        return parts[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def _resolve_bench_binary(path_or_dir: Optional[str]) -> Optional[Path]:
    if not path_or_dir:
        return None
    p = Path(path_or_dir)
    if p.is_file() and os.access(str(p), os.X_OK):
        return p
    if p.is_dir():
        for cand in (
            p / "bench_asmie",
            p / "benchmarks" / "bench_asmie",
            p / "Release" / "bench_asmie.exe",
            p / "bench_asmie.exe",
        ):
            if cand.is_file():
                return cand
    return None


def _wrap_pin_cmd(cmd: List[str], pin_cpus: Optional[str]) -> List[str]:
    if not pin_cpus or pin_cpus.lower() in ("none", "off", "no"):
        return cmd
    taskset = shutil.which("taskset")
    if not taskset or platform.system().lower() != "linux":
        return cmd
    return [taskset, "-c", pin_cpus] + cmd


def _run_bench_once(
    bench_bin: Path,
    *,
    runs: int,
    quick: bool,
    pin_cpus: Optional[str],
) -> Dict[str, Any]:
    cmd = [str(bench_bin), "--runs", str(runs), "--json"]
    if quick:
        cmd.append("--quick")
    full_cmd = _wrap_pin_cmd(cmd, pin_cpus)
    proc = subprocess.run(
        full_cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def _aggregate_interleaved_runs(
    per_run_payloads: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Aggregate per-run single-iteration payloads into bootstrap-CI records."""
    assert len(per_run_payloads) > 0
    meta = dict(per_run_payloads[-1])
    grouped: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    order: List[Tuple[str, str, int]] = []

    for payload in per_run_payloads:
        for rec in payload.get("benchmarks", []):
            key = (
                str(rec.get("name", "")),
                str(rec.get("isa", "")),
                int(rec.get("threads", 1)),
            )
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(rec)

    aggregated: List[Dict[str, Any]] = []
    for key in order:
        items = grouped[key]
        meds = [float(x.get("median", 0.0)) for x in items]
        cold = float(items[0].get("cold", meds[0]))
        st = compute_bootstrap_stats(meds, cold=cold, seed=BOOTSTRAP_SEED)
        last = dict(items[-1])
        last["cold"] = round(st["cold"], 4)
        last["median"] = round(st["median"], 4)
        last["p95"] = round(st["p95"], 4)
        last["iqr"] = round(st["iqr"], 4)
        last["ci95_low"] = round(st["ci95_low"], 4)
        last["ci95_high"] = round(st["ci95_high"], 4)
        last["higher_is_better"] = infer_higher_is_better(last)
        # Verify hash consistency across runs for this binary
        hashes = [str(x.get("output_hash", "")) for x in items if x.get("output_hash")]
        if hashes:
            last["output_hash"] = hashes[-1]
            last["hash_consistent"] = (len(set(hashes)) == 1)
        aggregated.append(last)

    return meta, aggregated


def _run_interleaved_ab(
    v041_bin: Path,
    v05_bin: Path,
    *,
    runs: int,
    quick: bool,
    pin_cpus: Optional[str],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """Run interleaved A/B pairs (A,B / B,A) to cancel thermal and turbo drift."""
    a_payloads: List[Dict[str, Any]] = []
    b_payloads: List[Dict[str, Any]] = []

    for r in range(runs):
        # Alternate execution order each trial: (A, B), (B, A), (A, B), ...
        if r % 2 == 0:
            a_payloads.append(_run_bench_once(v041_bin, runs=1, quick=quick, pin_cpus=pin_cpus))
            b_payloads.append(_run_bench_once(v05_bin, runs=1, quick=quick, pin_cpus=pin_cpus))
        else:
            b_payloads.append(_run_bench_once(v05_bin, runs=1, quick=quick, pin_cpus=pin_cpus))
            a_payloads.append(_run_bench_once(v041_bin, runs=1, quick=quick, pin_cpus=pin_cpus))

    a_meta, a_recs = _aggregate_interleaved_runs(a_payloads)
    b_meta, b_recs = _aggregate_interleaved_runs(b_payloads)
    return a_meta, a_recs, b_meta, b_recs


def _build_git_ref_bench(git_ref: str, work_dir: Path) -> Path:
    wt = work_dir / "wt"
    bld = work_dir / "bld"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(wt), git_ref],
        cwd=str(REPO_ROOT),
        check=True,
        stdout=subprocess.DEVNULL,
    )
    try:
        cmake = shutil.which("cmake")
        if cmake:
            gen = ["-G", "Ninja"] if shutil.which("ninja") else []
            subprocess.run(
                [cmake, "-S", str(wt), "-B", str(bld)]
                + gen
                + [
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DASMIE_BUILD_SHARED=OFF",
                    "-DASMIE_BUILD_EXAMPLES=OFF",
                    "-DASMIE_BUILD_TESTS=OFF",
                    "-DASMIE_BUILD_BENCHES=ON",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            subprocess.run(
                [cmake, "--build", str(bld), "--target", "bench_asmie"],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            b = _resolve_bench_binary(str(bld))
            if b:
                return b
        subprocess.run(
            ["make", "PROFILE=native", "build/native/benchmarks/bench_asmie"],
            cwd=str(wt),
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return wt / "build" / "native" / "benchmarks" / "bench_asmie"
    finally:
        pass


def _probe_optional_hf_tokenizers() -> Optional[Dict[str, Any]]:
    """Optionally benchmark HuggingFace Rust tokenizers if installed locally (zero pip req)."""
    try:
        import time
        from tokenizers import Tokenizer  # type: ignore
        from tokenizers.models import BPE  # type: ignore
        from tokenizers.pre_tokenizers import ByteLevel  # type: ignore
    except Exception:
        return None
    try:
        vocab = {chr(32 + i): i for i in range(95)}
        tok = Tokenizer(BPE(vocab=vocab, merges=[]))
        tok.pre_tokenizer = ByteLevel()
        payload = ("{\"status\":\"ok\",\"engine\":\"ASMIE\",\"speed\":42} " * 12)[:512]
        _ = tok.encode(payload)
        times_ms = []
        for _ in range(5):
            t0 = time.perf_counter_ns()
            for _ in range(200):
                _ = tok.encode(payload)
            dt_ms = ((time.perf_counter_ns() - t0) * 1e-6) / 200.0
            times_ms.append(dt_ms)
        st = compute_bootstrap_stats(times_ms)
        return {
            "name": "hf_rust_tokenizers_512b",
            "unit": "ms",
            "median": round(st["median"], 4),
            "ci95_low": round(st["ci95_low"], 4),
            "ci95_high": round(st["ci95_high"], 4),
        }
    except Exception:
        return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="ASMIE v0.5.0 Reproducible Interleaved Head-to-Head Benchmark & Zero-Regression Gate"
    )
    ap.add_argument("--v05-bin", default=None, help="Path to v0.5.0 bench_asmie binary")
    ap.add_argument("--v05-build-dir", default=None, help="Path to v0.5.0 build directory")
    ap.add_argument("--v041-bin", default=None, help="Path to v0.4.1 bench_asmie binary")
    ap.add_argument("--v041-build-dir", default=None,
                    help="Path to v0.4.1 build directory (e.g. /tmp/asmie-v041-ref-build)")
    ap.add_argument("--baseline-json", default=None,
                    help="Path to saved baseline JSON (e.g. asmie_v041_baseline.json)")
    ap.add_argument("--compare-git-ref", default=None,
                    help="Build baseline bench_asmie from git ref in temporary worktree (e.g. v0.4.1)")
    ap.add_argument("--runs", type=int, default=5, help="Warm statistical runs (default: 5, 5-7 for proof)")
    ap.add_argument("--quick", action="store_true", help="Compact fast CI subset")
    ap.add_argument("--pin-cpus", default=None,
                    help="CPU list for taskset pinning (default: 0-5 on >=6 cores, 'none' to disable)")
    ap.add_argument("--max-regression", type=float, default=5.0,
                    help="Hard zero-regression gate threshold percent (default: 5.0)")
    ap.add_argument("--strict-median", action="store_true",
                    help="Fail on median regression even when 95%% CIs overlap")
    ap.add_argument("--include-external", action="store_true",
                    help="Also probe optional external comparators (HF tokenizers, bench_prove)")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="Write asmie-bench-v2 JSON report to path")
    ap.add_argument("--markdown", dest="md_out", default=None,
                    help="Write Markdown summary report to path")
    args = ap.parse_args(argv)

    if args.runs < 1 or args.runs > 64:
        print("ERROR: --runs must be in 1..64", file=sys.stderr)
        return 2

    # Default physical-core pinning: 0-5 when >= 6 logical CPUs
    pin_cpus = args.pin_cpus
    if pin_cpus is None:
        ncpu = os.cpu_count() or 1
        pin_cpus = "0-5" if ncpu >= 6 else f"0-{ncpu - 1}"

    # Locate v0.5.0 bench_asmie binary
    v05_bin = (
        _resolve_bench_binary(args.v05_bin)
        or _resolve_bench_binary(args.v05_build_dir)
        or _resolve_bench_binary(str(REPO_ROOT / "build" / "native"))
        or _resolve_bench_binary("/tmp/asmie-build-bench")
    )
    if v05_bin is None:
        print(
            "ERROR: Could not locate v0.5.0 bench_asmie binary. Pass --v05-bin or --v05-build-dir.",
            file=sys.stderr,
        )
        return 2

    # Locate v0.4.1 reference binary or baseline JSON
    v041_bin = _resolve_bench_binary(args.v041_bin) or _resolve_bench_binary(args.v041_build_dir)
    if v041_bin is None and args.baseline_json is None and args.compare_git_ref is None:
        default_ref = Path("/tmp/asmie-v041-ref-build")
        v041_bin = _resolve_bench_binary(str(default_ref))

    tmp_wt_ctx = None
    try:
        if v041_bin is None and args.compare_git_ref:
            tmp_wt_ctx = tempfile.TemporaryDirectory(prefix="asmie_h2h_ref_")
            v041_bin = _build_git_ref_bench(args.compare_git_ref, Path(tmp_wt_ctx.name))

        mode = "single"
        base_records: List[Dict[str, Any]] = []
        v05_records: List[Dict[str, Any]] = []
        v05_meta: Dict[str, Any] = {}
        base_label = args.compare_git_ref or "v0.4.1"

        if v041_bin is not None:
            mode = "interleaved_ab"
            a_meta, a_recs, b_meta, b_recs = _run_interleaved_ab(
                v041_bin,
                v05_bin,
                runs=args.runs,
                quick=args.quick,
                pin_cpus=pin_cpus,
            )
            base_records.extend(a_recs)
            v05_records = b_recs
            v05_meta = b_meta
            base_label = f"v{a_meta.get('version', '0.4.1')} (live A/B)"
        else:
            mode = "vs_saved_json"
            v05_meta = _run_bench_once(
                v05_bin, runs=args.runs, quick=args.quick, pin_cpus=pin_cpus
            )
            v05_records = extract_records(v05_meta)

        if args.baseline_json:
            saved_data = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
            saved_recs = extract_records(saved_data)
            if not base_records:
                base_records = saved_recs
                base_label = f"v{saved_data.get('version', '0.4.1')} (saved JSON)"
            else:
                # Merge any extra_pinned_records (e.g. 151K tok/grammar/sampler) not in live v0.4.1 bench_asmie
                live_names = {(r.get("name"), int(r.get("threads", 1))) for r in base_records}
                for sr in saved_recs:
                    if (sr.get("name"), int(sr.get("threads", 1))) not in live_names:
                        base_records.append(sr)

        if not base_records:
            print(
                "ERROR: No baseline provided (pass --v041-build-dir, --baseline-json, or --compare-git-ref).",
                file=sys.stderr,
            )
            return 2

        comp = compare_benchmark_sets(
            base_records,
            v05_records,
            max_regression_pct=args.max_regression,
            strict_median=args.strict_median,
        )

        host_block = dict(v05_meta.get("host", {}))
        host_block["cpu_model"] = _read_cpu_model()
        host_block["governor"] = _read_cpu_governor()
        host_block["pinned_cpus"] = pin_cpus

        ext_refs: Dict[str, Any] = {}
        if args.include_external:
            hf = _probe_optional_hf_tokenizers()
            if hf:
                ext_refs["hf_rust_tokenizers"] = hf

        payload = {
            "schema": "asmie-bench-v2",
            "compat_schema": "asmie-bench-v1",
            "version": v05_meta.get("version", "0.5.0"),
            "git_sha": _git_sha(REPO_ROOT),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": mode,
            "runs": args.runs,
            "quick": bool(args.quick),
            "bootstrap_seed": hex(BOOTSTRAP_SEED),
            "host": host_block,
            "roofline": v05_meta.get("roofline", {}),
            "benchmarks": v05_records,
            "baseline_label": base_label,
            "comparisons": comp["comparisons"],
            "external_refs": ext_refs,
            "gate": {
                "max_regression_pct": comp["max_regression_pct"],
                "matched_count": comp["matched_count"],
                "improved_count": comp["improved_count"],
                "regression_count": comp["regression_count"],
                "hash_mismatch_count": comp["hash_mismatch_count"],
                "geomean_simd_speedup": comp["geomean_simd_speedup"],
                "passed": comp["gate_passed"],
            },
        }

        md = render_markdown_report(
            comp,
            base_label=base_label,
            cand_label=f"v{payload['version']}",
            host_info=host_block,
        )

        if args.json_out:
            Path(args.json_out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if args.md_out:
            Path(args.md_out).write_text(md, encoding="utf-8")
        else:
            sys.stdout.write(md)

        if not comp["gate_passed"]:
            for r in comp["regressions"]:
                print(
                    f"[FAIL REGRESSION] {r['name']} ({r['threads']}T, {r['isa_bucket']}): "
                    f"{r['base_median']:.3f} -> {r['cand_median']:.3f} {r['unit']} "
                    f"({r['speedup']:.3f}x, -{r['regression_pct']:.2f}%)",
                    file=sys.stderr,
                )
            for r in comp["hash_mismatches"]:
                print(
                    f"[FAIL HASH_MISMATCH] {r['name']} ({r['threads']}T): "
                    f"{r['output_hash_base']} != {r['output_hash_cand']}",
                    file=sys.stderr,
                )
            return 1
        return 0
    finally:
        if tmp_wt_ctx is not None:
            wt = Path(tmp_wt_ctx.name) / "wt"
            if wt.exists():
                subprocess.run(
                    ["git", "worktree", "remove", "--force", str(wt)],
                    cwd=str(REPO_ROOT),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            tmp_wt_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
