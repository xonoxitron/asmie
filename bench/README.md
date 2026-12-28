# ASMIE v0.5.0 Reproducible Head-to-Head Benchmark Suite

Zero-dependency (`python3` stdlib + compiled C99 `bench_asmie` / `asmie-cli bench`) benchmark harness providing statistically rigorous, anti-cheating hardware roofline proofs and an automated **Zero-Regression CI Gate**.

## Reproducibility Protocol & Hardware Controls

1. **Physical-Core Pinning (`taskset`)**:
   By default on Linux hosts with `>= 6` logical CPUs, `bench/run_head_to_head.py` pins execution to physical cores (`taskset -c 0-5`, configurable via `--pin-cpus`) to eliminate SMT oversubscription and scheduler migration noise.
2. **Interleaved A/B Execution (`A, B, B, A, ...`)**:
   When comparing two binaries (`v0.4.1` vs `v0.5.0`), the harness alternates execution order across `N` warm trials (`--runs 5` or `--runs 7`) so thermal throttling and turbo-boost drift affect both builds symmetrically.
3. **Cold Cache Scrubbing**:
   Out-of-L3 STREAM Triad and cold-DRAM GEMV measurements scrub `max(64 MiB, 4 * L3_bytes)` before measurement.
4. **Deterministic Bootstrap 95% CI**:
   All warm runs report `cold`, `median`, `p95`, `iqr`, and a deterministic 200-resample 95% percentile bootstrap confidence interval (`seed = 0x517CC1B727220A95`).
5. **Output Integrity Checksum (`output_hash`)**:
   Kernels compute an FNV-1a 32-bit anti-DCE checksum over output vectors/tokens so compiler dead-code elimination or silent accuracy degradation cannot inflate scores.
6. **Hard Zero-Regression Gate (`--max-regression 5.0`)**:
   Exits non-zero (`1`) if ANY non-roofline kernel or workload regresses statistically beyond the threshold (both median below threshold and non-overlapping 95% CI, or exact-output `output_hash` mismatch).

## Quick Commands

### 1. Compare `v0.5.0` Live Interleaved A/B Against Intact `v0.4.1` Build
```bash
python3 bench/run_head_to_head.py \
  --v05-build-dir build/native \
  --v041-build-dir /tmp/asmie-v041-ref-build \
  --runs 7 \
  --pin-cpus 0-5 \
  --max-regression 5.0 \
  --json /tmp/asmie_v05_vs_v041.json \
  --markdown /tmp/asmie_v05_vs_v041.md
```

### 2. Compare `v0.5.0` Against a Saved `v0.4.1` Baseline JSON
```bash
python3 bench/run_head_to_head.py \
  --v05-build-dir build/native \
  --baseline-json /path/to/asmie_v041_baseline.json \
  --runs 5 \
  --max-regression 5.0 \
  --json /tmp/asmie_v05_vs_saved.json
```

### 3. Automated Git-Ref Comparison (Clean Worktree Build)
```bash
python3 bench/run_head_to_head.py \
  --v05-build-dir build/native \
  --compare-git-ref v0.4.1 \
  --runs 7 \
  --max-regression 5.0 \
  --json /tmp/asmie_v05_proof.json
```

### 4. Compare Any Two Saved JSON Reports Directly
```bash
python3 bench/compare_json.py \
  --baseline baseline.json \
  --candidate candidate.json \
  --max-regression 5.0 \
  --markdown summary.md \
  --json diff.json
```

### 5. Self-Contained CLI & Full Roofline Proof Suite
```bash
# Built-in CLI benchmark (asmie-bench-v2 JSON)
build/native/asmie-cli bench --quick --json

# Full roofline + GCC -O3 -march=native AutoVec + NumPy/OpenBLAS + 6 MCU ELFs
make bench-prove
```

## Supported JSON Schemas

- `asmie-bench-v1`: Native `benchmarks/bench_asmie --json` schema (preserved for backward compatibility with `tests/test_e2e_dx.sh` and v0.4.x tooling).
- `asmie-bench-v2`: Superset emitted by `bench/run_head_to_head.py` and `asmie-cli bench --json` (`compat_schema: "asmie-bench-v1"`), adding `git_sha`, `timestamp_utc`, `iqr`, `output_hash`, `comparisons`, and `gate` status.
- `asmie-v041-wave0-baseline-v1`: Wave-0 pinned baseline archive containing both `bench_asmie_records` and `extra_pinned_records` (151K tokenizer, 151K grammar, 151K sampler, ASPX prefix, GEMM M-sweep, quantized FlashAttention).
