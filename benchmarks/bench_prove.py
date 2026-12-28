#!/usr/bin/env python3
"""
ASMIE v0.5.0 - Reproducible Hardware Roofline & Head-to-Head Proof Suite

Zero-pip Python 3 stdlib harness that proves ASMIE's real hardware efficiency
on the local CPU through apples-to-apples live measurements:
  1. Invokes `bench_asmie --json` (live Physical STREAM Triad DRAM & Peak FMA
     Roofline + ASMIE Hand-Tuned ASM + Portable ISO C99 + v0.4.0 Frontier +
     v0.5.0 Acceleration Suite + LLM).
  2. Live-compiles a fair `gcc -O3 -march=native -ffast-math -funroll-loops`
     auto-vectorized C99 baseline with identical dims, threads, and 5-run median
     + 95% bootstrap CI on the exact same machine.
  3. Auto-detects local NumPy/OpenBLAS (optional, zero pip requirement) and runs
     matching 1T & MT FP32 GEMV and GEMM baselines when installed.
  4. Reads live bare-metal Cortex-M ELF footprints via `arm-none-eabi-size` when
     available in `build/mcu/` and enforces exact <= v0.4.1 byte locks.

Usage:
  python3 benchmarks/bench_prove.py [--bench-bin PATH] [--runs N] [--quick] [--json FILE]
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile


GCC_AUTOVEC_SRC = r'''
#ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static int cmp_d(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static double qtl(const double *s, size_t n, double q) {
    if (n == 0U) return 0.0;
    if (n == 1U) return s[0];
    double p = q * (double)(n - 1U);
    size_t lo = (size_t)p;
    size_t hi = (lo + 1U < n) ? (lo + 1U) : lo;
    double f = p - (double)lo;
    return s[lo] * (1.0 - f) + s[hi] * f;
}

typedef struct stats_s { double median, ci_lo, ci_hi; } stats_t;

static stats_t calc_stats(const double *vals, size_t n) {
    double s[64], bm[200], samp[64];
    if (n > 64U) n = 64U;
    memcpy(s, vals, n * sizeof(double));
    qsort(s, n, sizeof(double), cmp_d);
    stats_t out;
    out.median = qtl(s, n, 0.50);
    if (n == 1U) { out.ci_lo = out.ci_hi = out.median; return out; }
    uint64_t seed = UINT64_C(0x517CC1B727220A95);
    for (size_t b = 0; b < 200U; b++) {
        for (size_t i = 0; i < n; i++) samp[i] = vals[xorshift64(&seed) % n];
        qsort(samp, n, sizeof(double), cmp_d);
        bm[b] = qtl(samp, n, 0.50);
    }
    qsort(bm, 200U, sizeof(double), cmp_d);
    out.ci_lo = qtl(bm, 200U, 0.025);
    out.ci_hi = qtl(bm, 200U, 0.975);
    return out;
}

typedef struct { uint16_t d; int8_t qs[32]; } blk_q8_t;
typedef struct { uint16_t d; uint8_t qs[16]; } blk_q4_t;
typedef struct { uint8_t e; uint8_t qs[16]; } blk_mx_t;

static inline float e8m0_f32(uint8_t e) {
    union { uint32_t u; float f; } c;
    c.u = (e == 0U) ? UINT32_C(0x00400000) : ((uint32_t)e << 23);
    return c.f;
}

static const float K_E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static void gemv_f32_ref(float *restrict y, const float *restrict w,
                         const float *restrict x, size_t r0, size_t r1, size_t k) {
    for (size_t r = r0; r < r1; r++) {
        const float *wr = w + r * k;
        float acc = 0.0f;
        for (size_t i = 0; i < k; i++) acc += wr[i] * x[i];
        y[r] = acc;
    }
}

static void gemv_q4_0_ref(float *restrict y, const blk_q4_t *restrict w,
                          const blk_q8_t *restrict x, size_t r0, size_t r1, size_t nb) {
    for (size_t r = r0; r < r1; r++) {
        const blk_q4_t *wr = w + r * nb;
        float sum = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            int32_t isum = 0;
            for (size_t j = 0; j < 16U; j++) {
                int32_t q0 = (int32_t)(wr[b].qs[j] & 0x0FU) - 8;
                int32_t q1 = (int32_t)(wr[b].qs[j] >> 4) - 8;
                isum += q0 * (int32_t)x[b].qs[j] + q1 * (int32_t)x[b].qs[j + 16U];
            }
            sum += (float)isum * 0.0025f;
        }
        y[r] = sum;
    }
}

static void gemv_mxfp4_ref(float *restrict y, const blk_mx_t *restrict w,
                           const float *restrict x, size_t r0, size_t r1, size_t nb) {
    for (size_t r = r0; r < r1; r++) {
        const blk_mx_t *wr = w + r * nb;
        float sum = 0.0f;
        for (size_t b = 0; b < nb; b++) {
            const float *xb = x + b * 32U;
            float bsum = 0.0f;
            for (size_t j = 0; j < 16U; j++) {
                bsum += K_E2M1[wr[b].qs[j] & 0x0FU] * xb[j] +
                        K_E2M1[wr[b].qs[j] >> 4]    * xb[j + 16U];
            }
            sum += bsum * e8m0_f32(wr[b].e);
        }
        y[r] = sum;
    }
}

static void gemv_tq158_ref(float *restrict y, const int8_t *restrict w,
                           const float *restrict x, size_t r0, size_t r1, size_t k) {
    for (size_t r = r0; r < r1; r++) {
        const int8_t *wr = w + r * k;
        float acc = 0.0f;
        for (size_t i = 0; i < k; i++) acc += (float)wr[i] * x[i];
        y[r] = acc * 0.05f;
    }
}

static void gemm_f32_ref(float *restrict c, const float *restrict a,
                         const float *restrict b, size_t m, size_t n0, size_t n1,
                         size_t n_tot, size_t k) {
    for (size_t i = 0; i < m; i++) {
        const float *ai = a + i * k;
        float *ci = c + i * n_tot;
        for (size_t j = n0; j < n1; j++) {
            const float *bj = b + j * k;
            float acc = 0.0f;
            for (size_t p = 0; p < k; p++) acc += ai[p] * bj[p];
            ci[j] = acc;
        }
    }
}

typedef struct job_s {
    int kind;
    size_t r0, r1, m, n_tot, k, nb;
    float *y, *c;
    const void *w, *x, *a, *b;
} job_t;

static void *thr_entry(void *arg) {
    job_t *j = (job_t *)arg;
    if (j->kind == 0)      gemv_f32_ref(j->y, (const float *)j->w, (const float *)j->x, j->r0, j->r1, j->k);
    else if (j->kind == 1) gemv_q4_0_ref(j->y, (const blk_q4_t *)j->w, (const blk_q8_t *)j->x, j->r0, j->r1, j->nb);
    else if (j->kind == 2) gemv_mxfp4_ref(j->y, (const blk_mx_t *)j->w, (const float *)j->x, j->r0, j->r1, j->nb);
    else if (j->kind == 3) gemv_tq158_ref(j->y, (const int8_t *)j->w, (const float *)j->x, j->r0, j->r1, j->k);
    else if (j->kind == 4) gemm_f32_ref(j->c, (const float *)j->a, (const float *)j->b, j->m, j->r0, j->r1, j->n_tot, j->k);
    return NULL;
}

static void run_mt(int kind, int nt, size_t total, job_t tmpl) {
    if (nt <= 1) {
        tmpl.kind = kind; tmpl.r0 = 0; tmpl.r1 = total;
        (void)thr_entry(&tmpl);
        return;
    }
    pthread_t th[32];
    job_t jobs[32];
    if (nt > 32) nt = 32;
    for (int t = 0; t < nt; t++) {
        jobs[t] = tmpl;
        jobs[t].kind = kind;
        jobs[t].r0 = (total * (size_t)t) / (size_t)nt;
        jobs[t].r1 = (total * (size_t)(t + 1)) / (size_t)nt;
        pthread_create(&th[t], NULL, thr_entry, &jobs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
}

static void fwht_ref(float *restrict x, uint32_t n) {
    for (uint32_t len = 1U; len < n; len <<= 1U) {
        for (uint32_t i = 0U; i < n; i += (len << 1U)) {
            for (uint32_t j = 0U; j < len; j++) {
                float a = x[i + j], b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    float inv = 1.0f / sqrtf((float)n);
    for (uint32_t i = 0U; i < n; i++) x[i] *= inv;
}

static void deltanet_ref(float *restrict out, float *restrict state,
                         const float *restrict q, const float *restrict k,
                         const float *restrict v, const float *restrict gate,
                         float alpha, float beta, uint32_t dk, uint32_t dv) {
    for (uint32_t j = 0U; j < dv; j++) {
        float pred = 0.0f;
        for (uint32_t i = 0U; i < dk; i++) {
            float s = state[(size_t)i * dv + j] * alpha;
            state[(size_t)i * dv + j] = s;
            pred += s * k[i];
        }
        float delta = beta * (v[j] - pred);
        float acc = 0.0f;
        for (uint32_t i = 0U; i < dk; i++) {
            float s = state[(size_t)i * dv + j] + k[i] * delta;
            state[(size_t)i * dv + j] = s;
            acc += s * q[i];
        }
        float g = gate[j];
        out[j] = acc * (g / (1.0f + expf(-g)));
    }
}

int main(int argc, char **argv) {
    size_t M = (argc > 1) ? (size_t)strtoull(argv[1], NULL, 10) : 4096U;
    size_t K = M;
    int mt = (argc > 2) ? atoi(argv[2]) : 6;
    int runs = (argc > 3) ? atoi(argv[3]) : 5;
    if (runs < 1) runs = 1;
    if (runs > 64) runs = 64;

    float *x = NULL, *y = NULL, *wf = NULL;
    blk_q4_t *wq4 = NULL; blk_q8_t *xq8 = NULL; blk_mx_t *wmx = NULL; int8_t *wtq = NULL;
    size_t nb = K / 32U;
    if (posix_memalign((void **)&x, 64, K * sizeof(float)) != 0) return 1;
    if (posix_memalign((void **)&y, 64, M * sizeof(float)) != 0) return 1;
    if (posix_memalign((void **)&wf, 64, M * K * sizeof(float)) != 0) return 1;
    if (posix_memalign((void **)&wq4, 64, M * nb * sizeof(blk_q4_t)) != 0) return 1;
    if (posix_memalign((void **)&xq8, 64, nb * sizeof(blk_q8_t)) != 0) return 1;
    if (posix_memalign((void **)&wmx, 64, M * nb * sizeof(blk_mx_t)) != 0) return 1;
    if (posix_memalign((void **)&wtq, 64, M * K) != 0) return 1;

    for (size_t i = 0; i < K; i++) x[i] = ((i & 3U) ? 0.25f : -0.5f);
    for (size_t i = 0; i < M * K; i++) { wf[i] = ((i & 7U) ? 0.05f : -0.05f); wtq[i] = (int8_t)((int)(i % 3U) - 1); }
    for (size_t i = 0; i < nb; i++) { xq8[i].d = 0x3C00; memset(xq8[i].qs, 7, 32U); }
    for (size_t i = 0; i < M * nb; i++) {
        wq4[i].d = 0x3C00; memset(wq4[i].qs, 0x5A, 16U);
        wmx[i].e = 125U;   memset(wmx[i].qs, 0x3A, 16U);
    }

    printf("{\n  \"benchmarks\": [\n");
    int first = 1;
    const char *names[4] = {"gemv_f32", "gemv_q4_0_q8_0", "gemv_mxfp4_f32", "gemv_tq1_58_lut"};
    const void *ws[4]    = {wf, wq4, wmx, wtq};
    const void *xs[4]    = {x, xq8, x, x};
    size_t wbytes[4]     = {M * K * 4U, M * nb * sizeof(blk_q4_t), M * nb * sizeof(blk_mx_t), M * K / 4U};

    for (int knd = 0; knd < 4; knd++) {
        int ths[2] = {1, mt};
        int n_th = (mt > 1) ? 2 : 1;
        for (int ti = 0; ti < n_th; ti++) {
            int th = ths[ti];
            job_t tmpl; memset(&tmpl, 0, sizeof(tmpl));
            tmpl.y = y; tmpl.w = ws[knd]; tmpl.x = xs[knd]; tmpl.k = K; tmpl.nb = nb;
            run_mt(knd, th, M, tmpl);
            uint64_t t1 = now_ns();
            run_mt(knd, th, M, tmpl);
            uint64_t dt1 = now_ns() - t1 + 1U;
            uint64_t iters = UINT64_C(20000000) / dt1;
            if (iters < 2U) iters = 2U;
            if (iters > 80U) iters = 80U;
            double gf[64];
            double flops1 = 2.0 * (double)M * (double)K;
            for (int r = 0; r < runs; r++) {
                uint64_t t0 = now_ns();
                for (uint64_t it = 0; it < iters; it++) run_mt(knd, th, M, tmpl);
                double sec = (double)(now_ns() - t0 + 1U) * 1e-9;
                gf[r] = (flops1 * (double)iters / sec) * 1e-9;
            }
            stats_t st = calc_stats(gf, (size_t)runs);
            double gbps = (st.median * 1e9 / flops1) * (double)(wbytes[knd] + M * 4U) * 1e-9;
            printf("%s    {\"name\": \"%s\", \"threads\": %d, \"unit\": \"GFLOP/s\", \"median\": %.4f, \"ci95_low\": %.4f, \"ci95_high\": %.4f, \"gbps\": %.4f}\n",
                   first ? "" : ",\n", names[knd], th, st.median, st.ci_lo, st.ci_hi, gbps);
            first = 0;
        }
    }

    /* GEMM F32 64x1024x1024 */
    {
        const size_t GM = 64U, GN = 1024U, GK = 1024U;
        float *A = NULL, *B = NULL, *C = NULL;
        if (posix_memalign((void **)&A, 64, GM * GK * sizeof(float)) != 0) return 1;
        if (posix_memalign((void **)&B, 64, GN * GK * sizeof(float)) != 0) return 1;
        if (posix_memalign((void **)&C, 64, GM * GN * sizeof(float)) != 0) return 1;
        for (size_t i = 0; i < GM * GK; i++) A[i] = 0.1f;
        for (size_t i = 0; i < GN * GK; i++) B[i] = 0.1f;
        int ths[2] = {1, mt};
        int n_th = (mt > 1) ? 2 : 1;
        double flops1 = 2.0 * (double)GM * (double)GN * (double)GK;
        for (int ti = 0; ti < n_th; ti++) {
            int th = ths[ti];
            job_t tmpl; memset(&tmpl, 0, sizeof(tmpl));
            tmpl.c = C; tmpl.a = A; tmpl.b = B; tmpl.m = GM; tmpl.n_tot = GN; tmpl.k = GK;
            run_mt(4, th, GN, tmpl);
            int iters = (th > 1) ? 6 : 2;
            double gf[64];
            for (int r = 0; r < runs; r++) {
                uint64_t t0 = now_ns();
                for (int it = 0; it < iters; it++) run_mt(4, th, GN, tmpl);
                double sec = (double)(now_ns() - t0 + 1U) * 1e-9;
                gf[r] = (flops1 * (double)iters / sec) * 1e-9;
            }
            stats_t st = calc_stats(gf, (size_t)runs);
            printf(",\n    {\"name\": \"gemm_tiled_f32\", \"threads\": %d, \"unit\": \"GFLOP/s\", \"median\": %.4f, \"ci95_low\": %.4f, \"ci95_high\": %.4f}\n",
                   th, st.median, st.ci_lo, st.ci_hi);
        }
        free(A); free(B); free(C);
    }

    /* FWHT d=128 & DeltaNet 64x64 */
    {
        float v128[128];
        for (int i = 0; i < 128; i++) v128[i] = 0.25f;
        double gf[64];
        double flops1 = 128.0 * 7.0;
        for (int r = 0; r < runs; r++) {
            uint64_t t0 = now_ns();
            for (int it = 0; it < 20000; it++) fwht_ref(v128, 128U);
            double sec = (double)(now_ns() - t0 + 1U) * 1e-9;
            gf[r] = (flops1 * 20000.0 / sec) * 1e-9;
        }
        stats_t st = calc_stats(gf, (size_t)runs);
        printf(",\n    {\"name\": \"fwht_f32_d128\", \"threads\": 1, \"unit\": \"GFLOP/s\", \"median\": %.4f, \"ci95_low\": %.4f, \"ci95_high\": %.4f}\n",
               st.median, st.ci_lo, st.ci_hi);

        float st64[64 * 64], q64[64], k64[64], v64[64], g64[64], o64[64];
        memset(st64, 0, sizeof(st64));
        for (int i = 0; i < 64; i++) { q64[i] = 0.05f; k64[i] = 0.05f; v64[i] = 0.2f; g64[i] = 0.3f; }
        flops1 = 7.0 * 64.0 * 64.0;
        for (int r = 0; r < runs; r++) {
            uint64_t t0 = now_ns();
            for (int it = 0; it < 3000; it++) deltanet_ref(o64, st64, q64, k64, v64, g64, 0.95f, 0.25f, 64U, 64U);
            double sec = (double)(now_ns() - t0 + 1U) * 1e-9;
            gf[r] = (flops1 * 3000.0 / sec) * 1e-9;
        }
        st = calc_stats(gf, (size_t)runs);
        printf(",\n    {\"name\": \"deltanet_step_f32_d64\", \"threads\": 1, \"unit\": \"GFLOP/s\", \"median\": %.4f, \"ci95_low\": %.4f, \"ci95_high\": %.4f}\n",
               st.median, st.ci_lo, st.ci_hi);
    }

    printf("  ]\n}\n");
    free(x); free(y); free(wf); free(wq4); free(xq8); free(wmx); free(wtq);
    return 0;
}
'''


def run_numpy_baseline(dim, mt_threads, runs):
    """Run optional NumPy/OpenBLAS FP32 GEMV and GEMM in isolated thread-pinned subprocesses."""
    try:
        import numpy as _np  # noqa: F401
        np_ver = _np.__version__
    except Exception:
        return None

    results = {"version": np_ver, "benchmarks": []}
    code = r'''
import json, sys, time
import numpy as np
dim = int(sys.argv[1])
runs = int(sys.argv[2])
rng = np.random.default_rng(42)
W = rng.standard_normal((dim, dim), dtype=np.float32)
x = rng.standard_normal((dim,), dtype=np.float32)
_ = W @ x
t0 = time.perf_counter_ns()
_ = W @ x
dt1 = max(1, time.perf_counter_ns() - t0)
iters = max(2, min(80, int(20_000_000 // dt1)))
flops_v = 2.0 * dim * dim
vals_v = []
for _ in range(runs):
    ts = time.perf_counter_ns()
    for _ in range(iters):
        _ = W @ x
    sec = max(1e-9, (time.perf_counter_ns() - ts) * 1e-9)
    vals_v.append((flops_v * iters / sec) * 1e-9)

A = rng.standard_normal((64, 1024), dtype=np.float32)
B = rng.standard_normal((1024, 1024), dtype=np.float32)
_ = A @ B
flops_m = 2.0 * 64.0 * 1024.0 * 1024.0
vals_m = []
for _ in range(runs):
    ts = time.perf_counter_ns()
    for _ in range(8):
        _ = A @ B
    sec = max(1e-9, (time.perf_counter_ns() - ts) * 1e-9)
    vals_m.append((flops_m * 8.0 / sec) * 1e-9)

print(json.dumps({"gemv_f32": vals_v, "gemm_tiled_f32": vals_m}))
'''
    thread_list = [1, mt_threads] if mt_threads > 1 else [1]
    for th in thread_list:
        env = os.environ.copy()
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = str(th)
        proc = subprocess.run(
            [sys.executable, "-c", code, str(dim), str(runs)],
            env=env, capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            continue
        data = json.loads(proc.stdout)
        for name in ("gemv_f32", "gemm_tiled_f32"):
            vals = sorted(data[name])
            results["benchmarks"].append({
                "name": name,
                "threads": th,
                "median": statistics.median(vals),
                "min": vals[0],
                "max": vals[-1],
            })
    return results


def run_gcc_autovec(dim, mt_threads, runs):
    """Compile and execute fair C99 `gcc -O3 -march=native -ffast-math -funroll-loops` baseline."""
    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    with tempfile.TemporaryDirectory(prefix="asmie_prove_gcc_") as td:
        src_path = os.path.join(td, "bench_gcc_autovec.c")
        bin_path = os.path.join(td, "bench_gcc_autovec")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(GCC_AUTOVEC_SRC)
        cmd = [cc, "-std=c99", "-O3", "-march=native", "-ffast-math", "-funroll-loops",
               src_path, "-lm", "-lpthread", "-o", bin_path]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if comp.returncode != 0:
            return {"compiler": cc, "error": comp.stderr.strip(), "benchmarks": []}
        run = subprocess.run([bin_path, str(dim), str(mt_threads), str(runs)],
                             capture_output=True, text=True, check=True)
        out = json.loads(run.stdout)
        out["compiler"] = f"{os.path.basename(cc)} -O3 -march=native -ffast-math -funroll-loops"
        return out


def collect_mcu_sizes(repo_root):
    """Read verified bare-metal Cortex-M ELF sections via `arm-none-eabi-size -A`."""
    size_bin = shutil.which("arm-none-eabi-size")
    mcu_dir = os.path.join(repo_root, "build", "mcu")
    if not size_bin or not os.path.isdir(mcu_dir):
        return []
    targets = [
        ("asmie_nano_cm0plus.elf", "Cortex-M0+ (NANO)", 2956, 1528),
        ("asmie_nano_cm3_8k.elf",  "Cortex-M3 8K (NANO)", 2896, 1528),
        ("asmie_nano_cm4.elf",     "Cortex-M4 (NANO)", 2952, 1528),
        ("asmie_cm4f.elf",         "Cortex-M4F (Full)", 19304, 14576),
        ("asmie_cm4.elf",          "Cortex-M4 (Full)", 21032, 14576),
        ("asmie_cm0plus.elf",      "Cortex-M0+ (Full)", 24388, 14576),
    ]
    rows = []
    for fname, label, flash_cap, sram_cap in targets:
        elf = os.path.join(mcu_dir, fname)
        if not os.path.isfile(elf):
            continue
        proc = subprocess.run([size_bin, "-A", elf], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            continue
        secs = {}
        for ln in proc.stdout.splitlines():
            parts = ln.strip().split()
            if len(parts) >= 2 and parts[0].startswith("."):
                try:
                    secs[parts[0]] = int(parts[1])
                except ValueError:
                    pass
        if ".text" not in secs:
            continue
        text_b = secs.get(".text", 0)
        rodata_b = secs.get(".rodata", 0)
        xip_b = secs.get(".rodata.asmie_model", 0)
        sram_b = secs.get(".data", 0) + secs.get(".bss", 0)
        rows.append({
            "elf": fname,
            "target": label,
            "text_bytes": text_b,
            "rodata_bytes": rodata_b,
            "xip_bytes": xip_b,
            "sram_bytes": sram_b,
            "flash_cap": flash_cap,
            "sram_cap": sram_cap,
            "within_budget": (text_b <= flash_cap and sram_b <= sram_cap),
        })
    return rows


def find_rec(recs, name, threads, isa_substr=None, exclude_isa=None):
    best = None
    for r in recs:
        if r.get("name") != name or r.get("threads") != threads:
            continue
        isa = r.get("isa", "")
        if isa_substr and isa_substr not in isa:
            continue
        if exclude_isa and exclude_isa in isa:
            continue
        if best is None or r.get("median", 0.0) > best.get("median", 0.0):
            best = r
    return best


def main():
    ap = argparse.ArgumentParser(description="ASMIE v0.5.0 Roofline & Head-to-Head Proof Suite")
    ap.add_argument("--bench-bin", default="build/native/benchmarks/bench_asmie",
                    help="Path to compiled bench_asmie binary")
    ap.add_argument("--runs", type=int, default=5, help="Warm runs per benchmark (default 5)")
    ap.add_argument("--quick", action="store_true", help="Compact fast proof subset")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="Write combined proof JSON to path (or '-' for stdout)")
    args = ap.parse_args()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    bench_bin = args.bench_bin
    if not os.path.isabs(bench_bin) and not os.path.isfile(bench_bin):
        cand = os.path.join(repo_root, bench_bin)
        if os.path.isfile(cand):
            bench_bin = cand
    if not os.path.isfile(bench_bin):
        sys.stderr.write(f"ERROR: bench binary not found: {bench_bin}\n")
        return 2

    cmd = [bench_bin, "--runs", str(args.runs), "--json"]
    if args.quick:
        cmd.append("--quick")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    asmie_data = json.loads(proc.stdout)

    host = asmie_data["host"]
    roof = asmie_data.get("roofline", {})
    mt = int(host.get("bench_mt", 1))
    dim = 1024 if args.quick else 4096

    gcc_data = run_gcc_autovec(dim, mt, args.runs)
    np_data = run_numpy_baseline(dim, mt, args.runs)
    mcu_rows = collect_mcu_sizes(repo_root)

    combined = {
        "schema": "asmie-prove-v1",
        "version": asmie_data["version"],
        "platform": platform.platform(),
        "quick": args.quick,
        "runs": args.runs,
        "host": host,
        "roofline": roof,
        "asmie": asmie_data["benchmarks"],
        "gcc_autovec": gcc_data,
        "numpy_blas": np_data,
        "mcu": mcu_rows,
    }

    if args.json_out == "-":
        print(json.dumps(combined, indent=2))
        return 0
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(combined, f, indent=2)

    recs = asmie_data["benchmarks"]
    gcc_recs = gcc_data["benchmarks"] if gcc_data else []
    np_recs = np_data["benchmarks"] if np_data else []

    print("========================================================================================")
    print(f"  ASMIE v{asmie_data['version']} Hardware Roofline & Head-to-Head Proof Report")
    print(f"  Host: {host['arch']} | {host['cores']} logical CPUs (MT={mt}T) | "
          f"L1d={host['l1d_kb']}KB L2={host['l2_kb']}KB L3={host['l3_kb']}KB | runs={args.runs}")
    print("========================================================================================")

    print("\n1. Live Physical Hardware Roofline (Measured on This Exact Machine)")
    print(f"   - Out-of-L3 STREAM Triad DRAM Bandwidth : {roof.get('stream_triad_1t_gbps', 0.0):6.2f} GB/s (1T) | "
          f"{roof.get('stream_triad_mt_gbps', 0.0):6.2f} GB/s ({mt}T)")
    print(f"   - Register-Only Peak FMA FP32 Ceiling   : {roof.get('peak_fma_1t_gflops', 0.0):6.1f} GFLOP/s (1T) | "
          f"{roof.get('peak_fma_mt_gflops', 0.0):6.1f} GFLOP/s ({mt}T)")

    print(f"\n2. Head-to-Head Kernel Proof (M=K={dim}, GEMM 64x1024x1024, {args.runs}-run median)")
    hdr = (f"   {'Kernel':<22} | {'Thr':>3} | {'ASMIE ASM':>10} | {'Portable C':>10} | "
           f"{'GCC AutoVec':>11} | {'NumPy BLAS':>10} | {'% Roof':>7} | {'vs GCC':>7}")
    print(hdr)
    print("   " + "-" * (len(hdr) - 3))

    compare_list = [
        ("gemv_f32", 1), ("gemv_f32", mt),
        ("gemv_q4_0_q8_0", 1), ("gemv_q4_0_q8_0", mt),
        ("gemv_mxfp4_f32", 1), ("gemv_mxfp4_f32", mt),
        ("gemv_tq1_58_lut", 1), ("gemv_tq1_58_lut", mt),
    ]
    if not args.quick:
        compare_list.extend([
            ("gemv_q4_k_q8_k", 1), ("gemv_q4_k_q8_k", mt),
            ("gemv_q6_k_q8_k", 1), ("gemv_q6_k_q8_k", mt),
            ("gemm_tiled_f32", 1), ("gemm_tiled_f32", mt),
            ("gemm_tiled_q4_0_q8_0", 1), ("gemm_tiled_q4_0_q8_0", mt),
        ])
    compare_list.extend([("fwht_f32_d128", 1), ("deltanet_step_f32_d64", 1)])

    seen = set()
    for name, th in compare_list:
        if (name, th) in seen:
            continue
        seen.add((name, th))
        a_rec = find_rec(recs, name, th, exclude_isa="portable")
        if a_rec is None:
            continue
        p_rec = find_rec(recs, name, th, isa_substr="portable")
        g_rec = find_rec(gcc_recs, name, th)
        n_rec = find_rec(np_recs, name, th)

        a_val = a_rec["median"]
        p_str = f"{p_rec['median']:7.2f} GF" if p_rec else "      n/a "
        g_str = f"{g_rec['median']:8.2f} GF" if g_rec else "       n/a "
        n_str = f"{n_rec['median']:7.2f} GF" if n_rec else "      n/a "
        rpct = a_rec.get("roofline_pct", 0.0)
        r_str = f"{rpct:6.1f}%" if rpct > 0.0 else "    n/a"
        sp_str = f"{(a_val / g_rec['median']):6.2f}x" if (g_rec and g_rec["median"] > 0.0) else "    n/a"
        print(f"   {name:<22} | {th:>2}T | {a_val:7.2f} GF | {p_str} | {g_str} | {n_str} | {r_str} | {sp_str}")

    print("\n3. v0.4.0 & v0.5.0 Frontier / Acceleration Proofs")
    for fn in ("turboquant_dot_3bit", "turboquant_dot_3bit_kv8192",
               "radix_prefix_ttft_speedup", "spec_ngram_speedup",
               "gemv_q4_0_r8_repacked", "gemv_q4_k_r4_repacked",
               "gemm_q4_0_m5", "gemm_tiled_q4_k_q8_k", "gemm_tiled_mxfp4_f32",
               "flash_attn_v2_gqa", "tokenize_151k_bpe_512b", "detokenize_151k_1tok",
               "grammar_151k_json_value", "sampler_151k_full",
               "spec_tree_speedup", "turboquant_dot_2bit_qjl", "turboquant_dot_4bit"):
        r = find_rec(recs, fn, 1, exclude_isa="portable")
        if r:
            aux = f" ({r['aux_value']:.2f} {r['aux_unit']})" if "aux_unit" in r else ""
            oh = f" #{r['output_hash']}" if r.get("output_hash") else ""
            print(f"   - {fn:<28}: {r['median']:8.3f} {r['unit']}{aux}{oh}")

    if mcu_rows:
        print("\n4. Bare-Metal ARM Cortex-M Flash & SRAM Footprint Proof (Zero malloc, Zero libc)")
        for m in mcu_rows:
            st = "PASS" if m["within_budget"] else "FAIL"
            print(f"   - {m['target']:<20} ({m['elf']:<23}): "
                  f".text={m['text_bytes']:5d} B (<{m['flash_cap']:5d} B) | "
                  f"XIP={m['xip_bytes']:5d} B | "
                  f"SRAM={m['sram_bytes']:5d} B (<{m['sram_cap']:5d} B) [{st}]")

    if gcc_data:
        print(f"\n   [GCC AutoVec Baseline]: {gcc_data.get('compiler', 'n/a')}")
    if np_data:
        print(f"   [NumPy BLAS Baseline] : numpy {np_data['version']} (thread-pinned OpenBLAS)")
    print("========================================================================================")
    return 0


if __name__ == "__main__":
    sys.exit(main())
