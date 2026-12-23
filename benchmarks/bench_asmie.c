/*
 * ASMIE - Assembly Inference Engine
 * benchmarks/bench_asmie.c - Hardware Microkernel & End-to-End LLM Benchmarks
 *
 * Benchmarks `portable-c99` vs host SIMD/ASM tiers (1T & Multi-Thread):
 *   1. GEMV microkernels: F32, Q8_0, Q4_0, Q4_K, Q6_K, TQ1_58 T-MAC LUT (GFLOP/s & GB/s)
 *   2. Fused Gate+Up SwiGLU vs Unfused 2xGEMV+SwiGLU (F32, Q4_0, TQ1_58)
 *   3. Tiled Prefill GEMM (F32, Q8_0, Q4_0)
 *   4. Fused rmsnorm_quant_q8_0 vs unfused rmsnorm_f32 + quantize_row_q8_0
 *   5. Online-tiled FlashAttention (F32 vs I8 KV cache, hd=128, kv_len=2048)
 *   6. End-to-End Synthetic LLM Decode & Prefill Throughput (tok/s)
 *
 * Statistical Benchmark & Regression Gate CLI:
 *   --json                  Emit machine-readable asmie-bench-v1 JSON to stdout
 *   --runs <N>              Warm measurement runs per benchmark (1..64, default 5)
 *   --baseline <file.json>  Compare against saved JSON baseline (exit 1 on >15% regression)
 *   --max-regression <pct>  Regression threshold percent (default 15.0)
 *   --quick                 Fast representative subset for CI/regression gating
 *   --help                  Show usage and exit 0
 */

#include "../tests/test_compat.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asmie/asmie.h"

/* ============================================================================
 * Utilities, Deterministic PRNG & Statistical Summary (Cold/Warm/Median/p95/CI95)
 * ============================================================================ */

static uint64_t g_rng = UINT64_C(0x123456789ABCDEF1);

static uint64_t rng_u64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * UINT64_C(2685821657736338717);
}

static uint64_t local_xorshift(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static float rng_f32(float lo, float hi) {
    double u = (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static void *alloc_aligned(size_t align, size_t size) {
    return asmie_test_aligned_alloc(align, size);
}

#define BENCH_MAX_RUNS 64U
#define BENCH_BOOT_RESAMPLES 200U

typedef struct bench_stats_s {
    double cold;
    double median;
    double p95;
    double ci95_low;
    double ci95_high;
} bench_stats_t;

typedef struct bench_record_s {
    char          name[64];
    char          category[32];
    char          isa[32];
    uint32_t      threads;
    char          unit[16];
    double        aux_value;
    char          aux_unit[16];
    bench_stats_t stats;
} bench_record_t;

typedef struct bench_cfg_s {
    int            json_mode;
    int            quick_mode;
    uint32_t       n_runs;
    const char    *baseline_path;
    double         max_reg_pct;
    bench_record_t *recs;
    size_t         n_recs;
    size_t         cap_recs;
} bench_cfg_t;

static int cmp_double_asc(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

static double sorted_quantile(const double *sorted, size_t n, double q) {
    if (n == 0U) return 0.0;
    if (n == 1U) return sorted[0];
    double pos = q * (double)(n - 1U);
    size_t lo  = (size_t)pos;
    size_t hi  = (lo + 1U < n) ? (lo + 1U) : lo;
    double frac = pos - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static void compute_bench_stats(double cold_val, const double *warm, size_t n_warm,
                                bench_stats_t *out) {
    memset(out, 0, sizeof(*out));
    out->cold = cold_val;
    if (n_warm == 0U) {
        out->median = out->p95 = out->ci95_low = out->ci95_high = cold_val;
        return;
    }
    if (n_warm > BENCH_MAX_RUNS) {
        n_warm = BENCH_MAX_RUNS;
    }

    double sorted[BENCH_MAX_RUNS];
    memcpy(sorted, warm, n_warm * sizeof(double));
    qsort(sorted, n_warm, sizeof(double), cmp_double_asc);

    out->median = sorted_quantile(sorted, n_warm, 0.50);
    out->p95    = sorted_quantile(sorted, n_warm, 0.95);

    if (n_warm == 1U) {
        out->ci95_low  = out->median;
        out->ci95_high = out->median;
        return;
    }

    /* Deterministic 200-sample percentile bootstrap CI for the median */
    double boot_meds[BENCH_BOOT_RESAMPLES];
    double sample[BENCH_MAX_RUNS];
    memset(sample, 0, sizeof(sample));
    uint64_t bseed = UINT64_C(0x517CC1B727220A95);
    for (size_t b = 0U; b < BENCH_BOOT_RESAMPLES; b++) {
        for (size_t i = 0U; i < n_warm; i++) {
            size_t idx = (size_t)(local_xorshift(&bseed) % (uint64_t)n_warm);
            sample[i] = warm[idx];
        }
        qsort(sample, n_warm, sizeof(double), cmp_double_asc);
        boot_meds[b] = sorted_quantile(sample, n_warm, 0.50);
    }
    qsort(boot_meds, BENCH_BOOT_RESAMPLES, sizeof(double), cmp_double_asc);
    out->ci95_low  = sorted_quantile(boot_meds, BENCH_BOOT_RESAMPLES, 0.025);
    out->ci95_high = sorted_quantile(boot_meds, BENCH_BOOT_RESAMPLES, 0.975);
}

static void record_metric(bench_cfg_t *cfg, const char *name, const char *category,
                          const char *isa, uint32_t threads, const char *unit,
                          double aux_value, const char *aux_unit,
                          const bench_stats_t *st) {
    if (cfg->n_recs == cfg->cap_recs) {
        size_t nc = (cfg->cap_recs == 0U) ? 64U : (cfg->cap_recs * 2U);
        bench_record_t *nr = (bench_record_t *)realloc(cfg->recs, nc * sizeof(bench_record_t));
        if (!nr) {
            fprintf(stderr, "FATAL: OOM recording benchmark metrics\n");
            abort();
        }
        cfg->recs     = nr;
        cfg->cap_recs = nc;
    }
    bench_record_t *r = &cfg->recs[cfg->n_recs++];
    memset(r, 0, sizeof(*r));
    snprintf(r->name, sizeof(r->name), "%s", name);
    snprintf(r->category, sizeof(r->category), "%s", category);
    snprintf(r->isa, sizeof(r->isa), "%s", isa);
    r->threads   = threads;
    snprintf(r->unit, sizeof(r->unit), "%s", unit);
    r->aux_value = aux_value;
    snprintf(r->aux_unit, sizeof(r->aux_unit), "%s", aux_unit ? aux_unit : "");
    r->stats     = *st;
}

/* ============================================================================
 * JSON Output & Baseline Regression Gate (Zero-Dependency Pure C99)
 * ============================================================================ */

static void print_json_escaped(const char *s) {
    putchar('"');
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            putchar('\\');
            putchar((int)c);
        } else if (c >= 0x20U && c < 0x7FU) {
            putchar((int)c);
        } else {
            printf("\\u%04x", (unsigned int)c);
        }
    }
    putchar('"');
}

static void emit_json_report(const bench_cfg_t *cfg, const asmie_cpu_info_t *cpu,
                             uint32_t mt_threads) {
    printf("{\n");
    printf("  \"schema\": \"asmie-bench-v1\",\n");
    printf("  \"version\": \"%s\",\n", ASMIE_VERSION_STRING);
    printf("  \"runs\": %u,\n", cfg->n_runs);
    printf("  \"quick\": %s,\n", cfg->quick_mode ? "true" : "false");
    printf("  \"host\": {\n");
    printf("    \"arch\": ");
    print_json_escaped(cpu->arch_name);
    printf(",\n");
    printf("    \"cores\": %u,\n", cpu->num_cores);
    printf("    \"bench_mt\": %u,\n", mt_threads);
    printf("    \"isa_hex\": \"0x%llx\",\n", (unsigned long long)cpu->isa_flags);
    printf("    \"l1d_kb\": %u,\n", cpu->l1d_bytes / 1024U);
    printf("    \"l2_kb\": %u,\n", cpu->l2_bytes / 1024U);
    printf("    \"l3_kb\": %u,\n", cpu->l3_bytes / 1024U);
    printf("    \"cacheline_b\": %u\n", cpu->cacheline_bytes);
    printf("  },\n");
    printf("  \"benchmarks\": [\n");
    for (size_t i = 0U; i < cfg->n_recs; i++) {
        const bench_record_t *r = &cfg->recs[i];
        printf("    {\"name\": ");
        print_json_escaped(r->name);
        printf(", \"category\": ");
        print_json_escaped(r->category);
        printf(", \"isa\": ");
        print_json_escaped(r->isa);
        printf(", \"threads\": %u, \"unit\": ", r->threads);
        print_json_escaped(r->unit);
        printf(", \"cold\": %.4f, \"median\": %.4f, \"p95\": %.4f, "
               "\"ci95_low\": %.4f, \"ci95_high\": %.4f, \"higher_is_better\": true",
               r->stats.cold, r->stats.median, r->stats.p95,
               r->stats.ci95_low, r->stats.ci95_high);
        if (r->aux_unit[0] != '\0') {
            printf(", \"aux_value\": %.4f, \"aux_unit\": ", r->aux_value);
            print_json_escaped(r->aux_unit);
        }
        printf("}%s\n", (i + 1U < cfg->n_recs) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");
}

static int json_extract_string(const char *obj, const char *obj_end, const char *key,
                               char *out, size_t out_cap) {
    char pat[80];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(obj, pat);
    if (!p || p >= obj_end) return 0;
    p += strlen(pat);
    while (p < obj_end && (*p == ' ' || *p == '\t' || *p == ':')) p++;
    if (p >= obj_end || *p != '"') return 0;
    p++;
    size_t n = 0U;
    while (p < obj_end && *p != '"' && n + 1U < out_cap) {
        if (*p == '\\' && p + 1 < obj_end) p++;
        out[n++] = *p++;
    }
    out[n] = '\0';
    return (p < obj_end && *p == '"') ? 1 : 0;
}

static int json_extract_double(const char *obj, const char *obj_end, const char *key,
                               double *out) {
    char pat[80];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(obj, pat);
    if (!p || p >= obj_end) return 0;
    p += strlen(pat);
    while (p < obj_end && (*p == ' ' || *p == '\t' || *p == ':')) p++;
    if (p >= obj_end) return 0;
    char *ep = NULL;
    double v = strtod(p, &ep);
    if (ep == p || ep > obj_end) return 0;
    *out = v;
    return 1;
}

static int check_baseline_regression(const bench_cfg_t *cfg) {
    if (cfg->baseline_path == NULL) return 0;

    FILE *f = fopen(cfg->baseline_path, "rb");
    if (!f) {
        fprintf(stderr, "[BASELINE FAIL] Cannot open baseline file: %s\n", cfg->baseline_path);
        return 1;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return 1;
    }
    long sz = ftell(f);
    if (sz <= 0 || sz > 16L * 1024L * 1024L) {
        fclose(f);
        fprintf(stderr, "[BASELINE FAIL] Invalid baseline file size (%ld bytes)\n", sz);
        return 1;
    }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1U);
    if (!buf) {
        fclose(f);
        return 1;
    }
    if (fread(buf, 1U, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return 1;
    }
    buf[sz] = '\0';
    fclose(f);

    const char *arr = strstr(buf, "\"benchmarks\"");
    if (!arr) {
        fprintf(stderr, "[BASELINE FAIL] Missing \"benchmarks\" array in %s\n", cfg->baseline_path);
        free(buf);
        return 1;
    }
    const char *p = strchr(arr, '[');
    if (!p) {
        free(buf);
        return 1;
    }

    const double factor = 1.0 - (cfg->max_reg_pct / 100.0);
    size_t matched = 0U;
    size_t regressions = 0U;

    while ((p = strchr(p, '{')) != NULL) {
        const char *end = strchr(p, '}');
        if (!end) break;

        char bname[64], bisa[32];
        double bthr_d = 0.0, bmed = 0.0, bci_lo = 0.0;
        if (json_extract_string(p, end, "name", bname, sizeof(bname)) &&
            json_extract_string(p, end, "isa", bisa, sizeof(bisa)) &&
            json_extract_double(p, end, "threads", &bthr_d) &&
            json_extract_double(p, end, "median", &bmed)) {
            if (!json_extract_double(p, end, "ci95_low", &bci_lo) || bci_lo <= 0.0) {
                bci_lo = bmed;
            }
            uint32_t bthr = (uint32_t)(bthr_d + 0.5);
            for (size_t i = 0U; i < cfg->n_recs; i++) {
                const bench_record_t *r = &cfg->recs[i];
                if (r->threads == bthr &&
                    strcmp(r->name, bname) == 0 &&
                    strcmp(r->isa, bisa) == 0) {
                    matched++;
                    if (bmed > 0.0 && r->stats.ci95_high < bci_lo * factor &&
                        r->stats.median < bmed * factor) {
                        double delta_pct = ((r->stats.median - bmed) / bmed) * 100.0;
                        fprintf(stderr,
                                "[REGRESSION] %s (%s, %uT): median %.2f %s [CI %.2f..%.2f] vs "
                                "baseline %.2f [CI_lo %.2f] (%.1f%% < -%.1f%%)\n",
                                r->name, r->isa, r->threads,
                                r->stats.median, r->unit,
                                r->stats.ci95_low, r->stats.ci95_high,
                                bmed, bci_lo, delta_pct, cfg->max_reg_pct);
                        regressions++;
                    }
                    break;
                }
            }
        }
        p = end + 1;
    }

    free(buf);
    if (matched == 0U) {
        fprintf(stderr, "[BASELINE FAIL] Matched 0 benchmark entries from %s\n", cfg->baseline_path);
        return 1;
    }
    if (regressions > 0U) {
        fprintf(stderr, "[BASELINE FAIL] %zu/%zu metrics regressed beyond %.1f%% threshold\n",
                regressions, matched, cfg->max_reg_pct);
        return 1;
    }
    fprintf(stderr, "[BASELINE PASS] %zu/%zu metrics within %.1f%% regression gate\n",
            matched, matched, cfg->max_reg_pct);
    return 0;
}

/* ============================================================================
 * ISA Tier Discovery
 * ============================================================================ */

typedef struct isa_tier_s {
    const char  *label;
    uint64_t     override_mask;
    asmie_kops_t kops;
} isa_tier_t;

static size_t init_isa_tiers(isa_tier_t tiers[4], const asmie_cpu_info_t *cpu) {
    size_t n = 0;

    tiers[n].label         = "portable-c99";
    tiers[n].override_mask = ASMIE_ISA_PORTABLE;
    asmie_kernels_init(&tiers[n].kops, tiers[n].override_mask);
    n++;

#if ASMIE_ARCH_X86_64 && ASMIE_USE_ASM
    if ((cpu->isa_flags & ASMIE_ISA_X86_SSE2) != 0U) {
        tiers[n].label         = "x86_64-sse2";
        tiers[n].override_mask = ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2;
        asmie_kernels_init(&tiers[n].kops, tiers[n].override_mask);
        n++;
    }
    const uint64_t avx2_req = ASMIE_ISA_X86_AVX2 | ASMIE_ISA_X86_FMA | ASMIE_ISA_X86_F16C;
    if ((cpu->isa_flags & avx2_req) == avx2_req) {
        tiers[n].label         = "x86_64-avx2-fma";
        tiers[n].override_mask = ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2 |
                                 ASMIE_ISA_X86_SSSE3 | ASMIE_ISA_X86_SSE4_1 |
                                 ASMIE_ISA_X86_AVX | avx2_req;
        asmie_kernels_init(&tiers[n].kops, tiers[n].override_mask);
        n++;
    }
    const uint64_t avx512_req = avx2_req | ASMIE_ISA_X86_AVX512F |
                                ASMIE_ISA_X86_AVX512BW | ASMIE_ISA_X86_AVX512VL;
    if ((cpu->isa_flags & avx512_req) == avx512_req && n < 4U) {
        tiers[n].label         = "x86_64-avx512";
        tiers[n].override_mask = 0U;
        asmie_kernels_init(&tiers[n].kops, 0U);
        n++;
    }
#else
    (void)cpu;
    tiers[n].label         = "auto-asm";
    tiers[n].override_mask = 0U;
    asmie_kernels_init(&tiers[n].kops, 0U);
    n++;
#endif
    return n;
}

/* ============================================================================
 * Multi-Threaded GEMV & GEMM Row-Slicing Wrappers
 * ============================================================================ */

typedef enum gemv_kind_e {
    GK_F32 = 0,
    GK_Q8_0,
    GK_Q4_0,
    GK_Q4_K,
    GK_Q4_K_Q8K,
    GK_Q6_K,
    GK_Q6_K_Q8K,
    GK_TQ1_58
} gemv_kind_t;

typedef struct mt_gemv_job_s {
    const asmie_kops_t *kops;
    gemv_kind_t         kind;
    float              *y;
    const uint8_t      *w;
    const void         *x;
    size_t              k;
    size_t              row_bytes;
} mt_gemv_job_t;

static void mt_gemv_worker(uint32_t tid, uint32_t nt, size_t start, size_t end, void *u) {
    (void)tid; (void)nt;
    mt_gemv_job_t *j = (mt_gemv_job_t *)u;
    size_t m_slice = end - start;
    if (m_slice == 0U) return;

    if (j->kind == GK_TQ1_58) {
        size_t rg_start    = start;
        size_t m_rows      = m_slice * 16U;
        size_t tile_stride = (j->k / 128U) * sizeof(asmie_tile_tq1_58_t);
        j->kops->gemv_tq1_58_lut(j->y + rg_start * 16U,
                                 j->w + rg_start * tile_stride,
                                 j->x, m_rows, j->k);
        return;
    }

    const uint8_t *w_ptr = j->w + start * j->row_bytes;
    float         *y_ptr = j->y + start;
    switch (j->kind) {
        case GK_F32:      j->kops->gemv_f32(y_ptr, (const float *)w_ptr, (const float *)j->x, m_slice, j->k); break;
        case GK_Q8_0:     j->kops->gemv_q8_0_q8_0(y_ptr, w_ptr, j->x, m_slice, j->k); break;
        case GK_Q4_0:     j->kops->gemv_q4_0_q8_0(y_ptr, w_ptr, j->x, m_slice, j->k); break;
        case GK_Q4_K:     j->kops->gemv_q4_k_q8_0(y_ptr, w_ptr, j->x, m_slice, j->k); break;
        case GK_Q4_K_Q8K: j->kops->gemv_q4_k_q8_k(y_ptr, w_ptr, j->x, m_slice, j->k); break;
        case GK_Q6_K:     j->kops->gemv_q6_k_q8_0(y_ptr, w_ptr, j->x, m_slice, j->k); break;
        case GK_Q6_K_Q8K: j->kops->gemv_q6_k_q8_k(y_ptr, w_ptr, j->x, m_slice, j->k); break;
        default: break;
    }
}

typedef enum gemm_kind_e {
    GMK_F32 = 0,
    GMK_Q8_0,
    GMK_Q4_0
} gemm_kind_t;

typedef struct mt_gemm_job_s {
    const asmie_kops_t *kops;
    gemm_kind_t         kind;
    float              *c;
    const void         *a;
    const uint8_t      *b;
    uint32_t            m;
    uint32_t            n;
    uint32_t            k;
    uint64_t            ldc_bytes;
    uint64_t            lda_bytes;
    uint64_t            ldb_bytes;
    uint32_t            strip;
} mt_gemm_job_t;

static void mt_gemm_worker(uint32_t tid, uint32_t nt, size_t start, size_t end, void *u) {
    (void)tid; (void)nt;
    mt_gemm_job_t *j = (mt_gemm_job_t *)u;
    size_t col0 = start * j->strip;
    size_t col1 = end * j->strip;
    if (col1 > j->n) col1 = j->n;
    if (col0 >= col1) return;

    asmie_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.m         = j->m;
    gp.n         = (uint32_t)(col1 - col0);
    gp.k         = j->k;
    gp.flags     = ASMIE_GEMM_FLAG_B_TRANSPOSE;
    gp.ldc_bytes = j->ldc_bytes;
    gp.lda_bytes = j->lda_bytes;
    gp.ldb_bytes = j->ldb_bytes;

    float         *c_ptr = j->c + col0;
    const uint8_t *b_ptr = j->b + col0 * (size_t)j->ldb_bytes;
    if (j->kind == GMK_F32) {
        gp.dtype_a = ASMIE_DTYPE_F32;
        gp.dtype_b = ASMIE_DTYPE_F32;
        j->kops->gemm_tiled_f32(c_ptr, j->a, b_ptr, &gp);
    } else if (j->kind == GMK_Q8_0) {
        gp.dtype_a = ASMIE_DTYPE_Q8_0;
        gp.dtype_b = ASMIE_DTYPE_Q8_0;
        j->kops->gemm_tiled_q8_0_q8_0(c_ptr, j->a, b_ptr, &gp);
    } else {
        gp.dtype_a = ASMIE_DTYPE_Q8_0;
        gp.dtype_b = ASMIE_DTYPE_Q4_0;
        j->kops->gemm_tiled_q4_0_q8_0(c_ptr, j->a, b_ptr, &gp);
    }
}

static void bench_gemv_kind(const asmie_kops_t *kops, asmie_threadpool_t *tp,
                            gemv_kind_t kind, float *y, const void *w,
                            const void *x, size_t M, size_t K,
                            size_t row_bytes, size_t total_w_bytes,
                            uint32_t n_runs, int quick_mode,
                            bench_stats_t *gf_stats, double *gbps_med_out) {
    mt_gemv_job_t job;
    job.kops      = kops;
    job.kind      = kind;
    job.y         = y;
    job.w         = (const uint8_t *)w;
    job.x         = x;
    job.k         = K;
    job.row_bytes = row_bytes;

    size_t items = (kind == GK_TQ1_58) ? (M / 16U) : M;
    size_t grain = (kind == GK_TQ1_58) ? 1U : 16U;

    const double flops1 = 2.0 * (double)M * (double)K;
    const double bytes1 = (double)(total_w_bytes + M * sizeof(float));

    /* Cold run (before warmup) */
    uint64_t t0 = asmie_time_ns();
    asmie_parallel_for(tp, items, grain, mt_gemv_worker, &job);
    uint64_t dt_cold = asmie_time_ns() - t0;
    if (dt_cold == 0U) dt_cold = 1000U;
    double cold_gf = (flops1 / ((double)dt_cold * 1e-9)) * 1e-9;

    /* Warmup + adaptive batch sizing per statistical run */
    asmie_parallel_for(tp, items, grain, mt_gemv_worker, &job);
    t0 = asmie_time_ns();
    asmie_parallel_for(tp, items, grain, mt_gemv_worker, &job);
    uint64_t dt1 = asmie_time_ns() - t0;
    if (dt1 == 0U) dt1 = 1000U;

    uint64_t target_ns = quick_mode ? UINT64_C(6000000) : UINT64_C(20000000);
    uint64_t iters = target_ns / dt1;
    if (iters < 2U) iters = 2U;
    if (iters > 120U) iters = 120U;

    double warm_gf[BENCH_MAX_RUNS];
    double warm_bw[BENCH_MAX_RUNS];
    uint32_t runs = (n_runs > BENCH_MAX_RUNS) ? BENCH_MAX_RUNS : ((n_runs < 1U) ? 1U : n_runs);
    for (uint32_t r = 0U; r < runs; r++) {
        t0 = asmie_time_ns();
        for (uint64_t it = 0U; it < iters; it++) {
            asmie_parallel_for(tp, items, grain, mt_gemv_worker, &job);
        }
        uint64_t elapsed = asmie_time_ns() - t0;
        if (elapsed == 0U) elapsed = 1U;
        double sec = (double)elapsed * 1e-9;
        warm_gf[r] = ((flops1 * (double)iters) / sec) * 1e-9;
        warm_bw[r] = ((bytes1 * (double)iters) / sec) * 1e-9;
    }

    compute_bench_stats(cold_gf, warm_gf, runs, gf_stats);
    if (gbps_med_out) {
        qsort(warm_bw, runs, sizeof(double), cmp_double_asc);
        *gbps_med_out = sorted_quantile(warm_bw, runs, 0.50);
    }
}

/* ============================================================================
 * 1. Microkernel Benchmarks
 * ============================================================================ */

static void run_microkernel_benchmarks(bench_cfg_t *cfg, const isa_tier_t *tiers,
                                       size_t n_tiers, uint32_t mt_threads) {
    const size_t M = cfg->quick_mode ? 1024U : 4096U;
    const size_t K = cfg->quick_mode ? 1024U : 4096U;

    if (!cfg->json_mode) {
        printf("\n=== 1. Microkernel GEMV Benchmarks (M=%zu x K=%zu, runs=%u) ===\n",
               M, K, cfg->n_runs);
        printf("%-22s | %-15s | %6s | %10s | %10s | %19s\n",
               "Kernel", "ISA Tier", "Thrds", "GFLOP/s", "Eff GB/s", "95% CI (GFLOP/s)");
        printf("-----------------------+-----------------+--------+------------+------------+--------------------\n");
    }

    float *x_f32 = (float *)alloc_aligned(64, K * sizeof(float));
    float *y     = (float *)alloc_aligned(64, M * sizeof(float));
    for (size_t i = 0; i < K; i++) x_f32[i] = rng_f32(-1.0f, 1.0f);

    size_t sz_f32 = M * K * sizeof(float);
    float *w_f32  = (float *)alloc_aligned(64, sz_f32);
    for (size_t i = 0; i < M * K; i++) w_f32[i] = rng_f32(-0.2f, 0.2f);

    size_t rb_q8 = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, K);
    size_t rb_q4 = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_0, K);
    size_t rb_4k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_K, K);
    size_t rb_6k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q6_K, K);
    size_t sz_tq = (M / 16U) * (K / 128U) * sizeof(asmie_tile_tq1_58_t);

    asmie_block_q8_0_t *x_q8 = (asmie_block_q8_0_t *)alloc_aligned(64, rb_q8);
    tiers[0].kops.quantize_row_q8_0(x_q8, x_f32, K);

    asmie_block_q8_k_t *x_q8k = (asmie_block_q8_k_t *)alloc_aligned(
        64, (K / 256U) * sizeof(asmie_block_q8_k_t));
    tiers[0].kops.quantize_row_q8_k(x_q8k, x_f32, K);

    asmie_lut_block_tq1_58_t *x_lut = (asmie_lut_block_tq1_58_t *)alloc_aligned(
        64, (K / 128U) * sizeof(asmie_lut_block_tq1_58_t));
    tiers[0].kops.lut_build_tq1_58(x_lut, x_f32, K);

    uint8_t *w_q8 = (uint8_t *)alloc_aligned(64, M * rb_q8);
    uint8_t *w_q4 = (uint8_t *)alloc_aligned(64, M * rb_q4);
    uint8_t *w_4k = (uint8_t *)alloc_aligned(64, M * rb_4k);
    uint8_t *w_6k = (uint8_t *)alloc_aligned(64, M * rb_6k);
    asmie_tile_tq1_58_t *w_tq = (asmie_tile_tq1_58_t *)alloc_aligned(64, sz_tq);

    asmie_f16_t d16 = asmie_f32_to_f16(0.05f);
    for (size_t i = 0; i < M * (K / 32U); i++) {
        asmie_block_q8_0_t *b8 = ((asmie_block_q8_0_t *)w_q8) + i;
        b8->d = d16;
        memset(b8->qs, (int)((i & 31U) - 16), 32U);
        asmie_block_q4_0_t *b4 = ((asmie_block_q4_0_t *)w_q4) + i;
        b4->d = d16;
        memset(b4->qs, (int)(0x5A ^ (i & 0x33U)), 16U);
    }
    for (size_t i = 0; i < M * (K / 256U); i++) {
        asmie_block_q4_k_t *b4k = ((asmie_block_q4_k_t *)w_4k) + i;
        b4k->d = d16; b4k->dmin = d16;
        memset(b4k->scales, 0x25, 12U);
        memset(b4k->qs, 0x69, 128U);
        asmie_block_q6_k_t *b6k = ((asmie_block_q6_k_t *)w_6k) + i;
        b6k->d = d16;
        memset(b6k->ql, 0x55, 128U);
        memset(b6k->qh, 0xAA, 64U);
        memset(b6k->scales, 3, 16U);
    }
    for (size_t i = 0; i < (M / 16U) * (K / 128U); i++) {
        for (size_t r = 0; r < 16U; r++) w_tq[i].d[r] = d16;
        memset(w_tq[i].qs, 0x45, sizeof(w_tq[i].qs));
    }

    asmie_threadpool_t *tp = (mt_threads > 1U) ? asmie_threadpool_create(mt_threads) : NULL;

    struct {
        const char *name;
        gemv_kind_t kind;
        const void *w;
        const void *x;
        size_t      rb;
        size_t      wb;
        int         in_quick;
    } cases[] = {
        {"gemv_f32",        GK_F32,      w_f32, x_f32, K * sizeof(float), sz_f32,    1},
        {"gemv_q8_0_q8_0",  GK_Q8_0,     w_q8,  x_q8,  rb_q8,             M * rb_q8, 1},
        {"gemv_q4_0_q8_0",  GK_Q4_0,     w_q4,  x_q8,  rb_q4,             M * rb_q4, 1},
        {"gemv_q4_k_q8_0",  GK_Q4_K,     w_4k,  x_q8,  rb_4k,             M * rb_4k, 0},
        {"gemv_q4_k_q8_k",  GK_Q4_K_Q8K, w_4k,  x_q8k, rb_4k,             M * rb_4k, 1},
        {"gemv_q6_k_q8_0",  GK_Q6_K,     w_6k,  x_q8,  rb_6k,             M * rb_6k, 0},
        {"gemv_q6_k_q8_k",  GK_Q6_K_Q8K, w_6k,  x_q8k, rb_6k,             M * rb_6k, 0},
        {"gemv_tq1_58_lut", GK_TQ1_58,   w_tq,  x_lut, 0U,                sz_tq,     1},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        if (cfg->quick_mode && !cases[ci].in_quick) continue;
        for (size_t ti = 0; ti < n_tiers; ti++) {
            if (cfg->quick_mode && ti != 0U && ti + 1U != n_tiers) continue;
            bench_stats_t st;
            double gbps = 0.0;
            bench_gemv_kind(&tiers[ti].kops, NULL, cases[ci].kind,
                            y, cases[ci].w, cases[ci].x, M, K,
                            cases[ci].rb, cases[ci].wb, cfg->n_runs, cfg->quick_mode,
                            &st, &gbps);
            record_metric(cfg, cases[ci].name, "gemv", tiers[ti].label, 1U,
                          "GFLOP/s", gbps, "GB/s", &st);
            if (!cfg->json_mode) {
                printf("%-22s | %-15s | %5uT | %10.2f | %10.2f | [%7.2f, %7.2f]\n",
                       cases[ci].name, tiers[ti].label, 1U, st.median, gbps,
                       st.ci95_low, st.ci95_high);
            }
        }
        if (tp != NULL) {
            bench_stats_t st;
            double gbps = 0.0;
            bench_gemv_kind(&tiers[n_tiers - 1U].kops, tp, cases[ci].kind,
                            y, cases[ci].w, cases[ci].x, M, K,
                            cases[ci].rb, cases[ci].wb, cfg->n_runs, cfg->quick_mode,
                            &st, &gbps);
            record_metric(cfg, cases[ci].name, "gemv", tiers[n_tiers - 1U].label, mt_threads,
                          "GFLOP/s", gbps, "GB/s", &st);
            if (!cfg->json_mode) {
                printf("%-22s | %-15s | %5uT | %10.2f | %10.2f | [%7.2f, %7.2f]\n",
                       cases[ci].name, tiers[n_tiers - 1U].label, mt_threads, st.median, gbps,
                       st.ci95_low, st.ci95_high);
            }
        }
    }

    if (!cfg->quick_mode) {
        /* 1b. Fused Dual-Projection Gate+Up SwiGLU vs Unfused 2xGEMV + SwiGLU */
        if (!cfg->json_mode) {
            printf("\n=== 1b. Fused Gate+Up SwiGLU vs Unfused 2xGEMV+SwiGLU (M=2048, K=4096, 1T) ===\n");
            printf("%-28s | %-15s | %10s | %10s\n", "Operation", "ISA Tier", "ms/call", "GFLOP/s");
            printf("-----------------------------+-----------------+------------+-----------\n");
        }
        {
            const size_t FM = 2048U;
            float *g_tmp = (float *)alloc_aligned(64, FM * sizeof(float));
            float *u_tmp = (float *)alloc_aligned(64, FM * sizeof(float));
            const asmie_kops_t *best = &tiers[n_tiers - 1U].kops;
            const char *blab = tiers[n_tiers - 1U].label;
            const int iters = 10;
            double ops = 4.0 * (double)FM * (double)K;
            uint32_t runs = cfg->n_runs;

            /* F32 */
            {
                double warm_u[BENCH_MAX_RUNS], warm_f[BENCH_MAX_RUNS];
                bench_stats_t su, sf;
                uint64_t tc = asmie_time_ns();
                best->gemv_f32(g_tmp, w_f32, x_f32, FM, K);
                best->gemv_f32(u_tmp, w_f32 + FM * K, x_f32, FM, K);
                best->swiglu_f32(y, g_tmp, u_tmp, FM);
                double cold_u = (ops / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        best->gemv_f32(g_tmp, w_f32, x_f32, FM, K);
                        best->gemv_f32(u_tmp, w_f32 + FM * K, x_f32, FM, K);
                        best->swiglu_f32(y, g_tmp, u_tmp, FM);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_u[r] = (ops * iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_u, warm_u, runs, &su);
                record_metric(cfg, "unfused_gate_up_swiglu_f32", "fused", blab, 1U, "GFLOP/s", 0.0, NULL, &su);

                tc = asmie_time_ns();
                best->fused_gate_up_swiglu_f32(y, w_f32, w_f32 + FM * K, x_f32, FM, K);
                double cold_f = (ops / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        best->fused_gate_up_swiglu_f32(y, w_f32, w_f32 + FM * K, x_f32, FM, K);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_f[r] = (ops * iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_f, warm_f, runs, &sf);
                record_metric(cfg, "fused_gate_up_swiglu_f32", "fused", blab, 1U, "GFLOP/s", 0.0, NULL, &sf);
                if (!cfg->json_mode) {
                    printf("%-28s | %-15s | %10.3f | %10.2f\n", "unfused gate+up+swiglu f32",
                           blab, (ops / (su.median * 1e9)) * 1e3, su.median);
                    printf("%-28s | %-15s | %10.3f | %10.2f (%.2fx)\n", "fused gate+up+swiglu f32",
                           blab, (ops / (sf.median * 1e9)) * 1e3, sf.median, sf.median / su.median);
                }
            }

            /* Q4_0 */
            {
                const uint8_t *w4_up = w_q4 + FM * rb_q4;
                double warm_u[BENCH_MAX_RUNS], warm_f[BENCH_MAX_RUNS];
                bench_stats_t su, sf;
                uint64_t tc = asmie_time_ns();
                best->gemv_q4_0_q8_0(g_tmp, w_q4, x_q8, FM, K);
                best->gemv_q4_0_q8_0(u_tmp, w4_up, x_q8, FM, K);
                best->swiglu_f32(y, g_tmp, u_tmp, FM);
                double cold_u = (ops / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        best->gemv_q4_0_q8_0(g_tmp, w_q4, x_q8, FM, K);
                        best->gemv_q4_0_q8_0(u_tmp, w4_up, x_q8, FM, K);
                        best->swiglu_f32(y, g_tmp, u_tmp, FM);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_u[r] = (ops * iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_u, warm_u, runs, &su);
                record_metric(cfg, "unfused_gate_up_swiglu_q4_0", "fused", blab, 1U, "GFLOP/s", 0.0, NULL, &su);

                tc = asmie_time_ns();
                best->fused_gate_up_swiglu_q4_0(y, w_q4, w4_up, x_q8, FM, K);
                double cold_f = (ops / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        best->fused_gate_up_swiglu_q4_0(y, w_q4, w4_up, x_q8, FM, K);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_f[r] = (ops * iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_f, warm_f, runs, &sf);
                record_metric(cfg, "fused_gate_up_swiglu_q4_0", "fused", blab, 1U, "GFLOP/s", 0.0, NULL, &sf);
                if (!cfg->json_mode) {
                    printf("%-28s | %-15s | %10.3f | %10.2f\n", "unfused gate+up+swiglu q4_0",
                           blab, (ops / (su.median * 1e9)) * 1e3, su.median);
                    printf("%-28s | %-15s | %10.3f | %10.2f (%.2fx)\n", "fused gate+up+swiglu q4_0",
                           blab, (ops / (sf.median * 1e9)) * 1e3, sf.median, sf.median / su.median);
                }
            }

            /* TQ1_58 LUT */
            {
                const asmie_tile_tq1_58_t *wtq_up = w_tq + (FM / 16U) * (K / 128U);
                double warm_u[BENCH_MAX_RUNS], warm_f[BENCH_MAX_RUNS];
                bench_stats_t su, sf;
                uint64_t tc = asmie_time_ns();
                best->gemv_tq1_58_lut(g_tmp, w_tq, x_lut, FM, K);
                best->gemv_tq1_58_lut(u_tmp, wtq_up, x_lut, FM, K);
                best->swiglu_f32(y, g_tmp, u_tmp, FM);
                double cold_u = (ops / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        best->gemv_tq1_58_lut(g_tmp, w_tq, x_lut, FM, K);
                        best->gemv_tq1_58_lut(u_tmp, wtq_up, x_lut, FM, K);
                        best->swiglu_f32(y, g_tmp, u_tmp, FM);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_u[r] = (ops * iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_u, warm_u, runs, &su);
                record_metric(cfg, "unfused_gate_up_swiglu_tq158", "fused", blab, 1U, "GFLOP/s", 0.0, NULL, &su);

                tc = asmie_time_ns();
                best->fused_gate_up_swiglu_tq1_58(y, w_tq, wtq_up, x_lut, FM, K);
                double cold_f = (ops / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        best->fused_gate_up_swiglu_tq1_58(y, w_tq, wtq_up, x_lut, FM, K);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_f[r] = (ops * iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_f, warm_f, runs, &sf);
                record_metric(cfg, "fused_gate_up_swiglu_tq158", "fused", blab, 1U, "GFLOP/s", 0.0, NULL, &sf);
                if (!cfg->json_mode) {
                    printf("%-28s | %-15s | %10.3f | %10.2f\n", "unfused gate+up+swiglu tq158",
                           blab, (ops / (su.median * 1e9)) * 1e3, su.median);
                    printf("%-28s | %-15s | %10.3f | %10.2f (%.2fx)\n", "fused gate+up+swiglu tq158",
                           blab, (ops / (sf.median * 1e9)) * 1e3, sf.median, sf.median / su.median);
                }
            }

            asmie_test_aligned_free(g_tmp); asmie_test_aligned_free(u_tmp);
        }

        /* 2. Prefill Tiled GEMM (M=64, N=1024, K=1024: F32, Q8_0, Q4_0; 1T & MT) */
        if (!cfg->json_mode) {
            printf("\n=== 2. Prefill Tiled GEMM Benchmark (M=64, N=1024, K=1024) ===\n");
            printf("%-24s | %-15s | %6s | %10s | %10s\n", "Kernel", "ISA Tier", "Thrds", "GFLOP/s", "ms/call");
            printf("-------------------------+-----------------+--------+------------+-----------\n");
        }
        {
            const uint32_t GM = 64U, GN = 1024U, GK = 1024U;
            size_t g_rb_q8 = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, GK);
            size_t g_rb_q4 = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_0, GK);

            float   *A   = (float *)alloc_aligned(64, (size_t)GM * GK * sizeof(float));
            float   *B   = (float *)alloc_aligned(64, (size_t)GN * GK * sizeof(float));
            float   *C   = (float *)alloc_aligned(64, (size_t)GM * GN * sizeof(float));
            uint8_t *Aq8 = (uint8_t *)alloc_aligned(64, (size_t)GM * g_rb_q8);
            uint8_t *Bq8 = (uint8_t *)alloc_aligned(64, (size_t)GN * g_rb_q8);
            uint8_t *Bq4 = (uint8_t *)alloc_aligned(64, (size_t)GN * g_rb_q4);

            for (size_t i = 0; i < (size_t)GM * GK; i++) A[i] = rng_f32(-0.5f, 0.5f);
            for (size_t i = 0; i < (size_t)GN * GK; i++) B[i] = rng_f32(-0.5f, 0.5f);
            for (uint32_t r = 0; r < GM; r++) {
                tiers[0].kops.quantize_row_q8_0(Aq8 + (size_t)r * g_rb_q8, A + (size_t)r * GK, GK);
            }
            for (size_t i = 0; i < (size_t)GN * (GK / 32U); i++) {
                asmie_block_q8_0_t *b8 = ((asmie_block_q8_0_t *)Bq8) + i;
                b8->d = d16; memset(b8->qs, (int)((i & 31U) - 16), 32U);
                asmie_block_q4_0_t *b4 = ((asmie_block_q4_0_t *)Bq4) + i;
                b4->d = d16; memset(b4->qs, (int)(0x5A ^ (i & 0x33U)), 16U);
            }

            struct {
                const char *name;
                gemm_kind_t kind;
                const void *a;
                const void *b;
                uint64_t    lda;
                uint64_t    ldb;
                uint32_t    strip;
            } gcases[] = {
                {"gemm_tiled_f32",       GMK_F32,  A,   B,   (uint64_t)GK * 4U, (uint64_t)GK * 4U, 16U},
                {"gemm_tiled_q8_0_q8_0", GMK_Q8_0, Aq8, Bq8, g_rb_q8,           g_rb_q8,           4U},
                {"gemm_tiled_q4_0_q8_0", GMK_Q4_0, Aq8, Bq4, g_rb_q8,           g_rb_q4,           4U},
            };

            const double gflops1 = 2.0 * (double)GM * GN * GK;
            uint32_t runs = cfg->n_runs;

            for (size_t ci = 0; ci < sizeof(gcases) / sizeof(gcases[0]); ci++) {
                mt_gemm_job_t job;
                job.kind      = gcases[ci].kind;
                job.c         = C;
                job.a         = gcases[ci].a;
                job.b         = (const uint8_t *)gcases[ci].b;
                job.m         = GM;
                job.n         = GN;
                job.k         = GK;
                job.ldc_bytes = (uint64_t)GN * sizeof(float);
                job.lda_bytes = gcases[ci].lda;
                job.ldb_bytes = gcases[ci].ldb;
                job.strip     = gcases[ci].strip;
                size_t n_strips = (GN + job.strip - 1U) / job.strip;

                for (size_t ti = 0; ti < n_tiers; ti++) {
                    if (ti == 1 && gcases[ci].kind != GMK_F32) continue;
                    job.kops = &tiers[ti].kops;
                    uint64_t tc = asmie_time_ns();
                    asmie_parallel_for(NULL, n_strips, 1U, mt_gemm_worker, &job);
                    double cold_gf = (gflops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                    int iters = (ti == 0) ? 1 : 6;
                    double warm_gf[BENCH_MAX_RUNS];
                    for (uint32_t r = 0U; r < runs; r++) {
                        uint64_t t0 = asmie_time_ns();
                        for (int it = 0; it < iters; it++) {
                            asmie_parallel_for(NULL, n_strips, 1U, mt_gemm_worker, &job);
                        }
                        double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                        warm_gf[r] = (gflops1 * iters / sec) * 1e-9;
                    }
                    bench_stats_t st;
                    compute_bench_stats(cold_gf, warm_gf, runs, &st);
                    double ms = (gflops1 / (st.median * 1e9)) * 1e3;
                    record_metric(cfg, gcases[ci].name, "gemm", tiers[ti].label, 1U,
                                  "GFLOP/s", ms, "ms", &st);
                    if (!cfg->json_mode) {
                        printf("%-24s | %-15s | %5uT | %10.2f | %10.3f\n",
                               gcases[ci].name, tiers[ti].label, 1U, st.median, ms);
                    }
                }
                if (tp != NULL) {
                    job.kops = &tiers[n_tiers - 1U].kops;
                    uint64_t tc = asmie_time_ns();
                    asmie_parallel_for(tp, n_strips, 1U, mt_gemm_worker, &job);
                    double cold_gf = (gflops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                    const int iters = 12;
                    double warm_gf[BENCH_MAX_RUNS];
                    for (uint32_t r = 0U; r < runs; r++) {
                        uint64_t t0 = asmie_time_ns();
                        for (int it = 0; it < iters; it++) {
                            asmie_parallel_for(tp, n_strips, 1U, mt_gemm_worker, &job);
                        }
                        double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                        warm_gf[r] = (gflops1 * iters / sec) * 1e-9;
                    }
                    bench_stats_t st;
                    compute_bench_stats(cold_gf, warm_gf, runs, &st);
                    double ms = (gflops1 / (st.median * 1e9)) * 1e3;
                    record_metric(cfg, gcases[ci].name, "gemm", tiers[n_tiers - 1U].label, mt_threads,
                                  "GFLOP/s", ms, "ms", &st);
                    if (!cfg->json_mode) {
                        printf("%-24s | %-15s | %5uT | %10.2f | %10.3f\n",
                               gcases[ci].name, tiers[n_tiers - 1U].label, mt_threads, st.median, ms);
                    }
                }
            }
            asmie_test_aligned_free(A); asmie_test_aligned_free(B); asmie_test_aligned_free(C);
            asmie_test_aligned_free(Aq8); asmie_test_aligned_free(Bq8); asmie_test_aligned_free(Bq4);
        }

        /* 3. Fused RMSNorm+Q8_0 vs Unfused RMSNorm + Quantize (n = 4096) */
        if (!cfg->json_mode) {
            printf("\n=== 3. Fused RMSNorm+Q8_0 vs Unfused RMSNorm+Quant (N=4096) ===\n");
            printf("%-28s | %-15s | %10s | %10s\n", "Operation", "ISA Tier", "us/call", "Eff GB/s");
            printf("-----------------------------+-----------------+------------+-----------\n");
        }
        {
            float *nw = (float *)alloc_aligned(64, K * sizeof(float));
            float *xn = (float *)alloc_aligned(64, K * sizeof(float));
            for (size_t i = 0; i < K; i++) nw[i] = 1.0f;
            const int iters = 4000;
            const double bytes1 = (double)(2U * K * sizeof(float) + rb_q8);
            uint32_t runs = cfg->n_runs;

            for (size_t ti = 0; ti < n_tiers; ti++) {
                double warm_u[BENCH_MAX_RUNS], warm_f[BENCH_MAX_RUNS];
                bench_stats_t su, sf;
                uint64_t tc = asmie_time_ns();
                tiers[ti].kops.rmsnorm_f32(xn, x_f32, nw, K, 1e-5f);
                tiers[ti].kops.quantize_row_q8_0(x_q8, xn, K);
                double cold_u = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        tiers[ti].kops.rmsnorm_f32(xn, x_f32, nw, K, 1e-5f);
                        tiers[ti].kops.quantize_row_q8_0(x_q8, xn, K);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_u[r] = (bytes1 * iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_u, warm_u, runs, &su);
                double us_u = (bytes1 / (su.median * 1e9)) * 1e6;
                record_metric(cfg, "unfused_rmsnorm_quant_q8_0", "norm", tiers[ti].label, 1U,
                              "GB/s", us_u, "us", &su);

                tc = asmie_time_ns();
                tiers[ti].kops.rmsnorm_quant_q8_0(x_q8, x_f32, nw, K, 1e-5f);
                double cold_f = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        tiers[ti].kops.rmsnorm_quant_q8_0(x_q8, x_f32, nw, K, 1e-5f);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_f[r] = (bytes1 * iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_f, warm_f, runs, &sf);
                double us_f = (bytes1 / (sf.median * 1e9)) * 1e6;
                record_metric(cfg, "fused_rmsnorm_quant_q8_0", "norm", tiers[ti].label, 1U,
                              "GB/s", us_f, "us", &sf);
                if (!cfg->json_mode) {
                    printf("%-28s | %-15s | %10.3f | %10.2f\n",
                           "unfused rmsnorm+quant_q8_0", tiers[ti].label, us_u, su.median);
                    printf("%-28s | %-15s | %10.3f | %10.2f (%.2fx)\n",
                           "fused rmsnorm_quant_q8_0", tiers[ti].label,
                           us_f, sf.median, sf.median / su.median);
                }
            }
            asmie_test_aligned_free(nw); asmie_test_aligned_free(xn);
        }

        /* 4. FlashAttention (F32 vs I8 KV cache, hd=128, kv_len=2048) */
        if (!cfg->json_mode) {
            printf("\n=== 4. Online-Tiled FlashAttention (head_dim=128, kv_len=2048) ===\n");
            printf("%-24s | %-15s | %10s | %10s\n", "KV Dtype", "ISA Tier", "us/head", "Eff GB/s");
            printf("-------------------------+-----------------+------------+-----------\n");
        }
        {
            const uint32_t HD = 128U, KVLEN = 2048U;
            float  *q   = (float *)alloc_aligned(64, HD * sizeof(float));
            float  *out = (float *)alloc_aligned(64, HD * sizeof(float));
            float  *scr = (float *)alloc_aligned(64, (HD + 64U) * sizeof(float));
            float  *kf  = (float *)alloc_aligned(64, (size_t)KVLEN * HD * sizeof(float));
            float  *vf  = (float *)alloc_aligned(64, (size_t)KVLEN * HD * sizeof(float));
            int8_t *ki  = (int8_t *)alloc_aligned(64, (size_t)KVLEN * HD);
            int8_t *vi  = (int8_t *)alloc_aligned(64, (size_t)KVLEN * HD);
            float  *ks  = (float *)alloc_aligned(64, KVLEN * sizeof(float));
            float  *vs  = (float *)alloc_aligned(64, KVLEN * sizeof(float));
            for (uint32_t i = 0; i < HD; i++) q[i] = rng_f32(-0.5f, 0.5f);
            for (size_t i = 0; i < (size_t)KVLEN * HD; i++) {
                kf[i] = rng_f32(-0.5f, 0.5f); vf[i] = rng_f32(-0.5f, 0.5f);
                ki[i] = (int8_t)((i % 127U) - 63); vi[i] = (int8_t)(((i * 3U) % 127U) - 63);
            }
            for (uint32_t i = 0; i < KVLEN; i++) { ks[i] = 0.02f; vs[i] = 0.02f; }

            uint32_t runs = cfg->n_runs;
            for (int is_i8 = 0; is_i8 <= 1; is_i8++) {
                asmie_attn_params_t ap;
                memset(&ap, 0, sizeof(ap));
                ap.k_cache         = is_i8 ? (const void *)ki : (const void *)kf;
                ap.v_cache         = is_i8 ? (const void *)vi : (const void *)vf;
                ap.k_scales        = is_i8 ? ks : NULL;
                ap.v_scales        = is_i8 ? vs : NULL;
                ap.scratch         = scr;
                ap.kv_len          = KVLEN;
                ap.head_dim        = HD;
                ap.v_head_dim      = HD;
                ap.kv_stride_bytes = is_i8 ? HD : (HD * (uint32_t)sizeof(float));
                ap.kv_dtype        = is_i8 ? ASMIE_DTYPE_I8 : ASMIE_DTYPE_F32;
                ap.scale           = 1.0f / sqrtf((float)HD);

                double bytes1 = (double)(2U * (size_t)KVLEN * ap.kv_stride_bytes);
                const int iters = 80;
                for (size_t ti = 0; ti < n_tiers; ti++) {
                    double warm_bw[BENCH_MAX_RUNS];
                    uint64_t tc = asmie_time_ns();
                    tiers[ti].kops.flash_attn_head_f32(out, q, &ap);
                    double cold_bw = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                    for (uint32_t r = 0U; r < runs; r++) {
                        uint64_t t0 = asmie_time_ns();
                        for (int it = 0; it < iters; it++) {
                            tiers[ti].kops.flash_attn_head_f32(out, q, &ap);
                        }
                        double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                        warm_bw[r] = (bytes1 * iters / sec) * 1e-9;
                    }
                    bench_stats_t st;
                    compute_bench_stats(cold_bw, warm_bw, runs, &st);
                    double us = (bytes1 / (st.median * 1e9)) * 1e6;
                    record_metric(cfg, is_i8 ? "flash_attn_i8_kv" : "flash_attn_f32_kv",
                                  "attention", tiers[ti].label, 1U, "GB/s", us, "us", &st);
                    if (!cfg->json_mode) {
                        printf("%-24s | %-15s | %10.2f | %10.2f\n",
                               is_i8 ? "flash_attn (I8 KV)" : "flash_attn (F32 KV)",
                               tiers[ti].label, us, st.median);
                    }
                }
            }
            asmie_test_aligned_free(q); asmie_test_aligned_free(out); asmie_test_aligned_free(scr);
            asmie_test_aligned_free(kf); asmie_test_aligned_free(vf); asmie_test_aligned_free(ki);
            asmie_test_aligned_free(vi); asmie_test_aligned_free(ks); asmie_test_aligned_free(vs);
        }
    }

    if (tp != NULL) asmie_threadpool_destroy(tp);
    asmie_test_aligned_free(x_f32); asmie_test_aligned_free(y); asmie_test_aligned_free(w_f32);
    asmie_test_aligned_free(x_q8); asmie_test_aligned_free(x_q8k); asmie_test_aligned_free(x_lut);
    asmie_test_aligned_free(w_q8); asmie_test_aligned_free(w_q4); asmie_test_aligned_free(w_4k);
    asmie_test_aligned_free(w_6k); asmie_test_aligned_free(w_tq);
}

/* ============================================================================
 * 2. Synthetic Full-LLM End-to-End Decode & Prefill Benchmarks
 * ============================================================================ */

typedef struct bench_model_s {
    asmie_model_t model;
    void        **allocs;
    size_t        n_allocs;
    size_t        cap_allocs;
    size_t        weight_bytes;
} bench_model_t;

static void *bm_alloc(bench_model_t *bm, size_t sz) {
    if (bm->n_allocs == bm->cap_allocs) {
        size_t nc = (bm->cap_allocs == 0U) ? 64U : bm->cap_allocs * 2U;
        void **np = (void **)realloc(bm->allocs, nc * sizeof(void *));
        if (!np) abort();
        bm->allocs     = np;
        bm->cap_allocs = nc;
    }
    void *p = alloc_aligned(64, sz);
    bm->allocs[bm->n_allocs++] = p;
    return p;
}

static void bm_free(bench_model_t *bm) {
    for (size_t i = 0; i < bm->n_allocs; i++) asmie_test_aligned_free(bm->allocs[i]);
    free(bm->allocs);
    memset(bm, 0, sizeof(*bm));
}

static asmie_tensor_t bm_make_1d(bench_model_t *bm, uint32_t n) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype = ASMIE_DTYPE_F32; t.n_dims = 1U; t.ne[0] = n; t.nb[0] = 4U;
    t.io_bytes = (uint64_t)n * 4U;
    float *p = (float *)bm_alloc(bm, (size_t)t.io_bytes);
    for (uint32_t i = 0; i < n; i++) p[i] = 1.0f;
    t.data = p;
    bm->weight_bytes += (size_t)t.io_bytes;
    return t;
}

static asmie_tensor_t bm_make_2d(bench_model_t *bm, asmie_dtype_t dt, uint32_t M, uint32_t K) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype = dt; t.n_dims = 2U; t.ne[0] = K; t.ne[1] = M;

    asmie_f16_t d16 = asmie_f32_to_f16(0.02f);
    if (dt == ASMIE_DTYPE_F32) {
        size_t bytes = (size_t)M * K * sizeof(float);
        float *p = (float *)bm_alloc(bm, bytes);
        for (size_t i = 0; i < (size_t)M * K; i++) p[i] = ((i & 7U) ? 0.01f : -0.02f);
        t.nb[0] = 4U; t.nb[1] = (size_t)K * 4U; t.data = p; t.io_bytes = bytes;
    } else if (dt == ASMIE_DTYPE_Q8_0) {
        size_t rb = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, K);
        size_t bytes = (size_t)M * rb;
        asmie_block_q8_0_t *p = (asmie_block_q8_0_t *)bm_alloc(bm, bytes);
        for (size_t i = 0; i < (size_t)M * (K / 32U); i++) { p[i].d = d16; memset(p[i].qs, 5, 32U); }
        t.nb[0] = sizeof(asmie_block_q8_0_t); t.nb[1] = rb; t.data = p; t.io_bytes = bytes;
    } else if (dt == ASMIE_DTYPE_Q4_0) {
        size_t rb = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_0, K);
        size_t bytes = (size_t)M * rb;
        asmie_block_q4_0_t *p = (asmie_block_q4_0_t *)bm_alloc(bm, bytes);
        for (size_t i = 0; i < (size_t)M * (K / 32U); i++) { p[i].d = d16; memset(p[i].qs, 0x79, 16U); }
        t.nb[0] = sizeof(asmie_block_q4_0_t); t.nb[1] = rb; t.data = p; t.io_bytes = bytes;
    } else if (dt == ASMIE_DTYPE_Q4_K) {
        size_t rb = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_K, K);
        size_t bytes = (size_t)M * rb;
        asmie_block_q4_k_t *p = (asmie_block_q4_k_t *)bm_alloc(bm, bytes);
        for (size_t i = 0; i < (size_t)M * (K / 256U); i++) {
            p[i].d = d16; p[i].dmin = d16;
            memset(p[i].scales, 0x25, 12U);
            memset(p[i].qs, 0x69, 128U);
        }
        t.nb[0] = sizeof(asmie_block_q4_k_t); t.nb[1] = rb; t.data = p; t.io_bytes = bytes;
    } else if (dt == ASMIE_DTYPE_TQ1_58_TILE) {
        size_t nb = K / 128U;
        size_t n_rg = (M + 15U) / 16U;
        size_t bytes = n_rg * nb * sizeof(asmie_tile_tq1_58_t);
        asmie_tile_tq1_58_t *p = (asmie_tile_tq1_58_t *)bm_alloc(bm, bytes);
        for (size_t i = 0; i < n_rg * nb; i++) {
            for (size_t r = 0; r < 16U; r++) p[i].d[r] = d16;
            memset(p[i].qs, 0x35, sizeof(p[i].qs));
        }
        t.flags = ASMIE_TENSOR_FLAG_LUT_TILED;
        t.nb[0] = sizeof(asmie_tile_tq1_58_t);
        t.nb[1] = nb * sizeof(asmie_tile_tq1_58_t);
        t.data  = p;
        t.io_bytes = bytes;
    }
    bm->weight_bytes += (size_t)t.io_bytes;
    return t;
}

static void bench_one_llm(bench_cfg_t *cfg, const char *model_label, const char *metric_id,
                          asmie_dtype_t wdt, uint32_t n_layers, uint32_t full_layers,
                          uint32_t H, uint32_t FFN, uint32_t nh, uint32_t nkvh,
                          uint32_t vocab, uint32_t max_seq,
                          uint64_t isa_mask, const char *isa_label,
                          uint32_t n_threads, uint32_t n_decode_toks) {
    bench_model_t bm;
    memset(&bm, 0, sizeof(bm));
    asmie_model_config_t *c = &bm.model.cfg;
    c->arch              = (wdt == ASMIE_DTYPE_TQ1_58_TILE) ? ASMIE_ARCH_BITNET : ASMIE_ARCH_LLAMA;
    c->norm_type         = ASMIE_NORM_RMS;
    c->act_type          = ASMIE_ACT_SWIGLU;
    c->rope_mode         = ASMIE_ROPE_LLAMA;
    c->weight_dtype      = wdt;
    c->vocab_size        = vocab;
    c->hidden_size       = H;
    c->intermediate_size = FFN;
    c->n_layers          = n_layers;
    c->n_heads           = nh;
    c->n_kv_heads        = nkvh;
    c->head_dim          = H / nh;
    c->v_head_dim        = H / nh;
    c->max_seq_len       = max_seq;
    c->rope_dim          = H / nh;
    c->rope_freq_base    = 10000.0f;
    c->rope_freq_scale   = 1.0f;
    c->norm_eps          = 1e-5f;

    bm.model.tok_emb    = bm_make_2d(&bm, ASMIE_DTYPE_F32, vocab, H);
    bm.model.out_norm_w = bm_make_1d(&bm, H);
    bm.model.lm_head    = bm_make_2d(&bm, wdt, vocab, H);
    bm.model.layers     = (asmie_layer_weights_t *)bm_alloc(&bm, n_layers * sizeof(asmie_layer_weights_t));

    for (uint32_t l = 0; l < n_layers; l++) {
        asmie_layer_weights_t *lw = &bm.model.layers[l];
        lw->type        = ASMIE_LAYER_DENSE_ATTN;
        lw->attn_norm_w = bm_make_1d(&bm, H);
        lw->ffn_norm_w  = bm_make_1d(&bm, H);
        lw->wq          = bm_make_2d(&bm, wdt, nh * c->head_dim, H);
        lw->wk          = bm_make_2d(&bm, wdt, nkvh * c->head_dim, H);
        lw->wv          = bm_make_2d(&bm, wdt, nkvh * c->head_dim, H);
        lw->wo          = bm_make_2d(&bm, wdt, H, nh * c->head_dim);
        lw->w_gate      = bm_make_2d(&bm, wdt, FFN, H);
        lw->w_up        = bm_make_2d(&bm, wdt, FFN, H);
        lw->w_down      = bm_make_2d(&bm, wdt, H, FFN);
    }

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len      = max_seq;
    cp.max_batch_tokens = 16U;
    cp.n_threads        = n_threads;
    cp.kv_dtype         = ASMIE_DTYPE_I8;
    cp.isa_force_mask   = isa_mask;

    asmie_memory_budget_t bud;
    asmie_ctx_estimate_memory(&bm.model, &cp, &bud);

    asmie_ctx_t *ctx = NULL;
    if (asmie_ctx_create(&ctx, &bm.model, &cp) != ASMIE_OK) {
        fprintf(stderr, "  [WARN] ctx_create failed for %s (%s)\n", model_label, asmie_dtype_name(wdt));
        bm_free(&bm);
        return;
    }

    int32_t prompt[16];
    for (uint32_t i = 0; i < 16U; i++) prompt[i] = (int32_t)(i % vocab);
    float *logits = NULL;
    double scale_layers = (double)n_layers / (double)full_layers;

    /* Cold run (prefill + decode) */
    uint64_t t0 = asmie_time_ns();
    asmie_eval_batch(ctx, prompt, 16U, 0U, &logits);
    double sec_cold_pre = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
    double cold_pre_tps = (16.0 / sec_cold_pre) * scale_layers;

    t0 = asmie_time_ns();
    for (uint32_t i = 0; i < n_decode_toks; i++) {
        asmie_eval_token(ctx, (int32_t)((i + 1U) % vocab), 16U + i, &logits);
    }
    double sec_cold_dec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
    double cold_dec_tps = ((double)n_decode_toks / sec_cold_dec) * scale_layers;

    /* Warm statistical runs */
    uint32_t runs = cfg->n_runs;
    if (runs > BENCH_MAX_RUNS) runs = BENCH_MAX_RUNS;
    double warm_dec[BENCH_MAX_RUNS];
    double warm_pre[BENCH_MAX_RUNS];

    for (uint32_t r = 0U; r < runs; r++) {
        asmie_ctx_reset_kv(ctx);
        t0 = asmie_time_ns();
        asmie_eval_batch(ctx, prompt, 16U, 0U, &logits);
        double sec_pre = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
        warm_pre[r] = (16.0 / sec_pre) * scale_layers;

        t0 = asmie_time_ns();
        for (uint32_t i = 0; i < n_decode_toks; i++) {
            asmie_eval_token(ctx, (int32_t)((i + 1U) % vocab), 16U + i, &logits);
        }
        double sec_dec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
        warm_dec[r] = ((double)n_decode_toks / sec_dec) * scale_layers;
    }

    bench_stats_t st_dec, st_pre;
    compute_bench_stats(cold_dec_tps, warm_dec, runs, &st_dec);
    compute_bench_stats(cold_pre_tps, warm_pre, runs, &st_pre);

    char m_dec[64], m_pre[64];
    snprintf(m_dec, sizeof(m_dec), "%s_%s_decode", metric_id, asmie_dtype_name(wdt));
    snprintf(m_pre, sizeof(m_pre), "%s_%s_prefill", metric_id, asmie_dtype_name(wdt));
    record_metric(cfg, m_dec, "llm_decode", isa_label, n_threads, "tok/s",
                  (double)bud.total_ram_bytes / 1024.0, "KB", &st_dec);
    record_metric(cfg, m_pre, "llm_prefill", isa_label, n_threads, "tok/s",
                  (double)bud.total_ram_bytes / 1024.0, "KB", &st_pre);

    if (!cfg->json_mode) {
        printf("%-18s | %-11s | %-15s | %2uT | %9.1f | %9.1f | %7.1f KB\n",
               model_label, asmie_dtype_name(wdt), isa_label, n_threads,
               st_dec.median, st_pre.median, (double)bud.total_ram_bytes / 1024.0);
    }

    asmie_ctx_destroy(ctx);
    bm_free(&bm);
}

static void run_e2e_llm_benchmarks(bench_cfg_t *cfg, const isa_tier_t *tiers,
                                   size_t n_tiers, uint32_t mt_threads) {
    if (!cfg->json_mode) {
        printf("\n=== 5. End-to-End Synthetic LLM Throughput (Decode & 16-Tok Prefill, I8 KV) ===\n");
        printf("%-18s | %-11s | %-15s | Thr |  Dec t/s  |  Pre t/s  | Arena RAM\n",
               "Model Scale", "Weights", "ISA Tier");
        printf("-------------------+-------------+-----------------+-----+-----------+-----------+-----------\n");
    }

    const isa_tier_t *port = &tiers[0];
    const isa_tier_t *best = &tiers[n_tiers - 1U];

    static const asmie_dtype_t wdts[] = {
        ASMIE_DTYPE_F32, ASMIE_DTYPE_Q8_0, ASMIE_DTYPE_Q4_0, ASMIE_DTYPE_TQ1_58_TILE
    };

    /* Tier 1: Micro-LLM (~260K-400K params, H=128, FFN=256, L=4, V=256) */
    for (size_t di = 0; di < sizeof(wdts) / sizeof(wdts[0]); di++) {
        if (cfg->quick_mode && wdts[di] != ASMIE_DTYPE_Q4_0 && wdts[di] != ASMIE_DTYPE_TQ1_58_TILE) {
            continue;
        }
        if (!cfg->quick_mode) {
            bench_one_llm(cfg, "Micro-LLM (L4/128)", "micro_l4", wdts[di], 4U, 4U, 128U, 256U, 4U, 2U, 256U, 128U,
                          port->override_mask, port->label, 1U, 32U);
        }
        bench_one_llm(cfg, "Micro-LLM (L4/128)", "micro_l4", wdts[di], 4U, 4U, 128U, 256U, 4U, 2U, 256U, 128U,
                      best->override_mask, best->label, 1U, cfg->quick_mode ? 16U : 32U);
    }

    if (cfg->quick_mode) {
        return;
    }

    /* Tier 2: Small LLM (~15M params, H=256, FFN=768, L=6, V=2048) */
    for (size_t di = 0; di < sizeof(wdts) / sizeof(wdts[0]); di++) {
        bench_one_llm(cfg, "Small-15M (L6/256)", "small_15m", wdts[di], 6U, 6U, 256U, 768U, 8U, 2U, 2048U, 256U,
                      port->override_mask, port->label, 1U, 16U);
        bench_one_llm(cfg, "Small-15M (L6/256)", "small_15m", wdts[di], 6U, 6U, 256U, 768U, 8U, 2U, 2048U, 256U,
                      best->override_mask, best->label, 1U, 16U);
        if (mt_threads > 1U) {
            bench_one_llm(cfg, "Small-15M (L6/256)", "small_15m", wdts[di], 6U, 6U, 256U, 768U, 8U, 2U, 2048U, 256U,
                          best->override_mask, best->label, mt_threads, 16U);
        }
    }

    /* Tier 3: Medium 110M-class (H=768, FFN=2048, 12L -> timed on 4L scaled to 12L) */
    static const asmie_dtype_t wdts_k[] = {
        ASMIE_DTYPE_F32, ASMIE_DTYPE_Q8_0, ASMIE_DTYPE_Q4_0, ASMIE_DTYPE_Q4_K, ASMIE_DTYPE_TQ1_58_TILE
    };
    for (size_t di = 0; di < sizeof(wdts_k) / sizeof(wdts_k[0]); di++) {
        bench_one_llm(cfg, "Med-110M (12L*)", "med_110m", wdts_k[di], 4U, 12U, 768U, 2048U, 12U, 4U, 4096U, 256U,
                      best->override_mask, best->label, 1U, 8U);
        if (mt_threads > 1U) {
            bench_one_llm(cfg, "Med-110M (12L*)", "med_110m", wdts_k[di], 4U, 12U, 768U, 2048U, 12U, 4U, 4096U, 256U,
                          best->override_mask, best->label, mt_threads, 8U);
        }
    }

    /* Tier 4: 1B-class layer bench (H=2048, FFN=5632, 22L -> timed on 2L scaled to 22L) */
    for (size_t di = 1; di < sizeof(wdts_k) / sizeof(wdts_k[0]); di++) {
        bench_one_llm(cfg, "LLM-1B (22L*)", "llm_1b", wdts_k[di], 2U, 22U, 2048U, 5632U, 16U, 4U, 2048U, 256U,
                      best->override_mask, best->label, 1U, 6U);
        if (mt_threads > 1U) {
            bench_one_llm(cfg, "LLM-1B (22L*)", "llm_1b", wdts_k[di], 2U, 22U, 2048U, 5632U, 16U, 4U, 2048U, 256U,
                          best->override_mask, best->label, mt_threads, 6U);
        }
    }
    if (!cfg->json_mode) {
        printf("  (* Layer-bench: timed on representative layers and scaled to full layer count)\n");
    }
}

static void print_usage(const char *argv0) {
    printf("Usage: %s [options]\n"
           "  --json                  Emit asmie-bench-v1 JSON report to stdout\n"
           "  --runs <N>              Warm measurement runs per benchmark (1..%u, default 5)\n"
           "  --baseline <file.json>  Compare against saved JSON baseline (exit 1 on regression)\n"
           "  --max-regression <pct>  Allowed regression percent before failing (default 15.0)\n"
           "  --quick                 Run compact representative subset for fast CI gates\n"
           "  --help                  Print this help message\n",
           argv0, (unsigned int)BENCH_MAX_RUNS);
}

int main(int argc, char **argv) {
    bench_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_runs      = 5U;
    cfg.max_reg_pct = 15.0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) {
            cfg.json_mode = 1;
        } else if (strcmp(argv[i], "--quick") == 0) {
            cfg.quick_mode = 1;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            long r = strtol(argv[++i], NULL, 10);
            if (r < 1L || r > (long)BENCH_MAX_RUNS) {
                fprintf(stderr, "ERROR: --runs must be in 1..%u\n", (unsigned int)BENCH_MAX_RUNS);
                return 2;
            }
            cfg.n_runs = (uint32_t)r;
        } else if (strcmp(argv[i], "--baseline") == 0 && i + 1 < argc) {
            cfg.baseline_path = argv[++i];
        } else if (strcmp(argv[i], "--max-regression") == 0 && i + 1 < argc) {
            double pct = strtod(argv[++i], NULL);
            if (pct <= 0.0 || pct >= 100.0) {
                fprintf(stderr, "ERROR: --max-regression must be in (0, 100)\n");
                return 2;
            }
            cfg.max_reg_pct = pct;
        } else {
            fprintf(stderr, "ERROR: unknown or incomplete option '%s'\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    asmie_cpu_info_t cpu;
    asmie_cpu_get_info(&cpu);

    uint32_t mt_threads = (cpu.num_cores >= 6U) ? 6U : ((cpu.num_cores > 1U) ? cpu.num_cores : 1U);

    if (!cfg.json_mode) {
        printf("=========================================================================\n");
        printf("  ASMIE v%s Hardware Verification & Performance Benchmark Suite\n", ASMIE_VERSION_STRING);
        printf("  Host Arch: %s | Logical CPUs: %u | Bench MT: %uT | ISA: 0x%llx\n",
               cpu.arch_name, cpu.num_cores, mt_threads, (unsigned long long)cpu.isa_flags);
        printf("  Caches: L1d=%u KB, L2=%u KB, L3=%u KB, Line=%u B | Runs: %u\n",
               cpu.l1d_bytes / 1024U, cpu.l2_bytes / 1024U, cpu.l3_bytes / 1024U,
               cpu.cacheline_bytes, cfg.n_runs);
        printf("=========================================================================\n");
    }

    isa_tier_t tiers[4];
    memset(tiers, 0, sizeof(tiers));
    size_t n_tiers = init_isa_tiers(tiers, &cpu);

    run_microkernel_benchmarks(&cfg, tiers, n_tiers, mt_threads);
    run_e2e_llm_benchmarks(&cfg, tiers, n_tiers, mt_threads);

    if (cfg.json_mode) {
        emit_json_report(&cfg, &cpu, mt_threads);
    }

    int rc = check_baseline_regression(&cfg);
    free(cfg.recs);
    return rc;
}
