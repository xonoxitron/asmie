/*
 * ASMIE - Assembly Inference Engine
 * benchmarks/bench_asmie.c - Hardware Microkernel & End-to-End LLM Benchmarks
 *
 * Benchmarks `portable-c99` vs host SIMD/ASM tiers (1T & Multi-Thread):
 *   0. Live Physical Hardware Roofline Calibration (Out-of-L3 STREAM Triad & Peak FMA)
 *   1. GEMV microkernels: F32, Q8_0, Q4_0, Q4_K, Q6_K, TQ1_58 T-MAC LUT (GFLOP/s, GB/s, % DRAM)
 *   2. Fused Gate+Up SwiGLU vs Unfused 2xGEMV+SwiGLU (F32, Q4_0, TQ1_58)
 *   3. Tiled Prefill GEMM (F32, Q8_0, Q4_0; GFLOP/s & % Peak FMA)
 *   4. Fused rmsnorm_quant_q8_0 vs unfused rmsnorm_f32 + quantize_row_q8_0
 *   5. Online-tiled FlashAttention (F32 vs I8 KV cache, hd=128, kv_len=2048)
 *   6. 2026 Frontier Suite: FWHT (AVX2 vs Portable), OCP MXFP4 GEMV (% DRAM),
 *      TurboQuant 3-bit KV (10.24x compression & cosine), Gated DeltaNet O(1),
 *      Radix Prefix Snapshot TTFT, and N-Gram Lossless Speculative Decoding
 *   7. End-to-End Synthetic LLM Throughput (Micro, 15M, 110M, 1B, 3B, 7B)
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

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER))
#  include <immintrin.h>
#  define BENCH_HAVE_X86_IMM 1
#elif defined(__aarch64__) && defined(__ARM_NEON)
#  include <arm_neon.h>
#  define BENCH_HAVE_A64_NEON 1
#endif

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

typedef struct bench_roofline_s {
    double dram_1t_gbps;
    double dram_mt_gbps;
    double fma_1t_gflops;
    double fma_mt_gflops;
} bench_roofline_t;

typedef struct bench_record_s {
    char          name[64];
    char          category[32];
    char          isa[32];
    uint32_t      threads;
    char          unit[16];
    double        aux_value;
    char          aux_unit[16];
    double        roofline_pct;
    char          roofline_kind[16];
    int           higher_is_better;
    int           has_hash;
    uint32_t      output_hash;
    bench_stats_t stats;
} bench_record_t;

typedef struct bench_cfg_s {
    int              json_mode;
    int              quick_mode;
    uint32_t         n_runs;
    const char      *baseline_path;
    double           max_reg_pct;
    bench_roofline_t roof;
    bench_record_t  *recs;
    size_t           n_recs;
    size_t           cap_recs;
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

static uint32_t fnv1a_hash_f32(const float *v, size_t n) {
    uint32_t h = UINT32_C(2166136261);
    for (size_t i = 0U; i < n; i++) {
        int32_t q = isfinite(v[i]) ? (int32_t)floorf(v[i] * 1000.0f + 0.5f) : INT32_C(0x7F800000);
        uint32_t u = (uint32_t)q;
        h ^= (u & 0xFFU);         h *= UINT32_C(16777619);
        h ^= ((u >> 8) & 0xFFU);  h *= UINT32_C(16777619);
        h ^= ((u >> 16) & 0xFFU); h *= UINT32_C(16777619);
        h ^= ((u >> 24) & 0xFFU); h *= UINT32_C(16777619);
    }
    return h;
}

static uint32_t fnv1a_hash_i32(const int32_t *v, size_t n) {
    uint32_t h = UINT32_C(2166136261);
    for (size_t i = 0U; i < n; i++) {
        uint32_t u = (uint32_t)v[i];
        h ^= (u & 0xFFU);         h *= UINT32_C(16777619);
        h ^= ((u >> 8) & 0xFFU);  h *= UINT32_C(16777619);
        h ^= ((u >> 16) & 0xFFU); h *= UINT32_C(16777619);
        h ^= ((u >> 24) & 0xFFU); h *= UINT32_C(16777619);
    }
    return h;
}

static void record_metric_full(bench_cfg_t *cfg, const char *name, const char *category,
                               const char *isa, uint32_t threads, const char *unit,
                               int higher_is_better,
                               double aux_value, const char *aux_unit,
                               double roofline_pct, const char *roofline_kind,
                               int has_hash, uint32_t output_hash,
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
    r->threads          = threads;
    snprintf(r->unit, sizeof(r->unit), "%s", unit);
    r->aux_value        = aux_value;
    snprintf(r->aux_unit, sizeof(r->aux_unit), "%s", aux_unit ? aux_unit : "");
    r->roofline_pct     = roofline_pct;
    snprintf(r->roofline_kind, sizeof(r->roofline_kind), "%s", roofline_kind ? roofline_kind : "");
    r->higher_is_better = higher_is_better;
    r->has_hash         = has_hash;
    r->output_hash      = output_hash;
    r->stats            = *st;
}

static void record_metric_roof(bench_cfg_t *cfg, const char *name, const char *category,
                               const char *isa, uint32_t threads, const char *unit,
                               double aux_value, const char *aux_unit,
                               double roofline_pct, const char *roofline_kind,
                               const bench_stats_t *st) {
    record_metric_full(cfg, name, category, isa, threads, unit, 1,
                       aux_value, aux_unit, roofline_pct, roofline_kind,
                       0, 0U, st);
}

static void record_metric(bench_cfg_t *cfg, const char *name, const char *category,
                          const char *isa, uint32_t threads, const char *unit,
                          double aux_value, const char *aux_unit,
                          const bench_stats_t *st) {
    record_metric_roof(cfg, name, category, isa, threads, unit,
                       aux_value, aux_unit, 0.0, NULL, st);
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
    printf("  \"roofline\": {\n");
    printf("    \"stream_triad_1t_gbps\": %.4f,\n", cfg->roof.dram_1t_gbps);
    printf("    \"stream_triad_mt_gbps\": %.4f,\n", cfg->roof.dram_mt_gbps);
    printf("    \"peak_fma_1t_gflops\": %.4f,\n", cfg->roof.fma_1t_gflops);
    printf("    \"peak_fma_mt_gflops\": %.4f\n", cfg->roof.fma_mt_gflops);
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
               "\"ci95_low\": %.4f, \"ci95_high\": %.4f, \"higher_is_better\": %s",
               r->stats.cold, r->stats.median, r->stats.p95,
               r->stats.ci95_low, r->stats.ci95_high,
               r->higher_is_better ? "true" : "false");
        if (r->aux_unit[0] != '\0') {
            printf(", \"aux_value\": %.4f, \"aux_unit\": ", r->aux_value);
            print_json_escaped(r->aux_unit);
        }
        if (r->roofline_pct > 0.0 && r->roofline_kind[0] != '\0') {
            printf(", \"roofline_pct\": %.2f, \"roofline_kind\": ", r->roofline_pct);
            print_json_escaped(r->roofline_kind);
        }
        if (r->has_hash) {
            printf(", \"output_hash\": \"0x%08x\"", r->output_hash);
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
        case GK_F32:      j->kops->gemv_f32(y_ptr, (const float *)(const void *)w_ptr, (const float *)j->x, m_slice, j->k); break;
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
 * 0. Live Physical Hardware Roofline Calibration (STREAM Triad + Peak FMA)
 * ============================================================================ */

typedef struct stream_job_s {
    double       *a;
    const double *b;
    const double *c;
    double        scalar;
} stream_job_t;

static void stream_triad_worker(uint32_t tid, uint32_t nt, size_t start, size_t end, void *u) {
    (void)tid; (void)nt;
    stream_job_t *j = (stream_job_t *)u;
    double *a       = j->a;
    const double *b = j->b;
    const double *c = j->c;
    const double s  = j->scalar;
    for (size_t i = start; i < end; i++) {
        a[i] = b[i] + s * c[i];
    }
}

#if defined(BENCH_HAVE_X86_IMM) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static float fma_roof_avx2(uint64_t iters) {
    __m256 a0 = _mm256_set1_ps(1.0001f), a1 = _mm256_set1_ps(1.0002f);
    __m256 a2 = _mm256_set1_ps(1.0003f), a3 = _mm256_set1_ps(1.0004f);
    __m256 a4 = _mm256_set1_ps(1.0005f), a5 = _mm256_set1_ps(1.0006f);
    __m256 a6 = _mm256_set1_ps(1.0007f), a7 = _mm256_set1_ps(1.0008f);
    __m256 a8 = _mm256_set1_ps(1.0009f), a9 = _mm256_set1_ps(1.0010f);
    __m256 b  = _mm256_set1_ps(0.999999f);
    __m256 c  = _mm256_set1_ps(0.000001f);
    for (uint64_t i = 0U; i < iters; i++) {
        a0 = _mm256_fmadd_ps(a0, b, c); a1 = _mm256_fmadd_ps(a1, b, c);
        a2 = _mm256_fmadd_ps(a2, b, c); a3 = _mm256_fmadd_ps(a3, b, c);
        a4 = _mm256_fmadd_ps(a4, b, c); a5 = _mm256_fmadd_ps(a5, b, c);
        a6 = _mm256_fmadd_ps(a6, b, c); a7 = _mm256_fmadd_ps(a7, b, c);
        a8 = _mm256_fmadd_ps(a8, b, c); a9 = _mm256_fmadd_ps(a9, b, c);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
                             _mm256_add_ps(_mm256_add_ps(a4, a5),
                                           _mm256_add_ps(_mm256_add_ps(a6, a7), _mm256_add_ps(a8, a9))));
    float tmp[8];
    _mm256_storeu_ps(tmp, s);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}
#elif defined(BENCH_HAVE_X86_IMM) && defined(_MSC_VER) && defined(__AVX2__)
static float fma_roof_avx2(uint64_t iters) {
    __m256 a0 = _mm256_set1_ps(1.0001f), a1 = _mm256_set1_ps(1.0002f);
    __m256 a2 = _mm256_set1_ps(1.0003f), a3 = _mm256_set1_ps(1.0004f);
    __m256 a4 = _mm256_set1_ps(1.0005f), a5 = _mm256_set1_ps(1.0006f);
    __m256 a6 = _mm256_set1_ps(1.0007f), a7 = _mm256_set1_ps(1.0008f);
    __m256 a8 = _mm256_set1_ps(1.0009f), a9 = _mm256_set1_ps(1.0010f);
    __m256 b  = _mm256_set1_ps(0.999999f);
    __m256 c  = _mm256_set1_ps(0.000001f);
    for (uint64_t i = 0U; i < iters; i++) {
        a0 = _mm256_fmadd_ps(a0, b, c); a1 = _mm256_fmadd_ps(a1, b, c);
        a2 = _mm256_fmadd_ps(a2, b, c); a3 = _mm256_fmadd_ps(a3, b, c);
        a4 = _mm256_fmadd_ps(a4, b, c); a5 = _mm256_fmadd_ps(a5, b, c);
        a6 = _mm256_fmadd_ps(a6, b, c); a7 = _mm256_fmadd_ps(a7, b, c);
        a8 = _mm256_fmadd_ps(a8, b, c); a9 = _mm256_fmadd_ps(a9, b, c);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)),
                             _mm256_add_ps(_mm256_add_ps(a4, a5),
                                           _mm256_add_ps(_mm256_add_ps(a6, a7), _mm256_add_ps(a8, a9))));
    float tmp[8];
    _mm256_storeu_ps(tmp, s);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}
#endif

#if defined(BENCH_HAVE_A64_NEON)
static float fma_roof_neon(uint64_t iters) {
    float32x4_t a0 = vdupq_n_f32(1.0001f), a1 = vdupq_n_f32(1.0002f);
    float32x4_t a2 = vdupq_n_f32(1.0003f), a3 = vdupq_n_f32(1.0004f);
    float32x4_t a4 = vdupq_n_f32(1.0005f), a5 = vdupq_n_f32(1.0006f);
    float32x4_t a6 = vdupq_n_f32(1.0007f), a7 = vdupq_n_f32(1.0008f);
    float32x4_t a8 = vdupq_n_f32(1.0009f), a9 = vdupq_n_f32(1.0010f);
    float32x4_t b  = vdupq_n_f32(0.999999f);
    float32x4_t c  = vdupq_n_f32(0.000001f);
    for (uint64_t i = 0U; i < iters; i++) {
        a0 = vfmaq_f32(c, a0, b); a1 = vfmaq_f32(c, a1, b);
        a2 = vfmaq_f32(c, a2, b); a3 = vfmaq_f32(c, a3, b);
        a4 = vfmaq_f32(c, a4, b); a5 = vfmaq_f32(c, a5, b);
        a6 = vfmaq_f32(c, a6, b); a7 = vfmaq_f32(c, a7, b);
        a8 = vfmaq_f32(c, a8, b); a9 = vfmaq_f32(c, a9, b);
    }
    float32x4_t s = vaddq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)),
                              vaddq_f32(vaddq_f32(a4, a5), vaddq_f32(vaddq_f32(a6, a7), vaddq_f32(a8, a9))));
    return vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 1) + vgetq_lane_f32(s, 2) + vgetq_lane_f32(s, 3);
}
#endif

static float fma_roof_scalar(uint64_t iters) {
    float a0 = 1.0001f, a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
    float a4 = 1.0005f, a5 = 1.0006f, a6 = 1.0007f, a7 = 1.0008f;
    const float b = 0.999999f, c = 0.000001f;
    for (uint64_t i = 0U; i < iters; i++) {
        a0 = a0 * b + c; a1 = a1 * b + c; a2 = a2 * b + c; a3 = a3 * b + c;
        a4 = a4 * b + c; a5 = a5 * b + c; a6 = a6 * b + c; a7 = a7 * b + c;
    }
    return a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

typedef struct fma_job_s {
    uint64_t iters;
    int      mode; /* 2=avx2, 1=neon, 0=scalar */
    float    sinks[64];
} fma_job_t;

static void fma_roof_worker(uint32_t tid, uint32_t nt, size_t start, size_t end, void *u) {
    (void)nt;
    fma_job_t *j = (fma_job_t *)u;
    float acc = 0.0f;
    for (size_t s = start; s < end; s++) {
#if defined(BENCH_HAVE_X86_IMM) && (defined(__GNUC__) || defined(__clang__) || (defined(_MSC_VER) && defined(__AVX2__)))
        if (j->mode == 2) {
            acc += fma_roof_avx2(j->iters);
            continue;
        }
#endif
#if defined(BENCH_HAVE_A64_NEON)
        if (j->mode == 1) {
            acc += fma_roof_neon(j->iters);
            continue;
        }
#endif
        acc += fma_roof_scalar(j->iters);
    }
    if (tid < 64U) j->sinks[tid] = acc;
}

static void run_roofline_calibration(bench_cfg_t *cfg, const asmie_cpu_info_t *cpu,
                                     uint32_t mt_threads) {
    uint32_t runs = (cfg->n_runs > BENCH_MAX_RUNS) ? BENCH_MAX_RUNS :
                    ((cfg->n_runs < 1U) ? 1U : cfg->n_runs);

    if (!cfg->json_mode) {
        printf("\n=== 0. Live Physical Hardware Roofline Calibration (runs=%u) ===\n", runs);
        printf("%-28s | %-15s | %5s | %12s | %19s\n",
               "Roofline Probe", "Method", "Thrds", "Measured", "95% CI");
        printf("-----------------------------+-----------------+-------+--------------+--------------------\n");
    }

    asmie_threadpool_t *tp = (mt_threads > 1U) ? asmie_threadpool_create(mt_threads) : NULL;

    /* 0a. Out-of-L3 STREAM Triad (3 arrays x 24 MiB = 72 MiB > L3; 36 MiB in --quick) */
    {
        const size_t N = cfg->quick_mode ? 1500000U : 3000000U;
        double *a = (double *)alloc_aligned(64, N * sizeof(double));
        double *b = (double *)alloc_aligned(64, N * sizeof(double));
        double *c = (double *)alloc_aligned(64, N * sizeof(double));
        for (size_t i = 0U; i < N; i++) {
            a[i] = 1.0; b[i] = 2.0; c[i] = 3.0;
        }
        const double bytes1 = 3.0 * (double)N * (double)sizeof(double);
        stream_job_t sj;
        sj.a = a; sj.b = b; sj.c = c; sj.scalar = 1.5;

        for (int use_mt = 0; use_mt <= ((tp != NULL) ? 1 : 0); use_mt++) {
            uint32_t th = use_mt ? mt_threads : 1U;
            asmie_threadpool_t *cur_tp = use_mt ? tp : NULL;

            uint64_t tc = asmie_time_ns();
            asmie_parallel_for(cur_tp, N, 4096U, stream_triad_worker, &sj);
            double cold_bw = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;

            const int iters = cfg->quick_mode ? 3 : 6;
            double warm_bw[BENCH_MAX_RUNS];
            for (uint32_t r = 0U; r < runs; r++) {
                uint64_t t0 = asmie_time_ns();
                for (int it = 0; it < iters; it++) {
                    asmie_parallel_for(cur_tp, N, 4096U, stream_triad_worker, &sj);
                }
                double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                warm_bw[r] = (bytes1 * (double)iters / sec) * 1e-9;
            }
            bench_stats_t st;
            compute_bench_stats(cold_bw, warm_bw, runs, &st);
            if (!use_mt) cfg->roof.dram_1t_gbps = st.median;
            else         cfg->roof.dram_mt_gbps = st.median;

            record_metric(cfg, "stream_triad_dram", "roofline", "physical-hw", th,
                          "GB/s", (double)(3U * N * sizeof(double)) / (1024.0 * 1024.0), "MiB", &st);
            if (!cfg->json_mode) {
                char slabel[40];
                snprintf(slabel, sizeof(slabel), "STREAM Triad DRAM (%u MiB)",
                         (unsigned)((3U * N * sizeof(double)) / (1024U * 1024U)));
                printf("%-28s | %-15s | %4uT | %7.2f GB/s | [%7.2f, %7.2f]\n",
                       slabel, "out-of-L3", th,
                       st.median, st.ci95_low, st.ci95_high);
            }
        }
        if (tp == NULL) cfg->roof.dram_mt_gbps = cfg->roof.dram_1t_gbps;
        asmie_test_aligned_free(a);
        asmie_test_aligned_free(b);
        asmie_test_aligned_free(c);
    }

    /* 0b. Register-Only Peak FMA FP32 Compute Ceiling (1T & MT) */
    {
        int mode = 0;
        const char *mlab = "scalar-fma";
        double flops_per_iter = 16.0;
#if defined(BENCH_HAVE_X86_IMM) && (defined(__GNUC__) || defined(__clang__) || (defined(_MSC_VER) && defined(__AVX2__)))
        const uint64_t need = ASMIE_ISA_X86_AVX2 | ASMIE_ISA_X86_FMA;
        if ((cpu->isa_flags & need) == need) {
            mode = 2;
            mlab = "avx2-fma-10acc";
            flops_per_iter = 160.0;
        }
#elif defined(BENCH_HAVE_A64_NEON)
        (void)cpu;
        mode = 1;
        mlab = "neon-fma-10acc";
        flops_per_iter = 80.0;
#else
        (void)cpu;
#endif
        const uint64_t iters = cfg->quick_mode ? UINT64_C(2000000) : UINT64_C(6000000);
        fma_job_t fj;
        memset(&fj, 0, sizeof(fj));
        fj.iters = iters;
        fj.mode  = mode;

        for (int use_mt = 0; use_mt <= ((tp != NULL) ? 1 : 0); use_mt++) {
            uint32_t th = use_mt ? mt_threads : 1U;
            asmie_threadpool_t *cur_tp = use_mt ? tp : NULL;
            double total_flops = flops_per_iter * (double)iters * (double)th;

            uint64_t tc = asmie_time_ns();
            asmie_parallel_for(cur_tp, (size_t)th, 1U, fma_roof_worker, &fj);
            double cold_gf = (total_flops / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;

            double warm_gf[BENCH_MAX_RUNS];
            for (uint32_t r = 0U; r < runs; r++) {
                uint64_t t0 = asmie_time_ns();
                asmie_parallel_for(cur_tp, (size_t)th, 1U, fma_roof_worker, &fj);
                double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                warm_gf[r] = (total_flops / sec) * 1e-9;
            }
            bench_stats_t st;
            compute_bench_stats(cold_gf, warm_gf, runs, &st);
            if (!use_mt) cfg->roof.fma_1t_gflops = st.median;
            else         cfg->roof.fma_mt_gflops = st.median;

            record_metric(cfg, "peak_fma_fp32", "roofline", mlab, th,
                          "GFLOP/s", 0.0, NULL, &st);
            if (!cfg->json_mode) {
                printf("%-28s | %-15s | %4uT | %6.1f GF/s  | [%7.1f, %7.1f]\n",
                       "Peak FMA FP32 Ceiling", mlab, th,
                       st.median, st.ci95_low, st.ci95_high);
            }
        }
        if (tp == NULL) cfg->roof.fma_mt_gflops = cfg->roof.fma_1t_gflops;
    }

    if (tp != NULL) asmie_threadpool_destroy(tp);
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
        printf("%-22s | %-15s | %5s | %9s | %9s | %7s | %18s\n",
               "Kernel", "ISA Tier", "Thrds", "GFLOP/s", "Eff GB/s", "% DRAM", "95% CI (GF/s)");
        printf("-----------------------+-----------------+-------+-----------+-----------+---------+-------------------\n");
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
            double rpct = (cfg->roof.dram_1t_gbps > 0.0) ? (100.0 * gbps / cfg->roof.dram_1t_gbps) : 0.0;
            record_metric_roof(cfg, cases[ci].name, "gemv", tiers[ti].label, 1U,
                               "GFLOP/s", gbps, "GB/s", rpct, "dram", &st);
            if (!cfg->json_mode) {
                printf("%-22s | %-15s | %4uT | %9.2f | %9.2f | %6.1f%% | [%7.2f, %7.2f]\n",
                       cases[ci].name, tiers[ti].label, 1U, st.median, gbps, rpct,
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
            double rpct = (cfg->roof.dram_mt_gbps > 0.0) ? (100.0 * gbps / cfg->roof.dram_mt_gbps) : 0.0;
            record_metric_roof(cfg, cases[ci].name, "gemv", tiers[n_tiers - 1U].label, mt_threads,
                               "GFLOP/s", gbps, "GB/s", rpct, "dram", &st);
            if (!cfg->json_mode) {
                printf("%-22s | %-15s | %4uT | %9.2f | %9.2f | %6.1f%% | [%7.2f, %7.2f]\n",
                       cases[ci].name, tiers[n_tiers - 1U].label, mt_threads, st.median, gbps, rpct,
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
            printf("%-24s | %-15s | %5s | %10s | %9s | %7s\n",
                   "Kernel", "ISA Tier", "Thrds", "GFLOP/s", "ms/call", "% FMA");
            printf("-------------------------+-----------------+-------+------------+-----------+--------\n");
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
                    double fpct = (cfg->roof.fma_1t_gflops > 0.0) ? (100.0 * st.median / cfg->roof.fma_1t_gflops) : 0.0;
                    record_metric_roof(cfg, gcases[ci].name, "gemm", tiers[ti].label, 1U,
                                       "GFLOP/s", ms, "ms", fpct, "compute", &st);
                    if (!cfg->json_mode) {
                        printf("%-24s | %-15s | %4uT | %10.2f | %9.3f | %6.1f%%\n",
                               gcases[ci].name, tiers[ti].label, 1U, st.median, ms, fpct);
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
                    double fpct = (cfg->roof.fma_mt_gflops > 0.0) ? (100.0 * st.median / cfg->roof.fma_mt_gflops) : 0.0;
                    record_metric_roof(cfg, gcases[ci].name, "gemm", tiers[n_tiers - 1U].label, mt_threads,
                                       "GFLOP/s", ms, "ms", fpct, "compute", &st);
                    if (!cfg->json_mode) {
                        printf("%-24s | %-15s | %4uT | %10.2f | %9.3f | %6.1f%%\n",
                               gcases[ci].name, tiers[n_tiers - 1U].label, mt_threads, st.median, ms, fpct);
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
 * 1c. Synthetic Model Builder (Shared by Frontier & E2E LLM Benchmarks)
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
    } else if (dt == ASMIE_DTYPE_MXFP4) {
        size_t rb = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, K);
        size_t bytes = (size_t)M * rb;
        uint8_t *p = (uint8_t *)bm_alloc(bm, bytes);
        float *row_tmp = (float *)alloc_aligned(64, (size_t)K * sizeof(float));
        for (uint32_t i = 0; i < K; i++) row_tmp[i] = ((i & 3U) == 0U) ? -0.02f : 0.015f;
        asmie_quantize_row_mxfp4(p, row_tmp, K);
        for (uint32_t r = 1U; r < M; r++) memcpy(p + (size_t)r * rb, p, rb);
        asmie_test_aligned_free(row_tmp);
        t.nb[0] = sizeof(asmie_block_mxfp4_t); t.nb[1] = rb; t.data = p; t.io_bytes = bytes;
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

static void bm_build_synth_llama(bench_model_t *bm, asmie_dtype_t wdt,
                                 uint32_t n_layers, uint32_t H, uint32_t FFN,
                                 uint32_t nh, uint32_t nkvh, uint32_t vocab,
                                 uint32_t max_seq) {
    memset(bm, 0, sizeof(*bm));
    asmie_model_config_t *c = &bm->model.cfg;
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

    bm->model.tok_emb    = bm_make_2d(bm, ASMIE_DTYPE_F32, vocab, H);
    bm->model.out_norm_w = bm_make_1d(bm, H);
    bm->model.lm_head    = bm_make_2d(bm, wdt, vocab, H);
    bm->model.layers     = (asmie_layer_weights_t *)bm_alloc(bm, n_layers * sizeof(asmie_layer_weights_t));

    for (uint32_t l = 0; l < n_layers; l++) {
        asmie_layer_weights_t *lw = &bm->model.layers[l];
        lw->type        = ASMIE_LAYER_DENSE_ATTN;
        lw->attn_norm_w = bm_make_1d(bm, H);
        lw->ffn_norm_w  = bm_make_1d(bm, H);
        lw->wq          = bm_make_2d(bm, wdt, nh * c->head_dim, H);
        lw->wk          = bm_make_2d(bm, wdt, nkvh * c->head_dim, H);
        lw->wv          = bm_make_2d(bm, wdt, nkvh * c->head_dim, H);
        lw->wo          = bm_make_2d(bm, wdt, H, nh * c->head_dim);
        lw->w_gate      = bm_make_2d(bm, wdt, FFN, H);
        lw->w_up        = bm_make_2d(bm, wdt, FFN, H);
        lw->w_down      = bm_make_2d(bm, wdt, H, FFN);
    }
    bm->model.tokenizer.eos_id = -1;
}

/* ============================================================================
 * 1d. 2026 Frontier Suite (FWHT, MXFP4, TurboQuant, DeltaNet, Prefix, N-Gram)
 * ============================================================================ */

static void bench_portable_fwht_f32(float *x, uint32_t n, uint64_t seed) {
    if (seed != 0U) {
        for (uint32_t i = 0U; i < n; i++) {
            uint64_t z = seed + (uint64_t)i * UINT64_C(0x9E3779B97F4A7C15);
            z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
            if (((z ^ (z >> 31)) & 1U) != 0U) x[i] = -x[i];
        }
    }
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
    if (seed != 0U) {
        for (uint32_t i = 0U; i < n; i++) {
            uint64_t z = seed + (uint64_t)i * UINT64_C(0x9E3779B97F4A7C15);
            z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
            x[i] *= (((z ^ (z >> 31)) & 1U) != 0U) ? -inv : inv;
        }
    } else {
        for (uint32_t i = 0U; i < n; i++) x[i] *= inv;
    }
}

static void bench_portable_deltanet_f32(float *out, float *state,
                                        const float *q, const float *k,
                                        const float *v, const float *gate,
                                        float alpha, float beta,
                                        uint32_t dk, uint32_t dv) {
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
        if (gate != NULL) {
            float g = gate[j];
            out[j] = acc * (g / (1.0f + expf(-g)));
        } else {
            out[j] = acc;
        }
    }
}

typedef struct mt_mxfp4_job_s {
    float         *y;
    const uint8_t *w;
    const float   *x;
    size_t         k;
    size_t         row_bytes;
} mt_mxfp4_job_t;

static void mt_mxfp4_worker(uint32_t tid, uint32_t nt, size_t start, size_t end, void *u) {
    (void)tid; (void)nt;
    mt_mxfp4_job_t *j = (mt_mxfp4_job_t *)u;
    size_t m_slice = end - start;
    if (m_slice == 0U) return;
    asmie_gemv_mxfp4_f32(j->y + start, j->w + start * j->row_bytes, j->x, m_slice, j->k);
}

typedef struct bench_spec_sink_s {
    int32_t  tokens[64];
    uint32_t count;
} bench_spec_sink_t;

static int bench_spec_cb(int32_t tok_id, const char *piece, size_t piece_len, void *u) {
    (void)piece; (void)piece_len;
    bench_spec_sink_t *s = (bench_spec_sink_t *)u;
    if (s->count < 64U) s->tokens[s->count++] = tok_id;
    return 0;
}

static void run_frontier_benchmarks(bench_cfg_t *cfg, const isa_tier_t *best_tier,
                                    uint32_t mt_threads) {
    const char *fisa = asmie_frontier_backend_name();
    uint32_t runs = (cfg->n_runs > BENCH_MAX_RUNS) ? BENCH_MAX_RUNS :
                    ((cfg->n_runs < 1U) ? 1U : cfg->n_runs);

    if (!cfg->json_mode) {
        printf("\n=== 4b. 2026 Frontier Suite (Backend: %s, runs=%u) ===\n",
               fisa, runs);
        printf("%-26s | %-21s | %5s | %10s | %15s\n",
               "Frontier Kernel", "Backend", "Thrds", "Primary", "Detail / Roof");
        printf("---------------------------+-----------------------+-------+------------+-----------------\n");
    }

    /* 1. Orthonormal FWHT (d=64, 128, 256: AVX2 vs Portable, ns & GB/s) */
    {
        static const uint32_t fwht_ds[3] = {64U, 128U, 256U};
        for (size_t di = 0; di < 3U; di++) {
            uint32_t d = fwht_ds[di];
            if (cfg->quick_mode && d != 128U) continue;
            double log2_d = (d == 64U) ? 6.0 : ((d == 128U) ? 7.0 : 8.0);
            double flops1 = (double)d * log2_d;
            double bytes1 = 2.0 * (double)d * (double)sizeof(float);
            float *vec = (float *)alloc_aligned(64, (size_t)d * sizeof(float));
            for (uint32_t i = 0; i < d; i++) vec[i] = rng_f32(-1.0f, 1.0f);

            const int iters = (d <= 128U) ? 20000 : 10000;
            double warm_p[BENCH_MAX_RUNS], warm_a[BENCH_MAX_RUNS];
            bench_stats_t sp, sa;

            if (!cfg->quick_mode) {
                uint64_t tc = asmie_time_ns();
                bench_portable_fwht_f32(vec, d, 0U);
                double cold_p = (flops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        bench_portable_fwht_f32(vec, d, 0U);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_p[r] = (flops1 * (double)iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_p, warm_p, runs, &sp);
                double ns_p = (flops1 / (sp.median * 1e9)) * 1e9;
                double bw_p = (bytes1 / (ns_p * 1e-9)) * 1e-9;
                char mname[64];
                snprintf(mname, sizeof(mname), "fwht_f32_d%u", d);
                record_metric(cfg, mname, "frontier", "portable-c99", 1U, "GFLOP/s", ns_p, "ns", &sp);
                if (!cfg->json_mode) {
                    printf("%-26s | %-21s | %4uT | %7.2f GF | %5.0f ns %5.1fGB/s\n",
                           mname, "portable-c99", 1U, sp.median, ns_p, bw_p);
                }
            }

            {
                uint64_t tc = asmie_time_ns();
                (void)asmie_fwht_f32(vec, d, 0U);
                double cold_a = (flops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        (void)asmie_fwht_f32(vec, d, 0U);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_a[r] = (flops1 * (double)iters / sec) * 1e-9;
                }
                compute_bench_stats(cold_a, warm_a, runs, &sa);
                double ns_a = (flops1 / (sa.median * 1e9)) * 1e9;
                double bw_a = (bytes1 / (ns_a * 1e-9)) * 1e-9;
                char mname[64];
                snprintf(mname, sizeof(mname), "fwht_f32_d%u", d);
                record_metric(cfg, mname, "frontier", fisa, 1U, "GFLOP/s", ns_a, "ns", &sa);
                if (!cfg->json_mode) {
                    printf("%-26s | %-21s | %4uT | %7.2f GF | %5.0f ns %5.1fGB/s\n",
                           mname, fisa, 1U, sa.median, ns_a, bw_a);
                }
            }
            asmie_test_aligned_free(vec);
        }
    }

    /* 2. OCP MXFP4 GEMV (4096x4096 / 1024x1024 quick, 1T & MT, % DRAM Roofline) */
    {
        const size_t M = cfg->quick_mode ? 1024U : 4096U;
        const size_t K = cfg->quick_mode ? 1024U : 4096U;
        size_t rb = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, K);
        uint8_t *w_mx = (uint8_t *)alloc_aligned(64, M * rb);
        float   *x_f  = (float *)alloc_aligned(64, K * sizeof(float));
        float   *y_f  = (float *)alloc_aligned(64, M * sizeof(float));
        float   *tmp  = (float *)alloc_aligned(64, K * sizeof(float));
        for (size_t i = 0; i < K; i++) {
            x_f[i] = rng_f32(-1.0f, 1.0f);
            tmp[i] = rng_f32(-0.5f, 0.5f);
        }
        asmie_quantize_row_mxfp4(w_mx, tmp, K);
        for (size_t r = 1U; r < M; r++) {
            memcpy(w_mx + r * rb, w_mx, rb);
        }
        asmie_test_aligned_free(tmp);

        const double flops1 = 2.0 * (double)M * (double)K;
        const double bytes1 = (double)(M * rb + M * sizeof(float));
        asmie_threadpool_t *tp = (mt_threads > 1U) ? asmie_threadpool_create(mt_threads) : NULL;

        for (int use_mt = 0; use_mt <= ((tp != NULL) ? 1 : 0); use_mt++) {
            uint32_t th = use_mt ? mt_threads : 1U;
            asmie_threadpool_t *cur_tp = use_mt ? tp : NULL;
            mt_mxfp4_job_t job;
            job.y = y_f; job.w = w_mx; job.x = x_f; job.k = K; job.row_bytes = rb;

            uint64_t tc = asmie_time_ns();
            asmie_parallel_for(cur_tp, M, 16U, mt_mxfp4_worker, &job);
            uint64_t dt_cold = asmie_time_ns() - tc;
            if (dt_cold == 0U) dt_cold = 1000U;
            double cold_gf = (flops1 / ((double)dt_cold * 1e-9)) * 1e-9;

            asmie_parallel_for(cur_tp, M, 16U, mt_mxfp4_worker, &job);
            uint64_t t1 = asmie_time_ns();
            asmie_parallel_for(cur_tp, M, 16U, mt_mxfp4_worker, &job);
            uint64_t dt1 = asmie_time_ns() - t1;
            if (dt1 == 0U) dt1 = 1000U;
            uint64_t target_ns = cfg->quick_mode ? UINT64_C(6000000) : UINT64_C(20000000);
            uint64_t iters = target_ns / dt1;
            if (iters < 2U) iters = 2U;
            if (iters > 120U) iters = 120U;

            double warm_gf[BENCH_MAX_RUNS];
            double warm_bw[BENCH_MAX_RUNS];
            memset(warm_gf, 0, sizeof(warm_gf));
            memset(warm_bw, 0, sizeof(warm_bw));
            for (uint32_t r = 0U; r < runs; r++) {
                uint64_t t0 = asmie_time_ns();
                for (uint64_t it = 0U; it < iters; it++) {
                    asmie_parallel_for(cur_tp, M, 16U, mt_mxfp4_worker, &job);
                }
                double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                warm_gf[r] = (flops1 * (double)iters / sec) * 1e-9;
                warm_bw[r] = (bytes1 * (double)iters / sec) * 1e-9;
            }
            bench_stats_t st;
            compute_bench_stats(cold_gf, warm_gf, runs, &st);
            qsort(warm_bw, runs, sizeof(double), cmp_double_asc);
            double gbps = sorted_quantile(warm_bw, runs, 0.50);
            double denom = use_mt ? cfg->roof.dram_mt_gbps : cfg->roof.dram_1t_gbps;
            double rpct = (denom > 0.0) ? (100.0 * gbps / denom) : 0.0;
            record_metric_roof(cfg, "gemv_mxfp4_f32", "frontier", fisa, th,
                               "GFLOP/s", gbps, "GB/s", rpct, "dram", &st);
            if (!cfg->json_mode) {
                printf("%-26s | %-21s | %4uT | %7.2f GF | %5.1fGB/s %5.1f%%\n",
                       "gemv_mxfp4_f32", fisa, th, st.median, gbps, rpct);
            }
        }
        if (tp != NULL) asmie_threadpool_destroy(tp);
        asmie_test_aligned_free(w_mx);
        asmie_test_aligned_free(x_f);
        asmie_test_aligned_free(y_f);
    }

    /* 3. ICLR 2026 TurboQuant 3-Bit KV-Cache (hd=128, kv=2048 & 8192: 10.24x RAM, cosine, us vs F32/I8) */
    {
        static const uint32_t kvlens[2] = {2048U, 8192U};
        size_t n_kv = cfg->quick_mode ? 1U : 2U;
        const uint32_t HD = 128U;
        uint32_t pb = asmie_turboquant_packed_bytes(HD);
        double ram_ratio = (double)(HD * sizeof(float)) / (double)pb;

        for (size_t ki = 0; ki < n_kv; ki++) {
            uint32_t KVLEN = kvlens[ki];
            float   *q    = (float *)alloc_aligned(64, (size_t)HD * sizeof(float));
            float   *qr   = (float *)alloc_aligned(64, (size_t)HD * sizeof(float));
            float   *kf   = (float *)alloc_aligned(64, (size_t)KVLEN * HD * sizeof(float));
            float   *vf   = (float *)alloc_aligned(64, (size_t)KVLEN * HD * sizeof(float));
            int8_t  *ki8  = (int8_t *)alloc_aligned(64, (size_t)KVLEN * HD);
            int8_t  *vi8  = (int8_t *)alloc_aligned(64, (size_t)KVLEN * HD);
            float   *ks   = (float *)alloc_aligned(64, (size_t)KVLEN * sizeof(float));
            float   *vs   = (float *)alloc_aligned(64, (size_t)KVLEN * sizeof(float));
            uint8_t *kp   = (uint8_t *)alloc_aligned(64, (size_t)KVLEN * pb);
            float   *out_f = (float *)alloc_aligned(64, (size_t)HD * sizeof(float));
            float   *scr   = (float *)alloc_aligned(64, (size_t)(HD + 64U) * sizeof(float));
            float   *krot  = (float *)alloc_aligned(64, (size_t)HD * sizeof(float));

            for (uint32_t i = 0; i < HD; i++) q[i] = rng_f32(-0.8f, 0.8f);
            memcpy(qr, q, (size_t)HD * sizeof(float));
            (void)asmie_fwht_f32(qr, HD, UINT64_C(0x9E3779B97F4A7C15));

            for (uint32_t t = 0; t < KVLEN; t++) {
                float *kt = kf + (size_t)t * HD;
                float *vt = vf + (size_t)t * HD;
                float amax_k = 1e-6f, amax_v = 1e-6f;
                for (uint32_t i = 0; i < HD; i++) {
                    float mult = (i == 0U || i == 19U) ? 6.0f : 1.0f;
                    kt[i] = rng_f32(-0.5f, 0.5f) * mult;
                    vt[i] = rng_f32(-0.5f, 0.5f);
                    if (fabsf(kt[i]) > amax_k) amax_k = fabsf(kt[i]);
                    if (fabsf(vt[i]) > amax_v) amax_v = fabsf(vt[i]);
                }
                ks[t] = amax_k / 127.0f;
                vs[t] = amax_v / 127.0f;
                for (uint32_t i = 0; i < HD; i++) {
                    ki8[(size_t)t * HD + i] = (int8_t)(kt[i] / ks[t]);
                    vi8[(size_t)t * HD + i] = (int8_t)(vt[i] / vs[t]);
                }
                memcpy(krot, kt, (size_t)HD * sizeof(float));
                (void)asmie_fwht_f32(krot, HD, UINT64_C(0x9E3779B97F4A7C15));
                (void)asmie_turboquant_pack_3bit(kp + (size_t)t * pb, krot, HD);
            }

            /* Measure score cosine fidelity vs exact FP32 <q, k_t> over 256 positions */
            double s_dot = 0.0, s_na = 0.0, s_nb = 0.0;
            uint32_t n_chk = (KVLEN < 256U) ? KVLEN : 256U;
            for (uint32_t t = 0; t < n_chk; t++) {
                double exact = 0.0;
                const float *kt = kf + (size_t)t * HD;
                for (uint32_t i = 0; i < HD; i++) exact += (double)q[i] * (double)kt[i];
                double approx = (double)asmie_turboquant_dot_3bit(qr, kp + (size_t)t * pb, HD);
                s_dot += exact * approx;
                s_na  += exact * exact;
                s_nb  += approx * approx;
            }
            double cos_fid = (s_na > 0.0 && s_nb > 0.0) ? (s_dot / sqrt(s_na * s_nb)) : 0.0;

            const double flops1 = 2.0 * (double)KVLEN * (double)HD;
            const int iters = (KVLEN <= 2048U) ? (cfg->quick_mode ? 30 : 80) : 25;
            volatile float sink = 0.0f;
            uint64_t tc = asmie_time_ns();
            float acc0 = 0.0f;
            for (uint32_t t = 0; t < KVLEN; t++) {
                acc0 += asmie_turboquant_dot_3bit(qr, kp + (size_t)t * pb, HD);
            }
            sink = acc0;
            double cold_gf = (flops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;

            double warm_gf[BENCH_MAX_RUNS];
            for (uint32_t r = 0U; r < runs; r++) {
                uint64_t t0 = asmie_time_ns();
                float acc = 0.0f;
                for (int it = 0; it < iters; it++) {
                    for (uint32_t t = 0; t < KVLEN; t++) {
                        acc += asmie_turboquant_dot_3bit(qr, kp + (size_t)t * pb, HD);
                    }
                }
                sink = acc;
                double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                warm_gf[r] = (flops1 * (double)iters / sec) * 1e-9;
            }
            (void)sink;
            bench_stats_t st;
            compute_bench_stats(cold_gf, warm_gf, runs, &st);
            double us_tq = (flops1 / (st.median * 1e9)) * 1e6;

            /* Also time F32 & I8 full flash_attn at same KVLEN in full mode for direct latency comparison */
            double us_f32 = 0.0, us_i8 = 0.0;
            if (!cfg->quick_mode && best_tier != NULL) {
                for (int is_i8 = 0; is_i8 <= 1; is_i8++) {
                    asmie_attn_params_t ap;
                    memset(&ap, 0, sizeof(ap));
                    ap.k_cache         = is_i8 ? (const void *)ki8 : (const void *)kf;
                    ap.v_cache         = is_i8 ? (const void *)vi8 : (const void *)vf;
                    ap.k_scales        = is_i8 ? ks : NULL;
                    ap.v_scales        = is_i8 ? vs : NULL;
                    ap.scratch         = scr;
                    ap.kv_len          = KVLEN;
                    ap.head_dim        = HD;
                    ap.v_head_dim      = HD;
                    ap.kv_stride_bytes = is_i8 ? HD : (HD * (uint32_t)sizeof(float));
                    ap.kv_dtype        = is_i8 ? ASMIE_DTYPE_I8 : ASMIE_DTYPE_F32;
                    ap.scale           = 1.0f / sqrtf((float)HD);
                    best_tier->kops.flash_attn_head_f32(out_f, q, &ap);
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        best_tier->kops.flash_attn_head_f32(out_f, q, &ap);
                    }
                    double us = ((double)(asmie_time_ns() - t0 + 1U) / (double)iters) * 1e-3;
                    if (is_i8) us_i8 = us;
                    else       us_f32 = us;
                }
            }

            char mname[64];
            if (KVLEN == 2048U) snprintf(mname, sizeof(mname), "turboquant_dot_3bit");
            else                snprintf(mname, sizeof(mname), "turboquant_dot_3bit_kv%u", KVLEN);
            record_metric(cfg, mname, "frontier", fisa, 1U, "GFLOP/s", us_tq, "us", &st);
            if (!cfg->json_mode) {
                printf("%-26s | %-21s | %4uT | %7.2f GF | %6.1fus %.2fx\n",
                       mname, fisa, 1U, st.median, us_tq, ram_ratio);
                if (!cfg->quick_mode) {
                    printf("    [TurboQuant kv=%u: %.2fx RAM (%uB vs %zuB), score_cos=%.4f, "
                           "tq_dot=%.1fus vs attn(F32=%.1fus, I8=%.1fus)]\n",
                           KVLEN, ram_ratio, pb, (size_t)(HD * sizeof(float)), cos_fid,
                           us_tq, us_f32, us_i8);
                }
            }
            asmie_test_aligned_free(q);    asmie_test_aligned_free(qr);
            asmie_test_aligned_free(kf);   asmie_test_aligned_free(vf);
            asmie_test_aligned_free(ki8);  asmie_test_aligned_free(vi8);
            asmie_test_aligned_free(ks);   asmie_test_aligned_free(vs);
            asmie_test_aligned_free(kp);   asmie_test_aligned_free(out_f);
            asmie_test_aligned_free(scr);  asmie_test_aligned_free(krot);
        }
    }

    /* 4. Qwen3-Next Gated DeltaNet (64x64 + 128x128: AVX2 vs Portable, O(1) RAM) */
    {
        static const uint32_t dn_ds[2] = {64U, 128U};
        size_t n_dn = cfg->quick_mode ? 1U : 2U;
        for (size_t di = 0; di < n_dn; di++) {
            uint32_t D = dn_ds[di];
            float *state = (float *)alloc_aligned(64, (size_t)D * D * sizeof(float));
            float *q     = (float *)alloc_aligned(64, (size_t)D * sizeof(float));
            float *k     = (float *)alloc_aligned(64, (size_t)D * sizeof(float));
            float *v     = (float *)alloc_aligned(64, (size_t)D * sizeof(float));
            float *gate  = (float *)alloc_aligned(64, (size_t)D * sizeof(float));
            float *out   = (float *)alloc_aligned(64, (size_t)D * sizeof(float));
            for (uint32_t i = 0; i < D; i++) {
                q[i] = rng_f32(-0.1f, 0.1f); k[i] = rng_f32(-0.1f, 0.1f);
                v[i] = rng_f32(-0.5f, 0.5f); gate[i] = rng_f32(-1.0f, 1.0f);
            }
            const double flops1 = 7.0 * (double)D * (double)D;
            const int iters = (D == 64U) ? (cfg->quick_mode ? 1000 : 4000) : 1500;
            char mname[64];
            if (D == 128U) snprintf(mname, sizeof(mname), "deltanet_step_f32");
            else           snprintf(mname, sizeof(mname), "deltanet_step_f32_d%u", D);

            if (!cfg->quick_mode) {
                memset(state, 0, (size_t)D * D * sizeof(float));
                uint64_t tc = asmie_time_ns();
                bench_portable_deltanet_f32(out, state, q, k, v, gate, 0.95f, 0.25f, D, D);
                double cold_p = (flops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                double warm_p[BENCH_MAX_RUNS];
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        bench_portable_deltanet_f32(out, state, q, k, v, gate, 0.95f, 0.25f, D, D);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_p[r] = (flops1 * (double)iters / sec) * 1e-9;
                }
                bench_stats_t sp;
                compute_bench_stats(cold_p, warm_p, runs, &sp);
                double us_p = (flops1 / (sp.median * 1e9)) * 1e6;
                record_metric(cfg, mname, "frontier", "portable-c99", 1U, "GFLOP/s", us_p, "us", &sp);
                if (!cfg->json_mode) {
                    printf("%-26s | %-21s | %4uT | %7.2f GF | %6.2fus O(1)%uKB\n",
                           mname, "portable-c99", 1U, sp.median, us_p, (D * D * 4U) / 1024U);
                }
            }

            {
                memset(state, 0, (size_t)D * D * sizeof(float));
                uint64_t tc = asmie_time_ns();
                (void)asmie_deltanet_step_f32(out, state, q, k, v, gate, 0.95f, 0.25f, D, D);
                double cold_a = (flops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                double warm_a[BENCH_MAX_RUNS];
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < iters; it++) {
                        (void)asmie_deltanet_step_f32(out, state, q, k, v, gate, 0.95f, 0.25f, D, D);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    warm_a[r] = (flops1 * (double)iters / sec) * 1e-9;
                }
                bench_stats_t sa;
                compute_bench_stats(cold_a, warm_a, runs, &sa);
                double us_a = (flops1 / (sa.median * 1e9)) * 1e6;
                record_metric(cfg, mname, "frontier", fisa, 1U, "GFLOP/s", us_a, "us", &sa);
                if (!cfg->json_mode) {
                    printf("%-26s | %-21s | %4uT | %7.2f GF | %6.2fus O(1)%uKB\n",
                           mname, fisa, 1U, sa.median, us_a, (D * D * 4U) / 1024U);
                }
            }
            asmie_test_aligned_free(state); asmie_test_aligned_free(q);
            asmie_test_aligned_free(k);     asmie_test_aligned_free(v);
            asmie_test_aligned_free(gate);  asmie_test_aligned_free(out);
        }
    }

    /* 5. Radix Prefix KV Snapshot Reuse (128-tok shared prefix TTFT speedup + 0.0e+00 parity) */
    {
        const uint32_t PRE_LEN = cfg->quick_mode ? 64U : 128U;
        const uint32_t SUF_LEN = 16U;
        bench_model_t bm;
        bm_build_synth_llama(&bm, ASMIE_DTYPE_Q4_0, 4U, 128U, 256U, 4U, 2U, 256U, PRE_LEN + SUF_LEN + 16U);

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len      = PRE_LEN + SUF_LEN + 16U;
        cp.max_batch_tokens = 16U;
        cp.n_threads        = 1U;
        cp.kv_dtype         = ASMIE_DTYPE_I8;
        asmie_ctx_t *ctx = NULL;
        if (asmie_ctx_create(&ctx, &bm.model, &cp) == ASMIE_OK) {
            int32_t all_toks[144];
            for (uint32_t i = 0; i < PRE_LEN + SUF_LEN; i++) all_toks[i] = (int32_t)((i * 7U + 3U) % 256U);
            float *lg = NULL;
            float ref_lg[256];

            /* Build snapshot once at PRE_LEN */
            for (uint32_t p = 0; p < PRE_LEN; p += 16U) {
                (void)asmie_eval_batch(ctx, all_toks + p, 16U, p, &lg);
            }
            size_t snap_sz = asmie_ctx_prefix_size(ctx);
            uint8_t *snap  = (uint8_t *)alloc_aligned(64, snap_sz);
            size_t wr = 0U;
            (void)asmie_ctx_prefix_save(ctx, snap, snap_sz, &wr);
            (void)asmie_eval_batch(ctx, all_toks + PRE_LEN, SUF_LEN, PRE_LEN, &lg);
            memcpy(ref_lg, lg, sizeof(ref_lg));

            double warm_sp[BENCH_MAX_RUNS];
            double cold_ms_sum = 0.0, hit_ms_sum = 0.0;
            float max_drift = 0.0f;
            for (uint32_t r = 0U; r < runs; r++) {
                /* Cold TTFT: evaluate full prefix + suffix */
                asmie_ctx_reset_kv(ctx);
                uint64_t t0 = asmie_time_ns();
                for (uint32_t p = 0; p < PRE_LEN + SUF_LEN; p += 16U) {
                    (void)asmie_eval_batch(ctx, all_toks + p, 16U, p, &lg);
                }
                uint64_t dt_cold = asmie_time_ns() - t0 + 1U;

                /* Cached TTFT: restore ASPX snapshot + evaluate suffix only */
                asmie_ctx_reset_kv(ctx);
                uint64_t t1 = asmie_time_ns();
                (void)asmie_ctx_prefix_restore(ctx, snap, wr);
                (void)asmie_eval_batch(ctx, all_toks + PRE_LEN, SUF_LEN, PRE_LEN, &lg);
                uint64_t dt_hit = asmie_time_ns() - t1 + 1U;

                for (uint32_t v = 0; v < 256U; v++) {
                    float d = fabsf(lg[v] - ref_lg[v]);
                    if (d > max_drift) max_drift = d;
                }
                warm_sp[r] = (double)dt_cold / (double)dt_hit;
                cold_ms_sum += (double)dt_cold * 1e-6;
                hit_ms_sum  += (double)dt_hit * 1e-6;
            }
            bench_stats_t st;
            compute_bench_stats(warm_sp[0], warm_sp, runs, &st);
            record_metric(cfg, "radix_prefix_ttft_speedup", "frontier", fisa, 1U,
                          "x", hit_ms_sum / (double)runs, "ms", &st);
            if (!cfg->json_mode) {
                char plabel[40];
                snprintf(plabel, sizeof(plabel), "radix_prefix_ttft (%u+%u)", PRE_LEN, SUF_LEN);
                printf("%-26s | %-21s | %4uT | %7.2fx   | %.2fms->%.2fms\n",
                       plabel, fisa, 1U, st.median,
                       cold_ms_sum / (double)runs, hit_ms_sum / (double)runs);
                printf("    [Radix ASPX %zu B: bit-exact drift=%.1e]\n", wr, (double)max_drift);
            }
            asmie_test_aligned_free(snap);
            asmie_ctx_destroy(ctx);
        }
        bm_free(&bm);
    }

    /* 6. Training-Free N-Gram Speculative Decoding (speedup, acceptance & bit-exact parity) */
    {
        const uint32_t SL   = cfg->quick_mode ? 4U : 6U;
        const uint32_t SH   = cfg->quick_mode ? 128U : 256U;
        const uint32_t SFFN = cfg->quick_mode ? 256U : 768U;
        const uint32_t SNH  = cfg->quick_mode ? 4U : 8U;
        const uint32_t SGEN = cfg->quick_mode ? 24U : 32U;
        bench_model_t bm;
        bm_build_synth_llama(&bm, ASMIE_DTYPE_Q4_0, SL, SH, SFFN, SNH, 2U, 64U, 128U);
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 128U; cp.max_batch_tokens = 16U; cp.n_threads = 1U;
        cp.kv_dtype = ASMIE_DTYPE_I8;
        asmie_ctx_t *ctx = NULL;
        if (asmie_ctx_create(&ctx, &bm.model, &cp) == ASMIE_OK) {
            asmie_gen_params_t gp = asmie_gen_default_params();
            gp.max_new_tokens = SGEN; gp.stop_token_id = -1; gp.sampler.temperature = 0.0f;
            int32_t seed_p[8] = {1, 2, 3, 4, 1, 2, 3, 4};
            int32_t base_out[64];
            uint32_t n_base = 0U;
            (void)asmie_generate_tokens(ctx, seed_p, 8U, &gp, base_out, &n_base);

            /* Construct realistic copy/edit prompt containing repeating prior span */
            int32_t prompt[32];
            for (uint32_t i = 0; i < 8U; i++) prompt[i] = seed_p[i];
            for (uint32_t i = 0; i < 16U; i++) prompt[8U + i] = base_out[i % n_base];
            for (uint32_t i = 0; i < 8U; i++) prompt[24U + i] = seed_p[i];

            asmie_ctx_reset_kv(ctx);
            int32_t ref_toks[64];
            uint32_t n_ref = 0U;
            (void)asmie_generate_tokens(ctx, prompt, 32U, &gp, ref_toks, &n_ref);

            double warm_sp[BENCH_MAX_RUNS];
            double base_tps = 0.0, spec_tps = 0.0;
            uint64_t drafted = 0U, accepted = 0U;
            int exact_ok = 1;
            for (uint32_t r = 0U; r < runs; r++) {
                asmie_ctx_reset_kv(ctx);
                uint64_t t0 = asmie_time_ns();
                (void)asmie_generate_tokens(ctx, prompt, 32U, &gp, base_out, &n_base);
                uint64_t dt_base = asmie_time_ns() - t0 + 1U;

                asmie_ctx_reset_kv(ctx);
                bench_spec_sink_t sink;
                memset(&sink, 0, sizeof(sink));
                asmie_spec_stats_t sstat;
                memset(&sstat, 0, sizeof(sstat));
                uint64_t t1 = asmie_time_ns();
                (void)asmie_generate_speculative_ngram(ctx, prompt, 32U, SGEN, 2U, 5U,
                                                       &gp.sampler, bench_spec_cb, &sink, &sstat);
                uint64_t dt_spec = asmie_time_ns() - t1 + 1U;

                if (sink.count != n_ref || memcmp(sink.tokens, ref_toks, (size_t)n_ref * sizeof(int32_t)) != 0) {
                    exact_ok = 0;
                }
                drafted = sstat.total_drafted;
                accepted = sstat.total_accepted;
                warm_sp[r] = (double)dt_base / (double)dt_spec;
                base_tps = (double)n_base / ((double)dt_base * 1e-9);
                spec_tps = (double)sink.count / ((double)dt_spec * 1e-9);
            }
            bench_stats_t st;
            compute_bench_stats(warm_sp[0], warm_sp, runs, &st);
            double acc_pct = (drafted > 0U) ? (100.0 * (double)accepted / (double)drafted) : 0.0;
            record_metric(cfg, "spec_ngram_speedup", "frontier", fisa, 1U,
                          "x", acc_pct, "pct", &st);
            if (!cfg->json_mode) {
                printf("%-26s | %-21s | %4uT | %7.2fx   | acc=%.0f%% %s\n",
                       "spec_ngram_lossless", fisa, 1U, st.median, acc_pct,
                       exact_ok ? "EXACT" : "DIFF");
                printf("    [N-gram spec: base=%.0f t/s -> spec=%.0f t/s, drafted=%llu accepted=%llu]\n",
                       base_tps, spec_tps, (unsigned long long)drafted, (unsigned long long)accepted);
            }
            asmie_ctx_destroy(ctx);
        }
        bm_free(&bm);
    }
}

/* ============================================================================
 * 1c. v0.5.0 Acceleration Suite (Repacked GEMV, M=5/Q4_K/MXFP4 GEMM, FA-2,
 *     151K Tokenizer, 151K Bitset Grammar, 151K Sampler, Radix, Tree Spec, Adaptive TQ)
 * ============================================================================ */

static void run_v5_accel_benchmarks(bench_cfg_t *cfg, const isa_tier_t *best,
                                    uint32_t mt_threads) {
    const char *v5isa = asmie_accel_backend_name();
    if (!v5isa || v5isa[0] == '\0') v5isa = best->label;
    uint32_t runs = cfg->n_runs;
    if (runs > BENCH_MAX_RUNS) runs = BENCH_MAX_RUNS;

    if (!cfg->json_mode) {
        printf("\n=== 4b. v0.5.0 Acceleration Suite (Repack, Tiled GEMM, FA-2, 151K Tok/Grammar/Sampler, Radix, Tree Spec) ===\n");
        printf("%-28s | %-19s |  Thr  |   Median   | Notes / Hash\n", "Benchmark", "ISA Tier");
        printf("-----------------------------+---------------------+-------+------------+------------------------\n");
    }

    asmie_kops_t kops;
    asmie_kernels_init(&kops, best->override_mask);

    /* 1. Weight-Repacked GEMV (Q4_0_R8 & Q4_K_R4) */
    {
        const size_t M = cfg->quick_mode ? 1024U : 4096U;
        const size_t K = cfg->quick_mode ? 1024U : 4096U;
        float *x_f32 = (float *)alloc_aligned(64U, K * sizeof(float));
        float *y_out = (float *)alloc_aligned(64U, M * sizeof(float));
        for (size_t i = 0U; i < K; i++) x_f32[i] = rng_f32(-1.0f, 1.0f);

        size_t rb_q8  = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, K);
        size_t rb_q8k = (K / ASMIE_QK_K) * sizeof(asmie_block_q8_k_t);
        uint8_t *x_q8  = (uint8_t *)alloc_aligned(64U, rb_q8);
        uint8_t *x_q8k = (uint8_t *)alloc_aligned(64U, rb_q8k);
        kops.quantize_row_q8_0(x_q8, x_f32, K);
        kops.quantize_row_q8_k(x_q8k, x_f32, K);

        struct {
            const char           *name;
            asmie_dtype_t         dt;
            asmie_repack_layout_t lay;
            const void           *xq;
        } rcases[2] = {
            {"gemv_q4_0_r8_repacked", ASMIE_DTYPE_Q4_0, ASMIE_REPACK_Q4_0_R8, x_q8},
            {"gemv_q4_k_r4_repacked", ASMIE_DTYPE_Q4_K, ASMIE_REPACK_Q4_K_R4, x_q8k}
        };

        for (int ci = 0; ci < 2; ci++) {
            size_t rb = asmie_dtype_row_bytes(rcases[ci].dt, K);
            uint8_t *w_raw = (uint8_t *)alloc_aligned(64U, M * rb);
            for (size_t i = 0U; i < M * rb; i += 16U) w_raw[i] = 0x3AU;
            size_t req = asmie_repack_bytes_required(rcases[ci].dt, M, K, rcases[ci].lay);
            uint8_t *w_rep = (uint8_t *)alloc_aligned(64U, req);
            uint64_t tr0 = asmie_time_ns();
            (void)asmie_repack_weights(w_rep, req, w_raw, rcases[ci].dt, M, K, rcases[ci].lay);
            double repack_ms = (double)(asmie_time_ns() - tr0 + 1U) * 1e-6;

            double flops1 = 2.0 * (double)M * (double)K;
            uint64_t tc = asmie_time_ns();
            (void)asmie_gemv_repacked(y_out, w_rep, rcases[ci].xq, M, K, rcases[ci].lay);
            double cold_gf = (flops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
            uint32_t ohash = fnv1a_hash_f32(y_out, M);

            uint64_t t1 = asmie_time_ns();
            (void)asmie_gemv_repacked(y_out, w_rep, rcases[ci].xq, M, K, rcases[ci].lay);
            uint64_t dt1 = asmie_time_ns() - t1 + 1U;
            uint64_t iters = UINT64_C(20000000) / dt1;
            if (iters < 2U) iters = 2U;
            if (iters > 64U) iters = 64U;

            double warm[BENCH_MAX_RUNS];
            for (uint32_t r = 0U; r < runs; r++) {
                uint64_t t0 = asmie_time_ns();
                for (uint64_t it = 0U; it < iters; it++) {
                    (void)asmie_gemv_repacked(y_out, w_rep, rcases[ci].xq, M, K, rcases[ci].lay);
                }
                double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                warm[r] = (flops1 * (double)iters / sec) * 1e-9;
            }
            bench_stats_t st;
            compute_bench_stats(cold_gf, warm, runs, &st);
            double gbps = (st.median * 1e9 / flops1) * (double)req * 1e-9;
            double rpct = (cfg->roof.dram_1t_gbps > 0.0) ? (100.0 * gbps / cfg->roof.dram_1t_gbps) : 0.0;
            record_metric_full(cfg, rcases[ci].name, "repack_gemv", v5isa, 1U, "GFLOP/s", 1,
                               gbps, "GB/s", rpct, "dram", 1, ohash, &st);
            if (!cfg->json_mode) {
                printf("%-28s | %-19s | %4uT | %7.2f GF | %.1f GB/s repack=%.2fms #0x%08x\n",
                       rcases[ci].name, v5isa, 1U, st.median, gbps, repack_ms, ohash);
            }
            asmie_test_aligned_free(w_rep);
            asmie_test_aligned_free(w_raw);
        }
        asmie_test_aligned_free(x_q8k);
        asmie_test_aligned_free(x_q8);
        asmie_test_aligned_free(y_out);
        asmie_test_aligned_free(x_f32);
    }

    /* 2. M=5 Q4_0 Cliff Check & New Tiled Prefill GEMMs (Q4_K x Q8_K, MXFP4) */
    {
        const uint32_t GN = cfg->quick_mode ? 512U : 1024U;
        const uint32_t GK = cfg->quick_mode ? 512U : 1024U;
        const uint32_t M5 = 5U;
        const uint32_t M64 = cfg->quick_mode ? 16U : 64U;

        /* 2a. gemm_q4_0_m5 */
        size_t rb_q8 = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, GK);
        size_t rb_q4 = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_0, GK);
        uint8_t *a_q8 = (uint8_t *)alloc_aligned(64U, (size_t)M5 * rb_q8);
        uint8_t *b_q4 = (uint8_t *)alloc_aligned(64U, (size_t)GN * rb_q4);
        float   *c_m5 = (float *)alloc_aligned(64U, (size_t)M5 * GN * sizeof(float));
        memset(a_q8, 7, (size_t)M5 * rb_q8);
        memset(b_q4, 0x5A, (size_t)GN * rb_q4);
        asmie_gemm_params_t gp5;
        memset(&gp5, 0, sizeof(gp5));
        gp5.m = M5; gp5.n = GN; gp5.k = GK;
        gp5.lda_bytes = (uint32_t)rb_q8; gp5.ldb_bytes = (uint32_t)rb_q4;
        gp5.ldc_bytes = (uint32_t)(GN * sizeof(float));
        double fl5 = 2.0 * (double)M5 * (double)GN * (double)GK;
        uint64_t tc5 = asmie_time_ns();
        kops.gemm_tiled_q4_0_q8_0(c_m5, a_q8, b_q4, &gp5);
        double cold5 = (fl5 / ((double)(asmie_time_ns() - tc5 + 1U) * 1e-9)) * 1e-9;
        uint32_t h5 = fnv1a_hash_f32(c_m5, (size_t)M5 * GN);
        double warm5[BENCH_MAX_RUNS];
        int it5 = cfg->quick_mode ? 4 : 16;
        for (uint32_t r = 0U; r < runs; r++) {
            uint64_t t0 = asmie_time_ns();
            for (int it = 0; it < it5; it++) kops.gemm_tiled_q4_0_q8_0(c_m5, a_q8, b_q4, &gp5);
            double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
            warm5[r] = (fl5 * (double)it5 / sec) * 1e-9;
        }
        bench_stats_t st5;
        compute_bench_stats(cold5, warm5, runs, &st5);
        record_metric_full(cfg, "gemm_q4_0_m5", "gemm_msweep", best->label, 1U, "GFLOP/s", 1,
                           0.0, NULL, 0.0, NULL, 1, h5, &st5);
        if (!cfg->json_mode) {
            printf("%-28s | %-19s | %4uT | %7.2f GF | 5x%ux%u #0x%08x\n",
                   "gemm_q4_0_m5", best->label, 1U, st5.median, GN, GK, h5);
        }
        asmie_test_aligned_free(c_m5);
        asmie_test_aligned_free(b_q4);
        asmie_test_aligned_free(a_q8);

        /* 2b. gemm_tiled_q4_k_q8_k */
        size_t rb_q8k = (GK / ASMIE_QK_K) * sizeof(asmie_block_q8_k_t);
        size_t rb_q4k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_K, GK);
        uint8_t *a_q8k = (uint8_t *)alloc_aligned(64U, (size_t)M64 * rb_q8k);
        uint8_t *b_q4k = (uint8_t *)alloc_aligned(64U, (size_t)GN * rb_q4k);
        float   *c_64  = (float *)alloc_aligned(64U, (size_t)M64 * GN * sizeof(float));
        asmie_gemm_params_t gp4k;
        memset(&gp4k, 0, sizeof(gp4k));
        gp4k.m = M64; gp4k.n = GN; gp4k.k = GK;
        gp4k.lda_bytes = (uint32_t)rb_q8k; gp4k.ldb_bytes = (uint32_t)rb_q4k;
        gp4k.ldc_bytes = (uint32_t)(GN * sizeof(float));
        double fl64 = 2.0 * (double)M64 * (double)GN * (double)GK;
        uint64_t tc4k = asmie_time_ns();
        (void)asmie_gemm_tiled_q4_k_q8_k(c_64, a_q8k, b_q4k, &gp4k);
        double cold4k = (fl64 / ((double)(asmie_time_ns() - tc4k + 1U) * 1e-9)) * 1e-9;
        uint32_t h4k = fnv1a_hash_f32(c_64, (size_t)M64 * GN);
        double warm4k[BENCH_MAX_RUNS];
        for (uint32_t r = 0U; r < runs; r++) {
            uint64_t t0 = asmie_time_ns();
            (void)asmie_gemm_tiled_q4_k_q8_k(c_64, a_q8k, b_q4k, &gp4k);
            double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
            warm4k[r] = (fl64 / sec) * 1e-9;
        }
        bench_stats_t st4k;
        compute_bench_stats(cold4k, warm4k, runs, &st4k);
        record_metric_full(cfg, "gemm_tiled_q4_k_q8_k", "gemm", v5isa, 1U, "GFLOP/s", 1,
                           0.0, NULL, 0.0, NULL, 1, h4k, &st4k);
        if (!cfg->json_mode) {
            printf("%-28s | %-19s | %4uT | %7.2f GF | %ux%ux%u #0x%08x\n",
                   "gemm_tiled_q4_k_q8_k", v5isa, 1U, st4k.median, M64, GN, GK, h4k);
        }
        asmie_test_aligned_free(b_q4k);
        asmie_test_aligned_free(a_q8k);

        /* 2c. gemm_tiled_mxfp4_f32 */
        size_t rb_mx = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, GK);
        float   *a_f32 = (float *)alloc_aligned(64U, (size_t)M64 * GK * sizeof(float));
        uint8_t *b_mx  = (uint8_t *)alloc_aligned(64U, (size_t)GN * rb_mx);
        for (size_t i = 0U; i < (size_t)M64 * GK; i++) a_f32[i] = 0.25f;
        for (uint32_t n = 0U; n < GN; n++) asmie_quantize_row_mxfp4(b_mx + (size_t)n * rb_mx, a_f32, GK);
        asmie_gemm_params_t gpmx;
        memset(&gpmx, 0, sizeof(gpmx));
        gpmx.m = M64; gpmx.n = GN; gpmx.k = GK;
        gpmx.lda_bytes = (uint32_t)(GK * sizeof(float));
        gpmx.ldb_bytes = (uint32_t)rb_mx;
        gpmx.ldc_bytes = (uint32_t)(GN * sizeof(float));
        uint64_t tcmx = asmie_time_ns();
        (void)asmie_gemm_tiled_mxfp4_f32(c_64, a_f32, b_mx, &gpmx);
        double coldmx = (fl64 / ((double)(asmie_time_ns() - tcmx + 1U) * 1e-9)) * 1e-9;
        uint32_t hmx = fnv1a_hash_f32(c_64, (size_t)M64 * GN);
        double warmmx[BENCH_MAX_RUNS];
        for (uint32_t r = 0U; r < runs; r++) {
            uint64_t t0 = asmie_time_ns();
            (void)asmie_gemm_tiled_mxfp4_f32(c_64, a_f32, b_mx, &gpmx);
            double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
            warmmx[r] = (fl64 / sec) * 1e-9;
        }
        bench_stats_t stmx;
        compute_bench_stats(coldmx, warmmx, runs, &stmx);
        record_metric_full(cfg, "gemm_tiled_mxfp4_f32", "gemm", v5isa, 1U, "GFLOP/s", 1,
                           0.0, NULL, 0.0, NULL, 1, hmx, &stmx);
        if (!cfg->json_mode) {
            printf("%-28s | %-19s | %4uT | %7.2f GF | %ux%ux%u #0x%08x\n",
                   "gemm_tiled_mxfp4_f32", v5isa, 1U, stmx.median, M64, GN, GK, hmx);
        }
        asmie_test_aligned_free(c_64);
        asmie_test_aligned_free(b_mx);
        asmie_test_aligned_free(a_f32);
    }

    /* 3. FlashAttention-2 GQA (4 Q heads sharing 1 KV head, hd=128) */
    {
        const uint32_t HD = 128U, NQ = 4U;
        const uint32_t KVL = cfg->quick_mode ? 512U : 2048U;
        float *q  = (float *)alloc_aligned(64U, (size_t)NQ * HD * sizeof(float));
        float *kc = (float *)alloc_aligned(64U, (size_t)KVL * HD * sizeof(float));
        float *vc = (float *)alloc_aligned(64U, (size_t)KVL * HD * sizeof(float));
        float *o  = (float *)alloc_aligned(64U, (size_t)NQ * HD * sizeof(float));
        for (size_t i = 0U; i < (size_t)NQ * HD; i++) q[i] = rng_f32(-0.5f, 0.5f);
        for (size_t i = 0U; i < (size_t)KVL * HD; i++) { kc[i] = rng_f32(-0.5f, 0.5f); vc[i] = rng_f32(-0.5f, 0.5f); }
        asmie_attn_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.k_cache = kc; ap.v_cache = vc; ap.kv_dtype = ASMIE_DTYPE_F32;
        ap.head_dim = HD; ap.v_head_dim = HD; ap.kv_len = KVL;
        ap.kv_stride_bytes = HD * sizeof(float);
        ap.scale = 1.0f / sqrtf((float)HD);
        asmie_fa2_params_t fa2;
        memset(&fa2, 0, sizeof(fa2));
        fa2.struct_size = (uint32_t)sizeof(fa2);
        fa2.n_q_heads = NQ;
        fa2.q_stride_floats = HD;

        uint64_t tc = asmie_time_ns();
        (void)asmie_flash_attn_v2_f32(o, q, &ap, &fa2);
        double cold_us = ((double)(asmie_time_ns() - tc + 1U) * 1e-3) / (double)NQ;
        uint32_t hfa = fnv1a_hash_f32(o, (size_t)NQ * HD);
        double warm_us[BENCH_MAX_RUNS];
        int itfa = cfg->quick_mode ? 4 : 16;
        for (uint32_t r = 0U; r < runs; r++) {
            uint64_t t0 = asmie_time_ns();
            for (int it = 0; it < itfa; it++) (void)asmie_flash_attn_v2_f32(o, q, &ap, &fa2);
            warm_us[r] = ((double)(asmie_time_ns() - t0 + 1U) * 1e-3) / ((double)itfa * (double)NQ);
        }
        bench_stats_t st;
        compute_bench_stats(cold_us, warm_us, runs, &st);
        record_metric_full(cfg, "flash_attn_v2_gqa", "attention", v5isa, 1U, "us/head", 0,
                           (double)KVL, "kv_len", 0.0, NULL, 1, hfa, &st);
        if (!cfg->json_mode) {
            printf("%-28s | %-19s | %4uT | %6.2f us/h | GQA=%u:1 kv=%u #0x%08x\n",
                   "flash_attn_v2_gqa", v5isa, 1U, st.median, NQ, KVL, hfa);
        }
        asmie_test_aligned_free(o);
        asmie_test_aligned_free(vc);
        asmie_test_aligned_free(kc);
        asmie_test_aligned_free(q);
    }

    /* 4. 151K-Vocab Indexed Tokenizer, Bitset Grammar & Extended Sampler */
    {
        const uint32_t V = cfg->quick_mode ? 4096U : 151936U;
        char *blob = (char *)malloc((size_t)V * 8U + 1024U);
        uint32_t *offs = (uint32_t *)calloc(V, sizeof(uint32_t));
        uint16_t *lens = (uint16_t *)calloc(V, sizeof(uint16_t));
        float *scores  = (float *)calloc(V, sizeof(float));
        if (blob && offs && lens && scores) {
            size_t pos = 0U;
            for (uint32_t b = 0U; b < 256U; b++) {
                offs[b] = (uint32_t)pos; lens[b] = 1U; scores[b] = -10.0f;
                blob[pos++] = (char)b;
            }
            for (uint32_t id = 256U; id < V; id++) {
                char tmp[16];
                int nw = snprintf(tmp, sizeof(tmp), "w%u", id);
                size_t l = (nw > 0) ? (size_t)nw : 1U;
                offs[id] = (uint32_t)pos; lens[id] = (uint16_t)l; scores[id] = -2.0f;
                memcpy(blob + pos, tmp, l); pos += l;
            }
            asmie_tokenizer_t tok;
            memset(&tok, 0, sizeof(tok));
            tok.type = ASMIE_TOK_BPE; tok.vocab_size = V;
            tok.bos_id = -1; tok.eos_id = 0; tok.pad_id = -1; tok.unk_id = 0;
            tok.string_blob = blob; tok.string_blob_bytes = (uint32_t)pos;
            tok.token_offsets = offs; tok.token_lens = lens; tok.token_scores = scores;

            char payload[512];
            const char *seed_str = "{\"engine\":\"ASMIE\",\"version\":\"0.5.0\",\"zero_malloc\":true} ";
            size_t sl = strlen(seed_str);
            size_t plen = cfg->quick_mode ? 128U : 512U;
            for (size_t i = 0U; i < plen; i++) payload[i] = seed_str[i % sl];

            /* 4a. Indexed Tokenizer + Batch Detokenize */
            asmie_tok_index_t *tidx = NULL;
            if (asmie_tok_index_create(&tidx, &tok) == ASMIE_OK && tidx != NULL) {
                int32_t ids[600];
                size_t n_ids = 0U;
                uint64_t tc = asmie_time_ns();
                (void)asmie_tokenize_indexed(tidx, payload, plen, ids, 600U, &n_ids, false);
                uint64_t dt_cold = asmie_time_ns() - tc + 1U;
                double cold_ms = (double)dt_cold * 1e-6;
                uint32_t htok = fnv1a_hash_i32(ids, n_ids);
                int it_t = (dt_cold > UINT64_C(50000000)) ? 1 : 20;
                double warm_ms[BENCH_MAX_RUNS];
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < it_t; it++) {
                        (void)asmie_tokenize_indexed(tidx, payload, plen, ids, 600U, &n_ids, false);
                    }
                    warm_ms[r] = ((double)(asmie_time_ns() - t0 + 1U) * 1e-6) / (double)it_t;
                }
                bench_stats_t st;
                compute_bench_stats(cold_ms, warm_ms, runs, &st);
                record_metric_full(cfg, "tokenize_151k_bpe_512b", "tokenizer", v5isa, 1U, "ms", 0,
                                   (double)V, "vocab", 0.0, NULL, 1, htok, &st);
                if (!cfg->json_mode) {
                    printf("%-28s | %-19s | %4uT | %7.3f ms | V=%u B=%zu #0x%08x\n",
                           "tokenize_151k_bpe_512b", v5isa, 1U, st.median, V, plen, htok);
                }

                /* Detokenize 1-token / batch average latency */
                char dbuf[1024];
                size_t dlen = 0U;
                uint64_t td0 = asmie_time_ns();
                (void)asmie_detokenize_batch(tidx, ids, n_ids, dbuf, sizeof(dbuf), &dlen);
                double cold_dus = ((double)(asmie_time_ns() - td0 + 1U) * 1e-3) / (double)(n_ids ? n_ids : 1U);
                double warm_dus[BENCH_MAX_RUNS];
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < 200; it++) {
                        (void)asmie_detokenize_batch(tidx, ids, n_ids, dbuf, sizeof(dbuf), &dlen);
                    }
                    warm_dus[r] = ((double)(asmie_time_ns() - t0 + 1U) * 1e-3) / (200.0 * (double)(n_ids ? n_ids : 1U));
                }
                compute_bench_stats(cold_dus, warm_dus, runs, &st);
                record_metric_full(cfg, "detokenize_151k_1tok", "tokenizer", v5isa, 1U, "us/tok", 0,
                                   (double)V, "vocab", 0.0, NULL, 0, 0U, &st);
                if (!cfg->json_mode) {
                    printf("%-28s | %-19s | %4uT | %6.3f us/t | V=%u\n",
                           "detokenize_151k_1tok", v5isa, 1U, st.median, V);
                }
                asmie_tok_index_destroy(tidx);
            }

            /* 4b. Precomputed Bitset Grammar Mask over V tokens */
            float *logits = (float *)alloc_aligned(64U, (size_t)V * sizeof(float));
            float *lcopy  = (float *)alloc_aligned(64U, (size_t)V * sizeof(float));
            for (uint32_t i = 0U; i < V; i++) logits[i] = rng_f32(-4.0f, 4.0f);

            asmie_grammar_cache_t *gcache = NULL;
            if (asmie_grammar_cache_create(&gcache, &tok, ASMIE_GRAMMAR_JSON, NULL, 0U) == ASMIE_OK && gcache) {
                asmie_grammar_t g;
                (void)asmie_grammar_init_json(&g);
                memcpy(lcopy, logits, (size_t)V * sizeof(float));
                uint64_t tg0 = asmie_time_ns();
                (void)asmie_grammar_filter_logits_fast(&g, gcache, lcopy, V);
                uint64_t dt_gc = asmie_time_ns() - tg0 + 1U;
                double cold_gms = (double)dt_gc * 1e-6;
                int it_g = (dt_gc > UINT64_C(5000000)) ? 2 : 50;
                double warm_gms[BENCH_MAX_RUNS];
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < it_g; it++) {
                        memcpy(lcopy, logits, (size_t)V * sizeof(float));
                        (void)asmie_grammar_filter_logits_fast(&g, gcache, lcopy, V);
                    }
                    warm_gms[r] = ((double)(asmie_time_ns() - t0 + 1U) * 1e-6) / (double)it_g;
                }
                bench_stats_t st;
                compute_bench_stats(cold_gms, warm_gms, runs, &st);
                record_metric_full(cfg, "grammar_151k_json_value", "grammar", v5isa, 1U, "ms/tok", 0,
                                   (double)V, "vocab", 0.0, NULL, 0, 0U, &st);
                if (!cfg->json_mode) {
                    printf("%-28s | %-19s | %4uT | %7.3f ms | V=%u bitset mask\n",
                           "grammar_151k_json_value", v5isa, 1U, st.median, V);
                }
                asmie_grammar_cache_destroy(gcache);
            }

            /* 4c. 151K Sampler (standard + v0.5 extended DRY/XTC/Top-NSigma) */
            {
                asmie_sampler_config_t sc = asmie_sampler_default_config();
                sc.temperature = 0.8f; sc.top_k = 40U; sc.top_p = 0.9f; sc.min_p = 0.05f;
                asmie_sampler_state_t sst;
                asmie_sampler_init(&sst, &sc, NULL);
                size_t scratch_sz = (size_t)V * 16U + 4096U;
                uint8_t *smem = (uint8_t *)alloc_aligned(64U, scratch_sz);
                asmie_arena_t sarena;
                asmie_arena_init(&sarena, smem, scratch_sz);

                memcpy(lcopy, logits, (size_t)V * sizeof(float));
                uint64_t ts0 = asmie_time_ns();
                (void)asmie_sampler_sample(&sst, lcopy, V, &sarena);
                double cold_sms = (double)(asmie_time_ns() - ts0 + 1U) * 1e-6;
                int it_s = cfg->quick_mode ? 10 : 10;
                double warm_sms[BENCH_MAX_RUNS];
                for (uint32_t r = 0U; r < runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    for (int it = 0; it < it_s; it++) {
                        memcpy(lcopy, logits, (size_t)V * sizeof(float));
                        asmie_arena_reset(&sarena);
                        (void)asmie_sampler_sample(&sst, lcopy, V, &sarena);
                    }
                    warm_sms[r] = ((double)(asmie_time_ns() - t0 + 1U) * 1e-6) / (double)it_s;
                }
                bench_stats_t st;
                compute_bench_stats(cold_sms, warm_sms, runs, &st);
                record_metric_full(cfg, "sampler_151k_full", "sampler", v5isa, 1U, "ms/tok", 0,
                                   (double)V, "vocab", 0.0, NULL, 0, 0U, &st);
                if (!cfg->json_mode) {
                    printf("%-28s | %-19s | %4uT | %7.3f ms | V=%u full sampler\n",
                           "sampler_151k_full", v5isa, 1U, st.median, V);
                }
                asmie_test_aligned_free(smem);
            }

            asmie_test_aligned_free(lcopy);
            asmie_test_aligned_free(logits);
        }
        free(scores); free(lens); free(offs); free(blob);
    }

    /* 5. Self-Speculative SAM & Tree Verification Speedup (Lossless!) */
    {
        const uint32_t SL   = cfg->quick_mode ? 4U : 6U;
        const uint32_t SH   = cfg->quick_mode ? 128U : 256U;
        const uint32_t SFFN = cfg->quick_mode ? 256U : 768U;
        const uint32_t SNH  = cfg->quick_mode ? 4U : 8U;
        const uint32_t SGEN = cfg->quick_mode ? 24U : 32U;
        bench_model_t bm;
        bm_build_synth_llama(&bm, ASMIE_DTYPE_Q4_0, SL, SH, SFFN, SNH, 2U, 64U, 128U);
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 128U; cp.max_batch_tokens = 24U; cp.n_threads = 1U;
        cp.kv_dtype = ASMIE_DTYPE_I8;
        asmie_ctx_t *ctx = NULL;
        if (asmie_ctx_create(&ctx, &bm.model, &cp) == ASMIE_OK) {
            asmie_gen_params_t gp = asmie_gen_default_params();
            gp.max_new_tokens = SGEN; gp.stop_token_id = -1; gp.sampler.temperature = 0.0f;
            int32_t seed_p[8] = {1, 2, 3, 4, 1, 2, 3, 4};
            int32_t base_out[64];
            uint32_t n_base = 0U;
            (void)asmie_generate_tokens(ctx, seed_p, 8U, &gp, base_out, &n_base);
            int32_t prompt[32];
            for (uint32_t i = 0; i < 8U; i++) prompt[i] = seed_p[i];
            for (uint32_t i = 0; i < 16U; i++) prompt[8U + i] = base_out[i % n_base];
            for (uint32_t i = 0; i < 8U; i++) prompt[24U + i] = seed_p[i];

            asmie_ctx_reset_kv(ctx);
            int32_t ref_toks[64];
            uint32_t n_ref = 0U;
            (void)asmie_generate_tokens(ctx, prompt, 32U, &gp, ref_toks, &n_ref);
            uint32_t hspec = fnv1a_hash_i32(ref_toks, n_ref);

            asmie_spec_tree_cfg_t tcfg = asmie_spec_tree_cfg_default();
            double warm_sp[BENCH_MAX_RUNS];
            int exact_ok = 1;
            uint64_t acc = 0U, drf = 0U;
            for (uint32_t r = 0U; r < runs; r++) {
                asmie_ctx_reset_kv(ctx);
                uint64_t t0 = asmie_time_ns();
                (void)asmie_generate_tokens(ctx, prompt, 32U, &gp, base_out, &n_base);
                uint64_t dt_base = asmie_time_ns() - t0 + 1U;

                asmie_ctx_reset_kv(ctx);
                bench_spec_sink_t sink;
                memset(&sink, 0, sizeof(sink));
                asmie_spec_stats_t sstat;
                memset(&sstat, 0, sizeof(sstat));
                uint64_t t1 = asmie_time_ns();
                (void)asmie_generate_speculative_tree(ctx, prompt, 32U, SGEN, &tcfg,
                                                      &gp.sampler, bench_spec_cb, &sink, &sstat);
                uint64_t dt_spec = asmie_time_ns() - t1 + 1U;
                if (sink.count != n_ref || memcmp(sink.tokens, ref_toks, (size_t)n_ref * sizeof(int32_t)) != 0) {
                    exact_ok = 0;
                }
                drf = sstat.total_drafted; acc = sstat.total_accepted;
                warm_sp[r] = (double)dt_base / (double)dt_spec;
            }
            bench_stats_t st;
            compute_bench_stats(warm_sp[0], warm_sp, runs, &st);
            double acc_pct = (drf > 0U) ? (100.0 * (double)acc / (double)drf) : 0.0;
            record_metric_full(cfg, "spec_tree_speedup", "spec", v5isa, 1U, "x", 1,
                               acc_pct, "pct", 0.0, NULL, 1, hspec, &st);
            if (!cfg->json_mode) {
                printf("%-28s | %-19s | %4uT | %7.2fx   | acc=%.0f%% %s #0x%08x\n",
                       "spec_tree_speedup", v5isa, 1U, st.median, acc_pct,
                       exact_ok ? "EXACT" : "DIFF", hspec);
            }
            asmie_ctx_destroy(ctx);
        }
        bm_free(&bm);
    }

    /* 6. Adaptive TurboQuant 2-bit+QJL & 4-bit Dot */
    {
        const uint32_t D = 128U;
        float q[128], k[128];
        for (uint32_t i = 0U; i < D; i++) { q[i] = rng_f32(-1.0f, 1.0f); k[i] = rng_f32(-1.0f, 1.0f); }
        (void)asmie_fwht_f32(q, D, UINT64_C(0x55AA));
        (void)asmie_fwht_f32(k, D, UINT64_C(0x55AA));

        struct {
            const char *name;
            uint32_t    bits;
            uint32_t    flags;
        } tq_cases[2] = {
            {"turboquant_dot_2bit_qjl", 2U, ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL},
            {"turboquant_dot_4bit",     4U, 0U}
        };
        for (int ci = 0; ci < 2; ci++) {
            uint8_t packed[128];
            (void)asmie_turboquant_pack_nbits(packed, k, D, tq_cases[ci].bits, tq_cases[ci].flags);
            float dv = 0.0f;
            uint64_t tc = asmie_time_ns();
            (void)asmie_turboquant_dot_nbits(&dv, q, packed, D, tq_cases[ci].bits, tq_cases[ci].flags);
            double fl1 = 2.0 * (double)D;
            double cold_gf = (fl1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
            uint32_t htq = fnv1a_hash_f32(&dv, 1U);
            double warm[BENCH_MAX_RUNS];
            for (uint32_t r = 0U; r < runs; r++) {
                uint64_t t0 = asmie_time_ns();
                for (int it = 0; it < 20000; it++) {
                    (void)asmie_turboquant_dot_nbits(&dv, q, packed, D, tq_cases[ci].bits, tq_cases[ci].flags);
                }
                double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                warm[r] = (fl1 * 20000.0 / sec) * 1e-9;
            }
            bench_stats_t st;
            compute_bench_stats(cold_gf, warm, runs, &st);
            uint32_t pb = asmie_turboquant_packed_bytes_nbits(D, tq_cases[ci].bits, tq_cases[ci].flags);
            record_metric_full(cfg, tq_cases[ci].name, "kv", v5isa, 1U, "GFLOP/s", 1,
                               512.0 / (double)(pb ? pb : 1U), "x_comp", 0.0, NULL, 1, htq, &st);
            if (!cfg->json_mode) {
                printf("%-28s | %-19s | %4uT | %7.2f GF | %uB (%.1fx) #0x%08x\n",
                       tq_cases[ci].name, v5isa, 1U, st.median, pb, 512.0 / (double)pb, htq);
            }
        }
    }

    ASMIE_UNUSED(mt_threads);
}

/* ============================================================================
 * 2. Synthetic Full-LLM End-to-End Decode & Prefill Benchmarks
 * ============================================================================ */

static void bench_one_llm(bench_cfg_t *cfg, const char *model_label, const char *metric_id,
                          asmie_dtype_t wdt, uint32_t n_layers, uint32_t full_layers,
                          uint32_t H, uint32_t FFN, uint32_t nh, uint32_t nkvh,
                          uint32_t vocab, uint32_t max_seq,
                          uint64_t isa_mask, const char *isa_label,
                          uint32_t n_threads, uint32_t n_decode_toks) {
    bench_model_t bm;
    bm_build_synth_llama(&bm, wdt, n_layers, H, FFN, nh, nkvh, vocab, max_seq);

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
    static const asmie_dtype_t wdts_big[] = {
        ASMIE_DTYPE_Q4_0, ASMIE_DTYPE_Q4_K, ASMIE_DTYPE_MXFP4, ASMIE_DTYPE_TQ1_58_TILE
    };
    for (size_t di = 0; di < sizeof(wdts_big) / sizeof(wdts_big[0]); di++) {
        bench_one_llm(cfg, "LLM-1B (22L*)", "llm_1b", wdts_big[di], 2U, 22U, 2048U, 5632U, 16U, 4U, 2048U, 256U,
                      best->override_mask, best->label, 1U, 6U);
        if (mt_threads > 1U) {
            bench_one_llm(cfg, "LLM-1B (22L*)", "llm_1b", wdts_big[di], 2U, 22U, 2048U, 5632U, 16U, 4U, 2048U, 256U,
                          best->override_mask, best->label, mt_threads, 6U);
        }
    }

    /* Tier 5: 3B-class layer bench (H=3072, FFN=8192, 28L -> timed on 1L scaled to 28L) */
    for (size_t di = 0; di < sizeof(wdts_big) / sizeof(wdts_big[0]); di++) {
        bench_one_llm(cfg, "LLM-3B (28L*)", "llm_3b", wdts_big[di], 1U, 28U, 3072U, 8192U, 24U, 8U, 2048U, 256U,
                      best->override_mask, best->label, 1U, 4U);
        if (mt_threads > 1U) {
            bench_one_llm(cfg, "LLM-3B (28L*)", "llm_3b", wdts_big[di], 1U, 28U, 3072U, 8192U, 24U, 8U, 2048U, 256U,
                          best->override_mask, best->label, mt_threads, 4U);
        }
    }

    /* Tier 6: 7B-class layer bench (H=4096, FFN=11008, 32L -> timed on 1L scaled to 32L) */
    for (size_t di = 0; di < sizeof(wdts_big) / sizeof(wdts_big[0]); di++) {
        bench_one_llm(cfg, "LLM-7B (32L*)", "llm_7b", wdts_big[di], 1U, 32U, 4096U, 11008U, 32U, 8U, 2048U, 256U,
                      best->override_mask, best->label, 1U, 4U);
        if (mt_threads > 1U) {
            bench_one_llm(cfg, "LLM-7B (32L*)", "llm_7b", wdts_big[di], 1U, 32U, 4096U, 11008U, 32U, 8U, 2048U, 256U,
                          best->override_mask, best->label, mt_threads, 4U);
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

    run_roofline_calibration(&cfg, &cpu, mt_threads);
    run_microkernel_benchmarks(&cfg, tiers, n_tiers, mt_threads);
    run_frontier_benchmarks(&cfg, &tiers[n_tiers - 1U], mt_threads);
    run_v5_accel_benchmarks(&cfg, &tiers[n_tiers - 1U], mt_threads);
    run_e2e_llm_benchmarks(&cfg, tiers, n_tiers, mt_threads);

    if (cfg.json_mode) {
        emit_json_report(&cfg, &cpu, mt_threads);
    }

    int rc = check_baseline_regression(&cfg);
    free(cfg.recs);
    return rc;
}
