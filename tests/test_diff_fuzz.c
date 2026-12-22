/*
 * ASMIE - Assembly Inference Engine
 * tests/test_diff_fuzz.c - Randomized Differential Kernel Fuzzer, Adversarial FP16 Scales,
 *                          Concurrent Shared-Model Multi-Thread Torture, 1,000-Payload
 *                          Format Mutation Fuzzer & Full-Dtype .asmie Export Round-Trip
 *
 * Strictly ISO C99 (-Wall -Wextra -Werror -pedantic -Wshadow), zero leaks,
 * Valgrind Memcheck + ASan + UBSan + LSan + ThreadSanitizer clean.
 */

#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "asmie/asmie.h"

/* ============================================================================
 * Harness & Deterministic PRNG
 * ============================================================================ */

static int g_checks_run  = 0;
static int g_checks_fail = 0;

#define CHECK_COND(cond, fmt, ...)                                             \
    do {                                                                       \
        g_checks_run++;                                                        \
        if (!(cond)) {                                                         \
            g_checks_fail++;                                                   \
            fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n",                       \
                    __FILE__, __LINE__, __VA_ARGS__);                          \
        }                                                                      \
    } while (0)

#define CHECK_MSG(cond, msg)                                                   \
    do {                                                                       \
        g_checks_run++;                                                        \
        if (!(cond)) {                                                         \
            g_checks_fail++;                                                   \
            fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);  \
        }                                                                      \
    } while (0)

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static float rng_range_f32(uint64_t *st, float lo, float hi) {
    double u = (double)(xorshift64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)((double)lo + u * ((double)hi - (double)lo));
}

static int32_t rng_range_i32(uint64_t *st, int32_t lo, int32_t hi) {
    uint64_t span = (uint64_t)((int64_t)hi - (int64_t)lo + 1);
    return (int32_t)((int64_t)lo + (int64_t)(xorshift64(st) % span));
}

static void *alloc_aligned64(size_t size) {
    void  *ptr = NULL;
    size_t sz  = (size == 0U) ? 64U : size;
    if (posix_memalign(&ptr, 64U, sz) != 0) {
        fprintf(stderr, "FATAL: posix_memalign(%zu) failed\n", sz);
        abort();
    }
    memset(ptr, 0, sz);
    return ptr;
}

static double max_rel_err_f32(const float *a, const float *b, size_t n, double l1_scale) {
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0U; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            return INFINITY;
        }
        double d = fabs((double)a[i] - (double)b[i]);
        double r = fabs((double)b[i]);
        if (d > max_abs) max_abs = d;
        if (r > max_ref) max_ref = r;
    }
    double denom = max_ref;
    if (0.01 * l1_scale > denom) denom = 0.01 * l1_scale;
    if (denom < 1e-6) return max_abs;
    return max_abs / denom;
}

static int is_file_present(const char *path) {
    struct stat st;
    return (path != NULL && stat(path, &st) == 0);
}

static void remove_tmp_dir(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *ent;
    char child[1024];
    while ((ent = readdir(dp)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        snprintf(child, sizeof(child), "%s/%s", dir, ent->d_name);
        unlink(child);
    }
    closedir(dp);
    rmdir(dir);
}

static uint8_t *read_file_bytes(const char *path, size_t *out_sz) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1U, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_sz = (size_t)sz;
    return buf;
}

/* ============================================================================
 * PART A: Randomized Differential Kernel Fuzzer (500+ iters) & Adversarial FP16 Scales
 * ============================================================================ */

static void fill_rand_q8_0_blk(uint64_t *st, asmie_block_q8_0_t *dst, size_t nb, float d_hi) {
    for (size_t b = 0U; b < nb; b++) {
        dst[b].d = asmie_f32_to_f16(rng_range_f32(st, 0.005f, d_hi));
        for (size_t i = 0U; i < 32U; i++) {
            dst[b].qs[i] = (int8_t)rng_range_i32(st, -127, 127);
        }
    }
}

static void fill_rand_q4_0_blk(uint64_t *st, asmie_block_q4_0_t *dst, size_t nb, float d_hi) {
    for (size_t b = 0U; b < nb; b++) {
        dst[b].d = asmie_f32_to_f16(rng_range_f32(st, 0.005f, d_hi));
        for (size_t i = 0U; i < 16U; i++) {
            uint8_t lo = (uint8_t)rng_range_i32(st, 0, 15);
            uint8_t hi = (uint8_t)rng_range_i32(st, 0, 15);
            dst[b].qs[i] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static void fill_rand_q4_1_blk(uint64_t *st, asmie_block_q4_1_t *dst, size_t nb) {
    for (size_t b = 0U; b < nb; b++) {
        dst[b].d = asmie_f32_to_f16(rng_range_f32(st, 0.005f, 0.15f));
        dst[b].m = asmie_f32_to_f16(rng_range_f32(st, -0.25f, 0.25f));
        for (size_t i = 0U; i < 16U; i++) {
            dst[b].qs[i] = (uint8_t)rng_range_i32(st, 0, 255);
        }
    }
}

static void fill_rand_q4_k_blk(uint64_t *st, asmie_block_q4_k_t *dst, size_t nb) {
    for (size_t b = 0U; b < nb; b++) {
        dst[b].d    = asmie_f32_to_f16(rng_range_f32(st, 0.005f, 0.12f));
        dst[b].dmin = asmie_f32_to_f16(rng_range_f32(st, 0.002f, 0.08f));
        for (size_t i = 0U; i < 12U; i++) dst[b].scales[i] = (uint8_t)rng_range_i32(st, 0, 255);
        for (size_t i = 0U; i < 128U; i++) dst[b].qs[i]    = (uint8_t)rng_range_i32(st, 0, 255);
    }
}

static void fill_rand_q6_k_blk(uint64_t *st, asmie_block_q6_k_t *dst, size_t nb) {
    for (size_t b = 0U; b < nb; b++) {
        dst[b].d = asmie_f32_to_f16(rng_range_f32(st, 0.002f, 0.05f));
        for (size_t i = 0U; i < 128U; i++) dst[b].ql[i]    = (uint8_t)rng_range_i32(st, 0, 255);
        for (size_t i = 0U; i < 64U; i++)  dst[b].qh[i]    = (uint8_t)rng_range_i32(st, 0, 255);
        for (size_t i = 0U; i < 16U; i++)  dst[b].scales[i] = (int8_t)rng_range_i32(st, -32, 32);
    }
}

static void fill_rand_tq1_58_blk(uint64_t *st, asmie_block_tq1_58_t *dst, size_t nb) {
    for (size_t b = 0U; b < nb; b++) {
        dst[b].d = asmie_f32_to_f16(rng_range_f32(st, 0.05f, 0.5f));
        for (size_t j = 0U; j < 32U; j++) {
            uint8_t lo = (uint8_t)rng_range_i32(st, 0, 8);
            uint8_t hi = (uint8_t)rng_range_i32(st, 0, 8);
            dst[b].qs[j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static void diff_test_adversarial_fp16_scales(const asmie_kops_t *k_asm,
                                              const asmie_kops_t *k_ref,
                                              const char *tag) {
    /* Exhaustive adversarial IEEE-754 binary16 scale bit patterns:
     *   0x0000 (+0.0), 0x8000 (-0.0), 0x0001 (min subnormal), 0x03FF (max subnormal),
     *   0x0400 (min normal), 0x7BFF (max finite 65504), 0xFBFF (-65504),
     *   0x7C00 (+Inf), 0xFC00 (-Inf), 0x7E00 (qNaN) */
    static const asmie_f16_t adv_scales[10] = {
        UINT16_C(0x0000), UINT16_C(0x8000), UINT16_C(0x0001), UINT16_C(0x03FF),
        UINT16_C(0x0400), UINT16_C(0x7BFF), UINT16_C(0xFBFF),
        UINT16_C(0x7C00), UINT16_C(0xFC00), UINT16_C(0x7E00)
    };
    uint64_t rng = UINT64_C(0xF160AD7E5CA1E001);

    asmie_block_q8_0_t   q8w[8], q8x[8];
    asmie_block_q4_0_t   q4w[8];
    asmie_block_q4_1_t   q41w[8];
    asmie_block_q4_k_t   q4kw[1];
    asmie_block_q6_k_t   q6kw[1];
    asmie_block_q8_k_t   q8kx[1];
    asmie_block_tq1_58_t tqw[2];
    asmie_lut_block_tq1_58_t tqlut[2];
    float                xf[256], wf_ref[256], wf_asm[256];
    asmie_f16_t          f16w[256];

    for (size_t i = 0U; i < 256U; i++) xf[i] = rng_range_f32(&rng, -1.0f, 1.0f);
    k_ref->quantize_row_q8_0(q8x, xf, 256U);
    k_ref->quantize_row_q8_k(q8kx, xf, 256U);
    k_ref->lut_build_tq1_58(tqlut, xf, 256U);

    int ok_finite = 1;
    int ok_nonfin = 1;

    for (size_t si = 0U; si < 10U; si++) {
        asmie_f16_t sc     = adv_scales[si];
        int         is_fin = ((sc & UINT16_C(0x7C00)) != UINT16_C(0x7C00));

        fill_rand_q8_0_blk(&rng, q8w, 8U, 0.2f);
        fill_rand_q4_0_blk(&rng, q4w, 8U, 0.2f);
        fill_rand_q4_1_blk(&rng, q41w, 8U);
        fill_rand_q4_k_blk(&rng, q4kw, 1U);
        fill_rand_q6_k_blk(&rng, q6kw, 1U);
        fill_rand_tq1_58_blk(&rng, tqw, 2U);

        /* Inject adversarial scale into block 0 (and all blocks for uniform extreme test) */
        for (size_t b = 0U; b < 8U; b++) {
            q8w[b].d  = sc;
            q4w[b].d  = sc;
            q41w[b].d = sc;
            q41w[b].m = (b & 1U) ? UINT16_C(0x8000) : sc;
        }
        q4kw[0].d    = sc;
        q4kw[0].dmin = UINT16_C(0x0000);
        q6kw[0].d    = sc;
        tqw[0].d     = sc;
        tqw[1].d     = sc;
        for (size_t i = 0U; i < 256U; i++) f16w[i] = sc;

        float ra = 0.0f, rp = 0.0f;

        /* F16 vec_dot & dequant */
        k_asm->vec_dot_f16(&ra, f16w, xf, 256U);
        k_ref->vec_dot_f16(&rp, f16w, xf, 256U);
        if (is_fin && isfinite(rp)) {
            if (max_rel_err_f32(&ra, &rp, 1U, fabs((double)rp)) > 1e-4) ok_finite = 0;
        } else if (!is_fin) {
            if (isfinite(ra) != isfinite(rp)) ok_nonfin = 0;
        }
        k_asm->dequantize_row_f16(wf_asm, f16w, 256U);
        k_ref->dequantize_row_f16(wf_ref, f16w, 256U);
        if (is_fin) {
            if (max_rel_err_f32(wf_asm, wf_ref, 256U, 0.0) > 1e-5) ok_finite = 0;
        }

        /* Q8_0, Q4_0, Q4_1, Q4_K, Q6_K, TQ1_58 */
        for (int ki = 0; ki < 7; ki++) {
            ra = 0.0f; rp = 0.0f;
            switch (ki) {
                case 0:
                    k_asm->vec_dot_q8_0_q8_0(&ra, q8w, q8x, 256U);
                    k_ref->vec_dot_q8_0_q8_0(&rp, q8w, q8x, 256U);
                    break;
                case 1:
                    k_asm->vec_dot_q4_0_q8_0(&ra, q4w, q8x, 256U);
                    k_ref->vec_dot_q4_0_q8_0(&rp, q4w, q8x, 256U);
                    break;
                case 2:
                    k_asm->vec_dot_q4_1_q8_0(&ra, q41w, q8x, 256U);
                    k_ref->vec_dot_q4_1_q8_0(&rp, q41w, q8x, 256U);
                    break;
                case 3:
                    k_asm->vec_dot_q4_k_q8_0(&ra, q4kw, q8x, 256U);
                    k_ref->vec_dot_q4_k_q8_0(&rp, q4kw, q8x, 256U);
                    break;
                case 4:
                    k_asm->vec_dot_q4_k_q8_k(&ra, q4kw, q8kx, 256U);
                    k_ref->vec_dot_q4_k_q8_k(&rp, q4kw, q8kx, 256U);
                    break;
                case 5:
                    k_asm->vec_dot_q6_k_q8_k(&ra, q6kw, q8kx, 256U);
                    k_ref->vec_dot_q6_k_q8_k(&rp, q6kw, q8kx, 256U);
                    break;
                case 6:
                    k_asm->vec_dot_tq1_58_lut(&ra, tqw, tqlut, 256U);
                    k_ref->vec_dot_tq1_58_lut(&rp, tqw, tqlut, 256U);
                    break;
                default: break;
            }
            if (is_fin && isfinite(rp)) {
                double scale_ref = fabs((double)rp);
                /* Allow FP32 accumulation rounding on extreme +/-65504 scales */
                double tol = (sc == UINT16_C(0x7BFF) || sc == UINT16_C(0xFBFF)) ? 1e-3 : 1e-4;
                if (max_rel_err_f32(&ra, &rp, 1U, scale_ref) > tol) ok_finite = 0;
            } else if (!is_fin) {
                /* NaN/Inf scales must not crash; non-finite input yields non-finite or matches ref */
                if ((isnan(rp) && !isnan(ra)) || (!isfinite(rp) && isfinite(ra))) {
                    /* Note: 0 * Inf = NaN; if integer dot happened to be 0, both give NaN */
                    ok_nonfin = 0;
                }
            }
        }
    }

    CHECK_COND(ok_finite, "[%s] adversarial finite FP16 scale differential mismatch", tag);
    CHECK_COND(ok_nonfin, "[%s] adversarial non-finite FP16 scale (Inf/NaN) mismatch", tag);
}

static void diff_fuzz_backend(const asmie_kops_t *k_asm, const asmie_kops_t *k_ref,
                              const char *tag, int n_iters) {
    printf("  [DIFF-FUZZ] Backend '%s' (tag=%s) vs portable-c99 (%d randomized iters + adv FP16 scales)...\n",
           k_asm->backend_name ? k_asm->backend_name : "(null)", tag, n_iters);

    diff_test_adversarial_fp16_scales(k_asm, k_ref, tag);

    static const size_t prime_dims[] = {
        0, 1, 2, 3, 5, 7, 11, 13, 15, 16, 17, 19, 23, 29, 31, 32, 33,
        47, 63, 64, 65, 97, 127, 128, 129, 193, 255, 256, 257, 259
    };
    const size_t n_pdims = sizeof(prime_dims) / sizeof(prime_dims[0]);

    uint8_t *slab_a = (uint8_t *)alloc_aligned64(65536U);
    uint8_t *slab_b = (uint8_t *)alloc_aligned64(65536U);
    uint8_t *slab_c = (uint8_t *)alloc_aligned64(65536U);
    uint8_t *slab_d = (uint8_t *)alloc_aligned64(65536U);

    uint64_t rng = UINT64_C(0xD1FF00F022123456);
    int fail_dot = 0, fail_gemv = 0, fail_gemm = 0, fail_math = 0, fail_attn = 0, fail_quant = 0;

    for (int it = 0; it < n_iters; it++) {
        size_t n = prime_dims[xorshift64(&rng) % n_pdims];
        /* Deliberately pick random non-SIMD-aligned offsets (+0, +4, +8, +12, +20B) */
        size_t foff_a = (size_t)(xorshift64(&rng) % 5U) * 4U;
        size_t foff_b = (size_t)(xorshift64(&rng) % 5U) * 4U;
        size_t foff_c = (size_t)(xorshift64(&rng) % 5U) * 4U;
        size_t hoff   = (size_t)(xorshift64(&rng) % 7U) * 2U;

        float *fa   = (float *)(slab_a + foff_a);
        float *fb   = (float *)(slab_b + foff_b);
        float *outa = (float *)(slab_c + foff_c);
        float *outp = (float *)(slab_d + foff_c);

        double l1 = 0.0;
        for (size_t i = 0U; i < n; i++) {
            fa[i] = rng_range_f32(&rng, -2.0f, 2.0f);
            fb[i] = rng_range_f32(&rng, -2.0f, 2.0f);
            l1 += fabs((double)fa[i] * (double)fb[i]);
        }

        /* 1. Float dots (F32 / F16 / BF16) */
        {
            float da = 0.0f, dp = 0.0f;
            k_asm->vec_dot_f32(&da, fa, fb, n);
            k_ref->vec_dot_f32(&dp, fa, fb, n);
            if (max_rel_err_f32(&da, &dp, 1U, l1) > 1e-4) fail_dot++;

            asmie_f16_t  *wf16  = (asmie_f16_t *)(slab_a + 4096U + hoff);
            asmie_bf16_t *wbf16 = (asmie_bf16_t *)(slab_b + 4096U + hoff);
            for (size_t i = 0U; i < n; i++) {
                wf16[i]  = asmie_f32_to_f16(fa[i]);
                wbf16[i] = asmie_f32_to_bf16(fa[i]);
            }
            k_asm->vec_dot_f16(&da, wf16, fb, n);
            k_ref->vec_dot_f16(&dp, wf16, fb, n);
            if (max_rel_err_f32(&da, &dp, 1U, l1) > 1e-4) fail_dot++;

            k_asm->vec_dot_bf16(&da, wbf16, fb, n);
            k_ref->vec_dot_bf16(&dp, wbf16, fb, n);
            if (max_rel_err_f32(&da, &dp, 1U, l1) > 1e-4) fail_dot++;
        }

        /* 2. Norms, Activations, Softmax, Elementwise, Quant/Dequant */
        {
            float eps = (it % 10 == 0) ? 0.0f : 1e-5f;
            const float *wptr = (it % 7 == 0) ? NULL : fb;
            if (n > 0U || eps > 0.0f) {
                k_asm->rmsnorm_f32(outa, fa, wptr, n, eps);
                k_ref->rmsnorm_f32(outp, fa, wptr, n, eps);
                if (n > 0U && max_rel_err_f32(outa, outp, n, 0.0) > 1e-4) fail_math++;
            }

            k_asm->silu_f32(outa, fa, n);
            k_ref->silu_f32(outp, fa, n);
            if (n > 0U && max_rel_err_f32(outa, outp, n, 0.0) > 1e-4) fail_math++;

            k_asm->swiglu_f32(outa, fa, fb, n);
            k_ref->swiglu_f32(outp, fa, fb, n);
            if (n > 0U && max_rel_err_f32(outa, outp, n, 0.0) > 1e-4) fail_math++;

            k_asm->gelu_f32(outa, fa, n);
            k_ref->gelu_f32(outp, fa, n);
            if (n > 0U && max_rel_err_f32(outa, outp, n, 0.0) > 1e-4) fail_math++;

            k_asm->relu2_f32(outa, fa, n);
            k_ref->relu2_f32(outp, fa, n);
            if (n > 0U && max_rel_err_f32(outa, outp, n, 0.0) > 1e-4) fail_math++;

            k_asm->softmax_f32(outa, fa, n);
            k_ref->softmax_f32(outp, fa, n);
            if (n > 0U && max_rel_err_f32(outa, outp, n, 0.0) > 1e-4) fail_math++;

            k_asm->vec_add_f32(outa, fa, fb, n);
            k_ref->vec_add_f32(outp, fa, fb, n);
            if (n > 0U && max_rel_err_f32(outa, outp, n, 0.0) > 1e-5) fail_math++;

            /* Quantize / dequantize parity (incl. odd non-multiple-of-32 n!) */
            asmie_block_q8_0_t *qa = (asmie_block_q8_0_t *)(slab_c + 8192U + hoff);
            asmie_block_q8_0_t *qp = (asmie_block_q8_0_t *)(slab_d + 8192U + hoff);
            k_asm->quantize_row_q8_0(qa, fa, n);
            k_ref->quantize_row_q8_0(qp, fa, n);
            if (n > 0U) {
                k_asm->dequantize_row_q8_0(outa, qa, n);
                k_ref->dequantize_row_q8_0(outp, qp, n);
                if (max_rel_err_f32(outa, outp, n, 1.0) > 2e-2) fail_quant++;
            }
            /* Fused rmsnorm_quant_q8_0 on non-zero n */
            if (n > 0U) {
                k_asm->rmsnorm_quant_q8_0(qa, fa, wptr, n, 1e-5f);
                k_ref->rmsnorm_quant_q8_0(qp, fa, wptr, n, 1e-5f);
                k_asm->dequantize_row_q8_0(outa, qa, n);
                k_ref->dequantize_row_q8_0(outp, qp, n);
                if (max_rel_err_f32(outa, outp, n, 1.0) > 2e-2) fail_quant++;
            }
        }

        /* 3. Quantized GEMV, TQ1_58 LUT & Fused SwiGLU (every 2nd iter for crisp runtime) */
        if ((it & 1) == 0) {
            size_t m = (size_t)(xorshift64(&rng) % 19U); /* 0..18 incl. M=0,1,3,15,16,17 */
            size_t k32 = ((size_t)(xorshift64(&rng) % 5U)) * 32U; /* 0, 32, 64, 96, 128 */
            size_t nb32 = k32 / 32U;

            asmie_block_q8_0_t *xq8 = (asmie_block_q8_0_t *)(slab_a + 12288U + hoff);
            asmie_block_q8_0_t *wq8 = (asmie_block_q8_0_t *)(slab_b + 12288U + hoff);
            asmie_block_q4_0_t *wq4 = (asmie_block_q4_0_t *)(slab_a + 32768U + hoff);
            fill_rand_q8_0_blk(&rng, xq8, nb32, 0.02f);
            fill_rand_q8_0_blk(&rng, wq8, m * nb32, 0.02f);
            fill_rand_q4_0_blk(&rng, wq4, m * nb32, 0.05f);

            k_asm->gemv_q8_0_q8_0(outa, wq8, xq8, m, k32);
            k_ref->gemv_q8_0_q8_0(outp, wq8, xq8, m, k32);
            if (m > 0U && max_rel_err_f32(outa, outp, m, 1.0) > 1e-4) fail_gemv++;

            k_asm->gemv_q4_0_q8_0(outa, wq4, xq8, m, k32);
            k_ref->gemv_q4_0_q8_0(outp, wq4, xq8, m, k32);
            if (m > 0U && max_rel_err_f32(outa, outp, m, 1.0) > 1e-4) fail_gemv++;

            /* TQ1_58 16x128 tile GEMV + fused Gate+Up SwiGLU */
            size_t ktq = ((size_t)(xorshift64(&rng) % 3U)) * 128U; /* 0, 128, 256 */
            size_t nbt = ktq / 128U;
            size_t nrg = (m + 15U) / 16U;
            float *xtq = (float *)(slab_a + 4096U);
            for (size_t i = 0U; i < ktq; i++) xtq[i] = rng_range_f32(&rng, -1.5f, 1.5f);
            asmie_lut_block_tq1_58_t *luta = (asmie_lut_block_tq1_58_t *)(slab_c + 16384U);
            asmie_lut_block_tq1_58_t *lutp = (asmie_lut_block_tq1_58_t *)(slab_d + 16384U);
            k_asm->lut_build_tq1_58(luta, xtq, ktq);
            k_ref->lut_build_tq1_58(lutp, xtq, ktq);

            asmie_block_tq1_58_t *rows = (asmie_block_tq1_58_t *)(slab_b + 32768U);
            asmie_tile_tq1_58_t  *tile = (asmie_tile_tq1_58_t *)(slab_c + 32768U);
            if (nrg > 0U && nbt > 0U) {
                memset(rows, 0, nrg * 16U * nbt * sizeof(*rows));
                fill_rand_tq1_58_blk(&rng, rows, m * nbt);
                for (size_t rg = 0U; rg < nrg; rg++) {
                    k_ref->pack_tile_tq1_58(tile + rg * nbt, rows + rg * 16U * nbt, ktq);
                }
            }
            k_asm->gemv_tq1_58_lut(outa, tile, lutp, m, ktq);
            k_ref->gemv_tq1_58_lut(outp, tile, lutp, m, ktq);
            if (m > 0U && max_rel_err_f32(outa, outp, m, 1.0) > 1e-4) fail_gemv++;

            k_asm->fused_gate_up_swiglu_tq1_58(outa, tile, tile, lutp, m, ktq);
            k_ref->fused_gate_up_swiglu_tq1_58(outp, tile, tile, lutp, m, ktq);
            if (m > 0U && max_rel_err_f32(outa, outp, m, 1.0) > 1e-4) fail_gemv++;
        }

        /* 4. Tiled GEMM + RoPE + FlashAttention (every 5th iter) */
        if ((it % 5) == 0) {
            uint32_t gm = (uint32_t)(xorshift64(&rng) % 9U);   /* 0..8 */
            uint32_t gn = (uint32_t)(xorshift64(&rng) % 19U);  /* 0..18 */
            uint32_t gk = ((uint32_t)(xorshift64(&rng) % 3U)) * 32U; /* 0, 32, 64 */
            uint32_t flags = ASMIE_GEMM_FLAG_B_TRANSPOSE | ((it & 2) ? ASMIE_GEMM_FLAG_ACCUM : 0U);

            float *ga = (float *)(slab_a + foff_a);
            float *gb = (float *)(slab_b + foff_b);
            for (size_t i = 0U; i < (size_t)gm * gk; i++) ga[i] = rng_range_f32(&rng, -1.0f, 1.0f);
            for (size_t i = 0U; i < (size_t)gn * gk; i++) gb[i] = rng_range_f32(&rng, -1.0f, 1.0f);
            for (size_t i = 0U; i < (size_t)gm * gn; i++) {
                float init = rng_range_f32(&rng, -0.5f, 0.5f);
                outa[i] = init;
                outp[i] = init;
            }
            asmie_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.m = gm; gp.n = gn; gp.k = gk; gp.flags = flags;
            gp.ldc_bytes = (uint64_t)gn * sizeof(float);
            gp.lda_bytes = (uint64_t)gk * sizeof(float);
            gp.ldb_bytes = (uint64_t)gk * sizeof(float);
            k_asm->gemm_tiled_f32(outa, ga, gb, &gp);
            k_ref->gemm_tiled_f32(outp, ga, gb, &gp);
            if (gm > 0U && gn > 0U && max_rel_err_f32(outa, outp, (size_t)gm * gn, 2.0) > 1e-4) fail_gemm++;

            /* FlashAttention with random kv_len (0..25), sink-ring, softcap, F32/F16/I8 */
            static const asmie_dtype_t adts[3] = { ASMIE_DTYPE_F32, ASMIE_DTYPE_F16, ASMIE_DTYPE_I8 };
            asmie_dtype_t adt = adts[xorshift64(&rng) % 3U];
            uint32_t hd = (xorshift64(&rng) & 1U) ? 64U : 32U;
            uint32_t kv_len = (uint32_t)(xorshift64(&rng) % 24U);
            uint32_t sink = (kv_len > 6U && (it & 1)) ? 3U : 0U;
            uint32_t rcap = (sink > 0U) ? (kv_len - sink + 2U) : 0U;
            uint32_t rstart = (rcap > 0U) ? (uint32_t)(xorshift64(&rng) % rcap) : 0U;
            uint32_t nslots = (rcap > 0U) ? (sink + rcap) : (kv_len > 0U ? kv_len : 1U);
            size_t   bstride = asmie_dtype_row_bytes(adt, hd);
            size_t   boff = (adt == ASMIE_DTYPE_I8) ? (1U + (size_t)(xorshift64(&rng) % 3U)) : 0U;
            uint8_t *kc = slab_a + 32768U + boff;
            uint8_t *vc = slab_b + 32768U + boff;
            float    ksc[32], vsc[32], qv[64], scr[128];
            for (uint32_t d = 0U; d < hd; d++) qv[d] = rng_range_f32(&rng, -1.0f, 1.0f);
            for (uint32_t s = 0U; s < nslots; s++) {
                uint8_t *kp = kc + (size_t)s * bstride;
                uint8_t *vp = vc + (size_t)s * bstride;
                ksc[s] = rng_range_f32(&rng, 0.01f, 0.15f);
                vsc[s] = rng_range_f32(&rng, 0.01f, 0.15f);
                if (adt == ASMIE_DTYPE_F32) {
                    for (uint32_t d = 0U; d < hd; d++) {
                        ((float *)kp)[d] = rng_range_f32(&rng, -1.0f, 1.0f);
                        ((float *)vp)[d] = rng_range_f32(&rng, -1.0f, 1.0f);
                    }
                } else if (adt == ASMIE_DTYPE_F16) {
                    for (uint32_t d = 0U; d < hd; d++) {
                        ((asmie_f16_t *)kp)[d] = asmie_f32_to_f16(rng_range_f32(&rng, -1.0f, 1.0f));
                        ((asmie_f16_t *)vp)[d] = asmie_f32_to_f16(rng_range_f32(&rng, -1.0f, 1.0f));
                    }
                } else {
                    for (uint32_t d = 0U; d < hd; d++) {
                        ((int8_t *)kp)[d] = (int8_t)rng_range_i32(&rng, -127, 127);
                        ((int8_t *)vp)[d] = (int8_t)rng_range_i32(&rng, -127, 127);
                    }
                }
            }
            asmie_attn_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.k_cache = kc; ap.v_cache = vc;
            ap.k_scales = (adt == ASMIE_DTYPE_I8) ? ksc : NULL;
            ap.v_scales = (adt == ASMIE_DTYPE_I8) ? vsc : NULL;
            ap.scratch = scr;
            ap.kv_len = kv_len; ap.head_dim = hd; ap.v_head_dim = hd;
            ap.kv_stride_bytes = (uint32_t)bstride; ap.kv_dtype = (uint32_t)adt;
            ap.sink_len = sink; ap.ring_start = rstart; ap.ring_cap = rcap;
            ap.scale = 1.0f / sqrtf((float)hd);
            ap.softcap = (it % 15 == 0) ? 15.0f : 0.0f;

            memset(outa, 0, hd * sizeof(float));
            memset(outp, 0, hd * sizeof(float));
            k_asm->flash_attn_head_f32(outa, qv, &ap);
            k_ref->flash_attn_head_f32(outp, qv, &ap);
            if (max_rel_err_f32(outa, outp, hd, 0.0) > 1e-4) fail_attn++;
        }
    }

    CHECK_COND(fail_dot   == 0, "[%s] differential dot fuzzer failures=%d",   tag, fail_dot);
    CHECK_COND(fail_gemv  == 0, "[%s] differential gemv fuzzer failures=%d",  tag, fail_gemv);
    CHECK_COND(fail_gemm  == 0, "[%s] differential gemm fuzzer failures=%d",  tag, fail_gemm);
    CHECK_COND(fail_math  == 0, "[%s] differential math fuzzer failures=%d",  tag, fail_math);
    CHECK_COND(fail_attn  == 0, "[%s] differential attn fuzzer failures=%d",  tag, fail_attn);
    CHECK_COND(fail_quant == 0, "[%s] differential quant fuzzer failures=%d", tag, fail_quant);

    free(slab_a); free(slab_b); free(slab_c); free(slab_d);
}

static void test_diff_kernel_fuzzer(void) {
    printf("  [PART A] Randomized Differential Kernel Fuzzer (500 iters/ISA + Adversarial FP16 Scales)...\n");

    asmie_cpu_info_t cpu;
    asmie_cpu_get_info(&cpu);

    asmie_kops_t k_port;
    memset(&k_port, 0, sizeof(k_port));
    asmie_kernels_init(&k_port, ASMIE_ISA_PORTABLE);

#if ASMIE_ARCH_X86_64 && ASMIE_USE_ASM
    if ((cpu.isa_flags & ASMIE_ISA_X86_SSE2) != 0U) {
        asmie_kops_t k_sse2;
        memset(&k_sse2, 0, sizeof(k_sse2));
        asmie_kernels_init(&k_sse2, ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2);
        diff_fuzz_backend(&k_sse2, &k_port, "x86_64-sse2", 500);
    }
#endif

    asmie_kops_t k_auto;
    memset(&k_auto, 0, sizeof(k_auto));
    asmie_kernels_init(&k_auto, 0U);
    diff_fuzz_backend(&k_auto, &k_port, "auto", 500);
}

/* ============================================================================
 * PART B: Concurrent Shared-Model Multi-Thread Torture (6 Workers on 1 Shared Model)
 * ============================================================================ */

typedef struct shared_worker_arg_s {
    const asmie_model_t *model;
    const int32_t       *prompt;
    uint32_t             prompt_len;
    const int32_t       *ref_tokens;
    const float         *ref_logits;
    uint32_t             gen_len;
    uint32_t             worker_id;
    int                  errors;
} shared_worker_arg_t;

static void *shared_model_worker(void *varg) {
    shared_worker_arg_t *a = (shared_worker_arg_t *)varg;
    const uint32_t V = a->model->cfg.vocab_size;

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len      = 48U;
    cp.max_batch_tokens = 12U;
    cp.n_threads        = (a->worker_id % 3U == 0U) ? 2U : 1U;
    cp.kv_dtype         = ASMIE_DTYPE_F32;

    if (a->worker_id == 2U) {
        cp.spec.mode      = ASMIE_SPEC_NGRAM;
        cp.spec.draft_k   = 4U;
        cp.spec.ngram_min = 2U;
        cp.spec.ngram_max = 4U;
    } else if (a->worker_id == 3U) {
        cp.spec.mode             = ASMIE_SPEC_LAYERSKIP;
        cp.spec.draft_k          = 4U;
        cp.spec.draft_exit_layer = 1U;
    }

    asmie_ctx_t *ctx = NULL;
    if (asmie_ctx_create(&ctx, a->model, &cp) != ASMIE_OK) {
        a->errors++;
        return NULL;
    }

    for (int round = 0; round < 3; round++) {
        asmie_ctx_reset_kv(ctx);

        /* Exercise concurrent tokenizer & detokenizer reads on shared model */
        if (a->model->tokenizer.vocab_size > 0U) {
            int32_t tids[32];
            size_t  nt = 0U;
            if (asmie_tokenize(&a->model->tokenizer, "Hello", 5U, tids, 32U, &nt, false) != ASMIE_OK) {
                a->errors++;
            }
            if (nt > 0U) {
                char   dbuf[64];
                size_t dl = 0U;
                if (asmie_detokenize(&a->model->tokenizer, tids[0], dbuf, sizeof(dbuf), &dl) != ASMIE_OK) {
                    a->errors++;
                }
            }
        }

        /* Alternating eval_batch vs eval_token on shared immutable weights */
        float *logits = NULL;
        if ((a->worker_id + (uint32_t)round) % 2U == 0U) {
            if (asmie_eval_batch(ctx, a->prompt, a->prompt_len, 0U, &logits) != ASMIE_OK) {
                a->errors++;
                break;
            }
        } else {
            for (uint32_t i = 0U; i < a->prompt_len; i++) {
                if (asmie_eval_token(ctx, a->prompt[i], i, &logits) != ASMIE_OK) {
                    a->errors++;
                    break;
                }
            }
        }
        if (logits && max_rel_err_f32(logits, a->ref_logits, V, 0.0) > 1e-3) {
            a->errors++;
        }

        /* Full greedy generation parity (including N-gram & LayerSkip speculative modes!) */
        asmie_ctx_reset_kv(ctx);
        asmie_gen_params_t gp = asmie_gen_default_params();
        gp.max_new_tokens      = a->gen_len;
        gp.stop_token_id       = 99999;
        gp.sampler.temperature = 0.0f;

        int32_t  out_toks[32];
        uint32_t n_out = 0U;
        if (asmie_generate_tokens(ctx, a->prompt, a->prompt_len, &gp, out_toks, &n_out) != ASMIE_OK ||
            n_out != a->gen_len ||
            memcmp(out_toks, a->ref_tokens, a->gen_len * sizeof(int32_t)) != 0) {
            a->errors++;
        }
    }

    asmie_ctx_destroy(ctx);
    return NULL;
}

static void run_shared_model_torture_one(const asmie_model_t *model, const char *label) {
    static const int32_t prompt[6] = {1, 5, 11, 1, 5, 11};
    const uint32_t gen_len = 8U;
    const uint32_t V       = model->cfg.vocab_size;

    /* Single-thread golden reference */
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len = 48U; cp.max_batch_tokens = 12U; cp.n_threads = 1U;
    asmie_ctx_t *ref_ctx = NULL;
    CHECK_COND(asmie_ctx_create(&ref_ctx, model, &cp) == ASMIE_OK,
               "[%s] ref_ctx create failed", label);
    if (!ref_ctx) return;

    float *lptr = NULL;
    for (uint32_t i = 0U; i < 6U; i++) {
        CHECK_COND(asmie_eval_token(ref_ctx, prompt[i], i, &lptr) == ASMIE_OK,
                   "[%s] ref eval_token %u failed", label, i);
    }
    float *ref_logits = (float *)alloc_aligned64((size_t)V * sizeof(float));
    memcpy(ref_logits, lptr, (size_t)V * sizeof(float));

    asmie_ctx_reset_kv(ref_ctx);
    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens = gen_len; gp.stop_token_id = 99999; gp.sampler.temperature = 0.0f;
    int32_t  ref_tokens[32];
    uint32_t n_ref = 0U;
    CHECK_COND(asmie_generate_tokens(ref_ctx, prompt, 6U, &gp, ref_tokens, &n_ref) == ASMIE_OK &&
               n_ref == gen_len,
               "[%s] ref generate_tokens failed (%u)", label, n_ref);
    asmie_ctx_destroy(ref_ctx);

    /* Spawn 6 concurrent worker threads sharing ONE const asmie_model_t */
    pthread_t           threads[6];
    shared_worker_arg_t args[6];
    for (uint32_t w = 0U; w < 6U; w++) {
        memset(&args[w], 0, sizeof(args[w]));
        args[w].model      = model;
        args[w].prompt     = prompt;
        args[w].prompt_len = 6U;
        args[w].ref_tokens = ref_tokens;
        args[w].ref_logits = ref_logits;
        args[w].gen_len    = gen_len;
        args[w].worker_id  = w;
        int rc = pthread_create(&threads[w], NULL, shared_model_worker, &args[w]);
        CHECK_COND(rc == 0, "[%s] pthread_create worker %u failed (%d)", label, w, rc);
    }

    int total_errs = 0;
    for (uint32_t w = 0U; w < 6U; w++) {
        pthread_join(threads[w], NULL);
        total_errs += args[w].errors;
    }
    CHECK_COND(total_errs == 0,
               "[%s] concurrent 6-thread shared-model torture had %d errors", label, total_errs);

    free(ref_logits);
}

/* ============================================================================
 * PART C: 1,000-Payload Mutation Fuzzer & Full-Dtype .asmie Export Round-Trip
 * ============================================================================ */

typedef struct exp_synth_s {
    asmie_model_t model;
    void        **ptrs;
    size_t        n_ptrs;
    size_t        cap_ptrs;
} exp_synth_t;

static void *exp_alloc(exp_synth_t *es, size_t sz) {
    if (es->n_ptrs == es->cap_ptrs) {
        size_t ncap = (es->cap_ptrs == 0U) ? 64U : es->cap_ptrs * 2U;
        void **np   = (void **)realloc(es->ptrs, ncap * sizeof(void *));
        if (!np) abort();
        es->ptrs     = np;
        es->cap_ptrs = ncap;
    }
    void *p = alloc_aligned64(sz);
    es->ptrs[es->n_ptrs++] = p;
    return p;
}

static void exp_free(exp_synth_t *es) {
    for (size_t i = 0U; i < es->n_ptrs; i++) free(es->ptrs[i]);
    free(es->ptrs);
    memset(es, 0, sizeof(*es));
}

static asmie_tensor_t exp_make_1d(exp_synth_t *es, uint64_t *rng, uint32_t n) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype = ASMIE_DTYPE_F32; t.n_dims = 1U; t.ne[0] = n;
    t.nb[0] = sizeof(float); t.io_bytes = (uint64_t)n * sizeof(float);
    float *p = (float *)exp_alloc(es, (size_t)t.io_bytes);
    for (uint32_t i = 0U; i < n; i++) p[i] = rng_range_f32(rng, 0.8f, 1.2f);
    t.data = p;
    return t;
}

static asmie_tensor_t exp_make_2d(exp_synth_t *es, const asmie_kops_t *kops,
                                  uint64_t *rng, asmie_dtype_t dt,
                                  uint32_t M, uint32_t K, float sc) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype = dt; t.n_dims = 2U; t.ne[0] = K; t.ne[1] = M;

    float *tmp = (float *)alloc_aligned64((size_t)M * K * sizeof(float));
    for (size_t i = 0U; i < (size_t)M * K; i++) tmp[i] = rng_range_f32(rng, -sc, sc);

    if (dt == ASMIE_DTYPE_F32) {
        size_t bytes = (size_t)M * K * sizeof(float);
        float *d = (float *)exp_alloc(es, bytes);
        memcpy(d, tmp, bytes);
        t.nb[0] = sizeof(float); t.nb[1] = (size_t)K * sizeof(float);
        t.data = d; t.io_bytes = bytes;
    } else if (dt == ASMIE_DTYPE_F16) {
        size_t rb = (size_t)K * sizeof(asmie_f16_t);
        asmie_f16_t *d = (asmie_f16_t *)exp_alloc(es, (size_t)M * rb);
        for (size_t i = 0U; i < (size_t)M * K; i++) d[i] = asmie_f32_to_f16(tmp[i]);
        t.nb[0] = sizeof(asmie_f16_t); t.nb[1] = rb;
        t.data = d; t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_Q8_0) {
        size_t rb = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, K);
        uint8_t *d = (uint8_t *)exp_alloc(es, (size_t)M * rb);
        for (uint32_t r = 0U; r < M; r++) {
            kops->quantize_row_q8_0(d + (size_t)r * rb, tmp + (size_t)r * K, K);
        }
        t.nb[0] = sizeof(asmie_block_q8_0_t); t.nb[1] = rb;
        t.data = d; t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_Q4_0) {
        size_t nb = K / 32U;
        size_t rb = nb * sizeof(asmie_block_q4_0_t);
        asmie_block_q4_0_t *d = (asmie_block_q4_0_t *)exp_alloc(es, (size_t)M * rb);
        fill_rand_q4_0_blk(rng, d, (size_t)M * nb, sc * 0.3f);
        t.nb[0] = sizeof(asmie_block_q4_0_t); t.nb[1] = rb;
        t.data = d; t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_TQ1_58_TILE) {
        size_t nb   = K / 128U;
        size_t n_rg = (M + 15U) / 16U;
        asmie_block_tq1_58_t *rows = (asmie_block_tq1_58_t *)alloc_aligned64(n_rg * 16U * nb * sizeof(*rows));
        fill_rand_tq1_58_blk(rng, rows, (size_t)M * nb);
        size_t bytes = n_rg * nb * sizeof(asmie_tile_tq1_58_t);
        asmie_tile_tq1_58_t *tiles = (asmie_tile_tq1_58_t *)exp_alloc(es, bytes);
        for (size_t rg = 0U; rg < n_rg; rg++) {
            kops->pack_tile_tq1_58(tiles + rg * nb, rows + rg * 16U * nb, K);
        }
        free(rows);
        t.flags = ASMIE_TENSOR_FLAG_LUT_TILED;
        t.nb[0] = sizeof(asmie_tile_tq1_58_t); t.nb[1] = nb * sizeof(asmie_tile_tq1_58_t);
        t.data = tiles; t.io_bytes = bytes;
    }

    free(tmp);
    return t;
}

static void test_export_roundtrip_all_dtypes(const char *tdir) {
    printf("  [PART C1] Full-Dtype asmie_native_export_file() Round-Trip (F32/F16/Q8_0/Q4_0/TQ1_58_TILE, tied/untied, vocab)...\n");

    asmie_kops_t kops;
    memset(&kops, 0, sizeof(kops));
    asmie_kernels_init(&kops, 0U);

    static const asmie_dtype_t dts[5] = {
        ASMIE_DTYPE_F32, ASMIE_DTYPE_F16, ASMIE_DTYPE_Q8_0,
        ASMIE_DTYPE_Q4_0, ASMIE_DTYPE_TQ1_58_TILE
    };

    for (size_t di = 0U; di < 5U; di++) {
        asmie_dtype_t dt   = dts[di];
        int           tied = (di % 2U == 1U);
        int           wvoc = (di % 2U == 0U);
        uint32_t      H    = (dt == ASMIE_DTYPE_TQ1_58_TILE) ? 128U : 64U;
        uint32_t      FFN  = (dt == ASMIE_DTYPE_TQ1_58_TILE) ? 256U : 128U;
        uint32_t      V    = 32U;

        exp_synth_t es;
        memset(&es, 0, sizeof(es));
        uint64_t rng = UINT64_C(0xE090123400000001) + di;

        asmie_model_config_t *c = &es.model.cfg;
        c->arch              = (dt == ASMIE_DTYPE_TQ1_58_TILE) ? ASMIE_ARCH_BITNET : ASMIE_ARCH_LLAMA;
        c->norm_type         = ASMIE_NORM_RMS;
        c->act_type          = ASMIE_ACT_SWIGLU;
        c->rope_mode         = ASMIE_ROPE_LLAMA;
        c->weight_dtype      = dt;
        c->flags             = tied ? ASMIE_MODEL_FLAG_TIE_EMBEDDINGS : 0U;
        c->vocab_size        = V;
        c->hidden_size       = H;
        c->intermediate_size = FFN;
        c->n_layers          = 2U;
        c->n_heads           = 4U;
        c->n_kv_heads        = 2U;
        c->head_dim          = H / 4U;
        c->v_head_dim        = H / 4U;
        c->max_seq_len       = 32U;
        c->rope_dim          = H / 4U;
        c->rope_freq_base    = 10000.0f;
        c->rope_freq_scale   = 1.0f;
        c->norm_eps          = 1e-5f;

        es.model.tok_emb    = exp_make_2d(&es, &kops, &rng, ASMIE_DTYPE_F32, V, H, 0.25f);
        es.model.out_norm_w = exp_make_1d(&es, &rng, H);
        if (!tied) {
            es.model.lm_head = exp_make_2d(&es, &kops, &rng, ASMIE_DTYPE_F32, V, H, 0.12f);
        }
        es.model.layers = (asmie_layer_weights_t *)exp_alloc(&es, 2U * sizeof(asmie_layer_weights_t));
        for (uint32_t l = 0U; l < 2U; l++) {
            asmie_layer_weights_t *lw = &es.model.layers[l];
            lw->type        = ASMIE_LAYER_DENSE_ATTN;
            lw->attn_norm_w = exp_make_1d(&es, &rng, H);
            lw->ffn_norm_w  = exp_make_1d(&es, &rng, H);
            lw->wq          = exp_make_2d(&es, &kops, &rng, dt, H, H, 0.12f);
            lw->wk          = exp_make_2d(&es, &kops, &rng, dt, (H / 2U), H, 0.12f);
            lw->wv          = exp_make_2d(&es, &kops, &rng, dt, (H / 2U), H, 0.12f);
            lw->wo          = exp_make_2d(&es, &kops, &rng, dt, H, H, 0.12f);
            lw->w_gate      = exp_make_2d(&es, &kops, &rng, dt, FFN, H, 0.12f);
            lw->w_up        = exp_make_2d(&es, &kops, &rng, dt, FFN, H, 0.12f);
            lw->w_down      = exp_make_2d(&es, &kops, &rng, dt, H, FFN, 0.08f);
        }

        if (wvoc) {
            char     *blob = (char *)exp_alloc(&es, (size_t)V * 2U);
            uint32_t *offs = (uint32_t *)exp_alloc(&es, (size_t)V * sizeof(uint32_t));
            uint16_t *lens = (uint16_t *)exp_alloc(&es, (size_t)V * sizeof(uint16_t));
            for (uint32_t v = 0U; v < V; v++) {
                blob[2U * v]      = (char)('a' + (v % 26U));
                blob[2U * v + 1U] = '\0';
                offs[v]           = 2U * v;
                lens[v]           = 1U;
            }
            es.model.tokenizer.type              = ASMIE_TOK_SPM;
            es.model.tokenizer.vocab_size        = V;
            es.model.tokenizer.bos_id            = 0;
            es.model.tokenizer.eos_id            = 1;
            es.model.tokenizer.string_blob       = blob;
            es.model.tokenizer.string_blob_bytes = V * 2U;
            es.model.tokenizer.token_offsets     = offs;
            es.model.tokenizer.token_lens        = lens;
        }

        char exp_path[512];
        snprintf(exp_path, sizeof(exp_path), "%s/rt_%zu.asmie", tdir, di);
        uint32_t eflags = ASMIE_FILE_FLAG_XIP_READY | ASMIE_FILE_FLAG_HAS_CRC32 |
                          (dt == ASMIE_DTYPE_TQ1_58_TILE ? ASMIE_FILE_FLAG_LUT_PACKED : 0U) |
                          (wvoc ? ASMIE_FILE_FLAG_HAS_VOCAB : 0U);
        CHECK_COND(asmie_native_export_file(&es.model, exp_path, 64U, eflags) == ASMIE_OK,
                   "export_file(%s) failed", asmie_dtype_name(dt));

        /* Reload via file mmap (verify_crc=1) AND zero-malloc XIP memory buffer */
        asmie_model_t m_file, m_xip;
        memset(&m_file, 0, sizeof(m_file));
        memset(&m_xip,  0, sizeof(m_xip));
        asmie_load_options_t lo = asmie_load_default_options();
        lo.verify_crc = 1U;
        CHECK_COND(asmie_model_load_file(&m_file, exp_path, &lo) == ASMIE_OK,
                   "reload file(%s) failed", asmie_dtype_name(dt));

        size_t   fbytes = 0U;
        uint8_t *raw    = read_file_bytes(exp_path, &fbytes);
        CHECK_COND(raw != NULL && fbytes > 64U, "read exported %s failed", asmie_dtype_name(dt));
        asmie_io_t xio;
        memset(&xio, 0, sizeof(xio));
        uint8_t meta_static[32768];
        if (raw) {
            CHECK_COND(asmie_io_from_memory(&xio, raw, fbytes,
                                            ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) == ASMIE_OK,
                       "xip io(%s) failed", asmie_dtype_name(dt));
            lo.meta_buf       = meta_static;
            lo.meta_buf_bytes = sizeof(meta_static);
            CHECK_COND(asmie_model_load_io(&m_xip, &xio, &lo) == ASMIE_OK,
                       "xip load(%s) failed", asmie_dtype_name(dt));
        }

        /* Compare logits: original == file reload == XIP reload (0.000e+00 bit-exact!) */
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *c_orig = NULL, *c_file = NULL, *c_xip = NULL;
        CHECK_COND(asmie_ctx_create(&c_orig, &es.model, &cp) == ASMIE_OK &&
                   asmie_ctx_create(&c_file, &m_file,   &cp) == ASMIE_OK &&
                   asmie_ctx_create(&c_xip,  &m_xip,    &cp) == ASMIE_OK,
                   "ctx_create for roundtrip(%s) failed", asmie_dtype_name(dt));

        float *lo_orig = NULL, *lo_file = NULL, *lo_xip = NULL;
        for (uint32_t p = 0U; p < 4U; p++) {
            int32_t tok = (int32_t)((p * 5U + 2U) % V);
            CHECK_COND(asmie_eval_token(c_orig, tok, p, &lo_orig) == ASMIE_OK &&
                       asmie_eval_token(c_file, tok, p, &lo_file) == ASMIE_OK &&
                       asmie_eval_token(c_xip,  tok, p, &lo_xip)  == ASMIE_OK,
                       "eval roundtrip(%s) pos=%u failed", asmie_dtype_name(dt), p);
        }
        double df = max_rel_err_f32(lo_orig, lo_file, V, 0.0);
        double dx = max_rel_err_f32(lo_orig, lo_xip,  V, 0.0);
        CHECK_COND(df == 0.0 && dx == 0.0,
                   "export roundtrip(%s, tied=%d, vocab=%d) non-exact: file=%.3e xip=%.3e",
                   asmie_dtype_name(dt), tied, wvoc, df, dx);

        asmie_ctx_destroy(c_orig);
        asmie_ctx_destroy(c_file);
        asmie_ctx_destroy(c_xip);
        asmie_model_free(&m_file);
        asmie_model_free(&m_xip);
        asmie_io_close(&xio);
        free(raw);
        exp_free(&es);
    }
}

static void test_1000_mutation_and_concurrent(void) {
    const char *gen = NULL;
    if (is_file_present("tools/gen_test_models.py")) gen = "tools/gen_test_models.py";
    else if (is_file_present("../../tools/gen_test_models.py")) gen = "../../tools/gen_test_models.py";
    else if (is_file_present("../tools/gen_test_models.py")) gen = "../tools/gen_test_models.py";
    if (!gen) {
        CHECK_MSG(0, "Could not locate tools/gen_test_models.py");
        return;
    }

    char tmpl[] = "/tmp/asmie_dfuzz_XXXXXX";
    char *tdir  = mkdtemp(tmpl);
    CHECK_MSG(tdir != NULL, "mkdtemp failed");
    if (!tdir) return;

    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "python3 \"%s\" --out-dir \"%s\" >/dev/null", gen, tdir);
    if (system(cmd) != 0) {
        remove_tmp_dir(tdir);
        CHECK_MSG(0, "gen_test_models.py failed");
        return;
    }

    /* PART B: Concurrent 6-Thread Shared-Model Torture (mmap .asmie, mmap .gguf, & streamed .asmie!) */
    printf("  [PART B] Concurrent 6-Thread Shared-Model Torture (mmap .asmie, mmap .gguf, streamed .asmie)...\n");
    {
        char p_asmie[512], p_gguf[512];
        snprintf(p_asmie, sizeof(p_asmie), "%s/tiny_llama_f32.asmie", tdir);
        snprintf(p_gguf,  sizeof(p_gguf),  "%s/tiny_llama.gguf",      tdir);

        asmie_model_t m_asmie, m_gguf, m_stream;
        memset(&m_asmie,  0, sizeof(m_asmie));
        memset(&m_gguf,   0, sizeof(m_gguf));
        memset(&m_stream, 0, sizeof(m_stream));

        asmie_load_options_t lo = asmie_load_default_options();
        lo.verify_crc = 1U;
        CHECK_COND(asmie_model_load_file(&m_asmie, p_asmie, &lo) == ASMIE_OK, "load %s failed", p_asmie);
        CHECK_COND(asmie_model_load_file(&m_gguf,  p_gguf,  &lo) == ASMIE_OK, "load %s failed", p_gguf);

        lo.use_mmap = 0U; lo.stream_layers = 1U;
        CHECK_COND(asmie_model_load_file(&m_stream, p_asmie, &lo) == ASMIE_OK, "stream load %s failed", p_asmie);

        run_shared_model_torture_one(&m_asmie,  "shared-mmap-asmie");
        run_shared_model_torture_one(&m_gguf,   "shared-mmap-gguf");
        run_shared_model_torture_one(&m_stream, "shared-stream-asmie");

        asmie_model_free(&m_asmie);
        asmie_model_free(&m_gguf);
        asmie_model_free(&m_stream);
    }

    /* PART C1: Full-dtype export round-trip */
    test_export_roundtrip_all_dtypes(tdir);

    /* PART C2: 1,000-Payload Randomized Format Mutation Fuzzer */
    printf("  [PART C2] 1,000-Payload Randomized Format Mutation Fuzzer (all 5 formats + exact-size ASan truncations)...\n");
    {
        struct {
            const char    *fname;
            asmie_format_t fmt;
            uint8_t       *data;
            size_t         size;
        } seeds[6] = {
            {"tiny_llama_f32.asmie",   ASMIE_FMT_ASMIE,       NULL, 0U},
            {"tiny_llama.gguf",        ASMIE_FMT_GGUF,        NULL, 0U},
            {"tiny_llama.safetensors", ASMIE_FMT_SAFETENSORS, NULL, 0U},
            {"tiny_llama.onnx",        ASMIE_FMT_ONNX,        NULL, 0U},
            {"tiny_llama.bin",         ASMIE_FMT_LLAMA2C,     NULL, 0U},
            {"tiny_llama_q80.bin",     ASMIE_FMT_LLAMA2C,     NULL, 0U},
        };

        for (size_t si = 0U; si < 6U; si++) {
            char path[512];
            snprintf(path, sizeof(path), "%s/%s", tdir, seeds[si].fname);
            seeds[si].data = read_file_bytes(path, &seeds[si].size);
            CHECK_COND(seeds[si].data != NULL && seeds[si].size > 64U,
                       "seed load %s failed", seeds[si].fname);
        }

        uint64_t rng = UINT64_C(0x1000F0225EEDCAFE);
        int      survived = 0;

        for (int iter = 0; iter < 1000; iter++) {
            size_t si = (size_t)iter % 6U;
            if (!seeds[si].data) continue;

            uint32_t mode = (uint32_t)(xorshift64(&rng) % 5U);
            size_t   len  = seeds[si].size;

            if (mode == 0U) {
                /* Exact-length truncation (catches ANY 1-byte OOB over-read under ASan/Valgrind!) */
                len = 1U + (size_t)(xorshift64(&rng) % (seeds[si].size < 2048U ? seeds[si].size : 2048U));
            } else if (mode == 1U) {
                /* Random tiny/header truncation */
                len = 1U + (size_t)(xorshift64(&rng) % 256U);
                if (len > seeds[si].size) len = seeds[si].size;
            }

            uint8_t *buf = (uint8_t *)malloc(len);
            if (!buf) abort();
            memcpy(buf, seeds[si].data, len);

            if (mode == 2U) {
                /* 1..4 bit flips in header region [0..min(512, len)) */
                size_t hdr_lim = (len < 512U) ? len : 512U;
                uint32_t nf = 1U + (uint32_t)(xorshift64(&rng) % 4U);
                for (uint32_t f = 0U; f < nf; f++) {
                    size_t pos = (size_t)(xorshift64(&rng) % hdr_lim);
                    buf[pos] ^= (uint8_t)(1U << (xorshift64(&rng) & 7U));
                }
            } else if (mode == 3U) {
                /* Overwrite 4 or 8 bytes with extreme integer edge (0, 0xFF, INT32_MIN, UINT64_MAX) */
                static const uint8_t edge_pat[4][4] = {
                    {0x00, 0x00, 0x00, 0x00},
                    {0xFF, 0xFF, 0xFF, 0xFF},
                    {0x00, 0x00, 0x00, 0x80},
                    {0xFF, 0xFF, 0xFF, 0x7F}
                };
                size_t hdr_lim = (len < 384U) ? len : 384U;
                if (hdr_lim >= 4U) {
                    size_t pos = (size_t)(xorshift64(&rng) % (hdr_lim - 3U));
                    memcpy(buf + pos, edge_pat[xorshift64(&rng) & 3U], 4U);
                }
            } else if (mode == 4U) {
                /* Splice a random 32-byte chunk from a DIFFERENT format into the header! */
                size_t other = (si + 1U + (size_t)(xorshift64(&rng) % 5U)) % 6U;
                if (seeds[other].data && seeds[other].size > 32U && len >= 32U) {
                    size_t src_off = (size_t)(xorshift64(&rng) % (seeds[other].size - 32U));
                    size_t dst_off = (size_t)(xorshift64(&rng) % (len < 256U ? (len - 31U) : 224U));
                    memcpy(buf + dst_off, seeds[other].data + src_off, 32U);
                }
            }

            asmie_io_t io;
            memset(&io, 0, sizeof(io));
            if (asmie_io_from_memory(&io, buf, len, ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) == ASMIE_OK) {
                (void)asmie_format_probe(&io);
                asmie_load_options_t lo = asmie_load_default_options();
                lo.format     = (iter % 4 == 0) ? ASMIE_FMT_AUTO : seeds[si].fmt;
                lo.verify_crc = 1U;
                asmie_model_t mod;
                memset(&mod, 0, sizeof(mod));
                (void)asmie_model_load_io(&mod, &io, &lo);
                asmie_model_free(&mod);
                asmie_io_close(&io);
            }
            free(buf);
            survived++;
        }

        CHECK_COND(survived == 1000, "1000-payload fuzzer completed %d/1000", survived);

        for (size_t si = 0U; si < 6U; si++) free(seeds[si].data);
    }

    remove_tmp_dir(tdir);
}

int main(void) {
    printf("=== ASMIE Differential Kernel Fuzzer, Concurrency Torture & 1000-Payload Mutation Suite ===\n");

    test_diff_kernel_fuzzer();
    test_1000_mutation_and_concurrent();

    printf("=== test_diff_fuzz: %d checks run, %d failed ===\n", g_checks_run, g_checks_fail);
    return (g_checks_fail == 0) ? 0 : 1;
}
