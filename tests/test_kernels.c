/*
 * ASMIE - Assembly Inference Engine
 * tests/test_kernels.c - Exhaustive FP64-Reference & Cross-ISA Kernel Verification Suite
 *
 * Independently verifies EVERY slot in `asmie_kops_t` across all available ISA tiers
 * (ASMIE_ISA_PORTABLE, x86_64 SSE2, x86_64 AVX2+FMA+F16C, and auto-detected ISA)
 * against independent FP64 mathematical oracles and exact integer-sum invariants.
 */

#include "test_compat.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asmie/asmie.h"

/* ============================================================================
 * Test Harness Utilities & Deterministic PRNG
 * ============================================================================ */

static int g_tests_run    = 0;
static int g_tests_failed = 0;

#define CHECK_COND(cond, fmt, ...)                                             \
    do {                                                                       \
        g_tests_run++;                                                         \
        if (!(cond)) {                                                         \
            g_tests_failed++;                                                  \
            fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n",                       \
                    __FILE__, __LINE__, __VA_ARGS__);                          \
        }                                                                      \
    } while (0)

#define CHECK_MSG(cond, msg)                                                   \
    do {                                                                       \
        g_tests_run++;                                                         \
        if (!(cond)) {                                                         \
            g_tests_failed++;                                                  \
            fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);  \
        }                                                                      \
    } while (0)

static uint64_t g_rng = UINT64_C(0x9E3779B97F4A7C15);

static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * UINT64_C(2685821657736338717);
}

static float rng_f32(float lo, float hi) {
    double u = (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static int32_t rng_i32(int32_t lo, int32_t hi) {
    uint64_t span = (uint64_t)((int64_t)hi - (int64_t)lo + 1);
    return (int32_t)((int64_t)lo + (int64_t)(rng_next() % span));
}

static void *alloc_aligned(size_t align, size_t size) {
    return asmie_test_aligned_alloc(align, size);
}

static double vec_max_rel_err_scaled(const float *got, const double *ref, size_t n,
                                     double l1_scale, double *max_abs_out) {
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) {
            if (max_abs_out) {
                *max_abs_out = INFINITY;
            }
            return INFINITY;
        }
        double a = fabs((double)got[i] - ref[i]);
        double r = fabs(ref[i]);
        if (a > max_abs) {
            max_abs = a;
        }
        if (r > max_ref) {
            max_ref = r;
        }
    }
    if (max_abs_out) {
        *max_abs_out = max_abs;
    }
    double denom = max_ref;
    if (0.01 * l1_scale > denom) {
        denom = 0.01 * l1_scale;
    }
    if (denom < 1e-7) {
        return max_abs;
    }
    return max_abs / denom;
}

static double vec_max_rel_err(const float *got, const double *ref, size_t n,
                              double *max_abs_out) {
    return vec_max_rel_err_scaled(got, ref, n, 0.0, max_abs_out);
}

static double vec_f32_max_rel_err(const float *a, const float *b, size_t n) {
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            return INFINITY;
        }
        double d = fabs((double)a[i] - (double)b[i]);
        double r = fabs((double)b[i]);
        if (d > max_abs) {
            max_abs = d;
        }
        if (r > max_ref) {
            max_ref = r;
        }
    }
    if (max_ref < 1e-7) {
        return max_abs;
    }
    return max_abs / max_ref;
}

/* ============================================================================
 * Independent FP64 Reference Quantization Decoders & Block Generators
 * ============================================================================ */

static void ref_dequant_q8_0(double *dst, const asmie_block_q8_0_t *blk, size_t n) {
    size_t nb = n / ASMIE_QK_Q8_0;
    for (size_t b = 0; b < nb; b++) {
        double d = (double)asmie_f16_to_f32(blk[b].d);
        for (size_t i = 0; i < ASMIE_QK_Q8_0; i++) {
            dst[b * ASMIE_QK_Q8_0 + i] = d * (double)blk[b].qs[i];
        }
    }
}

static void ref_dequant_q4_0(double *dst, const asmie_block_q4_0_t *blk, size_t n) {
    size_t nb = n / ASMIE_QK_Q4_0;
    for (size_t b = 0; b < nb; b++) {
        double d = (double)asmie_f16_to_f32(blk[b].d);
        for (size_t j = 0; j < 16; j++) {
            int lo = (int)(blk[b].qs[j] & 0x0FU) - 8;
            int hi = (int)(blk[b].qs[j] >> 4) - 8;
            dst[b * 32U + j]       = d * (double)lo;
            dst[b * 32U + j + 16U] = d * (double)hi;
        }
    }
}

static void ref_dequant_q4_1(double *dst, const asmie_block_q4_1_t *blk, size_t n) {
    size_t nb = n / ASMIE_QK_Q4_1;
    for (size_t b = 0; b < nb; b++) {
        double d = (double)asmie_f16_to_f32(blk[b].d);
        double m = (double)asmie_f16_to_f32(blk[b].m);
        for (size_t j = 0; j < 16; j++) {
            int lo = (int)(blk[b].qs[j] & 0x0FU);
            int hi = (int)(blk[b].qs[j] >> 4);
            dst[b * 32U + j]       = d * (double)lo + m;
            dst[b * 32U + j + 16U] = d * (double)hi + m;
        }
    }
}

static void ref_get_scale_min_k4(int j, const uint8_t *q, uint8_t *sc, uint8_t *mn) {
    if (j < 4) {
        *sc = (uint8_t)(q[j] & 63U);
        *mn = (uint8_t)(q[j + 4] & 63U);
    } else {
        *sc = (uint8_t)((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        *mn = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void ref_dequant_q4_k(double *dst, const asmie_block_q4_k_t *blk, size_t n) {
    size_t nb = n / ASMIE_QK_Q4_K;
    for (size_t b = 0; b < nb; b++) {
        double d    = (double)asmie_f16_to_f32(blk[b].d);
        double dmin = (double)asmie_f16_to_f32(blk[b].dmin);
        for (int c = 0; c < 4; c++) {
            uint8_t sc0, mn0, sc1, mn1;
            ref_get_scale_min_k4(2 * c,     blk[b].scales, &sc0, &mn0);
            ref_get_scale_min_k4(2 * c + 1, blk[b].scales, &sc1, &mn1);
            double d1 = d * (double)sc0;
            double m1 = dmin * (double)mn0;
            double d2 = d * (double)sc1;
            double m2 = dmin * (double)mn1;
            const uint8_t *q = blk[b].qs + 32 * c;
            for (int l = 0; l < 32; l++) {
                dst[b * 256U + (size_t)(64 * c + l)]      = d1 * (double)(q[l] & 0x0FU) - m1;
                dst[b * 256U + (size_t)(64 * c + 32 + l)] = d2 * (double)(q[l] >> 4)    - m2;
            }
        }
    }
}

static void ref_dequant_q6_k(double *dst, const asmie_block_q6_k_t *blk, size_t n) {
    size_t nb = n / ASMIE_QK_Q6_K;
    for (size_t b = 0; b < nb; b++) {
        double d = (double)asmie_f16_to_f32(blk[b].d);
        const uint8_t *ql = blk[b].ql;
        const uint8_t *qh = blk[b].qh;
        const int8_t  *sc = blk[b].scales;
        double *y = dst + b * 256U;
        for (int h = 0; h < 2; h++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int q1 = (int)((ql[l +  0] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                int q3 = (int)((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                y[l +  0] = d * (double)sc[is + 0] * (double)q1;
                y[l + 32] = d * (double)sc[is + 2] * (double)q2;
                y[l + 64] = d * (double)sc[is + 4] * (double)q3;
                y[l + 96] = d * (double)sc[is + 6] * (double)q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static void ref_dequant_q8_k(double *dst, const asmie_block_q8_k_t *blk, size_t n) {
    size_t nb = n / ASMIE_QK_Q8_K;
    for (size_t b = 0; b < nb; b++) {
        double d = (double)blk[b].d;
        for (size_t i = 0; i < 256U; i++) {
            dst[b * 256U + i] = d * (double)blk[b].qs[i];
        }
    }
}

static void ref_dequant_tq1_58(double *dst, const asmie_block_tq1_58_t *blk, size_t n) {
    static const int8_t t_dec[9][2] = {
        {-1, -1}, {-1, 0}, {-1, 1},
        { 0, -1}, { 0, 0}, { 0, 1},
        { 1, -1}, { 1, 0}, { 1, 1}
    };
    size_t nb = n / ASMIE_QK_TQ1_58;
    for (size_t b = 0; b < nb; b++) {
        double d = (double)asmie_f16_to_f32(blk[b].d);
        for (size_t j = 0; j < 32U; j++) {
            uint8_t lo = (uint8_t)(blk[b].qs[j] & 0x0FU);
            uint8_t hi = (uint8_t)(blk[b].qs[j] >> 4);
            dst[b * 128U + 2U * j + 0U]  = d * (double)t_dec[lo][0];
            dst[b * 128U + 2U * j + 1U]  = d * (double)t_dec[lo][1];
            dst[b * 128U + 2U * j + 64U] = d * (double)t_dec[hi][0];
            dst[b * 128U + 2U * j + 65U] = d * (double)t_dec[hi][1];
        }
    }
}

static void ref_lut_build_tq1_58(asmie_lut_block_tq1_58_t *out, const float *x, size_t k) {
    size_t nb = k / ASMIE_QK_TQ1_58;
    for (size_t b = 0; b < nb; b++) {
        const float *xb = x + b * 128U;
        float amax = 0.0f;
        for (size_t i = 0; i < 128U; i++) {
            float v = fabsf(xb[i]);
            if (v > amax) {
                amax = v;
            }
        }
        float d  = amax / 63.0f;
        float id = (amax > 0.0f) ? (63.0f / amax) : 0.0f;
        int8_t q[128];
        float sum_x = 0.0f;
        for (size_t i = 0; i < 128U; i++) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 63) {
                v = 63;
            }
            if (v < -63) {
                v = -63;
            }
            q[i] = (int8_t)v;
            sum_x += (float)v;
        }
        memset(&out[b], 0, sizeof(asmie_lut_block_tq1_58_t));
        out[b].d     = d;
        out[b].sum_x = sum_x;
        for (size_t p = 0; p < 64U; p++) {
            int8_t a = q[2U * p];
            int8_t bv = q[2U * p + 1U];
            out[b].lut[p][0] = (int8_t)(-a - bv);
            out[b].lut[p][1] = (int8_t)(-a);
            out[b].lut[p][2] = (int8_t)(-a + bv);
            out[b].lut[p][3] = (int8_t)(-bv);
            out[b].lut[p][4] = 0;
            out[b].lut[p][5] = bv;
            out[b].lut[p][6] = (int8_t)(a - bv);
            out[b].lut[p][7] = a;
            out[b].lut[p][8] = (int8_t)(a + bv);
            for (size_t e = 9U; e < 16U; e++) {
                out[b].lut[p][e] = 0;
            }
        }
    }
}

static void ref_pack_tile_tq1_58(asmie_tile_tq1_58_t *tile_out,
                                 const asmie_block_tq1_58_t *blocks_16rows,
                                 size_t k) {
    size_t nb = k / ASMIE_QK_TQ1_58;
    for (size_t b = 0; b < nb; b++) {
        asmie_tile_tq1_58_t *t = &tile_out[b];
        memset(t, 0, sizeof(*t));
        for (size_t r = 0; r < 16U; r++) {
            const asmie_block_tq1_58_t *blk = &blocks_16rows[r * nb + b];
            t->d[r] = blk->d;
            uint8_t pairs[64];
            for (size_t j = 0; j < 32U; j++) {
                pairs[j]       = (uint8_t)(blk->qs[j] & 0x0FU);
                pairs[j + 32U] = (uint8_t)(blk->qs[j] >> 4);
            }
            for (size_t g = 0; g < 16U; g++) {
                t->qs[g][r]       = (uint8_t)((pairs[4U * g + 2U] << 4) | pairs[4U * g + 0U]);
                t->qs[g][16U + r] = (uint8_t)((pairs[4U * g + 3U] << 4) | pairs[4U * g + 1U]);
            }
        }
    }
}

static double ref_dot_tq1_58_row_lut(const asmie_block_tq1_58_t *w,
                                     const asmie_lut_block_tq1_58_t *lut,
                                     size_t k) {
    size_t nb = k / ASMIE_QK_TQ1_58;
    double acc = 0.0;
    for (size_t b = 0; b < nb; b++) {
        int32_t isum = 0;
        for (size_t j = 0; j < 32U; j++) {
            uint8_t lo = (uint8_t)(w[b].qs[j] & 0x0FU);
            uint8_t hi = (uint8_t)(w[b].qs[j] >> 4);
            isum += (int32_t)lut[b].lut[j][lo];
            isum += (int32_t)lut[b].lut[j + 32U][hi];
        }
        acc += (double)isum * (double)asmie_f16_to_f32(w[b].d) * (double)lut[b].d;
    }
    return acc;
}

static void fill_rand_f32(float *dst, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = rng_f32(lo, hi);
    }
}

static void fill_rand_q8_0(asmie_block_q8_0_t *dst, size_t n_blocks, int allow_neg128) {
    for (size_t b = 0; b < n_blocks; b++) {
        dst[b].d = asmie_f32_to_f16(rng_f32(0.01f, 0.5f));
        for (size_t i = 0; i < 32U; i++) {
            dst[b].qs[i] = (int8_t)rng_i32(allow_neg128 ? -128 : -127, 127);
        }
    }
}

static void fill_rand_q4_0(asmie_block_q4_0_t *dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        dst[b].d = asmie_f32_to_f16(rng_f32(0.01f, 0.5f));
        for (size_t i = 0; i < 16U; i++) {
            uint8_t lo = (uint8_t)rng_i32(0, 15);
            uint8_t hi = (uint8_t)rng_i32(0, 15);
            dst[b].qs[i] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static void fill_rand_q4_1(asmie_block_q4_1_t *dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        dst[b].d = asmie_f32_to_f16(rng_f32(0.01f, 0.5f));
        dst[b].m = asmie_f32_to_f16(rng_f32(-0.5f, 0.5f));
        for (size_t i = 0; i < 16U; i++) {
            uint8_t lo = (uint8_t)rng_i32(0, 15);
            uint8_t hi = (uint8_t)rng_i32(0, 15);
            dst[b].qs[i] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static void fill_rand_q4_k(asmie_block_q4_k_t *dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        dst[b].d    = asmie_f32_to_f16(rng_f32(0.01f, 0.25f));
        dst[b].dmin = asmie_f32_to_f16(rng_f32(0.005f, 0.15f));
        for (size_t i = 0; i < 12U; i++) {
            dst[b].scales[i] = (uint8_t)rng_i32(0, 255);
        }
        for (size_t i = 0; i < 128U; i++) {
            dst[b].qs[i] = (uint8_t)rng_i32(0, 255);
        }
    }
}

static void fill_rand_q6_k(asmie_block_q6_k_t *dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        dst[b].d = asmie_f32_to_f16(rng_f32(0.005f, 0.1f));
        for (size_t i = 0; i < 128U; i++) {
            dst[b].ql[i] = (uint8_t)rng_i32(0, 255);
        }
        for (size_t i = 0; i < 64U; i++) {
            dst[b].qh[i] = (uint8_t)rng_i32(0, 255);
        }
        for (size_t i = 0; i < 16U; i++) {
            dst[b].scales[i] = (int8_t)rng_i32(-64, 64);
        }
    }
}

static void fill_rand_q8_k(asmie_block_q8_k_t *dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        dst[b].d = rng_f32(0.01f, 0.5f);
        for (int sb = 0; sb < 16; sb++) {
            int16_t s = 0;
            for (int i = 0; i < 16; i++) {
                int8_t v = (int8_t)rng_i32(-127, 127);
                dst[b].qs[sb * 16 + i] = v;
                s = (int16_t)(s + v);
            }
            dst[b].bsums[sb] = s;
        }
    }
}

static void fill_rand_tq1_58(asmie_block_tq1_58_t *dst, size_t n_blocks, int unit_scale) {
    for (size_t b = 0; b < n_blocks; b++) {
        dst[b].d = unit_scale ? asmie_f32_to_f16(1.0f)
                              : asmie_f32_to_f16(rng_f32(0.05f, 0.8f));
        for (size_t j = 0; j < 32U; j++) {
            uint8_t lo = (uint8_t)rng_i32(0, 8);
            uint8_t hi = (uint8_t)rng_i32(0, 8);
            dst[b].qs[j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

/* ============================================================================
 * 1. VTable Completeness Audit (All 57 Slots Non-NULL)
 * ============================================================================ */

static void test_kops_all_non_null(const asmie_kops_t *k, const char *tag) {
    CHECK_COND(k->backend_name != NULL, "[%s] backend_name is NULL", tag);
    CHECK_COND(k->vec_dot_f32 != NULL, "[%s] vec_dot_f32 NULL", tag);
    CHECK_COND(k->vec_dot_f16 != NULL, "[%s] vec_dot_f16 NULL", tag);
    CHECK_COND(k->vec_dot_bf16 != NULL, "[%s] vec_dot_bf16 NULL", tag);
    CHECK_COND(k->vec_dot_q8_0_q8_0 != NULL, "[%s] vec_dot_q8_0_q8_0 NULL", tag);
    CHECK_COND(k->vec_dot_q4_0_q8_0 != NULL, "[%s] vec_dot_q4_0_q8_0 NULL", tag);
    CHECK_COND(k->vec_dot_q4_1_q8_0 != NULL, "[%s] vec_dot_q4_1_q8_0 NULL", tag);
    CHECK_COND(k->vec_dot_q4_k_q8_0 != NULL, "[%s] vec_dot_q4_k_q8_0 NULL", tag);
    CHECK_COND(k->vec_dot_q6_k_q8_0 != NULL, "[%s] vec_dot_q6_k_q8_0 NULL", tag);
    CHECK_COND(k->vec_dot_q4_k_q8_k != NULL, "[%s] vec_dot_q4_k_q8_k NULL", tag);
    CHECK_COND(k->vec_dot_q6_k_q8_k != NULL, "[%s] vec_dot_q6_k_q8_k NULL", tag);
    CHECK_COND(k->vec_dot_tq1_58_lut != NULL, "[%s] vec_dot_tq1_58_lut NULL", tag);

    CHECK_COND(k->gemv_f32 != NULL, "[%s] gemv_f32 NULL", tag);
    CHECK_COND(k->gemv_f16 != NULL, "[%s] gemv_f16 NULL", tag);
    CHECK_COND(k->gemv_bf16 != NULL, "[%s] gemv_bf16 NULL", tag);
    CHECK_COND(k->gemv_q8_0_q8_0 != NULL, "[%s] gemv_q8_0_q8_0 NULL", tag);
    CHECK_COND(k->gemv_q4_0_q8_0 != NULL, "[%s] gemv_q4_0_q8_0 NULL", tag);
    CHECK_COND(k->gemv_q4_1_q8_0 != NULL, "[%s] gemv_q4_1_q8_0 NULL", tag);
    CHECK_COND(k->gemv_q4_k_q8_0 != NULL, "[%s] gemv_q4_k_q8_0 NULL", tag);
    CHECK_COND(k->gemv_q6_k_q8_0 != NULL, "[%s] gemv_q6_k_q8_0 NULL", tag);
    CHECK_COND(k->gemv_q4_k_q8_k != NULL, "[%s] gemv_q4_k_q8_k NULL", tag);
    CHECK_COND(k->gemv_q6_k_q8_k != NULL, "[%s] gemv_q6_k_q8_k NULL", tag);
    CHECK_COND(k->gemv_tq1_58_lut != NULL, "[%s] gemv_tq1_58_lut NULL", tag);

    CHECK_COND(k->fused_gate_up_swiglu_f32 != NULL, "[%s] fused_gate_up_swiglu_f32 NULL", tag);
    CHECK_COND(k->fused_gate_up_swiglu_q8_0 != NULL, "[%s] fused_gate_up_swiglu_q8_0 NULL", tag);
    CHECK_COND(k->fused_gate_up_swiglu_q4_0 != NULL, "[%s] fused_gate_up_swiglu_q4_0 NULL", tag);
    CHECK_COND(k->fused_gate_up_swiglu_tq1_58 != NULL, "[%s] fused_gate_up_swiglu_tq1_58 NULL", tag);

    CHECK_COND(k->gemm_tiled_f32 != NULL, "[%s] gemm_tiled_f32 NULL", tag);
    CHECK_COND(k->gemm_tiled_q4_0_q8_0 != NULL, "[%s] gemm_tiled_q4_0_q8_0 NULL", tag);
    CHECK_COND(k->gemm_tiled_q8_0_q8_0 != NULL, "[%s] gemm_tiled_q8_0_q8_0 NULL", tag);

    CHECK_COND(k->rmsnorm_f32 != NULL, "[%s] rmsnorm_f32 NULL", tag);
    CHECK_COND(k->rmsnorm_quant_q8_0 != NULL, "[%s] rmsnorm_quant_q8_0 NULL", tag);
    CHECK_COND(k->layernorm_f32 != NULL, "[%s] layernorm_f32 NULL", tag);

    CHECK_COND(k->swiglu_f32 != NULL, "[%s] swiglu_f32 NULL", tag);
    CHECK_COND(k->geglu_f32 != NULL, "[%s] geglu_f32 NULL", tag);
    CHECK_COND(k->silu_f32 != NULL, "[%s] silu_f32 NULL", tag);
    CHECK_COND(k->gelu_f32 != NULL, "[%s] gelu_f32 NULL", tag);
    CHECK_COND(k->relu2_f32 != NULL, "[%s] relu2_f32 NULL", tag);
    CHECK_COND(k->softmax_f32 != NULL, "[%s] softmax_f32 NULL", tag);
    CHECK_COND(k->rope_f32 != NULL, "[%s] rope_f32 NULL", tag);
    CHECK_COND(k->flash_attn_head_f32 != NULL, "[%s] flash_attn_head_f32 NULL", tag);
    CHECK_COND(k->ssm_scan_step_f32 != NULL, "[%s] ssm_scan_step_f32 NULL", tag);

    CHECK_COND(k->quantize_row_q8_0 != NULL, "[%s] quantize_row_q8_0 NULL", tag);
    CHECK_COND(k->quantize_row_q8_k != NULL, "[%s] quantize_row_q8_k NULL", tag);
    CHECK_COND(k->quantize_row_i8 != NULL, "[%s] quantize_row_i8 NULL", tag);
    CHECK_COND(k->dequantize_row_f16 != NULL, "[%s] dequantize_row_f16 NULL", tag);
    CHECK_COND(k->dequantize_row_bf16 != NULL, "[%s] dequantize_row_bf16 NULL", tag);
    CHECK_COND(k->dequantize_row_q8_0 != NULL, "[%s] dequantize_row_q8_0 NULL", tag);
    CHECK_COND(k->dequantize_row_q4_0 != NULL, "[%s] dequantize_row_q4_0 NULL", tag);
    CHECK_COND(k->dequantize_row_q4_1 != NULL, "[%s] dequantize_row_q4_1 NULL", tag);
    CHECK_COND(k->dequantize_row_q4_k != NULL, "[%s] dequantize_row_q4_k NULL", tag);
    CHECK_COND(k->dequantize_row_q6_k != NULL, "[%s] dequantize_row_q6_k NULL", tag);
    CHECK_COND(k->dequantize_row_tq1_58 != NULL, "[%s] dequantize_row_tq1_58 NULL", tag);
    CHECK_COND(k->lut_build_tq1_58 != NULL, "[%s] lut_build_tq1_58 NULL", tag);
    CHECK_COND(k->pack_tile_tq1_58 != NULL, "[%s] pack_tile_tq1_58 NULL", tag);

    CHECK_COND(k->vec_add_f32 != NULL, "[%s] vec_add_f32 NULL", tag);
    CHECK_COND(k->vec_fma_scale_f32 != NULL, "[%s] vec_fma_scale_f32 NULL", tag);
    CHECK_COND(k->spin_barrier_wait != NULL, "[%s] spin_barrier_wait NULL", tag);
}

/* ============================================================================
 * 2. Float Dot & GEMV (F32, F16, BF16) Across All Edge Dimensions
 * ============================================================================ */

static void test_float_dots_and_gemv(const asmie_kops_t *k, const char *tag) {
    static const size_t k_sizes[] = {1, 7, 15, 31, 32, 33, 64, 128, 256, 512};
    static const size_t m_sizes[] = {1, 3, 4, 15, 16, 17, 64};

    /* vec_dot_f32, vec_dot_f16, vec_dot_bf16 */
    for (size_t ki = 0; ki < sizeof(k_sizes) / sizeof(k_sizes[0]); ki++) {
        size_t n = k_sizes[ki];
        float        *wf32 = (float *)alloc_aligned(64, n * sizeof(float));
        float        *x    = (float *)alloc_aligned(64, n * sizeof(float));
        asmie_f16_t  *wf16 = (asmie_f16_t *)alloc_aligned(64, n * sizeof(asmie_f16_t));
        asmie_bf16_t *wbf  = (asmie_bf16_t *)alloc_aligned(64, n * sizeof(asmie_bf16_t));

        fill_rand_f32(wf32, n, -1.5f, 1.5f);
        fill_rand_f32(x, n, -1.5f, 1.5f);

        double ref_f32 = 0.0, ref_f16 = 0.0, ref_bf = 0.0;
        double l1_f32  = 0.0, l1_f16  = 0.0, l1_bf  = 0.0;
        for (size_t i = 0; i < n; i++) {
            wf16[i] = asmie_f32_to_f16(wf32[i]);
            wbf[i]  = asmie_f32_to_bf16(wf32[i]);
            double p32 = (double)wf32[i] * (double)x[i];
            double p16 = (double)asmie_f16_to_f32(wf16[i]) * (double)x[i];
            double pbf = (double)asmie_bf16_to_f32(wbf[i]) * (double)x[i];
            ref_f32 += p32; l1_f32 += fabs(p32);
            ref_f16 += p16; l1_f16 += fabs(p16);
            ref_bf  += pbf; l1_bf  += fabs(pbf);
        }

        float out_f32 = 0.0f, out_f16 = 0.0f, out_bf = 0.0f;
        k->vec_dot_f32(&out_f32, wf32, x, n);
        k->vec_dot_f16(&out_f16, wf16, x, n);
        k->vec_dot_bf16(&out_bf, wbf, x, n);

        double e_f32 = vec_max_rel_err_scaled(&out_f32, &ref_f32, 1, l1_f32, NULL);
        double e_f16 = vec_max_rel_err_scaled(&out_f16, &ref_f16, 1, l1_f16, NULL);
        double e_bf  = vec_max_rel_err_scaled(&out_bf,  &ref_bf,  1, l1_bf,  NULL);

        CHECK_COND(e_f32 < 1e-5, "[%s] vec_dot_f32 n=%zu rel_err=%.3e (got=%.6f ref=%.6f)",
                   tag, n, e_f32, (double)out_f32, ref_f32);
        CHECK_COND(e_f16 < 1e-5, "[%s] vec_dot_f16 n=%zu rel_err=%.3e (got=%.6f ref=%.6f)",
                   tag, n, e_f16, (double)out_f16, ref_f16);
        CHECK_COND(e_bf  < 1e-5, "[%s] vec_dot_bf16 n=%zu rel_err=%.3e (got=%.6f ref=%.6f)",
                   tag, n, e_bf,  (double)out_bf,  ref_bf);

        asmie_test_aligned_free(wf32);
        asmie_test_aligned_free(x);
        asmie_test_aligned_free(wf16);
        asmie_test_aligned_free(wbf);
    }

    /* gemv_f32, gemv_f16, gemv_bf16 across all m x k edge combos */
    static const size_t gemv_k[] = {1, 7, 15, 31, 32, 33, 64, 128, 256};
    for (size_t mi = 0; mi < sizeof(m_sizes) / sizeof(m_sizes[0]); mi++) {
        size_t m = m_sizes[mi];
        for (size_t ki = 0; ki < sizeof(gemv_k) / sizeof(gemv_k[0]); ki++) {
            size_t n = gemv_k[ki];
            float        *wf32 = (float *)alloc_aligned(64, m * n * sizeof(float));
            asmie_f16_t  *wf16 = (asmie_f16_t *)alloc_aligned(64, m * n * sizeof(asmie_f16_t));
            asmie_bf16_t *wbf  = (asmie_bf16_t *)alloc_aligned(64, m * n * sizeof(asmie_bf16_t));
            float        *x    = (float *)alloc_aligned(64, n * sizeof(float));
            float        *y32  = (float *)alloc_aligned(64, m * sizeof(float));
            float        *y16  = (float *)alloc_aligned(64, m * sizeof(float));
            float        *ybf  = (float *)alloc_aligned(64, m * sizeof(float));
            double       *r32  = (double *)alloc_aligned(64, m * sizeof(double));
            double       *r16  = (double *)alloc_aligned(64, m * sizeof(double));
            double       *rbf  = (double *)alloc_aligned(64, m * sizeof(double));

            fill_rand_f32(wf32, m * n, -1.0f, 1.0f);
            fill_rand_f32(x, n, -1.0f, 1.0f);

            double gl32 = 0.0, gl16 = 0.0, glbf = 0.0;
            for (size_t r = 0; r < m; r++) {
                double s32 = 0.0, s16 = 0.0, sbf = 0.0;
                double a32 = 0.0, a16 = 0.0, abf = 0.0;
                for (size_t c = 0; c < n; c++) {
                    float wv = wf32[r * n + c];
                    wf16[r * n + c] = asmie_f32_to_f16(wv);
                    wbf[r * n + c]  = asmie_f32_to_bf16(wv);
                    double p32 = (double)wv * (double)x[c];
                    double p16 = (double)asmie_f16_to_f32(wf16[r * n + c]) * (double)x[c];
                    double pbf = (double)asmie_bf16_to_f32(wbf[r * n + c]) * (double)x[c];
                    s32 += p32; a32 += fabs(p32);
                    s16 += p16; a16 += fabs(p16);
                    sbf += pbf; abf += fabs(pbf);
                }
                r32[r] = s32; if (a32 > gl32) gl32 = a32;
                r16[r] = s16; if (a16 > gl16) gl16 = a16;
                rbf[r] = sbf; if (abf > glbf) glbf = abf;
            }

            k->gemv_f32(y32, wf32, x, m, n);
            k->gemv_f16(y16, wf16, x, m, n);
            k->gemv_bf16(ybf, wbf, x, m, n);

            double e32 = vec_max_rel_err_scaled(y32, r32, m, gl32, NULL);
            double e16 = vec_max_rel_err_scaled(y16, r16, m, gl16, NULL);
            double ebf = vec_max_rel_err_scaled(ybf, rbf, m, glbf, NULL);
            CHECK_COND(e32 < 1e-5, "[%s] gemv_f32 (%zux%zu) rel_err=%.3e", tag, m, n, e32);
            CHECK_COND(e16 < 1e-5, "[%s] gemv_f16 (%zux%zu) rel_err=%.3e", tag, m, n, e16);
            CHECK_COND(ebf < 1e-5, "[%s] gemv_bf16 (%zux%zu) rel_err=%.3e", tag, m, n, ebf);

            asmie_test_aligned_free(wf32); asmie_test_aligned_free(wf16); asmie_test_aligned_free(wbf); asmie_test_aligned_free(x);
            asmie_test_aligned_free(y32);  asmie_test_aligned_free(y16);  asmie_test_aligned_free(ybf);
            asmie_test_aligned_free(r32);  asmie_test_aligned_free(r16);  asmie_test_aligned_free(rbf);
        }
    }
}

/* ============================================================================
 * 3. Quantized Dot & GEMV (Q8_0, Q4_0, Q4_1, Q4_K, Q6_K, Q8_K)
 * ============================================================================ */

static void test_quant_dots_and_gemv(const asmie_kops_t *k, const char *tag) {
    static const size_t m_sizes[]   = {1, 3, 4, 15, 16, 17, 64};
    static const size_t k32_sizes[] = {32, 64, 128, 256, 512};
    static const size_t k256_sizes[] = {256, 512};

    /* Q8_0, Q4_0, Q4_1 (QK=32) */
    for (size_t ki = 0; ki < sizeof(k32_sizes) / sizeof(k32_sizes[0]); ki++) {
        size_t n = k32_sizes[ki];
        size_t nb = n / 32U;
        asmie_block_q8_0_t *xq8 = (asmie_block_q8_0_t *)alloc_aligned(64, nb * sizeof(*xq8));
        double *xd = (double *)alloc_aligned(64, n * sizeof(double));
        fill_rand_q8_0(xq8, nb, 0); /* activations in [-127, 127] */
        ref_dequant_q8_0(xd, xq8, n);

        /* Test single-row vec_dot_* + exact-integer Q8_0 with -128 edge weight */
        asmie_block_q8_0_t *wq8 = (asmie_block_q8_0_t *)alloc_aligned(64, nb * sizeof(*wq8));
        asmie_block_q4_0_t *wq4 = (asmie_block_q4_0_t *)alloc_aligned(64, nb * sizeof(*wq4));
        asmie_block_q4_1_t *wq41 = (asmie_block_q4_1_t *)alloc_aligned(64, nb * sizeof(*wq41));
        double *wd = (double *)alloc_aligned(64, n * sizeof(double));

        fill_rand_q8_0(wq8, nb, 1); /* allow -128 in weights! */
        wq8[0].qs[0] = -128;        /* force -128 edge case explicitly */
        wq8[0].qs[1] = -128;
        fill_rand_q4_0(wq4, nb);
        fill_rand_q4_1(wq41, nb);

        double r8 = 0.0, r4 = 0.0, r41 = 0.0;
        double l1_8 = 0.0, l1_4 = 0.0, l1_41 = 0.0;
        ref_dequant_q8_0(wd, wq8, n);
        for (size_t i = 0; i < n; i++) { r8 += wd[i] * xd[i]; l1_8 += fabs(wd[i] * xd[i]); }
        ref_dequant_q4_0(wd, wq4, n);
        for (size_t i = 0; i < n; i++) { r4 += wd[i] * xd[i]; l1_4 += fabs(wd[i] * xd[i]); }
        ref_dequant_q4_1(wd, wq41, n);
        for (size_t i = 0; i < n; i++) { r41 += wd[i] * xd[i]; l1_41 += fabs(wd[i] * xd[i]); }

        float o8 = 0.0f, o4 = 0.0f, o41 = 0.0f;
        k->vec_dot_q8_0_q8_0(&o8, wq8, xq8, n);
        k->vec_dot_q4_0_q8_0(&o4, wq4, xq8, n);
        k->vec_dot_q4_1_q8_0(&o41, wq41, xq8, n);

        double e8  = vec_max_rel_err_scaled(&o8,  &r8,  1, l1_8,  NULL);
        double e4  = vec_max_rel_err_scaled(&o4,  &r4,  1, l1_4,  NULL);
        double e41 = vec_max_rel_err_scaled(&o41, &r41, 1, l1_41, NULL);
        CHECK_COND(e8  < 1e-5, "[%s] vec_dot_q8_0_q8_0 n=%zu rel_err=%.3e", tag, n, e8);
        CHECK_COND(e4  < 1e-5, "[%s] vec_dot_q4_0_q8_0 n=%zu rel_err=%.3e", tag, n, e4);
        CHECK_COND(e41 < 1e-5, "[%s] vec_dot_q4_1_q8_0 n=%zu rel_err=%.3e", tag, n, e41);

        /* Bit-exact integer dot verification (unit scales d=1.0, m=1.0 -> exact integer float) */
        for (size_t b = 0; b < nb; b++) {
            xq8[b].d  = asmie_f32_to_f16(1.0f);
            wq8[b].d  = asmie_f32_to_f16(1.0f);
            wq4[b].d  = asmie_f32_to_f16(1.0f);
            wq41[b].d = asmie_f32_to_f16(1.0f);
            wq41[b].m = asmie_f32_to_f16(1.0f);
        }
        ref_dequant_q8_0(xd, xq8, n);
        r8 = 0.0; r4 = 0.0; r41 = 0.0;
        ref_dequant_q8_0(wd, wq8, n);
        for (size_t i = 0; i < n; i++) r8 += wd[i] * xd[i];
        ref_dequant_q4_0(wd, wq4, n);
        for (size_t i = 0; i < n; i++) r4 += wd[i] * xd[i];
        ref_dequant_q4_1(wd, wq41, n);
        for (size_t i = 0; i < n; i++) r41 += wd[i] * xd[i];

        k->vec_dot_q8_0_q8_0(&o8, wq8, xq8, n);
        k->vec_dot_q4_0_q8_0(&o4, wq4, xq8, n);
        k->vec_dot_q4_1_q8_0(&o41, wq41, xq8, n);
        CHECK_COND((double)o8  == r8,  "[%s] vec_dot_q8_0_q8_0 bit-exact int mismatch n=%zu (%.1f vs %.1f)", tag, n, (double)o8,  r8);
        CHECK_COND((double)o4  == r4,  "[%s] vec_dot_q4_0_q8_0 bit-exact int mismatch n=%zu (%.1f vs %.1f)", tag, n, (double)o4,  r4);
        CHECK_COND((double)o41 == r41, "[%s] vec_dot_q4_1_q8_0 bit-exact int mismatch n=%zu (%.1f vs %.1f)", tag, n, (double)o41, r41);
        /* Restore random scales for subsequent GEMV checks */
        fill_rand_q8_0(xq8, nb, 0);
        ref_dequant_q8_0(xd, xq8, n);

        asmie_test_aligned_free(wq8); asmie_test_aligned_free(wq4); asmie_test_aligned_free(wq41);

        /* Multi-row GEMV across all m_sizes */
        for (size_t mi = 0; mi < sizeof(m_sizes) / sizeof(m_sizes[0]); mi++) {
            size_t m = m_sizes[mi];
            asmie_block_q8_0_t *mq8  = (asmie_block_q8_0_t *)alloc_aligned(64, m * nb * sizeof(*mq8));
            asmie_block_q4_0_t *mq4  = (asmie_block_q4_0_t *)alloc_aligned(64, m * nb * sizeof(*mq4));
            asmie_block_q4_1_t *mq41 = (asmie_block_q4_1_t *)alloc_aligned(64, m * nb * sizeof(*mq41));
            float  *y8  = (float *)alloc_aligned(64, m * sizeof(float));
            float  *y4  = (float *)alloc_aligned(64, m * sizeof(float));
            float  *y41 = (float *)alloc_aligned(64, m * sizeof(float));
            double *ref8  = (double *)alloc_aligned(64, m * sizeof(double));
            double *ref4  = (double *)alloc_aligned(64, m * sizeof(double));
            double *ref41 = (double *)alloc_aligned(64, m * sizeof(double));

            fill_rand_q8_0(mq8, m * nb, 1);
            fill_rand_q4_0(mq4, m * nb);
            fill_rand_q4_1(mq41, m * nb);

            double ml1_8 = 0.0, ml1_4 = 0.0, ml1_41 = 0.0;
            for (size_t r = 0; r < m; r++) {
                double s = 0.0, l1 = 0.0;
                ref_dequant_q8_0(wd, mq8 + r * nb, n);
                for (size_t c = 0; c < n; c++) { s += wd[c] * xd[c]; l1 += fabs(wd[c] * xd[c]); }
                ref8[r] = s;
                if (l1 > ml1_8) ml1_8 = l1;

                s = 0.0; l1 = 0.0;
                ref_dequant_q4_0(wd, mq4 + r * nb, n);
                for (size_t c = 0; c < n; c++) { s += wd[c] * xd[c]; l1 += fabs(wd[c] * xd[c]); }
                ref4[r] = s;
                if (l1 > ml1_4) ml1_4 = l1;

                s = 0.0; l1 = 0.0;
                ref_dequant_q4_1(wd, mq41 + r * nb, n);
                for (size_t c = 0; c < n; c++) { s += wd[c] * xd[c]; l1 += fabs(wd[c] * xd[c]); }
                ref41[r] = s;
                if (l1 > ml1_41) ml1_41 = l1;
            }

            k->gemv_q8_0_q8_0(y8, mq8, xq8, m, n);
            k->gemv_q4_0_q8_0(y4, mq4, xq8, m, n);
            k->gemv_q4_1_q8_0(y41, mq41, xq8, m, n);

            double a8 = 0.0, a4 = 0.0, a41 = 0.0;
            double re8  = vec_max_rel_err_scaled(y8,  ref8,  m, ml1_8,  &a8);
            double re4  = vec_max_rel_err_scaled(y4,  ref4,  m, ml1_4,  &a4);
            double re41 = vec_max_rel_err_scaled(y41, ref41, m, ml1_41, &a41);
            CHECK_COND(re8  < 1e-5, "[%s] gemv_q8_0_q8_0 (%zux%zu) rel=%.3e abs=%.3e (y0=%.6f r0=%.6f)",
                       tag, m, n, re8,  a8,  (double)y8[0],  ref8[0]);
            CHECK_COND(re4  < 1e-5, "[%s] gemv_q4_0_q8_0 (%zux%zu) rel=%.3e abs=%.3e (y0=%.6f r0=%.6f)",
                       tag, m, n, re4,  a4,  (double)y4[0],  ref4[0]);
            CHECK_COND(re41 < 1e-5, "[%s] gemv_q4_1_q8_0 (%zux%zu) rel=%.3e abs=%.3e (y0=%.6f r0=%.6f)",
                       tag, m, n, re41, a41, (double)y41[0], ref41[0]);

            asmie_test_aligned_free(mq8); asmie_test_aligned_free(mq4); asmie_test_aligned_free(mq41);
            asmie_test_aligned_free(y8); asmie_test_aligned_free(y4); asmie_test_aligned_free(y41);
            asmie_test_aligned_free(ref8); asmie_test_aligned_free(ref4); asmie_test_aligned_free(ref41);
        }

        asmie_test_aligned_free(wd); asmie_test_aligned_free(xd); asmie_test_aligned_free(xq8);
    }

    /* K-quants: Q4_K, Q6_K against BOTH Q8_0 and Q8_K (QK=256) */
    for (size_t ki = 0; ki < sizeof(k256_sizes) / sizeof(k256_sizes[0]); ki++) {
        size_t n    = k256_sizes[ki];
        size_t nb32 = n / 32U;
        size_t nbk  = n / 256U;
        asmie_block_q8_0_t *xq8  = (asmie_block_q8_0_t *)alloc_aligned(64, nb32 * sizeof(*xq8));
        asmie_block_q8_k_t *xq8k = (asmie_block_q8_k_t *)alloc_aligned(64, nbk * sizeof(*xq8k));
        double *xd8  = (double *)alloc_aligned(64, n * sizeof(double));
        double *xd8k = (double *)alloc_aligned(64, n * sizeof(double));
        double *wd   = (double *)alloc_aligned(64, n * sizeof(double));

        fill_rand_q8_0(xq8, nb32, 0);
        fill_rand_q8_k(xq8k, nbk);
        ref_dequant_q8_0(xd8, xq8, n);
        ref_dequant_q8_k(xd8k, xq8k, n);

        /* vec_dot_q4_k / q6_k */
        asmie_block_q4_k_t *w4k = (asmie_block_q4_k_t *)alloc_aligned(64, nbk * sizeof(*w4k));
        asmie_block_q6_k_t *w6k = (asmie_block_q6_k_t *)alloc_aligned(64, nbk * sizeof(*w6k));
        fill_rand_q4_k(w4k, nbk);
        fill_rand_q6_k(w6k, nbk);

        double r4k8 = 0.0, r4kk = 0.0, r6k8 = 0.0, r6kk = 0.0;
        double l1_4k8 = 0.0, l1_4kk = 0.0, l1_6k8 = 0.0, l1_6kk = 0.0;
        ref_dequant_q4_k(wd, w4k, n);
        for (size_t i = 0; i < n; i++) {
            r4k8 += wd[i] * xd8[i];  l1_4k8 += fabs(wd[i] * xd8[i]);
            r4kk += wd[i] * xd8k[i]; l1_4kk += fabs(wd[i] * xd8k[i]);
        }
        ref_dequant_q6_k(wd, w6k, n);
        for (size_t i = 0; i < n; i++) {
            r6k8 += wd[i] * xd8[i];  l1_6k8 += fabs(wd[i] * xd8[i]);
            r6kk += wd[i] * xd8k[i]; l1_6kk += fabs(wd[i] * xd8k[i]);
        }

        float o4k8 = 0.0f, o4kk = 0.0f, o6k8 = 0.0f, o6kk = 0.0f;
        k->vec_dot_q4_k_q8_0(&o4k8, w4k, xq8, n);
        k->vec_dot_q4_k_q8_k(&o4kk, w4k, xq8k, n);
        k->vec_dot_q6_k_q8_0(&o6k8, w6k, xq8, n);
        k->vec_dot_q6_k_q8_k(&o6kk, w6k, xq8k, n);

        CHECK_COND(vec_max_rel_err_scaled(&o4k8, &r4k8, 1, l1_4k8, NULL) < 1e-5,
                   "[%s] vec_dot_q4_k_q8_0 n=%zu failed", tag, n);
        CHECK_COND(vec_max_rel_err_scaled(&o4kk, &r4kk, 1, l1_4kk, NULL) < 1e-5,
                   "[%s] vec_dot_q4_k_q8_k n=%zu failed", tag, n);
        CHECK_COND(vec_max_rel_err_scaled(&o6k8, &r6k8, 1, l1_6k8, NULL) < 1e-5,
                   "[%s] vec_dot_q6_k_q8_0 n=%zu failed", tag, n);
        CHECK_COND(vec_max_rel_err_scaled(&o6kk, &r6kk, 1, l1_6kk, NULL) < 1e-5,
                   "[%s] vec_dot_q6_k_q8_k n=%zu failed", tag, n);
        asmie_test_aligned_free(w4k); asmie_test_aligned_free(w6k);

        /* gemv_q4_k / q6_k across edge m */
        for (size_t mi = 0; mi < sizeof(m_sizes) / sizeof(m_sizes[0]); mi++) {
            size_t m = m_sizes[mi];
            asmie_block_q4_k_t *m4k = (asmie_block_q4_k_t *)alloc_aligned(64, m * nbk * sizeof(*m4k));
            asmie_block_q6_k_t *m6k = (asmie_block_q6_k_t *)alloc_aligned(64, m * nbk * sizeof(*m6k));
            float  *y4k8 = (float *)alloc_aligned(64, m * sizeof(float));
            float  *y4kk = (float *)alloc_aligned(64, m * sizeof(float));
            float  *y6k8 = (float *)alloc_aligned(64, m * sizeof(float));
            float  *y6kk = (float *)alloc_aligned(64, m * sizeof(float));
            double *ref4k8 = (double *)alloc_aligned(64, m * sizeof(double));
            double *ref4kk = (double *)alloc_aligned(64, m * sizeof(double));
            double *ref6k8 = (double *)alloc_aligned(64, m * sizeof(double));
            double *ref6kk = (double *)alloc_aligned(64, m * sizeof(double));

            fill_rand_q4_k(m4k, m * nbk);
            fill_rand_q6_k(m6k, m * nbk);

            double gl4k8 = 0.0, gl4kk = 0.0, gl6k8 = 0.0, gl6kk = 0.0;
            for (size_t r = 0; r < m; r++) {
                double s1 = 0.0, s2 = 0.0, a1 = 0.0, a2 = 0.0;
                ref_dequant_q4_k(wd, m4k + r * nbk, n);
                for (size_t c = 0; c < n; c++) {
                    s1 += wd[c] * xd8[c];  a1 += fabs(wd[c] * xd8[c]);
                    s2 += wd[c] * xd8k[c]; a2 += fabs(wd[c] * xd8k[c]);
                }
                ref4k8[r] = s1; ref4kk[r] = s2;
                if (a1 > gl4k8) gl4k8 = a1;
                if (a2 > gl4kk) gl4kk = a2;

                s1 = 0.0; s2 = 0.0; a1 = 0.0; a2 = 0.0;
                ref_dequant_q6_k(wd, m6k + r * nbk, n);
                for (size_t c = 0; c < n; c++) {
                    s1 += wd[c] * xd8[c];  a1 += fabs(wd[c] * xd8[c]);
                    s2 += wd[c] * xd8k[c]; a2 += fabs(wd[c] * xd8k[c]);
                }
                ref6k8[r] = s1; ref6kk[r] = s2;
                if (a1 > gl6k8) gl6k8 = a1;
                if (a2 > gl6kk) gl6kk = a2;
            }

            k->gemv_q4_k_q8_0(y4k8, m4k, xq8,  m, n);
            k->gemv_q4_k_q8_k(y4kk, m4k, xq8k, m, n);
            k->gemv_q6_k_q8_0(y6k8, m6k, xq8,  m, n);
            k->gemv_q6_k_q8_k(y6kk, m6k, xq8k, m, n);

            CHECK_COND(vec_max_rel_err_scaled(y4k8, ref4k8, m, gl4k8, NULL) < 1e-5,
                       "[%s] gemv_q4_k_q8_0 (%zux%zu) failed", tag, m, n);
            CHECK_COND(vec_max_rel_err_scaled(y4kk, ref4kk, m, gl4kk, NULL) < 1e-5,
                       "[%s] gemv_q4_k_q8_k (%zux%zu) failed", tag, m, n);
            CHECK_COND(vec_max_rel_err_scaled(y6k8, ref6k8, m, gl6k8, NULL) < 1e-5,
                       "[%s] gemv_q6_k_q8_0 (%zux%zu) failed", tag, m, n);
            CHECK_COND(vec_max_rel_err_scaled(y6kk, ref6kk, m, gl6kk, NULL) < 1e-5,
                       "[%s] gemv_q6_k_q8_k (%zux%zu) failed", tag, m, n);

            asmie_test_aligned_free(m4k); asmie_test_aligned_free(m6k);
            asmie_test_aligned_free(y4k8); asmie_test_aligned_free(y4kk); asmie_test_aligned_free(y6k8); asmie_test_aligned_free(y6kk);
            asmie_test_aligned_free(ref4k8); asmie_test_aligned_free(ref4kk); asmie_test_aligned_free(ref6k8); asmie_test_aligned_free(ref6kk);
        }

        asmie_test_aligned_free(xq8); asmie_test_aligned_free(xq8k); asmie_test_aligned_free(xd8); asmie_test_aligned_free(xd8k); asmie_test_aligned_free(wd);
    }
}

/* ============================================================================
 * 4. T-MAC / BitNet TQ1_58 LUT Builder, Tile Packer, Row-Dot & Tile-GEMV
 *    Enforces BIT-EXACT integer LUT & integer sum match!
 * ============================================================================ */

static void test_tq1_58_lut(const asmie_kops_t *k, const char *tag) {
    static const size_t k_sizes[] = {128, 256, 512};
    static const size_t m_sizes[] = {1, 3, 4, 15, 16, 17, 32, 64};

    for (size_t ki = 0; ki < sizeof(k_sizes) / sizeof(k_sizes[0]); ki++) {
        size_t n  = k_sizes[ki];
        size_t nb = n / 128U;

        /* Part A: Exact-integer input (zero rounding tie ambiguity -> BIT-EXACT LUT & DOT!) */
        float *x_exact = (float *)alloc_aligned(64, n * sizeof(float));
        for (size_t b = 0; b < nb; b++) {
            for (size_t i = 0; i < 128U; i++) {
                x_exact[b * 128U + i] = (float)rng_i32(-63, 63);
            }
            x_exact[b * 128U + 0] = 63.0f;  /* ensures absmax == 63.0f -> d == 1.0f exact */
            x_exact[b * 128U + 1] = -63.0f;
        }

        asmie_lut_block_tq1_58_t *lut_got = (asmie_lut_block_tq1_58_t *)alloc_aligned(64, nb * sizeof(*lut_got));
        asmie_lut_block_tq1_58_t *lut_ref = (asmie_lut_block_tq1_58_t *)alloc_aligned(64, nb * sizeof(*lut_ref));
        k->lut_build_tq1_58(lut_got, x_exact, n);
        ref_lut_build_tq1_58(lut_ref, x_exact, n);

        int lut_exact_match = 1;
        for (size_t b = 0; b < nb; b++) {
            if (memcmp(lut_got[b].lut, lut_ref[b].lut, sizeof(lut_got[b].lut)) != 0) {
                lut_exact_match = 0;
            }
            if (fabsf(lut_got[b].d - lut_ref[b].d) > 1e-6f) {
                lut_exact_match = 0;
            }
            for (size_t p = 0; p < 64U; p++) {
                for (size_t e = 0; e < 9U; e++) {
                    if (lut_got[b].lut[p][e] < -126 || lut_got[b].lut[p][e] > 126) {
                        lut_exact_match = 0;
                    }
                }
            }
        }
        CHECK_COND(lut_exact_match, "[%s] lut_build_tq1_58 exact-integer bit-match failed (k=%zu)", tag, n);

        /* Zero-input edge case */
        float *x_zero = (float *)alloc_aligned(64, n * sizeof(float));
        asmie_lut_block_tq1_58_t *lut_z = (asmie_lut_block_tq1_58_t *)alloc_aligned(64, nb * sizeof(*lut_z));
        k->lut_build_tq1_58(lut_z, x_zero, n);
        int z_ok = 1;
        for (size_t b = 0; b < nb; b++) {
            if (lut_z[b].d != 0.0f) z_ok = 0;
            for (size_t p = 0; p < 64U; p++) {
                for (size_t e = 0; e < 9U; e++) {
                    if (lut_z[b].lut[p][e] != 0) z_ok = 0;
                }
            }
        }
        CHECK_COND(z_ok, "[%s] lut_build_tq1_58 zero-vector edge case failed (k=%zu)", tag, n);
        asmie_test_aligned_free(x_zero);
        asmie_test_aligned_free(lut_z);

        /* Row-major vec_dot_tq1_58_lut bit-exact integer dot */
        asmie_block_tq1_58_t *w_row = (asmie_block_tq1_58_t *)alloc_aligned(64, nb * sizeof(*w_row));
        fill_rand_tq1_58(w_row, nb, 1); /* d == 1.0f exact */
        float dot_got = 0.0f;
        k->vec_dot_tq1_58_lut(&dot_got, w_row, lut_ref, n);
        double dot_ref = ref_dot_tq1_58_row_lut(w_row, lut_ref, n);
        CHECK_COND((double)dot_got == dot_ref,
                   "[%s] vec_dot_tq1_58_lut exact int mismatch k=%zu (got=%.1f ref=%.1f)",
                   tag, n, (double)dot_got, dot_ref);
        asmie_test_aligned_free(w_row);

        /* pack_tile_tq1_58 bit-exact check + gemv_tq1_58_lut across all edge m */
        for (size_t mi = 0; mi < sizeof(m_sizes) / sizeof(m_sizes[0]); mi++) {
            size_t m       = m_sizes[mi];
            size_t n_rg    = (m + 15U) / 16U;
            size_t m_pad   = n_rg * 16U;

            asmie_block_tq1_58_t *w_rows = (asmie_block_tq1_58_t *)alloc_aligned(64, m_pad * nb * sizeof(*w_rows));
            asmie_tile_tq1_58_t  *tiles_got = (asmie_tile_tq1_58_t *)alloc_aligned(64, n_rg * nb * sizeof(*tiles_got));
            asmie_tile_tq1_58_t  *tiles_ref = (asmie_tile_tq1_58_t *)alloc_aligned(64, n_rg * nb * sizeof(*tiles_ref));

            /* Test 1: exact-integer scales == 1.0 -> bit-exact match! */
            fill_rand_tq1_58(w_rows, m * nb, 1);
            for (size_t rg = 0; rg < n_rg; rg++) {
                k->pack_tile_tq1_58(tiles_got + rg * nb, w_rows + rg * 16U * nb, n);
                ref_pack_tile_tq1_58(tiles_ref + rg * nb, w_rows + rg * 16U * nb, n);
            }
            CHECK_COND(memcmp(tiles_got, tiles_ref, n_rg * nb * sizeof(asmie_tile_tq1_58_t)) == 0,
                       "[%s] pack_tile_tq1_58 bit-exact mismatch (%zux%zu)", tag, m, n);

            /* Allocate exact m floats so ASan immediately flags any OOB tail write! */
            float  *y_exact = (float *)alloc_aligned(64, m * sizeof(float));
            double *r_exact = (double *)alloc_aligned(64, m * sizeof(double));
            for (size_t r = 0; r < m; r++) {
                r_exact[r] = ref_dot_tq1_58_row_lut(w_rows + r * nb, lut_ref, n);
            }
            k->gemv_tq1_58_lut(y_exact, tiles_ref, lut_ref, m, n);
            int bit_exact = 1;
            for (size_t r = 0; r < m; r++) {
                if ((double)y_exact[r] != r_exact[r]) {
                    bit_exact = 0;
                    break;
                }
            }
            CHECK_COND(bit_exact, "[%s] gemv_tq1_58_lut bit-exact integer mismatch (%zux%zu)", tag, m, n);

            /* Test 2: general random float scales & random float activations */
            float *x_rand = (float *)alloc_aligned(64, n * sizeof(float));
            fill_rand_f32(x_rand, n, -2.0f, 2.0f);
            asmie_lut_block_tq1_58_t *lut_r = (asmie_lut_block_tq1_58_t *)alloc_aligned(64, nb * sizeof(*lut_r));
            k->lut_build_tq1_58(lut_r, x_rand, n);

            fill_rand_tq1_58(w_rows, m * nb, 0);
            for (size_t rg = 0; rg < n_rg; rg++) {
                ref_pack_tile_tq1_58(tiles_ref + rg * nb, w_rows + rg * 16U * nb, n);
            }
            for (size_t r = 0; r < m; r++) {
                r_exact[r] = ref_dot_tq1_58_row_lut(w_rows + r * nb, lut_r, n);
            }
            k->gemv_tq1_58_lut(y_exact, tiles_ref, lut_r, m, n);
            double rel = vec_max_rel_err(y_exact, r_exact, m, NULL);
            CHECK_COND(rel < 1e-5, "[%s] gemv_tq1_58_lut random (%zux%zu) rel_err=%.3e", tag, m, n, rel);

            asmie_test_aligned_free(x_rand); asmie_test_aligned_free(lut_r);
            asmie_test_aligned_free(y_exact); asmie_test_aligned_free(r_exact);
            asmie_test_aligned_free(w_rows); asmie_test_aligned_free(tiles_got); asmie_test_aligned_free(tiles_ref);
        }

        asmie_test_aligned_free(x_exact); asmie_test_aligned_free(lut_got); asmie_test_aligned_free(lut_ref);
    }
}

/* ============================================================================
 * 5. Fused Dual-Projection Gate+Up SwiGLU vs Unfused GEMV + SwiGLU
 * ============================================================================ */

static void test_fused_gate_up_swiglu(const asmie_kops_t *k, const char *tag) {
    static const size_t m_sizes[] = {1, 3, 4, 15, 16, 17, 64};

    /* f32 */
    for (size_t mi = 0; mi < sizeof(m_sizes) / sizeof(m_sizes[0]); mi++) {
        size_t m = m_sizes[mi];
        size_t n = 128;
        float *wg = (float *)alloc_aligned(64, m * n * sizeof(float));
        float *wu = (float *)alloc_aligned(64, m * n * sizeof(float));
        float *x  = (float *)alloc_aligned(64, n * sizeof(float));
        float *out_fused = (float *)alloc_aligned(64, m * sizeof(float));
        float *g_buf     = (float *)alloc_aligned(64, m * sizeof(float));
        float *u_buf     = (float *)alloc_aligned(64, m * sizeof(float));
        float *out_unfus = (float *)alloc_aligned(64, m * sizeof(float));
        double *ref      = (double *)alloc_aligned(64, m * sizeof(double));

        fill_rand_f32(wg, m * n, -0.5f, 0.5f);
        fill_rand_f32(wu, m * n, -0.5f, 0.5f);
        fill_rand_f32(x,  n,     -0.5f, 0.5f);

        for (size_t r = 0; r < m; r++) {
            double dg = 0.0, du = 0.0;
            for (size_t c = 0; c < n; c++) {
                dg += (double)wg[r * n + c] * (double)x[c];
                du += (double)wu[r * n + c] * (double)x[c];
            }
            ref[r] = (dg / (1.0 + exp(-dg))) * du;
        }

        k->fused_gate_up_swiglu_f32(out_fused, wg, wu, x, m, n);
        k->gemv_f32(g_buf, wg, x, m, n);
        k->gemv_f32(u_buf, wu, x, m, n);
        k->swiglu_f32(out_unfus, g_buf, u_buf, m);

        double e_ref = vec_max_rel_err(out_fused, ref, m, NULL);
        double e_unf = vec_f32_max_rel_err(out_fused, out_unfus, m);
        CHECK_COND(e_ref < 1e-5, "[%s] fused_gate_up_swiglu_f32 m=%zu vs fp64 rel=%.3e", tag, m, e_ref);
        CHECK_COND(e_unf < 1e-5, "[%s] fused_gate_up_swiglu_f32 m=%zu vs unfused rel=%.3e", tag, m, e_unf);

        asmie_test_aligned_free(wg); asmie_test_aligned_free(wu); asmie_test_aligned_free(x);
        asmie_test_aligned_free(out_fused); asmie_test_aligned_free(g_buf); asmie_test_aligned_free(u_buf); asmie_test_aligned_free(out_unfus); asmie_test_aligned_free(ref);
    }

    /* q8_0 & q4_0 */
    for (size_t mi = 0; mi < sizeof(m_sizes) / sizeof(m_sizes[0]); mi++) {
        size_t m  = m_sizes[mi];
        size_t n  = 128;
        size_t nb = n / 32U;

        asmie_block_q8_0_t *xq8 = (asmie_block_q8_0_t *)alloc_aligned(64, nb * sizeof(*xq8));
        asmie_block_q8_0_t *wg8 = (asmie_block_q8_0_t *)alloc_aligned(64, m * nb * sizeof(*wg8));
        asmie_block_q8_0_t *wu8 = (asmie_block_q8_0_t *)alloc_aligned(64, m * nb * sizeof(*wu8));
        asmie_block_q4_0_t *wg4 = (asmie_block_q4_0_t *)alloc_aligned(64, m * nb * sizeof(*wg4));
        asmie_block_q4_0_t *wu4 = (asmie_block_q4_0_t *)alloc_aligned(64, m * nb * sizeof(*wu4));
        float *of8 = (float *)alloc_aligned(64, m * sizeof(float));
        float *of4 = (float *)alloc_aligned(64, m * sizeof(float));
        float *g   = (float *)alloc_aligned(64, m * sizeof(float));
        float *u   = (float *)alloc_aligned(64, m * sizeof(float));
        float *ou8 = (float *)alloc_aligned(64, m * sizeof(float));
        float *ou4 = (float *)alloc_aligned(64, m * sizeof(float));

        fill_rand_q8_0(xq8, nb, 0);
        fill_rand_q8_0(wg8, m * nb, 1);
        fill_rand_q8_0(wu8, m * nb, 1);
        fill_rand_q4_0(wg4, m * nb);
        fill_rand_q4_0(wu4, m * nb);
        /* Use realistic post-RMSNorm scales (~[-1.2, +1.2]) so g lands in SwiGLU's
         * active non-linear regime [-6, +6] instead of saturating at +/-400. */
        for (size_t b = 0; b < nb; b++) {
            xq8[b].d = asmie_f32_to_f16(rng_f32(0.004f, 0.012f));
        }
        for (size_t b = 0; b < m * nb; b++) {
            wg8[b].d = asmie_f32_to_f16(rng_f32(0.002f, 0.008f));
            wu8[b].d = asmie_f32_to_f16(rng_f32(0.002f, 0.008f));
            wg4[b].d = asmie_f32_to_f16(rng_f32(0.02f,  0.08f));
            wu4[b].d = asmie_f32_to_f16(rng_f32(0.02f,  0.08f));
        }

        k->fused_gate_up_swiglu_q8_0(of8, wg8, wu8, xq8, m, n);
        k->gemv_q8_0_q8_0(g, wg8, xq8, m, n);
        k->gemv_q8_0_q8_0(u, wu8, xq8, m, n);
        k->swiglu_f32(ou8, g, u, m);

        k->fused_gate_up_swiglu_q4_0(of4, wg4, wu4, xq8, m, n);
        k->gemv_q4_0_q8_0(g, wg4, xq8, m, n);
        k->gemv_q4_0_q8_0(u, wu4, xq8, m, n);
        k->swiglu_f32(ou4, g, u, m);

        double e8 = vec_f32_max_rel_err(of8, ou8, m);
        double e4 = vec_f32_max_rel_err(of4, ou4, m);
        CHECK_COND(e8 < 1e-5, "[%s] fused_gate_up_swiglu_q8_0 m=%zu rel=%.3e", tag, m, e8);
        CHECK_COND(e4 < 1e-5, "[%s] fused_gate_up_swiglu_q4_0 m=%zu rel=%.3e", tag, m, e4);

        asmie_test_aligned_free(xq8); asmie_test_aligned_free(wg8); asmie_test_aligned_free(wu8); asmie_test_aligned_free(wg4); asmie_test_aligned_free(wu4);
        asmie_test_aligned_free(of8); asmie_test_aligned_free(of4); asmie_test_aligned_free(g); asmie_test_aligned_free(u); asmie_test_aligned_free(ou8); asmie_test_aligned_free(ou4);
    }

    /* tq1_58 */
    for (size_t mi = 0; mi < sizeof(m_sizes) / sizeof(m_sizes[0]); mi++) {
        size_t m    = m_sizes[mi];
        size_t n    = 256;
        size_t nb   = n / 128U;
        size_t n_rg = (m + 15U) / 16U;
        size_t mpad = n_rg * 16U;

        float *x = (float *)alloc_aligned(64, n * sizeof(float));
        fill_rand_f32(x, n, -1.0f, 1.0f);
        asmie_lut_block_tq1_58_t *lut = (asmie_lut_block_tq1_58_t *)alloc_aligned(64, nb * sizeof(*lut));
        k->lut_build_tq1_58(lut, x, n);

        asmie_block_tq1_58_t *rg_rows = (asmie_block_tq1_58_t *)alloc_aligned(64, mpad * nb * sizeof(*rg_rows));
        asmie_block_tq1_58_t *ru_rows = (asmie_block_tq1_58_t *)alloc_aligned(64, mpad * nb * sizeof(*ru_rows));
        asmie_tile_tq1_58_t  *tg      = (asmie_tile_tq1_58_t *)alloc_aligned(64, n_rg * nb * sizeof(*tg));
        asmie_tile_tq1_58_t  *tu      = (asmie_tile_tq1_58_t *)alloc_aligned(64, n_rg * nb * sizeof(*tu));
        fill_rand_tq1_58(rg_rows, m * nb, 0);
        fill_rand_tq1_58(ru_rows, m * nb, 0);
        for (size_t rg = 0; rg < n_rg; rg++) {
            ref_pack_tile_tq1_58(tg + rg * nb, rg_rows + rg * 16U * nb, n);
            ref_pack_tile_tq1_58(tu + rg * nb, ru_rows + rg * 16U * nb, n);
        }

        float *of = (float *)alloc_aligned(64, m * sizeof(float));
        float *g  = (float *)alloc_aligned(64, m * sizeof(float));
        float *u  = (float *)alloc_aligned(64, m * sizeof(float));
        float *ou = (float *)alloc_aligned(64, m * sizeof(float));

        k->fused_gate_up_swiglu_tq1_58(of, tg, tu, lut, m, n);
        k->gemv_tq1_58_lut(g, tg, lut, m, n);
        k->gemv_tq1_58_lut(u, tu, lut, m, n);
        k->swiglu_f32(ou, g, u, m);

        double e = vec_f32_max_rel_err(of, ou, m);
        CHECK_COND(e < 1e-5, "[%s] fused_gate_up_swiglu_tq1_58 m=%zu rel=%.3e", tag, m, e);

        asmie_test_aligned_free(x); asmie_test_aligned_free(lut); asmie_test_aligned_free(rg_rows); asmie_test_aligned_free(ru_rows);
        asmie_test_aligned_free(tg); asmie_test_aligned_free(tu); asmie_test_aligned_free(of); asmie_test_aligned_free(g); asmie_test_aligned_free(u); asmie_test_aligned_free(ou);
    }
}

/* ============================================================================
 * 6. Tiled Prefill GEMM (f32, q8_0_q8_0, q4_0_q8_0) Overwrite & ACCUM
 * ============================================================================ */

static void test_gemm_tiled(const asmie_kops_t *k, const char *tag) {
    static const uint32_t shapes[][3] = {
        {1, 1, 1}, {1, 16, 32}, {3, 7, 15}, {4, 17, 33},
        {6, 16, 64}, {7, 33, 64}, {13, 25, 128},
        {12, 32, 256}, {19, 51, 300}
    };

    /* gemm_tiled_f32: C[m,n] = A[m,k] * B^T[n,k] */
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
        uint32_t ldc_elems = N + 3U; /* test non-tight output stride! */

        float  *A = (float *)alloc_aligned(64, (size_t)M * K * sizeof(float));
        float  *B = (float *)alloc_aligned(64, (size_t)N * K * sizeof(float));
        float  *C = (float *)alloc_aligned(64, (size_t)M * ldc_elems * sizeof(float));
        double *R = (double *)alloc_aligned(64, (size_t)M * ldc_elems * sizeof(double));
        fill_rand_f32(A, (size_t)M * K, -1.0f, 1.0f);
        fill_rand_f32(B, (size_t)N * K, -1.0f, 1.0f);

        for (int accum = 0; accum <= 1; accum++) {
            for (uint32_t i = 0; i < M; i++) {
                for (uint32_t j = 0; j < ldc_elems; j++) {
                    float init = (j < N) ? rng_f32(-0.5f, 0.5f) : 123.456f;
                    C[i * ldc_elems + j] = init;
                    R[i * ldc_elems + j] = (double)init;
                }
            }
            for (uint32_t i = 0; i < M; i++) {
                for (uint32_t j = 0; j < N; j++) {
                    double s = accum ? R[i * ldc_elems + j] : 0.0;
                    for (uint32_t p = 0; p < K; p++) {
                        s += (double)A[i * K + p] * (double)B[j * K + p];
                    }
                    R[i * ldc_elems + j] = s;
                }
            }

            asmie_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.m         = M;
            gp.n         = N;
            gp.k         = K;
            gp.flags     = ASMIE_GEMM_FLAG_B_TRANSPOSE | (accum ? ASMIE_GEMM_FLAG_ACCUM : 0U);
            gp.ldc_bytes = (uint64_t)ldc_elems * sizeof(float);
            gp.lda_bytes = (uint64_t)K * sizeof(float);
            gp.ldb_bytes = (uint64_t)K * sizeof(float);
            gp.dtype_a   = ASMIE_DTYPE_F32;
            gp.dtype_b   = ASMIE_DTYPE_F32;

            k->gemm_tiled_f32(C, A, B, &gp);

            double err = vec_max_rel_err(C, R, (size_t)M * ldc_elems, NULL);
            CHECK_COND(err < 1e-5, "[%s] gemm_tiled_f32 (%ux%ux%u accum=%d) rel_err=%.3e",
                       tag, M, N, K, accum, err);
        }

        asmie_test_aligned_free(A); asmie_test_aligned_free(B); asmie_test_aligned_free(C); asmie_test_aligned_free(R);
    }

    /* gemm_tiled_q8_0_q8_0 & gemm_tiled_q4_0_q8_0 (K multiple of 32; covers 2x4, 4x4, 6x4 & tails) */
    static const uint32_t qshapes[][3] = {
        {1, 1, 32}, {2, 4, 32}, {3, 7, 32}, {4, 4, 64},
        {4, 16, 64}, {5, 15, 96}, {6, 16, 128}, {7, 17, 128},
        {13, 25, 256}
    };
    for (size_t si = 0; si < sizeof(qshapes) / sizeof(qshapes[0]); si++) {
        uint32_t M = qshapes[si][0], N = qshapes[si][1], K = qshapes[si][2];
        size_t nb = K / 32U;

        asmie_block_q8_0_t *Aq8 = (asmie_block_q8_0_t *)alloc_aligned(64, (size_t)M * nb * sizeof(*Aq8));
        asmie_block_q8_0_t *Bq8 = (asmie_block_q8_0_t *)alloc_aligned(64, (size_t)N * nb * sizeof(*Bq8));
        asmie_block_q4_0_t *Bq4 = (asmie_block_q4_0_t *)alloc_aligned(64, (size_t)N * nb * sizeof(*Bq4));
        double *Ad  = (double *)alloc_aligned(64, (size_t)M * K * sizeof(double));
        double *Bd8 = (double *)alloc_aligned(64, (size_t)N * K * sizeof(double));
        double *Bd4 = (double *)alloc_aligned(64, (size_t)N * K * sizeof(double));
        float  *C8  = (float *)alloc_aligned(64, (size_t)M * N * sizeof(float));
        float  *C4  = (float *)alloc_aligned(64, (size_t)M * N * sizeof(float));
        double *R8  = (double *)alloc_aligned(64, (size_t)M * N * sizeof(double));
        double *R4  = (double *)alloc_aligned(64, (size_t)M * N * sizeof(double));

        fill_rand_q8_0(Aq8, (size_t)M * nb, 0);
        fill_rand_q8_0(Bq8, (size_t)N * nb, 1);
        fill_rand_q4_0(Bq4, (size_t)N * nb);
        for (uint32_t i = 0; i < M; i++) ref_dequant_q8_0(Ad + (size_t)i * K, Aq8 + (size_t)i * nb, K);
        for (uint32_t j = 0; j < N; j++) {
            ref_dequant_q8_0(Bd8 + (size_t)j * K, Bq8 + (size_t)j * nb, K);
            ref_dequant_q4_0(Bd4 + (size_t)j * K, Bq4 + (size_t)j * nb, K);
        }

        for (int accum = 0; accum <= 1; accum++) {
            for (size_t idx = 0; idx < (size_t)M * N; idx++) {
                float init = rng_f32(-0.5f, 0.5f);
                C8[idx] = init; C4[idx] = init;
                R8[idx] = (double)init; R4[idx] = (double)init;
            }
            for (uint32_t i = 0; i < M; i++) {
                for (uint32_t j = 0; j < N; j++) {
                    double s8 = accum ? R8[i * N + j] : 0.0;
                    double s4 = accum ? R4[i * N + j] : 0.0;
                    for (uint32_t p = 0; p < K; p++) {
                        s8 += Ad[i * K + p] * Bd8[j * K + p];
                        s4 += Ad[i * K + p] * Bd4[j * K + p];
                    }
                    R8[i * N + j] = s8;
                    R4[i * N + j] = s4;
                }
            }

            asmie_gemm_params_t gp8;
            memset(&gp8, 0, sizeof(gp8));
            gp8.m         = M;
            gp8.n         = N;
            gp8.k         = K;
            gp8.flags     = ASMIE_GEMM_FLAG_B_TRANSPOSE | (accum ? ASMIE_GEMM_FLAG_ACCUM : 0U);
            gp8.ldc_bytes = (uint64_t)N * sizeof(float);
            gp8.lda_bytes = (uint64_t)nb * sizeof(asmie_block_q8_0_t);
            gp8.ldb_bytes = (uint64_t)nb * sizeof(asmie_block_q8_0_t);
            gp8.dtype_a   = ASMIE_DTYPE_Q8_0;
            gp8.dtype_b   = ASMIE_DTYPE_Q8_0;
            k->gemm_tiled_q8_0_q8_0(C8, Aq8, Bq8, &gp8);

            asmie_gemm_params_t gp4 = gp8;
            gp4.ldb_bytes = (uint64_t)nb * sizeof(asmie_block_q4_0_t);
            gp4.dtype_b   = ASMIE_DTYPE_Q4_0;
            k->gemm_tiled_q4_0_q8_0(C4, Aq8, Bq4, &gp4);

            CHECK_COND(vec_max_rel_err(C8, R8, (size_t)M * N, NULL) < 1e-5,
                       "[%s] gemm_tiled_q8_0_q8_0 (%ux%ux%u accum=%d) failed", tag, M, N, K, accum);
            CHECK_COND(vec_max_rel_err(C4, R4, (size_t)M * N, NULL) < 1e-5,
                       "[%s] gemm_tiled_q4_0_q8_0 (%ux%ux%u accum=%d) failed", tag, M, N, K, accum);
        }

        asmie_test_aligned_free(Aq8); asmie_test_aligned_free(Bq8); asmie_test_aligned_free(Bq4);
        asmie_test_aligned_free(Ad); asmie_test_aligned_free(Bd8); asmie_test_aligned_free(Bd4);
        asmie_test_aligned_free(C8); asmie_test_aligned_free(C4); asmie_test_aligned_free(R8); asmie_test_aligned_free(R4);
    }
}

/* ============================================================================
 * 7. Normalization (RMSNorm, Fused RMSNorm+Q8_0, LayerNorm) & Activations
 * ============================================================================ */

static void test_norms_acts_softmax_elem(const asmie_kops_t *k, const char *tag) {
    static const size_t sizes[] = {1, 7, 15, 31, 32, 33, 64, 128, 256, 512};

    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        size_t n = sizes[si];
        float  *x    = (float *)alloc_aligned(64, n * sizeof(float));
        float  *w    = (float *)alloc_aligned(64, n * sizeof(float));
        float  *b    = (float *)alloc_aligned(64, n * sizeof(float));
        float  *out  = (float *)alloc_aligned(64, n * sizeof(float));
        double *ref  = (double *)alloc_aligned(64, n * sizeof(double));

        fill_rand_f32(x, n, -2.5f, 2.5f);
        fill_rand_f32(w, n, 0.2f, 2.0f);
        fill_rand_f32(b, n, -0.5f, 0.5f);

        /* rmsnorm_f32 */
        float eps = 1e-5f;
        double ss = 0.0;
        for (size_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
        double inv_rms = 1.0 / sqrt(ss / (double)n + (double)eps);
        for (size_t i = 0; i < n; i++) ref[i] = (double)x[i] * inv_rms * (double)w[i];

        k->rmsnorm_f32(out, x, w, n, eps);
        double erms = vec_max_rel_err(out, ref, n, NULL);
        CHECK_COND(erms < 1e-5, "[%s] rmsnorm_f32 n=%zu rel_err=%.3e", tag, n, erms);

        /* Fused rmsnorm_quant_q8_0 vs rmsnorm_f32 + quantize_row_q8_0 (n multiple of 32) */
        if ((n % 32U) == 0U) {
            size_t nb = n / 32U;
            asmie_block_q8_0_t *q_fused = (asmie_block_q8_0_t *)alloc_aligned(64, nb * sizeof(*q_fused));
            asmie_block_q8_0_t *q_unfus = (asmie_block_q8_0_t *)alloc_aligned(64, nb * sizeof(*q_unfus));
            k->rmsnorm_quant_q8_0(q_fused, x, w, n, eps);
            k->quantize_row_q8_0(q_unfus, out, n);

            int ok = 1;
            for (size_t bi = 0; bi < nb; bi++) {
                float df = asmie_f16_to_f32(q_fused[bi].d);
                float du = asmie_f16_to_f32(q_unfus[bi].d);
                if (fabsf(df - du) > 1e-3f * (fabsf(du) + 1.0f)) {
                    ok = 0;
                }
                for (size_t j = 0; j < 32U; j++) {
                    int diff = (int)q_fused[bi].qs[j] - (int)q_unfus[bi].qs[j];
                    if (diff < -1 || diff > 1) {
                        ok = 0;
                    }
                }
            }
            CHECK_COND(ok, "[%s] rmsnorm_quant_q8_0 vs rmsnorm+quant mismatch n=%zu", tag, n);

            /* Zero-vector edge case for rmsnorm_quant_q8_0 */
            float *xz = (float *)alloc_aligned(64, n * sizeof(float));
            k->rmsnorm_quant_q8_0(q_fused, xz, w, n, eps);
            int zok = 1;
            for (size_t bi = 0; bi < nb; bi++) {
                if (asmie_f16_to_f32(q_fused[bi].d) != 0.0f) zok = 0;
                for (size_t j = 0; j < 32U; j++) {
                    if (q_fused[bi].qs[j] != 0) zok = 0;
                }
            }
            CHECK_COND(zok, "[%s] rmsnorm_quant_q8_0 zero-input edge failed n=%zu", tag, n);
            asmie_test_aligned_free(xz);
            asmie_test_aligned_free(q_fused);
            asmie_test_aligned_free(q_unfus);
        }

        /* layernorm_f32 (with bias and NULL bias) */
        double mean = 0.0;
        for (size_t i = 0; i < n; i++) mean += (double)x[i];
        mean /= (double)n;
        double var = 0.0;
        for (size_t i = 0; i < n; i++) {
            double d = (double)x[i] - mean;
            var += d * d;
        }
        double inv_std = 1.0 / sqrt(var / (double)n + (double)eps);
        for (size_t i = 0; i < n; i++) {
            ref[i] = ((double)x[i] - mean) * inv_std * (double)w[i] + (double)b[i];
        }
        k->layernorm_f32(out, x, w, b, n, eps);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5,
                   "[%s] layernorm_f32 (with bias) n=%zu failed", tag, n);

        for (size_t i = 0; i < n; i++) {
            ref[i] = ((double)x[i] - mean) * inv_std * (double)w[i];
        }
        k->layernorm_f32(out, x, w, NULL, n, eps);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5,
                   "[%s] layernorm_f32 (NULL bias) n=%zu failed", tag, n);

        /* Activations: swiglu, geglu, silu, gelu, relu2 */
        fill_rand_f32(x, n, -6.0f, 6.0f);
        fill_rand_f32(w, n, -2.0f, 2.0f);

        /* swiglu_f32 (out-of-place & in-place out==gate) */
        for (size_t i = 0; i < n; i++) {
            double g = (double)x[i];
            ref[i] = (g / (1.0 + exp(-g))) * (double)w[i];
        }
        k->swiglu_f32(out, x, w, n);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5,
                   "[%s] swiglu_f32 n=%zu failed", tag, n);
        memcpy(b, x, n * sizeof(float));
        k->swiglu_f32(b, b, w, n);
        CHECK_COND(vec_max_rel_err(b, ref, n, NULL) < 1e-5,
                   "[%s] swiglu_f32 in-place n=%zu failed", tag, n);

        /* silu_f32 */
        for (size_t i = 0; i < n; i++) {
            double g = (double)x[i];
            ref[i] = g / (1.0 + exp(-g));
        }
        k->silu_f32(out, x, n);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5,
                   "[%s] silu_f32 n=%zu failed", tag, n);

        /* gelu_f32 (tanh approximation: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))) */
        const double k_sqrt_2_over_pi = 0.79788456080286535588;
        for (size_t i = 0; i < n; i++) {
            double g = (double)x[i];
            double inner = k_sqrt_2_over_pi * (g + 0.044715 * g * g * g);
            ref[i] = 0.5 * g * (1.0 + tanh(inner));
        }
        k->gelu_f32(out, x, n);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 2e-5,
                   "[%s] gelu_f32 n=%zu rel_err=%.3e", tag, n,
                   vec_max_rel_err(out, ref, n, NULL));

        /* geglu_f32 */
        for (size_t i = 0; i < n; i++) {
            ref[i] *= (double)w[i];
        }
        k->geglu_f32(out, x, w, n);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 2e-5,
                   "[%s] geglu_f32 n=%zu failed", tag, n);

        /* relu2_f32 */
        for (size_t i = 0; i < n; i++) {
            double v = (x[i] > 0.0f) ? (double)x[i] : 0.0;
            ref[i] = v * v;
        }
        k->relu2_f32(out, x, n);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5,
                   "[%s] relu2_f32 n=%zu failed", tag, n);

        /* softmax_f32: normal range + in-place + extreme [-1000, +1000] */
        fill_rand_f32(x, n, -10.0f, 10.0f);
        double mx = -DBL_MAX;
        for (size_t i = 0; i < n; i++) if ((double)x[i] > mx) mx = (double)x[i];
        double sm = 0.0;
        for (size_t i = 0; i < n; i++) { ref[i] = exp((double)x[i] - mx); sm += ref[i]; }
        for (size_t i = 0; i < n; i++) ref[i] /= sm;

        k->softmax_f32(out, x, n);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5,
                   "[%s] softmax_f32 normal n=%zu failed", tag, n);
        memcpy(b, x, n * sizeof(float));
        k->softmax_f32(b, b, n);
        CHECK_COND(vec_max_rel_err(b, ref, n, NULL) < 1e-5,
                   "[%s] softmax_f32 in-place n=%zu failed", tag, n);

        /* Extreme logits [-1000, +1000] */
        for (size_t i = 0; i < n; i++) {
            x[i] = rng_f32(-1000.0f, 1000.0f);
        }
        x[0] = -1000.0f;
        x[n - 1] = 1000.0f;
        if (n >= 2) {
            x[n / 2] = 999.5f;
        }
        mx = -DBL_MAX;
        for (size_t i = 0; i < n; i++) if ((double)x[i] > mx) mx = (double)x[i];
        sm = 0.0;
        for (size_t i = 0; i < n; i++) { ref[i] = exp((double)x[i] - mx); sm += ref[i]; }
        for (size_t i = 0; i < n; i++) ref[i] /= sm;

        k->softmax_f32(out, x, n);
        double prob_sum = 0.0;
        for (size_t i = 0; i < n; i++) prob_sum += (double)out[i];
        CHECK_COND(fabs(prob_sum - 1.0) < 1e-5 && vec_max_rel_err(out, ref, n, NULL) < 1e-5,
                   "[%s] softmax_f32 extreme [-1000,+1000] n=%zu sum=%.6f", tag, n, prob_sum);

        /* vec_add_f32 & vec_fma_scale_f32 */
        fill_rand_f32(x, n, -5.0f, 5.0f);
        fill_rand_f32(w, n, -5.0f, 5.0f);
        for (size_t i = 0; i < n; i++) ref[i] = (double)x[i] + (double)w[i];
        k->vec_add_f32(out, x, w, n);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5,
                   "[%s] vec_add_f32 n=%zu failed", tag, n);

        float scale = -0.375f;
        memcpy(out, x, n * sizeof(float));
        for (size_t i = 0; i < n; i++) ref[i] = (double)x[i] + (double)scale * (double)w[i];
        k->vec_fma_scale_f32(out, w, n, scale);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5,
                   "[%s] vec_fma_scale_f32 n=%zu failed", tag, n);

        asmie_test_aligned_free(x); asmie_test_aligned_free(w); asmie_test_aligned_free(b); asmie_test_aligned_free(out); asmie_test_aligned_free(ref);
    }
}

/* ============================================================================
 * 8. RoPE (LLaMA Interleaved & NeoX Split-Half, Precomputed & On-The-Fly)
 * ============================================================================ */

static void test_rope(const asmie_kops_t *k, const char *tag) {
    static const uint32_t modes[2] = {ASMIE_ROPE_LLAMA, ASMIE_ROPE_NEOX};
    static const uint32_t head_dims[3] = {16, 32, 64};

    for (size_t mi = 0; mi < 2; mi++) {
        uint32_t mode = modes[mi];
        for (size_t di = 0; di < 3; di++) {
            uint32_t head_dim    = head_dims[di];
            uint32_t rot_dim     = (di == 1) ? (head_dim / 2U) : head_dim; /* test partial RoPE! */
            uint32_t head_stride = head_dim + 4U;                          /* test non-tight stride! */
            uint32_t n_heads     = 3U;
            uint32_t pos         = 17U;
            float    freq_base   = 10000.0f;
            float    freq_scale  = 1.0f;

            size_t total = (size_t)n_heads * head_stride;
            float  *x0  = (float *)alloc_aligned(64, total * sizeof(float));
            float  *x1  = (float *)alloc_aligned(64, total * sizeof(float));
            float  *x2  = (float *)alloc_aligned(64, total * sizeof(float));
            double *ref = (double *)alloc_aligned(64, total * sizeof(double));
            float  *cos_row = (float *)alloc_aligned(64, (rot_dim / 2U) * sizeof(float));
            float  *sin_row = (float *)alloc_aligned(64, (rot_dim / 2U) * sizeof(float));

            fill_rand_f32(x0, total, -2.0f, 2.0f);
            memcpy(x1, x0, total * sizeof(float));
            memcpy(x2, x0, total * sizeof(float));
            for (size_t i = 0; i < total; i++) ref[i] = (double)x0[i];

            uint32_t half = rot_dim / 2U;
            for (uint32_t i = 0; i < half; i++) {
                double inv_freq = pow((double)freq_base, -2.0 * (double)i / (double)rot_dim);
                double theta    = (double)pos * (double)freq_scale * inv_freq;
                double c = cos(theta);
                double s = sin(theta);
                cos_row[i] = (float)c;
                sin_row[i] = (float)s;

                for (uint32_t h = 0; h < n_heads; h++) {
                    double *hp = ref + (size_t)h * head_stride;
                    if (mode == ASMIE_ROPE_LLAMA) {
                        double a = hp[2U * i];
                        double b = hp[2U * i + 1U];
                        hp[2U * i]      = a * c - b * s;
                        hp[2U * i + 1U] = a * s + b * c;
                    } else {
                        double a = hp[i];
                        double b = hp[i + half];
                        hp[i]        = a * c - b * s;
                        hp[i + half] = a * s + b * c;
                    }
                }
            }

            /* 1. Precomputed cos/sin table */
            asmie_rope_params_t rp;
            memset(&rp, 0, sizeof(rp));
            rp.cos_row     = cos_row;
            rp.sin_row     = sin_row;
            rp.n_heads     = n_heads;
            rp.head_dim    = head_dim;
            rp.rot_dim     = rot_dim;
            rp.head_stride = head_stride;
            rp.mode        = mode;
            rp.pos         = pos;
            rp.freq_base   = freq_base;
            rp.freq_scale  = freq_scale;

            k->rope_f32(x1, &rp);
            double e1 = vec_max_rel_err(x1, ref, total, NULL);
            CHECK_COND(e1 < 1e-5, "[%s] rope_f32 mode=%u hd=%u rot=%u (table) rel=%.3e",
                       tag, mode, head_dim, rot_dim, e1);

            /* 2. On-the-fly cos/sin fallback (NULL tables) */
            rp.cos_row = NULL;
            rp.sin_row = NULL;
            k->rope_f32(x2, &rp);
            double e2 = vec_max_rel_err(x2, ref, total, NULL);
            CHECK_COND(e2 < 5e-5, "[%s] rope_f32 mode=%u hd=%u rot=%u (on-the-fly) rel=%.3e",
                       tag, mode, head_dim, rot_dim, e2);

            asmie_test_aligned_free(x0); asmie_test_aligned_free(x1); asmie_test_aligned_free(x2); asmie_test_aligned_free(ref); asmie_test_aligned_free(cos_row); asmie_test_aligned_free(sin_row);
        }
    }
}

/* ============================================================================
 * 9. Quantize / Dequantize Round-Trip Verification
 * ============================================================================ */

static void test_quant_dequant(const asmie_kops_t *k, const char *tag) {
    /* dequantize_row_f16 & bf16 across edge sizes */
    static const size_t f_sizes[] = {1, 7, 15, 31, 32, 33, 128};
    for (size_t si = 0; si < sizeof(f_sizes) / sizeof(f_sizes[0]); si++) {
        size_t n = f_sizes[si];
        asmie_f16_t  *f16 = (asmie_f16_t *)alloc_aligned(64, n * sizeof(asmie_f16_t));
        asmie_bf16_t *bf  = (asmie_bf16_t *)alloc_aligned(64, n * sizeof(asmie_bf16_t));
        float  *out = (float *)alloc_aligned(64, n * sizeof(float));
        double *ref = (double *)alloc_aligned(64, n * sizeof(double));
        for (size_t i = 0; i < n; i++) {
            float v = rng_f32(-10.0f, 10.0f);
            f16[i] = asmie_f32_to_f16(v);
            bf[i]  = asmie_f32_to_bf16(v);
        }

        for (size_t i = 0; i < n; i++) ref[i] = (double)asmie_f16_to_f32(f16[i]);
        k->dequantize_row_f16(out, f16, n);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) == 0.0,
                   "[%s] dequantize_row_f16 exact mismatch n=%zu", tag, n);

        for (size_t i = 0; i < n; i++) ref[i] = (double)asmie_bf16_to_f32(bf[i]);
        k->dequantize_row_bf16(out, bf, n);
        CHECK_COND(vec_max_rel_err(out, ref, n, NULL) == 0.0,
                   "[%s] dequantize_row_bf16 exact mismatch n=%zu", tag, n);

        asmie_test_aligned_free(f16); asmie_test_aligned_free(bf); asmie_test_aligned_free(out); asmie_test_aligned_free(ref);
    }

    /* Block dequantizers & quantizers (n = 256 & 512 covers all block sizes) */
    size_t n = 512;
    float  *src = (float *)alloc_aligned(64, n * sizeof(float));
    float  *out = (float *)alloc_aligned(64, n * sizeof(float));
    double *ref = (double *)alloc_aligned(64, n * sizeof(double));
    fill_rand_f32(src, n, -3.0f, 3.0f);

    /* quantize_row_q8_0 + dequantize_row_q8_0 */
    asmie_block_q8_0_t *q8 = (asmie_block_q8_0_t *)alloc_aligned(64, (n / 32U) * sizeof(*q8));
    k->quantize_row_q8_0(q8, src, n);
    ref_dequant_q8_0(ref, q8, n);
    k->dequantize_row_q8_0(out, q8, n);
    CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5, "[%s] dequantize_row_q8_0 failed", tag);
    /* Verify reconstruction error vs original src is <= 1/127 (~1.2%) */
    double qerr = 0.0, smax = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)out[i] - (double)src[i]);
        if (d > qerr) qerr = d;
        if (fabs((double)src[i]) > smax) smax = fabs((double)src[i]);
    }
    CHECK_COND(qerr / smax < 0.02, "[%s] quantize_row_q8_0 reconstruction err=%.4f", tag, qerr / smax);
    asmie_test_aligned_free(q8);

    /* quantize_row_q8_k: bsums exactness + reconstruction error + zero-vector edge case */
    asmie_block_q8_k_t *q8k = (asmie_block_q8_k_t *)alloc_aligned(64, (n / 256U) * sizeof(*q8k));
    k->quantize_row_q8_k(q8k, src, n);
    int bsums_ok = 1;
    double q8k_err = 0.0;
    for (size_t b = 0; b < n / 256U; b++) {
        for (int sb = 0; sb < 16; sb++) {
            int32_t s = 0;
            for (int i = 0; i < 16; i++) {
                int8_t qv = q8k[b].qs[sb * 16 + i];
                s += (int32_t)qv;
                double d = fabs((double)qv * (double)q8k[b].d - (double)src[b * 256U + (size_t)(sb * 16 + i)]);
                if (d > q8k_err) q8k_err = d;
            }
            if ((int16_t)s != q8k[b].bsums[sb]) bsums_ok = 0;
        }
    }
    CHECK_COND(bsums_ok, "[%s] quantize_row_q8_k bsums mismatch", tag);
    CHECK_COND(q8k_err / smax < 0.02, "[%s] quantize_row_q8_k reconstruction err=%.4f", tag, q8k_err / smax);
    /* Zero-vector edge case for quantize_row_q8_k */
    float *zsrc = (float *)alloc_aligned(64, n * sizeof(float));
    k->quantize_row_q8_k(q8k, zsrc, n);
    int q8k_z_ok = 1;
    for (size_t b = 0; b < n / 256U; b++) {
        if (q8k[b].d != 0.0f) q8k_z_ok = 0;
        for (int sb = 0; sb < 16; sb++) if (q8k[b].bsums[sb] != 0) q8k_z_ok = 0;
        for (int i = 0; i < 256; i++) if (q8k[b].qs[i] != 0) q8k_z_ok = 0;
    }
    CHECK_COND(q8k_z_ok, "[%s] quantize_row_q8_k zero-vector edge failed", tag);
    asmie_test_aligned_free(zsrc);
    asmie_test_aligned_free(q8k);

    /* quantize_row_i8 */
    int8_t *qi8 = (int8_t *)alloc_aligned(64, n * sizeof(int8_t));
    float sc_i8 = 0.0f;
    k->quantize_row_i8(qi8, &sc_i8, src, n);
    double i8_err = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)qi8[i] * (double)sc_i8 - (double)src[i]);
        if (d > i8_err) i8_err = d;
    }
    CHECK_COND(i8_err / smax < 0.02, "[%s] quantize_row_i8 err=%.4f", tag, i8_err / smax);
    asmie_test_aligned_free(qi8);

    /* dequantize_row_q4_0, q4_1, q4_k, q6_k, tq1_58 */
    asmie_block_q4_0_t *q4 = (asmie_block_q4_0_t *)alloc_aligned(64, (n / 32U) * sizeof(*q4));
    fill_rand_q4_0(q4, n / 32U);
    ref_dequant_q4_0(ref, q4, n);
    k->dequantize_row_q4_0(out, q4, n);
    CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5, "[%s] dequantize_row_q4_0 failed", tag);
    asmie_test_aligned_free(q4);

    asmie_block_q4_1_t *q41 = (asmie_block_q4_1_t *)alloc_aligned(64, (n / 32U) * sizeof(*q41));
    fill_rand_q4_1(q41, n / 32U);
    ref_dequant_q4_1(ref, q41, n);
    k->dequantize_row_q4_1(out, q41, n);
    CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5, "[%s] dequantize_row_q4_1 failed", tag);
    asmie_test_aligned_free(q41);

    asmie_block_q4_k_t *q4k = (asmie_block_q4_k_t *)alloc_aligned(64, (n / 256U) * sizeof(*q4k));
    fill_rand_q4_k(q4k, n / 256U);
    ref_dequant_q4_k(ref, q4k, n);
    k->dequantize_row_q4_k(out, q4k, n);
    CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5, "[%s] dequantize_row_q4_k failed", tag);
    asmie_test_aligned_free(q4k);

    asmie_block_q6_k_t *q6k = (asmie_block_q6_k_t *)alloc_aligned(64, (n / 256U) * sizeof(*q6k));
    fill_rand_q6_k(q6k, n / 256U);
    ref_dequant_q6_k(ref, q6k, n);
    k->dequantize_row_q6_k(out, q6k, n);
    CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5, "[%s] dequantize_row_q6_k failed", tag);
    asmie_test_aligned_free(q6k);

    asmie_block_tq1_58_t *tq = (asmie_block_tq1_58_t *)alloc_aligned(64, (n / 128U) * sizeof(*tq));
    fill_rand_tq1_58(tq, n / 128U, 0);
    ref_dequant_tq1_58(ref, tq, n);
    k->dequantize_row_tq1_58(out, tq, n);
    CHECK_COND(vec_max_rel_err(out, ref, n, NULL) < 1e-5, "[%s] dequantize_row_tq1_58 failed", tag);
    asmie_test_aligned_free(tq);

    asmie_test_aligned_free(src); asmie_test_aligned_free(out); asmie_test_aligned_free(ref);
}

/* ============================================================================
 * 10. Online-Tiled FlashAttention vs Independent FP64 Naive O(N^2) Reference
 *     (F32, F16, I8, Q8_0, Q4_0, Softcap, MLA head_dim!=v_head_dim, Sink-Ring)
 * ============================================================================ */

static void ref_flash_attn_fp64(double *out, const float *q, const asmie_attn_params_t *p) {
    uint32_t kv_len = p->kv_len;
    uint32_t hd     = p->head_dim;
    uint32_t vhd    = (p->v_head_dim != 0U) ? p->v_head_dim : hd;

    double *scores = (double *)alloc_aligned(64, (size_t)kv_len * sizeof(double));
    double *kvec   = (double *)alloc_aligned(64, (size_t)hd * sizeof(double));
    double *vvec   = (double *)alloc_aligned(64, (size_t)vhd * sizeof(double));

    double max_s = -DBL_MAX;
    for (uint32_t t = 0; t < kv_len; t++) {
        uint32_t phys = t;
        if (p->ring_cap > 0U && t >= p->sink_len) {
            phys = p->sink_len + ((p->ring_start + (t - p->sink_len)) % p->ring_cap);
        }
        const uint8_t *kp = (const uint8_t *)p->k_cache + (size_t)phys * p->kv_stride_bytes;
        switch (p->kv_dtype) {
            case ASMIE_DTYPE_F32:
                for (uint32_t d = 0; d < hd; d++) kvec[d] = (double)((const float *)kp)[d];
                break;
            case ASMIE_DTYPE_F16:
                for (uint32_t d = 0; d < hd; d++) kvec[d] = (double)asmie_f16_to_f32(((const asmie_f16_t *)kp)[d]);
                break;
            case ASMIE_DTYPE_I8: {
                double sc = p->k_scales ? (double)p->k_scales[phys] : 1.0;
                for (uint32_t d = 0; d < hd; d++) kvec[d] = sc * (double)((const int8_t *)kp)[d];
                break;
            }
            case ASMIE_DTYPE_Q8_0:
                ref_dequant_q8_0(kvec, (const asmie_block_q8_0_t *)kp, hd);
                break;
            case ASMIE_DTYPE_Q4_0:
                ref_dequant_q4_0(kvec, (const asmie_block_q4_0_t *)kp, hd);
                break;
            default:
                abort();
        }
        double dot = 0.0;
        for (uint32_t d = 0; d < hd; d++) dot += (double)q[d] * kvec[d];
        double s = dot * (double)p->scale;
        if (p->softcap > 0.0f) {
            s = (double)p->softcap * tanh(s / (double)p->softcap);
        }
        scores[t] = s;
        if (s > max_s) max_s = s;
    }

    double sum_e = 0.0;
    for (uint32_t t = 0; t < kv_len; t++) {
        scores[t] = exp(scores[t] - max_s);
        sum_e += scores[t];
    }
    for (uint32_t d = 0; d < vhd; d++) out[d] = 0.0;

    for (uint32_t t = 0; t < kv_len; t++) {
        double w = scores[t] / sum_e;
        uint32_t phys = t;
        if (p->ring_cap > 0U && t >= p->sink_len) {
            phys = p->sink_len + ((p->ring_start + (t - p->sink_len)) % p->ring_cap);
        }
        const uint8_t *vp = (const uint8_t *)p->v_cache + (size_t)phys * p->kv_stride_bytes;
        switch (p->kv_dtype) {
            case ASMIE_DTYPE_F32:
                for (uint32_t d = 0; d < vhd; d++) vvec[d] = (double)((const float *)vp)[d];
                break;
            case ASMIE_DTYPE_F16:
                for (uint32_t d = 0; d < vhd; d++) vvec[d] = (double)asmie_f16_to_f32(((const asmie_f16_t *)vp)[d]);
                break;
            case ASMIE_DTYPE_I8: {
                double sc = p->v_scales ? (double)p->v_scales[phys] : 1.0;
                for (uint32_t d = 0; d < vhd; d++) vvec[d] = sc * (double)((const int8_t *)vp)[d];
                break;
            }
            case ASMIE_DTYPE_Q8_0:
                ref_dequant_q8_0(vvec, (const asmie_block_q8_0_t *)vp, vhd);
                break;
            case ASMIE_DTYPE_Q4_0:
                ref_dequant_q4_0(vvec, (const asmie_block_q4_0_t *)vp, vhd);
                break;
            default:
                abort();
        }
        for (uint32_t d = 0; d < vhd; d++) out[d] += w * vvec[d];
    }

    asmie_test_aligned_free(scores); asmie_test_aligned_free(kvec); asmie_test_aligned_free(vvec);
}

static void run_one_attn_case(const asmie_kops_t *k, const char *tag,
                              asmie_dtype_t kv_dtype, uint32_t hd, uint32_t vhd,
                              uint32_t kv_len, uint32_t sink_len, uint32_t ring_start,
                              uint32_t ring_cap, float softcap) {
    uint32_t ring_total = (ring_cap > 0U) ? (sink_len + ring_cap) : kv_len;
    uint32_t n_slots    = (ring_total > kv_len) ? ring_total : kv_len;
    uint32_t max_dim    = (hd > vhd) ? hd : vhd;
    size_t stride    = asmie_dtype_row_bytes(kv_dtype, max_dim);

    float  *q       = (float *)alloc_aligned(64, hd * sizeof(float));
    uint8_t *k_buf  = (uint8_t *)alloc_aligned(64, (size_t)n_slots * stride);
    uint8_t *v_buf  = (uint8_t *)alloc_aligned(64, (size_t)n_slots * stride);
    float  *k_sc    = (float *)alloc_aligned(64, n_slots * sizeof(float));
    float  *v_sc    = (float *)alloc_aligned(64, n_slots * sizeof(float));
    float  *scratch = (float *)alloc_aligned(64, (max_dim + 64U) * sizeof(float));
    float  *out     = (float *)alloc_aligned(64, vhd * sizeof(float));
    double *ref     = (double *)alloc_aligned(64, vhd * sizeof(double));

    fill_rand_f32(q, hd, -1.5f, 1.5f);

    for (uint32_t s = 0; s < n_slots; s++) {
        uint8_t *kp = k_buf + (size_t)s * stride;
        uint8_t *vp = v_buf + (size_t)s * stride;
        if (kv_dtype == ASMIE_DTYPE_F32) {
            fill_rand_f32((float *)kp, hd, -1.5f, 1.5f);
            fill_rand_f32((float *)vp, vhd, -1.5f, 1.5f);
        } else if (kv_dtype == ASMIE_DTYPE_F16) {
            for (uint32_t d = 0; d < hd; d++) ((asmie_f16_t *)kp)[d] = asmie_f32_to_f16(rng_f32(-1.5f, 1.5f));
            for (uint32_t d = 0; d < vhd; d++) ((asmie_f16_t *)vp)[d] = asmie_f32_to_f16(rng_f32(-1.5f, 1.5f));
        } else if (kv_dtype == ASMIE_DTYPE_I8) {
            k_sc[s] = rng_f32(0.01f, 0.2f);
            v_sc[s] = rng_f32(0.01f, 0.2f);
            for (uint32_t d = 0; d < hd; d++) ((int8_t *)kp)[d] = (int8_t)rng_i32(-127, 127);
            for (uint32_t d = 0; d < vhd; d++) ((int8_t *)vp)[d] = (int8_t)rng_i32(-127, 127);
        } else if (kv_dtype == ASMIE_DTYPE_Q8_0) {
            fill_rand_q8_0((asmie_block_q8_0_t *)kp, hd / 32U, 0);
            fill_rand_q8_0((asmie_block_q8_0_t *)vp, vhd / 32U, 0);
        } else if (kv_dtype == ASMIE_DTYPE_Q4_0) {
            fill_rand_q4_0((asmie_block_q4_0_t *)kp, hd / 32U);
            fill_rand_q4_0((asmie_block_q4_0_t *)vp, vhd / 32U);
        }
    }

    asmie_attn_params_t ap;
    memset(&ap, 0, sizeof(ap));
    ap.k_cache         = k_buf;
    ap.v_cache         = v_buf;
    ap.k_scales        = (kv_dtype == ASMIE_DTYPE_I8) ? k_sc : NULL;
    ap.v_scales        = (kv_dtype == ASMIE_DTYPE_I8) ? v_sc : NULL;
    ap.scratch         = scratch;
    ap.kv_len          = kv_len;
    ap.head_dim        = hd;
    ap.v_head_dim      = vhd;
    ap.kv_stride_bytes = (uint32_t)stride;
    ap.kv_dtype        = (uint32_t)kv_dtype;
    ap.sink_len        = sink_len;
    ap.ring_start      = ring_start;
    ap.ring_cap        = ring_cap;
    ap.scale           = 1.0f / sqrtf((float)hd);
    ap.softcap         = softcap;

    ref_flash_attn_fp64(ref, q, &ap);
    k->flash_attn_head_f32(out, q, &ap);

    double err = vec_max_rel_err(out, ref, vhd, NULL);
    CHECK_COND(err < 1e-5,
               "[%s] flash_attn dtype=%s hd=%u vhd=%u len=%u sink=%u rstart=%u rcap=%u cap=%.1f rel=%.3e",
               tag, asmie_dtype_name(kv_dtype), hd, vhd, kv_len, sink_len, ring_start,
               ring_cap, (double)softcap, err);

    asmie_test_aligned_free(q); asmie_test_aligned_free(k_buf); asmie_test_aligned_free(v_buf); asmie_test_aligned_free(k_sc); asmie_test_aligned_free(v_sc);
    asmie_test_aligned_free(scratch); asmie_test_aligned_free(out); asmie_test_aligned_free(ref);
}

static void test_flash_attention(const asmie_kops_t *k, const char *tag) {
    static const asmie_dtype_t dtypes[] = {
        ASMIE_DTYPE_F32, ASMIE_DTYPE_F16, ASMIE_DTYPE_I8, ASMIE_DTYPE_Q8_0, ASMIE_DTYPE_Q4_0
    };
    static const uint32_t kv_lens[] = {1, 3, 4, 7, 16, 17, 33, 64};

    /* All 5 KV dtypes across edge kv_lens */
    for (size_t di = 0; di < sizeof(dtypes) / sizeof(dtypes[0]); di++) {
        for (size_t li = 0; li < sizeof(kv_lens) / sizeof(kv_lens[0]); li++) {
            run_one_attn_case(k, tag, dtypes[di], 64U, 64U, kv_lens[li], 0U, 0U, 0U, 0.0f);
        }
    }

    /* head_dim edge coverage for F32 & vectorized I8 KV (16, 32, 48, 64, 96, 128) */
    run_one_attn_case(k, tag, ASMIE_DTYPE_F32,  32U,  32U, 37U, 0U, 0U, 0U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_F32, 128U, 128U, 45U, 0U, 0U, 0U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_I8,   16U,  16U, 33U, 0U, 0U, 0U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_I8,   32U,  32U, 37U, 0U, 0U, 0U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_I8,   48U,  48U, 19U, 0U, 0U, 0U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_I8,  128U, 128U, 65U, 0U, 0U, 0U, 0.0f);

    /* Gemma-2 softcap */
    run_one_attn_case(k, tag, ASMIE_DTYPE_F32, 64U, 64U, 33U, 0U, 0U, 0U, 2.5f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_I8,  64U, 64U, 33U, 0U, 0U, 0U, 30.0f);

    /* DeepSeek MLA (head_dim != v_head_dim) */
    run_one_attn_case(k, tag, ASMIE_DTYPE_F32, 96U, 64U, 29U, 0U, 0U, 0U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_F16, 64U, 32U, 29U, 0U, 0U, 0U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_I8,  96U, 64U, 29U, 0U, 0U, 0U, 0.0f);

    /* StreamingLLM sink-ring wraparound (ring_cap = window capacity, ring_start in [0, ring_cap)) */
    run_one_attn_case(k, tag, ASMIE_DTYPE_F32,  64U, 64U, 16U, 4U,  6U, 12U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_F32,  64U, 64U, 10U, 4U,  9U, 12U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_I8,   64U, 64U, 16U, 4U, 11U, 12U, 0.0f);
    run_one_attn_case(k, tag, ASMIE_DTYPE_Q8_0, 64U, 64U, 16U, 4U,  5U, 12U, 0.0f);

    /* Multi-lap sink-ring sweep across ALL 5 KV dtypes, boundary kv_lens & ring_start positions */
    {
        static const uint32_t rstarts[] = {0U, 1U, 6U, 11U};
        for (size_t di = 0; di < sizeof(dtypes) / sizeof(dtypes[0]); di++) {
            /* Before ring is active: kv_len < sink_len, == sink_len, == sink_len + 1 */
            run_one_attn_case(k, tag, dtypes[di], 64U, 64U, 2U, 4U, 0U, 12U, 0.0f);
            run_one_attn_case(k, tag, dtypes[di], 64U, 64U, 4U, 4U, 0U, 12U, 0.0f);
            run_one_attn_case(k, tag, dtypes[di], 64U, 64U, 5U, 4U, 0U, 12U, 0.0f);
            /* Full wrapped ring across every wrap phase */
            for (size_t ri = 0; ri < sizeof(rstarts) / sizeof(rstarts[0]); ri++) {
                run_one_attn_case(k, tag, dtypes[di], 64U, 64U, 16U, 4U, rstarts[ri], 12U, 0.0f);
            }
        }
        /* Sink-ring + Gemma-2 softcap + MLA combined */
        run_one_attn_case(k, tag, ASMIE_DTYPE_F32, 96U, 64U, 16U, 4U, 7U, 12U, 15.0f);
        run_one_attn_case(k, tag, ASMIE_DTYPE_I8,  96U, 64U, 16U, 4U, 9U, 12U, 15.0f);
        run_one_attn_case(k, tag, ASMIE_DTYPE_F16, 64U, 32U, 16U, 4U, 11U, 12U, 5.0f);
    }
}

/* ============================================================================
 * 11. State Space Model Scan Step (Mamba & RWKV) vs FP64 Reference
 * ============================================================================ */

static void test_ssm_scan(const asmie_kops_t *k, const asmie_kops_t *k_ref, const char *tag) {
    uint32_t d_inner = 32U;
    uint32_t d_state = 8U;

    float  *state0 = (float *)alloc_aligned(64, (size_t)d_inner * d_state * sizeof(float));
    float  *state  = (float *)alloc_aligned(64, (size_t)d_inner * d_state * sizeof(float));
    float  *state_r = (float *)alloc_aligned(64, (size_t)d_inner * d_state * sizeof(float));
    float  *x      = (float *)alloc_aligned(64, d_inner * sizeof(float));
    float  *dt     = (float *)alloc_aligned(64, d_inner * sizeof(float));
    float  *a_par  = (float *)alloc_aligned(64, (size_t)d_inner * d_state * sizeof(float));
    float  *b_par  = (float *)alloc_aligned(64, d_state * sizeof(float));
    float  *c_par  = (float *)alloc_aligned(64, d_state * sizeof(float));
    float  *d_skip = (float *)alloc_aligned(64, d_inner * sizeof(float));
    float  *out    = (float *)alloc_aligned(64, d_inner * sizeof(float));
    float  *out_r  = (float *)alloc_aligned(64, d_inner * sizeof(float));
    double *ref_y  = (double *)alloc_aligned(64, d_inner * sizeof(double));
    double *ref_st = (double *)alloc_aligned(64, (size_t)d_inner * d_state * sizeof(double));

    fill_rand_f32(state0, (size_t)d_inner * d_state, -0.5f, 0.5f);
    fill_rand_f32(x, d_inner, -1.0f, 1.0f);
    fill_rand_f32(dt, d_inner, 0.05f, 0.5f);
    fill_rand_f32(a_par, (size_t)d_inner * d_state, -2.0f, -0.1f);
    fill_rand_f32(b_par, d_state, -0.5f, 0.5f);
    fill_rand_f32(c_par, d_state, -0.5f, 0.5f);
    fill_rand_f32(d_skip, d_inner, -0.5f, 0.5f);

    /* Mode 0: Mamba selective scan step vs FP64 */
    memcpy(state, state0, (size_t)d_inner * d_state * sizeof(float));
    for (uint32_t i = 0; i < d_inner; i++) {
        double y = (double)d_skip[i] * (double)x[i];
        for (uint32_t s = 0; s < d_state; s++) {
            size_t idx = (size_t)i * d_state + s;
            double dA  = exp((double)dt[i] * (double)a_par[idx]);
            double dBx = (double)dt[i] * (double)b_par[s] * (double)x[i];
            double h   = dA * (double)state0[idx] + dBx;
            ref_st[idx] = h;
            y += (double)c_par[s] * h;
        }
        ref_y[i] = y;
    }

    asmie_ssm_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.state   = state;
    sp.x       = x;
    sp.dt      = dt;
    sp.a_param = a_par;
    sp.b_param = b_par;
    sp.c_param = c_par;
    sp.d_skip  = d_skip;
    sp.d_inner = d_inner;
    sp.d_state = d_state;
    sp.mode    = 0U;

    k->ssm_scan_step_f32(out, &sp);
    CHECK_COND(vec_max_rel_err(out, ref_y, d_inner, NULL) < 1e-5,
               "[%s] ssm_scan_step_f32 (Mamba) output err=%.3e",
               tag, vec_max_rel_err(out, ref_y, d_inner, NULL));
    CHECK_COND(vec_max_rel_err(state, ref_st, (size_t)d_inner * d_state, NULL) < 1e-5,
               "[%s] ssm_scan_step_f32 (Mamba) state err=%.3e",
               tag, vec_max_rel_err(state, ref_st, (size_t)d_inner * d_state, NULL));

    /* Mode 1: RWKV matrix WKV step vs independent FP64 reference + cross-ISA parity */
    memcpy(state,   state0, (size_t)d_inner * d_state * sizeof(float));
    memcpy(state_r, state0, (size_t)d_inner * d_state * sizeof(float));
    for (uint32_t i = 0; i < d_inner; i++) {
        double y = 0.0;
        double d_val = d_skip ? (double)d_skip[i] : 0.0;
        for (uint32_t s = 0; s < d_state; s++) {
            size_t idx = (size_t)i * d_state + s;
            double kv  = (double)b_par[s] * (double)x[i];
            y         += (double)c_par[s] * ((double)state0[idx] + d_val * kv);
            ref_st[idx] = exp((double)dt[i] * (double)a_par[idx]) * (double)state0[idx] + kv;
        }
        ref_y[i] = y;
    }
    sp.mode  = 1U;
    sp.state = state;
    k->ssm_scan_step_f32(out, &sp);
    sp.state = state_r;
    k_ref->ssm_scan_step_f32(out_r, &sp);

    CHECK_COND(vec_max_rel_err(out, ref_y, d_inner, NULL) < 1e-5,
               "[%s] ssm_scan_step_f32 (RWKV) output vs FP64 err=%.3e",
               tag, vec_max_rel_err(out, ref_y, d_inner, NULL));
    CHECK_COND(vec_max_rel_err(state, ref_st, (size_t)d_inner * d_state, NULL) < 1e-5,
               "[%s] ssm_scan_step_f32 (RWKV) state vs FP64 err=%.3e",
               tag, vec_max_rel_err(state, ref_st, (size_t)d_inner * d_state, NULL));
    CHECK_COND(vec_f32_max_rel_err(out, out_r, d_inner) < 1e-5,
               "[%s] ssm_scan_step_f32 (RWKV) cross-ISA parity failed", tag);

    asmie_test_aligned_free(state0); asmie_test_aligned_free(state); asmie_test_aligned_free(state_r);
    asmie_test_aligned_free(x); asmie_test_aligned_free(dt); asmie_test_aligned_free(a_par); asmie_test_aligned_free(b_par); asmie_test_aligned_free(c_par); asmie_test_aligned_free(d_skip);
    asmie_test_aligned_free(out); asmie_test_aligned_free(out_r); asmie_test_aligned_free(ref_y); asmie_test_aligned_free(ref_st);
}

/* ============================================================================
 * 12. Multi-Threaded `spin_barrier_wait` Stress Test (4 & 8 Threads, 1000 Iters)
 * ============================================================================ */

typedef struct barrier_ctx_s {
    asmie_barrier_t  bar;
    void           (*wait_fn)(asmie_barrier_t *, uint32_t);
    uint32_t         n_threads;
    uint32_t         n_iters;
    volatile uint32_t shared[16];
    volatile int     errors;
} barrier_ctx_t;

typedef struct barrier_arg_s {
    barrier_ctx_t *ctx;
    uint32_t       tid;
} barrier_arg_t;

static void *barrier_worker(void *arg) {
    barrier_arg_t *ba  = (barrier_arg_t *)arg;
    barrier_ctx_t *ctx = ba->ctx;
    uint32_t       tid = ba->tid;

    for (uint32_t it = 1U; it <= ctx->n_iters; it++) {
        ctx->shared[tid] = it;
        ctx->wait_fn(&ctx->bar, ctx->n_threads);

        for (uint32_t t = 0; t < ctx->n_threads; t++) {
            if (ctx->shared[t] != it) {
                ctx->errors = 1;
            }
        }
        ctx->wait_fn(&ctx->bar, ctx->n_threads);
    }
    return NULL;
}

static void test_spin_barrier(const asmie_kops_t *k, const char *tag) {
    static const uint32_t tcounts[] = {4U, 8U};
    /* Single-thread fast-path */
    asmie_barrier_t b1;
    memset(&b1, 0, sizeof(b1));
    k->spin_barrier_wait(&b1, 1U);

    for (size_t ci = 0; ci < sizeof(tcounts) / sizeof(tcounts[0]); ci++) {
        uint32_t nt = tcounts[ci];
        barrier_ctx_t *ctx = (barrier_ctx_t *)alloc_aligned(64, sizeof(*ctx));
        ctx->wait_fn   = k->spin_barrier_wait;
        ctx->n_threads = nt;
        ctx->n_iters   = 1000U;

        asmie_test_thread_t threads[16];
        barrier_arg_t       args[16];
        for (uint32_t t = 0; t < nt; t++) {
            args[t].ctx = ctx;
            args[t].tid = t;
            int rc = asmie_test_thread_create(&threads[t], barrier_worker, &args[t]);
            CHECK_COND(rc == 0, "[%s] thread_create failed (%d)", tag, rc);
        }
        for (uint32_t t = 0; t < nt; t++) {
            asmie_test_thread_join(threads[t]);
        }
        CHECK_COND(ctx->errors == 0,
                   "[%s] spin_barrier_wait race detected (threads=%u, 1000 iters)", tag, nt);
        CHECK_COND(ctx->bar.gen == 2000U,
                   "[%s] spin_barrier_wait final gen=%u (expected 2000)", tag, ctx->bar.gen);
        asmie_test_aligned_free(ctx);
    }
}

/* ============================================================================
 * 12b. Edge Cases: 0-Length Inputs Across ALL 57 Kernel Slots (Canary Guarded)
 * ============================================================================ */

static void test_edge_zero_length(const asmie_kops_t *k, const char *tag) {
    uint8_t dummy_in[2048];
    float   y_buf[16];
    uint8_t out_bytes[128];
    memset(dummy_in, 0, sizeof(dummy_in));
    for (size_t i = 0; i < 16U; i++) y_buf[i] = 12345.5f;
    memset(out_bytes, 0xA5, sizeof(out_bytes));

    /* All 11 vec_dot_* with n = 0 must write 0.0f and never touch out[1] */
    float dot_pair[2];
    const char *dot_names[11] = {
        "vec_dot_f32", "vec_dot_f16", "vec_dot_bf16",
        "vec_dot_q8_0_q8_0", "vec_dot_q4_0_q8_0", "vec_dot_q4_1_q8_0",
        "vec_dot_q4_k_q8_0", "vec_dot_q6_k_q8_0", "vec_dot_q4_k_q8_k",
        "vec_dot_q6_k_q8_k", "vec_dot_tq1_58_lut"
    };
    for (int di = 0; di < 11; di++) {
        dot_pair[0] = 777.0f;
        dot_pair[1] = -999.25f;
        switch (di) {
            case 0:  k->vec_dot_f32(&dot_pair[0], (const float *)dummy_in, (const float *)dummy_in, 0U); break;
            case 1:  k->vec_dot_f16(&dot_pair[0], (const asmie_f16_t *)dummy_in, (const float *)dummy_in, 0U); break;
            case 2:  k->vec_dot_bf16(&dot_pair[0], (const asmie_bf16_t *)dummy_in, (const float *)dummy_in, 0U); break;
            case 3:  k->vec_dot_q8_0_q8_0(&dot_pair[0], dummy_in, dummy_in, 0U); break;
            case 4:  k->vec_dot_q4_0_q8_0(&dot_pair[0], dummy_in, dummy_in, 0U); break;
            case 5:  k->vec_dot_q4_1_q8_0(&dot_pair[0], dummy_in, dummy_in, 0U); break;
            case 6:  k->vec_dot_q4_k_q8_0(&dot_pair[0], dummy_in, dummy_in, 0U); break;
            case 7:  k->vec_dot_q6_k_q8_0(&dot_pair[0], dummy_in, dummy_in, 0U); break;
            case 8:  k->vec_dot_q4_k_q8_k(&dot_pair[0], dummy_in, dummy_in, 0U); break;
            case 9:  k->vec_dot_q6_k_q8_k(&dot_pair[0], dummy_in, dummy_in, 0U); break;
            case 10: k->vec_dot_tq1_58_lut(&dot_pair[0], dummy_in, dummy_in, 0U); break;
            default: break;
        }
        CHECK_COND(dot_pair[0] == 0.0f && dot_pair[1] == -999.25f,
                   "[%s] %s(n=0) got=%.3f canary=%.3f",
                   tag, dot_names[di], (double)dot_pair[0], (double)dot_pair[1]);
    }

    /* All 11 gemv_* with m = 0 (must not touch y_buf[0]) and m = 4, k = 0 (y[0..3]==0, canary y[4] intact) */
    y_buf[0] = 42.25f;
    k->gemv_f32(y_buf, (const float *)dummy_in, (const float *)dummy_in, 0U, 64U);
    k->gemv_f16(y_buf, (const asmie_f16_t *)dummy_in, (const float *)dummy_in, 0U, 64U);
    k->gemv_bf16(y_buf, (const asmie_bf16_t *)dummy_in, (const float *)dummy_in, 0U, 64U);
    k->gemv_q8_0_q8_0(y_buf, dummy_in, dummy_in, 0U, 64U);
    k->gemv_q4_0_q8_0(y_buf, dummy_in, dummy_in, 0U, 64U);
    k->gemv_q4_1_q8_0(y_buf, dummy_in, dummy_in, 0U, 64U);
    k->gemv_q4_k_q8_0(y_buf, dummy_in, dummy_in, 0U, 256U);
    k->gemv_q6_k_q8_0(y_buf, dummy_in, dummy_in, 0U, 256U);
    k->gemv_q4_k_q8_k(y_buf, dummy_in, dummy_in, 0U, 256U);
    k->gemv_q6_k_q8_k(y_buf, dummy_in, dummy_in, 0U, 256U);
    k->gemv_tq1_58_lut(y_buf, dummy_in, dummy_in, 0U, 128U);
    CHECK_COND(y_buf[0] == 42.25f, "[%s] gemv_*(m=0) clobbered canary %.3f", tag, (double)y_buf[0]);

    for (int gi = 0; gi < 11; gi++) {
        for (size_t i = 0; i < 8U; i++) y_buf[i] = 55.5f;
        switch (gi) {
            case 0:  k->gemv_f32(y_buf, (const float *)dummy_in, (const float *)dummy_in, 4U, 0U); break;
            case 1:  k->gemv_f16(y_buf, (const asmie_f16_t *)dummy_in, (const float *)dummy_in, 4U, 0U); break;
            case 2:  k->gemv_bf16(y_buf, (const asmie_bf16_t *)dummy_in, (const float *)dummy_in, 4U, 0U); break;
            case 3:  k->gemv_q8_0_q8_0(y_buf, dummy_in, dummy_in, 4U, 0U); break;
            case 4:  k->gemv_q4_0_q8_0(y_buf, dummy_in, dummy_in, 4U, 0U); break;
            case 5:  k->gemv_q4_1_q8_0(y_buf, dummy_in, dummy_in, 4U, 0U); break;
            case 6:  k->gemv_q4_k_q8_0(y_buf, dummy_in, dummy_in, 4U, 0U); break;
            case 7:  k->gemv_q6_k_q8_0(y_buf, dummy_in, dummy_in, 4U, 0U); break;
            case 8:  k->gemv_q4_k_q8_k(y_buf, dummy_in, dummy_in, 4U, 0U); break;
            case 9:  k->gemv_q6_k_q8_k(y_buf, dummy_in, dummy_in, 4U, 0U); break;
            case 10: k->gemv_tq1_58_lut(y_buf, dummy_in, dummy_in, 4U, 0U); break;
            default: break;
        }
        CHECK_COND(y_buf[0] == 0.0f && y_buf[3] == 0.0f && y_buf[4] == 55.5f,
                   "[%s] gemv[%d](m=4,k=0) y0=%.3f y3=%.3f canary=%.3f",
                   tag, gi, (double)y_buf[0], (double)y_buf[3], (double)y_buf[4]);
    }

    /* All 4 fused_gate_up_swiglu_* with m = 0 and k = 0 */
    y_buf[0] = 33.75f;
    k->fused_gate_up_swiglu_f32(y_buf, (const float *)dummy_in, (const float *)dummy_in,
                                (const float *)dummy_in, 0U, 64U);
    k->fused_gate_up_swiglu_q8_0(y_buf, dummy_in, dummy_in, dummy_in, 0U, 64U);
    k->fused_gate_up_swiglu_q4_0(y_buf, dummy_in, dummy_in, dummy_in, 0U, 64U);
    k->fused_gate_up_swiglu_tq1_58(y_buf, dummy_in, dummy_in, dummy_in, 0U, 128U);
    CHECK_COND(y_buf[0] == 33.75f, "[%s] fused_gate_up_swiglu_*(m=0) clobbered canary", tag);

    for (size_t i = 0; i < 8U; i++) y_buf[i] = 99.0f;
    k->fused_gate_up_swiglu_f32(y_buf, (const float *)dummy_in, (const float *)dummy_in,
                                (const float *)dummy_in, 4U, 0U);
    CHECK_COND(y_buf[0] == 0.0f && y_buf[3] == 0.0f && y_buf[4] == 99.0f,
               "[%s] fused_gate_up_swiglu_f32(m=4,k=0) failed", tag);
    for (size_t i = 0; i < 8U; i++) y_buf[i] = 99.0f;
    k->fused_gate_up_swiglu_q8_0(y_buf, dummy_in, dummy_in, dummy_in, 4U, 0U);
    CHECK_COND(y_buf[0] == 0.0f && y_buf[3] == 0.0f && y_buf[4] == 99.0f,
               "[%s] fused_gate_up_swiglu_q8_0(m=4,k=0) failed", tag);
    for (size_t i = 0; i < 8U; i++) y_buf[i] = 99.0f;
    k->fused_gate_up_swiglu_q4_0(y_buf, dummy_in, dummy_in, dummy_in, 4U, 0U);
    CHECK_COND(y_buf[0] == 0.0f && y_buf[3] == 0.0f && y_buf[4] == 99.0f,
               "[%s] fused_gate_up_swiglu_q4_0(m=4,k=0) failed", tag);
    for (size_t i = 0; i < 8U; i++) y_buf[i] = 99.0f;
    k->fused_gate_up_swiglu_tq1_58(y_buf, dummy_in, dummy_in, dummy_in, 4U, 0U);
    CHECK_COND(y_buf[0] == 0.0f && y_buf[3] == 0.0f && y_buf[4] == 99.0f,
               "[%s] fused_gate_up_swiglu_tq1_58(m=4,k=0) failed", tag);

    /* All 3 gemm_tiled_* with m=0, n=0, and k=0 (overwrite & accum) */
    {
        asmie_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.ldc_bytes = 4U * sizeof(float);
        gp.lda_bytes = 64U;
        gp.ldb_bytes = 64U;

        y_buf[0] = 17.5f;
        gp.m = 0U; gp.n = 4U; gp.k = 32U; gp.flags = ASMIE_GEMM_FLAG_B_TRANSPOSE;
        k->gemm_tiled_f32(y_buf, dummy_in, dummy_in, &gp);
        k->gemm_tiled_q8_0_q8_0(y_buf, dummy_in, dummy_in, &gp);
        k->gemm_tiled_q4_0_q8_0(y_buf, dummy_in, dummy_in, &gp);
        gp.m = 4U; gp.n = 0U; gp.k = 32U;
        k->gemm_tiled_f32(y_buf, dummy_in, dummy_in, &gp);
        k->gemm_tiled_q8_0_q8_0(y_buf, dummy_in, dummy_in, &gp);
        k->gemm_tiled_q4_0_q8_0(y_buf, dummy_in, dummy_in, &gp);
        CHECK_COND(y_buf[0] == 17.5f, "[%s] gemm_tiled_*(m=0|n=0) clobbered canary", tag);

        /* k = 0 overwrite -> zeros; k = 0 accum -> preserves */
        for (size_t i = 0; i < 16U; i++) y_buf[i] = 3.25f;
        gp.m = 2U; gp.n = 4U; gp.k = 0U;
        gp.flags = ASMIE_GEMM_FLAG_B_TRANSPOSE | ASMIE_GEMM_FLAG_ACCUM;
        k->gemm_tiled_f32(y_buf, dummy_in, dummy_in, &gp);
        k->gemm_tiled_q8_0_q8_0(y_buf, dummy_in, dummy_in, &gp);
        k->gemm_tiled_q4_0_q8_0(y_buf, dummy_in, dummy_in, &gp);
        CHECK_COND(y_buf[0] == 3.25f && y_buf[7] == 3.25f,
                   "[%s] gemm_tiled_*(k=0,ACCUM) modified output", tag);

        gp.flags = ASMIE_GEMM_FLAG_B_TRANSPOSE;
        k->gemm_tiled_f32(y_buf, dummy_in, dummy_in, &gp);
        CHECK_COND(y_buf[0] == 0.0f && y_buf[7] == 0.0f && y_buf[8] == 3.25f,
                   "[%s] gemm_tiled_f32(k=0,overwrite) failed", tag);
    }

    /* Norms, activations, softmax, quant/dequant, LUT, pack, elementwise with n = 0 */
    y_buf[0] = 61.5f;
    out_bytes[0] = 0x5A;
    float sc_canary = 88.0f;
    k->rmsnorm_f32(y_buf, (const float *)dummy_in, (const float *)dummy_in, 0U, 1e-5f);
    k->rmsnorm_quant_q8_0(out_bytes, (const float *)dummy_in, (const float *)dummy_in, 0U, 1e-5f);
    k->layernorm_f32(y_buf, (const float *)dummy_in, (const float *)dummy_in,
                     (const float *)dummy_in, 0U, 1e-5f);
    k->swiglu_f32(y_buf, (const float *)dummy_in, (const float *)dummy_in, 0U);
    k->geglu_f32(y_buf, (const float *)dummy_in, (const float *)dummy_in, 0U);
    k->silu_f32(y_buf, (const float *)dummy_in, 0U);
    k->gelu_f32(y_buf, (const float *)dummy_in, 0U);
    k->relu2_f32(y_buf, (const float *)dummy_in, 0U);
    k->softmax_f32(y_buf, (const float *)dummy_in, 0U);
    k->quantize_row_q8_0(out_bytes, (const float *)dummy_in, 0U);
    k->quantize_row_q8_k(out_bytes, (const float *)dummy_in, 0U);
    k->quantize_row_i8((int8_t *)out_bytes, &sc_canary, (const float *)dummy_in, 0U);
    k->dequantize_row_f16(y_buf, (const asmie_f16_t *)dummy_in, 0U);
    k->dequantize_row_bf16(y_buf, (const asmie_bf16_t *)dummy_in, 0U);
    k->dequantize_row_q8_0(y_buf, dummy_in, 0U);
    k->dequantize_row_q4_0(y_buf, dummy_in, 0U);
    k->dequantize_row_q4_1(y_buf, dummy_in, 0U);
    k->dequantize_row_q4_k(y_buf, dummy_in, 0U);
    k->dequantize_row_q6_k(y_buf, dummy_in, 0U);
    k->dequantize_row_tq1_58(y_buf, dummy_in, 0U);
    k->lut_build_tq1_58(out_bytes, (const float *)dummy_in, 0U);
    k->pack_tile_tq1_58(out_bytes, dummy_in, 0U);
    k->vec_add_f32(y_buf, (const float *)dummy_in, (const float *)dummy_in, 0U);
    k->vec_fma_scale_f32(y_buf, (const float *)dummy_in, 0U, 2.0f);
    CHECK_COND(y_buf[0] == 61.5f && out_bytes[0] == 0x5A,
               "[%s] n=0 unary/binary/quant kernels clobbered canary (y=%.2f b=0x%02x)",
               tag, (double)y_buf[0], (unsigned)out_bytes[0]);

    /* RoPE with n_heads = 0 and rot_dim = 0 */
    {
        float rx[8] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
        asmie_rope_params_t rp;
        memset(&rp, 0, sizeof(rp));
        rp.cos_row = (const float *)dummy_in;
        rp.sin_row = (const float *)dummy_in;
        rp.n_heads = 0U; rp.head_dim = 8U; rp.rot_dim = 8U; rp.head_stride = 8U;
        rp.freq_base = 10000.0f; rp.freq_scale = 1.0f;
        k->rope_f32(rx, &rp);
        rp.n_heads = 1U; rp.head_dim = 0U; rp.rot_dim = 0U;
        k->rope_f32(rx, &rp);
        CHECK_COND(rx[0] == 1.0f && rx[7] == 8.0f,
                   "[%s] rope_f32(n_heads=0|head_dim=0) modified input", tag);
    }

    /* FlashAttention with kv_len = 0 across F32/F16/I8/Q8_0/Q4_0 */
    {
        static const asmie_dtype_t kdts[5] = {
            ASMIE_DTYPE_F32, ASMIE_DTYPE_F16, ASMIE_DTYPE_I8, ASMIE_DTYPE_Q8_0, ASMIE_DTYPE_Q4_0
        };
        float scratch[64];
        for (size_t di = 0; di < 5U; di++) {
            float aout[16];
            for (size_t i = 0; i < 16U; i++) aout[i] = 7.0f;
            asmie_attn_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.k_cache = dummy_in; ap.v_cache = dummy_in;
            ap.scratch = scratch;
            ap.kv_len = 0U; ap.head_dim = 16U; ap.v_head_dim = 16U;
            ap.kv_stride_bytes = 64U; ap.kv_dtype = (uint32_t)kdts[di];
            ap.scale = 0.25f;
            k->flash_attn_head_f32(aout, (const float *)dummy_in, &ap);
            CHECK_COND(isfinite(aout[0]) && isfinite(aout[15]),
                       "[%s] flash_attn(kv_len=0, dtype=%s) non-finite",
                       tag, asmie_dtype_name(kdts[di]));
        }
    }

    /* SSM scan step with d_inner = 0 and d_state = 0 (both Mamba & RWKV modes) */
    {
        float sout[4] = {11.0f, 12.0f, 13.0f, 14.0f};
        asmie_ssm_params_t sp;
        memset(&sp, 0, sizeof(sp));
        sp.state = (float *)dummy_in; sp.x = (const float *)dummy_in;
        sp.dt = (const float *)dummy_in; sp.a_param = (const float *)dummy_in;
        sp.b_param = (const float *)dummy_in; sp.c_param = (const float *)dummy_in;
        sp.d_skip = (const float *)dummy_in;
        for (uint32_t m = 0U; m < 2U; m++) {
            sp.mode = m;
            sp.d_inner = 0U; sp.d_state = 8U;
            k->ssm_scan_step_f32(sout, &sp);
            CHECK_COND(sout[0] == 11.0f, "[%s] ssm(d_inner=0,mode=%u) clobbered canary", tag, m);
            sp.d_inner = 2U; sp.d_state = 0U;
            k->ssm_scan_step_f32(sout, &sp);
            CHECK_COND(isfinite(sout[0]) && isfinite(sout[1]) && sout[2] == 13.0f,
                       "[%s] ssm(d_state=0,mode=%u) bad output", tag, m);
            sout[0] = 11.0f; sout[1] = 12.0f;
        }
    }

    /* spin_barrier_wait with n_threads = 0 and n_threads = 1 must return immediately */
    {
        asmie_barrier_t b0;
        memset(&b0, 0, sizeof(b0));
        k->spin_barrier_wait(&b0, 0U);
        k->spin_barrier_wait(&b0, 1U);
        CHECK_MSG(1, "spin_barrier_wait(0/1) returned cleanly");
    }
}

/* ============================================================================
 * 12c. Edge Cases: Unaligned Pointers (Breaking 16B/32B/64B SIMD Alignment
 *      and +1/+2/+3 Byte Offsets on Byte-Addressable Buffers)
 * ============================================================================ */

static void test_edge_unaligned_pointers(const asmie_kops_t *k, const char *tag) {
    /* Allocate oversized 64B-aligned slabs and slice at deliberately unaligned offsets:
     *   - float*: +1/+3/+5 floats (+4B/+12B/+20B) -> breaks 16B SSE/NEON, 32B AVX2, 64B AVX-512
     *   - f16/bf16/quant blocks: +2B/+6B -> naturally 2B-aligned, breaks 4B/16B/32B
     *   - int8/uint8 byte buffers: +1B/+2B/+3B -> odd byte misalignment */
    const size_t n = 131U; /* non-multiple of 4/8/16/32 */
    const size_t n_q = 256U;
    uint8_t *slab_a = (uint8_t *)alloc_aligned(64, 16384U);
    uint8_t *slab_b = (uint8_t *)alloc_aligned(64, 16384U);
    uint8_t *slab_c = (uint8_t *)alloc_aligned(64, 16384U);
    uint8_t *slab_d = (uint8_t *)alloc_aligned(64, 16384U);

    /* Unaligned float pointers (+4B, +12B, +20B off 64B boundary) */
    float *ua = (float *)(slab_a + 4U);
    float *ub = (float *)(slab_b + 12U);
    float *uc = (float *)(slab_c + 20U);
    float *ud = (float *)(slab_d + 28U);
    fill_rand_f32(ua, n_q, -1.5f, 1.5f);
    fill_rand_f32(ub, n_q, -1.5f, 1.5f);
    fill_rand_f32(ud, n_q,  0.5f, 1.5f);

    /* 1. vec_dot_f32 + gemv_f32 + rmsnorm_f32 + layernorm_f32 + activations + softmax + elem */
    {
        float got = 0.0f;
        double ref = 0.0;
        for (size_t i = 0; i < n; i++) ref += (double)ua[i] * (double)ub[i];
        k->vec_dot_f32(&got, ua, ub, n);
        CHECK_COND(vec_max_rel_err(&got, &ref, 1U, NULL) < 1e-5,
                   "[%s] unaligned vec_dot_f32 failed", tag);

        /* gemv_f32 (m=5, k=37) with +4B w, +12B x, +20B y */
        float *gw = (float *)(slab_a + 4U);
        float *gx = (float *)(slab_b + 12U);
        float *gy = (float *)(slab_c + 20U);
        double gref[5];
        for (size_t r = 0; r < 5U; r++) {
            double s = 0.0;
            for (size_t c = 0; c < 37U; c++) s += (double)gw[r * 37U + c] * (double)gx[c];
            gref[r] = s;
        }
        k->gemv_f32(gy, gw, gx, 5U, 37U);
        CHECK_COND(vec_max_rel_err(gy, gref, 5U, NULL) < 1e-5,
                   "[%s] unaligned gemv_f32 failed", tag);

        /* rmsnorm_f32, silu_f32, gelu_f32, relu2_f32, swiglu_f32, geglu_f32, softmax_f32, vec_add, vec_fma */
        double rref[256];
        double ss = 0.0;
        for (size_t i = 0; i < n; i++) ss += (double)ua[i] * (double)ua[i];
        double inv = 1.0 / sqrt(ss / (double)n + 1e-5);
        for (size_t i = 0; i < n; i++) rref[i] = (double)ua[i] * inv * (double)ud[i];
        k->rmsnorm_f32(uc, ua, ud, n, 1e-5f);
        CHECK_COND(vec_max_rel_err(uc, rref, n, NULL) < 1e-5,
                   "[%s] unaligned rmsnorm_f32 failed", tag);

        for (size_t i = 0; i < n; i++) rref[i] = (double)ua[i] / (1.0 + exp(-(double)ua[i]));
        k->silu_f32(uc, ua, n);
        CHECK_COND(vec_max_rel_err(uc, rref, n, NULL) < 1e-5,
                   "[%s] unaligned silu_f32 failed", tag);

        for (size_t i = 0; i < n; i++) rref[i] = ((double)ua[i] / (1.0 + exp(-(double)ua[i]))) * (double)ub[i];
        k->swiglu_f32(uc, ua, ub, n);
        CHECK_COND(vec_max_rel_err(uc, rref, n, NULL) < 1e-5,
                   "[%s] unaligned swiglu_f32 failed", tag);

        double mx = -DBL_MAX;
        for (size_t i = 0; i < n; i++) if ((double)ua[i] > mx) mx = (double)ua[i];
        double sm = 0.0;
        for (size_t i = 0; i < n; i++) { rref[i] = exp((double)ua[i] - mx); sm += rref[i]; }
        for (size_t i = 0; i < n; i++) rref[i] /= sm;
        k->softmax_f32(uc, ua, n);
        CHECK_COND(vec_max_rel_err(uc, rref, n, NULL) < 1e-5,
                   "[%s] unaligned softmax_f32 failed", tag);

        for (size_t i = 0; i < n; i++) rref[i] = (double)ua[i] + (double)ub[i];
        k->vec_add_f32(uc, ua, ub, n);
        CHECK_COND(vec_max_rel_err(uc, rref, n, NULL) < 1e-5,
                   "[%s] unaligned vec_add_f32 failed", tag);

        for (size_t i = 0; i < n; i++) rref[i] = (double)uc[i] + 0.375 * (double)ub[i];
        k->vec_fma_scale_f32(uc, ub, n, 0.375f);
        CHECK_COND(vec_max_rel_err(uc, rref, n, NULL) < 1e-5,
                   "[%s] unaligned vec_fma_scale_f32 failed", tag);
    }

    /* 2. Unaligned f16 / bf16 (+2B) & quant blocks (+2B) & Q8_K (+4B) */
    {
        asmie_f16_t  *wf16  = (asmie_f16_t *)(slab_a + 2U);
        asmie_bf16_t *wbf16 = (asmie_bf16_t *)(slab_d + 6U);
        double ref_f16 = 0.0, ref_bf16 = 0.0;
        for (size_t i = 0; i < n; i++) {
            float v = rng_f32(-1.5f, 1.5f);
            wf16[i]  = asmie_f32_to_f16(v);
            wbf16[i] = asmie_f32_to_bf16(v);
            ref_f16  += (double)asmie_f16_to_f32(wf16[i]) * (double)ub[i];
            ref_bf16 += (double)asmie_bf16_to_f32(wbf16[i]) * (double)ub[i];
        }
        float df16 = 0.0f, dbf16 = 0.0f;
        k->vec_dot_f16(&df16, wf16, ub, n);
        k->vec_dot_bf16(&dbf16, wbf16, ub, n);
        CHECK_COND(vec_max_rel_err(&df16, &ref_f16, 1U, NULL) < 1e-5,
                   "[%s] unaligned(+2B) vec_dot_f16 failed", tag);
        CHECK_COND(vec_max_rel_err(&dbf16, &ref_bf16, 1U, NULL) < 1e-5,
                   "[%s] unaligned(+6B) vec_dot_bf16 failed", tag);

        double deq_ref[256];
        for (size_t i = 0; i < n; i++) deq_ref[i] = (double)asmie_f16_to_f32(wf16[i]);
        k->dequantize_row_f16(uc, wf16, n);
        CHECK_COND(vec_max_rel_err(uc, deq_ref, n, NULL) < 1e-5,
                   "[%s] unaligned(+2B) dequantize_row_f16 failed", tag);

        /* Quantized blocks at +2B / +6B off 64B boundary */
        asmie_block_q8_0_t *uq8w = (asmie_block_q8_0_t *)(slab_a + 2U);
        asmie_block_q8_0_t *uq8x = (asmie_block_q8_0_t *)(slab_b + 6U);
        asmie_block_q4_0_t *uq4w = (asmie_block_q4_0_t *)(slab_c + 2U);
        asmie_block_q4_k_t *uq4k = (asmie_block_q4_k_t *)(slab_d + 2U);
        fill_rand_q8_0(uq8w, n_q / 32U, 0);
        fill_rand_q8_0(uq8x, n_q / 32U, 0);
        fill_rand_q4_0(uq4w, n_q / 32U);
        fill_rand_q4_k(uq4k, n_q / 256U);

        double dw[256], dx[256];
        ref_dequant_q8_0(dx, uq8x, n_q);

        ref_dequant_q8_0(dw, uq8w, n_q);
        double ref8 = 0.0, l1 = 0.0;
        for (size_t i = 0; i < n_q; i++) { ref8 += dw[i] * dx[i]; l1 += fabs(dw[i] * dx[i]); }
        float got8 = 0.0f;
        k->vec_dot_q8_0_q8_0(&got8, uq8w, uq8x, n_q);
        CHECK_COND(vec_max_rel_err_scaled(&got8, &ref8, 1U, l1, NULL) < 1e-5,
                   "[%s] unaligned(+2B/+6B) vec_dot_q8_0_q8_0 failed", tag);

        ref_dequant_q4_0(dw, uq4w, n_q);
        double ref4 = 0.0; l1 = 0.0;
        for (size_t i = 0; i < n_q; i++) { ref4 += dw[i] * dx[i]; l1 += fabs(dw[i] * dx[i]); }
        float got4 = 0.0f;
        k->vec_dot_q4_0_q8_0(&got4, uq4w, uq8x, n_q);
        CHECK_COND(vec_max_rel_err_scaled(&got4, &ref4, 1U, l1, NULL) < 1e-5,
                   "[%s] unaligned(+2B/+6B) vec_dot_q4_0_q8_0 failed", tag);

        ref_dequant_q4_k(dw, uq4k, n_q);
        double ref4k = 0.0; l1 = 0.0;
        for (size_t i = 0; i < n_q; i++) { ref4k += dw[i] * dx[i]; l1 += fabs(dw[i] * dx[i]); }
        float got4k = 0.0f;
        k->vec_dot_q4_k_q8_0(&got4k, uq4k, uq8x, n_q);
        CHECK_COND(vec_max_rel_err_scaled(&got4k, &ref4k, 1U, l1, NULL) < 1e-5,
                   "[%s] unaligned(+2B/+6B) vec_dot_q4_k_q8_0 failed", tag);

        /* Unaligned TQ1_58 LUT (+4B) & tile (+2B) */
        asmie_lut_block_tq1_58_t *ulut = (asmie_lut_block_tq1_58_t *)(slab_a + 4U);
        asmie_block_tq1_58_t     *utq  = (asmie_block_tq1_58_t *)(slab_c + 2U);
        float *ux_in = (float *)(slab_b + 12U);
        fill_rand_f32(ux_in, 128U, -2.0f, 2.0f);
        fill_rand_tq1_58(utq, 1U, 0);
        k->lut_build_tq1_58(ulut, ux_in, 128U);
        double ref_tq = ref_dot_tq1_58_row_lut(utq, ulut, 128U);
        float got_tq = 0.0f;
        k->vec_dot_tq1_58_lut(&got_tq, utq, ulut, 128U);
        CHECK_COND(vec_max_rel_err(&got_tq, &ref_tq, 1U, NULL) < 1e-5,
                   "[%s] unaligned(+2B/+4B) vec_dot_tq1_58_lut failed", tag);
    }

    /* 3. Strict +1, +2, +3 BYTE misalignment on byte-addressable kernels (I8 quant & I8 FlashAttn) */
    {
        float *uq_in = (float *)(slab_d + 4096U + 4U);
        fill_rand_f32(uq_in, 128U, -1.5f, 1.5f);
        for (size_t boff = 1U; boff <= 3U; boff++) {
            int8_t *dst_i8 = (int8_t *)(slab_c + 4096U + boff);
            float sc_i8 = 0.0f;
            k->quantize_row_i8(dst_i8, &sc_i8, uq_in, 67U);
            float amax = 0.0f;
            for (size_t i = 0; i < 67U; i++) if (fabsf(uq_in[i]) > amax) amax = fabsf(uq_in[i]);
            CHECK_COND(fabsf(sc_i8 - (amax / 127.0f)) < 1e-5f,
                       "[%s] quantize_row_i8 byte offset +%zu scale mismatch", tag, boff);

            /* FlashAttention I8 KV cache at +1/+2/+3 byte offset! */
            uint32_t hd = 64U, kv_len = 17U;
            uint32_t stride = 67U; /* odd stride forces odd byte addresses on every slot! */
            int8_t *kc = (int8_t *)(slab_a + 4096U + boff);
            int8_t *vc = (int8_t *)(slab_b + 4096U + boff);
            float ksc[17], vsc[17], scratch[128], aout[64];
            double aref[64];
            for (uint32_t t = 0; t < kv_len; t++) {
                ksc[t] = rng_f32(0.01f, 0.2f);
                vsc[t] = rng_f32(0.01f, 0.2f);
                for (uint32_t d = 0; d < hd; d++) {
                    kc[t * stride + d] = (int8_t)rng_i32(-127, 127);
                    vc[t * stride + d] = (int8_t)rng_i32(-127, 127);
                }
            }
            asmie_attn_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.k_cache = kc; ap.v_cache = vc;
            ap.k_scales = ksc; ap.v_scales = vsc;
            ap.scratch = scratch;
            ap.kv_len = kv_len; ap.head_dim = hd; ap.v_head_dim = hd;
            ap.kv_stride_bytes = stride; ap.kv_dtype = (uint32_t)ASMIE_DTYPE_I8;
            ap.scale = 1.0f / sqrtf((float)hd);
            ref_flash_attn_fp64(aref, uq_in, &ap);
            k->flash_attn_head_f32(aout, uq_in, &ap);
            CHECK_COND(vec_max_rel_err(aout, aref, hd, NULL) < 1e-5,
                       "[%s] flash_attn(I8, byte_off=+%zu, stride=67) failed", tag, boff);
        }
    }

    asmie_test_aligned_free(slab_a); asmie_test_aligned_free(slab_b); asmie_test_aligned_free(slab_c); asmie_test_aligned_free(slab_d);
}

/* ============================================================================
 * 12d. Edge Cases: Denormals, -0.0f, eps=0.0f, Extreme Ranges, NaN/Inf Safety
 * ============================================================================ */

static void test_edge_special_ieee754(const asmie_kops_t *k, const char *tag) {
    const float pos_denorm = asmie_bits_to_f32(UINT32_C(0x00000001));
    const float neg_denorm = asmie_bits_to_f32(UINT32_C(0x80000001));
    const float neg_zero   = asmie_bits_to_f32(UINT32_C(0x80000000));
    const float f_qnan     = asmie_bits_to_f32(UINT32_C(0x7FC00000));
    const float f_pinf     = asmie_bits_to_f32(UINT32_C(0x7F800000));
    const float f_ninf     = asmie_bits_to_f32(UINT32_C(0xFF800000));

    float x[128], w[128], b[128], out[128];
    double ref[128];

    /* 1. All-zero & -0.0f vectors: norms, quantizers, LUT must return finite zeros */
    for (size_t i = 0; i < 128U; i++) {
        x[i] = (i & 1U) ? neg_zero : 0.0f;
        w[i] = 1.0f;
        b[i] = 0.0f;
    }
    k->rmsnorm_f32(out, x, w, 128U, 1e-5f);
    int all_z = 1;
    for (size_t i = 0; i < 128U; i++) if (!isfinite(out[i]) || out[i] != 0.0f) all_z = 0;
    CHECK_COND(all_z, "[%s] rmsnorm_f32(all-zero) non-zero/non-finite", tag);

    k->layernorm_f32(out, x, w, b, 128U, 1e-5f);
    all_z = 1;
    for (size_t i = 0; i < 128U; i++) if (!isfinite(out[i]) || out[i] != 0.0f) all_z = 0;
    CHECK_COND(all_z, "[%s] layernorm_f32(all-zero) non-zero/non-finite", tag);

    asmie_block_q8_0_t q8[4];
    k->rmsnorm_quant_q8_0(q8, x, w, 128U, 1e-5f);
    CHECK_COND(asmie_f16_to_f32(q8[0].d) == 0.0f && q8[0].qs[0] == 0,
               "[%s] rmsnorm_quant_q8_0(all-zero) non-zero", tag);

    k->quantize_row_q8_0(q8, x, 128U);
    CHECK_COND(asmie_f16_to_f32(q8[0].d) == 0.0f && q8[0].qs[0] == 0,
               "[%s] quantize_row_q8_0(all-zero) non-zero", tag);

    asmie_block_q8_k_t q8k[1];
    float x256[256];
    memset(x256, 0, sizeof(x256));
    k->quantize_row_q8_k(q8k, x256, 256U);
    CHECK_COND(q8k[0].d == 0.0f && q8k[0].qs[0] == 0 && q8k[0].bsums[0] == 0,
               "[%s] quantize_row_q8_k(all-zero) non-zero", tag);

    int8_t qi8[128];
    float sc = 99.0f;
    k->quantize_row_i8(qi8, &sc, x, 128U);
    CHECK_COND(sc == 0.0f && qi8[0] == 0, "[%s] quantize_row_i8(all-zero) non-zero", tag);

    asmie_lut_block_tq1_58_t lut;
    k->lut_build_tq1_58(&lut, x, 128U);
    CHECK_COND(lut.d == 0.0f && lut.lut[0][0] == 0 && lut.lut[63][8] == 0,
               "[%s] lut_build_tq1_58(all-zero) non-zero", tag);

    /* 2. Denormal inputs (+/- 1.4e-45f) must never cause NaN/Inf in norms or quantizers */
    for (size_t i = 0; i < 128U; i++) {
        x[i] = (i & 1U) ? neg_denorm : pos_denorm;
        w[i] = 1.25f;
    }
    k->rmsnorm_f32(out, x, w, 128U, 1e-5f);
    int fin_ok = 1;
    for (size_t i = 0; i < 128U; i++) if (!isfinite(out[i])) fin_ok = 0;
    CHECK_COND(fin_ok, "[%s] rmsnorm_f32(denormals) produced non-finite", tag);

    k->layernorm_f32(out, x, w, NULL, 128U, 1e-5f);
    fin_ok = 1;
    for (size_t i = 0; i < 128U; i++) if (!isfinite(out[i])) fin_ok = 0;
    CHECK_COND(fin_ok, "[%s] layernorm_f32(denormals) produced non-finite", tag);

    k->quantize_row_q8_0(q8, x, 128U);
    CHECK_COND(isfinite(asmie_f16_to_f32(q8[0].d)),
               "[%s] quantize_row_q8_0(denormals) non-finite scale", tag);

    k->quantize_row_i8(qi8, &sc, x, 128U);
    CHECK_COND(isfinite(sc), "[%s] quantize_row_i8(denormals) non-finite scale", tag);

    k->lut_build_tq1_58(&lut, x, 128U);
    CHECK_COND(isfinite(lut.d), "[%s] lut_build_tq1_58(denormals) non-finite scale", tag);

    /* 3. eps = 0.0f on non-zero vectors must match FP64 within 1e-5 */
    for (size_t i = 0; i < 64U; i++) {
        x[i] = -2.0f + 0.07f * (float)i;
        w[i] = 0.5f + 0.02f * (float)i;
    }
    {
        double ss = 0.0, mu = 0.0, var = 0.0;
        for (size_t i = 0; i < 64U; i++) { ss += (double)x[i] * (double)x[i]; mu += (double)x[i]; }
        mu /= 64.0;
        double inv_rms = 1.0 / sqrt(ss / 64.0);
        for (size_t i = 0; i < 64U; i++) ref[i] = (double)x[i] * inv_rms * (double)w[i];
        k->rmsnorm_f32(out, x, w, 64U, 0.0f);
        CHECK_COND(vec_max_rel_err(out, ref, 64U, NULL) < 1e-5,
                   "[%s] rmsnorm_f32(eps=0) rel_err=%.3e", tag, vec_max_rel_err(out, ref, 64U, NULL));

        for (size_t i = 0; i < 64U; i++) { double d = (double)x[i] - mu; var += d * d; }
        double inv_std = 1.0 / sqrt(var / 64.0);
        for (size_t i = 0; i < 64U; i++) ref[i] = ((double)x[i] - mu) * inv_std * (double)w[i];
        k->layernorm_f32(out, x, w, NULL, 64U, 0.0f);
        CHECK_COND(vec_max_rel_err(out, ref, 64U, NULL) < 1e-5,
                   "[%s] layernorm_f32(eps=0) rel_err=%.3e", tag, vec_max_rel_err(out, ref, 64U, NULL));
    }

    /* 4. Extreme activation inputs & extreme softmax stability */
    {
        static const float ext[16] = {
            -100.0f, -50.0f, -20.0f, -10.0f, -1.0f, -1e-6f, -0.0f, 0.0f,
            1e-6f, 1.0f, 10.0f, 20.0f, 50.0f, 100.0f, -1e-30f, 1e-30f
        };
        float up[16];
        for (size_t i = 0; i < 16U; i++) up[i] = 1.5f;

        k->silu_f32(out, ext, 16U);
        for (size_t i = 0; i < 16U; i++) {
            double v = (double)ext[i];
            ref[i] = (v >= 0.0) ? (v / (1.0 + exp(-v))) : (v * exp(v) / (1.0 + exp(v)));
        }
        CHECK_COND(vec_max_rel_err(out, ref, 16U, NULL) < 1e-5,
                   "[%s] silu_f32(extreme) failed", tag);

        k->gelu_f32(out, ext, 16U);
        const double c_sqrt_2_pi = 0.79788456080286535588;
        for (size_t i = 0; i < 16U; i++) {
            double v = (double)ext[i];
            double inner = c_sqrt_2_pi * (v + 0.044715 * v * v * v);
            ref[i] = 0.5 * v * (1.0 + tanh(inner));
        }
        CHECK_COND(vec_max_rel_err(out, ref, 16U, NULL) < 1e-5,
                   "[%s] gelu_f32(extreme) failed", tag);

        k->relu2_f32(out, ext, 16U);
        for (size_t i = 0; i < 16U; i++) ref[i] = (ext[i] > 0.0f) ? ((double)ext[i] * (double)ext[i]) : 0.0;
        CHECK_COND(vec_max_rel_err(out, ref, 16U, NULL) < 1e-5,
                   "[%s] relu2_f32(extreme) failed", tag);

        k->swiglu_f32(out, ext, up, 16U);
        fin_ok = 1;
        for (size_t i = 0; i < 16U; i++) if (!isfinite(out[i])) fin_ok = 0;
        CHECK_COND(fin_ok, "[%s] swiglu_f32(extreme) produced non-finite", tag);

        k->geglu_f32(out, ext, up, 16U);
        fin_ok = 1;
        for (size_t i = 0; i < 16U; i++) if (!isfinite(out[i])) fin_ok = 0;
        CHECK_COND(fin_ok, "[%s] geglu_f32(extreme) produced non-finite", tag);

        /* Softmax on all -1e6f, all +1e6f, and single-element -1e9f */
        for (size_t i = 0; i < 16U; i++) x[i] = -1e6f;
        k->softmax_f32(out, x, 16U);
        double sum1 = 0.0;
        for (size_t i = 0; i < 16U; i++) sum1 += (double)out[i];
        CHECK_COND(fabs(sum1 - 1.0) < 1e-5, "[%s] softmax_f32(all -1e6) sum=%.6f", tag, sum1);

        for (size_t i = 0; i < 16U; i++) x[i] = 1e6f;
        k->softmax_f32(out, x, 16U);
        sum1 = 0.0;
        for (size_t i = 0; i < 16U; i++) sum1 += (double)out[i];
        CHECK_COND(fabs(sum1 - 1.0) < 1e-5, "[%s] softmax_f32(all +1e6) sum=%.6f", tag, sum1);

        x[0] = -1e9f;
        k->softmax_f32(out, x, 1U);
        CHECK_COND(fabsf(out[0] - 1.0f) < 1e-6f, "[%s] softmax_f32(n=1, -1e9) got=%.6f", tag, (double)out[0]);
    }

    /* 5. NaN / +Inf / -Inf non-crash & sanitizer resilience on pure FP32 kernels */
    {
        float spec[16] = {
            f_qnan, f_pinf, f_ninf, 0.0f, -0.0f, 1.0f, -1.0f, 1e30f,
            -1e30f, pos_denorm, neg_denorm, 0.5f, -0.5f, 2.0f, -2.0f, 3.0f
        };
        float ones[16];
        for (size_t i = 0; i < 16U; i++) ones[i] = 1.0f;
        float dot_r = 0.0f;
        k->vec_dot_f32(&dot_r, spec, ones, 16U);
        k->rmsnorm_f32(out, spec, ones, 16U, 1e-5f);
        k->layernorm_f32(out, spec, ones, NULL, 16U, 1e-5f);
        k->silu_f32(out, spec, 16U);
        k->gelu_f32(out, spec, 16U);
        k->relu2_f32(out, spec, 16U);
        k->softmax_f32(out, spec, 16U);
        k->vec_add_f32(out, spec, ones, 16U);
        k->vec_fma_scale_f32(out, ones, 16U, 0.5f);
        CHECK_MSG(isnan(dot_r) || !isfinite(dot_r),
                  "NaN/Inf FP32 kernels completed without crash or sanitizer error");
    }
}

/* ============================================================================
 * 12e. Dtype Metadata & GGUF TQ1_0 / TQ2_0 Interop Checks
 * ============================================================================ */

static void test_dtype_metadata_and_tq12(void) {
    for (int d = 0; d < (int)ASMIE_DTYPE_COUNT; d++) {
        asmie_dtype_t dt = (asmie_dtype_t)d;
        const asmie_dtype_info_t *info = asmie_dtype_info(dt);
        CHECK_COND(info != NULL && info->name != NULL && info->block_size >= 1U && info->type_size >= 1U,
                   "asmie_dtype_info(%d) invalid", d);
        CHECK_COND(asmie_dtype_name(dt) != NULL, "asmie_dtype_name(%d) NULL", d);
        CHECK_COND(asmie_dtype_row_bytes(dt, 0U) == 0U,
                   "asmie_dtype_row_bytes(%s, 0) != 0", asmie_dtype_name(dt));
        if (info) {
            CHECK_COND(asmie_dtype_row_bytes(dt, info->block_size) == info->type_size,
                       "asmie_dtype_row_bytes(%s, bs=%u) got %zu expected %u",
                       info->name, info->block_size,
                       asmie_dtype_row_bytes(dt, info->block_size), info->type_size);
        }
    }

    /* Specific block geometry assertions for TQ1_0, TQ2_0, TQ1_58, Q4_K, Q6_K, Q8_K */
    const asmie_dtype_info_t *tq1 = asmie_dtype_info(ASMIE_DTYPE_TQ1_0);
    const asmie_dtype_info_t *tq2 = asmie_dtype_info(ASMIE_DTYPE_TQ2_0);
    CHECK_COND(tq1 && tq1->block_size == 256U && tq1->type_size == 54U && tq1->is_quant == 1U,
               "TQ1_0 metadata mismatch (%d)", 0);
    CHECK_COND(tq2 && tq2->block_size == 256U && tq2->type_size == 66U && tq2->is_quant == 1U,
               "TQ2_0 metadata mismatch (%d)", 0);
    CHECK_COND(asmie_dtype_row_bytes(ASMIE_DTYPE_TQ1_0, 512U) == 108U,
               "TQ1_0 row_bytes(512) != 108 (%zu)", asmie_dtype_row_bytes(ASMIE_DTYPE_TQ1_0, 512U));
    CHECK_COND(asmie_dtype_row_bytes(ASMIE_DTYPE_TQ2_0, 512U) == 132U,
               "TQ2_0 row_bytes(512) != 132 (%zu)", asmie_dtype_row_bytes(ASMIE_DTYPE_TQ2_0, 512U));

    /* Out-of-range dtype must not crash */
    CHECK_COND(asmie_dtype_row_bytes(ASMIE_DTYPE_COUNT, 64U) == 0U,
               "out-of-range dtype_row_bytes != 0 (%d)", 0);
    CHECK_COND(asmie_dtype_name(ASMIE_DTYPE_COUNT) != NULL,
               "out-of-range dtype_name returned NULL (%d)", 0);
}

/* ============================================================================
 * 13. Cross-ISA Equivalence Suite Runner
 * ============================================================================ */

static void run_backend_suite(const asmie_kops_t *k, const asmie_kops_t *k_port,
                              const char *tag) {
    g_rng = UINT64_C(0x9E3779B97F4A7C15);
    printf("  [ISA] Testing backend '%s' (tag=%s, isa=0x%llx)\n",
           k->backend_name ? k->backend_name : "(null)", tag,
           (unsigned long long)k->active_isa);
    test_kops_all_non_null(k, tag);
    test_float_dots_and_gemv(k, tag);
    test_quant_dots_and_gemv(k, tag);
    test_tq1_58_lut(k, tag);
    test_fused_gate_up_swiglu(k, tag);
    test_gemm_tiled(k, tag);
    test_norms_acts_softmax_elem(k, tag);
    test_rope(k, tag);
    test_quant_dequant(k, tag);
    test_flash_attention(k, tag);
    test_ssm_scan(k, k_port, tag);
    test_spin_barrier(k, tag);
    test_edge_zero_length(k, tag);
    test_edge_unaligned_pointers(k, tag);
    test_edge_special_ieee754(k, tag);
}

static void test_fp16_bf16_inline_converters(void) {
    /* Exhaustive sweep of all 65536 IEEE binary16 bit patterns */
    int ok = 1;
    for (uint32_t u = 0; u < 65536U; u++) {
        asmie_f16_t h = (asmie_f16_t)u;
        float f = asmie_f16_to_f32(h);
        asmie_f16_t h2 = asmie_f32_to_f16(f);
        if ((u & 0x7FFFU) <= 0x7C00U) { /* finite or Inf -> exact bit roundtrip */
            if (h != h2) {
                ok = 0;
                break;
            }
        } else { /* NaN stays NaN */
            if ((h2 & 0x7C00U) != 0x7C00U || (h2 & 0x03FFU) == 0U) {
                ok = 0;
                break;
            }
        }
    }
    CHECK_MSG(ok, "Exhaustive 65536-value FP16 round-trip failed");

    /* BF16 round-trip */
    int bf_ok = 1;
    for (uint32_t u = 0; u < 65536U; u++) {
        asmie_bf16_t b = (asmie_bf16_t)u;
        float f = asmie_bf16_to_f32(b);
        asmie_bf16_t b2 = asmie_f32_to_bf16(f);
        if ((u & 0x7FFFU) <= 0x7F80U) {
            if (b != b2) {
                bf_ok = 0;
                break;
            }
        }
    }
    CHECK_MSG(bf_ok, "Exhaustive 65536-value BF16 round-trip failed");
}

int main(void) {
    printf("=== ASMIE Kernel Verification & Cross-ISA Audit Suite ===\n");

    asmie_cpu_info_t cpu;
    asmie_cpu_get_info(&cpu);
    printf("  Host CPU: arch='%s' cores=%u isa=0x%llx\n",
           cpu.arch_name, cpu.num_cores, (unsigned long long)cpu.isa_flags);

    test_fp16_bf16_inline_converters();
    test_dtype_metadata_and_tq12();

    /* 1. Portable freestanding C99 reference */
    asmie_kops_t k_portable;
    memset(&k_portable, 0, sizeof(k_portable));
    asmie_kernels_init(&k_portable, ASMIE_ISA_PORTABLE);
    run_backend_suite(&k_portable, &k_portable, "portable");

#if ASMIE_ARCH_X86_64 && ASMIE_USE_ASM
    /* 2. Forced x86_64 SSE2 tier */
    if ((cpu.isa_flags & ASMIE_ISA_X86_SSE2) != 0U) {
        asmie_kops_t k_sse2;
        memset(&k_sse2, 0, sizeof(k_sse2));
        asmie_kernels_init(&k_sse2, ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2);
        run_backend_suite(&k_sse2, &k_portable, "x86_64-sse2");
    }

    /* 3. Forced x86_64 AVX2+FMA+F16C tier */
    const uint64_t avx2_req = ASMIE_ISA_X86_AVX2 | ASMIE_ISA_X86_FMA | ASMIE_ISA_X86_F16C;
    if ((cpu.isa_flags & avx2_req) == avx2_req) {
        asmie_kops_t k_avx2;
        memset(&k_avx2, 0, sizeof(k_avx2));
        asmie_kernels_init(&k_avx2, ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2 |
                                    ASMIE_ISA_X86_SSSE3 | ASMIE_ISA_X86_SSE4_1 |
                                    ASMIE_ISA_X86_AVX | avx2_req);
        run_backend_suite(&k_avx2, &k_portable, "x86_64-avx2-fma");
    }
#endif

    /* 4. Auto-detected optimal ISA */
    asmie_kops_t k_auto;
    memset(&k_auto, 0, sizeof(k_auto));
    asmie_kernels_init(&k_auto, 0U);
    run_backend_suite(&k_auto, &k_portable, "auto");

    printf("=== test_kernels: %d checks run, %d failed ===\n", g_tests_run, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
