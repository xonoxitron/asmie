/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/wasm/wasm_dispatch.c - WebAssembly SIMD128 Kernel Backend & WAT Bridge
 *
 * When compiled for wasm32/wasm64 with -msimd128 (__wasm_simd128__), provides
 * native WASM SIMD128 microkernels (f32x4, i32x4.dot_i16x8_s, i8x16.swizzle
 * for zero-multiplier TQ1_58 T-MAC GEMV, Cody-Waite SIMD expf SwiGLU).
 * Define ASMIE_WASM_USE_WAT_MODULE to link directly against wasm_simd128.wat.
 */

#include "asmie/asmie_kernels.h"

#if (ASMIE_ARCH_WASM32 || ASMIE_ARCH_WASM64) && defined(__wasm_simd128__)

#include <wasm_simd128.h>

#ifdef ASMIE_WASM_USE_WAT_MODULE
extern void asmie_vec_dot_f32_wasm(float *out, const float *w, const float *x, size_t n);
extern void asmie_gemv_f32_wasm(float *y, const float *w, const float *x, size_t m, size_t k);
extern void asmie_vec_dot_q8_0_q8_0_wasm(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_vec_dot_q4_0_q8_0_wasm(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_tq1_58_lut_wasm(float *y, const void *w_tiles, const void *lut,
                                       size_t m, size_t k);
extern void asmie_rmsnorm_f32_wasm(float *out, const float *x, const float *weight,
                                   size_t n, float eps);
extern void asmie_swiglu_f32_wasm(float *out, const float *gate, const float *up, size_t n);
#else

static float asmie_wasm_hsum_f32x4(v128_t v) {
    v128_t shuf = wasm_i32x4_shuffle(v, v, 2, 3, 0, 1);
    v128_t s1   = wasm_f32x4_add(v, shuf);
    v128_t sh2  = wasm_i32x4_shuffle(s1, s1, 1, 0, 3, 2);
    return wasm_f32x4_extract_lane(wasm_f32x4_add(s1, sh2), 0);
}

static v128_t asmie_wasm_expf_v128(v128_t x) {
    const v128_t v_lo     = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0xC2AEAC50)));
    const v128_t v_hi     = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0x42B0C0A5)));
    const v128_t v_log2e  = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0x3FB8AA3B)));
    const v128_t v_ln2_hi = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0x3F317200)));
    const v128_t v_ln2_lo = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0x35BFBE8E)));
    const v128_t v_c6     = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0x3AB60B61)));
    const v128_t v_c5     = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0x3C088889)));
    const v128_t v_c4     = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0x3D2AAAAB)));
    const v128_t v_c3     = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0x3E2AAAAB)));
    const v128_t v_c2     = wasm_f32x4_splat(asmie_bits_to_f32(UINT32_C(0x3F000000)));
    const v128_t v_one    = wasm_f32x4_splat(1.0f);
    const v128_t v_bias   = wasm_i32x4_splat(127);
    const v128_t v_kmin   = wasm_i32x4_splat(-126);
    const v128_t v_kmax   = wasm_i32x4_splat(127);

    v128_t under = wasm_f32x4_lt(x, v_lo);
    v128_t xc    = wasm_f32x4_pmin(wasm_f32x4_pmax(x, v_lo), v_hi);
    v128_t kf    = wasm_f32x4_nearest(wasm_f32x4_mul(xc, v_log2e));
    v128_t ki    = wasm_i32x4_min(wasm_i32x4_max(wasm_i32x4_trunc_sat_f32x4(kf), v_kmin), v_kmax);
    v128_t r     = wasm_f32x4_sub(xc, wasm_f32x4_mul(kf, v_ln2_hi));
    r            = wasm_f32x4_sub(r,  wasm_f32x4_mul(kf, v_ln2_lo));
    v128_t p     = wasm_f32x4_add(wasm_f32x4_mul(v_c6, r), v_c5);
    p            = wasm_f32x4_add(wasm_f32x4_mul(p,    r), v_c4);
    p            = wasm_f32x4_add(wasm_f32x4_mul(p,    r), v_c3);
    p            = wasm_f32x4_add(wasm_f32x4_mul(p,    r), v_c2);
    p            = wasm_f32x4_add(wasm_f32x4_mul(p,    r), v_one);
    p            = wasm_f32x4_add(wasm_f32x4_mul(p,    r), v_one);
    v128_t scale = wasm_i32x4_shl(wasm_i32x4_add(ki, v_bias), 23);
    return wasm_v128_andnot(wasm_f32x4_mul(p, scale), under);
}

static void asmie_wasm_vec_dot_f32(float *out, const float *w, const float *x, size_t n) {
    v128_t acc0 = wasm_f32x4_splat(0.0f);
    v128_t acc1 = wasm_f32x4_splat(0.0f);
    size_t i = 0U;
    float sum;

    if (out == NULL) {
        return;
    }
    if (n == 0U || w == NULL || x == NULL) {
        *out = 0.0f;
        return;
    }

    for (; i + 8U <= n; i += 8U) {
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(w + i),
                                                   wasm_v128_load(x + i)));
        acc1 = wasm_f32x4_add(acc1, wasm_f32x4_mul(wasm_v128_load(w + i + 4U),
                                                   wasm_v128_load(x + i + 4U)));
    }
    for (; i + 4U <= n; i += 4U) {
        acc0 = wasm_f32x4_add(acc0, wasm_f32x4_mul(wasm_v128_load(w + i),
                                                   wasm_v128_load(x + i)));
    }
    sum = asmie_wasm_hsum_f32x4(wasm_f32x4_add(acc0, acc1));
    for (; i < n; ++i) {
        sum += w[i] * x[i];
    }
    *out = sum;
}

static void asmie_wasm_gemv_f32(float *y, const float *w, const float *x, size_t m, size_t k) {
    size_t r = 0U;
    if (y == NULL || m == 0U) {
        return;
    }
    if (k == 0U || w == NULL || x == NULL) {
        for (r = 0U; r < m; ++r) {
            y[r] = 0.0f;
        }
        return;
    }
    for (; r + 4U <= m; r += 4U) {
        const float *w0 = w + (r + 0U) * k;
        const float *w1 = w + (r + 1U) * k;
        const float *w2 = w + (r + 2U) * k;
        const float *w3 = w + (r + 3U) * k;
        v128_t a0 = wasm_f32x4_splat(0.0f);
        v128_t a1 = wasm_f32x4_splat(0.0f);
        v128_t a2 = wasm_f32x4_splat(0.0f);
        v128_t a3 = wasm_f32x4_splat(0.0f);
        size_t j = 0U;
        float s0, s1, s2, s3;

        for (; j + 4U <= k; j += 4U) {
            v128_t xv = wasm_v128_load(x + j);
            a0 = wasm_f32x4_add(a0, wasm_f32x4_mul(wasm_v128_load(w0 + j), xv));
            a1 = wasm_f32x4_add(a1, wasm_f32x4_mul(wasm_v128_load(w1 + j), xv));
            a2 = wasm_f32x4_add(a2, wasm_f32x4_mul(wasm_v128_load(w2 + j), xv));
            a3 = wasm_f32x4_add(a3, wasm_f32x4_mul(wasm_v128_load(w3 + j), xv));
        }
        s0 = asmie_wasm_hsum_f32x4(a0);
        s1 = asmie_wasm_hsum_f32x4(a1);
        s2 = asmie_wasm_hsum_f32x4(a2);
        s3 = asmie_wasm_hsum_f32x4(a3);
        for (; j < k; ++j) {
            float xv = x[j];
            s0 += w0[j] * xv;
            s1 += w1[j] * xv;
            s2 += w2[j] * xv;
            s3 += w3[j] * xv;
        }
        y[r + 0U] = s0;
        y[r + 1U] = s1;
        y[r + 2U] = s2;
        y[r + 3U] = s3;
    }
    for (; r < m; ++r) {
        asmie_wasm_vec_dot_f32(&y[r], w + r * k, x, k);
    }
}

static void asmie_wasm_vec_dot_q8_0_q8_0(float *out, const void *w, const void *x_q8, size_t n) {
    const asmie_block_q8_0_t *wb = (const asmie_block_q8_0_t *)w;
    const asmie_block_q8_0_t *xb = (const asmie_block_q8_0_t *)x_q8;
    size_t nb = n / ASMIE_QK_Q8_0;
    float sum = 0.0f;
    size_t b;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w == NULL || x_q8 == NULL) {
        *out = 0.0f;
        return;
    }

    for (b = 0U; b < nb; ++b) {
        v128_t w0 = wasm_v128_load(wb[b].qs);
        v128_t w1 = wasm_v128_load(wb[b].qs + 16);
        v128_t x0 = wasm_v128_load(xb[b].qs);
        v128_t x1 = wasm_v128_load(xb[b].qs + 16);
        v128_t d0 = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w0),
                                         wasm_i16x8_extend_low_i8x16(x0));
        v128_t d1 = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w0),
                                         wasm_i16x8_extend_high_i8x16(x0));
        v128_t d2 = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w1),
                                         wasm_i16x8_extend_low_i8x16(x1));
        v128_t d3 = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w1),
                                         wasm_i16x8_extend_high_i8x16(x1));
        v128_t acc = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
        int32_t isum = wasm_i32x4_extract_lane(acc, 0) + wasm_i32x4_extract_lane(acc, 1)
                     + wasm_i32x4_extract_lane(acc, 2) + wasm_i32x4_extract_lane(acc, 3);
        sum += (float)isum * (asmie_f16_to_f32(wb[b].d) * asmie_f16_to_f32(xb[b].d));
    }
    *out = sum;
}

static void asmie_wasm_vec_dot_q4_0_q8_0(float *out, const void *w, const void *x_q8, size_t n) {
    const asmie_block_q4_0_t *wb = (const asmie_block_q4_0_t *)w;
    const asmie_block_q8_0_t *xb = (const asmie_block_q8_0_t *)x_q8;
    const v128_t mask0f = wasm_u8x16_splat(0x0FU);
    const v128_t bias8  = wasm_i8x16_splat(8);
    size_t nb = n / ASMIE_QK_Q4_0;
    float sum = 0.0f;
    size_t b;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w == NULL || x_q8 == NULL) {
        *out = 0.0f;
        return;
    }
    for (b = 0U; b < nb; ++b) {
        v128_t qb  = wasm_v128_load(wb[b].qs);
        v128_t wlo = wasm_i8x16_sub(wasm_v128_and(qb, mask0f), bias8);
        v128_t whi = wasm_i8x16_sub(wasm_u8x16_shr(qb, 4), bias8);
        v128_t x0  = wasm_v128_load(xb[b].qs);
        v128_t x1  = wasm_v128_load(xb[b].qs + 16);
        v128_t d0  = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(wlo),
                                          wasm_i16x8_extend_low_i8x16(x0));
        v128_t d1  = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(wlo),
                                          wasm_i16x8_extend_high_i8x16(x0));
        v128_t d2  = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(whi),
                                          wasm_i16x8_extend_low_i8x16(x1));
        v128_t d3  = wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(whi),
                                          wasm_i16x8_extend_high_i8x16(x1));
        v128_t acc = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
        int32_t isum = wasm_i32x4_extract_lane(acc, 0) + wasm_i32x4_extract_lane(acc, 1)
                     + wasm_i32x4_extract_lane(acc, 2) + wasm_i32x4_extract_lane(acc, 3);
        sum += (float)isum * (asmie_f16_to_f32(wb[b].d) * asmie_f16_to_f32(xb[b].d));
    }
    *out = sum;
}

static void asmie_wasm_gemv_tq1_58_lut(float *y, const void *w_tiles, const void *lut,
                                       size_t m, size_t k) {
    const asmie_tile_tq1_58_t *tiles     = (const asmie_tile_tq1_58_t *)w_tiles;
    const asmie_lut_block_tq1_58_t *luts = (const asmie_lut_block_tq1_58_t *)lut;
    const v128_t v_0f = wasm_u8x16_splat(0x0FU);
    size_t nb = k / ASMIE_QK_TQ1_58;
    size_t row0;

    if (y == NULL || m == 0U) {
        return;
    }
    if (nb == 0U || w_tiles == NULL || lut == NULL) {
        for (row0 = 0U; row0 < m; ++row0) {
            y[row0] = 0.0f;
        }
        return;
    }

    for (row0 = 0U; row0 < m; row0 += ASMIE_TILE_M_TQ1_58) {
        size_t strip = row0 / ASMIE_TILE_M_TQ1_58;
        size_t rcnt  = (m - row0 < ASMIE_TILE_M_TQ1_58) ? (m - row0) : ASMIE_TILE_M_TQ1_58;
        float acc_f[16] = {0.0f};
        size_t kb, r;

        for (kb = 0U; kb < nb; ++kb) {
            const asmie_tile_tq1_58_t *tile = &tiles[strip * nb + kb];
            const asmie_lut_block_tq1_58_t *lb = &luts[kb];
            v128_t acc07  = wasm_i16x8_splat(0);
            v128_t acc815 = wasm_i16x8_splat(0);
            int16_t sums[16];
            uint32_t g;
            float d_x = lb->d;

            for (g = 0U; g < 16U; ++g) {
                v128_t w0 = wasm_v128_load(tile->qs[g]);
                v128_t w1 = wasm_v128_load(tile->qs[g] + 16);
                v128_t l0 = wasm_v128_load(lb->lut[4U * g + 0U]);
                v128_t l1 = wasm_v128_load(lb->lut[4U * g + 1U]);
                v128_t l2 = wasm_v128_load(lb->lut[4U * g + 2U]);
                v128_t l3 = wasm_v128_load(lb->lut[4U * g + 3U]);

                v128_t v0 = wasm_i8x16_swizzle(l0, wasm_v128_and(w0, v_0f));
                v128_t v2 = wasm_i8x16_swizzle(l2, wasm_u8x16_shr(w0, 4));
                v128_t v1 = wasm_i8x16_swizzle(l1, wasm_v128_and(w1, v_0f));
                v128_t v3 = wasm_i8x16_swizzle(l3, wasm_u8x16_shr(w1, 4));

                acc07 = wasm_i16x8_add(acc07, wasm_i16x8_add(wasm_i16x8_extend_low_i8x16(v0),
                                                             wasm_i16x8_extend_low_i8x16(v2)));
                acc07 = wasm_i16x8_add(acc07, wasm_i16x8_add(wasm_i16x8_extend_low_i8x16(v1),
                                                             wasm_i16x8_extend_low_i8x16(v3)));

                acc815 = wasm_i16x8_add(acc815, wasm_i16x8_add(wasm_i16x8_extend_high_i8x16(v0),
                                                               wasm_i16x8_extend_high_i8x16(v2)));
                acc815 = wasm_i16x8_add(acc815, wasm_i16x8_add(wasm_i16x8_extend_high_i8x16(v1),
                                                               wasm_i16x8_extend_high_i8x16(v3)));
            }

            wasm_v128_store(sums,     acc07);
            wasm_v128_store(sums + 8, acc815);
            for (r = 0U; r < rcnt; ++r) {
                acc_f[r] += (float)sums[r] * (asmie_f16_to_f32(tile->d[r]) * d_x);
            }
        }
        for (r = 0U; r < rcnt; ++r) {
            y[row0 + r] = acc_f[r];
        }
    }
}

static void asmie_wasm_rmsnorm_f32(float *out, const float *x, const float *weight,
                                   size_t n, float eps) {
    v128_t acc = wasm_f32x4_splat(0.0f);
    size_t i = 0U;
    float ss, ms, inv_rms;
    v128_t v_inv;

    if (out == NULL || x == NULL || n == 0U) {
        return;
    }
    for (; i + 4U <= n; i += 4U) {
        v128_t xv = wasm_v128_load(x + i);
        acc = wasm_f32x4_add(acc, wasm_f32x4_mul(xv, xv));
    }
    ss = asmie_wasm_hsum_f32x4(acc);
    for (; i < n; ++i) {
        ss += x[i] * x[i];
    }
    ms = ss / (float)n + eps;
    inv_rms = (ms <= 0.0f)
                  ? 0.0f
                  : (1.0f / wasm_f32x4_extract_lane(
                                wasm_f32x4_sqrt(wasm_f32x4_splat(ms)), 0));
    v_inv = wasm_f32x4_splat(inv_rms);

    i = 0U;
    if (weight != NULL) {
        for (; i + 4U <= n; i += 4U) {
            v128_t xv = wasm_f32x4_mul(wasm_v128_load(x + i), v_inv);
            wasm_v128_store(out + i, wasm_f32x4_mul(xv, wasm_v128_load(weight + i)));
        }
        for (; i < n; ++i) {
            out[i] = x[i] * inv_rms * weight[i];
        }
    } else {
        for (; i + 4U <= n; i += 4U) {
            wasm_v128_store(out + i, wasm_f32x4_mul(wasm_v128_load(x + i), v_inv));
        }
        for (; i < n; ++i) {
            out[i] = x[i] * inv_rms;
        }
    }
}

static void asmie_wasm_swiglu_f32(float *out, const float *gate, const float *up, size_t n) {
    const v128_t v_one   = wasm_f32x4_splat(1.0f);
    const v128_t v_neg88 = wasm_f32x4_splat(-88.0f);
    size_t i = 0U;

    if (out == NULL || gate == NULL || up == NULL || n == 0U) {
        return;
    }
    for (; i + 4U <= n; i += 4U) {
        v128_t gv = wasm_v128_load(gate + i);
        v128_t uv = wasm_v128_load(up   + i);
        v128_t ev = asmie_wasm_expf_v128(wasm_f32x4_neg(gv));
        v128_t siluv = wasm_v128_andnot(
            wasm_f32x4_div(gv, wasm_f32x4_add(v_one, ev)),
            wasm_f32x4_lt(gv, v_neg88));
        wasm_v128_store(out + i, wasm_f32x4_mul(siluv, uv));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        float s;
        if (g < -88.0f) {
            s = 0.0f;
        } else {
            v128_t ev = asmie_wasm_expf_v128(wasm_f32x4_splat(-g));
            float e = wasm_f32x4_extract_lane(ev, 0);
            s = g / (1.0f + e);
        }
        out[i] = s * up[i];
    }
}

static void asmie_wasm_vec_add_f32(float *dst, const float *a, const float *b, size_t n) {
    size_t i = 0U;
    if (dst == NULL || a == NULL || b == NULL || n == 0U) {
        return;
    }
    for (; i + 4U <= n; i += 4U) {
        wasm_v128_store(dst + i, wasm_f32x4_add(wasm_v128_load(a + i), wasm_v128_load(b + i)));
    }
    for (; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
}
#endif /* ASMIE_WASM_USE_WAT_MODULE */

void asmie_kernels_register_wasm(asmie_kops_t *kops, uint64_t isa_flags) {
    if (kops == NULL) {
        return;
    }
    if ((isa_flags & ASMIE_ISA_WASM_SIMD128) == UINT64_C(0)) {
        return;
    }
#ifdef ASMIE_WASM_USE_WAT_MODULE
    kops->vec_dot_f32       = asmie_vec_dot_f32_wasm;
    kops->gemv_f32          = asmie_gemv_f32_wasm;
    kops->vec_dot_q8_0_q8_0 = asmie_vec_dot_q8_0_q8_0_wasm;
    kops->vec_dot_q4_0_q8_0 = asmie_vec_dot_q4_0_q8_0_wasm;
    kops->gemv_tq1_58_lut   = asmie_gemv_tq1_58_lut_wasm;
    kops->rmsnorm_f32       = asmie_rmsnorm_f32_wasm;
    kops->swiglu_f32        = asmie_swiglu_f32_wasm;
#else
    kops->vec_dot_f32       = asmie_wasm_vec_dot_f32;
    kops->gemv_f32          = asmie_wasm_gemv_f32;
    kops->vec_dot_q8_0_q8_0 = asmie_wasm_vec_dot_q8_0_q8_0;
    kops->vec_dot_q4_0_q8_0 = asmie_wasm_vec_dot_q4_0_q8_0;
    kops->gemv_tq1_58_lut   = asmie_wasm_gemv_tq1_58_lut;
    kops->rmsnorm_f32       = asmie_wasm_rmsnorm_f32;
    kops->swiglu_f32        = asmie_wasm_swiglu_f32;
    kops->vec_add_f32       = asmie_wasm_vec_add_f32;
#endif
    kops->backend_name = "wasm-simd128";
    kops->active_isa   = isa_flags | ASMIE_ISA_PORTABLE | ASMIE_ISA_WASM_SIMD128;
}

#else /* Non-WASM or scalar WASM fallback */

void asmie_kernels_register_wasm(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}

#endif
