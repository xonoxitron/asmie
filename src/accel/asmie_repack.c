/*
 * ASMIE - Assembly Inference Engine
 * src/accel/asmie_repack.c - Weight Repacking & v0.5 Extended Kernel Dispatch
 *
 * Strictly freestanding ISO C99 (zero libc/malloc, zero mutable static globals).
 * Implements:
 *   1. Canonical Section 3.2 row-interleaved weight repacking:
 *      - ASMIE_REPACK_Q4_0_R4 (72 B / 4x32):  d[4], qs[4][16]
 *      - ASMIE_REPACK_Q4_0_R8 (144 B / 8x32): d[8], qs[8][16]
 *      - ASMIE_REPACK_Q8_0_R8 (272 B / 8x32): d[8], qs[8][32]
 *      - ASMIE_REPACK_Q4_K_R4 (608 B / 4x256): d[4], dmin[4], sc[4][8], m[4][8], qs[4][128], pad[16]
 *      - ASMIE_REPACK_Q4_K_R8 (1216 B / 8x256): d[8], dmin[8], sc[8][8], m[8][8], qs[8][128], pad[32]
 *   2. Exact freestanding ISO C99 fallbacks for all asmie_kops_v5_t slots.
 *   3. Runtime ISA overlay dispatch into x86_64 / AArch64 v5 assembly kernels.
 *
 * Wave-2 owner: asmie-v05-x86-asm
 */

#include "accel_internal.h"

#if !ASMIE_ARCH_ARM_CORTEX_M

/* Portable reference flash attention oracle (from src/kernels/portable/portable_attn.c) */
extern void asmie_portable_flash_attn_head_f32(float *out, const float *q,
                                               const asmie_attn_params_t *p);

/* ============================================================================
 * 1. Freestanding Math & Helper Utilities (Zero libm / libc)
 * ============================================================================ */

static float repack_fabsf(float x) {
    return asmie_bits_to_f32(asmie_f32_to_bits(x) & UINT32_C(0x7FFFFFFF));
}

static int repack_is_pos_finite(float x) {
    return (x > 0.0f) &&
           ((asmie_f32_to_bits(x) & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000));
}

static float repack_rsqrtf(float x) {
    float xhalf, y;
    uint32_t i;
    if (x <= 0.0f) {
        return 0.0f;
    }
    xhalf = 0.5f * x;
    i = UINT32_C(0x5F375A86) - (asmie_f32_to_bits(x) >> 1);
    y = asmie_bits_to_f32(i);
    y = y * (1.5f - xhalf * y * y);
    y = y * (1.5f - xhalf * y * y);
    y = y * (1.5f - xhalf * y * y);
    return y;
}

static int32_t repack_round_i32(float x) {
    if (x >= 0.0f) {
        return (int32_t)(x + 0.5f);
    }
    return -(int32_t)(-x + 0.5f);
}

static float repack_expf(float x) {
    float k_f, r, p;
    int32_t k;
    uint32_t scale_bits;
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return 1.65163625e38f;
    }
    k_f = x * 1.4426950408889634f;
    k   = repack_round_i32(k_f);
    r   = x - (float)k * 0.6931471805599453f;
    p   = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
          r * (0.041666668f + r * 0.008333334f))));
    scale_bits = (uint32_t)(k + 127) << 23;
    return p * asmie_bits_to_f32(scale_bits);
}

static void repack_k4_scale_min(uint32_t j, const uint8_t *q,
                                uint8_t *d_out, uint8_t *m_out) {
    if (j < 4U) {
        *d_out = (uint8_t)(q[j] & 63U);
        *m_out = (uint8_t)(q[j + 4U] & 63U);
    } else {
        *d_out = (uint8_t)((q[j + 4U] & 0x0FU) | ((q[j - 4U] >> 6) << 4));
        *m_out = (uint8_t)((q[j + 4U] >> 4)    | ((q[j]      >> 6) << 4));
    }
}

static asmie_repack_layout_t repack_resolve_layout(asmie_dtype_t src_dtype,
                                                   asmie_repack_layout_t layout) {
    if (layout != ASMIE_REPACK_AUTO) {
        return layout;
    }
    if (src_dtype == ASMIE_DTYPE_Q4_0) {
#if ASMIE_ARCH_AARCH64
        return ASMIE_REPACK_Q4_0_R4;
#else
        return ASMIE_REPACK_Q4_0_R8;
#endif
    }
    if (src_dtype == ASMIE_DTYPE_Q4_K) {
        return ASMIE_REPACK_Q4_K_R4;
    }
    if (src_dtype == ASMIE_DTYPE_Q8_0) {
        return ASMIE_REPACK_Q8_0_R8;
    }
    return ASMIE_REPACK_AUTO;
}

/* ============================================================================
 * 2. Portable C99 Reference Fallbacks for Repacked GEMVs (Canonical Sec 3.2)
 * ============================================================================ */

static void portable_v5_gemv_q4_0_rn(float *y, const void *w_rn, const void *x_q8,
                                     size_t m, size_t k, size_t rn) {
    const uint8_t *wp = (const uint8_t *)w_rn;
    const asmie_block_q8_0_t *xb = (const asmie_block_q8_0_t *)x_q8;
    size_t nblk, ng, g, b, r, j;
    size_t tile_bytes = rn * 18U; /* rn*2 scales + rn*16 qs */

    if (!y || !w_rn || !x_q8 || m == 0U || k == 0U || (k % ASMIE_QK_Q4_0) != 0U) {
        return;
    }
    nblk = k / ASMIE_QK_Q4_0;
    ng   = (m + rn - 1U) / rn;

    for (g = 0U; g < ng; ++g) {
        float acc[8];
        size_t r_base = g * rn;
        size_t r_lim  = (r_base + rn <= m) ? rn : (m - r_base);
        const uint8_t *gp = wp + g * nblk * tile_bytes;

        for (r = 0U; r < rn; ++r) {
            acc[r] = 0.0f;
        }
        for (b = 0U; b < nblk; ++b) {
            const uint8_t *tp = gp + b * tile_bytes;
            const asmie_f16_t *ds = (const asmie_f16_t *)(const void *)tp;
            const uint8_t *qs_base = tp + rn * 2U;
            float dx = asmie_f16_to_f32(xb[b].d);
            const int8_t *xq = xb[b].qs;

            for (r = 0U; r < r_lim; ++r) {
                const uint8_t *qr = qs_base + r * 16U;
                int32_t isum = 0;
                for (j = 0U; j < 16U; ++j) {
                    int32_t lo = (int32_t)(qr[j] & 0x0FU) - 8;
                    int32_t hi = (int32_t)(qr[j] >> 4)    - 8;
                    isum += lo * (int32_t)xq[j] + hi * (int32_t)xq[j + 16U];
                }
                acc[r] += asmie_f16_to_f32(ds[r]) * dx * (float)isum;
            }
        }
        for (r = 0U; r < r_lim; ++r) {
            y[r_base + r] = acc[r];
        }
    }
}

static void portable_v5_gemv_q4_0_r4_q8_0(float *y, const void *w_r4,
                                          const void *x_q8, size_t m, size_t k) {
    portable_v5_gemv_q4_0_rn(y, w_r4, x_q8, m, k, 4U);
}

static void portable_v5_gemv_q4_0_r8_q8_0(float *y, const void *w_r8,
                                          const void *x_q8, size_t m, size_t k) {
    portable_v5_gemv_q4_0_rn(y, w_r8, x_q8, m, k, 8U);
}

static void portable_v5_gemv_q8_0_r8_q8_0(float *y, const void *w_r8,
                                          const void *x_q8, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w_r8;
    const asmie_block_q8_0_t *xb = (const asmie_block_q8_0_t *)x_q8;
    size_t nblk, ng, g, b, r, j;

    if (!y || !w_r8 || !x_q8 || m == 0U || k == 0U || (k % ASMIE_QK_Q8_0) != 0U) {
        return;
    }
    nblk = k / ASMIE_QK_Q8_0;
    ng   = (m + 7U) / 8U;

    for (g = 0U; g < ng; ++g) {
        float acc[8];
        size_t r_base = g * 8U;
        size_t r_lim  = (r_base + 8U <= m) ? 8U : (m - r_base);
        const uint8_t *gp = wp + g * nblk * 272U;

        for (r = 0U; r < 8U; ++r) {
            acc[r] = 0.0f;
        }
        for (b = 0U; b < nblk; ++b) {
            const uint8_t *tp = gp + b * 272U;
            const asmie_f16_t *ds = (const asmie_f16_t *)(const void *)tp;
            const int8_t *qs_base = (const int8_t *)(tp + 16U);
            float dx = asmie_f16_to_f32(xb[b].d);
            const int8_t *xq = xb[b].qs;

            for (r = 0U; r < r_lim; ++r) {
                const int8_t *qr = qs_base + r * 32U;
                int32_t isum = 0;
                for (j = 0U; j < 32U; ++j) {
                    isum += (int32_t)qr[j] * (int32_t)xq[j];
                }
                acc[r] += asmie_f16_to_f32(ds[r]) * dx * (float)isum;
            }
        }
        for (r = 0U; r < r_lim; ++r) {
            y[r_base + r] = acc[r];
        }
    }
}

static void portable_v5_gemv_q4_k_rn(float *y, const void *w_rn, const void *x_q8k,
                                     size_t m, size_t k, size_t rn) {
    const uint8_t *wp = (const uint8_t *)w_rn;
    const asmie_block_q8_k_t *xb = (const asmie_block_q8_k_t *)x_q8k;
    size_t nblk, ng, g, b, r, c, l;
    size_t tile_bytes = (rn == 4U) ? 608U : 1216U;
    size_t off_dmin   = rn * 2U;
    size_t off_sc     = rn * 4U;
    size_t off_m      = rn * 12U;
    size_t off_qs     = rn * 20U;

    if (!y || !w_rn || !x_q8k || m == 0U || k == 0U || (k % ASMIE_QK_K) != 0U) {
        return;
    }
    nblk = k / ASMIE_QK_K;
    ng   = (m + rn - 1U) / rn;

    for (g = 0U; g < ng; ++g) {
        float acc[8];
        size_t r_base = g * rn;
        size_t r_lim  = (r_base + rn <= m) ? rn : (m - r_base);
        const uint8_t *gp = wp + g * nblk * tile_bytes;

        for (r = 0U; r < rn; ++r) {
            acc[r] = 0.0f;
        }
        for (b = 0U; b < nblk; ++b) {
            const uint8_t *tp = gp + b * tile_bytes;
            const asmie_f16_t *ds    = (const asmie_f16_t *)(const void *)tp;
            const asmie_f16_t *dmins = (const asmie_f16_t *)(const void *)(tp + off_dmin);
            const uint8_t *sc_base   = tp + off_sc;
            const uint8_t *m_base    = tp + off_m;
            const uint8_t *qs_base   = tp + off_qs;
            float dx = xb[b].d;
            const int8_t *xq = xb[b].qs;
            const int16_t *bsums = xb[b].bsums;

            for (r = 0U; r < r_lim; ++r) {
                const uint8_t *scr = sc_base + r * 8U;
                const uint8_t *mr  = m_base  + r * 8U;
                const uint8_t *qr  = qs_base + r * 128U;
                int32_t sumi    = 0;
                int32_t sum_min = 0;

                for (c = 0U; c < 4U; ++c) {
                    const uint8_t *qc = qr + c * 32U;
                    const int8_t  *x0 = xq + c * 64U;
                    const int8_t  *x1 = x0 + 32U;
                    int32_t isum0 = 0, isum1 = 0;
                    int32_t xsum0 = (int32_t)bsums[c * 4U + 0U] + (int32_t)bsums[c * 4U + 1U];
                    int32_t xsum1 = (int32_t)bsums[c * 4U + 2U] + (int32_t)bsums[c * 4U + 3U];
                    for (l = 0U; l < 32U; ++l) {
                        isum0 += (int32_t)(qc[l] & 0x0FU) * (int32_t)x0[l];
                        isum1 += (int32_t)(qc[l] >> 4)    * (int32_t)x1[l];
                    }
                    sumi    += (int32_t)scr[c * 2U + 0U] * isum0
                             + (int32_t)scr[c * 2U + 1U] * isum1;
                    sum_min += (int32_t)mr[c * 2U + 0U]  * xsum0
                             + (int32_t)mr[c * 2U + 1U]  * xsum1;
                }
                acc[r] += dx * (asmie_f16_to_f32(ds[r])    * (float)sumi
                              - asmie_f16_to_f32(dmins[r]) * (float)sum_min);
            }
        }
        for (r = 0U; r < r_lim; ++r) {
            y[r_base + r] = acc[r];
        }
    }
}

static void portable_v5_gemv_q4_k_r4_q8_k(float *y, const void *w_r4,
                                          const void *x_q8k, size_t m, size_t k) {
    portable_v5_gemv_q4_k_rn(y, w_r4, x_q8k, m, k, 4U);
}

static void portable_v5_gemv_q4_k_r8_q8_k(float *y, const void *w_r8,
                                          const void *x_q8k, size_t m, size_t k) {
    portable_v5_gemv_q4_k_rn(y, w_r8, x_q8k, m, k, 8U);
}

/* ============================================================================
 * 3. Portable C99 Fallbacks for MXFP4, Tiled GEMMs, Fused Norms & TQ/Mask/Argmax
 * ============================================================================ */

static const int8_t k_e2m1_2x_i8[16] = {
     0,  1,  2,  3,  4,  6,  8,  12,
     0, -1, -2, -3, -4, -6, -8, -12
};

static float portable_vec_dot_mxfp4_q8_0(const void *w_row, const void *x_q8, size_t k) {
    const asmie_block_mxfp4_t *wb = (const asmie_block_mxfp4_t *)w_row;
    const asmie_block_q8_0_t  *xb = (const asmie_block_q8_0_t *)x_q8;
    size_t nb = k / ASMIE_QK_MXFP4;
    float acc = 0.0f;
    size_t b, j;

    for (b = 0U; b < nb; ++b) {
        float scale = 0.5f * asmie_e8m0_to_f32(wb[b].e) * asmie_f16_to_f32(xb[b].d);
        const uint8_t *q  = wb[b].qs;
        const int8_t  *xq = xb[b].qs;
        int32_t isum = 0;
        for (j = 0U; j < 16U; ++j) {
            int32_t lo = (int32_t)k_e2m1_2x_i8[q[j] & 0x0FU];
            int32_t hi = (int32_t)k_e2m1_2x_i8[q[j] >> 4];
            isum += lo * (int32_t)xq[j] + hi * (int32_t)xq[j + 16U];
        }
        acc += scale * (float)isum;
    }
    return acc;
}

static void portable_v5_gemv_mxfp4_q8_0(float *y, const void *w_mxfp4,
                                        const void *x_q8, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w_mxfp4;
    size_t row_bytes, r;
    if (!y || !w_mxfp4 || !x_q8 || m == 0U || k == 0U || (k % ASMIE_QK_MXFP4) != 0U) {
        return;
    }
    row_bytes = (k / ASMIE_QK_MXFP4) * sizeof(asmie_block_mxfp4_t);
    for (r = 0U; r < m; ++r) {
        y[r] = portable_vec_dot_mxfp4_q8_0(wp + r * row_bytes, x_q8, k);
    }
}

static void portable_v5_gemm_tiled_q4_k_q8_k(float *c, const void *a_q8k,
                                             const void *b_q4k,
                                             const asmie_gemm_params_t *p) {
    asmie_kops_t kops;
    uint32_t mi, ni;
    if (!c || !a_q8k || !b_q4k || !p || p->m == 0U || p->n == 0U || p->k == 0U) {
        return;
    }
    asmie_kernels_init(&kops, 0U);
    for (mi = 0U; mi < p->m; ++mi) {
        const uint8_t *arow = (const uint8_t *)a_q8k + (size_t)mi * (size_t)p->lda_bytes;
        float *crow = (float *)(void *)((uint8_t *)c + (size_t)mi * (size_t)p->ldc_bytes);
        if ((p->flags & ASMIE_GEMM_FLAG_ACCUM) == 0U) {
            for (ni = 0U; ni < p->n; ++ni) {
                const uint8_t *brow = (const uint8_t *)b_q4k + (size_t)ni * (size_t)p->ldb_bytes;
                float val = 0.0f;
                kops.vec_dot_q4_k_q8_k(&val, brow, arow, (size_t)p->k);
                crow[ni] = val;
            }
        } else {
            for (ni = 0U; ni < p->n; ++ni) {
                const uint8_t *brow = (const uint8_t *)b_q4k + (size_t)ni * (size_t)p->ldb_bytes;
                float val = 0.0f;
                kops.vec_dot_q4_k_q8_k(&val, brow, arow, (size_t)p->k);
                crow[ni] += val;
            }
        }
    }
}

static void portable_v5_gemm_tiled_q6_k_q8_k(float *c, const void *a_q8k,
                                             const void *b_q6k,
                                             const asmie_gemm_params_t *p) {
    asmie_kops_t kops;
    uint32_t mi, ni;
    if (!c || !a_q8k || !b_q6k || !p || p->m == 0U || p->n == 0U || p->k == 0U) {
        return;
    }
    asmie_kernels_init(&kops, 0U);
    for (mi = 0U; mi < p->m; ++mi) {
        const uint8_t *arow = (const uint8_t *)a_q8k + (size_t)mi * (size_t)p->lda_bytes;
        float *crow = (float *)(void *)((uint8_t *)c + (size_t)mi * (size_t)p->ldc_bytes);
        if ((p->flags & ASMIE_GEMM_FLAG_ACCUM) == 0U) {
            for (ni = 0U; ni < p->n; ++ni) {
                const uint8_t *brow = (const uint8_t *)b_q6k + (size_t)ni * (size_t)p->ldb_bytes;
                float val = 0.0f;
                kops.vec_dot_q6_k_q8_k(&val, brow, arow, (size_t)p->k);
                crow[ni] = val;
            }
        } else {
            for (ni = 0U; ni < p->n; ++ni) {
                const uint8_t *brow = (const uint8_t *)b_q6k + (size_t)ni * (size_t)p->ldb_bytes;
                float val = 0.0f;
                kops.vec_dot_q6_k_q8_k(&val, brow, arow, (size_t)p->k);
                crow[ni] += val;
            }
        }
    }
}

static void portable_v5_gemm_tiled_mxfp4_q8_0(float *c, const void *a_q8,
                                              const void *b_mxfp4,
                                              const asmie_gemm_params_t *p) {
    uint32_t mi, ni;
    if (!c || !a_q8 || !b_mxfp4 || !p || p->m == 0U || p->n == 0U || p->k == 0U) {
        return;
    }
    for (mi = 0U; mi < p->m; ++mi) {
        const uint8_t *arow = (const uint8_t *)a_q8 + (size_t)mi * (size_t)p->lda_bytes;
        float *crow = (float *)(void *)((uint8_t *)c + (size_t)mi * (size_t)p->ldc_bytes);
        for (ni = 0U; ni < p->n; ++ni) {
            const uint8_t *brow = (const uint8_t *)b_mxfp4 + (size_t)ni * (size_t)p->ldb_bytes;
            float val = portable_vec_dot_mxfp4_q8_0(brow, arow, (size_t)p->k);
            if ((p->flags & ASMIE_GEMM_FLAG_ACCUM) != 0U) {
                crow[ni] += val;
            } else {
                crow[ni] = val;
            }
        }
    }
}

static void portable_v5_gemm_tiled_tq1_58_lut(float *c, const void *a_lut,
                                              const void *b_tiles,
                                              const asmie_gemm_params_t *p) {
    asmie_kops_t kops;
    uint32_t mi, ni;
    float tmp[ASMIE_TILE_M_TQ1_58];

    if (!c || !a_lut || !b_tiles || !p || p->m == 0U || p->n == 0U || p->k == 0U) {
        return;
    }
    asmie_kernels_init(&kops, 0U);
    for (mi = 0U; mi < p->m; ++mi) {
        const uint8_t *arow = (const uint8_t *)a_lut + (size_t)mi * (size_t)p->lda_bytes;
        float *crow = (float *)(void *)((uint8_t *)c + (size_t)mi * (size_t)p->ldc_bytes);
        if ((p->flags & ASMIE_GEMM_FLAG_ACCUM) == 0U) {
            kops.gemv_tq1_58_lut(crow, b_tiles, arow, (size_t)p->n, (size_t)p->k);
        } else {
            uint32_t strip;
            for (strip = 0U; strip * ASMIE_TILE_M_TQ1_58 < p->n; ++strip) {
                uint32_t base = strip * ASMIE_TILE_M_TQ1_58;
                uint32_t lim  = (base + ASMIE_TILE_M_TQ1_58 <= p->n)
                                    ? ASMIE_TILE_M_TQ1_58 : (p->n - base);
                const uint8_t *bt = (const uint8_t *)b_tiles + (size_t)strip * (size_t)p->ldb_bytes;
                kops.gemv_tq1_58_lut(tmp, bt, arow, (size_t)lim, (size_t)p->k);
                for (ni = 0U; ni < lim; ++ni) {
                    crow[base + ni] += tmp[ni];
                }
            }
        }
    }
}

static void portable_v5_rmsnorm_quant_q8_k(void *out_q8k, const float *x,
                                           const float *w, size_t n, float eps) {
    asmie_block_q8_k_t *dst = (asmie_block_q8_k_t *)out_q8k;
    float ss = 0.0f;
    float inv_rms;
    size_t nb, b, i;

    if (!out_q8k || !x || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        ss += x[i] * x[i];
    }
    inv_rms = repack_rsqrtf(ss / (float)n + eps);
    nb = (n + ASMIE_QK_Q8_K - 1U) / ASMIE_QK_Q8_K;

    for (b = 0U; b < nb; ++b) {
        size_t base = b * ASMIE_QK_Q8_K;
        float vals[ASMIE_QK_Q8_K];
        float amax = 0.0f;
        float d, id;
        size_t j, sb;

        for (j = 0U; j < ASMIE_QK_Q8_K; ++j) {
            float v = 0.0f;
            if (base + j < n) {
                v = x[base + j] * inv_rms;
                if (w != NULL) {
                    v *= w[base + j];
                }
            }
            vals[j] = v;
            if (repack_fabsf(v) > amax) {
                amax = repack_fabsf(v);
            }
        }
        d  = amax * (1.0f / 127.0f);
        id = repack_is_pos_finite(amax) ? (127.0f / amax) : 0.0f;
        dst[b].d = d;

        for (sb = 0U; sb < 16U; ++sb) {
            int32_t bsum = 0;
            for (j = 0U; j < 16U; ++j) {
                int32_t q = repack_round_i32(vals[sb * 16U + j] * id);
                if (q > 127) {
                    q = 127;
                } else if (q < -127) {
                    q = -127;
                }
                dst[b].qs[sb * 16U + j] = (int8_t)q;
                bsum += q;
            }
            dst[b].bsums[sb] = (int16_t)bsum;
        }
    }
}

static void portable_v5_add_rmsnorm_quant_q8_0(float *x_inout, const float *res,
                                               void *out_q8, const float *w,
                                               size_t n, float eps) {
    asmie_block_q8_0_t *dst = (asmie_block_q8_0_t *)out_q8;
    float ss = 0.0f;
    float inv_rms;
    size_t nb, b, i;

    if (!x_inout || !out_q8 || n == 0U) {
        return;
    }
    if (res != NULL) {
        for (i = 0U; i < n; ++i) {
            float v = x_inout[i] + res[i];
            x_inout[i] = v;
            ss += v * v;
        }
    } else {
        for (i = 0U; i < n; ++i) {
            float v = x_inout[i];
            ss += v * v;
        }
    }
    inv_rms = repack_rsqrtf(ss / (float)n + eps);
    nb = (n + ASMIE_QK_Q8_0 - 1U) / ASMIE_QK_Q8_0;

    for (b = 0U; b < nb; ++b) {
        size_t base = b * ASMIE_QK_Q8_0;
        float vals[ASMIE_QK_Q8_0];
        float amax = 0.0f;
        float d, id;
        size_t j;

        for (j = 0U; j < ASMIE_QK_Q8_0; ++j) {
            float v = 0.0f;
            if (base + j < n) {
                v = x_inout[base + j] * inv_rms;
                if (w != NULL) {
                    v *= w[base + j];
                }
            }
            vals[j] = v;
            if (repack_fabsf(v) > amax) {
                amax = repack_fabsf(v);
            }
        }
        d  = amax * (1.0f / 127.0f);
        id = repack_is_pos_finite(amax) ? (127.0f / amax) : 0.0f;
        dst[b].d = asmie_f32_to_f16(d);
        for (j = 0U; j < ASMIE_QK_Q8_0; ++j) {
            int32_t q = repack_round_i32(vals[j] * id);
            if (q > 127) {
                q = 127;
            } else if (q < -127) {
                q = -127;
            }
            dst[b].qs[j] = (int8_t)q;
        }
    }
}

static void portable_v5_add_rmsnorm_quant_q8_k(float *x_inout, const float *res,
                                               void *out_q8k, const float *w,
                                               size_t n, float eps) {
    size_t i;
    if (!x_inout || !out_q8k || n == 0U) {
        return;
    }
    if (res != NULL) {
        for (i = 0U; i < n; ++i) {
            x_inout[i] += res[i];
        }
    }
    portable_v5_rmsnorm_quant_q8_k(out_q8k, x_inout, w, n, eps);
}

static void portable_v5_fused_gate_up_swiglu_q4_k(float *out, const void *w_gate,
                                                  const void *w_up, const void *x_q8k,
                                                  size_t m, size_t k) {
    asmie_kops_t kops;
    const uint8_t *wg = (const uint8_t *)w_gate;
    const uint8_t *wu = (const uint8_t *)w_up;
    size_t row_bytes, r;

    if (!out || !w_gate || !w_up || !x_q8k || m == 0U || k == 0U || (k % ASMIE_QK_K) != 0U) {
        return;
    }
    asmie_kernels_init(&kops, 0U);
    row_bytes = (k / ASMIE_QK_K) * sizeof(asmie_block_q4_k_t);
    for (r = 0U; r < m; ++r) {
        float g = 0.0f, u = 0.0f;
        kops.vec_dot_q4_k_q8_k(&g, wg + r * row_bytes, x_q8k, k);
        kops.vec_dot_q4_k_q8_k(&u, wu + r * row_bytes, x_q8k, k);
        out[r] = (g / (1.0f + repack_expf(-g))) * u;
    }
}

static void portable_v5_turboquant_dot_3bit(float *out, const float *q_rot,
                                            const uint8_t *k_packed, uint32_t d) {
    static const float k_c[8] = {
        -2.1520f, -1.3440f, -0.7560f, -0.2451f,
        +0.2451f, +0.7560f, +1.3440f, +2.1520f
    };
    asmie_f16_t norm_f16;
    float norm_eff, sigma, acc = 0.0f;
    const uint8_t *bits;
    uint32_t i = 0U, b_off = 0U;

    if (!out) {
        return;
    }
    if (!q_rot || !k_packed || d == 0U) {
        *out = 0.0f;
        return;
    }
    norm_f16 = (asmie_f16_t)((uint16_t)k_packed[0] | ((uint16_t)k_packed[1] << 8));
    norm_eff = asmie_f16_to_f32(norm_f16);
    if (!repack_is_pos_finite(norm_eff)) {
        *out = 0.0f;
        return;
    }
    sigma = norm_eff * repack_rsqrtf((float)d);
    bits  = k_packed + 2U;

    for (; i + 8U <= d; i += 8U, b_off += 3U) {
        uint32_t w24 = (uint32_t)bits[b_off + 0U]
                     | ((uint32_t)bits[b_off + 1U] << 8)
                     | ((uint32_t)bits[b_off + 2U] << 16);
        acc += q_rot[i + 0U] * k_c[(w24 >>  0) & 7U]
             + q_rot[i + 1U] * k_c[(w24 >>  3) & 7U]
             + q_rot[i + 2U] * k_c[(w24 >>  6) & 7U]
             + q_rot[i + 3U] * k_c[(w24 >>  9) & 7U]
             + q_rot[i + 4U] * k_c[(w24 >> 12) & 7U]
             + q_rot[i + 5U] * k_c[(w24 >> 15) & 7U]
             + q_rot[i + 6U] * k_c[(w24 >> 18) & 7U]
             + q_rot[i + 7U] * k_c[(w24 >> 21) & 7U];
    }
    for (; i < d; ++i) {
        uint32_t bit_pos  = i * 3U;
        uint32_t byte_idx = bit_pos >> 3;
        uint32_t bit_off  = bit_pos & 7U;
        uint32_t raw      = (uint32_t)bits[byte_idx] >> bit_off;
        if (bit_off > 5U) {
            raw |= (uint32_t)bits[byte_idx + 1U] << (8U - bit_off);
        }
        acc += q_rot[i] * k_c[raw & 7U];
    }
    *out = acc * sigma;
}

static void portable_v5_turboquant_dot_qjl_1bit(float *out, const float *q_s,
                                                const uint8_t *z_bits, uint32_t d) {
    float acc = 0.0f;
    uint32_t i;
    if (!out) {
        return;
    }
    if (!q_s || !z_bits || d == 0U) {
        *out = 0.0f;
        return;
    }
    for (i = 0U; i < d; ++i) {
        uint32_t b = ((uint32_t)z_bits[i >> 3] >> (i & 7U)) & 1U;
        acc += b ? q_s[i] : -q_s[i];
    }
    *out = acc;
}

static void portable_v5_apply_token_mask_f32(float *logits,
                                             const uint64_t *bitset,
                                             uint32_t vocab_size) {
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    uint32_t i;
    if (!logits || !bitset) {
        return;
    }
    for (i = 0U; i < vocab_size; ++i) {
        if (((bitset[i >> 6] >> (i & 63U)) & UINT64_C(1)) == 0U) {
            logits[i] = neg_inf;
        }
    }
}

static int32_t portable_v5_argmax_f32(const float *x, uint32_t n) {
    return asmie_sampler_greedy(x, n);
}

/* ============================================================================
 * 4. v5 Extended Kernel VTable Initialization
 * ============================================================================ */

void asmie_kops_v5_init(asmie_kops_v5_t *v5, uint64_t isa_flags) {
    if (!v5) {
        return;
    }
    asmie_fs_memzero(v5, sizeof(*v5));
    v5->backend_name              = "portable-c99-v5";
    v5->active_isa                = ASMIE_ISA_PORTABLE;
    v5->gemv_q4_0_r4_q8_0         = portable_v5_gemv_q4_0_r4_q8_0;
    v5->gemv_q4_0_r8_q8_0         = portable_v5_gemv_q4_0_r8_q8_0;
    v5->gemv_q4_k_r4_q8_k         = portable_v5_gemv_q4_k_r4_q8_k;
    v5->gemv_q4_k_r8_q8_k         = portable_v5_gemv_q4_k_r8_q8_k;
    v5->gemv_q8_0_r8_q8_0         = portable_v5_gemv_q8_0_r8_q8_0;
    v5->gemm_tiled_q4_k_q8_k      = portable_v5_gemm_tiled_q4_k_q8_k;
    v5->gemm_tiled_q6_k_q8_k      = portable_v5_gemm_tiled_q6_k_q8_k;
    v5->gemm_tiled_mxfp4_q8_0     = portable_v5_gemm_tiled_mxfp4_q8_0;
    v5->gemm_tiled_tq1_58_lut     = portable_v5_gemm_tiled_tq1_58_lut;
    v5->gemv_mxfp4_q8_0           = portable_v5_gemv_mxfp4_q8_0;
    v5->rmsnorm_quant_q8_k        = portable_v5_rmsnorm_quant_q8_k;
    v5->add_rmsnorm_quant_q8_0    = portable_v5_add_rmsnorm_quant_q8_0;
    v5->add_rmsnorm_quant_q8_k    = portable_v5_add_rmsnorm_quant_q8_k;
    v5->fused_gate_up_swiglu_q4_k = portable_v5_fused_gate_up_swiglu_q4_k;
    v5->flash_attn_q8_0_head_f32  = asmie_portable_flash_attn_head_f32;
    v5->flash_attn_q4_0_head_f32  = asmie_portable_flash_attn_head_f32;
    v5->flash_attn_gqa_group_f32  = NULL;
    v5->turboquant_dot_3bit_simd  = portable_v5_turboquant_dot_3bit;
    v5->turboquant_dot_qjl_1bit   = portable_v5_turboquant_dot_qjl_1bit;
    v5->apply_token_mask_f32      = portable_v5_apply_token_mask_f32;
    v5->argmax_f32                = portable_v5_argmax_f32;

    if (isa_flags == ASMIE_ISA_PORTABLE) {
        return;
    }
#if ASMIE_USE_ASM
#  if ASMIE_ARCH_X86_64
    asmie_kops_v5_register_x86_64(v5, isa_flags);
#  elif ASMIE_ARCH_AARCH64
    asmie_kops_v5_register_aarch64(v5, isa_flags);
#  endif
#endif
}

/* ============================================================================
 * 5. Public Weight Repacking & Tiled Quantized GEMM APIs
 * ============================================================================ */

size_t asmie_repack_bytes_required(asmie_dtype_t src_dtype,
                                   size_t m,
                                   size_t k,
                                   asmie_repack_layout_t layout) {
    asmie_repack_layout_t eff = repack_resolve_layout(src_dtype, layout);
    if (m == 0U || k == 0U) {
        return 0U;
    }
    if (eff == ASMIE_REPACK_Q4_0_R4 && src_dtype == ASMIE_DTYPE_Q4_0 &&
        (k % ASMIE_QK_Q4_0) == 0U) {
        size_t groups = (m + 3U) / 4U;
        size_t nblk   = k / ASMIE_QK_Q4_0;
        return groups * nblk * 72U;
    }
    if (eff == ASMIE_REPACK_Q4_0_R8 && src_dtype == ASMIE_DTYPE_Q4_0 &&
        (k % ASMIE_QK_Q4_0) == 0U) {
        size_t groups = (m + 7U) / 8U;
        size_t nblk   = k / ASMIE_QK_Q4_0;
        return groups * nblk * 144U;
    }
    if (eff == ASMIE_REPACK_Q8_0_R8 && src_dtype == ASMIE_DTYPE_Q8_0 &&
        (k % ASMIE_QK_Q8_0) == 0U) {
        size_t groups = (m + 7U) / 8U;
        size_t nblk   = k / ASMIE_QK_Q8_0;
        return groups * nblk * 272U;
    }
    if (eff == ASMIE_REPACK_Q4_K_R4 && src_dtype == ASMIE_DTYPE_Q4_K &&
        (k % ASMIE_QK_K) == 0U) {
        size_t groups = (m + 3U) / 4U;
        size_t nblk   = k / ASMIE_QK_K;
        return groups * nblk * 608U;
    }
    if (eff == ASMIE_REPACK_Q4_K_R8 && src_dtype == ASMIE_DTYPE_Q4_K &&
        (k % ASMIE_QK_K) == 0U) {
        size_t groups = (m + 7U) / 8U;
        size_t nblk   = k / ASMIE_QK_K;
        return groups * nblk * 1216U;
    }
    return 0U;
}

asmie_status_t asmie_repack_weights(void *dst,
                                    size_t dst_bytes,
                                    const void *src,
                                    asmie_dtype_t src_dtype,
                                    size_t m,
                                    size_t k,
                                    asmie_repack_layout_t layout) {
    asmie_repack_layout_t eff;
    size_t req;
    uint8_t *dp = (uint8_t *)dst;

    if (!dst || !src || m == 0U || k == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    eff = repack_resolve_layout(src_dtype, layout);
    req = asmie_repack_bytes_required(src_dtype, m, k, eff);
    if (req == 0U) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    if (dst_bytes < req) {
        return ASMIE_ERR_BOUNDS;
    }

    if (eff == ASMIE_REPACK_Q4_0_R4 || eff == ASMIE_REPACK_Q4_0_R8) {
        const asmie_block_q4_0_t *sb = (const asmie_block_q4_0_t *)src;
        size_t rn = (eff == ASMIE_REPACK_Q4_0_R4) ? 4U : 8U;
        size_t tile_bytes = rn * 18U;
        size_t nblk = k / ASMIE_QK_Q4_0;
        size_t ng   = (m + rn - 1U) / rn;
        size_t g, b, r;

        for (g = 0U; g < ng; ++g) {
            size_t r_base = g * rn;
            uint8_t *gp = dp + g * nblk * tile_bytes;
            for (b = 0U; b < nblk; ++b) {
                uint8_t *tp = gp + b * tile_bytes;
                asmie_f16_t *ds = (asmie_f16_t *)(void *)tp;
                uint8_t *qs_base = tp + rn * 2U;
                for (r = 0U; r < rn; ++r) {
                    if (r_base + r < m) {
                        const asmie_block_q4_0_t *blk = &sb[(r_base + r) * nblk + b];
                        ds[r] = blk->d;
                        asmie_fs_memcpy(qs_base + r * 16U, blk->qs, 16U);
                    } else {
                        ds[r] = 0U;
                        asmie_fs_memzero(qs_base + r * 16U, 16U);
                    }
                }
            }
        }
        return ASMIE_OK;
    }

    if (eff == ASMIE_REPACK_Q8_0_R8) {
        const asmie_block_q8_0_t *sb = (const asmie_block_q8_0_t *)src;
        size_t nblk = k / ASMIE_QK_Q8_0;
        size_t ng   = (m + 7U) / 8U;
        size_t g, b, r;

        for (g = 0U; g < ng; ++g) {
            size_t r_base = g * 8U;
            uint8_t *gp = dp + g * nblk * 272U;
            for (b = 0U; b < nblk; ++b) {
                uint8_t *tp = gp + b * 272U;
                asmie_f16_t *ds = (asmie_f16_t *)(void *)tp;
                uint8_t *qs_base = tp + 16U;
                for (r = 0U; r < 8U; ++r) {
                    if (r_base + r < m) {
                        const asmie_block_q8_0_t *blk = &sb[(r_base + r) * nblk + b];
                        ds[r] = blk->d;
                        asmie_fs_memcpy(qs_base + r * 32U, blk->qs, 32U);
                    } else {
                        ds[r] = 0U;
                        asmie_fs_memzero(qs_base + r * 32U, 32U);
                    }
                }
            }
        }
        return ASMIE_OK;
    }

    if (eff == ASMIE_REPACK_Q4_K_R4 || eff == ASMIE_REPACK_Q4_K_R8) {
        const asmie_block_q4_k_t *sb = (const asmie_block_q4_k_t *)src;
        size_t rn         = (eff == ASMIE_REPACK_Q4_K_R4) ? 4U : 8U;
        size_t tile_bytes = (rn == 4U) ? 608U : 1216U;
        size_t pad_bytes  = (rn == 4U) ? 16U  : 32U;
        size_t off_dmin   = rn * 2U;
        size_t off_sc     = rn * 4U;
        size_t off_m      = rn * 12U;
        size_t off_qs     = rn * 20U;
        size_t off_pad    = tile_bytes - pad_bytes;
        size_t nblk = k / ASMIE_QK_K;
        size_t ng   = (m + rn - 1U) / rn;
        size_t g, b, r;
        uint32_t j;

        for (g = 0U; g < ng; ++g) {
            size_t r_base = g * rn;
            uint8_t *gp = dp + g * nblk * tile_bytes;
            for (b = 0U; b < nblk; ++b) {
                uint8_t *tp = gp + b * tile_bytes;
                asmie_f16_t *ds    = (asmie_f16_t *)(void *)tp;
                asmie_f16_t *dmins = (asmie_f16_t *)(void *)(tp + off_dmin);
                uint8_t *sc_base   = tp + off_sc;
                uint8_t *m_base    = tp + off_m;
                uint8_t *qs_base   = tp + off_qs;

                for (r = 0U; r < rn; ++r) {
                    if (r_base + r < m) {
                        const asmie_block_q4_k_t *blk = &sb[(r_base + r) * nblk + b];
                        ds[r]    = blk->d;
                        dmins[r] = blk->dmin;
                        for (j = 0U; j < 8U; ++j) {
                            repack_k4_scale_min(j, blk->scales,
                                                &sc_base[r * 8U + j],
                                                &m_base[r * 8U + j]);
                        }
                        asmie_fs_memcpy(qs_base + r * 128U, blk->qs, 128U);
                    } else {
                        ds[r]    = 0U;
                        dmins[r] = 0U;
                        asmie_fs_memzero(sc_base + r * 8U, 8U);
                        asmie_fs_memzero(m_base  + r * 8U, 8U);
                        asmie_fs_memzero(qs_base + r * 128U, 128U);
                    }
                }
                asmie_fs_memzero(tp + off_pad, pad_bytes);
            }
        }
        return ASMIE_OK;
    }

    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_gemv_repacked(float *y,
                                   const void *w_repacked,
                                   const void *x_quant,
                                   size_t m,
                                   size_t k,
                                   asmie_repack_layout_t layout) {
    asmie_kops_v5_t v5;
    if (!y || !w_repacked || !x_quant || m == 0U || k == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    asmie_kops_v5_init(&v5, asmie_cpu_detect_isa());
    switch (layout) {
        case ASMIE_REPACK_Q4_0_R4:
            if ((k % ASMIE_QK_Q4_0) != 0U) {
                return ASMIE_ERR_INVALID_ARG;
            }
            v5.gemv_q4_0_r4_q8_0(y, w_repacked, x_quant, m, k);
            return ASMIE_OK;
        case ASMIE_REPACK_Q4_0_R8:
            if ((k % ASMIE_QK_Q4_0) != 0U) {
                return ASMIE_ERR_INVALID_ARG;
            }
            v5.gemv_q4_0_r8_q8_0(y, w_repacked, x_quant, m, k);
            return ASMIE_OK;
        case ASMIE_REPACK_Q8_0_R8:
            if ((k % ASMIE_QK_Q8_0) != 0U) {
                return ASMIE_ERR_INVALID_ARG;
            }
            v5.gemv_q8_0_r8_q8_0(y, w_repacked, x_quant, m, k);
            return ASMIE_OK;
        case ASMIE_REPACK_Q4_K_R4:
            if ((k % ASMIE_QK_K) != 0U) {
                return ASMIE_ERR_INVALID_ARG;
            }
            v5.gemv_q4_k_r4_q8_k(y, w_repacked, x_quant, m, k);
            return ASMIE_OK;
        case ASMIE_REPACK_Q4_K_R8:
            if ((k % ASMIE_QK_K) != 0U) {
                return ASMIE_ERR_INVALID_ARG;
            }
            v5.gemv_q4_k_r8_q8_k(y, w_repacked, x_quant, m, k);
            return ASMIE_OK;
        default:
            return ASMIE_ERR_UNSUPPORTED;
    }
}

asmie_status_t asmie_gemm_tiled_mxfp4_f32(float *c,
                                          const void *a,
                                          const void *b_mxfp4,
                                          const asmie_gemm_params_t *p) {
    uint32_t mi, ni;
    if (!c || !a || !b_mxfp4 || !p || p->m == 0U || p->n == 0U || p->k == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (p->dtype_a == (uint32_t)ASMIE_DTYPE_Q8_0 && (p->k % ASMIE_QK_MXFP4) == 0U) {
        asmie_kops_v5_t v5;
        asmie_kops_v5_init(&v5, asmie_cpu_detect_isa());
        v5.gemm_tiled_mxfp4_q8_0(c, a, b_mxfp4, p);
        return ASMIE_OK;
    }
    /* Fast zero-malloc K-strip Q8_0 quantized tiled GEMM for large LLM shapes
     * (m >= 8 && k >= 512 && k % 32 == 0); smaller shapes stay exact FP32. */
    if (p->dtype_a == (uint32_t)ASMIE_DTYPE_F32 &&
        p->m >= 8U && p->k >= 512U && (p->k % ASMIE_QK_MXFP4) == 0U) {
        asmie_kops_t    kops;
        asmie_kops_v5_t v5;
        uint64_t        isa = asmie_cpu_detect_isa();
        asmie_kernels_init(&kops, isa);
        asmie_kops_v5_init(&v5, isa);
        if (kops.quantize_row_q8_0 != NULL && v5.gemm_tiled_mxfp4_q8_0 != NULL) {
            /* 8 rows x 32 blocks (KC = 1024) = 8,704 B stack (zero malloc!) */
            asmie_block_q8_0_t a_strip[8U * 32U];
            uint32_t m0, k0;
            for (m0 = 0U; m0 < p->m; m0 += 8U) {
                uint32_t mr = (p->m - m0 < 8U) ? (p->m - m0) : 8U;
                float *c_sub = (float *)(void *)((uint8_t *)c + (size_t)m0 * (size_t)p->ldc_bytes);
                for (k0 = 0U; k0 < p->k; k0 += 1024U) {
                    uint32_t kc = (p->k - k0 < 1024U) ? (p->k - k0) : 1024U;
                    uint32_t kc_blks = kc / ASMIE_QK_MXFP4;
                    uint32_t r;
                    asmie_gemm_params_t sub = *p;
                    for (r = 0U; r < mr; ++r) {
                        const float *ar = (const float *)(const void *)(
                            (const uint8_t *)a + (size_t)(m0 + r) * (size_t)p->lda_bytes);
                        kops.quantize_row_q8_0(&a_strip[r * kc_blks], ar + k0, (size_t)kc);
                    }
                    sub.m = mr;
                    sub.k = kc;
                    sub.lda_bytes = (uint64_t)kc_blks * sizeof(asmie_block_q8_0_t);
                    sub.dtype_a   = (uint32_t)ASMIE_DTYPE_Q8_0;
                    if (k0 > 0U) {
                        sub.flags |= ASMIE_GEMM_FLAG_ACCUM;
                    }
                    v5.gemm_tiled_mxfp4_q8_0(
                        c_sub,
                        a_strip,
                        (const uint8_t *)b_mxfp4 + (size_t)(k0 / ASMIE_QK_MXFP4) * sizeof(asmie_block_mxfp4_t),
                        &sub);
                }
            }
            return ASMIE_OK;
        }
    }
    for (mi = 0U; mi < p->m; ++mi) {
        const float *arow = (const float *)(const void *)((const uint8_t *)a + (size_t)mi * (size_t)p->lda_bytes);
        float *crow = (float *)(void *)((uint8_t *)c + (size_t)mi * (size_t)p->ldc_bytes);
        for (ni = 0U; ni < p->n; ++ni) {
            const uint8_t *brow = (const uint8_t *)b_mxfp4 + (size_t)ni * (size_t)p->ldb_bytes;
            float val = asmie_vec_dot_mxfp4_f32(brow, arow, (size_t)p->k);
            if ((p->flags & ASMIE_GEMM_FLAG_ACCUM) != 0U) {
                crow[ni] += val;
            } else {
                crow[ni] = val;
            }
        }
    }
    return ASMIE_OK;
}

asmie_status_t asmie_gemm_tiled_q4_k_q8_k(float *c,
                                          const void *a_q8k,
                                          const void *b_q4k,
                                          const asmie_gemm_params_t *p) {
    asmie_kops_v5_t v5;
    if (!c || !a_q8k || !b_q4k || !p || p->m == 0U || p->n == 0U || p->k == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    asmie_kops_v5_init(&v5, asmie_cpu_detect_isa());
    if (v5.gemm_tiled_q4_k_q8_k != NULL) {
        v5.gemm_tiled_q4_k_q8_k(c, a_q8k, b_q4k, p);
        return ASMIE_OK;
    }
    portable_v5_gemm_tiled_q4_k_q8_k(c, a_q8k, b_q4k, p);
    return ASMIE_OK;
}

const char *asmie_accel_backend_name(void) {
    asmie_kops_v5_t v5;
    asmie_kops_v5_init(&v5, asmie_cpu_detect_isa());
    return v5.backend_name ? v5.backend_name : "portable-c99-v5";
}

#else /* ASMIE_ARCH_ARM_CORTEX_M */

size_t asmie_repack_bytes_required(asmie_dtype_t src_dtype, size_t m, size_t k,
                                   asmie_repack_layout_t layout) {
    ASMIE_UNUSED(src_dtype); ASMIE_UNUSED(m); ASMIE_UNUSED(k); ASMIE_UNUSED(layout);
    return 0U;
}

asmie_status_t asmie_repack_weights(void *dst, size_t dst_bytes, const void *src,
                                    asmie_dtype_t src_dtype, size_t m, size_t k,
                                    asmie_repack_layout_t layout) {
    ASMIE_UNUSED(dst); ASMIE_UNUSED(dst_bytes); ASMIE_UNUSED(src);
    ASMIE_UNUSED(src_dtype); ASMIE_UNUSED(m); ASMIE_UNUSED(k); ASMIE_UNUSED(layout);
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_gemv_repacked(float *y, const void *w_repacked, const void *x_quant,
                                   size_t m, size_t k, asmie_repack_layout_t layout) {
    ASMIE_UNUSED(y); ASMIE_UNUSED(w_repacked); ASMIE_UNUSED(x_quant);
    ASMIE_UNUSED(m); ASMIE_UNUSED(k); ASMIE_UNUSED(layout);
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_gemm_tiled_mxfp4_f32(float *c, const void *a, const void *b_mxfp4,
                                          const asmie_gemm_params_t *p) {
    ASMIE_UNUSED(c); ASMIE_UNUSED(a); ASMIE_UNUSED(b_mxfp4); ASMIE_UNUSED(p);
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_gemm_tiled_q4_k_q8_k(float *c, const void *a_q8k, const void *b_q4k,
                                          const asmie_gemm_params_t *p) {
    ASMIE_UNUSED(c); ASMIE_UNUSED(a_q8k); ASMIE_UNUSED(b_q4k); ASMIE_UNUSED(p);
    return ASMIE_ERR_UNSUPPORTED;
}

const char *asmie_accel_backend_name(void) {
    return "mcu-minimal";
}

#endif /* !ASMIE_ARCH_ARM_CORTEX_M */
