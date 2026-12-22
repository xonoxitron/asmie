/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/portable/portable_quant.c - Exact Reference Quant/Dequant & TQ1_58 LUT/Tile
 *
 * 100% freestanding ISO C99. Matches GGML (Q8_0, Q8_K, Q4_0, Q4_1, Q4_K, Q6_K)
 * and ASMIE T-MAC/BitNet 1.58-bit pair-ternary (TQ1_58 / TQ1_58_TILE) bit-for-bit.
 */

#include "portable_internal.h"

/* ============================================================================
 * 1. Quantization (F32 -> Q8_0, Q8_K, I8)
 * ============================================================================ */

static int asmie_f32_is_pos_finite(float x) {
    return (x > 0.0f) &&
           ((asmie_f32_to_bits(x) & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000));
}

void asmie_portable_quantize_row_q8_0(void *dst_q8, const float *src, size_t n) {
    asmie_block_q8_0_t *dst = (asmie_block_q8_0_t *)dst_q8;
    size_t nb, b;

    if (dst_q8 == NULL || src == NULL || n == 0U) {
        return;
    }
    nb = (n + ASMIE_QK_Q8_0 - 1U) / ASMIE_QK_Q8_0;
    for (b = 0U; b < nb; ++b) {
        size_t base = b * ASMIE_QK_Q8_0;
        float amax = 0.0f;
        float d, id;
        size_t j;

        for (j = 0U; j < ASMIE_QK_Q8_0; ++j) {
            if (base + j < n) {
                float av = asmie_portable_fabsf(src[base + j]);
                if (av > amax) {
                    amax = av;
                }
            }
        }

        d  = amax * (1.0f / 127.0f);
        id = asmie_f32_is_pos_finite(amax) ? (127.0f / amax) : 0.0f;
        dst[b].d = asmie_f32_to_f16(d);

        for (j = 0U; j < ASMIE_QK_Q8_0; ++j) {
            int32_t q = 0;
            if (base + j < n) {
                q = asmie_portable_round_i32(src[base + j] * id);
                if (q > 127) {
                    q = 127;
                } else if (q < -127) {
                    q = -127;
                }
            }
            dst[b].qs[j] = (int8_t)q;
        }
    }
}

void asmie_portable_quantize_row_q8_k(void *dst_q8k, const float *src, size_t n) {
    asmie_block_q8_k_t *dst = (asmie_block_q8_k_t *)dst_q8k;
    size_t nb, b;

    if (dst_q8k == NULL || src == NULL || n == 0U) {
        return;
    }
    nb = (n + ASMIE_QK_Q8_K - 1U) / ASMIE_QK_Q8_K;
    for (b = 0U; b < nb; ++b) {
        size_t base = b * ASMIE_QK_Q8_K;
        float amax = 0.0f;
        float d, id;
        size_t j, sb;

        for (j = 0U; j < ASMIE_QK_Q8_K; ++j) {
            if (base + j < n) {
                float av = asmie_portable_fabsf(src[base + j]);
                if (av > amax) {
                    amax = av;
                }
            }
        }

        d  = amax * (1.0f / 127.0f);
        id = asmie_f32_is_pos_finite(amax) ? (127.0f / amax) : 0.0f;
        dst[b].d = d;

        for (sb = 0U; sb < 16U; ++sb) {
            int32_t bsum = 0;
            for (j = 0U; j < 16U; ++j) {
                size_t idx = sb * 16U + j;
                int32_t q  = 0;
                if (base + idx < n) {
                    q = asmie_portable_round_i32(src[base + idx] * id);
                    if (q > 127) {
                        q = 127;
                    } else if (q < -127) {
                        q = -127;
                    }
                }
                dst[b].qs[idx] = (int8_t)q;
                bsum += q;
            }
            dst[b].bsums[sb] = (int16_t)bsum;
        }
    }
}

void asmie_portable_quantize_row_i8(int8_t *dst, float *scale_out, const float *src, size_t n) {
    float amax = 0.0f;
    float scale, id;
    size_t i;

    if (n == 0U || dst == NULL || src == NULL) {
        if (scale_out != NULL) {
            *scale_out = 0.0f;
        }
        return;
    }
    for (i = 0U; i < n; ++i) {
        float av = asmie_portable_fabsf(src[i]);
        if (av > amax) {
            amax = av;
        }
    }
    scale = amax * (1.0f / 127.0f);
    id    = asmie_f32_is_pos_finite(amax) ? (127.0f / amax) : 0.0f;
    if (scale_out != NULL) {
        *scale_out = scale;
    }
    for (i = 0U; i < n; ++i) {
        int32_t q = asmie_portable_round_i32(src[i] * id);
        if (q > 127) {
            q = 127;
        } else if (q < -127) {
            q = -127;
        }
        dst[i] = (int8_t)q;
    }
}

/* ============================================================================
 * 2. Dequantization (F16, BF16, Q8_0, Q4_0, Q4_1, Q4_K, Q6_K, TQ1_58 -> F32)
 * ============================================================================ */

void asmie_portable_dequantize_row_f16(float *dst, const asmie_f16_t *src, size_t n) {
    size_t i;
    if (dst == NULL || src == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        dst[i] = asmie_f16_to_f32(src[i]);
    }
}

void asmie_portable_dequantize_row_bf16(float *dst, const asmie_bf16_t *src, size_t n) {
    size_t i;
    if (dst == NULL || src == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        dst[i] = asmie_bf16_to_f32(src[i]);
    }
}

void asmie_portable_dequantize_row_q8_0(float *dst, const void *src_q8, size_t n) {
    const asmie_block_q8_0_t *blocks = (const asmie_block_q8_0_t *)src_q8;
    size_t nb, b, j;

    if (dst == NULL || src_q8 == NULL || n == 0U) {
        return;
    }
    nb = (n + ASMIE_QK_Q8_0 - 1U) / ASMIE_QK_Q8_0;

    for (b = 0U; b < nb; ++b) {
        size_t base = b * ASMIE_QK_Q8_0;
        size_t lim  = (n - base < ASMIE_QK_Q8_0) ? (n - base) : ASMIE_QK_Q8_0;
        float d     = asmie_f16_to_f32(blocks[b].d);
        float *out  = dst + base;
        for (j = 0U; j < lim; ++j) {
            out[j] = d * (float)blocks[b].qs[j];
        }
    }
}

void asmie_portable_dequantize_row_q4_0(float *dst, const void *src_q4, size_t n) {
    const asmie_block_q4_0_t *blocks = (const asmie_block_q4_0_t *)src_q4;
    size_t nb, b, j;

    if (dst == NULL || src_q4 == NULL || n == 0U) {
        return;
    }
    nb = (n + ASMIE_QK_Q4_0 - 1U) / ASMIE_QK_Q4_0;

    for (b = 0U; b < nb; ++b) {
        size_t base = b * ASMIE_QK_Q4_0;
        float d     = asmie_f16_to_f32(blocks[b].d);
        float *out  = dst + base;
        for (j = 0U; j < 16U; ++j) {
            uint8_t byte = blocks[b].qs[j];
            int32_t v0   = (int32_t)(byte & 0x0FU) - 8;
            int32_t v1   = (int32_t)(byte >> 4)    - 8;
            if (base + j < n) {
                out[j] = d * (float)v0;
            }
            if (base + j + 16U < n) {
                out[j + 16U] = d * (float)v1;
            }
        }
    }
}

void asmie_portable_dequantize_row_q4_1(float *dst, const void *src_q4_1, size_t n) {
    const asmie_block_q4_1_t *blocks = (const asmie_block_q4_1_t *)src_q4_1;
    size_t nb, b, j;

    if (dst == NULL || src_q4_1 == NULL || n == 0U) {
        return;
    }
    nb = (n + ASMIE_QK_Q4_1 - 1U) / ASMIE_QK_Q4_1;

    for (b = 0U; b < nb; ++b) {
        size_t base = b * ASMIE_QK_Q4_1;
        float d     = asmie_f16_to_f32(blocks[b].d);
        float m     = asmie_f16_to_f32(blocks[b].m);
        float *out  = dst + base;
        for (j = 0U; j < 16U; ++j) {
            uint8_t byte = blocks[b].qs[j];
            if (base + j < n) {
                out[j] = d * (float)(byte & 0x0FU) + m;
            }
            if (base + j + 16U < n) {
                out[j + 16U] = d * (float)(byte >> 4) + m;
            }
        }
    }
}

static void asmie_get_scale_min_k4(uint32_t j, const uint8_t *q,
                                   uint8_t *d_out, uint8_t *m_out) {
    if (j < 4U) {
        *d_out = (uint8_t)(q[j] & 63U);
        *m_out = (uint8_t)(q[j + 4U] & 63U);
    } else {
        *d_out = (uint8_t)((q[j + 4U] & 0x0FU) | ((q[j - 4U] >> 6) << 4));
        *m_out = (uint8_t)((q[j + 4U] >> 4)    | ((q[j]      >> 6) << 4));
    }
}

void asmie_portable_dequantize_row_q4_k(float *dst, const void *src_q4k, size_t n) {
    const asmie_block_q4_k_t *blocks = (const asmie_block_q4_k_t *)src_q4k;
    size_t nb, b;

    if (dst == NULL || src_q4k == NULL) {
        return;
    }
    nb = n / ASMIE_QK_Q4_K;

    for (b = 0U; b < nb; ++b) {
        float d    = asmie_f16_to_f32(blocks[b].d);
        float dmin = asmie_f16_to_f32(blocks[b].dmin);
        float *out = dst + b * ASMIE_QK_Q4_K;
        uint32_t c;

        for (c = 0U; c < 4U; ++c) {
            uint8_t sc0, mn0, sc1, mn1;
            float d1, m1, d2, m2;
            const uint8_t *q = blocks[b].qs + c * 32U;
            float *y0 = out + c * 64U;
            float *y1 = y0 + 32U;
            uint32_t l;

            asmie_get_scale_min_k4(2U * c,      blocks[b].scales, &sc0, &mn0);
            asmie_get_scale_min_k4(2U * c + 1U, blocks[b].scales, &sc1, &mn1);
            d1 = d    * (float)sc0;
            m1 = dmin * (float)mn0;
            d2 = d    * (float)sc1;
            m2 = dmin * (float)mn1;

            for (l = 0U; l < 32U; ++l) {
                y0[l] = d1 * (float)(q[l] & 0x0FU) - m1;
                y1[l] = d2 * (float)(q[l] >> 4)    - m2;
            }
        }
    }
}

void asmie_portable_dequantize_row_q6_k(float *dst, const void *src_q6k, size_t n) {
    const asmie_block_q6_k_t *blocks = (const asmie_block_q6_k_t *)src_q6k;
    size_t nb, b;

    if (dst == NULL || src_q6k == NULL) {
        return;
    }
    nb = n / ASMIE_QK_Q6_K;

    for (b = 0U; b < nb; ++b) {
        float d = asmie_f16_to_f32(blocks[b].d);
        uint32_t h;

        for (h = 0U; h < 2U; ++h) {
            const uint8_t *ql = blocks[b].ql     + h * 64U;
            const uint8_t *qh = blocks[b].qh     + h * 32U;
            const int8_t  *sc = blocks[b].scales + h * 8U;
            float         *y  = dst + b * ASMIE_QK_Q6_K + h * 128U;
            uint32_t l;

            for (l = 0U; l < 32U; ++l) {
                uint32_t is = l >> 4;
                int32_t q1 = (int32_t)((ql[l]       & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                int32_t q2 = (int32_t)((ql[l + 32U] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                int32_t q3 = (int32_t)((ql[l]       >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                int32_t q4 = (int32_t)((ql[l + 32U] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                y[l]       = d * (float)sc[is + 0U] * (float)q1;
                y[l + 32U] = d * (float)sc[is + 2U] * (float)q2;
                y[l + 64U] = d * (float)sc[is + 4U] * (float)q3;
                y[l + 96U] = d * (float)sc[is + 6U] * (float)q4;
            }
        }
    }
}

/*
 * Pair-ternary decode lookup table matching docs/RESEARCH.md §3.1.2:
 *   idx = 3*(w0 + 1) + (w1 + 1) in [0..8] -> (w0, w1) in {-1, 0, +1}^2
 */
static const int8_t g_tq1_58_dec[16][2] = {
    { -1, -1 }, { -1,  0 }, { -1,  1 },
    {  0, -1 }, {  0,  0 }, {  0,  1 },
    {  1, -1 }, {  1,  0 }, {  1,  1 },
    {  0,  0 }, {  0,  0 }, {  0,  0 },
    {  0,  0 }, {  0,  0 }, {  0,  0 }, {  0,  0 }
};

void asmie_portable_dequantize_row_tq1_58(float *dst, const void *src_tq, size_t n) {
    const asmie_block_tq1_58_t *blocks = (const asmie_block_tq1_58_t *)src_tq;
    size_t nb, b, j;

    if (dst == NULL || src_tq == NULL) {
        return;
    }
    nb = n / ASMIE_QK_TQ1_58;

    for (b = 0U; b < nb; ++b) {
        float d = asmie_f16_to_f32(blocks[b].d);
        float *out = dst + b * ASMIE_QK_TQ1_58;
        for (j = 0U; j < 32U; ++j) {
            uint8_t byte = blocks[b].qs[j];
            uint32_t lo  = (uint32_t)(byte & 0x0FU);
            uint32_t hi  = (uint32_t)(byte >> 4);
            out[2U * j]        = d * (float)g_tq1_58_dec[lo][0];
            out[2U * j + 1U]   = d * (float)g_tq1_58_dec[lo][1];
            out[2U * j + 64U]  = d * (float)g_tq1_58_dec[hi][0];
            out[2U * j + 65U]  = d * (float)g_tq1_58_dec[hi][1];
        }
    }
}

/* ============================================================================
 * 3. TQ1_58 T-MAC Activation LUT Builder & 16x128 Compute Tile Packer
 * ============================================================================ */

void asmie_portable_lut_build_tq1_58(void *lut_out, const float *x, size_t k) {
    asmie_lut_block_tq1_58_t *luts = (asmie_lut_block_tq1_58_t *)lut_out;
    size_t nb, b;

    if (lut_out == NULL || x == NULL) {
        return;
    }
    nb = k / ASMIE_QK_TQ1_58;
    for (b = 0U; b < nb; ++b) {
        const float *xb = x + b * ASMIE_QK_TQ1_58;
        asmie_lut_block_tq1_58_t *lb = &luts[b];
        float amax = 0.0f;
        float sum_x = 0.0f;
        float d, id;
        size_t i, p;

        for (i = 0U; i < ASMIE_QK_TQ1_58; ++i) {
            float v  = xb[i];
            float av = asmie_portable_fabsf(v);
            sum_x += v;
            if (av > amax) {
                amax = av;
            }
        }

        /* 7-bit signed quant q in [-63, +63] guarantees |a +/- b| <= 126 < 127 */
        d  = amax * (1.0f / 63.0f);
        id = asmie_f32_is_pos_finite(amax) ? (63.0f / amax) : 0.0f;
        lb->d     = d;
        lb->sum_x = sum_x;
        for (i = 0U; i < 24U; ++i) {
            lb->pad[i] = 0U;
        }

        for (p = 0U; p < 64U; ++p) {
            int32_t qa = asmie_portable_round_i32(xb[2U * p]      * id);
            int32_t qb = asmie_portable_round_i32(xb[2U * p + 1U] * id);
            int8_t *t  = lb->lut[p];

            if (qa > 63) {
                qa = 63;
            } else if (qa < -63) {
                qa = -63;
            }
            if (qb > 63) {
                qb = 63;
            } else if (qb < -63) {
                qb = -63;
            }

            t[0]  = (int8_t)(-qa - qb);
            t[1]  = (int8_t)(-qa);
            t[2]  = (int8_t)(-qa + qb);
            t[3]  = (int8_t)(-qb);
            t[4]  = (int8_t)0;
            t[5]  = (int8_t)(qb);
            t[6]  = (int8_t)(qa - qb);
            t[7]  = (int8_t)(qa);
            t[8]  = (int8_t)(qa + qb);
            t[9]  = 0;
            t[10] = 0;
            t[11] = 0;
            t[12] = 0;
            t[13] = 0;
            t[14] = 0;
            t[15] = 0;
        }
    }
}

static uint8_t asmie_tq1_58_row_pair_nibble(const asmie_block_tq1_58_t *blk, uint32_t p) {
    if (p < 32U) {
        return (uint8_t)(blk->qs[p] & 0x0FU);
    }
    return (uint8_t)(blk->qs[p - 32U] >> 4);
}

void asmie_portable_pack_tile_tq1_58(void *tile_out, const void *blocks_16rows, size_t k) {
    asmie_tile_tq1_58_t *tiles = (asmie_tile_tq1_58_t *)tile_out;
    const asmie_block_tq1_58_t *rows = (const asmie_block_tq1_58_t *)blocks_16rows;
    size_t nb, kb;

    if (tile_out == NULL || blocks_16rows == NULL) {
        return;
    }
    nb = k / ASMIE_QK_TQ1_58;

    for (kb = 0U; kb < nb; ++kb) {
        asmie_tile_tq1_58_t *tile = &tiles[kb];
        uint32_t r, g;

        for (r = 0U; r < ASMIE_TILE_M_TQ1_58; ++r) {
            const asmie_block_tq1_58_t *blk = &rows[r * nb + kb];
            tile->d[r] = blk->d;
            for (g = 0U; g < 16U; ++g) {
                uint8_t p0 = asmie_tq1_58_row_pair_nibble(blk, 4U * g + 0U);
                uint8_t p1 = asmie_tq1_58_row_pair_nibble(blk, 4U * g + 1U);
                uint8_t p2 = asmie_tq1_58_row_pair_nibble(blk, 4U * g + 2U);
                uint8_t p3 = asmie_tq1_58_row_pair_nibble(blk, 4U * g + 3U);
                tile->qs[g][r]       = (uint8_t)((p2 << 4) | p0);
                tile->qs[g][16U + r] = (uint8_t)((p3 << 4) | p1);
            }
        }
    }
}
