/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/portable/portable_gemv.c - Reference VecDot, GEMV, Fused SwiGLU & Tiled GEMM
 *
 * 100% freestanding ISO C99 reference oracle for all 11 vec_dot_*, all 11 gemv_*,
 * all 4 fused_gate_up_swiglu_*, and all 3 gemm_tiled_* microkernels.
 */

#include "portable_internal.h"

static void asmie_k4_scale_min(uint32_t j, const uint8_t *q,
                               uint8_t *d_out, uint8_t *m_out) {
    if (j < 4U) {
        *d_out = (uint8_t)(q[j] & 63U);
        *m_out = (uint8_t)(q[j + 4U] & 63U);
    } else {
        *d_out = (uint8_t)((q[j + 4U] & 0x0FU) | ((q[j - 4U] >> 6) << 4));
        *m_out = (uint8_t)((q[j + 4U] >> 4)    | ((q[j]      >> 6) << 4));
    }
}

/* ============================================================================
 * 1. Vector Dot Products (11 Kernels)
 * ============================================================================ */

static void asmie_zero_f32_rows(float *y, size_t m) {
    size_t r;
    for (r = 0U; r < m; ++r) {
        y[r] = 0.0f;
    }
}

void asmie_portable_vec_dot_f32(float *out, const float *w, const float *x, size_t n) {
    float acc = 0.0f;
    size_t i;
    if (out == NULL) {
        return;
    }
    if (n == 0U || w == NULL || x == NULL) {
        *out = 0.0f;
        return;
    }
    for (i = 0U; i < n; ++i) {
        acc += w[i] * x[i];
    }
    *out = acc;
}

void asmie_portable_vec_dot_f16(float *out, const asmie_f16_t *w, const float *x, size_t n) {
    float acc = 0.0f;
    size_t i;
    if (out == NULL) {
        return;
    }
    if (n == 0U || w == NULL || x == NULL) {
        *out = 0.0f;
        return;
    }
    for (i = 0U; i < n; ++i) {
        acc += asmie_f16_to_f32(w[i]) * x[i];
    }
    *out = acc;
}

void asmie_portable_vec_dot_bf16(float *out, const asmie_bf16_t *w, const float *x, size_t n) {
    float acc = 0.0f;
    size_t i;
    if (out == NULL) {
        return;
    }
    if (n == 0U || w == NULL || x == NULL) {
        *out = 0.0f;
        return;
    }
    for (i = 0U; i < n; ++i) {
        acc += asmie_bf16_to_f32(w[i]) * x[i];
    }
    *out = acc;
}

void asmie_portable_vec_dot_q8_0_q8_0(float *out, const void *w, const void *x_q8, size_t n) {
    const asmie_block_q8_0_t *wb = (const asmie_block_q8_0_t *)w;
    const asmie_block_q8_0_t *xb = (const asmie_block_q8_0_t *)x_q8;
    size_t nb = n / ASMIE_QK_Q8_0;
    float acc = 0.0f;
    size_t b, j;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w == NULL || x_q8 == NULL) {
        *out = 0.0f;
        return;
    }

    for (b = 0U; b < nb; ++b) {
        int32_t isum = 0;
        for (j = 0U; j < ASMIE_QK_Q8_0; ++j) {
            isum += (int32_t)wb[b].qs[j] * (int32_t)xb[b].qs[j];
        }
        acc += (float)isum * (asmie_f16_to_f32(wb[b].d) * asmie_f16_to_f32(xb[b].d));
    }
    *out = acc;
}

void asmie_portable_vec_dot_q4_0_q8_0(float *out, const void *w, const void *x_q8, size_t n) {
    const asmie_block_q4_0_t *wb = (const asmie_block_q4_0_t *)w;
    const asmie_block_q8_0_t *xb = (const asmie_block_q8_0_t *)x_q8;
    size_t nb = n / ASMIE_QK_Q4_0;
    float acc = 0.0f;
    size_t b, j;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w == NULL || x_q8 == NULL) {
        *out = 0.0f;
        return;
    }

    for (b = 0U; b < nb; ++b) {
        int32_t isum = 0;
        for (j = 0U; j < 16U; ++j) {
            uint8_t byte = wb[b].qs[j];
            int32_t v0   = (int32_t)(byte & 0x0FU) - 8;
            int32_t v1   = (int32_t)(byte >> 4)    - 8;
            isum += v0 * (int32_t)xb[b].qs[j] + v1 * (int32_t)xb[b].qs[j + 16U];
        }
        acc += (float)isum * (asmie_f16_to_f32(wb[b].d) * asmie_f16_to_f32(xb[b].d));
    }
    *out = acc;
}

void asmie_portable_vec_dot_q4_1_q8_0(float *out, const void *w, const void *x_q8, size_t n) {
    const asmie_block_q4_1_t *wb = (const asmie_block_q4_1_t *)w;
    const asmie_block_q8_0_t *xb = (const asmie_block_q8_0_t *)x_q8;
    size_t nb = n / ASMIE_QK_Q4_1;
    float acc = 0.0f;
    size_t b, j;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w == NULL || x_q8 == NULL) {
        *out = 0.0f;
        return;
    }

    for (b = 0U; b < nb; ++b) {
        int32_t isum = 0;
        int32_t xsum = 0;
        float d_w = asmie_f16_to_f32(wb[b].d);
        float m_w = asmie_f16_to_f32(wb[b].m);
        float d_x = asmie_f16_to_f32(xb[b].d);

        for (j = 0U; j < 16U; ++j) {
            uint8_t byte = wb[b].qs[j];
            int32_t x0   = (int32_t)xb[b].qs[j];
            int32_t x1   = (int32_t)xb[b].qs[j + 16U];
            isum += (int32_t)(byte & 0x0FU) * x0 + (int32_t)(byte >> 4) * x1;
            xsum += x0 + x1;
        }
        acc += d_x * (d_w * (float)isum + m_w * (float)xsum);
    }
    *out = acc;
}

void asmie_portable_vec_dot_q4_k_q8_0(float *out, const void *w, const void *x_q8, size_t n) {
    const asmie_block_q4_k_t *wb = (const asmie_block_q4_k_t *)w;
    const asmie_block_q8_0_t *xb = (const asmie_block_q8_0_t *)x_q8;
    size_t nb = n / ASMIE_QK_Q4_K;
    float acc = 0.0f;
    size_t b;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w == NULL || x_q8 == NULL) {
        *out = 0.0f;
        return;
    }

    for (b = 0U; b < nb; ++b) {
        float d_w    = asmie_f16_to_f32(wb[b].d);
        float dmin_w = asmie_f16_to_f32(wb[b].dmin);
        uint32_t c;

        for (c = 0U; c < 4U; ++c) {
            uint8_t sc0, mn0, sc1, mn1;
            const uint8_t *q = wb[b].qs + c * 32U;
            const asmie_block_q8_0_t *x0 = &xb[b * 8U + 2U * c];
            const asmie_block_q8_0_t *x1 = &xb[b * 8U + 2U * c + 1U];
            int32_t isum0 = 0, xsum0 = 0;
            int32_t isum1 = 0, xsum1 = 0;
            uint32_t l;

            asmie_k4_scale_min(2U * c,      wb[b].scales, &sc0, &mn0);
            asmie_k4_scale_min(2U * c + 1U, wb[b].scales, &sc1, &mn1);

            for (l = 0U; l < 32U; ++l) {
                int32_t xq0 = (int32_t)x0->qs[l];
                int32_t xq1 = (int32_t)x1->qs[l];
                isum0 += (int32_t)(q[l] & 0x0FU) * xq0;
                xsum0 += xq0;
                isum1 += (int32_t)(q[l] >> 4) * xq1;
                xsum1 += xq1;
            }
            acc += asmie_f16_to_f32(x0->d) * (d_w * (float)sc0 * (float)isum0 - dmin_w * (float)mn0 * (float)xsum0);
            acc += asmie_f16_to_f32(x1->d) * (d_w * (float)sc1 * (float)isum1 - dmin_w * (float)mn1 * (float)xsum1);
        }
    }
    *out = acc;
}

void asmie_portable_vec_dot_q6_k_q8_0(float *out, const void *w, const void *x_q8, size_t n) {
    const asmie_block_q6_k_t *wb = (const asmie_block_q6_k_t *)w;
    const asmie_block_q8_0_t *xb = (const asmie_block_q8_0_t *)x_q8;
    size_t nb = n / ASMIE_QK_Q6_K;
    float acc = 0.0f;
    size_t b;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w == NULL || x_q8 == NULL) {
        *out = 0.0f;
        return;
    }

    for (b = 0U; b < nb; ++b) {
        float d_w = asmie_f16_to_f32(wb[b].d);
        uint32_t h;

        for (h = 0U; h < 2U; ++h) {
            const uint8_t *ql = wb[b].ql     + h * 64U;
            const uint8_t *qh = wb[b].qh     + h * 32U;
            const int8_t  *sc = wb[b].scales + h * 8U;
            const asmie_block_q8_0_t *x0 = &xb[b * 8U + h * 4U + 0U];
            const asmie_block_q8_0_t *x1 = &xb[b * 8U + h * 4U + 1U];
            const asmie_block_q8_0_t *x2 = &xb[b * 8U + h * 4U + 2U];
            const asmie_block_q8_0_t *x3 = &xb[b * 8U + h * 4U + 3U];
            int32_t s0_lo = 0, s0_hi = 0;
            int32_t s1_lo = 0, s1_hi = 0;
            int32_t s2_lo = 0, s2_hi = 0;
            int32_t s3_lo = 0, s3_hi = 0;
            uint32_t l;

            for (l = 0U; l < 16U; ++l) {
                int32_t q1 = (int32_t)((ql[l]       & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                int32_t q2 = (int32_t)((ql[l + 32U] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                int32_t q3 = (int32_t)((ql[l]       >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                int32_t q4 = (int32_t)((ql[l + 32U] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                s0_lo += q1 * (int32_t)x0->qs[l];
                s1_lo += q2 * (int32_t)x1->qs[l];
                s2_lo += q3 * (int32_t)x2->qs[l];
                s3_lo += q4 * (int32_t)x3->qs[l];
            }
            for (l = 16U; l < 32U; ++l) {
                int32_t q1 = (int32_t)((ql[l]       & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                int32_t q2 = (int32_t)((ql[l + 32U] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                int32_t q3 = (int32_t)((ql[l]       >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                int32_t q4 = (int32_t)((ql[l + 32U] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                s0_hi += q1 * (int32_t)x0->qs[l];
                s1_hi += q2 * (int32_t)x1->qs[l];
                s2_hi += q3 * (int32_t)x2->qs[l];
                s3_hi += q4 * (int32_t)x3->qs[l];
            }

            acc += d_w * (
                asmie_f16_to_f32(x0->d) * (float)((int32_t)sc[0] * s0_lo + (int32_t)sc[1] * s0_hi) +
                asmie_f16_to_f32(x1->d) * (float)((int32_t)sc[2] * s1_lo + (int32_t)sc[3] * s1_hi) +
                asmie_f16_to_f32(x2->d) * (float)((int32_t)sc[4] * s2_lo + (int32_t)sc[5] * s2_hi) +
                asmie_f16_to_f32(x3->d) * (float)((int32_t)sc[6] * s3_lo + (int32_t)sc[7] * s3_hi)
            );
        }
    }
    *out = acc;
}

void asmie_portable_vec_dot_q4_k_q8_k(float *out, const void *w, const void *x_q8k, size_t n) {
    const asmie_block_q4_k_t *wb = (const asmie_block_q4_k_t *)w;
    const asmie_block_q8_k_t *xb = (const asmie_block_q8_k_t *)x_q8k;
    size_t nb = n / ASMIE_QK_Q4_K;
    float acc = 0.0f;
    size_t b;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w == NULL || x_q8k == NULL) {
        *out = 0.0f;
        return;
    }

    for (b = 0U; b < nb; ++b) {
        float d_w    = asmie_f16_to_f32(wb[b].d);
        float dmin_w = asmie_f16_to_f32(wb[b].dmin);
        float d_x    = xb[b].d;
        int32_t sumi    = 0;
        int32_t sum_min = 0;
        uint32_t c;

        for (c = 0U; c < 4U; ++c) {
            uint8_t sc0, mn0, sc1, mn1;
            const uint8_t *q  = wb[b].qs + c * 32U;
            const int8_t  *x0 = xb[b].qs + c * 64U;
            const int8_t  *x1 = x0 + 32U;
            int32_t isum0 = 0, isum1 = 0;
            int32_t xsum0, xsum1;
            uint32_t l;

            asmie_k4_scale_min(2U * c,      wb[b].scales, &sc0, &mn0);
            asmie_k4_scale_min(2U * c + 1U, wb[b].scales, &sc1, &mn1);

            for (l = 0U; l < 32U; ++l) {
                isum0 += (int32_t)(q[l] & 0x0FU) * (int32_t)x0[l];
                isum1 += (int32_t)(q[l] >> 4)    * (int32_t)x1[l];
            }
            xsum0 = (int32_t)xb[b].bsums[4U * c + 0U] + (int32_t)xb[b].bsums[4U * c + 1U];
            xsum1 = (int32_t)xb[b].bsums[4U * c + 2U] + (int32_t)xb[b].bsums[4U * c + 3U];
            sumi    += (int32_t)sc0 * isum0 + (int32_t)sc1 * isum1;
            sum_min += (int32_t)mn0 * xsum0 + (int32_t)mn1 * xsum1;
        }
        acc += d_x * (d_w * (float)sumi - dmin_w * (float)sum_min);
    }
    *out = acc;
}

void asmie_portable_vec_dot_q6_k_q8_k(float *out, const void *w, const void *x_q8k, size_t n) {
    const asmie_block_q6_k_t *wb = (const asmie_block_q6_k_t *)w;
    const asmie_block_q8_k_t *xb = (const asmie_block_q8_k_t *)x_q8k;
    size_t nb = n / ASMIE_QK_Q6_K;
    float acc = 0.0f;
    size_t b;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w == NULL || x_q8k == NULL) {
        *out = 0.0f;
        return;
    }

    for (b = 0U; b < nb; ++b) {
        float d_w = asmie_f16_to_f32(wb[b].d);
        float d_x = xb[b].d;
        int32_t sumi = 0;
        uint32_t h;

        for (h = 0U; h < 2U; ++h) {
            const uint8_t *ql = wb[b].ql     + h * 64U;
            const uint8_t *qh = wb[b].qh     + h * 32U;
            const int8_t  *sc = wb[b].scales + h * 8U;
            const int8_t  *xq = xb[b].qs     + h * 128U;
            int32_t s0_lo = 0, s0_hi = 0;
            int32_t s1_lo = 0, s1_hi = 0;
            int32_t s2_lo = 0, s2_hi = 0;
            int32_t s3_lo = 0, s3_hi = 0;
            uint32_t l;

            for (l = 0U; l < 16U; ++l) {
                int32_t q1 = (int32_t)((ql[l]       & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                int32_t q2 = (int32_t)((ql[l + 32U] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                int32_t q3 = (int32_t)((ql[l]       >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                int32_t q4 = (int32_t)((ql[l + 32U] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                s0_lo += q1 * (int32_t)xq[l];
                s1_lo += q2 * (int32_t)xq[l + 32U];
                s2_lo += q3 * (int32_t)xq[l + 64U];
                s3_lo += q4 * (int32_t)xq[l + 96U];
            }
            for (l = 16U; l < 32U; ++l) {
                int32_t q1 = (int32_t)((ql[l]       & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32;
                int32_t q2 = (int32_t)((ql[l + 32U] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32;
                int32_t q3 = (int32_t)((ql[l]       >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32;
                int32_t q4 = (int32_t)((ql[l + 32U] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32;
                s0_hi += q1 * (int32_t)xq[l];
                s1_hi += q2 * (int32_t)xq[l + 32U];
                s2_hi += q3 * (int32_t)xq[l + 64U];
                s3_hi += q4 * (int32_t)xq[l + 96U];
            }

            sumi += (int32_t)sc[0] * s0_lo + (int32_t)sc[1] * s0_hi
                  + (int32_t)sc[2] * s1_lo + (int32_t)sc[3] * s1_hi
                  + (int32_t)sc[4] * s2_lo + (int32_t)sc[5] * s2_hi
                  + (int32_t)sc[6] * s3_lo + (int32_t)sc[7] * s3_hi;
        }
        acc += (d_w * d_x) * (float)sumi;
    }
    *out = acc;
}

void asmie_portable_vec_dot_tq1_58_lut(float *out, const void *w_row, const void *lut, size_t n) {
    const asmie_block_tq1_58_t *wb     = (const asmie_block_tq1_58_t *)w_row;
    const asmie_lut_block_tq1_58_t *lb = (const asmie_lut_block_tq1_58_t *)lut;
    size_t nb = n / ASMIE_QK_TQ1_58;
    float acc = 0.0f;
    size_t b, j;

    if (out == NULL) {
        return;
    }
    if (nb == 0U || w_row == NULL || lut == NULL) {
        *out = 0.0f;
        return;
    }

    for (b = 0U; b < nb; ++b) {
        int16_t acc16 = 0;
        for (j = 0U; j < 32U; ++j) {
            uint8_t byte = wb[b].qs[j];
            int16_t lo   = (int16_t)lb[b].lut[j][byte & 0x0FU];
            int16_t hi   = (int16_t)lb[b].lut[j + 32U][byte >> 4];
            acc16 = (int16_t)(acc16 + lo + hi);
        }
        acc += (float)acc16 * (asmie_f16_to_f32(wb[b].d) * lb[b].d);
    }
    *out = acc;
}

/* ============================================================================
 * 2. Decode GEMV (11 Kernels)
 * ============================================================================ */

void asmie_portable_gemv_f32(float *y, const float *w, const float *x, size_t m, size_t k) {
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (k == 0U || w == NULL || x == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_f32(&y[r], w + r * k, x, k);
    }
}

void asmie_portable_gemv_f16(float *y, const asmie_f16_t *w, const float *x, size_t m, size_t k) {
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (k == 0U || w == NULL || x == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_f16(&y[r], w + r * k, x, k);
    }
}

void asmie_portable_gemv_bf16(float *y, const asmie_bf16_t *w, const float *x, size_t m, size_t k) {
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (k == 0U || w == NULL || x == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_bf16(&y[r], w + r * k, x, k);
    }
}

void asmie_portable_gemv_q8_0_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w;
    size_t row_bytes  = (k / ASMIE_QK_Q8_0) * sizeof(asmie_block_q8_0_t);
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (row_bytes == 0U || w == NULL || x_q8 == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_q8_0_q8_0(&y[r], wp + r * row_bytes, x_q8, k);
    }
}

void asmie_portable_gemv_q4_0_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w;
    size_t row_bytes  = (k / ASMIE_QK_Q4_0) * sizeof(asmie_block_q4_0_t);
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (row_bytes == 0U || w == NULL || x_q8 == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_q4_0_q8_0(&y[r], wp + r * row_bytes, x_q8, k);
    }
}

void asmie_portable_gemv_q4_1_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w;
    size_t row_bytes  = (k / ASMIE_QK_Q4_1) * sizeof(asmie_block_q4_1_t);
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (row_bytes == 0U || w == NULL || x_q8 == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_q4_1_q8_0(&y[r], wp + r * row_bytes, x_q8, k);
    }
}

void asmie_portable_gemv_q4_k_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w;
    size_t row_bytes  = (k / ASMIE_QK_Q4_K) * sizeof(asmie_block_q4_k_t);
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (row_bytes == 0U || w == NULL || x_q8 == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_q4_k_q8_0(&y[r], wp + r * row_bytes, x_q8, k);
    }
}

void asmie_portable_gemv_q6_k_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w;
    size_t row_bytes  = (k / ASMIE_QK_Q6_K) * sizeof(asmie_block_q6_k_t);
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (row_bytes == 0U || w == NULL || x_q8 == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_q6_k_q8_0(&y[r], wp + r * row_bytes, x_q8, k);
    }
}

void asmie_portable_gemv_q4_k_q8_k(float *y, const void *w, const void *x_q8k, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w;
    size_t row_bytes  = (k / ASMIE_QK_Q4_K) * sizeof(asmie_block_q4_k_t);
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (row_bytes == 0U || w == NULL || x_q8k == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_q4_k_q8_k(&y[r], wp + r * row_bytes, x_q8k, k);
    }
}

void asmie_portable_gemv_q6_k_q8_k(float *y, const void *w, const void *x_q8k, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w;
    size_t row_bytes  = (k / ASMIE_QK_Q6_K) * sizeof(asmie_block_q6_k_t);
    size_t r;
    if (y == NULL || m == 0U) {
        return;
    }
    if (row_bytes == 0U || w == NULL || x_q8k == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        asmie_portable_vec_dot_q6_k_q8_k(&y[r], wp + r * row_bytes, x_q8k, k);
    }
}

/*
 * 16x128 T-MAC LUT GEMV (handles arbitrary m, including tail strips < 16 rows).
 * Accumulates exact int16_t sums per 128-element K-block (max 8064 < 32767),
 * matching AVX2 / NEON / RVV / WASM assembly bit-for-bit on integer sums.
 */
static void asmie_tq1_58_tile_strip(float acc_out[16], const asmie_tile_tq1_58_t *strip_tiles,
                                    const asmie_lut_block_tq1_58_t *luts,
                                    size_t rcnt, size_t nb) {
    size_t r, kb;
    for (r = 0U; r < rcnt; ++r) {
        acc_out[r] = 0.0f;
    }

    for (kb = 0U; kb < nb; ++kb) {
        const asmie_tile_tq1_58_t *tile = &strip_tiles[kb];
        const asmie_lut_block_tq1_58_t *lb = &luts[kb];
        int16_t acc16[16];
        uint32_t g;
        float d_x = lb->d;

        for (r = 0U; r < rcnt; ++r) {
            acc16[r] = 0;
        }

        for (g = 0U; g < 16U; ++g) {
            const int8_t *lut0 = lb->lut[4U * g + 0U];
            const int8_t *lut1 = lb->lut[4U * g + 1U];
            const int8_t *lut2 = lb->lut[4U * g + 2U];
            const int8_t *lut3 = lb->lut[4U * g + 3U];
            const uint8_t *qg  = tile->qs[g];

            for (r = 0U; r < rcnt; ++r) {
                uint8_t b0 = qg[r];
                uint8_t b1 = qg[16U + r];
                int16_t s0 = (int16_t)((int16_t)lut0[b0 & 0x0FU] + (int16_t)lut2[b0 >> 4]);
                int16_t s1 = (int16_t)((int16_t)lut1[b1 & 0x0FU] + (int16_t)lut3[b1 >> 4]);
                acc16[r] = (int16_t)(acc16[r] + s0 + s1);
            }
        }

        for (r = 0U; r < rcnt; ++r) {
            acc_out[r] += (float)acc16[r] * (asmie_f16_to_f32(tile->d[r]) * d_x);
        }
    }
}

void asmie_portable_gemv_tq1_58_lut(float *y, const void *w_tiles, const void *lut,
                                    size_t m, size_t k) {
    const asmie_tile_tq1_58_t *tiles     = (const asmie_tile_tq1_58_t *)w_tiles;
    const asmie_lut_block_tq1_58_t *luts = (const asmie_lut_block_tq1_58_t *)lut;
    size_t nb = k / ASMIE_QK_TQ1_58;
    size_t row0;

    if (y == NULL || m == 0U) {
        return;
    }
    if (nb == 0U || w_tiles == NULL || lut == NULL) {
        asmie_zero_f32_rows(y, m);
        return;
    }
    for (row0 = 0U; row0 < m; row0 += ASMIE_TILE_M_TQ1_58) {
        size_t strip = row0 / ASMIE_TILE_M_TQ1_58;
        size_t rcnt  = (m - row0 < ASMIE_TILE_M_TQ1_58) ? (m - row0) : ASMIE_TILE_M_TQ1_58;
        float acc_f[16];
        size_t r;

        asmie_tq1_58_tile_strip(acc_f, tiles + strip * nb, luts, rcnt, nb);
        for (r = 0U; r < rcnt; ++r) {
            y[row0 + r] = acc_f[r];
        }
    }
}

/* ============================================================================
 * 3. Fused Dual-Projection Gate+Up SwiGLU (4 Kernels)
 * ============================================================================ */

void asmie_portable_fused_gate_up_swiglu_f32(float *out, const float *w_gate, const float *w_up,
                                             const float *x, size_t m, size_t k) {
    size_t r;
    if (out == NULL || m == 0U) {
        return;
    }
    if (k == 0U || w_gate == NULL || w_up == NULL || x == NULL) {
        asmie_zero_f32_rows(out, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        float g_val = 0.0f, u_val = 0.0f;
        asmie_portable_vec_dot_f32(&g_val, w_gate + r * k, x, k);
        asmie_portable_vec_dot_f32(&u_val, w_up   + r * k, x, k);
        out[r] = asmie_portable_siluf(g_val) * u_val;
    }
}

void asmie_portable_fused_gate_up_swiglu_q8_0(float *out, const void *w_gate, const void *w_up,
                                              const void *x_q8, size_t m, size_t k) {
    const uint8_t *gp = (const uint8_t *)w_gate;
    const uint8_t *up = (const uint8_t *)w_up;
    size_t row_bytes  = (k / ASMIE_QK_Q8_0) * sizeof(asmie_block_q8_0_t);
    size_t r;

    if (out == NULL || m == 0U) {
        return;
    }
    if (row_bytes == 0U || w_gate == NULL || w_up == NULL || x_q8 == NULL) {
        asmie_zero_f32_rows(out, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        float g_val = 0.0f, u_val = 0.0f;
        asmie_portable_vec_dot_q8_0_q8_0(&g_val, gp + r * row_bytes, x_q8, k);
        asmie_portable_vec_dot_q8_0_q8_0(&u_val, up + r * row_bytes, x_q8, k);
        out[r] = asmie_portable_siluf(g_val) * u_val;
    }
}

void asmie_portable_fused_gate_up_swiglu_q4_0(float *out, const void *w_gate, const void *w_up,
                                              const void *x_q8, size_t m, size_t k) {
    const uint8_t *gp = (const uint8_t *)w_gate;
    const uint8_t *up = (const uint8_t *)w_up;
    size_t row_bytes  = (k / ASMIE_QK_Q4_0) * sizeof(asmie_block_q4_0_t);
    size_t r;

    if (out == NULL || m == 0U) {
        return;
    }
    if (row_bytes == 0U || w_gate == NULL || w_up == NULL || x_q8 == NULL) {
        asmie_zero_f32_rows(out, m);
        return;
    }
    for (r = 0U; r < m; ++r) {
        float g_val = 0.0f, u_val = 0.0f;
        asmie_portable_vec_dot_q4_0_q8_0(&g_val, gp + r * row_bytes, x_q8, k);
        asmie_portable_vec_dot_q4_0_q8_0(&u_val, up + r * row_bytes, x_q8, k);
        out[r] = asmie_portable_siluf(g_val) * u_val;
    }
}

void asmie_portable_fused_gate_up_swiglu_tq1_58(float *out, const void *w_gate_tiles,
                                                const void *w_up_tiles, const void *lut,
                                                size_t m, size_t k) {
    const asmie_tile_tq1_58_t *gtiles    = (const asmie_tile_tq1_58_t *)w_gate_tiles;
    const asmie_tile_tq1_58_t *utiles    = (const asmie_tile_tq1_58_t *)w_up_tiles;
    const asmie_lut_block_tq1_58_t *luts = (const asmie_lut_block_tq1_58_t *)lut;
    size_t nb = k / ASMIE_QK_TQ1_58;
    size_t row0;

    if (out == NULL || m == 0U) {
        return;
    }
    if (nb == 0U || w_gate_tiles == NULL || w_up_tiles == NULL || lut == NULL) {
        asmie_zero_f32_rows(out, m);
        return;
    }
    for (row0 = 0U; row0 < m; row0 += ASMIE_TILE_M_TQ1_58) {
        size_t strip = row0 / ASMIE_TILE_M_TQ1_58;
        size_t rcnt  = (m - row0 < ASMIE_TILE_M_TQ1_58) ? (m - row0) : ASMIE_TILE_M_TQ1_58;
        float g_acc[16];
        float u_acc[16];
        size_t r;

        asmie_tq1_58_tile_strip(g_acc, gtiles + strip * nb, luts, rcnt, nb);
        asmie_tq1_58_tile_strip(u_acc, utiles + strip * nb, luts, rcnt, nb);
        for (r = 0U; r < rcnt; ++r) {
            out[row0 + r] = asmie_portable_siluf(g_acc[r]) * u_acc[r];
        }
    }
}

/* ============================================================================
 * 4. Multi-Token Prefill Tiled GEMM (3 Kernels)
 *    Computes C[M, N] = A[M, K] * B[N, K]^T (or C += ... if ASMIE_GEMM_FLAG_ACCUM)
 * ============================================================================ */

static void asmie_zero_gemm_c(uint8_t *cp, size_t m, size_t n, size_t ldc) {
    size_t i, j;
    for (i = 0U; i < m; ++i) {
        float *c_row = (float *)(void *)(cp + i * ldc);
        for (j = 0U; j < n; ++j) {
            c_row[j] = 0.0f;
        }
    }
}

void asmie_portable_gemm_tiled_f32(float *c, const void *a, const void *b,
                                   const asmie_gemm_params_t *p) {
    const uint8_t *ap = (const uint8_t *)a;
    const uint8_t *bp = (const uint8_t *)b;
    uint8_t *cp       = (uint8_t *)c;
    size_t m, n, k, lda, ldb, ldc, i, j;
    int accum;

    if (c == NULL || p == NULL || p->m == 0U || p->n == 0U) {
        return;
    }
    m     = (size_t)p->m;
    n     = (size_t)p->n;
    k     = (size_t)p->k;
    lda   = (p->lda_bytes != 0U) ? (size_t)p->lda_bytes : k * sizeof(float);
    ldb   = (p->ldb_bytes != 0U) ? (size_t)p->ldb_bytes : k * sizeof(float);
    ldc   = (p->ldc_bytes != 0U) ? (size_t)p->ldc_bytes : n * sizeof(float);
    accum = ((p->flags & ASMIE_GEMM_FLAG_ACCUM) != 0U);

    if (k == 0U || a == NULL || b == NULL) {
        if (!accum) {
            asmie_zero_gemm_c(cp, m, n, ldc);
        }
        return;
    }
    for (i = 0U; i < m; ++i) {
        const float *a_row = (const float *)(const void *)(ap + i * lda);
        float *c_row       = (float *)(void *)(cp + i * ldc);
        for (j = 0U; j < n; ++j) {
            const float *b_row = (const float *)(const void *)(bp + j * ldb);
            float dot = 0.0f;
            asmie_portable_vec_dot_f32(&dot, a_row, b_row, k);
            if (accum) {
                c_row[j] += dot;
            } else {
                c_row[j] = dot;
            }
        }
    }
}

void asmie_portable_gemm_tiled_q4_0_q8_0(float *c, const void *a_q8, const void *b_q4,
                                         const asmie_gemm_params_t *p) {
    const uint8_t *ap = (const uint8_t *)a_q8;
    const uint8_t *bp = (const uint8_t *)b_q4;
    uint8_t *cp       = (uint8_t *)c;
    size_t m, n, k, lda, ldb, ldc, i, j;
    int accum;

    if (c == NULL || p == NULL || p->m == 0U || p->n == 0U) {
        return;
    }
    m     = (size_t)p->m;
    n     = (size_t)p->n;
    k     = (size_t)p->k;
    lda   = (p->lda_bytes != 0U) ? (size_t)p->lda_bytes : (k / ASMIE_QK_Q8_0) * sizeof(asmie_block_q8_0_t);
    ldb   = (p->ldb_bytes != 0U) ? (size_t)p->ldb_bytes : (k / ASMIE_QK_Q4_0) * sizeof(asmie_block_q4_0_t);
    ldc   = (p->ldc_bytes != 0U) ? (size_t)p->ldc_bytes : n * sizeof(float);
    accum = ((p->flags & ASMIE_GEMM_FLAG_ACCUM) != 0U);

    if ((k / ASMIE_QK_Q4_0) == 0U || a_q8 == NULL || b_q4 == NULL) {
        if (!accum) {
            asmie_zero_gemm_c(cp, m, n, ldc);
        }
        return;
    }
    for (i = 0U; i < m; ++i) {
        const void *a_row = (const void *)(ap + i * lda);
        float *c_row      = (float *)(void *)(cp + i * ldc);
        for (j = 0U; j < n; ++j) {
            const void *b_row = (const void *)(bp + j * ldb);
            float dot = 0.0f;
            asmie_portable_vec_dot_q4_0_q8_0(&dot, b_row, a_row, k);
            if (accum) {
                c_row[j] += dot;
            } else {
                c_row[j] = dot;
            }
        }
    }
}

void asmie_portable_gemm_tiled_q8_0_q8_0(float *c, const void *a_q8, const void *b_q8,
                                         const asmie_gemm_params_t *p) {
    const uint8_t *ap = (const uint8_t *)a_q8;
    const uint8_t *bp = (const uint8_t *)b_q8;
    uint8_t *cp       = (uint8_t *)c;
    size_t m, n, k, lda, ldb, ldc, i, j;
    int accum;

    if (c == NULL || p == NULL || p->m == 0U || p->n == 0U) {
        return;
    }
    m     = (size_t)p->m;
    n     = (size_t)p->n;
    k     = (size_t)p->k;
    lda   = (p->lda_bytes != 0U) ? (size_t)p->lda_bytes : (k / ASMIE_QK_Q8_0) * sizeof(asmie_block_q8_0_t);
    ldb   = (p->ldb_bytes != 0U) ? (size_t)p->ldb_bytes : (k / ASMIE_QK_Q8_0) * sizeof(asmie_block_q8_0_t);
    ldc   = (p->ldc_bytes != 0U) ? (size_t)p->ldc_bytes : n * sizeof(float);
    accum = ((p->flags & ASMIE_GEMM_FLAG_ACCUM) != 0U);

    if ((k / ASMIE_QK_Q8_0) == 0U || a_q8 == NULL || b_q8 == NULL) {
        if (!accum) {
            asmie_zero_gemm_c(cp, m, n, ldc);
        }
        return;
    }
    for (i = 0U; i < m; ++i) {
        const void *a_row = (const void *)(ap + i * lda);
        float *c_row      = (float *)(void *)(cp + i * ldc);
        for (j = 0U; j < n; ++j) {
            const void *b_row = (const void *)(bp + j * ldb);
            float dot = 0.0f;
            asmie_portable_vec_dot_q8_0_q8_0(&dot, b_row, a_row, k);
            if (accum) {
                c_row[j] += dot;
            } else {
                c_row[j] = dot;
            }
        }
    }
}
