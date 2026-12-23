/*
 * ASMIE - Assembly Inference Engine
 * src/frontier/frontier_kernels.c - 2026 Frontier SIMD & Portable Kernels
 *
 * Strictly freestanding ISO C99 (zero <math.h>, zero <stdlib.h>, zero malloc,
 * zero mutable static globals). Implements all 11 ASMIE_0.4 frontier kernel
 * symbols with runtime ISA dispatch to AVX2/FMA (x86_64) and NEON (AArch64):
 *   - asmie_fwht_f32
 *   - asmie_turboquant_packed_bytes / pack_3bit / dot_3bit / unpack_3bit
 *   - asmie_quantize_row_mxfp4 / dequantize_row_mxfp4
 *   - asmie_vec_dot_mxfp4_f32 / gemv_mxfp4_f32
 *   - asmie_deltanet_step_f32
 *   - asmie_frontier_backend_name
 */

#include "asmie/asmie_frontier.h"

/* ============================================================================
 * 1. Architecture Assembly Externs (guarded under ASMIE_USE_ASM)
 * ============================================================================ */

#if ASMIE_USE_ASM && ASMIE_ARCH_X86_64
extern void  asmie_fwht_f32_avx2(float *x, uint32_t n);
extern float asmie_vec_dot_mxfp4_f32_avx2(const void *w_mxfp4, const float *x, size_t k);
extern void  asmie_gemv_mxfp4_f32_avx2(float *y, const void *w_mxfp4, const float *x,
                                       size_t m, size_t k);
extern void  asmie_deltanet_step_f32_avx2(float *out, float *state,
                                          const float *q, const float *k, const float *v,
                                          float alpha, float beta,
                                          uint32_t d_k, uint32_t d_v);
#elif ASMIE_USE_ASM && ASMIE_ARCH_AARCH64
extern void  asmie_fwht_f32_neon(float *x, uint32_t n);
extern float asmie_vec_dot_mxfp4_f32_neon(const void *w_mxfp4, const float *x, size_t k);
extern void  asmie_gemv_mxfp4_f32_neon(float *y, const void *w_mxfp4, const float *x,
                                       size_t m, size_t k);
extern void  asmie_deltanet_step_f32_neon(float *out, float *state,
                                          const float *q, const float *k, const float *v,
                                          float alpha, float beta,
                                          uint32_t d_k, uint32_t d_v);
#endif

/* ============================================================================
 * 2. Self-Contained Freestanding Math Helpers (Zero libc / libm)
 * ============================================================================ */

static float fr_fabsf(float x) {
    return asmie_bits_to_f32(asmie_f32_to_bits(x) & UINT32_C(0x7FFFFFFF));
}

static int fr_is_pos_finite(float x) {
    return (x > 0.0f) &&
           ((asmie_f32_to_bits(x) & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000));
}

static float fr_rsqrtf(float x) {
    uint32_t bits;
    float xhalf, y;

    if (x != x) {
        return x;
    }
    if (x <= 0.0f) {
        return 0.0f;
    }
    bits = asmie_f32_to_bits(x);
    if ((bits & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000)) {
        return 0.0f;
    }
    if ((bits & UINT32_C(0x7F800000)) == 0U) {
        x *= asmie_bits_to_f32(UINT32_C(0x4B800000));
        return fr_rsqrtf(x) * asmie_bits_to_f32(UINT32_C(0x45800000));
    }

    xhalf = 0.5f * x;
    bits  = UINT32_C(0x5F375A86) - (bits >> 1);
    y     = asmie_bits_to_f32(bits);
    y     = y * (1.5f - xhalf * y * y);
    y     = y * (1.5f - xhalf * y * y);
    y     = y * (1.5f - xhalf * y * y);
    return y;
}

static float fr_sqrtf(float x) {
    if (x != x) {
        return x;
    }
    if (x <= 0.0f) {
        return 0.0f;
    }
    if ((asmie_f32_to_bits(x) & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000)) {
        return x;
    }
    return x * fr_rsqrtf(x);
}

static float fr_expf(float x) {
    const float lo     = asmie_bits_to_f32(UINT32_C(0xC2AEAC50));
    const float hi     = asmie_bits_to_f32(UINT32_C(0x42B0C0A5));
    const float log2e  = asmie_bits_to_f32(UINT32_C(0x3FB8AA3B));
    const float ln2_hi = asmie_bits_to_f32(UINT32_C(0x3F317200));
    const float ln2_lo = asmie_bits_to_f32(UINT32_C(0x35BFBE8E));
    const float c6     = asmie_bits_to_f32(UINT32_C(0x3AB60B61));
    const float c5     = asmie_bits_to_f32(UINT32_C(0x3C088889));
    const float c4     = asmie_bits_to_f32(UINT32_C(0x3D2AAAAB));
    const float c3     = asmie_bits_to_f32(UINT32_C(0x3E2AAAAB));
    const float c2     = asmie_bits_to_f32(UINT32_C(0x3F000000));
    float fx, kf, r, p, scale;
    int32_t k;

    if (x != x) {
        return x;
    }
    if (x < lo) {
        return 0.0f;
    }
    if (x > hi) {
        x = hi;
    }

    fx = x * log2e;
    k  = (fx >= 0.0f) ? (int32_t)(fx + 0.5f) : (int32_t)(fx - 0.5f);
    if (k > 127) {
        k = 127;
    } else if (k < -126) {
        k = -126;
    }
    kf = (float)k;
    r  = (x - kf * ln2_hi) - kf * ln2_lo;

    p  = c6 * r + c5;
    p  = p  * r + c4;
    p  = p  * r + c3;
    p  = p  * r + c2;
    p  = p  * r + 1.0f;
    p  = p  * r + 1.0f;

    scale = asmie_bits_to_f32((uint32_t)(k + 127) << 23);
    return p * scale;
}

static float fr_siluf(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    return x / (1.0f + fr_expf(-x));
}

#if ASMIE_USE_ASM && ASMIE_ARCH_X86_64
static int fr_have_avx2_fma(void) {
    uint64_t isa = asmie_cpu_detect_isa();
    uint64_t req = ASMIE_ISA_X86_AVX2 | ASMIE_ISA_X86_FMA;
    return (isa & req) == req;
}
#elif ASMIE_USE_ASM && ASMIE_ARCH_AARCH64
static int fr_have_neon(void) {
    return (asmie_cpu_detect_isa() & ASMIE_ISA_ARM64_NEON) != UINT64_C(0);
}
#endif

/* ============================================================================
 * 3. Orthonormal Randomized Fast Walsh-Hadamard Transform (FWHT)
 * ============================================================================ */

static uint32_t fr_rademacher_sign_mask(uint64_t seed, uint32_t idx) {
    uint64_t z = seed + ((uint64_t)idx + UINT64_C(1)) * UINT64_C(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    z ^= (z >> 31);
    return ((uint32_t)(z >> 32)) & UINT32_C(0x80000000);
}

static void fr_fwht_portable_unscaled(float *x, uint32_t n) {
    uint32_t len;
    for (len = 1U; len < n; len <<= 1) {
        uint32_t step = len << 1;
        uint32_t i;
        for (i = 0U; i < n; i += step) {
            uint32_t j;
            for (j = 0U; j < len; ++j) {
                float a = x[i + j];
                float b = x[i + j + len];
                x[i + j]       = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
}

asmie_status_t asmie_fwht_f32(float *x, uint32_t n, uint64_t seed) {
    uint32_t i;
    float inv_sqrt_n;

    if (x == NULL || n == 0U || (n & (n - 1U)) != 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (n == 1U) {
        return ASMIE_OK;
    }

    /* Inner Rademacher sign flips D (when seed != 0): y = D * H * D * x */
    if (seed != UINT64_C(0)) {
        for (i = 0U; i < n; ++i) {
            uint32_t mask = fr_rademacher_sign_mask(seed, i);
            x[i] = asmie_bits_to_f32(asmie_f32_to_bits(x[i]) ^ mask);
        }
    }

    /* Unscaled Walsh-Hadamard butterflies (dispatched to AVX2 / NEON when n >= 8) */
#if ASMIE_USE_ASM && ASMIE_ARCH_X86_64
    if (n >= 8U && fr_have_avx2_fma()) {
        asmie_fwht_f32_avx2(x, n);
    } else {
        fr_fwht_portable_unscaled(x, n);
    }
#elif ASMIE_USE_ASM && ASMIE_ARCH_AARCH64
    if (n >= 8U && fr_have_neon()) {
        asmie_fwht_f32_neon(x, n);
    } else {
        fr_fwht_portable_unscaled(x, n);
    }
#else
    fr_fwht_portable_unscaled(x, n);
#endif

    /* Orthonormal 1/sqrt(n) scaling + symmetric outer D -> exact involution */
    inv_sqrt_n = fr_rsqrtf((float)n);
    if (seed != UINT64_C(0)) {
        for (i = 0U; i < n; ++i) {
            uint32_t mask = fr_rademacher_sign_mask(seed, i);
            float v = x[i] * inv_sqrt_n;
            x[i] = asmie_bits_to_f32(asmie_f32_to_bits(v) ^ mask);
        }
    } else {
        for (i = 0U; i < n; ++i) {
            x[i] *= inv_sqrt_n;
        }
    }

    return ASMIE_OK;
}

/* ============================================================================
 * 4. TurboQuant 3-Bit Lloyd-Max KV Compression
 * ============================================================================ */

static const float k_tq3_centroids[8] = {
    -2.1520f, -1.3440f, -0.7560f, -0.2451f,
    +0.2451f, +0.7560f, +1.3440f, +2.1520f
};

static uint32_t fr_tq3_quantize_scalar(float z) {
    if (z < 0.0f) {
        if (z < -1.0500f) {
            return (z < -1.7480f) ? 0U : 1U;
        }
        return (z < -0.50055f) ? 2U : 3U;
    }
    if (z < 1.0500f) {
        return (z < 0.50055f) ? 4U : 5U;
    }
    return (z < 1.7480f) ? 6U : 7U;
}

uint32_t asmie_turboquant_packed_bytes(uint32_t d) {
    if (d == 0U || d > (UINT32_MAX - 23U) / 3U) {
        return 0U;
    }
    return 2U + ((d * 3U + 7U) / 8U);
}

asmie_status_t asmie_turboquant_pack_3bit(uint8_t *dst,
                                          const float *src_rotated,
                                          uint32_t d) {
    uint32_t packed_bytes;
    uint32_t code_bytes;
    uint32_t i;
    float sum_sq = 0.0f;
    float norm;
    asmie_f16_t norm_f16;
    float norm_eff;
    float inv_sigma;
    uint8_t *bits;

    if (dst == NULL || src_rotated == NULL || d == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    packed_bytes = asmie_turboquant_packed_bytes(d);
    if (packed_bytes < 2U) {
        return ASMIE_ERR_OVERFLOW;
    }
    code_bytes = packed_bytes - 2U;

    for (i = 0U; i < d; ++i) {
        float v = src_rotated[i];
        sum_sq += v * v;
    }
    norm = fr_sqrtf(sum_sq);

    if (!fr_is_pos_finite(norm)) {
        norm_f16 = (norm > 65504.0f) ? UINT16_C(0x7BFF) : UINT16_C(0);
    } else if (norm > 65504.0f) {
        norm_f16 = UINT16_C(0x7BFF);
    } else {
        norm_f16 = asmie_f32_to_f16(norm);
    }

    dst[0] = (uint8_t)(norm_f16 & UINT16_C(0xFF));
    dst[1] = (uint8_t)((norm_f16 >> 8) & UINT16_C(0xFF));

    bits = dst + 2U;
    for (i = 0U; i < code_bytes; ++i) {
        bits[i] = 0U;
    }

    norm_eff = asmie_f16_to_f32(norm_f16);
    if (!fr_is_pos_finite(norm_eff)) {
        return ASMIE_OK;
    }

    inv_sigma = fr_sqrtf((float)d) / norm_eff;
    for (i = 0U; i < d; ++i) {
        float z = src_rotated[i] * inv_sigma;
        uint32_t code = (z == z) ? fr_tq3_quantize_scalar(z) : 4U;
        uint32_t bit_pos  = i * 3U;
        uint32_t byte_idx = bit_pos >> 3;
        uint32_t bit_off  = bit_pos & 7U;
        bits[byte_idx] = (uint8_t)(bits[byte_idx] | ((code << bit_off) & 0xFFU));
        if (bit_off > 5U) {
            bits[byte_idx + 1U] = (uint8_t)(bits[byte_idx + 1U] | (code >> (8U - bit_off)));
        }
    }

    return ASMIE_OK;
}

float asmie_turboquant_dot_3bit(const float *q_rotated,
                                const uint8_t *k_packed,
                                uint32_t d) {
    asmie_f16_t norm_f16;
    float norm_eff;
    float sigma;
    const uint8_t *bits;
    float acc = 0.0f;
    uint32_t i = 0U;
    uint32_t b_off = 0U;

    if (q_rotated == NULL || k_packed == NULL || d == 0U) {
        return 0.0f;
    }
    norm_f16 = (asmie_f16_t)((uint16_t)k_packed[0] | ((uint16_t)k_packed[1] << 8));
    norm_eff = asmie_f16_to_f32(norm_f16);
    if (!fr_is_pos_finite(norm_eff)) {
        return 0.0f;
    }

    sigma = norm_eff * fr_rsqrtf((float)d);
    bits  = k_packed + 2U;

    /* Fast path: 8 coordinates = 24 bits = 3 exact bytes */
    for (; i + 8U <= d; i += 8U, b_off += 3U) {
        uint32_t w24 = (uint32_t)bits[b_off + 0U]
                     | ((uint32_t)bits[b_off + 1U] << 8)
                     | ((uint32_t)bits[b_off + 2U] << 16);
        acc += q_rotated[i + 0U] * k_tq3_centroids[(w24 >>  0) & 7U]
             + q_rotated[i + 1U] * k_tq3_centroids[(w24 >>  3) & 7U]
             + q_rotated[i + 2U] * k_tq3_centroids[(w24 >>  6) & 7U]
             + q_rotated[i + 3U] * k_tq3_centroids[(w24 >>  9) & 7U]
             + q_rotated[i + 4U] * k_tq3_centroids[(w24 >> 12) & 7U]
             + q_rotated[i + 5U] * k_tq3_centroids[(w24 >> 15) & 7U]
             + q_rotated[i + 6U] * k_tq3_centroids[(w24 >> 18) & 7U]
             + q_rotated[i + 7U] * k_tq3_centroids[(w24 >> 21) & 7U];
    }

    for (; i < d; ++i) {
        uint32_t bit_pos  = i * 3U;
        uint32_t byte_idx = bit_pos >> 3;
        uint32_t bit_off  = bit_pos & 7U;
        uint32_t raw      = (uint32_t)bits[byte_idx] >> bit_off;
        if (bit_off > 5U) {
            raw |= (uint32_t)bits[byte_idx + 1U] << (8U - bit_off);
        }
        acc += q_rotated[i] * k_tq3_centroids[raw & 7U];
    }

    return acc * sigma;
}

asmie_status_t asmie_turboquant_unpack_3bit(float *dst_rotated,
                                            const uint8_t *src_packed,
                                            uint32_t d) {
    asmie_f16_t norm_f16;
    float norm_eff;
    float sigma;
    const uint8_t *bits;
    uint32_t i = 0U;
    uint32_t b_off = 0U;

    if (dst_rotated == NULL || src_packed == NULL || d == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    norm_f16 = (asmie_f16_t)((uint16_t)src_packed[0] | ((uint16_t)src_packed[1] << 8));
    norm_eff = asmie_f16_to_f32(norm_f16);
    if (!fr_is_pos_finite(norm_eff)) {
        for (i = 0U; i < d; ++i) {
            dst_rotated[i] = 0.0f;
        }
        return ASMIE_OK;
    }

    sigma = norm_eff * fr_rsqrtf((float)d);
    bits  = src_packed + 2U;

    for (; i + 8U <= d; i += 8U, b_off += 3U) {
        uint32_t w24 = (uint32_t)bits[b_off + 0U]
                     | ((uint32_t)bits[b_off + 1U] << 8)
                     | ((uint32_t)bits[b_off + 2U] << 16);
        dst_rotated[i + 0U] = k_tq3_centroids[(w24 >>  0) & 7U] * sigma;
        dst_rotated[i + 1U] = k_tq3_centroids[(w24 >>  3) & 7U] * sigma;
        dst_rotated[i + 2U] = k_tq3_centroids[(w24 >>  6) & 7U] * sigma;
        dst_rotated[i + 3U] = k_tq3_centroids[(w24 >>  9) & 7U] * sigma;
        dst_rotated[i + 4U] = k_tq3_centroids[(w24 >> 12) & 7U] * sigma;
        dst_rotated[i + 5U] = k_tq3_centroids[(w24 >> 15) & 7U] * sigma;
        dst_rotated[i + 6U] = k_tq3_centroids[(w24 >> 18) & 7U] * sigma;
        dst_rotated[i + 7U] = k_tq3_centroids[(w24 >> 21) & 7U] * sigma;
    }

    for (; i < d; ++i) {
        uint32_t bit_pos  = i * 3U;
        uint32_t byte_idx = bit_pos >> 3;
        uint32_t bit_off  = bit_pos & 7U;
        uint32_t raw      = (uint32_t)bits[byte_idx] >> bit_off;
        if (bit_off > 5U) {
            raw |= (uint32_t)bits[byte_idx + 1U] << (8U - bit_off);
        }
        dst_rotated[i] = k_tq3_centroids[raw & 7U] * sigma;
    }

    return ASMIE_OK;
}

/* ============================================================================
 * 5. OCP MXFP4 (E8M0 + E2M1) Quantization, Dequantization, VecDot & GEMV
 * ============================================================================ */

static uint8_t fr_f32_to_e2m1(float v) {
    float av = fr_fabsf(v);
    uint8_t code;

    if (v != v) {
        return 0U;
    }
    if (av < 0.25f) {
        return 0U;
    } else if (av < 0.75f) {
        code = 1U;
    } else if (av < 1.25f) {
        code = 2U;
    } else if (av < 1.75f) {
        code = 3U;
    } else if (av < 2.50f) {
        code = 4U;
    } else if (av < 3.50f) {
        code = 5U;
    } else if (av < 5.00f) {
        code = 6U;
    } else {
        code = 7U;
    }
    if (v < 0.0f) {
        code = (uint8_t)(code | 8U);
    }
    return code;
}

static uint8_t fr_e8m0_from_amax(float amax) {
    float scaled;
    uint32_t bits;
    uint32_t exp;
    uint32_t mant;

    if (!fr_is_pos_finite(amax)) {
        return (amax > 0.0f) ? UINT8_C(254) : UINT8_C(0);
    }
    /* Choose smallest power-of-2 scale 2^(e-127) >= amax / 6.0f */
    scaled = amax / 6.0f;
    bits   = asmie_f32_to_bits(scaled);
    exp    = (bits >> 23) & UINT32_C(0xFF);
    mant   = bits & UINT32_C(0x007FFFFF);
    if (exp == 0U) {
        return (mant > UINT32_C(0x00400000)) ? UINT8_C(1) : UINT8_C(0);
    }
    if (mant != 0U) {
        exp += 1U;
    }
    if (exp > 254U) {
        exp = 254U;
    }
    return (uint8_t)exp;
}

void asmie_quantize_row_mxfp4(void *dst_mxfp4, const float *src, size_t n) {
    asmie_block_mxfp4_t *blocks = (asmie_block_mxfp4_t *)dst_mxfp4;
    size_t nb, b;

    if (dst_mxfp4 == NULL || src == NULL || n == 0U) {
        return;
    }
    nb = (n + ASMIE_QK_MXFP4 - 1U) / ASMIE_QK_MXFP4;
    for (b = 0U; b < nb; ++b) {
        size_t base = b * ASMIE_QK_MXFP4;
        float amax = 0.0f;
        uint8_t e;
        float scale;
        float inv_scale;
        size_t j;

        for (j = 0U; j < ASMIE_QK_MXFP4; ++j) {
            if (base + j < n) {
                float av = fr_fabsf(src[base + j]);
                if (av > amax) {
                    amax = av;
                }
            }
        }

        e = fr_e8m0_from_amax(amax);
        blocks[b].e = e;
        scale = asmie_e8m0_to_f32(e);
        inv_scale = fr_is_pos_finite(scale) ? (1.0f / scale) : 0.0f;

        for (j = 0U; j < 16U; ++j) {
            uint8_t lo = 0U;
            uint8_t hi = 0U;
            if (base + j < n) {
                lo = fr_f32_to_e2m1(src[base + j] * inv_scale);
            }
            if (base + j + 16U < n) {
                hi = fr_f32_to_e2m1(src[base + j + 16U] * inv_scale);
            }
            blocks[b].qs[j] = (uint8_t)((hi << 4) | lo);
        }
    }
}

void asmie_dequantize_row_mxfp4(float *dst, const void *src_mxfp4, size_t n) {
    const asmie_block_mxfp4_t *blocks = (const asmie_block_mxfp4_t *)src_mxfp4;
    size_t nb, b;

    if (dst == NULL || src_mxfp4 == NULL || n == 0U) {
        return;
    }
    nb = (n + ASMIE_QK_MXFP4 - 1U) / ASMIE_QK_MXFP4;
    for (b = 0U; b < nb; ++b) {
        size_t base = b * ASMIE_QK_MXFP4;
        float scale = asmie_e8m0_to_f32(blocks[b].e);
        size_t j;

        for (j = 0U; j < 16U; ++j) {
            uint8_t byte = blocks[b].qs[j];
            if (base + j < n) {
                dst[base + j] = asmie_fp4_e2m1_to_f32((uint8_t)(byte & 0x0FU)) * scale;
            }
            if (base + j + 16U < n) {
                dst[base + j + 16U] = asmie_fp4_e2m1_to_f32((uint8_t)(byte >> 4)) * scale;
            }
        }
    }
}

static float fr_vec_dot_mxfp4_portable(const asmie_block_mxfp4_t *blocks,
                                       const float *x, size_t n_blocks) {
    float acc = 0.0f;
    size_t b;

    for (b = 0U; b < n_blocks; ++b) {
        float scale = asmie_e8m0_to_f32(blocks[b].e);
        const float *xb = x + b * ASMIE_QK_MXFP4;
        float sub = 0.0f;
        size_t j;

        for (j = 0U; j < 16U; ++j) {
            uint8_t byte = blocks[b].qs[j];
            sub += asmie_fp4_e2m1_to_f32((uint8_t)(byte & 0x0FU)) * xb[j]
                 + asmie_fp4_e2m1_to_f32((uint8_t)(byte >> 4))    * xb[j + 16U];
        }
        acc += sub * scale;
    }
    return acc;
}

float asmie_vec_dot_mxfp4_f32(const void *w_mxfp4, const float *x, size_t k) {
    const asmie_block_mxfp4_t *blocks = (const asmie_block_mxfp4_t *)w_mxfp4;
    size_t nb_full;
    size_t tail;
    float acc = 0.0f;

    if (w_mxfp4 == NULL || x == NULL || k == 0U) {
        return 0.0f;
    }
    nb_full = k / ASMIE_QK_MXFP4;
    tail    = k & (ASMIE_QK_MXFP4 - 1U);

    if (nb_full > 0U) {
        size_t full_k = nb_full * ASMIE_QK_MXFP4;
#if ASMIE_USE_ASM && ASMIE_ARCH_X86_64
        if (fr_have_avx2_fma()) {
            acc = asmie_vec_dot_mxfp4_f32_avx2(w_mxfp4, x, full_k);
        } else {
            acc = fr_vec_dot_mxfp4_portable(blocks, x, nb_full);
        }
#elif ASMIE_USE_ASM && ASMIE_ARCH_AARCH64
        if (fr_have_neon()) {
            acc = asmie_vec_dot_mxfp4_f32_neon(w_mxfp4, x, full_k);
        } else {
            acc = fr_vec_dot_mxfp4_portable(blocks, x, nb_full);
        }
#else
        ASMIE_UNUSED(full_k);
        acc = fr_vec_dot_mxfp4_portable(blocks, x, nb_full);
#endif
    }

    if (tail > 0U) {
        const asmie_block_mxfp4_t *tb = &blocks[nb_full];
        const float *xt = x + nb_full * ASMIE_QK_MXFP4;
        float scale = asmie_e8m0_to_f32(tb->e);
        float sub = 0.0f;
        size_t j;

        for (j = 0U; j < 16U; ++j) {
            uint8_t byte = tb->qs[j];
            if (j < tail) {
                sub += asmie_fp4_e2m1_to_f32((uint8_t)(byte & 0x0FU)) * xt[j];
            }
            if (j + 16U < tail) {
                sub += asmie_fp4_e2m1_to_f32((uint8_t)(byte >> 4)) * xt[j + 16U];
            }
        }
        acc += sub * scale;
    }

    return acc;
}

void asmie_gemv_mxfp4_f32(float *y, const void *w_mxfp4,
                          const float *x, size_t m, size_t k) {
    const uint8_t *wp = (const uint8_t *)w_mxfp4;
    size_t row_bytes;
    size_t r;

    if (y == NULL || m == 0U) {
        return;
    }
    if (k == 0U || w_mxfp4 == NULL || x == NULL) {
        for (r = 0U; r < m; ++r) {
            y[r] = 0.0f;
        }
        return;
    }

    if (k >= ASMIE_QK_MXFP4 && (k & (ASMIE_QK_MXFP4 - 1U)) == 0U) {
#if ASMIE_USE_ASM && ASMIE_ARCH_X86_64
        if (fr_have_avx2_fma()) {
            asmie_gemv_mxfp4_f32_avx2(y, w_mxfp4, x, m, k);
            return;
        }
#elif ASMIE_USE_ASM && ASMIE_ARCH_AARCH64
        if (fr_have_neon()) {
            asmie_gemv_mxfp4_f32_neon(y, w_mxfp4, x, m, k);
            return;
        }
#endif
    }

    row_bytes = ((k + ASMIE_QK_MXFP4 - 1U) / ASMIE_QK_MXFP4) * sizeof(asmie_block_mxfp4_t);
    for (r = 0U; r < m; ++r) {
        y[r] = asmie_vec_dot_mxfp4_f32(wp + r * row_bytes, x, k);
    }
}

/* ============================================================================
 * 6. Gated DeltaNet Linear-Time Recurrent Attention Step
 * ============================================================================ */

#define ASMIE_DELTANET_TILE_V 16U

static void fr_deltanet_step_portable(float *out, float *state,
                                      const float *q, const float *k, const float *v,
                                      float alpha, float beta,
                                      uint32_t d_k, uint32_t d_v) {
    uint32_t j0;

    /* Column-tiled register accumulation: O(1) stack, zero malloc, arbitrary d_k/d_v */
    for (j0 = 0U; j0 < d_v; j0 += ASMIE_DELTANET_TILE_V) {
        uint32_t jn = (d_v - j0 < ASMIE_DELTANET_TILE_V) ? (d_v - j0) : ASMIE_DELTANET_TILE_V;
        float pred[ASMIE_DELTANET_TILE_V];
        float delta[ASMIE_DELTANET_TILE_V];
        float acc_y[ASMIE_DELTANET_TILE_V];
        uint32_t i, c;

        for (c = 0U; c < jn; ++c) {
            pred[c]  = 0.0f;
            acc_y[c] = 0.0f;
        }

        /* Pass 1: S <- alpha * S and pred = S^T * k */
        for (i = 0U; i < d_k; ++i) {
            float *s_row = state + (size_t)i * (size_t)d_v + (size_t)j0;
            float ki = k[i];
            for (c = 0U; c < jn; ++c) {
                float s_val = s_row[c] * alpha;
                s_row[c] = s_val;
                pred[c] += s_val * ki;
            }
        }

        for (c = 0U; c < jn; ++c) {
            delta[c] = beta * (v[j0 + c] - pred[c]);
        }

        /* Pass 2: S += k * delta^T and y = S^T * q */
        for (i = 0U; i < d_k; ++i) {
            float *s_row = state + (size_t)i * (size_t)d_v + (size_t)j0;
            float ki = k[i];
            float qi = q[i];
            for (c = 0U; c < jn; ++c) {
                float s_val = s_row[c] + ki * delta[c];
                s_row[c] = s_val;
                acc_y[c] += s_val * qi;
            }
        }

        for (c = 0U; c < jn; ++c) {
            out[j0 + c] = acc_y[c];
        }
    }
}

asmie_status_t asmie_deltanet_step_f32(float *out,
                                       float *state,
                                       const float *q,
                                       const float *k,
                                       const float *v,
                                       const float *gate,
                                       float alpha,
                                       float beta,
                                       uint32_t d_k,
                                       uint32_t d_v) {
    uint32_t j;

    if (out == NULL || state == NULL || q == NULL || k == NULL || v == NULL ||
        d_k == 0U || d_v == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

#if ASMIE_USE_ASM && ASMIE_ARCH_X86_64
    if (fr_have_avx2_fma()) {
        asmie_deltanet_step_f32_avx2(out, state, q, k, v, alpha, beta, d_k, d_v);
    } else {
        fr_deltanet_step_portable(out, state, q, k, v, alpha, beta, d_k, d_v);
    }
#elif ASMIE_USE_ASM && ASMIE_ARCH_AARCH64
    if (fr_have_neon()) {
        asmie_deltanet_step_f32_neon(out, state, q, k, v, alpha, beta, d_k, d_v);
    } else {
        fr_deltanet_step_portable(out, state, q, k, v, alpha, beta, d_k, d_v);
    }
#else
    fr_deltanet_step_portable(out, state, q, k, v, alpha, beta, d_k, d_v);
#endif

    if (gate != NULL) {
        for (j = 0U; j < d_v; ++j) {
            out[j] *= fr_siluf(gate[j]);
        }
    }

    return ASMIE_OK;
}

/* ============================================================================
 * 7. Active Frontier SIMD Backend Query
 * ============================================================================ */

const char *asmie_frontier_backend_name(void) {
#if ASMIE_USE_ASM && ASMIE_ARCH_X86_64
    if (fr_have_avx2_fma()) {
        return "x86_64-avx2-frontier";
    }
#elif ASMIE_USE_ASM && ASMIE_ARCH_AARCH64
    if (fr_have_neon()) {
        return "aarch64-neon-frontier";
    }
#endif
    return "portable-c99-frontier";
}
