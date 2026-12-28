/*
 * ASMIE - Assembly Inference Engine
 * kv_cache.c - Quantized & StreamingLLM Attention-Sink Ring KV Cache + SSM State
 *
 * Supports F32, F16, I8 (dynamic per-token symmetric quantization), Q8_0, Q4_0,
 * GQA/MQA, DeepSeek MLA (v_head_dim != head_dim), StreamingLLM sink-ring wrap,
 * speculative decoding rollback, and Mamba/RWKV recurrent state.
 *
 * Strictly freestanding ISO C99 (zero malloc/free, zero libc headers).
 */

#include "core_internal.h"

#if !ASMIE_ARCH_ARM_CORTEX_M
#  include "../accel/accel_internal.h"
#  if !ASMIE_FREESTANDING && ASMIE_USE_ASM && \
      (defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)) && \
      (ASMIE_CC_GCC || ASMIE_CC_CLANG)
#    include <immintrin.h>
#    include <string.h>
#    define ASMIE_KV_X86_AVX2 1
#  else
#    define ASMIE_KV_X86_AVX2 0
#  endif
#endif

static int kv_dtype_supported(asmie_dtype_t dt) {
#if ASMIE_ARCH_ARM_CORTEX_M
    return (dt == ASMIE_DTYPE_F32 || dt == ASMIE_DTYPE_I8);
#else
    return (dt == ASMIE_DTYPE_F32  || dt == ASMIE_DTYPE_F16  ||
            dt == ASMIE_DTYPE_I8   || dt == ASMIE_DTYPE_Q8_0 ||
            dt == ASMIE_DTYPE_Q4_0);
#endif
}

static uint32_t kv_effective_max_seq(const asmie_model_config_t *cfg,
                                     const asmie_ctx_params_t *params) {
    if (params && params->max_seq_len > 0U) {
        return params->max_seq_len;
    }
    if (cfg && cfg->max_seq_len > 0U) {
        return cfg->max_seq_len;
    }
    return 256U;
}

static void kv_effective_dims(const asmie_model_config_t *cfg,
                              uint32_t *n_kv_heads_out,
                              uint32_t *head_dim_out,
                              uint32_t *v_head_dim_out) {
    uint32_t n_heads    = (cfg->n_heads > 0U) ? cfg->n_heads : 1U;
    uint32_t n_kv_heads = (cfg->n_kv_heads > 0U) ? cfg->n_kv_heads : n_heads;
    uint32_t head_dim   = (cfg->head_dim > 0U) ? cfg->head_dim : (cfg->hidden_size / n_heads);
    uint32_t v_head_dim = (cfg->v_head_dim > 0U) ? cfg->v_head_dim : head_dim;

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (cfg->kv_lora_rank > 0U && (cfg->qk_nope_head_dim + cfg->qk_rope_head_dim) > 0U) {
        head_dim = cfg->qk_nope_head_dim + cfg->qk_rope_head_dim;
    }
#endif

    *n_kv_heads_out = n_kv_heads;
    *head_dim_out   = head_dim;
    *v_head_dim_out = v_head_dim;
}

static size_t kv_token_stride(asmie_dtype_t dt, uint32_t head_dim, uint32_t v_head_dim) {
    size_t sk = asmie_dtype_row_bytes(dt, (size_t)head_dim);
    size_t sv = asmie_dtype_row_bytes(dt, (size_t)v_head_dim);
    /*
     * Unified token stride ensures asmie_attn_params_t.kv_stride_bytes indexes
     * both K and V accurately even for asymmetric DeepSeek MLA (head_dim != v_head_dim).
     */
    return (sk >= sv) ? sk : sv;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
static uint32_t kv_tq_pad_dim(uint32_t d) {
    uint32_t p = 1U;
    while (p < d && p < 256U) {
        p <<= 1U;
    }
    return p;
}

static size_t kv_tq_token_stride(uint32_t head_dim, uint32_t v_head_dim) {
    uint32_t dk = kv_tq_pad_dim(head_dim);
    uint32_t dv = kv_tq_pad_dim(v_head_dim);
    size_t   sk = (size_t)(2U + ((dk * 3U + 7U) >> 3U));
    size_t   sv = (size_t)(2U + ((dv * 3U + 7U) >> 3U));
    return (sk >= sv) ? sk : sv;
}

static size_t kv_tq_adaptive_stride(uint32_t head_dim, uint32_t v_head_dim) {
    uint32_t dk = kv_tq_pad_dim(head_dim);
    uint32_t dv = kv_tq_pad_dim(v_head_dim);
    size_t   sk = 1U + (size_t)asmie_turboquant_packed_bytes_nbits(
                           dk, 4U, ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL);
    size_t   sv = 1U + (size_t)asmie_turboquant_packed_bytes_nbits(
                           dv, 4U, ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL);
    size_t   mx = (sk >= sv) ? sk : sv;
    return asmie_align_up(mx, 4U);
}

static float kv_inv_sqrt_pow2(uint32_t d) {
    switch (d) {
        case 1U:   return 1.0f;
        case 2U:   return asmie_bits_to_f32(UINT32_C(0x3F3504F3));
        case 4U:   return 0.5f;
        case 8U:   return asmie_bits_to_f32(UINT32_C(0x3EB504F3));
        case 16U:  return 0.25f;
        case 32U:  return asmie_bits_to_f32(UINT32_C(0x3E3504F3));
        case 64U:  return 0.125f;
        case 128U: return asmie_bits_to_f32(UINT32_C(0x3DB504F3));
        case 256U: return 0.0625f;
        default:   return asmie_fs_rsqrtf((float)d);
    }
}

#if ASMIE_USE_ASM && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
typedef struct kv_accel_cache_s {
    asmie_kops_t    kops;
    asmie_kops_v5_t v5;
    int             has_avx2_fma_f16c;
} kv_accel_cache_t;

static const kv_accel_cache_t *kv_get_accel_cache(void) {
    static kv_accel_cache_t s_cache;
    static uint32_t         s_state = 0U;
    uint32_t st = __atomic_load_n(&s_state, __ATOMIC_ACQUIRE);

    if (ASMIE_LIKELY(st == 2U)) {
        return &s_cache;
    }
    for (;;) {
        uint32_t expected = 0U;
        if (__atomic_compare_exchange_n(&s_state, &expected, 1U, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            uint64_t isa = asmie_cpu_detect_isa() | ASMIE_ISA_PORTABLE;
            const uint64_t req = ASMIE_ISA_X86_AVX2 | ASMIE_ISA_X86_FMA | ASMIE_ISA_X86_F16C;
            asmie_kops_v5_t v5_port;
            asmie_kernels_init(&s_cache.kops, 0U);
            asmie_kops_v5_init(&v5_port, ASMIE_ISA_PORTABLE);
            asmie_kops_v5_init(&s_cache.v5, isa);
            if (s_cache.v5.turboquant_dot_3bit_simd == v5_port.turboquant_dot_3bit_simd) {
                s_cache.v5.turboquant_dot_3bit_simd = NULL;
            }
            s_cache.has_avx2_fma_f16c = ((isa & req) == req) ? 1 : 0;
            __atomic_store_n(&s_state, 2U, __ATOMIC_RELEASE);
            return &s_cache;
        }
        while (__atomic_load_n(&s_state, __ATOMIC_ACQUIRE) == 1U) {
            /* wait for first thread */
        }
        if (__atomic_load_n(&s_state, __ATOMIC_ACQUIRE) == 2U) {
            return &s_cache;
        }
    }
}
#endif

#if ASMIE_KV_X86_AVX2
static const float k_kv_tq3_centroids[8];
/* Single-instruction AVX2 vpermps 3-bit TurboQuant K-dot over a tile of tokens.
 * Decodes 8 3-bit coordinates per vpermps using all 8 centroids in 1 YMM reg! */
__attribute__((target("avx2,fma,f16c")))
static void kv_tq3_kdot_chunk_avx2(float *scores,
                                   const float *q_rot,
                                   const uint8_t *k_head,
                                   size_t k_stride,
                                   const uint32_t *phys_arr,
                                   uint32_t tile_n,
                                   uint32_t dk_pad,
                                   float q_scale) {
    const __m256  c3  = _mm256_loadu_ps(k_kv_tq3_centroids);
    const __m256i sh  = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i m7  = _mm256_set1_epi32(7);
    const uint32_t n_blk8 = dk_pad >> 3;
    uint32_t j = 0U;

    /* 2-token parallel outer loop shares q_rot loads 2x across L1d */
    for (; j + 2U <= tile_n; j += 2U) {
        const uint8_t *kp0 = (phys_arr != NULL)
                                 ? (k_head + (size_t)phys_arr[j + 0U] * k_stride)
                                 : (k_head + (size_t)(j + 0U) * k_stride);
        const uint8_t *kp1 = (phys_arr != NULL)
                                 ? (k_head + (size_t)phys_arr[j + 1U] * k_stride)
                                 : (k_head + (size_t)(j + 1U) * k_stride);
        uint16_t nf0, nf1;
        memcpy(&nf0, kp0, 2U);
        memcpy(&nf1, kp1, 2U);
        float kn0 = ((nf0 & 0x7C00U) != 0x7C00U)
                        ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)nf0))) : 0.0f;
        float kn1 = ((nf1 & 0x7C00U) != 0x7C00U)
                        ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)nf1))) : 0.0f;
        const uint8_t *b0 = kp0 + 2U;
        const uint8_t *b1 = kp1 + 2U;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        uint32_t b = 0U;
        for (; b + 2U < n_blk8; b += 2U) {
            uint32_t w00, w01, w10, w11;
            memcpy(&w00, b0 + 0U, 4U);
            memcpy(&w01, b0 + 3U, 4U);
            memcpy(&w10, b1 + 0U, 4U);
            memcpy(&w11, b1 + 3U, 4U);
            b0 += 6U;
            b1 += 6U;
            __m256 qv0 = _mm256_loadu_ps(q_rot + (size_t)b * 8U);
            __m256 qv1 = _mm256_loadu_ps(q_rot + (size_t)b * 8U + 8U);
            a0 = _mm256_fmadd_ps(qv0, _mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w00), sh), m7)), a0);
            a2 = _mm256_fmadd_ps(qv1, _mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w01), sh), m7)), a2);
            a1 = _mm256_fmadd_ps(qv0, _mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w10), sh), m7)), a1);
            a3 = _mm256_fmadd_ps(qv1, _mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w11), sh), m7)), a3);
        }
        for (; b < n_blk8; b++) {
            uint32_t w0 = (uint32_t)b0[0] | ((uint32_t)b0[1] << 8) | ((uint32_t)b0[2] << 16);
            uint32_t w1 = (uint32_t)b1[0] | ((uint32_t)b1[1] << 8) | ((uint32_t)b1[2] << 16);
            b0 += 3U;
            b1 += 3U;
            __m256 qv = _mm256_loadu_ps(q_rot + (size_t)b * 8U);
            a0 = _mm256_fmadd_ps(qv, _mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w0), sh), m7)), a0);
            a1 = _mm256_fmadd_ps(qv, _mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w1), sh), m7)), a1);
        }
        a0 = _mm256_add_ps(a0, a2);
        a1 = _mm256_add_ps(a1, a3);
        {
            __m128 l0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
            __m128 l1 = _mm_add_ps(_mm256_castps256_ps128(a1), _mm256_extractf128_ps(a1, 1));
            l0 = _mm_add_ps(l0, _mm_movehl_ps(l0, l0));
            l1 = _mm_add_ps(l1, _mm_movehl_ps(l1, l1));
            l0 = _mm_add_ss(l0, _mm_shuffle_ps(l0, l0, 1));
            l1 = _mm_add_ss(l1, _mm_shuffle_ps(l1, l1, 1));
            scores[j + 0U] = (kn0 > 0.0f) ? (_mm_cvtss_f32(l0) * kn0 * q_scale) : 0.0f;
            scores[j + 1U] = (kn1 > 0.0f) ? (_mm_cvtss_f32(l1) * kn1 * q_scale) : 0.0f;
        }
    }
    for (; j < tile_n; j++) {
        const uint8_t *kp = (phys_arr != NULL)
                                ? (k_head + (size_t)phys_arr[j] * k_stride)
                                : (k_head + (size_t)j * k_stride);
        uint16_t nf;
        memcpy(&nf, kp, 2U);
        float kn = ((nf & 0x7C00U) != 0x7C00U)
                       ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)nf))) : 0.0f;
        if (!(kn > 0.0f)) {
            scores[j] = 0.0f;
            continue;
        }
        const uint8_t *bp = kp + 2U;
        __m256 a0 = _mm256_setzero_ps();
        uint32_t b;
        for (b = 0U; b + 1U < n_blk8; b++) {
            uint32_t w0;
            memcpy(&w0, bp, 4U);
            bp += 3U;
            __m256i i0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w0), sh), m7);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_rot + (size_t)b * 8U),
                                 _mm256_permutevar8x32_ps(c3, i0), a0);
        }
        {
            uint32_t w0 = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8) | ((uint32_t)bp[2] << 16);
            __m256i i0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w0), sh), m7);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_rot + (size_t)(n_blk8 - 1U) * 8U),
                                 _mm256_permutevar8x32_ps(c3, i0), a0);
        }
        __m128 l0 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
        l0 = _mm_add_ps(l0, _mm_movehl_ps(l0, l0));
        l0 = _mm_add_ss(l0, _mm_shuffle_ps(l0, l0, 1));
        scores[j] = _mm_cvtss_f32(l0) * kn * q_scale;
    }
}

/* 8-YMM register-tiled AVX2 vpermps 3-bit TurboQuant V-accum (zero store-forwarding!) */
__attribute__((target("avx2,fma,f16c")))
static void kv_tq3_vaccum_chunk_avx2(float *o_rot,
                                     const float *w_tile,
                                     const uint8_t *v_head,
                                     size_t v_stride,
                                     const uint32_t *phys_arr,
                                     uint32_t tile_n,
                                     uint32_t dv_pad,
                                     float inv_sqrt_dv) {
    const __m256  c3  = _mm256_loadu_ps(k_kv_tq3_centroids);
    const __m256i sh  = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i m7  = _mm256_set1_epi32(7);
    const uint32_t n_blk8 = dv_pad >> 3;
    float ws_pre[2048];
    uint32_t j, b;

    /* Pre-decode FP16 V norms once for the chunk */
    for (j = 0U; j < tile_n; j++) {
        float w = w_tile[j];
        if (w > 0.0f) {
            const uint8_t *vp = (phys_arr != NULL)
                                    ? (v_head + (size_t)phys_arr[j] * v_stride)
                                    : (v_head + (size_t)j * v_stride);
            uint16_t nf;
            memcpy(&nf, vp, 2U);
            float vn = ((nf & 0x7C00U) != 0x7C00U)
                           ? _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)nf))) : 0.0f;
            ws_pre[j] = (vn > 0.0f) ? (w * vn * inv_sqrt_dv) : 0.0f;
        } else {
            ws_pre[j] = 0.0f;
        }
    }

    /* 64-dim strips (8 YMM accumulators pinned in registers across entire tile_n!) */
    for (b = 0U; b + 8U <= n_blk8; b += 8U) {
        float *op = o_rot + (size_t)b * 8U;
        __m256 a0 = _mm256_loadu_ps(op +  0U);
        __m256 a1 = _mm256_loadu_ps(op +  8U);
        __m256 a2 = _mm256_loadu_ps(op + 16U);
        __m256 a3 = _mm256_loadu_ps(op + 24U);
        __m256 a4 = _mm256_loadu_ps(op + 32U);
        __m256 a5 = _mm256_loadu_ps(op + 40U);
        __m256 a6 = _mm256_loadu_ps(op + 48U);
        __m256 a7 = _mm256_loadu_ps(op + 56U);
        size_t boff    = 2U + (size_t)b * 3U;
        int    is_last = ((b + 8U) == n_blk8);

        for (j = 0U; j < tile_n; j++) {
            float ws = ws_pre[j];
            if (!(ws > 0.0f)) {
                continue;
            }
            __m256 wv = _mm256_set1_ps(ws);
            const uint8_t *bp = ((phys_arr != NULL)
                                     ? (v_head + (size_t)phys_arr[j] * v_stride)
                                     : (v_head + (size_t)j * v_stride)) + boff;
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            memcpy(&w0, bp +  0U, 4U);
            memcpy(&w1, bp +  3U, 4U);
            memcpy(&w2, bp +  6U, 4U);
            memcpy(&w3, bp +  9U, 4U);
            memcpy(&w4, bp + 12U, 4U);
            memcpy(&w5, bp + 15U, 4U);
            memcpy(&w6, bp + 18U, 4U);
            if (!is_last) {
                memcpy(&w7, bp + 21U, 4U);
            } else {
                w7 = (uint32_t)bp[21] | ((uint32_t)bp[22] << 8) | ((uint32_t)bp[23] << 16);
            }
            a0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w0), sh), m7)), wv, a0);
            a1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w1), sh), m7)), wv, a1);
            a2 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w2), sh), m7)), wv, a2);
            a3 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w3), sh), m7)), wv, a3);
            a4 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w4), sh), m7)), wv, a4);
            a5 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w5), sh), m7)), wv, a5);
            a6 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w6), sh), m7)), wv, a6);
            a7 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(c3, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w7), sh), m7)), wv, a7);
        }
        _mm256_storeu_ps(op +  0U, a0);
        _mm256_storeu_ps(op +  8U, a1);
        _mm256_storeu_ps(op + 16U, a2);
        _mm256_storeu_ps(op + 24U, a3);
        _mm256_storeu_ps(op + 32U, a4);
        _mm256_storeu_ps(op + 40U, a5);
        _mm256_storeu_ps(op + 48U, a6);
        _mm256_storeu_ps(op + 56U, a7);
    }

    /* Tail blocks for dv_pad not divisible by 64 (e.g., dv_pad == 8, 16, 32) */
    for (; b < n_blk8; b++) {
        float *op = o_rot + (size_t)b * 8U;
        __m256 a0 = _mm256_loadu_ps(op);
        size_t boff    = 2U + (size_t)b * 3U;
        int    is_last = ((b + 1U) == n_blk8);
        for (j = 0U; j < tile_n; j++) {
            float ws = ws_pre[j];
            if (!(ws > 0.0f)) {
                continue;
            }
            const uint8_t *bp = ((phys_arr != NULL)
                                     ? (v_head + (size_t)phys_arr[j] * v_stride)
                                     : (v_head + (size_t)j * v_stride)) + boff;
            uint32_t w0;
            if (!is_last) {
                memcpy(&w0, bp, 4U);
            } else {
                w0 = (uint32_t)bp[0] | ((uint32_t)bp[1] << 8) | ((uint32_t)bp[2] << 16);
            }
            __m256i i0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)w0), sh), m7);
            a0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(c3, i0), _mm256_set1_ps(ws), a0);
        }
        _mm256_storeu_ps(op, a0);
    }
}
#endif

static const float k_kv_tq3_centroids[8] = {
    -2.1520f, -1.3440f, -0.7560f, -0.2451f,
    +0.2451f, +0.7560f, +1.3440f, +2.1520f
};

/* 2-coordinate 6-bit centroid pair LUT (512 B, 100% L1d-hot):
 * entry[(c1 << 3) | c0] = { C[c0], C[c1] }. */
static const float k_kv_tq3_pair[64][2] = {
    {-2.1520f, -2.1520f}, {-1.3440f, -2.1520f}, {-0.7560f, -2.1520f}, {-0.2451f, -2.1520f},
    {+0.2451f, -2.1520f}, {+0.7560f, -2.1520f}, {+1.3440f, -2.1520f}, {+2.1520f, -2.1520f},
    {-2.1520f, -1.3440f}, {-1.3440f, -1.3440f}, {-0.7560f, -1.3440f}, {-0.2451f, -1.3440f},
    {+0.2451f, -1.3440f}, {+0.7560f, -1.3440f}, {+1.3440f, -1.3440f}, {+2.1520f, -1.3440f},
    {-2.1520f, -0.7560f}, {-1.3440f, -0.7560f}, {-0.7560f, -0.7560f}, {-0.2451f, -0.7560f},
    {+0.2451f, -0.7560f}, {+0.7560f, -0.7560f}, {+1.3440f, -0.7560f}, {+2.1520f, -0.7560f},
    {-2.1520f, -0.2451f}, {-1.3440f, -0.2451f}, {-0.7560f, -0.2451f}, {-0.2451f, -0.2451f},
    {+0.2451f, -0.2451f}, {+0.7560f, -0.2451f}, {+1.3440f, -0.2451f}, {+2.1520f, -0.2451f},
    {-2.1520f, +0.2451f}, {-1.3440f, +0.2451f}, {-0.7560f, +0.2451f}, {-0.2451f, +0.2451f},
    {+0.2451f, +0.2451f}, {+0.7560f, +0.2451f}, {+1.3440f, +0.2451f}, {+2.1520f, +0.2451f},
    {-2.1520f, +0.7560f}, {-1.3440f, +0.7560f}, {-0.7560f, +0.7560f}, {-0.2451f, +0.7560f},
    {+0.2451f, +0.7560f}, {+0.7560f, +0.7560f}, {+1.3440f, +0.7560f}, {+2.1520f, +0.7560f},
    {-2.1520f, +1.3440f}, {-1.3440f, +1.3440f}, {-0.7560f, +1.3440f}, {-0.2451f, +1.3440f},
    {+0.2451f, +1.3440f}, {+0.7560f, +1.3440f}, {+1.3440f, +1.3440f}, {+2.1520f, +1.3440f},
    {-2.1520f, +2.1520f}, {-1.3440f, +2.1520f}, {-0.7560f, +2.1520f}, {-0.2451f, +2.1520f},
    {+0.2451f, +2.1520f}, {+0.7560f, +2.1520f}, {+1.3440f, +2.1520f}, {+2.1520f, +2.1520f}
};
#endif

static size_t kv_calc_ssm_bytes(const asmie_model_config_t *cfg) {
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(cfg);
    return 0U;
#else
    if (!cfg || (cfg->ssm_d_state == 0U &&
                 cfg->arch != ASMIE_ARCH_MAMBA &&
                 cfg->arch != ASMIE_ARCH_RWKV &&
                 cfg->arch != ASMIE_ARCH_HYBRID)) {
        return 0U;
    }
    uint32_t expand  = (cfg->ssm_expand > 0U) ? cfg->ssm_expand : 2U;
    uint32_t d_inner = cfg->hidden_size * expand;
    uint32_t d_state = (cfg->ssm_d_state > 0U) ? cfg->ssm_d_state : 16U;
    uint32_t d_conv  = (cfg->ssm_d_conv > 0U) ? cfg->ssm_d_conv : 4U;
    size_t   per_layer_conv = (size_t)d_inner * (size_t)d_conv * sizeof(float);
    size_t   per_layer_h    = (size_t)d_inner * (size_t)d_state * sizeof(float);
    size_t   align = (ASMIE_MCU) ? 16U : 64U;
    return asmie_align_up((size_t)cfg->n_layers * per_layer_conv, align) +
           asmie_align_up((size_t)cfg->n_layers * per_layer_h, align);
#endif
}

size_t asmie_kv_calc_bytes(const asmie_model_config_t *cfg,
                           const asmie_ctx_params_t *params,
                           size_t *ssm_bytes_out) {
    if (!cfg) {
        if (ssm_bytes_out) {
            *ssm_bytes_out = 0U;
        }
        return 0U;
    }

    size_t align     = (ASMIE_MCU) ? 16U : 64U;
    size_t ssm_bytes = kv_calc_ssm_bytes(cfg);
    if (ssm_bytes_out) {
        *ssm_bytes_out = ssm_bytes;
    }

    /* Pure SSM models (Mamba/RWKV) need no attention KV cache */
    if (cfg->arch == ASMIE_ARCH_MAMBA || cfg->arch == ASMIE_ARCH_RWKV) {
        return ssm_bytes;
    }

    asmie_dtype_t dt = (params && kv_dtype_supported(params->kv_dtype))
                           ? params->kv_dtype
                           : ASMIE_DTYPE_F32;
    uint32_t max_seq = kv_effective_max_seq(cfg, params);
    uint32_t n_kv_heads, head_dim, v_head_dim;
    kv_effective_dims(cfg, &n_kv_heads, &head_dim, &v_head_dim);

#if !ASMIE_ARCH_ARM_CORTEX_M
    int is_tq = (params && (params->flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U) ? 1 : 0;
    int is_atq = (is_tq && (params->flags & ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT) != 0U) ? 1 : 0;
    size_t tok_stride = is_atq ? kv_tq_adaptive_stride(head_dim, v_head_dim)
                               : (is_tq ? kv_tq_token_stride(head_dim, v_head_dim)
                                        : kv_token_stride(dt, head_dim, v_head_dim));
#else
    size_t tok_stride = kv_token_stride(dt, head_dim, v_head_dim);
#endif
    size_t head_bytes = (size_t)max_seq * tok_stride;
    size_t layer_bytes = (size_t)n_kv_heads * head_bytes;
    size_t kv_plane = asmie_align_up((size_t)cfg->n_layers * layer_bytes, align);

    size_t total = kv_plane * 2U; /* K + V */
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (!is_tq && dt == ASMIE_DTYPE_I8) {
#else
    if (dt == ASMIE_DTYPE_I8) {
#endif
        size_t scale_elems = (size_t)cfg->n_layers * (size_t)n_kv_heads * (size_t)max_seq;
        size_t scale_bytes = asmie_align_up(scale_elems * sizeof(float), align);
        total += scale_bytes * 2U;
    }

    return total + ssm_bytes;
}

asmie_status_t asmie_kv_init_static(asmie_kv_cache_t *kv,
                                    const asmie_model_config_t *cfg,
                                    const asmie_ctx_params_t *params,
                                    asmie_arena_t *arena) {
    if (!kv || !cfg || !arena) {
        return ASMIE_ERR_INVALID_ARG;
    }

    asmie_fs_memzero(kv, sizeof(*kv));

    asmie_dtype_t dt = (params) ? params->kv_dtype : ASMIE_DTYPE_F32;
#if !ASMIE_ARCH_ARM_CORTEX_M
    int is_tq = (params && (params->flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U) ? 1 : 0;
    if (!is_tq && !kv_dtype_supported(dt)) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    if (is_tq) {
        dt = ASMIE_DTYPE_U8; /* Packed TurboQuant 3-bit stream */
    }
#else
    if (!kv_dtype_supported(dt)) {
        return ASMIE_ERR_UNSUPPORTED;
    }
#endif

    uint32_t max_seq = kv_effective_max_seq(cfg, params);
    uint32_t sink_len = params ? params->kv_sink_len : 0U;
    if (sink_len >= max_seq && sink_len > 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

    uint32_t n_kv_heads, head_dim, v_head_dim;
    kv_effective_dims(cfg, &n_kv_heads, &head_dim, &v_head_dim);

    kv->kv_dtype    = dt;
    kv->n_layers    = cfg->n_layers;
    kv->n_kv_heads  = n_kv_heads;
    kv->head_dim    = head_dim;
    kv->v_head_dim  = v_head_dim;
    kv->max_seq_len = max_seq;
    kv->sink_len    = sink_len;
    kv->seq_len     = 0U;
    kv->ring_head   = sink_len;
    kv->total_seen  = 0U;

    size_t align = (ASMIE_MCU) ? 16U : 64U;

    if (cfg->arch != ASMIE_ARCH_MAMBA && cfg->arch != ASMIE_ARCH_RWKV &&
        cfg->n_layers > 0U && n_kv_heads > 0U && max_seq > 0U) {
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (is_tq && (head_dim > 256U || v_head_dim > 256U)) {
            return ASMIE_ERR_UNSUPPORTED;
        }
        int is_atq = (is_tq && (params->flags & ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT) != 0U) ? 1 : 0;
        size_t tok_stride = is_atq ? kv_tq_adaptive_stride(head_dim, v_head_dim)
                                   : (is_tq ? kv_tq_token_stride(head_dim, v_head_dim)
                                            : kv_token_stride(dt, head_dim, v_head_dim));
#else
        size_t tok_stride = kv_token_stride(dt, head_dim, v_head_dim);
#endif
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (tok_stride == 0U || (size_t)max_seq > (~(size_t)0U) / tok_stride) {
            return ASMIE_ERR_OVERFLOW;
        }
#endif
        kv->token_stride_k = tok_stride;
        kv->token_stride_v = tok_stride;
        kv->head_stride_k  = (size_t)max_seq * tok_stride;
        kv->head_stride_v  = kv->head_stride_k;
#if !ASMIE_ARCH_ARM_CORTEX_M
        if ((size_t)n_kv_heads > (~(size_t)0U) / kv->head_stride_k) {
            return ASMIE_ERR_OVERFLOW;
        }
#endif
        kv->layer_stride_k = (size_t)n_kv_heads * kv->head_stride_k;
        kv->layer_stride_v = kv->layer_stride_k;
#if !ASMIE_ARCH_ARM_CORTEX_M
        if ((size_t)cfg->n_layers > (~(size_t)0U) / kv->layer_stride_k) {
            return ASMIE_ERR_OVERFLOW;
        }
#endif

        size_t total_k = (size_t)cfg->n_layers * kv->layer_stride_k;
        size_t total_v = (size_t)cfg->n_layers * kv->layer_stride_v;

        kv->k_data = asmie_arena_calloc(arena, total_k, align);
        kv->v_data = asmie_arena_calloc(arena, total_v, align);
        if (!kv->k_data || !kv->v_data) {
            return ASMIE_ERR_OOM;
        }

        if (dt == ASMIE_DTYPE_I8) {
            size_t scale_bytes = (size_t)cfg->n_layers * (size_t)n_kv_heads *
                                 (size_t)max_seq * sizeof(float);
            kv->k_scales = (float *)asmie_arena_calloc(arena, scale_bytes, align);
            kv->v_scales = (float *)asmie_arena_calloc(arena, scale_bytes, align);
            if (!kv->k_scales || !kv->v_scales) {
                return ASMIE_ERR_OOM;
            }
        }
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    size_t ssm_bytes = kv_calc_ssm_bytes(cfg);
    if (ssm_bytes > 0U) {
        uint32_t expand     = (cfg->ssm_expand > 0U) ? cfg->ssm_expand : 2U;
        uint32_t d_inner    = cfg->hidden_size * expand;
        uint32_t d_state    = (cfg->ssm_d_state > 0U) ? cfg->ssm_d_state : 16U;
        uint32_t d_conv     = (cfg->ssm_d_conv > 0U) ? cfg->ssm_d_conv : 4U;
        size_t   conv_bytes = (size_t)cfg->n_layers * (size_t)d_inner *
                              (size_t)d_conv * sizeof(float);
        size_t   h_off      = asmie_align_up(conv_bytes, align);
        size_t   h_bytes    = (size_t)cfg->n_layers * (size_t)d_inner *
                              (size_t)d_state * sizeof(float);
        size_t   total_ssm  = h_off + h_bytes;
        uint8_t *ssm_base   = (uint8_t *)asmie_arena_calloc(arena, total_ssm, align);
        if (!ssm_base) {
            return ASMIE_ERR_OOM;
        }
        kv->ssm_conv_state  = (float *)(void *)ssm_base;
        kv->ssm_h_state     = (float *)(void *)(ssm_base + h_off);
        kv->ssm_state_bytes = total_ssm;
    }
#endif

    return ASMIE_OK;
}

void asmie_kv_reset(asmie_kv_cache_t *kv) {
    if (!kv) {
        return;
    }
    kv->seq_len    = 0U;
    kv->ring_head  = kv->sink_len;
    kv->total_seen = 0U;

    if (kv->ssm_conv_state && kv->ssm_state_bytes > 0U) {
        asmie_fs_memzero(kv->ssm_conv_state, kv->ssm_state_bytes);
    }
}

asmie_kv_snapshot_t asmie_kv_snapshot(const asmie_kv_cache_t *kv) {
    asmie_kv_snapshot_t s;
    if (!kv) {
        s.seq_len    = 0U;
        s.ring_head  = 0U;
        s.total_seen = 0U;
        return s;
    }
    s.seq_len    = kv->seq_len;
    s.ring_head  = kv->ring_head;
    s.total_seen = kv->total_seen;
    return s;
}

void asmie_kv_restore(asmie_kv_cache_t *kv, asmie_kv_snapshot_t snap) {
    if (!kv) {
        return;
    }
    kv->seq_len    = snap.seq_len;
    kv->ring_head  = snap.ring_head;
    kv->total_seen = snap.total_seen;
}

asmie_status_t asmie_kv_rollback(asmie_kv_cache_t *kv, uint32_t target_seq_len) {
    if (!kv) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (target_seq_len > kv->max_seq_len) {
        return ASMIE_ERR_BOUNDS;
    }
    if (target_seq_len > kv->seq_len) {
        return ASMIE_ERR_INVALID_ARG;
    }

    /*
     * Linear mode, pre-wrap ring, or rollback into/before the pinned sink region:
     * reset ring_head to sink_len and set logical count directly.
     */
    if (kv->sink_len == 0U ||
        target_seq_len == 0U ||
        target_seq_len < kv->sink_len ||
        (kv->ring_head == kv->sink_len && kv->total_seen <= (uint64_t)kv->max_seq_len)) {
        kv->seq_len    = target_seq_len;
        kv->ring_head  = kv->sink_len;
        kv->total_seen = (uint64_t)target_seq_len;
        return ASMIE_OK;
    }

    /*
     * StreamingLLM wrapped-ring rollback:
     * Discards the newest `delta = kv->seq_len - target_seq_len` entries at the
     * tail of the ring while keeping `kv->ring_head` pinned on the oldest
     * surviving ring entry so chronological attention order remains 100% intact.
     */
    uint32_t delta = kv->seq_len - target_seq_len;
    kv->seq_len    = target_seq_len;
    if (kv->total_seen >= (uint64_t)delta) {
        kv->total_seen -= (uint64_t)delta;
    } else {
        kv->total_seen = (uint64_t)target_seq_len;
    }
    return ASMIE_OK;
}

asmie_status_t asmie_kv_resolve_write_slot(const asmie_kv_cache_t *kv,
                                           uint32_t pos,
                                           uint32_t *phys_slot_out,
                                           uint32_t *new_seq_len_out,
                                           uint32_t *new_ring_head_out) {
    if (!kv || !phys_slot_out || !new_seq_len_out || !new_ring_head_out) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (kv->max_seq_len == 0U) {
        return ASMIE_ERR_BOUNDS;
    }

    if (kv->sink_len == 0U) {
        /* Standard linear KV cache */
        if (pos >= kv->max_seq_len) {
            return ASMIE_ERR_BOUNDS;
        }
        *phys_slot_out     = pos;
        *new_seq_len_out   = pos + 1U;
        *new_ring_head_out = 0U;
        return ASMIE_OK;
    }

    /* StreamingLLM attention-sink + circular ring buffer */
    uint32_t ring_cap = kv->max_seq_len - kv->sink_len;
    if (ring_cap == 0U) {
        return ASMIE_ERR_STATE;
    }

    if (pos < kv->sink_len) {
        /* Filling or rewriting pinned attention-sink region [0, sink_len) */
        *phys_slot_out     = pos;
        *new_seq_len_out   = pos + 1U;
        *new_ring_head_out = kv->sink_len;
        return ASMIE_OK;
    }

    /* Pre-wrap linear overwrite of an earlier position before any eviction */
    if (kv->ring_head == kv->sink_len &&
        kv->total_seen <= (uint64_t)kv->max_seq_len &&
        pos < kv->max_seq_len &&
        pos < kv->seq_len) {
        *phys_slot_out     = pos;
        *new_seq_len_out   = pos + 1U;
        *new_ring_head_out = kv->sink_len;
        return ASMIE_OK;
    }

    uint32_t ring_start = 0U;
    if (kv->ring_head >= kv->sink_len) {
        ring_start = kv->ring_head - kv->sink_len;
        if (ring_start >= ring_cap) {
            ring_start %= ring_cap;
        }
    }

    if (kv->seq_len < kv->max_seq_len) {
        /* Ring has free capacity (initial fill OR refilling after wrapped rollback) */
        uint32_t ring_used = (kv->seq_len > kv->sink_len)
                                 ? (kv->seq_len - kv->sink_len)
                                 : 0U;
        uint32_t write_off = ring_start + ring_used;
        if (write_off >= ring_cap) {
            write_off -= ring_cap;
        }
        *phys_slot_out     = kv->sink_len + write_off;
        *new_seq_len_out   = ((kv->seq_len < kv->sink_len) ? kv->sink_len : kv->seq_len) + 1U;
        *new_ring_head_out = kv->sink_len + ring_start;
        return ASMIE_OK;
    }

    /* Ring is full: evict oldest slot at ring_start and advance ring_head by 1 */
    uint32_t next_start = ring_start + 1U;
    if (next_start >= ring_cap) {
        next_start = 0U;
    }
    *phys_slot_out     = kv->sink_len + ring_start;
    *new_seq_len_out   = kv->max_seq_len;
    *new_ring_head_out = kv->sink_len + next_start;
    return ASMIE_OK;
}

void asmie_kv_commit_slot(asmie_kv_cache_t *kv,
                          uint32_t pos,
                          uint32_t new_seq_len,
                          uint32_t new_ring_head) {
    if (!kv) {
        return;
    }
    kv->seq_len    = new_seq_len;
    kv->ring_head  = new_ring_head;
    kv->total_seen = (uint64_t)pos + 1U;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
/* Freestanding Q4_0 row quantizer for Q4_0 KV cache (supports partial tail blocks!) */
static void kv_quantize_row_q4_0(void *dst_q4, const float *src, uint32_t n) {
    asmie_block_q4_0_t *blks = (asmie_block_q4_0_t *)dst_q4;
    uint32_t nb = (n + 31U) / 32U;
    uint32_t b, j;

    for (b = 0U; b < nb; b++) {
        uint32_t base = b * 32U;
        float    amax = 0.0f;
        float    maxv = 0.0f;
        for (j = 0U; j < 32U; j++) {
            if (base + j < n) {
                float av = asmie_fs_fabsf(src[base + j]);
                if (av > amax) {
                    amax = av;
                    maxv = src[base + j];
                }
            }
        }
        float d  = maxv / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        blks[b].d = asmie_f32_to_f16(d);

        for (j = 0U; j < 16U; j++) {
            int32_t q0 = 8;
            int32_t q1 = 8;
            if (base + j < n) {
                float v0 = src[base + j] * id + 8.5f;
                q0 = (v0 < 0.0f) ? 0 : (int32_t)v0;
                if (q0 > 15) q0 = 15;
            }
            if (base + j + 16U < n) {
                float v1 = src[base + j + 16U] * id + 8.5f;
                q1 = (v1 < 0.0f) ? 0 : (int32_t)v1;
                if (q1 > 15) q1 = 15;
            }
            blks[b].qs[j] = (uint8_t)((uint32_t)q0 | ((uint32_t)q1 << 4));
        }
    }
}
#endif

static void kv_store_vec(asmie_dtype_t dt,
                         const asmie_kops_t *kops,
                         void *dst,
                         float *scale_dst,
                         const float *src,
                         uint32_t dim) {
    switch (dt) {
        case ASMIE_DTYPE_F32:
            asmie_fs_memcpy(dst, src, (size_t)dim * sizeof(float));
            break;
        case ASMIE_DTYPE_I8: {
            float s = 0.0f;
            if (kops && kops->quantize_row_i8) {
                kops->quantize_row_i8((int8_t *)dst, &s, src, (size_t)dim);
            }
            if (scale_dst) {
                *scale_dst = s;
            }
            break;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_DTYPE_F16: {
            asmie_f16_t *out = (asmie_f16_t *)dst;
            uint32_t i;
            for (i = 0U; i < dim; i++) {
                out[i] = asmie_f32_to_f16(src[i]);
            }
            break;
        }
        case ASMIE_DTYPE_Q8_0:
            if (kops && kops->quantize_row_q8_0) {
                uint32_t full = dim & ~31U;
                if (full > 0U) {
                    kops->quantize_row_q8_0(dst, src, (size_t)full);
                }
                if (full < dim) {
                    float pad[32];
                    asmie_fs_memzero(pad, sizeof(pad));
                    asmie_fs_memcpy(pad, src + full, (size_t)(dim - full) * sizeof(float));
                    asmie_block_q8_0_t *blk_tail =
                        (asmie_block_q8_0_t *)dst + (full / 32U);
                    kops->quantize_row_q8_0(blk_tail, pad, 32U);
                }
            }
            break;
        case ASMIE_DTYPE_Q4_0:
            kv_quantize_row_q4_0(dst, src, dim);
            break;
#endif
        default:
            break;
    }
}

asmie_status_t asmie_kv_write_layer(asmie_kv_cache_t *kv,
                                    const asmie_kops_t *kops,
                                    uint32_t layer_idx,
                                    uint32_t phys_slot,
                                    const float *k_vec,
                                    const float *v_vec) {
    if (!kv || !k_vec || !v_vec || !kv->k_data || !kv->v_data) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (layer_idx >= kv->n_layers || phys_slot >= kv->max_seq_len) {
        return ASMIE_ERR_BOUNDS;
    }

    uint32_t h;
    uint8_t *k_layer = (uint8_t *)kv->k_data + (size_t)layer_idx * kv->layer_stride_k;
    uint8_t *v_layer = (uint8_t *)kv->v_data + (size_t)layer_idx * kv->layer_stride_v;

    for (h = 0U; h < kv->n_kv_heads; h++) {
        uint8_t *k_dst = k_layer + (size_t)h * kv->head_stride_k +
                         (size_t)phys_slot * kv->token_stride_k;
        uint8_t *v_dst = v_layer + (size_t)h * kv->head_stride_v +
                         (size_t)phys_slot * kv->token_stride_v;
        float *k_sc = NULL;
        float *v_sc = NULL;
        if (kv->kv_dtype == ASMIE_DTYPE_I8 && kv->k_scales && kv->v_scales) {
            size_t sc_off = ((size_t)layer_idx * (size_t)kv->n_kv_heads + (size_t)h) *
                            (size_t)kv->max_seq_len + (size_t)phys_slot;
            k_sc = &kv->k_scales[sc_off];
            v_sc = &kv->v_scales[sc_off];
        }

        kv_store_vec(kv->kv_dtype, kops, k_dst, k_sc,
                     k_vec + (size_t)h * (size_t)kv->head_dim, kv->head_dim);
        kv_store_vec(kv->kv_dtype, kops, v_dst, v_sc,
                     v_vec + (size_t)h * (size_t)kv->v_head_dim, kv->v_head_dim);
    }

    return ASMIE_OK;
}

void asmie_kv_fill_attn_params(const asmie_kv_cache_t *kv,
                               uint32_t layer_idx,
                               uint32_t kv_head_idx,
                               uint32_t kv_len,
                               uint32_t ring_head_eff,
                               float scale,
                               float softcap,
                               float *scratch,
                               asmie_attn_params_t *out) {
    const uint8_t *k_head = (const uint8_t *)kv->k_data +
                            (size_t)layer_idx * kv->layer_stride_k +
                            (size_t)kv_head_idx * kv->head_stride_k;
    const uint8_t *v_head = (const uint8_t *)kv->v_data +
                            (size_t)layer_idx * kv->layer_stride_v +
                            (size_t)kv_head_idx * kv->head_stride_v;
    const float *k_sc = NULL;
    const float *v_sc = NULL;
    if (kv->kv_dtype == ASMIE_DTYPE_I8 && kv->k_scales && kv->v_scales) {
        size_t sc_base = ((size_t)layer_idx * (size_t)kv->n_kv_heads + (size_t)kv_head_idx) *
                         (size_t)kv->max_seq_len;
        k_sc = &kv->k_scales[sc_base];
        v_sc = &kv->v_scales[sc_base];
    }

    uint32_t ring_cap   = 0U;
    uint32_t ring_start = 0U;
    if (kv->sink_len > 0U && kv->max_seq_len > kv->sink_len) {
        ring_cap = kv->max_seq_len - kv->sink_len;
        if (ring_head_eff >= kv->sink_len) {
            ring_start = (ring_head_eff - kv->sink_len) % ring_cap;
        }
    }

    out->k_cache         = k_head;
    out->v_cache         = v_head;
    out->k_scales        = k_sc;
    out->v_scales        = v_sc;
    out->scratch         = scratch;
    out->kv_len          = kv_len;
    out->head_dim        = kv->head_dim;
    out->v_head_dim      = kv->v_head_dim;
    out->kv_stride_bytes = (uint32_t)kv->token_stride_k;
    out->kv_dtype        = (uint32_t)kv->kv_dtype;
    out->sink_len        = kv->sink_len;
    out->ring_start      = ring_start;
    out->ring_cap        = ring_cap;
    out->scale           = scale;
    out->softcap         = softcap;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
asmie_status_t asmie_kv_write_layer_tq(asmie_kv_cache_t *kv,
                                       uint32_t layer_idx,
                                       uint32_t phys_slot,
                                       uint64_t seed,
                                       const float *k_vec,
                                       const float *v_vec) {
    if (!kv || !k_vec || !v_vec || !kv->k_data || !kv->v_data) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (layer_idx >= kv->n_layers || phys_slot >= kv->max_seq_len) {
        return ASMIE_ERR_BOUNDS;
    }
    uint32_t dk_pad = kv_tq_pad_dim(kv->head_dim);
    uint32_t dv_pad = kv_tq_pad_dim(kv->v_head_dim);
    if (dk_pad > 256U || dv_pad > 256U) {
        return ASMIE_ERR_UNSUPPORTED;
    }

    int is_adaptive = (kv->token_stride_k > kv_tq_token_stride(kv->head_dim, kv->v_head_dim))
                          ? 1 : 0;
    uint32_t tier_bits  = 3U;
    uint32_t tier_flags = 0U;
    if (is_adaptive) {
        uint32_t sink_cut = (kv->sink_len > 0U) ? kv->sink_len : 4U;
        tier_flags = ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL;
        if (phys_slot < sink_cut) {
            tier_bits = 4U; /* Pinned attention sink: highest precision + QJL */
        } else if (kv->seq_len <= 64U || phys_slot + 64U >= kv->seq_len) {
            tier_bits = 4U; /* Recent window: 4-bit + QJL */
        } else {
            tier_bits = 3U; /* Mid/H2O tier: 3-bit + QJL */
        }
    }

    uint64_t seed_k = seed ^ ((uint64_t)layer_idx * UINT64_C(0x9E3779B97F4A7C15));
    uint64_t seed_v = seed_k ^ UINT64_C(0xBF58476D1CE4E5B9);
    uint8_t *k_layer = (uint8_t *)kv->k_data + (size_t)layer_idx * kv->layer_stride_k;
    uint8_t *v_layer = (uint8_t *)kv->v_data + (size_t)layer_idx * kv->layer_stride_v;
    float    rot_buf[256];
    uint32_t h;

    for (h = 0U; h < kv->n_kv_heads; h++) {
        uint8_t *k_dst = k_layer + (size_t)h * kv->head_stride_k +
                         (size_t)phys_slot * kv->token_stride_k;
        uint8_t *v_dst = v_layer + (size_t)h * kv->head_stride_v +
                         (size_t)phys_slot * kv->token_stride_v;

        asmie_fs_memzero(rot_buf, (size_t)dk_pad * sizeof(float));
        asmie_fs_memcpy(rot_buf, k_vec + (size_t)h * (size_t)kv->head_dim,
                        (size_t)kv->head_dim * sizeof(float));
        asmie_status_t st = asmie_fwht_f32(rot_buf, dk_pad, seed_k ^ (uint64_t)h);
        if (st != ASMIE_OK) return st;
        if (is_adaptive) {
            k_dst[0] = (uint8_t)((tier_bits & 0x0FU) |
                                 ((tier_flags != 0U) ? 0x80U : 0x00U));
            st = asmie_turboquant_pack_nbits(k_dst + 1U, rot_buf, dk_pad, tier_bits, tier_flags);
        } else {
            st = asmie_turboquant_pack_3bit(k_dst, rot_buf, dk_pad);
        }
        if (st != ASMIE_OK) return st;

        asmie_fs_memzero(rot_buf, (size_t)dv_pad * sizeof(float));
        asmie_fs_memcpy(rot_buf, v_vec + (size_t)h * (size_t)kv->v_head_dim,
                        (size_t)kv->v_head_dim * sizeof(float));
        st = asmie_fwht_f32(rot_buf, dv_pad, seed_v ^ (uint64_t)h);
        if (st != ASMIE_OK) return st;
        if (is_adaptive) {
            v_dst[0] = (uint8_t)((tier_bits & 0x0FU) |
                                 ((tier_flags != 0U) ? 0x80U : 0x00U));
            st = asmie_turboquant_pack_nbits(v_dst + 1U, rot_buf, dv_pad, tier_bits, tier_flags);
        } else {
            st = asmie_turboquant_pack_3bit(v_dst, rot_buf, dv_pad);
        }
        if (st != ASMIE_OK) return st;
    }
    return ASMIE_OK;
}

static float kv_tq3_dot_with_pair_lut(const float *pair_lut,
                                      const uint8_t *kp,
                                      uint32_t n_groups8) {
    uint16_t nf16 = (uint16_t)((uint16_t)kp[0] | ((uint16_t)kp[1] << 8));
    float    norm = asmie_f16_to_f32(nf16);
    if (!(norm > 0.0f) || !asmie_fs_isfinitef(norm)) {
        return 0.0f;
    }
    const uint8_t *bits = kp + 2U;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    uint32_t g;

    for (g = 0U; g < n_groups8; g++) {
        uint32_t b_off = g * 3U;
        const float *lut_g = pair_lut + ((size_t)g << 8);
        uint32_t w24   = (uint32_t)bits[b_off + 0U]
                       | ((uint32_t)bits[b_off + 1U] << 8)
                       | ((uint32_t)bits[b_off + 2U] << 16);
        acc0 += lut_g[  0U + ((w24 >>  0) & 63U)];
        acc1 += lut_g[ 64U + ((w24 >>  6) & 63U)];
        acc2 += lut_g[128U + ((w24 >> 12) & 63U)];
        acc3 += lut_g[192U + ((w24 >> 18) & 63U)];
    }
    return ((acc0 + acc1) + (acc2 + acc3)) * norm;
}

static void kv_tq3_accum_v_tile(float *o_rot,
                                const uint8_t *const *v_bits_ptrs,
                                const float *ws,
                                uint32_t n_nz,
                                uint32_t dv_pad) {
    uint32_t i = 0U;
    uint32_t g = 0U;

    /* Hold 8 output accumulators in registers across the entire B_c tile! */
    for (; i + 8U <= dv_pad; i += 8U, g++) {
        uint32_t b_off = g * 3U;
        float o0 = o_rot[i + 0U];
        float o1 = o_rot[i + 1U];
        float o2 = o_rot[i + 2U];
        float o3 = o_rot[i + 3U];
        float o4 = o_rot[i + 4U];
        float o5 = o_rot[i + 5U];
        float o6 = o_rot[i + 6U];
        float o7 = o_rot[i + 7U];
        uint32_t j;

        for (j = 0U; j < n_nz; j++) {
            const uint8_t *bp = v_bits_ptrs[j] + b_off;
            float w = ws[j];
            uint32_t w24 = (uint32_t)bp[0]
                         | ((uint32_t)bp[1] << 8)
                         | ((uint32_t)bp[2] << 16);
            const float *p0 = k_kv_tq3_pair[(w24 >>  0) & 63U];
            const float *p1 = k_kv_tq3_pair[(w24 >>  6) & 63U];
            const float *p2 = k_kv_tq3_pair[(w24 >> 12) & 63U];
            const float *p3 = k_kv_tq3_pair[(w24 >> 18) & 63U];
            o0 += w * p0[0];
            o1 += w * p0[1];
            o2 += w * p1[0];
            o3 += w * p1[1];
            o4 += w * p2[0];
            o5 += w * p2[1];
            o6 += w * p3[0];
            o7 += w * p3[1];
        }
        o_rot[i + 0U] = o0;
        o_rot[i + 1U] = o1;
        o_rot[i + 2U] = o2;
        o_rot[i + 3U] = o3;
        o_rot[i + 4U] = o4;
        o_rot[i + 5U] = o5;
        o_rot[i + 6U] = o6;
        o_rot[i + 7U] = o7;
    }

    for (; i < dv_pad; i++) {
        uint32_t bit_pos  = i * 3U;
        uint32_t byte_idx = bit_pos >> 3;
        uint32_t bit_off  = bit_pos & 7U;
        float oi = o_rot[i];
        uint32_t j;
        for (j = 0U; j < n_nz; j++) {
            const uint8_t *bp = v_bits_ptrs[j];
            uint32_t raw = (uint32_t)bp[byte_idx] >> bit_off;
            if (bit_off > 5U) {
                raw |= (uint32_t)bp[byte_idx + 1U] << (8U - bit_off);
            }
            oi += ws[j] * k_kv_tq3_centroids[raw & 7U];
        }
        o_rot[i] = oi;
    }
}

void asmie_kv_attn_head_tq(const asmie_kv_cache_t *kv,
                           uint32_t layer_idx,
                           uint32_t kv_head_idx,
                           uint32_t kv_len,
                           uint32_t ring_head_eff,
                           uint32_t sliding_window,
                           uint64_t seed,
                           float scale,
                           float softcap,
                           const float *q,
                           float *out) {
    if (!kv || !q || !out || kv_len == 0U) {
        return;
    }
    uint32_t dk_pad = kv_tq_pad_dim(kv->head_dim);
    uint32_t dv_pad = kv_tq_pad_dim(kv->v_head_dim);
    if (dk_pad > 256U || dv_pad > 256U) {
        asmie_fs_memzero(out, (size_t)kv->v_head_dim * sizeof(float));
        return;
    }

    uint64_t seed_k = (seed ^ ((uint64_t)layer_idx * UINT64_C(0x9E3779B97F4A7C15))) ^
                      (uint64_t)kv_head_idx;
    uint64_t seed_v = (seed ^ ((uint64_t)layer_idx * UINT64_C(0x9E3779B97F4A7C15)) ^
                       UINT64_C(0xBF58476D1CE4E5B9)) ^
                      (uint64_t)kv_head_idx;

    float q_rot[256];
    float o_rot[256];
    asmie_fs_memzero(q_rot, (size_t)dk_pad * sizeof(float));
    asmie_fs_memcpy(q_rot, q, (size_t)kv->head_dim * sizeof(float));
    (void)asmie_fwht_f32(q_rot, dk_pad, seed_k);
    asmie_fs_memzero(o_rot, (size_t)dv_pad * sizeof(float));

    const uint8_t *k_head = (const uint8_t *)kv->k_data +
                            (size_t)layer_idx * kv->layer_stride_k +
                            (size_t)kv_head_idx * kv->head_stride_k;
    const uint8_t *v_head = (const uint8_t *)kv->v_data +
                            (size_t)layer_idx * kv->layer_stride_v +
                            (size_t)kv_head_idx * kv->head_stride_v;

    uint32_t ring_cap   = 0U;
    uint32_t ring_start = 0U;
    if (kv->sink_len > 0U && kv->max_seq_len > kv->sink_len) {
        ring_cap = kv->max_seq_len - kv->sink_len;
        if (ring_head_eff >= kv->sink_len) {
            ring_start = (ring_head_eff - kv->sink_len) % ring_cap;
        }
    }

    uint32_t t_start = 0U;
    if (sliding_window > 0U && kv_len > sliding_window) {
        t_start = kv_len - sliding_window;
    }

    int is_adaptive = (kv->token_stride_k > kv_tq_token_stride(kv->head_dim, kv->v_head_dim))
                          ? 1 : 0;
    const asmie_kops_t    *kops = NULL;
    const asmie_kops_v5_t *v5   = NULL;
    int                    has_avx2_tq = 0;
#if ASMIE_USE_ASM && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    {
        const kv_accel_cache_t *ac = kv_get_accel_cache();
        kops        = &ac->kops;
        v5          = &ac->v5;
        has_avx2_tq = ac->has_avx2_fma_f16c;
    }
#endif
    ASMIE_UNUSED(has_avx2_tq);

    float inv_sqrt_dk = kv_inv_sqrt_pow2(dk_pad);
    float inv_sqrt_dv = kv_inv_sqrt_pow2(dv_pad);
    float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    /* Pre-build L1-hot 6-bit 2-coordinate query pair LUT when no SIMD dot is active */
    int use_v5_dot = (!is_adaptive && v5 != NULL && v5->turboquant_dot_3bit_simd != NULL) ? 1 : 0;
#if ASMIE_KV_X86_AVX2
    int use_avx2_k = (!is_adaptive && !use_v5_dot && has_avx2_tq &&
                      dk_pad >= 8U && (dk_pad & 7U) == 0U) ? 1 : 0;
    int use_avx2_v = (!is_adaptive && has_avx2_tq &&
                      dv_pad >= 8U && (dv_pad & 7U) == 0U) ? 1 : 0;
#else
    int use_avx2_k = 0;
    int use_avx2_v = 0;
#endif
    int use_pair_lut = (!is_adaptive && !use_v5_dot && !use_avx2_k &&
                        dk_pad >= 8U && dk_pad <= 128U && (dk_pad & 7U) == 0U &&
                        (kv_len - t_start) >= 16U) ? 1 : 0;
    float q_pair_lut[64][64];
    if (use_pair_lut) {
        uint32_t n_pairs = dk_pad >> 1;
        float q_sc = inv_sqrt_dk * scale;
        uint32_t p, c0, c1;
        for (p = 0U; p < n_pairs; p++) {
            float qa = q_rot[p * 2U + 0U] * q_sc;
            float qb = q_rot[p * 2U + 1U] * q_sc;
            float ta[8];
            for (c0 = 0U; c0 < 8U; c0++) {
                ta[c0] = qa * k_kv_tq3_centroids[c0];
            }
            for (c1 = 0U; c1 < 8U; c1++) {
                float tb = qb * k_kv_tq3_centroids[c1];
                float *dst_row = &q_pair_lut[p][c1 << 3];
                for (c0 = 0U; c0 < 8U; c0++) {
                    dst_row[c0] = ta[c0] + tb;
                }
            }
        }
    }

    float max_s = -3.402823466e+38f;
    float sum_e = 0.0f;
    int   have_any = 0;
    uint32_t t0, j;
    const uint32_t chunk_sz = (!is_adaptive && (use_avx2_k || use_avx2_v || use_v5_dot))
                                  ? 2048U : 32U;
    const int is_linear = (kv->sink_len == 0U || ring_cap == 0U) ? 1 : 0;

    /* Chunked online-tiled FlashAttention over compressed TurboQuant KV (zero malloc!) */
    for (t0 = t_start; t0 < kv_len; t0 += chunk_sz) {
        uint32_t tile_n = kv_len - t0;
        if (tile_n > chunk_sz) {
            tile_n = chunk_sz;
        }
        float           scores[2048];
        float           probs[2048];
        uint32_t        phys_arr[2048];
        const uint32_t *phys_ptr = NULL;
        float           m_tile   = -3.402823466e+38f;
        uint32_t        idx_max  = 0U;

        if (!is_linear) {
            for (j = 0U; j < tile_n; j++) {
                uint32_t t = t0 + j;
                phys_arr[j] = (t >= kv->sink_len)
                                  ? (kv->sink_len + ((ring_start + (t - kv->sink_len)) % ring_cap))
                                  : t;
            }
            phys_ptr = phys_arr;
        }

#if ASMIE_KV_X86_AVX2
        if (use_avx2_k) {
            kv_tq3_kdot_chunk_avx2(scores, q_rot,
                                   (phys_ptr == NULL)
                                       ? (k_head + (size_t)t0 * kv->token_stride_k)
                                       : k_head,
                                   kv->token_stride_k,
                                   phys_ptr,
                                   tile_n, dk_pad, scale * inv_sqrt_dk);
            if (softcap > 0.0f) {
                for (j = 0U; j < tile_n; j++) {
                    float s = softcap * asmie_fs_tanhf(scores[j] * inv_softcap);
                    scores[j] = s;
                    if (j == 0U || s > m_tile) {
                        m_tile  = s;
                        idx_max = j;
                    }
                }
            } else if (t0 > t_start || (t0 + tile_n) < kv_len ||
                       tile_n < 4U || kops == NULL || kops->softmax_f32 == NULL) {
                for (j = 0U; j < tile_n; j++) {
                    float s = scores[j];
                    if (j == 0U || s > m_tile) {
                        m_tile  = s;
                        idx_max = j;
                    }
                }
            }
        } else
#endif
        {
            for (j = 0U; j < tile_n; j++) {
                uint32_t phys = (phys_ptr != NULL) ? phys_ptr[j] : (t0 + j);
                const uint8_t *kp = k_head + (size_t)phys * kv->token_stride_k;
                float s;
                if (is_adaptive) {
                    uint8_t  tag  = kp[0];
                    uint32_t bits = (uint32_t)(tag & 0x0FU);
                    uint32_t flg  = ((tag & 0x80U) != 0U)
                                        ? ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL : 0U;
                    float    dot  = 0.0f;
                    if (bits != 2U && bits != 3U && bits != 4U) {
                        bits = 3U;
                    }
                    (void)asmie_turboquant_dot_nbits(&dot, q_rot, kp + 1U, dk_pad, bits, flg);
                    s = dot * scale;
                } else if (use_v5_dot) {
                    float dot = 0.0f;
                    v5->turboquant_dot_3bit_simd(&dot, q_rot, kp, dk_pad);
                    s = dot * scale;
                } else if (use_pair_lut) {
                    s = kv_tq3_dot_with_pair_lut(&q_pair_lut[0][0], kp, dk_pad >> 3);
                } else {
                    s = asmie_turboquant_dot_3bit(q_rot, kp, dk_pad) * scale;
                }
                if (softcap > 0.0f) {
                    s = softcap * asmie_fs_tanhf(s * inv_softcap);
                }
                scores[j] = s;
                if (j == 0U || s > m_tile) {
                    m_tile  = s;
                    idx_max = j;
                }
            }
        }

        const float *w_use = probs;
        float        w_tile[2048];
        if (t0 == t_start && (t0 + tile_n) == kv_len &&
            kops != NULL && kops->softmax_f32 != NULL && tile_n >= 4U) {
            /* Single-chunk fast path: softmax_f32 yields exact final probabilities directly! */
            kops->softmax_f32(probs, scores, (size_t)tile_n);
            sum_e    = 1.0f;
            have_any = 1;
            w_use    = probs;
        } else {
            /* Multi-chunk online softmax rescaling */
            float m_new = (!have_any || m_tile > max_s) ? m_tile : max_s;
            if (have_any && m_new > max_s) {
                float alpha = asmie_fs_expf(max_s - m_new);
                sum_e *= alpha;
                for (j = 0U; j < dv_pad; j++) {
                    o_rot[j] *= alpha;
                }
            }
            have_any = 1;
            if (kops != NULL && kops->softmax_f32 != NULL && tile_n >= 4U) {
                kops->softmax_f32(probs, scores, (size_t)tile_n);
                float p_max  = probs[idx_max];
                float s_tile = (p_max > 0.0f) ? (1.0f / p_max) : 1.0f;
                float beta   = (m_tile == m_new) ? 1.0f : asmie_fs_expf(m_tile - m_new);
                float w_sc   = s_tile * beta;
                sum_e += w_sc;
                for (j = 0U; j < tile_n; j++) {
                    w_tile[j] = probs[j] * w_sc;
                }
            } else {
                for (j = 0U; j < tile_n; j++) {
                    float diff = (scores[j] == m_new) ? 0.0f : (scores[j] - m_new);
                    float w = asmie_fs_expf(diff);
                    w_tile[j] = w;
                    sum_e += w;
                }
            }
            max_s = m_new;
            w_use = w_tile;
        }

        /* Accumulate weighted V chunk */
#if ASMIE_KV_X86_AVX2
        if (use_avx2_v) {
            kv_tq3_vaccum_chunk_avx2(o_rot, w_use,
                                     (phys_ptr == NULL)
                                         ? (v_head + (size_t)t0 * kv->token_stride_v)
                                         : v_head,
                                     kv->token_stride_v,
                                     phys_ptr,
                                     tile_n, dv_pad, inv_sqrt_dv);
        } else
#endif
        if (!is_adaptive) {
            uint32_t j0;
            for (j0 = 0U; j0 < tile_n; j0 += 32U) {
                uint32_t sub_n = tile_n - j0;
                if (sub_n > 32U) {
                    sub_n = 32U;
                }
                const uint8_t *v_bits_ptrs[32];
                float          ws_nz[32];
                uint32_t       n_nz = 0U;
                for (j = 0U; j < sub_n; j++) {
                    float w = w_use[j0 + j];
                    if (w > 0.0f) {
                        uint32_t phys = (phys_ptr != NULL) ? phys_ptr[j0 + j] : (t0 + j0 + j);
                        const uint8_t *vp = v_head + (size_t)phys * kv->token_stride_v;
                        uint16_t nf16 = (uint16_t)((uint16_t)vp[0] | ((uint16_t)vp[1] << 8));
                        float vnorm = asmie_f16_to_f32(nf16);
                        if (vnorm > 0.0f && asmie_fs_isfinitef(vnorm)) {
                            v_bits_ptrs[n_nz] = vp + 2U;
                            ws_nz[n_nz]       = w * vnorm * inv_sqrt_dv;
                            n_nz++;
                        }
                    }
                }
                if (n_nz > 0U) {
                    kv_tq3_accum_v_tile(o_rot, v_bits_ptrs, ws_nz, n_nz, dv_pad);
                }
            }
        } else {
            float v_rot[256];
            for (j = 0U; j < tile_n; j++) {
                float w = w_use[j];
                if (w > 0.0f) {
                    uint32_t phys = (phys_ptr != NULL) ? phys_ptr[j] : (t0 + j);
                    const uint8_t *vp = v_head + (size_t)phys * kv->token_stride_v;
                    uint8_t  tag  = vp[0];
                    uint32_t bits = (uint32_t)(tag & 0x0FU);
                    uint32_t flg  = ((tag & 0x80U) != 0U)
                                        ? ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL : 0U;
                    if (bits != 2U && bits != 3U && bits != 4U) {
                        bits = 3U;
                    }
                    (void)asmie_turboquant_unpack_nbits(v_rot, vp + 1U, dv_pad, bits, flg);
                    if (kops != NULL && kops->vec_fma_scale_f32 != NULL) {
                        kops->vec_fma_scale_f32(o_rot, v_rot, (size_t)dv_pad, w);
                    } else {
                        uint32_t d;
                        for (d = 0U; d < dv_pad; d++) {
                            o_rot[d] += w * v_rot[d];
                        }
                    }
                }
            }
        }
    }

    if (sum_e > 0.0f) {
        float inv_l = 1.0f / sum_e;
        for (j = 0U; j < dv_pad; j++) {
            o_rot[j] *= inv_l;
        }
    }

    /* Orthonormal involution FWHT(FWHT(v, seed_v), seed_v) == v restores unrotated output! */
    (void)asmie_fwht_f32(o_rot, dv_pad, seed_v);
    asmie_fs_memcpy(out, o_rot, (size_t)kv->v_head_dim * sizeof(float));
}
#endif
