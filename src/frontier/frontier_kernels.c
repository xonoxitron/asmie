/*
 * ASMIE - Assembly Inference Engine
 * src/frontier/frontier_kernels.c - 2026 Frontier SIMD & Portable Kernels
 *
 * Strictly freestanding ISO C99 (zero <math.h>, zero <stdlib.h>, zero malloc).
 * Implements all 11 ASMIE_0.4 frontier kernel symbols with cached lock-free
 * runtime ISA dispatch to AVX2/FMA (x86_64), NEON (AArch64), and v0.5.0
 * extended assembly microkernels (v5->turboquant_dot_3bit_simd, v5->gemv_mxfp4_q8_0):
 *   - asmie_fwht_f32 (single-pass precomputed sign masks + O(1) pow2 inv_sqrt)
 *   - asmie_turboquant_packed_bytes / pack_3bit / dot_3bit / unpack_3bit
 *   - asmie_quantize_row_mxfp4 / dequantize_row_mxfp4
 *   - asmie_vec_dot_mxfp4_f32 / gemv_mxfp4_f32
 *   - asmie_deltanet_step_f32 (fused SIMD SiLU output gate)
 *   - asmie_frontier_backend_name
 */

#include "asmie/asmie_frontier.h"

#if !ASMIE_ARCH_ARM_CORTEX_M
#  include "../accel/accel_internal.h"
#endif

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
 * 2. TSan-Clean Lock-Free Runtime ISA & v5 Dispatch Cache (Zero CPUID/call)
 * ============================================================================ */

#if !ASMIE_ARCH_ARM_CORTEX_M && ASMIE_USE_ASM && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
typedef struct fr_accel_cache_s {
    uint64_t        isa;
    asmie_kops_t    kops;
    asmie_kops_v5_t v5;
} fr_accel_cache_t;

static const fr_accel_cache_t *fr_get_accel_cache(void) {
    static fr_accel_cache_t s_cache;
    static uint32_t         s_state = 0U; /* 0=uninit, 1=initing, 2=ready */
    uint32_t st = __atomic_load_n(&s_state, __ATOMIC_ACQUIRE);

    if (ASMIE_LIKELY(st == 2U)) {
        return &s_cache;
    }
    for (;;) {
        uint32_t expected = 0U;
        if (__atomic_compare_exchange_n(&s_state, &expected, 1U, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            uint64_t isa = asmie_cpu_detect_isa() | ASMIE_ISA_PORTABLE;
            asmie_kops_v5_t v5_port;
            s_cache.isa = isa;
            asmie_kernels_init(&s_cache.kops, 0U);
            asmie_kops_v5_init(&v5_port, ASMIE_ISA_PORTABLE);
            asmie_kops_v5_init(&s_cache.v5, isa);
            /* Only keep v5 pointers that were overridden by a real hardware ASM kernel */
            if (s_cache.v5.gemv_mxfp4_q8_0 == v5_port.gemv_mxfp4_q8_0) {
                s_cache.v5.gemv_mxfp4_q8_0 = NULL;
            }
            if (s_cache.v5.turboquant_dot_3bit_simd == v5_port.turboquant_dot_3bit_simd) {
                s_cache.v5.turboquant_dot_3bit_simd = NULL;
            }
            __atomic_store_n(&s_state, 2U, __ATOMIC_RELEASE);
            return &s_cache;
        }
        while (__atomic_load_n(&s_state, __ATOMIC_ACQUIRE) == 1U) {
            /* brief spin until initializing thread publishes s_state = 2 */
        }
        if (__atomic_load_n(&s_state, __ATOMIC_ACQUIRE) == 2U) {
            return &s_cache;
        }
    }
}
#endif

#if ASMIE_USE_ASM && ASMIE_ARCH_X86_64
static int fr_have_avx2_fma(void) {
#  if !ASMIE_ARCH_ARM_CORTEX_M && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    uint64_t isa = fr_get_accel_cache()->isa;
#  else
    uint64_t isa = asmie_cpu_detect_isa();
#  endif
    uint64_t req = ASMIE_ISA_X86_AVX2 | ASMIE_ISA_X86_FMA;
    return (isa & req) == req;
}
#elif ASMIE_USE_ASM && ASMIE_ARCH_AARCH64
static int fr_have_neon(void) {
#  if !ASMIE_ARCH_ARM_CORTEX_M && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    uint64_t isa = fr_get_accel_cache()->isa;
#  else
    uint64_t isa = asmie_cpu_detect_isa();
#  endif
    return (isa & ASMIE_ISA_ARM64_NEON) != UINT64_C(0);
}
#endif

/* ============================================================================
 * 3. Self-Contained Freestanding Math Helpers (Zero libc / libm)
 * ============================================================================ */

static float fr_fabsf(float x) {
    return asmie_bits_to_f32(asmie_f32_to_bits(x) & UINT32_C(0x7FFFFFFF));
}

static int fr_is_pos_finite(float x) {
    return (x > 0.0f) &&
           ((asmie_f32_to_bits(x) & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000));
}

/* Exact IEEE-754 1/sqrt(2^k) bits for k = 0..31 (< 0.5 ULP, 1-cycle lookup!) */
static const uint32_t k_inv_sqrt_pow2_bits[32] = {
    UINT32_C(0x3F800000), UINT32_C(0x3F3504F3), UINT32_C(0x3F000000), UINT32_C(0x3EB504F3),
    UINT32_C(0x3E800000), UINT32_C(0x3E3504F3), UINT32_C(0x3E000000), UINT32_C(0x3DB504F3),
    UINT32_C(0x3D800000), UINT32_C(0x3D3504F3), UINT32_C(0x3D000000), UINT32_C(0x3CB504F3),
    UINT32_C(0x3C800000), UINT32_C(0x3C3504F3), UINT32_C(0x3C000000), UINT32_C(0x3BB504F3),
    UINT32_C(0x3B800000), UINT32_C(0x3B3504F3), UINT32_C(0x3B000000), UINT32_C(0x3AB504F3),
    UINT32_C(0x3A800000), UINT32_C(0x3A3504F3), UINT32_C(0x3A000000), UINT32_C(0x39B504F3),
    UINT32_C(0x39800000), UINT32_C(0x393504F3), UINT32_C(0x39000000), UINT32_C(0x38B504F3),
    UINT32_C(0x38800000), UINT32_C(0x383504F3), UINT32_C(0x38000000), UINT32_C(0x37B504F3)
};

static uint32_t fr_inv_sqrt_pow2_bits(uint32_t n) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    unsigned k = (unsigned)__builtin_ctz(n);
    return k_inv_sqrt_pow2_bits[k & 31U];
#else
    uint32_t k = 0U;
    uint32_t t = n;
    while (t > 1U) {
        t >>= 1U;
        k++;
    }
    return k_inv_sqrt_pow2_bits[k & 31U];
#endif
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

/* ============================================================================
 * 4. Orthonormal Randomized Fast Walsh-Hadamard Transform (FWHT)
 * ============================================================================ */

static uint32_t fr_splitmix_sign_bit(uint64_t z) {
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    z ^= (z >> 31);
    return ((uint32_t)(z >> 32)) & UINT32_C(0x80000000);
}

#if !ASMIE_ARCH_ARM_CORTEX_M && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
/* 16-slot lock-free write-once FWHT Rademacher sign cache (0 B on Cortex-M,
 * 0 malloc, TSan-clean immutable publication: state 0 -> 1 -> 2 forever). */
typedef struct fr_fwht_sign_slot_s {
    uint32_t state;
    uint32_t n;
    uint64_t seed;
    float    signs[256];
    float    signed_inv[256];
} fr_fwht_sign_slot_t;

static const fr_fwht_sign_slot_t *fr_fwht_sign_cache_get(uint32_t n, uint64_t seed,
                                                         uint32_t inv_bits) {
    static fr_fwht_sign_slot_t s_slots[32];
    const uint64_t k_inc = UINT64_C(0x9E3779B97F4A7C15);
    uint64_t h = seed ^ (seed >> 32) ^ ((uint64_t)n * UINT64_C(0x517CC1B727220A95));
    uint32_t base_idx = (uint32_t)((h * UINT64_C(0x9E3779B97F4A7C15)) >> 59) & 31U;
    uint32_t probe;

    for (probe = 0U; probe < 4U; ++probe) {
        fr_fwht_sign_slot_t *sl = &s_slots[(base_idx + probe) & 31U];
        uint32_t st = __atomic_load_n(&sl->state, __ATOMIC_ACQUIRE);
        if (ASMIE_LIKELY(st == 2U)) {
            if (sl->seed == seed && sl->n == n) {
                return sl;
            }
            continue;
        }
        if (st == 0U) {
            uint32_t expected = 0U;
            if (__atomic_compare_exchange_n(&sl->state, &expected, 1U, 0,
                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                uint64_t s = seed + k_inc;
                uint32_t i;
                sl->n    = n;
                sl->seed = seed;
                for (i = 0U; i < n; ++i) {
                    uint32_t m = fr_splitmix_sign_bit(s);
                    s += k_inc;
                    sl->signs[i]      = asmie_bits_to_f32(UINT32_C(0x3F800000) ^ m);
                    sl->signed_inv[i] = asmie_bits_to_f32(inv_bits ^ m);
                }
                __atomic_store_n(&sl->state, 2U, __ATOMIC_RELEASE);
                return sl;
            }
        }
    }
    return NULL;
}
#endif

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
    const uint64_t k_inc = UINT64_C(0x9E3779B97F4A7C15);
    uint32_t inv_bits;
    float    inv_sqrt_n;
    float    signed_inv[256];
    uint32_t sign_pack[64];
    const float *cached_sinv = NULL;
    uint32_t i;

    if (x == NULL || n == 0U || (n & (n - 1U)) != 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (n == 1U) {
        return ASMIE_OK;
    }

    inv_bits   = fr_inv_sqrt_pow2_bits(n);
    inv_sqrt_n = asmie_bits_to_f32(inv_bits);

    /* Pass 1: Inner Rademacher sign flips D (lock-free cached for n <= 256!) */
    if (seed != UINT64_C(0)) {
        if (n <= 256U) {
#if !ASMIE_ARCH_ARM_CORTEX_M && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
            const fr_fwht_sign_slot_t *sl = fr_fwht_sign_cache_get(n, seed, inv_bits);
            if (ASMIE_LIKELY(sl != NULL)) {
                const float *sg = sl->signs;
                cached_sinv = sl->signed_inv;
                if (n >= 4U) {
                    for (i = 0U; i < n; i += 4U) {
                        x[i + 0U] *= sg[i + 0U];
                        x[i + 1U] *= sg[i + 1U];
                        x[i + 2U] *= sg[i + 2U];
                        x[i + 3U] *= sg[i + 3U];
                    }
                } else {
                    for (i = 0U; i < n; ++i) {
                        x[i] *= sg[i];
                    }
                }
            } else
#endif
            {
                uint64_t s = seed + k_inc;
                if (n >= 4U) {
                    for (i = 0U; i < n; i += 4U) {
                        uint32_t m0 = fr_splitmix_sign_bit(s);
                        uint32_t m1 = fr_splitmix_sign_bit(s + k_inc);
                        uint32_t m2 = fr_splitmix_sign_bit(s + k_inc * UINT64_C(2));
                        uint32_t m3 = fr_splitmix_sign_bit(s + k_inc * UINT64_C(3));
                        s += k_inc * UINT64_C(4);
                        x[i + 0U] = asmie_bits_to_f32(asmie_f32_to_bits(x[i + 0U]) ^ m0);
                        x[i + 1U] = asmie_bits_to_f32(asmie_f32_to_bits(x[i + 1U]) ^ m1);
                        x[i + 2U] = asmie_bits_to_f32(asmie_f32_to_bits(x[i + 2U]) ^ m2);
                        x[i + 3U] = asmie_bits_to_f32(asmie_f32_to_bits(x[i + 3U]) ^ m3);
                        signed_inv[i + 0U] = asmie_bits_to_f32(inv_bits ^ m0);
                        signed_inv[i + 1U] = asmie_bits_to_f32(inv_bits ^ m1);
                        signed_inv[i + 2U] = asmie_bits_to_f32(inv_bits ^ m2);
                        signed_inv[i + 3U] = asmie_bits_to_f32(inv_bits ^ m3);
                    }
                } else {
                    for (i = 0U; i < n; ++i) {
                        uint32_t m = fr_splitmix_sign_bit(s);
                        s += k_inc;
                        x[i]          = asmie_bits_to_f32(asmie_f32_to_bits(x[i]) ^ m);
                        signed_inv[i] = asmie_bits_to_f32(inv_bits ^ m);
                    }
                }
                cached_sinv = signed_inv;
            }
        } else if (n <= 2048U) {
            uint64_t s = seed + k_inc;
            uint32_t w;
            for (w = 0U; w < (n >> 5); ++w) {
                uint32_t word = 0U;
                uint32_t b;
                uint32_t base = w << 5;
                for (b = 0U; b < 32U; ++b) {
                    uint32_t m = fr_splitmix_sign_bit(s);
                    s += k_inc;
                    x[base + b] = asmie_bits_to_f32(asmie_f32_to_bits(x[base + b]) ^ m);
                    word |= (m >> 31) << b;
                }
                sign_pack[w] = word;
            }
        } else {
            uint64_t s = seed + k_inc;
            for (i = 0U; i < n; ++i) {
                uint32_t m = fr_splitmix_sign_bit(s);
                s += k_inc;
                x[i] = asmie_bits_to_f32(asmie_f32_to_bits(x[i]) ^ m);
            }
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

    /* Pass 2: Orthonormal 1/sqrt(n) scaling + symmetric outer D -> exact involution */
    if (seed != UINT64_C(0)) {
        if (n <= 256U && cached_sinv != NULL) {
            if (n >= 4U) {
                for (i = 0U; i < n; i += 4U) {
                    x[i + 0U] *= cached_sinv[i + 0U];
                    x[i + 1U] *= cached_sinv[i + 1U];
                    x[i + 2U] *= cached_sinv[i + 2U];
                    x[i + 3U] *= cached_sinv[i + 3U];
                }
            } else {
                for (i = 0U; i < n; ++i) {
                    x[i] *= cached_sinv[i];
                }
            }
        } else if (n <= 2048U) {
            float pos_inv = inv_sqrt_n;
            float neg_inv = -inv_sqrt_n;
            uint32_t w;
            for (w = 0U; w < (n >> 5); ++w) {
                uint32_t word = sign_pack[w];
                uint32_t base = w << 5;
                uint32_t b;
                for (b = 0U; b < 32U; ++b) {
                    x[base + b] *= ((word >> b) & 1U) ? neg_inv : pos_inv;
                }
            }
        } else {
            uint64_t s = seed + k_inc;
            for (i = 0U; i < n; ++i) {
                uint32_t m = fr_splitmix_sign_bit(s);
                float    v = x[i] * inv_sqrt_n;
                s += k_inc;
                x[i] = asmie_bits_to_f32(asmie_f32_to_bits(v) ^ m);
            }
        }
    } else {
        if (n >= 4U) {
            for (i = 0U; i < n; i += 4U) {
                x[i + 0U] *= inv_sqrt_n;
                x[i + 1U] *= inv_sqrt_n;
                x[i + 2U] *= inv_sqrt_n;
                x[i + 3U] *= inv_sqrt_n;
            }
        } else {
            for (i = 0U; i < n; ++i) {
                x[i] *= inv_sqrt_n;
            }
        }
    }

    return ASMIE_OK;
}

/* ============================================================================
 * 5. TurboQuant 3-Bit Lloyd-Max KV Compression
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
    uint32_t i, b_off;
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
    norm_eff = asmie_f16_to_f32(norm_f16);
    if (!fr_is_pos_finite(norm_eff)) {
        for (i = 0U; i < code_bytes; ++i) {
            bits[i] = 0U;
        }
        return ASMIE_OK;
    }

    inv_sigma = fr_sqrtf((float)d) / norm_eff;

    /* Fast path: pack 8 coordinates into 3 exact bytes per iteration */
    i = 0U;
    b_off = 0U;
    for (; i + 8U <= d; i += 8U, b_off += 3U) {
        float z0 = src_rotated[i + 0U] * inv_sigma;
        float z1 = src_rotated[i + 1U] * inv_sigma;
        float z2 = src_rotated[i + 2U] * inv_sigma;
        float z3 = src_rotated[i + 3U] * inv_sigma;
        float z4 = src_rotated[i + 4U] * inv_sigma;
        float z5 = src_rotated[i + 5U] * inv_sigma;
        float z6 = src_rotated[i + 6U] * inv_sigma;
        float z7 = src_rotated[i + 7U] * inv_sigma;
        uint32_t c0 = (z0 == z0) ? fr_tq3_quantize_scalar(z0) : 4U;
        uint32_t c1 = (z1 == z1) ? fr_tq3_quantize_scalar(z1) : 4U;
        uint32_t c2 = (z2 == z2) ? fr_tq3_quantize_scalar(z2) : 4U;
        uint32_t c3 = (z3 == z3) ? fr_tq3_quantize_scalar(z3) : 4U;
        uint32_t c4 = (z4 == z4) ? fr_tq3_quantize_scalar(z4) : 4U;
        uint32_t c5 = (z5 == z5) ? fr_tq3_quantize_scalar(z5) : 4U;
        uint32_t c6 = (z6 == z6) ? fr_tq3_quantize_scalar(z6) : 4U;
        uint32_t c7 = (z7 == z7) ? fr_tq3_quantize_scalar(z7) : 4U;
        uint32_t w24 = c0 | (c1 << 3) | (c2 << 6) | (c3 << 9) |
                       (c4 << 12) | (c5 << 15) | (c6 << 18) | (c7 << 21);
        bits[b_off + 0U] = (uint8_t)(w24 & 0xFFU);
        bits[b_off + 1U] = (uint8_t)((w24 >> 8) & 0xFFU);
        bits[b_off + 2U] = (uint8_t)((w24 >> 16) & 0xFFU);
    }

    if (i < d) {
        uint32_t zidx;
        for (zidx = b_off; zidx < code_bytes; ++zidx) {
            bits[zidx] = 0U;
        }
        for (; i < d; ++i) {
            float z = src_rotated[i] * inv_sigma;
            uint32_t code = (z == z) ? fr_tq3_quantize_scalar(z) : 4U;
            uint32_t bit_pos  = i * 3U;
            uint32_t byte_idx = bit_pos >> 3;
            uint32_t bit_off  = bit_pos & 7U;
            bits[byte_idx] = (uint8_t)(bits[byte_idx] | ((code << bit_off) & 0xFFU));
            if (bit_off > 5U) {
                bits[byte_idx + 1U] =
                    (uint8_t)(bits[byte_idx + 1U] | (code >> (8U - bit_off)));
            }
        }
    }

    return ASMIE_OK;
}

float asmie_turboquant_dot_3bit(const float *q_rotated,
                                const uint8_t *k_packed,
                                uint32_t d) {
    asmie_f16_t norm_f16;
    float norm_eff;
    float inv_sqrt_d;
    float sigma;
    const uint8_t *bits;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    uint32_t i = 0U;
    uint32_t b_off = 0U;

    if (q_rotated == NULL || k_packed == NULL || d == 0U) {
        return 0.0f;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M && ASMIE_USE_ASM && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    {
        const fr_accel_cache_t *ac = fr_get_accel_cache();
        if (ac->v5.turboquant_dot_3bit_simd != NULL) {
            float res = 0.0f;
            ac->v5.turboquant_dot_3bit_simd(&res, q_rotated, k_packed, d);
            return res;
        }
    }
#endif

    norm_f16 = (asmie_f16_t)((uint16_t)k_packed[0] | ((uint16_t)k_packed[1] << 8));
    norm_eff = asmie_f16_to_f32(norm_f16);
    if (!fr_is_pos_finite(norm_eff)) {
        return 0.0f;
    }

    inv_sqrt_d = ((d & (d - 1U)) == 0U)
                     ? asmie_bits_to_f32(fr_inv_sqrt_pow2_bits(d))
                     : fr_rsqrtf((float)d);
    sigma = norm_eff * inv_sqrt_d;
    bits  = k_packed + 2U;

    /* Fast path: 8 coordinates = 24 bits = 3 exact bytes, 4-way independent FMA chains */
    for (; i + 8U <= d; i += 8U, b_off += 3U) {
        uint32_t w24 = (uint32_t)bits[b_off + 0U]
                     | ((uint32_t)bits[b_off + 1U] << 8)
                     | ((uint32_t)bits[b_off + 2U] << 16);
        acc0 += q_rotated[i + 0U] * k_tq3_centroids[(w24 >>  0) & 7U];
        acc1 += q_rotated[i + 1U] * k_tq3_centroids[(w24 >>  3) & 7U];
        acc2 += q_rotated[i + 2U] * k_tq3_centroids[(w24 >>  6) & 7U];
        acc3 += q_rotated[i + 3U] * k_tq3_centroids[(w24 >>  9) & 7U];
        acc0 += q_rotated[i + 4U] * k_tq3_centroids[(w24 >> 12) & 7U];
        acc1 += q_rotated[i + 5U] * k_tq3_centroids[(w24 >> 15) & 7U];
        acc2 += q_rotated[i + 6U] * k_tq3_centroids[(w24 >> 18) & 7U];
        acc3 += q_rotated[i + 7U] * k_tq3_centroids[(w24 >> 21) & 7U];
    }

    acc0 = (acc0 + acc1) + (acc2 + acc3);

    for (; i < d; ++i) {
        uint32_t bit_pos  = i * 3U;
        uint32_t byte_idx = bit_pos >> 3;
        uint32_t bit_off  = bit_pos & 7U;
        uint32_t raw      = (uint32_t)bits[byte_idx] >> bit_off;
        if (bit_off > 5U) {
            raw |= (uint32_t)bits[byte_idx + 1U] << (8U - bit_off);
        }
        acc0 += q_rotated[i] * k_tq3_centroids[raw & 7U];
    }

    return acc0 * sigma;
}

asmie_status_t asmie_turboquant_unpack_3bit(float *dst_rotated,
                                            const uint8_t *src_packed,
                                            uint32_t d) {
    asmie_f16_t norm_f16;
    float norm_eff;
    float inv_sqrt_d;
    float sigma;
    float c_sc[8];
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

    inv_sqrt_d = ((d & (d - 1U)) == 0U)
                     ? asmie_bits_to_f32(fr_inv_sqrt_pow2_bits(d))
                     : fr_rsqrtf((float)d);
    sigma = norm_eff * inv_sqrt_d;
    for (i = 0U; i < 8U; ++i) {
        c_sc[i] = k_tq3_centroids[i] * sigma;
    }

    bits = src_packed + 2U;
    i = 0U;
    for (; i + 8U <= d; i += 8U, b_off += 3U) {
        uint32_t w24 = (uint32_t)bits[b_off + 0U]
                     | ((uint32_t)bits[b_off + 1U] << 8)
                     | ((uint32_t)bits[b_off + 2U] << 16);
        dst_rotated[i + 0U] = c_sc[(w24 >>  0) & 7U];
        dst_rotated[i + 1U] = c_sc[(w24 >>  3) & 7U];
        dst_rotated[i + 2U] = c_sc[(w24 >>  6) & 7U];
        dst_rotated[i + 3U] = c_sc[(w24 >>  9) & 7U];
        dst_rotated[i + 4U] = c_sc[(w24 >> 12) & 7U];
        dst_rotated[i + 5U] = c_sc[(w24 >> 15) & 7U];
        dst_rotated[i + 6U] = c_sc[(w24 >> 18) & 7U];
        dst_rotated[i + 7U] = c_sc[(w24 >> 21) & 7U];
    }

    for (; i < d; ++i) {
        uint32_t bit_pos  = i * 3U;
        uint32_t byte_idx = bit_pos >> 3;
        uint32_t bit_off  = bit_pos & 7U;
        uint32_t raw      = (uint32_t)bits[byte_idx] >> bit_off;
        if (bit_off > 5U) {
            raw |= (uint32_t)bits[byte_idx + 1U] << (8U - bit_off);
        }
        dst_rotated[i] = c_sc[raw & 7U];
    }

    return ASMIE_OK;
}

/* ============================================================================
 * 6. OCP MXFP4 (E8M0 + E2M1) Quantization, Dequantization, VecDot & GEMV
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
#if !ASMIE_ARCH_ARM_CORTEX_M && ASMIE_USE_ASM && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
        /* Wire fast integer MXFP4 x Q8_0 GEMV for large LLM shapes (m>=64, k>=512)
         * when v5->gemv_mxfp4_q8_0 is available; small shapes stay exact FP32. */
        if (m >= 64U && k >= 512U && k <= 16384U) {
            const fr_accel_cache_t *ac = fr_get_accel_cache();
            if (ac->v5.gemv_mxfp4_q8_0 != NULL && ac->kops.quantize_row_q8_0 != NULL) {
                asmie_block_q8_0_t x_q8[512];
                ac->kops.quantize_row_q8_0(x_q8, x, k);
                ac->v5.gemv_mxfp4_q8_0(y, w_mxfp4, x_q8, m, k);
                return;
            }
        }
#endif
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
 * 7. Gated DeltaNet Linear-Time Recurrent Attention Step (Fused SiLU Gate)
 * ============================================================================ */

#define ASMIE_DELTANET_TILE_V 16U

static void fr_deltanet_step_portable(float *out, float *state,
                                      const float *q, const float *k, const float *v,
                                      const float *gate,
                                      float alpha, float beta,
                                      uint32_t d_k, uint32_t d_v) {
    uint32_t j0;

    /* Column-tiled register accumulation with fused SiLU output gate */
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

        if (gate != NULL) {
            for (c = 0U; c < jn; ++c) {
                out[j0 + c] = acc_y[c] * fr_siluf(gate[j0 + c]);
            }
        } else {
            for (c = 0U; c < jn; ++c) {
                out[j0 + c] = acc_y[c];
            }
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
    if (out == NULL || state == NULL || q == NULL || k == NULL || v == NULL ||
        d_k == 0U || d_v == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

#if ASMIE_USE_ASM && ASMIE_ARCH_X86_64
    if (fr_have_avx2_fma()) {
        asmie_deltanet_step_f32_avx2(out, state, q, k, v, alpha, beta, d_k, d_v);
        if (gate != NULL) {
#  if !ASMIE_ARCH_ARM_CORTEX_M && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
            const fr_accel_cache_t *ac = fr_get_accel_cache();
            if (ac->kops.swiglu_f32 != NULL) {
                /* SIMD AVX2 fused out[j] = silu(gate[j]) * out[j] (in-place safe!) */
                ac->kops.swiglu_f32(out, gate, out, (size_t)d_v);
            } else
#  endif
            {
                uint32_t j;
                for (j = 0U; j < d_v; ++j) {
                    out[j] *= fr_siluf(gate[j]);
                }
            }
        }
        return ASMIE_OK;
    }
#elif ASMIE_USE_ASM && ASMIE_ARCH_AARCH64
    if (fr_have_neon()) {
        asmie_deltanet_step_f32_neon(out, state, q, k, v, alpha, beta, d_k, d_v);
        if (gate != NULL) {
#  if !ASMIE_ARCH_ARM_CORTEX_M && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
            const fr_accel_cache_t *ac = fr_get_accel_cache();
            if (ac->kops.swiglu_f32 != NULL) {
                /* SIMD NEON fused out[j] = silu(gate[j]) * out[j] (in-place safe!) */
                ac->kops.swiglu_f32(out, gate, out, (size_t)d_v);
            } else
#  endif
            {
                uint32_t j;
                for (j = 0U; j < d_v; ++j) {
                    out[j] *= fr_siluf(gate[j]);
                }
            }
        }
        return ASMIE_OK;
    }
#endif

    fr_deltanet_step_portable(out, state, q, k, v, gate, alpha, beta, d_k, d_v);
    return ASMIE_OK;
}

/* ============================================================================
 * 8. Active Frontier SIMD Backend Query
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
