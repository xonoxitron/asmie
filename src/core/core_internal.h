/*
 * ASMIE - Assembly Inference Engine
 * core_internal.h - Internal Freestanding Helpers for Core & Runtime Modules
 *
 * Strictly freestanding ISO C99 (zero libc / stdlib / stdio / string / math.h).
 */

#ifndef ASMIE_CORE_INTERNAL_H
#define ASMIE_CORE_INTERNAL_H

#include "asmie/asmie.h"

/* ============================================================================
 * 1. Freestanding Memory & String Primitives
 * ============================================================================ */

ASMIE_INLINE void asmie_fs_memzero(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    size_t   i;
    for (i = 0U; i < n; i++) {
        p[i] = 0U;
    }
}

ASMIE_INLINE void asmie_fs_memcpy(void *dst, const void *src, size_t n) {
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t         i;
    for (i = 0U; i < n; i++) {
        d[i] = s[i];
    }
}

ASMIE_INLINE void asmie_fs_memmove(void *dst, const void *src, size_t n) {
    uint8_t       *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t         i;
    if (d == s || n == 0U) {
        return;
    }
    if (d < s) {
        for (i = 0U; i < n; i++) {
            d[i] = s[i];
        }
    } else {
        for (i = n; i > 0U; i--) {
            d[i - 1U] = s[i - 1U];
        }
    }
}

ASMIE_INLINE int asmie_fs_memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    size_t         i;
    for (i = 0U; i < n; i++) {
        if (pa[i] != pb[i]) {
            return (int)pa[i] - (int)pb[i];
        }
    }
    return 0;
}

ASMIE_INLINE size_t asmie_fs_strlen(const char *s) {
    size_t n = 0U;
    if (!s) {
        return 0U;
    }
    while (s[n] != '\0') {
        n++;
    }
    return n;
}

/* ============================================================================
 * 2. Freestanding IEEE-754 Math Primitives (Zero <math.h>)
 * ============================================================================ */

ASMIE_INLINE float asmie_fs_fabsf(float x) {
    return asmie_bits_to_f32(asmie_f32_to_bits(x) & UINT32_C(0x7FFFFFFF));
}

ASMIE_INLINE int asmie_fs_isnanf(float x) {
    uint32_t u = asmie_f32_to_bits(x);
    return ((u & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000)) &&
           ((u & UINT32_C(0x007FFFFF)) != 0U);
}

ASMIE_INLINE int asmie_fs_isfinitef(float x) {
    return (asmie_f32_to_bits(x) & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000);
}

ASMIE_INLINE float asmie_fs_rsqrtf(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    uint32_t i = UINT32_C(0x5F375A86) - (asmie_f32_to_bits(x) >> 1);
    float    y = asmie_bits_to_f32(i);
    float    hx = 0.5f * x;
    /* 3 Newton-Raphson iterations -> full 24-bit IEEE-754 accuracy (< 1 ULP) */
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

ASMIE_INLINE float asmie_fs_sqrtf(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    float y = x * asmie_fs_rsqrtf(x);
    /* One Heron refinement for <= 0.5 ULP */
    return 0.5f * (y + x / y);
}

/*
 * Degree-6 Cody-Waite Minimax expf (docs/RESEARCH.md Section 5.1).
 * Max error <= 2 ULP over [-87.33654f, +88.37626f].
 */
ASMIE_INLINE float asmie_fs_expf(float x) {
    const float lo     = asmie_bits_to_f32(UINT32_C(0xC2AEAC50)); /* -87.33654f */
    const float hi     = asmie_bits_to_f32(UINT32_C(0x42B0C0A5)); /* +88.37626f */
    const float log2e  = asmie_bits_to_f32(UINT32_C(0x3FB8AA3B)); /* 1.442695022f */
    const float ln2_hi = asmie_bits_to_f32(UINT32_C(0x3F317200)); /* 0.693145752f */
    const float ln2_lo = asmie_bits_to_f32(UINT32_C(0x35BFBE8E)); /* 1.428606765e-6f */
    const float c2     = asmie_bits_to_f32(UINT32_C(0x3F000000));
    const float c3     = asmie_bits_to_f32(UINT32_C(0x3E2AAAAB));
    const float c4     = asmie_bits_to_f32(UINT32_C(0x3D2AAAAB));
    const float c5     = asmie_bits_to_f32(UINT32_C(0x3C088889));
    const float c6     = asmie_bits_to_f32(UINT32_C(0x3AB60B61));

    if (!(x > lo)) {
        return 0.0f;
    }
    if (x >= hi) {
        x = hi;
    }

    float   fx = x * log2e;
    int32_t k  = (fx >= 0.0f) ? (int32_t)(fx + 0.5f) : (int32_t)(fx - 0.5f);
    float   kf = (float)k;
    float   r  = (x - kf * ln2_hi) - kf * ln2_lo;

    float p = c6;
    p = p * r + c5;
    p = p * r + c4;
    p = p * r + c3;
    p = p * r + c2;
    p = p * r + 1.0f;
    p = p * r + 1.0f;

    uint32_t pow2_bits = (uint32_t)(k + 127) << 23;
    return p * asmie_bits_to_f32(pow2_bits);
}

ASMIE_INLINE float asmie_fs_tanhf(float x) {
    if (asmie_fs_isnanf(x)) {
        return 0.0f;
    }
    if (x > 10.0f) {
        return 1.0f;
    }
    if (x < -10.0f) {
        return -1.0f;
    }
    if (x >= 0.0f) {
        float e = asmie_fs_expf(-2.0f * x);
        return (1.0f - e) / (1.0f + e);
    } else {
        float e = asmie_fs_expf(2.0f * x);
        return (e - 1.0f) / (e + 1.0f);
    }
}

ASMIE_INLINE float asmie_fs_logf(float x) {
    if (!(x > 0.0f)) {
        return -88.0f;
    }
    if (!asmie_fs_isfinitef(x)) {
        return 88.0f;
    }
    uint32_t bits = asmie_f32_to_bits(x);
    int32_t  e    = (int32_t)((bits >> 23) & UINT32_C(0xFF)) - 127;
    float    m    = asmie_bits_to_f32((bits & UINT32_C(0x007FFFFF)) | UINT32_C(0x3F800000));
    /* Shift mantissa into [sqrt(0.5), sqrt(2)] for rapid convergence */
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    float t  = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float s  = t * (2.0f + t2 * (0.66666667f + t2 * (0.4f + t2 * (0.28571429f + t2 * 0.22222222f))));
    return s + (float)e * 0.69314718056f;
}

/*
 * Accurate freestanding sin/cos using Cody-Waite quadrant reduction.
 * Uses pure single-precision float on MCU (zero 64-bit soft-double libgcc bloat!)
 * and double precision on hosted CPUs for huge sequence positions (pos > 10^5).
 */
#if ASMIE_MCU
ASMIE_INLINE void asmie_fs_sincosf(float angle, float *sin_out, float *cos_out) {
    const float inv_half_pi = 0.636619772f;
    const float half_pi_hi  = 1.570796251f;    /* 0x3FC90FDA */
    const float half_pi_lo  = 7.549789415e-8f; /* pi/2 - half_pi_hi */

    float   qf = angle * inv_half_pi;
    int32_t q  = (qf >= 0.0f) ? (int32_t)(qf + 0.5f) : (int32_t)(qf - 0.5f);
    float   r  = (angle - (float)q * half_pi_hi) - (float)q * half_pi_lo;
    float   r2 = r * r;

    float s = r * (1.0f + r2 * (-1.66666667e-1f +
                          r2 * ( 8.33333333e-3f +
                          r2 * (-1.98412698e-4f))));
    float c = 1.0f + r2 * (-0.5f +
                     r2 * ( 4.16666667e-2f +
                     r2 * (-1.38888889e-3f)));

    uint32_t quad = (uint32_t)(q & 3);
    if (quad == 0U) {
        *sin_out = s;
        *cos_out = c;
    } else if (quad == 1U) {
        *sin_out = c;
        *cos_out = -s;
    } else if (quad == 2U) {
        *sin_out = -s;
        *cos_out = -c;
    } else {
        *sin_out = -c;
        *cos_out = s;
    }
}
#else
ASMIE_INLINE void asmie_fs_sincosf(double angle, float *sin_out, float *cos_out) {
    const double inv_half_pi = 0.63661977236758134308;
    const double half_pi_hi  = 1.57079632673412561417;
    const double half_pi_lo  = 6.07710050650619224932e-11;

    double  qd = angle * inv_half_pi;
    int64_t q  = (qd >= 0.0) ? (int64_t)(qd + 0.5) : (int64_t)(qd - 0.5);
    double  r  = (angle - (double)q * half_pi_hi) - (double)q * half_pi_lo;
    double  r2 = r * r;

    /* Degree-9 sin(r) and degree-8 cos(r) on [-pi/4, +pi/4] (< 1e-8 error) */
    double s = r * (1.0 + r2 * (-1.6666666666666666e-1 +
                          r2 * ( 8.3333333333333333e-3 +
                          r2 * (-1.9841269841269841e-4 +
                          r2 *   2.7557319223985893e-6))));
    double c = 1.0 + r2 * (-0.5 +
                     r2 * ( 4.1666666666666667e-2 +
                     r2 * (-1.3888888888888889e-3 +
                     r2 *   2.4801587301587302e-5)));

    uint32_t quad = (uint32_t)(q & 3);
    if (quad == 0U) {
        *sin_out = (float)s;
        *cos_out = (float)c;
    } else if (quad == 1U) {
        *sin_out = (float)c;
        *cos_out = (float)(-s);
    } else if (quad == 2U) {
        *sin_out = (float)(-s);
        *cos_out = (float)(-c);
    } else {
        *sin_out = (float)(-c);
        *cos_out = (float)s;
    }
}
#endif

/* ============================================================================
 * 3. Internal KV Cache & SSM State Management (`src/core/kv_cache.c`)
 * ============================================================================ */

typedef struct asmie_kv_snapshot_s {
    uint32_t seq_len;
    uint32_t ring_head;
    uint64_t total_seen;
} asmie_kv_snapshot_t;

size_t         asmie_kv_calc_bytes(const asmie_model_config_t *cfg,
                                   const asmie_ctx_params_t *params,
                                   size_t *ssm_bytes_out);
asmie_status_t asmie_kv_init_static(asmie_kv_cache_t *kv,
                                    const asmie_model_config_t *cfg,
                                    const asmie_ctx_params_t *params,
                                    asmie_arena_t *arena);
void           asmie_kv_reset(asmie_kv_cache_t *kv);
asmie_kv_snapshot_t asmie_kv_snapshot(const asmie_kv_cache_t *kv);
asmie_status_t asmie_kv_rollback(asmie_kv_cache_t *kv, uint32_t target_seq_len);
void           asmie_kv_restore(asmie_kv_cache_t *kv, asmie_kv_snapshot_t snap);

asmie_status_t asmie_kv_resolve_write_slot(const asmie_kv_cache_t *kv,
                                           uint32_t pos,
                                           uint32_t *phys_slot_out,
                                           uint32_t *new_seq_len_out,
                                           uint32_t *new_ring_head_out);
void           asmie_kv_commit_slot(asmie_kv_cache_t *kv,
                                    uint32_t pos,
                                    uint32_t new_seq_len,
                                    uint32_t new_ring_head);
asmie_status_t asmie_kv_write_layer(asmie_kv_cache_t *kv,
                                    const asmie_kops_t *kops,
                                    uint32_t layer_idx,
                                    uint32_t phys_slot,
                                    const float *k_vec,
                                    const float *v_vec);
void           asmie_kv_fill_attn_params(const asmie_kv_cache_t *kv,
                                         uint32_t layer_idx,
                                         uint32_t kv_head_idx,
                                         uint32_t kv_len,
                                         uint32_t ring_head_eff,
                                         float scale,
                                         float softcap,
                                         float *scratch,
                                         asmie_attn_params_t *out);

/* ============================================================================
 * 4. Internal Runtime & Speculative Helpers (`forward.c`, `speculative.c`, `sampler.c`)
 * ============================================================================ */

/* Forward single token through layers [0, n_layers_limit), optionally writing logits */
asmie_status_t asmie_forward_token_range(asmie_ctx_t *ctx,
                                         int32_t token_id,
                                         uint32_t pos,
                                         uint32_t n_layers_limit,
                                         int compute_logits,
                                         float **logits_out);

#if !ASMIE_ARCH_ARM_CORTEX_M
/* Forward a caller-supplied FP32 hidden/embedding vector directly through layers */
asmie_status_t asmie_forward_hidden_range(asmie_ctx_t *ctx,
                                          const float *emb_vec,
                                          uint32_t pos,
                                          uint32_t n_layers_limit,
                                          int compute_logits,
                                          float **logits_out);

/* TurboQuant 3-bit FWHT compressed KV helpers (`kv_cache.c`) */
asmie_status_t asmie_kv_write_layer_tq(asmie_kv_cache_t *kv,
                                       uint32_t layer_idx,
                                       uint32_t phys_slot,
                                       uint64_t seed,
                                       const float *k_vec,
                                       const float *v_vec);

void           asmie_kv_attn_head_tq(const asmie_kv_cache_t *kv,
                                     uint32_t layer_idx,
                                     uint32_t kv_head_idx,
                                     uint32_t kv_len,
                                     uint32_t ring_head_eff,
                                     uint32_t sliding_window,
                                     uint64_t seed,
                                     float scale,
                                     float softcap,
                                     const float *q,
                                     float *out);

/* Retrieve internal external draft-model context if configured (else NULL) */
asmie_ctx_t *asmie_ctx_get_draft(const asmie_ctx_t *ctx);
#endif

/* Record a token in speculative N-gram rolling history */
void asmie_spec_record_token(asmie_spec_state_t *spec, int32_t token_id);

/* Record a token in sampler repetition window */
void asmie_sampler_record_token(asmie_sampler_state_t *st, int32_t token_id);

/*
 * Apply sampler penalties/temperature/min-p/top-k/top-p to `logits[0..V-1]`
 * in-place so `logits[i]` becomes the exact sampling probability p(i) summing to 1.0f.
 */
void asmie_sampler_build_probs(const asmie_sampler_state_t *st,
                               float *logits,
                               uint32_t vocab_size,
                               asmie_arena_t *scratch);

/* Draw uniform float in [0, 1) from sampler PRNG */
float asmie_sampler_rand_f32(asmie_sampler_state_t *st);

/* Sample a token ID from a normalized probability array `probs[0..V-1]` */
int32_t asmie_sampler_draw_from_probs(asmie_sampler_state_t *st,
                                      const float *probs,
                                      uint32_t vocab_size);

#if !ASMIE_ARCH_ARM_CORTEX_M
/* Fast O(1)-amortized detokenization helper for grammar vocab scans (`tokenizer.c`) */
int            asmie_tok_is_gpt2_encoded(const asmie_tokenizer_t *tok);
asmie_status_t asmie_detokenize_with_hint(const asmie_tokenizer_t *tok,
                                          int32_t token_id,
                                          int is_gpt2_encoded,
                                          char *out_buf, size_t out_cap,
                                          size_t *out_len);

/* Returns 1 if grammar reached a terminal complete state with no non-stop extensions */
int            asmie_grammar_is_terminal(const asmie_grammar_t *g);
#endif

#endif /* ASMIE_CORE_INTERNAL_H */
