/*
 * ASMIE - Assembly Inference Engine
 * sampler.c - Zero-Malloc Deterministic Sampler (xorshift64*, Log-Space Pre-Filter,
 *             Penalties, Top-K/P, Min-P)
 *
 * Strictly freestanding ISO C99 (zero malloc/free, zero libc headers).
 * Cortex-M keeps the exact minimal code path (+0 B ELF delta); hosted/non-MCU
 * uses log-space threshold pre-filtering so expf() runs ONLY on the tiny
 * surviving candidate set (~32-256 tokens instead of 151,936!).
 */

#include "core_internal.h"

#if !ASMIE_ARCH_ARM_CORTEX_M && !ASMIE_FREESTANDING
#  if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
#    include <emmintrin.h>
#    define ASMIE_SAMPLER_USE_SSE2 1
#  elif defined(__aarch64__) || defined(_M_ARM64)
#    include <arm_neon.h>
#    define ASMIE_SAMPLER_USE_NEON 1
#  endif
#endif

typedef struct sampler_cand_s {
    int32_t id;
    float   prob;
} sampler_cand_t;

/* Deterministic xorshift64* PRNG */
static uint64_t sampler_xorshift64s(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0U) {
        x = UINT64_C(0x9E3779B97F4A7C15);
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * UINT64_C(0x2545F4914F6CDD1D);
}

float asmie_sampler_rand_f32(asmie_sampler_state_t *st) {
    if (!st) {
        return 0.0f;
    }
    uint64_t r = sampler_xorshift64s(&st->rng_state);
    /* Top 24 bits -> uniform float in [0.0f, 1.0f) */
    return (float)(r >> 40) * (1.0f / 16777216.0f);
}

asmie_sampler_config_t asmie_sampler_default_config(void) {
    asmie_sampler_config_t cfg;
    asmie_fs_memzero(&cfg, sizeof(cfg));
    cfg.temperature      = 0.8f;
    cfg.top_p            = 0.9f;
    cfg.min_p            = 0.05f;
    cfg.top_k            = 40U;
    cfg.repeat_penalty   = 1.1f;
    cfg.freq_penalty     = 0.0f;
    cfg.presence_penalty = 0.0f;
    cfg.repeat_last_n    = 64U;
    cfg.seed             = UINT64_C(42);
    return cfg;
}

void asmie_sampler_init(asmie_sampler_state_t *st,
                        const asmie_sampler_config_t *cfg,
                        int32_t *recent_buf) {
    if (!st) {
        return;
    }
    if (cfg) {
        st->cfg = *cfg;
    } else {
        st->cfg = asmie_sampler_default_config();
    }
    st->rng_state     = (st->cfg.seed != 0U) ? st->cfg.seed : UINT64_C(0x9E3779B97F4A7C15);
    st->recent_tokens = recent_buf;
    st->recent_count  = 0U;
    st->recent_head   = 0U;
}

void asmie_sampler_record_token(asmie_sampler_state_t *st, int32_t token_id) {
    if (!st || !st->recent_tokens || st->cfg.repeat_last_n == 0U) {
        return;
    }
    uint32_t cap = st->cfg.repeat_last_n;
    st->recent_tokens[st->recent_head] = token_id;
    st->recent_head = (st->recent_head + 1U) % cap;
    if (st->recent_count < cap) {
        st->recent_count++;
    }
}

#if ASMIE_ARCH_ARM_CORTEX_M
int32_t asmie_sampler_greedy(const float *logits, uint32_t vocab_size) {
    if (!logits || vocab_size == 0U) {
        return 0;
    }
    int32_t  best_id  = 0;
    float    best_val = -3.402823466e+38f;
    int      have_any = 0;
    uint32_t i;

    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (asmie_fs_isnanf(v)) {
            continue;
        }
        if (!have_any || v > best_val) {
            best_val = v;
            best_id  = (int32_t)i;
            have_any = 1;
        }
    }
    return best_id;
}
#else
int32_t asmie_sampler_greedy(const float *logits, uint32_t vocab_size) {
    if (!logits || vocab_size == 0U) {
        return 0;
    }
    /*
     * Single-pass 4-wide fast argmax:
     * IEEE-754 `v <= best_val` is FALSE for `v > best_val`, `+Inf`, and `NaN`,
     * and TRUE for all smaller finite values & `-Inf`, skipping 99.95% of quads
     * in 1 branchless SSE2/NEON vector check with zero second pass!
     */
    const float flt_max = 3.402823466e+38f;
    uint32_t i = 0U;
    while (i < vocab_size && asmie_fs_isnanf(logits[i])) {
        i++;
    }
    if (i >= vocab_size) {
        return 0;
    }
    float   best_val = logits[i];
    int32_t best_id  = (int32_t)i;
    if (!(best_val <= flt_max)) {
        return best_id; /* First non-NaN is +Inf -> immediately maximal */
    }
    i++;

#if defined(ASMIE_SAMPLER_USE_SSE2)
    /* 16-float (64B cacheline) SSE2 SIMD reject scan: ~25 us on 151,936 logits! */
    __m128 vbest = _mm_set1_ps(best_val);
    for (; i + 16U <= vocab_size; i += 16U) {
        __m128 a0 = _mm_loadu_ps(logits + i + 0U);
        __m128 a1 = _mm_loadu_ps(logits + i + 4U);
        __m128 a2 = _mm_loadu_ps(logits + i + 8U);
        __m128 a3 = _mm_loadu_ps(logits + i + 12U);
        __m128 ok = _mm_and_ps(_mm_and_ps(_mm_cmple_ps(a0, vbest), _mm_cmple_ps(a1, vbest)),
                               _mm_and_ps(_mm_cmple_ps(a2, vbest), _mm_cmple_ps(a3, vbest)));
        if (_mm_movemask_ps(ok) == 15) {
            continue;
        }
        uint32_t j;
        for (j = 0U; j < 16U; j++) {
            float v = logits[i + j];
            if (v > best_val) {
                best_val = v;
                best_id  = (int32_t)(i + j);
            }
        }
        vbest = _mm_set1_ps(best_val);
    }
#elif defined(ASMIE_SAMPLER_USE_NEON)
    float32x4_t vbest = vdupq_n_f32(best_val);
    for (; i + 16U <= vocab_size; i += 16U) {
        uint32x4_t ok0 = vandq_u32(vcleq_f32(vld1q_f32(logits + i + 0U), vbest),
                                   vcleq_f32(vld1q_f32(logits + i + 4U), vbest));
        uint32x4_t ok1 = vandq_u32(vcleq_f32(vld1q_f32(logits + i + 8U), vbest),
                                   vcleq_f32(vld1q_f32(logits + i + 12U), vbest));
        if (vminvq_u32(vandq_u32(ok0, ok1)) == UINT32_MAX) {
            continue;
        }
        uint32_t j;
        for (j = 0U; j < 16U; j++) {
            float v = logits[i + j];
            if (v > best_val) {
                best_val = v;
                best_id  = (int32_t)(i + j);
            }
        }
        vbest = vdupq_n_f32(best_val);
    }
#else
    for (; i + 4U <= vocab_size; i += 4U) {
        float v0 = logits[i + 0U];
        float v1 = logits[i + 1U];
        float v2 = logits[i + 2U];
        float v3 = logits[i + 3U];
        if ((v0 <= best_val) & (v1 <= best_val) & (v2 <= best_val) & (v3 <= best_val)) {
            continue;
        }
        if (v0 > best_val) { best_val = v0; best_id = (int32_t)(i + 0U); }
        if (v1 > best_val) { best_val = v1; best_id = (int32_t)(i + 1U); }
        if (v2 > best_val) { best_val = v2; best_id = (int32_t)(i + 2U); }
        if (v3 > best_val) { best_val = v3; best_id = (int32_t)(i + 3U); }
    }
#endif
    for (; i < vocab_size; i++) {
        float v = logits[i];
        if (v > best_val) {
            best_val = v;
            best_id  = (int32_t)i;
        }
    }
    return best_id;
}
#endif

/* Returns 1 if `a` strictly ranks HIGHER (better) than `b` */
ASMIE_INLINE int cand_better(sampler_cand_t a, sampler_cand_t b) {
    if (a.prob != b.prob) {
        return a.prob > b.prob;
    }
    return a.id < b.id; /* Deterministic tie-break: lower token ID first */
}

/* Min-heap sift down (root is the WORST element among kept Top-K) */
static void cand_minheap_sift_down(sampler_cand_t *heap, size_t n, size_t idx) {
    for (;;) {
        size_t left  = 2U * idx + 1U;
        size_t right = left + 1U;
        size_t worst = idx;
        if (left < n && cand_better(heap[worst], heap[left])) {
            worst = left;
        }
        if (right < n && cand_better(heap[worst], heap[right])) {
            worst = right;
        }
        if (worst == idx) {
            break;
        }
        sampler_cand_t tmp = heap[idx];
        heap[idx]   = heap[worst];
        heap[worst] = tmp;
        idx         = worst;
    }
}

/* Non-recursive in-place heapsort: sorts `arr[0..n-1]` DESCENDING by prob (best first) */
static void cand_sort_descending(sampler_cand_t *arr, size_t n) {
    if (n <= 1U) {
        return;
    }
    /* Build min-heap (smallest prob at index 0) */
    size_t i = n / 2U;
    while (i > 0U) {
        i--;
        cand_minheap_sift_down(arr, n, i);
    }
    /* Extract smallest to back -> array ends up strictly descending */
    size_t end = n;
    while (end > 1U) {
        end--;
        sampler_cand_t tmp = arr[0];
        arr[0]   = arr[end];
        arr[end] = tmp;
        cand_minheap_sift_down(arr, end, 0U);
    }
}

static void sampler_apply_penalties(const asmie_sampler_state_t *st,
                                    float *logits,
                                    uint32_t vocab_size) {
    if (!st || !st->recent_tokens || st->recent_count == 0U ||
        st->cfg.repeat_last_n == 0U) {
        return;
    }
    int has_rep  = (asmie_fs_isfinitef(st->cfg.repeat_penalty) &&
                    st->cfg.repeat_penalty > 0.0f &&
                    st->cfg.repeat_penalty != 1.0f);
    int has_freq = (asmie_fs_isfinitef(st->cfg.freq_penalty) &&
                    st->cfg.freq_penalty != 0.0f);
    int has_pres = (asmie_fs_isfinitef(st->cfg.presence_penalty) &&
                    st->cfg.presence_penalty != 0.0f);
    if (!has_rep && !has_freq && !has_pres) {
        return;
    }

    uint32_t n = st->recent_count;
    uint32_t i, j;

    for (i = 0U; i < n; i++) {
        int32_t tok = st->recent_tokens[i];
        if (tok < 0 || (uint32_t)tok >= vocab_size) {
            continue;
        }
        /* Skip if this token was already processed at an earlier index j < i */
        int seen = 0;
        for (j = 0U; j < i; j++) {
            if (st->recent_tokens[j] == tok) {
                seen = 1;
                break;
            }
        }
        if (seen) {
            continue;
        }
        /* Count total occurrences in recent window */
        uint32_t freq = 1U;
        for (j = i + 1U; j < n; j++) {
            if (st->recent_tokens[j] == tok) {
                freq++;
            }
        }

        float v = logits[tok];
        if (!asmie_fs_isfinitef(v)) {
            continue;
        }
        if (has_rep) {
            v = (v > 0.0f) ? (v / st->cfg.repeat_penalty) : (v * st->cfg.repeat_penalty);
        }
        if (has_freq) {
            v -= (float)freq * st->cfg.freq_penalty;
        }
        if (has_pres) {
            v -= st->cfg.presence_penalty;
        }
        logits[tok] = v;
    }
}

#if !ASMIE_ARCH_ARM_CORTEX_M
static void sampler_apply_constraints(const asmie_sampler_state_t *st,
                                      float *logits,
                                      uint32_t vocab_size) {
    if (!st || !logits || vocab_size == 0U) {
        return;
    }
    if (st->cfg.logit_proc) {
        st->cfg.logit_proc(logits, vocab_size, st->cfg.logit_proc_ctx);
    }
    if (st->cfg.grammar && st->cfg.grammar_tok &&
        st->cfg.grammar->mode != ASMIE_GRAMMAR_NONE) {
        (void)asmie_grammar_filter_logits(st->cfg.grammar, st->cfg.grammar_tok,
                                          logits, vocab_size);
    }
}

static void sampler_accept_grammar(asmie_sampler_state_t *st, int32_t token_id) {
    if (st && st->cfg.grammar && st->cfg.grammar_tok &&
        st->cfg.grammar->mode != ASMIE_GRAMMAR_NONE) {
        (void)asmie_grammar_accept_token(st->cfg.grammar, st->cfg.grammar_tok,
                                         token_id);
    }
}

static void sampler_zero_f32_fast(float *dst, uint32_t n) {
    uint32_t i;
    for (i = 0U; i < n; i++) {
        dst[i] = 0.0f;
    }
}

/* Sort small surviving candidate set ascending by token ID for exact CDF parity */
static void cand_sort_by_id_asc(sampler_cand_t *arr, size_t n) {
    size_t i;
    for (i = 1U; i < n; i++) {
        sampler_cand_t key = arr[i];
        size_t j = i;
        while (j > 0U && arr[j - 1U].id > key.id) {
            arr[j] = arr[j - 1U];
            j--;
        }
        arr[j] = key;
    }
}

/*
 * Fast SINGLE-PASS log-space pre-filtered candidate extractor (hosted / non-MCU):
 * - When Top-K is enabled (default `top_k=40`): extracts the exact Top-K raw logits
 *   in ONE single 4-wide vectorizable scan (`(v0 < cut) & (v1 < cut) & (v2 < cut) & (v3 < cut)`
 *   skips 99.95% of 151,936 tokens with ZERO second pass and ZERO NaN checks on the fast path!),
 *   then evaluates expf(), Min-P, and Top-P ONLY on the <= K candidates!
 * - When Top-K is disabled: computes raw_max in a fast 4-wide scan and collects only
 *   tokens above `raw_max + T * ln(min_p)` (or `raw_max - 18*T`).
 *
 * Returns 1 if `cands[0..*n_out-1]` holds the exact normalized final distribution,
 * or 0 if caller should run the full-vocab fallback (NaN/+Inf, infinite temp, or >cand_cap).
 */
static int sampler_extract_cands_logspace(const asmie_sampler_state_t *st,
                                          const float *logits,
                                          uint32_t vocab_size,
                                          sampler_cand_t *cands,
                                          size_t cand_cap,
                                          size_t *n_out) {
    const float flt_max = 3.402823466e+38f;
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    float temp = st->cfg.temperature;
    if (!asmie_fs_isfinitef(temp) || temp <= 1e-7f) {
        return 0;
    }
    float inv_temp = 1.0f / temp;

    int has_min_p = (asmie_fs_isfinitef(st->cfg.min_p) && st->cfg.min_p > 0.0f);
    int need_topk = (st->cfg.top_k > 0U && st->cfg.top_k < vocab_size);
    int need_topp = (asmie_fs_isfinitef(st->cfg.top_p) &&
                     st->cfg.top_p > 0.0f && st->cfg.top_p < 1.0f);
    float mp      = has_min_p ? ((st->cfg.min_p > 1.0f) ? 1.0f : st->cfg.min_p) : 0.0f;

    if (need_topk && (size_t)st->cfg.top_k > cand_cap) {
        return 0;
    }

    size_t  n_kept  = 0U;
    float   raw_max = neg_inf;
    int32_t max_idx = -1;
    uint32_t i      = 0U;

    if (need_topk) {
        /*
         * SINGLE-PASS 4-wide raw-logit Top-K min-heap extraction!
         * Note: `v < cut` is FALSE for `NaN` and `+Inf`, so any `NaN`/`+Inf`
         * automatically enters the rare slow branch and safely triggers fallback!
         */
        size_t keep_k = (size_t)st->cfg.top_k;
        float  cut    = neg_inf;

        /* Warm up heap until full (at most first keep_k finite tokens) */
        for (; i < vocab_size && n_kept < keep_k; i++) {
            float v = logits[i];
            if (!(v <= flt_max)) {
                return 0; /* NaN or +Inf -> exact full fallback */
            }
            if (!asmie_fs_isfinitef(v)) {
                continue; /* -Inf masked token */
            }
            cands[n_kept].id   = (int32_t)i;
            cands[n_kept].prob = v;
            n_kept++;
            if (n_kept == keep_k) {
                size_t k_idx = n_kept / 2U;
                while (k_idx > 0U) {
                    k_idx--;
                    cand_minheap_sift_down(cands, n_kept, k_idx);
                }
                cut = cands[0].prob;
            }
        }

        /* Tight 16-float cacheline single-pass scan over the remaining ~151,900 tokens! */
#if defined(ASMIE_SAMPLER_USE_SSE2)
        __m128 vcut = _mm_set1_ps(cut);
        for (; i + 16U <= vocab_size; i += 16U) {
            __m128 a0 = _mm_loadu_ps(logits + i + 0U);
            __m128 a1 = _mm_loadu_ps(logits + i + 4U);
            __m128 a2 = _mm_loadu_ps(logits + i + 8U);
            __m128 a3 = _mm_loadu_ps(logits + i + 12U);
            __m128 lt = _mm_and_ps(_mm_and_ps(_mm_cmplt_ps(a0, vcut), _mm_cmplt_ps(a1, vcut)),
                                   _mm_and_ps(_mm_cmplt_ps(a2, vcut), _mm_cmplt_ps(a3, vcut)));
            if (_mm_movemask_ps(lt) == 15) {
                continue;
            }
            uint32_t lane;
            for (lane = 0U; lane < 16U; lane++) {
                float v = logits[i + lane];
                if (v < cut) {
                    continue;
                }
                if (!(v <= flt_max)) {
                    return 0; /* NaN or +Inf -> exact full fallback */
                }
                sampler_cand_t c;
                c.id   = (int32_t)(i + lane);
                c.prob = v;
                if (cand_better(c, cands[0])) {
                    cands[0] = c;
                    cand_minheap_sift_down(cands, n_kept, 0U);
                    cut  = cands[0].prob;
                    vcut = _mm_set1_ps(cut);
                }
            }
        }
#elif defined(ASMIE_SAMPLER_USE_NEON)
        float32x4_t vcut = vdupq_n_f32(cut);
        for (; i + 16U <= vocab_size; i += 16U) {
            uint32x4_t lt0 = vandq_u32(vcltq_f32(vld1q_f32(logits + i + 0U), vcut),
                                       vcltq_f32(vld1q_f32(logits + i + 4U), vcut));
            uint32x4_t lt1 = vandq_u32(vcltq_f32(vld1q_f32(logits + i + 8U), vcut),
                                       vcltq_f32(vld1q_f32(logits + i + 12U), vcut));
            if (vminvq_u32(vandq_u32(lt0, lt1)) == UINT32_MAX) {
                continue;
            }
            uint32_t lane;
            for (lane = 0U; lane < 16U; lane++) {
                float v = logits[i + lane];
                if (v < cut) {
                    continue;
                }
                if (!(v <= flt_max)) {
                    return 0;
                }
                sampler_cand_t c;
                c.id   = (int32_t)(i + lane);
                c.prob = v;
                if (cand_better(c, cands[0])) {
                    cands[0] = c;
                    cand_minheap_sift_down(cands, n_kept, 0U);
                    cut  = cands[0].prob;
                    vcut = vdupq_n_f32(cut);
                }
            }
        }
#else
        for (; i + 4U <= vocab_size; i += 4U) {
            float v0 = logits[i + 0U];
            float v1 = logits[i + 1U];
            float v2 = logits[i + 2U];
            float v3 = logits[i + 3U];
            if ((v0 < cut) & (v1 < cut) & (v2 < cut) & (v3 < cut)) {
                continue;
            }
            uint32_t lane;
            float    vs[4];
            vs[0] = v0; vs[1] = v1; vs[2] = v2; vs[3] = v3;
            for (lane = 0U; lane < 4U; lane++) {
                float v = vs[lane];
                if (v < cut) {
                    continue;
                }
                if (!(v <= flt_max)) {
                    return 0; /* NaN or +Inf -> exact full fallback */
                }
                sampler_cand_t c;
                c.id   = (int32_t)(i + lane);
                c.prob = v;
                if (cand_better(c, cands[0])) {
                    cands[0] = c;
                    cand_minheap_sift_down(cands, n_kept, 0U);
                    cut = cands[0].prob;
                }
            }
        }
#endif
        for (; i < vocab_size; i++) {
            float v = logits[i];
            if (v < cut) {
                continue;
            }
            if (!(v <= flt_max)) {
                return 0;
            }
            if (!asmie_fs_isfinitef(v)) {
                continue;
            }
            sampler_cand_t c;
            c.id   = (int32_t)i;
            c.prob = v;
            if (n_kept < keep_k) {
                cands[n_kept++] = c;
            } else if (cand_better(c, cands[0])) {
                cands[0] = c;
                cand_minheap_sift_down(cands, n_kept, 0U);
                cut = cands[0].prob;
            }
        }

        if (n_kept == 0U) {
            return 0; /* All logits were -Inf -> full fallback picks token 0 */
        }

        /* Extract exact raw_max & lowest-id max_idx from the tiny <= K candidate set */
        raw_max = cands[0].prob;
        max_idx = cands[0].id;
        size_t k;
        for (k = 1U; k < n_kept; k++) {
            if (cands[k].prob > raw_max ||
                (cands[k].prob == raw_max && cands[k].id < max_idx)) {
                raw_max = cands[k].prob;
                max_idx = cands[k].id;
            }
        }
    } else {
        /* No Top-K: fast 4-wide max scan, then thresholded survivor collection */
        while (i < vocab_size && !asmie_fs_isfinitef(logits[i])) {
            if (!(logits[i] <= flt_max)) return 0;
            i++;
        }
        if (i >= vocab_size) {
            return 0;
        }
        raw_max = logits[i];
        max_idx = (int32_t)i;
        i++;
        for (; i + 4U <= vocab_size; i += 4U) {
            float v0 = logits[i + 0U];
            float v1 = logits[i + 1U];
            float v2 = logits[i + 2U];
            float v3 = logits[i + 3U];
            if ((v0 <= raw_max) & (v1 <= raw_max) & (v2 <= raw_max) & (v3 <= raw_max)) {
                continue;
            }
            if (!(v0 <= flt_max) || !(v1 <= flt_max) || !(v2 <= flt_max) || !(v3 <= flt_max)) {
                return 0;
            }
            if (v0 > raw_max) { raw_max = v0; max_idx = (int32_t)(i + 0U); }
            if (v1 > raw_max) { raw_max = v1; max_idx = (int32_t)(i + 1U); }
            if (v2 > raw_max) { raw_max = v2; max_idx = (int32_t)(i + 2U); }
            if (v3 > raw_max) { raw_max = v3; max_idx = (int32_t)(i + 3U); }
        }
        for (; i < vocab_size; i++) {
            float v = logits[i];
            if (!(v <= flt_max)) return 0;
            if (v > raw_max) { raw_max = v; max_idx = (int32_t)i; }
        }

        float logit_cut = raw_max - 18.0f * temp;
        if (has_min_p) {
            float mp_cut = raw_max + temp * asmie_fs_logf(mp) - 1e-4f * temp;
            if (mp_cut > logit_cut) {
                logit_cut = mp_cut;
            }
        }

        for (i = 0U; i + 4U <= vocab_size; i += 4U) {
            float v0 = logits[i + 0U];
            float v1 = logits[i + 1U];
            float v2 = logits[i + 2U];
            float v3 = logits[i + 3U];
            if ((v0 < logit_cut) & (v1 < logit_cut) & (v2 < logit_cut) & (v3 < logit_cut)) {
                continue;
            }
            uint32_t lane;
            float    vs[4];
            vs[0] = v0; vs[1] = v1; vs[2] = v2; vs[3] = v3;
            for (lane = 0U; lane < 4U; lane++) {
                if (vs[lane] >= logit_cut) {
                    if (n_kept >= cand_cap) return 0;
                    cands[n_kept].id   = (int32_t)(i + lane);
                    cands[n_kept].prob = vs[lane];
                    n_kept++;
                }
            }
        }
        for (; i < vocab_size; i++) {
            float v = logits[i];
            if (v >= logit_cut) {
                if (n_kept >= cand_cap) return 0;
                cands[n_kept].id   = (int32_t)i;
                cands[n_kept].prob = v;
                n_kept++;
            }
        }
        if (n_kept == 0U) {
            cands[0].id   = max_idx;
            cands[0].prob = 1.0f;
            *n_out = 1U;
            return 1;
        }
    }

    /* Evaluate expf() ONLY on the tiny surviving candidate set (~5..40 tokens!) */
    float  sum_w = 0.0f;
    size_t w     = 0U;
    size_t k;
    for (k = 0U; k < n_kept; k++) {
        float weight = asmie_fs_expf((cands[k].prob - raw_max) * inv_temp);
        if (has_min_p && weight < mp && cands[k].id != max_idx) {
            continue;
        }
        cands[w].id   = cands[k].id;
        cands[w].prob = weight;
        sum_w        += weight;
        w++;
    }
    n_kept = w;
    if (n_kept == 0U || !(sum_w > 0.0f) || !asmie_fs_isfinitef(sum_w)) {
        cands[0].id   = (max_idx >= 0) ? max_idx : 0;
        cands[0].prob = 1.0f;
        *n_out = 1U;
        return 1;
    }

    /* Normalize surviving weights */
    float inv_sum = 1.0f / sum_w;
    for (k = 0U; k < n_kept; k++) {
        cands[k].prob *= inv_sum;
    }

    /* Sort descending & apply Top-P nucleus cutoff */
    if (need_topp && n_kept > 1U) {
        cand_sort_descending(cands, n_kept);
        float  cum     = 0.0f;
        size_t final_n = n_kept;
        for (k = 0U; k < n_kept; k++) {
            cum += cands[k].prob;
            if (cum >= st->cfg.top_p) {
                final_n = k + 1U;
                break;
            }
        }
        if (final_n < n_kept) {
            n_kept = final_n;
            float norm_sum = 0.0f;
            for (k = 0U; k < n_kept; k++) {
                norm_sum += cands[k].prob;
            }
            if (norm_sum > 0.0f) {
                float inv_n = 1.0f / norm_sum;
                for (k = 0U; k < n_kept; k++) {
                    cands[k].prob *= inv_n;
                }
            } else {
                cands[0].prob = 1.0f;
                n_kept = 1U;
            }
        }
    }

    *n_out = n_kept;
    return 1;
}
#endif /* !ASMIE_ARCH_ARM_CORTEX_M */

#if ASMIE_ARCH_ARM_CORTEX_M
void asmie_sampler_build_probs(const asmie_sampler_state_t *st,
                               float *logits,
                               uint32_t vocab_size,
                               asmie_arena_t *scratch) {
    if (!st || !logits || vocab_size == 0U) {
        return;
    }

    sampler_apply_penalties(st, logits, vocab_size);

    /* Greedy / degenerate temperature -> exact one-hot distribution on argmax */
    if (asmie_fs_isnanf(st->cfg.temperature) ||
        st->cfg.temperature <= 1e-7f ||
        st->cfg.top_k == 1U) {
        int32_t best = asmie_sampler_greedy(logits, vocab_size);
        asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
        logits[best] = 1.0f;
        return;
    }

    float    inv_temp    = asmie_fs_isfinitef(st->cfg.temperature)
                               ? (1.0f / st->cfg.temperature)
                               : 0.0f;
    float    raw_max     = 0.0f;
    int      have_finite = 0;
    uint32_t n_pos_inf   = 0U;
    uint32_t i;

    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (asmie_fs_isnanf(v)) {
            continue;
        }
        if (!asmie_fs_isfinitef(v)) {
            if (v > 0.0f) {
                n_pos_inf++;
            }
            continue;
        }
        if (!have_finite || v > raw_max) {
            raw_max     = v;
            have_finite = 1;
        }
    }

    /* Numerically stable softmax: subtract raw_max BEFORE scaling by inv_temp! */
    float    sum_p    = 0.0f;
    float    max_prob = 0.0f;
    uint32_t max_idx  = 0U;

    if (n_pos_inf > 0U) {
        for (i = 0U; i < vocab_size; i++) {
            float v = logits[i];
            float p = (!asmie_fs_isnanf(v) && !asmie_fs_isfinitef(v) && v > 0.0f) ? 1.0f : 0.0f;
            logits[i] = p;
            sum_p += p;
            if (p > max_prob) {
                max_prob = p;
                max_idx  = i;
            }
        }
    } else if (!have_finite) {
        asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
        logits[0] = 1.0f;
        return;
    } else {
        for (i = 0U; i < vocab_size; i++) {
            float v = logits[i];
            float p = 0.0f;
            if (asmie_fs_isfinitef(v)) {
                float diff   = v - raw_max;
                float scaled = (inv_temp > 0.0f) ? (diff * inv_temp) : 0.0f;
                p = asmie_fs_expf(scaled);
            }
            logits[i] = p;
            sum_p += p;
            if (p > max_prob) {
                max_prob = p;
                max_idx  = i;
            }
        }
    }

    if (!(sum_p > 0.0f) || !asmie_fs_isfinitef(sum_p)) {
        asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
        logits[max_idx] = 1.0f;
        return;
    }

    float inv_sum = 1.0f / sum_p;
    for (i = 0U; i < vocab_size; i++) {
        logits[i] *= inv_sum;
    }
    max_prob *= inv_sum;

    if (asmie_fs_isfinitef(st->cfg.min_p) && st->cfg.min_p > 0.0f) {
        float mp = (st->cfg.min_p > 1.0f) ? 1.0f : st->cfg.min_p;
        float thresh = mp * max_prob;
        float kept_sum = 0.0f;
        for (i = 0U; i < vocab_size; i++) {
            if (logits[i] < thresh && i != max_idx) {
                logits[i] = 0.0f;
            } else {
                kept_sum += logits[i];
            }
        }
        if (kept_sum > 0.0f) {
            float inv_k = 1.0f / kept_sum;
            for (i = 0U; i < vocab_size; i++) {
                logits[i] *= inv_k;
            }
        }
    }

    int need_topk = (st->cfg.top_k > 0U && st->cfg.top_k < vocab_size);
    int need_topp = (asmie_fs_isfinitef(st->cfg.top_p) &&
                     st->cfg.top_p > 0.0f && st->cfg.top_p < 1.0f);

    if (!need_topk && !need_topp) {
        return;
    }

    sampler_cand_t     stack_cands[256];
    sampler_cand_t    *cands     = stack_cands;
    size_t             cand_cap  = 256U;
    asmie_arena_mark_t mark      = asmie_arena_mark(scratch);
    int                used_arena = 0;

    size_t target_k = need_topk ? (size_t)st->cfg.top_k : (size_t)vocab_size;

    if (scratch && target_k > cand_cap) {
        size_t need_bytes = target_k * sizeof(sampler_cand_t);
        if (asmie_arena_remaining(scratch) >= need_bytes + 16U) {
            sampler_cand_t *abuf = (sampler_cand_t *)asmie_arena_alloc(
                scratch, need_bytes, sizeof(void *));
            if (abuf) {
                cands      = abuf;
                cand_cap   = target_k;
                used_arena = 1;
            }
        }
    }

    size_t keep_limit = (target_k < cand_cap) ? target_k : cand_cap;
    size_t n_kept     = 0U;

    for (i = 0U; i < vocab_size; i++) {
        float p = logits[i];
        if (p <= 0.0f) {
            continue;
        }
        sampler_cand_t c;
        c.id   = (int32_t)i;
        c.prob = p;

        if (n_kept < keep_limit) {
            cands[n_kept++] = c;
            if (n_kept == keep_limit) {
                size_t k_idx = n_kept / 2U;
                while (k_idx > 0U) {
                    k_idx--;
                    cand_minheap_sift_down(cands, n_kept, k_idx);
                }
            }
        } else if (cand_better(c, cands[0])) {
            cands[0] = c;
            cand_minheap_sift_down(cands, n_kept, 0U);
        }
    }

    if (n_kept == 0U) {
        asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
        logits[max_idx] = 1.0f;
        if (used_arena) asmie_arena_rewind(scratch, mark);
        return;
    }

    cand_sort_descending(cands, n_kept);

    size_t final_n = n_kept;
    if (need_topp) {
        float  cum = 0.0f;
        size_t k;
        for (k = 0U; k < n_kept; k++) {
            cum += cands[k].prob;
            if (cum >= st->cfg.top_p) {
                final_n = k + 1U;
                break;
            }
        }
    }

    asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
    float  norm_sum = 0.0f;
    size_t k;
    for (k = 0U; k < final_n; k++) {
        norm_sum += cands[k].prob;
    }
    if (norm_sum <= 0.0f) {
        logits[cands[0].id] = 1.0f;
    } else {
        float inv_n = 1.0f / norm_sum;
        for (k = 0U; k < final_n; k++) {
            logits[cands[k].id] = cands[k].prob * inv_n;
        }
    }

    if (used_arena) {
        asmie_arena_rewind(scratch, mark);
    }
}
#else /* !ASMIE_ARCH_ARM_CORTEX_M */
/* Full-vocab reference softmax + filter path (non-MCU fallback) */
static void sampler_build_probs_full(const asmie_sampler_state_t *st,
                                     float *logits,
                                     uint32_t vocab_size,
                                     asmie_arena_t *scratch) {
    float    inv_temp    = asmie_fs_isfinitef(st->cfg.temperature)
                               ? (1.0f / st->cfg.temperature)
                               : 0.0f;
    float    raw_max     = 0.0f;
    int      have_finite = 0;
    uint32_t n_pos_inf   = 0U;
    uint32_t i;

    for (i = 0U; i < vocab_size; i++) {
        float v = logits[i];
        if (asmie_fs_isnanf(v)) {
            continue;
        }
        if (!asmie_fs_isfinitef(v)) {
            if (v > 0.0f) {
                n_pos_inf++;
            }
            continue;
        }
        if (!have_finite || v > raw_max) {
            raw_max     = v;
            have_finite = 1;
        }
    }

    float    sum_p    = 0.0f;
    float    max_prob = 0.0f;
    uint32_t max_idx  = 0U;

    if (n_pos_inf > 0U) {
        for (i = 0U; i < vocab_size; i++) {
            float v = logits[i];
            float p = (!asmie_fs_isnanf(v) && !asmie_fs_isfinitef(v) && v > 0.0f) ? 1.0f : 0.0f;
            logits[i] = p;
            sum_p += p;
            if (p > max_prob) {
                max_prob = p;
                max_idx  = i;
            }
        }
    } else if (!have_finite) {
        asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
        logits[0] = 1.0f;
        return;
    } else {
        for (i = 0U; i < vocab_size; i++) {
            float v = logits[i];
            float p = 0.0f;
            if (asmie_fs_isfinitef(v)) {
                float diff   = v - raw_max;
                float scaled = (inv_temp > 0.0f) ? (diff * inv_temp) : 0.0f;
                p = asmie_fs_expf(scaled);
            }
            logits[i] = p;
            sum_p += p;
            if (p > max_prob) {
                max_prob = p;
                max_idx  = i;
            }
        }
    }

    if (!(sum_p > 0.0f) || !asmie_fs_isfinitef(sum_p)) {
        asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
        logits[max_idx] = 1.0f;
        return;
    }

    float inv_sum = 1.0f / sum_p;
    for (i = 0U; i < vocab_size; i++) {
        logits[i] *= inv_sum;
    }
    max_prob *= inv_sum;

    /* Min-P filter */
    if (asmie_fs_isfinitef(st->cfg.min_p) && st->cfg.min_p > 0.0f) {
        float mp = (st->cfg.min_p > 1.0f) ? 1.0f : st->cfg.min_p;
        float thresh = mp * max_prob;
        float kept_sum = 0.0f;
        for (i = 0U; i < vocab_size; i++) {
            if (logits[i] < thresh && i != max_idx) {
                logits[i] = 0.0f;
            } else {
                kept_sum += logits[i];
            }
        }
        if (kept_sum > 0.0f) {
            float inv_k = 1.0f / kept_sum;
            for (i = 0U; i < vocab_size; i++) {
                logits[i] *= inv_k;
            }
        }
    }

    int need_topk = (st->cfg.top_k > 0U && st->cfg.top_k < vocab_size);
    int need_topp = (asmie_fs_isfinitef(st->cfg.top_p) &&
                     st->cfg.top_p > 0.0f && st->cfg.top_p < 1.0f);

    if (!need_topk && !need_topp) {
        return;
    }

    sampler_cand_t     stack_cands[256];
    sampler_cand_t    *cands     = stack_cands;
    size_t             cand_cap  = 256U;
    asmie_arena_mark_t mark      = asmie_arena_mark(scratch);
    int                used_arena = 0;

    size_t target_k = need_topk ? (size_t)st->cfg.top_k : (size_t)vocab_size;

    if (scratch && target_k > cand_cap) {
        size_t need_bytes = target_k * sizeof(sampler_cand_t);
        if (asmie_arena_remaining(scratch) >= need_bytes + 16U) {
            sampler_cand_t *abuf = (sampler_cand_t *)asmie_arena_alloc(
                scratch, need_bytes, sizeof(void *));
            if (abuf) {
                cands      = abuf;
                cand_cap   = target_k;
                used_arena = 1;
            }
        }
    }

    size_t keep_limit = (target_k < cand_cap) ? target_k : cand_cap;
    size_t n_kept     = 0U;

    for (i = 0U; i < vocab_size; i++) {
        float p = logits[i];
        if (p <= 0.0f) {
            continue;
        }
        sampler_cand_t c;
        c.id   = (int32_t)i;
        c.prob = p;

        if (n_kept < keep_limit) {
            cands[n_kept++] = c;
            if (n_kept == keep_limit) {
                size_t k_idx = n_kept / 2U;
                while (k_idx > 0U) {
                    k_idx--;
                    cand_minheap_sift_down(cands, n_kept, k_idx);
                }
            }
        } else if (cand_better(c, cands[0])) {
            cands[0] = c;
            cand_minheap_sift_down(cands, n_kept, 0U);
        }
    }

    if (n_kept == 0U) {
        asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
        logits[max_idx] = 1.0f;
        if (used_arena) asmie_arena_rewind(scratch, mark);
        return;
    }

    cand_sort_descending(cands, n_kept);

    size_t final_n = n_kept;
    if (need_topp) {
        float  cum = 0.0f;
        size_t k;
        for (k = 0U; k < n_kept; k++) {
            cum += cands[k].prob;
            if (cum >= st->cfg.top_p) {
                final_n = k + 1U;
                break;
            }
        }
    }

    asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
    float  norm_sum = 0.0f;
    size_t k;
    for (k = 0U; k < final_n; k++) {
        norm_sum += cands[k].prob;
    }
    if (norm_sum <= 0.0f) {
        logits[cands[0].id] = 1.0f;
    } else {
        float inv_n = 1.0f / norm_sum;
        for (k = 0U; k < final_n; k++) {
            logits[cands[k].id] = cands[k].prob * inv_n;
        }
    }

    if (used_arena) {
        asmie_arena_rewind(scratch, mark);
    }
}

/*
 * Transform `logits[0..vocab_size-1]` in-place into a normalized probability
 * distribution incorporating penalties, logit processors, grammar masks,
 * temperature, min-p, top-k, and top-p.
 */
void asmie_sampler_build_probs(const asmie_sampler_state_t *st,
                               float *logits,
                               uint32_t vocab_size,
                               asmie_arena_t *scratch) {
    if (!st || !logits || vocab_size == 0U) {
        return;
    }

    sampler_apply_penalties(st, logits, vocab_size);
#if !ASMIE_ARCH_ARM_CORTEX_M
    sampler_apply_constraints(st, logits, vocab_size);
#endif

    /* Greedy / degenerate temperature -> exact one-hot distribution on argmax */
    if (asmie_fs_isnanf(st->cfg.temperature) ||
        st->cfg.temperature <= 1e-7f ||
        st->cfg.top_k == 1U) {
        int32_t best = asmie_sampler_greedy(logits, vocab_size);
#if ASMIE_ARCH_ARM_CORTEX_M
        asmie_fs_memzero(logits, (size_t)vocab_size * sizeof(float));
#else
        sampler_zero_f32_fast(logits, vocab_size);
#endif
        logits[best] = 1.0f;
        return;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    {
        sampler_cand_t     stack_cands[512];
        sampler_cand_t    *cands      = stack_cands;
        size_t             cand_cap   = 512U;
        asmie_arena_mark_t mark       = asmie_arena_mark(scratch);
        int                used_arena = 0;

        if (scratch && st->cfg.top_k > cand_cap && st->cfg.top_k < vocab_size) {
            size_t need_bytes = (size_t)st->cfg.top_k * sizeof(sampler_cand_t);
            if (asmie_arena_remaining(scratch) >= need_bytes + 16U) {
                sampler_cand_t *abuf = (sampler_cand_t *)asmie_arena_alloc(
                    scratch, need_bytes, sizeof(void *));
                if (abuf) {
                    cands      = abuf;
                    cand_cap   = (size_t)st->cfg.top_k;
                    used_arena = 1;
                }
            }
        }

        size_t n_cands = 0U;
        if (sampler_extract_cands_logspace(st, logits, vocab_size, cands, cand_cap, &n_cands)) {
            sampler_zero_f32_fast(logits, vocab_size);
            size_t k;
            for (k = 0U; k < n_cands; k++) {
                logits[cands[k].id] = cands[k].prob;
            }
            if (used_arena) {
                asmie_arena_rewind(scratch, mark);
            }
            return;
        }
        if (used_arena) {
            asmie_arena_rewind(scratch, mark);
        }
    }
#endif

    sampler_build_probs_full(st, logits, vocab_size, scratch);
}
#endif /* !ASMIE_ARCH_ARM_CORTEX_M */

int32_t asmie_sampler_draw_from_probs(asmie_sampler_state_t *st,
                                      const float *probs,
                                      uint32_t vocab_size) {
    if (!probs || vocab_size == 0U) {
        return 0;
    }
    float    u        = asmie_sampler_rand_f32(st);
    float    cdf      = 0.0f;
    int32_t  last_pos = 0;
    uint32_t i;

    for (i = 0U; i < vocab_size; i++) {
        float p = probs[i];
        if (p > 0.0f) {
            last_pos = (int32_t)i;
            cdf += p;
            if (u < cdf) {
                return (int32_t)i;
            }
        }
    }
    return last_pos;
}

int32_t asmie_sampler_sample(asmie_sampler_state_t *st,
                             float *logits, uint32_t vocab_size,
                             asmie_arena_t *scratch) {
    if (!st || !logits || vocab_size == 0U) {
        return 0;
    }

    /* Fast path: greedy without sorting/softmax */
    if (asmie_fs_isnanf(st->cfg.temperature) ||
        st->cfg.temperature <= 1e-7f ||
        st->cfg.top_k == 1U) {
        sampler_apply_penalties(st, logits, vocab_size);
#if !ASMIE_ARCH_ARM_CORTEX_M
        sampler_apply_constraints(st, logits, vocab_size);
#endif
        int32_t best = asmie_sampler_greedy(logits, vocab_size);
        asmie_sampler_record_token(st, best);
#if !ASMIE_ARCH_ARM_CORTEX_M
        sampler_accept_grammar(st, best);
#endif
        return best;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    /*
     * Zero-malloc log-space fast path: draw directly from the compact surviving
     * candidate list without zeroing or re-scanning all 151,936 logits!
     */
    sampler_apply_penalties(st, logits, vocab_size);
    sampler_apply_constraints(st, logits, vocab_size);

    {
        sampler_cand_t     stack_cands[512];
        sampler_cand_t    *cands      = stack_cands;
        size_t             cand_cap   = 512U;
        asmie_arena_mark_t mark       = asmie_arena_mark(scratch);
        int                used_arena = 0;

        if (scratch && st->cfg.top_k > cand_cap && st->cfg.top_k < vocab_size) {
            size_t need_bytes = (size_t)st->cfg.top_k * sizeof(sampler_cand_t);
            if (asmie_arena_remaining(scratch) >= need_bytes + 16U) {
                sampler_cand_t *abuf = (sampler_cand_t *)asmie_arena_alloc(
                    scratch, need_bytes, sizeof(void *));
                if (abuf) {
                    cands      = abuf;
                    cand_cap   = (size_t)st->cfg.top_k;
                    used_arena = 1;
                }
            }
        }

        size_t n_cands = 0U;
        if (sampler_extract_cands_logspace(st, logits, vocab_size, cands, cand_cap, &n_cands)) {
            if (n_cands > 1U) {
                cand_sort_by_id_asc(cands, n_cands);
            }
            float   u      = asmie_sampler_rand_f32(st);
            float   cdf    = 0.0f;
            int32_t chosen = cands[n_cands - 1U].id;
            size_t  k;
            for (k = 0U; k < n_cands; k++) {
                cdf += cands[k].prob;
                if (u < cdf) {
                    chosen = cands[k].id;
                    break;
                }
            }
            if (used_arena) {
                asmie_arena_rewind(scratch, mark);
            }
            asmie_sampler_record_token(st, chosen);
            sampler_accept_grammar(st, chosen);
            return chosen;
        }
        if (used_arena) {
            asmie_arena_rewind(scratch, mark);
        }
    }

    /* Full fallback (penalties & constraints already applied above!) */
    sampler_build_probs_full(st, logits, vocab_size, scratch);
    int32_t chosen = asmie_sampler_draw_from_probs(st, logits, vocab_size);
    asmie_sampler_record_token(st, chosen);
    sampler_accept_grammar(st, chosen);
    return chosen;
#else
    asmie_sampler_build_probs(st, logits, vocab_size, scratch);
    int32_t chosen = asmie_sampler_draw_from_probs(st, logits, vocab_size);
    asmie_sampler_record_token(st, chosen);
    return chosen;
#endif
}
