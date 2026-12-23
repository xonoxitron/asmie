/*
 * ASMIE - Assembly Inference Engine
 * sampler.c - Zero-Malloc Deterministic Sampler (xorshift64*, Penalties, Top-K/P, Min-P)
 *
 * Strictly freestanding ISO C99 (zero malloc/free, zero libc headers).
 */

#include "core_internal.h"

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
#endif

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
        /* Exact limit when one or more logits are +Inf: uniform across +Inf entries */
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
        /* All logits were NaN or -Inf -> deterministic fallback to token 0 */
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

    /* Candidate buffer selection: zero-malloc via scratch arena or stack min-heap */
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

    /* Single-pass Top-K min-heap extraction (O(V log K), zero heap allocation!) */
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

    /* Sort kept candidates descending */
    cand_sort_descending(cands, n_kept);

    /* Apply Top-P (nucleus) cutoff */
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

    /* Write back normalized surviving probabilities into `logits[]` */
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

    asmie_sampler_build_probs(st, logits, vocab_size, scratch);
    int32_t chosen = asmie_sampler_draw_from_probs(st, logits, vocab_size);
    asmie_sampler_record_token(st, chosen);
#if !ASMIE_ARCH_ARM_CORTEX_M
    sampler_accept_grammar(st, chosen);
#endif
    return chosen;
}
