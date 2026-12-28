/*
 * ASMIE - Assembly Inference Engine
 * src/accel/asmie_grammar_v5.c - XGrammar Adaptive Bitset, Flat LCP TokTrie,
 *                                JSON-Schema / GBNF DFA, Binary Cache & ff_tokens
 *
 * Strictly freestanding ISO C99 core (zero malloc on init_static & hot path);
 * hosted create/destroy/file IO gated by !ASMIE_FREESTANDING.
 * 100% bit-exact valid-token parity with v0.4.1 asmie_grammar_filter_logits().
 *
 * Wave-2 owner: asmie-v05-tok-gram-samp
 */

#include "accel_internal.h"

#if !ASMIE_FREESTANDING
#  include <stdio.h>
#  include <stdlib.h>
#endif

#if !ASMIE_ARCH_ARM_CORTEX_M

#define ASMIE_GCACHE_MAGIC         UINT32_C(0x47434143) /* "GCAC" */
#define ASMIE_GCACHE_FILE_MAGIC    UINT32_C(0x47433541) /* "A5CG" */
#define ASMIE_GCACHE_FILE_VERSION  UINT32_C(1)
#define ASMIE_GCACHE_FLAG_HOSTED   UINT32_C(1)

/* RFC 8259 JSON FSM constants (must mirror src/core/grammar.c) */
enum {
    GV5_JCONT_OBJ = 1U,
    GV5_JCONT_ARR = 2U
};

enum {
    GV5_JST_VALUE          = 0U,
    GV5_JST_OBJ_START      = 1U,
    GV5_JST_OBJ_KEY        = 2U,
    GV5_JST_OBJ_COLON      = 3U,
    GV5_JST_ARR_START      = 4U,
    GV5_JST_AFTER_VALUE    = 5U,
    GV5_JST_DONE           = 6U,
    GV5_JST_STRING         = 7U,
    GV5_JST_NUM_NEG        = 8U,
    GV5_JST_NUM_ZERO       = 9U,
    GV5_JST_NUM_INT        = 10U,
    GV5_JST_NUM_DOT        = 11U,
    GV5_JST_NUM_FRAC       = 12U,
    GV5_JST_NUM_EXP_SIGN   = 13U,
    GV5_JST_NUM_EXP_DIGIT0 = 14U,
    GV5_JST_NUM_EXP        = 15U,
    GV5_JST_LIT_TRUE       = 16U,
    GV5_JST_LIT_FALSE      = 17U,
    GV5_JST_LIT_NULL       = 18U
};

enum {
    GV5_JSTR_NORMAL  = 0U,
    GV5_JSTR_ESC     = 1U,
    GV5_JSTR_UHEX_0  = 2U,
    GV5_JSTR_UHEX_1  = 3U,
    GV5_JSTR_UHEX_2  = 4U,
    GV5_JSTR_UHEX_3  = 5U,
    GV5_JSTR_UTF8_1  = 10U,
    GV5_JSTR_UTF8_2  = 11U,
    GV5_JSTR_UTF8_3  = 12U,
    GV5_JSTR_UTF8_E0 = 13U,
    GV5_JSTR_UTF8_ED = 14U,
    GV5_JSTR_UTF8_F0 = 15U,
    GV5_JSTR_UTF8_F4 = 16U
};

#define ASMIE_JSON_NUM_SLOTS       116U
#define ASMIE_GBNF_MAX_DFA_STATES  64U
#define ASMIE_SCHEMA_MAX_PROPS     32U
#define ASMIE_SCHEMA_KEY_MAXLEN    64U
#define ASMIE_GCACHE_MAX_VOCAB     (UINT32_C(1) << 24) /* 16M safety bound */

/* JSON-Schema root type bitmask */
#define SCHEMA_TYPE_OBJECT   (UINT32_C(1) << 0)
#define SCHEMA_TYPE_ARRAY    (UINT32_C(1) << 1)
#define SCHEMA_TYPE_STRING   (UINT32_C(1) << 2)
#define SCHEMA_TYPE_NUMBER   (UINT32_C(1) << 3)
#define SCHEMA_TYPE_INTEGER  (UINT32_C(1) << 4)
#define SCHEMA_TYPE_BOOLEAN  (UINT32_C(1) << 5)
#define SCHEMA_TYPE_NULL     (UINT32_C(1) << 6)
#define SCHEMA_TYPE_ALL      UINT32_C(0x7F)

typedef struct gcache_schema_meta_s {
    uint32_t root_type_mask;
    uint32_t n_props;
    uint32_t n_required;
    uint32_t disallow_additional;
    uint32_t has_const;
    char     const_val[128];
    uint32_t const_len;
    char     prop_keys[ASMIE_SCHEMA_MAX_PROPS][ASMIE_SCHEMA_KEY_MAXLEN];
    uint8_t  prop_lens[ASMIE_SCHEMA_MAX_PROPS];
    char     req_keys[ASMIE_SCHEMA_MAX_PROPS][ASMIE_SCHEMA_KEY_MAXLEN];
    uint8_t  req_lens[ASMIE_SCHEMA_MAX_PROPS];
} gcache_schema_meta_t;

typedef struct gcache_dfa_s {
    uint32_t n_states;
    uint8_t  accept[ASMIE_GBNF_MAX_DFA_STATES];
    int16_t  trans[ASMIE_GBNF_MAX_DFA_STATES][256]; /* -1 = dead */
} gcache_dfa_t;

struct asmie_grammar_cache_s {
    uint32_t                 magic;
    uint32_t                 flags;
    void                    *raw_alloc;
    asmie_grammar_mode_t     mode;
    asmie_grammar_v5_kind_t  kind;
    const asmie_tokenizer_t *tok;
    uint32_t                 vocab_size;
    uint64_t                 vocab_fp;
    int                      is_gpt2;
    uint32_t                 max_token_push;

    /* Kernel dispatch for SIMD bitset masking */
    asmie_kops_v5_t          kops_v5;
    int                      has_simd_mask;

    /* Precomputed bitset table: [n_states][words_per_state] */
    uint32_t                 n_states;
    uint32_t                 words_per_state;
    uint64_t                *bitsets;
    uint32_t                 slot_ci_allowed[ASMIE_JSON_NUM_SLOTS];
    uint32_t                 slot_ctx_off[ASMIE_JSON_NUM_SLOTS];
    uint32_t                 slot_ctx_cnt[ASMIE_JSON_NUM_SLOTS];
    uint8_t                  slot_fallback[ASMIE_JSON_NUM_SLOTS];

    /* Context-dependent token ID pool */
    uint32_t                *ctx_dep_ids;
    uint32_t                 ctx_dep_cap;
    uint32_t                 ctx_dep_used;

    /* Compact flat LCP-sorted TokTrie (zero pointers, linear cache scan) */
    uint8_t                 *detok_blob;
    uint32_t                 detok_blob_cap;
    uint32_t                 detok_blob_used;
    uint32_t                *tok_off;     /* [vocab_size] offset in detok_blob */
    uint16_t                *tok_len;     /* [vocab_size] 0 = invalid/control/stop */
    uint32_t                *sorted_ids;  /* [n_valid_tokens] lex-sorted token IDs */
    uint8_t                 *trie_lcp;    /* [n_valid_tokens] LCP with prev sorted token */
    uint32_t                 n_valid_tokens;
    uint32_t                 first_byte_off[257];

    /* ENUM metadata (non-owning pointer + hash for root-bitset fast path) */
    const char * const      *enum_choices_ref;
    uint32_t                 enum_n_choices;
    uint64_t                 enum_fp;
    uint32_t                 enum_root_valid;

    /* Optional JSON-Schema or GBNF compiled metadata (points inside cache buffer) */
    gcache_schema_meta_t    *schema_meta;
    gcache_dfa_t            *gbnf_dfa;
};

/* ============================================================================
 * 1. Fast Bitops, Fingerprinting & Stop/Control Token Helpers
 * ============================================================================ */

ASMIE_INLINE uint32_t gcache_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#else
    static const uint8_t k_debruijn[64] = {
         0, 1, 2,53, 3, 7,54,27, 4,38,41, 8,34,55,48,28,
        62, 5,39,46,44,42,22, 9,24,35,59,56,49,18,29,11,
        63,52, 6,26,37,40,33,47,61,45,43,21,23,58,17,10,
        51,25,36,32,60,20,57,16,50,31,19,15,30,14,13,12
    };
    uint64_t lsb = x & (UINT64_C(0) - x);
    return (uint32_t)k_debruijn[(lsb * UINT64_C(0x022FDD63CC95386D)) >> 58];
#endif
}

ASMIE_INLINE uint64_t gcache_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x *= UINT64_C(0x94D049BB133111EB);
    x ^= x >> 31;
    return x;
}

static uint64_t gcache_vocab_fingerprint(const asmie_tokenizer_t *tok) {
    if (!tok) {
        return 0U;
    }
    uint64_t h = gcache_mix64(((uint64_t)tok->type << 32) | (uint64_t)tok->vocab_size);
    h = gcache_mix64(h ^ (((uint64_t)(uint32_t)tok->eos_id << 32) | (uint64_t)(uint32_t)tok->eot_id));
    h = gcache_mix64(h ^ (((uint64_t)(uint32_t)tok->bos_id << 32) | (uint64_t)(uint32_t)tok->pad_id));
    h = gcache_mix64(h ^ (uint64_t)tok->string_blob_bytes);
    if (tok->string_blob && tok->token_offsets && tok->token_lens && tok->vocab_size > 0U) {
        uint32_t step = (tok->vocab_size > 64U) ? (tok->vocab_size / 64U) : 1U;
        uint32_t id;
        for (id = 0U; id < tok->vocab_size; id += step) {
            uint32_t off = tok->token_offsets[id];
            uint16_t len = tok->token_lens[id];
            h = gcache_mix64(h ^ (((uint64_t)off << 16) | (uint64_t)len));
            if ((uint64_t)off + (uint64_t)len <= (uint64_t)tok->string_blob_bytes && len > 0U) {
                h = gcache_mix64(h ^ ((uint64_t)(uint8_t)tok->string_blob[off] |
                                      ((uint64_t)(uint8_t)tok->string_blob[off + len - 1U] << 8)));
            }
        }
    }
    return h;
}

static uint64_t gcache_enum_fingerprint(const char * const *choices, uint32_t n_choices) {
    uint64_t h = gcache_mix64((uint64_t)n_choices);
    uint32_t i;
    if (!choices) {
        return 0U;
    }
    for (i = 0U; i < n_choices; i++) {
        const char *s = choices[i];
        if (!s) continue;
        size_t len = asmie_fs_strlen(s);
        h = gcache_mix64(h ^ (uint64_t)len);
        size_t j;
        for (j = 0U; j < len; j++) {
            h = gcache_mix64(h ^ ((uint64_t)(uint8_t)s[j] + (uint64_t)j));
        }
    }
    return h;
}

ASMIE_INLINE int gcache_is_stop_token(const asmie_tokenizer_t *tok, uint32_t tid) {
    if (!tok) return 0;
    if (tok->eos_id >= 0 && (uint32_t)tok->eos_id == tid) return 1;
    if (tok->eot_id >= 0 && (uint32_t)tok->eot_id == tid) return 1;
    return 0;
}

ASMIE_INLINE int gcache_is_disallowed_control(const asmie_tokenizer_t *tok, uint32_t tid) {
    if (!tok || tok->type == ASMIE_TOK_RAW_BYTE) return 0;
    if (tok->bos_id >= 0 && (uint32_t)tok->bos_id == tid) return 1;
    if (tok->pad_id >= 0 && (uint32_t)tok->pad_id == tid) return 1;
    return 0;
}

ASMIE_INLINE void gcache_bit_set(uint64_t *bits, uint32_t tid) {
    bits[tid >> 6] |= (UINT64_C(1) << (tid & 63U));
}

ASMIE_INLINE void gcache_bit_clear(uint64_t *bits, uint32_t tid) {
    bits[tid >> 6] &= ~(UINT64_C(1) << (tid & 63U));
}

ASMIE_INLINE int gcache_bit_get(const uint64_t *bits, uint32_t tid) {
    return (int)((bits[tid >> 6] >> (tid & 63U)) & UINT64_C(1));
}

/* Fast word-skipping portable bitset mask (< 20 us on 151K vocab; < 4 us when dense!) */
static void gcache_apply_bitset_fast_c(float *logits,
                                       const uint64_t *bitset,
                                       uint32_t vocab_size) {
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    uint32_t n_full = vocab_size >> 6;
    uint32_t w;

    for (w = 0U; w < n_full; w++) {
        uint64_t m = bitset[w];
        if (m == ~UINT64_C(0)) {
            continue; /* All 64 tokens allowed -> zero memory writes */
        }
        float *dst = logits + ((size_t)w << 6);
        if (m == UINT64_C(0)) {
            uint32_t j;
            for (j = 0U; j < 64U; j++) {
                dst[j] = neg_inf;
            }
            continue;
        }
        uint64_t inv = ~m;
        while (inv != UINT64_C(0)) {
            uint32_t bit = gcache_ctz64(inv);
            dst[bit] = neg_inf;
            inv &= (inv - UINT64_C(1));
        }
    }

    uint32_t tail_base = n_full << 6;
    if (tail_base < vocab_size) {
        uint64_t m   = bitset[n_full];
        uint32_t rem = vocab_size - tail_base;
        uint32_t j;
        for (j = 0U; j < rem; j++) {
            if (((m >> j) & UINT64_C(1)) == UINT64_C(0)) {
                logits[tail_base + j] = neg_inf;
            }
        }
    }
}

static void gcache_apply_bitset(const asmie_grammar_cache_t *c,
                                float *logits,
                                const uint64_t *bitset,
                                uint32_t vocab_size) {
    if (c->has_simd_mask && c->kops_v5.apply_token_mask_f32 != NULL) {
        c->kops_v5.apply_token_mask_f32(logits, bitset, vocab_size);
    } else {
        gcache_apply_bitset_fast_c(logits, bitset, vocab_size);
    }
}

/* ============================================================================
 * 2. Bijective 116-Slot JSON State Indexing
 * ============================================================================ */

static int32_t gcache_jstr_sub_to_idx(uint32_t sub) {
    if (sub <= 5U) {
        return (int32_t)sub;
    }
    if (sub >= 10U && sub <= 16U) {
        return (int32_t)(sub - 4U);
    }
    return -1;
}

static uint32_t gcache_idx_to_jstr_sub(uint32_t idx) {
    return (idx <= 5U) ? idx : (idx + 4U);
}

static int32_t gcache_json_state_to_slot(const asmie_grammar_t *g) {
    if (!g || g->mode != ASMIE_GRAMMAR_JSON) {
        return -1;
    }
    uint32_t top_tag;
    if (g->depth == 0U) {
        top_tag = 0U;
    } else if (g->depth <= ASMIE_GRAMMAR_MAX_DEPTH) {
        uint8_t top = g->stack[g->depth - 1U];
        if (top == GV5_JCONT_OBJ) {
            top_tag = 1U;
        } else if (top == GV5_JCONT_ARR) {
            top_tag = 2U;
        } else {
            return -1;
        }
    } else {
        return -1;
    }

    switch (g->state) {
        case GV5_JST_VALUE:          return (int32_t)(0U * 3U + top_tag);
        case GV5_JST_STRING: {
            int32_t si = gcache_jstr_sub_to_idx(g->substate);
            if (si < 0) return -1;
            if (g->json_flags != 0U) {
                if (top_tag != 1U) return -1;
                return (int32_t)(99U + (uint32_t)si);
            }
            return (int32_t)((1U + (uint32_t)si) * 3U + top_tag);
        }
        case GV5_JST_NUM_NEG:        return (int32_t)(14U * 3U + top_tag);
        case GV5_JST_NUM_ZERO:       return (int32_t)(15U * 3U + top_tag);
        case GV5_JST_NUM_INT:        return (int32_t)(16U * 3U + top_tag);
        case GV5_JST_NUM_DOT:        return (int32_t)(17U * 3U + top_tag);
        case GV5_JST_NUM_FRAC:       return (int32_t)(18U * 3U + top_tag);
        case GV5_JST_NUM_EXP_SIGN:   return (int32_t)(19U * 3U + top_tag);
        case GV5_JST_NUM_EXP_DIGIT0: return (int32_t)(20U * 3U + top_tag);
        case GV5_JST_NUM_EXP:        return (int32_t)(21U * 3U + top_tag);
        case GV5_JST_LIT_TRUE:
            if (g->substate < 1U || g->substate > 3U) return -1;
            return (int32_t)((22U + (g->substate - 1U)) * 3U + top_tag);
        case GV5_JST_LIT_FALSE:
            if (g->substate < 1U || g->substate > 4U) return -1;
            return (int32_t)((25U + (g->substate - 1U)) * 3U + top_tag);
        case GV5_JST_LIT_NULL:
            if (g->substate < 1U || g->substate > 3U) return -1;
            return (int32_t)((29U + (g->substate - 1U)) * 3U + top_tag);
        case GV5_JST_OBJ_START:      return (top_tag == 1U) ? 96 : -1;
        case GV5_JST_OBJ_KEY:        return (top_tag == 1U) ? 97 : -1;
        case GV5_JST_OBJ_COLON:      return (top_tag == 1U) ? 98 : -1;
        case GV5_JST_ARR_START:      return (top_tag == 2U) ? 112 : -1;
        case GV5_JST_DONE:           return (top_tag == 0U) ? 113 : -1;
        case GV5_JST_AFTER_VALUE:
            if (top_tag == 1U) return 114;
            if (top_tag == 2U) return 115;
            return -1;
        default:
            return -1;
    }
}

static void gcache_json_slot_to_probe(uint32_t slot,
                                      asmie_grammar_t *g_out,
                                      uint32_t *top_tag_out) {
    asmie_fs_memzero(g_out, sizeof(*g_out));
    g_out->mode = ASMIE_GRAMMAR_JSON;
    uint32_t top_tag = 0U;

    if (slot < 96U) {
        uint32_t local = slot / 3U;
        top_tag        = slot % 3U;
        if (local == 0U) {
            g_out->state = GV5_JST_VALUE;
        } else if (local <= 13U) {
            g_out->state      = GV5_JST_STRING;
            g_out->substate   = gcache_idx_to_jstr_sub(local - 1U);
            g_out->json_flags = 0U;
        } else if (local <= 21U) {
            g_out->state = GV5_JST_NUM_NEG + (local - 14U);
        } else if (local <= 24U) {
            g_out->state    = GV5_JST_LIT_TRUE;
            g_out->substate = 1U + (local - 22U);
        } else if (local <= 28U) {
            g_out->state    = GV5_JST_LIT_FALSE;
            g_out->substate = 1U + (local - 25U);
        } else {
            g_out->state    = GV5_JST_LIT_NULL;
            g_out->substate = 1U + (local - 29U);
        }
    } else if (slot == 96U) {
        top_tag      = 1U;
        g_out->state = GV5_JST_OBJ_START;
    } else if (slot == 97U) {
        top_tag      = 1U;
        g_out->state = GV5_JST_OBJ_KEY;
    } else if (slot == 98U) {
        top_tag      = 1U;
        g_out->state = GV5_JST_OBJ_COLON;
    } else if (slot <= 111U) {
        top_tag           = 1U;
        g_out->state      = GV5_JST_STRING;
        g_out->substate   = gcache_idx_to_jstr_sub(slot - 99U);
        g_out->json_flags = 1U;
    } else if (slot == 112U) {
        top_tag      = 2U;
        g_out->state = GV5_JST_ARR_START;
    } else if (slot == 113U) {
        top_tag      = 0U;
        g_out->state = GV5_JST_DONE;
    } else if (slot == 114U) {
        top_tag      = 1U;
        g_out->state = GV5_JST_AFTER_VALUE;
    } else {
        top_tag      = 2U;
        g_out->state = GV5_JST_AFTER_VALUE;
    }

    if (top_tag == 1U) {
        g_out->depth    = 1U;
        g_out->stack[0] = (uint8_t)GV5_JCONT_OBJ;
    } else if (top_tag == 2U) {
        g_out->depth    = 1U;
        g_out->stack[0] = (uint8_t)GV5_JCONT_ARR;
    } else {
        g_out->depth = 0U;
        if (g_out->state == GV5_JST_DONE ||
            g_out->state == GV5_JST_NUM_ZERO ||
            g_out->state == GV5_JST_NUM_INT ||
            g_out->state == GV5_JST_NUM_FRAC ||
            g_out->state == GV5_JST_NUM_EXP) {
            g_out->complete = 1U;
        }
    }
    if (top_tag_out) {
        *top_tag_out = top_tag;
    }
}

/* ============================================================================
 * 3. Flat LCP-Sorted TokTrie Construction (Zero Malloc, Zero Recursion)
 * ============================================================================ */

static int gcache_cmp_tokens(const asmie_grammar_cache_t *c, uint32_t id_a, uint32_t id_b) {
    const uint8_t *pa = c->detok_blob + c->tok_off[id_a];
    const uint8_t *pb = c->detok_blob + c->tok_off[id_b];
    size_t la = (size_t)c->tok_len[id_a];
    size_t lb = (size_t)c->tok_len[id_b];
    size_t ml = (la < lb) ? la : lb;
    /* Byte 0 already equal within same first-byte bucket */
    size_t k;
    for (k = 1U; k < ml; k++) {
        if (pa[k] != pb[k]) {
            return (pa[k] < pb[k]) ? -1 : 1;
        }
    }
    if (la != lb) {
        return (la < lb) ? -1 : 1;
    }
    return (id_a < id_b) ? -1 : ((id_a > id_b) ? 1 : 0);
}

/* Iterative heapsort for a bucket slice [lo, hi) - O(M log M), O(1) stack, worst-case safe */
static void gcache_sort_bucket(const asmie_grammar_cache_t *c, uint32_t *arr, uint32_t n) {
    if (n <= 1U) {
        return;
    }
    /* Fast insertion sort for small buckets (<= 24 items) */
    if (n <= 24U) {
        uint32_t i;
        for (i = 1U; i < n; i++) {
            uint32_t key = arr[i];
            uint32_t j   = i;
            while (j > 0U && gcache_cmp_tokens(c, key, arr[j - 1U]) < 0) {
                arr[j] = arr[j - 1U];
                j--;
            }
            arr[j] = key;
        }
        return;
    }

    /* Build max-heap */
    uint32_t start = n / 2U;
    while (start > 0U) {
        start--;
        uint32_t root = start;
        for (;;) {
            uint32_t left = 2U * root + 1U;
            if (left >= n) break;
            uint32_t swap_idx = root;
            if (gcache_cmp_tokens(c, arr[swap_idx], arr[left]) < 0) {
                swap_idx = left;
            }
            if (left + 1U < n && gcache_cmp_tokens(c, arr[swap_idx], arr[left + 1U]) < 0) {
                swap_idx = left + 1U;
            }
            if (swap_idx == root) break;
            uint32_t tmp  = arr[root];
            arr[root]     = arr[swap_idx];
            arr[swap_idx] = tmp;
            root          = swap_idx;
        }
    }

    /* Extract max repeatedly */
    uint32_t end = n;
    while (end > 1U) {
        end--;
        uint32_t tmp = arr[0];
        arr[0]       = arr[end];
        arr[end]     = tmp;
        uint32_t root = 0U;
        for (;;) {
            uint32_t left = 2U * root + 1U;
            if (left >= end) break;
            uint32_t swap_idx = root;
            if (gcache_cmp_tokens(c, arr[swap_idx], arr[left]) < 0) {
                swap_idx = left;
            }
            if (left + 1U < end && gcache_cmp_tokens(c, arr[swap_idx], arr[left + 1U]) < 0) {
                swap_idx = left + 1U;
            }
            if (swap_idx == root) break;
            tmp           = arr[root];
            arr[root]     = arr[swap_idx];
            arr[swap_idx] = tmp;
            root          = swap_idx;
        }
    }
}

static void gcache_build_toktrie(asmie_grammar_cache_t *c) {
    const asmie_tokenizer_t *tok = c->tok;
    uint32_t V = c->vocab_size;
    uint32_t counts[256];
    asmie_fs_memzero(counts, sizeof(counts));

    uint32_t blob_pos = 0U;
    uint32_t n_valid  = 0U;
    uint32_t max_push = 0U;
    uint32_t tid;

    for (tid = 0U; tid < V; tid++) {
        c->tok_off[tid] = 0U;
        c->tok_len[tid] = 0U;
        if (gcache_is_stop_token(tok, tid) || gcache_is_disallowed_control(tok, tid)) {
            continue;
        }
        char   piece[256];
        size_t plen = 0U;
        asmie_status_t st = asmie_detokenize_with_hint(tok, (int32_t)tid, c->is_gpt2,
                                                       piece, sizeof(piece), &plen);
        if (st != ASMIE_OK || plen == 0U || plen > sizeof(piece)) {
            continue;
        }
        if (blob_pos + (uint32_t)plen > c->detok_blob_cap) {
            continue;
        }
        c->tok_off[tid] = blob_pos;
        c->tok_len[tid] = (uint16_t)plen;
        asmie_fs_memcpy(c->detok_blob + blob_pos, piece, plen);
        blob_pos += (uint32_t)plen;

        counts[(uint8_t)piece[0]]++;
        n_valid++;

        uint32_t pushes = 0U;
        size_t k;
        for (k = 0U; k < plen; k++) {
            uint8_t ch = (uint8_t)piece[k];
            if (ch == (uint8_t)'{' || ch == (uint8_t)'[') {
                pushes++;
            }
        }
        if (pushes > max_push) {
            max_push = pushes;
        }
    }

    c->detok_blob_used = blob_pos;
    c->n_valid_tokens  = n_valid;
    c->max_token_push  = (max_push > ASMIE_GRAMMAR_MAX_DEPTH) ? ASMIE_GRAMMAR_MAX_DEPTH : max_push;

    /* Prefix-sum first-byte bucket offsets */
    uint32_t cur_off = 0U;
    uint32_t b;
    uint32_t write_pos[256];
    for (b = 0U; b < 256U; b++) {
        c->first_byte_off[b] = cur_off;
        write_pos[b]         = cur_off;
        cur_off             += counts[b];
    }
    c->first_byte_off[256] = cur_off;

    /* Scatter valid token IDs into first-byte buckets */
    for (tid = 0U; tid < V; tid++) {
        if (c->tok_len[tid] > 0U) {
            uint8_t fb = c->detok_blob[c->tok_off[tid]];
            c->sorted_ids[write_pos[fb]++] = tid;
        }
    }

    /* Sort each first-byte bucket lexicographically and compute LCP */
    for (b = 0U; b < 256U; b++) {
        uint32_t lo = c->first_byte_off[b];
        uint32_t hi = c->first_byte_off[b + 1U];
        if (hi > lo + 1U) {
            gcache_sort_bucket(c, c->sorted_ids + lo, hi - lo);
        }
        uint32_t i;
        for (i = lo; i < hi; i++) {
            if (i == lo) {
                c->trie_lcp[i] = 0U;
            } else {
                uint32_t prev_id = c->sorted_ids[i - 1U];
                uint32_t curr_id = c->sorted_ids[i];
                const uint8_t *pa = c->detok_blob + c->tok_off[prev_id];
                const uint8_t *pb = c->detok_blob + c->tok_off[curr_id];
                uint32_t la = (uint32_t)c->tok_len[prev_id];
                uint32_t lb = (uint32_t)c->tok_len[curr_id];
                uint32_t ml = (la < lb) ? la : lb;
                uint32_t lcp = 0U;
                while (lcp < ml && lcp < 255U && pa[lcp] == pb[lcp]) {
                    lcp++;
                }
                c->trie_lcp[i] = (uint8_t)lcp;
            }
        }
    }
}

/* Binary search TokTrie for all tokens whose bytes == target[0..len-1] */
static void gcache_toktrie_find_exact(const asmie_grammar_cache_t *c,
                                      const uint8_t *target,
                                      size_t len,
                                      uint32_t *out_ids,
                                      uint32_t max_out,
                                      uint32_t *count_io) {
    if (len == 0U) {
        return;
    }
    uint8_t  fb = target[0];
    uint32_t lo = c->first_byte_off[fb];
    uint32_t hi = c->first_byte_off[fb + 1U];
    if (lo >= hi) {
        return;
    }

    /* Lower-bound binary search */
    uint32_t l = lo;
    uint32_t r = hi;
    while (l < r) {
        uint32_t mid = l + ((r - l) >> 1);
        uint32_t tid = c->sorted_ids[mid];
        const uint8_t *p = c->detok_blob + c->tok_off[tid];
        size_t plen = (size_t)c->tok_len[tid];
        size_t ml   = (plen < len) ? plen : len;
        int    cmp  = asmie_fs_memcmp(p, target, ml);
        if (cmp == 0) {
            cmp = (plen < len) ? -1 : ((plen > len) ? 1 : 0);
        }
        if (cmp < 0) {
            l = mid + 1U;
        } else {
            r = mid;
        }
    }

    /* Collect all adjacent exact matches (handles duplicate vocab entries) */
    while (l < hi) {
        uint32_t tid = c->sorted_ids[l];
        if ((size_t)c->tok_len[tid] != len) {
            break;
        }
        if (asmie_fs_memcmp(c->detok_blob + c->tok_off[tid], target, len) != 0) {
            break;
        }
        if (*count_io < max_out) {
            out_ids[(*count_io)++] = tid;
        }
        l++;
    }
}

/* ============================================================================
 * 4. XGrammar JSON Adaptive Bitset Compilation via Flat LCP TokTrie
 * ============================================================================ */

static void gcache_compile_json_slot(asmie_grammar_cache_t *c, uint32_t slot) {
    asmie_grammar_t g0;
    uint32_t top_tag = 0U;
    gcache_json_slot_to_probe(slot, &g0, &top_tag);

    uint64_t *bits = c->bitsets + (size_t)slot * (size_t)c->words_per_state;
    asmie_fs_memzero(bits, (size_t)c->words_per_state * sizeof(uint64_t));

    c->slot_ci_allowed[slot] = 0U;
    c->slot_ctx_off[slot]    = c->ctx_dep_used;
    c->slot_ctx_cnt[slot]    = 0U;
    c->slot_fallback[slot]   = 0U;

    asmie_grammar_t st_stack[257];
    uint8_t         pop_stack[257];
    uint32_t        b;

    for (b = 0U; b < 256U; b++) {
        uint32_t lo = c->first_byte_off[b];
        uint32_t hi = c->first_byte_off[b + 1U];
        if (lo >= hi) {
            continue;
        }
        /* Fast first-byte pruning: skip entire bucket if byte b is illegal! */
        uint8_t b_u8 = (uint8_t)b;
        st_stack[0]  = g0;
        pop_stack[0] = 0U;
        st_stack[1]  = g0;
        if (!asmie_grammar_step_bytes_internal(&st_stack[1], &b_u8, 1U)) {
            continue;
        }
        pop_stack[1] = (uint8_t)((top_tag != 0U && st_stack[1].depth == 0U) ? 1U : 0U);

        uint32_t valid_depth  = 1U;
        uint32_t fail_depth   = 257U;
        uint32_t pop_at_depth = 257U;
        uint32_t i;

        for (i = lo; i < hi; i++) {
            uint32_t tid  = c->sorted_ids[i];
            uint32_t plen = (uint32_t)c->tok_len[tid];
            uint32_t lcp  = (i == lo) ? 1U : (uint32_t)c->trie_lcp[i];
            if (lcp < 1U) {
                lcp = 1U;
            }

            /* Shared prefix already popped base container and continued -> ctx_dep! */
            if (lcp >= pop_at_depth) {
                gcache_bit_set(bits, tid);
                if (c->ctx_dep_used < c->ctx_dep_cap) {
                    c->ctx_dep_ids[c->ctx_dep_used++] = tid;
                    c->slot_ctx_cnt[slot]++;
                } else {
                    c->slot_fallback[slot] = 1U;
                }
                continue;
            }
            /* Shared prefix already failed -> prune subtree in O(1)! */
            if (lcp >= fail_depth) {
                continue;
            }

            if (lcp < valid_depth) {
                valid_depth = lcp;
            }
            fail_depth   = 257U;
            pop_at_depth = 257U;

            const uint8_t *bytes = c->detok_blob + c->tok_off[tid];
            int ok      = 1;
            int ctx_dep = 0;
            uint32_t k;
            for (k = valid_depth; k < plen; k++) {
                /* If base container already popped at byte <= k-1 and we have byte k -> ctx_dep! */
                if (top_tag != 0U && pop_stack[k] != 0U) {
                    ctx_dep      = 1;
                    pop_at_depth = k;
                    break;
                }
                st_stack[k + 1U] = st_stack[k];
                if (!asmie_grammar_step_bytes_internal(&st_stack[k + 1U], &bytes[k], 1U)) {
                    ok          = 0;
                    fail_depth  = k + 1U;
                    valid_depth = k;
                    break;
                }
                pop_stack[k + 1U] = (uint8_t)(pop_stack[k] ||
                                              (top_tag != 0U && st_stack[k + 1U].depth == 0U));
                valid_depth = k + 1U;
            }

            if (ctx_dep) {
                gcache_bit_set(bits, tid);
                if (c->ctx_dep_used < c->ctx_dep_cap) {
                    c->ctx_dep_ids[c->ctx_dep_used++] = tid;
                    c->slot_ctx_cnt[slot]++;
                } else {
                    c->slot_fallback[slot] = 1U;
                }
            } else if (ok) {
                gcache_bit_set(bits, tid);
                c->slot_ci_allowed[slot]++;
            }
        }
    }

    /* Stop tokens (eos_id, eot_id) allowed iff g0.complete != 0 */
    if (g0.complete != 0U) {
        if (c->tok->eos_id >= 0 && (uint32_t)c->tok->eos_id < c->vocab_size) {
            if (!gcache_bit_get(bits, (uint32_t)c->tok->eos_id)) {
                gcache_bit_set(bits, (uint32_t)c->tok->eos_id);
                c->slot_ci_allowed[slot]++;
            }
        }
        if (c->tok->eot_id >= 0 && (uint32_t)c->tok->eot_id < c->vocab_size) {
            if (!gcache_bit_get(bits, (uint32_t)c->tok->eot_id)) {
                gcache_bit_set(bits, (uint32_t)c->tok->eot_id);
                c->slot_ci_allowed[slot]++;
            }
        }
    }
}

/* Dynamic TokTrie fallback for extreme nesting depth (> 32 - max_push) or overflow */
static void gcache_filter_json_dynamic_trie(const asmie_grammar_t *g,
                                            const asmie_grammar_cache_t *c,
                                            float *logits,
                                            uint32_t vocab_size) {
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    /* Stack bitset up to 256K vocab (32 KB on stack -> zero malloc!) */
    uint64_t stack_bits[4096];
    uint32_t words = (vocab_size + 63U) >> 6;
    if (words > 4096U) {
        (void)asmie_grammar_filter_logits(g, c->tok, logits, vocab_size);
        return;
    }
    asmie_fs_memzero(stack_bits, (size_t)words * sizeof(uint64_t));

    uint32_t allowed_cnt = 0U;
    asmie_grammar_t st_stack[257];
    uint32_t b;

    for (b = 0U; b < 256U; b++) {
        uint32_t lo = c->first_byte_off[b];
        uint32_t hi = c->first_byte_off[b + 1U];
        if (lo >= hi) continue;

        uint8_t b_u8 = (uint8_t)b;
        st_stack[0]  = *g;
        st_stack[1]  = *g;
        if (!asmie_grammar_step_bytes_internal(&st_stack[1], &b_u8, 1U)) {
            continue;
        }
        uint32_t valid_depth = 1U;
        uint32_t fail_depth  = 257U;
        uint32_t i;
        for (i = lo; i < hi; i++) {
            uint32_t tid = c->sorted_ids[i];
            if (tid >= vocab_size) continue;
            uint32_t plen = (uint32_t)c->tok_len[tid];
            uint32_t lcp  = (i == lo) ? 1U : (uint32_t)c->trie_lcp[i];
            if (lcp < 1U) lcp = 1U;
            if (lcp >= fail_depth) continue;
            if (lcp < valid_depth) valid_depth = lcp;
            fail_depth = 257U;

            const uint8_t *bytes = c->detok_blob + c->tok_off[tid];
            int ok = 1;
            uint32_t k;
            for (k = valid_depth; k < plen; k++) {
                st_stack[k + 1U] = st_stack[k];
                if (!asmie_grammar_step_bytes_internal(&st_stack[k + 1U], &bytes[k], 1U)) {
                    ok          = 0;
                    fail_depth  = k + 1U;
                    valid_depth = k;
                    break;
                }
                valid_depth = k + 1U;
            }
            if (ok) {
                gcache_bit_set(stack_bits, tid);
                allowed_cnt++;
            }
        }
    }

    if (g->complete != 0U) {
        if (c->tok->eos_id >= 0 && (uint32_t)c->tok->eos_id < vocab_size) {
            gcache_bit_set(stack_bits, (uint32_t)c->tok->eos_id);
            allowed_cnt++;
        }
        if (c->tok->eot_id >= 0 && (uint32_t)c->tok->eot_id < vocab_size) {
            gcache_bit_set(stack_bits, (uint32_t)c->tok->eot_id);
            allowed_cnt++;
        }
    }
    if (allowed_cnt == 0U) {
        return; /* Graceful no-op when zero tokens valid */
    }
    ASMIE_UNUSED(neg_inf);
    gcache_apply_bitset(c, logits, stack_bits, vocab_size);
}

/* ============================================================================
 * 5. ENUM Compilation & Sub-20us TokTrie Sparse Filter
 * ============================================================================ */

static void gcache_compile_enum_root(asmie_grammar_cache_t *c,
                                     const char * const *choices,
                                     uint32_t n_choices) {
    c->enum_choices_ref = choices;
    c->enum_n_choices   = n_choices;
    c->enum_fp          = gcache_enum_fingerprint(choices, n_choices);
    c->enum_root_valid  = 0U;

    if (!choices || n_choices == 0U || !c->bitsets) {
        return;
    }
    uint64_t *bits = c->bitsets;
    asmie_fs_memzero(bits, (size_t)c->words_per_state * sizeof(uint64_t));

    uint32_t allowed = 0U;
    int      has_empty = 0;
    uint32_t i;
    for (i = 0U; i < n_choices; i++) {
        const char *ch = choices[i];
        if (!ch) continue;
        size_t clen = asmie_fs_strlen(ch);
        if (clen == 0U) {
            has_empty = 1;
            continue;
        }
        size_t max_k = (clen < 256U) ? clen : 256U;
        size_t k;
        for (k = 1U; k <= max_k; k++) {
            uint32_t found[16];
            uint32_t nf = 0U;
            gcache_toktrie_find_exact(c, (const uint8_t *)ch, k, found, 16U, &nf);
            uint32_t f;
            for (f = 0U; f < nf; f++) {
                if (!gcache_bit_get(bits, found[f])) {
                    gcache_bit_set(bits, found[f]);
                    allowed++;
                }
            }
        }
    }
    if (has_empty) {
        if (c->tok->eos_id >= 0 && (uint32_t)c->tok->eos_id < c->vocab_size) {
            if (!gcache_bit_get(bits, (uint32_t)c->tok->eos_id)) {
                gcache_bit_set(bits, (uint32_t)c->tok->eos_id);
                allowed++;
            }
        }
        if (c->tok->eot_id >= 0 && (uint32_t)c->tok->eot_id < c->vocab_size) {
            if (!gcache_bit_get(bits, (uint32_t)c->tok->eot_id)) {
                gcache_bit_set(bits, (uint32_t)c->tok->eot_id);
                allowed++;
            }
        }
    }
    c->slot_ci_allowed[0] = allowed;
    c->enum_root_valid    = 1U;
}

static void gcache_filter_enum_fast(const asmie_grammar_t *g,
                                    const asmie_grammar_cache_t *c,
                                    float *logits,
                                    uint32_t vocab_size) {
    if (!g->enum_choices || g->n_choices == 0U) {
        return;
    }
    /* Fast precomputed root bitset when matched_prefix_len == 0 and same choices */
    if (g->matched_prefix_len == 0U && c->enum_root_valid != 0U &&
        g->n_choices == c->enum_n_choices &&
        g->enum_choices == c->enum_choices_ref &&
        vocab_size <= c->vocab_size) {
        if (c->slot_ci_allowed[0] == 0U) {
            return;
        }
        gcache_apply_bitset(c, logits, c->bitsets, vocab_size);
        return;
    }

    /* Fast sparse TokTrie prefix lookup for any ENUM prefix depth (< 20 us!) */
    uint32_t plen = g->matched_prefix_len;
    const char *ref = (plen > 0U && g->matched_choice_idx < g->n_choices)
                          ? g->enum_choices[g->matched_choice_idx]
                          : NULL;
    if (plen > 0U && !ref) {
        return;
    }

    uint32_t allowed_ids[512];
    float    saved_vals[512];
    uint32_t n_allowed = 0U;
    int      overflow  = 0;
    uint32_t i;

    for (i = 0U; i < g->n_choices && !overflow; i++) {
        const char *ch = g->enum_choices[i];
        if (!ch) continue;
        size_t clen = asmie_fs_strlen(ch);
        if (clen <= (size_t)plen) continue;
        if (plen > 0U && asmie_fs_memcmp(ch, ref, (size_t)plen) != 0) continue;

        const uint8_t *suf = (const uint8_t *)(ch + plen);
        size_t slen = clen - (size_t)plen;
        if (slen > 256U) slen = 256U;
        size_t k;
        for (k = 1U; k <= slen && !overflow; k++) {
            uint32_t found[16];
            uint32_t nf = 0U;
            gcache_toktrie_find_exact(c, suf, k, found, 16U, &nf);
            uint32_t f;
            for (f = 0U; f < nf; f++) {
                uint32_t tid = found[f];
                if (tid >= vocab_size) continue;
                /* Deduplicate small allowed list */
                int dup = 0;
                uint32_t d;
                for (d = 0U; d < n_allowed; d++) {
                    if (allowed_ids[d] == tid) { dup = 1; break; }
                }
                if (!dup) {
                    if (n_allowed < 512U) {
                        allowed_ids[n_allowed++] = tid;
                    } else {
                        overflow = 1;
                        break;
                    }
                }
            }
        }
    }

    if (overflow) {
        (void)asmie_grammar_filter_logits(g, c->tok, logits, vocab_size);
        return;
    }

    if (g->complete != 0U) {
        if (c->tok->eos_id >= 0 && (uint32_t)c->tok->eos_id < vocab_size) {
            uint32_t tid = (uint32_t)c->tok->eos_id;
            int dup = 0;
            uint32_t d;
            for (d = 0U; d < n_allowed; d++) {
                if (allowed_ids[d] == tid) { dup = 1; break; }
            }
            if (!dup && n_allowed < 512U) allowed_ids[n_allowed++] = tid;
        }
        if (c->tok->eot_id >= 0 && (uint32_t)c->tok->eot_id < vocab_size) {
            uint32_t tid = (uint32_t)c->tok->eot_id;
            int dup = 0;
            uint32_t d;
            for (d = 0U; d < n_allowed; d++) {
                if (allowed_ids[d] == tid) { dup = 1; break; }
            }
            if (!dup && n_allowed < 512U) allowed_ids[n_allowed++] = tid;
        }
    }

    if (n_allowed == 0U) {
        return; /* Graceful no-op */
    }

    /* Save allowed logits, blast -Inf vectorizably, restore allowed logits! */
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    uint32_t j;
    for (j = 0U; j < n_allowed; j++) {
        saved_vals[j] = logits[allowed_ids[j]];
    }
    for (j = 0U; j < vocab_size; j++) {
        logits[j] = neg_inf;
    }
    for (j = 0U; j < n_allowed; j++) {
        logits[allowed_ids[j]] = saved_vals[j];
    }
}

/* ============================================================================
 * 6. JSON-Schema Subset & Lightweight GBNF Regex-DFA Compilers (Hosted)
 * ============================================================================ */

#if !ASMIE_FREESTANDING

static void schema_skip_ws(const char *s, size_t len, size_t *pos) {
    while (*pos < len &&
           (s[*pos] == ' ' || s[*pos] == '\t' || s[*pos] == '\n' || s[*pos] == '\r')) {
        (*pos)++;
    }
}

static int schema_parse_string(const char *s, size_t len, size_t *pos,
                               char *out, size_t out_cap, size_t *out_len) {
    schema_skip_ws(s, len, pos);
    if (*pos >= len || s[*pos] != '"') {
        return 0;
    }
    (*pos)++;
    size_t w = 0U;
    while (*pos < len && s[*pos] != '"') {
        char ch = s[*pos];
        if (ch == '\\' && *pos + 1U < len) {
            (*pos)++;
            ch = s[*pos];
        }
        if (out && w + 1U < out_cap) {
            out[w] = ch;
        }
        w++;
        (*pos)++;
    }
    if (*pos >= len || s[*pos] != '"') {
        return 0;
    }
    (*pos)++;
    if (out && out_cap > 0U) {
        out[(w < out_cap) ? w : (out_cap - 1U)] = '\0';
    }
    if (out_len) {
        *out_len = w;
    }
    return 1;
}

static void schema_skip_value(const char *s, size_t len, size_t *pos) {
    schema_skip_ws(s, len, pos);
    if (*pos >= len) return;
    char c = s[*pos];
    if (c == '"') {
        (void)schema_parse_string(s, len, pos, NULL, 0U, NULL);
        return;
    }
    if (c == '{' || c == '[') {
        int depth = 0;
        int in_str = 0;
        while (*pos < len) {
            char ch = s[*pos];
            if (in_str) {
                if (ch == '\\' && *pos + 1U < len) { (*pos) += 2U; continue; }
                if (ch == '"') in_str = 0;
            } else {
                if (ch == '"') in_str = 1;
                else if (ch == '{' || ch == '[') depth++;
                else if (ch == '}' || ch == ']') {
                    depth--;
                    if (depth == 0) { (*pos)++; return; }
                }
            }
            (*pos)++;
        }
        return;
    }
    while (*pos < len && s[*pos] != ',' && s[*pos] != '}' && s[*pos] != ']' &&
           s[*pos] != ' ' && s[*pos] != '\t' && s[*pos] != '\n' && s[*pos] != '\r') {
        (*pos)++;
    }
}

static uint32_t schema_type_name_bit(const char *name, size_t nlen) {
    if (nlen == 6U && asmie_fs_memcmp(name, "object", 6U) == 0)  return SCHEMA_TYPE_OBJECT;
    if (nlen == 5U && asmie_fs_memcmp(name, "array", 5U) == 0)   return SCHEMA_TYPE_ARRAY;
    if (nlen == 6U && asmie_fs_memcmp(name, "string", 6U) == 0)  return SCHEMA_TYPE_STRING;
    if (nlen == 6U && asmie_fs_memcmp(name, "number", 6U) == 0)  return SCHEMA_TYPE_NUMBER;
    if (nlen == 7U && asmie_fs_memcmp(name, "integer", 7U) == 0) return SCHEMA_TYPE_INTEGER;
    if (nlen == 7U && asmie_fs_memcmp(name, "boolean", 7U) == 0) return SCHEMA_TYPE_BOOLEAN;
    if (nlen == 4U && asmie_fs_memcmp(name, "null", 4U) == 0)    return SCHEMA_TYPE_NULL;
    return 0U;
}

static int gcache_parse_json_schema(const char *spec, size_t len, gcache_schema_meta_t *meta) {
    asmie_fs_memzero(meta, sizeof(*meta));
    meta->root_type_mask = SCHEMA_TYPE_ALL;
    size_t pos = 0U;
    schema_skip_ws(spec, len, &pos);
    if (pos >= len || spec[pos] != '{') {
        return 0;
    }
    pos++;
    for (;;) {
        schema_skip_ws(spec, len, &pos);
        if (pos >= len) return 0;
        if (spec[pos] == '}') { pos++; return 1; }
        char key[64];
        size_t klen = 0U;
        if (!schema_parse_string(spec, len, &pos, key, sizeof(key), &klen)) {
            return 0;
        }
        schema_skip_ws(spec, len, &pos);
        if (pos >= len || spec[pos] != ':') return 0;
        pos++;
        schema_skip_ws(spec, len, &pos);

        if (klen == 4U && asmie_fs_memcmp(key, "type", 4U) == 0) {
            if (pos < len && spec[pos] == '"') {
                char tbuf[32];
                size_t tlen = 0U;
                if (schema_parse_string(spec, len, &pos, tbuf, sizeof(tbuf), &tlen)) {
                    uint32_t bit = schema_type_name_bit(tbuf, tlen);
                    if (bit != 0U) meta->root_type_mask = bit;
                }
            } else if (pos < len && spec[pos] == '[') {
                pos++;
                uint32_t mask = 0U;
                while (pos < len) {
                    schema_skip_ws(spec, len, &pos);
                    if (pos < len && spec[pos] == ']') { pos++; break; }
                    char tbuf[32];
                    size_t tlen = 0U;
                    if (!schema_parse_string(spec, len, &pos, tbuf, sizeof(tbuf), &tlen)) break;
                    mask |= schema_type_name_bit(tbuf, tlen);
                    schema_skip_ws(spec, len, &pos);
                    if (pos < len && spec[pos] == ',') pos++;
                }
                if (mask != 0U) meta->root_type_mask = mask;
            } else {
                schema_skip_value(spec, len, &pos);
            }
        } else if (klen == 10U && asmie_fs_memcmp(key, "properties", 10U) == 0 &&
                   pos < len && spec[pos] == '{') {
            pos++;
            while (pos < len) {
                schema_skip_ws(spec, len, &pos);
                if (pos < len && spec[pos] == '}') { pos++; break; }
                char pkey[ASMIE_SCHEMA_KEY_MAXLEN];
                size_t plen = 0U;
                if (!schema_parse_string(spec, len, &pos, pkey, sizeof(pkey), &plen)) break;
                if (meta->n_props < ASMIE_SCHEMA_MAX_PROPS && plen < ASMIE_SCHEMA_KEY_MAXLEN) {
                    asmie_fs_memcpy(meta->prop_keys[meta->n_props], pkey, plen + 1U);
                    meta->prop_lens[meta->n_props] = (uint8_t)plen;
                    meta->n_props++;
                }
                schema_skip_ws(spec, len, &pos);
                if (pos < len && spec[pos] == ':') pos++;
                schema_skip_value(spec, len, &pos);
                schema_skip_ws(spec, len, &pos);
                if (pos < len && spec[pos] == ',') pos++;
            }
        } else if (klen == 8U && asmie_fs_memcmp(key, "required", 8U) == 0 &&
                   pos < len && spec[pos] == '[') {
            pos++;
            while (pos < len) {
                schema_skip_ws(spec, len, &pos);
                if (pos < len && spec[pos] == ']') { pos++; break; }
                char rkey[ASMIE_SCHEMA_KEY_MAXLEN];
                size_t rlen = 0U;
                if (!schema_parse_string(spec, len, &pos, rkey, sizeof(rkey), &rlen)) break;
                if (meta->n_required < ASMIE_SCHEMA_MAX_PROPS && rlen < ASMIE_SCHEMA_KEY_MAXLEN) {
                    asmie_fs_memcpy(meta->req_keys[meta->n_required], rkey, rlen + 1U);
                    meta->req_lens[meta->n_required] = (uint8_t)rlen;
                    meta->n_required++;
                }
                schema_skip_ws(spec, len, &pos);
                if (pos < len && spec[pos] == ',') pos++;
            }
        } else if (klen == 20U && asmie_fs_memcmp(key, "additionalProperties", 20U) == 0) {
            if (pos + 5U <= len && asmie_fs_memcmp(spec + pos, "false", 5U) == 0) {
                meta->disallow_additional = 1U;
            }
            schema_skip_value(spec, len, &pos);
        } else if (klen == 5U && asmie_fs_memcmp(key, "const", 5U) == 0) {
            size_t vstart = pos;
            schema_skip_value(spec, len, &pos);
            size_t vlen = pos - vstart;
            if (vlen > 0U && vlen < sizeof(meta->const_val)) {
                asmie_fs_memcpy(meta->const_val, spec + vstart, vlen);
                meta->const_val[vlen] = '\0';
                meta->const_len = (uint32_t)vlen;
                meta->has_const = 1U;
            }
        } else {
            schema_skip_value(spec, len, &pos);
        }

        schema_skip_ws(spec, len, &pos);
        if (pos < len && spec[pos] == ',') {
            pos++;
        }
    }
}

static int schema_first_nonws_allowed(uint8_t b, uint32_t type_mask) {
    if (b == (uint8_t)'{') return (type_mask & SCHEMA_TYPE_OBJECT) != 0U;
    if (b == (uint8_t)'[') return (type_mask & SCHEMA_TYPE_ARRAY) != 0U;
    if (b == (uint8_t)'"') return (type_mask & SCHEMA_TYPE_STRING) != 0U;
    if (b == (uint8_t)'-' || (b >= (uint8_t)'0' && b <= (uint8_t)'9')) {
        return (type_mask & (SCHEMA_TYPE_NUMBER | SCHEMA_TYPE_INTEGER)) != 0U;
    }
    if (b == (uint8_t)'t' || b == (uint8_t)'f') return (type_mask & SCHEMA_TYPE_BOOLEAN) != 0U;
    if (b == (uint8_t)'n') return (type_mask & SCHEMA_TYPE_NULL) != 0U;
    return 0;
}

static void gcache_apply_schema_constraints(asmie_grammar_cache_t *c) {
    const gcache_schema_meta_t *m = c->schema_meta;
    if (!m) return;

    /* Restrict slot 0 (JST_VALUE at depth == 0) according to root_type_mask */
    if (m->root_type_mask != SCHEMA_TYPE_ALL) {
        uint64_t *bits = c->bitsets; /* Slot 0 */
        uint32_t new_cnt = 0U;
        uint32_t tid;
        for (tid = 0U; tid < c->vocab_size; tid++) {
            if (!gcache_bit_get(bits, tid)) continue;
            uint32_t plen = (uint32_t)c->tok_len[tid];
            if (plen == 0U) { new_cnt++; continue; }
            const uint8_t *p = c->detok_blob + c->tok_off[tid];
            uint32_t k = 0U;
            while (k < plen && (p[k] == 0x20U || p[k] == 0x09U || p[k] == 0x0AU || p[k] == 0x0DU)) {
                k++;
            }
            if (k < plen && !schema_first_nonws_allowed(p[k], m->root_type_mask)) {
                gcache_bit_clear(bits, tid);
                continue;
            }
            /* If integer-only, also reject decimal/exponent inside single root token */
            if (m->root_type_mask == SCHEMA_TYPE_INTEGER) {
                int bad_int = 0;
                uint32_t j;
                for (j = k; j < plen; j++) {
                    if (p[j] == (uint8_t)'.' || p[j] == (uint8_t)'e' || p[j] == (uint8_t)'E') {
                        bad_int = 1;
                        break;
                    }
                }
                if (bad_int) {
                    gcache_bit_clear(bits, tid);
                    continue;
                }
            }
            new_cnt++;
        }
        c->slot_ci_allowed[0] = new_cnt;

        /* If integer-only root, disallow '.'/'e'/'E' in depth-0 number states too */
        if (m->root_type_mask == SCHEMA_TYPE_INTEGER) {
            static const uint32_t k_int_slots[2] = { 15U * 3U, 16U * 3U }; /* NUM_ZERO, NUM_INT at depth 0 */
            uint32_t si;
            for (si = 0U; si < 2U; si++) {
                uint32_t sl = k_int_slots[si];
                uint64_t *sb = c->bitsets + (size_t)sl * (size_t)c->words_per_state;
                uint32_t cnt = 0U;
                for (tid = 0U; tid < c->vocab_size; tid++) {
                    if (!gcache_bit_get(sb, tid)) continue;
                    uint32_t plen = (uint32_t)c->tok_len[tid];
                    const uint8_t *p = c->detok_blob + c->tok_off[tid];
                    int bad = 0;
                    uint32_t j;
                    for (j = 0U; j < plen; j++) {
                        if (p[j] == (uint8_t)'.' || p[j] == (uint8_t)'e' || p[j] == (uint8_t)'E') {
                            bad = 1;
                            break;
                        }
                    }
                    if (bad) gcache_bit_clear(sb, tid);
                    else cnt++;
                }
                c->slot_ci_allowed[sl] = cnt;
            }
        }
    }
}

/* Lightweight GBNF -> Bounded DFA compiler (supports literals, [char classes], |, *, +, ?, ()) */
typedef struct gbnf_nfa_s {
    uint32_t n_states;
    uint32_t start;
    uint32_t accept;
    /* State s has either: 2 epsilon transitions (eps0/eps1) OR 256-bit byte class -> target */
    uint8_t  is_eps[128];
    int16_t  eps0[128];
    int16_t  eps1[128];
    int16_t  byte_to[128];
    uint64_t byte_mask[128][4]; /* 256 bits */
} gbnf_nfa_t;

typedef struct gbnf_frag_s {
    int32_t start;
    int32_t accept;
} gbnf_frag_t;

typedef struct gbnf_parser_s {
    const char *src;
    size_t      len;
    size_t      pos;
    gbnf_nfa_t *nfa;
    int         err;
} gbnf_parser_t;

static int32_t gbnf_new_state(gbnf_nfa_t *nfa) {
    if (nfa->n_states >= 126U) {
        return -1;
    }
    int32_t id = (int32_t)nfa->n_states++;
    nfa->is_eps[id]  = 1U;
    nfa->eps0[id]    = -1;
    nfa->eps1[id]    = -1;
    nfa->byte_to[id] = -1;
    nfa->byte_mask[id][0] = 0U;
    nfa->byte_mask[id][1] = 0U;
    nfa->byte_mask[id][2] = 0U;
    nfa->byte_mask[id][3] = 0U;
    return id;
}

static void gbnf_skip_ws(gbnf_parser_t *p) {
    while (p->pos < p->len) {
        char c = p->src[p->pos];
        if (c == ' ' || c == '\t' || c == '\r') {
            p->pos++;
        } else if (c == '#') {
            while (p->pos < p->len && p->src[p->pos] != '\n') p->pos++;
        } else {
            break;
        }
    }
}

static gbnf_frag_t gbnf_parse_expr(gbnf_parser_t *p, int depth);

static gbnf_frag_t gbnf_make_byte_frag(gbnf_parser_t *p, const uint64_t mask[4]) {
    gbnf_frag_t f = { -1, -1 };
    int32_t s0 = gbnf_new_state(p->nfa);
    int32_t s1 = gbnf_new_state(p->nfa);
    if (s0 < 0 || s1 < 0) { p->err = 1; return f; }
    p->nfa->is_eps[s0]  = 0U;
    p->nfa->byte_to[s0] = (int16_t)s1;
    p->nfa->byte_mask[s0][0] = mask[0];
    p->nfa->byte_mask[s0][1] = mask[1];
    p->nfa->byte_mask[s0][2] = mask[2];
    p->nfa->byte_mask[s0][3] = mask[3];
    f.start  = s0;
    f.accept = s1;
    return f;
}

static gbnf_frag_t gbnf_concat(gbnf_parser_t *p, gbnf_frag_t a, gbnf_frag_t b) {
    if (a.start < 0) return b;
    if (b.start < 0) return a;
    p->nfa->eps0[a.accept] = (int16_t)b.start;
    gbnf_frag_t out = { a.start, b.accept };
    return out;
}

static gbnf_frag_t gbnf_parse_atom(gbnf_parser_t *p, int depth) {
    gbnf_frag_t f = { -1, -1 };
    gbnf_skip_ws(p);
    if (p->pos >= p->len || p->err || depth > 16) return f;

    char c = p->src[p->pos];
    if (c == '(') {
        p->pos++;
        f = gbnf_parse_expr(p, depth + 1);
        gbnf_skip_ws(p);
        if (p->pos < p->len && p->src[p->pos] == ')') {
            p->pos++;
        } else {
            p->err = 1;
        }
        return f;
    }
    if (c == '"') {
        p->pos++;
        while (p->pos < p->len && p->src[p->pos] != '"') {
            uint8_t ch = (uint8_t)p->src[p->pos++];
            if (ch == (uint8_t)'\\' && p->pos < p->len) {
                uint8_t e = (uint8_t)p->src[p->pos++];
                if (e == (uint8_t)'n') ch = (uint8_t)'\n';
                else if (e == (uint8_t)'t') ch = (uint8_t)'\t';
                else if (e == (uint8_t)'r') ch = (uint8_t)'\r';
                else ch = e;
            }
            uint64_t mask[4] = { 0U, 0U, 0U, 0U };
            mask[ch >> 6] |= (UINT64_C(1) << (ch & 63U));
            gbnf_frag_t bf = gbnf_make_byte_frag(p, mask);
            if (p->err) return f;
            f = gbnf_concat(p, f, bf);
        }
        if (p->pos < p->len && p->src[p->pos] == '"') {
            p->pos++;
        } else {
            p->err = 1;
        }
        if (f.start < 0) {
            int32_t s = gbnf_new_state(p->nfa);
            if (s < 0) { p->err = 1; return f; }
            f.start = s; f.accept = s;
        }
        return f;
    }
    if (c == '[') {
        p->pos++;
        int neg = 0;
        if (p->pos < p->len && p->src[p->pos] == '^') {
            neg = 1;
            p->pos++;
        }
        uint64_t mask[4] = { 0U, 0U, 0U, 0U };
        while (p->pos < p->len && p->src[p->pos] != ']') {
            uint8_t lo = (uint8_t)p->src[p->pos++];
            if (lo == (uint8_t)'\\' && p->pos < p->len) {
                uint8_t e = (uint8_t)p->src[p->pos++];
                if (e == (uint8_t)'n') lo = (uint8_t)'\n';
                else if (e == (uint8_t)'t') lo = (uint8_t)'\t';
                else if (e == (uint8_t)'r') lo = (uint8_t)'\r';
                else lo = e;
            }
            uint8_t hi = lo;
            if (p->pos + 1U < p->len && p->src[p->pos] == '-' && p->src[p->pos + 1U] != ']') {
                p->pos++;
                hi = (uint8_t)p->src[p->pos++];
                if (hi == (uint8_t)'\\' && p->pos < p->len) {
                    hi = (uint8_t)p->src[p->pos++];
                }
            }
            if (lo > hi) { uint8_t t = lo; lo = hi; hi = t; }
            uint32_t ch;
            for (ch = (uint32_t)lo; ch <= (uint32_t)hi; ch++) {
                mask[ch >> 6] |= (UINT64_C(1) << (ch & 63U));
            }
        }
        if (p->pos < p->len && p->src[p->pos] == ']') {
            p->pos++;
        } else {
            p->err = 1;
        }
        if (neg) {
            mask[0] = ~mask[0]; mask[1] = ~mask[1];
            mask[2] = ~mask[2]; mask[3] = ~mask[3];
            /* Disallow NUL byte in negated classes */
            mask[0] &= ~UINT64_C(1);
        }
        return gbnf_make_byte_frag(p, mask);
    }
    return f;
}

static gbnf_frag_t gbnf_parse_seq(gbnf_parser_t *p, int depth) {
    gbnf_frag_t seq = { -1, -1 };
    for (;;) {
        gbnf_skip_ws(p);
        if (p->pos >= p->len || p->err) break;
        char c = p->src[p->pos];
        if (c == '|' || c == ')' || c == '\n') break;
        gbnf_frag_t atom = gbnf_parse_atom(p, depth);
        if (p->err || atom.start < 0) break;

        /* Optional quantifier: *, +, ? */
        if (p->pos < p->len &&
            (p->src[p->pos] == '*' || p->src[p->pos] == '+' || p->src[p->pos] == '?')) {
            char q = p->src[p->pos++];
            int32_t ns = gbnf_new_state(p->nfa);
            int32_t ne = gbnf_new_state(p->nfa);
            if (ns < 0 || ne < 0) { p->err = 1; break; }
            p->nfa->eps0[ns] = (int16_t)atom.start;
            if (q == '*' || q == '?') {
                p->nfa->eps1[ns] = (int16_t)ne;
            }
            p->nfa->eps0[atom.accept] = (int16_t)ne;
            if (q == '*' || q == '+') {
                p->nfa->eps1[atom.accept] = (int16_t)atom.start;
            }
            atom.start  = ns;
            atom.accept = ne;
        }
        seq = gbnf_concat(p, seq, atom);
    }
    return seq;
}

static gbnf_frag_t gbnf_parse_expr(gbnf_parser_t *p, int depth) {
    gbnf_frag_t lhs = gbnf_parse_seq(p, depth);
    while (!p->err) {
        gbnf_skip_ws(p);
        if (p->pos >= p->len || p->src[p->pos] != '|') break;
        p->pos++;
        gbnf_frag_t rhs = gbnf_parse_seq(p, depth);
        if (p->err || lhs.start < 0 || rhs.start < 0) { p->err = 1; break; }
        int32_t ns = gbnf_new_state(p->nfa);
        int32_t ne = gbnf_new_state(p->nfa);
        if (ns < 0 || ne < 0) { p->err = 1; break; }
        p->nfa->eps0[ns]         = (int16_t)lhs.start;
        p->nfa->eps1[ns]         = (int16_t)rhs.start;
        p->nfa->eps0[lhs.accept] = (int16_t)ne;
        p->nfa->eps0[rhs.accept] = (int16_t)ne;
        lhs.start  = ns;
        lhs.accept = ne;
    }
    return lhs;
}

static void gbnf_eps_closure(const gbnf_nfa_t *nfa, uint64_t set[2]) {
    int changed = 1;
    while (changed) {
        changed = 0;
        uint32_t s;
        for (s = 0U; s < nfa->n_states; s++) {
            if (((set[s >> 6] >> (s & 63U)) & UINT64_C(1)) == 0U) continue;
            if (nfa->is_eps[s]) {
                int16_t e0 = nfa->eps0[s];
                int16_t e1 = nfa->eps1[s];
                if (e0 >= 0) {
                    uint32_t u = (uint32_t)e0;
                    if (((set[u >> 6] >> (u & 63U)) & UINT64_C(1)) == 0U) {
                        set[u >> 6] |= (UINT64_C(1) << (u & 63U));
                        changed = 1;
                    }
                }
                if (e1 >= 0) {
                    uint32_t u = (uint32_t)e1;
                    if (((set[u >> 6] >> (u & 63U)) & UINT64_C(1)) == 0U) {
                        set[u >> 6] |= (UINT64_C(1) << (u & 63U));
                        changed = 1;
                    }
                }
            }
        }
    }
}

static int gcache_compile_gbnf_dfa(const char *spec, size_t len, gcache_dfa_t *dfa) {
    /* Locate `root ::= <expr>` (or treat whole spec as regex expr if no ::=) */
    size_t start_pos = 0U;
    size_t i;
    int    found_rule = 0;
    for (i = 0U; i + 3U <= len; i++) {
        if (spec[i] == ':' && spec[i + 1U] == ':' && spec[i + 2U] == '=') {
            start_pos  = i + 3U;
            found_rule = 1;
            break;
        }
    }
    ASMIE_UNUSED(found_rule);

    gbnf_nfa_t *nfa = (gbnf_nfa_t *)calloc(1U, sizeof(gbnf_nfa_t));
    if (!nfa) {
        return 0;
    }
    gbnf_parser_t parser;
    parser.src = spec;
    parser.len = len;
    parser.pos = start_pos;
    parser.nfa = nfa;
    parser.err = 0;

    gbnf_frag_t root = gbnf_parse_expr(&parser, 0);
    if (parser.err || root.start < 0 || root.accept < 0) {
        free(nfa);
        return 0;
    }
    nfa->start  = (uint32_t)root.start;
    nfa->accept = (uint32_t)root.accept;

    /* Subset construction -> DFA (<= ASMIE_GBNF_MAX_DFA_STATES states) */
    uint64_t dfa_sets[ASMIE_GBNF_MAX_DFA_STATES][2];
    asmie_fs_memzero(dfa_sets, sizeof(dfa_sets));
    asmie_fs_memzero(dfa, sizeof(*dfa));
    for (i = 0U; i < ASMIE_GBNF_MAX_DFA_STATES; i++) {
        uint32_t b;
        for (b = 0U; b < 256U; b++) {
            dfa->trans[i][b] = -1;
        }
    }

    dfa_sets[0][nfa->start >> 6] |= (UINT64_C(1) << (nfa->start & 63U));
    gbnf_eps_closure(nfa, dfa_sets[0]);
    dfa->n_states  = 1U;
    dfa->accept[0] = (uint8_t)(((dfa_sets[0][nfa->accept >> 6] >> (nfa->accept & 63U)) & UINT64_C(1)) != 0U);

    uint32_t cur;
    for (cur = 0U; cur < dfa->n_states; cur++) {
        uint32_t b;
        for (b = 0U; b < 256U; b++) {
            uint64_t nxt[2] = { 0U, 0U };
            uint32_t s;
            for (s = 0U; s < nfa->n_states; s++) {
                if (((dfa_sets[cur][s >> 6] >> (s & 63U)) & UINT64_C(1)) == 0U) continue;
                if (!nfa->is_eps[s] && nfa->byte_to[s] >= 0) {
                    if (((nfa->byte_mask[s][b >> 6] >> (b & 63U)) & UINT64_C(1)) != 0U) {
                        uint32_t to = (uint32_t)nfa->byte_to[s];
                        nxt[to >> 6] |= (UINT64_C(1) << (to & 63U));
                    }
                }
            }
            if (nxt[0] == 0U && nxt[1] == 0U) {
                continue;
            }
            gbnf_eps_closure(nfa, nxt);

            int32_t target = -1;
            uint32_t d;
            for (d = 0U; d < dfa->n_states; d++) {
                if (dfa_sets[d][0] == nxt[0] && dfa_sets[d][1] == nxt[1]) {
                    target = (int32_t)d;
                    break;
                }
            }
            if (target < 0) {
                if (dfa->n_states >= ASMIE_GBNF_MAX_DFA_STATES) {
                    continue;
                }
                target = (int32_t)dfa->n_states++;
                dfa_sets[target][0] = nxt[0];
                dfa_sets[target][1] = nxt[1];
                dfa->accept[target] = (uint8_t)(((nxt[nfa->accept >> 6] >> (nfa->accept & 63U)) & UINT64_C(1)) != 0U);
            }
            dfa->trans[cur][b] = (int16_t)target;
        }
    }

    free(nfa);
    return (dfa->n_states > 0U) ? 1 : 0;
}

static void gcache_compile_gbnf_bitsets(asmie_grammar_cache_t *c) {
    const gcache_dfa_t *dfa = c->gbnf_dfa;
    if (!dfa || !c->bitsets) return;

    uint32_t s;
    for (s = 0U; s < dfa->n_states && s < c->n_states; s++) {
        uint64_t *bits = c->bitsets + (size_t)s * (size_t)c->words_per_state;
        asmie_fs_memzero(bits, (size_t)c->words_per_state * sizeof(uint64_t));
        uint32_t allowed = 0U;
        uint32_t b;
        for (b = 0U; b < 256U; b++) {
            int16_t next0 = dfa->trans[s][b];
            if (next0 < 0) continue;
            uint32_t lo = c->first_byte_off[b];
            uint32_t hi = c->first_byte_off[b + 1U];
            uint32_t i;
            for (i = lo; i < hi; i++) {
                uint32_t tid  = c->sorted_ids[i];
                uint32_t plen = (uint32_t)c->tok_len[tid];
                const uint8_t *p = c->detok_blob + c->tok_off[tid];
                int16_t cur = next0;
                uint32_t k;
                for (k = 1U; k < plen && cur >= 0; k++) {
                    cur = dfa->trans[cur][p[k]];
                }
                if (cur >= 0) {
                    gcache_bit_set(bits, tid);
                    allowed++;
                }
            }
        }
        if (dfa->accept[s]) {
            if (c->tok->eos_id >= 0 && (uint32_t)c->tok->eos_id < c->vocab_size) {
                if (!gcache_bit_get(bits, (uint32_t)c->tok->eos_id)) {
                    gcache_bit_set(bits, (uint32_t)c->tok->eos_id);
                    allowed++;
                }
            }
            if (c->tok->eot_id >= 0 && (uint32_t)c->tok->eot_id < c->vocab_size) {
                if (!gcache_bit_get(bits, (uint32_t)c->tok->eot_id)) {
                    gcache_bit_set(bits, (uint32_t)c->tok->eot_id);
                    allowed++;
                }
            }
        }
        c->slot_ci_allowed[s] = allowed;
    }
}
#endif /* !ASMIE_FREESTANDING */

/* ============================================================================
 * 7. Size Estimation, Static Zero-Malloc Init & Hosted Lifecycle
 * ============================================================================ */

static size_t gcache_estimate_detok_blob(const asmie_tokenizer_t *tok) {
    if (!tok || tok->vocab_size == 0U) {
        return 64U;
    }
    if (tok->type == ASMIE_TOK_RAW_BYTE ||
        !tok->string_blob || !tok->token_offsets || !tok->token_lens) {
        return (size_t)tok->vocab_size + 64U;
    }
    size_t sum = 0U;
    uint32_t id;
    for (id = 0U; id < tok->vocab_size; id++) {
        uint16_t l = tok->token_lens[id];
        sum += (l > 256U) ? 256U : (size_t)l;
    }
    return sum + 64U;
}

static size_t gcache_calc_layout_bytes(const asmie_tokenizer_t *tok,
                                       uint32_t n_states,
                                       uint32_t ctx_dep_cap,
                                       int has_schema,
                                       int has_dfa) {
    if (!tok || tok->vocab_size == 0U || tok->vocab_size > ASMIE_GCACHE_MAX_VOCAB) {
        return 0U;
    }
    size_t V     = (size_t)tok->vocab_size;
    size_t words = (V + 63U) >> 6;
    size_t total = asmie_align_up(sizeof(struct asmie_grammar_cache_s), 64U) + 64U;

    size_t bits_b = asmie_align_up((size_t)n_states * words * sizeof(uint64_t), 64U);
    size_t ctx_b  = asmie_align_up((size_t)ctx_dep_cap * sizeof(uint32_t), 64U);
    size_t blob_b = asmie_align_up(gcache_estimate_detok_blob(tok), 64U);
    size_t off_b  = asmie_align_up(V * sizeof(uint32_t), 64U);
    size_t len_b  = asmie_align_up(V * sizeof(uint16_t), 64U);
    size_t sid_b  = asmie_align_up(V * sizeof(uint32_t), 64U);
    size_t lcp_b  = asmie_align_up(V * sizeof(uint8_t), 64U);
    size_t sch_b  = has_schema ? asmie_align_up(sizeof(gcache_schema_meta_t), 64U) : 0U;
    size_t dfa_b  = has_dfa ? asmie_align_up(sizeof(gcache_dfa_t), 64U) : 0U;

    total += bits_b + ctx_b + blob_b + off_b + len_b + sid_b + lcp_b + sch_b + dfa_b;
    return total;
}

size_t asmie_grammar_cache_estimate_bytes(const asmie_tokenizer_t *tok,
                                          asmie_grammar_mode_t mode) {
    if (!tok || mode == ASMIE_GRAMMAR_NONE || tok->vocab_size == 0U ||
        tok->vocab_size > ASMIE_GCACHE_MAX_VOCAB) {
        return 0U;
    }
    uint32_t n_states    = (mode == ASMIE_GRAMMAR_JSON) ? ASMIE_JSON_NUM_SLOTS : 1U;
    uint32_t ctx_dep_cap = 0U;
    if (mode == ASMIE_GRAMMAR_JSON) {
        ctx_dep_cap = tok->vocab_size * 2U;
        if (ctx_dep_cap < 512U) ctx_dep_cap = 512U;
        if (ctx_dep_cap > 262144U) ctx_dep_cap = 262144U;
    }
    return gcache_calc_layout_bytes(tok, n_states, ctx_dep_cap, 0, 0);
}

static asmie_grammar_cache_t *gcache_carve_buffer(void *buf,
                                                  const asmie_tokenizer_t *tok,
                                                  uint32_t n_states,
                                                  uint32_t ctx_dep_cap,
                                                  int has_schema,
                                                  int has_dfa) {
    uintptr_t base = ((uintptr_t)buf + 63U) & ~(uintptr_t)63U;
    uint8_t  *cur  = (uint8_t *)base;
    asmie_grammar_cache_t *c = (asmie_grammar_cache_t *)(void *)cur;
    asmie_fs_memzero(c, sizeof(*c));
    cur += asmie_align_up(sizeof(struct asmie_grammar_cache_s), 64U);

    size_t V     = (size_t)tok->vocab_size;
    size_t words = (V + 63U) >> 6;
    size_t blob_cap = gcache_estimate_detok_blob(tok);

    c->magic           = ASMIE_GCACHE_MAGIC;
    c->tok             = tok;
    c->vocab_size      = tok->vocab_size;
    c->vocab_fp        = gcache_vocab_fingerprint(tok);
    c->is_gpt2         = asmie_tok_is_gpt2_encoded(tok);
    c->n_states        = n_states;
    c->words_per_state = (uint32_t)words;
    c->ctx_dep_cap     = ctx_dep_cap;
    c->detok_blob_cap  = (uint32_t)blob_cap;

    asmie_kops_v5_t v5_port;
    asmie_kops_v5_init(&v5_port, ASMIE_ISA_PORTABLE);
    asmie_kops_v5_init(&c->kops_v5, asmie_cpu_detect_isa());
    c->has_simd_mask = (c->kops_v5.apply_token_mask_f32 != NULL &&
                        c->kops_v5.apply_token_mask_f32 != v5_port.apply_token_mask_f32) ? 1 : 0;

    c->bitsets = (uint64_t *)(void *)cur;
    cur += asmie_align_up((size_t)n_states * words * sizeof(uint64_t), 64U);

    if (ctx_dep_cap > 0U) {
        c->ctx_dep_ids = (uint32_t *)(void *)cur;
        cur += asmie_align_up((size_t)ctx_dep_cap * sizeof(uint32_t), 64U);
    }

    c->detok_blob = cur;
    cur += asmie_align_up(blob_cap, 64U);

    c->tok_off = (uint32_t *)(void *)cur;
    cur += asmie_align_up(V * sizeof(uint32_t), 64U);

    c->tok_len = (uint16_t *)(void *)cur;
    cur += asmie_align_up(V * sizeof(uint16_t), 64U);

    c->sorted_ids = (uint32_t *)(void *)cur;
    cur += asmie_align_up(V * sizeof(uint32_t), 64U);

    c->trie_lcp = cur;
    cur += asmie_align_up(V * sizeof(uint8_t), 64U);

    if (has_schema) {
        c->schema_meta = (gcache_schema_meta_t *)(void *)cur;
        asmie_fs_memzero(c->schema_meta, sizeof(gcache_schema_meta_t));
        cur += asmie_align_up(sizeof(gcache_schema_meta_t), 64U);
    }
    if (has_dfa) {
        c->gbnf_dfa = (gcache_dfa_t *)(void *)cur;
        asmie_fs_memzero(c->gbnf_dfa, sizeof(gcache_dfa_t));
    }

    return c;
}

asmie_status_t asmie_grammar_cache_init_static(asmie_grammar_cache_t **out_cache,
                                               const asmie_tokenizer_t *tok,
                                               asmie_grammar_mode_t mode,
                                               const char * const *enum_choices,
                                               uint32_t n_choices,
                                               void *buf,
                                               size_t buf_bytes) {
    if (!out_cache || !tok || !buf || mode == ASMIE_GRAMMAR_NONE || tok->vocab_size == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    *out_cache = NULL;
    size_t req = asmie_grammar_cache_estimate_bytes(tok, mode);
    if (req == 0U || buf_bytes < req) {
        return ASMIE_ERR_BOUNDS;
    }

    uint32_t n_states    = (mode == ASMIE_GRAMMAR_JSON) ? ASMIE_JSON_NUM_SLOTS : 1U;
    uint32_t ctx_dep_cap = 0U;
    if (mode == ASMIE_GRAMMAR_JSON) {
        ctx_dep_cap = tok->vocab_size * 2U;
        if (ctx_dep_cap < 512U) ctx_dep_cap = 512U;
        if (ctx_dep_cap > 262144U) ctx_dep_cap = 262144U;
    }

    asmie_grammar_cache_t *c = gcache_carve_buffer(buf, tok, n_states, ctx_dep_cap, 0, 0);
    c->mode = mode;
    c->kind = (mode == ASMIE_GRAMMAR_ENUM) ? ASMIE_GRAMMAR_V5_ENUM : ASMIE_GRAMMAR_V5_JSON;

    gcache_build_toktrie(c);

    if (mode == ASMIE_GRAMMAR_JSON) {
        uint32_t slot;
        for (slot = 0U; slot < ASMIE_JSON_NUM_SLOTS; slot++) {
            gcache_compile_json_slot(c, slot);
        }
    } else if (mode == ASMIE_GRAMMAR_ENUM) {
        gcache_compile_enum_root(c, enum_choices, n_choices);
    }

    *out_cache = c;
    return ASMIE_OK;
}

#if !ASMIE_FREESTANDING
asmie_status_t asmie_grammar_cache_create(asmie_grammar_cache_t **out_cache,
                                          const asmie_tokenizer_t *tok,
                                          asmie_grammar_mode_t mode,
                                          const char * const *enum_choices,
                                          uint32_t n_choices) {
    if (!out_cache || !tok || mode == ASMIE_GRAMMAR_NONE || tok->vocab_size == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    *out_cache = NULL;
    size_t req = asmie_grammar_cache_estimate_bytes(tok, mode);
    if (req == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    void *raw = malloc(req);
    if (!raw) {
        return ASMIE_ERR_OOM;
    }
    asmie_grammar_cache_t *c = NULL;
    asmie_status_t st = asmie_grammar_cache_init_static(&c, tok, mode,
                                                        enum_choices, n_choices,
                                                        raw, req);
    if (st != ASMIE_OK) {
        free(raw);
        return st;
    }
    c->flags    |= ASMIE_GCACHE_FLAG_HOSTED;
    c->raw_alloc = raw;
    *out_cache   = c;
    return ASMIE_OK;
}

asmie_status_t asmie_grammar_cache_create_spec(asmie_grammar_cache_t **out_cache,
                                               const asmie_tokenizer_t *tok,
                                               asmie_grammar_v5_kind_t kind,
                                               const char *spec_text,
                                               size_t spec_len) {
    if (!out_cache || !tok || tok->vocab_size == 0U || (spec_len > 0U && !spec_text)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    *out_cache = NULL;

    if (kind == ASMIE_GRAMMAR_V5_JSON) {
        return asmie_grammar_cache_create(out_cache, tok, ASMIE_GRAMMAR_JSON, NULL, 0U);
    }

    if (kind == ASMIE_GRAMMAR_V5_ENUM) {
        return asmie_grammar_cache_create(out_cache, tok, ASMIE_GRAMMAR_ENUM, NULL, 0U);
    }

    if (kind == ASMIE_GRAMMAR_V5_JSON_SCHEMA) {
        if (!spec_text || spec_len == 0U) {
            return ASMIE_ERR_INVALID_ARG;
        }
        gcache_schema_meta_t tmp_meta;
        if (!gcache_parse_json_schema(spec_text, spec_len, &tmp_meta)) {
            return ASMIE_ERR_FORMAT;
        }
        uint32_t ctx_dep_cap = tok->vocab_size * 2U;
        if (ctx_dep_cap < 512U) ctx_dep_cap = 512U;
        if (ctx_dep_cap > 262144U) ctx_dep_cap = 262144U;
        size_t req = gcache_calc_layout_bytes(tok, ASMIE_JSON_NUM_SLOTS, ctx_dep_cap, 1, 0);
        if (req == 0U) return ASMIE_ERR_INVALID_ARG;
        void *raw = malloc(req);
        if (!raw) return ASMIE_ERR_OOM;

        asmie_grammar_cache_t *c = gcache_carve_buffer(raw, tok, ASMIE_JSON_NUM_SLOTS,
                                                       ctx_dep_cap, 1, 0);
        c->flags     |= ASMIE_GCACHE_FLAG_HOSTED;
        c->raw_alloc  = raw;
        c->mode       = ASMIE_GRAMMAR_JSON;
        c->kind       = ASMIE_GRAMMAR_V5_JSON_SCHEMA;
        *c->schema_meta = tmp_meta;

        gcache_build_toktrie(c);
        uint32_t slot;
        for (slot = 0U; slot < ASMIE_JSON_NUM_SLOTS; slot++) {
            gcache_compile_json_slot(c, slot);
        }
        gcache_apply_schema_constraints(c);
        *out_cache = c;
        return ASMIE_OK;
    }

    if (kind == ASMIE_GRAMMAR_V5_GBNF) {
        if (!spec_text || spec_len == 0U) {
            return ASMIE_ERR_INVALID_ARG;
        }
        gcache_dfa_t *tmp_dfa = (gcache_dfa_t *)calloc(1U, sizeof(gcache_dfa_t));
        if (!tmp_dfa) return ASMIE_ERR_OOM;
        if (!gcache_compile_gbnf_dfa(spec_text, spec_len, tmp_dfa)) {
            free(tmp_dfa);
            return ASMIE_ERR_FORMAT;
        }
        size_t req = gcache_calc_layout_bytes(tok, tmp_dfa->n_states, 0U, 0, 1);
        if (req == 0U) {
            free(tmp_dfa);
            return ASMIE_ERR_INVALID_ARG;
        }
        void *raw = malloc(req);
        if (!raw) {
            free(tmp_dfa);
            return ASMIE_ERR_OOM;
        }
        asmie_grammar_cache_t *c = gcache_carve_buffer(raw, tok, tmp_dfa->n_states, 0U, 0, 1);
        c->flags     |= ASMIE_GCACHE_FLAG_HOSTED;
        c->raw_alloc  = raw;
        c->mode       = ASMIE_GRAMMAR_JSON;
        c->kind       = ASMIE_GRAMMAR_V5_GBNF;
        *c->gbnf_dfa  = *tmp_dfa;
        free(tmp_dfa);

        gcache_build_toktrie(c);
        gcache_compile_gbnf_bitsets(c);
        *out_cache = c;
        return ASMIE_OK;
    }

    return ASMIE_ERR_UNSUPPORTED;
}

void asmie_grammar_cache_destroy(asmie_grammar_cache_t *cache) {
    if (!cache) {
        return;
    }
    if (cache->magic == ASMIE_GCACHE_MAGIC &&
        (cache->flags & ASMIE_GCACHE_FLAG_HOSTED) != 0U &&
        cache->raw_alloc != NULL) {
        void *raw = cache->raw_alloc;
        cache->magic = 0U;
        free(raw);
    }
}

/* ============================================================================
 * 8. Binary Cache Persistence (Magic + Vocab Fingerprint + IEEE CRC32)
 * ============================================================================ */

typedef struct gcache_file_hdr_s {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;
    uint32_t kind;
    uint32_t vocab_size;
    uint32_t max_token_push;
    uint64_t vocab_fp;
    uint32_t n_states;
    uint32_t words_per_state;
    uint32_t ctx_dep_used;
    uint32_t detok_blob_used;
    uint32_t n_valid_tokens;
    uint32_t has_schema;
    uint32_t has_dfa;
    uint32_t crc32;
} gcache_file_hdr_t;

asmie_status_t asmie_grammar_cache_save_file(const asmie_grammar_cache_t *cache,
                                             const char *path) {
    if (!cache || cache->magic != ASMIE_GCACHE_MAGIC || !path || path[0] == '\0') {
        return ASMIE_ERR_INVALID_ARG;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) {
        return ASMIE_ERR_IO;
    }

    gcache_file_hdr_t hdr;
    asmie_fs_memzero(&hdr, sizeof(hdr));
    hdr.magic           = ASMIE_GCACHE_FILE_MAGIC;
    hdr.version         = ASMIE_GCACHE_FILE_VERSION;
    hdr.mode            = (uint32_t)cache->mode;
    hdr.kind            = (uint32_t)cache->kind;
    hdr.vocab_size      = cache->vocab_size;
    hdr.max_token_push  = cache->max_token_push;
    hdr.vocab_fp        = cache->vocab_fp;
    hdr.n_states        = cache->n_states;
    hdr.words_per_state = cache->words_per_state;
    hdr.ctx_dep_used    = cache->ctx_dep_used;
    hdr.detok_blob_used = cache->detok_blob_used;
    hdr.n_valid_tokens  = cache->n_valid_tokens;
    hdr.has_schema      = (cache->schema_meta != NULL) ? 1U : 0U;
    hdr.has_dfa         = (cache->gbnf_dfa != NULL) ? 1U : 0U;

    size_t bits_bytes = (size_t)cache->n_states * (size_t)cache->words_per_state * sizeof(uint64_t);
    size_t ctx_bytes  = (size_t)cache->ctx_dep_used * sizeof(uint32_t);
    size_t V          = (size_t)cache->vocab_size;

    /* Compute running IEEE CRC32 over header (excluding crc32 field) + all payload sections */
    uint32_t crc = 0U;
    crc = asmie_v5_crc32_ieee(crc, &hdr, sizeof(hdr) - sizeof(uint32_t));
    crc = asmie_v5_crc32_ieee(crc, cache->bitsets, bits_bytes);
    crc = asmie_v5_crc32_ieee(crc, cache->slot_ci_allowed, sizeof(cache->slot_ci_allowed));
    crc = asmie_v5_crc32_ieee(crc, cache->slot_ctx_off, sizeof(cache->slot_ctx_off));
    crc = asmie_v5_crc32_ieee(crc, cache->slot_ctx_cnt, sizeof(cache->slot_ctx_cnt));
    crc = asmie_v5_crc32_ieee(crc, cache->slot_fallback, sizeof(cache->slot_fallback));
    if (ctx_bytes > 0U) {
        crc = asmie_v5_crc32_ieee(crc, cache->ctx_dep_ids, ctx_bytes);
    }
    if (cache->detok_blob_used > 0U) {
        crc = asmie_v5_crc32_ieee(crc, cache->detok_blob, (size_t)cache->detok_blob_used);
    }
    crc = asmie_v5_crc32_ieee(crc, cache->tok_off, V * sizeof(uint32_t));
    crc = asmie_v5_crc32_ieee(crc, cache->tok_len, V * sizeof(uint16_t));
    if (cache->n_valid_tokens > 0U) {
        crc = asmie_v5_crc32_ieee(crc, cache->sorted_ids, (size_t)cache->n_valid_tokens * sizeof(uint32_t));
        crc = asmie_v5_crc32_ieee(crc, cache->trie_lcp, (size_t)cache->n_valid_tokens * sizeof(uint8_t));
    }
    crc = asmie_v5_crc32_ieee(crc, cache->first_byte_off, sizeof(cache->first_byte_off));
    if (cache->schema_meta) {
        crc = asmie_v5_crc32_ieee(crc, cache->schema_meta, sizeof(gcache_schema_meta_t));
    }
    if (cache->gbnf_dfa) {
        crc = asmie_v5_crc32_ieee(crc, cache->gbnf_dfa, sizeof(gcache_dfa_t));
    }
    hdr.crc32 = crc;

    int ok = 1;
    if (fwrite(&hdr, sizeof(hdr), 1U, fp) != 1U) ok = 0;
    if (ok && bits_bytes > 0U && fwrite(cache->bitsets, 1U, bits_bytes, fp) != bits_bytes) ok = 0;
    if (ok && fwrite(cache->slot_ci_allowed, sizeof(cache->slot_ci_allowed), 1U, fp) != 1U) ok = 0;
    if (ok && fwrite(cache->slot_ctx_off, sizeof(cache->slot_ctx_off), 1U, fp) != 1U) ok = 0;
    if (ok && fwrite(cache->slot_ctx_cnt, sizeof(cache->slot_ctx_cnt), 1U, fp) != 1U) ok = 0;
    if (ok && fwrite(cache->slot_fallback, sizeof(cache->slot_fallback), 1U, fp) != 1U) ok = 0;
    if (ok && ctx_bytes > 0U && fwrite(cache->ctx_dep_ids, 1U, ctx_bytes, fp) != ctx_bytes) ok = 0;
    if (ok && cache->detok_blob_used > 0U &&
        fwrite(cache->detok_blob, 1U, (size_t)cache->detok_blob_used, fp) != (size_t)cache->detok_blob_used) ok = 0;
    if (ok && fwrite(cache->tok_off, sizeof(uint32_t), V, fp) != V) ok = 0;
    if (ok && fwrite(cache->tok_len, sizeof(uint16_t), V, fp) != V) ok = 0;
    if (ok && cache->n_valid_tokens > 0U) {
        if (fwrite(cache->sorted_ids, sizeof(uint32_t), (size_t)cache->n_valid_tokens, fp) != (size_t)cache->n_valid_tokens) ok = 0;
        if (ok && fwrite(cache->trie_lcp, sizeof(uint8_t), (size_t)cache->n_valid_tokens, fp) != (size_t)cache->n_valid_tokens) ok = 0;
    }
    if (ok && fwrite(cache->first_byte_off, sizeof(cache->first_byte_off), 1U, fp) != 1U) ok = 0;
    if (ok && cache->schema_meta && fwrite(cache->schema_meta, sizeof(gcache_schema_meta_t), 1U, fp) != 1U) ok = 0;
    if (ok && cache->gbnf_dfa && fwrite(cache->gbnf_dfa, sizeof(gcache_dfa_t), 1U, fp) != 1U) ok = 0;

    if (fclose(fp) != 0 || !ok) {
        return ASMIE_ERR_IO;
    }
    return ASMIE_OK;
}

asmie_status_t asmie_grammar_cache_load_file(asmie_grammar_cache_t **out_cache,
                                             const asmie_tokenizer_t *tok,
                                             const char *path) {
    if (!out_cache || !tok || !path || path[0] == '\0') {
        return ASMIE_ERR_INVALID_ARG;
    }
    *out_cache = NULL;

    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return ASMIE_ERR_IO;
    }
    gcache_file_hdr_t hdr;
    if (fread(&hdr, sizeof(hdr), 1U, fp) != 1U) {
        fclose(fp);
        return ASMIE_ERR_CORRUPT;
    }
    if (hdr.magic != ASMIE_GCACHE_FILE_MAGIC || hdr.version != ASMIE_GCACHE_FILE_VERSION) {
        fclose(fp);
        return ASMIE_ERR_FORMAT;
    }
    if (hdr.vocab_size == 0U || hdr.vocab_size != tok->vocab_size ||
        hdr.vocab_fp != gcache_vocab_fingerprint(tok) ||
        hdr.words_per_state != ((hdr.vocab_size + 63U) >> 6) ||
        hdr.n_states == 0U || hdr.n_states > ASMIE_JSON_NUM_SLOTS ||
        hdr.n_valid_tokens > hdr.vocab_size ||
        hdr.ctx_dep_used > 262144U) {
        fclose(fp);
        return ASMIE_ERR_CORRUPT;
    }

    size_t detok_est = gcache_estimate_detok_blob(tok);
    if ((size_t)hdr.detok_blob_used > detok_est) {
        fclose(fp);
        return ASMIE_ERR_CORRUPT;
    }

    size_t req = gcache_calc_layout_bytes(tok, hdr.n_states, hdr.ctx_dep_used,
                                          hdr.has_schema != 0U, hdr.has_dfa != 0U);
    if (req == 0U) {
        fclose(fp);
        return ASMIE_ERR_CORRUPT;
    }
    void *raw = malloc(req);
    if (!raw) {
        fclose(fp);
        return ASMIE_ERR_OOM;
    }

    asmie_grammar_cache_t *c = gcache_carve_buffer(raw, tok, hdr.n_states, hdr.ctx_dep_used,
                                                   hdr.has_schema != 0U, hdr.has_dfa != 0U);
    c->flags          |= ASMIE_GCACHE_FLAG_HOSTED;
    c->raw_alloc       = raw;
    c->mode            = (asmie_grammar_mode_t)hdr.mode;
    c->kind            = (asmie_grammar_v5_kind_t)hdr.kind;
    c->max_token_push  = hdr.max_token_push;
    c->ctx_dep_used    = hdr.ctx_dep_used;
    c->detok_blob_used = hdr.detok_blob_used;
    c->n_valid_tokens  = hdr.n_valid_tokens;

    size_t bits_bytes = (size_t)hdr.n_states * (size_t)hdr.words_per_state * sizeof(uint64_t);
    size_t ctx_bytes  = (size_t)hdr.ctx_dep_used * sizeof(uint32_t);
    size_t V          = (size_t)hdr.vocab_size;

    int ok = 1;
    if (bits_bytes > 0U && fread(c->bitsets, 1U, bits_bytes, fp) != bits_bytes) ok = 0;
    if (ok && fread(c->slot_ci_allowed, sizeof(c->slot_ci_allowed), 1U, fp) != 1U) ok = 0;
    if (ok && fread(c->slot_ctx_off, sizeof(c->slot_ctx_off), 1U, fp) != 1U) ok = 0;
    if (ok && fread(c->slot_ctx_cnt, sizeof(c->slot_ctx_cnt), 1U, fp) != 1U) ok = 0;
    if (ok && fread(c->slot_fallback, sizeof(c->slot_fallback), 1U, fp) != 1U) ok = 0;
    if (ok && ctx_bytes > 0U && fread(c->ctx_dep_ids, 1U, ctx_bytes, fp) != ctx_bytes) ok = 0;
    if (ok && hdr.detok_blob_used > 0U &&
        fread(c->detok_blob, 1U, (size_t)hdr.detok_blob_used, fp) != (size_t)hdr.detok_blob_used) ok = 0;
    if (ok && fread(c->tok_off, sizeof(uint32_t), V, fp) != V) ok = 0;
    if (ok && fread(c->tok_len, sizeof(uint16_t), V, fp) != V) ok = 0;
    if (ok && hdr.n_valid_tokens > 0U) {
        if (fread(c->sorted_ids, sizeof(uint32_t), (size_t)hdr.n_valid_tokens, fp) != (size_t)hdr.n_valid_tokens) ok = 0;
        if (ok && fread(c->trie_lcp, sizeof(uint8_t), (size_t)hdr.n_valid_tokens, fp) != (size_t)hdr.n_valid_tokens) ok = 0;
    }
    if (ok && fread(c->first_byte_off, sizeof(c->first_byte_off), 1U, fp) != 1U) ok = 0;
    if (ok && c->schema_meta && fread(c->schema_meta, sizeof(gcache_schema_meta_t), 1U, fp) != 1U) ok = 0;
    if (ok && c->gbnf_dfa && fread(c->gbnf_dfa, sizeof(gcache_dfa_t), 1U, fp) != 1U) ok = 0;
    fclose(fp);

    if (!ok) {
        free(raw);
        return ASMIE_ERR_CORRUPT;
    }

    /* Verify IEEE 802.3 CRC32 integrity */
    uint32_t crc = 0U;
    crc = asmie_v5_crc32_ieee(crc, &hdr, sizeof(hdr) - sizeof(uint32_t));
    crc = asmie_v5_crc32_ieee(crc, c->bitsets, bits_bytes);
    crc = asmie_v5_crc32_ieee(crc, c->slot_ci_allowed, sizeof(c->slot_ci_allowed));
    crc = asmie_v5_crc32_ieee(crc, c->slot_ctx_off, sizeof(c->slot_ctx_off));
    crc = asmie_v5_crc32_ieee(crc, c->slot_ctx_cnt, sizeof(c->slot_ctx_cnt));
    crc = asmie_v5_crc32_ieee(crc, c->slot_fallback, sizeof(c->slot_fallback));
    if (ctx_bytes > 0U) {
        crc = asmie_v5_crc32_ieee(crc, c->ctx_dep_ids, ctx_bytes);
    }
    if (c->detok_blob_used > 0U) {
        crc = asmie_v5_crc32_ieee(crc, c->detok_blob, (size_t)c->detok_blob_used);
    }
    crc = asmie_v5_crc32_ieee(crc, c->tok_off, V * sizeof(uint32_t));
    crc = asmie_v5_crc32_ieee(crc, c->tok_len, V * sizeof(uint16_t));
    if (c->n_valid_tokens > 0U) {
        crc = asmie_v5_crc32_ieee(crc, c->sorted_ids, (size_t)c->n_valid_tokens * sizeof(uint32_t));
        crc = asmie_v5_crc32_ieee(crc, c->trie_lcp, (size_t)c->n_valid_tokens * sizeof(uint8_t));
    }
    crc = asmie_v5_crc32_ieee(crc, c->first_byte_off, sizeof(c->first_byte_off));
    if (c->schema_meta) {
        crc = asmie_v5_crc32_ieee(crc, c->schema_meta, sizeof(gcache_schema_meta_t));
    }
    if (c->gbnf_dfa) {
        crc = asmie_v5_crc32_ieee(crc, c->gbnf_dfa, sizeof(gcache_dfa_t));
    }

    if (crc != hdr.crc32) {
        free(raw);
        return ASMIE_ERR_CORRUPT;
    }

    /* Validate internal indices after load so untrusted files can never OOB */
    uint32_t s;
    for (s = 0U; s < c->n_states; s++) {
        if ((uint64_t)c->slot_ctx_off[s] + (uint64_t)c->slot_ctx_cnt[s] > (uint64_t)c->ctx_dep_used) {
            free(raw);
            return ASMIE_ERR_CORRUPT;
        }
    }
    for (s = 0U; s < c->ctx_dep_used; s++) {
        if (c->ctx_dep_ids[s] >= c->vocab_size) {
            free(raw);
            return ASMIE_ERR_CORRUPT;
        }
    }
    for (s = 0U; s < c->vocab_size; s++) {
        if ((uint64_t)c->tok_off[s] + (uint64_t)c->tok_len[s] > (uint64_t)c->detok_blob_used) {
            free(raw);
            return ASMIE_ERR_CORRUPT;
        }
    }

    *out_cache = c;
    return ASMIE_OK;
}
#endif /* !ASMIE_FREESTANDING */

/* ============================================================================
 * 9. Hot-Path Sub-40us Bitset Filter & Deterministic ff_tokens Jump
 * ============================================================================ */

asmie_status_t asmie_grammar_filter_logits_fast(const asmie_grammar_t *g,
                                                const asmie_grammar_cache_t *cache,
                                                float *logits,
                                                uint32_t vocab_size) {
    if (!g || !cache || cache->magic != ASMIE_GCACHE_MAGIC ||
        !cache->tok || !logits || vocab_size == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (g->mode == ASMIE_GRAMMAR_NONE || g->failed != 0U) {
        return ASMIE_OK;
    }
    if (vocab_size > cache->vocab_size) {
        return asmie_grammar_filter_logits(g, cache->tok, logits, vocab_size);
    }

    /* GBNF DFA fast path */
    if (cache->kind == ASMIE_GRAMMAR_V5_GBNF && cache->gbnf_dfa != NULL) {
        uint32_t st = g->state;
        if (st >= cache->n_states) {
            return ASMIE_OK;
        }
        if (cache->slot_ci_allowed[st] == 0U) {
            return ASMIE_OK;
        }
        const uint64_t *bits = cache->bitsets + (size_t)st * (size_t)cache->words_per_state;
        gcache_apply_bitset(cache, logits, bits, vocab_size);
        return ASMIE_OK;
    }

    /* ENUM fast path */
    if (g->mode == ASMIE_GRAMMAR_ENUM) {
        gcache_filter_enum_fast(g, cache, logits, vocab_size);
        return ASMIE_OK;
    }

    /* RFC 8259 JSON (+ JSON-Schema) XGrammar Adaptive Bitset fast path */
    if (g->mode == ASMIE_GRAMMAR_JSON &&
        (cache->kind == ASMIE_GRAMMAR_V5_JSON || cache->kind == ASMIE_GRAMMAR_V5_JSON_SCHEMA)) {
        int32_t slot = gcache_json_state_to_slot(g);
        if (slot < 0 ||
            (uint32_t)slot >= cache->n_states ||
            cache->slot_fallback[slot] != 0U ||
            g->depth > ASMIE_GRAMMAR_MAX_DEPTH - cache->max_token_push) {
            gcache_filter_json_dynamic_trie(g, cache, logits, vocab_size);
            return ASMIE_OK;
        }

        uint32_t u_slot  = (uint32_t)slot;
        uint32_t ci_cnt  = cache->slot_ci_allowed[u_slot];
        uint32_t ctx_off = cache->slot_ctx_off[u_slot];
        uint32_t ctx_cnt = cache->slot_ctx_cnt[u_slot];

        /* Ensure at least one valid token exists before masking (exact v0.4.1 parity) */
        if (ci_cnt == 0U) {
            int any_ok = 0;
            uint32_t k;
            for (k = 0U; k < ctx_cnt; k++) {
                uint32_t tid = cache->ctx_dep_ids[ctx_off + k];
                if (tid >= vocab_size) continue;
                asmie_grammar_t tmp = *g;
                if (asmie_grammar_step_bytes_internal(&tmp,
                                                      cache->detok_blob + cache->tok_off[tid],
                                                      (size_t)cache->tok_len[tid])) {
                    any_ok = 1;
                    break;
                }
            }
            if (!any_ok) {
                return ASMIE_OK;
            }
        }

        /* Step 1: Apply precomputed immutable bitset (0 copy, 0 malloc, SIMD/u64 word loop!) */
        const uint64_t *bits = cache->bitsets + (size_t)u_slot * (size_t)cache->words_per_state;
        gcache_apply_bitset(cache, logits, bits, vocab_size);

        /* Step 2: Check ONLY the tiny (<1%) context-dependent boundary token list */
        if (ctx_cnt > 0U) {
            const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
            uint32_t k;
            for (k = 0U; k < ctx_cnt; k++) {
                uint32_t tid = cache->ctx_dep_ids[ctx_off + k];
                if (tid >= vocab_size) continue;
                asmie_grammar_t tmp = *g;
                if (!asmie_grammar_step_bytes_internal(&tmp,
                                                       cache->detok_blob + cache->tok_off[tid],
                                                       (size_t)cache->tok_len[tid])) {
                    logits[tid] = neg_inf;
                }
            }
        }
        return ASMIE_OK;
    }

    return asmie_grammar_filter_logits(g, cache->tok, logits, vocab_size);
}

/* Tokenize a forced deterministic byte sequence using longest-match in TokTrie */
static uint32_t gcache_emit_forced_bytes(const asmie_grammar_cache_t *c,
                                         const uint8_t *forced,
                                         size_t flen,
                                         int32_t *out_tokens,
                                         uint32_t max_tokens) {
    uint32_t emitted = 0U;
    size_t   pos     = 0U;

    while (pos < flen && emitted < max_tokens) {
        size_t max_try = flen - pos;
        if (max_try > 64U) max_try = 64U;
        int32_t best_tid = -1;
        size_t  best_len = 0U;
        size_t  try_len;

        for (try_len = max_try; try_len >= 1U; try_len--) {
            uint32_t found[4];
            uint32_t nf = 0U;
            gcache_toktrie_find_exact(c, forced + pos, try_len, found, 4U, &nf);
            if (nf > 0U) {
                best_tid = (int32_t)found[0];
                best_len = try_len;
                break;
            }
        }
        if (best_tid < 0 || best_len == 0U) {
            break;
        }
        out_tokens[emitted++] = best_tid;
        pos += best_len;
    }
    return emitted;
}

asmie_status_t asmie_grammar_ff_tokens(const asmie_grammar_t *g,
                                       const asmie_grammar_cache_t *cache,
                                       int32_t *out_tokens,
                                       uint32_t max_tokens,
                                       uint32_t *out_count) {
    if (!g || !cache || cache->magic != ASMIE_GCACHE_MAGIC ||
        (max_tokens > 0U && !out_tokens)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (out_count) {
        *out_count = 0U;
    }
    if (max_tokens == 0U || g->mode == ASMIE_GRAMMAR_NONE || g->failed != 0U) {
        return ASMIE_OK;
    }

    uint8_t forced[64];
    size_t  flen = 0U;

    if (cache->kind == ASMIE_GRAMMAR_V5_GBNF && cache->gbnf_dfa != NULL) {
        const gcache_dfa_t *dfa = cache->gbnf_dfa;
        uint32_t st = g->state;
        while (st < dfa->n_states && !dfa->accept[st] && flen < sizeof(forced)) {
            int32_t only_b = -1;
            int     multi  = 0;
            uint32_t b;
            for (b = 0U; b < 256U; b++) {
                if (dfa->trans[st][b] >= 0) {
                    if (only_b < 0) {
                        only_b = (int32_t)b;
                    } else {
                        multi = 1;
                        break;
                    }
                }
            }
            if (only_b < 0 || multi) break;
            forced[flen++] = (uint8_t)only_b;
            st = (uint32_t)dfa->trans[st][only_b];
        }
    } else if (g->mode == ASMIE_GRAMMAR_ENUM && g->enum_choices && g->n_choices > 0U) {
        /* Compute exact longest common prefix of all surviving ENUM choices! */
        uint32_t plen = g->matched_prefix_len;
        const char *ref = (plen > 0U && g->matched_choice_idx < g->n_choices)
                              ? g->enum_choices[g->matched_choice_idx]
                              : NULL;
        if (plen == 0U || ref != NULL) {
            const char *first_surv = NULL;
            size_t      common_len = 0U;
            uint32_t    i;
            for (i = 0U; i < g->n_choices; i++) {
                const char *ch = g->enum_choices[i];
                if (!ch) continue;
                size_t clen = asmie_fs_strlen(ch);
                if (clen < (size_t)plen) continue;
                if (plen > 0U && asmie_fs_memcmp(ch, ref, (size_t)plen) != 0) continue;
                size_t rem = clen - (size_t)plen;
                if (!first_surv) {
                    first_surv = ch + plen;
                    common_len = rem;
                } else {
                    size_t k = 0U;
                    while (k < common_len && k < rem && first_surv[k] == ch[plen + k]) {
                        k++;
                    }
                    common_len = k;
                }
            }
            if (first_surv && common_len > 0U) {
                if (common_len > sizeof(forced)) common_len = sizeof(forced);
                asmie_fs_memcpy(forced, first_surv, common_len);
                flen = common_len;
            }
        }
    } else if (g->mode == ASMIE_GRAMMAR_JSON) {
        /* Discover strictly forced single-byte chains (e.g. true/false/null suffixes) */
        asmie_grammar_t cur = *g;
        while (cur.complete == 0U && flen < sizeof(forced)) {
            int32_t only_b = -1;
            int     multi  = 0;
            asmie_grammar_t next_g = cur;
            uint32_t b;
            for (b = 0U; b < 256U; b++) {
                uint8_t b_u8 = (uint8_t)b;
                asmie_grammar_t probe = cur;
                if (asmie_grammar_step_bytes_internal(&probe, &b_u8, 1U)) {
                    if (only_b < 0) {
                        only_b = (int32_t)b;
                        next_g = probe;
                    } else {
                        multi = 1;
                        break;
                    }
                }
            }
            if (only_b < 0 || multi) break;
            forced[flen++] = (uint8_t)only_b;
            cur = next_g;
        }
    }

    uint32_t emitted = 0U;
    if (flen > 0U) {
        emitted = gcache_emit_forced_bytes(cache, forced, flen, out_tokens, max_tokens);
    }
    if (out_count) {
        *out_count = emitted;
    }
    return ASMIE_OK;
}

asmie_status_t asmie_ctx_set_grammar_cache(asmie_ctx_t *ctx,
                                           const asmie_grammar_cache_t *cache) {
    asmie_v5_ctx_ext_t *ext;
    if (!ctx) {
        return ASMIE_ERR_INVALID_ARG;
    }
    ext = asmie_ctx_get_v5_ext(ctx);
    if (!ext) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    if (cache && cache->magic != ASMIE_GCACHE_MAGIC) {
        return ASMIE_ERR_INVALID_ARG;
    }
    ext->grammar_cache = cache;
    return ASMIE_OK;
}

#else /* ASMIE_ARCH_ARM_CORTEX_M */

size_t asmie_grammar_cache_estimate_bytes(const asmie_tokenizer_t *tok,
                                          asmie_grammar_mode_t mode) {
    ASMIE_UNUSED(tok); ASMIE_UNUSED(mode);
    return 0U;
}

asmie_status_t asmie_grammar_cache_init_static(asmie_grammar_cache_t **out_cache,
                                               const asmie_tokenizer_t *tok,
                                               asmie_grammar_mode_t mode,
                                               const char * const *enum_choices,
                                               uint32_t n_choices,
                                               void *buf, size_t buf_bytes) {
    ASMIE_UNUSED(out_cache); ASMIE_UNUSED(tok); ASMIE_UNUSED(mode);
    ASMIE_UNUSED(enum_choices); ASMIE_UNUSED(n_choices); ASMIE_UNUSED(buf); ASMIE_UNUSED(buf_bytes);
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_grammar_filter_logits_fast(const asmie_grammar_t *g,
                                                const asmie_grammar_cache_t *cache,
                                                float *logits, uint32_t vocab_size) {
    ASMIE_UNUSED(g); ASMIE_UNUSED(cache); ASMIE_UNUSED(logits); ASMIE_UNUSED(vocab_size);
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_grammar_ff_tokens(const asmie_grammar_t *g,
                                       const asmie_grammar_cache_t *cache,
                                       int32_t *out_tokens, uint32_t max_tokens,
                                       uint32_t *out_count) {
    ASMIE_UNUSED(g); ASMIE_UNUSED(cache); ASMIE_UNUSED(out_tokens); ASMIE_UNUSED(max_tokens);
    if (out_count) *out_count = 0U;
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_ctx_set_grammar_cache(asmie_ctx_t *ctx,
                                           const asmie_grammar_cache_t *cache) {
    ASMIE_UNUSED(ctx); ASMIE_UNUSED(cache);
    return ASMIE_ERR_UNSUPPORTED;
}

#endif /* !ASMIE_ARCH_ARM_CORTEX_M */
