/*
 * ASMIE - Assembly Inference Engine
 * src/accel/asmie_tok_index.c - O(1) Hash + Doubly-Linked Min-Heap 151K BPE/SPM Tokenizer Index
 *
 * Strictly freestanding ISO C99 core (zero malloc on init_static & hot path);
 * hosted create/destroy & giant-prompt scratch gated by !ASMIE_FREESTANDING.
 * 100% bit-exact parity with v0.4.1 asmie_tokenize() & asmie_detokenize().
 *
 * Wave-2 owner: asmie-v05-tok-gram-samp
 */

#include "accel_internal.h"

#if !ASMIE_FREESTANDING
#  include <stdlib.h>
#endif

#if !ASMIE_ARCH_ARM_CORTEX_M

#define ASMIE_TOK_IDX_MAGIC        UINT32_C(0x54494458) /* "TIDX" */
#define ASMIE_TOK_IDX_FLAG_HOSTED  UINT32_C(1)
#define ASMIE_TOK_IDX_MAX_INPUT    ((size_t)65536U)
#define ASMIE_TOK_IDX_STACK_SYMS   ((size_t)1024U)
#define ASMIE_TOK_IDX_MAX_VOCAB    (UINT32_C(1) << 25) /* 33M safety bound */

/* Open-addressed hash slot for piece string -> lowest token ID (8 B) */
typedef struct tok_piece_slot_s {
    uint32_t hash32;
    int32_t  tok_id; /* -1 = empty */
} tok_piece_slot_t;

/* Open-addressed hash slot for (id_a, id_b) -> (rank, merged_id) (16 B) */
typedef struct tok_merge_slot_s {
    uint64_t pair_key;  /* ((uint64_t)id_a << 32) | id_b; UINT64_MAX = empty */
    uint32_t rank;
    int32_t  merged_id;
} tok_merge_slot_t;

/* Binary min-heap entry for O(N log N) BPE merges (24 B) */
typedef struct bpe_heap_item_s {
    uint32_t priority;
    int32_t  merged;
    uint32_t left;
    uint32_t right;
    uint32_t lver;
    uint32_t rver;
} bpe_heap_item_t;

struct asmie_tok_index_s {
    uint32_t                 magic;
    uint32_t                 flags;
    void                    *raw_alloc;
    const asmie_tokenizer_t *tok;
    int                      is_gpt2;
    int                      has_spm_space;
    int                      has_gpt2_bytes;
    int                      use_merges_blob;
    int                      use_scores;
    int32_t                  spm_space_id;
    int32_t                  safe_unk_id;

    tok_piece_slot_t        *piece_ht;
    uint32_t                 piece_cap;
    uint32_t                 piece_mask;
    uint32_t                 max_piece_len;
    uint64_t                 piece_len_mask; /* bit L set iff a piece of length L in [1..63] exists */

    tok_merge_slot_t        *merge_ht;
    uint32_t                 merge_cap;
    uint32_t                 merge_mask;

    int32_t                  gpt2_byte_ids[256];
    int32_t                  byte_fallback_ids[256];
    int32_t                  ascii_char_ids[128];
};

/* ============================================================================
 * 1. Static GPT-2 Byte-to-Codepoint LUT & Fast Hashing
 * ============================================================================ */

static const uint16_t k_idx_gpt2_b2cp[256] = {
    256U,257U,258U,259U,260U,261U,262U,263U,264U,265U,266U,267U,268U,269U,270U,271U,
    272U,273U,274U,275U,276U,277U,278U,279U,280U,281U,282U,283U,284U,285U,286U,287U,
    288U, 33U, 34U, 35U, 36U, 37U, 38U, 39U, 40U, 41U, 42U, 43U, 44U, 45U, 46U, 47U,
     48U, 49U, 50U, 51U, 52U, 53U, 54U, 55U, 56U, 57U, 58U, 59U, 60U, 61U, 62U, 63U,
     64U, 65U, 66U, 67U, 68U, 69U, 70U, 71U, 72U, 73U, 74U, 75U, 76U, 77U, 78U, 79U,
     80U, 81U, 82U, 83U, 84U, 85U, 86U, 87U, 88U, 89U, 90U, 91U, 92U, 93U, 94U, 95U,
     96U, 97U, 98U, 99U,100U,101U,102U,103U,104U,105U,106U,107U,108U,109U,110U,111U,
    112U,113U,114U,115U,116U,117U,118U,119U,120U,121U,122U,123U,124U,125U,126U,289U,
    290U,291U,292U,293U,294U,295U,296U,297U,298U,299U,300U,301U,302U,303U,304U,305U,
    306U,307U,308U,309U,310U,311U,312U,313U,314U,315U,316U,317U,318U,319U,320U,321U,
    322U,161U,162U,163U,164U,165U,166U,167U,168U,169U,170U,171U,172U,323U,174U,175U,
    176U,177U,178U,179U,180U,181U,182U,183U,184U,185U,186U,187U,188U,189U,190U,191U,
    192U,193U,194U,195U,196U,197U,198U,199U,200U,201U,202U,203U,204U,205U,206U,207U,
    208U,209U,210U,211U,212U,213U,214U,215U,216U,217U,218U,219U,220U,221U,222U,223U,
    224U,225U,226U,227U,228U,229U,230U,231U,232U,233U,234U,235U,236U,237U,238U,239U,
    240U,241U,242U,243U,244U,245U,246U,247U,248U,249U,250U,251U,252U,253U,254U,255U
};

ASMIE_INLINE uint64_t tok_idx_hash_bytes(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = UINT64_C(0xCBF29CE484222325) ^ ((uint64_t)len * UINT64_C(0x9E3779B97F4A7C15));
    size_t i = 0U;
    while (i + 4U <= len) {
        uint64_t v = (uint64_t)p[i] |
                     ((uint64_t)p[i + 1U] << 8) |
                     ((uint64_t)p[i + 2U] << 16) |
                     ((uint64_t)p[i + 3U] << 24);
        h ^= v;
        h *= UINT64_C(0x100000001B3);
        i += 4U;
    }
    while (i < len) {
        h ^= (uint64_t)p[i++];
        h *= UINT64_C(0x100000001B3);
    }
    h ^= h >> 33;
    h *= UINT64_C(0xFF51AFD7ED558CCD);
    h ^= h >> 33;
    return h;
}

ASMIE_INLINE uint64_t tok_idx_hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x *= UINT64_C(0x94D049BB133111EB);
    x ^= x >> 31;
    return x;
}

static uint32_t tok_idx_pow2_cap(uint32_t count) {
    if (count == 0U || count > ASMIE_TOK_IDX_MAX_VOCAB) {
        return 0U;
    }
    uint32_t need = count * 2U;
    uint32_t cap  = 16U;
    while (cap < need) {
        cap <<= 1;
    }
    return cap;
}

static size_t tok_idx_encode_utf8(uint32_t cp, char out[4]) {
    if (cp < 0x80U) {
        out[0] = (char)cp;
        return 1U;
    }
    if (cp < 0x800U) {
        out[0] = (char)(0xC0U | (cp >> 6));
        out[1] = (char)(0x80U | (cp & 0x3FU));
        return 2U;
    }
    out[0] = (char)(0xE0U | (cp >> 12));
    out[1] = (char)(0x80U | ((cp >> 6) & 0x3FU));
    out[2] = (char)(0x80U | (cp & 0x3FU));
    return 3U;
}

static size_t tok_idx_utf8_char_len(const char *s, size_t max_rem) {
    if (max_rem == 0U) {
        return 0U;
    }
    uint8_t b0 = (uint8_t)s[0];
    if ((b0 & 0x80U) == 0x00U) {
        return 1U;
    }
    if ((b0 & 0xE0U) == 0xC0U) {
        if (b0 >= 0xC2U && max_rem >= 2U && (((uint8_t)s[1] & 0xC0U) == 0x80U)) {
            return 2U;
        }
        return 1U;
    }
    if ((b0 & 0xF0U) == 0xE0U) {
        if (max_rem >= 3U &&
            (((uint8_t)s[1] & 0xC0U) == 0x80U) &&
            (((uint8_t)s[2] & 0xC0U) == 0x80U)) {
            uint32_t cp = (((uint32_t)(b0 & 0x0FU)) << 12) |
                          (((uint32_t)((uint8_t)s[1] & 0x3FU)) << 6) |
                          (uint32_t)((uint8_t)s[2] & 0x3FU);
            if (cp >= 0x800U && !(cp >= 0xD800U && cp <= 0xDFFFU)) {
                return 3U;
            }
        }
        return 1U;
    }
    if ((b0 & 0xF8U) == 0xF0U) {
        if (b0 <= 0xF4U && max_rem >= 4U &&
            (((uint8_t)s[1] & 0xC0U) == 0x80U) &&
            (((uint8_t)s[2] & 0xC0U) == 0x80U) &&
            (((uint8_t)s[3] & 0xC0U) == 0x80U)) {
            uint32_t cp = (((uint32_t)(b0 & 0x07U)) << 18) |
                          (((uint32_t)((uint8_t)s[1] & 0x3FU)) << 12) |
                          (((uint32_t)((uint8_t)s[2] & 0x3FU)) << 6) |
                          (uint32_t)((uint8_t)s[3] & 0x3FU);
            if (cp >= 0x10000U && cp <= 0x10FFFFU) {
                return 4U;
            }
        }
        return 1U;
    }
    return 1U;
}

static char tok_idx_hex_upper(uint8_t n) {
    n &= 0x0FU;
    return (n < 10U) ? (char)('0' + n) : (char)('A' + (n - 10U));
}

static char tok_idx_hex_lower(uint8_t n) {
    n &= 0x0FU;
    return (n < 10U) ? (char)('0' + n) : (char)('a' + (n - 10U));
}

/* ============================================================================
 * 2. O(1) Piece & Merge-Rank Open-Addressed Hash Tables
 * ============================================================================ */

static int32_t tok_idx_find_piece(const asmie_tok_index_t *idx,
                                  const void *piece,
                                  size_t len) {
    if (!idx || !idx->piece_ht || idx->piece_cap == 0U) {
        return -1;
    }
    const asmie_tokenizer_t *tok = idx->tok;
    uint64_t h      = tok_idx_hash_bytes(piece, len);
    uint32_t h32    = (uint32_t)(h >> 32);
    uint32_t mask   = idx->piece_mask;
    uint32_t slot   = (uint32_t)h & mask;
    const tok_piece_slot_t *ht = idx->piece_ht;

    for (;;) {
        int32_t tid = ht[slot].tok_id;
        if (tid < 0) {
            return -1;
        }
        if (ht[slot].hash32 == h32 && (size_t)tok->token_lens[tid] == len) {
            uint32_t off = tok->token_offsets[tid];
            if (len == 0U || asmie_fs_memcmp(tok->string_blob + off, piece, len) == 0) {
                return tid;
            }
        }
        slot = (slot + 1U) & mask;
    }
}

static void tok_idx_insert_piece(asmie_tok_index_t *idx, int32_t tid) {
    const asmie_tokenizer_t *tok = idx->tok;
    size_t   len = (size_t)tok->token_lens[tid];
    uint32_t off = tok->token_offsets[tid];
    if ((uint64_t)off + (uint64_t)len > (uint64_t)tok->string_blob_bytes) {
        return;
    }
    const char *piece = tok->string_blob + off;
    uint64_t h    = tok_idx_hash_bytes(piece, len);
    uint32_t h32  = (uint32_t)(h >> 32);
    uint32_t mask = idx->piece_mask;
    uint32_t slot = (uint32_t)h & mask;
    tok_piece_slot_t *ht = idx->piece_ht;

    for (;;) {
        int32_t cur = ht[slot].tok_id;
        if (cur < 0) {
            ht[slot].hash32 = h32;
            ht[slot].tok_id = tid;
            return;
        }
        /* Keep lowest token ID on duplicate strings for 100% v0.4.1 parity */
        if (ht[slot].hash32 == h32 && (size_t)tok->token_lens[cur] == len) {
            uint32_t coff = tok->token_offsets[cur];
            if (len == 0U || asmie_fs_memcmp(tok->string_blob + coff, piece, len) == 0) {
                return;
            }
        }
        slot = (slot + 1U) & mask;
    }
}

static void tok_idx_insert_merge(asmie_tok_index_t *idx,
                                 int32_t id_a,
                                 int32_t id_b,
                                 uint32_t rank,
                                 int32_t merged_id) {
    uint64_t key  = ((uint64_t)(uint32_t)id_a << 32) | (uint64_t)(uint32_t)id_b;
    uint32_t mask = idx->merge_mask;
    uint32_t slot = (uint32_t)tok_idx_hash_u64(key) & mask;
    tok_merge_slot_t *ht = idx->merge_ht;

    for (;;) {
        if (ht[slot].pair_key == UINT64_MAX) {
            ht[slot].pair_key  = key;
            ht[slot].rank      = rank;
            ht[slot].merged_id = merged_id;
            return;
        }
        if (ht[slot].pair_key == key) {
            /* Keep lowest (first) merge rank for exact v0.4.1 parity */
            return;
        }
        slot = (slot + 1U) & mask;
    }
}

ASMIE_INLINE int tok_idx_find_merge(const asmie_tok_index_t *idx,
                                    int32_t id_a,
                                    int32_t id_b,
                                    uint32_t *rank_out,
                                    int32_t *merged_out) {
    uint64_t key  = ((uint64_t)(uint32_t)id_a << 32) | (uint64_t)(uint32_t)id_b;
    uint32_t mask = idx->merge_mask;
    uint32_t slot = (uint32_t)tok_idx_hash_u64(key) & mask;
    const tok_merge_slot_t *ht = idx->merge_ht;

    for (;;) {
        uint64_t k = ht[slot].pair_key;
        if (k == UINT64_MAX) {
            return 0;
        }
        if (k == key) {
            *rank_out   = ht[slot].rank;
            *merged_out = ht[slot].merged_id;
            return 1;
        }
        slot = (slot + 1U) & mask;
    }
}

static int32_t tok_idx_find_byte_fallback(const asmie_tok_index_t *idx, uint8_t b) {
    char tag[6];
    tag[0] = '<';
    tag[1] = '0';
    tag[2] = 'x';
    tag[3] = tok_idx_hex_upper((uint8_t)(b >> 4));
    tag[4] = tok_idx_hex_upper((uint8_t)(b & 0x0FU));
    tag[5] = '>';
    int32_t id = tok_idx_find_piece(idx, tag, 6U);
    if (id >= 0) {
        return id;
    }
    tag[3] = tok_idx_hex_lower((uint8_t)(b >> 4));
    tag[4] = tok_idx_hex_lower((uint8_t)(b & 0x0FU));
    id = tok_idx_find_piece(idx, tag, 6U);
    if (id >= 0) {
        return id;
    }
    char ch = (char)b;
    return tok_idx_find_piece(idx, &ch, 1U);
}

/* ============================================================================
 * 3. Index Size Estimation, Static Init & Hosted Create/Destroy
 * ============================================================================ */

size_t asmie_tok_index_estimate_bytes(const asmie_tokenizer_t *tok) {
    if (!tok) {
        return 0U;
    }
    size_t total = asmie_align_up(sizeof(struct asmie_tok_index_s), 64U) + 64U;

    int has_vocab = (tok->string_blob != NULL &&
                     tok->token_offsets != NULL &&
                     tok->token_lens != NULL &&
                     tok->vocab_size > 0U);
    if (has_vocab) {
        uint32_t pcap = tok_idx_pow2_cap(tok->vocab_size);
        if (pcap == 0U) {
            return 0U;
        }
        size_t pbytes = asmie_align_up((size_t)pcap * sizeof(tok_piece_slot_t), 64U);
        if (pbytes > (~(size_t)0U) - total) {
            return 0U;
        }
        total += pbytes;

        if (tok->merges_blob != NULL && tok->n_merges > 0U) {
            uint32_t mcap = tok_idx_pow2_cap(tok->n_merges);
            if (mcap == 0U) {
                return 0U;
            }
            size_t mbytes = asmie_align_up((size_t)mcap * sizeof(tok_merge_slot_t), 64U);
            if (mbytes > (~(size_t)0U) - total) {
                return 0U;
            }
            total += mbytes;
        }
    }
    return total;
}

static void tok_idx_populate_merges(asmie_tok_index_t *idx) {
    const asmie_tokenizer_t *tok = idx->tok;
    const char *p    = tok->merges_blob;
    uint32_t    rank = 0U;
    char        merge_buf[512];

    while (rank < tok->n_merges && *p != '\0') {
        const char *line_start = p;
        while (*p != '\0' && *p != '\n' && *p != '\r') {
            p++;
        }
        size_t line_len = (size_t)(p - line_start);
        if (line_len >= 3U && line_len <= sizeof(merge_buf) + 1U) {
            size_t sp;
            for (sp = 1U; sp + 1U < line_len; sp++) {
                if (line_start[sp] != ' ') {
                    continue;
                }
                size_t la = sp;
                size_t lb = line_len - sp - 1U;
                if (la == 0U || lb == 0U || la + lb > sizeof(merge_buf)) {
                    continue;
                }
                int32_t id_a = tok_idx_find_piece(idx, line_start, la);
                if (id_a < 0) {
                    continue;
                }
                int32_t id_b = tok_idx_find_piece(idx, line_start + sp + 1U, lb);
                if (id_b < 0) {
                    continue;
                }
                asmie_fs_memcpy(merge_buf, line_start, la);
                asmie_fs_memcpy(merge_buf + la, line_start + sp + 1U, lb);
                int32_t mid = tok_idx_find_piece(idx, merge_buf, la + lb);
                if (mid >= 0) {
                    tok_idx_insert_merge(idx, id_a, id_b, rank, mid);
                }
            }
        }
        while (*p == '\n' || *p == '\r') {
            p++;
        }
        rank++;
    }
}

asmie_status_t asmie_tok_index_init_static(asmie_tok_index_t **out_idx,
                                           const asmie_tokenizer_t *tok,
                                           void *buf,
                                           size_t buf_bytes) {
    if (!out_idx || !tok || !buf) {
        return ASMIE_ERR_INVALID_ARG;
    }
    *out_idx = NULL;
    size_t req = asmie_tok_index_estimate_bytes(tok);
    if (req == 0U || buf_bytes < req) {
        return ASMIE_ERR_BOUNDS;
    }

    uintptr_t base = ((uintptr_t)buf + 63U) & ~(uintptr_t)63U;
    uint8_t  *cur  = (uint8_t *)base;
    asmie_tok_index_t *idx = (asmie_tok_index_t *)(void *)cur;
    asmie_fs_memzero(idx, sizeof(*idx));
    cur += asmie_align_up(sizeof(struct asmie_tok_index_s), 64U);

    idx->magic = ASMIE_TOK_IDX_MAGIC;
    idx->tok   = tok;
    idx->safe_unk_id = (tok->unk_id >= 0 &&
                        (tok->vocab_size == 0U || (uint32_t)tok->unk_id < tok->vocab_size))
                           ? tok->unk_id
                           : 0;

    int has_vocab = (tok->string_blob != NULL &&
                     tok->token_offsets != NULL &&
                     tok->token_lens != NULL &&
                     tok->vocab_size > 0U);

    if (has_vocab) {
        uint32_t pcap = tok_idx_pow2_cap(tok->vocab_size);
        idx->piece_ht   = (tok_piece_slot_t *)(void *)cur;
        idx->piece_cap  = pcap;
        idx->piece_mask = pcap - 1U;
        cur += asmie_align_up((size_t)pcap * sizeof(tok_piece_slot_t), 64U);

        uint32_t s;
        for (s = 0U; s < pcap; s++) {
            idx->piece_ht[s].hash32 = 0U;
            idx->piece_ht[s].tok_id = -1;
        }
        uint32_t id;
        uint32_t max_plen = 0U;
        uint64_t plen_mask = 0U;
        for (id = 0U; id < tok->vocab_size; id++) {
            uint32_t pl = (uint32_t)tok->token_lens[id];
            if (pl > max_plen) {
                max_plen = pl;
            }
            if (pl > 0U && pl < 64U) {
                plen_mask |= (UINT64_C(1) << pl);
            }
            tok_idx_insert_piece(idx, (int32_t)id);
        }
        idx->max_piece_len  = max_plen;
        idx->piece_len_mask = plen_mask;

        if (tok->merges_blob != NULL && tok->n_merges > 0U) {
            uint32_t mcap = tok_idx_pow2_cap(tok->n_merges);
            idx->merge_ht   = (tok_merge_slot_t *)(void *)cur;
            idx->merge_cap  = mcap;
            idx->merge_mask = mcap - 1U;
            for (s = 0U; s < mcap; s++) {
                idx->merge_ht[s].pair_key  = UINT64_MAX;
                idx->merge_ht[s].rank      = UINT32_MAX;
                idx->merge_ht[s].merged_id = -1;
            }
            tok_idx_populate_merges(idx);
            idx->use_merges_blob = 1;
        }
        idx->use_scores = (!idx->use_merges_blob && tok->token_scores != NULL) ? 1 : 0;

        /* Precompute SPM / GPT-2 flags and O(1) single-byte lookup tables */
        static const uint8_t spm_space[3]  = { 0xE2U, 0x96U, 0x81U }; /* U+2581 */
        static const uint8_t gpt2_space[2] = { 0xC4U, 0xA0U };        /* U+0120 */
        int32_t ascii_sp = tok_idx_find_piece(idx, " ", 1U);
        int32_t spm_sp   = tok_idx_find_piece(idx, spm_space, 3U);
        int32_t gpt2_sp  = tok_idx_find_piece(idx, gpt2_space, 2U);

        idx->spm_space_id   = spm_sp;
        idx->has_spm_space  = (tok->type == ASMIE_TOK_SPM && spm_sp >= 0 && ascii_sp < 0) ? 1 : 0;
        idx->has_gpt2_bytes = (tok->type == ASMIE_TOK_BPE && gpt2_sp >= 0 && ascii_sp < 0) ? 1 : 0;
        idx->is_gpt2        = idx->has_gpt2_bytes;

        uint32_t b;
        for (b = 0U; b < 256U; b++) {
            int32_t bf = tok_idx_find_byte_fallback(idx, (uint8_t)b);
            idx->byte_fallback_ids[b] = bf;

            char   u8[4];
            size_t u8_len = tok_idx_encode_utf8((uint32_t)k_idx_gpt2_b2cp[b], u8);
            int32_t gid = tok_idx_find_piece(idx, u8, u8_len);
            if (gid < 0) {
                gid = bf;
            }
            if (gid < 0) {
                gid = idx->safe_unk_id;
            }
            idx->gpt2_byte_ids[b] = gid;

            if (b < 128U) {
                int32_t aid = -1;
                if (idx->has_spm_space && b == (uint32_t)' ') {
                    aid = spm_sp;
                }
                if (aid < 0) {
                    char ch = (char)b;
                    aid = tok_idx_find_piece(idx, &ch, 1U);
                }
                idx->ascii_char_ids[b] = aid;
            }
        }
    }

    *out_idx = idx;
    return ASMIE_OK;
}

#if !ASMIE_FREESTANDING
asmie_status_t asmie_tok_index_create(asmie_tok_index_t **out_idx,
                                      const asmie_tokenizer_t *tok) {
    if (!out_idx || !tok) {
        return ASMIE_ERR_INVALID_ARG;
    }
    *out_idx = NULL;
    size_t req = asmie_tok_index_estimate_bytes(tok);
    if (req == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    void *raw = malloc(req);
    if (!raw) {
        return ASMIE_ERR_OOM;
    }
    asmie_tok_index_t *idx = NULL;
    asmie_status_t st = asmie_tok_index_init_static(&idx, tok, raw, req);
    if (st != ASMIE_OK) {
        free(raw);
        return st;
    }
    idx->flags     |= ASMIE_TOK_IDX_FLAG_HOSTED;
    idx->raw_alloc  = raw;
    *out_idx        = idx;
    return ASMIE_OK;
}

void asmie_tok_index_destroy(asmie_tok_index_t *idx) {
    if (!idx) {
        return;
    }
    if (idx->magic == ASMIE_TOK_IDX_MAGIC &&
        (idx->flags & ASMIE_TOK_IDX_FLAG_HOSTED) != 0U &&
        idx->raw_alloc != NULL) {
        void *raw = idx->raw_alloc;
        idx->magic = 0U;
        free(raw);
    }
}
#endif

/* ============================================================================
 * 4. O(N log N) Doubly-Linked Symbol List + Binary Min-Heap BPE Engine
 * ============================================================================ */

ASMIE_INLINE uint32_t tok_idx_f32_desc_key(float f) {
    if (asmie_fs_isnanf(f)) {
        return UINT32_MAX;
    }
    uint32_t u = asmie_f32_to_bits(f);
    if (u == UINT32_C(0x80000000)) {
        u = 0U; /* Canonicalize -0.0f == +0.0f */
    }
    uint32_t asc = (u & UINT32_C(0x80000000)) ? ~u : (u ^ UINT32_C(0x80000000));
    return ~asc;
}

ASMIE_INLINE int bpe_heap_better(bpe_heap_item_t a, bpe_heap_item_t b) {
    if (a.priority != b.priority) {
        return a.priority < b.priority;
    }
    return a.left < b.left; /* Leftmost position breaks ties identically to v0.4.1 */
}

static void bpe_heap_sift_down(bpe_heap_item_t *heap, size_t n, size_t i) {
    for (;;) {
        size_t l = 2U * i + 1U;
        size_t r = l + 1U;
        size_t best = i;
        if (l < n && bpe_heap_better(heap[l], heap[best])) {
            best = l;
        }
        if (r < n && bpe_heap_better(heap[r], heap[best])) {
            best = r;
        }
        if (best == i) {
            break;
        }
        bpe_heap_item_t tmp = heap[i];
        heap[i]    = heap[best];
        heap[best] = tmp;
        i          = best;
    }
}

static void bpe_heap_sift_up(bpe_heap_item_t *heap, size_t i) {
    while (i > 0U) {
        size_t p = (i - 1U) / 2U;
        if (!bpe_heap_better(heap[i], heap[p])) {
            break;
        }
        bpe_heap_item_t tmp = heap[p];
        heap[p] = heap[i];
        heap[i] = tmp;
        i       = p;
    }
}

static bpe_heap_item_t bpe_heap_pop(bpe_heap_item_t *heap, size_t *n_io) {
    bpe_heap_item_t top = heap[0];
    size_t n = (*n_io) - 1U;
    *n_io = n;
    if (n > 0U) {
        heap[0] = heap[n];
        bpe_heap_sift_down(heap, n, 0U);
    }
    return top;
}

static void bpe_heap_push(bpe_heap_item_t *heap,
                          size_t *n_io,
                          size_t cap,
                          const int32_t *next,
                          const uint32_t *ver,
                          bpe_heap_item_t item) {
    if (*n_io >= cap) {
        /* Compact lazy-deleted stale nodes in-place (guaranteed <= active_pairs < cap) */
        size_t w = 0U;
        size_t j;
        for (j = 0U; j < *n_io; j++) {
            uint32_t jl = heap[j].left;
            uint32_t jr = heap[j].right;
            if (ver[jl] == heap[j].lver &&
                ver[jr] == heap[j].rver &&
                next[jl] == (int32_t)jr) {
                heap[w++] = heap[j];
            }
        }
        *n_io = w;
        if (w > 1U) {
            size_t k = w / 2U;
            while (k > 0U) {
                k--;
                bpe_heap_sift_down(heap, w, k);
            }
        }
        if (*n_io >= cap) {
            return;
        }
    }
    size_t pos = *n_io;
    heap[pos] = item;
    *n_io = pos + 1U;
    bpe_heap_sift_up(heap, pos);
}

static int bpe_eval_pair(const asmie_tok_index_t *idx,
                         int32_t id_a,
                         int32_t id_b,
                         uint32_t *prio_out,
                         int32_t *merged_out) {
    const asmie_tokenizer_t *tok = idx->tok;
    if (id_a < 0 || id_b < 0 ||
        (uint32_t)id_a >= tok->vocab_size ||
        (uint32_t)id_b >= tok->vocab_size) {
        return 0;
    }
    if (idx->use_merges_blob) {
        return tok_idx_find_merge(idx, id_a, id_b, prio_out, merged_out);
    }

    size_t   la = (size_t)tok->token_lens[id_a];
    size_t   lb = (size_t)tok->token_lens[id_b];
    size_t   sum_l = la + lb;
    uint32_t oa = tok->token_offsets[id_a];
    uint32_t ob = tok->token_offsets[id_b];
    char     merge_buf[512];

    if (la == 0U || lb == 0U || sum_l > sizeof(merge_buf) ||
        sum_l > (size_t)idx->max_piece_len ||
        (sum_l < 64U && ((idx->piece_len_mask >> sum_l) & UINT64_C(1)) == 0U) ||
        (uint64_t)oa + (uint64_t)la > (uint64_t)tok->string_blob_bytes ||
        (uint64_t)ob + (uint64_t)lb > (uint64_t)tok->string_blob_bytes) {
        return 0;
    }

    asmie_fs_memcpy(merge_buf, tok->string_blob + oa, la);
    asmie_fs_memcpy(merge_buf + la, tok->string_blob + ob, lb);
    int32_t mid = tok_idx_find_piece(idx, merge_buf, sum_l);
    if (mid < 0) {
        return 0;
    }

    *merged_out = mid;
    if (idx->use_scores) {
        *prio_out = tok_idx_f32_desc_key(tok->token_scores[mid]);
    } else {
        *prio_out = (uint32_t)mid;
    }
    return 1;
}

static void tok_idx_run_bpe_heap(const asmie_tok_index_t *idx,
                                 int32_t *sym_id,
                                 size_t *n_sym_io,
                                 int32_t *prev,
                                 int32_t *next,
                                 uint32_t *ver,
                                 bpe_heap_item_t *heap,
                                 size_t heap_cap) {
    size_t n_sym = *n_sym_io;
    if (n_sym <= 1U) {
        return;
    }
    size_t i;
    for (i = 0U; i < n_sym; i++) {
        prev[i] = (i > 0U) ? (int32_t)(i - 1U) : -1;
        next[i] = (i + 1U < n_sym) ? (int32_t)(i + 1U) : -1;
        ver[i]  = 0U;
    }

    size_t heap_len = 0U;
    for (i = 0U; i + 1U < n_sym; i++) {
        uint32_t prio = 0U;
        int32_t  mid  = -1;
        if (bpe_eval_pair(idx, sym_id[i], sym_id[i + 1U], &prio, &mid)) {
            bpe_heap_item_t it;
            it.priority = prio;
            it.merged   = mid;
            it.left     = (uint32_t)i;
            it.right    = (uint32_t)(i + 1U);
            it.lver     = 0U;
            it.rver     = 0U;
            bpe_heap_push(heap, &heap_len, heap_cap, next, ver, it);
        }
    }

    size_t merges_done = 0U;
    while (heap_len > 0U && merges_done < n_sym) {
        bpe_heap_item_t top = bpe_heap_pop(heap, &heap_len);
        uint32_t l = top.left;
        uint32_t r = top.right;
        if (ver[l] != top.lver || ver[r] != top.rver || next[l] != (int32_t)r) {
            continue;
        }
        merges_done++;
        sym_id[l] = top.merged;
        ver[l]++;
        ver[r] = UINT32_MAX;

        int32_t rr = next[r];
        next[l] = rr;
        if (rr >= 0) {
            prev[rr] = (int32_t)l;
        }

        int32_t ll = prev[l];
        if (ll >= 0) {
            uint32_t prio = 0U;
            int32_t  mid  = -1;
            if (bpe_eval_pair(idx, sym_id[ll], sym_id[l], &prio, &mid)) {
                bpe_heap_item_t it;
                it.priority = prio;
                it.merged   = mid;
                it.left     = (uint32_t)ll;
                it.right    = l;
                it.lver     = ver[ll];
                it.rver     = ver[l];
                bpe_heap_push(heap, &heap_len, heap_cap, next, ver, it);
            }
        }
        if (rr >= 0) {
            uint32_t prio = 0U;
            int32_t  mid  = -1;
            if (bpe_eval_pair(idx, sym_id[l], sym_id[rr], &prio, &mid)) {
                bpe_heap_item_t it;
                it.priority = prio;
                it.merged   = mid;
                it.left     = l;
                it.right    = (uint32_t)rr;
                it.lver     = ver[l];
                it.rver     = ver[rr];
                bpe_heap_push(heap, &heap_len, heap_cap, next, ver, it);
            }
        }
    }

    /* Compact surviving symbols linearly */
    size_t  out_n = 0U;
    int32_t cur   = 0;
    while (cur >= 0) {
        sym_id[out_n++] = sym_id[cur];
        cur = next[cur];
    }
    *n_sym_io = out_n;
}

typedef struct uni_span_best_s {
    float   gain;
    int32_t id;
    uint8_t span;
} uni_span_best_t;

static void tok_idx_eval_uni_pos(const asmie_tok_index_t *idx,
                                 const int32_t *ids,
                                 size_t count,
                                 size_t pos,
                                 size_t min_span,
                                 uni_span_best_t *out) {
    const asmie_tokenizer_t *tok = idx->tok;
    char   merge_buf[512];
    size_t total_len = 0U;
    float  sub_sum   = 0.0f;
    size_t max_span  = count - pos;
    size_t max_plen  = (size_t)idx->max_piece_len;
    size_t span;

    out->gain = 0.0f;
    out->id   = -1;
    out->span = 0U;
    if (max_span < min_span) {
        return;
    }
    if (max_span > 6U) {
        max_span = 6U;
    }

    for (span = 1U; span <= max_span; span++) {
        int32_t tid = ids[pos + span - 1U];
        if (tid < 0 || (uint32_t)tid >= tok->vocab_size) {
            break;
        }
        size_t   tl = (size_t)tok->token_lens[tid];
        uint32_t to = tok->token_offsets[tid];
        if (tl == 0U || total_len + tl > sizeof(merge_buf) ||
            total_len + tl > max_plen ||
            (uint64_t)to + (uint64_t)tl > (uint64_t)tok->string_blob_bytes) {
            break;
        }
        asmie_fs_memcpy(merge_buf + total_len, tok->string_blob + to, tl);
        total_len += tl;
        sub_sum   += tok->token_scores[tid];

        if (span >= min_span) {
            if (total_len < 64U && ((idx->piece_len_mask >> total_len) & UINT64_C(1)) == 0U) {
                continue;
            }
            int32_t mid = tok_idx_find_piece(idx, merge_buf, total_len);
            if (mid >= 0) {
                float gain = tok->token_scores[mid] - sub_sum;
                if (gain > out->gain) {
                    out->gain = gain;
                    out->id   = mid;
                    out->span = (uint8_t)span;
                }
            }
        }
    }
}

static void tok_idx_run_unigram_spans(const asmie_tok_index_t *idx,
                                      int32_t *ids,
                                      size_t start_idx,
                                      size_t *count_io) {
    size_t n = (*count_io > start_idx) ? (*count_io - start_idx) : 0U;
    if (n <= 1U) {
        return;
    }

    /*
     * Incremental dirty-window Unigram 2..6 span collapse:
     * Binary BPE already exhausted all span==2 vocabulary matches, so the initial
     * scan starts at min_span=3 (saving 374+ wasted hash lookups), and each collapse
     * only recomputes the <= 6 overlapping positions `[best_pos - 5 .. best_pos]`!
     */
    if (n <= ASMIE_TOK_IDX_STACK_SYMS) {
        uni_span_best_t best_at[ASMIE_TOK_IDX_STACK_SYMS];
        int32_t *base = ids + start_idx;
        size_t i;
        for (i = 0U; i < n; i++) {
            tok_idx_eval_uni_pos(idx, base, n, i, 3U, &best_at[i]);
        }

        size_t uni_passes = 0U;
        while (n > 1U && uni_passes < (size_t)8192U) {
            uni_passes++;
            size_t  best_pos  = n;
            size_t  best_span = 0U;
            int32_t best_id   = -1;
            float   best_gain = 0.0f;

            for (i = 0U; i + 1U < n; i++) {
                if (best_at[i].id >= 0 && best_at[i].gain > best_gain) {
                    best_gain = best_at[i].gain;
                    best_id   = best_at[i].id;
                    best_pos  = i;
                    best_span = (size_t)best_at[i].span;
                }
            }
            if (best_id < 0 || best_span < 2U) {
                break;
            }

            base[best_pos] = best_id;
            size_t removed = best_span - 1U;
            size_t tail    = n - (best_pos + best_span);
            if (tail > 0U) {
                asmie_fs_memmove(&base[best_pos + 1U], &base[best_pos + best_span],
                                 tail * sizeof(int32_t));
                asmie_fs_memmove(&best_at[best_pos + 1U], &best_at[best_pos + best_span],
                                 tail * sizeof(uni_span_best_t));
            }
            n -= removed;

            size_t dirty_lo = (best_pos > 5U) ? (best_pos - 5U) : 0U;
            size_t dirty_hi = best_pos;
            if (dirty_hi >= n) {
                dirty_hi = n - 1U;
            }
            for (i = dirty_lo; i <= dirty_hi; i++) {
                tok_idx_eval_uni_pos(idx, base, n, i, 2U, &best_at[i]);
            }
        }
        *count_io = start_idx + n;
        return;
    }

    /* Large prompt (> 1024 tokens) fallback using O(1) piece_ht */
    size_t uni_passes = 0U;
    while (*count_io > start_idx + 1U && uni_passes < (size_t)8192U) {
        uni_passes++;
        size_t  best_pos  = *count_io;
        size_t  best_span = 0U;
        int32_t best_id   = -1;
        float   best_gain = 0.0f;
        size_t  i;

        for (i = start_idx; i + 1U < *count_io; i++) {
            uni_span_best_t cand;
            tok_idx_eval_uni_pos(idx, ids, *count_io, i, (uni_passes == 1U) ? 3U : 2U, &cand);
            if (cand.id >= 0 && cand.gain > best_gain) {
                best_gain = cand.gain;
                best_id   = cand.id;
                best_pos  = i;
                best_span = (size_t)cand.span;
            }
        }

        if (best_id < 0 || best_span < 2U) {
            break;
        }
        ids[best_pos] = best_id;
        size_t tail = (*count_io) - (best_pos + best_span);
        if (tail > 0U) {
            asmie_fs_memmove(&ids[best_pos + 1U],
                             &ids[best_pos + best_span],
                             tail * sizeof(int32_t));
        }
        *count_io -= (best_span - 1U);
    }
}

/* Freestanding O(N^2) fallback with O(1) hash lookups for prompts > STACK_SYMS */
static void tok_idx_run_bpe_fallback_inplace(const asmie_tok_index_t *idx,
                                             int32_t *ids,
                                             size_t start_idx,
                                             size_t *count_io) {
    size_t pass = 0U;
    while (*count_io > start_idx + 1U && pass < (size_t)8192U) {
        pass++;
        size_t   best_pos  = *count_io;
        int32_t  best_id   = -1;
        uint32_t best_prio = UINT32_MAX;
        size_t   i;
        for (i = start_idx; i + 1U < *count_io; i++) {
            uint32_t prio = 0U;
            int32_t  mid  = -1;
            if (bpe_eval_pair(idx, ids[i], ids[i + 1U], &prio, &mid)) {
                if (best_id < 0 || prio < best_prio) {
                    best_prio = prio;
                    best_id   = mid;
                    best_pos  = i;
                }
            }
        }
        if (best_id < 0 || best_pos >= *count_io) {
            break;
        }
        ids[best_pos] = best_id;
        size_t tail = (*count_io) - (best_pos + 2U);
        if (tail > 0U) {
            asmie_fs_memmove(&ids[best_pos + 1U], &ids[best_pos + 2U],
                             tail * sizeof(int32_t));
        }
        (*count_io)--;
    }
}

/* ============================================================================
 * 5. Public Indexed Tokenize & Batch Detokenize APIs (Zero Hot-Path Malloc)
 * ============================================================================ */

asmie_status_t asmie_tokenize_indexed(const asmie_tok_index_t *idx,
                                      const char *text,
                                      size_t text_len,
                                      int32_t *out_ids,
                                      size_t max_ids,
                                      size_t *out_count,
                                      bool add_bos) {
    if (!idx || idx->magic != ASMIE_TOK_IDX_MAGIC || !idx->tok ||
        (text_len > 0U && !text) || (max_ids > 0U && !out_ids)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    const asmie_tokenizer_t *tok = idx->tok;
    if (text_len > ASMIE_TOK_IDX_MAX_INPUT) {
        if (out_count) *out_count = 0U;
        return ASMIE_ERR_BOUNDS;
    }
    if (tok->type != ASMIE_TOK_RAW_BYTE && tok->type != ASMIE_TOK_NONE &&
        tok->vocab_size == 0U) {
        if (out_count) *out_count = 0U;
        return ASMIE_ERR_INVALID_ARG;
    }

    size_t count = 0U;
    if (add_bos && tok->bos_id >= 0 &&
        (tok->vocab_size == 0U || (uint32_t)tok->bos_id < tok->vocab_size)) {
        if (count >= max_ids) {
            if (out_count) *out_count = count;
            return ASMIE_ERR_BOUNDS;
        }
        out_ids[count++] = tok->bos_id;
    }

    size_t start_idx = count;
    if (text_len == 0U) {
        if (out_count) *out_count = count;
        return ASMIE_OK;
    }

    /* Raw byte tokenizer or absent string table */
    if (tok->type == ASMIE_TOK_RAW_BYTE ||
        tok->type == ASMIE_TOK_NONE ||
        !idx->piece_ht) {
        size_t i;
        for (i = 0U; i < text_len; i++) {
            if (count >= max_ids) {
                if (out_count) *out_count = count;
                return ASMIE_ERR_BOUNDS;
            }
            uint32_t b = (uint8_t)text[i];
            out_ids[count++] = (tok->vocab_size == 0U || b < tok->vocab_size)
                                   ? (int32_t)b
                                   : idx->safe_unk_id;
        }
        if (out_count) *out_count = count;
        return ASMIE_OK;
    }

    /* WordPiece greedy longest-match-first with O(1) piece hash */
    if (tok->type == ASMIE_TOK_WORDPIECE) {
        char   wp_buf[256];
        size_t pos = 0U;
        while (pos < text_len) {
            while (pos < text_len &&
                   (text[pos] == ' ' || text[pos] == '\t' ||
                    text[pos] == '\n' || text[pos] == '\r')) {
                pos++;
            }
            if (pos >= text_len) {
                break;
            }
            size_t wend = pos;
            while (wend < text_len &&
                   text[wend] != ' ' && text[wend] != '\t' &&
                   text[wend] != '\n' && text[wend] != '\r') {
                wend++;
            }
            size_t cur = pos;
            while (cur < wend) {
                int32_t found_id  = -1;
                size_t  found_end = cur;
                size_t  try_end   = wend;
                while (try_end > cur) {
                    size_t seg_len = try_end - cur;
                    if (cur == pos) {
                        found_id = tok_idx_find_piece(idx, text + cur, seg_len);
                    } else if (seg_len + 2U <= sizeof(wp_buf)) {
                        wp_buf[0] = '#';
                        wp_buf[1] = '#';
                        asmie_fs_memcpy(wp_buf + 2U, text + cur, seg_len);
                        found_id = tok_idx_find_piece(idx, wp_buf, seg_len + 2U);
                    }
                    if (found_id >= 0) {
                        found_end = try_end;
                        break;
                    }
                    try_end--;
                }
                if (count >= max_ids) {
                    if (out_count) *out_count = count;
                    return ASMIE_ERR_BOUNDS;
                }
                if (found_id >= 0) {
                    out_ids[count++] = found_id;
                    cur = found_end;
                } else {
                    out_ids[count++] = idx->safe_unk_id;
                    break;
                }
            }
            pos = wend;
        }
        if (out_count) *out_count = count;
        return ASMIE_OK;
    }

    /*
     * BPE / SentencePiece initial symbol pass:
     * Use stack workspace (zero malloc!) for all normal prompts (<= 1024 bytes).
     */
    int32_t         stack_syms[ASMIE_TOK_IDX_STACK_SYMS];
    int32_t         stack_prev[ASMIE_TOK_IDX_STACK_SYMS];
    int32_t         stack_next[ASMIE_TOK_IDX_STACK_SYMS];
    uint32_t        stack_ver[ASMIE_TOK_IDX_STACK_SYMS];
    bpe_heap_item_t stack_heap[ASMIE_TOK_IDX_STACK_SYMS * 2U];

    int32_t *sym_buf   = NULL;
    size_t   sym_cap   = 0U;
    size_t   n_sym     = 0U;
    int      use_stack = (text_len <= ASMIE_TOK_IDX_STACK_SYMS) ? 1 : 0;

    if (use_stack) {
        sym_buf = stack_syms;
        sym_cap = ASMIE_TOK_IDX_STACK_SYMS;
    } else {
        sym_buf = (out_ids && max_ids > start_idx) ? (out_ids + start_idx) : NULL;
        sym_cap = (out_ids && max_ids > start_idx) ? (max_ids - start_idx) : 0U;
    }

    if (idx->has_gpt2_bytes) {
        /* Ultra-fast O(1) per-byte GPT-2 LUT path */
        if (text_len > sym_cap) {
            if (out_count) *out_count = start_idx + sym_cap;
            return ASMIE_ERR_BOUNDS;
        }
        size_t i;
        for (i = 0U; i < text_len; i++) {
            sym_buf[i] = idx->gpt2_byte_ids[(uint8_t)text[i]];
        }
        n_sym = text_len;
    } else {
        size_t i = 0U;
        while (i < text_len) {
            size_t  clen = tok_idx_utf8_char_len(text + i, text_len - i);
            int32_t id   = -1;
            if (clen == 1U && (uint8_t)text[i] < 128U) {
                id = idx->ascii_char_ids[(uint8_t)text[i]];
            } else {
                id = tok_idx_find_piece(idx, text + i, clen);
            }
            if (id >= 0) {
                if (n_sym >= sym_cap) {
                    if (out_count) *out_count = start_idx + n_sym;
                    return ASMIE_ERR_BOUNDS;
                }
                sym_buf[n_sym++] = id;
            } else {
                size_t b_idx;
                for (b_idx = 0U; b_idx < clen; b_idx++) {
                    int32_t bid = idx->byte_fallback_ids[(uint8_t)text[i + b_idx]];
                    if (bid < 0) {
                        bid = idx->safe_unk_id;
                    }
                    if (n_sym >= sym_cap) {
                        if (out_count) *out_count = start_idx + n_sym;
                        return ASMIE_ERR_BOUNDS;
                    }
                    sym_buf[n_sym++] = bid;
                }
            }
            i += clen;
        }
    }

    if (n_sym > 1U) {
        if (use_stack) {
            tok_idx_run_bpe_heap(idx, sym_buf, &n_sym,
                                 stack_prev, stack_next, stack_ver,
                                 stack_heap, ASMIE_TOK_IDX_STACK_SYMS * 2U);
        } else {
#if !ASMIE_FREESTANDING
            size_t heap_cap  = n_sym * 2U;
            size_t b_prev    = asmie_align_up(n_sym * sizeof(int32_t), 64U);
            size_t b_next    = b_prev;
            size_t b_ver     = asmie_align_up(n_sym * sizeof(uint32_t), 64U);
            size_t b_heap    = asmie_align_up(heap_cap * sizeof(bpe_heap_item_t), 64U);
            uint8_t *scratch = (uint8_t *)malloc(b_prev + b_next + b_ver + b_heap);
            if (scratch) {
                int32_t         *h_prev = (int32_t *)(void *)scratch;
                int32_t         *h_next = (int32_t *)(void *)(scratch + b_prev);
                uint32_t        *h_ver  = (uint32_t *)(void *)(scratch + b_prev + b_next);
                bpe_heap_item_t *h_heap = (bpe_heap_item_t *)(void *)(scratch + b_prev + b_next + b_ver);
                tok_idx_run_bpe_heap(idx, sym_buf, &n_sym,
                                     h_prev, h_next, h_ver, h_heap, heap_cap);
                free(scratch);
            } else {
                size_t tmp_cnt = n_sym;
                tok_idx_run_bpe_fallback_inplace(idx, sym_buf, 0U, &tmp_cnt);
                n_sym = tmp_cnt;
            }
#else
            size_t tmp_cnt = n_sym;
            tok_idx_run_bpe_fallback_inplace(idx, sym_buf, 0U, &tmp_cnt);
            n_sym = tmp_cnt;
#endif
        }
        if (idx->use_scores && n_sym > 1U) {
            size_t tmp_cnt = n_sym;
            tok_idx_run_unigram_spans(idx, sym_buf, 0U, &tmp_cnt);
            n_sym = tmp_cnt;
        }
    }

    if (use_stack) {
        if (start_idx + n_sym > max_ids) {
            if (out_ids && max_ids > start_idx) {
                asmie_fs_memcpy(out_ids + start_idx, sym_buf,
                                (max_ids - start_idx) * sizeof(int32_t));
            }
            if (out_count) *out_count = start_idx + n_sym;
            return ASMIE_ERR_BOUNDS;
        }
        if (n_sym > 0U) {
            asmie_fs_memcpy(out_ids + start_idx, sym_buf, n_sym * sizeof(int32_t));
        }
    }

    count = start_idx + n_sym;
    if (out_count) {
        *out_count = count;
    }
    return ASMIE_OK;
}

asmie_status_t asmie_detokenize_batch(const asmie_tok_index_t *idx,
                                      const int32_t *token_ids,
                                      size_t n_tokens,
                                      char *out_buf,
                                      size_t out_cap,
                                      size_t *out_len) {
    size_t pos = 0U;
    size_t i;
    if (!idx || idx->magic != ASMIE_TOK_IDX_MAGIC || !idx->tok ||
        (n_tokens > 0U && !token_ids) || (out_cap > 0U && !out_buf)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    for (i = 0U; i < n_tokens; i++) {
        size_t piece_len = 0U;
        size_t rem = (pos < out_cap) ? (out_cap - pos) : 0U;
        asmie_status_t st = asmie_detokenize_with_hint(idx->tok, token_ids[i], idx->is_gpt2,
                                                       rem > 0U ? (out_buf + pos) : NULL,
                                                       rem, &piece_len);
        if (st != ASMIE_OK) {
            if (out_len) *out_len = pos;
            return st;
        }
        pos += piece_len;
    }
    if (out_buf && pos < out_cap) {
        out_buf[pos] = '\0';
    }
    if (out_len) {
        *out_len = pos;
    }
    return ASMIE_OK;
}

asmie_status_t asmie_ctx_set_tok_index(asmie_ctx_t *ctx,
                                       const asmie_tok_index_t *idx) {
    asmie_v5_ctx_ext_t *ext;
    if (!ctx) {
        return ASMIE_ERR_INVALID_ARG;
    }
    ext = asmie_ctx_get_v5_ext(ctx);
    if (!ext) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    if (idx && idx->magic != ASMIE_TOK_IDX_MAGIC) {
        return ASMIE_ERR_INVALID_ARG;
    }
    ext->tok_index = idx;
    return ASMIE_OK;
}

#else /* ASMIE_ARCH_ARM_CORTEX_M */

size_t asmie_tok_index_estimate_bytes(const asmie_tokenizer_t *tok) {
    ASMIE_UNUSED(tok);
    return 0U;
}

asmie_status_t asmie_tok_index_init_static(asmie_tok_index_t **out_idx,
                                           const asmie_tokenizer_t *tok,
                                           void *buf, size_t buf_bytes) {
    ASMIE_UNUSED(out_idx); ASMIE_UNUSED(tok); ASMIE_UNUSED(buf); ASMIE_UNUSED(buf_bytes);
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_tokenize_indexed(const asmie_tok_index_t *idx, const char *text,
                                      size_t text_len, int32_t *out_ids, size_t max_ids,
                                      size_t *out_count, bool add_bos) {
    ASMIE_UNUSED(idx); ASMIE_UNUSED(text); ASMIE_UNUSED(text_len); ASMIE_UNUSED(out_ids);
    ASMIE_UNUSED(max_ids); ASMIE_UNUSED(out_count); ASMIE_UNUSED(add_bos);
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_detokenize_batch(const asmie_tok_index_t *idx, const int32_t *token_ids,
                                      size_t n_tokens, char *out_buf, size_t out_cap,
                                      size_t *out_len) {
    ASMIE_UNUSED(idx); ASMIE_UNUSED(token_ids); ASMIE_UNUSED(n_tokens);
    ASMIE_UNUSED(out_buf); ASMIE_UNUSED(out_cap); ASMIE_UNUSED(out_len);
    return ASMIE_ERR_UNSUPPORTED;
}

asmie_status_t asmie_ctx_set_tok_index(asmie_ctx_t *ctx, const asmie_tok_index_t *idx) {
    ASMIE_UNUSED(ctx); ASMIE_UNUSED(idx);
    return ASMIE_ERR_UNSUPPORTED;
}

#endif /* !ASMIE_ARCH_ARM_CORTEX_M */
