/*
 * ASMIE - Assembly Inference Engine
 * tokenizer.c - Zero-Malloc Tokenizer (Raw Byte/Char, SentencePiece BPE, GPT-2 BPE, WordPiece)
 *
 * Strictly freestanding ISO C99 (zero malloc/free, zero libc headers).
 * Operates directly over flat XIP/mmap string blobs and caller output buffers.
 */

#include "core_internal.h"

/*
 * Abuse-prevention / anti-DoS bounds:
 * Prevents O(N^2) algorithmic complexity CPU exhaustion on hostile giant inputs.
 * Oversized inputs return ASMIE_ERR_BOUNDS cleanly without silent truncation.
 */
#if ASMIE_ARCH_ARM_CORTEX_M
#  define ASMIE_TOK_MAX_INPUT_BYTES  ((size_t)4096U)
#else
#  define ASMIE_TOK_MAX_INPUT_BYTES  ((size_t)65536U)
#  define ASMIE_TOK_MAX_BPE_TOKENS   ((size_t)8192U)
#  define ASMIE_TOK_MAX_MERGE_PASSES ((size_t)8192U)
#endif

/* ============================================================================
 * 1. Low-Level Vocabulary Lookup & Byte-Fallback Helpers
 * ============================================================================ */

static int32_t tok_find_piece(const asmie_tokenizer_t *tok,
                              const void *piece,
                              size_t len) {
    if (!tok || !tok->string_blob || !tok->token_offsets || !tok->token_lens) {
        return -1;
    }
    uint32_t id;
    for (id = 0U; id < tok->vocab_size; id++) {
        if ((size_t)tok->token_lens[id] == len) {
            uint32_t off = tok->token_offsets[id];
            if ((uint64_t)off + (uint64_t)len <= (uint64_t)tok->string_blob_bytes) {
                if (len == 0U || asmie_fs_memcmp(tok->string_blob + off, piece, len) == 0) {
                    return (int32_t)id;
                }
            }
        }
    }
    return -1;
}

#if ASMIE_ARCH_ARM_CORTEX_M
/*
 * Compact Bare-Metal Cortex-M Tokenizer (<500B Flash):
 * Supports direct raw-byte, greedy longest-piece & char vocab lookup over XIP
 * string_blob with zero malloc and zero GPT-2/WordPiece table bloat.
 */
asmie_status_t asmie_tokenize(const asmie_tokenizer_t *tok,
                              const char *text, size_t text_len,
                              int32_t *out_ids, size_t max_ids,
                              size_t *out_count, bool add_bos) {
    if (!tok || (text_len > 0U && !text) || (max_ids > 0U && !out_ids)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (text_len > ASMIE_TOK_MAX_INPUT_BYTES) {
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

    size_t i = 0U;
    while (i < text_len) {
        if (count >= max_ids) {
            if (out_count) *out_count = count;
            return ASMIE_ERR_BOUNDS;
        }
        if (tok->type == ASMIE_TOK_RAW_BYTE ||
            !tok->string_blob || !tok->token_offsets || !tok->token_lens) {
            uint32_t b = (uint8_t)text[i++];
            out_ids[count++] = (tok->vocab_size == 0U || b < tok->vocab_size)
                                   ? (int32_t)b
                                   : ((tok->unk_id >= 0 && (uint32_t)tok->unk_id < tok->vocab_size)
                                          ? tok->unk_id
                                          : 0);
        } else {
            /* Single-byte / char piece match against flat XIP vocabulary */
            int32_t id = tok_find_piece(tok, text + i, 1U);
            if (id < 0) {
                id = (tok->unk_id >= 0 && (uint32_t)tok->unk_id < tok->vocab_size)
                         ? tok->unk_id
                         : 0;
            }
            out_ids[count++] = id;
            i++;
        }
    }
    if (out_count) *out_count = count;
    return ASMIE_OK;
}

asmie_status_t asmie_detokenize(const asmie_tokenizer_t *tok,
                                int32_t token_id,
                                char *out_buf, size_t out_cap,
                                size_t *out_len) {
    if (!tok || (out_cap > 0U && !out_buf)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (token_id < 0) {
        return ASMIE_ERR_BOUNDS;
    }
    if (tok->type != ASMIE_TOK_RAW_BYTE && tok->type != ASMIE_TOK_NONE &&
        tok->vocab_size == 0U) {
        return ASMIE_ERR_BOUNDS;
    }
    if (tok->type == ASMIE_TOK_RAW_BYTE ||
        !tok->string_blob || !tok->token_offsets || !tok->token_lens) {
        if (tok->vocab_size > 0U && (uint32_t)token_id >= tok->vocab_size) {
            return ASMIE_ERR_BOUNDS;
        }
        if (out_len) *out_len = 1U;
        if (out_cap < 1U) return ASMIE_ERR_BOUNDS;
        out_buf[0] = (char)(uint8_t)token_id;
        if (out_cap > 1U) out_buf[1] = '\0';
        return ASMIE_OK;
    }
    if ((uint32_t)token_id >= tok->vocab_size) {
        return ASMIE_ERR_BOUNDS;
    }
    uint32_t off  = tok->token_offsets[token_id];
    size_t   plen = (size_t)tok->token_lens[token_id];
    if (plen > (size_t)tok->string_blob_bytes ||
        (size_t)off > (size_t)tok->string_blob_bytes - plen) {
        return ASMIE_ERR_CORRUPT;
    }
    if (out_len) *out_len = plen;
    if (plen > out_cap) {
        return ASMIE_ERR_BOUNDS;
    }
    if (plen > 0U) {
        asmie_fs_memcpy(out_buf, tok->string_blob + off, plen);
    }
    if (out_buf && plen < out_cap) {
        out_buf[plen] = '\0';
    }
    return ASMIE_OK;
}

#else /* !ASMIE_ARCH_ARM_CORTEX_M */

static int tok_hex_val(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'A' && c <= 'F') return 10 + (int)(c - 'A');
    if (c >= 'a' && c <= 'f') return 10 + (int)(c - 'a');
    return -1;
}

static char tok_hex_upper(uint8_t nibble) {
    nibble &= 0x0FU;
    return (nibble < 10U) ? (char)('0' + nibble) : (char)('A' + (nibble - 10U));
}

static char tok_hex_lower(uint8_t nibble) {
    nibble &= 0x0FU;
    return (nibble < 10U) ? (char)('0' + nibble) : (char)('a' + (nibble - 10U));
}

static int32_t tok_find_byte_fallback(const asmie_tokenizer_t *tok, uint8_t b) {
    char tag[6];
    tag[0] = '<';
    tag[1] = '0';
    tag[2] = 'x';
    tag[3] = tok_hex_upper((uint8_t)(b >> 4));
    tag[4] = tok_hex_upper((uint8_t)(b & 0x0FU));
    tag[5] = '>';
    int32_t id = tok_find_piece(tok, tag, 6U);
    if (id >= 0) {
        return id;
    }
    tag[3] = tok_hex_lower((uint8_t)(b >> 4));
    tag[4] = tok_hex_lower((uint8_t)(b & 0x0FU));
    id = tok_find_piece(tok, tag, 6U);
    if (id >= 0) {
        return id;
    }
    /* Raw 1-byte piece match */
    char ch = (char)b;
    return tok_find_piece(tok, &ch, 1U);
}

/*
 * Lookup merge rank for pair (a, b) in newline-separated `merges_blob`
 * formatted as "tokA tokB\n". Returns rank in [0, n_merges-1], or UINT32_MAX if absent.
 */
static uint32_t tok_find_merge_rank(const asmie_tokenizer_t *tok,
                                    const char *a, size_t la,
                                    const char *b, size_t lb) {
    if (!tok || !tok->merges_blob || tok->n_merges == 0U) {
        return UINT32_MAX;
    }
    const char *p = tok->merges_blob;
    uint32_t    rank = 0U;

    while (rank < tok->n_merges && *p != '\0') {
        const char *line_start = p;
        while (*p != '\0' && *p != '\n' && *p != '\r') {
            p++;
        }
        size_t line_len = (size_t)(p - line_start);
        if (line_len == la + 1U + lb &&
            line_start[la] == ' ' &&
            asmie_fs_memcmp(line_start, a, la) == 0 &&
            asmie_fs_memcmp(line_start + la + 1U, b, lb) == 0) {
            return rank;
        }
        while (*p == '\n' || *p == '\r') {
            p++;
        }
        rank++;
    }
    return UINT32_MAX;
}

static size_t tok_utf8_char_len(const char *s, size_t max_rem) {
    if (max_rem == 0U) {
        return 0U;
    }
    uint8_t b0 = (uint8_t)s[0];
    if ((b0 & 0x80U) == 0x00U) {
        return 1U;
    }
    if ((b0 & 0xE0U) == 0xC0U) {
        /* Reject overlong 2-byte leads 0xC0, 0xC1 and invalid continuation */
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

/*
 * GPT-2 byte-level unicode bijection (O(1) static LUTs, zero loops):
 * Printable bytes in [33..126], [161..172], [174..255] map to codepoint == byte;
 * the remaining 68 bytes map sequentially to codepoints 256..323.
 */
static const uint16_t k_tok_gpt2_b2cp[256] = {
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

static const int16_t k_tok_gpt2_cp2b[324] = {
     -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
     -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
     -1, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
     48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
     64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
     80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
     96, 97, 98, 99,100,101,102,103,104,105,106,107,108,109,110,111,
    112,113,114,115,116,117,118,119,120,121,122,123,124,125,126, -1,
     -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
     -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
     -1,161,162,163,164,165,166,167,168,169,170,171,172, -1,174,175,
    176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,
    192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,
    208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,
    224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,
    240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,
      0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
     16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
     32,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,
    142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,
    158,159,160,173
};

ASMIE_INLINE uint32_t tok_gpt2_byte_to_cp(uint8_t b) {
    return (uint32_t)k_tok_gpt2_b2cp[b];
}

ASMIE_INLINE int tok_gpt2_cp_to_byte(uint32_t cp, uint8_t *out_byte) {
    if (cp < 324U) {
        int16_t v = k_tok_gpt2_cp2b[cp];
        if (v >= 0) {
            *out_byte = (uint8_t)v;
            return 1;
        }
    }
    return 0;
}

static size_t tok_encode_utf8(uint32_t cp, char out[4]) {
    if (cp < 0x80U) {
        out[0] = (char)cp;
        return 1U;
    }
    if (cp < 0x800U) {
        out[0] = (char)(0xC0U | (cp >> 6));
        out[1] = (char)(0x80U | (cp & 0x3FU));
        return 2U;
    }
    if (cp < 0x10000U) {
        out[0] = (char)(0xE0U | (cp >> 12));
        out[1] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        out[2] = (char)(0x80U | (cp & 0x3FU));
        return 3U;
    }
    out[0] = (char)(0xF0U | (cp >> 18));
    out[1] = (char)(0x80U | ((cp >> 12) & 0x3FU));
    out[2] = (char)(0x80U | ((cp >> 6) & 0x3FU));
    out[3] = (char)(0x80U | (cp & 0x3FU));
    return 4U;
}

static size_t tok_decode_utf8(const char *s, size_t max_len, uint32_t *cp_out) {
    if (max_len == 0U) {
        *cp_out = 0U;
        return 0U;
    }
    size_t  len = tok_utf8_char_len(s, max_len);
    uint8_t b0  = (uint8_t)s[0];
    if (len == 2U) {
        *cp_out = (((uint32_t)(b0 & 0x1FU)) << 6) | (uint32_t)((uint8_t)s[1] & 0x3FU);
        return 2U;
    }
    if (len == 3U) {
        *cp_out = (((uint32_t)(b0 & 0x0FU)) << 12) |
                  (((uint32_t)((uint8_t)s[1] & 0x3FU)) << 6) |
                  (uint32_t)((uint8_t)s[2] & 0x3FU);
        return 3U;
    }
    if (len == 4U) {
        *cp_out = (((uint32_t)(b0 & 0x07U)) << 18) |
                  (((uint32_t)((uint8_t)s[1] & 0x3FU)) << 12) |
                  (((uint32_t)((uint8_t)s[2] & 0x3FU)) << 6) |
                  (uint32_t)((uint8_t)s[3] & 0x3FU);
        return 4U;
    }
    *cp_out = (uint32_t)b0;
    return 1U;
}

static int32_t tok_safe_unk(const asmie_tokenizer_t *tok) {
    if (tok->unk_id >= 0 &&
        (tok->vocab_size == 0U || (uint32_t)tok->unk_id < tok->vocab_size)) {
        return tok->unk_id;
    }
    return 0;
}

/* ============================================================================
 * 2. In-Place BPE Merge Loop (Zero Heap Allocations!)
 * ============================================================================ */

static void tok_run_bpe_merges(const asmie_tokenizer_t *tok,
                               int32_t *ids,
                               size_t start_idx,
                               size_t *count_inout) {
    char   merge_buf[512];
    int    use_merges_blob = (tok->merges_blob != NULL && tok->n_merges > 0U);
    int    use_scores      = (!use_merges_blob && tok->token_scores != NULL);
    size_t merge_passes    = 0U;

    while (*count_inout > start_idx + 1U && merge_passes < ASMIE_TOK_MAX_MERGE_PASSES) {
        merge_passes++;
        size_t   best_pos   = *count_inout;
        int32_t  best_id    = -1;
        uint32_t best_rank  = UINT32_MAX;
        float    best_score = -1e30f;
        size_t   i;

        for (i = start_idx; i + 1U < *count_inout; i++) {
            int32_t a = ids[i];
            int32_t b = ids[i + 1U];
            if (a < 0 || b < 0 ||
                (uint32_t)a >= tok->vocab_size ||
                (uint32_t)b >= tok->vocab_size) {
                continue;
            }
            size_t la = (size_t)tok->token_lens[a];
            size_t lb = (size_t)tok->token_lens[b];
            uint32_t oa = tok->token_offsets[a];
            uint32_t ob = tok->token_offsets[b];
            if (la == 0U || lb == 0U || la + lb > sizeof(merge_buf) ||
                (uint64_t)oa + (uint64_t)la > (uint64_t)tok->string_blob_bytes ||
                (uint64_t)ob + (uint64_t)lb > (uint64_t)tok->string_blob_bytes) {
                continue;
            }
            const char *pa = tok->string_blob + oa;
            const char *pb = tok->string_blob + ob;

            asmie_fs_memcpy(merge_buf, pa, la);
            asmie_fs_memcpy(merge_buf + la, pb, lb);

            int32_t mid = tok_find_piece(tok, merge_buf, la + lb);
            if (mid < 0) {
                continue;
            }

            if (use_merges_blob) {
                uint32_t r = tok_find_merge_rank(tok, pa, la, pb, lb);
                if (r < best_rank) {
                    best_rank = r;
                    best_id   = mid;
                    best_pos  = i;
                }
            } else if (use_scores) {
                float sc = tok->token_scores[mid];
                if (best_id < 0 || sc > best_score) {
                    best_score = sc;
                    best_id    = mid;
                    best_pos   = i;
                }
            } else {
                /* Lowest merged token ID acts as canonical BPE rank */
                if (best_id < 0 || mid < best_id) {
                    best_id  = mid;
                    best_pos = i;
                }
            }
        }

        if (best_id < 0 || best_pos >= *count_inout) {
            break;
        }

        ids[best_pos] = best_id;
        size_t tail = (*count_inout) - (best_pos + 2U);
        if (tail > 0U) {
            asmie_fs_memmove(&ids[best_pos + 1U], &ids[best_pos + 2U],
                             tail * sizeof(int32_t));
        }
        (*count_inout)--;
    }

    /*
     * SentencePiece Unigram fallback pass (when `token_scores != NULL` and no
     * explicit BPE merge list): collapse spans of 2..6 adjacent pieces whose
     * concatenation exists in the vocabulary with a higher score than the sum
     * of its sub-pieces (handles Unigram vocabs missing intermediate 2-merges).
     */
    if (use_scores && *count_inout > start_idx + 1U) {
        size_t uni_passes = 0U;
        while (uni_passes < ASMIE_TOK_MAX_MERGE_PASSES) {
            uni_passes++;
            size_t  best_pos   = *count_inout;
            size_t  best_span  = 0U;
            int32_t best_id    = -1;
            float   best_gain  = 0.0f;
            size_t  i;

            for (i = start_idx; i + 1U < *count_inout; i++) {
                size_t total_len = 0U;
                float  sub_sum   = 0.0f;
                size_t span;
                size_t max_span  = (*count_inout - i);
                if (max_span > 6U) {
                    max_span = 6U;
                }

                for (span = 1U; span <= max_span; span++) {
                    int32_t tid = ids[i + span - 1U];
                    if (tid < 0 || (uint32_t)tid >= tok->vocab_size) {
                        break;
                    }
                    size_t   tl = (size_t)tok->token_lens[tid];
                    uint32_t to = tok->token_offsets[tid];
                    if (tl == 0U || total_len + tl > sizeof(merge_buf) ||
                        (uint64_t)to + (uint64_t)tl > (uint64_t)tok->string_blob_bytes) {
                        break;
                    }
                    asmie_fs_memcpy(merge_buf + total_len,
                                    tok->string_blob + to, tl);
                    total_len += tl;
                    sub_sum   += tok->token_scores[tid];

                    if (span >= 2U) {
                        int32_t mid = tok_find_piece(tok, merge_buf, total_len);
                        if (mid >= 0) {
                            float gain = tok->token_scores[mid] - sub_sum;
                            if (gain > best_gain) {
                                best_gain = gain;
                                best_id   = mid;
                                best_pos  = i;
                                best_span = span;
                            }
                        }
                    }
                }
            }

            if (best_id < 0 || best_span < 2U) {
                break;
            }
            ids[best_pos] = best_id;
            size_t tail = (*count_inout) - (best_pos + best_span);
            if (tail > 0U) {
                asmie_fs_memmove(&ids[best_pos + 1U],
                                 &ids[best_pos + best_span],
                                 tail * sizeof(int32_t));
            }
            *count_inout -= (best_span - 1U);
        }
    }
}

/* ============================================================================
 * 3. Public Tokenize API (`asmie_tokenize`)
 * ============================================================================ */

asmie_status_t asmie_tokenize(const asmie_tokenizer_t *tok,
                              const char *text, size_t text_len,
                              int32_t *out_ids, size_t max_ids,
                              size_t *out_count, bool add_bos) {
    if (!tok || (text_len > 0U && !text) || (max_ids > 0U && !out_ids)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (text_len > ASMIE_TOK_MAX_INPUT_BYTES) {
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

#if !ASMIE_FREESTANDING
    /*
     * Hosted fast path for large vocabularies (> 2048 tokens):
     * Build a bounded single-pass O(1) hash index, run O(N log N) BPE/SPM/WP
     * bit-identically, and destroy immediately before return (0 leaks).
     */
    if (tok->vocab_size > 2048U &&
        text_len >= 4U &&
        (tok->type == ASMIE_TOK_BPE ||
         tok->type == ASMIE_TOK_SPM ||
         tok->type == ASMIE_TOK_WORDPIECE) &&
        tok->string_blob && tok->token_offsets && tok->token_lens) {
        asmie_tok_index_t *tmp_idx = NULL;
        if (asmie_tok_index_create(&tmp_idx, tok) == ASMIE_OK && tmp_idx != NULL) {
            asmie_status_t st = asmie_tokenize_indexed(tmp_idx, text, text_len,
                                                       out_ids, max_ids,
                                                       out_count, add_bos);
            asmie_tok_index_destroy(tmp_idx);
            return st;
        }
    }
#endif

    /* Raw byte tokenizer or missing string blob fallback */
    if (tok->type == ASMIE_TOK_RAW_BYTE ||
        tok->type == ASMIE_TOK_NONE ||
        !tok->string_blob || !tok->token_offsets || !tok->token_lens) {
        size_t i;
        for (i = 0U; i < text_len; i++) {
            if (count >= max_ids) {
                if (out_count) *out_count = count;
                return ASMIE_ERR_BOUNDS;
            }
            uint32_t b = (uint8_t)text[i];
            if (tok->vocab_size == 0U || b < tok->vocab_size) {
                out_ids[count++] = (int32_t)b;
            } else {
                out_ids[count++] = tok_safe_unk(tok);
            }
        }
        if (out_count) *out_count = count;
        return ASMIE_OK;
    }

    /* WordPiece greedy longest-match-first */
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
                        found_id = tok_find_piece(tok, text + cur, seg_len);
                    } else if (seg_len + 2U <= sizeof(wp_buf)) {
                        wp_buf[0] = '#';
                        wp_buf[1] = '#';
                        asmie_fs_memcpy(wp_buf + 2U, text + cur, seg_len);
                        found_id = tok_find_piece(tok, wp_buf, seg_len + 2U);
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
                    out_ids[count++] = tok_safe_unk(tok);
                    break;
                }
            }
            pos = wend;
        }
        if (out_count) *out_count = count;
        return ASMIE_OK;
    }

    /* SentencePiece (`ASMIE_TOK_SPM`) & Byte-Level BPE (`ASMIE_TOK_BPE`) */
    const uint8_t spm_space[3]  = { 0xE2U, 0x96U, 0x81U }; /* U+2581 */
    const uint8_t gpt2_space[2] = { 0xC4U, 0xA0U };        /* U+0120 */

    int has_spm_space  = (tok->type == ASMIE_TOK_SPM) &&
                         (tok_find_piece(tok, spm_space, 3U) >= 0) &&
                         (tok_find_piece(tok, " ", 1U) < 0);
    int has_gpt2_bytes = (tok->type == ASMIE_TOK_BPE) &&
                         (tok_find_piece(tok, gpt2_space, 2U) >= 0) &&
                         (tok_find_piece(tok, " ", 1U) < 0);

    size_t i = 0U;
    while (i < text_len) {
        if (has_gpt2_bytes) {
            uint8_t  b = (uint8_t)text[i];
            uint32_t cp = tok_gpt2_byte_to_cp(b);
            char     u8[4];
            size_t   u8_len = tok_encode_utf8(cp, u8);
            int32_t  id = tok_find_piece(tok, u8, u8_len);
            if (id < 0) {
                id = tok_find_byte_fallback(tok, b);
            }
            if (id < 0) {
                id = tok_safe_unk(tok);
            }
            if (count >= max_ids) {
                if (out_count) *out_count = count;
                return ASMIE_ERR_BOUNDS;
            }
            out_ids[count++] = id;
            i++;
            continue;
        }

        size_t clen = tok_utf8_char_len(text + i, text_len - i);
        int32_t id  = -1;

        if (has_spm_space && clen == 1U && text[i] == ' ') {
            id = tok_find_piece(tok, spm_space, 3U);
        }
        if (id < 0) {
            id = tok_find_piece(tok, text + i, clen);
        }

        if (id >= 0) {
            if (count >= max_ids) {
                if (out_count) *out_count = count;
                return ASMIE_ERR_BOUNDS;
            }
            out_ids[count++] = id;
        } else {
            /* Emit per-byte fallback tokens */
            size_t b_idx;
            for (b_idx = 0U; b_idx < clen; b_idx++) {
                int32_t bid = tok_find_byte_fallback(tok, (uint8_t)text[i + b_idx]);
                if (bid < 0) {
                    bid = tok_safe_unk(tok);
                }
                if (count >= max_ids) {
                    if (out_count) *out_count = count;
                    return ASMIE_ERR_BOUNDS;
                }
                out_ids[count++] = bid;
            }
        }
        i += clen;
    }

    /* Reject oversized initial BPE token stream before O(N^2) merge loop */
    if (count > start_idx && (count - start_idx) > ASMIE_TOK_MAX_BPE_TOKENS) {
        if (out_count) {
            *out_count = 0U;
        }
        return ASMIE_ERR_BOUNDS;
    }

    /* Run in-place greedy BPE merges */
    tok_run_bpe_merges(tok, out_ids, start_idx, &count);

    if (out_count) {
        *out_count = count;
    }
    return ASMIE_OK;
}

/* ============================================================================
 * 4. Public Detokenize API (`asmie_detokenize`)
 * ============================================================================ */

#if !ASMIE_FREESTANDING && (defined(__GNUC__) || defined(__clang__)) && \
    defined(__SIZEOF_POINTER__) && (__SIZEOF_POINTER__ == 8)
static uint64_t tok_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= UINT64_C(0xBF58476D1CE4E5B9);
    x ^= x >> 27;
    x *= UINT64_C(0x94D049BB133111EB);
    x ^= x >> 31;
    return x;
}

static uint64_t tok_fingerprint_gpt2(const asmie_tokenizer_t *tok) {
    uint64_t h = tok_mix64((uint64_t)(uintptr_t)tok->string_blob);
    h = tok_mix64(h ^ (uint64_t)(uintptr_t)tok->token_offsets);
    h = tok_mix64(h ^ (uint64_t)(uintptr_t)tok->token_lens);
    h = tok_mix64(h ^ (((uint64_t)tok->vocab_size << 32) | (uint64_t)tok->string_blob_bytes));
    if (tok->vocab_size > 0U) {
        uint32_t id0 = 0U;
        uint32_t idm = tok->vocab_size >> 1;
        uint32_t idl = tok->vocab_size - 1U;
        uint64_t s0  = ((uint64_t)tok->token_offsets[id0] << 16) | (uint64_t)tok->token_lens[id0];
        uint64_t sm  = ((uint64_t)tok->token_offsets[idm] << 16) | (uint64_t)tok->token_lens[idm];
        uint64_t sl  = ((uint64_t)tok->token_offsets[idl] << 16) | (uint64_t)tok->token_lens[idl];
        h = tok_mix64(h ^ s0);
        h = tok_mix64(h ^ sm);
        h = tok_mix64(h ^ sl);
        if (tok->string_blob_bytes > 0U) {
            uint64_t b0 = (uint64_t)(uint8_t)tok->string_blob[0];
            uint64_t bm = (uint64_t)(uint8_t)tok->string_blob[tok->string_blob_bytes >> 1];
            uint64_t bl = (uint64_t)(uint8_t)tok->string_blob[tok->string_blob_bytes - 1U];
            h = tok_mix64(h ^ (b0 | (bm << 8) | (bl << 16)));
        }
    }
    return h;
}

static uint64_t g_tok_gpt2_cache[8];
#endif

int asmie_tok_is_gpt2_encoded(const asmie_tokenizer_t *tok) {
    if (!tok || tok->type != ASMIE_TOK_BPE ||
        !tok->string_blob || !tok->token_offsets || !tok->token_lens ||
        tok->vocab_size == 0U) {
        return 0;
    }

#if !ASMIE_FREESTANDING && (defined(__GNUC__) || defined(__clang__)) && \
    defined(__SIZEOF_POINTER__) && (__SIZEOF_POINTER__ == 8)
    uint64_t tag_key = 0U;
    size_t   slot    = 0U;
    if (tok->vocab_size > 64U) {
        uint64_t fp = tok_fingerprint_gpt2(tok);
        tag_key     = fp & ~UINT64_C(3);
        slot        = (size_t)((fp >> 2) & UINT64_C(7));
        uint64_t cached = __atomic_load_n(&g_tok_gpt2_cache[slot], __ATOMIC_RELAXED);
        if ((cached & ~UINT64_C(3)) == tag_key && (cached & UINT64_C(2)) != 0U) {
            return (int)(cached & UINT64_C(1));
        }
    }
#endif

    /* Single-pass scan for U+0120 (0xC4 0xA0) and ASCII space ' ' (early exit on ' ') */
    int      found_gpt2_sp = 0;
    uint32_t id;
    uint64_t blob_bytes = (uint64_t)tok->string_blob_bytes;
    for (id = 0U; id < tok->vocab_size; id++) {
        uint16_t len = tok->token_lens[id];
        if (len == 1U) {
            uint32_t off = tok->token_offsets[id];
            if ((uint64_t)off + 1U <= blob_bytes && tok->string_blob[off] == ' ') {
                found_gpt2_sp = 0;
                break;
            }
        } else if (len == 2U && !found_gpt2_sp) {
            uint32_t off = tok->token_offsets[id];
            if ((uint64_t)off + 2U <= blob_bytes &&
                (uint8_t)tok->string_blob[off] == 0xC4U &&
                (uint8_t)tok->string_blob[off + 1U] == 0xA0U) {
                found_gpt2_sp = 1;
            }
        }
    }

#if !ASMIE_FREESTANDING && (defined(__GNUC__) || defined(__clang__)) && \
    defined(__SIZEOF_POINTER__) && (__SIZEOF_POINTER__ == 8)
    if (tok->vocab_size > 64U) {
        uint64_t entry = tag_key | UINT64_C(2) | (found_gpt2_sp ? UINT64_C(1) : UINT64_C(0));
        __atomic_store_n(&g_tok_gpt2_cache[slot], entry, __ATOMIC_RELAXED);
    }
#endif

    return found_gpt2_sp;
}

asmie_status_t asmie_detokenize_with_hint(const asmie_tokenizer_t *tok,
                                          int32_t token_id,
                                          int is_gpt2_encoded,
                                          char *out_buf, size_t out_cap,
                                          size_t *out_len) {
    if (!tok || (out_cap > 0U && !out_buf)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (token_id < 0) {
        return ASMIE_ERR_BOUNDS;
    }
    if (tok->type != ASMIE_TOK_RAW_BYTE && tok->type != ASMIE_TOK_NONE &&
        tok->vocab_size == 0U) {
        return ASMIE_ERR_BOUNDS;
    }

    /* Raw byte mode or absent string table */
    if (tok->type == ASMIE_TOK_RAW_BYTE ||
        !tok->string_blob || !tok->token_offsets || !tok->token_lens) {
        if (tok->vocab_size > 0U && (uint32_t)token_id >= tok->vocab_size) {
            return ASMIE_ERR_BOUNDS;
        }
        if (token_id >= 256) {
            if (out_len) *out_len = 0U;
            if (out_buf && out_cap > 0U) out_buf[0] = '\0';
            return ASMIE_OK;
        }
        if (out_len) *out_len = 1U;
        if (out_cap < 1U) {
            return ASMIE_ERR_BOUNDS;
        }
        out_buf[0] = (char)(uint8_t)token_id;
        if (out_cap > 1U) {
            out_buf[1] = '\0';
        }
        return ASMIE_OK;
    }

    if ((uint32_t)token_id >= tok->vocab_size) {
        return ASMIE_ERR_BOUNDS;
    }

    uint32_t off  = tok->token_offsets[token_id];
    size_t   plen = (size_t)tok->token_lens[token_id];
    if ((uint64_t)off + (uint64_t)plen > (uint64_t)tok->string_blob_bytes) {
        return ASMIE_ERR_CORRUPT;
    }

    const char *p = tok->string_blob + off;

    /* Decode <0xXX> byte-fallback token */
    if (plen == 6U && p[0] == '<' && p[1] == '0' &&
        (p[2] == 'x' || p[2] == 'X') && p[5] == '>') {
        int hi = tok_hex_val(p[3]);
        int lo = tok_hex_val(p[4]);
        if (hi >= 0 && lo >= 0) {
            if (out_len) *out_len = 1U;
            if (out_cap < 1U) {
                return ASMIE_ERR_BOUNDS;
            }
            out_buf[0] = (char)(uint8_t)((hi << 4) | lo);
            if (out_cap > 1U) {
                out_buf[1] = '\0';
            }
            return ASMIE_OK;
        }
    }

    size_t written = 0U;
    size_t i       = 0U;

    if (tok->type == ASMIE_TOK_SPM) {
        /* Convert SentencePiece U+2581 (\xE2\x96\x81) back to ASCII space */
        while (i < plen) {
            char ch;
            if (i + 3U <= plen &&
                (uint8_t)p[i] == 0xE2U &&
                (uint8_t)p[i + 1U] == 0x96U &&
                (uint8_t)p[i + 2U] == 0x81U) {
                ch = ' ';
                i += 3U;
            } else {
                ch = p[i];
                i++;
            }
            if (written < out_cap) {
                out_buf[written] = ch;
            }
            written++;
        }
    } else if (tok->type == ASMIE_TOK_BPE) {
        /* Convert GPT-2 unicode byte-level glyphs back to raw bytes in O(1)/char */
        if (is_gpt2_encoded) {
            while (i < plen) {
                uint8_t b0 = (uint8_t)p[i];
                if (b0 < 0x80U) {
                    /* Fast ASCII printable path (33..126 map directly to self) */
                    if (written < out_cap) {
                        out_buf[written] = (char)b0;
                    }
                    written++;
                    i++;
                } else if ((b0 & 0xE0U) == 0xC0U && b0 >= 0xC2U &&
                           i + 1U < plen && (((uint8_t)p[i + 1U] & 0xC0U) == 0x80U)) {
                    uint32_t cp = (((uint32_t)(b0 & 0x1FU)) << 6) |
                                  (uint32_t)((uint8_t)p[i + 1U] & 0x3FU);
                    uint8_t  b = 0U;
                    if (tok_gpt2_cp_to_byte(cp, &b)) {
                        if (written < out_cap) {
                            out_buf[written] = (char)b;
                        }
                        written++;
                    } else {
                        if (written < out_cap) out_buf[written] = p[i];
                        written++;
                        if (written < out_cap) out_buf[written] = p[i + 1U];
                        written++;
                    }
                    i += 2U;
                } else {
                    uint32_t cp = 0U;
                    size_t   step = tok_decode_utf8(p + i, plen - i, &cp);
                    uint8_t  b = 0U;
                    if (tok_gpt2_cp_to_byte(cp, &b)) {
                        if (written < out_cap) {
                            out_buf[written] = (char)b;
                        }
                        written++;
                    } else {
                        size_t k;
                        for (k = 0U; k < step; k++) {
                            if (written < out_cap) {
                                out_buf[written] = p[i + k];
                            }
                            written++;
                        }
                    }
                    i += step;
                }
            }
        } else {
            for (i = 0U; i < plen; i++) {
                if (written < out_cap) {
                    out_buf[written] = p[i];
                }
                written++;
            }
        }
    } else {
        /* WordPiece: strip leading "##" continuation prefix when detokenizing */
        if (tok->type == ASMIE_TOK_WORDPIECE && plen >= 2U &&
            p[0] == '#' && p[1] == '#') {
            i = 2U;
        }
        for (; i < plen; i++) {
            if (written < out_cap) {
                out_buf[written] = p[i];
            }
            written++;
        }
    }

    if (out_len) {
        *out_len = written;
    }
    if (written > out_cap) {
        return ASMIE_ERR_BOUNDS;
    }
    if (out_buf && written < out_cap) {
        out_buf[written] = '\0';
    }
    return ASMIE_OK;
}

asmie_status_t asmie_detokenize(const asmie_tokenizer_t *tok,
                                int32_t token_id,
                                char *out_buf, size_t out_cap,
                                size_t *out_len) {
    int is_gpt2 = (tok && tok->type == ASMIE_TOK_BPE)
                      ? asmie_tok_is_gpt2_encoded(tok)
                      : 0;
    return asmie_detokenize_with_hint(tok, token_id, is_gpt2,
                                      out_buf, out_cap, out_len);
}
#endif /* !ASMIE_ARCH_ARM_CORTEX_M */
