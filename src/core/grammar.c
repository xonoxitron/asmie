/*
 * ASMIE - Assembly Inference Engine
 * grammar.c - Zero-Malloc Constrained Decoding FSM (RFC 8259 JSON & Closed-Set ENUM)
 *
 * Strictly freestanding ISO C99 (zero malloc/free, zero libc headers).
 * Supports incremental byte-level RFC 8259 JSON validation up to nesting depth 32
 * and closed-set exact string enumerations across arbitrary multi-byte BPE/SPM tokens.
 */

#include "core_internal.h"

/* ============================================================================
 * 1. RFC 8259 JSON Incremental State Machine
 * ============================================================================ */

enum {
    JCONT_OBJ = 1U,
    JCONT_ARR = 2U
};

enum {
    JST_VALUE          = 0U,  /* Expecting any JSON value (optional leading ws) */
    JST_OBJ_START      = 1U,  /* After '{': ws, '}', or key '"' */
    JST_OBJ_KEY        = 2U,  /* After ',' in object: ws or key '"' (no trailing comma) */
    JST_OBJ_COLON      = 3U,  /* After object key string: ws or ':' */
    JST_ARR_START      = 4U,  /* After '[': ws, ']', or any JSON value */
    JST_AFTER_VALUE    = 5U,  /* After value with depth > 0: ws, ',', or closing brace */
    JST_DONE           = 6U,  /* After root value (depth == 0): trailing ws only */
    JST_STRING         = 7U,  /* Inside "..." (json_flags==1 means object key) */
    JST_NUM_NEG        = 8U,  /* After '-': must see digit 0..9 */
    JST_NUM_ZERO       = 9U,  /* After '0' or '-0': '.', 'e'/'E', or delimiter */
    JST_NUM_INT        = 10U, /* After [1-9][0-9]*: digit, '.', 'e'/'E', or delimiter */
    JST_NUM_DOT        = 11U, /* After '.': must see digit 0..9 */
    JST_NUM_FRAC       = 12U, /* After fraction digit: digit, 'e'/'E', or delimiter */
    JST_NUM_EXP_SIGN   = 13U, /* After 'e'/'E': '+', '-', or digit */
    JST_NUM_EXP_DIGIT0 = 14U, /* After 'e+'/'e-': must see digit 0..9 */
    JST_NUM_EXP        = 15U, /* After exponent digit: digit or delimiter */
    JST_LIT_TRUE       = 16U, /* Matching "true" (substate = index 1..3) */
    JST_LIT_FALSE      = 17U, /* Matching "false" (substate = index 1..4) */
    JST_LIT_NULL       = 18U  /* Matching "null" (substate = index 1..3) */
};

/* String substates inside JST_STRING */
enum {
    JSTR_NORMAL     = 0U,
    JSTR_ESC        = 1U,  /* After '\' */
    JSTR_UHEX_0     = 2U,  /* \uXXXX hex digit 0 */
    JSTR_UHEX_1     = 3U,  /* \uXXXX hex digit 1 */
    JSTR_UHEX_2     = 4U,  /* \uXXXX hex digit 2 */
    JSTR_UHEX_3     = 5U,  /* \uXXXX hex digit 3 */
    JSTR_UTF8_1     = 10U, /* Expect 1 continuation byte 0x80..0xBF */
    JSTR_UTF8_2     = 11U, /* Expect 2 continuation bytes */
    JSTR_UTF8_3     = 12U, /* Expect 3 continuation bytes */
    JSTR_UTF8_E0    = 13U, /* After 0xE0: expect 0xA0..0xBF then 1 cont */
    JSTR_UTF8_ED    = 14U, /* After 0xED: expect 0x80..0x9F then 1 cont */
    JSTR_UTF8_F0    = 15U, /* After 0xF0: expect 0x90..0xBF then 2 cont */
    JSTR_UTF8_F4    = 16U  /* After 0xF4: expect 0x80..0x8F then 2 cont */
};

ASMIE_INLINE int json_is_ws(uint8_t b) {
    return (b == 0x20U || b == 0x09U || b == 0x0AU || b == 0x0DU);
}

ASMIE_INLINE int json_is_digit(uint8_t b) {
    return (b >= (uint8_t)'0' && b <= (uint8_t)'9');
}

ASMIE_INLINE int json_is_hex(uint8_t b) {
    return (b >= (uint8_t)'0' && b <= (uint8_t)'9') ||
           (b >= (uint8_t)'a' && b <= (uint8_t)'f') ||
           (b >= (uint8_t)'A' && b <= (uint8_t)'F');
}

static void json_update_complete(asmie_grammar_t *g) {
    if (g->depth == 0U &&
        (g->state == JST_DONE ||
         g->state == JST_NUM_ZERO ||
         g->state == JST_NUM_INT ||
         g->state == JST_NUM_FRAC ||
         g->state == JST_NUM_EXP)) {
        g->complete = 1U;
    } else {
        g->complete = 0U;
    }
}

static void json_finish_value(asmie_grammar_t *g) {
    g->substate   = 0U;
    g->json_flags = 0U;
    g->state      = (g->depth == 0U) ? JST_DONE : JST_AFTER_VALUE;
}

/* Consume a delimiter/whitespace byte right after a completed value/number */
static int json_step_after_value(asmie_grammar_t *g, uint8_t b) {
    if (g->depth == 0U) {
        g->state = JST_DONE;
        return json_is_ws(b);
    }

    g->state = JST_AFTER_VALUE;
    if (json_is_ws(b)) {
        return 1;
    }
    uint8_t top = g->stack[g->depth - 1U];
    if (b == (uint8_t)',') {
        g->state = (top == JCONT_OBJ) ? JST_OBJ_KEY : JST_VALUE;
        return 1;
    }
    if (b == (uint8_t)'}' && top == JCONT_OBJ) {
        g->depth--;
        json_finish_value(g);
        return 1;
    }
    if (b == (uint8_t)']' && top == JCONT_ARR) {
        g->depth--;
        json_finish_value(g);
        return 1;
    }
    return 0;
}

static int json_start_value(asmie_grammar_t *g, uint8_t b) {
    if (json_is_ws(b)) {
        return 1;
    }
    if (b == (uint8_t)'{') {
        if (g->depth >= ASMIE_GRAMMAR_MAX_DEPTH) {
            return 0;
        }
        g->stack[g->depth++] = (uint8_t)JCONT_OBJ;
        g->state             = JST_OBJ_START;
        g->substate          = 0U;
        g->json_flags        = 0U;
        return 1;
    }
    if (b == (uint8_t)'[') {
        if (g->depth >= ASMIE_GRAMMAR_MAX_DEPTH) {
            return 0;
        }
        g->stack[g->depth++] = (uint8_t)JCONT_ARR;
        g->state             = JST_ARR_START;
        g->substate          = 0U;
        g->json_flags        = 0U;
        return 1;
    }
    if (b == (uint8_t)'"') {
        g->state      = JST_STRING;
        g->substate   = JSTR_NORMAL;
        g->json_flags = 0U; /* Value string */
        return 1;
    }
    if (b == (uint8_t)'-') {
        g->state    = JST_NUM_NEG;
        g->substate = 0U;
        return 1;
    }
    if (b == (uint8_t)'0') {
        g->state    = JST_NUM_ZERO;
        g->substate = 0U;
        return 1;
    }
    if (b >= (uint8_t)'1' && b <= (uint8_t)'9') {
        g->state    = JST_NUM_INT;
        g->substate = 0U;
        return 1;
    }
    if (b == (uint8_t)'t') {
        g->state    = JST_LIT_TRUE;
        g->substate = 1U;
        return 1;
    }
    if (b == (uint8_t)'f') {
        g->state    = JST_LIT_FALSE;
        g->substate = 1U;
        return 1;
    }
    if (b == (uint8_t)'n') {
        g->state    = JST_LIT_NULL;
        g->substate = 1U;
        return 1;
    }
    return 0;
}

static int json_step_string(asmie_grammar_t *g, uint8_t b) {
    switch (g->substate) {
        case JSTR_NORMAL:
            if (b == (uint8_t)'"') {
                if (g->json_flags != 0U) {
                    g->state      = JST_OBJ_COLON;
                    g->substate   = 0U;
                    g->json_flags = 0U;
                } else {
                    json_finish_value(g);
                }
                return 1;
            }
            if (b == (uint8_t)'\\') {
                g->substate = JSTR_ESC;
                return 1;
            }
            if (b < 0x20U) {
                return 0; /* RFC 8259 forbids unescaped control characters U+0000..U+001F */
            }
            if (b <= 0x7FU) {
                return 1;
            }
            /* RFC 3629 strict UTF-8 multi-byte lead validation */
            if (b >= 0xC2U && b <= 0xDFU) {
                g->substate = JSTR_UTF8_1;
                return 1;
            }
            if (b == 0xE0U) {
                g->substate = JSTR_UTF8_E0;
                return 1;
            }
            if ((b >= 0xE1U && b <= 0xECU) || (b >= 0xEEU && b <= 0xEFU)) {
                g->substate = JSTR_UTF8_2;
                return 1;
            }
            if (b == 0xEDU) {
                g->substate = JSTR_UTF8_ED;
                return 1;
            }
            if (b == 0xF0U) {
                g->substate = JSTR_UTF8_F0;
                return 1;
            }
            if (b >= 0xF1U && b <= 0xF3U) {
                g->substate = JSTR_UTF8_3;
                return 1;
            }
            if (b == 0xF4U) {
                g->substate = JSTR_UTF8_F4;
                return 1;
            }
            return 0;

        case JSTR_ESC:
            if (b == (uint8_t)'"' || b == (uint8_t)'\\' || b == (uint8_t)'/' ||
                b == (uint8_t)'b' || b == (uint8_t)'f'  || b == (uint8_t)'n' ||
                b == (uint8_t)'r' || b == (uint8_t)'t') {
                g->substate = JSTR_NORMAL;
                return 1;
            }
            if (b == (uint8_t)'u') {
                g->substate = JSTR_UHEX_0;
                return 1;
            }
            return 0;

        case JSTR_UHEX_0:
        case JSTR_UHEX_1:
        case JSTR_UHEX_2:
        case JSTR_UHEX_3:
            if (!json_is_hex(b)) {
                return 0;
            }
            g->substate = (g->substate == JSTR_UHEX_3) ? JSTR_NORMAL : (g->substate + 1U);
            return 1;

        case JSTR_UTF8_1:
            if (b < 0x80U || b > 0xBFU) return 0;
            g->substate = JSTR_NORMAL;
            return 1;

        case JSTR_UTF8_2:
            if (b < 0x80U || b > 0xBFU) return 0;
            g->substate = JSTR_UTF8_1;
            return 1;

        case JSTR_UTF8_3:
            if (b < 0x80U || b > 0xBFU) return 0;
            g->substate = JSTR_UTF8_2;
            return 1;

        case JSTR_UTF8_E0:
            if (b < 0xA0U || b > 0xBFU) return 0;
            g->substate = JSTR_UTF8_1;
            return 1;

        case JSTR_UTF8_ED:
            if (b < 0x80U || b > 0x9FU) return 0;
            g->substate = JSTR_UTF8_1;
            return 1;

        case JSTR_UTF8_F0:
            if (b < 0x90U || b > 0xBFU) return 0;
            g->substate = JSTR_UTF8_2;
            return 1;

        case JSTR_UTF8_F4:
            if (b < 0x80U || b > 0x8FU) return 0;
            g->substate = JSTR_UTF8_2;
            return 1;

        default:
            return 0;
    }
}

static int json_step_byte(asmie_grammar_t *g, uint8_t b) {
    int ok = 0;

    switch (g->state) {
        case JST_VALUE:
            ok = json_start_value(g, b);
            break;

        case JST_OBJ_START:
            if (json_is_ws(b)) {
                ok = 1;
            } else if (b == (uint8_t)'}') {
                if (g->depth > 0U && g->stack[g->depth - 1U] == JCONT_OBJ) {
                    g->depth--;
                    json_finish_value(g);
                    ok = 1;
                }
            } else if (b == (uint8_t)'"') {
                g->state      = JST_STRING;
                g->substate   = JSTR_NORMAL;
                g->json_flags = 1U; /* Object key string */
                ok = 1;
            }
            break;

        case JST_OBJ_KEY:
            if (json_is_ws(b)) {
                ok = 1;
            } else if (b == (uint8_t)'"') {
                g->state      = JST_STRING;
                g->substate   = JSTR_NORMAL;
                g->json_flags = 1U;
                ok = 1;
            }
            break;

        case JST_OBJ_COLON:
            if (json_is_ws(b)) {
                ok = 1;
            } else if (b == (uint8_t)':') {
                g->state = JST_VALUE;
                ok = 1;
            }
            break;

        case JST_ARR_START:
            if (json_is_ws(b)) {
                ok = 1;
            } else if (b == (uint8_t)']') {
                if (g->depth > 0U && g->stack[g->depth - 1U] == JCONT_ARR) {
                    g->depth--;
                    json_finish_value(g);
                    ok = 1;
                }
            } else {
                ok = json_start_value(g, b);
            }
            break;

        case JST_AFTER_VALUE:
            ok = json_step_after_value(g, b);
            break;

        case JST_DONE:
            ok = json_is_ws(b);
            break;

        case JST_STRING:
            ok = json_step_string(g, b);
            break;

        case JST_NUM_NEG:
            if (b == (uint8_t)'0') {
                g->state = JST_NUM_ZERO;
                ok = 1;
            } else if (b >= (uint8_t)'1' && b <= (uint8_t)'9') {
                g->state = JST_NUM_INT;
                ok = 1;
            }
            break;

        case JST_NUM_ZERO:
            if (b == (uint8_t)'.') {
                g->state = JST_NUM_DOT;
                ok = 1;
            } else if (b == (uint8_t)'e' || b == (uint8_t)'E') {
                g->state = JST_NUM_EXP_SIGN;
                ok = 1;
            } else {
                ok = json_step_after_value(g, b);
            }
            break;

        case JST_NUM_INT:
            if (json_is_digit(b)) {
                ok = 1;
            } else if (b == (uint8_t)'.') {
                g->state = JST_NUM_DOT;
                ok = 1;
            } else if (b == (uint8_t)'e' || b == (uint8_t)'E') {
                g->state = JST_NUM_EXP_SIGN;
                ok = 1;
            } else {
                ok = json_step_after_value(g, b);
            }
            break;

        case JST_NUM_DOT:
            if (json_is_digit(b)) {
                g->state = JST_NUM_FRAC;
                ok = 1;
            }
            break;

        case JST_NUM_FRAC:
            if (json_is_digit(b)) {
                ok = 1;
            } else if (b == (uint8_t)'e' || b == (uint8_t)'E') {
                g->state = JST_NUM_EXP_SIGN;
                ok = 1;
            } else {
                ok = json_step_after_value(g, b);
            }
            break;

        case JST_NUM_EXP_SIGN:
            if (b == (uint8_t)'+' || b == (uint8_t)'-') {
                g->state = JST_NUM_EXP_DIGIT0;
                ok = 1;
            } else if (json_is_digit(b)) {
                g->state = JST_NUM_EXP;
                ok = 1;
            }
            break;

        case JST_NUM_EXP_DIGIT0:
            if (json_is_digit(b)) {
                g->state = JST_NUM_EXP;
                ok = 1;
            }
            break;

        case JST_NUM_EXP:
            if (json_is_digit(b)) {
                ok = 1;
            } else {
                ok = json_step_after_value(g, b);
            }
            break;

        case JST_LIT_TRUE: {
            static const uint8_t lit_true[4] = { 't', 'r', 'u', 'e' };
            if (g->substate < 4U && b == lit_true[g->substate]) {
                g->substate++;
                if (g->substate == 4U) {
                    json_finish_value(g);
                }
                ok = 1;
            }
            break;
        }

        case JST_LIT_FALSE: {
            static const uint8_t lit_false[5] = { 'f', 'a', 'l', 's', 'e' };
            if (g->substate < 5U && b == lit_false[g->substate]) {
                g->substate++;
                if (g->substate == 5U) {
                    json_finish_value(g);
                }
                ok = 1;
            }
            break;
        }

        case JST_LIT_NULL: {
            static const uint8_t lit_null[4] = { 'n', 'u', 'l', 'l' };
            if (g->substate < 4U && b == lit_null[g->substate]) {
                g->substate++;
                if (g->substate == 4U) {
                    json_finish_value(g);
                }
                ok = 1;
            }
            break;
        }

        default:
            ok = 0;
            break;
    }

    if (ok) {
        json_update_complete(g);
    }
    return ok;
}

static int json_step_bytes(asmie_grammar_t *g, const uint8_t *bytes, size_t len) {
    size_t i;
    for (i = 0U; i < len; i++) {
        if (!json_step_byte(g, bytes[i])) {
            return 0;
        }
    }
    return 1;
}

/* ============================================================================
 * 2. Closed-Set String Enumeration FSM (Zero-Malloc Prefix Matcher)
 * ============================================================================ */

static int enum_match_prefix(const asmie_grammar_t *g,
                             const uint8_t *bytes,
                             size_t len,
                             uint32_t *first_match_out,
                             uint32_t *exact_match_out) {
    if (!g || !g->enum_choices || g->n_choices == 0U) {
        return 0;
    }
    uint32_t plen = g->matched_prefix_len;
    if (len > (size_t)UINT32_MAX - (size_t)plen) {
        return 0;
    }
    size_t new_len = (size_t)plen + len;

    const char *ref = (plen > 0U && g->matched_choice_idx < g->n_choices)
                          ? g->enum_choices[g->matched_choice_idx]
                          : NULL;
    if (plen > 0U && !ref) {
        return 0;
    }

    int      found_any   = 0;
    uint32_t first_idx   = 0U;
    uint32_t found_exact = 0U;
    uint32_t i;

    for (i = 0U; i < g->n_choices; i++) {
        const char *c = g->enum_choices[i];
        if (!c) {
            continue;
        }
        size_t clen = asmie_fs_strlen(c);
        if (clen < new_len) {
            continue;
        }
        if (plen > 0U && asmie_fs_memcmp(c, ref, (size_t)plen) != 0) {
            continue;
        }
        if (len > 0U && asmie_fs_memcmp(c + plen, bytes, len) != 0) {
            continue;
        }
        if (!found_any) {
            found_any = 1;
            first_idx = i;
        }
        if (clen == new_len) {
            found_exact = 1U;
            if (!first_match_out && !exact_match_out) {
                return 1;
            }
        } else if (!first_match_out && !exact_match_out) {
            return 1;
        }
    }

    if (found_any) {
        if (first_match_out) *first_match_out = first_idx;
        if (exact_match_out) *exact_match_out = found_exact;
    }
    return found_any;
}

/* ============================================================================
 * 3. Token-Level Helper Shared by Filter & Accept
 * ============================================================================ */

static int grammar_is_stop_token(const asmie_tokenizer_t *tok, int32_t token_id) {
    if (!tok || token_id < 0) {
        return 0;
    }
    if (tok->eos_id >= 0 && token_id == tok->eos_id) {
        return 1;
    }
    if (tok->eot_id >= 0 && token_id == tok->eot_id) {
        return 1;
    }
    return 0;
}

static int grammar_is_disallowed_control(const asmie_tokenizer_t *tok, int32_t token_id) {
    if (!tok || token_id < 0 || tok->type == ASMIE_TOK_RAW_BYTE) {
        return 0;
    }
    if ((tok->bos_id >= 0 && token_id == tok->bos_id) ||
        (tok->pad_id >= 0 && token_id == tok->pad_id)) {
        return 1;
    }
    return 0;
}

static int grammar_token_allowed(const asmie_grammar_t *g,
                                 const asmie_tokenizer_t *tok,
                                 int is_gpt2_encoded,
                                 int32_t token_id) {
    if (grammar_is_stop_token(tok, token_id)) {
        return (g->complete != 0U) ? 1 : 0;
    }
    if (grammar_is_disallowed_control(tok, token_id)) {
        return 0;
    }

    char   piece[256];
    size_t plen = 0U;
    asmie_status_t st;
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(is_gpt2_encoded);
    st = asmie_detokenize(tok, token_id, piece, sizeof(piece), &plen);
#else
    st = asmie_detokenize_with_hint(tok, token_id, is_gpt2_encoded,
                                    piece, sizeof(piece), &plen);
#endif
    if (st != ASMIE_OK || plen == 0U || plen > sizeof(piece)) {
        return 0;
    }

    if (g->mode == ASMIE_GRAMMAR_JSON) {
        asmie_grammar_t tmp = *g;
        return json_step_bytes(&tmp, (const uint8_t *)piece, plen);
    }
    if (g->mode == ASMIE_GRAMMAR_ENUM) {
        return enum_match_prefix(g, (const uint8_t *)piece, plen, NULL, NULL);
    }
    return 1;
}

/* ============================================================================
 * 4. Public Constrained Decoding API
 * ============================================================================ */

asmie_status_t asmie_grammar_init_json(asmie_grammar_t *g) {
    if (!g) {
        return ASMIE_ERR_INVALID_ARG;
    }
    asmie_fs_memzero(g, sizeof(*g));
    g->mode  = ASMIE_GRAMMAR_JSON;
    g->state = JST_VALUE;
    return ASMIE_OK;
}

asmie_status_t asmie_grammar_init_enum(asmie_grammar_t *g,
                                       const char * const *choices,
                                       uint32_t n_choices) {
    if (!g || !choices || n_choices == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    uint32_t i;
    for (i = 0U; i < n_choices; i++) {
        if (!choices[i]) {
            return ASMIE_ERR_INVALID_ARG;
        }
    }

    asmie_fs_memzero(g, sizeof(*g));
    g->mode         = ASMIE_GRAMMAR_ENUM;
    g->enum_choices = choices;
    g->n_choices    = n_choices;

    for (i = 0U; i < n_choices; i++) {
        if (choices[i][0] == '\0') {
            g->complete           = 1U;
            g->matched_choice_idx = i;
            break;
        }
    }
    return ASMIE_OK;
}

void asmie_grammar_reset(asmie_grammar_t *g) {
    if (!g) {
        return;
    }
    asmie_grammar_mode_t mode         = g->mode;
    const char * const  *enum_choices = g->enum_choices;
    uint32_t             n_choices    = g->n_choices;

    asmie_fs_memzero(g, sizeof(*g));
    g->mode         = mode;
    g->enum_choices = enum_choices;
    g->n_choices    = n_choices;

    if (mode == ASMIE_GRAMMAR_JSON) {
        g->state = JST_VALUE;
    } else if (mode == ASMIE_GRAMMAR_ENUM && enum_choices && n_choices > 0U) {
        uint32_t i;
        for (i = 0U; i < n_choices; i++) {
            if (enum_choices[i] && enum_choices[i][0] == '\0') {
                g->complete           = 1U;
                g->matched_choice_idx = i;
                break;
            }
        }
    }
}

asmie_status_t asmie_grammar_filter_logits(const asmie_grammar_t *g,
                                           const asmie_tokenizer_t *tok,
                                           float *logits,
                                           uint32_t vocab_size) {
    if (!g || !tok || !logits || vocab_size == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (g->mode == ASMIE_GRAMMAR_NONE || g->failed != 0U) {
        return ASMIE_OK;
    }

#if ASMIE_ARCH_ARM_CORTEX_M
    int is_gpt2 = 0;
#else
    int is_gpt2 = asmie_tok_is_gpt2_encoded(tok);
#endif

    /* Pass 1: find first grammar-valid token (zero heap allocation, O(1) space).
     * If zero tokens in the vocabulary are valid, return gracefully leaving
     * logits untouched so the sampler never collapses to all -Inf! */
    uint32_t first_ok = 0U;
    int      found_ok = 0;
    uint32_t tid;

    for (tid = 0U; tid < vocab_size; tid++) {
        if (grammar_token_allowed(g, tok, is_gpt2, (int32_t)tid)) {
            first_ok = tid;
            found_ok = 1;
            break;
        }
    }

    if (!found_ok) {
        return ASMIE_OK;
    }

    /* Pass 2: mask every disallowed token to exact IEEE-754 -INFINITY */
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    for (tid = 0U; tid < first_ok; tid++) {
        logits[tid] = neg_inf;
    }
    for (tid = first_ok + 1U; tid < vocab_size; tid++) {
        if (!grammar_token_allowed(g, tok, is_gpt2, (int32_t)tid)) {
            logits[tid] = neg_inf;
        }
    }

    return ASMIE_OK;
}

asmie_status_t asmie_grammar_accept_token(asmie_grammar_t *g,
                                          const asmie_tokenizer_t *tok,
                                          int32_t token_id) {
    if (!g || !tok) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (g->mode == ASMIE_GRAMMAR_NONE) {
        return ASMIE_OK;
    }
    if (g->failed != 0U) {
        return ASMIE_ERR_STATE;
    }
    if (token_id < 0) {
        g->failed = 1U;
        return ASMIE_ERR_BOUNDS;
    }

    if (grammar_is_stop_token(tok, token_id)) {
        if (g->complete != 0U) {
            return ASMIE_OK;
        }
        g->failed = 1U;
        return ASMIE_ERR_STATE;
    }

    if (grammar_is_disallowed_control(tok, token_id)) {
        g->failed = 1U;
        return ASMIE_ERR_STATE;
    }

    char   piece[256];
    size_t plen = 0U;
    asmie_status_t st = asmie_detokenize(tok, token_id, piece, sizeof(piece), &plen);
    if (st != ASMIE_OK || plen == 0U || plen > sizeof(piece)) {
        g->failed = 1U;
        return ASMIE_ERR_STATE;
    }

    if (g->mode == ASMIE_GRAMMAR_JSON) {
        asmie_grammar_t tmp = *g;
        if (!json_step_bytes(&tmp, (const uint8_t *)piece, plen)) {
            g->failed = 1U;
            return ASMIE_ERR_STATE;
        }
        *g = tmp;
        return ASMIE_OK;
    }

    if (g->mode == ASMIE_GRAMMAR_ENUM) {
        uint32_t first_idx = 0U;
        uint32_t is_exact  = 0U;
        if (!enum_match_prefix(g, (const uint8_t *)piece, plen, &first_idx, &is_exact)) {
            g->failed = 1U;
            return ASMIE_ERR_STATE;
        }
        g->matched_choice_idx  = first_idx;
        g->matched_prefix_len += (uint32_t)plen;
        g->complete            = is_exact;
        return ASMIE_OK;
    }

    return ASMIE_OK;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
int asmie_grammar_is_terminal(const asmie_grammar_t *g) {
    if (!g || g->failed != 0U || g->complete == 0U) {
        return 0;
    }
    if (g->mode == ASMIE_GRAMMAR_JSON) {
        return (g->depth == 0U && g->state == JST_DONE) ? 1 : 0;
    }
    if (g->mode == ASMIE_GRAMMAR_ENUM && g->enum_choices && g->n_choices > 0U) {
        uint32_t plen = g->matched_prefix_len;
        const char *ref = (plen > 0U && g->matched_choice_idx < g->n_choices)
                              ? g->enum_choices[g->matched_choice_idx]
                              : NULL;
        uint32_t i;
        for (i = 0U; i < g->n_choices; i++) {
            const char *c = g->enum_choices[i];
            if (!c) continue;
            size_t clen = asmie_fs_strlen(c);
            if (clen > (size_t)plen &&
                (plen == 0U || (ref && asmie_fs_memcmp(c, ref, (size_t)plen) == 0))) {
                return 0; /* A longer choice can still extend the current prefix */
            }
        }
        return 1;
    }
    return 0;
}

int asmie_grammar_step_bytes_internal(asmie_grammar_t *g,
                                      const uint8_t *bytes,
                                      size_t len);
int asmie_grammar_step_bytes_internal(asmie_grammar_t *g,
                                      const uint8_t *bytes,
                                      size_t len) {
    if (!g || (len > 0U && !bytes)) {
        return 0;
    }
    if (g->mode == ASMIE_GRAMMAR_NONE) {
        return 1;
    }
    if (g->failed != 0U) {
        return 0;
    }
    if (g->mode == ASMIE_GRAMMAR_JSON) {
        asmie_grammar_t tmp = *g;
        if (!json_step_bytes(&tmp, bytes, len)) {
            return 0;
        }
        *g = tmp;
        return 1;
    }
    if (g->mode == ASMIE_GRAMMAR_ENUM) {
        uint32_t first_idx = 0U;
        uint32_t is_exact  = 0U;
        if (!enum_match_prefix(g, bytes, len, &first_idx, &is_exact)) {
            return 0;
        }
        g->matched_choice_idx  = first_idx;
        g->matched_prefix_len += (uint32_t)len;
        g->complete            = is_exact;
        return 1;
    }
    return 0;
}
#endif
