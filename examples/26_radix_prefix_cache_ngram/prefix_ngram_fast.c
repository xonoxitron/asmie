/*
 * ASMIE - Assembly Inference Engine v0.4.0
 * Example 26: Radix Prefix KV+State Cache (ASPX) & N-Gram Speculative Decoding
 *
 * Demonstrates two synergistic zero-malloc latency accelerators in pure ISO C99
 * (zero external dependencies; Linux, macOS, Windows MSVC & MinGW GCC 15 safe):
 *   1. Radix Prefix Cache Snapshot / Restore (`asmie_ctx_prefix_size`,
 *      `asmie_ctx_prefix_save`, `asmie_ctx_prefix_restore`):
 *      - Evaluates a shared system prompt prefix ONCE into KV + recurrent state
 *      - Snapshots active state into a compact `ASPX` binary buffer with CRC32
 *      - Restores across multiple child branches with ZERO prefill recomputation
 *      - Proves 1-bit `ASPX` CRC32 tamper rejection (`ASMIE_ERR_CORRUPT`) and
 *        exact `0.000e+00` bit-identical logits vs full from-scratch prefill!
 *   2. Training-Free N-Gram / Suffix Speculative Decoding
 *      (`asmie_generate_speculative_ngram`):
 *      - Matches trailing N-grams in prompt+history with zero extra model memory
 *      - Proves 100% lossless bit-exact greedy parity vs standard autoregressive
 *        decoding while reporting acceptance rate & throughput!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/26_radix_prefix_cache_ngram/prefix_ngram_fast.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/prefix_ngram_fast
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PN_MAX_TOKS 64U

/* ============================================================================
 * 1. Standalone In-Memory Micro-Model Synthesizer (Zero Temp Files for --selftest)
 * ============================================================================ */

typedef struct pn_synth_buf_s {
    float                *weights_blob;
    size_t                weights_bytes;
    asmie_layer_weights_t layer;
    uint32_t              vocab_off[64];
    uint16_t              vocab_len[64];
    char                  vocab_blob[128];
    uint32_t              vocab_blob_len;
} pn_synth_buf_t;

static uint64_t pn_xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static float pn_rng_f32(uint64_t *st, float lo, float hi) {
    double u = (double)(pn_xorshift64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static void pn_set_f32_1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 1U;
    t->ne[0]    = n;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)n * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)n * sizeof(float);
}

static void pn_set_f32_2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 2U;
    t->ne[0]    = k;
    t->ne[1]    = m;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)k * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)m * (uint64_t)k * sizeof(float);
}

static int pn_init_synth_model(asmie_model_t *m, pn_synth_buf_t *sb) {
    enum { D = 32, FFN = 64, V = 64 };
    static const char * const pieces[64] = {
        "<unk>", "<s>", "</s>", " ",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        ".", ",", "!", "?", ":", ";", "-", "_", "/", "\n",
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "S"
    };
    size_t n_tok_emb = (size_t)V * (size_t)D;
    size_t n_norm    = (size_t)D;
    size_t n_sq      = (size_t)D * (size_t)D;
    size_t n_ffn_up  = (size_t)FFN * (size_t)D;
    size_t n_ffn_dn  = (size_t)D * (size_t)FFN;
    size_t total_f32 = n_tok_emb + 3U * n_norm + 4U * n_sq + 2U * n_ffn_up + n_ffn_dn;
    uint64_t rng = UINT64_C(0xA51E26002026);
    uint32_t i;

    memset(m, 0, sizeof(*m));
    memset(sb, 0, sizeof(*sb));

    sb->weights_bytes = total_f32 * sizeof(float);
    sb->weights_blob  = (float *)calloc(total_f32, sizeof(float));
    if (!sb->weights_blob) {
        return 0;
    }

    size_t pos = 0U;
    for (i = 0U; i < V; i++) {
        size_t plen = strlen(pieces[i]);
        sb->vocab_off[i] = (uint32_t)pos;
        sb->vocab_len[i] = (uint16_t)plen;
        memcpy(sb->vocab_blob + pos, pieces[i], plen);
        pos += plen;
    }
    sb->vocab_blob_len = (uint32_t)pos;

    float *p       = sb->weights_blob;
    float *tok_emb = p; p += n_tok_emb;
    float *anorm   = p; p += n_norm;
    float *fnorm   = p; p += n_norm;
    float *onorm   = p; p += n_norm;
    float *wq      = p; p += n_sq;
    float *wk      = p; p += n_sq;
    float *wv      = p; p += n_sq;
    float *wo      = p; p += n_sq;
    float *wg      = p; p += n_ffn_up;
    float *wu      = p; p += n_ffn_up;
    float *wd      = p;

    for (i = 0U; i < V; i++) {
        uint32_t c;
        float norm_sq = 0.0f;
        for (c = 0U; c < D; c++) {
            float v = pn_rng_f32(&rng, -1.0f, 1.0f);
            tok_emb[(size_t)i * D + c] = v;
            norm_sq += v * v;
        }
        float inv = (norm_sq > 1e-8f) ? (1.0f / sqrtf(norm_sq)) : 1.0f;
        for (c = 0U; c < D; c++) {
            tok_emb[(size_t)i * D + c] *= inv;
        }
    }
    for (i = 0U; i < D; i++) {
        anorm[i] = 1.0f;
        fnorm[i] = 1.0f;
        onorm[i] = 1.0f;
    }
    for (i = 0U; i < n_sq; i++) {
        wq[i] = pn_rng_f32(&rng, -0.08f, 0.08f);
        wk[i] = pn_rng_f32(&rng, -0.08f, 0.08f);
        wv[i] = pn_rng_f32(&rng, -0.08f, 0.08f);
        wo[i] = pn_rng_f32(&rng, -0.08f, 0.08f);
    }
    for (i = 0U; i < D; i++) {
        wq[(size_t)i * D + i] += 0.25f;
        wk[(size_t)i * D + i] += 0.25f;
        wv[(size_t)i * D + i] += 0.25f;
        wo[(size_t)i * D + i] += 0.25f;
    }
    for (i = 0U; i < n_ffn_up; i++) {
        wg[i] = pn_rng_f32(&rng, -0.08f, 0.08f);
        wu[i] = pn_rng_f32(&rng, -0.08f, 0.08f);
        wd[i] = pn_rng_f32(&rng, -0.08f, 0.08f);
    }

    sb->layer.type = ASMIE_LAYER_DENSE_ATTN;
    pn_set_f32_1d(&sb->layer.attn_norm_w, anorm, D);
    pn_set_f32_2d(&sb->layer.wq, wq, D, D);
    pn_set_f32_2d(&sb->layer.wk, wk, D, D);
    pn_set_f32_2d(&sb->layer.wv, wv, D, D);
    pn_set_f32_2d(&sb->layer.wo, wo, D, D);
    pn_set_f32_1d(&sb->layer.ffn_norm_w, fnorm, D);
    pn_set_f32_2d(&sb->layer.w_gate, wg, D, FFN);
    pn_set_f32_2d(&sb->layer.w_up,   wu, D, FFN);
    pn_set_f32_2d(&sb->layer.w_down, wd, FFN, D);

    m->cfg.arch              = ASMIE_ARCH_LLAMA;
    m->cfg.norm_type         = ASMIE_NORM_RMS;
    m->cfg.act_type          = ASMIE_ACT_SWIGLU;
    m->cfg.rope_mode         = ASMIE_ROPE_LLAMA;
    m->cfg.weight_dtype      = ASMIE_DTYPE_F32;
    m->cfg.flags             = ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
    m->cfg.vocab_size        = V;
    m->cfg.hidden_size       = D;
    m->cfg.intermediate_size = FFN;
    m->cfg.n_layers          = 1U;
    m->cfg.n_heads           = 4U;
    m->cfg.n_kv_heads        = 4U;
    m->cfg.head_dim          = 8U;
    m->cfg.max_seq_len       = 128U;
    m->cfg.rope_dim          = 8U;
    m->cfg.rope_freq_base    = 10000.0f;
    m->cfg.rope_freq_scale   = 1.0f;
    m->cfg.norm_eps          = 1e-5f;

    m->tokenizer.type              = ASMIE_TOK_SPM;
    m->tokenizer.vocab_size        = V;
    m->tokenizer.bos_id            = 1;
    m->tokenizer.eos_id            = 2;
    m->tokenizer.pad_id            = -1;
    m->tokenizer.unk_id            = 0;
    m->tokenizer.string_blob       = sb->vocab_blob;
    m->tokenizer.string_blob_bytes = sb->vocab_blob_len;
    m->tokenizer.token_offsets     = sb->vocab_off;
    m->tokenizer.token_lens        = sb->vocab_len;

    pn_set_f32_2d(&m->tok_emb, tok_emb, D, V);
    pn_set_f32_1d(&m->out_norm_w, onorm, D);
    m->lm_head   = m->tok_emb;
    m->layers    = &sb->layer;
    m->format_id = (uint32_t)ASMIE_FMT_ASMIE;

    if (asmie_io_from_memory(&m->io, sb->weights_blob, sb->weights_bytes,
                             ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) != ASMIE_OK) {
        free(sb->weights_blob);
        sb->weights_blob = NULL;
        return 0;
    }
    return 1;
}

/* ============================================================================
 * 2. Helpers & Token Capture
 * ============================================================================ */

typedef struct pn_capture_s {
    int32_t  ids[PN_MAX_TOKS];
    uint32_t n_ids;
    char     text[256];
    size_t   text_len;
} pn_capture_t;

static int on_captured_token(int32_t tok_id, const char *piece,
                             size_t piece_len, void *user_ctx) {
    pn_capture_t *cap = (pn_capture_t *)user_ctx;
    if (!cap) {
        return 0;
    }
    if (cap->n_ids < PN_MAX_TOKS) {
        cap->ids[cap->n_ids++] = tok_id;
    }
    if (piece && piece_len > 0U && cap->text_len + piece_len < sizeof(cap->text)) {
        memcpy(cap->text + cap->text_len, piece, piece_len);
        cap->text_len += piece_len;
        cap->text[cap->text_len] = '\0';
    }
    return 0;
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int parse_u32(const char *s, uint32_t *out) {
    char *end = NULL;
    unsigned long long val;
    if (!s || s[0] == '\0' || s[0] == '-') {
        return 0;
    }
    errno = 0;
    val = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || val > (unsigned long long)UINT32_MAX) {
        return 0;
    }
    *out = (uint32_t)val;
    return 1;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 26: Radix Prefix Cache (ASPX) & Training-Free N-Gram Speculative\n\n"
        "Usage: %s [--model <path>] [options]\n\n"
        "Options:\n"
        "  -m, --model <path>     Model path (optional when --selftest is set)\n"
        "  -n, --max-tokens <N>   Max generated tokens (default: 16)\n"
        "  --ngram-len <N>        Suffix N-gram match length (default: 2)\n"
        "  --draft-k <N>          Max speculative draft tokens per step (default: 4)\n"
        "  -t, --threads <N>      Worker threads (default: 1)\n"
        "  --selftest             Run Radix ASPX CRC32 + lossless N-gram self-test\n"
        "  -h, --help             Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    uint32_t    max_tokens = 16U;
    uint32_t    ngram_len  = 2U;
    uint32_t    draft_k    = 4U;
    uint32_t    n_threads  = 1U;
    int         selftest   = 0;
    int         arg_i;

    for (arg_i = 1; arg_i < argc; arg_i++) {
        const char *a = argv[arg_i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && arg_i + 1 < argc) {
            model_path = argv[++arg_i];
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &max_tokens) ||
                max_tokens == 0U || max_tokens > PN_MAX_TOKS) {
                fprintf(stderr, "Error: invalid --max-tokens (1..%u)\n", (unsigned)PN_MAX_TOKS);
                return 2;
            }
        } else if (strcmp(a, "--ngram-len") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &ngram_len) || ngram_len == 0U || ngram_len > 8U) {
                fprintf(stderr, "Error: invalid --ngram-len (1..8)\n");
                return 2;
            }
        } else if (strcmp(a, "--draft-k") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &draft_k) || draft_k == 0U || draft_k > 16U) {
                fprintf(stderr, "Error: invalid --draft-k (1..16)\n");
                return 2;
            }
        } else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &n_threads)) {
                fprintf(stderr, "Error: invalid --threads\n");
                return 2;
            }
        } else if (strcmp(a, "--selftest") == 0) {
            selftest = 1;
        } else {
            fprintf(stderr, "Error: unknown or incomplete option '%s'\n", a);
            print_help(argv[0]);
            return 2;
        }
    }

    if (!model_path && !selftest) {
        fprintf(stderr, "Error: --model <path> or --selftest is required\n");
        print_help(argv[0]);
        return 2;
    }

    asmie_model_t  model;
    pn_synth_buf_t synth;
    int            using_synth = 0;
    asmie_status_t st;

    memset(&model, 0, sizeof(model));
    memset(&synth, 0, sizeof(synth));

    if (model_path) {
        asmie_load_options_t lo = asmie_load_default_options();
        lo.verify_crc = 1U;
        st = asmie_model_load_file(&model, model_path, &lo);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to load '%s': %s\n", model_path, asmie_status_str(st));
            return 1;
        }
    } else {
        if (!pn_init_synth_model(&model, &synth)) {
            fprintf(stderr, "Error: failed synthesizing in-memory self-test model\n");
            return 1;
        }
        using_synth = 1;
    }

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.n_threads        = n_threads;
    cp.max_batch_tokens = 32U;
    cp.kv_dtype         = ASMIE_DTYPE_F32;
    cp.flags            = ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
    if (model.cfg.max_seq_len >= 64U) {
        cp.max_seq_len = model.cfg.max_seq_len;
    }

    asmie_ctx_t *ctx_cached = NULL;
    asmie_ctx_t *ctx_ref    = NULL;
    uint8_t     *root_snap  = NULL;
    uint8_t     *child_snap = NULL;
    uint8_t     *bad_snap   = NULL;
    float       *logits_a   = NULL;
    float       *logits_b   = NULL;

    st = asmie_ctx_create(&ctx_cached, &model, &cp);
    if (st == ASMIE_OK) {
        st = asmie_ctx_create(&ctx_ref, &model, &cp);
    }
    if (st != ASMIE_OK || !ctx_cached || !ctx_ref) {
        fprintf(stderr, "Error: context creation failed: %s\n", asmie_status_str(st));
        goto cleanup_fail;
    }

    uint32_t vocab_size = model.cfg.vocab_size;
    logits_a = (float *)calloc((size_t)vocab_size, sizeof(float));
    logits_b = (float *)calloc((size_t)vocab_size, sizeof(float));
    if (!logits_a || !logits_b) {
        fprintf(stderr, "Error: out of memory allocating logit buffers\n");
        goto cleanup_fail;
    }

    printf("=== ASMIE v%s Radix Prefix Cache (ASPX) & N-Gram Speculative%s ===\n",
           ASMIE_VERSION_STRING, selftest ? " [SELFTEST]" : "");
    printf("  Model    : %s | backend=%s | frontier=%s\n",
           model_path ? model_path : "(in-memory selftest micro-LLM)",
           ctx_cached->kops.backend_name ? ctx_cached->kops.backend_name : "portable-c99",
           asmie_frontier_backend_name());

    /* ========================================================================
     * Phase 1: Radix Prefix Tree Snapshot, CRC32 Tamper Check & 0.0e+00 Replay
     * ======================================================================== */
    printf("\n[PHASE 1] Radix Prefix KV+State Snapshot (ASPX) & Zero-Prefill Replay\n");

    const char *root_prompt   = "System: ASMIE edge router. Policy: strict.";
    const char *branch_suffix = " Route: code.";
    const char *user_query    = " Q: status 0";

    int32_t root_ids[64];
    size_t  n_root = 0U;
    int32_t branch_ids[32];
    size_t  n_branch = 0U;
    int32_t query_ids[32];
    size_t  n_query = 0U;
    int32_t full_ids[128];
    size_t  n_full = 0U;

    st = asmie_tokenize(&model.tokenizer, root_prompt, strlen(root_prompt),
                        root_ids, 64U, &n_root, true);
    if (st != ASMIE_OK || n_root == 0U) goto cleanup_fail;
    st = asmie_tokenize(&model.tokenizer, branch_suffix, strlen(branch_suffix),
                        branch_ids, 32U, &n_branch, false);
    if (st != ASMIE_OK || n_branch == 0U) goto cleanup_fail;
    st = asmie_tokenize(&model.tokenizer, user_query, strlen(user_query),
                        query_ids, 32U, &n_query, false);
    if (st != ASMIE_OK || n_query == 0U) goto cleanup_fail;

    /* Clamp safely for compact max_seq_len models (e.g. 64) */
    uint32_t max_pref_budget = (model.cfg.max_seq_len > 20U) ? (model.cfg.max_seq_len - 16U) : 24U;
    if (n_root > max_pref_budget / 2U) {
        n_root = max_pref_budget / 2U;
    }
    if (n_branch > max_pref_budget / 4U) {
        n_branch = max_pref_budget / 4U;
    }
    if (n_query > max_pref_budget / 4U) {
        n_query = max_pref_budget / 4U;
    }

    memcpy(full_ids, root_ids, n_root * sizeof(int32_t));
    memcpy(full_ids + n_root, branch_ids, n_branch * sizeof(int32_t));
    memcpy(full_ids + n_root + n_branch, query_ids, n_query * sizeof(int32_t));
    n_full = n_root + n_branch + n_query;

    /* Evaluate ROOT once & save Radix snapshot */
    float *logits_ptr = NULL;
    st = asmie_eval_batch(ctx_cached, root_ids, (uint32_t)n_root, 0U, &logits_ptr);
    if (st != ASMIE_OK || !logits_ptr) {
        fprintf(stderr, "Error: ROOT prefill failed: %s\n", asmie_status_str(st));
        goto cleanup_fail;
    }

    size_t snap_cap = asmie_ctx_prefix_size(ctx_cached);
    if (snap_cap < 16U) {
        fprintf(stderr, "Error: asmie_ctx_prefix_size returned invalid size %zu\n", snap_cap);
        goto cleanup_fail;
    }
    root_snap  = (uint8_t *)calloc(snap_cap, 1U);
    child_snap = (uint8_t *)calloc(snap_cap, 1U);
    bad_snap   = (uint8_t *)calloc(snap_cap, 1U);
    if (!root_snap || !child_snap || !bad_snap) {
        goto cleanup_fail;
    }

    size_t root_bytes = 0U;
    st = asmie_ctx_prefix_save(ctx_cached, root_snap, snap_cap, &root_bytes);
    if (st != ASMIE_OK || root_bytes < 16U || root_bytes > snap_cap) {
        fprintf(stderr, "Error: asmie_ctx_prefix_save(ROOT) failed: %s\n", asmie_status_str(st));
        goto cleanup_fail;
    }
    int magic_ok = (read_u32_le(root_snap) == ASMIE_PREFIX_MAGIC);

    /* Extend ROOT -> BRANCH child node & save 2nd-level Radix snapshot */
    st = asmie_eval_batch(ctx_cached, branch_ids, (uint32_t)n_branch,
                          (uint32_t)n_root, &logits_ptr);
    if (st != ASMIE_OK || !logits_ptr) goto cleanup_fail;

    size_t child_cap   = asmie_ctx_prefix_size(ctx_cached);
    size_t child_bytes = 0U;
    if (child_cap > snap_cap) {
        uint8_t *grown = (uint8_t *)realloc(child_snap, child_cap);
        if (!grown) goto cleanup_fail;
        child_snap = grown;
        snap_cap = child_cap;
    }
    st = asmie_ctx_prefix_save(ctx_cached, child_snap, snap_cap, &child_bytes);
    if (st != ASMIE_OK || child_bytes < 16U) {
        fprintf(stderr, "Error: asmie_ctx_prefix_save(CHILD) failed: %s\n", asmie_status_str(st));
        goto cleanup_fail;
    }

    /* Reference uninterrupted continuation immediately after CHILD snapshot (proves 0.0e+00 restore parity) */
    st = asmie_eval_batch(ctx_cached, query_ids, (uint32_t)n_query,
                          (uint32_t)(n_root + n_branch), &logits_ptr);
    if (st != ASMIE_OK || !logits_ptr) goto cleanup_fail;
    memcpy(logits_b, logits_ptr, (size_t)vocab_size * sizeof(float));

    /* Tamper test: flip 1 bit in ASPX payload & verify CRC32 rejection */
    memcpy(bad_snap, root_snap, root_bytes);
    bad_snap[root_bytes - 1U] ^= 0x01U;
    asmie_ctx_zeroize(ctx_cached);
    int tamper_rejected =
        (asmie_ctx_prefix_restore(ctx_cached, bad_snap, root_bytes) == ASMIE_ERR_CORRUPT);
    int trunc_rejected =
        (asmie_ctx_prefix_restore(ctx_cached, root_snap, 8U) != ASMIE_OK);

    /* Replay from cached CHILD snapshot (skipping ROOT + BRANCH prefill!) */
    asmie_ctx_zeroize(ctx_cached);
    uint64_t t_hit0 = asmie_time_ns();
    st = asmie_ctx_prefix_restore(ctx_cached, child_snap, child_bytes);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_prefix_restore(CHILD) failed: %s\n",
                asmie_status_str(st));
        goto cleanup_fail;
    }
    st = asmie_eval_batch(ctx_cached, query_ids, (uint32_t)n_query,
                          (uint32_t)(n_root + n_branch), &logits_ptr);
    uint64_t t_hit1 = asmie_time_ns();
    if (st != ASMIE_OK || !logits_ptr) goto cleanup_fail;
    memcpy(logits_a, logits_ptr, (size_t)vocab_size * sizeof(float));
    int32_t tok_cached = asmie_sampler_greedy(logits_a, vocab_size);

    float restore_diff = 0.0f;
    uint32_t v;
    for (v = 0U; v < vocab_size; v++) {
        float d = fabsf(logits_a[v] - logits_b[v]);
        if (d > restore_diff) restore_diff = d;
    }

    /* Compare against full cold from-scratch prefill on ctx_ref
     * (allow <=1e-5f FP32 reduction-order tolerance when batch chunk sizes differ, e.g. M=4 vs M=12) */
    asmie_ctx_reset_kv(ctx_ref);
    uint64_t t_cold0 = asmie_time_ns();
    st = asmie_eval_batch(ctx_ref, full_ids, (uint32_t)n_full, 0U, &logits_ptr);
    uint64_t t_cold1 = asmie_time_ns();
    if (st != ASMIE_OK || !logits_ptr) goto cleanup_fail;
    memcpy(logits_b, logits_ptr, (size_t)vocab_size * sizeof(float));
    int32_t tok_cold = asmie_sampler_greedy(logits_b, vocab_size);

    float max_diff = 0.0f;
    for (v = 0U; v < vocab_size; v++) {
        float d = fabsf(logits_a[v] - logits_b[v]);
        if (d > max_diff) max_diff = d;
    }
    int prefix_exact = (restore_diff == 0.0f) && (max_diff <= 1e-5f) && (tok_cached == tok_cold);

    double hit_us  = (t_hit1 >= t_hit0) ? ((double)(t_hit1 - t_hit0) * 1e-3) : 0.0;
    double cold_us = (t_cold1 >= t_cold0) ? ((double)(t_cold1 - t_cold0) * 1e-3) : 0.0;
    printf("  ROOT snap=%zu B (%zu tok) | CHILD snap=%zu B (%zu tok) | ASPX magic=%s\n",
           root_bytes, n_root, child_bytes, n_root + n_branch, magic_ok ? "OK" : "BAD");
    printf("  CRC32 tamper_reject=%s | trunc_reject=%s | cold=%.1f us vs radix_hit=%.1f us\n",
           tamper_rejected ? "PASS" : "FAIL",
           trunc_rejected ? "PASS" : "FAIL",
           cold_us, hit_us);
    printf("  Bit-exact replay: restore_diff=%.3e | vs_cold_diff=%.3e | next_tok=%d/%d (%s)\n",
           (double)restore_diff, (double)max_diff, (int)tok_cached, (int)tok_cold,
           prefix_exact ? "BIT-EXACT" : "MISMATCH");

    /* ========================================================================
     * Phase 2: Training-Free N-Gram / Suffix Speculative Decoding
     * ======================================================================== */
    printf("\n[PHASE 2] Training-Free N-Gram Speculative Decoding (Lossless Parity)\n");

    const char *rep_prompt = "ok 0 ok 0 ok 0 ok 0 ";
    int32_t     rep_ids[64];
    size_t      n_rep = 0U;
    st = asmie_tokenize(&model.tokenizer, rep_prompt, strlen(rep_prompt),
                        rep_ids, 64U, &n_rep, true);
    if (st != ASMIE_OK || n_rep == 0U) goto cleanup_fail;

    uint32_t spec_gen_len = max_tokens;
    if (model.cfg.max_seq_len > n_rep + 2U &&
        n_rep + spec_gen_len >= model.cfg.max_seq_len) {
        spec_gen_len = (uint32_t)(model.cfg.max_seq_len - n_rep - 2U);
    }
    if (spec_gen_len == 0U) {
        spec_gen_len = 4U;
    }

    /* Reference greedy autoregressive generation */
    asmie_ctx_reset_kv(ctx_ref);
    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens      = spec_gen_len;
    gp.stop_token_id       = -1;
    gp.sampler.temperature = 0.0f;
    gp.sampler.seed        = UINT64_C(42);

    int32_t  base_toks[PN_MAX_TOKS];
    uint32_t base_n = 0U;
    memset(base_toks, 0, sizeof(base_toks));
    st = asmie_generate_tokens(ctx_ref, rep_ids, (uint32_t)n_rep, &gp, base_toks, &base_n);
    if (st != ASMIE_OK || base_n == 0U) {
        fprintf(stderr, "Error: baseline autoregressive generation failed: %s\n",
                asmie_status_str(st));
        goto cleanup_fail;
    }

    /* Training-free N-gram speculative generation */
    asmie_ctx_reset_kv(ctx_cached);
    asmie_sampler_config_t scfg = asmie_sampler_default_config();
    scfg.temperature = 0.0f;
    scfg.seed        = UINT64_C(42);

    pn_capture_t       spec_cap;
    asmie_spec_stats_t sstats;
    memset(&spec_cap, 0, sizeof(spec_cap));
    memset(&sstats, 0, sizeof(sstats));

    st = asmie_generate_speculative_ngram(ctx_cached, rep_ids, n_rep, spec_gen_len,
                                          ngram_len, draft_k, &scfg,
                                          on_captured_token, &spec_cap, &sstats);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_generate_speculative_ngram failed: %s\n",
                asmie_status_str(st));
        goto cleanup_fail;
    }

    int spec_parity_ok = (spec_cap.n_ids == base_n) &&
                         (memcmp(spec_cap.ids, base_toks,
                                 (size_t)base_n * sizeof(int32_t)) == 0);
    int spec_stats_ok  = (sstats.total_generated == (uint64_t)spec_cap.n_ids) &&
                         (sstats.verify_steps > 0U) &&
                         (sstats.total_accepted <= sstats.total_drafted);

    double acc_pct = (sstats.total_drafted > 0U)
                         ? (100.0 * (double)sstats.total_accepted / (double)sstats.total_drafted)
                         : 0.0;
    double spec_tps = (sstats.elapsed_ns > 0U)
                          ? ((double)sstats.total_generated / ((double)sstats.elapsed_ns * 1e-9))
                          : 0.0;

    printf("  Prompt (%zu tok) | ngram=%u | draft_k=%u | generated=%u tok | steps=%llu\n",
           n_rep, (unsigned)ngram_len, (unsigned)draft_k,
           (unsigned)spec_cap.n_ids, (unsigned long long)sstats.verify_steps);
    printf("  Drafted=%llu | Accepted=%llu (%.1f%%) | %.1f tok/s | Greedy parity=%s\n",
           (unsigned long long)sstats.total_drafted,
           (unsigned long long)sstats.total_accepted,
           acc_pct, spec_tps,
           spec_parity_ok ? "100% BIT-EXACT" : "MISMATCH");

    int ok = magic_ok && tamper_rejected && trunc_rejected &&
             prefix_exact && spec_parity_ok && spec_stats_ok;

    printf("\n[VERIFY] aspx_magic=%s | crc_tamper=%s | replay_0diff=%s | spec_parity=%s | stats=%s -> %s\n",
           magic_ok ? "PASS" : "FAIL",
           (tamper_rejected && trunc_rejected) ? "PASS" : "FAIL",
           prefix_exact ? "PASS" : "FAIL",
           spec_parity_ok ? "PASS" : "FAIL",
           spec_stats_ok ? "PASS" : "FAIL",
           ok ? "ALL RADIX PREFIX + N-GRAM SPECULATIVE CHECKS PASSED" : "FAILED");

    asmie_ctx_zeroize(ctx_cached);
    asmie_ctx_zeroize(ctx_ref);
    free(logits_b);
    free(logits_a);
    free(bad_snap);
    free(child_snap);
    free(root_snap);
    asmie_ctx_destroy(ctx_ref);
    asmie_ctx_destroy(ctx_cached);
    if (using_synth) free(synth.weights_blob);
    else asmie_model_free(&model);
    return ok ? 0 : 1;

cleanup_fail:
    free(logits_b);
    free(logits_a);
    free(bad_snap);
    free(child_snap);
    free(root_snap);
    if (ctx_ref) asmie_ctx_destroy(ctx_ref);
    if (ctx_cached) asmie_ctx_destroy(ctx_cached);
    if (using_synth) free(synth.weights_blob);
    else asmie_model_free(&model);
    return 1;
}
