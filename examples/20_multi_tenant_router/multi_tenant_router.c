/*
 * ASMIE - Assembly Inference Engine v0.3.0
 * Example 20: Multi-Tenant Adapter Router & Confidential Zeroization Barrier
 *
 * Production multi-tenant inference pattern in 100% pure ISO C99 (zero external
 * dependencies; Linux, macOS, Windows MSVC and MinGW portable):
 *   1. Zero-copy weight sharing: ONE immutable `const asmie_model_t *` shared across
 *      4 distinct tenant domains (code, legal, medical, iot) with zero weight copies
 *   2. Per-tenant prefix/KV state isolation: each domain pre-warms its own system
 *      prefix into an isolated `asmie_ctx_t` KV cache with independent ring pointers
 *   3. Domain-specific adapter steering: zero-malloc `asmie_logit_proc_cb` applies
 *      precomputed per-domain logit bias adapters during sampling
 *   4. Mandatory `asmie_ctx_zeroize()` confidentiality barrier: serves sensitive
 *      tenants sequentially on a shared context, forensically inspects EVERY byte
 *      of KV cache, logits, last_embedding, and scratch arena after zeroization
 *      (asserting 0 leaked bytes), and proves 0.0f bit-exact parity vs a clean ctx!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/20_multi_tenant_router/multi_tenant_router.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/multi_tenant_router
 */

#include "asmie/asmie.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MT_NUM_DOMAINS    4U
#define MT_MAX_TOKENS_CAP 128U

typedef enum mt_domain_id_e {
    MT_DOMAIN_CODE    = 0,
    MT_DOMAIN_LEGAL   = 1,
    MT_DOMAIN_MEDICAL = 2,
    MT_DOMAIN_IOT     = 3
} mt_domain_id_t;

typedef struct mt_tenant_spec_s {
    mt_domain_id_t id;
    const char    *name;
    const char    *domain;
    const char    *system_prefix;
    const char    *sample_query;
    const char    *confidential_canary;
} mt_tenant_spec_t;

static const mt_tenant_spec_t g_tenants[MT_NUM_DOMAINS] = {
    {
        MT_DOMAIN_CODE,
        "tenant-code",
        "code",
        "[CODE] strict_c99:",
        "write crc32 loop",
        "SECRET_CODE_REPO_KEY_9182"
    },
    {
        MT_DOMAIN_LEGAL,
        "tenant-legal",
        "legal",
        "[LEGAL] nda_review:",
        "audit liability clause",
        "PRIVILEGED_LEGAL_MATTER_4410"
    },
    {
        MT_DOMAIN_MEDICAL,
        "tenant-medical",
        "medical",
        "[MEDICAL] triage_note:",
        "summarize vitals bp",
        "PHI_PATIENT_RECORD_7731"
    },
    {
        MT_DOMAIN_IOT,
        "tenant-iot",
        "iot",
        "[IOT] telemetry_v1:",
        "sensor temp frame",
        "IOT_FLEET_CREDENTIAL_5509"
    }
};

/* ============================================================================
 * 1. Standalone In-Memory Micro-Model Synthesizer (Zero Temp Files for --selftest)
 * ============================================================================ */

typedef struct mt_synth_buf_s {
    float                *weights_blob;
    size_t                weights_bytes;
    asmie_layer_weights_t layer;
    uint32_t              vocab_off[64];
    uint16_t              vocab_len[64];
    char                  vocab_blob[128];
    uint32_t              vocab_blob_len;
} mt_synth_buf_t;

static uint64_t mt_xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static float mt_rng_f32(uint64_t *st, float lo, float hi) {
    double u = (double)(mt_xorshift64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static void mt_set_f32_1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 1U;
    t->ne[0]    = n;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)n * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)n * sizeof(float);
}

static void mt_set_f32_2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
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

static int mt_init_synth_model(asmie_model_t *m, mt_synth_buf_t *sb) {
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
    uint64_t rng = UINT64_C(0xA51E20002026);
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
            float v = mt_rng_f32(&rng, -1.0f, 1.0f);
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
        wq[i] = mt_rng_f32(&rng, -0.08f, 0.08f);
        wk[i] = mt_rng_f32(&rng, -0.08f, 0.08f);
        wv[i] = mt_rng_f32(&rng, -0.08f, 0.08f);
        wo[i] = mt_rng_f32(&rng, -0.08f, 0.08f);
    }
    for (i = 0U; i < D; i++) {
        wq[(size_t)i * D + i] += 0.25f;
        wk[(size_t)i * D + i] += 0.25f;
        wv[(size_t)i * D + i] += 0.25f;
        wo[(size_t)i * D + i] += 0.25f;
    }
    for (i = 0U; i < n_ffn_up; i++) {
        wg[i] = mt_rng_f32(&rng, -0.08f, 0.08f);
        wu[i] = mt_rng_f32(&rng, -0.08f, 0.08f);
        wd[i] = mt_rng_f32(&rng, -0.08f, 0.08f);
    }

    sb->layer.type = ASMIE_LAYER_DENSE_ATTN;
    mt_set_f32_1d(&sb->layer.attn_norm_w, anorm, D);
    mt_set_f32_2d(&sb->layer.wq, wq, D, D);
    mt_set_f32_2d(&sb->layer.wk, wk, D, D);
    mt_set_f32_2d(&sb->layer.wv, wv, D, D);
    mt_set_f32_2d(&sb->layer.wo, wo, D, D);
    mt_set_f32_1d(&sb->layer.ffn_norm_w, fnorm, D);
    mt_set_f32_2d(&sb->layer.w_gate, wg, D, FFN);
    mt_set_f32_2d(&sb->layer.w_up,   wu, D, FFN);
    mt_set_f32_2d(&sb->layer.w_down, wd, FFN, D);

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
    m->cfg.max_seq_len       = 64U;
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

    mt_set_f32_2d(&m->tok_emb, tok_emb, D, V);
    mt_set_f32_1d(&m->out_norm_w, onorm, D);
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
 * 2. Per-Domain Adapter Logit Steering Callback (Zero-Malloc Hot Path)
 * ============================================================================ */

typedef struct mt_adapter_steer_s {
    mt_domain_id_t domain;
    const float   *bias_vec;
    uint32_t       vocab_size;
    int32_t        ban_unk_id;
    uint64_t       invocations;
    uint64_t       argmax_shifts;
} mt_adapter_steer_t;

static int32_t find_argmax(const float *logits, uint32_t n) {
    uint32_t best = 0U;
    uint32_t i;
    if (!logits || n == 0U) {
        return 0;
    }
    for (i = 1U; i < n; i++) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return (int32_t)best;
}

static void tenant_logit_steerer(float *logits, uint32_t vocab_size, void *user_ctx) {
    mt_adapter_steer_t *st = (mt_adapter_steer_t *)user_ctx;
    uint32_t            limit;
    uint32_t            v;
    int32_t             before_top;
    int32_t             after_top;

    if (!st || !logits || !st->bias_vec || vocab_size == 0U) {
        return;
    }
    before_top = find_argmax(logits, vocab_size);
    limit = (vocab_size < st->vocab_size) ? vocab_size : st->vocab_size;
    for (v = 0U; v < limit; v++) {
        logits[v] += st->bias_vec[v];
    }
    if (st->ban_unk_id >= 0 && (uint32_t)st->ban_unk_id < vocab_size) {
        logits[st->ban_unk_id] = -(float)HUGE_VAL;
    }
    after_top = find_argmax(logits, vocab_size);
    st->invocations++;
    if (after_top != before_top) {
        st->argmax_shifts++;
    }
}

static void init_domain_bias_vector(const asmie_tokenizer_t *tok,
                                    mt_domain_id_t domain,
                                    float *bias_out,
                                    uint32_t vocab_size) {
    uint32_t v;
    for (v = 0U; v < vocab_size; v++) {
        char   piece[64];
        size_t plen = 0U;
        float  b = 0.0f;
        memset(piece, 0, sizeof(piece));

        if ((int32_t)v == tok->unk_id || (int32_t)v == tok->bos_id) {
            bias_out[v] = -8.0f;
            continue;
        }
        if (asmie_detokenize(tok, (int32_t)v, piece, sizeof(piece) - 1U, &plen) != ASMIE_OK ||
            plen == 0U) {
            bias_out[v] = -1.0f;
            continue;
        }

        unsigned char c0 = (unsigned char)piece[0];
        if (domain == MT_DOMAIN_CODE) {
            if (islower((int)c0) || c0 == '_' || c0 == ';' || c0 == '/') {
                b = 4.5f;
            } else if (isdigit((int)c0)) {
                b = -4.5f;
            } else {
                b = -2.0f;
            }
        } else if (domain == MT_DOMAIN_LEGAL) {
            if (isupper((int)c0) || c0 == ' ' || c0 == ',' || c0 == '.') {
                b = 4.5f;
            } else if (isdigit((int)c0) || c0 == '_' || c0 == '/') {
                b = -4.5f;
            } else {
                b = -1.0f;
            }
        } else if (domain == MT_DOMAIN_MEDICAL) {
            if (c0 == '-' || c0 == '.' || c0 == ':' ||
                c0 == 'b' || c0 == 'p' || c0 == 'h' || c0 == 'r' || c0 == 'm') {
                b = 4.5f;
            } else {
                b = -2.5f;
            }
        } else {
            if (isdigit((int)c0) || c0 == ':' || c0 == ',' || c0 == '.') {
                b = 4.5f;
            } else {
                b = -4.5f;
            }
        }
        bias_out[v] = b;
    }
}

typedef struct text_capture_s {
    char     text[512];
    size_t   len;
    int32_t  ids[MT_MAX_TOKENS_CAP];
    uint32_t n_ids;
} text_capture_t;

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

static size_t count_nonzero_bytes(const void *ptr, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)ptr;
    size_t         nz = 0U;
    size_t         i;
    if (!p || nbytes == 0U) {
        return 0U;
    }
    for (i = 0U; i < nbytes; i++) {
        if (p[i] != 0U) {
            nz++;
        }
    }
    return nz;
}

/*
 * Inspect ONLY the actively populated tenant slices BEFORE zeroization
 * (active KV tokens [0..seq_len), logits, and last_embedding) so Valgrind
 * never touches unallocated/unwritten heap tail bytes.
 */
static size_t audit_active_tenant_bytes_before_zeroize(const asmie_ctx_t *ctx) {
    size_t total_nz = 0U;
    if (!ctx || !ctx->model) {
        return 0U;
    }
    if (ctx->logits && ctx->model->cfg.vocab_size > 0U) {
        total_nz += count_nonzero_bytes(ctx->logits,
                                        (size_t)ctx->model->cfg.vocab_size * sizeof(float));
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (ctx->has_embedding && ctx->last_embedding && ctx->model->cfg.hidden_size > 0U) {
        total_nz += count_nonzero_bytes(ctx->last_embedding,
                                        (size_t)ctx->model->cfg.hidden_size * sizeof(float));
    }
#endif
    if (ctx->kv.seq_len > 0U && ctx->kv.n_layers > 0U && ctx->kv.n_kv_heads > 0U) {
        uint32_t l;
        uint32_t h;
        size_t   k_span = (size_t)ctx->kv.seq_len * ctx->kv.token_stride_k;
        size_t   v_span = (size_t)ctx->kv.seq_len * ctx->kv.token_stride_v;
        for (l = 0U; l < ctx->kv.n_layers; l++) {
            for (h = 0U; h < ctx->kv.n_kv_heads; h++) {
                if (ctx->kv.k_data && k_span > 0U) {
                    const uint8_t *kp = (const uint8_t *)ctx->kv.k_data +
                                        (size_t)l * ctx->kv.layer_stride_k +
                                        (size_t)h * ctx->kv.head_stride_k;
                    total_nz += count_nonzero_bytes(kp, k_span);
                }
                if (ctx->kv.v_data && v_span > 0U) {
                    const uint8_t *vp = (const uint8_t *)ctx->kv.v_data +
                                        (size_t)l * ctx->kv.layer_stride_v +
                                        (size_t)h * ctx->kv.head_stride_v;
                    total_nz += count_nonzero_bytes(vp, v_span);
                }
            }
        }
    }
    return total_nz;
}

/*
 * Forensic full-buffer audit AFTER `asmie_ctx_zeroize()`: scans EVERY byte of
 * KV cache (K/V + scales), logits, last_embedding, stream staging, and dynamic
 * workspace tail [offset..capacity) -- all explicitly zeroed by the barrier.
 */
static size_t audit_tenant_mutable_nonzero_bytes(const asmie_ctx_t *ctx) {
    size_t total_nz = 0U;
    if (!ctx || !ctx->model) {
        return 0U;
    }
    if (ctx->kv.k_data && ctx->kv.n_layers > 0U && ctx->kv.layer_stride_k > 0U) {
        total_nz += count_nonzero_bytes(ctx->kv.k_data,
                                        (size_t)ctx->kv.n_layers * ctx->kv.layer_stride_k);
    }
    if (ctx->kv.v_data && ctx->kv.n_layers > 0U && ctx->kv.layer_stride_v > 0U) {
        total_nz += count_nonzero_bytes(ctx->kv.v_data,
                                        (size_t)ctx->kv.n_layers * ctx->kv.layer_stride_v);
    }
    if (ctx->kv.k_scales && ctx->kv.n_layers > 0U &&
        ctx->kv.n_kv_heads > 0U && ctx->kv.max_seq_len > 0U) {
        size_t s_bytes = (size_t)ctx->kv.n_layers * (size_t)ctx->kv.n_kv_heads *
                         (size_t)ctx->kv.max_seq_len * sizeof(float);
        total_nz += count_nonzero_bytes(ctx->kv.k_scales, s_bytes);
    }
    if (ctx->kv.v_scales && ctx->kv.n_layers > 0U &&
        ctx->kv.n_kv_heads > 0U && ctx->kv.max_seq_len > 0U) {
        size_t s_bytes = (size_t)ctx->kv.n_layers * (size_t)ctx->kv.n_kv_heads *
                         (size_t)ctx->kv.max_seq_len * sizeof(float);
        total_nz += count_nonzero_bytes(ctx->kv.v_scales, s_bytes);
    }
    if (ctx->logits && ctx->model->cfg.vocab_size > 0U) {
        total_nz += count_nonzero_bytes(ctx->logits,
                                        (size_t)ctx->model->cfg.vocab_size * sizeof(float));
    }
    if (ctx->stream_staging && ctx->stream_staging_bytes > 0U) {
        total_nz += count_nonzero_bytes(ctx->stream_staging, ctx->stream_staging_bytes);
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (ctx->last_embedding && ctx->model->cfg.hidden_size > 0U) {
        total_nz += count_nonzero_bytes(ctx->last_embedding,
                                        (size_t)ctx->model->cfg.hidden_size * sizeof(float));
    }
#endif
    if (ctx->workspace.base && ctx->workspace.capacity > ctx->workspace.offset) {
        total_nz += count_nonzero_bytes(ctx->workspace.base + ctx->workspace.offset,
                                        ctx->workspace.capacity - ctx->workspace.offset);
    }
    return total_nz;
}

static asmie_status_t run_steered_turn(asmie_ctx_t *ctx,
                                       const asmie_model_t *model,
                                       const int32_t *query_ids,
                                       uint32_t n_query,
                                       uint32_t pos_start,
                                       uint32_t max_tokens,
                                       mt_adapter_steer_t *steer,
                                       text_capture_t *cap_out,
                                       float *first_logits_copy) {
    float                 *logits = NULL;
    asmie_status_t         st;
    asmie_sampler_config_t scfg;
    asmie_sampler_state_t  sst;
    uint32_t               pos;
    uint32_t               g;

    memset(cap_out, 0, sizeof(*cap_out));
    if (n_query == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

    st = asmie_eval_batch(ctx, query_ids, n_query, pos_start, &logits);
    if (st != ASMIE_OK || !logits) {
        return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
    }
    if (first_logits_copy) {
        memcpy(first_logits_copy, logits, (size_t)model->cfg.vocab_size * sizeof(float));
    }

    scfg = asmie_sampler_default_config();
    scfg.temperature    = 0.0f;
    scfg.seed           = UINT64_C(42);
    scfg.logit_proc     = tenant_logit_steerer;
    scfg.logit_proc_ctx = steer;
    asmie_sampler_init(&sst, &scfg, NULL);

    pos = pos_start + n_query;
    for (g = 0U; g < max_tokens && g < MT_MAX_TOKENS_CAP; g++) {
        int32_t tok = asmie_sampler_sample(&sst, logits, model->cfg.vocab_size, NULL);
        char    piece[64];
        size_t  plen = 0U;

        cap_out->ids[cap_out->n_ids++] = tok;
        if (asmie_detokenize(&model->tokenizer, tok,
                             piece, sizeof(piece) - 1U, &plen) == ASMIE_OK &&
            plen > 0U && cap_out->len + plen < sizeof(cap_out->text)) {
            memcpy(cap_out->text + cap_out->len, piece, plen);
            cap_out->len += plen;
            cap_out->text[cap_out->len] = '\0';
        }
        if (g + 1U >= max_tokens) {
            break;
        }
        st = asmie_eval_token(ctx, tok, pos, &logits);
        if (st != ASMIE_OK || !logits) {
            return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
        }
        pos++;
    }
    return ASMIE_OK;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 20: Multi-Tenant Adapter Router & Confidentiality Barrier\n\n"
        "Usage: %s [--model <path>] [options]\n\n"
        "Options:\n"
        "  -m, --model <path>     Model path (optional when --selftest is set)\n"
        "  -n, --max-tokens <N>   Generated tokens per tenant turn (default: 10)\n"
        "  -t, --threads <N>      Worker threads (default: 1)\n"
        "  --selftest             Run strict 4-domain isolation & zero-leakage audit\n"
        "  -h, --help             Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    uint32_t    max_tokens = 10U;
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
                max_tokens == 0U || max_tokens > MT_MAX_TOKENS_CAP) {
                fprintf(stderr, "Error: invalid --max-tokens (1..%u)\n",
                        (unsigned)MT_MAX_TOKENS_CAP);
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

    asmie_model_t  owned_model;
    mt_synth_buf_t synth;
    int            using_synth = 0;
    asmie_status_t st;

    memset(&owned_model, 0, sizeof(owned_model));
    memset(&synth, 0, sizeof(synth));

    if (model_path) {
        asmie_load_options_t lo = asmie_load_default_options();
        lo.verify_crc = 1U;
        st = asmie_model_load_file(&owned_model, model_path, &lo);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to load '%s': %s\n", model_path, asmie_status_str(st));
            return 1;
        }
    } else {
        if (!mt_init_synth_model(&owned_model, &synth)) {
            fprintf(stderr, "Error: failed synthesizing in-memory self-test model\n");
            return 1;
        }
        using_synth = 1;
    }

    const asmie_model_t *shared_model = &owned_model;
    uint32_t             vocab_size   = shared_model->cfg.vocab_size;

    uint8_t model_sha[32];
    char    model_sha_hex[65];
    st = asmie_io_sha256(&shared_model->io, UINT64_C(0), shared_model->io.size, model_sha);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_io_sha256 failed: %s\n", asmie_status_str(st));
        if (using_synth) free(synth.weights_blob);
        else asmie_model_free(&owned_model);
        return 1;
    }
    asmie_sha256_hex(model_sha, model_sha_hex);

    printf("=== ASMIE v%s Multi-Tenant Adapter Router & Confidentiality Barrier%s ===\n",
           ASMIE_VERSION_STRING, selftest ? " [SELFTEST]" : "");
    printf("[MODEL] Shared immutable weights: %s (%s, %llu B, sha256=%.16s...)\n",
           model_path ? model_path : "(in-memory selftest micro-LLM)",
           asmie_dtype_name(shared_model->cfg.weight_dtype),
           (unsigned long long)shared_model->io.size,
           model_sha_hex);

    float *domain_biases[MT_NUM_DOMAINS];
    memset(domain_biases, 0, sizeof(domain_biases));
    mt_adapter_steer_t steers[MT_NUM_DOMAINS];
    memset(steers, 0, sizeof(steers));

    uint32_t d;
    int      alloc_ok = 1;
    for (d = 0U; d < MT_NUM_DOMAINS; d++) {
        domain_biases[d] = (float *)calloc((size_t)vocab_size, sizeof(float));
        if (!domain_biases[d]) {
            alloc_ok = 0;
            break;
        }
        init_domain_bias_vector(&shared_model->tokenizer, g_tenants[d].id,
                                domain_biases[d], vocab_size);
        steers[d].domain     = g_tenants[d].id;
        steers[d].bias_vec   = domain_biases[d];
        steers[d].vocab_size = vocab_size;
        steers[d].ban_unk_id = (shared_model->tokenizer.unk_id >= 0)
                                   ? shared_model->tokenizer.unk_id
                                   : 0;
    }

    asmie_ctx_t *tenant_ctxs[MT_NUM_DOMAINS];
    memset(tenant_ctxs, 0, sizeof(tenant_ctxs));
    asmie_ctx_t *shared_ctx      = NULL;
    asmie_ctx_t *clean_ctx       = NULL;
    float       *logits_clean    = (float *)calloc((size_t)vocab_size, sizeof(float));
    float       *logits_post_zer = (float *)calloc((size_t)vocab_size, sizeof(float));
    if (!alloc_ok || !logits_clean || !logits_post_zer) {
        fprintf(stderr, "Error: out of memory allocating router buffers\n");
        goto cleanup_fail;
    }

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.n_threads        = n_threads;
    cp.max_batch_tokens = 32U;
    cp.kv_dtype         = ASMIE_DTYPE_F32;
    cp.flags            = ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
    if (shared_model->cfg.max_seq_len >= 16U) {
        cp.kv_sink_len = 4U;
    }

    /* Phase 1: 4 isolated tenant contexts sharing ONE zero-copy const asmie_model_t * */
    printf("\n[PHASE 1] Zero-Copy Shared Model + Per-Tenant Prefix/KV Isolation (4 Domains)\n");
    int            zero_copy_verified = 1;
    text_capture_t isolated_caps[MT_NUM_DOMAINS];
    memset(isolated_caps, 0, sizeof(isolated_caps));

    for (d = 0U; d < MT_NUM_DOMAINS; d++) {
        int32_t prefix_ids[64];
        size_t  n_prefix = 0U;
        int32_t query_ids[64];
        size_t  n_query = 0U;
        float  *pref_logits = NULL;

        st = asmie_ctx_create(&tenant_ctxs[d], shared_model, &cp);
        if (st != ASMIE_OK || !tenant_ctxs[d]) {
            fprintf(stderr, "Error: tenant %s ctx create failed: %s\n",
                    g_tenants[d].name, asmie_status_str(st));
            goto cleanup_fail;
        }
        if (tenant_ctxs[d]->model != shared_model) {
            zero_copy_verified = 0;
        }

        st = asmie_tokenize(&shared_model->tokenizer,
                            g_tenants[d].system_prefix,
                            strlen(g_tenants[d].system_prefix),
                            prefix_ids, 64U, &n_prefix, true);
        if (st != ASMIE_OK || n_prefix == 0U) {
            goto cleanup_fail;
        }
        st = asmie_eval_batch(tenant_ctxs[d], prefix_ids, (uint32_t)n_prefix, 0U, &pref_logits);
        if (st != ASMIE_OK || !pref_logits) {
            goto cleanup_fail;
        }

        st = asmie_tokenize(&shared_model->tokenizer,
                            g_tenants[d].sample_query,
                            strlen(g_tenants[d].sample_query),
                            query_ids, 64U, &n_query, false);
        if (st != ASMIE_OK || n_query == 0U) {
            query_ids[0] = 3;
            n_query = 1U;
        }
        st = run_steered_turn(tenant_ctxs[d], shared_model, query_ids, (uint32_t)n_query,
                              (uint32_t)n_prefix, max_tokens, &steers[d],
                              &isolated_caps[d], NULL);
        if (st != ASMIE_OK) {
            goto cleanup_fail;
        }
        printf("  %-14s | prefix_kv=%2zu | steer_calls=%2llu (shifts=%2llu) | out=\"%s\"\n",
               g_tenants[d].name,
               n_prefix,
               (unsigned long long)steers[d].invocations,
               (unsigned long long)steers[d].argmax_shifts,
               isolated_caps[d].text);
    }

    int steering_distinct = 0;
    {
        const char    *shared_prompt = "status check 100";
        int32_t        sp_ids[64];
        size_t         n_sp = 0U;
        text_capture_t cap_code;
        text_capture_t cap_iot;
        st = asmie_tokenize(&shared_model->tokenizer, shared_prompt, strlen(shared_prompt),
                            sp_ids, 64U, &n_sp, true);
        if (st != ASMIE_OK || n_sp == 0U) {
            goto cleanup_fail;
        }
        asmie_ctx_reset_kv(tenant_ctxs[MT_DOMAIN_CODE]);
        asmie_ctx_reset_kv(tenant_ctxs[MT_DOMAIN_IOT]);
        st = run_steered_turn(tenant_ctxs[MT_DOMAIN_CODE], shared_model, sp_ids, (uint32_t)n_sp,
                              0U, max_tokens, &steers[MT_DOMAIN_CODE], &cap_code, NULL);
        if (st != ASMIE_OK) goto cleanup_fail;
        st = run_steered_turn(tenant_ctxs[MT_DOMAIN_IOT], shared_model, sp_ids, (uint32_t)n_sp,
                              0U, max_tokens, &steers[MT_DOMAIN_IOT], &cap_iot, NULL);
        if (st != ASMIE_OK) goto cleanup_fail;
        if (cap_code.n_ids == cap_iot.n_ids &&
            memcmp(cap_code.ids, cap_iot.ids, (size_t)cap_code.n_ids * sizeof(int32_t)) != 0) {
            steering_distinct = 1;
        }
        printf("  [STEER] Same prompt \"%s\" -> code=\"%s\" vs iot=\"%s\" (distinct=%s)\n",
               shared_prompt, cap_code.text, cap_iot.text,
               steering_distinct ? "YES" : "NO");
    }

    /* Phase 2: Sequential Multi-Tenant Serving + Mandatory asmie_ctx_zeroize() Barrier */
    printf("\n[PHASE 2] Mandatory asmie_ctx_zeroize() Confidentiality Barrier Audit\n");
    st = asmie_ctx_create(&shared_ctx, shared_model, &cp);
    if (st != ASMIE_OK || !shared_ctx) {
        goto cleanup_fail;
    }

    int all_barriers_clean = 1;
    int all_had_live_state = 1;
    for (d = 0U; d < MT_NUM_DOMAINS; d++) {
        char           sensitive_prompt[256];
        int32_t        pids[96];
        size_t         n_pids = 0U;
        text_capture_t turn_cap;
        size_t         nz_before;
        size_t         nz_after;

        (void)snprintf(sensitive_prompt, sizeof(sensitive_prompt), "%s %s %s",
                       g_tenants[d].system_prefix,
                       g_tenants[d].confidential_canary,
                       g_tenants[d].sample_query);

        st = asmie_tokenize(&shared_model->tokenizer, sensitive_prompt,
                            strlen(sensitive_prompt), pids, 96U, &n_pids, true);
        if (st != ASMIE_OK || n_pids == 0U) {
            goto cleanup_fail;
        }
        st = run_steered_turn(shared_ctx, shared_model, pids, (uint32_t)n_pids,
                              0U, max_tokens, &steers[d], &turn_cap, NULL);
        if (st != ASMIE_OK) {
            goto cleanup_fail;
        }

        nz_before = audit_active_tenant_bytes_before_zeroize(shared_ctx);
        if (nz_before == 0U) {
            all_had_live_state = 0;
        }

        /* Mandatory confidentiality barrier before handing context to next tenant */
        asmie_ctx_zeroize(shared_ctx);
        asmie_secure_zero(sensitive_prompt, sizeof(sensitive_prompt));
        asmie_secure_zero(pids, sizeof(pids));
        asmie_secure_zero(&turn_cap, sizeof(turn_cap));

        nz_after = audit_tenant_mutable_nonzero_bytes(shared_ctx);
        if (nz_after != 0U || shared_ctx->kv.seq_len != 0U
#if !ASMIE_ARCH_ARM_CORTEX_M
            || shared_ctx->has_embedding != 0U
#endif
        ) {
            all_barriers_clean = 0;
        }
        printf("  %-14s | live_tenant_ram=%6zu B | after_zeroize=%zu B | kv_seq=%u | %s\n",
               g_tenants[d].name,
               nz_before,
               nz_after,
               (unsigned)shared_ctx->kv.seq_len,
               (nz_before > 0U && nz_after == 0U) ? "SCRUBBED (0 B LEAK)" : "LEAK!");
    }

    /* Phase 3: Cross-Tenant Mathematical Zero-Leakage Parity Proof */
    printf("\n[PHASE 3] Cross-Tenant Mathematical Zero-Leakage Proof (Pristine vs Post-Zeroize)\n");
    st = asmie_ctx_create(&clean_ctx, shared_model, &cp);
    if (st != ASMIE_OK || !clean_ctx) {
        goto cleanup_fail;
    }

    {
        int32_t        legal_ids[64];
        size_t         n_legal = 0U;
        int32_t        med_ids[64];
        size_t         n_med = 0U;
        text_capture_t throwaway_cap;
        text_capture_t clean_med_cap;
        text_capture_t reused_med_cap;
        float          max_logit_diff = 0.0f;
        uint32_t       v;
        int            tokens_exact;

        st = asmie_tokenize(&shared_model->tokenizer,
                            g_tenants[MT_DOMAIN_LEGAL].confidential_canary,
                            strlen(g_tenants[MT_DOMAIN_LEGAL].confidential_canary),
                            legal_ids, 64U, &n_legal, true);
        if (st != ASMIE_OK || n_legal == 0U) goto cleanup_fail;
        st = run_steered_turn(shared_ctx, shared_model, legal_ids, (uint32_t)n_legal,
                              0U, max_tokens, &steers[MT_DOMAIN_LEGAL], &throwaway_cap, NULL);
        if (st != ASMIE_OK) goto cleanup_fail;
        asmie_ctx_zeroize(shared_ctx);
        asmie_secure_zero(&throwaway_cap, sizeof(throwaway_cap));

        st = asmie_tokenize(&shared_model->tokenizer,
                            g_tenants[MT_DOMAIN_MEDICAL].sample_query,
                            strlen(g_tenants[MT_DOMAIN_MEDICAL].sample_query),
                            med_ids, 64U, &n_med, true);
        if (st != ASMIE_OK || n_med == 0U) goto cleanup_fail;

        st = run_steered_turn(clean_ctx, shared_model, med_ids, (uint32_t)n_med,
                              0U, max_tokens, &steers[MT_DOMAIN_MEDICAL],
                              &clean_med_cap, logits_clean);
        if (st != ASMIE_OK) goto cleanup_fail;

        st = run_steered_turn(shared_ctx, shared_model, med_ids, (uint32_t)n_med,
                              0U, max_tokens, &steers[MT_DOMAIN_MEDICAL],
                              &reused_med_cap, logits_post_zer);
        if (st != ASMIE_OK) goto cleanup_fail;

        for (v = 0U; v < vocab_size; v++) {
            float diff = fabsf(logits_clean[v] - logits_post_zer[v]);
            if (diff > max_logit_diff) {
                max_logit_diff = diff;
            }
        }
        tokens_exact = (clean_med_cap.n_ids == reused_med_cap.n_ids) &&
                       (memcmp(clean_med_cap.ids, reused_med_cap.ids,
                               (size_t)clean_med_cap.n_ids * sizeof(int32_t)) == 0);

        printf("  Pristine clean_ctx vs post-zeroize shared_ctx: max_logit_diff=%.3e | tokens_exact=%s\n",
               (double)max_logit_diff, tokens_exact ? "BIT-EXACT" : "MISMATCH");

        int all_steers_invoked = 1;
        for (d = 0U; d < MT_NUM_DOMAINS; d++) {
            if (steers[d].invocations == 0U) {
                all_steers_invoked = 0;
            }
        }

        int overall_ok = zero_copy_verified &&
                         all_steers_invoked &&
                         steering_distinct &&
                         all_had_live_state &&
                         all_barriers_clean &&
                         tokens_exact &&
                         (max_logit_diff == 0.0f);

        printf("\n[VERIFY] zero_copy=%s | steer_cb=%s | zeroize_0B=%s | parity=%.1e -> %s\n",
               zero_copy_verified ? "PASS" : "FAIL",
               (all_steers_invoked && steering_distinct) ? "PASS" : "FAIL",
               (all_had_live_state && all_barriers_clean) ? "PASS" : "FAIL",
               (double)max_logit_diff,
               overall_ok ? "ALL MULTI-TENANT SECURITY CHECKS PASSED" : "FAILED");

        asmie_ctx_destroy(clean_ctx);
        asmie_ctx_destroy(shared_ctx);
        for (d = 0U; d < MT_NUM_DOMAINS; d++) {
            asmie_ctx_destroy(tenant_ctxs[d]);
            free(domain_biases[d]);
        }
        free(logits_clean);
        free(logits_post_zer);
        if (using_synth) free(synth.weights_blob);
        else asmie_model_free(&owned_model);
        return overall_ok ? 0 : 1;
    }

cleanup_fail:
    if (clean_ctx) asmie_ctx_destroy(clean_ctx);
    if (shared_ctx) asmie_ctx_destroy(shared_ctx);
    for (d = 0U; d < MT_NUM_DOMAINS; d++) {
        if (tenant_ctxs[d]) asmie_ctx_destroy(tenant_ctxs[d]);
        free(domain_biases[d]);
    }
    free(logits_clean);
    free(logits_post_zer);
    if (using_synth) free(synth.weights_blob);
    else asmie_model_free(&owned_model);
    return 1;
}
