/*
 * ASMIE - Assembly Inference Engine v0.3.0
 * Example 19: Local Hybrid RAG (Int8 Dense Vector Search + Okapi BM25 + RRF)
 *
 * Production 100% offline local Retrieval-Augmented Generation pipeline in pure
 * ISO C99 (zero external dependencies; Linux, macOS, Windows MSVC & MinGW):
 *   1. Real post-final-norm dense embeddings via `asmie_ctx_get_embedding()`
 *      (L2-normalized hidden-state vector of dimension `cfg.hidden_size`)
 *   2. Symmetric Int8 vector quantization (4x RAM compression vs FP32) and fast
 *      Int8 quantized cosine similarity search verified against FP32 `vec_dot_f32`
 *   3. Okapi BM25 lexical scoring (k1=1.5, b=0.75) with zero-malloc ASCII tokenizer
 *   4. Reciprocal Rank Fusion (RRF, k=60) combining Int8 vector & BM25 ranks
 *   5. Grounded cited generation injecting Top-K `[1]`, `[2]` source chunks via
 *      `asmie_eval_batch()` + deterministic greedy decoding & offline `--selftest`
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/19_local_rag_hybrid_search/local_rag.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/local_rag
 */

#include "asmie/asmie.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RAG_MAX_TOK_LEN     48U
#define RAG_MAX_QUERY_TERMS 32U
#define RAG_MAX_GEN_TOKS    64U
#define RAG_RRF_K           60.0

typedef struct rag_doc_s {
    const char *id;
    const char *title;
    const char *body;
} rag_doc_t;

static const rag_doc_t g_corpus[] = {
    {
        "doc-nano",
        "ASMIE-NANO Sub-2KB SRAM Cortex-M0+ Engine",
        "Zero-float 2-bit ternary TQ2 inference fits under 2KB SRAM and 3KB Flash on Cortex-M0+ MCUs."
    },
    {
        "doc-avx2",
        "x86-64 AVX2 and AVX-512 T-MAC LUT Kernels",
        "Hand-tuned vpshufb lookup-table GEMV executes BitNet 1.58-bit weights without scalar multiplies."
    },
    {
        "doc-sec",
        "Cryptographic SHA-256 Attestation and Zeroization",
        "Constant-time HMAC-SHA256 receipts, model SHA-256 pinning, and volatile asmie_ctx_zeroize protect tenants."
    },
    {
        "doc-modem",
        "Cellular IoT NB-IoT and LTE-M AT-Command Coprocessor",
        "OpenCPU modem firmware runs AT+ASMIEGEN during PSM deep sleep to compress alerts by 99 percent airtime."
    },
    {
        "doc-wasm",
        "WebAssembly SIMD128 and Memory64 Browser Runtime",
        "Browser and Node.js run f32x4 and i8x16.swizzle LUT kernels with zero npm dependencies."
    },
    {
        "doc-stream",
        "671B Out-of-Core Layer Streaming Architecture",
        "Double-buffered layer streaming evaluates 671B MoE checkpoints from NVMe with exact mmap parity."
    },
    {
        "doc-k8s",
        "Kubernetes Read-Only OpenAI and Ollama Sidecar",
        "Non-root UID 65532 sidecar exposes /v1/chat/completions, /api/chat, /healthz, /readyz, and /metrics."
    },
    {
        "doc-spec",
        "Lossless Speculative Decoding and Edge-Cloud Verify",
        "Suffix N-gram, LayerSkip, and edge-draft cloud-verify preserve 100 percent bit-identical greedy output."
    }
};

#define RAG_CORPUS_LEN (sizeof(g_corpus) / sizeof(g_corpus[0]))

/* ============================================================================
 * 1. Standalone In-Memory Micro-Model Synthesizer (Zero Temp Files for --selftest)
 * ============================================================================ */

typedef struct synth_model_buf_s {
    float                *weights_blob;
    size_t                weights_bytes;
    asmie_layer_weights_t layer;
    uint32_t              vocab_off[64];
    uint16_t              vocab_len[64];
    char                  vocab_blob[128];
    uint32_t              vocab_blob_len;
} synth_model_buf_t;

static uint64_t synth_xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static float synth_rng_f32(uint64_t *st, float lo, float hi) {
    double u = (double)(synth_xorshift64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static void set_f32_1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 1U;
    t->ne[0]    = n;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)n * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)n * sizeof(float);
}

static void set_f32_2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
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

static int init_synth_inmem_model(asmie_model_t *m, synth_model_buf_t *sb) {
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
    uint64_t rng = UINT64_C(0xA51E19002026);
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
            float v = synth_rng_f32(&rng, -1.0f, 1.0f);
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
        wq[i] = synth_rng_f32(&rng, -0.08f, 0.08f);
        wk[i] = synth_rng_f32(&rng, -0.08f, 0.08f);
        wv[i] = synth_rng_f32(&rng, -0.08f, 0.08f);
        wo[i] = synth_rng_f32(&rng, -0.08f, 0.08f);
    }
    for (i = 0U; i < D; i++) {
        wq[(size_t)i * D + i] += 0.25f;
        wk[(size_t)i * D + i] += 0.25f;
        wv[(size_t)i * D + i] += 0.25f;
        wo[(size_t)i * D + i] += 0.25f;
    }
    for (i = 0U; i < n_ffn_up; i++) {
        wg[i] = synth_rng_f32(&rng, -0.08f, 0.08f);
        wu[i] = synth_rng_f32(&rng, -0.08f, 0.08f);
        wd[i] = synth_rng_f32(&rng, -0.08f, 0.08f);
    }

    sb->layer.type = ASMIE_LAYER_DENSE_ATTN;
    set_f32_1d(&sb->layer.attn_norm_w, anorm, D);
    set_f32_2d(&sb->layer.wq, wq, D, D);
    set_f32_2d(&sb->layer.wk, wk, D, D);
    set_f32_2d(&sb->layer.wv, wv, D, D);
    set_f32_2d(&sb->layer.wo, wo, D, D);
    set_f32_1d(&sb->layer.ffn_norm_w, fnorm, D);
    set_f32_2d(&sb->layer.w_gate, wg, D, FFN);
    set_f32_2d(&sb->layer.w_up,   wu, D, FFN);
    set_f32_2d(&sb->layer.w_down, wd, FFN, D);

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

    set_f32_2d(&m->tok_emb, tok_emb, D, V);
    set_f32_1d(&m->out_norm_w, onorm, D);
    m->lm_head = m->tok_emb;
    m->layers  = &sb->layer;
    m->format_id = (uint32_t)ASMIE_FMT_ASMIE;

    if (asmie_io_from_memory(&m->io, sb->weights_blob, sb->weights_bytes,
                             ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) != ASMIE_OK) {
        free(sb->weights_blob);
        sb->weights_blob = NULL;
        return 0;
    }
    return 1;
}

static void free_synth_inmem_model(synth_model_buf_t *sb) {
    free(sb->weights_blob);
    sb->weights_blob = NULL;
}

/* ============================================================================
 * 2. Symmetric Int8 Embedding Quantization & Cosine Similarity
 * ============================================================================ */

typedef struct rag_i8_vec_s {
    int8_t *q;
    float   scale;
    double  l2_norm_q;
} rag_i8_vec_t;

static void quantize_f32_to_i8(const float *src, uint32_t dim, rag_i8_vec_t *dst) {
    float    max_abs = 0.0f;
    uint32_t i;
    double   sum_sq = 0.0;

    for (i = 0U; i < dim; i++) {
        float a = fabsf(src[i]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    if (max_abs <= 1e-12f) {
        dst->scale = 1.0f;
        memset(dst->q, 0, (size_t)dim);
        dst->l2_norm_q = 0.0;
        return;
    }
    dst->scale = max_abs / 127.0f;
    float inv_scale = 127.0f / max_abs;
    for (i = 0U; i < dim; i++) {
        float scaled = src[i] * inv_scale;
        int32_t iv = (scaled >= 0.0f) ? (int32_t)(scaled + 0.5f) : (int32_t)(scaled - 0.5f);
        if (iv > 127) iv = 127;
        if (iv < -127) iv = -127;
        dst->q[i] = (int8_t)iv;
        sum_sq += (double)iv * (double)iv;
    }
    dst->l2_norm_q = sqrt(sum_sq);
}

static float cosine_i8(const rag_i8_vec_t *a, const rag_i8_vec_t *b, uint32_t dim) {
    int32_t  dot = 0;
    uint32_t i;
    if (a->l2_norm_q <= 1e-12 || b->l2_norm_q <= 1e-12) {
        return 0.0f;
    }
    for (i = 0U; i < dim; i++) {
        dot += (int32_t)a->q[i] * (int32_t)b->q[i];
    }
    return (float)((double)dot / (a->l2_norm_q * b->l2_norm_q));
}

/* ============================================================================
 * 3. Zero-Malloc Okapi BM25 Lexical Scoring (k1=1.5, b=0.75)
 * ============================================================================ */

static int is_word_char(unsigned char c) {
    return isalnum((int)c) || c == '_' || c == '+';
}

/* Extract next lowercased ASCII token from `*cursor`, returning length (0 = EOF). */
static size_t next_word_token(const char **cursor, char *out, size_t out_cap) {
    const char *p = *cursor;
    size_t      n = 0U;
    while (*p != '\0' && !is_word_char((unsigned char)*p)) {
        p++;
    }
    while (*p != '\0' && is_word_char((unsigned char)*p)) {
        if (n + 1U < out_cap) {
            out[n++] = (char)tolower((unsigned char)*p);
        }
        p++;
    }
    out[n] = '\0';
    *cursor = p;
    return n;
}

static uint32_t count_doc_words(const char *text) {
    const char *cur = text;
    char        tok[RAG_MAX_TOK_LEN];
    uint32_t    n = 0U;
    while (next_word_token(&cur, tok, sizeof(tok)) > 0U) {
        n++;
    }
    return n;
}

static uint32_t count_term_freq(const char *text, const char *term) {
    const char *cur = text;
    char        tok[RAG_MAX_TOK_LEN];
    uint32_t    tf = 0U;
    while (next_word_token(&cur, tok, sizeof(tok)) > 0U) {
        if (strcmp(tok, term) == 0) {
            tf++;
        }
    }
    return tf;
}

typedef struct rag_doc_text_s {
    char text[320];
} rag_doc_text_t;

static void compute_bm25_scores(const char *query,
                                const rag_doc_text_t doc_texts[RAG_CORPUS_LEN],
                                double bm25_out[RAG_CORPUS_LEN]) {
    const double k1 = 1.5;
    const double b  = 0.75;
    uint32_t     dl[RAG_CORPUS_LEN];
    double       avgdl = 0.0;
    char         qterms[RAG_MAX_QUERY_TERMS][RAG_MAX_TOK_LEN];
    uint32_t     n_qterms = 0U;
    const char  *qcur = query;
    size_t       d;

    for (d = 0U; d < RAG_CORPUS_LEN; d++) {
        dl[d] = count_doc_words(doc_texts[d].text);
        avgdl += (double)dl[d];
        bm25_out[d] = 0.0;
    }
    avgdl = (avgdl > 0.0) ? (avgdl / (double)RAG_CORPUS_LEN) : 1.0;

    /* Extract unique query terms */
    while (n_qterms < RAG_MAX_QUERY_TERMS) {
        char   tok[RAG_MAX_TOK_LEN];
        size_t len = next_word_token(&qcur, tok, sizeof(tok));
        if (len == 0U) {
            break;
        }
        int dup = 0;
        uint32_t j;
        for (j = 0U; j < n_qterms; j++) {
            if (strcmp(qterms[j], tok) == 0) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            memcpy(qterms[n_qterms], tok, len + 1U);
            n_qterms++;
        }
    }

    uint32_t qt;
    for (qt = 0U; qt < n_qterms; qt++) {
        uint32_t tfs[RAG_CORPUS_LEN];
        uint32_t df = 0U;
        for (d = 0U; d < RAG_CORPUS_LEN; d++) {
            tfs[d] = count_term_freq(doc_texts[d].text, qterms[qt]);
            if (tfs[d] > 0U) {
                df++;
            }
        }
        if (df == 0U) {
            continue;
        }
        double idf = log((((double)RAG_CORPUS_LEN - (double)df + 0.5) / ((double)df + 0.5)) + 1.0);
        for (d = 0U; d < RAG_CORPUS_LEN; d++) {
            if (tfs[d] > 0U) {
                double tf_d  = (double)tfs[d];
                double denom = tf_d + k1 * (1.0 - b + b * ((double)dl[d] / avgdl));
                bm25_out[d] += idf * ((tf_d * (k1 + 1.0)) / denom);
            }
        }
    }
}

/* ============================================================================
 * 4. Dense Embedding Extraction & Hybrid RRF Ranking
 * ============================================================================ */

typedef struct rag_rank_row_s {
    size_t   doc_idx;
    float    vec_i8_cos;
    float    vec_f32_cos;
    uint32_t vec_rank;
    double   bm25_score;
    uint32_t bm25_rank;
    double   rrf_score;
} rag_rank_row_t;

static asmie_status_t embed_text_real(asmie_ctx_t *ctx,
                                      const asmie_model_t *model,
                                      const char *text,
                                      float *emb_out,
                                      uint32_t hidden_dim) {
    int32_t  ids[512];
    size_t   n_ids = 0U;
    uint32_t out_dim = 0U;
    asmie_status_t st;

    asmie_ctx_reset_kv(ctx);
    st = asmie_tokenize(&model->tokenizer, text, strlen(text),
                        ids, sizeof(ids) / sizeof(ids[0]), &n_ids, true);
    if (st != ASMIE_OK) {
        return st;
    }
    if (n_ids == 0U) {
        ids[0] = (model->tokenizer.bos_id >= 0) ? model->tokenizer.bos_id : 0;
        n_ids  = 1U;
    }
    if (ctx->kv.sink_len == 0U && n_ids > ctx->kv.max_seq_len) {
        n_ids = ctx->kv.max_seq_len;
    }

    st = asmie_eval_batch(ctx, ids, (uint32_t)n_ids, 0U, NULL);
    if (st != ASMIE_OK) {
        return st;
    }
    st = asmie_ctx_get_embedding(ctx, emb_out, hidden_dim, &out_dim);
    if (st != ASMIE_OK || out_dim != hidden_dim) {
        return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
    }
    return ASMIE_OK;
}

static void rank_hybrid_rrf(const char *query,
                            const rag_doc_text_t doc_texts[RAG_CORPUS_LEN],
                            const rag_i8_vec_t *q_i8,
                            const rag_i8_vec_t doc_i8[RAG_CORPUS_LEN],
                            const float *q_f32,
                            const float *doc_f32_all,
                            uint32_t hidden_dim,
                            const asmie_kops_t *kops,
                            rag_rank_row_t out_rows[RAG_CORPUS_LEN]) {
    double bm25[RAG_CORPUS_LEN];
    size_t order_vec[RAG_CORPUS_LEN];
    size_t order_bm[RAG_CORPUS_LEN];
    size_t i;
    size_t j;

    compute_bm25_scores(query, doc_texts, bm25);

    for (i = 0U; i < RAG_CORPUS_LEN; i++) {
        float f32_cos = 0.0f;
        kops->vec_dot_f32(&f32_cos, q_f32, doc_f32_all + i * (size_t)hidden_dim, (size_t)hidden_dim);
        out_rows[i].doc_idx     = i;
        out_rows[i].vec_i8_cos  = cosine_i8(q_i8, &doc_i8[i], hidden_dim);
        out_rows[i].vec_f32_cos = f32_cos;
        out_rows[i].bm25_score  = bm25[i];
        out_rows[i].vec_rank    = 0U;
        out_rows[i].bm25_rank   = 0U;
        out_rows[i].rrf_score   = 0.0;
        order_vec[i] = i;
        order_bm[i]  = i;
    }

    /* Sort indices descending by Int8 cosine similarity */
    for (i = 1U; i < RAG_CORPUS_LEN; i++) {
        size_t key = order_vec[i];
        j = i;
        while (j > 0U && out_rows[order_vec[j - 1U]].vec_i8_cos < out_rows[key].vec_i8_cos) {
            order_vec[j] = order_vec[j - 1U];
            j--;
        }
        order_vec[j] = key;
    }

    /* Sort indices descending by BM25 score (tie-break by Int8 cosine) */
    for (i = 1U; i < RAG_CORPUS_LEN; i++) {
        size_t key = order_bm[i];
        j = i;
        while (j > 0U) {
            size_t prev = order_bm[j - 1U];
            int swap = (out_rows[prev].bm25_score < out_rows[key].bm25_score) ||
                       (out_rows[prev].bm25_score == out_rows[key].bm25_score &&
                        out_rows[prev].vec_i8_cos < out_rows[key].vec_i8_cos);
            if (!swap) break;
            order_bm[j] = prev;
            j--;
        }
        order_bm[j] = key;
    }

    for (i = 0U; i < RAG_CORPUS_LEN; i++) {
        out_rows[order_vec[i]].vec_rank = (uint32_t)(i + 1U);
        out_rows[order_bm[i]].bm25_rank = (uint32_t)(i + 1U);
    }
    for (i = 0U; i < RAG_CORPUS_LEN; i++) {
        out_rows[i].rrf_score = (1.0 / (RAG_RRF_K + (double)out_rows[i].vec_rank)) +
                                (1.0 / (RAG_RRF_K + (double)out_rows[i].bm25_rank));
    }

    /* Sort final rows descending by RRF score (tie-break by BM25 then Int8 cosine) */
    for (i = 1U; i < RAG_CORPUS_LEN; i++) {
        rag_rank_row_t key = out_rows[i];
        j = i;
        while (j > 0U) {
            const rag_rank_row_t *prev = &out_rows[j - 1U];
            int swap = (prev->rrf_score < key.rrf_score) ||
                       (prev->rrf_score == key.rrf_score && prev->bm25_score < key.bm25_score) ||
                       (prev->rrf_score == key.rrf_score && prev->bm25_score == key.bm25_score &&
                        prev->vec_i8_cos < key.vec_i8_cos);
            if (!swap) break;
            out_rows[j] = out_rows[j - 1U];
            j--;
        }
        out_rows[j] = key;
    }
}

static asmie_status_t generate_grounded_tokens(asmie_ctx_t *ctx,
                                               const asmie_model_t *model,
                                               const char *prompt,
                                               uint32_t max_tokens,
                                               int32_t *out_ids,
                                               uint32_t *out_n,
                                               char *out_text,
                                               size_t out_text_cap) {
    int32_t        pids[1024];
    size_t         n_pids = 0U;
    float         *logits = NULL;
    asmie_status_t st;
    uint32_t       g;
    size_t         tused = 0U;
    int32_t        next_tok;
    uint32_t       pos;

    *out_n = 0U;
    if (out_text && out_text_cap > 0U) {
        out_text[0] = '\0';
    }
    st = asmie_tokenize(&model->tokenizer, prompt, strlen(prompt),
                        pids, sizeof(pids) / sizeof(pids[0]), &n_pids, true);
    if (st != ASMIE_OK || n_pids == 0U) {
        return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
    }
    if (ctx->kv.sink_len == 0U && n_pids > ctx->kv.max_seq_len) {
        n_pids = ctx->kv.max_seq_len;
    }

    asmie_ctx_reset_kv(ctx);
    st = asmie_eval_batch(ctx, pids, (uint32_t)n_pids, 0U, &logits);
    if (st != ASMIE_OK || !logits) {
        return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
    }

    next_tok = asmie_sampler_greedy(logits, model->cfg.vocab_size);
    pos      = (uint32_t)n_pids;
    for (g = 0U; g < max_tokens && g < RAG_MAX_GEN_TOKS; g++) {
        char   piece[64];
        size_t plen = 0U;
        out_ids[(*out_n)++] = next_tok;
        if (out_text && out_text_cap > 1U &&
            asmie_detokenize(&model->tokenizer, next_tok,
                             piece, sizeof(piece) - 1U, &plen) == ASMIE_OK &&
            plen > 0U && tused + plen < out_text_cap) {
            memcpy(out_text + tused, piece, plen);
            tused += plen;
            out_text[tused] = '\0';
        }
        if (g + 1U >= max_tokens) {
            break;
        }
        st = asmie_eval_token(ctx, next_tok, pos, &logits);
        if (st != ASMIE_OK || !logits) {
            return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
        }
        pos++;
        next_tok = asmie_sampler_greedy(logits, model->cfg.vocab_size);
    }
    return ASMIE_OK;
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
        "ASMIE Example 19: Local Hybrid RAG (Int8 Dense Embeddings + BM25 + RRF)\n\n"
        "Usage: %s [--model <path>] [options]\n\n"
        "Options:\n"
        "  -m, --model <path>     Model path (optional when --selftest is set)\n"
        "  -q, --query <text>     Search query (default: \"Cortex-M0 SRAM Flash ternary\")\n"
        "  -k, --top-k <N>        Top-K chunks for cited generation (default: 2)\n"
        "  -n, --max-tokens <N>   Max grounded answer tokens (default: 12)\n"
        "  -t, --threads <N>      Worker threads (default: 1)\n"
        "  --selftest             Run deterministic offline hybrid RAG self-test\n"
        "  -h, --help             Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *query      = "Cortex-M0 SRAM Flash ternary";
    uint32_t    top_k      = 2U;
    uint32_t    max_tokens = 12U;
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
        } else if ((strcmp(a, "-q") == 0 || strcmp(a, "--query") == 0) && arg_i + 1 < argc) {
            query = argv[++arg_i];
        } else if ((strcmp(a, "-k") == 0 || strcmp(a, "--top-k") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &top_k) || top_k == 0U) {
                fprintf(stderr, "Error: invalid --top-k\n");
                return 2;
            }
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &max_tokens) ||
                max_tokens == 0U || max_tokens > RAG_MAX_GEN_TOKS) {
                fprintf(stderr, "Error: invalid --max-tokens (1..%u)\n", (unsigned)RAG_MAX_GEN_TOKS);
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
    if (top_k > (uint32_t)RAG_CORPUS_LEN) {
        top_k = (uint32_t)RAG_CORPUS_LEN;
    }

    asmie_model_t     model;
    synth_model_buf_t synth;
    int               using_synth = 0;
    asmie_status_t    st;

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
        if (!init_synth_inmem_model(&model, &synth)) {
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
    if (model.cfg.max_seq_len >= 16U) {
        cp.kv_sink_len = 4U;
    }

    asmie_ctx_t *ctx = NULL;
    st = asmie_ctx_create(&ctx, &model, &cp);
    if (st != ASMIE_OK || !ctx) {
        fprintf(stderr, "Error: asmie_ctx_create failed: %s\n", asmie_status_str(st));
        if (using_synth) free_synth_inmem_model(&synth);
        else asmie_model_free(&model);
        return 1;
    }

    uint32_t hidden_dim = model.cfg.hidden_size;
    float   *doc_f32    = (float *)calloc(RAG_CORPUS_LEN * (size_t)hidden_dim, sizeof(float));
    float   *query_f32  = (float *)calloc((size_t)hidden_dim, sizeof(float));
    int8_t  *doc_q_pool = (int8_t *)calloc(RAG_CORPUS_LEN * (size_t)hidden_dim, sizeof(int8_t));
    int8_t  *query_q    = (int8_t *)calloc((size_t)hidden_dim, sizeof(int8_t));
    if (!doc_f32 || !query_f32 || !doc_q_pool || !query_q) {
        fprintf(stderr, "Error: out of memory allocating RAG index\n");
        goto cleanup_fail;
    }

    printf("=== ASMIE v%s Local Hybrid RAG (Int8 Embeddings + BM25 + RRF)%s ===\n",
           ASMIE_VERSION_STRING, selftest ? " [SELFTEST]" : "");
    printf("  Model   : %s | backend=%s | hidden_dim=%u\n",
           model_path ? model_path : "(in-memory selftest micro-LLM)",
           ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
           (unsigned)hidden_dim);

    /* Guard check 1: asmie_ctx_get_embedding() returns ASMIE_ERR_STATE before eval */
    uint32_t probe_dim = 0U;
    int      api_guards_ok = 1;
    if (asmie_ctx_get_embedding(ctx, query_f32, hidden_dim, &probe_dim) != ASMIE_ERR_STATE ||
        probe_dim != hidden_dim) {
        api_guards_ok = 0;
    }

    /* 1. Build real Int8-quantized hidden-state vector index using asmie_ctx_get_embedding() */
    rag_doc_text_t doc_texts[RAG_CORPUS_LEN];
    rag_i8_vec_t   doc_i8[RAG_CORPUS_LEN];
    rag_i8_vec_t   query_i8;
    int            unit_norms_ok = 1;
    size_t         d;

    memset(doc_texts, 0, sizeof(doc_texts));
    uint64_t t_idx0 = asmie_time_ns();
    for (d = 0U; d < RAG_CORPUS_LEN; d++) {
        (void)snprintf(doc_texts[d].text, sizeof(doc_texts[d].text), "%s. %s",
                       g_corpus[d].title, g_corpus[d].body);
        float *dst_f32 = doc_f32 + d * (size_t)hidden_dim;
        st = embed_text_real(ctx, &model, doc_texts[d].text, dst_f32, hidden_dim);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: embedding doc %zu failed: %s\n", d, asmie_status_str(st));
            goto cleanup_fail;
        }
        float norm_sq = 0.0f;
        ctx->kops.vec_dot_f32(&norm_sq, dst_f32, dst_f32, (size_t)hidden_dim);
        if (fabsf(sqrtf(norm_sq) - 1.0f) > 1e-3f) {
            unit_norms_ok = 0;
        }
        doc_i8[d].q = doc_q_pool + d * (size_t)hidden_dim;
        quantize_f32_to_i8(dst_f32, hidden_dim, &doc_i8[d]);
    }

    /* Guard check 2: ASMIE_ERR_BOUNDS when caller buffer dim < hidden_size */
    if (hidden_dim > 1U &&
        asmie_ctx_get_embedding(ctx, query_f32, hidden_dim - 1U, &probe_dim) != ASMIE_ERR_BOUNDS) {
        api_guards_ok = 0;
    }

    st = embed_text_real(ctx, &model, query, query_f32, hidden_dim);
    uint64_t t_idx1 = asmie_time_ns();
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: embedding query failed: %s\n", asmie_status_str(st));
        goto cleanup_fail;
    }
    query_i8.q = query_q;
    quantize_f32_to_i8(query_f32, hidden_dim, &query_i8);

    size_t fp32_store_bytes = RAG_CORPUS_LEN * (size_t)hidden_dim * sizeof(float);
    size_t i8_store_bytes   = RAG_CORPUS_LEN * ((size_t)hidden_dim * sizeof(int8_t) + sizeof(float));
    double compression      = (double)fp32_store_bytes / (double)i8_store_bytes;

    /* 2. Hybrid Retrieval: Int8 Vector Cosine + Okapi BM25 + Reciprocal Rank Fusion */
    rag_rank_row_t ranked[RAG_CORPUS_LEN];
    rank_hybrid_rrf(query, doc_texts, &query_i8, doc_i8,
                    query_f32, doc_f32, hidden_dim, &ctx->kops, ranked);

    float max_q_err = 0.0f;
    for (d = 0U; d < RAG_CORPUS_LEN; d++) {
        float err = fabsf(ranked[d].vec_i8_cos - ranked[d].vec_f32_cos);
        if (err > max_q_err) {
            max_q_err = err;
        }
    }

    printf("[INDEX] %zu docs embedded via asmie_ctx_get_embedding() in %.2f ms\n",
           RAG_CORPUS_LEN, (t_idx1 >= t_idx0) ? ((double)(t_idx1 - t_idx0) * 1e-6) : 0.0);
    printf("        Int8 store=%zu B vs FP32=%zu B (%.2fx RAM saved | max_i8_cos_err=%.4f)\n",
           i8_store_bytes, fp32_store_bytes, compression, (double)max_q_err);
    printf("\n[HYBRID RRF] Query: \"%s\"\n", query);
    printf("  Rank | %-10s | %7s | %8s (#r) | %6s (#r) | Title\n",
           "DocID", "RRF", "I8-Cos", "BM25");
    printf("  -----+------------+---------+---------------+-------------+-----------------------------------------\n");
    for (d = 0U; d < RAG_CORPUS_LEN; d++) {
        const rag_doc_t *doc = &g_corpus[ranked[d].doc_idx];
        printf("  #%zu   | %-10s | %.5f | %+7.4f (#%u) | %6.3f (#%u) | %s\n",
               d + 1U, doc->id, ranked[d].rrf_score,
               (double)ranked[d].vec_i8_cos, (unsigned)ranked[d].vec_rank,
               ranked[d].bm25_score, (unsigned)ranked[d].bm25_rank,
               doc->title);
    }

    /* 3. Grounded Cited Generation using Top-K RRF chunks */
    char   grounded_prompt[2048];
    size_t g_used = 0U;
    {
        int w = snprintf(grounded_prompt, sizeof(grounded_prompt), "Sources:\n");
        if (w > 0 && (size_t)w < sizeof(grounded_prompt)) g_used += (size_t)w;
    }
    for (d = 0U; d < (size_t)top_k; d++) {
        const rag_doc_t *doc = &g_corpus[ranked[d].doc_idx];
        int w = snprintf(grounded_prompt + g_used, sizeof(grounded_prompt) - g_used,
                         "[%zu] (%s) %s\n", d + 1U, doc->id, doc->body);
        if (w > 0 && (size_t)w < sizeof(grounded_prompt) - g_used) g_used += (size_t)w;
    }
    {
        int w = snprintf(grounded_prompt + g_used, sizeof(grounded_prompt) - g_used,
                         "Question: %s\nCited Answer [1]:", query);
        if (w > 0 && (size_t)w < sizeof(grounded_prompt) - g_used) g_used += (size_t)w;
    }

    int32_t  gen_ids_1[RAG_MAX_GEN_TOKS];
    int32_t  gen_ids_2[RAG_MAX_GEN_TOKS];
    uint32_t gen_n_1 = 0U;
    uint32_t gen_n_2 = 0U;
    char     ans_text[512];

    st = generate_grounded_tokens(ctx, &model, grounded_prompt, max_tokens,
                                  gen_ids_1, &gen_n_1, ans_text, sizeof(ans_text));
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: grounded generation failed: %s\n", asmie_status_str(st));
        goto cleanup_fail;
    }
    printf("\n[CITED ANSWER] %s\n", ans_text);
    printf("[CITATIONS]\n");
    for (d = 0U; d < (size_t)top_k; d++) {
        const rag_doc_t *doc = &g_corpus[ranked[d].doc_idx];
        printf("  [%zu] %s: %s\n", d + 1U, doc->id, doc->title);
    }

    /* 4. Deterministic Repeatability & Secondary Query Verification */
    st = generate_grounded_tokens(ctx, &model, grounded_prompt, max_tokens,
                                  gen_ids_2, &gen_n_2, NULL, 0U);
    if (st != ASMIE_OK) {
        goto cleanup_fail;
    }
    int det_repeat_ok = (gen_n_1 == gen_n_2) && (gen_n_1 > 0U) &&
                        (memcmp(gen_ids_1, gen_ids_2, (size_t)gen_n_1 * sizeof(int32_t)) == 0);

    int rrf_mono_ok = 1;
    for (d = 1U; d < RAG_CORPUS_LEN; d++) {
        if (ranked[d - 1U].rrf_score < ranked[d].rrf_score) {
            rrf_mono_ok = 0;
        }
    }

    /* Verify secondary targeted query ("SHA-256 HMAC zeroize") retrieves doc-sec #1 via BM25 */
    int bm25_target_ok = 0;
    {
        const char    *sec_q = "SHA-256 HMAC zeroize";
        rag_rank_row_t sec_ranked[RAG_CORPUS_LEN];
        st = embed_text_real(ctx, &model, sec_q, query_f32, hidden_dim);
        if (st != ASMIE_OK) goto cleanup_fail;
        quantize_f32_to_i8(query_f32, hidden_dim, &query_i8);
        rank_hybrid_rrf(sec_q, doc_texts, &query_i8, doc_i8,
                        query_f32, doc_f32, hidden_dim, &ctx->kops, sec_ranked);
        for (d = 0U; d < RAG_CORPUS_LEN; d++) {
            if (strcmp(g_corpus[sec_ranked[d].doc_idx].id, "doc-sec") == 0 &&
                sec_ranked[d].bm25_rank == 1U) {
                bm25_target_ok = 1;
                break;
            }
        }
    }

    /* Verify asmie_ctx_zeroize() clears embedding state cleanly */
    asmie_ctx_zeroize(ctx);
    int zeroize_emb_ok =
        (asmie_ctx_get_embedding(ctx, query_f32, hidden_dim, &probe_dim) == ASMIE_ERR_STATE);

    int i8_fidelity_ok = (max_q_err < 0.05f) && (compression >= 3.0);
    int ok = api_guards_ok && unit_norms_ok && i8_fidelity_ok &&
             rrf_mono_ok && bm25_target_ok && det_repeat_ok && zeroize_emb_ok;

    printf("\n[VERIFY] api_guards=%s | unit_norm=%s | i8_err=%.4f | bm25_hit=%s | rrf_mono=%s | det=%s | zeroize=%s -> %s\n",
           api_guards_ok ? "PASS" : "FAIL",
           unit_norms_ok ? "PASS" : "FAIL",
           (double)max_q_err,
           bm25_target_ok ? "PASS" : "FAIL",
           rrf_mono_ok ? "PASS" : "FAIL",
           det_repeat_ok ? "PASS" : "FAIL",
           zeroize_emb_ok ? "PASS" : "FAIL",
           ok ? "ALL LOCAL HYBRID RAG CHECKS PASSED" : "FAILED");

    free(query_q);
    free(doc_q_pool);
    free(query_f32);
    free(doc_f32);
    asmie_ctx_destroy(ctx);
    if (using_synth) free_synth_inmem_model(&synth);
    else asmie_model_free(&model);
    return ok ? 0 : 1;

cleanup_fail:
    free(query_q);
    free(doc_q_pool);
    free(query_f32);
    free(doc_f32);
    asmie_ctx_destroy(ctx);
    if (using_synth) free_synth_inmem_model(&synth);
    else asmie_model_free(&model);
    return 1;
}
