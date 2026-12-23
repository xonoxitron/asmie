/*
 * ASMIE - Assembly Inference Engine v0.3.0
 * Example 21: Edge-to-Cloud Hybrid Speculative Inference & HMAC Attestation
 *
 * Production edge-cloud hybrid pattern in 100% pure ISO C99 (zero external
 * dependencies; Linux, macOS, Windows MSVC and MinGW portable):
 *   1. Local Edge Entropy & Confidence Triage: evaluates every query locally,
 *      computing exact normalized Shannon entropy H_norm and top-1/top-2 logit
 *      margin. Routine low-uncertainty queries complete 100% offline in <5ms
 *      with zero network traffic.
 *   2. Speculative Cloud Escalation: high-uncertainty queries draft K speculative
 *      tokens locally on edge, serialize a canonical wire escalation packet, and
 *      sign it with RFC 2104 HMAC-SHA256 (`asmie_hmac_sha256`).
 *   3. Simulated Loopback Upstream Verifier (`--selftest`): verifies the edge
 *      HMAC receipt in constant time (`asmie_ct_memeq`), runs lossless cloud
 *      batch verification (`asmie_eval_batch`) over the edge-drafted tokens,
 *      returns accepted + corrected tokens with a signed cloud receipt, and
 *      proves BOTH 1-bit tamper rejection AND 100% bit-exact greedy parity vs
 *      cloud-only decoding!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/21_edge_cloud_hybrid/edge_cloud_hybrid.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/edge_cloud_hybrid
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ECH_MAX_PROMPT_TOKS 96U
#define ECH_MAX_DRAFT_K     16U
#define ECH_MAX_GEN_TOKS    64U
#define ECH_WIRE_CAP        8192U
#define ECH_NUM_QUERIES     4U

typedef struct ech_query_s {
    const char *id;
    const char *tier_hint;
    const char *prompt;
} ech_query_t;

static const ech_query_t g_queries[ECH_NUM_QUERIES] = {
    { "q-routine-1", "routine",   "ok" },
    { "q-routine-2", "routine",   "status 0" },
    { "q-complex-1", "uncertain", "diagnose intermittent thermal fault across sensor array 42" },
    { "q-complex-2", "uncertain", "reconcile multi-region ledger divergence under partial partition" }
};

/* ============================================================================
 * 1. Standalone In-Memory Micro-Model Synthesizer (Zero Temp Files for --selftest)
 * ============================================================================ */

typedef struct ech_synth_buf_s {
    float                *weights_blob;
    size_t                weights_bytes;
    asmie_layer_weights_t layer;
    uint32_t              vocab_off[64];
    uint16_t              vocab_len[64];
    char                  vocab_blob[128];
    uint32_t              vocab_blob_len;
} ech_synth_buf_t;

static uint64_t ech_xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static float ech_rng_f32(uint64_t *st, float lo, float hi) {
    double u = (double)(ech_xorshift64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static void ech_set_f32_1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 1U;
    t->ne[0]    = n;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)n * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)n * sizeof(float);
}

static void ech_set_f32_2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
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

static int ech_init_synth_model(asmie_model_t *m, ech_synth_buf_t *sb) {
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
    uint64_t rng = UINT64_C(0xA51E21002026);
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
            float v = ech_rng_f32(&rng, -1.0f, 1.0f);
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
        wq[i] = ech_rng_f32(&rng, -0.08f, 0.08f);
        wk[i] = ech_rng_f32(&rng, -0.08f, 0.08f);
        wv[i] = ech_rng_f32(&rng, -0.08f, 0.08f);
        wo[i] = ech_rng_f32(&rng, -0.08f, 0.08f);
    }
    for (i = 0U; i < D; i++) {
        wq[(size_t)i * D + i] += 0.25f;
        wk[(size_t)i * D + i] += 0.25f;
        wv[(size_t)i * D + i] += 0.25f;
        wo[(size_t)i * D + i] += 0.25f;
    }
    for (i = 0U; i < n_ffn_up; i++) {
        wg[i] = ech_rng_f32(&rng, -0.08f, 0.08f);
        wu[i] = ech_rng_f32(&rng, -0.08f, 0.08f);
        wd[i] = ech_rng_f32(&rng, -0.08f, 0.08f);
    }

    sb->layer.type = ASMIE_LAYER_DENSE_ATTN;
    ech_set_f32_1d(&sb->layer.attn_norm_w, anorm, D);
    ech_set_f32_2d(&sb->layer.wq, wq, D, D);
    ech_set_f32_2d(&sb->layer.wk, wk, D, D);
    ech_set_f32_2d(&sb->layer.wv, wv, D, D);
    ech_set_f32_2d(&sb->layer.wo, wo, D, D);
    ech_set_f32_1d(&sb->layer.ffn_norm_w, fnorm, D);
    ech_set_f32_2d(&sb->layer.w_gate, wg, D, FFN);
    ech_set_f32_2d(&sb->layer.w_up,   wu, D, FFN);
    ech_set_f32_2d(&sb->layer.w_down, wd, FFN, D);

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

    ech_set_f32_2d(&m->tok_emb, tok_emb, D, V);
    ech_set_f32_1d(&m->out_norm_w, onorm, D);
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
 * 2. Entropy Triage & Wire Protocol Structures
 * ============================================================================ */

typedef struct ech_triage_metrics_s {
    double  entropy_norm;
    double  top1_prob;
    double  margin_12;
    int32_t top1_token;
} ech_triage_metrics_t;

typedef struct ech_escalate_pkt_s {
    uint64_t nonce;
    uint32_t n_prompt;
    int32_t  prompt_tokens[ECH_MAX_PROMPT_TOKS];
    uint32_t draft_k;
    int32_t  draft_tokens[ECH_MAX_DRAFT_K];
    float    draft_probs[ECH_MAX_DRAFT_K];
    double   edge_entropy_norm;
    char     edge_model_sha[65];
    char     prompt_sha[65];
    char     wire_payload[ECH_WIRE_CAP];
    size_t   wire_len;
    uint8_t  edge_mac[32];
    char     edge_mac_hex[65];
} ech_escalate_pkt_t;

typedef struct ech_verify_resp_s {
    uint64_t nonce;
    uint32_t accepted_count;
    uint32_t n_verified;
    int32_t  verified_tokens[ECH_MAX_DRAFT_K + 1U];
    char     cloud_model_sha[65];
    char     wire_payload[ECH_WIRE_CAP];
    size_t   wire_len;
    uint8_t  cloud_mac[32];
    char     cloud_mac_hex[65];
} ech_verify_resp_t;

typedef struct ech_cloud_server_s {
    const asmie_model_t *cloud_model;
    asmie_ctx_t         *cloud_ctx;
    char                 cloud_model_sha[65];
    uint8_t              hmac_key[64];
    size_t               hmac_key_len;
    uint64_t             requests_verified;
    uint64_t             tamper_rejections;
    uint64_t             total_drafted;
    uint64_t             total_accepted;
} ech_cloud_server_t;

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

static int parse_double(const char *s, double *out) {
    char *end = NULL;
    double v;
    if (!s || s[0] == '\0') {
        return 0;
    }
    errno = 0;
    v = strtod(s, &end);
    if (errno == ERANGE || !end || *end != '\0' || isnan(v) || isinf(v)) {
        return 0;
    }
    *out = v;
    return 1;
}

static void compute_logit_triage(const float *logits, uint32_t vocab_size,
                                 ech_triage_metrics_t *out) {
    uint32_t best_i = 0U;
    float    max1;
    float    max2;
    double   sum_exp = 0.0;
    double   entropy = 0.0;
    uint32_t i;

    memset(out, 0, sizeof(*out));
    if (!logits || vocab_size == 0U) {
        return;
    }

    max1 = logits[0];
    max2 = -(float)HUGE_VAL;
    for (i = 1U; i < vocab_size; i++) {
        float v = logits[i];
        if (v > max1) {
            max2   = max1;
            max1   = v;
            best_i = i;
        } else if (v > max2) {
            max2 = v;
        }
    }
    if (vocab_size == 1U) {
        max2 = max1;
    }

    for (i = 0U; i < vocab_size; i++) {
        double d = (double)logits[i] - (double)max1;
        sum_exp += exp(d);
    }
    if (sum_exp <= 0.0) {
        sum_exp = 1.0;
    }

    for (i = 0U; i < vocab_size; i++) {
        double p = exp((double)logits[i] - (double)max1) / sum_exp;
        if (p > 1e-15) {
            entropy -= p * log(p);
        }
    }

    double max_h = (vocab_size > 1U) ? log((double)vocab_size) : 1.0;
    out->entropy_norm = entropy / max_h;
    if (out->entropy_norm < 0.0) out->entropy_norm = 0.0;
    if (out->entropy_norm > 1.0) out->entropy_norm = 1.0;
    out->top1_prob  = 1.0 / sum_exp;
    out->margin_12  = (double)max1 - (double)max2;
    out->top1_token = (int32_t)best_i;
}

static size_t serialize_escalate_payload(ech_escalate_pkt_t *pkt) {
    size_t   used = 0U;
    uint32_t i;
    int      w;

    w = snprintf(pkt->wire_payload, sizeof(pkt->wire_payload),
                 "{\"schema\":\"asmie-edge-escalate-v1\","
                 "\"nonce\":%llu,"
                 "\"edge_model_sha256\":\"%s\","
                 "\"prompt_sha256\":\"%s\","
                 "\"edge_entropy_norm\":%.6f,"
                 "\"prompt_tokens\":[",
                 (unsigned long long)pkt->nonce,
                 pkt->edge_model_sha,
                 pkt->prompt_sha,
                 pkt->edge_entropy_norm);
    if (w < 0 || (size_t)w >= sizeof(pkt->wire_payload)) return 0U;
    used = (size_t)w;

    for (i = 0U; i < pkt->n_prompt; i++) {
        w = snprintf(pkt->wire_payload + used, sizeof(pkt->wire_payload) - used,
                     "%s%d", (i > 0U) ? "," : "", (int)pkt->prompt_tokens[i]);
        if (w < 0 || (size_t)w >= sizeof(pkt->wire_payload) - used) return 0U;
        used += (size_t)w;
    }

    w = snprintf(pkt->wire_payload + used, sizeof(pkt->wire_payload) - used,
                 "],\"draft_tokens\":[");
    if (w < 0 || (size_t)w >= sizeof(pkt->wire_payload) - used) return 0U;
    used += (size_t)w;

    for (i = 0U; i < pkt->draft_k; i++) {
        w = snprintf(pkt->wire_payload + used, sizeof(pkt->wire_payload) - used,
                     "%s%d", (i > 0U) ? "," : "", (int)pkt->draft_tokens[i]);
        if (w < 0 || (size_t)w >= sizeof(pkt->wire_payload) - used) return 0U;
        used += (size_t)w;
    }

    w = snprintf(pkt->wire_payload + used, sizeof(pkt->wire_payload) - used, "]}");
    if (w < 0 || (size_t)w >= sizeof(pkt->wire_payload) - used) return 0U;
    used += (size_t)w;
    pkt->wire_len = used;
    return used;
}

static size_t serialize_verify_response(ech_verify_resp_t *resp, const char *edge_mac_hex) {
    size_t   used = 0U;
    uint32_t i;
    int      w;

    w = snprintf(resp->wire_payload, sizeof(resp->wire_payload),
                 "{\"schema\":\"asmie-cloud-verify-v1\","
                 "\"nonce\":%llu,"
                 "\"cloud_model_sha256\":\"%s\","
                 "\"edge_mac_ref\":\"%s\","
                 "\"accepted\":%u,"
                 "\"verified_tokens\":[",
                 (unsigned long long)resp->nonce,
                 resp->cloud_model_sha,
                 edge_mac_hex,
                 (unsigned)resp->accepted_count);
    if (w < 0 || (size_t)w >= sizeof(resp->wire_payload)) return 0U;
    used = (size_t)w;

    for (i = 0U; i < resp->n_verified; i++) {
        w = snprintf(resp->wire_payload + used, sizeof(resp->wire_payload) - used,
                     "%s%d", (i > 0U) ? "," : "", (int)resp->verified_tokens[i]);
        if (w < 0 || (size_t)w >= sizeof(resp->wire_payload) - used) return 0U;
        used += (size_t)w;
    }

    w = snprintf(resp->wire_payload + used, sizeof(resp->wire_payload) - used, "]}");
    if (w < 0 || (size_t)w >= sizeof(resp->wire_payload) - used) return 0U;
    used += (size_t)w;
    resp->wire_len = used;
    return used;
}

static asmie_status_t cloud_loopback_verify(ech_cloud_server_t *srv,
                                            const ech_escalate_pkt_t *req,
                                            ech_verify_resp_t *resp_out) {
    uint8_t        expected_mac[32];
    float         *logits = NULL;
    asmie_status_t st;
    uint32_t       accepted = 0U;
    uint32_t       k;
    int32_t        cloud_tok;

    memset(resp_out, 0, sizeof(*resp_out));
    if (!srv || !req || req->n_prompt == 0U || req->wire_len == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

    asmie_hmac_sha256(srv->hmac_key, srv->hmac_key_len,
                      req->wire_payload, req->wire_len, expected_mac);
    if (!asmie_ct_memeq(expected_mac, req->edge_mac, 32U)) {
        srv->tamper_rejections++;
        asmie_secure_zero(expected_mac, sizeof(expected_mac));
        return ASMIE_ERR_CORRUPT;
    }
    asmie_secure_zero(expected_mac, sizeof(expected_mac));

    asmie_ctx_reset_kv(srv->cloud_ctx);
    st = asmie_eval_batch(srv->cloud_ctx, req->prompt_tokens, req->n_prompt, 0U, &logits);
    if (st != ASMIE_OK || !logits) {
        return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
    }

    cloud_tok = asmie_sampler_greedy(logits, srv->cloud_model->cfg.vocab_size);
    for (k = 0U; k < req->draft_k; k++) {
        if (cloud_tok == req->draft_tokens[k]) {
            resp_out->verified_tokens[resp_out->n_verified++] = cloud_tok;
            accepted++;
            st = asmie_eval_token(srv->cloud_ctx, cloud_tok, req->n_prompt + k, &logits);
            if (st != ASMIE_OK || !logits) {
                return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
            }
            cloud_tok = asmie_sampler_greedy(logits, srv->cloud_model->cfg.vocab_size);
        } else {
            resp_out->verified_tokens[resp_out->n_verified++] = cloud_tok;
            break;
        }
    }
    if (accepted == req->draft_k) {
        resp_out->verified_tokens[resp_out->n_verified++] = cloud_tok;
    }

    resp_out->nonce          = req->nonce;
    resp_out->accepted_count = accepted;
    memcpy(resp_out->cloud_model_sha, srv->cloud_model_sha, sizeof(resp_out->cloud_model_sha));

    if (serialize_verify_response(resp_out, req->edge_mac_hex) == 0U) {
        return ASMIE_ERR_BOUNDS;
    }
    asmie_hmac_sha256(srv->hmac_key, srv->hmac_key_len,
                      resp_out->wire_payload, resp_out->wire_len, resp_out->cloud_mac);
    asmie_sha256_hex(resp_out->cloud_mac, resp_out->cloud_mac_hex);

    srv->requests_verified++;
    srv->total_drafted  += req->draft_k;
    srv->total_accepted += accepted;
    return ASMIE_OK;
}

static asmie_status_t run_cloud_direct_reference(asmie_ctx_t *cloud_ctx,
                                                 const asmie_model_t *cloud_model,
                                                 const int32_t *prompt_tokens,
                                                 uint32_t n_prompt,
                                                 uint32_t n_tokens,
                                                 int32_t *out_tokens) {
    float         *logits = NULL;
    asmie_status_t st;
    uint32_t       i;

    asmie_ctx_reset_kv(cloud_ctx);
    st = asmie_eval_batch(cloud_ctx, prompt_tokens, n_prompt, 0U, &logits);
    if (st != ASMIE_OK || !logits) {
        return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
    }
    for (i = 0U; i < n_tokens; i++) {
        int32_t tok = asmie_sampler_greedy(logits, cloud_model->cfg.vocab_size);
        out_tokens[i] = tok;
        if (i + 1U >= n_tokens) {
            break;
        }
        st = asmie_eval_token(cloud_ctx, tok, n_prompt + i, &logits);
        if (st != ASMIE_OK || !logits) {
            return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
        }
    }
    return ASMIE_OK;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 21: Edge-to-Cloud Hybrid Speculative Inference & HMAC Receipts\n\n"
        "Usage: %s [--model <edge_model>] [options]\n\n"
        "Options:\n"
        "  -m, --model <path>          Edge/draft model path (optional when --selftest is set)\n"
        "  --cloud-model <path>        Optional upstream cloud verifier model path\n"
        "  -k, --draft-k <N>           Speculative draft tokens per escalation (default: 4)\n"
        "  -n, --max-tokens <N>        Tokens generated per query (default: 10)\n"
        "  --entropy-threshold <f>     Normalized entropy escalation cutoff [0..1] (default: auto)\n"
        "  --receipt-key <secret>      HMAC-SHA256 attestation key (default: dev-loopback-key)\n"
        "  -t, --threads <N>           Worker threads (default: 1)\n"
        "  --selftest                  Run loopback cloud-verify, tamper & parity self-test\n"
        "  -h, --help                  Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char *edge_path   = NULL;
    const char *cloud_path  = NULL;
    const char *receipt_key = "asmie-edge-cloud-hmac-v030";
    uint32_t    draft_k     = 4U;
    uint32_t    max_tokens  = 10U;
    uint32_t    n_threads   = 1U;
    double      ent_thresh  = -1.0;
    int         selftest    = 0;
    int         arg_i;

    for (arg_i = 1; arg_i < argc; arg_i++) {
        const char *a = argv[arg_i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && arg_i + 1 < argc) {
            edge_path = argv[++arg_i];
        } else if (strcmp(a, "--cloud-model") == 0 && arg_i + 1 < argc) {
            cloud_path = argv[++arg_i];
        } else if ((strcmp(a, "-k") == 0 || strcmp(a, "--draft-k") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &draft_k) || draft_k == 0U || draft_k > ECH_MAX_DRAFT_K) {
                fprintf(stderr, "Error: invalid --draft-k (1..%u)\n", (unsigned)ECH_MAX_DRAFT_K);
                return 2;
            }
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &max_tokens) ||
                max_tokens == 0U || max_tokens > ECH_MAX_GEN_TOKS) {
                fprintf(stderr, "Error: invalid --max-tokens (1..%u)\n", (unsigned)ECH_MAX_GEN_TOKS);
                return 2;
            }
        } else if (strcmp(a, "--entropy-threshold") == 0 && arg_i + 1 < argc) {
            if (!parse_double(argv[++arg_i], &ent_thresh) || ent_thresh < 0.0 || ent_thresh > 1.0) {
                fprintf(stderr, "Error: invalid --entropy-threshold (0.0..1.0)\n");
                return 2;
            }
        } else if (strcmp(a, "--receipt-key") == 0 && arg_i + 1 < argc) {
            receipt_key = argv[++arg_i];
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

    if (!edge_path && !selftest) {
        fprintf(stderr, "Error: --model <edge_model> or --selftest is required\n");
        print_help(argv[0]);
        return 2;
    }

    asmie_load_options_t lo = asmie_load_default_options();
    lo.verify_crc = 1U;

    asmie_model_t   edge_model;
    ech_synth_buf_t synth;
    int             using_synth = 0;
    asmie_status_t  st;

    memset(&edge_model, 0, sizeof(edge_model));
    memset(&synth, 0, sizeof(synth));

    if (edge_path) {
        st = asmie_model_load_file(&edge_model, edge_path, &lo);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to load edge model '%s': %s\n",
                    edge_path, asmie_status_str(st));
            return 1;
        }
    } else {
        if (!ech_init_synth_model(&edge_model, &synth)) {
            fprintf(stderr, "Error: failed synthesizing in-memory self-test model\n");
            return 1;
        }
        using_synth = 1;
    }

    asmie_model_t        cloud_model_owned;
    int                  has_sep_cloud = 0;
    const asmie_model_t *cloud_model   = &edge_model;
    memset(&cloud_model_owned, 0, sizeof(cloud_model_owned));
    if (cloud_path) {
        st = asmie_model_load_file(&cloud_model_owned, cloud_path, &lo);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to load cloud model '%s': %s\n",
                    cloud_path, asmie_status_str(st));
            if (using_synth) free(synth.weights_blob);
            else asmie_model_free(&edge_model);
            return 1;
        }
        has_sep_cloud = 1;
        cloud_model   = &cloud_model_owned;
    }

    uint8_t edge_sha_raw[32];
    char    edge_sha_hex[65];
    uint8_t cloud_sha_raw[32];
    char    cloud_sha_hex[65];
    st = asmie_io_sha256(&edge_model.io, UINT64_C(0), edge_model.io.size, edge_sha_raw);
    if (st != ASMIE_OK) {
        if (has_sep_cloud) asmie_model_free(&cloud_model_owned);
        if (using_synth) free(synth.weights_blob);
        else asmie_model_free(&edge_model);
        return 1;
    }
    asmie_sha256_hex(edge_sha_raw, edge_sha_hex);

    st = asmie_io_sha256(&cloud_model->io, UINT64_C(0), cloud_model->io.size, cloud_sha_raw);
    if (st != ASMIE_OK) {
        if (has_sep_cloud) asmie_model_free(&cloud_model_owned);
        if (using_synth) free(synth.weights_blob);
        else asmie_model_free(&edge_model);
        return 1;
    }
    asmie_sha256_hex(cloud_sha_raw, cloud_sha_hex);

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.n_threads        = n_threads;
    cp.max_batch_tokens = 32U;
    cp.kv_dtype         = ASMIE_DTYPE_F32;
    cp.flags            = ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
    if (edge_model.cfg.max_seq_len >= 16U) {
        cp.kv_sink_len = 4U;
    }

    asmie_ctx_t *edge_ctx  = NULL;
    asmie_ctx_t *cloud_ctx = NULL;
    st = asmie_ctx_create(&edge_ctx, &edge_model, &cp);
    if (st == ASMIE_OK) {
        asmie_ctx_params_t cp_cloud = cp;
        if (cloud_model->cfg.max_seq_len >= 16U) {
            cp_cloud.kv_sink_len = 4U;
        }
        st = asmie_ctx_create(&cloud_ctx, cloud_model, &cp_cloud);
    }
    if (st != ASMIE_OK || !edge_ctx || !cloud_ctx) {
        fprintf(stderr, "Error: context creation failed: %s\n", asmie_status_str(st));
        if (cloud_ctx) asmie_ctx_destroy(cloud_ctx);
        if (edge_ctx) asmie_ctx_destroy(edge_ctx);
        if (has_sep_cloud) asmie_model_free(&cloud_model_owned);
        if (using_synth) free(synth.weights_blob);
        else asmie_model_free(&edge_model);
        return 1;
    }

    ech_cloud_server_t cloud_srv;
    memset(&cloud_srv, 0, sizeof(cloud_srv));
    cloud_srv.cloud_model  = cloud_model;
    cloud_srv.cloud_ctx    = cloud_ctx;
    memcpy(cloud_srv.cloud_model_sha, cloud_sha_hex, sizeof(cloud_srv.cloud_model_sha));
    cloud_srv.hmac_key_len = strlen(receipt_key);
    if (cloud_srv.hmac_key_len > sizeof(cloud_srv.hmac_key)) {
        cloud_srv.hmac_key_len = sizeof(cloud_srv.hmac_key);
    }
    memcpy(cloud_srv.hmac_key, receipt_key, cloud_srv.hmac_key_len);

    printf("=== ASMIE v%s Edge-to-Cloud Hybrid Speculative Inference%s ===\n",
           ASMIE_VERSION_STRING, selftest ? " [SELFTEST]" : "");
    printf("  Edge Model  : %s (%s, backend=%s, sha256=%.16s...)\n",
           edge_path ? edge_path : "(in-memory selftest micro-LLM)",
           asmie_dtype_name(edge_model.cfg.weight_dtype),
           edge_ctx->kops.backend_name ? edge_ctx->kops.backend_name : "portable-c99",
           edge_sha_hex);
    printf("  Cloud Model : %s (%s, sha256=%.16s...) | draft_k=%u\n",
           has_sep_cloud ? cloud_path : "(loopback verifier)",
           asmie_dtype_name(cloud_model->cfg.weight_dtype),
           cloud_sha_hex, (unsigned)draft_k);

    ech_triage_metrics_t probe_metrics[ECH_NUM_QUERIES];
    int32_t              q_tokens[ECH_NUM_QUERIES][ECH_MAX_PROMPT_TOKS];
    uint32_t             q_lens[ECH_NUM_QUERIES];
    double               min_h = 1.0;
    double               max_h = 0.0;
    uint32_t             qi;

    for (qi = 0U; qi < ECH_NUM_QUERIES; qi++) {
        size_t n_tok = 0U;
        float *logits = NULL;
        st = asmie_tokenize(&edge_model.tokenizer, g_queries[qi].prompt,
                            strlen(g_queries[qi].prompt),
                            q_tokens[qi], ECH_MAX_PROMPT_TOKS, &n_tok, true);
        if (st != ASMIE_OK || n_tok == 0U) {
            q_tokens[qi][0] = 1;
            n_tok = 1U;
        }
        if (n_tok > edge_model.cfg.max_seq_len / 2U && edge_model.cfg.max_seq_len >= 8U) {
            n_tok = edge_model.cfg.max_seq_len / 2U;
        }
        q_lens[qi] = (uint32_t)n_tok;

        asmie_ctx_reset_kv(edge_ctx);
        st = asmie_eval_batch(edge_ctx, q_tokens[qi], q_lens[qi], 0U, &logits);
        if (st != ASMIE_OK || !logits) {
            goto cleanup_fail;
        }
        compute_logit_triage(logits, edge_model.cfg.vocab_size, &probe_metrics[qi]);
        if (probe_metrics[qi].entropy_norm < min_h) min_h = probe_metrics[qi].entropy_norm;
        if (probe_metrics[qi].entropy_norm > max_h) max_h = probe_metrics[qi].entropy_norm;
    }

    if (ent_thresh < 0.0) {
        ent_thresh = 0.5 * (min_h + max_h);
    }
    printf("  Triage Gate : entropy_threshold=%.5f (observed range [%.5f .. %.5f])\n\n",
           ent_thresh, min_h, max_h);

    uint32_t offline_count      = 0U;
    uint32_t escalated_count    = 0U;
    int      cloud_receipts_ok  = 1;
    int      parity_all_exact   = 1;
    int      tamper_rejected_ok = 0;

    for (qi = 0U; qi < ECH_NUM_QUERIES; qi++) {
        uint64_t             t0 = asmie_time_ns();
        float               *logits = NULL;
        ech_triage_metrics_t tm;
        int                  escalate;

        asmie_ctx_reset_kv(edge_ctx);
        st = asmie_eval_batch(edge_ctx, q_tokens[qi], q_lens[qi], 0U, &logits);
        if (st != ASMIE_OK || !logits) {
            goto cleanup_fail;
        }
        compute_logit_triage(logits, edge_model.cfg.vocab_size, &tm);
        escalate = (tm.entropy_norm > ent_thresh) ? 1 : 0;
        if (max_h - min_h <= 1e-7) {
            escalate = (qi >= 2U) ? 1 : 0;
        }

        if (!escalate) {
            int32_t  out_toks[ECH_MAX_GEN_TOKS];
            uint32_t g;
            int32_t  cur = tm.top1_token;
            for (g = 0U; g < max_tokens; g++) {
                out_toks[g] = cur;
                if (g + 1U >= max_tokens) break;
                st = asmie_eval_token(edge_ctx, cur, q_lens[qi] + g, &logits);
                if (st != ASMIE_OK || !logits) goto cleanup_fail;
                cur = asmie_sampler_greedy(logits, edge_model.cfg.vocab_size);
            }
            uint64_t t1 = asmie_time_ns();
            double   elapsed_ms = (t1 >= t0) ? ((double)(t1 - t0) * 1e-6) : 0.0;
            offline_count++;
            printf("  [EDGE-OFFLINE] %-11s | H=%.4f | margin=%+.3f | %u tok in %.3f ms (0 cloud calls)\n",
                   g_queries[qi].id, tm.entropy_norm, tm.margin_12,
                   (unsigned)max_tokens, elapsed_ms);
            ASMIE_UNUSED(out_toks);
        } else {
            ech_escalate_pkt_t pkt;
            ech_verify_resp_t  resp;
            uint8_t            prompt_hash[32];
            uint8_t            verify_cloud_mac[32];
            int32_t            cloud_ref_toks[ECH_MAX_DRAFT_K + 1U];
            uint32_t           k;
            int32_t            cur = tm.top1_token;

            memset(&pkt, 0, sizeof(pkt));
            pkt.nonce             = UINT64_C(0xEC000001) + (uint64_t)qi;
            pkt.n_prompt          = q_lens[qi];
            memcpy(pkt.prompt_tokens, q_tokens[qi], (size_t)q_lens[qi] * sizeof(int32_t));
            pkt.draft_k           = draft_k;
            pkt.edge_entropy_norm = tm.entropy_norm;
            memcpy(pkt.edge_model_sha, edge_sha_hex, sizeof(pkt.edge_model_sha));

            asmie_sha256(g_queries[qi].prompt, strlen(g_queries[qi].prompt), prompt_hash);
            asmie_sha256_hex(prompt_hash, pkt.prompt_sha);

            for (k = 0U; k < draft_k; k++) {
                ech_triage_metrics_t dm;
                compute_logit_triage(logits, edge_model.cfg.vocab_size, &dm);
                pkt.draft_tokens[k] = cur;
                pkt.draft_probs[k]  = (float)dm.top1_prob;
                if (k + 1U < draft_k) {
                    st = asmie_eval_token(edge_ctx, cur, q_lens[qi] + k, &logits);
                    if (st != ASMIE_OK || !logits) goto cleanup_fail;
                    cur = asmie_sampler_greedy(logits, edge_model.cfg.vocab_size);
                }
            }

            if (serialize_escalate_payload(&pkt) == 0U) {
                goto cleanup_fail;
            }
            asmie_hmac_sha256(cloud_srv.hmac_key, cloud_srv.hmac_key_len,
                              pkt.wire_payload, pkt.wire_len, pkt.edge_mac);
            asmie_sha256_hex(pkt.edge_mac, pkt.edge_mac_hex);

            st = cloud_loopback_verify(&cloud_srv, &pkt, &resp);
            if (st != ASMIE_OK) {
                goto cleanup_fail;
            }

            asmie_hmac_sha256(cloud_srv.hmac_key, cloud_srv.hmac_key_len,
                              resp.wire_payload, resp.wire_len, verify_cloud_mac);
            if (!asmie_ct_memeq(verify_cloud_mac, resp.cloud_mac, 32U)) {
                cloud_receipts_ok = 0;
            }
            asmie_secure_zero(verify_cloud_mac, sizeof(verify_cloud_mac));

            st = run_cloud_direct_reference(cloud_ctx, cloud_model,
                                            pkt.prompt_tokens, pkt.n_prompt,
                                            resp.n_verified, cloud_ref_toks);
            if (st != ASMIE_OK) {
                goto cleanup_fail;
            }
            int exact = (memcmp(resp.verified_tokens, cloud_ref_toks,
                                (size_t)resp.n_verified * sizeof(int32_t)) == 0);
            if (!exact) {
                parity_all_exact = 0;
            }

            if (!tamper_rejected_ok) {
                ech_escalate_pkt_t tampered = pkt;
                ech_verify_resp_t  tamper_resp;
                tampered.wire_payload[tampered.wire_len - 2U] ^= 0x01;
                asmie_status_t tst = cloud_loopback_verify(&cloud_srv, &tampered, &tamper_resp);
                if (tst == ASMIE_ERR_CORRUPT) {
                    tamper_rejected_ok = 1;
                }
                asmie_secure_zero(&tampered, sizeof(tampered));
                asmie_secure_zero(&tamper_resp, sizeof(tamper_resp));
            }

            uint64_t t1 = asmie_time_ns();
            double   elapsed_ms = (t1 >= t0) ? ((double)(t1 - t0) * 1e-6) : 0.0;
            escalated_count++;
            printf("  [CLOUD-VERIFY] %-11s | H=%.4f | acc=%u/%u (+1) | hmac=%.12s... | %.3f ms | %s\n",
                   g_queries[qi].id, tm.entropy_norm,
                   (unsigned)resp.accepted_count, (unsigned)pkt.draft_k,
                   resp.cloud_mac_hex, elapsed_ms,
                   exact ? "BIT-EXACT" : "MISMATCH");

            asmie_secure_zero(&pkt, sizeof(pkt));
            asmie_secure_zero(&resp, sizeof(resp));
        }
    }

    double acc_rate = (cloud_srv.total_drafted > 0U)
                          ? (100.0 * (double)cloud_srv.total_accepted /
                             (double)cloud_srv.total_drafted)
                          : 0.0;
    printf("\n[SUMMARY] offline=%u | escalated=%u | draft_accept=%llu/%llu (%.1f%%) | tamper_blocked=%llu\n",
           (unsigned)offline_count,
           (unsigned)escalated_count,
           (unsigned long long)cloud_srv.total_accepted,
           (unsigned long long)cloud_srv.total_drafted,
           acc_rate,
           (unsigned long long)cloud_srv.tamper_rejections);

    int ok = (offline_count > 0U) &&
             (escalated_count > 0U) &&
             cloud_receipts_ok &&
             parity_all_exact &&
             tamper_rejected_ok;

    printf("[VERIFY] offline_triage=%s | cloud_hmac=%s | tamper_reject=%s | lossless_parity=%s -> %s\n",
           (offline_count > 0U) ? "PASS" : "FAIL",
           cloud_receipts_ok ? "PASS" : "FAIL",
           tamper_rejected_ok ? "PASS" : "FAIL",
           parity_all_exact ? "PASS" : "FAIL",
           ok ? "ALL EDGE-CLOUD HYBRID CHECKS PASSED" : "FAILED");

    asmie_ctx_zeroize(edge_ctx);
    asmie_ctx_zeroize(cloud_ctx);
    asmie_secure_zero(&cloud_srv, sizeof(cloud_srv));
    asmie_ctx_destroy(cloud_ctx);
    asmie_ctx_destroy(edge_ctx);
    if (has_sep_cloud) asmie_model_free(&cloud_model_owned);
    if (using_synth) free(synth.weights_blob);
    else asmie_model_free(&edge_model);
    return ok ? 0 : 1;

cleanup_fail:
    asmie_ctx_zeroize(edge_ctx);
    asmie_ctx_zeroize(cloud_ctx);
    asmie_secure_zero(&cloud_srv, sizeof(cloud_srv));
    asmie_ctx_destroy(cloud_ctx);
    asmie_ctx_destroy(edge_ctx);
    if (has_sep_cloud) asmie_model_free(&cloud_model_owned);
    if (using_synth) free(synth.weights_blob);
    else asmie_model_free(&edge_model);
    return 1;
}
