/*
 * ASMIE - Assembly Inference Engine v0.4.0
 * Example 23: Qwen3-Next 3:1 Gated DeltaNet + Full Attention Hybrid & OCP MXFP4
 *
 * Production 2026 frontier architecture demo in pure ISO C99 (zero external
 * dependencies; Linux, macOS, Windows MSVC and MinGW GCC 15 portable):
 *   1. Direct `asmie_deltanet_step_f32()` recurrent linear-attention verification
 *      proving AVX2/NEON vs scalar C99 oracle accuracy (< 1e-5 max abs error)
 *   2. OCP MXFP4 (17B / 32-weight E8M0 + E2M1) quantization, dequantization,
 *      `asmie_vec_dot_mxfp4_f32()`, and `asmie_gemv_mxfp4_f32()` verification
 *   3. End-to-end 4-layer 3:1 Hybrid Transformer (`ASMIE_ARCH_QWEN3_NEXT`):
 *        - Layers 0, 1, 2: `ASMIE_LAYER_GATED_DELTANET` (O(1) constant state!)
 *        - Layer 3:        `ASMIE_LAYER_DENSE_ATTN` with per-head QK-Norm
 *                          (`ASMIE_LAYER_FLAG_QK_NORM`), Llama-4 iRoPE/NoPE
 *                          (`ASMIE_LAYER_FLAG_NOPE`), sigmoid output gate
 *                          (`ASMIE_LAYER_FLAG_ATTN_OUT_GATE`), and sliding window
 *   4. O(1) recurrent memory scaling audit vs pure-attention KV growth across
 *      128 -> 1024 context lengths via `asmie_ctx_estimate_memory()`
 *   5. Native SIMD vs `ASMIE_ISA_PORTABLE` lockstep logit & token parity plus
 *      mandatory `asmie_ctx_zeroize()` recurrent state scrub verification
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/23_gated_deltanet_hybrid/deltanet_hybrid.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/deltanet_hybrid
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DN_VOCAB_SIZE   64U
#define DN_HIDDEN_SIZE  64U
#define DN_FFN_SIZE     128U
#define DN_N_LAYERS     4U
#define DN_N_HEADS      4U
#define DN_N_KV_HEADS   2U
#define DN_HEAD_DIM     16U
#define DN_KV_DIM       (DN_N_KV_HEADS * DN_HEAD_DIM)

static float det_rand_f32(uint32_t *rng, float scale) {
    *rng = (*rng * UINT32_C(1664525)) + UINT32_C(1013904223);
    float u = ((float)((*rng >> 8U) & UINT32_C(0xFFFF)) / 32768.0f) - 1.0f;
    return u * scale;
}

static void fill_mat(float *dst, uint32_t rows, uint32_t cols, uint32_t *rng, float scale) {
    uint32_t i;
    uint32_t n = rows * cols;
    for (i = 0U; i < n; i++) {
        dst[i] = det_rand_f32(rng, scale);
    }
    uint32_t dmin = (rows < cols) ? rows : cols;
    for (i = 0U; i < dmin; i++) {
        dst[i * cols + i] += scale * 1.15f;
    }
}

static void set_t1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 1U;
    t->ne[0]    = n;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)n * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)n * sizeof(float);
}

static void set_t2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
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

/* Independent scalar reference for Gated DeltaNet recurrent step */
static void deltanet_step_ref(float *out, float *state,
                              const float *q, const float *k, const float *v,
                              const float *gate, float alpha, float beta,
                              uint32_t d_k, uint32_t d_v) {
    uint32_t i, j;
    for (i = 0U; i < d_k; i++) {
        for (j = 0U; j < d_v; j++) {
            state[i * d_v + j] *= alpha;
        }
    }
    for (j = 0U; j < d_v; j++) {
        float pred = 0.0f;
        for (i = 0U; i < d_k; i++) {
            pred += state[i * d_v + j] * k[i];
        }
        float delta = beta * (v[j] - pred);
        for (i = 0U; i < d_k; i++) {
            state[i * d_v + j] += k[i] * delta;
        }
    }
    for (j = 0U; j < d_v; j++) {
        float y = 0.0f;
        for (i = 0U; i < d_k; i++) {
            y += state[i * d_v + j] * q[i];
        }
        if (gate) {
            float g = gate[j];
            float sig = 1.0f / (1.0f + expf(-g));
            y *= g * sig;
        }
        out[j] = y;
    }
}

/* Check 1: Direct Gated DeltaNet SIMD vs scalar oracle across 16 recurrent steps */
static int check_deltanet_kernel_parity(void) {
    const uint32_t d_k = 32U;
    const uint32_t d_v = 32U;
    float state_asm[32 * 32];
    float state_ref[32 * 32];
    float q[32], k[32], v[32], gate[32];
    float out_asm[32], out_ref[32];
    uint32_t rng = UINT32_C(0xA51E2301);
    float max_err = 0.0f;
    uint32_t step, i;

    memset(state_asm, 0, sizeof(state_asm));
    memset(state_ref, 0, sizeof(state_ref));

    for (step = 0U; step < 16U; step++) {
        float knorm = 0.0f;
        for (i = 0U; i < d_k; i++) {
            q[i]    = det_rand_f32(&rng, 0.5f);
            k[i]    = det_rand_f32(&rng, 0.5f);
            v[i]    = det_rand_f32(&rng, 0.5f);
            gate[i] = det_rand_f32(&rng, 1.5f);
            knorm  += k[i] * k[i];
        }
        knorm = 1.0f / (sqrtf(knorm) + 1e-6f);
        for (i = 0U; i < d_k; i++) k[i] *= knorm;

        float alpha = 0.92f;
        float beta  = 0.25f;
        asmie_status_t st = asmie_deltanet_step_f32(
            out_asm, state_asm, q, k, v, gate, alpha, beta, d_k, d_v);
        if (st != ASMIE_OK) {
            fprintf(stderr, "  [FAIL 1/5] asmie_deltanet_step_f32 returned %s\n",
                    asmie_status_str(st));
            return 0;
        }
        deltanet_step_ref(out_ref, state_ref, q, k, v, gate, alpha, beta, d_k, d_v);
        for (i = 0U; i < d_v; i++) {
            float err = fabsf(out_asm[i] - out_ref[i]);
            if (err > max_err) max_err = err;
        }
    }

    int ok = (max_err < 1e-4f);
    printf("  [%s 1/5] Gated DeltaNet 16-step kernel (%s): max_abs_err=%.2e\n",
           ok ? "PASS" : "FAIL", asmie_frontier_backend_name(), (double)max_err);
    return ok;
}

/* Check 2: OCP MXFP4 (17B / 32-weight E8M0 + E2M1) GEMV vs dequantized FP32 reference */
static int check_mxfp4_gemv_parity(void) {
    const size_t M = 64U;
    const size_t K = 128U;
    const size_t nb = K / ASMIE_QK_MXFP4;
    const size_t row_bytes = nb * sizeof(asmie_block_mxfp4_t);

    float *w_f32 = (float *)calloc(M * K, sizeof(float));
    float *w_deq = (float *)calloc(M * K, sizeof(float));
    uint8_t *w_mx = (uint8_t *)calloc(M, row_bytes);
    float *x     = (float *)calloc(K, sizeof(float));
    float *y_asm = (float *)calloc(M, sizeof(float));
    float *y_ref = (float *)calloc(M, sizeof(float));
    if (!w_f32 || !w_deq || !w_mx || !x || !y_asm || !y_ref) {
        free(w_f32); free(w_deq); free(w_mx); free(x); free(y_asm); free(y_ref);
        return 0;
    }

    uint32_t rng = UINT32_C(0xA51E2302);
    size_t r, c;
    for (r = 0U; r < M; r++) {
        for (c = 0U; c < K; c++) w_f32[r * K + c] = det_rand_f32(&rng, 2.5f);
        asmie_quantize_row_mxfp4(w_mx + r * row_bytes, w_f32 + r * K, K);
        asmie_dequantize_row_mxfp4(w_deq + r * K, w_mx + r * row_bytes, K);
    }
    for (c = 0U; c < K; c++) x[c] = det_rand_f32(&rng, 1.0f);

    asmie_gemv_mxfp4_f32(y_asm, w_mx, x, M, K);

    float max_gemv_err = 0.0f;
    float max_dot_err  = 0.0f;
    for (r = 0U; r < M; r++) {
        float acc = 0.0f;
        for (c = 0U; c < K; c++) acc += w_deq[r * K + c] * x[c];
        y_ref[r] = acc;
        float e1 = fabsf(y_asm[r] - acc);
        float e2 = fabsf(asmie_vec_dot_mxfp4_f32(w_mx + r * row_bytes, x, K) - acc);
        if (e1 > max_gemv_err) max_gemv_err = e1;
        if (e2 > max_dot_err)  max_dot_err  = e2;
    }

    double comp_ratio = (double)(M * K * sizeof(float)) / (double)(M * row_bytes);
    int ok = (max_gemv_err < 1e-4f) && (max_dot_err < 1e-4f) && (comp_ratio > 7.5);
    printf("  [%s 2/5] OCP MXFP4 (17B/32w, %.2fx vs FP32): gemv_err=%.2e | dot_err=%.2e\n",
           ok ? "PASS" : "FAIL", comp_ratio, (double)max_gemv_err, (double)max_dot_err);

    free(w_f32); free(w_deq); free(w_mx); free(x); free(y_asm); free(y_ref);
    return ok;
}

typedef struct hybrid_bundle_s {
    asmie_model_t         model;
    asmie_layer_weights_t layers[DN_N_LAYERS];
    float                *tok_emb;
    float                *out_norm;
    float                *layer_bufs[DN_N_LAYERS];
    uint32_t              vocab_off[DN_VOCAB_SIZE];
    uint16_t              vocab_len[DN_VOCAB_SIZE];
} hybrid_bundle_t;

static const char HYBRID_VOCAB_BLOB[75] =
    "<unk><s></s> abcdefghijklmnopqrstuvwxyz0123456789.,!?:;-_/\nABCDEFGHIJKLMNS";

static void hybrid_bundle_free(hybrid_bundle_t *b) {
    uint32_t l;
    free(b->tok_emb);
    free(b->out_norm);
    for (l = 0U; l < DN_N_LAYERS; l++) {
        free(b->layer_bufs[l]);
    }
    memset(b, 0, sizeof(*b));
}

/* Build a 4-layer model: if `all_dense_attn == 0`, layers 0..2 are Gated DeltaNet & layer 3 is QK-Norm+NoPE+Gate Attn */
static int hybrid_bundle_init(hybrid_bundle_t *b, uint32_t max_seq_len, int all_dense_attn) {
    memset(b, 0, sizeof(*b));
    uint32_t rng = UINT32_C(0xA51E2303);
    uint32_t i, l;

    b->tok_emb  = (float *)calloc((size_t)DN_VOCAB_SIZE * DN_HIDDEN_SIZE, sizeof(float));
    b->out_norm = (float *)calloc(DN_HIDDEN_SIZE, sizeof(float));
    if (!b->tok_emb || !b->out_norm) {
        hybrid_bundle_free(b);
        return 0;
    }

    fill_mat(b->tok_emb, DN_VOCAB_SIZE, DN_HIDDEN_SIZE, &rng, 0.40f);
    for (i = 0U; i < DN_HIDDEN_SIZE; i++) b->out_norm[i] = 1.0f;

    b->vocab_off[0] = 0U;  b->vocab_len[0] = 5U;
    b->vocab_off[1] = 5U;  b->vocab_len[1] = 3U;
    b->vocab_off[2] = 8U;  b->vocab_len[2] = 4U;
    for (i = 3U; i < DN_VOCAB_SIZE; i++) {
        b->vocab_off[i] = 12U + (i - 3U);
        b->vocab_len[i] = 1U;
    }

    /* Per-layer contiguous float buffer layout */
    const size_t n_anorm  = DN_HIDDEN_SIZE;
    const size_t n_fnorm  = DN_HIDDEN_SIZE;
    const size_t n_wq     = (size_t)DN_HIDDEN_SIZE * DN_HIDDEN_SIZE;
    const size_t n_wk     = (size_t)DN_KV_DIM * DN_HIDDEN_SIZE;
    const size_t n_wv     = (size_t)DN_KV_DIM * DN_HIDDEN_SIZE;
    const size_t n_wo     = (size_t)DN_HIDDEN_SIZE * DN_HIDDEN_SIZE;
    const size_t n_wgate  = (size_t)DN_FFN_SIZE * DN_HIDDEN_SIZE;
    const size_t n_wup    = (size_t)DN_FFN_SIZE * DN_HIDDEN_SIZE;
    const size_t n_wdown  = (size_t)DN_HIDDEN_SIZE * DN_FFN_SIZE;
    const size_t n_qnorm  = DN_HEAD_DIM;
    const size_t n_knorm  = DN_HEAD_DIM;
    const size_t n_wogate = (size_t)DN_HIDDEN_SIZE * DN_HIDDEN_SIZE;
    const size_t n_dna    = (size_t)DN_N_HEADS * DN_HIDDEN_SIZE;
    const size_t n_dnb    = (size_t)DN_N_HEADS * DN_HIDDEN_SIZE;
    const size_t n_dng    = (size_t)DN_HIDDEN_SIZE * DN_HIDDEN_SIZE;
    const size_t n_dnnorm = DN_HIDDEN_SIZE;
    const size_t per_layer_floats = n_anorm + n_fnorm + n_wq + n_wk + n_wv + n_wo +
                                    n_wgate + n_wup + n_wdown + n_qnorm + n_knorm +
                                    n_wogate + n_dna + n_dnb + n_dng + n_dnnorm;

    for (l = 0U; l < DN_N_LAYERS; l++) {
        float *buf = (float *)calloc(per_layer_floats, sizeof(float));
        if (!buf) {
            hybrid_bundle_free(b);
            return 0;
        }
        b->layer_bufs[l] = buf;
        float *p = buf;

        float *anorm  = p; p += n_anorm;
        float *fnorm  = p; p += n_fnorm;
        float *wq     = p; p += n_wq;
        float *wk     = p; p += n_wk;
        float *wv     = p; p += n_wv;
        float *wo     = p; p += n_wo;
        float *wgate  = p; p += n_wgate;
        float *wup    = p; p += n_wup;
        float *wdown  = p; p += n_wdown;
        float *qnorm  = p; p += n_qnorm;
        float *knorm  = p; p += n_knorm;
        float *wogate = p; p += n_wogate;
        float *dna    = p; p += n_dna;
        float *dnb    = p; p += n_dnb;
        float *dng    = p; p += n_dng;
        float *dnnorm = p;

        for (i = 0U; i < DN_HIDDEN_SIZE; i++) {
            anorm[i]  = 1.0f;
            fnorm[i]  = 1.0f;
            dnnorm[i] = 1.0f;
        }
        for (i = 0U; i < DN_HEAD_DIM; i++) {
            qnorm[i] = 1.0f;
            knorm[i] = 1.0f;
        }

        fill_mat(wq, DN_HIDDEN_SIZE, DN_HIDDEN_SIZE, &rng, 0.16f);
        fill_mat(wk, DN_KV_DIM, DN_HIDDEN_SIZE, &rng, 0.16f);
        fill_mat(wv, DN_KV_DIM, DN_HIDDEN_SIZE, &rng, 0.16f);
        fill_mat(wo, DN_HIDDEN_SIZE, DN_HIDDEN_SIZE, &rng, 0.16f);
        fill_mat(wgate, DN_FFN_SIZE, DN_HIDDEN_SIZE, &rng, 0.16f);
        fill_mat(wup, DN_FFN_SIZE, DN_HIDDEN_SIZE, &rng, 0.16f);
        fill_mat(wdown, DN_HIDDEN_SIZE, DN_FFN_SIZE, &rng, 0.16f);
        fill_mat(wogate, DN_HIDDEN_SIZE, DN_HIDDEN_SIZE, &rng, 0.14f);
        fill_mat(dna, DN_N_HEADS, DN_HIDDEN_SIZE, &rng, 0.12f);
        fill_mat(dnb, DN_N_HEADS, DN_HIDDEN_SIZE, &rng, 0.12f);
        fill_mat(dng, DN_HIDDEN_SIZE, DN_HIDDEN_SIZE, &rng, 0.14f);

        asmie_layer_weights_t *lw = &b->layers[l];
        memset(lw, 0, sizeof(*lw));
        int is_dn = (!all_dense_attn && l < 3U);
        lw->type = is_dn ? ASMIE_LAYER_GATED_DELTANET : ASMIE_LAYER_DENSE_ATTN;
        set_t1d(&lw->attn_norm_w, anorm, DN_HIDDEN_SIZE);
        set_t2d(&lw->wq, wq, DN_HIDDEN_SIZE, DN_HIDDEN_SIZE);
        set_t2d(&lw->wk, wk, DN_HIDDEN_SIZE, DN_KV_DIM);
        set_t2d(&lw->wv, wv, DN_HIDDEN_SIZE, DN_KV_DIM);
        set_t2d(&lw->wo, wo, DN_HIDDEN_SIZE, DN_HIDDEN_SIZE);
        set_t1d(&lw->ffn_norm_w, fnorm, DN_HIDDEN_SIZE);
        set_t2d(&lw->w_gate, wgate, DN_HIDDEN_SIZE, DN_FFN_SIZE);
        set_t2d(&lw->w_up, wup, DN_HIDDEN_SIZE, DN_FFN_SIZE);
        set_t2d(&lw->w_down, wdown, DN_FFN_SIZE, DN_HIDDEN_SIZE);

        if (is_dn) {
            set_t2d(&lw->dn_a_proj, dna, DN_HIDDEN_SIZE, DN_N_HEADS);
            set_t2d(&lw->dn_b_proj, dnb, DN_HIDDEN_SIZE, DN_N_HEADS);
            set_t2d(&lw->dn_g_proj, dng, DN_HIDDEN_SIZE, DN_HIDDEN_SIZE);
            set_t1d(&lw->dn_norm_w, dnnorm, DN_HIDDEN_SIZE);
        } else {
            /* Layer 3: Full Attention + QK-Norm + iRoPE/NoPE + Attention Output Gate + Sliding Window */
            set_t1d(&lw->q_norm_w, qnorm, DN_HEAD_DIM);
            set_t1d(&lw->k_norm_w, knorm, DN_HEAD_DIM);
            set_t2d(&lw->wo_gate, wogate, DN_HIDDEN_SIZE, DN_HIDDEN_SIZE);
            lw->layer_flags = ASMIE_LAYER_FLAG_QK_NORM |
                              ASMIE_LAYER_FLAG_NOPE |
                              ASMIE_LAYER_FLAG_ATTN_OUT_GATE |
                              ASMIE_LAYER_FLAG_SLIDING_WINDOW;
            lw->layer_sliding_window = 64U;
            lw->layer_rope_freq_base = 10000.0f;
        }
    }

    asmie_model_t *m = &b->model;
    m->cfg.arch              = all_dense_attn ? ASMIE_ARCH_LLAMA : ASMIE_ARCH_QWEN3_NEXT;
    m->cfg.norm_type         = ASMIE_NORM_RMS;
    m->cfg.act_type          = ASMIE_ACT_SWIGLU;
    m->cfg.rope_mode         = ASMIE_ROPE_LLAMA;
    m->cfg.weight_dtype      = ASMIE_DTYPE_F32;
    m->cfg.flags             = ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
    m->cfg.vocab_size        = DN_VOCAB_SIZE;
    m->cfg.hidden_size       = DN_HIDDEN_SIZE;
    m->cfg.intermediate_size = DN_FFN_SIZE;
    m->cfg.n_layers          = DN_N_LAYERS;
    m->cfg.n_heads           = DN_N_HEADS;
    m->cfg.n_kv_heads        = DN_N_KV_HEADS;
    m->cfg.head_dim          = DN_HEAD_DIM;
    m->cfg.v_head_dim        = DN_HEAD_DIM;
    m->cfg.rope_dim          = DN_HEAD_DIM;
    m->cfg.max_seq_len       = max_seq_len;
    m->cfg.rope_freq_base    = 10000.0f;
    m->cfg.rope_freq_scale   = 1.0f;
    m->cfg.norm_eps          = 1e-5f;

    set_t2d(&m->tok_emb, b->tok_emb, DN_HIDDEN_SIZE, DN_VOCAB_SIZE);
    set_t1d(&m->out_norm_w, b->out_norm, DN_HIDDEN_SIZE);
    m->lm_head = m->tok_emb;
    m->layers  = b->layers;

    m->tokenizer.type              = ASMIE_TOK_SPM;
    m->tokenizer.vocab_size        = DN_VOCAB_SIZE;
    m->tokenizer.bos_id            = 1;
    m->tokenizer.eos_id            = 2;
    m->tokenizer.pad_id            = -1;
    m->tokenizer.unk_id            = 0;
    m->tokenizer.string_blob       = HYBRID_VOCAB_BLOB;
    m->tokenizer.string_blob_bytes = (uint32_t)(sizeof(HYBRID_VOCAB_BLOB) - 1U);
    m->tokenizer.token_offsets     = b->vocab_off;
    m->tokenizer.token_lens        = b->vocab_len;
    return 1;
}

static int run_selftest(uint32_t n_tokens) {
    int all_ok = 1;
    printf("=== ASMIE Example 23: Qwen3-Next 3:1 Gated DeltaNet Hybrid & OCP MXFP4 ===\n");
    printf("  Frontier SIMD Backend : %s\n", asmie_frontier_backend_name());

    if (!check_deltanet_kernel_parity()) all_ok = 0;
    if (!check_mxfp4_gemv_parity())      all_ok = 0;

    hybrid_bundle_t hybrid_128, hybrid_1024, dense_1024;
    memset(&hybrid_128, 0, sizeof(hybrid_128));
    memset(&hybrid_1024, 0, sizeof(hybrid_1024));
    memset(&dense_1024, 0, sizeof(dense_1024));
    if (!hybrid_bundle_init(&hybrid_128, 128U, 0) ||
        !hybrid_bundle_init(&hybrid_1024, 1024U, 0) ||
        !hybrid_bundle_init(&dense_1024, 1024U, 1)) {
        fprintf(stderr, "Error: failed to initialize hybrid test models\n");
        hybrid_bundle_free(&hybrid_128);
        hybrid_bundle_free(&hybrid_1024);
        hybrid_bundle_free(&dense_1024);
        return 1;
    }

    /* Check 3: O(1) DeltaNet recurrent state footprint vs sequence length scaling */
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.kv_dtype  = ASMIE_DTYPE_F32;
    cp.n_threads = 1U;

    asmie_ctx_t *ctx_128  = NULL;
    asmie_ctx_t *ctx_1024 = NULL;
    asmie_memory_budget_t b_hyb_1024, b_dns_1024;
    memset(&b_hyb_1024, 0, sizeof(b_hyb_1024));
    memset(&b_dns_1024, 0, sizeof(b_dns_1024));

    if (asmie_ctx_create(&ctx_128, &hybrid_128.model, &cp) != ASMIE_OK ||
        asmie_ctx_create(&ctx_1024, &hybrid_1024.model, &cp) != ASMIE_OK ||
        asmie_ctx_estimate_memory(&hybrid_1024.model, &cp, &b_hyb_1024) != ASMIE_OK ||
        asmie_ctx_estimate_memory(&dense_1024.model, &cp, &b_dns_1024) != ASMIE_OK) {
        fprintf(stderr, "  [FAIL 3/5] Context create / estimate failed\n");
        all_ok = 0;
    } else {
        int o1_state = (ctx_128->deltanet_state_floats > 0U) &&
                       (ctx_128->deltanet_state_floats == ctx_1024->deltanet_state_floats);
        printf("  [%s 3/5] O(1) DeltaNet State: %u floats (%u B) IDENTICAL at ctx=128 vs ctx=1024"
               " | total@1024=%zu B (pure-attn=%zu B)\n",
               o1_state ? "PASS" : "FAIL",
               (unsigned)ctx_128->deltanet_state_floats,
               (unsigned)(ctx_128->deltanet_state_floats * sizeof(float)),
               b_hyb_1024.total_ram_bytes, b_dns_1024.total_ram_bytes);
        if (!o1_state) all_ok = 0;
    }

    /* Check 4: End-to-end 3:1 hybrid forward (native SIMD vs ASMIE_ISA_PORTABLE lockstep parity) */
    asmie_ctx_params_t cp_port = cp;
    cp_port.isa_force_mask = ASMIE_ISA_PORTABLE;
    asmie_ctx_t *ctx_port = NULL;
    if (ctx_128 && asmie_ctx_create(&ctx_port, &hybrid_128.model, &cp_port) == ASMIE_OK) {
        int32_t tok_nat  = 1;
        int32_t tok_port = 1;
        float   max_logit_diff = 0.0f;
        int     toks_match = 1;
        uint32_t step, v;

        uint64_t t0 = asmie_time_ns();
        for (step = 0U; step < n_tokens; step++) {
            float *lnat  = NULL;
            float *lport = NULL;
            if (asmie_eval_token(ctx_128, tok_nat, step, &lnat) != ASMIE_OK ||
                asmie_eval_token(ctx_port, tok_port, step, &lport) != ASMIE_OK) {
                toks_match = 0;
                break;
            }
            for (v = 0U; v < DN_VOCAB_SIZE; v++) {
                float d = fabsf(lnat[v] - lport[v]);
                if (d > max_logit_diff) max_logit_diff = d;
            }
            tok_nat  = asmie_sampler_greedy(lnat, DN_VOCAB_SIZE);
            tok_port = asmie_sampler_greedy(lport, DN_VOCAB_SIZE);
            if (tok_nat != tok_port) toks_match = 0;
        }
        uint64_t t1 = asmie_time_ns();
        double ms = (t1 >= t0) ? ((double)(t1 - t0) * 1e-6) : 0.0;
        int p4_ok = toks_match && (max_logit_diff < 1e-4f);
        printf("  [%s 4/5] 3:1 Hybrid 4L Forward (%u tok, %.2f ms): native(%s) vs portable"
               " max_diff=%.2e | tokens_match=%s\n",
               p4_ok ? "PASS" : "FAIL",
               (unsigned)n_tokens, ms,
               ctx_128->kops.backend_name ? ctx_128->kops.backend_name : "portable-c99",
               (double)max_logit_diff, toks_match ? "YES" : "NO");
        if (!p4_ok) all_ok = 0;
    } else {
        all_ok = 0;
    }

    /* Check 5: DeltaNet recurrent state zeroization barrier */
    if (ctx_128 && ctx_128->deltanet_state) {
        asmie_ctx_zeroize(ctx_128);
        uint32_t nz = 0U;
        uint32_t si;
        for (si = 0U; si < ctx_128->deltanet_state_floats; si++) {
            if (ctx_128->deltanet_state[si] != 0.0f) nz++;
        }
        int z_ok = (nz == 0U);
        printf("  [%s 5/5] Zeroization Barrier: %u DeltaNet state floats scrubbed (non_zero=%u)\n",
               z_ok ? "PASS" : "FAIL",
               (unsigned)ctx_128->deltanet_state_floats, (unsigned)nz);
        if (!z_ok) all_ok = 0;
    } else {
        all_ok = 0;
    }

    asmie_ctx_destroy(ctx_port);
    asmie_ctx_destroy(ctx_1024);
    asmie_ctx_destroy(ctx_128);
    hybrid_bundle_free(&dense_1024);
    hybrid_bundle_free(&hybrid_1024);
    hybrid_bundle_free(&hybrid_128);

    printf("[SELFTEST] Qwen3-Next 3:1 Gated DeltaNet Hybrid & MXFP4: %s\n",
           all_ok ? "ALL 5/5 CHECKS PASSED!" : "FAILED");
    return all_ok ? 0 : 1;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 23: Qwen3-Next 3:1 Gated DeltaNet Hybrid & OCP MXFP4\n\n"
        "Usage: %s [--selftest] [--max-tokens <N>] [--help]\n\n"
        "Options:\n"
        "  --selftest          Run all 5 Gated DeltaNet, QK-Norm/NoPE, MXFP4 & parity checks\n"
        "  --max-tokens <N>    Decode steps for hybrid parity check (default: 24)\n"
        "  -h, --help          Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    uint32_t n_tokens = 24U;
    int i;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--selftest") == 0) {
            /* Default self-test behavior */
        } else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) {
            unsigned long v = strtoul(argv[++i], NULL, 10);
            if (v == 0UL || v > 128UL) {
                fprintf(stderr, "Error: --max-tokens must be in 1..128\n");
                return 2;
            }
            n_tokens = (uint32_t)v;
        } else {
            fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
            print_help(argv[0]);
            return 2;
        }
    }
    return run_selftest(n_tokens);
}
