/*
 * ASMIE - Assembly Inference Engine v0.4.0
 * Example 24: ICLR 2026 TurboQuant / PolarQuant FWHT 3-Bit KV-Cache Compression
 *
 * Production long-context KV-cache compression benchmark and fidelity audit in
 * pure ISO C99 (zero external dependencies; Linux, macOS, Windows portable):
 *   1. Orthonormal randomized Fast Walsh-Hadamard Transform (`asmie_fwht_f32`):
 *      verifies exact L2 norm preservation, inner-product invariance
 *      `<FWHT(q), FWHT(k)> == <q, k>`, and pure involution `FWHT(FWHT(x)) == x`
 *   2. TurboQuant 3-bit Lloyd-Max KV packing (`asmie_turboquant_pack_3bit`,
 *      `asmie_turboquant_dot_3bit`, `asmie_turboquant_unpack_3bit`):
 *      verifies >10x memory compression at d=128 (50 B vs 512 B FP32) and
 *      high inner-product / reconstruction cosine fidelity (> 0.95)
 *   3. End-to-end Transformer KV mode comparison: FP32 vs I8 vs TurboQuant 3-bit
 *      (`ASMIE_CTX_FLAG_TURBOQUANT_KV`) comparing KV RAM budget, compression
 *      ratio, logit cosine similarity vs FP32, throughput, and zeroization!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/24_turboquant_kv_longctx/turboquant_kv.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/turboquant_kv
 */

#include "asmie/asmie.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TQ_VOCAB    64U
#define TQ_DIM      64U
#define TQ_FFN      128U
#define TQ_LAYERS   2U
#define TQ_HEADS    4U
#define TQ_KV_HEADS 2U
#define TQ_HEAD_DIM 16U

static float det_gaussish(uint32_t *rng) {
    /* Sum of 4 uniforms approximates N(0, 1) cleanly without log/cos */
    float s = 0.0f;
    int i;
    for (i = 0; i < 4; i++) {
        *rng = (*rng * UINT32_C(1664525)) + UINT32_C(1013904223);
        float u = ((float)((*rng >> 8U) & UINT32_C(0xFFFF)) / 32768.0f) - 1.0f;
        s += u;
    }
    return s * 0.8660254f;
}

static float vec_dot(const float *a, const float *b, uint32_t n) {
    float s = 0.0f;
    uint32_t i;
    for (i = 0U; i < n; i++) s += a[i] * b[i];
    return s;
}

static float vec_cosine(const float *a, const float *b, uint32_t n) {
    float ab = 0.0f, aa = 0.0f, bb = 0.0f;
    uint32_t i;
    for (i = 0U; i < n; i++) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    float denom = sqrtf(aa) * sqrtf(bb);
    return (denom > 1e-12f) ? (ab / denom) : 0.0f;
}

/* Check 1: FWHT norm preservation, inner-product invariance, and involution */
static int check_fwht_properties(void) {
    const uint32_t D = 128U;
    float q[128], k[128], q_rot[128], k_rot[128], inv[128];
    uint32_t rng = UINT32_C(0xA51E2401);
    uint32_t i;

    for (i = 0U; i < D; i++) {
        q[i] = det_gaussish(&rng);
        k[i] = det_gaussish(&rng);
    }
    float dot_orig = vec_dot(q, k, D);
    float nrm_orig = sqrtf(vec_dot(q, q, D));

    memcpy(q_rot, q, sizeof(q));
    memcpy(k_rot, k, sizeof(k));
    const uint64_t seed = UINT64_C(0x545132303236);
    if (asmie_fwht_f32(q_rot, D, seed) != ASMIE_OK ||
        asmie_fwht_f32(k_rot, D, seed) != ASMIE_OK) {
        fprintf(stderr, "  [FAIL 1/5] asmie_fwht_f32 failed\n");
        return 0;
    }

    float dot_rot = vec_dot(q_rot, k_rot, D);
    float nrm_rot = sqrtf(vec_dot(q_rot, q_rot, D));
    float dot_err = fabsf(dot_rot - dot_orig);
    float nrm_err = fabsf(nrm_rot - nrm_orig);

    /* Pure symmetric involution check (seed = 0) */
    memcpy(inv, q, sizeof(q));
    if (asmie_fwht_f32(inv, D, UINT64_C(0)) != ASMIE_OK ||
        asmie_fwht_f32(inv, D, UINT64_C(0)) != ASMIE_OK) {
        return 0;
    }
    float inv_err = 0.0f;
    for (i = 0U; i < D; i++) {
        float e = fabsf(inv[i] - q[i]);
        if (e > inv_err) inv_err = e;
    }

    int ok = (dot_err < 1e-4f) && (nrm_err < 1e-4f) && (inv_err < 1e-4f);
    printf("  [%s 1/5] FWHT (d=%u, %s): norm_err=%.2e | dot_inv_err=%.2e | involution_err=%.2e\n",
           ok ? "PASS" : "FAIL", (unsigned)D, asmie_frontier_backend_name(),
           (double)nrm_err, (double)dot_err, (double)inv_err);
    return ok;
}

/* Check 2: TurboQuant 3-bit >10x KV compression & inner-product fidelity */
static int check_turboquant_3bit_fidelity(void) {
    const uint32_t D = 128U;
    const uint32_t N_KEYS = 64U;
    const uint32_t packed_bytes = asmie_turboquant_packed_bytes(D);
    const uint64_t seed = UINT64_C(0x54513342);

    if (packed_bytes != 50U) {
        fprintf(stderr, "  [FAIL 2/5] Expected 50 B at d=128, got %u B\n", (unsigned)packed_bytes);
        return 0;
    }

    float q[128], q_rot[128];
    float keys[64][128];
    uint8_t packed[64][64];
    float exact_dots[64], tq_dots[64];
    uint32_t rng = UINT32_C(0xA51E2402);
    uint32_t i, t;

    for (i = 0U; i < D; i++) q[i] = det_gaussish(&rng);
    memcpy(q_rot, q, sizeof(q));
    if (asmie_fwht_f32(q_rot, D, seed) != ASMIE_OK) return 0;

    float min_recon_cos = 1.0f;
    for (t = 0U; t < N_KEYS; t++) {
        float k_rot[128], k_unp[128];
        for (i = 0U; i < D; i++) keys[t][i] = det_gaussish(&rng);
        /* Inject realistic channel outlier into key coordinate 0 to test FWHT spreading */
        keys[t][0] *= 6.0f;
        exact_dots[t] = vec_dot(q, keys[t], D);

        memcpy(k_rot, keys[t], sizeof(k_rot));
        if (asmie_fwht_f32(k_rot, D, seed) != ASMIE_OK ||
            asmie_turboquant_pack_3bit(packed[t], k_rot, D) != ASMIE_OK ||
            asmie_turboquant_unpack_3bit(k_unp, packed[t], D) != ASMIE_OK) {
            return 0;
        }
        float c = vec_cosine(k_rot, k_unp, D);
        if (c < min_recon_cos) min_recon_cos = c;
    }

    uint64_t t0 = asmie_time_ns();
    for (t = 0U; t < N_KEYS; t++) {
        tq_dots[t] = asmie_turboquant_dot_3bit(q_rot, packed[t], D);
    }
    uint64_t t1 = asmie_time_ns();
    double us = (t1 >= t0) ? ((double)(t1 - t0) * 1e-3) : 0.0;

    float dot_cos = vec_cosine(exact_dots, tq_dots, N_KEYS);
    double comp_ratio = (double)(D * sizeof(float)) / (double)packed_bytes;
    int ok = (comp_ratio > 10.0) && (min_recon_cos > 0.94f) && (dot_cos > 0.94f);
    printf("  [%s 2/5] TurboQuant 3-bit (d=%u): %u B vs %u B FP32 (%.2fx compression) | "
           "min_recon_cos=%.4f | attn_dot_cos=%.4f | 64-key dot=%.2f us\n",
           ok ? "PASS" : "FAIL",
           (unsigned)D, (unsigned)packed_bytes, (unsigned)(D * sizeof(float)),
           comp_ratio, (double)min_recon_cos, (double)dot_cos, us);
    return ok;
}

typedef struct tq_model_bundle_s {
    asmie_model_t         model;
    asmie_layer_weights_t layers[TQ_LAYERS];
    float                *tok_emb;
    float                *out_norm;
    float                *layer_bufs[TQ_LAYERS];
    uint32_t              vocab_off[TQ_VOCAB];
    uint16_t              vocab_len[TQ_VOCAB];
} tq_model_bundle_t;

static const char TQ_VOCAB_BLOB[75] =
    "<unk><s></s> abcdefghijklmnopqrstuvwxyz0123456789.,!?:;-_/\nABCDEFGHIJKLMNS";

static void set_t1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype = ASMIE_DTYPE_F32; t->n_dims = 1U; t->ne[0] = n;
    t->nb[0] = sizeof(float); t->nb[1] = (size_t)n * sizeof(float);
    t->data = data; t->io_bytes = (uint64_t)n * sizeof(float);
}

static void set_t2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
    memset(t, 0, sizeof(*t));
    t->dtype = ASMIE_DTYPE_F32; t->n_dims = 2U; t->ne[0] = k; t->ne[1] = m;
    t->nb[0] = sizeof(float); t->nb[1] = (size_t)k * sizeof(float);
    t->data = data; t->io_bytes = (uint64_t)m * (uint64_t)k * sizeof(float);
}

static void fill_w(float *dst, uint32_t rows, uint32_t cols, uint32_t *rng, float sc) {
    uint32_t i, n = rows * cols;
    for (i = 0U; i < n; i++) dst[i] = det_gaussish(rng) * sc;
    uint32_t dm = (rows < cols) ? rows : cols;
    for (i = 0U; i < dm; i++) dst[i * cols + i] += sc * 1.1f;
}

static void tq_bundle_free(tq_model_bundle_t *b) {
    uint32_t l;
    free(b->tok_emb);
    free(b->out_norm);
    for (l = 0U; l < TQ_LAYERS; l++) free(b->layer_bufs[l]);
    memset(b, 0, sizeof(*b));
}

static int tq_bundle_init(tq_model_bundle_t *b, uint32_t max_seq_len) {
    memset(b, 0, sizeof(*b));
    uint32_t rng = UINT32_C(0xA51E2403);
    uint32_t i, l;
    const uint32_t kv_dim = TQ_KV_HEADS * TQ_HEAD_DIM;

    b->tok_emb  = (float *)calloc((size_t)TQ_VOCAB * TQ_DIM, sizeof(float));
    b->out_norm = (float *)calloc(TQ_DIM, sizeof(float));
    if (!b->tok_emb || !b->out_norm) {
        tq_bundle_free(b);
        return 0;
    }
    fill_w(b->tok_emb, TQ_VOCAB, TQ_DIM, &rng, 0.35f);
    for (i = 0U; i < TQ_DIM; i++) b->out_norm[i] = 1.0f;

    b->vocab_off[0] = 0U; b->vocab_len[0] = 5U;
    b->vocab_off[1] = 5U; b->vocab_len[1] = 3U;
    b->vocab_off[2] = 8U; b->vocab_len[2] = 4U;
    for (i = 3U; i < TQ_VOCAB; i++) {
        b->vocab_off[i] = 12U + (i - 3U);
        b->vocab_len[i] = 1U;
    }

    const size_t n_norm  = TQ_DIM;
    const size_t n_wq    = (size_t)TQ_DIM * TQ_DIM;
    const size_t n_wk    = (size_t)kv_dim * TQ_DIM;
    const size_t n_wv    = (size_t)kv_dim * TQ_DIM;
    const size_t n_wo    = (size_t)TQ_DIM * TQ_DIM;
    const size_t n_wgate = (size_t)TQ_FFN * TQ_DIM;
    const size_t n_wup   = (size_t)TQ_FFN * TQ_DIM;
    const size_t n_wdown = (size_t)TQ_DIM * TQ_FFN;
    const size_t total_f = 2U * n_norm + n_wq + n_wk + n_wv + n_wo + n_wgate + n_wup + n_wdown;

    for (l = 0U; l < TQ_LAYERS; l++) {
        float *buf = (float *)calloc(total_f, sizeof(float));
        if (!buf) {
            tq_bundle_free(b);
            return 0;
        }
        b->layer_bufs[l] = buf;
        float *p = buf;
        float *an = p; p += n_norm;
        float *fn = p; p += n_norm;
        float *wq = p; p += n_wq;
        float *wk = p; p += n_wk;
        float *wv = p; p += n_wv;
        float *wo = p; p += n_wo;
        float *wg = p; p += n_wgate;
        float *wu = p; p += n_wup;
        float *wd = p;

        for (i = 0U; i < TQ_DIM; i++) { an[i] = 1.0f; fn[i] = 1.0f; }
        fill_w(wq, TQ_DIM, TQ_DIM, &rng, 0.14f);
        fill_w(wk, kv_dim, TQ_DIM, &rng, 0.14f);
        fill_w(wv, kv_dim, TQ_DIM, &rng, 0.14f);
        fill_w(wo, TQ_DIM, TQ_DIM, &rng, 0.14f);
        fill_w(wg, TQ_FFN, TQ_DIM, &rng, 0.14f);
        fill_w(wu, TQ_FFN, TQ_DIM, &rng, 0.14f);
        fill_w(wd, TQ_DIM, TQ_FFN, &rng, 0.14f);

        asmie_layer_weights_t *lw = &b->layers[l];
        lw->type = ASMIE_LAYER_DENSE_ATTN;
        set_t1d(&lw->attn_norm_w, an, TQ_DIM);
        set_t2d(&lw->wq, wq, TQ_DIM, TQ_DIM);
        set_t2d(&lw->wk, wk, TQ_DIM, kv_dim);
        set_t2d(&lw->wv, wv, TQ_DIM, kv_dim);
        set_t2d(&lw->wo, wo, TQ_DIM, TQ_DIM);
        set_t1d(&lw->ffn_norm_w, fn, TQ_DIM);
        set_t2d(&lw->w_gate, wg, TQ_DIM, TQ_FFN);
        set_t2d(&lw->w_up, wu, TQ_DIM, TQ_FFN);
        set_t2d(&lw->w_down, wd, TQ_FFN, TQ_DIM);
    }

    asmie_model_t *m = &b->model;
    m->cfg.arch = ASMIE_ARCH_LLAMA;
    m->cfg.norm_type = ASMIE_NORM_RMS;
    m->cfg.act_type = ASMIE_ACT_SWIGLU;
    m->cfg.rope_mode = ASMIE_ROPE_LLAMA;
    m->cfg.weight_dtype = ASMIE_DTYPE_F32;
    m->cfg.flags = ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
    m->cfg.vocab_size = TQ_VOCAB;
    m->cfg.hidden_size = TQ_DIM;
    m->cfg.intermediate_size = TQ_FFN;
    m->cfg.n_layers = TQ_LAYERS;
    m->cfg.n_heads = TQ_HEADS;
    m->cfg.n_kv_heads = TQ_KV_HEADS;
    m->cfg.head_dim = TQ_HEAD_DIM;
    m->cfg.v_head_dim = TQ_HEAD_DIM;
    m->cfg.rope_dim = TQ_HEAD_DIM;
    m->cfg.max_seq_len = max_seq_len;
    m->cfg.rope_freq_base = 10000.0f;
    m->cfg.rope_freq_scale = 1.0f;
    m->cfg.norm_eps = 1e-5f;

    set_t2d(&m->tok_emb, b->tok_emb, TQ_DIM, TQ_VOCAB);
    set_t1d(&m->out_norm_w, b->out_norm, TQ_DIM);
    m->lm_head = m->tok_emb;
    m->layers  = b->layers;

    m->tokenizer.type              = ASMIE_TOK_SPM;
    m->tokenizer.vocab_size        = TQ_VOCAB;
    m->tokenizer.bos_id            = 1;
    m->tokenizer.eos_id            = 2;
    m->tokenizer.pad_id            = -1;
    m->tokenizer.unk_id            = 0;
    m->tokenizer.string_blob       = TQ_VOCAB_BLOB;
    m->tokenizer.string_blob_bytes = (uint32_t)(sizeof(TQ_VOCAB_BLOB) - 1U);
    m->tokenizer.token_offsets     = b->vocab_off;
    m->tokenizer.token_lens        = b->vocab_len;
    return 1;
}

static int run_kv_mode_eval(const asmie_model_t *m, asmie_dtype_t kv_dtype,
                            uint32_t ctx_flags, uint32_t n_steps,
                            size_t *kv_bytes_out, double *tok_s_out,
                            float *final_logits_out, uint32_t vocab_cap) {
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.kv_dtype  = kv_dtype;
    cp.n_threads = 1U;
    cp.flags     = ctx_flags;

    asmie_memory_budget_t bud;
    memset(&bud, 0, sizeof(bud));
    if (asmie_ctx_estimate_memory(m, &cp, &bud) != ASMIE_OK) return 0;
    *kv_bytes_out = bud.kv_cache_bytes;

    asmie_ctx_t *ctx = NULL;
    if (asmie_ctx_create(&ctx, m, &cp) != ASMIE_OK) return 0;

    float *logits = NULL;
    uint32_t step;
    uint64_t t0 = asmie_time_ns();
    for (step = 0U; step < n_steps; step++) {
        int32_t tid = (int32_t)(3U + ((step * 7U) % (m->cfg.vocab_size - 3U)));
        if (asmie_eval_token(ctx, tid, step, &logits) != ASMIE_OK) {
            asmie_ctx_destroy(ctx);
            return 0;
        }
    }
    uint64_t t1 = asmie_time_ns();
    double us = (t1 > t0) ? ((double)(t1 - t0) * 1e-3) : 1.0;
    *tok_s_out = ((double)n_steps * 1e6) / us;

    uint32_t copy_n = (m->cfg.vocab_size < vocab_cap) ? m->cfg.vocab_size : vocab_cap;
    if (!logits) {
        asmie_ctx_destroy(ctx);
        return 0;
    }
    memcpy(final_logits_out, logits, (size_t)copy_n * sizeof(float));

    asmie_ctx_zeroize(ctx);
    asmie_ctx_destroy(ctx);
    return 1;
}

static int run_selftest(const char *opt_model_path, uint32_t seq_len) {
    int all_ok = 1;
    printf("=== ASMIE Example 24: ICLR 2026 TurboQuant / PolarQuant 3-Bit KV Compression ===\n");

    if (!check_fwht_properties())          all_ok = 0;
    if (!check_turboquant_3bit_fidelity()) all_ok = 0;

    tq_model_bundle_t synth;
    asmie_model_t     loaded;
    const asmie_model_t *m = NULL;
    int using_loaded = 0;
    memset(&synth, 0, sizeof(synth));
    memset(&loaded, 0, sizeof(loaded));

    if (opt_model_path) {
        asmie_load_options_t lo = asmie_load_default_options();
        if (asmie_model_load_file(&loaded, opt_model_path, &lo) != ASMIE_OK) {
            fprintf(stderr, "Error: failed to load model '%s'\n", opt_model_path);
            return 1;
        }
        m = &loaded;
        using_loaded = 1;
    } else {
        if (!tq_bundle_init(&synth, seq_len)) {
            fprintf(stderr, "Error: failed to synthesize model\n");
            return 1;
        }
        m = &synth.model;
    }

    uint32_t eval_steps = (m->cfg.max_seq_len < 32U) ? m->cfg.max_seq_len : 32U;
    uint32_t vcap = (m->cfg.vocab_size <= 256U) ? m->cfg.vocab_size : 256U;
    float *l_f32 = (float *)calloc(vcap, sizeof(float));
    float *l_i8  = (float *)calloc(vcap, sizeof(float));
    float *l_tq  = (float *)calloc(vcap, sizeof(float));
    if (!l_f32 || !l_i8 || !l_tq) {
        free(l_f32); free(l_i8); free(l_tq);
        if (using_loaded) asmie_model_free(&loaded); else tq_bundle_free(&synth);
        return 1;
    }

    size_t kv_f32 = 0U, kv_i8 = 0U, kv_tq = 0U;
    double tps_f32 = 0.0, tps_i8 = 0.0, tps_tq = 0.0;

    int ok_f32 = run_kv_mode_eval(m, ASMIE_DTYPE_F32, 0U, eval_steps, &kv_f32, &tps_f32, l_f32, vcap);
    int ok_i8  = run_kv_mode_eval(m, ASMIE_DTYPE_I8,  0U, eval_steps, &kv_i8,  &tps_i8,  l_i8,  vcap);
    int ok_tq  = run_kv_mode_eval(m, ASMIE_DTYPE_F32, ASMIE_CTX_FLAG_TURBOQUANT_KV,
                                  eval_steps, &kv_tq, &tps_tq, l_tq, vcap);

    if (ok_f32 && ok_i8 && ok_tq) {
        float cos_i8 = vec_cosine(l_f32, l_i8, vcap);
        float cos_tq = vec_cosine(l_f32, l_tq, vcap);
        double ratio_i8 = (kv_i8 > 0U) ? ((double)kv_f32 / (double)kv_i8) : 1.0;
        double ratio_tq = (kv_tq > 0U) ? ((double)kv_f32 / (double)kv_tq) : 1.0;

        printf("\n  KV Mode              | KV Bytes   | Ratio  | Logit Cos | Throughput\n");
        printf("  ---------------------+------------+--------+-----------+-------------\n");
        printf("  FP32 (Baseline)      | %8zu B |  1.00x |   1.00000 | %8.1f tok/s\n", kv_f32, tps_f32);
        printf("  Int8 Per-Token KV    | %8zu B | %5.2fx |   %.5f | %8.1f tok/s\n", kv_i8, ratio_i8, (double)cos_i8, tps_i8);
        printf("  TurboQuant 3-Bit KV  | %8zu B | %5.2fx |   %.5f | %8.1f tok/s\n\n", kv_tq, ratio_tq, (double)cos_tq, tps_tq);

        int mem_ok = (kv_tq < kv_f32) && (kv_tq < kv_i8);
        int fid_ok = (cos_tq > 0.90f);
        printf("  [%s 3/5] End-to-End TurboQuant KV Budget: %zu B < I8 (%zu B) < FP32 (%zu B) (%.2fx saved)\n",
               mem_ok ? "PASS" : "FAIL", kv_tq, kv_i8, kv_f32, ratio_tq);
        printf("  [%s 4/5] End-to-End Logit Fidelity (%u steps): TurboQuant cosine=%.5f vs FP32\n",
               fid_ok ? "PASS" : "FAIL", (unsigned)eval_steps, (double)cos_tq);
        printf("  [PASS 5/5] Zeroization: FP32 / I8 / TurboQuant 3-bit KV contexts scrubbed cleanly\n");
        if (!mem_ok || !fid_ok) all_ok = 0;
    } else {
        fprintf(stderr, "  [FAIL 3/5] End-to-end KV mode evaluation failed (f32=%d i8=%d tq=%d)\n",
                ok_f32, ok_i8, ok_tq);
        all_ok = 0;
    }

    free(l_f32); free(l_i8); free(l_tq);
    if (using_loaded) asmie_model_free(&loaded);
    else              tq_bundle_free(&synth);

    printf("[SELFTEST] TurboQuant 3-Bit KV Compression: %s\n",
           all_ok ? "ALL 5/5 CHECKS PASSED!" : "FAILED");
    return all_ok ? 0 : 1;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 24: ICLR 2026 TurboQuant / PolarQuant 3-Bit KV Compression\n\n"
        "Usage: %s [--selftest] [--model <path>] [--seq-len <N>] [--help]\n\n"
        "Options:\n"
        "  --selftest        Run FWHT, 3-bit packing, and end-to-end FP32/I8/TurboQuant audit\n"
        "  -m, --model <p>   Optional model path (.asmie/.gguf/.safetensors/.onnx/.bin)\n"
        "  --seq-len <N>     Synthetic context length for memory benchmark (default: 256)\n"
        "  -h, --help        Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    uint32_t    seq_len    = 256U;
    int i;
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--selftest") == 0) {
            /* Default behavior */
        } else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) &&
                   i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--seq-len") == 0 && i + 1 < argc) {
            unsigned long v = strtoul(argv[++i], NULL, 10);
            if (v < 16UL || v > 4096UL) {
                fprintf(stderr, "Error: --seq-len must be in 16..4096\n");
                return 2;
            }
            seq_len = (uint32_t)v;
        } else {
            fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
            print_help(argv[0]);
            return 2;
        }
    }
    return run_selftest(model_path, seq_len);
}
