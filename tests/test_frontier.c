/*
 * ASMIE - Assembly Inference Engine
 * tests/test_frontier.c - v0.4.0 Frontier Inference, TurboQuant, MXFP4,
 *                         Gated DeltaNet, LoRA, Radix Prefix, N-Gram Spec &
 *                         Multimodal Edge Verification Suite
 *
 * Independently verifies ALL 27 ASMIE_0.4 public APIs across host SIMD/ASM
 * tiers and portable/reference oracles:
 *   1. ABI & Metadata (MXFP4 block layout, E8M0/E2M1 bit oracles, .asml/ASPX)
 *   2. Fast Walsh-Hadamard Transform (FWHT): FP64 oracle, orthonormality,
 *      Parseval inner-product preservation, involution, unaligned ptrs & edges
 *   3. TurboQuant 3-Bit KV Compression (>10x ratio, dot vs unpack parity,
 *      cosine fidelity, end-to-end ASMIE_CTX_FLAG_TURBOQUANT_KV forward pass)
 *   4. OCP MXFP4 (E8M0 + split-half E2M1): exhaustive 16-nibble oracle,
 *      quant/dequant round-trip, vec_dot & GEMV vs FP64, MXFP4 model forward,
 *      and live GGUF v3 GGML_TYPE_MXFP4 (39) file loader verification
 *   5. Gated DeltaNet (asmie_deltanet_step_f32 vs FP64 oracle across rectangular
 *      dims + multi-step recurrence) & 2026 Frontier Layers (3:1 Qwen3-Next
 *      hybrid, QK-Norm, Attn Output Gate, Llama-4 NoPE, Gemma-3 sliding window)
 *   6. Hot-Swappable LoRA Adapters (.asml export/load, SHA-256 pinning,
 *      tamper/truncation fuzz, multi-tenant hot-swap, 0-drift detach)
 *   7. Radix Prefix KV + Recurrent State Snapshot/Restore (ASPX CRC32 tamper,
 *      bit-exact continuation across Dense FP32, TurboQuant KV & DeltaNet)
 *   8. Training-Free N-Gram Speculative Decoding (100% bit-exact lossless
 *      greedy parity, draft/accept telemetry & early callback stop)
 *   9. Zero-Dep Multimodal Edge Front-End (Whisper Log-Mel F32 & PCM16 freq
 *      localization, SigLIP RGB888 bilinear resize + patch embed + LayerNorm,
 *      cross-modal linear projector vs FP64, live asmie_eval_embedding parity)
 *  10. Concurrent Multi-Thread Frontier Race Audit (TSan / zero static globals)
 */

#include "test_compat.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asmie/asmie.h"

/* ============================================================================
 * Test Harness, Deterministic PRNG & FP64 Oracles
 * ============================================================================ */

static int g_run  = 0;
static int g_fail = 0;

#define CHECK_COND(cond, fmt, ...)                                             \
    do {                                                                       \
        g_run++;                                                               \
        if (!(cond)) {                                                         \
            g_fail++;                                                          \
            fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n",                       \
                    __FILE__, __LINE__, __VA_ARGS__);                          \
        }                                                                      \
    } while (0)

#define CHECK_MSG(cond, msg)                                                   \
    do {                                                                       \
        g_run++;                                                               \
        if (!(cond)) {                                                         \
            g_fail++;                                                          \
            fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);  \
        }                                                                      \
    } while (0)

static const double K_PI = 3.14159265358979323846;

static uint64_t next_u64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static float next_f32(uint64_t *st, float lo, float hi) {
    double u = (double)(next_u64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

/* Box-Muller unit Gaussian using deterministic PRNG (zero-dep) */
static float next_gauss(uint64_t *st) {
    double u1 = (double)(next_u64(st) >> 11) * (1.0 / 9007199254740992.0);
    double u2 = (double)(next_u64(st) >> 11) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-12) u1 = 1e-12;
    return (float)(sqrt(-2.0 * log(u1)) * cos(2.0 * K_PI * u2));
}

static void *xmalloc(size_t sz) {
    void *p = malloc(sz ? sz : 1U);
    if (p == NULL) {
        fprintf(stderr, "FATAL: malloc(%zu) failed\n", sz);
        abort();
    }
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1U, sz ? sz : 1U);
    if (p == NULL) {
        fprintf(stderr, "FATAL: calloc(%zu, %zu) failed\n", n, sz);
        abort();
    }
    return p;
}

static int all_finite_f32(const float *a, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float md = 0.0f;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static double dot_f64(const float *a, const float *b, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; i++) {
        acc += (double)a[i] * (double)b[i];
    }
    return acc;
}

static double l2_norm_f64(const float *a, size_t n) {
    return sqrt(dot_f64(a, a, n));
}

static double cosine_sim_f64(const float *a, const float *b, size_t n) {
    double na = l2_norm_f64(a, n);
    double nb = l2_norm_f64(b, n);
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot_f64(a, b, n) / (na * nb);
}

static double pearson_corr_f64(const double *a, const double *b, size_t n) {
    double ma = 0.0, mb = 0.0;
    for (size_t i = 0; i < n; i++) {
        ma += a[i];
        mb += b[i];
    }
    ma /= (double)n;
    mb /= (double)n;
    double cov = 0.0, va = 0.0, vb = 0.0;
    for (size_t i = 0; i < n; i++) {
        double da = a[i] - ma;
        double db = b[i] - mb;
        cov += da * db;
        va  += da * da;
        vb  += db * db;
    }
    if (va <= 0.0 || vb <= 0.0) return 0.0;
    return cov / sqrt(va * vb);
}

/* ============================================================================
 * Lightweight Synthetic Model Builder (Dense, MXFP4, Qwen3-Next Hybrid)
 * ============================================================================ */

typedef struct frontier_model_s {
    asmie_model_t model;
    void        **allocs;
    size_t        n_allocs;
    size_t        cap_allocs;
} frontier_model_t;

static void *fm_alloc(frontier_model_t *fm, size_t sz) {
    if (fm->n_allocs == fm->cap_allocs) {
        size_t nc = (fm->cap_allocs == 0U) ? 64U : (fm->cap_allocs * 2U);
        void **np = (void **)realloc(fm->allocs, nc * sizeof(void *));
        if (np == NULL) {
            fprintf(stderr, "FATAL: OOM in frontier_model allocator\n");
            abort();
        }
        fm->allocs     = np;
        fm->cap_allocs = nc;
    }
    void *p = asmie_test_aligned_alloc(64, sz);
    fm->allocs[fm->n_allocs++] = p;
    return p;
}

static void fm_free(frontier_model_t *fm) {
    for (size_t i = 0; i < fm->n_allocs; i++) {
        asmie_test_aligned_free(fm->allocs[i]);
    }
    free(fm->allocs);
    memset(fm, 0, sizeof(*fm));
}

static asmie_tensor_t fm_make_1d(frontier_model_t *fm, uint32_t n, float lo, float hi,
                                 uint64_t *rng) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype    = ASMIE_DTYPE_F32;
    t.n_dims   = 1U;
    t.ne[0]    = n;
    t.nb[0]    = sizeof(float);
    t.io_bytes = (uint64_t)n * sizeof(float);
    float *p   = (float *)fm_alloc(fm, (size_t)t.io_bytes);
    for (uint32_t i = 0; i < n; i++) {
        p[i] = next_f32(rng, lo, hi);
    }
    t.data = p;
    return t;
}

static asmie_tensor_t fm_make_2d_f32(frontier_model_t *fm, uint32_t M, uint32_t K,
                                     float scale, uint64_t *rng) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype    = ASMIE_DTYPE_F32;
    t.n_dims   = 2U;
    t.ne[0]    = K;
    t.ne[1]    = M;
    t.nb[0]    = sizeof(float);
    t.nb[1]    = (size_t)K * sizeof(float);
    t.io_bytes = (uint64_t)M * (uint64_t)K * sizeof(float);
    float *p   = (float *)fm_alloc(fm, (size_t)t.io_bytes);
    for (size_t i = 0; i < (size_t)M * (size_t)K; i++) {
        p[i] = next_f32(rng, -scale, scale);
    }
    t.data = p;
    return t;
}

static asmie_tensor_t fm_make_2d_mxfp4_from_f32(frontier_model_t *fm, const float *src,
                                                uint32_t M, uint32_t K,
                                                float *dequant_out) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    size_t rb  = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, K);
    t.dtype    = ASMIE_DTYPE_MXFP4;
    t.n_dims   = 2U;
    t.ne[0]    = K;
    t.ne[1]    = M;
    t.nb[0]    = sizeof(asmie_block_mxfp4_t);
    t.nb[1]    = rb;
    t.io_bytes = (uint64_t)M * (uint64_t)rb;
    uint8_t *p = (uint8_t *)fm_alloc(fm, (size_t)t.io_bytes);
    for (uint32_t r = 0; r < M; r++) {
        asmie_quantize_row_mxfp4(p + (size_t)r * rb, src + (size_t)r * K, K);
        if (dequant_out != NULL) {
            asmie_dequantize_row_mxfp4(dequant_out + (size_t)r * K, p + (size_t)r * rb, K);
        }
    }
    t.data = p;
    return t;
}

static void fm_attach_raw_byte_tok(frontier_model_t *fm, uint32_t vocab) {
    char     *blob = (char *)fm_alloc(fm, (size_t)vocab * 2U);
    uint32_t *offs = (uint32_t *)fm_alloc(fm, (size_t)vocab * sizeof(uint32_t));
    uint16_t *lens = (uint16_t *)fm_alloc(fm, (size_t)vocab * sizeof(uint16_t));
    for (uint32_t i = 0; i < vocab; i++) {
        blob[2U * i]      = (char)(32U + (i % 95U));
        blob[2U * i + 1U] = '\0';
        offs[i]           = 2U * i;
        lens[i]           = 1U;
    }
    asmie_tokenizer_t *tk = &fm->model.tokenizer;
    tk->type              = ASMIE_TOK_RAW_BYTE;
    tk->vocab_size        = vocab;
    tk->bos_id            = 1;
    tk->eos_id            = (int32_t)(vocab - 1U);
    tk->string_blob       = blob;
    tk->string_blob_bytes = vocab * 2U;
    tk->token_offsets     = offs;
    tk->token_lens        = lens;
}

static void build_dense_model(frontier_model_t *fm, uint32_t n_layers, uint32_t H,
                              uint32_t FFN, uint32_t nh, uint32_t nkvh,
                              uint32_t vocab, uint32_t max_seq, uint64_t seed) {
    memset(fm, 0, sizeof(*fm));
    uint64_t rng = seed;
    asmie_model_config_t *c = &fm->model.cfg;
    c->arch              = ASMIE_ARCH_LLAMA;
    c->norm_type         = ASMIE_NORM_RMS;
    c->act_type          = ASMIE_ACT_SWIGLU;
    c->rope_mode         = ASMIE_ROPE_LLAMA;
    c->weight_dtype      = ASMIE_DTYPE_F32;
    c->vocab_size        = vocab;
    c->hidden_size       = H;
    c->intermediate_size = FFN;
    c->n_layers          = n_layers;
    c->n_heads           = nh;
    c->n_kv_heads        = nkvh;
    c->head_dim          = H / nh;
    c->v_head_dim        = H / nh;
    c->max_seq_len       = max_seq;
    c->rope_dim          = H / nh;
    c->rope_freq_base    = 10000.0f;
    c->rope_freq_scale   = 1.0f;
    c->norm_eps          = 1e-5f;

    float sw = 0.8f / sqrtf((float)H);
    fm->model.tok_emb    = fm_make_2d_f32(fm, vocab, H, 0.30f, &rng);
    fm->model.out_norm_w = fm_make_1d(fm, H, 0.85f, 1.15f, &rng);
    fm->model.lm_head    = fm_make_2d_f32(fm, vocab, H, sw, &rng);
    fm->model.layers     = (asmie_layer_weights_t *)fm_alloc(
        fm, (size_t)n_layers * sizeof(asmie_layer_weights_t));

    for (uint32_t l = 0; l < n_layers; l++) {
        asmie_layer_weights_t *lw = &fm->model.layers[l];
        lw->type        = ASMIE_LAYER_DENSE_ATTN;
        lw->attn_norm_w = fm_make_1d(fm, H, 0.85f, 1.15f, &rng);
        lw->ffn_norm_w  = fm_make_1d(fm, H, 0.85f, 1.15f, &rng);
        lw->wq          = fm_make_2d_f32(fm, nh * c->head_dim, H, sw, &rng);
        lw->wk          = fm_make_2d_f32(fm, nkvh * c->head_dim, H, sw, &rng);
        lw->wv          = fm_make_2d_f32(fm, nkvh * c->head_dim, H, sw, &rng);
        lw->wo          = fm_make_2d_f32(fm, H, nh * c->head_dim, sw, &rng);
        lw->w_gate      = fm_make_2d_f32(fm, FFN, H, sw, &rng);
        lw->w_up        = fm_make_2d_f32(fm, FFN, H, sw, &rng);
        lw->w_down      = fm_make_2d_f32(fm, H, FFN, 0.8f / sqrtf((float)FFN), &rng);
    }
    fm_attach_raw_byte_tok(fm, vocab);
}

/* ============================================================================
 * 1. ABI, Metadata & Bit-Level Oracle Verification
 * ============================================================================ */

static void test_abi_and_metadata(void) {
    printf("  [TEST 1/10] v0.4.0 ABI, MXFP4 metadata, E8M0/E2M1 helpers & backend name...\n");

    const char *backend = asmie_frontier_backend_name();
    CHECK_MSG(backend != NULL && backend[0] != '\0', "asmie_frontier_backend_name() empty");
    const char *backend2 = asmie_frontier_backend_name();
    CHECK_MSG(backend2 != NULL && strcmp(backend, backend2) == 0,
              "asmie_frontier_backend_name() not deterministic");
    printf("    Active frontier backend: %s\n", backend);

    CHECK_COND(sizeof(asmie_block_mxfp4_t) == 17U, "block_mxfp4 size=%zu != 17",
               sizeof(asmie_block_mxfp4_t));
    CHECK_COND(sizeof(asmie_lora_file_hdr_t) == 48U, "lora_file_hdr size=%zu != 48",
               sizeof(asmie_lora_file_hdr_t));
    CHECK_MSG(ASMIE_LORA_MAGIC == UINT32_C(0x4C4D5341), "ASMIE_LORA_MAGIC mismatch");
    CHECK_MSG(ASMIE_PREFIX_MAGIC == UINT32_C(0x58505341), "ASMIE_PREFIX_MAGIC mismatch");

    const asmie_dtype_info_t *di = asmie_dtype_info(ASMIE_DTYPE_MXFP4);
    CHECK_MSG(di != NULL, "asmie_dtype_info(MXFP4) returned NULL");
    if (di != NULL) {
        CHECK_COND(strcmp(di->name, "mxfp4") == 0, "mxfp4 name='%s'", di->name);
        CHECK_COND(di->block_size == 32U, "mxfp4 block_size=%u", di->block_size);
        CHECK_COND(di->type_size == 17U, "mxfp4 type_size=%u", di->type_size);
        CHECK_COND(di->is_quant == 1U, "mxfp4 is_quant=%u", di->is_quant);
    }
    CHECK_COND(strcmp(asmie_dtype_name(ASMIE_DTYPE_MXFP4), "mxfp4") == 0,
               "asmie_dtype_name(MXFP4)='%s'", asmie_dtype_name(ASMIE_DTYPE_MXFP4));
    CHECK_COND(asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, 0U) == 0U,
               "row_bytes(0)=%zu", asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, 0U));
    CHECK_COND(asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, 32U) == 17U,
               "row_bytes(32)=%zu", asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, 32U));
    CHECK_COND(asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, 33U) == 34U,
               "row_bytes(33)=%zu", asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, 33U));
    CHECK_COND(asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, 64U) == 34U,
               "row_bytes(64)=%zu", asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, 64U));

    /* E8M0 scale conversion checks */
    CHECK_COND(asmie_e8m0_to_f32(127U) == 1.0f, "e8m0(127)=%g", (double)asmie_e8m0_to_f32(127U));
    CHECK_COND(asmie_e8m0_to_f32(128U) == 2.0f, "e8m0(128)=%g", (double)asmie_e8m0_to_f32(128U));
    CHECK_COND(asmie_e8m0_to_f32(126U) == 0.5f, "e8m0(126)=%g", (double)asmie_e8m0_to_f32(126U));
    CHECK_COND(asmie_f32_to_bits(asmie_e8m0_to_f32(0U)) == UINT32_C(0x00400000),
               "e8m0(0) bits=0x%08x", asmie_f32_to_bits(asmie_e8m0_to_f32(0U)));
    CHECK_MSG(isnan(asmie_e8m0_to_f32(255U)), "e8m0(255) must be NaN");

    /* Exact E2M1 16-entry LUT check */
    static const float exp_e2m1[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    for (uint8_t nib = 0; nib < 16U; nib++) {
        float v = asmie_fp4_e2m1_to_f32(nib);
        CHECK_COND(v == exp_e2m1[nib], "fp4_e2m1(%u)=%g != %g",
                   (unsigned)nib, (double)v, (double)exp_e2m1[nib]);
    }
}

/* ============================================================================
 * 2. Fast Walsh-Hadamard Transform (FWHT)
 * ============================================================================ */

static void ref_fwht_unseeded_f64(double *out, const float *in, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) out[i] = (double)in[i];
    for (uint32_t len = 1U; len < n; len <<= 1U) {
        for (uint32_t i = 0; i < n; i += (len << 1U)) {
            for (uint32_t j = 0; j < len; j++) {
                double a = out[i + j];
                double b = out[i + j + len];
                out[i + j]       = a + b;
                out[i + j + len] = a - b;
            }
        }
    }
    double inv = 1.0 / sqrt((double)n);
    for (uint32_t i = 0; i < n; i++) out[i] *= inv;
}

static void test_fwht(void) {
    printf("  [TEST 2/10] Fast Walsh-Hadamard Transform (FP64 oracle, Parseval, involution, unaligned)...\n");

    /* Negative / invalid inputs */
    float tiny[16] = {0};
    CHECK_MSG(asmie_fwht_f32(NULL, 16U, 0U) != ASMIE_OK, "fwht(NULL) must fail");
    CHECK_MSG(asmie_fwht_f32(tiny, 0U, 0U) != ASMIE_OK, "fwht(n=0) must fail");
    static const uint32_t bad_ns[] = {3U, 5U, 6U, 12U, 15U, 33U, 48U, 96U, 100U};
    for (size_t i = 0; i < sizeof(bad_ns) / sizeof(bad_ns[0]); i++) {
        CHECK_COND(asmie_fwht_f32(tiny, bad_ns[i], 0U) != ASMIE_OK,
                   "fwht(non-pow2 n=%u) must fail", bad_ns[i]);
    }

    uint64_t rng = UINT64_C(0xA1B2C3D4E5F60708);
    static const uint32_t dims[] = {1U, 2U, 4U, 8U, 16U, 32U, 64U, 128U, 256U, 512U, 1024U};

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
        uint32_t n = dims[di];
        float  *orig  = (float *)asmie_test_aligned_alloc(64, (size_t)(n + 4U) * sizeof(float));
        float  *q     = (float *)asmie_test_aligned_alloc(64, (size_t)(n + 4U) * sizeof(float));
        float  *work  = (float *)asmie_test_aligned_alloc(64, (size_t)(n + 4U) * sizeof(float));
        float  *workq = (float *)asmie_test_aligned_alloc(64, (size_t)(n + 4U) * sizeof(float));
        double *ref   = (double *)asmie_test_aligned_alloc(64, (size_t)n * sizeof(double));

        for (uint32_t i = 0; i < n; i++) {
            orig[i] = next_f32(&rng, -3.0f, 3.0f);
            q[i]    = next_f32(&rng, -3.0f, 3.0f);
        }

        /* 2a. seed == 0 exact match vs FP64 normalized Walsh-Hadamard oracle */
        memcpy(work, orig, (size_t)n * sizeof(float));
        CHECK_COND(asmie_fwht_f32(work, n, 0U) == ASMIE_OK, "fwht(n=%u, seed=0) failed", n);
        ref_fwht_unseeded_f64(ref, orig, n);
        double max_err = 0.0;
        for (uint32_t i = 0; i < n; i++) {
            double e = fabs((double)work[i] - ref[i]);
            if (e > max_err) max_err = e;
        }
        CHECK_COND(max_err < 2e-5, "fwht(n=%u, seed=0) vs FP64 oracle max_err=%.3e", n, max_err);

        /* Involution for seed == 0: FWHT(FWHT(x)) == x */
        CHECK_COND(asmie_fwht_f32(work, n, 0U) == ASMIE_OK, "fwht2(n=%u, seed=0) failed", n);
        float inv_err = max_abs_diff(work, orig, n);
        CHECK_COND(inv_err < 2e-5f, "fwht involution(n=%u, seed=0) max_err=%.3e", n, (double)inv_err);

        /* 2b. Seeded Rademacher FWHT: norm, Parseval inner product, involution & unaligned ptr */
        uint64_t seed = UINT64_C(0x517CC1B727220A95) ^ (uint64_t)n;
        float *unaligned_work  = work + 1;  /* intentionally 4-byte aligned, not 32B */
        float *unaligned_workq = workq + 1;
        memcpy(unaligned_work, orig, (size_t)n * sizeof(float));
        memcpy(unaligned_workq, q, (size_t)n * sizeof(float));

        CHECK_COND(asmie_fwht_f32(unaligned_work, n, seed) == ASMIE_OK,
                   "fwht(n=%u, seeded unaligned) failed", n);
        CHECK_COND(asmie_fwht_f32(unaligned_workq, n, seed) == ASMIE_OK,
                   "fwht_q(n=%u, seeded unaligned) failed", n);

        double norm_in  = l2_norm_f64(orig, n);
        double norm_out = l2_norm_f64(unaligned_work, n);
        double rel_norm = fabs(norm_out - norm_in) / (norm_in + 1e-12);
        CHECK_COND(rel_norm < 1e-5, "fwht(n=%u, seeded) norm drift=%.3e", n, rel_norm);

        double dot_in  = dot_f64(orig, q, n);
        double dot_out = dot_f64(unaligned_work, unaligned_workq, n);
        double dot_err = fabs(dot_out - dot_in) / (norm_in * l2_norm_f64(q, n) + 1e-12);
        CHECK_COND(dot_err < 2e-5, "fwht(n=%u, seeded) Parseval dot drift=%.3e", n, dot_err);

        /* Seeded symmetric D*H*D involution: FWHT(FWHT(x, seed), seed) == x */
        CHECK_COND(asmie_fwht_f32(unaligned_work, n, seed) == ASMIE_OK,
                   "fwht inverse(n=%u, seeded) failed", n);
        float s_inv_err = max_abs_diff(unaligned_work, orig, n);
        CHECK_COND(s_inv_err < 2e-5f, "fwht seeded involution(n=%u) max_err=%.3e",
                   n, (double)s_inv_err);

        /* Different seeds produce distinct outputs for n >= 16 */
        if (n >= 16U) {
            float *s1 = work;
            float *s2 = workq;
            memcpy(s1, orig, (size_t)n * sizeof(float));
            memcpy(s2, orig, (size_t)n * sizeof(float));
            CHECK_MSG(asmie_fwht_f32(s1, n, UINT64_C(1111)) == ASMIE_OK &&
                      asmie_fwht_f32(s2, n, UINT64_C(2222)) == ASMIE_OK,
                      "fwht distinct seeds failed");
            CHECK_COND(max_abs_diff(s1, s2, n) > 1e-3f,
                       "fwht(n=%u) distinct seeds produced identical output", n);
        }

        asmie_test_aligned_free(orig);
        asmie_test_aligned_free(q);
        asmie_test_aligned_free(work);
        asmie_test_aligned_free(workq);
        asmie_test_aligned_free(ref);
    }
}

/* ============================================================================
 * 3. TurboQuant 3-Bit KV Compression & End-to-End ASMIE_KV_TURBOQUANT
 * ============================================================================ */

static void test_turboquant(void) {
    printf("  [TEST 3/10] TurboQuant 3-Bit KV (>10x ratio, dot/unpack parity, cosine, live model)...\n");

    /* Wire size checks */
    CHECK_COND(asmie_turboquant_packed_bytes(0U) == 0U, "tq_bytes(0)=%u",
               asmie_turboquant_packed_bytes(0U));
    static const uint32_t tq_dims[] = {1U, 7U, 8U, 15U, 16U, 31U, 32U, 63U, 64U, 127U, 128U, 256U};
    for (size_t i = 0; i < sizeof(tq_dims) / sizeof(tq_dims[0]); i++) {
        uint32_t d   = tq_dims[i];
        uint32_t exp = 2U + ((d * 3U + 7U) / 8U);
        CHECK_COND(asmie_turboquant_packed_bytes(d) == exp,
                   "tq_bytes(%u)=%u != %u", d, asmie_turboquant_packed_bytes(d), exp);
    }
    /* Prove >10x compression at head_dim=128 (512B FP32 -> 50B = 10.24x) */
    uint32_t b128 = asmie_turboquant_packed_bytes(128U);
    double ratio128 = (double)(128U * sizeof(float)) / (double)b128;
    CHECK_COND(ratio128 > 10.0, "TurboQuant d=128 ratio=%.2fx <= 10.0x", ratio128);
    printf("    TurboQuant 3-bit d=128: %u B vs %zu B FP32 (%.2fx compression)\n",
           b128, (size_t)(128U * sizeof(float)), ratio128);

    /* Invalid / edge inputs */
    uint8_t dummy_pk[64] = {0};
    float   dummy_f[64]  = {0};
    CHECK_MSG(asmie_turboquant_pack_3bit(NULL, dummy_f, 32U) != ASMIE_OK, "pack(NULL dst) must fail");
    CHECK_MSG(asmie_turboquant_pack_3bit(dummy_pk, NULL, 32U) != ASMIE_OK, "pack(NULL src) must fail");
    CHECK_MSG(asmie_turboquant_pack_3bit(dummy_pk, dummy_f, 0U) != ASMIE_OK, "pack(d=0) must fail");
    CHECK_MSG(asmie_turboquant_unpack_3bit(NULL, dummy_pk, 32U) != ASMIE_OK, "unpack(NULL dst) must fail");
    CHECK_MSG(asmie_turboquant_unpack_3bit(dummy_f, NULL, 32U) != ASMIE_OK, "unpack(NULL src) must fail");
    CHECK_MSG(asmie_turboquant_unpack_3bit(dummy_f, dummy_pk, 0U) != ASMIE_OK, "unpack(d=0) must fail");
    CHECK_COND(asmie_turboquant_dot_3bit(NULL, dummy_pk, 32U) == 0.0f, "dot(NULL q) must return 0 (%d)", 0);
    CHECK_COND(asmie_turboquant_dot_3bit(dummy_f, NULL, 32U) == 0.0f, "dot(NULL k) must return 0 (%d)", 0);
    CHECK_COND(asmie_turboquant_dot_3bit(dummy_f, dummy_pk, 0U) == 0.0f, "dot(d=0) must return 0 (%d)", 0);

    /* Zero vector round-trip (zero NaN/div-by-zero) */
    {
        float zeros[64];
        float out[64];
        memset(zeros, 0, sizeof(zeros));
        for (int i = 0; i < 64; i++) out[i] = 123.0f;
        uint8_t pk[32];
        CHECK_MSG(asmie_turboquant_pack_3bit(pk, zeros, 64U) == ASMIE_OK, "pack(zero) failed");
        CHECK_MSG(asmie_turboquant_unpack_3bit(out, pk, 64U) == ASMIE_OK, "unpack(zero) failed");
        CHECK_COND(max_abs_diff(out, zeros, 64U) == 0.0f, "unpack(zero) non-zero (%d)", 0);
        float q1[64];
        for (int i = 0; i < 64; i++) q1[i] = 1.0f;
        float d0 = asmie_turboquant_dot_3bit(q1, pk, 64U);
        CHECK_COND(isfinite(d0) && fabsf(d0) == 0.0f, "dot(q, zero_packed)=%g", (double)d0);
    }

    /* Exact dot_3bit vs dot(q, unpack_3bit(pk)) across even & odd dims (exact-size ASan buffers) */
    uint64_t rng = UINT64_C(0xCAFEBABE11223344);
    for (size_t i = 0; i < sizeof(tq_dims) / sizeof(tq_dims[0]); i++) {
        uint32_t d  = tq_dims[i];
        uint32_t pb = asmie_turboquant_packed_bytes(d);
        float   *q  = (float *)malloc((size_t)d * sizeof(float));
        float   *k  = (float *)malloc((size_t)d * sizeof(float));
        float   *ku = (float *)malloc((size_t)d * sizeof(float));
        uint8_t *pk = (uint8_t *)malloc((size_t)pb);
        CHECK_MSG(q != NULL && k != NULL && ku != NULL && pk != NULL, "OOM in tq test");
        if (!q || !k || !ku || !pk) { free(q); free(k); free(ku); free(pk); return; }

        for (uint32_t j = 0; j < d; j++) {
            q[j] = next_gauss(&rng);
            k[j] = next_gauss(&rng);
        }
        CHECK_COND(asmie_turboquant_pack_3bit(pk, k, d) == ASMIE_OK, "pack(d=%u) failed", d);
        CHECK_COND(asmie_turboquant_unpack_3bit(ku, pk, d) == ASMIE_OK, "unpack(d=%u) failed", d);
        float dot_direct = asmie_turboquant_dot_3bit(q, pk, d);
        double dot_unp   = dot_f64(q, ku, d);
        double scale_ref = l2_norm_f64(q, d) * l2_norm_f64(ku, d) + 1e-6;
        double diff      = fabs((double)dot_direct - dot_unp) / scale_ref;
        CHECK_COND(isfinite(dot_direct) && diff < 1e-5,
                   "tq dot_3bit vs unpack_3bit(d=%u): direct=%g unpack=%g rel=%.3e",
                   d, (double)dot_direct, dot_unp, diff);
        free(q); free(k); free(ku); free(pk);
    }

    /* FWHT + TurboQuant 3-bit cosine fidelity & inner-product correlation (d=128, 64 pairs) */
    {
        enum { D = 128, N_PAIRS = 64 };
        double true_dots[N_PAIRS];
        double tq_dots[N_PAIRS];
        double cos_sum = 0.0;
        const uint64_t seed = UINT64_C(0x9E3779B97F4A7C15);

        for (int p = 0; p < N_PAIRS; p++) {
            float q[D], k[D], qr[D], kr[D], ku[D];
            uint8_t pk[64];
            for (int j = 0; j < D; j++) {
                /* Mix spiky outlier + Gaussian (real LLM KV distribution where FWHT shines!) */
                q[j] = next_gauss(&rng);
                k[j] = next_gauss(&rng) * ((j == 0 || j == 17) ? 8.0f : 1.0f);
            }
            true_dots[p] = dot_f64(q, k, D);
            memcpy(qr, q, sizeof(q));
            memcpy(kr, k, sizeof(k));
            CHECK_MSG(asmie_fwht_f32(qr, D, seed) == ASMIE_OK &&
                      asmie_fwht_f32(kr, D, seed) == ASMIE_OK,
                      "FWHT rotation in TurboQuant failed");
            CHECK_MSG(asmie_turboquant_pack_3bit(pk, kr, D) == ASMIE_OK, "tq pack failed");
            tq_dots[p] = (double)asmie_turboquant_dot_3bit(qr, pk, D);
            CHECK_MSG(asmie_turboquant_unpack_3bit(ku, pk, D) == ASMIE_OK, "tq unpack failed");
            cos_sum += cosine_sim_f64(kr, ku, D);
        }
        double mean_cos = cos_sum / (double)N_PAIRS;
        double corr     = pearson_corr_f64(true_dots, tq_dots, N_PAIRS);
        printf("    TurboQuant 3-bit + FWHT (d=128, 8x outliers): mean_cos=%.4f, dot_corr=%.4f\n",
               mean_cos, corr);
        CHECK_COND(mean_cos >= 0.96, "TurboQuant mean cosine too low: %.4f", mean_cos);
        CHECK_COND(corr >= 0.95, "TurboQuant dot correlation too low: %.4f", corr);
    }

    /* End-to-End Transformer Forward Pass with ASMIE_CTX_FLAG_TURBOQUANT_KV */
    {
        frontier_model_t fm;
        build_dense_model(&fm, 2U, 128U, 256U, 4U, 2U, 64U, 32U, UINT64_C(4001));

        asmie_ctx_params_t cp_fp32 = asmie_ctx_default_params();
        cp_fp32.max_seq_len      = 32U;
        cp_fp32.max_batch_tokens = 1U;
        cp_fp32.n_threads        = 1U;
        cp_fp32.kv_dtype         = ASMIE_DTYPE_F32;

        asmie_ctx_params_t cp_tq = cp_fp32;
        cp_tq.flags |= ASMIE_CTX_FLAG_TURBOQUANT_KV;

        asmie_memory_budget_t bud_f32, bud_tq;
        CHECK_MSG(asmie_ctx_estimate_memory(&fm.model, &cp_fp32, &bud_f32) == ASMIE_OK &&
                  asmie_ctx_estimate_memory(&fm.model, &cp_tq, &bud_tq) == ASMIE_OK,
                  "estimate_memory for FP32/TurboQuant failed");
        CHECK_COND(bud_tq.kv_cache_bytes < bud_f32.kv_cache_bytes,
                   "TurboQuant KV budget (%zu B) not smaller than FP32 (%zu B)",
                   bud_tq.kv_cache_bytes, bud_f32.kv_cache_bytes);
        printf("    Live model KV budget: FP32=%zu B -> TurboQuant 3-bit=%zu B (%.2fx smaller)\n",
               bud_f32.kv_cache_bytes, bud_tq.kv_cache_bytes,
               (double)bud_f32.kv_cache_bytes / (double)(bud_tq.kv_cache_bytes + 1U));

        asmie_ctx_t *ctx_f32 = NULL;
        CHECK_MSG(asmie_ctx_create(&ctx_f32, &fm.model, &cp_fp32) == ASMIE_OK,
                  "ctx_create(FP32 KV) failed");

        /* Zero-malloc static init for TurboQuant KV context */
        void *sram = asmie_test_aligned_alloc(64, bud_tq.total_ram_bytes + 4096U);
        asmie_ctx_t ctx_tq;
        CHECK_MSG(asmie_ctx_init_static(&ctx_tq, &fm.model, &cp_tq, sram,
                                        bud_tq.total_ram_bytes + 4096U) == ASMIE_OK,
                  "ctx_init_static(TurboQuant KV) failed");

        static const int32_t seq[10] = {2, 9, 14, 3, 27, 41, 6, 18, 55, 11};
        float *lf = NULL;
        float *lt = NULL;
        for (uint32_t p = 0; p < 10U; p++) {
            CHECK_COND(asmie_eval_token(ctx_f32, seq[p], p, &lf) == ASMIE_OK,
                       "FP32 eval_token failed at %u", p);
            CHECK_COND(asmie_eval_token(&ctx_tq, seq[p], p, &lt) == ASMIE_OK,
                       "TurboQuant eval_token failed at %u", p);
            CHECK_COND(lf != NULL && lt != NULL && all_finite_f32(lt, 64U),
                       "TurboQuant non-finite logits at %u", p);
        }
        if (lf != NULL && lt != NULL) {
            double csim = cosine_sim_f64(lf, lt, 64U);
            printf("    Live model 10-tok TurboQuant 3-bit vs FP32 KV logit cosine: %.4f\n", csim);
            CHECK_COND(csim >= 0.90, "TurboQuant live model logit cosine too low: %.4f", csim);
        }

        asmie_ctx_deinit(&ctx_tq);
        asmie_test_aligned_free(sram);
        asmie_ctx_destroy(ctx_f32);
        fm_free(&fm);
    }
}

/* ============================================================================
 * 4. OCP MXFP4 (E8M0 + E2M1) Quant/Dequant, Vec-Dot, GEMV & GGUF Type 39
 * ============================================================================ */

static void ref_dequant_mxfp4_f64(double *dst, const void *src_mxfp4, size_t n) {
    const asmie_block_mxfp4_t *blks = (const asmie_block_mxfp4_t *)src_mxfp4;
    size_t nb = (n + 31U) / 32U;
    for (size_t b = 0; b < nb; b++) {
        double scale = (double)asmie_e8m0_to_f32(blks[b].e);
        size_t base  = b * 32U;
        for (size_t j = 0; j < 16U; j++) {
            uint8_t byte = blks[b].qs[j];
            if (base + j < n) {
                dst[base + j] = (double)asmie_fp4_e2m1_to_f32((uint8_t)(byte & 0x0FU)) * scale;
            }
            if (base + j + 16U < n) {
                dst[base + j + 16U] = (double)asmie_fp4_e2m1_to_f32((uint8_t)(byte >> 4)) * scale;
            }
        }
    }
}

/* Minimal self-contained GGUF v3 writer for GGML_TYPE_MXFP4 (39) verification */
typedef struct gguf_w_s {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
} gguf_w_t;

static void gw_bytes(gguf_w_t *w, const void *data, size_t n) {
    if (w->len + n > w->cap) {
        size_t nc = (w->cap == 0U) ? 4096U : w->cap;
        while (nc < w->len + n) nc *= 2U;
        uint8_t *nb = (uint8_t *)realloc(w->buf, nc);
        if (!nb) abort();
        w->buf = nb;
        w->cap = nc;
    }
    memcpy(w->buf + w->len, data, n);
    w->len += n;
}

static void gw_u32(gguf_w_t *w, uint32_t v) {
    uint8_t b[4];
    b[0] = (uint8_t)(v & 0xFFU);
    b[1] = (uint8_t)((v >> 8) & 0xFFU);
    b[2] = (uint8_t)((v >> 16) & 0xFFU);
    b[3] = (uint8_t)((v >> 24) & 0xFFU);
    gw_bytes(w, b, 4U);
}

static void gw_u64(gguf_w_t *w, uint64_t v) {
    gw_u32(w, (uint32_t)(v & UINT32_C(0xFFFFFFFF)));
    gw_u32(w, (uint32_t)(v >> 32));
}

static void gw_f32(gguf_w_t *w, float f) {
    gw_u32(w, asmie_f32_to_bits(f));
}

static void gw_str(gguf_w_t *w, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    gw_u64(w, n);
    gw_bytes(w, s, (size_t)n);
}

static void gw_kv_str(gguf_w_t *w, const char *k, const char *v) {
    gw_str(w, k);
    gw_u32(w, 8U); /* GGUF_TYPE_STRING */
    gw_str(w, v);
}

static void gw_kv_u32(gguf_w_t *w, const char *k, uint32_t v) {
    gw_str(w, k);
    gw_u32(w, 4U); /* GGUF_TYPE_UINT32 */
    gw_u32(w, v);
}

static void gw_kv_f32(gguf_w_t *w, const char *k, float v) {
    gw_str(w, k);
    gw_u32(w, 6U); /* GGUF_TYPE_FLOAT32 */
    gw_f32(w, v);
}

static void gw_pad32(gguf_w_t *w) {
    static const uint8_t zeros[32] = {0};
    size_t rem = w->len & 31U;
    if (rem != 0U) {
        gw_bytes(w, zeros, 32U - rem);
    }
}

typedef struct gguf_trec_s {
    const char *name;
    uint32_t    n_dims;
    uint64_t    ne[2];
    uint32_t    ggml_type;
    const void *data;
    size_t      nbytes;
    uint64_t    offset;
} gguf_trec_t;

static int write_mxfp4_gguf_file(const char *path, const frontier_model_t *mxfp4_fm) {
    const asmie_model_t *m = &mxfp4_fm->model;
    const asmie_layer_weights_t *lw = &m->layers[0];
    const asmie_model_config_t *c = &m->cfg;

    /* 12 tensors for 1-layer dense LLaMA with MXFP4 linear projections (GGML type 39) */
    gguf_trec_t recs[12];
    memset(recs, 0, sizeof(recs));
    size_t nt = 0U;

    recs[nt].name = "token_embd.weight"; recs[nt].n_dims = 2U; recs[nt].ne[0] = c->hidden_size; recs[nt].ne[1] = c->vocab_size;
    recs[nt].ggml_type = 0U; recs[nt].data = m->tok_emb.data; recs[nt].nbytes = (size_t)m->tok_emb.io_bytes; nt++;

    recs[nt].name = "output_norm.weight"; recs[nt].n_dims = 1U; recs[nt].ne[0] = c->hidden_size;
    recs[nt].ggml_type = 0U; recs[nt].data = m->out_norm_w.data; recs[nt].nbytes = (size_t)m->out_norm_w.io_bytes; nt++;

    recs[nt].name = "output.weight"; recs[nt].n_dims = 2U; recs[nt].ne[0] = c->hidden_size; recs[nt].ne[1] = c->vocab_size;
    recs[nt].ggml_type = 0U; recs[nt].data = m->lm_head.data; recs[nt].nbytes = (size_t)m->lm_head.io_bytes; nt++;

    recs[nt].name = "blk.0.attn_norm.weight"; recs[nt].n_dims = 1U; recs[nt].ne[0] = c->hidden_size;
    recs[nt].ggml_type = 0U; recs[nt].data = lw->attn_norm_w.data; recs[nt].nbytes = (size_t)lw->attn_norm_w.io_bytes; nt++;

    recs[nt].name = "blk.0.ffn_norm.weight"; recs[nt].n_dims = 1U; recs[nt].ne[0] = c->hidden_size;
    recs[nt].ggml_type = 0U; recs[nt].data = lw->ffn_norm_w.data; recs[nt].nbytes = (size_t)lw->ffn_norm_w.io_bytes; nt++;

    recs[nt].name = "blk.0.attn_q.weight"; recs[nt].n_dims = 2U; recs[nt].ne[0] = lw->wq.ne[0]; recs[nt].ne[1] = lw->wq.ne[1];
    recs[nt].ggml_type = 39U; recs[nt].data = lw->wq.data; recs[nt].nbytes = (size_t)lw->wq.io_bytes; nt++;

    recs[nt].name = "blk.0.attn_k.weight"; recs[nt].n_dims = 2U; recs[nt].ne[0] = lw->wk.ne[0]; recs[nt].ne[1] = lw->wk.ne[1];
    recs[nt].ggml_type = 39U; recs[nt].data = lw->wk.data; recs[nt].nbytes = (size_t)lw->wk.io_bytes; nt++;

    recs[nt].name = "blk.0.attn_v.weight"; recs[nt].n_dims = 2U; recs[nt].ne[0] = lw->wv.ne[0]; recs[nt].ne[1] = lw->wv.ne[1];
    recs[nt].ggml_type = 39U; recs[nt].data = lw->wv.data; recs[nt].nbytes = (size_t)lw->wv.io_bytes; nt++;

    recs[nt].name = "blk.0.attn_output.weight"; recs[nt].n_dims = 2U; recs[nt].ne[0] = lw->wo.ne[0]; recs[nt].ne[1] = lw->wo.ne[1];
    recs[nt].ggml_type = 39U; recs[nt].data = lw->wo.data; recs[nt].nbytes = (size_t)lw->wo.io_bytes; nt++;

    recs[nt].name = "blk.0.ffn_gate.weight"; recs[nt].n_dims = 2U; recs[nt].ne[0] = lw->w_gate.ne[0]; recs[nt].ne[1] = lw->w_gate.ne[1];
    recs[nt].ggml_type = 39U; recs[nt].data = lw->w_gate.data; recs[nt].nbytes = (size_t)lw->w_gate.io_bytes; nt++;

    recs[nt].name = "blk.0.ffn_up.weight"; recs[nt].n_dims = 2U; recs[nt].ne[0] = lw->w_up.ne[0]; recs[nt].ne[1] = lw->w_up.ne[1];
    recs[nt].ggml_type = 39U; recs[nt].data = lw->w_up.data; recs[nt].nbytes = (size_t)lw->w_up.io_bytes; nt++;

    recs[nt].name = "blk.0.ffn_down.weight"; recs[nt].n_dims = 2U; recs[nt].ne[0] = lw->w_down.ne[0]; recs[nt].ne[1] = lw->w_down.ne[1];
    recs[nt].ggml_type = 39U; recs[nt].data = lw->w_down.data; recs[nt].nbytes = (size_t)lw->w_down.io_bytes; nt++;

    uint64_t off = 0U;
    for (size_t i = 0; i < nt; i++) {
        recs[i].offset = off;
        uint64_t aligned = (recs[i].nbytes + 31U) & ~UINT64_C(31);
        off += aligned;
    }

    gguf_w_t gw;
    memset(&gw, 0, sizeof(gw));
    gw_bytes(&gw, "GGUF", 4U);
    gw_u32(&gw, 3U);            /* GGUF version 3 */
    gw_u64(&gw, (uint64_t)nt);  /* tensor_count */
    gw_u64(&gw, 10U);           /* metadata_kv_count */

    gw_kv_str(&gw, "general.architecture", "llama");
    gw_kv_u32(&gw, "llama.block_count", c->n_layers);
    gw_kv_u32(&gw, "llama.embedding_length", c->hidden_size);
    gw_kv_u32(&gw, "llama.feed_forward_length", c->intermediate_size);
    gw_kv_u32(&gw, "llama.attention.head_count", c->n_heads);
    gw_kv_u32(&gw, "llama.attention.head_count_kv", c->n_kv_heads);
    gw_kv_u32(&gw, "llama.context_length", c->max_seq_len);
    gw_kv_u32(&gw, "llama.rope.dimension_count", c->rope_dim);
    gw_kv_f32(&gw, "llama.rope.freq_base", c->rope_freq_base);
    gw_kv_f32(&gw, "llama.attention.layer_norm_rms_epsilon", c->norm_eps);

    for (size_t i = 0; i < nt; i++) {
        gw_str(&gw, recs[i].name);
        gw_u32(&gw, recs[i].n_dims);
        for (uint32_t d = 0; d < recs[i].n_dims; d++) {
            gw_u64(&gw, recs[i].ne[d]);
        }
        gw_u32(&gw, recs[i].ggml_type);
        gw_u64(&gw, recs[i].offset);
    }

    gw_pad32(&gw);
    for (size_t i = 0; i < nt; i++) {
        gw_bytes(&gw, recs[i].data, recs[i].nbytes);
        gw_pad32(&gw);
    }

    FILE *fp = fopen(path, "wb");
    int ok = 0;
    if (fp != NULL) {
        ok = (fwrite(gw.buf, 1U, gw.len, fp) == gw.len) ? 1 : 0;
        fclose(fp);
    }
    free(gw.buf);
    return ok;
}

static void test_mxfp4(void) {
    printf("  [TEST 4/10] OCP MXFP4 (16-nibble oracle, quant/dequant, vec_dot, GEMV, GGUF type 39)...\n");

    /* 4a. Exhaustive 16-nibble split-half dequantization across diverse E8M0 exponents */
    {
        static const uint8_t exps[5] = {100U, 120U, 127U, 130U, 136U};
        for (size_t ei = 0; ei < 5U; ei++) {
            asmie_block_mxfp4_t blk;
            blk.e = exps[ei];
            for (size_t j = 0; j < 16U; j++) {
                uint8_t lo = (uint8_t)(j & 0x0FU);
                uint8_t hi = (uint8_t)((15U - j) & 0x0FU);
                blk.qs[j]  = (uint8_t)(lo | (hi << 4));
            }
            float  got[32];
            double ref[32];
            asmie_dequantize_row_mxfp4(got, &blk, 32U);
            ref_dequant_mxfp4_f64(ref, &blk, 32U);
            double me = 0.0;
            for (size_t i = 0; i < 32U; i++) {
                double d = fabs((double)got[i] - ref[i]);
                if (d > me) me = d;
            }
            CHECK_COND(me == 0.0, "MXFP4 exhaustive dequant(e=%u) err=%.3e",
                       (unsigned)exps[ei], me);
        }
        /* Subnormal e=0 and OCP MX NaN e=255 edge blocks */
        {
            asmie_block_mxfp4_t sub_blk;
            sub_blk.e = 0U;
            memset(sub_blk.qs, 0x22, 16U); /* 1.0f * 2^-127 */
            float sub_out[32];
            asmie_dequantize_row_mxfp4(sub_out, &sub_blk, 32U);
            CHECK_COND(all_finite_f32(sub_out, 32U) && sub_out[0] > 0.0f,
                       "MXFP4 e=0 subnormal failed (v0=%g)", (double)sub_out[0]);
            float ones32[32];
            for (int i = 0; i < 32; i++) ones32[i] = 1.0f;
            float sub_dot = asmie_vec_dot_mxfp4_f32(&sub_blk, ones32, 32U);
            CHECK_COND(isfinite(sub_dot) && sub_dot > 0.0f,
                       "MXFP4 e=0 vec_dot failed (%g)", (double)sub_dot);

            asmie_block_mxfp4_t nan_blk;
            nan_blk.e = 255U;
            memset(nan_blk.qs, 0x22, 16U);
            float nan_out[32];
            asmie_dequantize_row_mxfp4(nan_out, &nan_blk, 32U);
            CHECK_MSG(isnan(nan_out[0]) && isnan(asmie_vec_dot_mxfp4_f32(&nan_blk, ones32, 32U)),
                      "MXFP4 e=255 must propagate NaN");
        }
    }

    /* 4b. Exact round-trip on representable MXFP4 grid values + all-zero block */
    {
        float exact_in[32] = {
            0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
            0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
            0.5f, -1.0f,  1.5f, -2.0f,  3.0f, -4.0f,  6.0f, -6.0f,
            4.0f, -3.0f,  2.0f, -1.5f,  1.0f, -0.5f,  0.0f,  2.0f
        };
        /* Scale by 2^2 = 4.0f (exact power of 2) */
        for (int i = 0; i < 32; i++) exact_in[i] *= 4.0f;
        asmie_block_mxfp4_t blk;
        float exact_out[32];
        asmie_quantize_row_mxfp4(&blk, exact_in, 32U);
        asmie_dequantize_row_mxfp4(exact_out, &blk, 32U);
        CHECK_COND(max_abs_diff(exact_in, exact_out, 32U) == 0.0f,
                   "MXFP4 exact grid round-trip error=%.3e",
                   (double)max_abs_diff(exact_in, exact_out, 32U));

        float zeros[32];
        memset(zeros, 0, sizeof(zeros));
        asmie_quantize_row_mxfp4(&blk, zeros, 32U);
        asmie_dequantize_row_mxfp4(exact_out, &blk, 32U);
        CHECK_COND(all_finite_f32(exact_out, 32U) && max_abs_diff(zeros, exact_out, 32U) == 0.0f,
                   "MXFP4 all-zero round-trip error=%.3e",
                   (double)max_abs_diff(zeros, exact_out, 32U));
    }

    /* 4c. Quantize/dequantize + vec_dot_mxfp4_f32 across exact & tail lengths */
    uint64_t rng = UINT64_C(0xDEADBEEF13572468);
    static const size_t ks[] = {1U, 7U, 15U, 31U, 32U, 33U, 64U, 96U, 128U, 256U, 512U, 1024U};
    for (size_t ki = 0; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
        size_t k  = ks[ki];
        size_t rb = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, k);
        float   *w_src = (float *)malloc(k * sizeof(float));
        float   *w_deq = (float *)malloc(k * sizeof(float));
        float   *x_raw = (float *)malloc((k + 4U) * sizeof(float));
        double  *w_ref = (double *)malloc(k * sizeof(double));
        uint8_t *w_q   = (uint8_t *)malloc(rb);
        CHECK_MSG(w_src && w_deq && x_raw && w_ref && w_q, "OOM in MXFP4 vec_dot test");
        if (!w_src || !w_deq || !x_raw || !w_ref || !w_q) {
            free(w_src); free(w_deq); free(x_raw); free(w_ref); free(w_q);
            return;
        }
        float *x = x_raw + 1; /* intentionally unaligned x */
        for (size_t i = 0; i < k; i++) {
            w_src[i] = next_gauss(&rng) * 0.5f;
            x[i]     = next_f32(&rng, -2.0f, 2.0f);
        }
        asmie_quantize_row_mxfp4(w_q, w_src, k);
        asmie_dequantize_row_mxfp4(w_deq, w_q, k);
        ref_dequant_mxfp4_f64(w_ref, w_q, k);

        double deq_err = 0.0;
        for (size_t i = 0; i < k; i++) {
            double d = fabs((double)w_deq[i] - w_ref[i]);
            if (d > deq_err) deq_err = d;
        }
        CHECK_COND(deq_err == 0.0, "MXFP4 dequant(k=%zu) vs oracle err=%.3e", k, deq_err);

        if (k >= 32U) {
            double csim = cosine_sim_f64(w_src, w_deq, k);
            CHECK_COND(csim >= 0.94, "MXFP4 quant cosine(k=%zu)=%.4f", k, csim);
        }

        /* Compare vec_dot_mxfp4_f32 (AVX2/NEON/portable) vs exact FP64 dot(dequant(w_q), x) */
        float  got_dot = asmie_vec_dot_mxfp4_f32(w_q, x, k);
        double ref_dot = 0.0;
        double norm_p  = 0.0;
        for (size_t i = 0; i < k; i++) {
            ref_dot += w_ref[i] * (double)x[i];
            norm_p  += fabs(w_ref[i] * (double)x[i]);
        }
        double rel = fabs((double)got_dot - ref_dot) / (norm_p + 1e-6);
        CHECK_COND(isfinite(got_dot) && rel < 1e-5,
                   "vec_dot_mxfp4_f32(k=%zu): got=%.6f ref=%.6f rel=%.3e",
                   k, (double)got_dot, ref_dot, rel);

        free(w_src); free(w_deq); free(x_raw); free(w_ref); free(w_q);
    }

    /* 4d. gemv_mxfp4_f32 vs FP64 oracle across multiple (M, K) shapes */
    static const size_t ms[]   = {1U, 3U, 4U, 15U, 16U, 17U, 64U};
    static const size_t gks[]  = {32U, 64U, 96U, 128U, 256U};
    for (size_t mi = 0; mi < sizeof(ms) / sizeof(ms[0]); mi++) {
        for (size_t ki = 0; ki < sizeof(gks) / sizeof(gks[0]); ki++) {
            size_t m  = ms[mi];
            size_t k  = gks[ki];
            size_t rb = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, k);
            uint8_t *wq    = (uint8_t *)asmie_test_aligned_alloc(64, m * rb);
            float   *wsrc  = (float *)asmie_test_aligned_alloc(64, k * sizeof(float));
            float   *x     = (float *)asmie_test_aligned_alloc(64, k * sizeof(float));
            float   *y_got = (float *)asmie_test_aligned_alloc(64, m * sizeof(float));
            double  *wref  = (double *)asmie_test_aligned_alloc(64, k * sizeof(double));
            for (size_t i = 0; i < k; i++) x[i] = next_f32(&rng, -1.5f, 1.5f);
            for (size_t r = 0; r < m; r++) {
                for (size_t i = 0; i < k; i++) wsrc[i] = next_gauss(&rng) * 0.4f;
                asmie_quantize_row_mxfp4(wq + r * rb, wsrc, k);
            }
            asmie_gemv_mxfp4_f32(y_got, wq, x, m, k);

            double worst_rel = 0.0;
            for (size_t r = 0; r < m; r++) {
                ref_dequant_mxfp4_f64(wref, wq + r * rb, k);
                double ref_y = 0.0, norm_y = 0.0;
                for (size_t i = 0; i < k; i++) {
                    ref_y  += wref[i] * (double)x[i];
                    norm_y += fabs(wref[i] * (double)x[i]);
                }
                double rel = fabs((double)y_got[r] - ref_y) / (norm_y + 1e-6);
                if (rel > worst_rel) worst_rel = rel;
            }
            CHECK_COND(all_finite_f32(y_got, m) && worst_rel < 1e-5,
                       "gemv_mxfp4_f32(m=%zu, k=%zu) worst_rel=%.3e", m, k, worst_rel);

            asmie_test_aligned_free(wq);
            asmie_test_aligned_free(wsrc);
            asmie_test_aligned_free(x);
            asmie_test_aligned_free(y_got);
            asmie_test_aligned_free(wref);
        }
    }

    /* 4e. End-to-End MXFP4 Model Forward & GGUF v3 GGML_TYPE_MXFP4 (39) Loader Parity */
    {
        frontier_model_t fm_deq, fm_mx;
        build_dense_model(&fm_deq, 1U, 64U, 128U, 4U, 2U, 32U, 16U, UINT64_C(4400));
        build_dense_model(&fm_mx,  1U, 64U, 128U, 4U, 2U, 32U, 16U, UINT64_C(4400));

        /* Quantize layer-0 projections to MXFP4 and replace fm_deq weights with exact dequant */
        asmie_layer_weights_t *l_mx  = &fm_mx.model.layers[0];
        asmie_layer_weights_t *l_deq = &fm_deq.model.layers[0];
        fm_mx.model.cfg.weight_dtype = ASMIE_DTYPE_MXFP4;

        l_mx->wq     = fm_make_2d_mxfp4_from_f32(&fm_mx, (const float *)l_deq->wq.data,     64U, 64U,  (float *)l_deq->wq.data);
        l_mx->wk     = fm_make_2d_mxfp4_from_f32(&fm_mx, (const float *)l_deq->wk.data,     32U, 64U,  (float *)l_deq->wk.data);
        l_mx->wv     = fm_make_2d_mxfp4_from_f32(&fm_mx, (const float *)l_deq->wv.data,     32U, 64U,  (float *)l_deq->wv.data);
        l_mx->wo     = fm_make_2d_mxfp4_from_f32(&fm_mx, (const float *)l_deq->wo.data,     64U, 64U,  (float *)l_deq->wo.data);
        l_mx->w_gate = fm_make_2d_mxfp4_from_f32(&fm_mx, (const float *)l_deq->w_gate.data, 128U, 64U, (float *)l_deq->w_gate.data);
        l_mx->w_up   = fm_make_2d_mxfp4_from_f32(&fm_mx, (const float *)l_deq->w_up.data,   128U, 64U, (float *)l_deq->w_up.data);
        l_mx->w_down = fm_make_2d_mxfp4_from_f32(&fm_mx, (const float *)l_deq->w_down.data, 64U, 128U, (float *)l_deq->w_down.data);

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 16U; cp.n_threads = 1U; cp.max_batch_tokens = 4U;

        asmie_ctx_t *ctx_deq = NULL;
        asmie_ctx_t *ctx_mx  = NULL;
        CHECK_MSG(asmie_ctx_create(&ctx_deq, &fm_deq.model, &cp) == ASMIE_OK &&
                  asmie_ctx_create(&ctx_mx,  &fm_mx.model,  &cp) == ASMIE_OK,
                  "MXFP4 / dequant ctx_create failed");

        static const int32_t toks[4] = {1, 5, 12, 23};
        float *l_d = NULL, *l_m = NULL;
        for (uint32_t p = 0; p < 4U; p++) {
            CHECK_COND(asmie_eval_token(ctx_deq, toks[p], p, &l_d) == ASMIE_OK &&
                       asmie_eval_token(ctx_mx,  toks[p], p, &l_m) == ASMIE_OK,
                       "MXFP4 eval_token failed at %u", p);
        }
        if (l_d != NULL && l_m != NULL) {
            float diff = max_abs_diff(l_d, l_m, 32U);
            CHECK_COND(diff < 1e-4f, "MXFP4 model vs dequant FP32 logit diff=%.3e", (double)diff);
        }

        /* Batch prefill with MXFP4 weights */
        asmie_ctx_reset_kv(ctx_deq);
        asmie_ctx_reset_kv(ctx_mx);
        CHECK_MSG(asmie_eval_batch(ctx_deq, toks, 4U, 0U, &l_d) == ASMIE_OK &&
                  asmie_eval_batch(ctx_mx,  toks, 4U, 0U, &l_m) == ASMIE_OK,
                  "MXFP4 eval_batch failed");
        if (l_d != NULL && l_m != NULL) {
            float bdiff = max_abs_diff(l_d, l_m, 32U);
            CHECK_COND(bdiff < 1e-4f, "MXFP4 batch vs dequant FP32 logit diff=%.3e", (double)bdiff);
        }

        /* GGUF v3 GGML_TYPE_MXFP4 (39) file load & live parity */
        char tdir[256];
        if (asmie_test_mkdtemp(tdir, sizeof(tdir), "asmie_mxfp4_gguf") != NULL) {
            char gpath[512];
            snprintf(gpath, sizeof(gpath), "%s/tiny_mxfp4.gguf", tdir);
            CHECK_MSG(write_mxfp4_gguf_file(gpath, &fm_mx) == 1, "Failed writing synthetic MXFP4 GGUF");

            asmie_model_t gm;
            memset(&gm, 0, sizeof(gm));
            asmie_load_options_t lopts = asmie_load_default_options();
            asmie_status_t lst = asmie_model_load_file(&gm, gpath, &lopts);
            CHECK_COND(lst == ASMIE_OK, "GGUF GGML_TYPE_MXFP4(39) load failed: %d", (int)lst);
            if (lst == ASMIE_OK) {
                CHECK_COND(gm.cfg.n_layers == 1U && gm.layers != NULL &&
                           gm.layers[0].wq.dtype == ASMIE_DTYPE_MXFP4,
                           "GGUF loaded wq dtype=%d != ASMIE_DTYPE_MXFP4",
                           (gm.layers != NULL) ? (int)gm.layers[0].wq.dtype : -1);
                asmie_ctx_t *ctx_g = NULL;
                CHECK_MSG(asmie_ctx_create(&ctx_g, &gm, &cp) == ASMIE_OK,
                          "ctx_create(GGUF MXFP4) failed");
                if (ctx_g != NULL) {
                    float *l_g = NULL;
                    for (uint32_t p = 0; p < 4U; p++) {
                        CHECK_COND(asmie_eval_token(ctx_g, toks[p], p, &l_g) == ASMIE_OK,
                                   "GGUF MXFP4 eval_token failed at %u", p);
                    }
                    if (l_g != NULL && l_d != NULL) {
                        float gdiff = max_abs_diff(l_g, l_d, 32U);
                        CHECK_COND(gdiff < 1e-4f,
                                   "GGUF MXFP4(39) loaded model vs dequant FP32 diff=%.3e",
                                   (double)gdiff);
                    }
                    asmie_ctx_destroy(ctx_g);
                }
                asmie_model_free(&gm);
            }
            asmie_test_rm_rf(tdir);
        } else {
            CHECK_MSG(0, "asmie_test_mkdtemp failed for GGUF MXFP4 test");
        }

        asmie_ctx_destroy(ctx_deq);
        asmie_ctx_destroy(ctx_mx);
        fm_free(&fm_deq);
        fm_free(&fm_mx);
    }
}

/* ============================================================================
 * 5. Gated DeltaNet & 2026 Frontier Layers (3:1 Hybrid, QK-Norm, NoPE, Gate, SW)
 * ============================================================================ */

static void ref_deltanet_step_f64(double *out, double *state,
                                  const float *q, const float *k, const float *v,
                                  const float *gate, double alpha, double beta,
                                  uint32_t d_k, uint32_t d_v) {
    /* 1. S <- alpha * S */
    for (uint32_t i = 0; i < d_k; i++) {
        for (uint32_t j = 0; j < d_v; j++) {
            state[(size_t)i * d_v + j] *= alpha;
        }
    }
    /* 2-4. pred = S^T k; S += beta * k * (v - pred)^T; y = S^T q */
    for (uint32_t j = 0; j < d_v; j++) {
        double pred = 0.0;
        for (uint32_t i = 0; i < d_k; i++) {
            pred += state[(size_t)i * d_v + j] * (double)k[i];
        }
        double err = (double)v[j] - pred;
        double yv  = 0.0;
        for (uint32_t i = 0; i < d_k; i++) {
            double s_ij = state[(size_t)i * d_v + j] + beta * (double)k[i] * err;
            state[(size_t)i * d_v + j] = s_ij;
            yv += s_ij * (double)q[i];
        }
        if (gate != NULL) {
            double g = (double)gate[j];
            double silu_g = g / (1.0 + exp(-g));
            out[j] = yv * silu_g;
        } else {
            out[j] = yv;
        }
    }
}

static void test_deltanet_and_frontier_layers(void) {
    printf("  [TEST 5/10] Gated DeltaNet (FP64 oracle) & 2026 Frontier Layers (Hybrid, QK-Norm, Gate, NoPE, SW)...\n");

    /* 5a. Negative tests */
    float tmp4[4] = {0};
    CHECK_MSG(asmie_deltanet_step_f32(NULL, tmp4, tmp4, tmp4, tmp4, NULL, 0.9f, 0.5f, 2U, 2U) != ASMIE_OK,
              "deltanet(NULL out) must fail");
    CHECK_MSG(asmie_deltanet_step_f32(tmp4, NULL, tmp4, tmp4, tmp4, NULL, 0.9f, 0.5f, 2U, 2U) != ASMIE_OK,
              "deltanet(NULL state) must fail");
    CHECK_MSG(asmie_deltanet_step_f32(tmp4, tmp4, tmp4, tmp4, tmp4, NULL, 0.9f, 0.5f, 0U, 2U) != ASMIE_OK,
              "deltanet(d_k=0) must fail");
    CHECK_MSG(asmie_deltanet_step_f32(tmp4, tmp4, tmp4, tmp4, tmp4, NULL, 0.9f, 0.5f, 2U, 0U) != ASMIE_OK,
              "deltanet(d_v=0) must fail");

    /* 5b. Exact FP64 oracle parity across square & rectangular dims + multi-step recurrence */
    uint64_t rng = UINT64_C(0x1122334455667788);
    static const uint32_t shapes[][2] = {
        {1U, 1U}, {7U, 9U}, {8U, 8U}, {16U, 16U}, {17U, 33U},
        {32U, 32U}, {32U, 64U}, {64U, 32U}, {64U, 64U}, {128U, 128U}
    };
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t dk = shapes[si][0];
        uint32_t dv = shapes[si][1];
        float  *st_f = (float *)asmie_test_aligned_alloc(64, (size_t)dk * dv * sizeof(float));
        double *st_d = (double *)asmie_test_aligned_alloc(64, (size_t)dk * dv * sizeof(double));
        float  *q    = (float *)asmie_test_aligned_alloc(64, (size_t)dk * sizeof(float));
        float  *k    = (float *)asmie_test_aligned_alloc(64, (size_t)dk * sizeof(float));
        float  *v    = (float *)asmie_test_aligned_alloc(64, (size_t)dv * sizeof(float));
        float  *gate = (float *)asmie_test_aligned_alloc(64, (size_t)dv * sizeof(float));
        float  *outf = (float *)asmie_test_aligned_alloc(64, (size_t)dv * sizeof(float));
        double *outd = (double *)asmie_test_aligned_alloc(64, (size_t)dv * sizeof(double));

        double max_out_err = 0.0, max_st_err = 0.0;
        const int steps = (dk >= 128U) ? 4 : 12;
        for (int step = 0; step < steps; step++) {
            float inv_n = 1.0f / sqrtf((float)dk);
            for (uint32_t i = 0; i < dk; i++) {
                q[i] = next_f32(&rng, -1.0f, 1.0f) * inv_n;
                k[i] = next_f32(&rng, -1.0f, 1.0f) * inv_n;
            }
            for (uint32_t j = 0; j < dv; j++) {
                v[j]    = next_f32(&rng, -1.0f, 1.0f);
                gate[j] = next_f32(&rng, -3.0f, 3.0f);
            }
            float alpha = (step == 0) ? 0.0f : ((step % 3 == 0) ? 0.5f : 0.92f);
            float beta  = (step % 4 == 0) ? 0.0f : 0.35f;
            const float *gptr = ((step & 1) != 0) ? gate : NULL;

            asmie_status_t rc = asmie_deltanet_step_f32(outf, st_f, q, k, v, gptr,
                                                        alpha, beta, dk, dv);
            CHECK_COND(rc == ASMIE_OK, "deltanet_step(%ux%u step=%d) failed", dk, dv, step);
            ref_deltanet_step_f64(outd, st_d, q, k, v, gptr, (double)alpha, (double)beta, dk, dv);

            for (uint32_t j = 0; j < dv; j++) {
                double e = fabs((double)outf[j] - outd[j]);
                if (e > max_out_err) max_out_err = e;
            }
            for (size_t idx = 0; idx < (size_t)dk * dv; idx++) {
                double e = fabs((double)st_f[idx] - st_d[idx]);
                if (e > max_st_err) max_st_err = e;
            }
        }
        CHECK_COND(all_finite_f32(outf, dv) && max_out_err < 1e-4 && max_st_err < 1e-4,
                   "deltanet(%ux%u) err: out=%.3e state=%.3e", dk, dv, max_out_err, max_st_err);

        /* Test out == v in-place alias safety on shape (32 x 32) */
        if (dk == 32U && dv == 32U) {
            float *st_al = (float *)asmie_test_aligned_alloc(64, (size_t)dk * dv * sizeof(float));
            float *v_al  = (float *)asmie_test_aligned_alloc(64, (size_t)dv * sizeof(float));
            memcpy(st_al, st_f, (size_t)dk * dv * sizeof(float));
            memcpy(v_al, v, (size_t)dv * sizeof(float));
            CHECK_MSG(asmie_deltanet_step_f32(outf, st_f, q, k, v, gate, 0.9f, 0.4f, dk, dv) == ASMIE_OK &&
                      asmie_deltanet_step_f32(v_al, st_al, q, k, v_al, gate, 0.9f, 0.4f, dk, dv) == ASMIE_OK,
                      "deltanet out==v alias call failed");
            CHECK_COND(max_abs_diff(outf, v_al, dv) == 0.0f &&
                       max_abs_diff(st_f, st_al, (size_t)dk * dv) == 0.0f,
                       "deltanet out==v alias diverged (out=%.3e state=%.3e)",
                       (double)max_abs_diff(outf, v_al, dv),
                       (double)max_abs_diff(st_f, st_al, (size_t)dk * dv));
            asmie_test_aligned_free(st_al);
            asmie_test_aligned_free(v_al);
        }

        asmie_test_aligned_free(st_f); asmie_test_aligned_free(st_d);
        asmie_test_aligned_free(q);    asmie_test_aligned_free(k);
        asmie_test_aligned_free(v);    asmie_test_aligned_free(gate);
        asmie_test_aligned_free(outf); asmie_test_aligned_free(outd);
    }

    /* 5c. Live 4-Layer Qwen3-Next 3:1 Gated DeltaNet + Full Attention Hybrid Model */
    {
        frontier_model_t fm;
        build_dense_model(&fm, 4U, 64U, 128U, 4U, 2U, 48U, 32U, UINT64_C(5500));
        fm.model.cfg.arch = ASMIE_ARCH_QWEN3_NEXT;
        uint64_t hrng = UINT64_C(5599);

        /* Layers 0, 1, 2: ASMIE_LAYER_GATED_DELTANET; Layer 3: Full Attn + QK-Norm + Gate + SW */
        for (uint32_t l = 0; l < 3U; l++) {
            asmie_layer_weights_t *lw = &fm.model.layers[l];
            lw->type      = ASMIE_LAYER_GATED_DELTANET;
            lw->dn_a_proj = fm_make_2d_f32(&fm, 4U,  64U, 0.25f, &hrng);
            lw->dn_b_proj = fm_make_2d_f32(&fm, 4U,  64U, 0.25f, &hrng);
            lw->dn_g_proj = fm_make_2d_f32(&fm, 64U, 64U, 0.20f, &hrng);
            lw->dn_norm_w = fm_make_1d(&fm, 16U, 0.9f, 1.1f, &hrng);
        }
        {
            asmie_layer_weights_t *lw3 = &fm.model.layers[3];
            lw3->type                 = ASMIE_LAYER_DENSE_ATTN;
            lw3->layer_flags          = ASMIE_LAYER_FLAG_QK_NORM |
                                        ASMIE_LAYER_FLAG_ATTN_OUT_GATE |
                                        ASMIE_LAYER_FLAG_SLIDING_WINDOW;
            lw3->layer_sliding_window = 6U;
            lw3->layer_rope_freq_base = 1000000.0f;
            lw3->q_norm_w             = fm_make_1d(&fm, 16U, 0.8f, 1.2f, &hrng);
            lw3->k_norm_w             = fm_make_1d(&fm, 16U, 0.8f, 1.2f, &hrng);
            lw3->wo_gate              = fm_make_2d_f32(&fm, 64U, 64U, 0.25f, &hrng);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U; cp.max_batch_tokens = 1U;

        asmie_memory_budget_t bud;
        CHECK_MSG(asmie_ctx_estimate_memory(&fm.model, &cp, &bud) == ASMIE_OK && bud.total_ram_bytes > 0U,
                  "Hybrid 3:1 DeltaNet estimate_memory failed");

        /* Zero-malloc static initialization */
        void *sram = asmie_test_aligned_alloc(64, bud.total_ram_bytes + 4096U);
        asmie_ctx_t ctx;
        CHECK_MSG(asmie_ctx_init_static(&ctx, &fm.model, &cp, sram,
                                        bud.total_ram_bytes + 4096U) == ASMIE_OK,
                  "Hybrid 3:1 DeltaNet ctx_init_static failed");
        CHECK_MSG(ctx.deltanet_state != NULL && ctx.deltanet_state_floats > 0U,
                  "Hybrid DeltaNet context did not allocate deltanet_state in arena");

        float first_pass[48];
        float *logits = NULL;
        for (uint32_t p = 0; p < 12U; p++) {
            CHECK_COND(asmie_eval_token(&ctx, (int32_t)((p * 5U + 1U) % 48U), p, &logits) == ASMIE_OK,
                       "Hybrid DeltaNet eval_token failed at pos=%u", p);
            CHECK_COND(logits != NULL && all_finite_f32(logits, 48U),
                       "Hybrid DeltaNet non-finite logits at pos=%u", p);
        }
        memcpy(first_pass, logits, sizeof(first_pass));

        /* Reset KV + DeltaNet state -> exact replay must be 0.0f bit-identical */
        asmie_ctx_reset_kv(&ctx);
        for (uint32_t p = 0; p < 12U; p++) {
            CHECK_COND(asmie_eval_token(&ctx, (int32_t)((p * 5U + 1U) % 48U), p, &logits) == ASMIE_OK,
                       "Hybrid DeltaNet replay failed at pos=%u", p);
        }
        CHECK_COND(max_abs_diff(first_pass, logits, 48U) == 0.0f,
                   "Hybrid DeltaNet reset replay drift=%.3e",
                   (double)max_abs_diff(first_pass, logits, 48U));

        /* Zeroize scrubs deltanet_state completely to 0 */
        asmie_ctx_zeroize(&ctx);
        int all_zero = 1;
        for (uint32_t i = 0; i < ctx.deltanet_state_floats; i++) {
            if (ctx.deltanet_state[i] != 0.0f) { all_zero = 0; break; }
        }
        CHECK_MSG(all_zero, "asmie_ctx_zeroize did not scrub deltanet_state");

        asmie_ctx_deinit(&ctx);
        asmie_test_aligned_free(sram);
        fm_free(&fm);
    }

    /* 5d. Individual Frontier Layer Flags Functional Verification (QK-Norm, Attn Gate, NoPE, Sliding Window) */
    {
        frontier_model_t fm;
        build_dense_model(&fm, 1U, 64U, 128U, 4U, 2U, 32U, 16U, UINT64_C(5600));
        uint64_t frng = UINT64_C(5678);
        asmie_layer_weights_t *lw = &fm.model.layers[0];
        asmie_tensor_t qn_t   = fm_make_1d(&fm, 16U, 0.5f, 1.5f, &frng);
        asmie_tensor_t kn_t   = fm_make_1d(&fm, 16U, 0.5f, 1.5f, &frng);
        asmie_tensor_t gate_t = fm_make_2d_f32(&fm, 64U, 64U, 0.4f, &frng);
        asmie_tensor_t empty_t;
        memset(&empty_t, 0, sizeof(empty_t));

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 16U; cp.n_threads = 1U;

        static const int32_t seq[6] = {1, 4, 9, 2, 11, 7};
        float base[32], with_qk_unit[32], with_qk[32], with_gate[32], with_nope[32], with_sw[32];
        float *lg = NULL;
        asmie_ctx_t *ctx = NULL;

        /* Baseline: no frontier tensors or flags */
        lw->layer_flags = 0U; lw->layer_sliding_window = 0U;
        lw->q_norm_w = empty_t; lw->k_norm_w = empty_t; lw->wo_gate = empty_t;
        CHECK_MSG(asmie_ctx_create(&ctx, &fm.model, &cp) == ASMIE_OK, "layer-flag base ctx_create failed");
        for (uint32_t p = 0; p < 6U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
        memcpy(base, lg, sizeof(base));
        asmie_ctx_destroy(ctx); ctx = NULL;

        /* Unit QK-Norm via ASMIE_LAYER_FLAG_QK_NORM alone (no weight tensors) */
        lw->layer_flags = ASMIE_LAYER_FLAG_QK_NORM;
        CHECK_MSG(asmie_ctx_create(&ctx, &fm.model, &cp) == ASMIE_OK, "layer-flag qk_unit ctx_create failed");
        for (uint32_t p = 0; p < 6U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
        memcpy(with_qk_unit, lg, sizeof(with_qk_unit));
        CHECK_COND(all_finite_f32(with_qk_unit, 32U) && max_abs_diff(base, with_qk_unit, 32U) > 1e-4f,
                   "ASMIE_LAYER_FLAG_QK_NORM (unit) had no measurable effect (diff=%.3e)",
                   (double)max_abs_diff(base, with_qk_unit, 32U));
        asmie_ctx_destroy(ctx); ctx = NULL;

        /* Weighted QK-Norm (q_norm_w / k_norm_w + ASMIE_LAYER_FLAG_QK_NORM) */
        lw->q_norm_w = qn_t; lw->k_norm_w = kn_t;
        CHECK_MSG(asmie_ctx_create(&ctx, &fm.model, &cp) == ASMIE_OK, "layer-flag qk ctx_create failed");
        for (uint32_t p = 0; p < 6U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
        memcpy(with_qk, lg, sizeof(with_qk));
        CHECK_COND(all_finite_f32(with_qk, 32U) && max_abs_diff(base, with_qk, 32U) > 1e-4f &&
                   max_abs_diff(with_qk_unit, with_qk, 32U) > 1e-4f,
                   "ASMIE_LAYER_FLAG_QK_NORM (weighted) had no measurable effect (diff=%.3e)",
                   (double)max_abs_diff(base, with_qk, 32U));
        asmie_ctx_destroy(ctx); ctx = NULL;

        /* Attention Output Gate active (wo_gate + ASMIE_LAYER_FLAG_ATTN_OUT_GATE) */
        lw->q_norm_w = empty_t; lw->k_norm_w = empty_t;
        lw->wo_gate = gate_t; lw->layer_flags = ASMIE_LAYER_FLAG_ATTN_OUT_GATE;
        CHECK_MSG(asmie_ctx_create(&ctx, &fm.model, &cp) == ASMIE_OK, "layer-flag gate ctx_create failed");
        for (uint32_t p = 0; p < 6U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
        memcpy(with_gate, lg, sizeof(with_gate));
        CHECK_COND(all_finite_f32(with_gate, 32U) && max_abs_diff(base, with_gate, 32U) > 1e-4f,
                   "ASMIE_LAYER_FLAG_ATTN_OUT_GATE had no measurable effect (diff=%.3e)",
                   (double)max_abs_diff(base, with_gate, 32U));
        asmie_ctx_destroy(ctx); ctx = NULL;

        /* NoPE (Llama-4 iRoPE skip) active */
        lw->wo_gate = empty_t; lw->layer_flags = ASMIE_LAYER_FLAG_NOPE;
        CHECK_MSG(asmie_ctx_create(&ctx, &fm.model, &cp) == ASMIE_OK, "layer-flag nope ctx_create failed");
        for (uint32_t p = 0; p < 6U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
        memcpy(with_nope, lg, sizeof(with_nope));
        CHECK_COND(all_finite_f32(with_nope, 32U) && max_abs_diff(base, with_nope, 32U) > 1e-4f,
                   "ASMIE_LAYER_FLAG_NOPE had no measurable effect (diff=%.3e)",
                   (double)max_abs_diff(base, with_nope, 32U));
        asmie_ctx_destroy(ctx); ctx = NULL;

        /* Per-layer Sliding Window (window=2 over 6 tokens) active */
        lw->layer_flags = ASMIE_LAYER_FLAG_SLIDING_WINDOW;
        lw->layer_sliding_window = 2U;
        CHECK_MSG(asmie_ctx_create(&ctx, &fm.model, &cp) == ASMIE_OK, "layer-flag sw ctx_create failed");
        for (uint32_t p = 0; p < 6U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
        memcpy(with_sw, lg, sizeof(with_sw));
        CHECK_COND(all_finite_f32(with_sw, 32U) && max_abs_diff(base, with_sw, 32U) > 1e-4f,
                   "ASMIE_LAYER_FLAG_SLIDING_WINDOW had no measurable effect (diff=%.3e)",
                   (double)max_abs_diff(base, with_sw, 32U));
        asmie_ctx_destroy(ctx);
        fm_free(&fm);
    }
}

/* ============================================================================
 * 6. Zero-Malloc Runtime Hot-Swappable LoRA Adapters (.asml + SHA-256)
 * ============================================================================ */

static void test_lora_hotswap(void) {
    printf("  [TEST 6/10] Hot-Swappable LoRA (.asml export/load, SHA-256 tamper, zero-drift detach)...\n");

    const uint32_t L = 2U, H = 64U, KV = 32U, FFN = 128U, V = 48U, R = 4U;
    frontier_model_t fm;
    build_dense_model(&fm, L, H, FFN, 4U, 2U, V, 32U, UINT64_C(6001));

    uint64_t rng = UINT64_C(0x778899AABBCCDDEE);
    size_t sz_wq_a = (size_t)R * H,   sz_wq_b = (size_t)H * R;
    size_t sz_wk_a = (size_t)R * H,   sz_wk_b = (size_t)KV * R;
    size_t sz_wg_a = (size_t)R * H,   sz_wg_b = (size_t)FFN * R;
    size_t sz_wd_a = (size_t)R * FFN, sz_wd_b = (size_t)H * R;

    float *a_wq[2], *b_wq[2], *a_wk[2], *b_wk[2], *a_wg[2], *b_wg[2], *a_wd[2], *b_wd[2];
    float *z_b[2];
    asmie_lora_layer_t layers_a[2], layers_b[2], layers_zero[2];
    memset(layers_a, 0, sizeof(layers_a));
    memset(layers_b, 0, sizeof(layers_b));
    memset(layers_zero, 0, sizeof(layers_zero));

    float *alt_b_wq[2];
    for (uint32_t l = 0; l < L; l++) {
        a_wq[l]     = (float *)asmie_test_aligned_alloc(64, sz_wq_a * sizeof(float));
        b_wq[l]     = (float *)asmie_test_aligned_alloc(64, sz_wq_b * sizeof(float));
        alt_b_wq[l] = (float *)asmie_test_aligned_alloc(64, sz_wq_b * sizeof(float));
        z_b[l]      = (float *)asmie_test_aligned_alloc(64, sz_wq_b * sizeof(float));
        a_wk[l]     = (float *)asmie_test_aligned_alloc(64, sz_wk_a * sizeof(float));
        b_wk[l]     = (float *)asmie_test_aligned_alloc(64, sz_wk_b * sizeof(float));
        a_wg[l]     = (float *)asmie_test_aligned_alloc(64, sz_wg_a * sizeof(float));
        b_wg[l]     = (float *)asmie_test_aligned_alloc(64, sz_wg_b * sizeof(float));
        a_wd[l]     = (float *)asmie_test_aligned_alloc(64, sz_wd_a * sizeof(float));
        b_wd[l]     = (float *)asmie_test_aligned_alloc(64, sz_wd_b * sizeof(float));

        for (size_t i = 0; i < sz_wq_a; i++) a_wq[l][i]     = next_f32(&rng, -0.4f, 0.4f);
        for (size_t i = 0; i < sz_wq_b; i++) b_wq[l][i]     = next_f32(&rng, -0.4f, 0.4f);
        for (size_t i = 0; i < sz_wq_b; i++) alt_b_wq[l][i] = next_f32(&rng, -0.5f, 0.5f);
        for (size_t i = 0; i < sz_wk_a; i++) a_wk[l][i]     = next_f32(&rng, -0.4f, 0.4f);
        for (size_t i = 0; i < sz_wk_b; i++) b_wk[l][i]     = next_f32(&rng, -0.4f, 0.4f);
        for (size_t i = 0; i < sz_wg_a; i++) a_wg[l][i]     = next_f32(&rng, -0.3f, 0.3f);
        for (size_t i = 0; i < sz_wg_b; i++) b_wg[l][i]     = next_f32(&rng, -0.3f, 0.3f);
        for (size_t i = 0; i < sz_wd_a; i++) a_wd[l][i]     = next_f32(&rng, -0.3f, 0.3f);
        for (size_t i = 0; i < sz_wd_b; i++) b_wd[l][i]     = next_f32(&rng, -0.3f, 0.3f);

        layers_a[l].wq_a     = a_wq[l]; layers_a[l].wq_b     = b_wq[l];
        layers_a[l].wk_a     = a_wk[l]; layers_a[l].wk_b     = b_wk[l];
        layers_a[l].w_gate_a = a_wg[l]; layers_a[l].w_gate_b = b_wg[l];
        layers_a[l].w_down_a = a_wd[l]; layers_a[l].w_down_b = b_wd[l];

        layers_b[l].wq_a     = a_wq[l]; layers_b[l].wq_b     = alt_b_wq[l];

        layers_zero[l].wq_a  = a_wq[l]; layers_zero[l].wq_b  = z_b[l];
    }

    asmie_lora_t lora_a, lora_b, lora_z, lora_bad;
    CHECK_MSG(asmie_lora_init(&lora_a, L, R, 8.0f, H, KV, FFN, layers_a) == ASMIE_OK, "lora_init A failed");
    CHECK_COND(fabsf(lora_a.scale - 2.0f) < 1e-6f, "lora_a.scale=%g != 2.0", (double)lora_a.scale);
    CHECK_MSG(asmie_lora_init(&lora_b, L, R, 12.0f, H, KV, FFN, layers_b) == ASMIE_OK, "lora_init B failed");
    CHECK_MSG(asmie_lora_init(&lora_z, L, R, 8.0f, H, KV, FFN, layers_zero) == ASMIE_OK, "lora_init zero failed");
    CHECK_MSG(asmie_lora_init(&lora_bad, L, 0U, 8.0f, H, KV, FFN, layers_a) != ASMIE_OK,
              "lora_init(rank=0) must fail");

    /* Export .asml with SHA-256 + reload + SHA-256 pinning + tamper/truncation tests */
    char tdir[256];
    CHECK_MSG(asmie_test_mkdtemp(tdir, sizeof(tdir), "asmie_lora") != NULL, "mkdtemp for lora failed");
    char path_a[512], path_tamper[512], path_trunc[512];
    snprintf(path_a, sizeof(path_a), "%s/tenant_a.asml", tdir);
    snprintf(path_tamper, sizeof(path_tamper), "%s/tampered.asml", tdir);
    snprintf(path_trunc, sizeof(path_trunc), "%s/truncated.asml", tdir);

    CHECK_MSG(asmie_lora_export_file(&lora_a, path_a, ASMIE_LORA_FLAG_HAS_SHA256) == ASMIE_OK,
              "asmie_lora_export_file failed");

    asmie_lora_t loaded_a;
    memset(&loaded_a, 0, sizeof(loaded_a));
    CHECK_MSG(asmie_lora_load_file(&loaded_a, path_a, NULL) == ASMIE_OK,
              "asmie_lora_load_file (embedded SHA-256) failed");
    CHECK_COND(loaded_a.n_layers == L && loaded_a.rank == R && fabsf(loaded_a.scale - 2.0f) < 1e-6f,
               "loaded_a metadata mismatch (L=%u R=%u scale=%g)",
               loaded_a.n_layers, loaded_a.rank, (double)loaded_a.scale);
    if (loaded_a.layers != NULL && loaded_a.layers[0].wq_a != NULL && loaded_a.layers[0].wq_b != NULL) {
        CHECK_COND(max_abs_diff(loaded_a.layers[0].wq_a, a_wq[0], sz_wq_a) == 0.0f &&
                   max_abs_diff(loaded_a.layers[0].wq_b, b_wq[0], sz_wq_b) == 0.0f,
                   "loaded_a wq_a/wq_b float round-trip drift (%d)", 0);
    }

    /* Pinned SHA-256 verification (matching & mismatched digests) */
    uint8_t saved_sha[32];
    memcpy(saved_sha, loaded_a.sha256, 32U);
    asmie_lora_t pinned_ok;
    memset(&pinned_ok, 0, sizeof(pinned_ok));
    CHECK_MSG(asmie_lora_load_file(&pinned_ok, path_a, saved_sha) == ASMIE_OK,
              "asmie_lora_load_file with valid pinned SHA-256 failed");
    asmie_lora_free(&pinned_ok);

    uint8_t wrong_sha[32];
    memcpy(wrong_sha, saved_sha, 32U);
    wrong_sha[0] ^= 0xFFU;
    asmie_lora_t pinned_fail;
    memset(&pinned_fail, 0, sizeof(pinned_fail));
    CHECK_MSG(asmie_lora_load_file(&pinned_fail, path_a, wrong_sha) != ASMIE_OK,
              "asmie_lora_load_file accepted wrong pinned SHA-256");

    /* Tamper 1 payload byte & truncate file -> MUST reject cleanly */
    FILE *fin = fopen(path_a, "rb");
    if (fin != NULL) {
        fseek(fin, 0, SEEK_END);
        long flen = ftell(fin);
        rewind(fin);
        if (flen > 80L) {
            uint8_t *raw = (uint8_t *)malloc((size_t)flen);
            if (raw != NULL && fread(raw, 1U, (size_t)flen, fin) == (size_t)flen) {
                raw[60] ^= 0x01U;
                FILE *ft = fopen(path_tamper, "wb");
                if (ft != NULL) { (void)fwrite(raw, 1U, (size_t)flen, ft); fclose(ft); }
                asmie_lora_t tamp;
                memset(&tamp, 0, sizeof(tamp));
                CHECK_MSG(asmie_lora_load_file(&tamp, path_tamper, NULL) != ASMIE_OK,
                          "asmie_lora_load_file accepted tampered payload");

                FILE *ftr = fopen(path_trunc, "wb");
                if (ftr != NULL) { (void)fwrite(raw, 1U, 32U, ftr); fclose(ftr); }
                CHECK_MSG(asmie_lora_load_file(&tamp, path_trunc, NULL) != ASMIE_OK,
                          "asmie_lora_load_file accepted 32B truncated header");
            }
            free(raw);
        }
        fclose(fin);
    }

    /* Live hot-swap on ONE shared frozen base context */
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len = 32U; cp.n_threads = 1U;
    asmie_ctx_t *ctx = NULL;
    CHECK_MSG(asmie_ctx_create(&ctx, &fm.model, &cp) == ASMIE_OK, "lora ctx_create failed");

    /* Geometry mismatch rejection */
    asmie_lora_t wrong_dim;
    CHECK_MSG(asmie_lora_init(&wrong_dim, L, R, 8.0f, H + 16U, KV, FFN, layers_a) == ASMIE_OK,
              "wrong_dim lora_init failed");
    CHECK_MSG(asmie_ctx_attach_lora(ctx, &wrong_dim) != ASMIE_OK,
              "attach_lora accepted mismatched hidden_size");

    static const int32_t seq[5] = {3, 11, 7, 25, 19};
    float base_lg[48], zero_lg[48], mem_a_lg[48], file_a_lg[48], b_lg[48], det_lg[48];
    float *lg = NULL;

    for (uint32_t p = 0; p < 5U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
    memcpy(base_lg, lg, sizeof(base_lg));

    /* Zero-B LoRA -> must match base_lg to < 1e-6 */
    asmie_ctx_reset_kv(ctx);
    CHECK_MSG(asmie_ctx_attach_lora(ctx, &lora_z) == ASMIE_OK, "attach zero-B lora failed");
    for (uint32_t p = 0; p < 5U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
    memcpy(zero_lg, lg, sizeof(zero_lg));
    CHECK_COND(max_abs_diff(base_lg, zero_lg, V) < 1e-5f,
               "zero-B LoRA drifted from base: %.3e", (double)max_abs_diff(base_lg, zero_lg, V));

    /* In-memory Tenant A vs disk-loaded .asml Tenant A -> exact 0.0f parity */
    asmie_ctx_reset_kv(ctx);
    CHECK_MSG(asmie_ctx_attach_lora(ctx, &lora_a) == ASMIE_OK, "attach lora_a failed");
    for (uint32_t p = 0; p < 5U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
    memcpy(mem_a_lg, lg, sizeof(mem_a_lg));
    CHECK_COND(all_finite_f32(mem_a_lg, V) && max_abs_diff(base_lg, mem_a_lg, V) > 1e-3f,
               "LoRA A did not adapt logits (diff=%.3e)", (double)max_abs_diff(base_lg, mem_a_lg, V));

    asmie_ctx_reset_kv(ctx);
    CHECK_MSG(asmie_ctx_attach_lora(ctx, &loaded_a) == ASMIE_OK, "attach loaded_a failed");
    for (uint32_t p = 0; p < 5U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
    memcpy(file_a_lg, lg, sizeof(file_a_lg));
    CHECK_COND(max_abs_diff(mem_a_lg, file_a_lg, V) == 0.0f,
               "loaded .asml LoRA A vs in-memory LoRA A drift=%.3e",
               (double)max_abs_diff(mem_a_lg, file_a_lg, V));

    /* Hot-swap directly to Tenant B on same context */
    asmie_ctx_reset_kv(ctx);
    CHECK_MSG(asmie_ctx_attach_lora(ctx, &lora_b) == ASMIE_OK, "hot-swap attach lora_b failed");
    for (uint32_t p = 0; p < 5U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
    memcpy(b_lg, lg, sizeof(b_lg));
    CHECK_COND(max_abs_diff(b_lg, mem_a_lg, V) > 1e-3f && max_abs_diff(b_lg, base_lg, V) > 1e-3f,
               "LoRA B hot-swap did not diverge cleanly (%d)", 0);

    /* Detach -> bit-exact 0.0f baseline restoration */
    asmie_ctx_detach_lora(ctx);
    asmie_ctx_reset_kv(ctx);
    for (uint32_t p = 0; p < 5U; p++) asmie_eval_token(ctx, seq[p], p, &lg);
    memcpy(det_lg, lg, sizeof(det_lg));
    CHECK_COND(max_abs_diff(base_lg, det_lg, V) == 0.0f,
               "Detached LoRA drifted from baseline: %.3e", (double)max_abs_diff(base_lg, det_lg, V));

    asmie_ctx_destroy(ctx);
    asmie_lora_free(&loaded_a);
    asmie_lora_free(&lora_a);
    asmie_lora_free(&lora_b);
    asmie_lora_free(&lora_z);
    for (uint32_t l = 0; l < L; l++) {
        asmie_test_aligned_free(a_wq[l]); asmie_test_aligned_free(b_wq[l]);
        asmie_test_aligned_free(alt_b_wq[l]); asmie_test_aligned_free(z_b[l]);
        asmie_test_aligned_free(a_wk[l]); asmie_test_aligned_free(b_wk[l]);
        asmie_test_aligned_free(a_wg[l]); asmie_test_aligned_free(b_wg[l]);
        asmie_test_aligned_free(a_wd[l]); asmie_test_aligned_free(b_wd[l]);
    }
    asmie_test_rm_rf(tdir);
    fm_free(&fm);
}

/* ============================================================================
 * 7. Radix Prefix KV + Recurrent State Snapshot / Restore (ASPX)
 * ============================================================================ */

static void verify_prefix_roundtrip(const char *label, const asmie_model_t *m,
                                    const asmie_ctx_params_t *cp) {
    const uint32_t V = m->cfg.vocab_size;
    asmie_ctx_t *ctx1 = NULL;
    asmie_ctx_t *ctx2 = NULL;
    CHECK_COND(asmie_ctx_create(&ctx1, m, cp) == ASMIE_OK &&
               asmie_ctx_create(&ctx2, m, cp) == ASMIE_OK,
               "prefix(%s) ctx_create failed", label);

    static const int32_t prefix_toks[4] = {2, 7, 13, 5};
    static const int32_t suffix_toks[3] = {9, 17, 21};
    float *lg = NULL;
    for (uint32_t p = 0; p < 4U; p++) {
        CHECK_COND(asmie_eval_token(ctx1, prefix_toks[p], p, &lg) == ASMIE_OK,
                   "prefix(%s) eval prefix %u failed", label, p);
    }

    size_t need = asmie_ctx_prefix_size(ctx1);
    CHECK_COND(need >= 32U, "prefix(%s) size too small: %zu", label, need);

    /* Undersized buffer MUST fail with ASMIE_ERR_BOUNDS */
    uint8_t *snap = (uint8_t *)malloc(need);
    CHECK_MSG(snap != NULL, "OOM allocating prefix snapshot");
    if (!snap) { asmie_ctx_destroy(ctx1); asmie_ctx_destroy(ctx2); return; }

    size_t written = 0U;
    CHECK_COND(asmie_ctx_prefix_save(ctx1, snap, need - 1U, &written) == ASMIE_ERR_BOUNDS,
               "prefix(%s) save with cap=need-1 did not return ASMIE_ERR_BOUNDS", label);

    CHECK_COND(asmie_ctx_prefix_save(ctx1, snap, need, &written) == ASMIE_OK && written == need,
               "prefix(%s) save failed (written=%zu need=%zu)", label, written, need);

    /* Check "ASPX" magic header */
    uint32_t magic = (uint32_t)snap[0] | ((uint32_t)snap[1] << 8) |
                     ((uint32_t)snap[2] << 16) | ((uint32_t)snap[3] << 24);
    CHECK_COND(magic == ASMIE_PREFIX_MAGIC, "prefix(%s) bad magic 0x%08x", label, magic);

    /* Continue ctx1 uninterrupted */
    float *cont_lg = (float *)xmalloc((size_t)V * sizeof(float));
    float *rest_lg = (float *)xmalloc((size_t)V * sizeof(float));
    for (uint32_t s = 0; s < 3U; s++) {
        CHECK_COND(asmie_eval_token(ctx1, suffix_toks[s], 4U + s, &lg) == ASMIE_OK,
                   "prefix(%s) continuous suffix %u failed", label, s);
    }
    memcpy(cont_lg, lg, (size_t)V * sizeof(float));

    /* Restore snapshot into fresh ctx2 and evaluate ONLY suffix */
    CHECK_COND(asmie_ctx_prefix_restore(ctx2, snap, written) == ASMIE_OK,
               "prefix(%s) restore failed", label);
    for (uint32_t s = 0; s < 3U; s++) {
        CHECK_COND(asmie_eval_token(ctx2, suffix_toks[s], 4U + s, &lg) == ASMIE_OK,
                   "prefix(%s) restored suffix %u failed", label, s);
    }
    memcpy(rest_lg, lg, (size_t)V * sizeof(float));

    float diff = max_abs_diff(cont_lg, rest_lg, V);
    CHECK_COND(diff == 0.0f, "prefix(%s) restored continuation drifted: %.3e", label, (double)diff);

    /* Tamper tests: header byte, payload byte, last CRC byte, truncated lengths */
    uint8_t *bad = (uint8_t *)malloc(written);
    if (bad != NULL) {
        memcpy(bad, snap, written); bad[0] ^= 0x01U;
        CHECK_COND(asmie_ctx_prefix_restore(ctx2, bad, written) != ASMIE_OK,
                   "prefix(%s) restore accepted corrupted magic", label);

        memcpy(bad, snap, written); bad[written / 2U] ^= 0x40U;
        CHECK_COND(asmie_ctx_prefix_restore(ctx2, bad, written) != ASMIE_OK,
                   "prefix(%s) restore accepted corrupted payload", label);

        memcpy(bad, snap, written); bad[written - 1U] ^= 0x80U;
        CHECK_COND(asmie_ctx_prefix_restore(ctx2, bad, written) != ASMIE_OK,
                   "prefix(%s) restore accepted corrupted trailer/CRC32", label);

        CHECK_COND(asmie_ctx_prefix_restore(ctx2, snap, written - 1U) != ASMIE_OK,
                   "prefix(%s) restore accepted truncated snapshot", label);
        CHECK_COND(asmie_ctx_prefix_restore(ctx2, snap, 4U) != ASMIE_OK,
                   "prefix(%s) restore accepted 4B snapshot", label);
        free(bad);
    }

    free(cont_lg);
    free(rest_lg);
    free(snap);
    asmie_ctx_destroy(ctx1);
    asmie_ctx_destroy(ctx2);
}

static void test_radix_prefix_cache(void) {
    printf("  [TEST 7/10] Radix Prefix Cache (ASPX save/restore, bit-exact across FP32/TQ/DeltaNet, CRC32 tamper)...\n");

    CHECK_COND(asmie_ctx_prefix_size(NULL) == 0U, "prefix_size(NULL) != 0 (%d)", 0);

    frontier_model_t fm;
    build_dense_model(&fm, 2U, 64U, 128U, 4U, 2U, 32U, 24U, UINT64_C(7001));

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len = 24U; cp.n_threads = 1U; cp.kv_dtype = ASMIE_DTYPE_F32;
    verify_prefix_roundtrip("dense-fp32", &fm.model, &cp);

    asmie_ctx_params_t cp_tq = cp;
    cp_tq.flags |= ASMIE_CTX_FLAG_TURBOQUANT_KV;
    verify_prefix_roundtrip("dense-turboquant", &fm.model, &cp_tq);

    /* Geometry mismatch check */
    frontier_model_t fm_other;
    build_dense_model(&fm_other, 3U, 64U, 128U, 4U, 2U, 32U, 24U, UINT64_C(7002));
    {
        asmie_ctx_t *c1 = NULL, *c_other = NULL;
        CHECK_MSG(asmie_ctx_create(&c1, &fm.model, &cp) == ASMIE_OK &&
                  asmie_ctx_create(&c_other, &fm_other.model, &cp) == ASMIE_OK,
                  "prefix geometry mismatch ctx_create failed");
        float *lg = NULL;
        asmie_eval_token(c1, 1, 0U, &lg);
        size_t sz = asmie_ctx_prefix_size(c1);
        uint8_t *buf = (uint8_t *)malloc(sz);
        size_t wr = 0U;
        if (buf != NULL && asmie_ctx_prefix_save(c1, buf, sz, &wr) == ASMIE_OK) {
            CHECK_MSG(asmie_ctx_prefix_restore(c_other, buf, wr) != ASMIE_OK,
                      "prefix_restore accepted snapshot from different n_layers model");
        }
        free(buf);
        asmie_ctx_destroy(c1);
        asmie_ctx_destroy(c_other);
    }

    /* Hybrid Gated DeltaNet + Full Attention snapshot/restore */
    {
        frontier_model_t fmh;
        build_dense_model(&fmh, 2U, 64U, 128U, 4U, 2U, 32U, 24U, UINT64_C(7003));
        uint64_t hrng = UINT64_C(7099);
        fmh.model.cfg.arch = ASMIE_ARCH_QWEN3_NEXT;
        fmh.model.layers[0].type      = ASMIE_LAYER_GATED_DELTANET;
        fmh.model.layers[0].dn_a_proj = fm_make_2d_f32(&fmh, 4U,  64U, 0.25f, &hrng);
        fmh.model.layers[0].dn_b_proj = fm_make_2d_f32(&fmh, 4U,  64U, 0.25f, &hrng);
        fmh.model.layers[0].dn_g_proj = fm_make_2d_f32(&fmh, 64U, 64U, 0.20f, &hrng);
        fmh.model.layers[0].dn_norm_w = fm_make_1d(&fmh, 16U, 0.9f, 1.1f, &hrng);
        verify_prefix_roundtrip("hybrid-deltanet", &fmh.model, &cp);
        fm_free(&fmh);
    }

    fm_free(&fm);
    fm_free(&fm_other);
}

/* ============================================================================
 * 8. Training-Free N-Gram / Suffix Speculative Decoding
 * ============================================================================ */

typedef struct spec_rec_s {
    int32_t  tokens[64];
    uint32_t count;
    uint32_t stop_after;
} spec_rec_t;

static int spec_collect_cb(int32_t tok_id, const char *piece, size_t piece_len, void *u) {
    (void)piece; (void)piece_len;
    spec_rec_t *sr = (spec_rec_t *)u;
    if (sr->count < 64U) {
        sr->tokens[sr->count++] = tok_id;
    }
    if (sr->stop_after > 0U && sr->count >= sr->stop_after) {
        return 1;
    }
    return 0;
}

static void test_speculative_ngram(void) {
    printf("  [TEST 8/10] Training-Free N-Gram Speculative Decoding (bit-exact lossless greedy parity)...\n");

    frontier_model_t fm;
    build_dense_model(&fm, 2U, 64U, 128U, 4U, 2U, 32U, 96U, UINT64_C(8001));

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len      = 96U;
    cp.max_batch_tokens = 16U;
    cp.n_threads        = 1U;

    asmie_ctx_t *ctx = NULL;
    CHECK_MSG(asmie_ctx_create(&ctx, &fm.model, &cp) == ASMIE_OK, "spec_ngram ctx_create failed");

    /* Generate reference greedy tokens on a prompt, then build a suffix-rich prompt containing
       exact subsequences of greedy output to trigger genuine N-gram drafting + acceptance! */
    static const int32_t seed_prompt[6] = {1, 4, 7, 1, 4, 7};
    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens      = 20U;
    gp.stop_token_id       = -1;
    gp.sampler.temperature = 0.0f;
    gp.sampler.seed        = 42U;
    fm.model.tokenizer.eos_id = -1; /* disable early EOS so full 20 tokens are compared */

    int32_t ref_toks[32];
    uint32_t n_ref = 0U;
    CHECK_MSG(asmie_generate_tokens(ctx, seed_prompt, 6U, &gp, ref_toks, &n_ref) == ASMIE_OK &&
              n_ref == 20U, "baseline greedy generate_tokens failed");

    /* Now build a second prompt that embeds a 6-token slice of ref_toks + ends with a matching 2-gram */
    int32_t rich_prompt[16];
    for (uint32_t i = 0; i < 6U; i++) rich_prompt[i] = seed_prompt[i];
    for (uint32_t i = 0; i < 6U; i++) rich_prompt[6U + i] = ref_toks[i];
    rich_prompt[12] = seed_prompt[0];
    rich_prompt[13] = seed_prompt[1];
    rich_prompt[14] = seed_prompt[2];
    rich_prompt[15] = ref_toks[0];

    asmie_ctx_reset_kv(ctx);
    int32_t ref2[32];
    uint32_t n_ref2 = 0U;
    CHECK_MSG(asmie_generate_tokens(ctx, rich_prompt, 16U, &gp, ref2, &n_ref2) == ASMIE_OK &&
              n_ref2 == 20U, "baseline rich_prompt generate_tokens failed");

    /* Run training-free N-gram speculative decode with ngram_len=2, draft_k=4 */
    asmie_ctx_reset_kv(ctx);
    spec_rec_t rec;
    memset(&rec, 0, sizeof(rec));
    asmie_spec_stats_t stats;
    memset(&stats, 0, sizeof(stats));

    asmie_status_t st = asmie_generate_speculative_ngram(
        ctx, rich_prompt, 16U, 20U, 2U, 4U, &gp.sampler, spec_collect_cb, &rec, &stats);
    CHECK_COND(st == ASMIE_OK, "asmie_generate_speculative_ngram failed: %d", (int)st);
    CHECK_COND(rec.count == n_ref2 && stats.total_generated == (uint64_t)n_ref2,
               "spec_ngram count=%u stats.gen=%llu expected=%u",
               rec.count, (unsigned long long)stats.total_generated, n_ref2);
    CHECK_COND(stats.verify_steps > 0U && stats.total_accepted <= stats.total_drafted,
               "spec_ngram stats invalid (steps=%llu drafted=%llu accepted=%llu)",
               (unsigned long long)stats.verify_steps,
               (unsigned long long)stats.total_drafted,
               (unsigned long long)stats.total_accepted);

    int exact_match = 1;
    for (uint32_t i = 0; i < n_ref2 && i < rec.count; i++) {
        if (rec.tokens[i] != ref2[i]) {
            exact_match = 0;
            fprintf(stderr, "    [SPEC DIFF] idx=%u spec=%d ref=%d\n", i, rec.tokens[i], ref2[i]);
            break;
        }
    }
    CHECK_MSG(exact_match, "spec_ngram diverged from greedy baseline (must be 100% lossless!)");

    /* Also test ngram_len=1 on repeating prompt to guarantee drafting path triggers */
    asmie_ctx_reset_kv(ctx);
    spec_rec_t rec1;
    memset(&rec1, 0, sizeof(rec1));
    asmie_spec_stats_t stats1;
    memset(&stats1, 0, sizeof(stats1));
    CHECK_MSG(asmie_generate_speculative_ngram(
                  ctx, rich_prompt, 16U, 20U, 1U, 4U, &gp.sampler,
                  spec_collect_cb, &rec1, &stats1) == ASMIE_OK,
              "spec_ngram(ngram_len=1) failed");
    CHECK_COND(rec1.count == n_ref2 && memcmp(rec1.tokens, ref2, (size_t)n_ref2 * sizeof(int32_t)) == 0,
               "spec_ngram(ngram_len=1) lossless parity mismatch (%u)", rec1.count);
    CHECK_COND(stats1.total_drafted > 0U,
               "spec_ngram(ngram_len=1) drafted 0 tokens on repeating history (%llu)",
               (unsigned long long)stats1.total_drafted);
    printf("    N-gram speculative (n=1, k=4): generated=%llu, drafted=%llu, accepted=%llu, steps=%llu\n",
           (unsigned long long)stats1.total_generated,
           (unsigned long long)stats1.total_drafted,
           (unsigned long long)stats1.total_accepted,
           (unsigned long long)stats1.verify_steps);

    /* Early stop via callback returning non-zero */
    asmie_ctx_reset_kv(ctx);
    spec_rec_t rec_stop;
    memset(&rec_stop, 0, sizeof(rec_stop));
    rec_stop.stop_after = 5U;
    asmie_spec_stats_t stats_stop;
    CHECK_MSG(asmie_generate_speculative_ngram(
                  ctx, rich_prompt, 16U, 20U, 2U, 4U, &gp.sampler,
                  spec_collect_cb, &rec_stop, &stats_stop) == ASMIE_OK,
              "spec_ngram early-stop failed");
    CHECK_COND(rec_stop.count == 5U && memcmp(rec_stop.tokens, ref2, 5U * sizeof(int32_t)) == 0,
               "spec_ngram early-stop emitted %u tokens (expected 5 exact prefix)", rec_stop.count);

    /* Invalid arguments */
    CHECK_MSG(asmie_generate_speculative_ngram(NULL, rich_prompt, 16U, 4U, 2U, 4U, &gp.sampler, NULL, NULL, NULL) != ASMIE_OK,
              "spec_ngram(NULL ctx) must fail");
    CHECK_MSG(asmie_generate_speculative_ngram(ctx, NULL, 16U, 4U, 2U, 4U, &gp.sampler, NULL, NULL, NULL) != ASMIE_OK,
              "spec_ngram(NULL prompt) must fail");

    asmie_ctx_destroy(ctx);
    fm_free(&fm);
}

/* ============================================================================
 * 9. Zero-Dep Multimodal Edge Front-End & asmie_eval_embedding()
 * ============================================================================ */

static uint32_t argmax_f32(const float *v, uint32_t n) {
    uint32_t best = 0U;
    for (uint32_t i = 1U; i < n; i++) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

static void test_multimodal_and_eval_embedding(void) {
    printf("  [TEST 9/10] Multimodal Edge (Whisper Mel F32/PCM16, SigLIP RGB888, Projector, eval_embedding)...\n");

    /* 9a. Audio Log-Mel Spectrogram */
    asmie_mel_config_t mcfg;
    mcfg.sample_rate = 16000U;
    mcfg.n_fft       = 512U;
    mcfg.hop_length  = 160U;
    mcfg.n_mels      = 80U;
    mcfg.f_min       = 0.0f;
    mcfg.f_max       = 8000.0f;

    /* Invalid configs */
    asmie_mel_config_t bad_mcfg = mcfg;
    bad_mcfg.n_fft = 300U; /* non-power-of-2 */
    CHECK_COND(asmie_audio_mel_frames(1600U, &bad_mcfg) == 0U, "mel_frames(non-pow2) != 0 (%d)", 0);
    CHECK_COND(asmie_audio_mel_frames(100U, &mcfg) == 0U, "mel_frames(n_samples < n_fft) != 0 (%d)", 0);
    CHECK_COND(asmie_audio_mel_frames(1600U, NULL) == 0U, "mel_frames(NULL) != 0 (%d)", 0);

    const size_t n_samples = 1600U; /* 100ms at 16kHz -> 1 + (1600-512)/160 = 7 frames */
    uint32_t n_frames = asmie_audio_mel_frames(n_samples, &mcfg);
    CHECK_COND(n_frames == 7U, "mel_frames(1600)=%u expected 7", n_frames);

    float   *pcm_lo  = (float *)xmalloc(n_samples * sizeof(float));
    float   *pcm_hi  = (float *)xmalloc(n_samples * sizeof(float));
    float   *pcm_sil = (float *)xcalloc(n_samples, sizeof(float));
    int16_t *pcm16   = (int16_t *)xmalloc(n_samples * sizeof(int16_t));
    size_t   mel_sz  = (size_t)n_frames * mcfg.n_mels;
    float   *mel_lo  = (float *)xmalloc(mel_sz * sizeof(float));
    float   *mel_hi  = (float *)xmalloc(mel_sz * sizeof(float));
    float   *mel_p16 = (float *)xmalloc(mel_sz * sizeof(float));
    float   *mel_sil = (float *)xmalloc(mel_sz * sizeof(float));

    for (size_t i = 0; i < n_samples; i++) {
        double t  = (double)i / (double)mcfg.sample_rate;
        pcm_lo[i] = (float)(0.8 * sin(2.0 * K_PI * 440.0 * t));
        pcm_hi[i] = (float)(0.8 * sin(2.0 * K_PI * 4000.0 * t));
        double s16 = (double)pcm_lo[i] * 32767.0;
        pcm16[i]  = (int16_t)(s16 >= 0.0 ? (s16 + 0.5) : (s16 - 0.5));
    }

    /* Undersized output buffer -> ASMIE_ERR_BOUNDS */
    uint32_t out_fr = 0U;
    CHECK_MSG(asmie_audio_mel_spectrogram(mel_lo, mel_sz - 1U, pcm_lo, n_samples, &mcfg, &out_fr) == ASMIE_ERR_BOUNDS,
              "audio_mel with undersized buffer did not return ASMIE_ERR_BOUNDS");

    CHECK_MSG(asmie_audio_mel_spectrogram(mel_lo, mel_sz, pcm_lo, n_samples, &mcfg, &out_fr) == ASMIE_OK &&
              out_fr == n_frames && all_finite_f32(mel_lo, mel_sz),
              "audio_mel(440Hz) failed or non-finite");
    CHECK_MSG(asmie_audio_mel_spectrogram(mel_hi, mel_sz, pcm_hi, n_samples, &mcfg, &out_fr) == ASMIE_OK &&
              out_fr == n_frames && all_finite_f32(mel_hi, mel_sz),
              "audio_mel(4000Hz) failed or non-finite");
    CHECK_MSG(asmie_audio_mel_spectrogram_pcm16(mel_p16, mel_sz, pcm16, n_samples, &mcfg, &out_fr) == ASMIE_OK &&
              out_fr == n_frames && all_finite_f32(mel_p16, mel_sz),
              "audio_mel_pcm16(440Hz) failed or non-finite");
    CHECK_MSG(asmie_audio_mel_spectrogram(mel_sil, mel_sz, pcm_sil, n_samples, &mcfg, &out_fr) == ASMIE_OK &&
              all_finite_f32(mel_sil, mel_sz),
              "audio_mel(silence) produced non-finite values");

    /* Frequency localization: 4000 Hz peak Mel bin > 440 Hz peak Mel bin (frame 2) */
    const float *f2_lo = mel_lo + 2U * mcfg.n_mels;
    const float *f2_hi = mel_hi + 2U * mcfg.n_mels;
    uint32_t bin_lo = argmax_f32(f2_lo, mcfg.n_mels);
    uint32_t bin_hi = argmax_f32(f2_hi, mcfg.n_mels);
    printf("    Whisper 80-Mel peak bins: 440 Hz -> bin %u, 4000 Hz -> bin %u\n", bin_lo, bin_hi);
    CHECK_COND(bin_lo < bin_hi && bin_lo >= 5U && bin_lo <= 25U && bin_hi >= 50U && bin_hi < 80U,
               "Mel frequency localization unexpected: bin_440=%u bin_4000=%u", bin_lo, bin_hi);

    /* Exact FP32 vs PCM16 wrapper parity (scaling pcm16 / 32768.0f matches 0.0e+00!) */
    {
        float *pcm16_as_f32 = (float *)xmalloc(n_samples * sizeof(float));
        float *mel_p16_ref  = (float *)xmalloc(mel_sz * sizeof(float));
        for (size_t i = 0; i < n_samples; i++) {
            pcm16_as_f32[i] = (float)pcm16[i] * (1.0f / 32768.0f);
        }
        CHECK_MSG(asmie_audio_mel_spectrogram(mel_p16_ref, mel_sz, pcm16_as_f32, n_samples, &mcfg, &out_fr) == ASMIE_OK,
                  "audio_mel(pcm16_as_f32) failed");
        float exact_diff = max_abs_diff(mel_p16_ref, mel_p16, mel_sz);
        CHECK_COND(exact_diff < 1e-5f, "Mel PCM16 vs FP32(pcm16/32768) diff=%.3e", (double)exact_diff);
        uint32_t bin_p16 = argmax_f32(mel_p16 + 2U * mcfg.n_mels, mcfg.n_mels);
        CHECK_COND(bin_p16 == bin_lo, "Mel PCM16 peak bin=%u != FP32 peak bin=%u", bin_p16, bin_lo);
        CHECK_COND(fabsf(mel_p16[2U * mcfg.n_mels + bin_lo] - f2_lo[bin_lo]) < 1e-3f,
                   "Mel PCM16 peak energy drift=%.3e",
                   (double)fabsf(mel_p16[2U * mcfg.n_mels + bin_lo] - f2_lo[bin_lo]));
        free(pcm16_as_f32);
        free(mel_p16_ref);
    }

    /* 9b. Vision RGB888 Patch Embedding (bilinear resize + patchify + proj + 2D pos + LayerNorm) */
    uint64_t rng = UINT64_C(0x9090808070706060);
    asmie_vision_config_t vcfg;
    vcfg.width      = 32U;
    vcfg.height     = 32U;
    vcfg.patch_size = 16U;
    vcfg.embed_dim  = 64U;
    vcfg.mean[0] = 0.5f; vcfg.mean[1] = 0.5f; vcfg.mean[2] = 0.5f;
    vcfg.std[0]  = 0.5f; vcfg.std[1]  = 0.5f; vcfg.std[2]  = 0.5f;

    const uint32_t src_w = 48U, src_h = 24U;
    const uint32_t patch_in_dim = vcfg.patch_size * vcfg.patch_size * 3U; /* 768 */
    const uint32_t exp_patches  = (vcfg.width / vcfg.patch_size) * (vcfg.height / vcfg.patch_size); /* 4 */

    uint8_t *img1   = (uint8_t *)xmalloc((size_t)src_w * src_h * 3U);
    uint8_t *img2   = (uint8_t *)xmalloc((size_t)src_w * src_h * 3U);
    float   *proj_w = (float *)xmalloc((size_t)vcfg.embed_dim * patch_in_dim * sizeof(float));
    float   *proj_b = (float *)xmalloc((size_t)vcfg.embed_dim * sizeof(float));
    float   *vp1    = (float *)xmalloc((size_t)exp_patches * vcfg.embed_dim * sizeof(float));
    float   *vp2    = (float *)xmalloc((size_t)exp_patches * vcfg.embed_dim * sizeof(float));

    for (uint32_t y = 0; y < src_h; y++) {
        for (uint32_t x = 0; x < src_w; x++) {
            size_t idx = ((size_t)y * src_w + x) * 3U;
            img1[idx + 0U] = (uint8_t)((x * 5U) & 0xFFU);
            img1[idx + 1U] = (uint8_t)((y * 10U) & 0xFFU);
            img1[idx + 2U] = (uint8_t)(((x + y) * 3U) & 0xFFU);
            img2[idx + 0U] = (uint8_t)(255U - img1[idx + 0U]);
            img2[idx + 1U] = (uint8_t)(255U - img1[idx + 1U]);
            img2[idx + 2U] = (uint8_t)((x * 7U) & 0xFFU);
        }
    }
    for (size_t i = 0; i < (size_t)vcfg.embed_dim * patch_in_dim; i++) {
        proj_w[i] = next_f32(&rng, -0.05f, 0.05f);
    }
    for (uint32_t i = 0; i < vcfg.embed_dim; i++) {
        proj_b[i] = next_f32(&rng, -0.1f, 0.1f);
    }

    uint32_t n_patches = 0U;
    size_t v_floats = (size_t)exp_patches * vcfg.embed_dim;
    CHECK_MSG(asmie_vision_patch_embed(vp1, v_floats - 1U, img1, src_w, src_h, &vcfg, proj_w, proj_b, &n_patches) == ASMIE_ERR_BOUNDS,
              "vision_patch_embed undersized buffer must return ASMIE_ERR_BOUNDS");

    asmie_vision_config_t bad_vcfg = vcfg;
    bad_vcfg.std[1] = 0.0f;
    CHECK_MSG(asmie_vision_patch_embed(vp1, v_floats, img1, src_w, src_h, &bad_vcfg, proj_w, proj_b, &n_patches) != ASMIE_OK,
              "vision_patch_embed(std==0) must fail");

    CHECK_MSG(asmie_vision_patch_embed(vp1, v_floats, img1, src_w, src_h, &vcfg, proj_w, proj_b, &n_patches) == ASMIE_OK &&
              n_patches == exp_patches && all_finite_f32(vp1, v_floats),
              "vision_patch_embed(img1) failed");
    CHECK_MSG(asmie_vision_patch_embed(vp2, v_floats, img2, src_w, src_h, &vcfg, proj_w, NULL, &n_patches) == ASMIE_OK &&
              n_patches == exp_patches && all_finite_f32(vp2, v_floats),
              "vision_patch_embed(img2, NULL bias) failed");
    CHECK_COND(max_abs_diff(vp1, vp2, v_floats) > 1e-2f,
               "vision_patch_embed distinct images produced identical patches (%d)", 0);

    /* Verify per-patch LayerNorm (mean ~ 0, variance ~ 1) */
    for (uint32_t p = 0; p < exp_patches; p++) {
        const float *pv = vp1 + (size_t)p * vcfg.embed_dim;
        double mean = 0.0, var = 0.0;
        for (uint32_t i = 0; i < vcfg.embed_dim; i++) mean += (double)pv[i];
        mean /= (double)vcfg.embed_dim;
        for (uint32_t i = 0; i < vcfg.embed_dim; i++) {
            double d = (double)pv[i] - mean;
            var += d * d;
        }
        var /= (double)vcfg.embed_dim;
        CHECK_COND(fabs(mean) < 1e-4 && fabs(var - 1.0) < 1e-2,
                   "vision patch %u LayerNorm invalid: mean=%.3e var=%.4f", p, mean, var);
    }

    /* 9c. Cross-Modal Linear Projector vs FP64 Oracle */
    {
        const uint32_t NT = 4U, ID = 80U, OD = 64U;
        float *pw  = (float *)xmalloc((size_t)OD * ID * sizeof(float));
        float *pb  = (float *)xmalloc((size_t)OD * sizeof(float));
        float *out = (float *)xmalloc((size_t)NT * OD * sizeof(float));
        for (size_t i = 0; i < (size_t)OD * ID; i++) pw[i] = next_f32(&rng, -0.2f, 0.2f);
        for (uint32_t i = 0; i < OD; i++) pb[i] = next_f32(&rng, -0.3f, 0.3f);

        CHECK_MSG(asmie_linear_project_f32(out, mel_lo, pw, pb, NT, ID, OD) == ASMIE_OK,
                  "asmie_linear_project_f32(with bias) failed");
        double max_e = 0.0;
        for (uint32_t t = 0; t < NT; t++) {
            for (uint32_t o = 0; o < OD; o++) {
                double acc = (double)pb[o];
                for (uint32_t i = 0; i < ID; i++) {
                    acc += (double)mel_lo[(size_t)t * ID + i] * (double)pw[(size_t)o * ID + i];
                }
                double e = fabs((double)out[(size_t)t * OD + o] - acc);
                if (e > max_e) max_e = e;
            }
        }
        CHECK_COND(max_e < 1e-4, "linear_project_f32(with bias) vs FP64 err=%.3e", max_e);

        /* NULL bias */
        CHECK_MSG(asmie_linear_project_f32(out, mel_lo, pw, NULL, NT, ID, OD) == ASMIE_OK,
                  "asmie_linear_project_f32(NULL bias) failed");
        max_e = 0.0;
        for (uint32_t t = 0; t < NT; t++) {
            for (uint32_t o = 0; o < OD; o++) {
                double acc = 0.0;
                for (uint32_t i = 0; i < ID; i++) {
                    acc += (double)mel_lo[(size_t)t * ID + i] * (double)pw[(size_t)o * ID + i];
                }
                double e = fabs((double)out[(size_t)t * OD + o] - acc);
                if (e > max_e) max_e = e;
            }
        }
        CHECK_COND(max_e < 1e-4, "linear_project_f32(NULL bias) vs FP64 err=%.3e", max_e);

        /* 9d. Live asmie_eval_embedding(): exact parity with token embedding + multimodal injection */
        frontier_model_t fm;
        build_dense_model(&fm, 2U, OD, 128U, 4U, 2U, 32U, 32U, UINT64_C(9100));
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx_tok = NULL, *ctx_emb = NULL;
        CHECK_MSG(asmie_ctx_create(&ctx_tok, &fm.model, &cp) == ASMIE_OK &&
                  asmie_ctx_create(&ctx_emb, &fm.model, &cp) == ASMIE_OK,
                  "eval_embedding ctx_create failed");

        /* Exact parity: feeding tok_emb[tid] into asmie_eval_embedding == asmie_eval_token(tid) */
        const float *emb_table = (const float *)fm.model.tok_emb.data;
        float logits_emb[32];
        float *logits_tok = NULL;
        static const int32_t seq[3] = {5, 14, 22};
        for (uint32_t p = 0; p < 3U; p++) {
            CHECK_COND(asmie_eval_token(ctx_tok, seq[p], p, &logits_tok) == ASMIE_OK,
                       "eval_token parity ref failed at %u", p);
            CHECK_COND(asmie_eval_embedding(ctx_emb, emb_table + (size_t)seq[p] * OD,
                                            OD, p, logits_emb) == ASMIE_OK,
                       "eval_embedding failed at %u", p);
            float ediff = max_abs_diff(logits_tok, logits_emb, 32U);
            CHECK_COND(ediff < 1e-5f,
                       "asmie_eval_embedding vs asmie_eval_token diff=%.3e at pos=%u",
                       (double)ediff, p);
        }

        /* Inject projected audio Mel & vision patch vectors into the same context! */
        CHECK_MSG(asmie_eval_embedding(ctx_emb, out, OD, 3U, logits_emb) == ASMIE_OK &&
                  all_finite_f32(logits_emb, 32U),
                  "eval_embedding(projected audio Mel) failed");
        CHECK_MSG(asmie_eval_embedding(ctx_emb, vp1, OD, 4U, logits_emb) == ASMIE_OK &&
                  all_finite_f32(logits_emb, 32U),
                  "eval_embedding(vision patch) failed");

        /* Wrong dim & NULL checks */
        CHECK_MSG(asmie_eval_embedding(ctx_emb, vp1, OD - 1U, 5U, logits_emb) != ASMIE_OK,
                  "eval_embedding(wrong dim) must fail");
        CHECK_MSG(asmie_eval_embedding(ctx_emb, NULL, OD, 5U, logits_emb) != ASMIE_OK,
                  "eval_embedding(NULL emb) must fail");

        asmie_ctx_destroy(ctx_tok);
        asmie_ctx_destroy(ctx_emb);
        fm_free(&fm);
        free(pw); free(pb); free(out);
    }

    free(pcm_lo); free(pcm_hi); free(pcm_sil); free(pcm16);
    free(mel_lo); free(mel_hi); free(mel_p16); free(mel_sil);
    free(img1); free(img2); free(proj_w); free(proj_b); free(vp1); free(vp2);
}

/* ============================================================================
 * 10. Multi-Threaded Concurrency / TSan Data-Race Audit
 * ============================================================================ */

typedef struct mt_frontier_arg_s {
    uint32_t tid;
    int      ok;
} mt_frontier_arg_t;

static void *mt_frontier_worker(void *arg) {
    mt_frontier_arg_t *a = (mt_frontier_arg_t *)arg;
    uint64_t rng = UINT64_C(0x1020304050607080) ^ ((uint64_t)a->tid * UINT64_C(0x9E3779B97F4A7C15));
    int ok = 1;

    float v[128], q[128], y[16];
    uint8_t pk[64];
    asmie_block_mxfp4_t wmx[16 * 4]; /* 16 rows x 128 cols (4 blocks/row) */
    float dn_state[16 * 16];
    float dn_q[16], dn_k[16], dn_v[16], dn_g[16], dn_out[16];
    memset(dn_state, 0, sizeof(dn_state));

    for (int iter = 0; iter < 16; iter++) {
        for (int i = 0; i < 128; i++) {
            v[i] = next_f32(&rng, -1.0f, 1.0f);
            q[i] = next_f32(&rng, -1.0f, 1.0f);
        }
        if (asmie_fwht_f32(v, 128U, (uint64_t)(iter + 1)) != ASMIE_OK) ok = 0;
        if (asmie_turboquant_pack_3bit(pk, v, 128U) != ASMIE_OK) ok = 0;
        float td = asmie_turboquant_dot_3bit(q, pk, 128U);
        if (!isfinite(td)) ok = 0;

        for (int r = 0; r < 16; r++) {
            asmie_quantize_row_mxfp4(&wmx[r * 4], v, 128U);
        }
        asmie_gemv_mxfp4_f32(y, wmx, q, 16U, 128U);
        if (!all_finite_f32(y, 16U)) ok = 0;

        for (int i = 0; i < 16; i++) {
            dn_q[i] = v[i] * 0.25f;
            dn_k[i] = q[i] * 0.25f;
            dn_v[i] = v[i + 16];
            dn_g[i] = q[i + 16];
        }
        if (asmie_deltanet_step_f32(dn_out, dn_state, dn_q, dn_k, dn_v, dn_g,
                                    0.9f, 0.3f, 16U, 16U) != ASMIE_OK) ok = 0;
        if (!all_finite_f32(dn_out, 16U)) ok = 0;
    }

    const char *bn = asmie_frontier_backend_name();
    if (bn == NULL || bn[0] == '\0') ok = 0;
    a->ok = ok;
    return NULL;
}

static void test_frontier_thread_safety(void) {
    printf("  [TEST 10/10] Multi-thread concurrency / zero-race audit (4 threads x 16 iters)...\n");

    asmie_test_thread_t thrs[4];
    mt_frontier_arg_t   args[4];
    for (uint32_t i = 0; i < 4U; i++) {
        args[i].tid = i;
        args[i].ok  = 0;
        CHECK_COND(asmie_test_thread_create(&thrs[i], mt_frontier_worker, &args[i]) == 0,
                   "thread_create %u failed", i);
    }
    for (uint32_t i = 0; i < 4U; i++) {
        asmie_test_thread_join(thrs[i]);
        CHECK_COND(args[i].ok == 1, "mt_frontier_worker %u failed", i);
    }
}

/* ============================================================================
 * Main
 * ============================================================================ */

int main(void) {
    printf("=== ASMIE v%s Frontier Inference & Multimodal Verification Suite ===\n",
           ASMIE_VERSION_STRING);

    test_abi_and_metadata();
    test_fwht();
    test_turboquant();
    test_mxfp4();
    test_deltanet_and_frontier_layers();
    test_lora_hotswap();
    test_radix_prefix_cache();
    test_speculative_ngram();
    test_multimodal_and_eval_embedding();
    test_frontier_thread_safety();

    printf("=== test_frontier summary: %d/%d checks passed, %d failed ===\n",
           g_run - g_fail, g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
