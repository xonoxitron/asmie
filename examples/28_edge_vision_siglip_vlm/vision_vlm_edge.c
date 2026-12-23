/*
 * ASMIE - Assembly Inference Engine v0.4.0
 * Example 28: 100% Offline Edge Vision-Language Inspector (SigLIP / ViT VLM)
 *
 * Pure ISO C99 multimodal vision pipeline (ZERO external libraries: no OpenCV,
 * no libpng, no stb_image; Linux, macOS, Windows MSVC & MinGW GCC 15):
 *   1. Synthesizes 3 realistic 64x64 RGB888 industrial PCB inspection frames
 *      (`pcb-pass`, `pcb-solder-bridge`, `pcb-missing-ic`) with SHA-256 frame IDs
 *   2. Runs `asmie_vision_patch_embed()` (bilinear resize 64x64 -> 32x32,
 *      SigLIP normalization, 8x8 -> 16 patchify, linear patch projection,
 *      2D sinusoidal positional embeddings, and per-patch LayerNorm)
 *   3. Maps visual patch embeddings into LLM hidden space via cross-modal
 *      `asmie_linear_project_f32()`
 *   4. Injects visual patch tokens directly into the Transformer KV cache via
 *      `asmie_eval_embedding()` and decodes structured ENUM + JSON inspection
 *      verdicts completely offline!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/28_edge_vision_siglip_vlm/vision_vlm_edge.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/vision_vlm_edge
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VIS_SRC_W      64U
#define VIS_SRC_H      64U
#define VIS_DST_W      32U
#define VIS_DST_H      32U
#define VIS_PATCH_SZ   8U
#define VIS_N_PATCHES  ((VIS_DST_W / VIS_PATCH_SZ) * (VIS_DST_H / VIS_PATCH_SZ)) /* 16 */
#define VIS_PATCH_DIM  (VIS_PATCH_SZ * VIS_PATCH_SZ * 3U)                        /* 192 */
#define VIS_EMBED_DIM  32U
#define VIS_NUM_FRAMES 3U

typedef enum vis_frame_kind_e {
    VIS_FRAME_PASS    = 0,
    VIS_FRAME_BRIDGE  = 1,
    VIS_FRAME_MISSING = 2
} vis_frame_kind_t;

typedef struct vis_frame_spec_s {
    vis_frame_kind_t kind;
    const char      *id;
    const char      *desc;
} vis_frame_spec_t;

static const vis_frame_spec_t g_frames[VIS_NUM_FRAMES] = {
    { VIS_FRAME_PASS,    "pcb-pass",          "nominal green mask + QFN + pads" },
    { VIS_FRAME_BRIDGE,  "pcb-solder-bridge", "shorted copper/thermal bridge" },
    { VIS_FRAME_MISSING, "pcb-missing-ic",    "absent central QFN void" }
};

/* ============================================================================
 * 1. Standalone In-Memory Micro-Model Synthesizer (Zero Temp Files for --selftest)
 * ============================================================================ */

typedef struct vl_synth_buf_s {
    float                *weights_blob;
    size_t                weights_bytes;
    asmie_layer_weights_t layer;
    uint32_t              vocab_off[64];
    uint16_t              vocab_len[64];
    char                  vocab_blob[128];
    uint32_t              vocab_blob_len;
} vl_synth_buf_t;

static uint64_t vl_xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static float vl_rng_f32(uint64_t *st, float lo, float hi) {
    double u = (double)(vl_xorshift64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static void vl_set_f32_1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 1U;
    t->ne[0]    = n;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)n * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)n * sizeof(float);
}

static void vl_set_f32_2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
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

static int vl_init_synth_model(asmie_model_t *m, vl_synth_buf_t *sb) {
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
    uint64_t rng = UINT64_C(0xA51E28002026);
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
            float v = vl_rng_f32(&rng, -1.0f, 1.0f);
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
        wq[i] = vl_rng_f32(&rng, -0.08f, 0.08f);
        wk[i] = vl_rng_f32(&rng, -0.08f, 0.08f);
        wv[i] = vl_rng_f32(&rng, -0.08f, 0.08f);
        wo[i] = vl_rng_f32(&rng, -0.08f, 0.08f);
    }
    for (i = 0U; i < D; i++) {
        wq[(size_t)i * D + i] += 0.25f;
        wk[(size_t)i * D + i] += 0.25f;
        wv[(size_t)i * D + i] += 0.25f;
        wo[(size_t)i * D + i] += 0.25f;
    }
    for (i = 0U; i < n_ffn_up; i++) {
        wg[i] = vl_rng_f32(&rng, -0.08f, 0.08f);
        wu[i] = vl_rng_f32(&rng, -0.08f, 0.08f);
        wd[i] = vl_rng_f32(&rng, -0.08f, 0.08f);
    }

    sb->layer.type = ASMIE_LAYER_DENSE_ATTN;
    vl_set_f32_1d(&sb->layer.attn_norm_w, anorm, D);
    vl_set_f32_2d(&sb->layer.wq, wq, D, D);
    vl_set_f32_2d(&sb->layer.wk, wk, D, D);
    vl_set_f32_2d(&sb->layer.wv, wv, D, D);
    vl_set_f32_2d(&sb->layer.wo, wo, D, D);
    vl_set_f32_1d(&sb->layer.ffn_norm_w, fnorm, D);
    vl_set_f32_2d(&sb->layer.w_gate, wg, D, FFN);
    vl_set_f32_2d(&sb->layer.w_up,   wu, D, FFN);
    vl_set_f32_2d(&sb->layer.w_down, wd, FFN, D);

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

    vl_set_f32_2d(&m->tok_emb, tok_emb, D, V);
    vl_set_f32_1d(&m->out_norm_w, onorm, D);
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
 * 2. Synthetic RGB888 Industrial PCB Frame Generator
 * ============================================================================ */

static void draw_rect_rgb(uint8_t *rgb, uint32_t w, uint32_t h,
                          uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
                          uint8_t r, uint8_t g, uint8_t b) {
    uint32_t y;
    uint32_t x;
    for (y = y0; y < y1 && y < h; y++) {
        for (x = x0; x < x1 && x < w; x++) {
            size_t idx = ((size_t)y * (size_t)w + (size_t)x) * 3U;
            rgb[idx + 0U] = r;
            rgb[idx + 1U] = g;
            rgb[idx + 2U] = b;
        }
    }
}

static void synth_pcb_rgb888(vis_frame_kind_t kind, uint8_t *rgb,
                             uint32_t w, uint32_t h) {
    /* Base green FR-4 solder mask */
    draw_rect_rgb(rgb, w, h, 0U, 0U, w, h, 20U, 96U, 44U);

    /* White silkscreen border frame */
    draw_rect_rgb(rgb, w, h, 4U, 4U, w - 4U, 6U, 235U, 235U, 235U);
    draw_rect_rgb(rgb, w, h, 4U, h - 6U, w - 4U, h - 4U, 235U, 235U, 235U);

    /* Symmetric gold SMD pads along left and right sides */
    uint32_t p;
    for (p = 0U; p < 4U; p++) {
        uint32_t py = 14U + p * 10U;
        draw_rect_rgb(rgb, w, h, 10U, py, 18U, py + 5U, 224U, 186U, 64U);
        draw_rect_rgb(rgb, w, h, 46U, py, 54U, py + 5U, 224U, 186U, 64U);
    }

    /* Central QFN IC package (present unless VIS_FRAME_MISSING) */
    if (kind == VIS_FRAME_MISSING) {
        draw_rect_rgb(rgb, w, h, 20U, 16U, 44U, 48U, 198U, 204U, 178U);
    } else {
        draw_rect_rgb(rgb, w, h, 20U, 16U, 44U, 48U, 28U, 30U, 34U);
        /* Pin-1 laser dot */
        draw_rect_rgb(rgb, w, h, 23U, 19U, 27U, 23U, 210U, 210U, 210U);
    }

    /* Bright metallic/thermal solder bridge anomaly shorting pads on right edge */
    if (kind == VIS_FRAME_BRIDGE) {
        draw_rect_rgb(rgb, w, h, 44U, 16U, 58U, 42U, 248U, 68U, 52U);
    }
}

static float l2_distance(const float *a, const float *b, size_t n) {
    double sum = 0.0;
    size_t i;
    for (i = 0U; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        sum += d * d;
    }
    return (float)sqrt(sum);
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
        "ASMIE Example 28: Offline Edge Vision-Language Inspector (SigLIP / ViT VLM)\n\n"
        "Usage: %s [--model <path>] [options]\n\n"
        "Options:\n"
        "  -m, --model <path>     Model path (optional when --selftest is set)\n"
        "  -t, --threads <N>      Worker threads (default: 1)\n"
        "  --selftest             Run offline RGB888 SigLIP + Projector + VLM self-test\n"
        "  -h, --help             Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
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
    vl_synth_buf_t synth;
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
        if (!vl_init_synth_model(&model, &synth)) {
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
        if (using_synth) free(synth.weights_blob);
        else asmie_model_free(&model);
        return 1;
    }

    uint32_t hidden_dim = model.cfg.hidden_size;
    uint32_t vocab_size = model.cfg.vocab_size;
    size_t   rgb_bytes  = (size_t)VIS_SRC_W * (size_t)VIS_SRC_H * 3U;

    uint8_t *rgb_buf      = (uint8_t *)calloc(rgb_bytes, 1U);
    float   *patch_proj_w = (float *)calloc((size_t)VIS_EMBED_DIM * VIS_PATCH_DIM, sizeof(float));
    float   *patch_proj_b = (float *)calloc((size_t)VIS_EMBED_DIM, sizeof(float));
    float   *vlm_proj_w   = (float *)calloc((size_t)hidden_dim * VIS_EMBED_DIM, sizeof(float));
    float   *vlm_proj_b   = (float *)calloc((size_t)hidden_dim, sizeof(float));
    float   *all_patches  = (float *)calloc(VIS_NUM_FRAMES * (size_t)VIS_N_PATCHES * VIS_EMBED_DIM, sizeof(float));
    float   *vlm_tokens   = (float *)calloc((size_t)VIS_N_PATCHES * (size_t)hidden_dim, sizeof(float));
    float   *frame_logits = (float *)calloc(VIS_NUM_FRAMES * (size_t)vocab_size, sizeof(float));
    float   *repeat_log   = (float *)calloc((size_t)vocab_size, sizeof(float));

    if (!rgb_buf || !patch_proj_w || !patch_proj_b || !vlm_proj_w || !vlm_proj_b ||
        !all_patches || !vlm_tokens || !frame_logits || !repeat_log) {
        fprintf(stderr, "Error: out of memory allocating VLM buffers\n");
        goto cleanup_fail;
    }

    /* Deterministic SigLIP patch encoder + cross-modal projector weights */
    {
        uint64_t prng = UINT64_C(0xA51E28516100);
        size_t   i;
        float    s_patch = 1.0f / sqrtf((float)VIS_PATCH_DIM);
        float    s_vlm   = 1.0f / sqrtf((float)VIS_EMBED_DIM);
        for (i = 0U; i < (size_t)VIS_EMBED_DIM * VIS_PATCH_DIM; i++) {
            patch_proj_w[i] = vl_rng_f32(&prng, -s_patch, s_patch);
        }
        for (i = 0U; i < (size_t)hidden_dim * VIS_EMBED_DIM; i++) {
            vlm_proj_w[i] = vl_rng_f32(&prng, -s_vlm, s_vlm);
        }
    }

    asmie_vision_config_t vcfg;
    vcfg.width      = VIS_DST_W;
    vcfg.height     = VIS_DST_H;
    vcfg.patch_size = VIS_PATCH_SZ;
    vcfg.embed_dim  = VIS_EMBED_DIM;
    vcfg.mean[0]    = 0.5f;
    vcfg.mean[1]    = 0.5f;
    vcfg.mean[2]    = 0.5f;
    vcfg.std[0]     = 0.5f;
    vcfg.std[1]     = 0.5f;
    vcfg.std[2]     = 0.5f;

    printf("=== ASMIE v%s Offline Edge Vision-Language Inspector (SigLIP/ViT)%s ===\n",
           ASMIE_VERSION_STRING, selftest ? " [SELFTEST]" : "");
    printf("  Model   : %s | backend=%s | hidden=%u\n",
           model_path ? model_path : "(in-memory selftest micro-LLM)",
           ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
           (unsigned)hidden_dim);
    printf("  Vision  : %ux%u RGB888 -> %ux%u | patch=%u (%u patches x %uD)\n\n",
           (unsigned)VIS_SRC_W, (unsigned)VIS_SRC_H,
           (unsigned)VIS_DST_W, (unsigned)VIS_DST_H,
           (unsigned)VIS_PATCH_SZ, (unsigned)VIS_N_PATCHES, (unsigned)VIS_EMBED_DIM);

    static const char * const verdict_choices[3] = { "pass", "bridge", "missing" };

    int      all_patches_ln_ok = 1;
    int      enum_all_valid    = 1;
    int      json_fsm_ok       = 1;
    uint32_t fi;

    for (fi = 0U; fi < VIS_NUM_FRAMES; fi++) {
        uint8_t  frame_sha[32];
        char     frame_sha_hex[65];
        uint32_t out_n_patches = 0U;
        float   *dst_patches   = all_patches + (size_t)fi * (size_t)VIS_N_PATCHES * VIS_EMBED_DIM;
        float   *dst_logits    = frame_logits + (size_t)fi * (size_t)vocab_size;
        uint64_t t0 = asmie_time_ns();

        synth_pcb_rgb888(g_frames[fi].kind, rgb_buf, VIS_SRC_W, VIS_SRC_H);
        asmie_sha256(rgb_buf, rgb_bytes, frame_sha);
        asmie_sha256_hex(frame_sha, frame_sha_hex);

        /* Step 1: SigLIP/ViT patch embedding (resize + norm + linear + 2D pos + LayerNorm) */
        st = asmie_vision_patch_embed(dst_patches,
                                      (size_t)VIS_N_PATCHES * VIS_EMBED_DIM,
                                      rgb_buf, VIS_SRC_W, VIS_SRC_H,
                                      &vcfg, patch_proj_w, patch_proj_b,
                                      &out_n_patches);
        if (st != ASMIE_OK || out_n_patches != VIS_N_PATCHES) {
            fprintf(stderr, "Error: asmie_vision_patch_embed failed: %s\n",
                    asmie_status_str(st));
            goto cleanup_fail;
        }

        /* Verify every patch vector is finite and LayerNorm-normalized (mean ~ 0, var ~ 1) */
        uint32_t p;
        for (p = 0U; p < VIS_N_PATCHES; p++) {
            const float *pv = dst_patches + (size_t)p * VIS_EMBED_DIM;
            double sum = 0.0;
            double sum_sq = 0.0;
            uint32_t k;
            for (k = 0U; k < VIS_EMBED_DIM; k++) {
                if (!isfinite(pv[k])) {
                    all_patches_ln_ok = 0;
                }
                sum += (double)pv[k];
                sum_sq += (double)pv[k] * (double)pv[k];
            }
            double mean = sum / (double)VIS_EMBED_DIM;
            double var  = (sum_sq / (double)VIS_EMBED_DIM) - mean * mean;
            if (fabs(mean) > 1e-3 || fabs(var - 1.0) > 5e-2) {
                all_patches_ln_ok = 0;
            }
        }

        /* Step 2: Cross-modal projector [16, 32] -> [16, hidden_dim] */
        st = asmie_linear_project_f32(vlm_tokens, dst_patches, vlm_proj_w, vlm_proj_b,
                                      VIS_N_PATCHES, VIS_EMBED_DIM, hidden_dim);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: asmie_linear_project_f32 failed: %s\n",
                    asmie_status_str(st));
            goto cleanup_fail;
        }

        /* Step 3: Inject all 16 visual tokens into LLM KV cache via asmie_eval_embedding */
        asmie_ctx_reset_kv(ctx);
        for (p = 0U; p < VIS_N_PATCHES; p++) {
            st = asmie_eval_embedding(ctx, vlm_tokens + (size_t)p * (size_t)hidden_dim,
                                      hidden_dim, p,
                                      (p + 1U == VIS_N_PATCHES) ? dst_logits : NULL);
            if (st != ASMIE_OK) {
                fprintf(stderr, "Error: asmie_eval_embedding failed at patch %u: %s\n",
                        (unsigned)p, asmie_status_str(st));
                goto cleanup_fail;
            }
        }

        /* Step 4: Constrained ENUM inspection verdict from vision-conditioned KV */
        asmie_grammar_t enum_gram;
        st = asmie_grammar_init_enum(&enum_gram, verdict_choices, 3U);
        if (st != ASMIE_OK) goto cleanup_fail;

        asmie_sampler_config_t scfg = asmie_sampler_default_config();
        scfg.temperature = 0.0f;
        scfg.seed        = UINT64_C(42);
        scfg.grammar     = &enum_gram;
        scfg.grammar_tok = &model.tokenizer;

        asmie_sampler_state_t sst;
        asmie_sampler_init(&sst, &scfg, NULL);

        char     verdict[64];
        size_t   vlen = 0U;
        uint32_t pos  = VIS_N_PATCHES;
        uint32_t step;
        float   *cur_logits = ctx->logits;
        memset(verdict, 0, sizeof(verdict));

        for (step = 0U; step < 16U; step++) {
            int32_t tok = asmie_sampler_sample(&sst, cur_logits, vocab_size, NULL);
            char    piece[32];
            size_t  plen = 0U;
            if (asmie_detokenize(&model.tokenizer, tok, piece, sizeof(piece) - 1U, &plen) == ASMIE_OK &&
                plen > 0U && vlen + plen < sizeof(verdict)) {
                memcpy(verdict + vlen, piece, plen);
                vlen += plen;
                verdict[vlen] = '\0';
            }
            if (enum_gram.complete) {
                break;
            }
            st = asmie_eval_token(ctx, tok, pos, &cur_logits);
            if (st != ASMIE_OK || !cur_logits) goto cleanup_fail;
            pos++;
        }

        int valid_v = 0;
        {
            uint32_t k;
            for (k = 0U; k < 3U; k++) {
                if (strcmp(verdict, verdict_choices[k]) == 0) {
                    valid_v = 1;
                    break;
                }
            }
        }
        if (!valid_v || !enum_gram.complete) {
            enum_all_valid = 0;
        }

        if (fi == 0U) {
            asmie_grammar_t jg;
            if (asmie_grammar_init_json(&jg) != ASMIE_OK) {
                json_fsm_ok = 0;
            } else {
                float *jlogits = (float *)calloc((size_t)vocab_size, sizeof(float));
                if (!jlogits) goto cleanup_fail;
                memcpy(jlogits, dst_logits, (size_t)vocab_size * sizeof(float));
                if (asmie_grammar_filter_logits(&jg, &model.tokenizer, jlogits, vocab_size) != ASMIE_OK) {
                    json_fsm_ok = 0;
                }
                free(jlogits);
            }
            /* Exact repeatability check on frame 0 */
            asmie_ctx_reset_kv(ctx);
            for (p = 0U; p < VIS_N_PATCHES; p++) {
                st = asmie_eval_embedding(ctx, vlm_tokens + (size_t)p * (size_t)hidden_dim,
                                          hidden_dim, p,
                                          (p + 1U == VIS_N_PATCHES) ? repeat_log : NULL);
                if (st != ASMIE_OK) goto cleanup_fail;
            }
        }

        uint64_t t1 = asmie_time_ns();
        double   ms = (t1 >= t0) ? ((double)(t1 - t0) * 1e-6) : 0.0;
        float    patch_dist = (fi > 0U)
                                  ? l2_distance(all_patches, dst_patches,
                                                (size_t)VIS_N_PATCHES * VIS_EMBED_DIM)
                                  : 0.0f;

        printf("  %-17s | sha256=%.12s... | l2_vs_pass=%6.3f | %.2f ms\n",
               g_frames[fi].id, frame_sha_hex, (double)patch_dist, ms);
        printf("    -> {\"offline\":true,\"frame\":\"%s\",\"verdict\":\"%s\",\"patches\":%u,\"sha256\":\"%.16s\"}\n",
               g_frames[fi].id, verdict, (unsigned)out_n_patches, frame_sha_hex);
    }

    float dist_bridge  = l2_distance(all_patches,
                                     all_patches + (size_t)VIS_N_PATCHES * VIS_EMBED_DIM,
                                     (size_t)VIS_N_PATCHES * VIS_EMBED_DIM);
    float dist_missing = l2_distance(all_patches,
                                     all_patches + 2U * (size_t)VIS_N_PATCHES * VIS_EMBED_DIM,
                                     (size_t)VIS_N_PATCHES * VIS_EMBED_DIM);

    float logit_diff_01 = 0.0f;
    float logit_repeat  = 0.0f;
    uint32_t v;
    for (v = 0U; v < vocab_size; v++) {
        float d01 = fabsf(frame_logits[v] - frame_logits[(size_t)vocab_size + v]);
        float dr  = fabsf(frame_logits[v] - repeat_log[v]);
        if (d01 > logit_diff_01) logit_diff_01 = d01;
        if (dr > logit_repeat)   logit_repeat  = dr;
    }

    int visual_discrim_ok = (dist_bridge > 0.1f) && (dist_missing > 0.1f) &&
                            (logit_diff_01 > 1e-4f);
    int repeat_ok         = (logit_repeat == 0.0f);

    asmie_ctx_zeroize(ctx);
    asmie_secure_zero(rgb_buf, rgb_bytes);
    asmie_secure_zero(vlm_tokens, (size_t)VIS_N_PATCHES * (size_t)hidden_dim * sizeof(float));

    int ok = all_patches_ln_ok && visual_discrim_ok && repeat_ok &&
             enum_all_valid && json_fsm_ok;

    printf("\n[VERIFY] patch_ln=%s | discrim(bridge=%.2f,miss=%.2f,logit=%.2e)=%s | repeat=%.1e | enum=%s | json=%s -> %s\n",
           all_patches_ln_ok ? "PASS" : "FAIL",
           (double)dist_bridge, (double)dist_missing, (double)logit_diff_01,
           visual_discrim_ok ? "PASS" : "FAIL",
           (double)logit_repeat,
           enum_all_valid ? "PASS" : "FAIL",
           json_fsm_ok ? "PASS" : "FAIL",
           ok ? "ALL OFFLINE EDGE VISION-VLM CHECKS PASSED" : "FAILED");

    free(repeat_log);
    free(frame_logits);
    free(vlm_tokens);
    free(all_patches);
    free(vlm_proj_b);
    free(vlm_proj_w);
    free(patch_proj_b);
    free(patch_proj_w);
    free(rgb_buf);
    asmie_ctx_destroy(ctx);
    if (using_synth) free(synth.weights_blob);
    else asmie_model_free(&model);
    return ok ? 0 : 1;

cleanup_fail:
    free(repeat_log);
    free(frame_logits);
    free(vlm_tokens);
    free(all_patches);
    free(vlm_proj_b);
    free(vlm_proj_w);
    free(patch_proj_b);
    free(patch_proj_w);
    free(rgb_buf);
    asmie_ctx_destroy(ctx);
    if (using_synth) free(synth.weights_blob);
    else asmie_model_free(&model);
    return 1;
}
