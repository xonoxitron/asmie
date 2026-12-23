/*
 * ASMIE - Assembly Inference Engine v0.4.0
 * Example 27: 100% Offline Audio / Voice-to-LLM Edge Assistant (Whisper Mel)
 *
 * Pure ISO C99 multimodal audio pipeline (ZERO external libraries: no FFTW,
 * no libsndfile, no PortAudio; Linux, macOS, Windows MSVC & MinGW GCC 15):
 *   1. Synthesizes 3 distinct 16 kHz mono PCM16 voice command waveforms
 *      (low formant wake command, dual-tone alert ack, rising chirp sensor query)
 *   2. Extracts 80-bin Whisper Log-Mel spectrograms via
 *      `asmie_audio_mel_frames()` & `asmie_audio_mel_spectrogram_pcm16()`, and
 *      verifies exact FP32 parity against `asmie_audio_mel_spectrogram()`
 *   3. Projects Mel audio frames into LLM hidden space with
 *      `asmie_linear_project_f32()` (cross-modal audio projector)
 *   4. Injects audio embeddings directly into the Transformer via
 *      `asmie_eval_embedding()` without intermediate text transcription
 *   5. Runs zero-malloc constrained ENUM + JSON voice-intent decoding and scrubs
 *      all audio/KV buffers with `asmie_ctx_zeroize()` & `asmie_secure_zero()`!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/27_offline_voice_whisper_edge/voice_mel_edge.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/voice_mel_edge
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VOICE_SAMPLE_RATE  16000U
#define VOICE_N_FFT        512U
#define VOICE_HOP_LEN      160U
#define VOICE_N_MELS       80U
#define VOICE_N_SAMPLES    2560U /* 160 ms audio window -> 14 Mel frames */
#define VOICE_NUM_COMMANDS 3U
#define VOICE_PI           3.14159265358979323846

typedef struct voice_cmd_spec_s {
    const char *id;
    const char *label;
    double      f0_hz;
    double      f1_hz;
    int         is_chirp;
} voice_cmd_spec_t;

static const voice_cmd_spec_t g_voice_cmds[VOICE_NUM_COMMANDS] = {
    { "cmd-wake",  "low-formant wake",   320.0,  640.0, 0 },
    { "cmd-alert", "dual-tone ack",      920.0, 1840.0, 0 },
    { "cmd-query", "high-band chirp",   1400.0, 4200.0, 1 }
};

/* ============================================================================
 * 1. Standalone In-Memory Micro-Model Synthesizer (Zero Temp Files for --selftest)
 * ============================================================================ */

typedef struct vm_synth_buf_s {
    float                *weights_blob;
    size_t                weights_bytes;
    asmie_layer_weights_t layer;
    uint32_t              vocab_off[64];
    uint16_t              vocab_len[64];
    char                  vocab_blob[128];
    uint32_t              vocab_blob_len;
} vm_synth_buf_t;

static uint64_t vm_xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * UINT64_C(2685821657736338717);
}

static float vm_rng_f32(uint64_t *st, float lo, float hi) {
    double u = (double)(vm_xorshift64(st) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static void vm_set_f32_1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 1U;
    t->ne[0]    = n;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)n * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)n * sizeof(float);
}

static void vm_set_f32_2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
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

static int vm_init_synth_model(asmie_model_t *m, vm_synth_buf_t *sb) {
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
    uint64_t rng = UINT64_C(0xA51E27002026);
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
            float v = vm_rng_f32(&rng, -1.0f, 1.0f);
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
        wq[i] = vm_rng_f32(&rng, -0.08f, 0.08f);
        wk[i] = vm_rng_f32(&rng, -0.08f, 0.08f);
        wv[i] = vm_rng_f32(&rng, -0.08f, 0.08f);
        wo[i] = vm_rng_f32(&rng, -0.08f, 0.08f);
    }
    for (i = 0U; i < D; i++) {
        wq[(size_t)i * D + i] += 0.25f;
        wk[(size_t)i * D + i] += 0.25f;
        wv[(size_t)i * D + i] += 0.25f;
        wo[(size_t)i * D + i] += 0.25f;
    }
    for (i = 0U; i < n_ffn_up; i++) {
        wg[i] = vm_rng_f32(&rng, -0.08f, 0.08f);
        wu[i] = vm_rng_f32(&rng, -0.08f, 0.08f);
        wd[i] = vm_rng_f32(&rng, -0.08f, 0.08f);
    }

    sb->layer.type = ASMIE_LAYER_DENSE_ATTN;
    vm_set_f32_1d(&sb->layer.attn_norm_w, anorm, D);
    vm_set_f32_2d(&sb->layer.wq, wq, D, D);
    vm_set_f32_2d(&sb->layer.wk, wk, D, D);
    vm_set_f32_2d(&sb->layer.wv, wv, D, D);
    vm_set_f32_2d(&sb->layer.wo, wo, D, D);
    vm_set_f32_1d(&sb->layer.ffn_norm_w, fnorm, D);
    vm_set_f32_2d(&sb->layer.w_gate, wg, D, FFN);
    vm_set_f32_2d(&sb->layer.w_up,   wu, D, FFN);
    vm_set_f32_2d(&sb->layer.w_down, wd, FFN, D);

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

    vm_set_f32_2d(&m->tok_emb, tok_emb, D, V);
    vm_set_f32_1d(&m->out_norm_w, onorm, D);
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
 * 2. Synthetic PCM16 Voice Command Generator & Spectral Analysis Helpers
 * ============================================================================ */

static void synth_voice_pcm16(const voice_cmd_spec_t *spec,
                              int16_t *pcm16_out,
                              float *f32_out,
                              size_t n_samples) {
    size_t i;
    double dur = (double)n_samples / (double)VOICE_SAMPLE_RATE;
    for (i = 0U; i < n_samples; i++) {
        double t   = (double)i / (double)VOICE_SAMPLE_RATE;
        double env = 0.5 * (1.0 - cos(2.0 * VOICE_PI * (double)i / (double)n_samples));
        double sig;
        if (spec->is_chirp) {
            double k = (spec->f1_hz - spec->f0_hz) / dur;
            double phase = 2.0 * VOICE_PI * (spec->f0_hz * t + 0.5 * k * t * t);
            sig = 0.72 * sin(phase) + 0.20 * sin(2.0 * phase);
        } else {
            sig = 0.55 * sin(2.0 * VOICE_PI * spec->f0_hz * t) +
                  0.35 * sin(2.0 * VOICE_PI * spec->f1_hz * t);
        }
        double sample = env * sig;
        if (sample > 0.999) sample = 0.999;
        if (sample < -0.999) sample = -0.999;
        int32_t q = (int32_t)(sample * 32767.0);
        if (q > 32767) q = 32767;
        if (q < -32768) q = -32768;
        pcm16_out[i] = (int16_t)q;
        if (f32_out) {
            f32_out[i] = (float)q / 32768.0f;
        }
    }
}

/* Compute spectral centroid (mean Mel bin index weighted by exp(mel)) across frames. */
static double mel_spectral_centroid_bin(const float *mel, uint32_t n_frames, uint32_t n_mels) {
    double   num = 0.0;
    double   den = 0.0;
    uint32_t f;
    uint32_t b;
    for (f = 0U; f < n_frames; f++) {
        const float *row = mel + (size_t)f * (size_t)n_mels;
        float max_v = row[0];
        for (b = 1U; b < n_mels; b++) {
            if (row[b] > max_v) max_v = row[b];
        }
        for (b = 0U; b < n_mels; b++) {
            double w = exp((double)row[b] - (double)max_v);
            num += (double)b * w;
            den += w;
        }
    }
    return (den > 1e-12) ? (num / den) : 0.0;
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
        "ASMIE Example 27: Offline Audio / Voice-to-LLM Edge Assistant (Whisper Mel)\n\n"
        "Usage: %s [--model <path>] [options]\n\n"
        "Options:\n"
        "  -m, --model <path>     Model path (optional when --selftest is set)\n"
        "  -t, --threads <N>      Worker threads (default: 1)\n"
        "  --selftest             Run offline PCM16 Mel + Projector + VLM-Audio self-test\n"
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
    vm_synth_buf_t synth;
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
        if (!vm_init_synth_model(&model, &synth)) {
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

    asmie_mel_config_t mcfg;
    mcfg.sample_rate = VOICE_SAMPLE_RATE;
    mcfg.n_fft       = VOICE_N_FFT;
    mcfg.hop_length  = VOICE_HOP_LEN;
    mcfg.n_mels      = VOICE_N_MELS;
    mcfg.f_min       = 0.0f;
    mcfg.f_max       = 8000.0f;

    uint32_t expected_frames = asmie_audio_mel_frames(VOICE_N_SAMPLES, &mcfg);
    uint32_t hidden_dim      = model.cfg.hidden_size;
    uint32_t vocab_size      = model.cfg.vocab_size;

    int16_t *pcm16_buf   = (int16_t *)calloc(VOICE_N_SAMPLES, sizeof(int16_t));
    float   *pcm_f32_buf = (float *)calloc(VOICE_N_SAMPLES, sizeof(float));
    float   *mel_pcm16   = (float *)calloc((size_t)expected_frames * VOICE_N_MELS, sizeof(float));
    float   *mel_f32     = (float *)calloc((size_t)expected_frames * VOICE_N_MELS, sizeof(float));
    float   *proj_w      = (float *)calloc((size_t)hidden_dim * VOICE_N_MELS, sizeof(float));
    float   *proj_b      = (float *)calloc((size_t)hidden_dim, sizeof(float));
    float   *audio_embs  = (float *)calloc((size_t)expected_frames * (size_t)hidden_dim, sizeof(float));
    float   *cmd_logits  = (float *)calloc(VOICE_NUM_COMMANDS * (size_t)vocab_size, sizeof(float));
    float   *repeat_log  = (float *)calloc((size_t)vocab_size, sizeof(float));

    if (expected_frames == 0U || !pcm16_buf || !pcm_f32_buf || !mel_pcm16 || !mel_f32 ||
        !proj_w || !proj_b || !audio_embs || !cmd_logits || !repeat_log) {
        fprintf(stderr, "Error: out of memory allocating voice pipeline buffers\n");
        goto cleanup_fail;
    }

    /* Deterministic audio-to-LLM cross-modal linear projector W[hidden_dim, 80] */
    {
        uint64_t prng = UINT64_C(0xA51E27A0D100);
        uint32_t r;
        uint32_t c;
        float scale = 1.0f / sqrtf((float)VOICE_N_MELS);
        for (r = 0U; r < hidden_dim; r++) {
            proj_b[r] = 0.0f;
            for (c = 0U; c < VOICE_N_MELS; c++) {
                proj_w[(size_t)r * VOICE_N_MELS + c] = vm_rng_f32(&prng, -scale, scale);
            }
        }
    }

    printf("=== ASMIE v%s Offline Voice-to-LLM Edge Assistant (Whisper Mel)%s ===\n",
           ASMIE_VERSION_STRING, selftest ? " [SELFTEST]" : "");
    printf("  Model   : %s | backend=%s | hidden=%u\n",
           model_path ? model_path : "(in-memory selftest micro-LLM)",
           ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
           (unsigned)hidden_dim);
    printf("  Audio   : %u Hz PCM16 | n_fft=%u | hop=%u | n_mels=%u | frames=%u\n\n",
           (unsigned)VOICE_SAMPLE_RATE, (unsigned)VOICE_N_FFT,
           (unsigned)VOICE_HOP_LEN, (unsigned)VOICE_N_MELS, (unsigned)expected_frames);

    static const char * const intent_choices[4] = {
        "lights_on", "alarm_ack", "temp_read", "standby"
    };

    double centroids[VOICE_NUM_COMMANDS];
    int    pcm_f32_parity_ok = 1;
    int    all_finite_ok     = 1;
    int    enum_all_valid    = 1;
    int    json_fsm_ok       = 1;
    uint32_t ci;

    for (ci = 0U; ci < VOICE_NUM_COMMANDS; ci++) {
        uint32_t out_frames_16 = 0U;
        uint32_t out_frames_32 = 0U;
        uint64_t t0 = asmie_time_ns();

        synth_voice_pcm16(&g_voice_cmds[ci], pcm16_buf, pcm_f32_buf, VOICE_N_SAMPLES);

        st = asmie_audio_mel_spectrogram_pcm16(mel_pcm16,
                                               (size_t)expected_frames * VOICE_N_MELS,
                                               pcm16_buf, VOICE_N_SAMPLES,
                                               &mcfg, &out_frames_16);
        if (st != ASMIE_OK || out_frames_16 != expected_frames) {
            fprintf(stderr, "Error: asmie_audio_mel_spectrogram_pcm16 failed: %s\n",
                    asmie_status_str(st));
            goto cleanup_fail;
        }

        st = asmie_audio_mel_spectrogram(mel_f32,
                                         (size_t)expected_frames * VOICE_N_MELS,
                                         pcm_f32_buf, VOICE_N_SAMPLES,
                                         &mcfg, &out_frames_32);
        if (st != ASMIE_OK || out_frames_32 != expected_frames) {
            goto cleanup_fail;
        }

        /* Verify PCM16 vs FP32 Mel parity & finiteness */
        size_t total_mel = (size_t)expected_frames * VOICE_N_MELS;
        size_t m_idx;
        float  max_mel_diff = 0.0f;
        for (m_idx = 0U; m_idx < total_mel; m_idx++) {
            if (!isfinite(mel_pcm16[m_idx]) || !isfinite(mel_f32[m_idx])) {
                all_finite_ok = 0;
            }
            float d = fabsf(mel_pcm16[m_idx] - mel_f32[m_idx]);
            if (d > max_mel_diff) max_mel_diff = d;
        }
        if (max_mel_diff > 1e-4f) {
            pcm_f32_parity_ok = 0;
        }
        centroids[ci] = mel_spectral_centroid_bin(mel_pcm16, expected_frames, VOICE_N_MELS);

        /* Project [frames, 80] -> [frames, hidden_dim] via cross-modal projector */
        st = asmie_linear_project_f32(audio_embs, mel_pcm16, proj_w, proj_b,
                                      expected_frames, VOICE_N_MELS, hidden_dim);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: asmie_linear_project_f32 failed: %s\n",
                    asmie_status_str(st));
            goto cleanup_fail;
        }

        /* Inject projected audio embeddings directly into Transformer via asmie_eval_embedding */
        uint32_t n_audio_toks = (expected_frames <= 8U) ? expected_frames : 8U;
        float   *dst_logits   = cmd_logits + (size_t)ci * (size_t)vocab_size;
        uint32_t f;
        asmie_ctx_reset_kv(ctx);
        for (f = 0U; f < n_audio_toks; f++) {
            st = asmie_eval_embedding(ctx, audio_embs + (size_t)f * (size_t)hidden_dim,
                                      hidden_dim, f,
                                      (f + 1U == n_audio_toks) ? dst_logits : NULL);
            if (st != ASMIE_OK) {
                fprintf(stderr, "Error: asmie_eval_embedding failed at frame %u: %s\n",
                        (unsigned)f, asmie_status_str(st));
                goto cleanup_fail;
            }
        }

        /* Constrained closed-set ENUM voice-intent decoding from audio-conditioned KV */
        asmie_grammar_t enum_gram;
        st = asmie_grammar_init_enum(&enum_gram, intent_choices, 4U);
        if (st != ASMIE_OK) goto cleanup_fail;

        asmie_sampler_config_t scfg = asmie_sampler_default_config();
        scfg.temperature = 0.0f;
        scfg.seed        = UINT64_C(42);
        scfg.grammar     = &enum_gram;
        scfg.grammar_tok = &model.tokenizer;

        asmie_sampler_state_t sst;
        asmie_sampler_init(&sst, &scfg, NULL);

        char     intent_out[64];
        size_t   intent_len = 0U;
        uint32_t pos = n_audio_toks;
        uint32_t step;
        float   *cur_logits = ctx->logits;
        memset(intent_out, 0, sizeof(intent_out));

        for (step = 0U; step < 16U; step++) {
            int32_t tok = asmie_sampler_sample(&sst, cur_logits, vocab_size, NULL);
            char    piece[32];
            size_t  plen = 0U;
            if (asmie_detokenize(&model.tokenizer, tok, piece, sizeof(piece) - 1U, &plen) == ASMIE_OK &&
                plen > 0U && intent_len + plen < sizeof(intent_out)) {
                memcpy(intent_out + intent_len, piece, plen);
                intent_len += plen;
                intent_out[intent_len] = '\0';
            }
            if (enum_gram.complete) {
                break;
            }
            st = asmie_eval_token(ctx, tok, pos, &cur_logits);
            if (st != ASMIE_OK || !cur_logits) goto cleanup_fail;
            pos++;
        }

        int matched_choice = 0;
        {
            uint32_t k;
            for (k = 0U; k < 4U; k++) {
                if (strcmp(intent_out, intent_choices[k]) == 0) {
                    matched_choice = 1;
                    break;
                }
            }
        }
        if (!matched_choice || !enum_gram.complete) {
            enum_all_valid = 0;
        }

        /* Also exercise zero-malloc RFC 8259 JSON constrained step on audio logits */
        if (ci == 0U) {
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
        }

        uint64_t t1 = asmie_time_ns();
        double   ms = (t1 >= t0) ? ((double)(t1 - t0) * 1e-6) : 0.0;

        printf("  %-10s (%-16s) | centroid_bin=%5.2f | mel_err=%.1e | %.2f ms\n",
               g_voice_cmds[ci].id, g_voice_cmds[ci].label,
               centroids[ci], (double)max_mel_diff, ms);
        printf("    -> {\"offline\":true,\"command_id\":\"%s\",\"intent\":\"%s\",\"mel_frames\":%u,\"audio_tokens\":%u}\n",
               g_voice_cmds[ci].id, intent_out,
               (unsigned)expected_frames, (unsigned)n_audio_toks);

        /* Repeatability check on command 0 */
        if (ci == 0U) {
            asmie_ctx_reset_kv(ctx);
            for (f = 0U; f < n_audio_toks; f++) {
                st = asmie_eval_embedding(ctx, audio_embs + (size_t)f * (size_t)hidden_dim,
                                          hidden_dim, f,
                                          (f + 1U == n_audio_toks) ? repeat_log : NULL);
                if (st != ASMIE_OK) goto cleanup_fail;
            }
        }
    }

    /* Spectral monotonicity: low-formant < dual-tone < high-band chirp */
    int spectral_order_ok = (centroids[0] < centroids[1]) && (centroids[1] < centroids[2]);

    /* Verify distinct commands produce distinct LLM logit outputs & exact repeatability */
    float diff_0_vs_2 = 0.0f;
    float diff_repeat = 0.0f;
    uint32_t v;
    for (v = 0U; v < vocab_size; v++) {
        float d02 = fabsf(cmd_logits[v] - cmd_logits[2U * (size_t)vocab_size + v]);
        float dr  = fabsf(cmd_logits[v] - repeat_log[v]);
        if (d02 > diff_0_vs_2) diff_0_vs_2 = d02;
        if (dr > diff_repeat)  diff_repeat = dr;
    }
    int distinct_ok = (diff_0_vs_2 > 1e-4f);
    int repeat_ok   = (diff_repeat == 0.0f);

    /* Privacy scrub: zeroize PCM, Mel, embeddings, and Transformer KV */
    asmie_ctx_zeroize(ctx);
    asmie_secure_zero(pcm16_buf, VOICE_N_SAMPLES * sizeof(int16_t));
    asmie_secure_zero(pcm_f32_buf, VOICE_N_SAMPLES * sizeof(float));
    asmie_secure_zero(mel_pcm16, (size_t)expected_frames * VOICE_N_MELS * sizeof(float));
    asmie_secure_zero(audio_embs, (size_t)expected_frames * (size_t)hidden_dim * sizeof(float));

    int ok = all_finite_ok && pcm_f32_parity_ok && spectral_order_ok &&
             distinct_ok && repeat_ok && enum_all_valid && json_fsm_ok;

    printf("\n[VERIFY] mel_finite=%s | pcm16_f32=%s | spectral_order=%s | distinct=%.3e | repeat=%.1e | enum=%s | json=%s -> %s\n",
           all_finite_ok ? "PASS" : "FAIL",
           pcm_f32_parity_ok ? "PASS" : "FAIL",
           spectral_order_ok ? "PASS" : "FAIL",
           (double)diff_0_vs_2,
           (double)diff_repeat,
           enum_all_valid ? "PASS" : "FAIL",
           json_fsm_ok ? "PASS" : "FAIL",
           ok ? "ALL OFFLINE VOICE-TO-LLM CHECKS PASSED" : "FAILED");

    free(repeat_log);
    free(cmd_logits);
    free(audio_embs);
    free(proj_b);
    free(proj_w);
    free(mel_f32);
    free(mel_pcm16);
    free(pcm_f32_buf);
    free(pcm16_buf);
    asmie_ctx_destroy(ctx);
    if (using_synth) free(synth.weights_blob);
    else asmie_model_free(&model);
    return ok ? 0 : 1;

cleanup_fail:
    free(repeat_log);
    free(cmd_logits);
    free(audio_embs);
    free(proj_b);
    free(proj_w);
    free(mel_f32);
    free(mel_pcm16);
    free(pcm_f32_buf);
    free(pcm16_buf);
    asmie_ctx_destroy(ctx);
    if (using_synth) free(synth.weights_blob);
    else asmie_model_free(&model);
    return 1;
}
