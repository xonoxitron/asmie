/*
 * ASMIE - Assembly Inference Engine
 * asmie_multimodal.h - Zero-Dependency Multimodal Edge Preprocessing ABI
 *
 * Strictly acyclic freestanding ISO C99 header (includes ONLY asmie_platform.h
 * and asmie_types.h). Zero external libraries (no FFTW, no libpng, no OpenCV).
 *
 * Provides:
 *   1. Audio Log-Mel Spectrogram (Cooley-Tukey radix-2 FFT + Hann window +
 *      Slaney/HTK triangular Mel filterbank, FP32 & PCM16 inputs)
 *   2. Vision RGB888 Patch Embedding (bilinear resize + channel normalization +
 *      patch linear projection + 2D sinusoidal positional embedding + LayerNorm)
 *   3. Cross-Modal Linear Projector (audio/vision features -> LLM hidden space)
 */

#ifndef ASMIE_MULTIMODAL_H
#define ASMIE_MULTIMODAL_H

#include "asmie_platform.h"
#include "asmie_types.h"

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * 1. Audio Log-Mel Spectrogram Preprocessing
 * ============================================================================ */

typedef struct asmie_mel_config_s {
    uint32_t sample_rate; /* Input sample rate in Hz (e.g. 16000) */
    uint32_t n_fft;       /* Power-of-2 FFT window length (e.g. 256, 512) */
    uint32_t hop_length;  /* Stride between consecutive frames in samples (e.g. 160) */
    uint32_t n_mels;      /* Number of Mel filterbank bins (e.g. 40, 80, 128) */
    float    f_min;       /* Minimum frequency in Hz (e.g. 0.0f) */
    float    f_max;       /* Maximum frequency in Hz (0.0f -> sample_rate / 2) */
} asmie_mel_config_t;

/* Compute exact number of output frames for `n_samples` under `cfg` (0 if invalid). */
ASMIE_API uint32_t asmie_audio_mel_frames(size_t n_samples,
                                          const asmie_mel_config_t *cfg);

/*
 * Compute log-Mel spectrogram from FP32 mono audio `pcm_f32[0..n_samples-1]`.
 * Writes `[frames, cfg->n_mels]` row-major FP32 values into `out_mel`.
 * Writes frame count into `*out_frames` when non-NULL.
 */
ASMIE_API asmie_status_t asmie_audio_mel_spectrogram(float *out_mel,
                                                     size_t out_floats,
                                                     const float *pcm_f32,
                                                     size_t n_samples,
                                                     const asmie_mel_config_t *cfg,
                                                     uint32_t *out_frames);

/* Convenience wrapper accepting signed 16-bit PCM (`int16_t`, scaled by 1/32768). */
ASMIE_API asmie_status_t asmie_audio_mel_spectrogram_pcm16(float *out_mel,
                                                           size_t out_floats,
                                                           const int16_t *pcm16,
                                                           size_t n_samples,
                                                           const asmie_mel_config_t *cfg,
                                                           uint32_t *out_frames);

/* ============================================================================
 * 2. Vision RGB888 Patch Embedding & Cross-Modal Linear Projector
 * ============================================================================ */

typedef struct asmie_vision_config_s {
    uint32_t width;      /* Target resized width (multiple of patch_size) */
    uint32_t height;     /* Target resized height (multiple of patch_size) */
    uint32_t patch_size; /* Square patch width/height in pixels (e.g. 14 or 16) */
    uint32_t embed_dim;  /* Output embedding dimension per patch */
    float    mean[3];    /* Per-channel RGB normalization mean */
    float    std[3];     /* Per-channel RGB normalization std (must be > 0) */
} asmie_vision_config_t;

/*
 * Bilinearly resize packed RGB888 image (`src_w x src_h x 3`) to
 * (`cfg->width x cfg->height`), normalize channels, slice into
 * `n_patches = (width / patch_size) * (height / patch_size)` non-overlapping
 * patches, apply linear projection `proj_w[embed_dim, patch_size*patch_size*3]`
 * + optional `proj_b[embed_dim]`, add 2D sinusoidal positional embeddings, and
 * apply per-patch LayerNorm into `out_patches[n_patches * embed_dim]`.
 */
ASMIE_API asmie_status_t asmie_vision_patch_embed(float *out_patches,
                                                  size_t out_floats,
                                                  const uint8_t *rgb888,
                                                  uint32_t src_w,
                                                  uint32_t src_h,
                                                  const asmie_vision_config_t *cfg,
                                                  const float *proj_w,
                                                  const float *proj_b,
                                                  uint32_t *out_n_patches);

/*
 * Cross-modal linear projection:
 *   out[t, o] = sum_i(in[t, i] * weight[o, i]) + (bias ? bias[o] : 0)
 * for `t in 0..n_tokens-1`, `o in 0..out_dim-1`, `i in 0..in_dim-1`.
 */
ASMIE_API asmie_status_t asmie_linear_project_f32(float *out,
                                                  const float *in,
                                                  const float *weight,
                                                  const float *bias,
                                                  uint32_t n_tokens,
                                                  uint32_t in_dim,
                                                  uint32_t out_dim);

ASMIE_EXTERN_C_END

#endif /* ASMIE_MULTIMODAL_H */
