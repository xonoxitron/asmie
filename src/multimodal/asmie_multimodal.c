/*
 * ASMIE - Assembly Inference Engine
 * src/multimodal/asmie_multimodal.c - Zero-Dependency Multimodal Edge DSP & Vision
 *
 * Strictly freestanding ISO C99 (zero <math.h>, zero <stdlib.h>, zero malloc,
 * zero external libraries, zero mutable static globals).
 *
 * Implements all 5 ASMIE_0.4 multimodal edge preprocessing APIs:
 *   1. asmie_audio_mel_frames
 *   2. asmie_audio_mel_spectrogram        (FP32 mono audio -> log-Mel spectrogram)
 *   3. asmie_audio_mel_spectrogram_pcm16  (PCM16 mono audio -> log-Mel spectrogram)
 *   4. asmie_vision_patch_embed           (RGB888 -> bilinear resize -> normalize ->
 *                                          patch linear proj -> 2D sin/cos pos -> LN)
 *   5. asmie_linear_project_f32           (Cross-modal linear projector)
 */

#include "asmie/asmie_multimodal.h"

#define ASMIE_MM_MAX_FFT   4096U
#define ASMIE_MM_MAX_MELS   512U

/* ============================================================================
 * 1. Self-Contained Freestanding Math Primitives (Zero libc / libm)
 * ============================================================================ */

static float mm_rsqrtf(float x) {
    uint32_t bits;
    float xhalf, y;

    if (x != x) {
        return x;
    }
    if (x <= 0.0f) {
        return 0.0f;
    }
    bits = asmie_f32_to_bits(x);
    if ((bits & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000)) {
        return 0.0f;
    }
    if ((bits & UINT32_C(0x7F800000)) == 0U) {
        x *= asmie_bits_to_f32(UINT32_C(0x4B800000));
        return mm_rsqrtf(x) * asmie_bits_to_f32(UINT32_C(0x45800000));
    }

    xhalf = 0.5f * x;
    bits  = UINT32_C(0x5F375A86) - (bits >> 1);
    y     = asmie_bits_to_f32(bits);
    y     = y * (1.5f - xhalf * y * y);
    y     = y * (1.5f - xhalf * y * y);
    y     = y * (1.5f - xhalf * y * y);
    return y;
}

static float mm_expf(float x) {
    const float lo     = asmie_bits_to_f32(UINT32_C(0xC2AEAC50));
    const float hi     = asmie_bits_to_f32(UINT32_C(0x42B0C0A5));
    const float log2e  = asmie_bits_to_f32(UINT32_C(0x3FB8AA3B));
    const float ln2_hi = asmie_bits_to_f32(UINT32_C(0x3F317200));
    const float ln2_lo = asmie_bits_to_f32(UINT32_C(0x35BFBE8E));
    const float c6     = asmie_bits_to_f32(UINT32_C(0x3AB60B61));
    const float c5     = asmie_bits_to_f32(UINT32_C(0x3C088889));
    const float c4     = asmie_bits_to_f32(UINT32_C(0x3D2AAAAB));
    const float c3     = asmie_bits_to_f32(UINT32_C(0x3E2AAAAB));
    const float c2     = asmie_bits_to_f32(UINT32_C(0x3F000000));
    float fx, kf, r, p, scale;
    int32_t k;

    if (x != x) {
        return x;
    }
    if (x < lo) {
        return 0.0f;
    }
    if (x > hi) {
        x = hi;
    }
    fx = x * log2e;
    k  = (fx >= 0.0f) ? (int32_t)(fx + 0.5f) : (int32_t)(fx - 0.5f);
    if (k > 127) {
        k = 127;
    } else if (k < -126) {
        k = -126;
    }
    kf = (float)k;
    r  = (x - kf * ln2_hi) - kf * ln2_lo;
    p  = c6 * r + c5;
    p  = p  * r + c4;
    p  = p  * r + c3;
    p  = p  * r + c2;
    p  = p  * r + 1.0f;
    p  = p  * r + 1.0f;
    scale = asmie_bits_to_f32((uint32_t)(k + 127) << 23);
    return p * scale;
}

static float mm_logf(float x) {
    uint32_t bits;
    int32_t exp_val;
    float m, u, u2, u_pow, series;
    const float ln2 = 0.69314718056f;

    if (x != x) {
        return x;
    }
    if (x <= 0.0f) {
        return -87.33654f;
    }
    bits = asmie_f32_to_bits(x);
    if ((bits & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000)) {
        return x;
    }
    if ((bits & UINT32_C(0x7F800000)) == 0U) {
        /* Subnormal scaling by 2^24 */
        x *= asmie_bits_to_f32(UINT32_C(0x4B800000));
        return mm_logf(x) - 24.0f * ln2;
    }
    exp_val = (int32_t)((bits >> 23) & UINT32_C(0xFF)) - 127;
    m       = asmie_bits_to_f32((bits & UINT32_C(0x007FFFFF)) | UINT32_C(0x3F800000));
    if (m > 1.41421356f) {
        m *= 0.5f;
        exp_val += 1;
    }
    u      = (m - 1.0f) / (m + 1.0f);
    u2     = u * u;
    u_pow  = u;
    series = u_pow;
    u_pow *= u2; series += u_pow * (1.0f / 3.0f);
    u_pow *= u2; series += u_pow * (1.0f / 5.0f);
    u_pow *= u2; series += u_pow * (1.0f / 7.0f);
    u_pow *= u2; series += u_pow * (1.0f / 9.0f);
    u_pow *= u2; series += u_pow * (1.0f / 11.0f);
    return 2.0f * series + (float)exp_val * ln2;
}

static float mm_log10f(float x) {
    const float inv_ln10 = 0.4342944819032518f;
    return mm_logf(x) * inv_ln10;
}

static void mm_sincosf(float angle, float *sin_out, float *cos_out) {
    const float inv_pi_2 = 0.63661977237f;
    const float pi_2_hi  = 1.57079601288f;
    const float pi_2_lo  = 3.13916473e-7f;
    float kf = angle * inv_pi_2;
    int32_t k;
    float r, r2, s, c;
    uint32_t q;

    if (!(kf > -2.0e9f && kf < 2.0e9f)) {
        *sin_out = (angle != angle) ? angle : 0.0f;
        *cos_out = (angle != angle) ? angle : 1.0f;
        return;
    }
    k  = (kf >= 0.0f) ? (int32_t)(kf + 0.5f) : (int32_t)(kf - 0.5f);
    r  = (angle - (float)k * pi_2_hi) - (float)k * pi_2_lo;
    r2 = r * r;
    s  = r * (1.0f + r2 * (-0.16666667f + r2 * (0.008333334f - r2 * 0.0001984127f)));
    c  = 1.0f + r2 * (-0.5f + r2 * (0.041666668f - r2 * 0.001388889f));
    q  = (uint32_t)(k & 3);
    switch (q) {
        case 0U: *sin_out =  s; *cos_out =  c; break;
        case 1U: *sin_out =  c; *cos_out = -s; break;
        case 2U: *sin_out = -s; *cos_out = -c; break;
        default: *sin_out = -c; *cos_out =  s; break;
    }
}

static float mm_hz_to_mel(float hz) {
    return 2595.0f * mm_log10f(1.0f + hz * (1.0f / 700.0f));
}

static float mm_mel_to_hz(float mel) {
    const float ln10_over_2595 = 0.0008873160275f; /* ln(10) / 2595 */
    return 700.0f * (mm_expf(mel * ln10_over_2595) - 1.0f);
}

/* ============================================================================
 * 2. In-Place Radix-2 Cooley-Tukey FFT & Whisper-Style Log-Mel Spectrogram
 * ============================================================================ */

static void mm_fft_radix2(float *re, float *im, uint32_t n) {
    uint32_t i, j, len;
    const float two_pi = 6.283185307179586f;

    /* Bit-reversal permutation */
    j = 0U;
    for (i = 1U; i < n; ++i) {
        uint32_t bit = n >> 1;
        while ((j & bit) != 0U) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i];
            float ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }

    /* Iterative butterfly stages */
    for (len = 2U; len <= n; len <<= 1) {
        uint32_t half = len >> 1;
        float ang = -two_pi / (float)len;
        float wlen_r, wlen_i;
        mm_sincosf(ang, &wlen_i, &wlen_r);

        for (i = 0U; i < n; i += len) {
            float wr = 1.0f;
            float wi = 0.0f;
            uint32_t k;
            for (k = 0U; k < half; ++k) {
                uint32_t u_idx = i + k;
                uint32_t v_idx = u_idx + half;
                float ur = re[u_idx];
                float ui = im[u_idx];
                float vr = re[v_idx] * wr - im[v_idx] * wi;
                float vi = re[v_idx] * wi + im[v_idx] * wr;
                float nwr, nwi;

                re[u_idx] = ur + vr;
                im[u_idx] = ui + vi;
                re[v_idx] = ur - vr;
                im[v_idx] = ui - vi;

                nwr = wr * wlen_r - wi * wlen_i;
                nwi = wr * wlen_i + wi * wlen_r;
                wr  = nwr;
                wi  = nwi;
            }
        }
    }
}

static int mm_mel_config_valid(const asmie_mel_config_t *cfg, float *f_max_out) {
    float nyquist;
    float f_max;

    if (cfg == NULL) {
        return 0;
    }
    if (cfg->sample_rate == 0U || cfg->hop_length == 0U ||
        cfg->n_mels == 0U || cfg->n_mels > ASMIE_MM_MAX_MELS ||
        cfg->n_fft < 4U || cfg->n_fft > ASMIE_MM_MAX_FFT ||
        (cfg->n_fft & (cfg->n_fft - 1U)) != 0U) {
        return 0;
    }
    if (cfg->f_min != cfg->f_min || cfg->f_max != cfg->f_max || cfg->f_min < 0.0f) {
        return 0;
    }
    nyquist = 0.5f * (float)cfg->sample_rate;
    f_max   = (cfg->f_max > 0.0f) ? cfg->f_max : nyquist;
    if (f_max > nyquist) {
        f_max = nyquist;
    }
    if (f_max <= cfg->f_min) {
        return 0;
    }
    if (f_max_out != NULL) {
        *f_max_out = f_max;
    }
    return 1;
}

uint32_t asmie_audio_mel_frames(size_t n_samples, const asmie_mel_config_t *cfg) {
    size_t frames;

    if (!mm_mel_config_valid(cfg, NULL)) {
        return 0U;
    }
    if (n_samples < (size_t)cfg->n_fft) {
        return 0U;
    }
    frames = 1U + (n_samples - (size_t)cfg->n_fft) / (size_t)cfg->hop_length;
    if (frames > (size_t)UINT32_MAX) {
        return 0U;
    }
    return (uint32_t)frames;
}

static asmie_status_t mm_audio_mel_core(float *out_mel,
                                        size_t out_floats,
                                        const float *pcm_f32,
                                        const int16_t *pcm16,
                                        size_t n_samples,
                                        const asmie_mel_config_t *cfg,
                                        uint32_t *out_frames) {
    float f_max = 0.0f;
    uint32_t n_frames;
    uint32_t n_fft;
    uint32_t n_bins;
    uint32_t n_mels;
    float mel_min, mel_max, mel_step;
    float bin_hz;
    float hz_pts[ASMIE_MM_MAX_MELS + 2U];
    float hann[ASMIE_MM_MAX_FFT];
    float re[ASMIE_MM_MAX_FFT];
    float im[ASMIE_MM_MAX_FFT];
    uint32_t i, t, m;
    const float two_pi = 6.283185307179586f;

    if (out_frames != NULL) {
        *out_frames = 0U;
    }
    if (out_mel == NULL || (pcm_f32 == NULL && pcm16 == NULL) ||
        !mm_mel_config_valid(cfg, &f_max)) {
        return ASMIE_ERR_INVALID_ARG;
    }

    n_frames = asmie_audio_mel_frames(n_samples, cfg);
    if (n_frames == 0U) {
        return ASMIE_ERR_BOUNDS;
    }
    n_mels = cfg->n_mels;
    if ((size_t)n_frames > (~(size_t)0U) / (size_t)n_mels) {
        return ASMIE_ERR_OVERFLOW;
    }
    if (out_floats < (size_t)n_frames * (size_t)n_mels) {
        return ASMIE_ERR_BOUNDS;
    }

    n_fft  = cfg->n_fft;
    n_bins = (n_fft >> 1) + 1U;
    bin_hz = (float)cfg->sample_rate / (float)n_fft;

    /* Precompute periodic Hann window once */
    for (i = 0U; i < n_fft; ++i) {
        float s, c;
        mm_sincosf(two_pi * (float)i / (float)n_fft, &s, &c);
        ASMIE_UNUSED(s);
        hann[i] = 0.5f * (1.0f - c);
    }

    /* Precompute Mel filterbank anchor frequencies in Hz */
    mel_min  = mm_hz_to_mel(cfg->f_min);
    mel_max  = mm_hz_to_mel(f_max);
    mel_step = (mel_max - mel_min) / (float)(n_mels + 1U);
    for (m = 0U; m < n_mels + 2U; ++m) {
        hz_pts[m] = mm_mel_to_hz(mel_min + (float)m * mel_step);
    }

    /* Process each audio frame with zero heap allocations */
    for (t = 0U; t < n_frames; ++t) {
        size_t base = (size_t)t * (size_t)cfg->hop_length;
        float *row_out = out_mel + (size_t)t * (size_t)n_mels;

        if (pcm_f32 != NULL) {
            for (i = 0U; i < n_fft; ++i) {
                re[i] = pcm_f32[base + i] * hann[i];
                im[i] = 0.0f;
            }
        } else {
            const float inv_i16 = 1.0f / 32768.0f;
            for (i = 0U; i < n_fft; ++i) {
                re[i] = (float)pcm16[base + i] * inv_i16 * hann[i];
                im[i] = 0.0f;
            }
        }

        mm_fft_radix2(re, im, n_fft);

        /* Power spectrum stored in-place in re[0..n_bins-1] */
        for (i = 0U; i < n_bins; ++i) {
            re[i] = re[i] * re[i] + im[i] * im[i];
        }

        /* Apply triangular Slaney-normalized Mel filterbank + log10 compression */
        for (m = 0U; m < n_mels; ++m) {
            float f_lo = hz_pts[m];
            float f_c  = hz_pts[m + 1U];
            float f_hi = hz_pts[m + 2U];
            float inv_up   = (f_c > f_lo) ? (1.0f / (f_c - f_lo)) : 0.0f;
            float inv_down = (f_hi > f_c) ? (1.0f / (f_hi - f_c)) : 0.0f;
            float slaney   = (f_hi > f_lo) ? (2.0f / (f_hi - f_lo)) : 1.0f;
            uint32_t k_start = (uint32_t)(f_lo / bin_hz);
            uint32_t k_end   = (uint32_t)(f_hi / bin_hz) + 1U;
            float energy = 0.0f;
            float w_sum  = 0.0f;
            uint32_t k;

            if (k_end >= n_bins) {
                k_end = n_bins - 1U;
            }
            for (k = k_start; k <= k_end; ++k) {
                float f = (float)k * bin_hz;
                float w = 0.0f;
                if (f >= f_lo && f <= f_c) {
                    w = (f - f_lo) * inv_up;
                } else if (f > f_c && f <= f_hi) {
                    w = (f_hi - f) * inv_down;
                }
                if (w > 0.0f) {
                    energy += re[k] * w * slaney;
                    w_sum  += w;
                }
            }
            if (w_sum == 0.0f) {
                /* Narrow Mel bin fallback: sample nearest FFT bin */
                uint32_t k_near = (uint32_t)(f_c / bin_hz + 0.5f);
                if (k_near >= n_bins) {
                    k_near = n_bins - 1U;
                }
                energy = re[k_near] * slaney;
            }
            if (energy < 1.0e-10f) {
                energy = 1.0e-10f;
            }
            row_out[m] = mm_log10f(energy);
        }
    }

    if (out_frames != NULL) {
        *out_frames = n_frames;
    }
    return ASMIE_OK;
}

asmie_status_t asmie_audio_mel_spectrogram(float *out_mel,
                                           size_t out_floats,
                                           const float *pcm_f32,
                                           size_t n_samples,
                                           const asmie_mel_config_t *cfg,
                                           uint32_t *out_frames) {
    if (pcm_f32 == NULL) {
        if (out_frames != NULL) {
            *out_frames = 0U;
        }
        return ASMIE_ERR_INVALID_ARG;
    }
    return mm_audio_mel_core(out_mel, out_floats, pcm_f32, NULL,
                             n_samples, cfg, out_frames);
}

asmie_status_t asmie_audio_mel_spectrogram_pcm16(float *out_mel,
                                                 size_t out_floats,
                                                 const int16_t *pcm16,
                                                 size_t n_samples,
                                                 const asmie_mel_config_t *cfg,
                                                 uint32_t *out_frames) {
    if (pcm16 == NULL) {
        if (out_frames != NULL) {
            *out_frames = 0U;
        }
        return ASMIE_ERR_INVALID_ARG;
    }
    return mm_audio_mel_core(out_mel, out_floats, NULL, pcm16,
                             n_samples, cfg, out_frames);
}

/* ============================================================================
 * 3. Vision RGB888 Patch Embedding (Bilinear Resize + Proj + 2D SinCos + LN)
 * ============================================================================ */

static float mm_sample_rgb_bilinear(const uint8_t *rgb888,
                                    uint32_t src_w, uint32_t src_h,
                                    float sx, float sy, uint32_t ch) {
    float max_x = (float)(src_w - 1U);
    float max_y = (float)(src_h - 1U);
    uint32_t x0, y0, x1, y1;
    float fx, fy;
    float p00, p10, p01, p11;
    float top, bot;

    if (sx < 0.0f) {
        sx = 0.0f;
    } else if (sx > max_x) {
        sx = max_x;
    }
    if (sy < 0.0f) {
        sy = 0.0f;
    } else if (sy > max_y) {
        sy = max_y;
    }

    x0 = (uint32_t)sx;
    y0 = (uint32_t)sy;
    x1 = (x0 + 1U < src_w) ? (x0 + 1U) : x0;
    y1 = (y0 + 1U < src_h) ? (y0 + 1U) : y0;
    fx = sx - (float)x0;
    fy = sy - (float)y0;

    p00 = (float)rgb888[(((size_t)y0 * (size_t)src_w + (size_t)x0) * 3U) + (size_t)ch];
    p10 = (float)rgb888[(((size_t)y0 * (size_t)src_w + (size_t)x1) * 3U) + (size_t)ch];
    p01 = (float)rgb888[(((size_t)y1 * (size_t)src_w + (size_t)x0) * 3U) + (size_t)ch];
    p11 = (float)rgb888[(((size_t)y1 * (size_t)src_w + (size_t)x1) * 3U) + (size_t)ch];

    top = p00 + fx * (p10 - p00);
    bot = p01 + fx * (p11 - p01);
    return (top + fy * (bot - top)) * (1.0f / 255.0f);
}

asmie_status_t asmie_vision_patch_embed(float *out_patches,
                                        size_t out_floats,
                                        const uint8_t *rgb888,
                                        uint32_t src_w,
                                        uint32_t src_h,
                                        const asmie_vision_config_t *cfg,
                                        const float *proj_w,
                                        const float *proj_b,
                                        uint32_t *out_n_patches) {
    uint32_t grid_x, grid_y, n_patches;
    uint32_t ps, edim;
    size_t patch_dim;
    float scale_x, scale_y;
    float inv_std[3];
    uint32_t py, px;
    const float ln_10000 = 9.210340372f;

    if (out_n_patches != NULL) {
        *out_n_patches = 0U;
    }
    if (out_patches == NULL || rgb888 == NULL || cfg == NULL || proj_w == NULL ||
        src_w == 0U || src_h == 0U ||
        cfg->width == 0U || cfg->height == 0U ||
        cfg->patch_size == 0U || cfg->embed_dim == 0U ||
        (cfg->width % cfg->patch_size) != 0U ||
        (cfg->height % cfg->patch_size) != 0U ||
        cfg->mean[0] != cfg->mean[0] || cfg->mean[1] != cfg->mean[1] ||
        cfg->mean[2] != cfg->mean[2] ||
        !(cfg->std[0] > 0.0f) || !(cfg->std[1] > 0.0f) || !(cfg->std[2] > 0.0f) ||
        (asmie_f32_to_bits(cfg->std[0]) & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000) ||
        (asmie_f32_to_bits(cfg->std[1]) & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000) ||
        (asmie_f32_to_bits(cfg->std[2]) & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if ((size_t)src_w > (~(size_t)0U) / (size_t)src_h ||
        (size_t)src_w * (size_t)src_h > (~(size_t)0U) / 3U) {
        return ASMIE_ERR_OVERFLOW;
    }

    ps     = cfg->patch_size;
    edim   = cfg->embed_dim;
    grid_x = cfg->width / ps;
    grid_y = cfg->height / ps;

    if (grid_x > UINT32_MAX / grid_y) {
        return ASMIE_ERR_OVERFLOW;
    }
    n_patches = grid_x * grid_y;
    if ((size_t)n_patches > (~(size_t)0U) / (size_t)edim) {
        return ASMIE_ERR_OVERFLOW;
    }
    if (out_floats < (size_t)n_patches * (size_t)edim) {
        return ASMIE_ERR_BOUNDS;
    }
    if ((size_t)ps > (~(size_t)0U) / (size_t)ps ||
        (size_t)ps * (size_t)ps > (~(size_t)0U) / 3U) {
        return ASMIE_ERR_OVERFLOW;
    }
    patch_dim = (size_t)ps * (size_t)ps * 3U;
    if ((size_t)edim > (~(size_t)0U) / patch_dim) {
        return ASMIE_ERR_OVERFLOW;
    }

    scale_x    = (float)src_w / (float)cfg->width;
    scale_y    = (float)src_h / (float)cfg->height;
    inv_std[0] = 1.0f / cfg->std[0];
    inv_std[1] = 1.0f / cfg->std[1];
    inv_std[2] = 1.0f / cfg->std[2];

    for (py = 0U; py < grid_y; ++py) {
        for (px = 0U; px < grid_x; ++px) {
            size_t p_idx = (size_t)py * (size_t)grid_x + (size_t)px;
            float *out_p = out_patches + p_idx * (size_t)edim;
            uint32_t dy, dx, ch, o, half, rem;
            float mean = 0.0f;
            float var  = 0.0f;
            float ln_inv_std;

            for (o = 0U; o < edim; ++o) {
                out_p[o] = (proj_b != NULL) ? proj_b[o] : 0.0f;
            }

            /* Stream bilinearly resized + normalized patch pixels directly into projection */
            for (dy = 0U; dy < ps; ++dy) {
                float sy = ((float)(py * ps + dy) + 0.5f) * scale_y - 0.5f;
                for (dx = 0U; dx < ps; ++dx) {
                    float sx = ((float)(px * ps + dx) + 0.5f) * scale_x - 0.5f;
                    size_t pix_base = ((size_t)dy * (size_t)ps + (size_t)dx) * 3U;
                    for (ch = 0U; ch < 3U; ++ch) {
                        float val = (mm_sample_rgb_bilinear(rgb888, src_w, src_h, sx, sy, ch)
                                     - cfg->mean[ch]) * inv_std[ch];
                        size_t col = pix_base + (size_t)ch;
                        for (o = 0U; o < edim; ++o) {
                            out_p[o] += val * proj_w[(size_t)o * patch_dim + col];
                        }
                    }
                }
            }

            /* 2D sinusoidal positional embedding (split Y / X halves) */
            half = edim >> 1;
            rem  = edim - half;
            for (o = 0U; o + 1U < half; o += 2U) {
                float omega = mm_expf(-ln_10000 * (float)o / (float)half);
                float s, c;
                mm_sincosf((float)py * omega, &s, &c);
                out_p[o]      += s;
                out_p[o + 1U] += c;
            }
            for (o = 0U; o + 1U < rem; o += 2U) {
                float omega = mm_expf(-ln_10000 * (float)o / (float)rem);
                float s, c;
                mm_sincosf((float)px * omega, &s, &c);
                out_p[half + o]      += s;
                out_p[half + o + 1U] += c;
            }

            /* Per-patch LayerNorm (eps = 1e-5) */
            for (o = 0U; o < edim; ++o) {
                mean += out_p[o];
            }
            mean /= (float)edim;
            for (o = 0U; o < edim; ++o) {
                float d = out_p[o] - mean;
                var += d * d;
            }
            ln_inv_std = mm_rsqrtf(var / (float)edim + 1.0e-5f);
            for (o = 0U; o < edim; ++o) {
                out_p[o] = (out_p[o] - mean) * ln_inv_std;
            }
        }
    }

    if (out_n_patches != NULL) {
        *out_n_patches = n_patches;
    }
    return ASMIE_OK;
}

/* ============================================================================
 * 4. Cross-Modal Linear Projector
 * ============================================================================ */

asmie_status_t asmie_linear_project_f32(float *out,
                                        const float *in,
                                        const float *weight,
                                        const float *bias,
                                        uint32_t n_tokens,
                                        uint32_t in_dim,
                                        uint32_t out_dim) {
    uint32_t t, o;

    if (out == NULL || in == NULL || weight == NULL ||
        n_tokens == 0U || in_dim == 0U || out_dim == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

    for (t = 0U; t < n_tokens; ++t) {
        const float *x_row = in  + (size_t)t * (size_t)in_dim;
        float       *y_row = out + (size_t)t * (size_t)out_dim;
        for (o = 0U; o < out_dim; ++o) {
            const float *w_row = weight + (size_t)o * (size_t)in_dim;
            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;
            float acc3 = 0.0f;
            uint32_t i = 0U;
            float sum;

            for (; i + 4U <= in_dim; i += 4U) {
                acc0 += x_row[i + 0U] * w_row[i + 0U];
                acc1 += x_row[i + 1U] * w_row[i + 1U];
                acc2 += x_row[i + 2U] * w_row[i + 2U];
                acc3 += x_row[i + 3U] * w_row[i + 3U];
            }
            sum = (acc0 + acc1) + (acc2 + acc3);
            for (; i < in_dim; ++i) {
                sum += x_row[i] * w_row[i];
            }
            if (bias != NULL) {
                sum += bias[o];
            }
            y_row[o] = sum;
        }
    }

    return ASMIE_OK;
}
