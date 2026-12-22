/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/portable/portable_math.c - Freestanding Math, Norm, Activations, RoPE & Barrier
 *
 * 100% freestanding ISO C99 — zero <math.h>, zero <stdlib.h>, zero <string.h>.
 * Implements exact Cody-Waite degree-6 expf (<= 2 ULP), Lomont rsqrtf + 3x NR,
 * double-precision range-reduced sin/cos, RMSNorm, fused RMSNorm+Q8_0, LayerNorm,
 * SwiGLU/GeGLU/SiLU/GELU/ReLU2, Safe Softmax, LLaMA/NeoX RoPE, and spin barrier.
 */

#if !defined(ASMIE_FREESTANDING) || (ASMIE_FREESTANDING == 0)
#  ifndef _DEFAULT_SOURCE
#    define _DEFAULT_SOURCE
#  endif
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "portable_internal.h"

#if !ASMIE_NO_THREADS && !ASMIE_FREESTANDING
#  if ASMIE_OS_LINUX || ASMIE_OS_MACOS || ASMIE_OS_BSD
#    include <sched.h>
#  elif ASMIE_OS_WINDOWS
#    ifndef WIN32_LEAN_AND_MEAN
#      define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#  endif
#endif

/* ============================================================================
 * 1. Freestanding Scalar Numerical Primitives
 * ============================================================================ */

float asmie_portable_fabsf(float x) {
    return asmie_bits_to_f32(asmie_f32_to_bits(x) & UINT32_C(0x7FFFFFFF));
}

int32_t asmie_portable_round_i32(float x) {
    if (x != x) {
        return 0;
    }
    if (x >= 2147483520.0f) {
        return INT32_MAX;
    }
    if (x <= -2147483648.0f) {
        return INT32_MIN;
    }
    return (x >= 0.0f) ? (int32_t)(x + 0.5f) : (int32_t)(x - 0.5f);
}

/*
 * Cody-Waite degree-6 minimax/Taylor expf using exact IEEE-754 hex constants
 * from docs/RESEARCH.md §5.1 (max error <= 2 ULP / 1.70e-7 across [-87.3, +88.3]).
 */
float asmie_portable_expf(float x) {
    const float lo     = asmie_bits_to_f32(UINT32_C(0xC2AEAC50)); /* -87.33654475f */
    const float hi     = asmie_bits_to_f32(UINT32_C(0x42B0C0A5)); /* +88.37626266f */
    const float log2e  = asmie_bits_to_f32(UINT32_C(0x3FB8AA3B)); /* 1.442695022f  */
    const float ln2_hi = asmie_bits_to_f32(UINT32_C(0x3F317200)); /* 0.693145752f  */
    const float ln2_lo = asmie_bits_to_f32(UINT32_C(0x35BFBE8E)); /* 1.428606765e-6f */
    const float c6     = asmie_bits_to_f32(UINT32_C(0x3AB60B61)); /* 1/720 */
    const float c5     = asmie_bits_to_f32(UINT32_C(0x3C088889)); /* 1/120 */
    const float c4     = asmie_bits_to_f32(UINT32_C(0x3D2AAAAB)); /* 1/24  */
    const float c3     = asmie_bits_to_f32(UINT32_C(0x3E2AAAAB)); /* 1/6   */
    const float c2     = asmie_bits_to_f32(UINT32_C(0x3F000000)); /* 1/2   */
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

/*
 * Lomont fast inverse square root (0x5F375A86) + 3 Newton-Raphson iterations
 * (< 1 ULP across all positive normal and subnormal floats).
 */
float asmie_portable_rsqrtf(float x) {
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
        /* Subnormal scaling: multiply by 2^24, compensate by 2^12 */
        x *= asmie_bits_to_f32(UINT32_C(0x4B800000));
        return asmie_portable_rsqrtf(x) * asmie_bits_to_f32(UINT32_C(0x45800000));
    }

    xhalf = 0.5f * x;
    bits  = UINT32_C(0x5F375A86) - (bits >> 1);
    y     = asmie_bits_to_f32(bits);
    y     = y * (1.5f - xhalf * y * y);
    y     = y * (1.5f - xhalf * y * y);
    y     = y * (1.5f - xhalf * y * y);
    return y;
}

float asmie_portable_sqrtf(float x) {
    if (x != x) {
        return x;
    }
    if (x <= 0.0f) {
        return 0.0f;
    }
    if ((asmie_f32_to_bits(x) & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000)) {
        return x;
    }
    return x * asmie_portable_rsqrtf(x);
}

float asmie_portable_tanhf(float x) {
    float ax = asmie_portable_fabsf(x);
    float t;

    if (ax > 10.0f) {
        t = 1.0f;
    } else if (ax < 0.0625f) {
        float x2 = ax * ax;
        t = ax * (1.0f - x2 * (0.333333343f - x2 * 0.133333340f));
    } else {
        float e = asmie_portable_expf(-2.0f * ax);
        t = (1.0f - e) / (1.0f + e);
    }
    return (x < 0.0f) ? -t : t;
}

float asmie_portable_siluf(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    return x / (1.0f + asmie_portable_expf(-x));
}

float asmie_portable_geluf(float x) {
    /* Hendrycks & Gimpel tanh GELU via cancellation-free sigmoid identity:
     *   0.5 * x * (1 + tanh(z)) == x / (1 + exp(-2z)) == (x * exp(2z)) / (1 + exp(2z))
     * Eliminates catastrophic 1 + (-0.9999...) cancellation for negative x! */
    const float k_sqrt_2_over_pi = 0.7978845608028654f;
    const float k_cubic          = 0.044715f;
    float inner = k_sqrt_2_over_pi * (x + k_cubic * x * x * x);
    if (inner >= 0.0f) {
        return x / (1.0f + asmie_portable_expf(-2.0f * inner));
    } else {
        float e = asmie_portable_expf(2.0f * inner);
        if (e == 0.0f) {
            return 0.0f;
        }
        return (x * e) / (1.0f + e);
    }
}

#if ASMIE_MCU
/*
 * Pure single-precision logf & range-reduced sincosf for bare-metal MCUs:
 * avoids pulling 4-6 KB of soft-double (__aeabi_d*) helpers from libgcc!
 */
float asmie_portable_logf(float x) {
    uint32_t bits;
    int32_t exp_val;
    float m, u, u2, u_pow, series;
    const float ln2 = 0.69314718056f;

    if (x != x) {
        return x;
    }
    if (x <= 0.0f) {
        return 0.0f;
    }
    bits = asmie_f32_to_bits(x);
    if ((bits & UINT32_C(0x7F800000)) == UINT32_C(0x7F800000)) {
        return x;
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
    return 2.0f * series + (float)exp_val * ln2;
}

void asmie_portable_sincosf(float angle, float *sin_out, float *cos_out) {
    const float inv_pi_2 = 0.63661977237f;
    const float pi_2_hi  = 1.57079601288f; /* exact 24-bit split */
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
#else
/*
 * Freestanding double-precision natural logarithm (accurate to < 1e-11),
 * used for RoPE inv_freq computation when cos_row/sin_row are NULL.
 */
double asmie_portable_logd(double x) {
    union {
        double   d;
        uint64_t u;
    } cvt;
    int64_t exp_val;
    double m, u, u2, u_pow, series;
    const double ln2 = 0.693147180559945309417232121458176568;

    if (x != x) {
        return x;
    }
    if (x <= 0.0) {
        return 0.0;
    }
    cvt.d = x;
    if ((cvt.u & UINT64_C(0x7FF0000000000000)) == UINT64_C(0x7FF0000000000000)) {
        return x;
    }
    exp_val = (int64_t)((cvt.u >> 52) & UINT64_C(0x7FF)) - 1023;
    cvt.u   = (cvt.u & UINT64_C(0x000FFFFFFFFFFFFF)) | UINT64_C(0x3FF0000000000000);
    m       = cvt.d;

    /* Center mantissa in [sqrt(0.5), sqrt(2)] for rapid convergence */
    if (m > 1.4142135623730950488) {
        m *= 0.5;
        exp_val += 1;
    }

    u      = (m - 1.0) / (m + 1.0);
    u2     = u * u;
    u_pow  = u;
    series = u_pow;
    u_pow *= u2; series += u_pow * (1.0 / 3.0);
    u_pow *= u2; series += u_pow * (1.0 / 5.0);
    u_pow *= u2; series += u_pow * (1.0 / 7.0);
    u_pow *= u2; series += u_pow * (1.0 / 9.0);
    u_pow *= u2; series += u_pow * (1.0 / 11.0);
    u_pow *= u2; series += u_pow * (1.0 / 13.0);

    return 2.0 * series + (double)exp_val * ln2;
}

/*
 * Freestanding range-reduced sin/cos using double-precision Cody-Waite
 * reduction modulo pi/2 (< 0.5 ULP in float32 even for pos > 10^6).
 */
void asmie_portable_sincosd(double angle, float *sin_out, float *cos_out) {
    const double inv_pi_2 = 0.63661977236758134307553505349006; /* 2 / pi */
    const double pi_2_hi  = 1.57079632673412561417;             /* top 33 exact bits */
    const double pi_2_lo  = 6.07710050650619224932e-11;
    double kd = angle * inv_pi_2;
    int64_t k;
    double r, r2, s, c;
    uint32_t quadrant;

    if (!(kd > -4.0e18 && kd < 4.0e18)) {
        *sin_out = (angle != angle) ? (float)angle : 0.0f;
        *cos_out = (angle != angle) ? (float)angle : 1.0f;
        return;
    }
    k  = (kd >= 0.0) ? (int64_t)(kd + 0.5) : (int64_t)(kd - 0.5);
    r  = (angle - (double)k * pi_2_hi) - (double)k * pi_2_lo;
    r2 = r * r;

    s = r * (1.0 + r2 * (-1.0 / 6.0 + r2 * (1.0 / 120.0 + r2 * (-1.0 / 5040.0
        + r2 * (1.0 / 362880.0 - r2 * (1.0 / 39916800.0))))));
    c = 1.0 + r2 * (-0.5 + r2 * (1.0 / 24.0 + r2 * (-1.0 / 720.0
        + r2 * (1.0 / 40320.0 - r2 * (1.0 / 3628800.0)))));

    quadrant = (uint32_t)(k & 3);
    switch (quadrant) {
        case 0U:
            *sin_out = (float)s;
            *cos_out = (float)c;
            break;
        case 1U:
            *sin_out = (float)c;
            *cos_out = (float)(-s);
            break;
        case 2U:
            *sin_out = (float)(-s);
            *cos_out = (float)(-c);
            break;
        default:
            *sin_out = (float)(-c);
            *cos_out = (float)s;
            break;
    }
}
#endif

/* ============================================================================
 * 2. Normalization & Fused RMSNorm + Q8_0 Quantization
 * ============================================================================ */

#if ASMIE_MCU
typedef float asmie_acc_t;
#else
typedef double asmie_acc_t;
#endif

void asmie_portable_rmsnorm_f32(float *out, const float *x, const float *weight,
                                size_t n, float eps) {
    asmie_acc_t ss = (asmie_acc_t)0;
    float inv_rms;
    size_t i;

    if (out == NULL || x == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        asmie_acc_t v = (asmie_acc_t)x[i];
        ss += v * v;
    }
    inv_rms = asmie_portable_rsqrtf((float)(ss / (asmie_acc_t)n) + eps);
    if (weight != NULL) {
        for (i = 0U; i < n; ++i) {
            out[i] = x[i] * inv_rms * weight[i];
        }
    } else {
        for (i = 0U; i < n; ++i) {
            out[i] = x[i] * inv_rms;
        }
    }
}

void asmie_portable_rmsnorm_quant_q8_0(void *out_q8, const float *x, const float *weight,
                                       size_t n, float eps) {
    asmie_block_q8_0_t *dst = (asmie_block_q8_0_t *)out_q8;
    asmie_acc_t ss = (asmie_acc_t)0;
    float inv_rms;
    size_t nb, b;

    if (out_q8 == NULL || x == NULL || n == 0U) {
        return;
    }
    for (b = 0U; b < n; ++b) {
        asmie_acc_t v = (asmie_acc_t)x[b];
        ss += v * v;
    }
    inv_rms = asmie_portable_rsqrtf((float)(ss / (asmie_acc_t)n) + eps);

    nb = (n + ASMIE_QK_Q8_0 - 1U) / ASMIE_QK_Q8_0;
    for (b = 0U; b < nb; ++b) {
        float tmp[ASMIE_QK_Q8_0];
        float amax = 0.0f;
        float d, id;
        size_t base = b * ASMIE_QK_Q8_0;
        size_t j;

        for (j = 0U; j < ASMIE_QK_Q8_0; ++j) {
            float v = 0.0f;
            float av;
            if (base + j < n) {
                v = x[base + j] * inv_rms;
                if (weight != NULL) {
                    v *= weight[base + j];
                }
            }
            tmp[j] = v;
            av = asmie_portable_fabsf(v);
            if (av > amax) {
                amax = av;
            }
        }

        d  = amax * (1.0f / 127.0f);
        id = (amax > 0.0f &&
              (asmie_f32_to_bits(amax) & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000))
                 ? (127.0f / amax)
                 : 0.0f;
        dst[b].d = asmie_f32_to_f16(d);

        for (j = 0U; j < ASMIE_QK_Q8_0; ++j) {
            int32_t q = asmie_portable_round_i32(tmp[j] * id);
            if (q > 127) {
                q = 127;
            } else if (q < -127) {
                q = -127;
            }
            dst[b].qs[j] = (int8_t)q;
        }
    }
}

void asmie_portable_layernorm_f32(float *out, const float *x, const float *weight,
                                  const float *bias, size_t n, float eps) {
    asmie_acc_t sum = (asmie_acc_t)0;
    asmie_acc_t var = (asmie_acc_t)0;
    asmie_acc_t mean;
    float inv_std;
    size_t i;

    if (out == NULL || x == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        sum += (asmie_acc_t)x[i];
    }
    mean = sum / (asmie_acc_t)n;
    for (i = 0U; i < n; ++i) {
        asmie_acc_t d = (asmie_acc_t)x[i] - mean;
        var += d * d;
    }
    inv_std = asmie_portable_rsqrtf((float)(var / (asmie_acc_t)n) + eps);
    for (i = 0U; i < n; ++i) {
        float v = (float)((asmie_acc_t)x[i] - mean) * inv_std;
        if (weight != NULL) {
            v *= weight[i];
        }
        if (bias != NULL) {
            v += bias[i];
        }
        out[i] = v;
    }
}

/* ============================================================================
 * 3. Activations & Safe Softmax
 * ============================================================================ */

void asmie_portable_swiglu_f32(float *out, const float *gate, const float *up, size_t n) {
    size_t i;
    if (out == NULL || gate == NULL || up == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        out[i] = asmie_portable_siluf(gate[i]) * up[i];
    }
}

void asmie_portable_geglu_f32(float *out, const float *gate, const float *up, size_t n) {
    size_t i;
    if (out == NULL || gate == NULL || up == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        out[i] = asmie_portable_geluf(gate[i]) * up[i];
    }
}

void asmie_portable_silu_f32(float *out, const float *x, size_t n) {
    size_t i;
    if (out == NULL || x == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        out[i] = asmie_portable_siluf(x[i]);
    }
}

void asmie_portable_gelu_f32(float *out, const float *x, size_t n) {
    size_t i;
    if (out == NULL || x == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        out[i] = asmie_portable_geluf(x[i]);
    }
}

void asmie_portable_relu2_f32(float *out, const float *x, size_t n) {
    size_t i;
    if (out == NULL || x == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        float v = (x[i] > 0.0f) ? x[i] : 0.0f;
        out[i] = v * v;
    }
}

void asmie_portable_softmax_f32(float *out, const float *x, size_t n) {
    float max_val;
    asmie_acc_t sum = (asmie_acc_t)0;
    float inv_sum;
    size_t i;

    if (out == NULL || x == NULL || n == 0U) {
        return;
    }
    max_val = x[0];
    for (i = 1U; i < n; ++i) {
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    for (i = 0U; i < n; ++i) {
        float diff = (x[i] == max_val) ? 0.0f : (x[i] - max_val);
        float e = asmie_portable_expf(diff);
        out[i] = e;
        sum += (asmie_acc_t)e;
    }
    inv_sum = (sum > (asmie_acc_t)0) ? (float)((asmie_acc_t)1 / sum) : 0.0f;
    for (i = 0U; i < n; ++i) {
        out[i] *= inv_sum;
    }
}

/* ============================================================================
 * 4. Rotary Positional Embeddings (LLaMA Interleaved & NeoX Split-Half)
 * ============================================================================ */

void asmie_portable_rope_f32(float *x, const asmie_rope_params_t *p) {
    uint32_t n_heads, head_dim, rot_dim, head_stride, half, mode;
    uint32_t h, i;

    if (x == NULL || p == NULL) {
        return;
    }
    n_heads     = p->n_heads;
    head_dim    = p->head_dim;
    rot_dim     = (p->rot_dim != 0U) ? p->rot_dim : head_dim;
    head_stride = (p->head_stride != 0U) ? p->head_stride : head_dim;
    mode        = p->mode;
    half        = rot_dim >> 1;

    if (n_heads == 0U || half == 0U) {
        return;
    }

    if (p->cos_row != NULL && p->sin_row != NULL) {
        const float *cos_row = p->cos_row;
        const float *sin_row = p->sin_row;

        for (h = 0U; h < n_heads; ++h) {
            float *xh = x + (size_t)h * (size_t)head_stride;
            if (mode == 0U) {
                /* LLaMA interleaved: pairs (2i, 2i+1) */
                for (i = 0U; i < half; ++i) {
                    float c  = cos_row[i];
                    float s  = sin_row[i];
                    float x0 = xh[2U * i];
                    float x1 = xh[2U * i + 1U];
                    xh[2U * i]      = x0 * c - x1 * s;
                    xh[2U * i + 1U] = x0 * s + x1 * c;
                }
            } else {
                /* NeoX split-half: pairs (i, i + half) */
                for (i = 0U; i < half; ++i) {
                    float c  = cos_row[i];
                    float s  = sin_row[i];
                    float x0 = xh[i];
                    float x1 = xh[i + half];
                    xh[i]        = x0 * c - x1 * s;
                    xh[i + half] = x0 * s + x1 * c;
                }
            }
        }
    } else {
        /* On-the-fly freestanding fallback when cos_row / sin_row are NULL */
#if ASMIE_MCU
        float base    = (p->freq_base > 0.0f) ? p->freq_base : 10000.0f;
        float scale   = (p->freq_scale != 0.0f) ? p->freq_scale : 1.0f;
        float pos     = (float)p->pos * scale;
        float log_b   = asmie_portable_logf(base);
        float inv_rot = 1.0f / (float)rot_dim;

        for (i = 0U; i < half; ++i) {
            float exponent = -(float)(2U * i) * inv_rot * log_b;
            float inv_freq = asmie_portable_expf(exponent);
            float c, s;

            asmie_portable_sincosf(pos * inv_freq, &s, &c);
#else
        double base    = (p->freq_base > 0.0f) ? (double)p->freq_base : 10000.0;
        double scale   = (p->freq_scale != 0.0f) ? (double)p->freq_scale : 1.0;
        double pos     = (double)p->pos * scale;
        double log_b   = asmie_portable_logd(base);
        double inv_rot = 1.0 / (double)rot_dim;

        /* Outer loop over rotary pair index i computes sin/cos ONCE for all heads */
        for (i = 0U; i < half; ++i) {
            double exponent = -(double)(2U * i) * inv_rot * log_b;
            double inv_freq = (double)asmie_portable_expf((float)exponent);
            float c, s;

            asmie_portable_sincosd(pos * inv_freq, &s, &c);
#endif
            if (mode == 0U) {
                for (h = 0U; h < n_heads; ++h) {
                    float *xh = x + (size_t)h * (size_t)head_stride;
                    float x0  = xh[2U * i];
                    float x1  = xh[2U * i + 1U];
                    xh[2U * i]      = x0 * c - x1 * s;
                    xh[2U * i + 1U] = x0 * s + x1 * c;
                }
            } else {
                for (h = 0U; h < n_heads; ++h) {
                    float *xh = x + (size_t)h * (size_t)head_stride;
                    float x0  = xh[i];
                    float x1  = xh[i + half];
                    xh[i]        = x0 * c - x1 * s;
                    xh[i + half] = x0 * s + x1 * c;
                }
            }
        }
    }
}

/* ============================================================================
 * 5. Elementwise Vector Ops & Cacheline-Isolated Spin Barrier
 * ============================================================================ */

void asmie_portable_vec_add_f32(float *dst, const float *a, const float *b, size_t n) {
    size_t i;
    if (dst == NULL || a == NULL || b == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        dst[i] = a[i] + b[i];
    }
}

void asmie_portable_vec_fma_scale_f32(float *dst, const float *x, size_t n, float scale) {
    size_t i;
    if (dst == NULL || x == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        dst[i] += x[i] * scale;
    }
}

#if !ASMIE_NO_THREADS
static void asmie_cpu_pause_hint(void) {
#  if ASMIE_ARCH_X86_64 && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    __asm__ __volatile__("pause" ::: "memory");
#  elif ASMIE_ARCH_AARCH64 && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    __asm__ __volatile__("yield" ::: "memory");
#  elif ASMIE_OS_WINDOWS && ASMIE_ARCH_X86_64
    YieldProcessor();
#  endif
}
#endif

void asmie_portable_spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads) {
    if (b == NULL || n_threads <= 1U) {
        return;
    }
#if !ASMIE_NO_THREADS && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    {
        uint32_t old_gen = __atomic_load_n(&b->gen, __ATOMIC_ACQUIRE);
        uint32_t arrived = __atomic_fetch_add(&b->count, 1U, __ATOMIC_ACQ_REL) + 1U;
        if (arrived == n_threads) {
            __atomic_store_n(&b->count, 0U, __ATOMIC_RELAXED);
            __atomic_store_n(&b->gen, old_gen + 1U, __ATOMIC_RELEASE);
        } else {
            uint32_t spins = 0U;
            while (__atomic_load_n(&b->gen, __ATOMIC_ACQUIRE) == old_gen) {
                asmie_cpu_pause_hint();
                spins++;
#  if !ASMIE_FREESTANDING
                if ((spins & UINT32_C(4095)) == 0U) {
#    if ASMIE_OS_LINUX || ASMIE_OS_MACOS || ASMIE_OS_BSD
                    (void)sched_yield();
#    elif ASMIE_OS_WINDOWS
                    SwitchToThread();
#    endif
                }
#  endif
            }
        }
    }
#elif !ASMIE_NO_THREADS && ASMIE_OS_WINDOWS
    {
        LONG old_gen = (LONG)b->gen;
        LONG arrived = InterlockedIncrement((volatile LONG *)&b->count);
        if ((uint32_t)arrived == n_threads) {
            InterlockedExchange((volatile LONG *)&b->count, 0L);
            InterlockedExchange((volatile LONG *)&b->gen, old_gen + 1L);
        } else {
            while (InterlockedCompareExchange((volatile LONG *)&b->gen, 0L, 0L) == old_gen) {
                asmie_cpu_pause_hint();
            }
        }
    }
#else
    /* Single-core freestanding / MCU fallback (zero libatomic calls) */
    {
        uint32_t old_gen = b->gen;
        uint32_t arrived = b->count + 1U;
        b->count = arrived;
        if (arrived >= n_threads) {
            b->count = 0U;
            b->gen   = old_gen + 1U;
        }
    }
#endif
}
