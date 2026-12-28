/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/aarch64/aarch64_dispatch.c
 *
 * Layered AArch64 runtime kernel registration:
 *   Baseline NEON -> FP16 -> DotProd (sdot) -> I8MM (smmla) -> SVE2 (VLA)
 *
 * Freestanding ISO C99 clean (-Wall -Wextra -Werror -pedantic).
 * ============================================================================ */

#include "asmie/asmie_kernels.h"
#include "../../accel/accel_internal.h"

#if defined(__aarch64__) || defined(_M_ARM64)

/* ---- Baseline ARMv8.0 NEON GEMV / Dot / T-MAC LUT / Fused SwiGLU ---- */
extern void asmie_vec_dot_f32_a64_neon(float *out, const float *w, const float *x, size_t n);
extern void asmie_gemv_f32_a64_neon(float *y, const float *w, const float *x, size_t m, size_t k);
extern void asmie_vec_dot_f16_a64_neon(float *out, const asmie_f16_t *w, const float *x, size_t n);
extern void asmie_gemv_f16_a64_neon(float *y, const asmie_f16_t *w, const float *x, size_t m, size_t k);
extern void asmie_vec_dot_bf16_a64_neon(float *out, const asmie_bf16_t *w, const float *x, size_t n);
extern void asmie_gemv_bf16_a64_neon(float *y, const asmie_bf16_t *w, const float *x, size_t m, size_t k);
extern void asmie_vec_dot_q8_0_q8_0_a64_neon(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_q8_0_q8_0_a64_neon(float *y, const void *w, const void *x_q8, size_t m, size_t k);
extern void asmie_vec_dot_q4_0_q8_0_a64_neon(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_q4_0_q8_0_a64_neon(float *y, const void *w, const void *x_q8, size_t m, size_t k);
extern void asmie_vec_dot_q4_k_q8_0_a64_neon(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_q4_k_q8_0_a64_neon(float *y, const void *w, const void *x_q8, size_t m, size_t k);
extern void asmie_lut_build_tq1_58_a64_neon(void *lut_out, const float *x, size_t k);
extern void asmie_vec_dot_tq1_58_lut_a64_neon(float *out, const void *w_row, const void *lut, size_t n);
extern void asmie_gemv_tq1_58_lut_a64_neon(float *y, const void *w_tiles, const void *lut, size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_f32_a64_neon(float *out, const float *w_gate, const float *w_up,
                                                    const float *x, size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_q8_0_a64_neon(float *out, const void *w_gate, const void *w_up,
                                                     const void *x_q8, size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_q4_0_a64_neon(float *out, const void *w_gate, const void *w_up,
                                                     const void *x_q8, size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_tq1_58_neon(float *out, const void *w_gate_tiles,
                                                   const void *w_up_tiles, const void *lut,
                                                   size_t m, size_t k);

/* ---- Baseline ARMv8.0 NEON GEMM, Math, Norm, Quant & Barrier ---- */
extern void asmie_gemm_tiled_f32_a64_neon(float *c, const void *a, const void *b,
                                          const asmie_gemm_params_t *p);
extern void asmie_rmsnorm_f32_a64_neon(float *out, const float *x, const float *weight,
                                       size_t n, float eps);
extern void asmie_rmsnorm_quant_q8_0_a64_neon(void *out_q8, const float *x, const float *weight,
                                              size_t n, float eps);
extern void asmie_swiglu_f32_a64_neon(float *out, const float *gate, const float *up, size_t n);
extern void asmie_silu_f32_a64_neon(float *out, const float *x, size_t n);
extern void asmie_softmax_f32_a64_neon(float *out, const float *x, size_t n);
extern void asmie_rope_f32_a64_neon(float *x, const asmie_rope_params_t *p);
extern void asmie_flash_attn_head_f32_neon(float *out, const float *q,
                                           const asmie_attn_params_t *p);
extern void asmie_portable_flash_attn_head_f32(float *out, const float *q,
                                               const asmie_attn_params_t *p);
extern void asmie_quantize_row_q8_0_a64_neon(void *dst_q8, const float *src, size_t n);
extern void asmie_quantize_row_q8_k_neon(void *dst_q8k, const float *src, size_t n);
extern void asmie_dequantize_row_f16_a64_neon(float *dst, const asmie_f16_t *src, size_t n);
extern void asmie_dequantize_row_q8_0_a64_neon(float *dst, const void *src_q8, size_t n);
extern void asmie_dequantize_row_q4_0_a64_neon(float *dst, const void *src_q4, size_t n);
extern void asmie_vec_add_f32_a64_neon(float *dst, const float *a, const float *b, size_t n);
extern void asmie_vec_fma_scale_f32_a64_neon(float *dst, const float *x, size_t n, float scale);
extern void asmie_aarch64_spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads);

/* ---- FP16 Arithmetic Extension ---- */
extern void asmie_vec_dot_f16_a64_fp16(float *out, const asmie_f16_t *w, const float *x, size_t n);

/* ---- DotProd (sdot) Extension ---- */
extern void asmie_vec_dot_q8_0_q8_0_a64_dotprod(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_q8_0_q8_0_a64_dotprod(float *y, const void *w, const void *x_q8, size_t m, size_t k);
extern void asmie_vec_dot_q4_0_q8_0_a64_dotprod(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_q4_0_q8_0_a64_dotprod(float *y, const void *w, const void *x_q8, size_t m, size_t k);
extern void asmie_vec_dot_q4_k_q8_0_a64_dotprod(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_q4_k_q8_0_a64_dotprod(float *y, const void *w, const void *x_q8, size_t m, size_t k);
extern void asmie_vec_dot_q4_k_q8_k_dotprod(float *out, const void *w, const void *x_q8k, size_t n);
extern void asmie_gemv_q4_k_q8_k_dotprod(float *y, const void *w, const void *x_q8k, size_t m, size_t k);
extern void asmie_vec_dot_q6_k_q8_k_dotprod(float *out, const void *w, const void *x_q8k, size_t n);
extern void asmie_gemv_q6_k_q8_k_dotprod(float *y, const void *w, const void *x_q8k, size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_q8_0_a64_dotprod(float *out, const void *w_gate, const void *w_up,
                                                        const void *x_q8, size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_q4_0_a64_dotprod(float *out, const void *w_gate, const void *w_up,
                                                        const void *x_q8, size_t m, size_t k);
extern void asmie_gemm_tiled_q8_0_q8_0_a64_dotprod(float *c, const void *a_q8, const void *b_q8,
                                                   const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_q4_0_q8_0_a64_dotprod(float *c, const void *a_q8, const void *b_q4,
                                                   const asmie_gemm_params_t *p);

/* ---- I8MM (smmla) Extension ---- */
extern void asmie_gemm_tiled_q8_0_q8_0_a64_i8mm(float *c, const void *a_q8, const void *b_q8,
                                                const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_q4_0_q8_0_a64_i8mm(float *c, const void *a_q8, const void *b_q4,
                                                const asmie_gemm_params_t *p);

/* ---- ASMIE v0.5.0 Extended Microkernels (aarch64_v5_kernels.S) ---- */
/* Tier 1: Baseline ARMv8.0 NEON */
extern void asmie_apply_token_mask_f32_a64_neon(float *logits, const uint64_t *bitset,
                                                uint32_t vocab_size);
extern int32_t asmie_argmax_f32_a64_neon(const float *x, uint32_t n);
extern void asmie_turboquant_dot_3bit_a64_neon(float *out, const float *q_rot,
                                               const uint8_t *k_packed, uint32_t d);
extern void asmie_turboquant_dot_qjl_1bit_a64_neon(float *out, const float *q_s,
                                                   const uint8_t *z_bits, uint32_t d);
extern void asmie_rmsnorm_quant_q8_k_a64_neon(void *out_q8k, const float *x, const float *w,
                                              size_t n, float eps);
extern void asmie_add_rmsnorm_quant_q8_0_a64_neon(float *x_inout, const float *res,
                                                  void *out_q8, const float *w,
                                                  size_t n, float eps);
extern void asmie_add_rmsnorm_quant_q8_k_a64_neon(float *x_inout, const float *res,
                                                  void *out_q8k, const float *w,
                                                  size_t n, float eps);
extern void asmie_flash_attn_q8_0_head_f32_a64_neon(float *out, const float *q,
                                                    const asmie_attn_params_t *p);
extern void asmie_flash_attn_q4_0_head_f32_a64_neon(float *out, const float *q,
                                                    const asmie_attn_params_t *p);
extern void asmie_gemv_q4_0_r4_q8_0_a64_neon(float *y, const void *w_r4, const void *x_q8,
                                             size_t m, size_t k);
extern void asmie_gemv_q4_0_r8_q8_0_a64_neon(float *y, const void *w_r8, const void *x_q8,
                                             size_t m, size_t k);
extern void asmie_gemv_q8_0_r8_q8_0_a64_neon(float *y, const void *w_r8, const void *x_q8,
                                             size_t m, size_t k);
extern void asmie_gemv_q4_k_r4_q8_k_a64_neon(float *y, const void *w_r4, const void *x_q8k,
                                             size_t m, size_t k);
extern void asmie_gemv_q4_k_r8_q8_k_a64_neon(float *y, const void *w_r8, const void *x_q8k,
                                             size_t m, size_t k);
extern void asmie_gemv_mxfp4_q8_0_a64_neon(float *y, const void *w_mxfp4, const void *x_q8,
                                           size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_q4_k_a64_neon(float *out, const void *w_gate,
                                                     const void *w_up, const void *x_q8k,
                                                     size_t m, size_t k);
extern void asmie_gemm_tiled_tq1_58_lut_a64_neon(float *c, const void *a_lut,
                                                 const void *b_tiles,
                                                 const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_mxfp4_q8_0_a64_neon(float *c, const void *a_q8,
                                                 const void *b_mxfp4,
                                                 const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_q4_k_q8_k_a64_neon(float *c, const void *a_q8k,
                                                const void *b_q4k,
                                                const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_q6_k_q8_k_a64_neon(float *c, const void *a_q8k,
                                                const void *b_q6k,
                                                const asmie_gemm_params_t *p);

/* Tier 2: ARMv8.2 DotProd (sdot) */
extern void asmie_gemv_q4_0_r4_q8_0_a64_dotprod(float *y, const void *w_r4, const void *x_q8,
                                                size_t m, size_t k);
extern void asmie_gemv_q4_0_r8_q8_0_a64_dotprod(float *y, const void *w_r8, const void *x_q8,
                                                size_t m, size_t k);
extern void asmie_gemv_q8_0_r8_q8_0_a64_dotprod(float *y, const void *w_r8, const void *x_q8,
                                                size_t m, size_t k);
extern void asmie_gemv_q4_k_r4_q8_k_a64_dotprod(float *y, const void *w_r4, const void *x_q8k,
                                                size_t m, size_t k);
extern void asmie_gemv_q4_k_r8_q8_k_a64_dotprod(float *y, const void *w_r8, const void *x_q8k,
                                                size_t m, size_t k);
extern void asmie_gemv_mxfp4_q8_0_a64_dotprod(float *y, const void *w_mxfp4, const void *x_q8,
                                              size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_q4_k_a64_dotprod(float *out, const void *w_gate,
                                                        const void *w_up, const void *x_q8k,
                                                        size_t m, size_t k);
extern void asmie_gemm_tiled_q4_k_q8_k_a64_dotprod(float *c, const void *a_q8k,
                                                   const void *b_q4k,
                                                   const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_q6_k_q8_k_a64_dotprod(float *c, const void *a_q8k,
                                                   const void *b_q6k,
                                                   const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_mxfp4_q8_0_a64_dotprod(float *c, const void *a_q8,
                                                    const void *b_mxfp4,
                                                    const asmie_gemm_params_t *p);

/* Tier 3: ARMv8.6 I8MM (smmla) */
extern void asmie_gemm_tiled_mxfp4_q8_0_a64_i8mm(float *c, const void *a_q8,
                                                 const void *b_mxfp4,
                                                 const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_q4_k_q8_k_a64_i8mm(float *c, const void *a_q8k,
                                                const void *b_q4k,
                                                const asmie_gemm_params_t *p);

/* ---- SVE2 (VLA) Extension (Linux / ELF) ---- */
#if !defined(__APPLE__)
extern void asmie_vec_dot_f32_sve(float *out, const float *w, const float *x, size_t n);
extern void asmie_gemv_f32_sve(float *y, const float *w, const float *x, size_t m, size_t k);
extern void asmie_vec_dot_q8_0_q8_0_sve(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_tq1_58_lut_sve(float *y, const void *w_tiles, const void *lut, size_t m, size_t k);
extern void asmie_rmsnorm_f32_sve(float *out, const float *x, const float *weight,
                                  size_t n, float eps);
extern void asmie_vec_add_f32_sve(float *dst, const float *a, const float *b, size_t n);
#endif

/*
 * Freestanding high-precision (double-intermediate, zero-libm) fallback for
 * rope_f32 when cos_row / sin_row are NULL. Invoked via tail-branch from
 * asmie_rope_f32_a64_neon. Achieves < 1e-7 relative error across all positions.
 */
static double a64_rope_exp_f64(double x) {
    if (x < -700.0) {
        return 0.0;
    }
    if (x > 700.0) {
        x = 700.0;
    }
    const double log2e  = 1.44269504088896340736;
    const double ln2_hi = 0.69314718055994530942;
    double fx = x * log2e;
    int64_t k = (int64_t)(fx >= 0.0 ? (fx + 0.5) : (fx - 0.5));
    double r = x - (double)k * ln2_hi;
    /* Degree-11 minimax/Taylor on |r| <= ln(2)/2 = 0.3466 -> < 1e-13 error */
    double p = 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    union { uint64_t u; double d; } scale;
    scale.u = (uint64_t)(k + 1023) << 52;
    return p * scale.d;
}

static double a64_rope_log_f64(double x) {
    if (x <= 0.0) {
        return 0.0;
    }
    union { uint64_t u; double d; } cvt;
    cvt.d = x;
    int64_t e = (int64_t)((cvt.u >> 52) & UINT64_C(0x7FF)) - 1023;
    cvt.u = (cvt.u & UINT64_C(0x000FFFFFFFFFFFFF)) | UINT64_C(0x3FF0000000000000);
    double m = cvt.d;
    if (m > 1.41421356237309504880) {
        m *= 0.5;
        e++;
    }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double poly = 1.0 / 13.0;
    poly = poly * t2 + 1.0 / 11.0;
    poly = poly * t2 + 1.0 / 9.0;
    poly = poly * t2 + 1.0 / 7.0;
    poly = poly * t2 + 1.0 / 5.0;
    poly = poly * t2 + 1.0 / 3.0;
    poly = poly * t2 + 1.0;
    return 2.0 * t * poly + (double)e * 0.69314718055994530942;
}

static void a64_rope_sincos_f64(double angle, float *s_out, float *c_out) {
    const double inv_2pi = 0.15915494309189533577;
    const double two_pi  = 6.28318530717958647693;
    const double pi      = 3.14159265358979323846;
    const double half_pi = 1.57079632679489661923;
    double q = angle * inv_2pi;
    int64_t qi = (int64_t)(q >= 0.0 ? (q + 0.5) : (q - 0.5));
    double x = angle - (double)qi * two_pi;
    double sign_c = 1.0;
    if (x > half_pi) {
        x = pi - x;
        sign_c = -1.0;
    } else if (x < -half_pi) {
        x = -pi - x;
        sign_c = -1.0;
    }
    double x2 = x * x;
    /* Degree-13 sin & degree-12 cos on [-pi/2, pi/2] -> < 1e-11 error */
    double s = -1.0 / 6227020800.0;
    s = s * x2 + 1.0 / 39916800.0;
    s = s * x2 - 1.0 / 362880.0;
    s = s * x2 + 1.0 / 5040.0;
    s = s * x2 - 1.0 / 120.0;
    s = s * x2 + 1.0 / 6.0;
    s = s * x2 - 1.0;
    s = -x * s;

    double c = 1.0 / 479001600.0;
    c = c * x2 - 1.0 / 3628800.0;
    c = c * x2 + 1.0 / 40320.0;
    c = c * x2 - 1.0 / 720.0;
    c = c * x2 + 1.0 / 24.0;
    c = c * x2 - 0.5;
    c = sign_c * (1.0 + x2 * c);

    *s_out = (float)s;
    *c_out = (float)c;
}

/* Forward declaration (hidden DSO visibility, invoked only via tail-branch
 * from asmie_rope_f32_a64_neon when cos_row / sin_row are NULL). */
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
__attribute__((visibility("hidden")))
#endif
void asmie_rope_f32_a64_fallback(float *x, const asmie_rope_params_t *p);

/* Safe thread-local-free FlashAttention trampoline: NEON fast paths for
 * F32 / F16 / I8 AND Q8_0 / Q4_0 KV caches; portable fallback otherwise. */
static void asmie_flash_attn_f32_a64_trampoline(float *out, const float *q,
                                                const asmie_attn_params_t *p) {
    if (ASMIE_LIKELY(out != NULL && q != NULL && p != NULL)) {
        if (p->kv_dtype == (uint32_t)ASMIE_DTYPE_F32 ||
            p->kv_dtype == (uint32_t)ASMIE_DTYPE_F16 ||
            p->kv_dtype == (uint32_t)ASMIE_DTYPE_I8) {
            asmie_flash_attn_head_f32_neon(out, q, p);
            return;
        }
        if (p->kv_dtype == (uint32_t)ASMIE_DTYPE_Q8_0 &&
            (out != q || p->scratch != NULL)) {
            asmie_flash_attn_q8_0_head_f32_a64_neon(out, q, p);
            return;
        }
        if (p->kv_dtype == (uint32_t)ASMIE_DTYPE_Q4_0 &&
            (out != q || p->scratch != NULL)) {
            asmie_flash_attn_q4_0_head_f32_a64_neon(out, q, p);
            return;
        }
    }
    asmie_portable_flash_attn_head_f32(out, q, p);
}

void asmie_rope_f32_a64_fallback(float *x, const asmie_rope_params_t *p) {
    if (x == NULL || p == NULL || p->n_heads == 0U) {
        return;
    }
    uint32_t rot_dim     = (p->rot_dim != 0U) ? p->rot_dim : p->head_dim;
    uint32_t head_stride = (p->head_stride != 0U) ? p->head_stride : p->head_dim;
    uint32_t half        = rot_dim >> 1;
    if (half == 0U) {
        return;
    }
    double base = (p->freq_base > 0.0f) ? (double)p->freq_base : 10000.0;
    double scale = (p->freq_scale > 0.0f) ? (double)p->freq_scale : 1.0;
    double log_base = a64_rope_log_f64(base);
    double pos_d = (double)p->pos * scale;
    double inv_rot = 1.0 / (double)rot_dim;

    for (uint32_t i = 0U; i < half; ++i) {
        double exponent = -2.0 * (double)i * inv_rot * log_base;
        double theta = pos_d * a64_rope_exp_f64(exponent);
        float s, c;
        a64_rope_sincos_f64(theta, &s, &c);

        for (uint32_t h = 0U; h < p->n_heads; ++h) {
            float *xh = x + (size_t)h * (size_t)head_stride;
            if (p->mode == 0U) {
                float x0 = xh[2U * i];
                float x1 = xh[2U * i + 1U];
                xh[2U * i]      = x0 * c - x1 * s;
                xh[2U * i + 1U] = x0 * s + x1 * c;
            } else {
                float x0 = xh[i];
                float x1 = xh[i + half];
                xh[i]        = x0 * c - x1 * s;
                xh[i + half] = x0 * s + x1 * c;
            }
        }
    }
}

void asmie_kernels_register_aarch64(asmie_kops_t *kops, uint64_t isa_flags) {
    if (kops == NULL) {
        return;
    }

    /* Tier 1: Baseline ARMv8.0 NEON (mandatory on every AArch64 CPU) */
    if ((isa_flags & ASMIE_ISA_ARM64_NEON) != 0U) {
        kops->backend_name = "aarch64-neon";
        kops->active_isa   = ASMIE_ISA_ARM64_NEON;

        kops->vec_dot_f32          = asmie_vec_dot_f32_a64_neon;
        kops->vec_dot_f16          = asmie_vec_dot_f16_a64_neon;
        kops->vec_dot_bf16         = asmie_vec_dot_bf16_a64_neon;
        kops->vec_dot_q8_0_q8_0    = asmie_vec_dot_q8_0_q8_0_a64_neon;
        kops->vec_dot_q4_0_q8_0    = asmie_vec_dot_q4_0_q8_0_a64_neon;
        kops->vec_dot_q4_k_q8_0    = asmie_vec_dot_q4_k_q8_0_a64_neon;
        kops->vec_dot_tq1_58_lut   = asmie_vec_dot_tq1_58_lut_a64_neon;

        kops->gemv_f32             = asmie_gemv_f32_a64_neon;
        kops->gemv_f16             = asmie_gemv_f16_a64_neon;
        kops->gemv_bf16            = asmie_gemv_bf16_a64_neon;
        kops->gemv_q8_0_q8_0       = asmie_gemv_q8_0_q8_0_a64_neon;
        kops->gemv_q4_0_q8_0       = asmie_gemv_q4_0_q8_0_a64_neon;
        kops->gemv_q4_k_q8_0       = asmie_gemv_q4_k_q8_0_a64_neon;
        kops->gemv_tq1_58_lut      = asmie_gemv_tq1_58_lut_a64_neon;

        kops->fused_gate_up_swiglu_f32    = asmie_fused_gate_up_swiglu_f32_a64_neon;
        kops->fused_gate_up_swiglu_q8_0   = asmie_fused_gate_up_swiglu_q8_0_a64_neon;
        kops->fused_gate_up_swiglu_q4_0   = asmie_fused_gate_up_swiglu_q4_0_a64_neon;
        kops->fused_gate_up_swiglu_tq1_58 = asmie_fused_gate_up_swiglu_tq1_58_neon;

        kops->gemm_tiled_f32       = asmie_gemm_tiled_f32_a64_neon;

        kops->rmsnorm_f32          = asmie_rmsnorm_f32_a64_neon;
        kops->rmsnorm_quant_q8_0   = asmie_rmsnorm_quant_q8_0_a64_neon;
        kops->swiglu_f32           = asmie_swiglu_f32_a64_neon;
        kops->silu_f32             = asmie_silu_f32_a64_neon;
        kops->softmax_f32          = asmie_softmax_f32_a64_neon;
        kops->rope_f32             = asmie_rope_f32_a64_neon;
        kops->flash_attn_head_f32  = asmie_flash_attn_f32_a64_trampoline;

        kops->quantize_row_q8_0    = asmie_quantize_row_q8_0_a64_neon;
        kops->quantize_row_q8_k    = asmie_quantize_row_q8_k_neon;
        kops->dequantize_row_f16   = asmie_dequantize_row_f16_a64_neon;
        kops->dequantize_row_q8_0  = asmie_dequantize_row_q8_0_a64_neon;
        kops->dequantize_row_q4_0  = asmie_dequantize_row_q4_0_a64_neon;
        kops->lut_build_tq1_58     = asmie_lut_build_tq1_58_a64_neon;

        kops->vec_add_f32          = asmie_vec_add_f32_a64_neon;
        kops->vec_fma_scale_f32    = asmie_vec_fma_scale_f32_a64_neon;
#if !defined(__SANITIZE_THREAD__)
        kops->spin_barrier_wait    = asmie_aarch64_spin_barrier_wait;
#endif
    }

    /* Tier 2: ARMv8.2 FP16 Vector Arithmetic
     * Note: Keep exact FP32 accumulation (fcvtl/fcvtl2 + fmla v.4s) as default
     * vec_dot_f16 to satisfy normative <= 1e-5 relative precision; pure FP16
     * fmla v.8h (asmie_vec_dot_f16_a64_fp16) remains exported for fast-FP16 use. */
    if ((isa_flags & ASMIE_ISA_ARM64_FP16) != 0U) {
        (void)&asmie_vec_dot_f16_a64_fp16;
        kops->active_isa  |= ASMIE_ISA_ARM64_FP16;
        kops->backend_name = "aarch64-neon-fp16";
    }

    /* Tier 3: ARMv8.2 DotProd (sdot: 16 int8 MACs/instruction) */
    if ((isa_flags & ASMIE_ISA_ARM64_DOTPROD) != 0U) {
        kops->vec_dot_q8_0_q8_0         = asmie_vec_dot_q8_0_q8_0_a64_dotprod;
        kops->gemv_q8_0_q8_0            = asmie_gemv_q8_0_q8_0_a64_dotprod;
        kops->vec_dot_q4_0_q8_0         = asmie_vec_dot_q4_0_q8_0_a64_dotprod;
        kops->gemv_q4_0_q8_0            = asmie_gemv_q4_0_q8_0_a64_dotprod;
        kops->vec_dot_q4_k_q8_0         = asmie_vec_dot_q4_k_q8_0_a64_dotprod;
        kops->gemv_q4_k_q8_0            = asmie_gemv_q4_k_q8_0_a64_dotprod;
        kops->vec_dot_q4_k_q8_k         = asmie_vec_dot_q4_k_q8_k_dotprod;
        kops->gemv_q4_k_q8_k            = asmie_gemv_q4_k_q8_k_dotprod;
        kops->vec_dot_q6_k_q8_k         = asmie_vec_dot_q6_k_q8_k_dotprod;
        kops->gemv_q6_k_q8_k            = asmie_gemv_q6_k_q8_k_dotprod;
        kops->fused_gate_up_swiglu_q8_0 = asmie_fused_gate_up_swiglu_q8_0_a64_dotprod;
        kops->fused_gate_up_swiglu_q4_0 = asmie_fused_gate_up_swiglu_q4_0_a64_dotprod;
        kops->gemm_tiled_q8_0_q8_0      = asmie_gemm_tiled_q8_0_q8_0_a64_dotprod;
        kops->gemm_tiled_q4_0_q8_0      = asmie_gemm_tiled_q4_0_q8_0_a64_dotprod;
        kops->active_isa               |= ASMIE_ISA_ARM64_DOTPROD;
        kops->backend_name              = "aarch64-neon-dotprod";
    }

    /* Tier 4: ARMv8.6 I8MM (smmla: 32 int8 MACs/instruction) */
    if ((isa_flags & ASMIE_ISA_ARM64_I8MM) != 0U) {
        kops->gemm_tiled_q8_0_q8_0 = asmie_gemm_tiled_q8_0_q8_0_a64_i8mm;
        kops->gemm_tiled_q4_0_q8_0 = asmie_gemm_tiled_q4_0_q8_0_a64_i8mm;
        kops->active_isa          |= ASMIE_ISA_ARM64_I8MM;
        kops->backend_name         = "aarch64-neon-i8mm";
    }

    /* Tier 5: ARMv9 SVE2 (Vector-Length-Agnostic 128b..2048b)
     * Require BOTH SVE and SVE2 capability flags (QEMU -cpu max,sve=off clears
     * HWCAP_SVE while leaving HWCAP2_SVE2 visible). */
#if !defined(__APPLE__)
    if (((isa_flags & ASMIE_ISA_ARM64_SVE) != 0U) &&
        ((isa_flags & ASMIE_ISA_ARM64_SVE2) != 0U)) {
        kops->vec_dot_f32       = asmie_vec_dot_f32_sve;
        kops->gemv_f32          = asmie_gemv_f32_sve;
        kops->vec_dot_q8_0_q8_0 = asmie_vec_dot_q8_0_q8_0_sve;
        kops->gemv_tq1_58_lut   = asmie_gemv_tq1_58_lut_sve;
        kops->rmsnorm_f32       = asmie_rmsnorm_f32_sve;
        kops->vec_add_f32       = asmie_vec_add_f32_sve;
        kops->active_isa       |= (ASMIE_ISA_ARM64_SVE | ASMIE_ISA_ARM64_SVE2);
        kops->backend_name      = "aarch64-sve2";
    }
#endif
}

void asmie_kops_v5_register_aarch64(asmie_kops_v5_t *v5, uint64_t isa_flags) {
    if (v5 == NULL) {
        return;
    }

    /* Tier 1: Baseline ARMv8.0 NEON v0.5 microkernels */
    if ((isa_flags & ASMIE_ISA_ARM64_NEON) != 0U) {
        v5->gemv_q4_0_r4_q8_0         = asmie_gemv_q4_0_r4_q8_0_a64_neon;
        v5->gemv_q4_0_r8_q8_0         = asmie_gemv_q4_0_r8_q8_0_a64_neon;
        v5->gemv_q8_0_r8_q8_0         = asmie_gemv_q8_0_r8_q8_0_a64_neon;
        v5->gemv_q4_k_r4_q8_k         = asmie_gemv_q4_k_r4_q8_k_a64_neon;
        v5->gemv_q4_k_r8_q8_k         = asmie_gemv_q4_k_r8_q8_k_a64_neon;

        v5->gemm_tiled_q4_k_q8_k      = asmie_gemm_tiled_q4_k_q8_k_a64_neon;
        v5->gemm_tiled_q6_k_q8_k      = asmie_gemm_tiled_q6_k_q8_k_a64_neon;
        v5->gemm_tiled_mxfp4_q8_0     = asmie_gemm_tiled_mxfp4_q8_0_a64_neon;
        v5->gemm_tiled_tq1_58_lut     = asmie_gemm_tiled_tq1_58_lut_a64_neon;

        v5->gemv_mxfp4_q8_0           = asmie_gemv_mxfp4_q8_0_a64_neon;

        v5->rmsnorm_quant_q8_k        = asmie_rmsnorm_quant_q8_k_a64_neon;
        v5->add_rmsnorm_quant_q8_0    = asmie_add_rmsnorm_quant_q8_0_a64_neon;
        v5->add_rmsnorm_quant_q8_k    = asmie_add_rmsnorm_quant_q8_k_a64_neon;
        v5->fused_gate_up_swiglu_q4_k = asmie_fused_gate_up_swiglu_q4_k_a64_neon;

        v5->flash_attn_q8_0_head_f32  = asmie_flash_attn_q8_0_head_f32_a64_neon;
        v5->flash_attn_q4_0_head_f32  = asmie_flash_attn_q4_0_head_f32_a64_neon;
        v5->turboquant_dot_3bit_simd  = asmie_turboquant_dot_3bit_a64_neon;
        v5->turboquant_dot_qjl_1bit   = asmie_turboquant_dot_qjl_1bit_a64_neon;
        v5->apply_token_mask_f32      = asmie_apply_token_mask_f32_a64_neon;
        v5->argmax_f32                = asmie_argmax_f32_a64_neon;

        v5->active_isa  |= ASMIE_ISA_ARM64_NEON;
        v5->backend_name = "aarch64-neon-v5";
    }

    /* Tier 2: ARMv8.2 DotProd (sdot) v0.5 microkernels */
    if ((isa_flags & ASMIE_ISA_ARM64_DOTPROD) != 0U) {
        v5->gemv_q4_0_r4_q8_0         = asmie_gemv_q4_0_r4_q8_0_a64_dotprod;
        v5->gemv_q4_0_r8_q8_0         = asmie_gemv_q4_0_r8_q8_0_a64_dotprod;
        v5->gemv_q8_0_r8_q8_0         = asmie_gemv_q8_0_r8_q8_0_a64_dotprod;
        v5->gemv_q4_k_r4_q8_k         = asmie_gemv_q4_k_r4_q8_k_a64_dotprod;
        v5->gemv_q4_k_r8_q8_k         = asmie_gemv_q4_k_r8_q8_k_a64_dotprod;
        v5->gemv_mxfp4_q8_0           = asmie_gemv_mxfp4_q8_0_a64_dotprod;
        v5->fused_gate_up_swiglu_q4_k = asmie_fused_gate_up_swiglu_q4_k_a64_dotprod;
        v5->gemm_tiled_q4_k_q8_k      = asmie_gemm_tiled_q4_k_q8_k_a64_dotprod;
        v5->gemm_tiled_q6_k_q8_k      = asmie_gemm_tiled_q6_k_q8_k_a64_dotprod;
        v5->gemm_tiled_mxfp4_q8_0     = asmie_gemm_tiled_mxfp4_q8_0_a64_dotprod;

        v5->active_isa  |= ASMIE_ISA_ARM64_DOTPROD;
        v5->backend_name = "aarch64-dotprod-v5";
    }

    /* Tier 3: ARMv8.6 I8MM (smmla) KleidiAI-grade tiled GEMMs */
    if ((isa_flags & ASMIE_ISA_ARM64_I8MM) != 0U) {
        v5->gemm_tiled_mxfp4_q8_0     = asmie_gemm_tiled_mxfp4_q8_0_a64_i8mm;
        v5->gemm_tiled_q4_k_q8_k      = asmie_gemm_tiled_q4_k_q8_k_a64_i8mm;

        v5->active_isa  |= ASMIE_ISA_ARM64_I8MM;
        v5->backend_name = "aarch64-i8mm-v5";
    }

    /* Tier 4: ARMv9 SVE2 (Linux / ELF; require BOTH SVE and SVE2 flags) */
#if !defined(__APPLE__)
    if (((isa_flags & ASMIE_ISA_ARM64_SVE) != 0U) &&
        ((isa_flags & ASMIE_ISA_ARM64_SVE2) != 0U)) {
        v5->active_isa  |= (ASMIE_ISA_ARM64_SVE | ASMIE_ISA_ARM64_SVE2);
        v5->backend_name = "aarch64-sve2-v5";
    }
#endif
}

#else

void asmie_kernels_register_aarch64(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}

#if !ASMIE_ARCH_ARM_CORTEX_M
void asmie_kops_v5_register_aarch64(asmie_kops_v5_t *v5, uint64_t isa_flags) {
    ASMIE_UNUSED(v5);
    ASMIE_UNUSED(isa_flags);
}
#endif

#endif /* __aarch64__ || _M_ARM64 */
