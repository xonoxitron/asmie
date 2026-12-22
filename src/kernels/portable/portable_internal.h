/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/portable/portable_internal.h - Internal Prototypes for C99 Reference Kernels
 *
 * Strictly freestanding ISO C99 (zero <math.h>, <stdlib.h>, <string.h>).
 */

#ifndef ASMIE_PORTABLE_INTERNAL_H
#define ASMIE_PORTABLE_INTERNAL_H

#include "asmie/asmie_kernels.h"

/* ---- Freestanding Scalar Math Primitives (portable_math.c) ---- */
float asmie_portable_fabsf(float x);
float asmie_portable_expf(float x);
float asmie_portable_rsqrtf(float x);
float asmie_portable_sqrtf(float x);
float asmie_portable_tanhf(float x);
float asmie_portable_siluf(float x);
float asmie_portable_geluf(float x);
int32_t asmie_portable_round_i32(float x);
#if ASMIE_MCU
float asmie_portable_logf(float x);
void asmie_portable_sincosf(float angle, float *sin_out, float *cos_out);
#else
double asmie_portable_logd(double x);
void asmie_portable_sincosd(double angle, float *sin_out, float *cos_out);
#endif

/* ---- 2.1 Vector Dot Products (portable_gemv.c) ---- */
void asmie_portable_vec_dot_f32(float *out, const float *w, const float *x, size_t n);
void asmie_portable_vec_dot_f16(float *out, const asmie_f16_t *w, const float *x, size_t n);
void asmie_portable_vec_dot_bf16(float *out, const asmie_bf16_t *w, const float *x, size_t n);
void asmie_portable_vec_dot_q8_0_q8_0(float *out, const void *w, const void *x_q8, size_t n);
void asmie_portable_vec_dot_q4_0_q8_0(float *out, const void *w, const void *x_q8, size_t n);
void asmie_portable_vec_dot_q4_1_q8_0(float *out, const void *w, const void *x_q8, size_t n);
void asmie_portable_vec_dot_q4_k_q8_0(float *out, const void *w, const void *x_q8, size_t n);
void asmie_portable_vec_dot_q6_k_q8_0(float *out, const void *w, const void *x_q8, size_t n);
void asmie_portable_vec_dot_q4_k_q8_k(float *out, const void *w, const void *x_q8k, size_t n);
void asmie_portable_vec_dot_q6_k_q8_k(float *out, const void *w, const void *x_q8k, size_t n);
void asmie_portable_vec_dot_tq1_58_lut(float *out, const void *w_row, const void *lut, size_t n);

/* ---- 2.2 Decode GEMV (portable_gemv.c) ---- */
void asmie_portable_gemv_f32(float *y, const float *w, const float *x, size_t m, size_t k);
void asmie_portable_gemv_f16(float *y, const asmie_f16_t *w, const float *x, size_t m, size_t k);
void asmie_portable_gemv_bf16(float *y, const asmie_bf16_t *w, const float *x, size_t m, size_t k);
void asmie_portable_gemv_q8_0_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k);
void asmie_portable_gemv_q4_0_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k);
void asmie_portable_gemv_q4_1_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k);
void asmie_portable_gemv_q4_k_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k);
void asmie_portable_gemv_q6_k_q8_0(float *y, const void *w, const void *x_q8, size_t m, size_t k);
void asmie_portable_gemv_q4_k_q8_k(float *y, const void *w, const void *x_q8k, size_t m, size_t k);
void asmie_portable_gemv_q6_k_q8_k(float *y, const void *w, const void *x_q8k, size_t m, size_t k);
void asmie_portable_gemv_tq1_58_lut(float *y, const void *w_tiles, const void *lut, size_t m, size_t k);

/* ---- 2.3 Fused Dual-Projection Gate+Up SwiGLU (portable_gemv.c) ---- */
void asmie_portable_fused_gate_up_swiglu_f32(float *out, const float *w_gate, const float *w_up,
                                             const float *x, size_t m, size_t k);
void asmie_portable_fused_gate_up_swiglu_q8_0(float *out, const void *w_gate, const void *w_up,
                                              const void *x_q8, size_t m, size_t k);
void asmie_portable_fused_gate_up_swiglu_q4_0(float *out, const void *w_gate, const void *w_up,
                                              const void *x_q8, size_t m, size_t k);
void asmie_portable_fused_gate_up_swiglu_tq1_58(float *out, const void *w_gate_tiles,
                                                const void *w_up_tiles, const void *lut,
                                                size_t m, size_t k);

/* ---- 2.4 Multi-Token Prefill Tiled GEMM (portable_gemv.c) ---- */
void asmie_portable_gemm_tiled_f32(float *c, const void *a, const void *b,
                                   const asmie_gemm_params_t *p);
void asmie_portable_gemm_tiled_q4_0_q8_0(float *c, const void *a_q8, const void *b_q4,
                                         const asmie_gemm_params_t *p);
void asmie_portable_gemm_tiled_q8_0_q8_0(float *c, const void *a_q8, const void *b_q8,
                                         const asmie_gemm_params_t *p);

/* ---- 2.5 Normalization & Fused Norm+Quant (portable_math.c) ---- */
void asmie_portable_rmsnorm_f32(float *out, const float *x, const float *weight,
                                size_t n, float eps);
void asmie_portable_rmsnorm_quant_q8_0(void *out_q8, const float *x, const float *weight,
                                       size_t n, float eps);
void asmie_portable_layernorm_f32(float *out, const float *x, const float *weight,
                                  const float *bias, size_t n, float eps);

/* ---- 2.6 Activations, Softmax, RoPE, FlashAttention & SSM ---- */
void asmie_portable_swiglu_f32(float *out, const float *gate, const float *up, size_t n);
void asmie_portable_geglu_f32(float *out, const float *gate, const float *up, size_t n);
void asmie_portable_silu_f32(float *out, const float *x, size_t n);
void asmie_portable_gelu_f32(float *out, const float *x, size_t n);
void asmie_portable_relu2_f32(float *out, const float *x, size_t n);
void asmie_portable_softmax_f32(float *out, const float *x, size_t n);
void asmie_portable_rope_f32(float *x, const asmie_rope_params_t *p);
void asmie_portable_flash_attn_head_f32(float *out, const float *q,
                                        const asmie_attn_params_t *p);
void asmie_portable_ssm_scan_step_f32(float *out, const asmie_ssm_params_t *p);

/* ---- 2.7 Quantization, Dequantization & T-MAC LUT (portable_quant.c) ---- */
void asmie_portable_quantize_row_q8_0(void *dst_q8, const float *src, size_t n);
void asmie_portable_quantize_row_q8_k(void *dst_q8k, const float *src, size_t n);
void asmie_portable_quantize_row_i8(int8_t *dst, float *scale_out, const float *src, size_t n);
void asmie_portable_dequantize_row_f16(float *dst, const asmie_f16_t *src, size_t n);
void asmie_portable_dequantize_row_bf16(float *dst, const asmie_bf16_t *src, size_t n);
void asmie_portable_dequantize_row_q8_0(float *dst, const void *src_q8, size_t n);
void asmie_portable_dequantize_row_q4_0(float *dst, const void *src_q4, size_t n);
void asmie_portable_dequantize_row_q4_1(float *dst, const void *src_q4_1, size_t n);
void asmie_portable_dequantize_row_q4_k(float *dst, const void *src_q4k, size_t n);
void asmie_portable_dequantize_row_q6_k(float *dst, const void *src_q6k, size_t n);
void asmie_portable_dequantize_row_tq1_58(float *dst, const void *src_tq, size_t n);
void asmie_portable_lut_build_tq1_58(void *lut_out, const float *x, size_t k);
void asmie_portable_pack_tile_tq1_58(void *tile_out, const void *blocks_16rows, size_t k);

/* ---- 2.8 Elementwise Ops & Spin Barrier (portable_math.c) ---- */
void asmie_portable_vec_add_f32(float *dst, const float *a, const float *b, size_t n);
void asmie_portable_vec_fma_scale_f32(float *dst, const float *x, size_t n, float scale);
void asmie_portable_spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads);

#endif /* ASMIE_PORTABLE_INTERNAL_H */
