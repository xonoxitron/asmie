/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_dispatch.c
 *
 * Runtime x86-64 ISA dispatcher layering pure assembly microkernels over the
 * freestanding ISO C99 reference baseline:
 *   Layer 0 : Lock-free cacheline-padded spin barrier (all x86-64 CPUs)
 *   Layer 1 : SSE2 baseline (any x86-64 CPU since 2003)
 *   Layer 2 : AVX2 + FMA + F16C (modern desktops/laptops/servers)
 *   Layer 3 : AVX-512F / AVX-512BW+VL / AVX-512 VNNI (+BF16 label)
 *
 * Strictly ISO C99 (-Wall -Wextra -Werror -pedantic) clean.
 * ============================================================================ */

#include "asmie/asmie_kernels.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)

#if defined(__SANITIZE_THREAD__)
#  define ASMIE_X86_TSAN 1
#elif defined(__has_feature)
#  if __has_feature(thread_sanitizer)
#    define ASMIE_X86_TSAN 1
#  else
#    define ASMIE_X86_TSAN 0
#  endif
#else
#  define ASMIE_X86_TSAN 0
#endif

/* ---- Barrier (x86_64_barrier.S) ---- */
extern void asmie_x86_64_spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads);

/* ---- SSE2 Baseline (x86_64_sse2.S) ---- */
extern void asmie_vec_dot_f32_sse2(float *out, const float *w, const float *x, size_t n);
extern void asmie_gemv_f32_sse2(float *y, const float *w, const float *x, size_t m, size_t k);
extern void asmie_vec_dot_q8_0_q8_0_sse2(float *out, const void *w, const void *x, size_t n);
extern void asmie_vec_dot_q4_0_q8_0_sse2(float *out, const void *w, const void *x, size_t n);
extern void asmie_rmsnorm_f32_sse2(float *out, const float *x, const float *w, size_t n, float eps);
extern void asmie_vec_add_f32_sse2(float *dst, const float *a, const float *b, size_t n);
extern void asmie_vec_fma_scale_f32_sse2(float *dst, const float *x, size_t n, float scale);

/* ---- AVX2 + FMA + F16C GEMV & VecDot (x86_64_avx2_gemv.S) ---- */
extern void asmie_vec_dot_f32_avx2(float *out, const float *w, const float *x, size_t n);
extern void asmie_vec_dot_f16_avx2(float *out, const asmie_f16_t *w, const float *x, size_t n);
extern void asmie_vec_dot_bf16_avx2(float *out, const asmie_bf16_t *w, const float *x, size_t n);
extern void asmie_vec_dot_q8_0_q8_0_avx2(float *out, const void *w, const void *x, size_t n);
extern void asmie_vec_dot_q4_0_q8_0_avx2(float *out, const void *w, const void *x, size_t n);
extern void asmie_vec_dot_q4_1_q8_0_avx2(float *out, const void *w, const void *x, size_t n);
extern void asmie_vec_dot_q4_k_q8_0_avx2(float *out, const void *w, const void *x, size_t n);
extern void asmie_vec_dot_q6_k_q8_0_avx2(float *out, const void *w, const void *x, size_t n);
extern void asmie_vec_dot_q4_k_q8_k_avx2(float *out, const void *w, const void *x, size_t n);
extern void asmie_vec_dot_q6_k_q8_k_avx2(float *out, const void *w, const void *x, size_t n);

extern void asmie_gemv_f32_avx2(float *y, const float *w, const float *x, size_t m, size_t k);
extern void asmie_gemv_f16_avx2(float *y, const asmie_f16_t *w, const float *x, size_t m, size_t k);
extern void asmie_gemv_bf16_avx2(float *y, const asmie_bf16_t *w, const float *x, size_t m, size_t k);
extern void asmie_gemv_q8_0_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k);
extern void asmie_gemv_q4_0_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k);
extern void asmie_gemv_q4_1_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k);
extern void asmie_gemv_q4_k_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k);
extern void asmie_gemv_q6_k_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k);
extern void asmie_gemv_q4_k_q8_k_avx2(float *y, const void *w, const void *x, size_t m, size_t k);
extern void asmie_gemv_q6_k_q8_k_avx2(float *y, const void *w, const void *x, size_t m, size_t k);

extern void asmie_fused_gate_up_swiglu_f32_avx2(float *out, const float *w_gate,
                                                const float *w_up, const float *x,
                                                size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_q8_0_avx2(float *out, const void *w_gate,
                                                 const void *w_up, const void *x_q8,
                                                 size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_q4_0_avx2(float *out, const void *w_gate,
                                                 const void *w_up, const void *x_q8,
                                                 size_t m, size_t k);

/* ---- AVX2 T-MAC / BitNet TQ1_58 LUT (x86_64_avx2_lut.S) ---- */
extern void asmie_lut_build_tq1_58_avx2(void *lut_out, const float *x, size_t k);
extern void asmie_vec_dot_tq1_58_lut_avx2(float *out, const void *w_row, const void *lut, size_t n);
extern void asmie_gemv_tq1_58_lut_avx2(float *y, const void *w_tiles, const void *lut,
                                       size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_tq1_58_avx2(float *out, const void *w_gate_tiles,
                                                   const void *w_up_tiles, const void *lut,
                                                   size_t m, size_t k);

/* ---- AVX2 Register-Blocked Prefill GEMM (x86_64_avx2_gemm.S) ---- */
extern void asmie_gemm_tiled_f32_avx2(float *c, const void *a, const void *b,
                                      const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_q8_0_q8_0_avx2(float *c, const void *a_q8, const void *b_q8,
                                            const asmie_gemm_params_t *p);
extern void asmie_gemm_tiled_q4_0_q8_0_avx2(float *c, const void *a_q8, const void *b_q4,
                                            const asmie_gemm_params_t *p);

/* ---- AVX2 Math, Norm, RoPE, FlashAttention & Quant (x86_64_avx2_math.S) ---- */
extern void asmie_rmsnorm_f32_avx2(float *out, const float *x, const float *w, size_t n, float eps);
extern void asmie_rmsnorm_quant_q8_0_avx2(void *out_q8, const float *x, const float *w,
                                          size_t n, float eps);
extern void asmie_swiglu_f32_avx2(float *out, const float *gate, const float *up, size_t n);
extern void asmie_silu_f32_avx2(float *out, const float *x, size_t n);
extern void asmie_softmax_f32_avx2(float *out, const float *x, size_t n);
extern void asmie_rope_f32_avx2(float *x, const asmie_rope_params_t *p);
extern void asmie_flash_attn_head_f32_avx2(float *out, const float *q,
                                           const asmie_attn_params_t *p);
extern void asmie_quantize_row_q8_0_avx2(void *dst_q8, const float *src, size_t n);
extern void asmie_quantize_row_q8_k_avx2(void *dst_q8k, const float *src, size_t n);
extern void asmie_dequantize_row_q4_0_avx2(float *dst, const void *src_q4, size_t n);
extern void asmie_dequantize_row_q8_0_avx2(float *dst, const void *src_q8, size_t n);
extern void asmie_dequantize_row_f16_avx2(float *dst, const asmie_f16_t *src, size_t n);
extern void asmie_dequantize_row_bf16_avx2(float *dst, const asmie_bf16_t *src, size_t n);
extern void asmie_vec_add_f32_avx2(float *dst, const float *a, const float *b, size_t n);
extern void asmie_vec_fma_scale_f32_avx2(float *dst, const float *x, size_t n, float scale);

/* ---- AVX-512F / BW / VL / VNNI (x86_64_avx512.S) ---- */
extern void asmie_vec_dot_f32_avx512(float *out, const float *w, const float *x, size_t n);
extern void asmie_gemv_f32_avx512(float *y, const float *w, const float *x, size_t m, size_t k);
extern void asmie_vec_dot_q8_0_q8_0_avx512_vnni(float *out, const void *w, const void *x, size_t n);
extern void asmie_vec_dot_q4_0_q8_0_avx512_vnni(float *out, const void *w, const void *x, size_t n);
extern void asmie_gemv_q8_0_q8_0_avx512_vnni(float *y, const void *w, const void *x,
                                             size_t m, size_t k);
extern void asmie_gemv_q4_0_q8_0_avx512_vnni(float *y, const void *w, const void *x,
                                             size_t m, size_t k);
extern void asmie_rmsnorm_f32_avx512(float *out, const float *x, const float *w,
                                     size_t n, float eps);
extern void asmie_gemv_tq1_58_lut_avx512(float *y, const void *w_tiles, const void *lut,
                                         size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_tq1_58_avx512(float *out, const void *w_gate_tiles,
                                                     const void *w_up_tiles, const void *lut,
                                                     size_t m, size_t k);
extern void asmie_vec_add_f32_avx512(float *dst, const float *a, const float *b, size_t n);

/* ---- Portable Fallback Kernels (Zero Mutable Global State!) ---- */
extern void asmie_portable_rope_f32(float *x, const asmie_rope_params_t *p);
extern void asmie_portable_flash_attn_head_f32(float *out, const float *q,
                                               const asmie_attn_params_t *p);

/* ----------------------------------------------------------------------------
 * Safe Fallback Trampolines for Optional Portable Modes (100% Thread-Safe!)
 *   - rope_f32: falls back to portable C when cos_row/sin_row are NULL
 *   - flash_attn_head_f32: AVX2 fast path for F32/F16/I8 KV; portable fallback
 *     for Q8_0/Q4_0 KV caches
 * ---------------------------------------------------------------------------- */
static void asmie_rope_f32_avx2_trampoline(float *x, const asmie_rope_params_t *p) {
    if (ASMIE_LIKELY(p != NULL && p->cos_row != NULL && p->sin_row != NULL &&
                     (p->mode == 0U || p->mode == 1U))) {
        asmie_rope_f32_avx2(x, p);
        return;
    }
    asmie_portable_rope_f32(x, p);
}

static void asmie_flash_attn_f32_avx2_trampoline(float *out, const float *q,
                                                 const asmie_attn_params_t *p) {
    if (ASMIE_LIKELY(out != NULL && p != NULL &&
                     p->kv_stride_bytes != 0U &&
                     p->scale != 0.0f &&
                     !(out == q && p->scratch != NULL) &&
                     (p->kv_dtype == (uint32_t)ASMIE_DTYPE_F32 ||
                      p->kv_dtype == (uint32_t)ASMIE_DTYPE_F16 ||
                      p->kv_dtype == (uint32_t)ASMIE_DTYPE_I8))) {
        asmie_flash_attn_head_f32_avx2(out, q, p);
        return;
    }
    asmie_portable_flash_attn_head_f32(out, q, p);
}

void asmie_kernels_register_x86_64(asmie_kops_t *kops, uint64_t isa_flags) {
    const uint64_t req_avx2 = ASMIE_ISA_X86_AVX2 | ASMIE_ISA_X86_FMA | ASMIE_ISA_X86_F16C;
    const uint64_t req_avx512_bw = ASMIE_ISA_X86_AVX512F | ASMIE_ISA_X86_AVX512BW |
                                   ASMIE_ISA_X86_AVX512VL;
    uint64_t active = ASMIE_ISA_PORTABLE;

    if (kops == NULL) {
        return;
    }

    /* Layer 0: Lock-free assembly spin barrier (valid on all x86-64 CPUs).
     * Under ThreadSanitizer, keep portable C11/GCC __atomic barrier so TSan
     * observes the happens-before release/acquire edges across threads. */
#if !ASMIE_X86_TSAN
    kops->spin_barrier_wait = asmie_x86_64_spin_barrier_wait;
#endif

    /* Layer 1: Universal x86-64 SSE2 baseline */
    if ((isa_flags & ASMIE_ISA_X86_SSE2) != 0U) {
        kops->vec_dot_f32       = asmie_vec_dot_f32_sse2;
        kops->gemv_f32          = asmie_gemv_f32_sse2;
        kops->vec_dot_q8_0_q8_0 = asmie_vec_dot_q8_0_q8_0_sse2;
        kops->vec_dot_q4_0_q8_0 = asmie_vec_dot_q4_0_q8_0_sse2;
        kops->rmsnorm_f32       = asmie_rmsnorm_f32_sse2;
        kops->vec_add_f32       = asmie_vec_add_f32_sse2;
        kops->vec_fma_scale_f32 = asmie_vec_fma_scale_f32_sse2;

        active |= (isa_flags & (ASMIE_ISA_X86_SSE2 | ASMIE_ISA_X86_SSSE3 | ASMIE_ISA_X86_SSE4_1));
        kops->backend_name = "x86_64-sse2";
    }

    /* Layer 2: AVX2 + FMA + F16C full microkernel suite */
    if ((isa_flags & req_avx2) == req_avx2) {
        /* Vector dots */
        kops->vec_dot_f32        = asmie_vec_dot_f32_avx2;
        kops->vec_dot_f16        = asmie_vec_dot_f16_avx2;
        kops->vec_dot_bf16       = asmie_vec_dot_bf16_avx2;
        kops->vec_dot_q8_0_q8_0  = asmie_vec_dot_q8_0_q8_0_avx2;
        kops->vec_dot_q4_0_q8_0  = asmie_vec_dot_q4_0_q8_0_avx2;
        kops->vec_dot_q4_1_q8_0  = asmie_vec_dot_q4_1_q8_0_avx2;
        kops->vec_dot_q4_k_q8_0  = asmie_vec_dot_q4_k_q8_0_avx2;
        kops->vec_dot_q6_k_q8_0  = asmie_vec_dot_q6_k_q8_0_avx2;
        kops->vec_dot_q4_k_q8_k  = asmie_vec_dot_q4_k_q8_k_avx2;
        kops->vec_dot_q6_k_q8_k  = asmie_vec_dot_q6_k_q8_k_avx2;
        kops->vec_dot_tq1_58_lut = asmie_vec_dot_tq1_58_lut_avx2;

        /* 4-row prefetched GEMVs & 16-row T-MAC LUT GEMV */
        kops->gemv_f32        = asmie_gemv_f32_avx2;
        kops->gemv_f16        = asmie_gemv_f16_avx2;
        kops->gemv_bf16       = asmie_gemv_bf16_avx2;
        kops->gemv_q8_0_q8_0  = asmie_gemv_q8_0_q8_0_avx2;
        kops->gemv_q4_0_q8_0  = asmie_gemv_q4_0_q8_0_avx2;
        kops->gemv_q4_1_q8_0  = asmie_gemv_q4_1_q8_0_avx2;
        kops->gemv_q4_k_q8_0  = asmie_gemv_q4_k_q8_0_avx2;
        kops->gemv_q6_k_q8_0  = asmie_gemv_q6_k_q8_0_avx2;
        kops->gemv_q4_k_q8_k  = asmie_gemv_q4_k_q8_k_avx2;
        kops->gemv_q6_k_q8_k  = asmie_gemv_q6_k_q8_k_avx2;
        kops->gemv_tq1_58_lut = asmie_gemv_tq1_58_lut_avx2;

        /* Fused dual-projection Gate+Up SwiGLU */
        kops->fused_gate_up_swiglu_f32    = asmie_fused_gate_up_swiglu_f32_avx2;
        kops->fused_gate_up_swiglu_q8_0   = asmie_fused_gate_up_swiglu_q8_0_avx2;
        kops->fused_gate_up_swiglu_q4_0   = asmie_fused_gate_up_swiglu_q4_0_avx2;
        kops->fused_gate_up_swiglu_tq1_58 = asmie_fused_gate_up_swiglu_tq1_58_avx2;

        /* Prefill register-blocked tiled GEMM */
        kops->gemm_tiled_f32       = asmie_gemm_tiled_f32_avx2;
        kops->gemm_tiled_q8_0_q8_0 = asmie_gemm_tiled_q8_0_q8_0_avx2;
        kops->gemm_tiled_q4_0_q8_0 = asmie_gemm_tiled_q4_0_q8_0_avx2;

        /* Normalization, activations, softmax, RoPE, FlashAttention */
        kops->rmsnorm_f32         = asmie_rmsnorm_f32_avx2;
        kops->rmsnorm_quant_q8_0  = asmie_rmsnorm_quant_q8_0_avx2;
        kops->swiglu_f32          = asmie_swiglu_f32_avx2;
        kops->silu_f32            = asmie_silu_f32_avx2;
        kops->softmax_f32         = asmie_softmax_f32_avx2;
        kops->rope_f32            = asmie_rope_f32_avx2_trampoline;
        kops->flash_attn_head_f32 = asmie_flash_attn_f32_avx2_trampoline;

        /* Quantization, dequantization, LUT builder & elementwise */
        kops->quantize_row_q8_0   = asmie_quantize_row_q8_0_avx2;
        kops->quantize_row_q8_k   = asmie_quantize_row_q8_k_avx2;
        kops->dequantize_row_q4_0 = asmie_dequantize_row_q4_0_avx2;
        kops->dequantize_row_q8_0 = asmie_dequantize_row_q8_0_avx2;
        kops->dequantize_row_f16  = asmie_dequantize_row_f16_avx2;
        kops->dequantize_row_bf16 = asmie_dequantize_row_bf16_avx2;
        kops->lut_build_tq1_58    = asmie_lut_build_tq1_58_avx2;
        kops->vec_add_f32         = asmie_vec_add_f32_avx2;
        kops->vec_fma_scale_f32   = asmie_vec_fma_scale_f32_avx2;

        active |= (isa_flags & (ASMIE_ISA_X86_AVX | req_avx2));
        kops->backend_name = "x86_64-avx2-fma";
    }

    /* Layer 3: AVX-512F / BW+VL / VNNI / BF16 (requires AVX2+FMA+F16C base) */
    if (((isa_flags & req_avx2) == req_avx2) &&
        ((isa_flags & ASMIE_ISA_X86_AVX512F) != 0U)) {
        kops->vec_dot_f32 = asmie_vec_dot_f32_avx512;
        kops->gemv_f32    = asmie_gemv_f32_avx512;
        kops->vec_add_f32 = asmie_vec_add_f32_avx512;

        active |= ASMIE_ISA_X86_AVX512F;
        kops->backend_name = "x86_64-avx512f";

        if ((isa_flags & req_avx512_bw) == req_avx512_bw) {
            kops->rmsnorm_f32                 = asmie_rmsnorm_f32_avx512;
            kops->gemv_tq1_58_lut             = asmie_gemv_tq1_58_lut_avx512;
            kops->fused_gate_up_swiglu_tq1_58 = asmie_fused_gate_up_swiglu_tq1_58_avx512;
            active |= (ASMIE_ISA_X86_AVX512BW | ASMIE_ISA_X86_AVX512VL);
            kops->backend_name = "x86_64-avx512bw";

            if ((isa_flags & ASMIE_ISA_X86_AVX512_VNNI) != 0U) {
                kops->vec_dot_q8_0_q8_0 = asmie_vec_dot_q8_0_q8_0_avx512_vnni;
                kops->vec_dot_q4_0_q8_0 = asmie_vec_dot_q4_0_q8_0_avx512_vnni;
                kops->gemv_q8_0_q8_0    = asmie_gemv_q8_0_q8_0_avx512_vnni;
                kops->gemv_q4_0_q8_0    = asmie_gemv_q4_0_q8_0_avx512_vnni;
                active |= ASMIE_ISA_X86_AVX512_VNNI;
                if ((isa_flags & ASMIE_ISA_X86_AVX512_BF16) != 0U) {
                    active |= ASMIE_ISA_X86_AVX512_BF16;
                    kops->backend_name = "x86_64-avx512-vnni-bf16";
                } else {
                    kops->backend_name = "x86_64-avx512-vnni";
                }
            }
        }
    }

    kops->active_isa = active;
}

#else

void asmie_kernels_register_x86_64(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}

#endif /* __x86_64__ || _M_X64 */
