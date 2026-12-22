/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/portable/portable_dispatch.c - Portable C99 VTable Registration
 *
 * Populates EVERY SINGLE function pointer slot in `asmie_kops_t` with the
 * 100% freestanding ISO C99 reference implementation (ZERO NULL slots).
 */

#include "portable_internal.h"

void asmie_kernels_init_portable(asmie_kops_t *kops) {
    if (kops == NULL) {
        return;
    }

#if ASMIE_ARCH_ARM_CORTEX_M
    /* Bare-metal Cortex-M ultra-tiny Flash profile:
     * Zero-init kops and wire ONLY MCU-required slots (skipping server-only
     * K-quants, F16/BF16, tiled prefill GEMM, SSM, LayerNorm/GELU/GeGLU, and
     * duplicates overridden by arm_mcu_dispatch.c) so -Wl,--gc-sections strips
     * ~8-9 KB of dead Flash code cleanly. PROFILE=native and PROFILE=portable
     * remain 100% untouched with all 57/57 slots wired! */
    {
        uint8_t *p = (uint8_t *)kops;
        size_t i;
        for (i = 0U; i < sizeof(*kops); ++i) {
            p[i] = 0U;
        }
    }

    kops->backend_name = "portable-c99-mcu";
    kops->active_isa   = ASMIE_ISA_PORTABLE;

#  if !(ASMIE_USE_ASM && defined(__ARM_FEATURE_DSP))
    kops->vec_dot_f32        = asmie_portable_vec_dot_f32;
    kops->gemv_f32           = asmie_portable_gemv_f32;
    kops->gemv_q8_0_q8_0     = asmie_portable_gemv_q8_0_q8_0;
    kops->gemv_q4_0_q8_0     = asmie_portable_gemv_q4_0_q8_0;
    kops->rmsnorm_f32        = asmie_portable_rmsnorm_f32;
    kops->vec_add_f32        = asmie_portable_vec_add_f32;
#  endif
#  if !ASMIE_USE_ASM
    kops->vec_dot_q8_0_q8_0  = asmie_portable_vec_dot_q8_0_q8_0;
    kops->vec_dot_q4_0_q8_0  = asmie_portable_vec_dot_q4_0_q8_0;
    kops->vec_dot_tq1_58_lut = asmie_portable_vec_dot_tq1_58_lut;
    kops->gemv_tq1_58_lut    = asmie_portable_gemv_tq1_58_lut;
    kops->spin_barrier_wait  = asmie_portable_spin_barrier_wait;
#  endif

    kops->fused_gate_up_swiglu_f32    = asmie_portable_fused_gate_up_swiglu_f32;
    kops->fused_gate_up_swiglu_q8_0   = asmie_portable_fused_gate_up_swiglu_q8_0;
    kops->fused_gate_up_swiglu_q4_0   = asmie_portable_fused_gate_up_swiglu_q4_0;
    kops->fused_gate_up_swiglu_tq1_58 = asmie_portable_fused_gate_up_swiglu_tq1_58;

    kops->rmsnorm_quant_q8_0  = asmie_portable_rmsnorm_quant_q8_0;
    kops->swiglu_f32          = asmie_portable_swiglu_f32;
    kops->silu_f32            = asmie_portable_silu_f32;
    kops->softmax_f32         = asmie_portable_softmax_f32;
    kops->rope_f32            = asmie_portable_rope_f32;
    kops->flash_attn_head_f32 = asmie_portable_flash_attn_head_f32;

    kops->quantize_row_q8_0     = asmie_portable_quantize_row_q8_0;
    kops->quantize_row_i8       = asmie_portable_quantize_row_i8;
    kops->dequantize_row_q8_0   = asmie_portable_dequantize_row_q8_0;
    kops->dequantize_row_q4_0   = asmie_portable_dequantize_row_q4_0;
    kops->dequantize_row_tq1_58 = asmie_portable_dequantize_row_tq1_58;
    kops->lut_build_tq1_58      = asmie_portable_lut_build_tq1_58;
    kops->vec_fma_scale_f32     = asmie_portable_vec_fma_scale_f32;
#else
    kops->backend_name = "portable-c99";
    kops->active_isa   = ASMIE_ISA_PORTABLE;

    /* 2.1 Vector Dot Products */
    kops->vec_dot_f32        = asmie_portable_vec_dot_f32;
    kops->vec_dot_f16        = asmie_portable_vec_dot_f16;
    kops->vec_dot_bf16       = asmie_portable_vec_dot_bf16;
    kops->vec_dot_q8_0_q8_0  = asmie_portable_vec_dot_q8_0_q8_0;
    kops->vec_dot_q4_0_q8_0  = asmie_portable_vec_dot_q4_0_q8_0;
    kops->vec_dot_q4_1_q8_0  = asmie_portable_vec_dot_q4_1_q8_0;
    kops->vec_dot_q4_k_q8_0  = asmie_portable_vec_dot_q4_k_q8_0;
    kops->vec_dot_q6_k_q8_0  = asmie_portable_vec_dot_q6_k_q8_0;
    kops->vec_dot_q4_k_q8_k  = asmie_portable_vec_dot_q4_k_q8_k;
    kops->vec_dot_q6_k_q8_k  = asmie_portable_vec_dot_q6_k_q8_k;
    kops->vec_dot_tq1_58_lut = asmie_portable_vec_dot_tq1_58_lut;

    /* 2.2 Decode GEMV */
    kops->gemv_f32        = asmie_portable_gemv_f32;
    kops->gemv_f16        = asmie_portable_gemv_f16;
    kops->gemv_bf16       = asmie_portable_gemv_bf16;
    kops->gemv_q8_0_q8_0  = asmie_portable_gemv_q8_0_q8_0;
    kops->gemv_q4_0_q8_0  = asmie_portable_gemv_q4_0_q8_0;
    kops->gemv_q4_1_q8_0  = asmie_portable_gemv_q4_1_q8_0;
    kops->gemv_q4_k_q8_0  = asmie_portable_gemv_q4_k_q8_0;
    kops->gemv_q6_k_q8_0  = asmie_portable_gemv_q6_k_q8_0;
    kops->gemv_q4_k_q8_k  = asmie_portable_gemv_q4_k_q8_k;
    kops->gemv_q6_k_q8_k  = asmie_portable_gemv_q6_k_q8_k;
    kops->gemv_tq1_58_lut = asmie_portable_gemv_tq1_58_lut;

    /* 2.3 Fused Dual-Projection Gate+Up SwiGLU */
    kops->fused_gate_up_swiglu_f32    = asmie_portable_fused_gate_up_swiglu_f32;
    kops->fused_gate_up_swiglu_q8_0   = asmie_portable_fused_gate_up_swiglu_q8_0;
    kops->fused_gate_up_swiglu_q4_0   = asmie_portable_fused_gate_up_swiglu_q4_0;
    kops->fused_gate_up_swiglu_tq1_58 = asmie_portable_fused_gate_up_swiglu_tq1_58;

    /* 2.4 Multi-Token Prefill Tiled GEMM */
    kops->gemm_tiled_f32       = asmie_portable_gemm_tiled_f32;
    kops->gemm_tiled_q4_0_q8_0 = asmie_portable_gemm_tiled_q4_0_q8_0;
    kops->gemm_tiled_q8_0_q8_0 = asmie_portable_gemm_tiled_q8_0_q8_0;

    /* 2.5 Normalization & Fused Norm+Quant */
    kops->rmsnorm_f32        = asmie_portable_rmsnorm_f32;
    kops->rmsnorm_quant_q8_0 = asmie_portable_rmsnorm_quant_q8_0;
    kops->layernorm_f32      = asmie_portable_layernorm_f32;

    /* 2.6 Activations, Softmax, RoPE, FlashAttention & SSM */
    kops->swiglu_f32          = asmie_portable_swiglu_f32;
    kops->geglu_f32           = asmie_portable_geglu_f32;
    kops->silu_f32            = asmie_portable_silu_f32;
    kops->gelu_f32            = asmie_portable_gelu_f32;
    kops->relu2_f32           = asmie_portable_relu2_f32;
    kops->softmax_f32         = asmie_portable_softmax_f32;
    kops->rope_f32            = asmie_portable_rope_f32;
    kops->flash_attn_head_f32 = asmie_portable_flash_attn_head_f32;
    kops->ssm_scan_step_f32   = asmie_portable_ssm_scan_step_f32;

    /* 2.7 Quantization, Dequantization & T-MAC LUT Builder */
    kops->quantize_row_q8_0     = asmie_portable_quantize_row_q8_0;
    kops->quantize_row_q8_k     = asmie_portable_quantize_row_q8_k;
    kops->quantize_row_i8       = asmie_portable_quantize_row_i8;
    kops->dequantize_row_f16    = asmie_portable_dequantize_row_f16;
    kops->dequantize_row_bf16   = asmie_portable_dequantize_row_bf16;
    kops->dequantize_row_q8_0   = asmie_portable_dequantize_row_q8_0;
    kops->dequantize_row_q4_0   = asmie_portable_dequantize_row_q4_0;
    kops->dequantize_row_q4_1   = asmie_portable_dequantize_row_q4_1;
    kops->dequantize_row_q4_k   = asmie_portable_dequantize_row_q4_k;
    kops->dequantize_row_q6_k   = asmie_portable_dequantize_row_q6_k;
    kops->dequantize_row_tq1_58 = asmie_portable_dequantize_row_tq1_58;
    kops->lut_build_tq1_58      = asmie_portable_lut_build_tq1_58;
    kops->pack_tile_tq1_58      = asmie_portable_pack_tile_tq1_58;

    /* 2.8 Elementwise Ops & Assembly Spin Barrier */
    kops->vec_add_f32       = asmie_portable_vec_add_f32;
    kops->vec_fma_scale_f32 = asmie_portable_vec_fma_scale_f32;
    kops->spin_barrier_wait = asmie_portable_spin_barrier_wait;
#endif
}
