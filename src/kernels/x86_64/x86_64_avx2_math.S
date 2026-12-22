/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_avx2_math.S
 *
 * Ultra-fast x86-64 AVX2 + FMA + F16C Elementwise, Normalization, Activation,
 * RoPE, Online-Tiled FlashAttention, and Quant/Dequant microkernels:
 *
 *   - asmie_rmsnorm_f32_avx2         : Exact IEEE-754 inv_rms, weight==NULL safe, 32 floats/iter
 *   - asmie_rmsnorm_quant_q8_0_avx2  : Fused norm + Q8_0 quant (vpermq 0xD8, weight==NULL & tail safe!)
 *   - asmie_swiglu_f32_avx2          : Vectorized degree-6 Cody-Waite expf (<=2 ULP)
 *   - asmie_silu_f32_avx2            : Vectorized degree-6 Cody-Waite SiLU
 *   - asmie_softmax_f32_avx2         : Safe 3-pass AVX2 softmax with Cody-Waite expf
 *   - asmie_rope_f32_avx2            : LLaMA interleaved (vfmaddsub231ps) & NeoX split-half
 *   - asmie_flash_attn_head_f32_avx2 : Online-tiled B_c=32 FlashAttention (F32, F16, I8 KV,
 *                                      StreamingLLM sink-ring, Gemma-2 softcap, MLA d_qk!=d_v)
 *   - asmie_quantize_row_q8_0_avx2   : Dynamic Q8_0 quant with vpermq 0xD8 lane fix
 *   - asmie_dequantize_row_q4_0_avx2 : Split-half Q4_0 -> F32
 *   - asmie_dequantize_row_q8_0_avx2 : Q8_0 -> F32
 *   - asmie_dequantize_row_f16_avx2  : F16C vcvtph2ps (32 halfs/iter)
 *   - asmie_dequantize_row_bf16_avx2 : BF16 vpmovzxwd + vpslld 16 (32 bf16s/iter)
 *   - asmie_vec_add_f32_avx2         : 32 floats/iter vector add
 *   - asmie_vec_fma_scale_f32_avx2   : 32 floats/iter dst[i] += x[i] * scale
 *
 * Strict SysV AMD64 & Microsoft Win64 ABI compliance; vzeroupper on all exits.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* ----------------------------------------------------------------------------
 * Helper Macro: 8-wide Cody-Waite Degree-6 expf(x) in AVX2+FMA (<= 2 ULP)
 *   Input  : x_reg (clobbered -> reduced r)
 *   Output : out_reg = expf(x_reg)
 *   Scratch: t0_reg, t1_reg (must be distinct from x_reg and out_reg!)
 * ---------------------------------------------------------------------------- */
.macro ASMIE_AVX2_EXPF_YMM out_reg, x_reg, t0_reg, t1_reg
    vmaxps      \x_reg,  \x_reg,  ymmword ptr [rip + ASMIE_L(m_exp_lo)]
    vminps      \x_reg,  \x_reg,  ymmword ptr [rip + ASMIE_L(m_exp_hi)]
    vmovaps     \t0_reg, ymmword ptr [rip + ASMIE_L(m_exp_magic)]
    vfmadd231ps \t0_reg, \x_reg,  ymmword ptr [rip + ASMIE_L(m_exp_log2e)]
    vsubps      \t1_reg, \t0_reg, ymmword ptr [rip + ASMIE_L(m_exp_magic)]
    vpaddd      \t0_reg, \t0_reg, ymmword ptr [rip + ASMIE_L(m_exp_bias127)]
    vpslld      \t0_reg, \t0_reg, 23
    vfnmadd231ps \x_reg, \t1_reg, ymmword ptr [rip + ASMIE_L(m_exp_ln2_hi)]
    vfnmadd231ps \x_reg, \t1_reg, ymmword ptr [rip + ASMIE_L(m_exp_ln2_lo)]
    vmovaps     \out_reg, ymmword ptr [rip + ASMIE_L(m_exp_c6)]
    vfmadd213ps \out_reg, \x_reg, ymmword ptr [rip + ASMIE_L(m_exp_c5)]
    vfmadd213ps \out_reg, \x_reg, ymmword ptr [rip + ASMIE_L(m_exp_c4)]
    vfmadd213ps \out_reg, \x_reg, ymmword ptr [rip + ASMIE_L(m_exp_c3)]
    vfmadd213ps \out_reg, \x_reg, ymmword ptr [rip + ASMIE_L(m_exp_c2)]
    vfmadd213ps \out_reg, \x_reg, ymmword ptr [rip + ASMIE_L(m_exp_one)]
    vfmadd213ps \out_reg, \x_reg, ymmword ptr [rip + ASMIE_L(m_exp_one)]
    vmulps      \out_reg, \out_reg, \t0_reg
.endm

/* 4-wide / scalar XMM version of Cody-Waite Degree-6 expf(x) */
.macro ASMIE_AVX2_EXPF_XMM out_reg, x_reg, t0_reg, t1_reg
    vmaxps      \x_reg,  \x_reg,  xmmword ptr [rip + ASMIE_L(m_exp_lo)]
    vminps      \x_reg,  \x_reg,  xmmword ptr [rip + ASMIE_L(m_exp_hi)]
    vmovaps     \t0_reg, xmmword ptr [rip + ASMIE_L(m_exp_magic)]
    vfmadd231ps \t0_reg, \x_reg,  xmmword ptr [rip + ASMIE_L(m_exp_log2e)]
    vsubps      \t1_reg, \t0_reg, xmmword ptr [rip + ASMIE_L(m_exp_magic)]
    vpaddd      \t0_reg, \t0_reg, xmmword ptr [rip + ASMIE_L(m_exp_bias127)]
    vpslld      \t0_reg, \t0_reg, 23
    vfnmadd231ps \x_reg, \t1_reg, xmmword ptr [rip + ASMIE_L(m_exp_ln2_hi)]
    vfnmadd231ps \x_reg, \t1_reg, xmmword ptr [rip + ASMIE_L(m_exp_ln2_lo)]
    vmovaps     \out_reg, xmmword ptr [rip + ASMIE_L(m_exp_c6)]
    vfmadd213ps \out_reg, \x_reg, xmmword ptr [rip + ASMIE_L(m_exp_c5)]
    vfmadd213ps \out_reg, \x_reg, xmmword ptr [rip + ASMIE_L(m_exp_c4)]
    vfmadd213ps \out_reg, \x_reg, xmmword ptr [rip + ASMIE_L(m_exp_c3)]
    vfmadd213ps \out_reg, \x_reg, xmmword ptr [rip + ASMIE_L(m_exp_c2)]
    vfmadd213ps \out_reg, \x_reg, xmmword ptr [rip + ASMIE_L(m_exp_one)]
    vfmadd213ps \out_reg, \x_reg, xmmword ptr [rip + ASMIE_L(m_exp_one)]
    vmulps      \out_reg, \out_reg, \t0_reg
.endm

/* ============================================================================
 * 1. void asmie_rmsnorm_f32_avx2(float *out, const float *x, const float *w,
 *                                size_t n, float eps)
 *    4P + 1F (xmm0 = eps). In-place safe (out == x).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_f32_avx2
    ASMIE_X64_PROLOGUE_4P_1F 0, 3, 1, 0     /* xmm0..xmm8 */

    test        rcx, rcx
    jz          ASMIE_L(rms_done)

    vmovss      xmm8, xmm0, xmm0            /* save eps */
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rax, rax
    mov         r8, rcx
    and         r8, -32
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(rms_p1_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(rms_p1_32):
    vmovups     ymm4, ymmword ptr [rsi + rax +  0]
    vmovups     ymm5, ymmword ptr [rsi + rax + 32]
    vmovups     ymm6, ymmword ptr [rsi + rax + 64]
    vmovups     ymm7, ymmword ptr [rsi + rax + 96]
    vfmadd231ps ymm0, ymm4, ymm4
    vfmadd231ps ymm1, ymm5, ymm5
    vfmadd231ps ymm2, ymm6, ymm6
    vfmadd231ps ymm3, ymm7, ymm7
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(rms_p1_32)

    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2

ASMIE_L(rms_p1_rem8):
    mov         r9, rcx
    and         r9, -8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(rms_p1_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(rms_p1_8):
    vmovups     ymm4, ymmword ptr [rsi + rax]
    vfmadd231ps ymm0, ymm4, ymm4
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(rms_p1_8)

ASMIE_L(rms_p1_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    mov         r10, rcx
    shl         r10, 2                      /* n * 4 */
    cmp         rax, r10
    jae         ASMIE_L(rms_inv)

ASMIE_L(rms_p1_tail):
    vmovss      xmm4, dword ptr [rsi + rax]
    vfmadd231ss xmm0, xmm4, xmm4
    add         rax, 4
    cmp         rax, r10
    jb          ASMIE_L(rms_p1_tail)

ASMIE_L(rms_inv):
    /* mean_sq = ss / (float)n + eps */
    vcvtsi2ss   xmm1, xmm1, rcx
    vdivss      xmm0, xmm0, xmm1
    vaddss      xmm0, xmm0, xmm8            /* mean_sq */

    /* Exact IEEE-754 inv_rms = (mean_sq > 0) ? (1.0f / sqrtf(mean_sq)) : 0.0f
     * Safe on x==0 && eps==0, +Inf (1/+Inf = 0), subnormals, and NaN! */
    vxorps      xmm2, xmm2, xmm2
    vucomiss    xmm0, xmm2
    jp          ASMIE_L(rms_sqrt)           /* preserve NaN */
    jbe         ASMIE_L(rms_zero_inv)       /* <= 0.0f -> 0.0f */
ASMIE_L(rms_sqrt):
    vsqrtss     xmm0, xmm0, xmm0
    vmovss      xmm1, dword ptr [rip + ASMIE_L(m_exp_one)]
    vdivss      xmm1, xmm1, xmm0
    jmp         ASMIE_L(rms_bcast)
ASMIE_L(rms_zero_inv):
    vxorps      xmm1, xmm1, xmm1
ASMIE_L(rms_bcast):
    vbroadcastss ymm1, xmm1

    /* Pass 2: out[i] = x[i] * inv_rms * (w ? w[i] : 1.0f) */
    xor         rax, rax
    test        rdx, rdx
    jz          ASMIE_L(rms_p2_nw_start)

    test        r8, r8
    jz          ASMIE_L(rms_p2_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(rms_p2_32):
    vmulps      ymm4, ymm1, ymmword ptr [rsi + rax +  0]
    vmulps      ymm5, ymm1, ymmword ptr [rsi + rax + 32]
    vmulps      ymm6, ymm1, ymmword ptr [rsi + rax + 64]
    vmulps      ymm7, ymm1, ymmword ptr [rsi + rax + 96]
    vmulps      ymm4, ymm4, ymmword ptr [rdx + rax +  0]
    vmulps      ymm5, ymm5, ymmword ptr [rdx + rax + 32]
    vmulps      ymm6, ymm6, ymmword ptr [rdx + rax + 64]
    vmulps      ymm7, ymm7, ymmword ptr [rdx + rax + 96]
    vmovups     ymmword ptr [rdi + rax +  0], ymm4
    vmovups     ymmword ptr [rdi + rax + 32], ymm5
    vmovups     ymmword ptr [rdi + rax + 64], ymm6
    vmovups     ymmword ptr [rdi + rax + 96], ymm7
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(rms_p2_32)

ASMIE_L(rms_p2_rem8):
    cmp         rax, r9
    jae         ASMIE_L(rms_p2_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(rms_p2_8):
    vmulps      ymm4, ymm1, ymmword ptr [rsi + rax]
    vmulps      ymm4, ymm4, ymmword ptr [rdx + rax]
    vmovups     ymmword ptr [rdi + rax], ymm4
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(rms_p2_8)

ASMIE_L(rms_p2_tail_chk):
    cmp         rax, r10
    jae         ASMIE_L(rms_done)

ASMIE_L(rms_p2_tail):
    vmulss      xmm4, xmm1, dword ptr [rsi + rax]
    vmulss      xmm4, xmm4, dword ptr [rdx + rax]
    vmovss      dword ptr [rdi + rax], xmm4
    add         rax, 4
    cmp         rax, r10
    jb          ASMIE_L(rms_p2_tail)
    jmp         ASMIE_L(rms_done)

    /* Unit-weight path when weight == NULL */
ASMIE_L(rms_p2_nw_start):
    test        r8, r8
    jz          ASMIE_L(rms_p2_nw_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(rms_p2_nw_32):
    vmulps      ymm4, ymm1, ymmword ptr [rsi + rax +  0]
    vmulps      ymm5, ymm1, ymmword ptr [rsi + rax + 32]
    vmulps      ymm6, ymm1, ymmword ptr [rsi + rax + 64]
    vmulps      ymm7, ymm1, ymmword ptr [rsi + rax + 96]
    vmovups     ymmword ptr [rdi + rax +  0], ymm4
    vmovups     ymmword ptr [rdi + rax + 32], ymm5
    vmovups     ymmword ptr [rdi + rax + 64], ymm6
    vmovups     ymmword ptr [rdi + rax + 96], ymm7
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(rms_p2_nw_32)

ASMIE_L(rms_p2_nw_rem8):
    cmp         rax, r9
    jae         ASMIE_L(rms_p2_nw_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(rms_p2_nw_8):
    vmulps      ymm4, ymm1, ymmword ptr [rsi + rax]
    vmovups     ymmword ptr [rdi + rax], ymm4
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(rms_p2_nw_8)

ASMIE_L(rms_p2_nw_tail_chk):
    cmp         rax, r10
    jae         ASMIE_L(rms_done)

ASMIE_L(rms_p2_nw_tail):
    vmulss      xmm4, xmm1, dword ptr [rsi + rax]
    vmovss      dword ptr [rdi + rax], xmm4
    add         rax, 4
    cmp         rax, r10
    jb          ASMIE_L(rms_p2_nw_tail)

ASMIE_L(rms_done):
    ASMIE_X64_EPILOGUE 0, 3, 1, 0
ASMIE_FUNC_END asmie_rmsnorm_f32_avx2

/* ============================================================================
 * 2. void asmie_rmsnorm_quant_q8_0_avx2(void *out_q8, const float *x,
 *                                       const float *w, size_t n, float eps)
 *    Fused RMSNorm + dynamic Q8_0 quantization (zero intermediate F32 writes!)
 *    with exact AVX2 vpackssdw/vpacksswb + vpermq 0xD8 lane-order fix.
 *    Handles arbitrary n (zero-padded final block on n % 32 != 0) & w == NULL!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_quant_q8_0_avx2
    ASMIE_X64_PROLOGUE_4P_1F 0, 6, 1, 0     /* xmm0..xmm11 */

    test        rcx, rcx
    jz          ASMIE_L(rmsq_done)

    vmovss      xmm11, xmm0, xmm0           /* save eps */
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    /* Pass 1: sum of squares over all n floats (32-wide + 8-wide + scalar tail) */
    xor         rax, rax
    mov         r8, rcx
    and         r8, -32
    shl         r8, 2                       /* (n & ~31) * 4 */
    test        r8, r8
    jz          ASMIE_L(rmsq_p1_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(rmsq_p1):
    vmovups     ymm4, ymmword ptr [rsi + rax +  0]
    vmovups     ymm5, ymmword ptr [rsi + rax + 32]
    vmovups     ymm6, ymmword ptr [rsi + rax + 64]
    vmovups     ymm7, ymmword ptr [rsi + rax + 96]
    vfmadd231ps ymm0, ymm4, ymm4
    vfmadd231ps ymm1, ymm5, ymm5
    vfmadd231ps ymm2, ymm6, ymm6
    vfmadd231ps ymm3, ymm7, ymm7
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(rmsq_p1)

    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2

ASMIE_L(rmsq_p1_rem8):
    mov         r9, rcx
    and         r9, -8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(rmsq_p1_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(rmsq_p1_8):
    vmovups     ymm4, ymmword ptr [rsi + rax]
    vfmadd231ps ymm0, ymm4, ymm4
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(rmsq_p1_8)

ASMIE_L(rmsq_p1_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    mov         r10, rcx
    shl         r10, 2                      /* n * 4 */
    cmp         rax, r10
    jae         ASMIE_L(rmsq_inv)

ASMIE_L(rmsq_p1_tail):
    vmovss      xmm4, dword ptr [rsi + rax]
    vfmadd231ss xmm0, xmm4, xmm4
    add         rax, 4
    cmp         rax, r10
    jb          ASMIE_L(rmsq_p1_tail)

ASMIE_L(rmsq_inv):
    /* Exact IEEE-754 inv_rms = (mean_sq > 0) ? (1.0f / sqrtf(mean_sq)) : 0.0f */
    vcvtsi2ss   xmm1, xmm1, rcx
    vdivss      xmm0, xmm0, xmm1
    vaddss      xmm0, xmm0, xmm11
    vxorps      xmm2, xmm2, xmm2
    vucomiss    xmm0, xmm2
    jp          ASMIE_L(rmsq_sqrt)          /* preserve NaN */
    jbe         ASMIE_L(rmsq_zero_inv)
ASMIE_L(rmsq_sqrt):
    vsqrtss     xmm0, xmm0, xmm0
    vmovss      xmm1, dword ptr [rip + ASMIE_L(m_exp_one)]
    vdivss      xmm1, xmm1, xmm0
    jmp         ASMIE_L(rmsq_bcast)
ASMIE_L(rmsq_zero_inv):
    vxorps      xmm1, xmm1, xmm1
ASMIE_L(rmsq_bcast):
    vbroadcastss ymm7, xmm1                 /* ymm7 = inv_rms */

    vmovdqa     ymm8,  ymmword ptr [rip + ASMIE_L(m_abs_mask)]
    vmovaps     ymm9,  ymmword ptr [rip + ASMIE_L(m_f127)]
    vmovaps     ymm10, ymmword ptr [rip + ASMIE_L(m_neg_f127)]

    mov         r8,  rcx
    shr         r8,  5                      /* full 32-elem blocks */
    mov         r11, rcx
    and         r11, 31                     /* tail elems (0..31) */
    test        r8,  r8
    jz          ASMIE_L(rmsq_tail_chk)

    test        rdx, rdx
    jz          ASMIE_L(rmsq_blk_nw)

    /* Pass 2a: full 32-elem blocks WITH weight */
ASMIE_ALIGN_LOOP
ASMIE_L(rmsq_blk):
    vmulps      ymm0, ymm7, ymmword ptr [rsi +  0]
    vmulps      ymm1, ymm7, ymmword ptr [rsi + 32]
    vmulps      ymm2, ymm7, ymmword ptr [rsi + 64]
    vmulps      ymm3, ymm7, ymmword ptr [rsi + 96]
    vmulps      ymm0, ymm0, ymmword ptr [rdx +  0]
    vmulps      ymm1, ymm1, ymmword ptr [rdx + 32]
    vmulps      ymm2, ymm2, ymmword ptr [rdx + 64]
    vmulps      ymm3, ymm3, ymmword ptr [rdx + 96]

    /* Block absmax */
    vandps      ymm4, ymm0, ymm8
    vandps      ymm5, ymm1, ymm8
    vmaxps      ymm4, ymm4, ymm5
    vandps      ymm5, ymm2, ymm8
    vandps      ymm6, ymm3, ymm8
    vmaxps      ymm5, ymm5, ymm6
    vmaxps      ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0x4E
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0xB1
    vmaxps      xmm4, xmm4, xmm5            /* xmm4[0] = absmax */

    /* d = absmax / 127.0f -> FP16 store */
    vdivss      xmm5, xmm4, xmm9
    vcvtps2ph   xmm5, xmm5, 0
    vmovd       eax,  xmm5
    mov         word ptr [rdi + ASMIE_OFF_Q8_0_D], ax

    /* id = (absmax > 0) ? (127.0f / absmax) : 0.0f */
    vxorps      xmm6, xmm6, xmm6
    vucomiss    xmm4, xmm6
    jbe         ASMIE_L(rmsq_zero_id)
    vdivss      xmm6, xmm9, xmm4
ASMIE_L(rmsq_zero_id):
    vbroadcastss ymm6, xmm6

    /* Scale, clamp [-127, +127], round to i32, pack to i8 with vpermq 0xD8! */
    vmulps      ymm0, ymm0, ymm6
    vmulps      ymm1, ymm1, ymm6
    vmulps      ymm2, ymm2, ymm6
    vmulps      ymm3, ymm3, ymm6
    vmaxps      ymm0, ymm0, ymm10
    vminps      ymm0, ymm0, ymm9
    vmaxps      ymm1, ymm1, ymm10
    vminps      ymm1, ymm1, ymm9
    vmaxps      ymm2, ymm2, ymm10
    vminps      ymm2, ymm2, ymm9
    vmaxps      ymm3, ymm3, ymm10
    vminps      ymm3, ymm3, ymm9

    vcvtps2dq   ymm0, ymm0
    vcvtps2dq   ymm1, ymm1
    vcvtps2dq   ymm2, ymm2
    vcvtps2dq   ymm3, ymm3

    vpackssdw   ymm0, ymm0, ymm1
    vpermq      ymm0, ymm0, 0xD8
    vpackssdw   ymm2, ymm2, ymm3
    vpermq      ymm2, ymm2, 0xD8
    vpacksswb   ymm0, ymm0, ymm2
    vpermq      ymm0, ymm0, 0xD8
    vmovdqu     ymmword ptr [rdi + ASMIE_OFF_Q8_0_QS], ymm0

    add         rsi, 128
    add         rdx, 128
    add         rdi, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r8
    jnz         ASMIE_L(rmsq_blk)
    jmp         ASMIE_L(rmsq_tail_chk)

    /* Pass 2b: full 32-elem blocks WITHOUT weight (weight == NULL) */
ASMIE_ALIGN_LOOP
ASMIE_L(rmsq_blk_nw):
    vmulps      ymm0, ymm7, ymmword ptr [rsi +  0]
    vmulps      ymm1, ymm7, ymmword ptr [rsi + 32]
    vmulps      ymm2, ymm7, ymmword ptr [rsi + 64]
    vmulps      ymm3, ymm7, ymmword ptr [rsi + 96]

    vandps      ymm4, ymm0, ymm8
    vandps      ymm5, ymm1, ymm8
    vmaxps      ymm4, ymm4, ymm5
    vandps      ymm5, ymm2, ymm8
    vandps      ymm6, ymm3, ymm8
    vmaxps      ymm5, ymm5, ymm6
    vmaxps      ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0x4E
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0xB1
    vmaxps      xmm4, xmm4, xmm5

    vdivss      xmm5, xmm4, xmm9
    vcvtps2ph   xmm5, xmm5, 0
    vmovd       eax,  xmm5
    mov         word ptr [rdi + ASMIE_OFF_Q8_0_D], ax

    vxorps      xmm6, xmm6, xmm6
    vucomiss    xmm4, xmm6
    jbe         ASMIE_L(rmsq_nw_zero_id)
    vdivss      xmm6, xmm9, xmm4
ASMIE_L(rmsq_nw_zero_id):
    vbroadcastss ymm6, xmm6

    vmulps      ymm0, ymm0, ymm6
    vmulps      ymm1, ymm1, ymm6
    vmulps      ymm2, ymm2, ymm6
    vmulps      ymm3, ymm3, ymm6
    vmaxps      ymm0, ymm0, ymm10
    vminps      ymm0, ymm0, ymm9
    vmaxps      ymm1, ymm1, ymm10
    vminps      ymm1, ymm1, ymm9
    vmaxps      ymm2, ymm2, ymm10
    vminps      ymm2, ymm2, ymm9
    vmaxps      ymm3, ymm3, ymm10
    vminps      ymm3, ymm3, ymm9

    vcvtps2dq   ymm0, ymm0
    vcvtps2dq   ymm1, ymm1
    vcvtps2dq   ymm2, ymm2
    vcvtps2dq   ymm3, ymm3

    vpackssdw   ymm0, ymm0, ymm1
    vpermq      ymm0, ymm0, 0xD8
    vpackssdw   ymm2, ymm2, ymm3
    vpermq      ymm2, ymm2, 0xD8
    vpacksswb   ymm0, ymm0, ymm2
    vpermq      ymm0, ymm0, 0xD8
    vmovdqu     ymmword ptr [rdi + ASMIE_OFF_Q8_0_QS], ymm0

    add         rsi, 128
    add         rdi, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r8
    jnz         ASMIE_L(rmsq_blk_nw)

    /* Pass 2c: Zero-padded final Q8_0 tail block for non-multiple-of-32 n */
ASMIE_L(rmsq_tail_chk):
    test        r11, r11
    jz          ASMIE_L(rmsq_done)

    vxorps      xmm4, xmm4, xmm4            /* absmax */
    xor         rax, rax
ASMIE_L(rmsq_t_max):
    vmulss      xmm0, xmm7, dword ptr [rsi + rax*4]
    test        rdx, rdx
    jz          ASMIE_L(rmsq_t_max_nw)
    vmulss      xmm0, xmm0, dword ptr [rdx + rax*4]
ASMIE_L(rmsq_t_max_nw):
    vandps      xmm0, xmm0, xmm8
    vmaxss      xmm4, xmm4, xmm0
    inc         rax
    cmp         rax, r11
    jb          ASMIE_L(rmsq_t_max)

    vdivss      xmm5, xmm4, xmm9
    vcvtps2ph   xmm5, xmm5, 0
    vmovd       eax,  xmm5
    mov         word ptr [rdi + ASMIE_OFF_Q8_0_D], ax

    vxorps      xmm6, xmm6, xmm6
    vucomiss    xmm4, xmm6
    jbe         ASMIE_L(rmsq_t_zid)
    vdivss      xmm6, xmm9, xmm4
ASMIE_L(rmsq_t_zid):
    xor         rax, rax
ASMIE_L(rmsq_t_q):
    vmulss      xmm0, xmm7, dword ptr [rsi + rax*4]
    test        rdx, rdx
    jz          ASMIE_L(rmsq_t_q_nw)
    vmulss      xmm0, xmm0, dword ptr [rdx + rax*4]
ASMIE_L(rmsq_t_q_nw):
    vmulss      xmm0, xmm0, xmm6
    vmaxss      xmm0, xmm0, xmm10
    vminss      xmm0, xmm0, xmm9
    vcvtss2si   r9d, xmm0
    mov         byte ptr [rdi + ASMIE_OFF_Q8_0_QS + rax], r9b
    inc         rax
    cmp         rax, r11
    jb          ASMIE_L(rmsq_t_q)

ASMIE_L(rmsq_t_zpad):
    cmp         rax, 32
    jae         ASMIE_L(rmsq_done)
    mov         byte ptr [rdi + ASMIE_OFF_Q8_0_QS + rax], 0
    inc         rax
    jmp         ASMIE_L(rmsq_t_zpad)

ASMIE_L(rmsq_done):
    ASMIE_X64_EPILOGUE 0, 6, 1, 0
ASMIE_FUNC_END asmie_rmsnorm_quant_q8_0_avx2

/* ============================================================================
 * 3. void asmie_swiglu_f32_avx2(float *out, const float *gate, const float *up, size_t n)
 *    out[i] = (gate[i] * up[i]) / (1.0f + expf(-gate[i]))  (in-place safe!)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_swiglu_f32_avx2
    ASMIE_X64_PROLOGUE 4, 0, 2, 1, 0        /* xmm0..xmm7 */

    xor         rax, rax
    mov         r8, rcx
    and         r8, -8
    shl         r8, 2
    vmovdqa     ymm6, ymmword ptr [rip + ASMIE_L(m_signbit)]
    vmovaps     ymm7, ymmword ptr [rip + ASMIE_L(m_exp_one)]

    test        r8, r8
    jz          ASMIE_L(swiglu_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(swiglu_8):
    vmovups     ymm0, ymmword ptr [rsi + rax]       /* g */
    vmovups     ymm1, ymmword ptr [rdx + rax]       /* u */
    vxorps      ymm2, ymm0, ymm6                    /* -g */
    ASMIE_AVX2_EXPF_YMM ymm3, ymm2, ymm4, ymm5      /* exp(-g) */
    vaddps      ymm3, ymm3, ymm7                    /* 1 + exp(-g) */
    vmulps      ymm0, ymm0, ymm1                    /* g * u */
    vdivps      ymm0, ymm0, ymm3
    vmovups     ymmword ptr [rdi + rax], ymm0
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(swiglu_8)

ASMIE_L(swiglu_tail_chk):
    shl         rcx, 2
    cmp         rax, rcx
    jae         ASMIE_L(swiglu_done)

ASMIE_L(swiglu_tail):
    vmovss      xmm0, dword ptr [rsi + rax]
    vmovss      xmm1, dword ptr [rdx + rax]
    vxorps      xmm2, xmm0, xmm6
    ASMIE_AVX2_EXPF_XMM xmm3, xmm2, xmm4, xmm5
    vaddss      xmm3, xmm3, xmm7
    vmulss      xmm0, xmm0, xmm1
    vdivss      xmm0, xmm0, xmm3
    vmovss      dword ptr [rdi + rax], xmm0
    add         rax, 4
    cmp         rax, rcx
    jb          ASMIE_L(swiglu_tail)

ASMIE_L(swiglu_done):
    ASMIE_X64_EPILOGUE 0, 2, 1, 0
ASMIE_FUNC_END asmie_swiglu_f32_avx2

/* ============================================================================
 * 4. void asmie_silu_f32_avx2(float *out, const float *x, size_t n)
 *    out[i] = x[i] / (1.0f + expf(-x[i]))  (in-place safe!)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_silu_f32_avx2
    ASMIE_X64_PROLOGUE 3, 0, 2, 1, 0        /* xmm0..xmm7 */

    xor         rax, rax
    mov         r8, rdx
    and         r8, -8
    shl         r8, 2
    vmovdqa     ymm6, ymmword ptr [rip + ASMIE_L(m_signbit)]
    vmovaps     ymm7, ymmword ptr [rip + ASMIE_L(m_exp_one)]

    test        r8, r8
    jz          ASMIE_L(silu_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(silu_8):
    vmovups     ymm0, ymmword ptr [rsi + rax]
    vxorps      ymm2, ymm0, ymm6
    ASMIE_AVX2_EXPF_YMM ymm3, ymm2, ymm4, ymm5
    vaddps      ymm3, ymm3, ymm7
    vdivps      ymm0, ymm0, ymm3
    vmovups     ymmword ptr [rdi + rax], ymm0
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(silu_8)

ASMIE_L(silu_tail_chk):
    shl         rdx, 2
    cmp         rax, rdx
    jae         ASMIE_L(silu_done)

ASMIE_L(silu_tail):
    vmovss      xmm0, dword ptr [rsi + rax]
    vxorps      xmm2, xmm0, xmm6
    ASMIE_AVX2_EXPF_XMM xmm3, xmm2, xmm4, xmm5
    vaddss      xmm3, xmm3, xmm7
    vdivss      xmm0, xmm0, xmm3
    vmovss      dword ptr [rdi + rax], xmm0
    add         rax, 4
    cmp         rax, rdx
    jb          ASMIE_L(silu_tail)

ASMIE_L(silu_done):
    ASMIE_X64_EPILOGUE 0, 2, 1, 0
ASMIE_FUNC_END asmie_silu_f32_avx2

/* ============================================================================
 * 5. void asmie_softmax_f32_avx2(float *out, const float *x, size_t n)
 *    Safe 3-pass AVX2 softmax with degree-6 Cody-Waite expf (in-place safe!).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_softmax_f32_avx2
    ASMIE_X64_PROLOGUE 3, 0, 3, 1, 0        /* xmm0..xmm8 */

    test        rdx, rdx
    jz          ASMIE_L(sm_done)

    /* ---- Pass 1: max(x[0..n-1]) ---- */
    vbroadcastss ymm0, dword ptr [rsi]      /* seed with x[0] -> exact even for -FLT_MAX! */
    vmovaps     ymm1, ymm0
    vmovaps     ymm2, ymm0
    vmovaps     ymm3, ymm0

    xor         rax, rax
    mov         r8, rdx
    and         r8, -32
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(sm_max_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(sm_max_32):
    vmaxps      ymm0, ymm0, ymmword ptr [rsi + rax +  0]
    vmaxps      ymm1, ymm1, ymmword ptr [rsi + rax + 32]
    vmaxps      ymm2, ymm2, ymmword ptr [rsi + rax + 64]
    vmaxps      ymm3, ymm3, ymmword ptr [rsi + rax + 96]
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(sm_max_32)

    vmaxps      ymm0, ymm0, ymm1
    vmaxps      ymm2, ymm2, ymm3
    vmaxps      ymm0, ymm0, ymm2

ASMIE_L(sm_max_rem8):
    mov         r9, rdx
    and         r9, -8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(sm_max_hred)

ASMIE_ALIGN_LOOP
ASMIE_L(sm_max_8):
    vmaxps      ymm0, ymm0, ymmword ptr [rsi + rax]
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(sm_max_8)

ASMIE_L(sm_max_hred):
    vextractf128 xmm1, ymm0, 1
    vmaxps      xmm0, xmm0, xmm1
    vshufps     xmm1, xmm0, xmm0, 0x4E
    vmaxps      xmm0, xmm0, xmm1
    vshufps     xmm1, xmm0, xmm0, 0xB1
    vmaxps      xmm0, xmm0, xmm1

    mov         r10, rdx
    shl         r10, 2                      /* n * 4 */
    cmp         rax, r10
    jae         ASMIE_L(sm_p2_start)

ASMIE_L(sm_max_tail):
    vmaxss      xmm0, xmm0, dword ptr [rsi + rax]
    add         rax, 4
    cmp         rax, r10
    jb          ASMIE_L(sm_max_tail)

ASMIE_L(sm_p2_start):
    /* ---- Pass 2: out[i] = expf(x[i] - max), sum += out[i] ---- */
    vbroadcastss ymm8, xmm0                 /* ymm8 = m_max */
    vxorps      ymm7, ymm7, ymm7            /* sum acc */
    xor         rax, rax
    cmp         rax, r9
    jae         ASMIE_L(sm_p2_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(sm_p2_8):
    vmovups     ymm1, ymmword ptr [rsi + rax]
    vsubps      ymm1, ymm1, ymm8
    ASMIE_AVX2_EXPF_YMM ymm2, ymm1, ymm3, ymm4
    vmovups     ymmword ptr [rdi + rax], ymm2
    vaddps      ymm7, ymm7, ymm2
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(sm_p2_8)

ASMIE_L(sm_p2_hsum):
    vextractf128 xmm1, ymm7, 1
    vaddps      xmm7, xmm7, xmm1
    vhaddps     xmm7, xmm7, xmm7
    vhaddps     xmm7, xmm7, xmm7

    cmp         rax, r10
    jae         ASMIE_L(sm_p3_start)

ASMIE_L(sm_p2_tail):
    vmovss      xmm1, dword ptr [rsi + rax]
    vsubss      xmm1, xmm1, xmm8
    ASMIE_AVX2_EXPF_XMM xmm2, xmm1, xmm3, xmm4
    vmovss      dword ptr [rdi + rax], xmm2
    vaddss      xmm7, xmm7, xmm2
    add         rax, 4
    cmp         rax, r10
    jb          ASMIE_L(sm_p2_tail)

ASMIE_L(sm_p3_start):
    /* ---- Pass 3: out[i] *= (sum > 0) ? (1.0f / sum) : 0.0f ---- */
    vxorps      xmm0, xmm0, xmm0
    vucomiss    xmm7, xmm0
    jp          ASMIE_L(sm_p3_div)          /* preserve NaN */
    jbe         ASMIE_L(sm_p3_bcast)        /* sum <= 0.0f -> inv_sum = 0.0f */
ASMIE_L(sm_p3_div):
    vmovss      xmm0, dword ptr [rip + ASMIE_L(m_exp_one)]
    vdivss      xmm0, xmm0, xmm7
ASMIE_L(sm_p3_bcast):
    vbroadcastss ymm0, xmm0

    xor         rax, rax
    test        r8, r8
    jz          ASMIE_L(sm_p3_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(sm_p3_32):
    vmulps      ymm1, ymm0, ymmword ptr [rdi + rax +  0]
    vmulps      ymm2, ymm0, ymmword ptr [rdi + rax + 32]
    vmulps      ymm3, ymm0, ymmword ptr [rdi + rax + 64]
    vmulps      ymm4, ymm0, ymmword ptr [rdi + rax + 96]
    vmovups     ymmword ptr [rdi + rax +  0], ymm1
    vmovups     ymmword ptr [rdi + rax + 32], ymm2
    vmovups     ymmword ptr [rdi + rax + 64], ymm3
    vmovups     ymmword ptr [rdi + rax + 96], ymm4
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(sm_p3_32)

ASMIE_L(sm_p3_rem8):
    cmp         rax, r9
    jae         ASMIE_L(sm_p3_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(sm_p3_8):
    vmulps      ymm1, ymm0, ymmword ptr [rdi + rax]
    vmovups     ymmword ptr [rdi + rax], ymm1
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(sm_p3_8)

ASMIE_L(sm_p3_tail_chk):
    cmp         rax, r10
    jae         ASMIE_L(sm_done)

ASMIE_L(sm_p3_tail):
    vmulss      xmm1, xmm0, dword ptr [rdi + rax]
    vmovss      dword ptr [rdi + rax], xmm1
    add         rax, 4
    cmp         rax, r10
    jb          ASMIE_L(sm_p3_tail)

ASMIE_L(sm_done):
    ASMIE_X64_EPILOGUE 0, 3, 1, 0
ASMIE_FUNC_END asmie_softmax_f32_avx2

/* ============================================================================
 * 6. void asmie_rope_f32_avx2(float *x, const asmie_rope_params_t *p)
 *    Supports BOTH LLaMA interleaved (mode==0, vfmaddsub231ps) AND
 *    NeoX split-half (mode==1) when cos_row & sin_row are non-NULL.
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rope_f32_avx2
    ASMIE_X64_PROLOGUE 2, 2, 1, 1, 0        /* rbx, rbp; xmm0..xmm6 */

    test        rdi, rdi
    jz          ASMIE_L(rope_done)
    test        rsi, rsi
    jz          ASMIE_L(rope_done)

    mov         rdx, qword ptr [rsi + ASMIE_OFF_ROPE_COS_ROW]
    mov         rcx, qword ptr [rsi + ASMIE_OFF_ROPE_SIN_ROW]
    test        rdx, rdx
    jz          ASMIE_L(rope_done)
    test        rcx, rcx
    jz          ASMIE_L(rope_done)

    mov         r8d, dword ptr [rsi + ASMIE_OFF_ROPE_N_HEADS]
    test        r8d, r8d
    jz          ASMIE_L(rope_done)

    mov         eax, dword ptr [rsi + ASMIE_OFF_ROPE_HEAD_DIM]
    mov         r9d, dword ptr [rsi + ASMIE_OFF_ROPE_ROT_DIM]
    test        r9d, r9d
    cmovz       r9d, eax                    /* rot_dim == 0 -> default head_dim */
    shr         r9d, 1                      /* half = rot_dim / 2 (number of pairs) */
    test        r9d, r9d
    jz          ASMIE_L(rope_done)

    mov         r10d, dword ptr [rsi + ASMIE_OFF_ROPE_HEAD_STRIDE]
    test        r10d, r10d
    cmovz       r10d, eax                   /* head_stride == 0 -> default head_dim */
    shl         r10, 2                      /* head_stride_bytes */
    mov         r11d, dword ptr [rsi + ASMIE_OFF_ROPE_MODE]

    cmp         r11d, ASMIE_ROPE_MODE_NEOX
    je          ASMIE_L(rope_neox)

    /* ---- Mode 0: LLaMA interleaved pairs (x[2i], x[2i+1]) ---- */
    mov         rbx, r9
    and         rbx, -4                     /* pairs4 = half & ~3 */
    shl         rbx, 2                      /* cos/sin byte limit for 4-pair loop */
    mov         rbp, r9
    shl         rbp, 2                      /* total cos/sin bytes = half * 4 */

ASMIE_ALIGN_LOOP
ASMIE_L(rope_llama_head):
    xor         rax, rax                    /* pair byte offset in cos/sin (step 16 = 4 pairs) */
    test        rbx, rbx
    jz          ASMIE_L(rope_llama_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(rope_llama_4):
    /* Duplicate 4 cos/sin floats: [c0,c1,c2,c3] -> [c0,c0,c1,c1 | c2,c2,c3,c3] */
    vmovups     xmm2, xmmword ptr [rdx + rax]
    vunpcklps   xmm4, xmm2, xmm2
    vunpckhps   xmm5, xmm2, xmm2
    vinsertf128 ymm2, ymm4, xmm5, 1         /* ymm2 = duplicated cos */

    vmovups     xmm3, xmmword ptr [rcx + rax]
    vunpcklps   xmm4, xmm3, xmm3
    vunpckhps   xmm5, xmm3, xmm3
    vinsertf128 ymm3, ymm4, xmm5, 1         /* ymm3 = duplicated sin */

    vmovups     ymm0, ymmword ptr [rdi + rax*2] /* [x0, x1, x2, x3, x4, x5, x6, x7] */
    vpermilps   ymm1, ymm0, 0xB1                /* [x1, x0, x3, x2, x5, x4, x7, x6] */
    vmulps      ymm4, ymm1, ymm3                /* [x1*s, x0*s, ...] */
    vfmaddsub231ps ymm4, ymm0, ymm2             /* even: x0*c - x1*s; odd: x1*c + x0*s */
    vmovups     ymmword ptr [rdi + rax*2], ymm4

    add         rax, 16
    cmp         rax, rbx
    jb          ASMIE_L(rope_llama_4)

ASMIE_L(rope_llama_tail_chk):
    cmp         rax, rbp
    jae         ASMIE_L(rope_llama_next)

ASMIE_L(rope_llama_tail):
    vmovss      xmm0, dword ptr [rdi + rax*2 + 0] /* x0 */
    vmovss      xmm1, dword ptr [rdi + rax*2 + 4] /* x1 */
    vmovss      xmm2, dword ptr [rdx + rax]       /* c */
    vmovss      xmm3, dword ptr [rcx + rax]       /* s */
    vmulss      xmm4, xmm0, xmm2
    vfnmadd231ss xmm4, xmm1, xmm3                 /* x0*c - x1*s */
    vmulss      xmm5, xmm0, xmm3
    vfmadd231ss xmm5, xmm1, xmm2                  /* x0*s + x1*c */
    vmovss      dword ptr [rdi + rax*2 + 0], xmm4
    vmovss      dword ptr [rdi + rax*2 + 4], xmm5
    add         rax, 4
    cmp         rax, rbp
    jb          ASMIE_L(rope_llama_tail)

ASMIE_L(rope_llama_next):
    add         rdi, r10
    dec         r8d
    jnz         ASMIE_L(rope_llama_head)
    jmp         ASMIE_L(rope_done)

    /* ---- Mode 1: NeoX split-half pairs (x[i], x[i + half]) ---- */
ASMIE_L(rope_neox):
    mov         rbx, r9
    and         rbx, -8                     /* pairs8 = half & ~7 */
    shl         rbx, 2                      /* byte limit for 8-pair loop */
    mov         rbp, r9
    shl         rbp, 2                      /* half_bytes = half * 4 */

ASMIE_ALIGN_LOOP
ASMIE_L(rope_neox_head):
    lea         r11, [rdi + rbp]            /* x + half */
    xor         rax, rax
    test        rbx, rbx
    jz          ASMIE_L(rope_neox_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(rope_neox_8):
    vmovups     ymm0, ymmword ptr [rdi + rax]
    vmovups     ymm1, ymmword ptr [r11 + rax]
    vmovups     ymm2, ymmword ptr [rdx + rax]
    vmovups     ymm3, ymmword ptr [rcx + rax]
    vmulps      ymm4, ymm0, ymm2
    vfnmadd231ps ymm4, ymm1, ymm3           /* x0*c - x1*s */
    vmulps      ymm5, ymm0, ymm3
    vfmadd231ps ymm5, ymm1, ymm2            /* x0*s + x1*c */
    vmovups     ymmword ptr [rdi + rax], ymm4
    vmovups     ymmword ptr [r11 + rax], ymm5
    add         rax, 32
    cmp         rax, rbx
    jb          ASMIE_L(rope_neox_8)

ASMIE_L(rope_neox_tail_chk):
    cmp         rax, rbp
    jae         ASMIE_L(rope_neox_next)

ASMIE_L(rope_neox_tail):
    vmovss      xmm0, dword ptr [rdi + rax]
    vmovss      xmm1, dword ptr [r11 + rax]
    vmovss      xmm2, dword ptr [rdx + rax]
    vmovss      xmm3, dword ptr [rcx + rax]
    vmulss      xmm4, xmm0, xmm2
    vfnmadd231ss xmm4, xmm1, xmm3
    vmulss      xmm5, xmm0, xmm3
    vfmadd231ss xmm5, xmm1, xmm2
    vmovss      dword ptr [rdi + rax], xmm4
    vmovss      dword ptr [r11 + rax], xmm5
    add         rax, 4
    cmp         rax, rbp
    jb          ASMIE_L(rope_neox_tail)

ASMIE_L(rope_neox_next):
    add         rdi, r10
    dec         r8d
    jnz         ASMIE_L(rope_neox_head)

ASMIE_L(rope_done):
    ASMIE_X64_EPILOGUE 2, 1, 1, 0
ASMIE_FUNC_END asmie_rope_f32_avx2

/* ============================================================================
 * 7. void asmie_flash_attn_head_f32_avx2(float *out, const float *q,
 *                                        const asmie_attn_params_t *p)
 *    Ultra-fast Online-Tiled (B_c = 32) Register-Resident AVX2+FMA FlashAttention:
 *      - Stage 1: 4-token simultaneous K-dot for I8 & F32 (loads q ONCE per 4
 *                 KV tokens, 4-way vhaddps reduction, zero dtype/ring/softcap
 *                 branches in inner loop!)
 *      - Stage 2: 4 x 8-wide AVX2 Cody-Waite expf over 32 tokens, SIMD l_sum,
 *                 and hoisted v_scales pre-multiplication into p[0..31]
 *      - Stage 3: FUSED alpha-rescale + Register-Resident 64-elem (ymm8..ymm15)
 *                 V-accumulation across all 32 tokens (18x fewer out[] loads/stores!)
 *      - Full support for F32/F16/I8 KV, StreamingLLM ring, softcap, MLA v_head_dim
 *      - Strictly O(1) stack (496B); zero heap/arena scratch!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_flash_attn_head_f32_avx2
    /* Local frame (496B):
     *   [rsp +   0 .. 127] : float    scores[32] -> p[32] -> p*v_scale[32]
     *   [rsp + 128 .. 383] : uint64_t phys_idx[32] -> const void *v_ptrs[32]
     *   [rsp + 384] : out ptr
     *   [rsp + 392] : q ptr
     *   [rsp + 400] : p ptr
     *   [rsp + 408] : kv_len (u64)
     *   [rsp + 416] : head_dim (u64)
     *   [rsp + 424] : v_head_dim (u64)
     *   [rsp + 432] : kv_stride_bytes (u64)
     *   [rsp + 440] : t0 (u64)
     *   [rsp + 448] : tb (u64, 1..32)
     *   [rsp + 456] : float m_running
     *   [rsp + 460] : float l_running
     *   [rsp + 464] : float alpha
     *   [rsp + 468] : uint32_t kv_dtype
     *   [rsp + 472] : k_base ptr
     *   [rsp + 480] : v_base ptr
     *   [rsp + 488] : uint32_t ring_cap
     */
    ASMIE_X64_PROLOGUE 3, 6, 10, 1, 496

    test        rdi, rdi
    jz          ASMIE_L(fa_done)
    test        rdx, rdx
    jz          ASMIE_L(fa_done)

    mov         [rsp + 384], rdi            /* out */
    mov         [rsp + 392], rsi            /* q */
    mov         [rsp + 400], rdx            /* p */

    mov         eax, dword ptr [rdx + ASMIE_OFF_ATTN_KV_LEN]
    mov         [rsp + 408], rax
    mov         r8d, dword ptr [rdx + ASMIE_OFF_ATTN_HEAD_DIM]
    mov         [rsp + 416], r8
    mov         r9d, dword ptr [rdx + ASMIE_OFF_ATTN_V_HEAD_DIM]
    test        r9d, r9d
    cmovz       r9d, r8d
    mov         [rsp + 424], r9
    test        r9, r9
    jz          ASMIE_L(fa_done)
    mov         r10d, dword ptr [rdx + ASMIE_OFF_ATTN_KV_STRIDE_BYTES]
    mov         [rsp + 432], r10
    mov         r11d, dword ptr [rdx + ASMIE_OFF_ATTN_KV_DTYPE]
    mov         dword ptr [rsp + 468], r11d
    mov         rcx, qword ptr [rdx + ASMIE_OFF_ATTN_K_CACHE]
    mov         [rsp + 472], rcx
    mov         r10, qword ptr [rdx + ASMIE_OFF_ATTN_V_CACHE]
    mov         [rsp + 480], r10
    mov         r11d, dword ptr [rdx + ASMIE_OFF_ATTN_RING_CAP]
    mov         dword ptr [rsp + 488], r11d

    test        rax, rax                    /* kv_len == 0? */
    jz          ASMIE_L(fa_zero_out)
    test        rcx, rcx                    /* k_cache == NULL? */
    jz          ASMIE_L(fa_zero_out)
    test        r10, r10                    /* v_cache == NULL? */
    jnz         ASMIE_L(fa_init_run)

ASMIE_L(fa_zero_out):
    /* Zero out[0 .. v_head_dim-1] when kv_len == 0 or caches NULL */
    vxorps      ymm0, ymm0, ymm0
    xor         rcx, rcx
    mov         r11, r9
    and         r11, -8
    shl         r11, 2
    test        r11, r11
    jz          ASMIE_L(fa_zero_tail_chk)
ASMIE_L(fa_zero_8):
    vmovups     ymmword ptr [rdi + rcx], ymm0
    add         rcx, 32
    cmp         rcx, r11
    jb          ASMIE_L(fa_zero_8)
ASMIE_L(fa_zero_tail_chk):
    mov         r11, r9
    shl         r11, 2
    cmp         rcx, r11
    jae         ASMIE_L(fa_done)
ASMIE_L(fa_zero_1):
    vmovss      dword ptr [rdi + rcx], xmm0
    add         rcx, 4
    cmp         rcx, r11
    jb          ASMIE_L(fa_zero_1)
    jmp         ASMIE_L(fa_done)

ASMIE_L(fa_init_run):
    mov         eax, 0xFF7FFFFF             /* -FLT_MAX */
    mov         dword ptr [rsp + 456], eax  /* m_running */
    mov         dword ptr [rsp + 460], 0    /* l_running */
    mov         qword ptr [rsp + 440], 0    /* t0 = 0 */

    /* ======== Outer Tile Loop: t0 = 0, 32, 64, ... < kv_len ======== */
ASMIE_ALIGN_LOOP
ASMIE_L(fa_tile_loop):
    mov         r12, [rsp + 440]            /* t0 */
    mov         rax, [rsp + 408]            /* kv_len */
    sub         rax, r12
    cmp         rax, 32
    jbe         ASMIE_L(fa_tb_ok)
    mov         rax, 32
ASMIE_L(fa_tb_ok):
    mov         [rsp + 448], rax            /* tb = min(32, kv_len - t0) */

    /* Pre-fill scores[0..31] with -FLT_MAX */
    vbroadcastss ymm0, dword ptr [rip + ASMIE_L(m_neg_fltmax)]
    vmovups     ymmword ptr [rsp +  0], ymm0
    vmovups     ymmword ptr [rsp + 32], ymm0
    vmovups     ymmword ptr [rsp + 64], ymm0
    vmovups     ymmword ptr [rsp + 96], ymm0

    /* ---- Stage 1a: Resolve phys_idx[0..tb-1] ONCE (branch-free inner loops!) ---- */
    mov         rcx, rax                    /* tb */
    mov         edx, dword ptr [rsp + 488]  /* ring_cap */
    test        edx, edx
    jnz         ASMIE_L(fa_phys_ring)

    xor         rbx, rbx
ASMIE_L(fa_phys_seq):
    lea         rax, [r12 + rbx]
    mov         [rsp + 128 + rbx*8], rax
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_phys_seq)
    jmp         ASMIE_L(fa_stage1b)

ASMIE_L(fa_phys_ring):
    mov         r13, [rsp + 400]            /* p */
    mov         r8d, dword ptr [r13 + ASMIE_OFF_ATTN_SINK_LEN]
    mov         r9d, dword ptr [r13 + ASMIE_OFF_ATTN_RING_START]
    mov         r10d, edx                   /* ring_cap (zero-ext to r10) */
    xor         rbx, rbx
ASMIE_L(fa_phys_ring_lp):
    lea         rax, [r12 + rbx]
    cmp         rax, r8
    jb          ASMIE_L(fa_phys_ring_st)
    sub         rax, r8
    add         rax, r9
    xor         edx, edx
    div         r10
    lea         rax, [r8 + rdx]
ASMIE_L(fa_phys_ring_st):
    mov         [rsp + 128 + rbx*8], rax
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_phys_ring_lp)

    /* ---- Stage 1b: Dispatch K-dot by kv_dtype ONCE per tile! ---- */
ASMIE_L(fa_stage1b):
    mov         r13, [rsp + 400]            /* p */
    mov         rsi, [rsp + 392]            /* q */
    mov         r8,  [rsp + 416]            /* head_dim */
    mov         r9,  [rsp + 432]            /* kv_stride_bytes */
    mov         rcx, [rsp + 448]            /* tb */
    xor         rbx, rbx                    /* j = 0 */

    mov         eax, dword ptr [rsp + 468]
    cmp         eax, ASMIE_DTYPE_VAL_I8
    je          ASMIE_L(fa_k_i8_entry)
    cmp         eax, ASMIE_DTYPE_VAL_F16
    je          ASMIE_L(fa_k_f16_lp)

    /* ======================== F32 K-DOT (4 tokens simultaneously!) ======================== */
    cmp         rcx, 4
    jb          ASMIE_L(fa_k_f32_j1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(fa_k_f32_j4):
    mov         rax, [rsp + 472]            /* k_base */
    mov         r10, [rsp + 128 + rbx*8 +  0]
    imul        r10, r9
    add         r10, rax
    mov         r11, [rsp + 128 + rbx*8 +  8]
    imul        r11, r9
    add         r11, rax
    mov         r14, [rsp + 128 + rbx*8 + 16]
    imul        r14, r9
    add         r14, rax
    mov         r15, [rsp + 128 + rbx*8 + 24]
    imul        r15, r9
    add         r15, rax

    prefetcht0  [r15 + r9*2]
    prefetcht0  [r15 + r9*4]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rbp, rbp
    mov         rdx, r8
    and         rdx, -16
    shl         rdx, 2
    test        rdx, rdx
    jz          ASMIE_L(fa_kf32_4_r8)

ASMIE_ALIGN_LOOP
ASMIE_L(fa_kf32_4_16):
    vmovups     ymm8, ymmword ptr [rsi + rbp +  0]
    vmovups     ymm9, ymmword ptr [rsi + rbp + 32]
    vfmadd231ps ymm0, ymm8, ymmword ptr [r10 + rbp +  0]
    vfmadd231ps ymm1, ymm8, ymmword ptr [r11 + rbp +  0]
    vfmadd231ps ymm2, ymm8, ymmword ptr [r14 + rbp +  0]
    vfmadd231ps ymm3, ymm8, ymmword ptr [r15 + rbp +  0]
    vfmadd231ps ymm0, ymm9, ymmword ptr [r10 + rbp + 32]
    vfmadd231ps ymm1, ymm9, ymmword ptr [r11 + rbp + 32]
    vfmadd231ps ymm2, ymm9, ymmword ptr [r14 + rbp + 32]
    vfmadd231ps ymm3, ymm9, ymmword ptr [r15 + rbp + 32]
    add         rbp, 64
    cmp         rbp, rdx
    jb          ASMIE_L(fa_kf32_4_16)

ASMIE_L(fa_kf32_4_r8):
    mov         rdx, r8
    and         rdx, -8
    shl         rdx, 2
    cmp         rbp, rdx
    jae         ASMIE_L(fa_kf32_4_hs)
    vmovups     ymm8, ymmword ptr [rsi + rbp]
    vfmadd231ps ymm0, ymm8, ymmword ptr [r10 + rbp]
    vfmadd231ps ymm1, ymm8, ymmword ptr [r11 + rbp]
    vfmadd231ps ymm2, ymm8, ymmword ptr [r14 + rbp]
    vfmadd231ps ymm3, ymm8, ymmword ptr [r15 + rbp]
    add         rbp, 32

ASMIE_L(fa_kf32_4_hs):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    mov         rdx, r8
    shl         rdx, 2
    cmp         rbp, rdx
    jae         ASMIE_L(fa_kf32_4_st)
ASMIE_L(fa_kf32_4_t):
    vbroadcastss xmm8, dword ptr [rsi + rbp]
    vmovss      xmm4, dword ptr [r10 + rbp]
    vinsertps   xmm4, xmm4, dword ptr [r11 + rbp], 0x10
    vinsertps   xmm4, xmm4, dword ptr [r14 + rbp], 0x20
    vinsertps   xmm4, xmm4, dword ptr [r15 + rbp], 0x30
    vfmadd231ps xmm0, xmm4, xmm8
    add         rbp, 4
    cmp         rbp, rdx
    jb          ASMIE_L(fa_kf32_4_t)

ASMIE_L(fa_kf32_4_st):
    vbroadcastss xmm7, dword ptr [r13 + ASMIE_OFF_ATTN_SCALE]
    vmulps      xmm0, xmm0, xmm7
    vmovups     xmmword ptr [rsp + rbx*4], xmm0
    add         rbx, 4
    lea         rax, [rbx + 4]
    cmp         rax, rcx
    jbe         ASMIE_L(fa_k_f32_j4)

ASMIE_L(fa_k_f32_j1_chk):
    cmp         rbx, rcx
    jae         ASMIE_L(fa_softcap_chk)

ASMIE_L(fa_k_f32_j1):
    mov         r10, [rsp + 128 + rbx*8]
    imul        r10, r9
    add         r10, [rsp + 472]
    vxorps      ymm0, ymm0, ymm0
    xor         rbp, rbp
    mov         rdx, r8
    and         rdx, -8
    shl         rdx, 2
    test        rdx, rdx
    jz          ASMIE_L(fa_kf32_1_hs)
ASMIE_L(fa_kf32_1_8):
    vmovups     ymm4, ymmword ptr [rsi + rbp]
    vfmadd231ps ymm0, ymm4, ymmword ptr [r10 + rbp]
    add         rbp, 32
    cmp         rbp, rdx
    jb          ASMIE_L(fa_kf32_1_8)
ASMIE_L(fa_kf32_1_hs):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    mov         rdx, r8
    shl         rdx, 2
    cmp         rbp, rdx
    jae         ASMIE_L(fa_kf32_1_st)
ASMIE_L(fa_kf32_1_t):
    vmovss      xmm2, dword ptr [rsi + rbp]
    vfmadd231ss xmm0, xmm2, dword ptr [r10 + rbp]
    add         rbp, 4
    cmp         rbp, rdx
    jb          ASMIE_L(fa_kf32_1_t)
ASMIE_L(fa_kf32_1_st):
    vmulss      xmm0, xmm0, dword ptr [r13 + ASMIE_OFF_ATTN_SCALE]
    vmovss      dword ptr [rsp + rbx*4], xmm0
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_k_f32_j1)
    jmp         ASMIE_L(fa_softcap_chk)

    /* ======================== I8 K-DOT (4 tokens simultaneously!) ======================== */
ASMIE_L(fa_k_i8_entry):
    cmp         rcx, 4
    jb          ASMIE_L(fa_k_i8_j1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(fa_k_i8_j4):
    mov         rax, [rsp + 472]            /* k_base */
    mov         r10, [rsp + 128 + rbx*8 +  0]
    imul        r10, r9
    add         r10, rax
    mov         r11, [rsp + 128 + rbx*8 +  8]
    imul        r11, r9
    add         r11, rax
    mov         r14, [rsp + 128 + rbx*8 + 16]
    imul        r14, r9
    add         r14, rax
    mov         r15, [rsp + 128 + rbx*8 + 24]
    imul        r15, r9
    add         r15, rax

    prefetcht0  [r15 + r9*2]
    prefetcht0  [r15 + r9*4]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rbp, rbp
    mov         rdx, r8
    and         rdx, -16
    test        rdx, rdx
    jz          ASMIE_L(fa_ki8_4_r8)

ASMIE_ALIGN_LOOP
ASMIE_L(fa_ki8_4_16):
    vmovups     ymm8, ymmword ptr [rsi + rbp*4 +  0]
    vmovups     ymm9, ymmword ptr [rsi + rbp*4 + 32]
    vpmovsxbd   ymm4, qword ptr [r10 + rbp +  0]
    vpmovsxbd   ymm5, qword ptr [r11 + rbp +  0]
    vpmovsxbd   ymm6, qword ptr [r14 + rbp +  0]
    vpmovsxbd   ymm7, qword ptr [r15 + rbp +  0]
    vcvtdq2ps   ymm4, ymm4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vcvtdq2ps   ymm7, ymm7
    vfmadd231ps ymm0, ymm4, ymm8
    vfmadd231ps ymm1, ymm5, ymm8
    vfmadd231ps ymm2, ymm6, ymm8
    vfmadd231ps ymm3, ymm7, ymm8

    vpmovsxbd   ymm4, qword ptr [r10 + rbp +  8]
    vpmovsxbd   ymm5, qword ptr [r11 + rbp +  8]
    vpmovsxbd   ymm6, qword ptr [r14 + rbp +  8]
    vpmovsxbd   ymm7, qword ptr [r15 + rbp +  8]
    vcvtdq2ps   ymm4, ymm4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vcvtdq2ps   ymm7, ymm7
    vfmadd231ps ymm0, ymm4, ymm9
    vfmadd231ps ymm1, ymm5, ymm9
    vfmadd231ps ymm2, ymm6, ymm9
    vfmadd231ps ymm3, ymm7, ymm9

    add         rbp, 16
    cmp         rbp, rdx
    jb          ASMIE_L(fa_ki8_4_16)

ASMIE_L(fa_ki8_4_r8):
    mov         rdx, r8
    and         rdx, -8
    cmp         rbp, rdx
    jae         ASMIE_L(fa_ki8_4_hs)
    vmovups     ymm8, ymmword ptr [rsi + rbp*4]
    vpmovsxbd   ymm4, qword ptr [r10 + rbp]
    vpmovsxbd   ymm5, qword ptr [r11 + rbp]
    vpmovsxbd   ymm6, qword ptr [r14 + rbp]
    vpmovsxbd   ymm7, qword ptr [r15 + rbp]
    vcvtdq2ps   ymm4, ymm4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vcvtdq2ps   ymm7, ymm7
    vfmadd231ps ymm0, ymm4, ymm8
    vfmadd231ps ymm1, ymm5, ymm8
    vfmadd231ps ymm2, ymm6, ymm8
    vfmadd231ps ymm3, ymm7, ymm8
    add         rbp, 8

ASMIE_L(fa_ki8_4_hs):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    cmp         rbp, r8
    jae         ASMIE_L(fa_ki8_4_scale)
ASMIE_L(fa_ki8_4_t):
    vbroadcastss xmm8, dword ptr [rsi + rbp*4]
    movsx       eax, byte ptr [r10 + rbp]
    vcvtsi2ss   xmm4, xmm4, eax
    movsx       eax, byte ptr [r11 + rbp]
    vcvtsi2ss   xmm5, xmm5, eax
    vinsertps   xmm4, xmm4, xmm5, 0x10
    movsx       eax, byte ptr [r14 + rbp]
    vcvtsi2ss   xmm5, xmm5, eax
    vinsertps   xmm4, xmm4, xmm5, 0x20
    movsx       eax, byte ptr [r15 + rbp]
    vcvtsi2ss   xmm5, xmm5, eax
    vinsertps   xmm4, xmm4, xmm5, 0x30
    vfmadd231ps xmm0, xmm4, xmm8
    inc         rbp
    cmp         rbp, r8
    jb          ASMIE_L(fa_ki8_4_t)

ASMIE_L(fa_ki8_4_scale):
    mov         rdx, qword ptr [r13 + ASMIE_OFF_ATTN_K_SCALES]
    test        rdx, rdx
    jz          ASMIE_L(fa_ki8_4_st)
    cmp         dword ptr [rsp + 488], 0
    jnz         ASMIE_L(fa_ki8_4_ksc_gather)
    mov         rax, [rsp + 128 + rbx*8]
    vmulps      xmm0, xmm0, xmmword ptr [rdx + rax*4]
    jmp         ASMIE_L(fa_ki8_4_st)
ASMIE_L(fa_ki8_4_ksc_gather):
    mov         rax, [rsp + 128 + rbx*8 +  0]
    vmovss      xmm4, dword ptr [rdx + rax*4]
    mov         rax, [rsp + 128 + rbx*8 +  8]
    vinsertps   xmm4, xmm4, dword ptr [rdx + rax*4], 0x10
    mov         rax, [rsp + 128 + rbx*8 + 16]
    vinsertps   xmm4, xmm4, dword ptr [rdx + rax*4], 0x20
    mov         rax, [rsp + 128 + rbx*8 + 24]
    vinsertps   xmm4, xmm4, dword ptr [rdx + rax*4], 0x30
    vmulps      xmm0, xmm0, xmm4

ASMIE_L(fa_ki8_4_st):
    vbroadcastss xmm7, dword ptr [r13 + ASMIE_OFF_ATTN_SCALE]
    vmulps      xmm0, xmm0, xmm7
    vmovups     xmmword ptr [rsp + rbx*4], xmm0
    add         rbx, 4
    lea         rax, [rbx + 4]
    cmp         rax, rcx
    jbe         ASMIE_L(fa_k_i8_j4)

ASMIE_L(fa_k_i8_j1_chk):
    cmp         rbx, rcx
    jae         ASMIE_L(fa_softcap_chk)

ASMIE_L(fa_k_i8_j1):
    mov         rax, [rsp + 128 + rbx*8]
    mov         r10, rax
    imul        r10, r9
    add         r10, [rsp + 472]
    vxorps      ymm0, ymm0, ymm0
    xor         rbp, rbp
    mov         rdx, r8
    and         rdx, -8
    test        rdx, rdx
    jz          ASMIE_L(fa_ki8_1_hs)
ASMIE_L(fa_ki8_1_8):
    vpmovsxbd   ymm4, qword ptr [r10 + rbp]
    vcvtdq2ps   ymm4, ymm4
    vfmadd231ps ymm0, ymm4, ymmword ptr [rsi + rbp*4]
    add         rbp, 8
    cmp         rbp, rdx
    jb          ASMIE_L(fa_ki8_1_8)
ASMIE_L(fa_ki8_1_hs):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    cmp         rbp, r8
    jae         ASMIE_L(fa_ki8_1_scale)
ASMIE_L(fa_ki8_1_t):
    movsx       edx, byte ptr [r10 + rbp]
    vcvtsi2ss   xmm2, xmm2, edx
    vfmadd231ss xmm0, xmm2, dword ptr [rsi + rbp*4]
    inc         rbp
    cmp         rbp, r8
    jb          ASMIE_L(fa_ki8_1_t)
ASMIE_L(fa_ki8_1_scale):
    mov         rdx, qword ptr [r13 + ASMIE_OFF_ATTN_K_SCALES]
    test        rdx, rdx
    jz          ASMIE_L(fa_ki8_1_st)
    vmulss      xmm0, xmm0, dword ptr [rdx + rax*4]
ASMIE_L(fa_ki8_1_st):
    vmulss      xmm0, xmm0, dword ptr [r13 + ASMIE_OFF_ATTN_SCALE]
    vmovss      dword ptr [rsp + rbx*4], xmm0
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_k_i8_j1)
    jmp         ASMIE_L(fa_softcap_chk)

    /* ======================== F16 K-DOT (4x8 unrolled) ======================== */
ASMIE_ALIGN_LOOP
ASMIE_L(fa_k_f16_lp):
    mov         r10, [rsp + 128 + rbx*8]
    imul        r10, r9
    add         r10, [rsp + 472]
    prefetcht0  [r10 + r9*2]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    xor         rbp, rbp
    mov         rdx, r8
    and         rdx, -32
    test        rdx, rdx
    jz          ASMIE_L(fa_kf16_r8)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_kf16_32):
    vcvtph2ps   ymm4, xmmword ptr [r10 + rbp*2 +  0]
    vcvtph2ps   ymm5, xmmword ptr [r10 + rbp*2 + 16]
    vcvtph2ps   ymm6, xmmword ptr [r10 + rbp*2 + 32]
    vcvtph2ps   ymm7, xmmword ptr [r10 + rbp*2 + 48]
    vfmadd231ps ymm0, ymm4, ymmword ptr [rsi + rbp*4 +  0]
    vfmadd231ps ymm1, ymm5, ymmword ptr [rsi + rbp*4 + 32]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rsi + rbp*4 + 64]
    vfmadd231ps ymm3, ymm7, ymmword ptr [rsi + rbp*4 + 96]
    add         rbp, 32
    cmp         rbp, rdx
    jb          ASMIE_L(fa_kf16_32)
    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2
ASMIE_L(fa_kf16_r8):
    mov         rdx, r8
    and         rdx, -8
    cmp         rbp, rdx
    jae         ASMIE_L(fa_kf16_hs)
ASMIE_L(fa_kf16_8):
    vcvtph2ps   ymm4, xmmword ptr [r10 + rbp*2]
    vfmadd231ps ymm0, ymm4, ymmword ptr [rsi + rbp*4]
    add         rbp, 8
    cmp         rbp, rdx
    jb          ASMIE_L(fa_kf16_8)
ASMIE_L(fa_kf16_hs):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    cmp         rbp, r8
    jae         ASMIE_L(fa_kf16_st)
ASMIE_L(fa_kf16_t):
    movzx       edx, word ptr [r10 + rbp*2]
    vmovd       xmm2, edx
    vcvtph2ps   xmm2, xmm2
    vfmadd231ss xmm0, xmm2, dword ptr [rsi + rbp*4]
    inc         rbp
    cmp         rbp, r8
    jb          ASMIE_L(fa_kf16_t)
ASMIE_L(fa_kf16_st):
    vmulss      xmm0, xmm0, dword ptr [r13 + ASMIE_OFF_ATTN_SCALE]
    vmovss      dword ptr [rsp + rbx*4], xmm0
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_k_f16_lp)

    /* ---- Stage 1c: Optional Gemma-2 softcap (checked ONCE per 32 tokens!) ---- */
ASMIE_L(fa_softcap_chk):
    vmovss      xmm6, dword ptr [r13 + ASMIE_OFF_ATTN_SOFTCAP]
    vxorps      xmm7, xmm7, xmm7
    vucomiss    xmm6, xmm7
    jbe         ASMIE_L(fa_stage2)

    xor         rbx, rbx
ASMIE_L(fa_softcap_lp):
    vmovss      xmm0, dword ptr [rsp + rbx*4]
    vdivss      xmm1, xmm0, xmm6
    vandps      xmm7, xmm1, xmmword ptr [rip + ASMIE_L(m_signbit)]
    vandps      xmm1, xmm1, xmmword ptr [rip + ASMIE_L(m_abs_mask)]
    vmulss      xmm1, xmm1, dword ptr [rip + ASMIE_L(m_neg_two)]
    ASMIE_AVX2_EXPF_XMM xmm2, xmm1, xmm3, xmm4
    vmovss      xmm3, dword ptr [rip + ASMIE_L(m_exp_one)]
    vsubss      xmm4, xmm3, xmm2
    vaddss      xmm5, xmm3, xmm2
    vdivss      xmm0, xmm4, xmm5
    vorps       xmm0, xmm0, xmm7
    vmulss      xmm0, xmm0, xmm6
    vmovss      dword ptr [rsp + rbx*4], xmm0
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_softcap_lp)

    /* ---- Stage 2: Online Softmax over B_c = 32 (4 x 8-wide expf + SIMD l_sum!) ---- */
ASMIE_L(fa_stage2):
    vmovups     ymm0, ymmword ptr [rsp +  0]
    vmovups     ymm1, ymmword ptr [rsp + 32]
    vmovups     ymm2, ymmword ptr [rsp + 64]
    vmovups     ymm3, ymmword ptr [rsp + 96]
    vmaxps      ymm4, ymm0, ymm1
    vmaxps      ymm5, ymm2, ymm3
    vmaxps      ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0x4E
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0xB1
    vmaxps      xmm4, xmm4, xmm5            /* xmm4[0] = m_tile */

    vmovss      xmm5, dword ptr [rsp + 456] /* m_old */
    vmaxss      xmm6, xmm5, xmm4            /* m_new */
    vmovss      dword ptr [rsp + 456], xmm6

    /* Compute alpha = (t0 == 0) ? 0.0f : expf(m_old - m_new); l_running *= alpha */
    cmp         qword ptr [rsp + 440], 0
    je          ASMIE_L(fa_alpha_zero)
    vsubss      xmm7, xmm5, xmm6
    ASMIE_AVX2_EXPF_XMM xmm8, xmm7, xmm9, xmm10
    vmovss      dword ptr [rsp + 464], xmm8
    vmulss      xmm9, xmm8, dword ptr [rsp + 460]
    vmovss      dword ptr [rsp + 460], xmm9
    jmp         ASMIE_L(fa_exp32)
ASMIE_L(fa_alpha_zero):
    mov         dword ptr [rsp + 464], 0

ASMIE_L(fa_exp32):
    vbroadcastss ymm6, xmm6                 /* m_new */
    vsubps      ymm0, ymm0, ymm6
    vsubps      ymm1, ymm1, ymm6
    vsubps      ymm2, ymm2, ymm6
    vsubps      ymm3, ymm3, ymm6
    ASMIE_AVX2_EXPF_YMM ymm8,  ymm0, ymm4, ymm5
    ASMIE_AVX2_EXPF_YMM ymm9,  ymm1, ymm4, ymm5
    ASMIE_AVX2_EXPF_YMM ymm10, ymm2, ymm4, ymm5
    ASMIE_AVX2_EXPF_YMM ymm11, ymm3, ymm4, ymm5
    vmovups     ymmword ptr [rsp +  0], ymm8
    vmovups     ymmword ptr [rsp + 32], ymm9
    vmovups     ymmword ptr [rsp + 64], ymm10
    vmovups     ymmword ptr [rsp + 96], ymm11

    /* Sum active p[0..tb-1] into l_running (fast SIMD path for full tile tb == 32!) */
    mov         rcx, [rsp + 448]
    cmp         rcx, 32
    jne         ASMIE_L(fa_lsum_tail)
    vaddps      ymm8, ymm8, ymm9
    vaddps      ymm10, ymm10, ymm11
    vaddps      ymm8, ymm8, ymm10
    vextractf128 xmm9, ymm8, 1
    vaddps      xmm8, xmm8, xmm9
    vhaddps     xmm8, xmm8, xmm8
    vhaddps     xmm8, xmm8, xmm8
    vaddss      xmm8, xmm8, dword ptr [rsp + 460]
    vmovss      dword ptr [rsp + 460], xmm8
    jmp         ASMIE_L(fa_vscale_chk)

ASMIE_L(fa_lsum_tail):
    vxorps      xmm8, xmm8, xmm8
    xor         rbx, rbx
ASMIE_L(fa_lsum_t_lp):
    vaddss      xmm8, xmm8, dword ptr [rsp + rbx*4]
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_lsum_t_lp)
    vaddss      xmm8, xmm8, dword ptr [rsp + 460]
    vmovss      dword ptr [rsp + 460], xmm8

    /* For I8 KV, pre-multiply p[0..tb-1] *= v_scales[phys[0..tb-1]] ONCE! */
ASMIE_L(fa_vscale_chk):
    cmp         dword ptr [rsp + 468], ASMIE_DTYPE_VAL_I8
    jne         ASMIE_L(fa_prep_vptrs)
    mov         rdx, qword ptr [r13 + ASMIE_OFF_ATTN_V_SCALES]
    test        rdx, rdx
    jz          ASMIE_L(fa_prep_vptrs)
    cmp         dword ptr [rsp + 488], 0
    jnz         ASMIE_L(fa_vsc_gather)
    cmp         rcx, 32
    jne         ASMIE_L(fa_vsc_gather)
    mov         rax, [rsp + 440]            /* t0 */
    vmovups     ymm0, ymmword ptr [rsp +  0]
    vmovups     ymm1, ymmword ptr [rsp + 32]
    vmovups     ymm2, ymmword ptr [rsp + 64]
    vmovups     ymm3, ymmword ptr [rsp + 96]
    vmulps      ymm0, ymm0, ymmword ptr [rdx + rax*4 +  0]
    vmulps      ymm1, ymm1, ymmword ptr [rdx + rax*4 + 32]
    vmulps      ymm2, ymm2, ymmword ptr [rdx + rax*4 + 64]
    vmulps      ymm3, ymm3, ymmword ptr [rdx + rax*4 + 96]
    vmovups     ymmword ptr [rsp +  0], ymm0
    vmovups     ymmword ptr [rsp + 32], ymm1
    vmovups     ymmword ptr [rsp + 64], ymm2
    vmovups     ymmword ptr [rsp + 96], ymm3
    jmp         ASMIE_L(fa_prep_vptrs)
ASMIE_L(fa_vsc_gather):
    xor         rbx, rbx
ASMIE_L(fa_vsc_lp):
    mov         rax, [rsp + 128 + rbx*8]
    vmovss      xmm0, dword ptr [rsp + rbx*4]
    vmulss      xmm0, xmm0, dword ptr [rdx + rax*4]
    vmovss      dword ptr [rsp + rbx*4], xmm0
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_vsc_lp)

    /* ---- Stage 3: Precompute v_ptrs[0..tb-1] & FUSED Register-Resident V-AXPY! ---- */
ASMIE_L(fa_prep_vptrs):
    mov         r10, [rsp + 480]            /* v_base */
    mov         r11, [rsp + 432]            /* kv_stride_bytes */
    xor         rbx, rbx
ASMIE_L(fa_vptr_lp):
    mov         rax, [rsp + 128 + rbx*8]
    imul        rax, r11
    add         rax, r10
    mov         [rsp + 128 + rbx*8], rax
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_vptr_lp)

    mov         rdi, [rsp + 384]            /* out */
    mov         r9,  [rsp + 424]            /* v_head_dim */
    vbroadcastss ymm6, dword ptr [rsp + 464] /* alpha broadcast */
    xor         rbp, rbp                    /* d = 0 (element index) */

    /* ---- 64-elem Register-Resident Sweeps (ymm8..ymm15 hold 64 outputs!) ---- */
    mov         r8, r9
    and         r8, -64
    test        r8, r8
    jz          ASMIE_L(fa_v64_done)

ASMIE_ALIGN_LOOP
ASMIE_L(fa_v64_d):
    /* Load & FUSE alpha rescale (or zero directly on first tile t0 == 0!) */
    cmp         qword ptr [rsp + 440], 0
    je          ASMIE_L(fa_v64_zero)
    vmulps      ymm8,  ymm6, ymmword ptr [rdi + rbp*4 +   0]
    vmulps      ymm9,  ymm6, ymmword ptr [rdi + rbp*4 +  32]
    vmulps      ymm10, ymm6, ymmword ptr [rdi + rbp*4 +  64]
    vmulps      ymm11, ymm6, ymmword ptr [rdi + rbp*4 +  96]
    vmulps      ymm12, ymm6, ymmword ptr [rdi + rbp*4 + 128]
    vmulps      ymm13, ymm6, ymmword ptr [rdi + rbp*4 + 160]
    vmulps      ymm14, ymm6, ymmword ptr [rdi + rbp*4 + 192]
    vmulps      ymm15, ymm6, ymmword ptr [rdi + rbp*4 + 224]
    jmp         ASMIE_L(fa_v64_disp)
ASMIE_L(fa_v64_zero):
    vxorps      ymm8,  ymm8,  ymm8
    vxorps      ymm9,  ymm9,  ymm9
    vxorps      ymm10, ymm10, ymm10
    vxorps      ymm11, ymm11, ymm11
    vxorps      ymm12, ymm12, ymm12
    vxorps      ymm13, ymm13, ymm13
    vxorps      ymm14, ymm14, ymm14
    vxorps      ymm15, ymm15, ymm15

ASMIE_L(fa_v64_disp):
    xor         rbx, rbx                    /* j = 0 .. tb-1 */
    mov         eax, dword ptr [rsp + 468]
    cmp         eax, ASMIE_DTYPE_VAL_I8
    je          ASMIE_L(fa_v64_i8_j)
    cmp         eax, ASMIE_DTYPE_VAL_F16
    je          ASMIE_L(fa_v64_f16_j)

    /* F32 64-elem register-resident V-AXPY across all tb tokens! */
    lea         r10, [rbp*4]
ASMIE_ALIGN_LOOP
ASMIE_L(fa_v64_f32_j):
    vbroadcastss ymm7, dword ptr [rsp + rbx*4]
    mov         r14, [rsp + 128 + rbx*8]
    add         r14, r10
    prefetcht0  [r14 + r11*2]
    vfmadd231ps ymm8,  ymm7, ymmword ptr [r14 +   0]
    vfmadd231ps ymm9,  ymm7, ymmword ptr [r14 +  32]
    vfmadd231ps ymm10, ymm7, ymmword ptr [r14 +  64]
    vfmadd231ps ymm11, ymm7, ymmword ptr [r14 +  96]
    vfmadd231ps ymm12, ymm7, ymmword ptr [r14 + 128]
    vfmadd231ps ymm13, ymm7, ymmword ptr [r14 + 160]
    vfmadd231ps ymm14, ymm7, ymmword ptr [r14 + 192]
    vfmadd231ps ymm15, ymm7, ymmword ptr [r14 + 224]
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_v64_f32_j)
    jmp         ASMIE_L(fa_v64_store)

    /* I8 64-elem register-resident V-AXPY across all tb tokens! */
ASMIE_ALIGN_LOOP
ASMIE_L(fa_v64_i8_j):
    vbroadcastss ymm7, dword ptr [rsp + rbx*4]
    mov         r14, [rsp + 128 + rbx*8]
    add         r14, rbp
    prefetcht0  [r14 + r11*4]
    vpmovsxbd   ymm0, qword ptr [r14 +  0]
    vpmovsxbd   ymm1, qword ptr [r14 +  8]
    vpmovsxbd   ymm2, qword ptr [r14 + 16]
    vpmovsxbd   ymm3, qword ptr [r14 + 24]
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm1, ymm1
    vcvtdq2ps   ymm2, ymm2
    vcvtdq2ps   ymm3, ymm3
    vfmadd231ps ymm8,  ymm7, ymm0
    vfmadd231ps ymm9,  ymm7, ymm1
    vfmadd231ps ymm10, ymm7, ymm2
    vfmadd231ps ymm11, ymm7, ymm3

    vpmovsxbd   ymm0, qword ptr [r14 + 32]
    vpmovsxbd   ymm1, qword ptr [r14 + 40]
    vpmovsxbd   ymm2, qword ptr [r14 + 48]
    vpmovsxbd   ymm3, qword ptr [r14 + 56]
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm1, ymm1
    vcvtdq2ps   ymm2, ymm2
    vcvtdq2ps   ymm3, ymm3
    vfmadd231ps ymm12, ymm7, ymm0
    vfmadd231ps ymm13, ymm7, ymm1
    vfmadd231ps ymm14, ymm7, ymm2
    vfmadd231ps ymm15, ymm7, ymm3

    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_v64_i8_j)
    jmp         ASMIE_L(fa_v64_store)

    /* F16 64-elem register-resident V-AXPY across all tb tokens! */
ASMIE_ALIGN_LOOP
ASMIE_L(fa_v64_f16_j):
    vbroadcastss ymm7, dword ptr [rsp + rbx*4]
    mov         r14, [rsp + 128 + rbx*8]
    lea         r14, [r14 + rbp*2]
    prefetcht0  [r14 + r11*2]
    vcvtph2ps   ymm0, xmmword ptr [r14 +   0]
    vcvtph2ps   ymm1, xmmword ptr [r14 +  16]
    vcvtph2ps   ymm2, xmmword ptr [r14 +  32]
    vcvtph2ps   ymm3, xmmword ptr [r14 +  48]
    vfmadd231ps ymm8,  ymm7, ymm0
    vfmadd231ps ymm9,  ymm7, ymm1
    vfmadd231ps ymm10, ymm7, ymm2
    vfmadd231ps ymm11, ymm7, ymm3
    vcvtph2ps   ymm0, xmmword ptr [r14 +  64]
    vcvtph2ps   ymm1, xmmword ptr [r14 +  80]
    vcvtph2ps   ymm2, xmmword ptr [r14 +  96]
    vcvtph2ps   ymm3, xmmword ptr [r14 + 112]
    vfmadd231ps ymm12, ymm7, ymm0
    vfmadd231ps ymm13, ymm7, ymm1
    vfmadd231ps ymm14, ymm7, ymm2
    vfmadd231ps ymm15, ymm7, ymm3
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_v64_f16_j)

ASMIE_L(fa_v64_store):
    vmovups     ymmword ptr [rdi + rbp*4 +   0], ymm8
    vmovups     ymmword ptr [rdi + rbp*4 +  32], ymm9
    vmovups     ymmword ptr [rdi + rbp*4 +  64], ymm10
    vmovups     ymmword ptr [rdi + rbp*4 +  96], ymm11
    vmovups     ymmword ptr [rdi + rbp*4 + 128], ymm12
    vmovups     ymmword ptr [rdi + rbp*4 + 160], ymm13
    vmovups     ymmword ptr [rdi + rbp*4 + 192], ymm14
    vmovups     ymmword ptr [rdi + rbp*4 + 224], ymm15
    add         rbp, 64
    cmp         rbp, r8
    jb          ASMIE_L(fa_v64_d)

ASMIE_L(fa_v64_done):
    /* ---- 8-elem tail sweep for (v_head_dim % 64) & ~7 ---- */
    mov         r8, r9
    and         r8, -8
    cmp         rbp, r8
    jae         ASMIE_L(fa_v8_done)

ASMIE_L(fa_v8_d):
    cmp         qword ptr [rsp + 440], 0
    je          ASMIE_L(fa_v8_zero)
    vmulps      ymm8, ymm6, ymmword ptr [rdi + rbp*4]
    jmp         ASMIE_L(fa_v8_disp)
ASMIE_L(fa_v8_zero):
    vxorps      ymm8, ymm8, ymm8
ASMIE_L(fa_v8_disp):
    xor         rbx, rbx
    mov         eax, dword ptr [rsp + 468]
    cmp         eax, ASMIE_DTYPE_VAL_I8
    je          ASMIE_L(fa_v8_i8_j)
    cmp         eax, ASMIE_DTYPE_VAL_F16
    je          ASMIE_L(fa_v8_f16_j)
ASMIE_L(fa_v8_f32_j):
    vbroadcastss ymm7, dword ptr [rsp + rbx*4]
    mov         r14, [rsp + 128 + rbx*8]
    vfmadd231ps ymm8, ymm7, ymmword ptr [r14 + rbp*4]
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_v8_f32_j)
    jmp         ASMIE_L(fa_v8_store)
ASMIE_L(fa_v8_i8_j):
    vbroadcastss ymm7, dword ptr [rsp + rbx*4]
    mov         r14, [rsp + 128 + rbx*8]
    vpmovsxbd   ymm0, qword ptr [r14 + rbp]
    vcvtdq2ps   ymm0, ymm0
    vfmadd231ps ymm8, ymm7, ymm0
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_v8_i8_j)
    jmp         ASMIE_L(fa_v8_store)
ASMIE_L(fa_v8_f16_j):
    vbroadcastss ymm7, dword ptr [rsp + rbx*4]
    mov         r14, [rsp + 128 + rbx*8]
    vcvtph2ps   ymm0, xmmword ptr [r14 + rbp*2]
    vfmadd231ps ymm8, ymm7, ymm0
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_v8_f16_j)
ASMIE_L(fa_v8_store):
    vmovups     ymmword ptr [rdi + rbp*4], ymm8
    add         rbp, 8
    cmp         rbp, r8
    jb          ASMIE_L(fa_v8_d)

ASMIE_L(fa_v8_done):
    /* ---- 1-elem scalar tail sweep for v_head_dim % 8 ---- */
    cmp         rbp, r9
    jae         ASMIE_L(fa_tile_next)

ASMIE_L(fa_v1_d):
    cmp         qword ptr [rsp + 440], 0
    je          ASMIE_L(fa_v1_zero)
    vmulss      xmm8, xmm6, dword ptr [rdi + rbp*4]
    jmp         ASMIE_L(fa_v1_disp)
ASMIE_L(fa_v1_zero):
    vxorps      xmm8, xmm8, xmm8
ASMIE_L(fa_v1_disp):
    xor         rbx, rbx
    mov         eax, dword ptr [rsp + 468]
    cmp         eax, ASMIE_DTYPE_VAL_I8
    je          ASMIE_L(fa_v1_i8_j)
    cmp         eax, ASMIE_DTYPE_VAL_F16
    je          ASMIE_L(fa_v1_f16_j)
ASMIE_L(fa_v1_f32_j):
    vmovss      xmm7, dword ptr [rsp + rbx*4]
    mov         r14, [rsp + 128 + rbx*8]
    vfmadd231ss xmm8, xmm7, dword ptr [r14 + rbp*4]
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_v1_f32_j)
    jmp         ASMIE_L(fa_v1_store)
ASMIE_L(fa_v1_i8_j):
    vmovss      xmm7, dword ptr [rsp + rbx*4]
    mov         r14, [rsp + 128 + rbx*8]
    movsx       edx, byte ptr [r14 + rbp]
    vcvtsi2ss   xmm0, xmm0, edx
    vfmadd231ss xmm8, xmm7, xmm0
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_v1_i8_j)
    jmp         ASMIE_L(fa_v1_store)
ASMIE_L(fa_v1_f16_j):
    vmovss      xmm7, dword ptr [rsp + rbx*4]
    mov         r14, [rsp + 128 + rbx*8]
    movzx       edx, word ptr [r14 + rbp*2]
    vmovd       xmm0, edx
    vcvtph2ps   xmm0, xmm0
    vfmadd231ss xmm8, xmm7, xmm0
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(fa_v1_f16_j)
ASMIE_L(fa_v1_store):
    vmovss      dword ptr [rdi + rbp*4], xmm8
    inc         rbp
    cmp         rbp, r9
    jb          ASMIE_L(fa_v1_d)

ASMIE_L(fa_tile_next):
    add         qword ptr [rsp + 440], 32
    mov         rax, [rsp + 440]
    cmp         rax, [rsp + 408]
    jb          ASMIE_L(fa_tile_loop)

    /* ---- Final Deferred Normalization: out[0..v_head_dim-1] *= (1.0f / l) ---- */
    vmovss      xmm1, dword ptr [rsp + 460]
    vxorps      xmm0, xmm0, xmm0
    vucomiss    xmm1, xmm0
    jbe         ASMIE_L(fa_done)
    vmovss      xmm0, dword ptr [rip + ASMIE_L(m_exp_one)]
    vdivss      xmm0, xmm0, xmm1
    vbroadcastss ymm0, xmm0

    mov         rdi, [rsp + 384]
    mov         r9,  [rsp + 424]
    xor         rbp, rbp
    mov         r10, r9
    and         r10, -8
    shl         r10, 2
    test        r10, r10
    jz          ASMIE_L(fa_norm_t_chk)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_norm_8):
    vmulps      ymm1, ymm0, ymmword ptr [rdi + rbp]
    vmovups     ymmword ptr [rdi + rbp], ymm1
    add         rbp, 32
    cmp         rbp, r10
    jb          ASMIE_L(fa_norm_8)
ASMIE_L(fa_norm_t_chk):
    mov         r10, r9
    shl         r10, 2
    cmp         rbp, r10
    jae         ASMIE_L(fa_done)
ASMIE_L(fa_norm_1):
    vmulss      xmm1, xmm0, dword ptr [rdi + rbp]
    vmovss      dword ptr [rdi + rbp], xmm1
    add         rbp, 4
    cmp         rbp, r10
    jb          ASMIE_L(fa_norm_1)

ASMIE_L(fa_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 496
ASMIE_FUNC_END asmie_flash_attn_head_f32_avx2

/* ============================================================================
 * 8. void asmie_quantize_row_q8_0_avx2(void *dst_q8, const float *src, size_t n)
 *    Uses vpermq 0xD8 lane-order fix. Handles arbitrary n (zero-padded final block).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_quantize_row_q8_0_avx2
    ASMIE_X64_PROLOGUE 3, 0, 5, 1, 0        /* xmm0..xmm10 */

    test        rdx, rdx
    jz          ASMIE_L(qq8_done)

    vmovdqa     ymm8,  ymmword ptr [rip + ASMIE_L(m_abs_mask)]
    vmovaps     ymm9,  ymmword ptr [rip + ASMIE_L(m_f127)]
    vmovaps     ymm10, ymmword ptr [rip + ASMIE_L(m_neg_f127)]

    mov         r8, rdx
    shr         r8, 5                       /* full 32-elem blocks */
    mov         r9, rdx
    and         r9, 31                      /* tail elems (0..31) */
    test        r8, r8
    jz          ASMIE_L(qq8_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(qq8_blk):
    vmovups     ymm0, ymmword ptr [rsi +  0]
    vmovups     ymm1, ymmword ptr [rsi + 32]
    vmovups     ymm2, ymmword ptr [rsi + 64]
    vmovups     ymm3, ymmword ptr [rsi + 96]

    vandps      ymm4, ymm0, ymm8
    vandps      ymm5, ymm1, ymm8
    vmaxps      ymm4, ymm4, ymm5
    vandps      ymm5, ymm2, ymm8
    vandps      ymm6, ymm3, ymm8
    vmaxps      ymm5, ymm5, ymm6
    vmaxps      ymm4, ymm4, ymm5
    vextractf128 xmm5, ymm4, 1
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0x4E
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0xB1
    vmaxps      xmm4, xmm4, xmm5            /* absmax */

    vdivss      xmm5, xmm4, xmm9
    vcvtps2ph   xmm5, xmm5, 0
    vmovd       eax,  xmm5
    mov         word ptr [rdi + ASMIE_OFF_Q8_0_D], ax

    vxorps      xmm6, xmm6, xmm6
    vucomiss    xmm4, xmm6
    jbe         ASMIE_L(qq8_zero_id)
    vdivss      xmm6, xmm9, xmm4
ASMIE_L(qq8_zero_id):
    vbroadcastss ymm6, xmm6

    vmulps      ymm0, ymm0, ymm6
    vmulps      ymm1, ymm1, ymm6
    vmulps      ymm2, ymm2, ymm6
    vmulps      ymm3, ymm3, ymm6
    vmaxps      ymm0, ymm0, ymm10
    vminps      ymm0, ymm0, ymm9
    vmaxps      ymm1, ymm1, ymm10
    vminps      ymm1, ymm1, ymm9
    vmaxps      ymm2, ymm2, ymm10
    vminps      ymm2, ymm2, ymm9
    vmaxps      ymm3, ymm3, ymm10
    vminps      ymm3, ymm3, ymm9

    vcvtps2dq   ymm0, ymm0
    vcvtps2dq   ymm1, ymm1
    vcvtps2dq   ymm2, ymm2
    vcvtps2dq   ymm3, ymm3

    vpackssdw   ymm0, ymm0, ymm1
    vpermq      ymm0, ymm0, 0xD8
    vpackssdw   ymm2, ymm2, ymm3
    vpermq      ymm2, ymm2, 0xD8
    vpacksswb   ymm0, ymm0, ymm2
    vpermq      ymm0, ymm0, 0xD8
    vmovdqu     ymmword ptr [rdi + ASMIE_OFF_Q8_0_QS], ymm0

    add         rsi, 128
    add         rdi, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r8
    jnz         ASMIE_L(qq8_blk)

ASMIE_L(qq8_tail_chk):
    test        r9, r9
    jz          ASMIE_L(qq8_done)

    vxorps      xmm4, xmm4, xmm4
    xor         rax, rax
ASMIE_L(qq8_t_max):
    vmovss      xmm0, dword ptr [rsi + rax*4]
    vandps      xmm0, xmm0, xmm8
    vmaxss      xmm4, xmm4, xmm0
    inc         rax
    cmp         rax, r9
    jb          ASMIE_L(qq8_t_max)

    vdivss      xmm5, xmm4, xmm9
    vcvtps2ph   xmm5, xmm5, 0
    vmovd       eax,  xmm5
    mov         word ptr [rdi + ASMIE_OFF_Q8_0_D], ax

    vxorps      xmm6, xmm6, xmm6
    vucomiss    xmm4, xmm6
    jbe         ASMIE_L(qq8_t_zid)
    vdivss      xmm6, xmm9, xmm4
ASMIE_L(qq8_t_zid):
    xor         rax, rax
ASMIE_L(qq8_t_q):
    vmulss      xmm0, xmm6, dword ptr [rsi + rax*4]
    vmaxss      xmm0, xmm0, xmm10
    vminss      xmm0, xmm0, xmm9
    vcvtss2si   ecx, xmm0
    mov         byte ptr [rdi + ASMIE_OFF_Q8_0_QS + rax], cl
    inc         rax
    cmp         rax, r9
    jb          ASMIE_L(qq8_t_q)

ASMIE_L(qq8_t_zpad):
    cmp         rax, 32
    jae         ASMIE_L(qq8_done)
    mov         byte ptr [rdi + ASMIE_OFF_Q8_0_QS + rax], 0
    inc         rax
    jmp         ASMIE_L(qq8_t_zpad)

ASMIE_L(qq8_done):
    ASMIE_X64_EPILOGUE 0, 5, 1, 0
ASMIE_FUNC_END asmie_quantize_row_q8_0_avx2

/* ============================================================================
 * 8b. void asmie_quantize_row_q8_k_avx2(void *dst_q8k, const float *src, size_t n)
 *     256-element Q8_K super-block quantizer (292B: float d + int8 qs[256] +
 *     int16 bsums[16]). Computes bsums[16] directly from live quantized ymm0
 *     registers via vpmaddubsw(ones_u8) + 3x vphaddw! Handles arbitrary n tails.
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_quantize_row_q8_k_avx2
    ASMIE_X64_PROLOGUE 3, 0, 7, 1, 0        /* xmm0..xmm12 */

    test        rdx, rdx
    jz          ASMIE_L(qq8k_done)

    vmovdqa     ymm8,  ymmword ptr [rip + ASMIE_L(m_abs_mask)]
    vmovaps     ymm9,  ymmword ptr [rip + ASMIE_L(m_f127)]
    vmovaps     ymm10, ymmword ptr [rip + ASMIE_L(m_neg_f127)]
    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(m_ones_u8)]

    mov         r8, rdx
    shr         r8, 8                       /* full 256-elem blocks */
    test        r8, r8
    jz          ASMIE_L(qq8k_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(qq8k_blk):
    /* Pass 1: absmax across 256 floats (8 iterations of 32) */
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    xor         rax, rax

ASMIE_ALIGN_LOOP
ASMIE_L(qq8k_p1):
    vandps      ymm4, ymm8, ymmword ptr [rsi + rax +  0]
    vandps      ymm5, ymm8, ymmword ptr [rsi + rax + 32]
    vandps      ymm6, ymm8, ymmword ptr [rsi + rax + 64]
    vandps      ymm7, ymm8, ymmword ptr [rsi + rax + 96]
    vmaxps      ymm0, ymm0, ymm4
    vmaxps      ymm1, ymm1, ymm5
    vmaxps      ymm2, ymm2, ymm6
    vmaxps      ymm3, ymm3, ymm7
    add         rax, 128
    cmp         rax, 1024
    jb          ASMIE_L(qq8k_p1)

    vmaxps      ymm0, ymm0, ymm1
    vmaxps      ymm2, ymm2, ymm3
    vmaxps      ymm0, ymm0, ymm2
    vextractf128 xmm4, ymm0, 1
    vmaxps      xmm0, xmm0, xmm4
    vshufps     xmm4, xmm0, xmm0, 0x4E
    vmaxps      xmm0, xmm0, xmm4
    vshufps     xmm4, xmm0, xmm0, 0xB1
    vmaxps      xmm0, xmm0, xmm4            /* xmm0[0] = absmax */

    /* d = absmax / 127.0f (FP32) */
    vdivss      xmm4, xmm0, xmm9
    vmovss      dword ptr [rdi + ASMIE_OFF_Q8_K_D], xmm4

    vxorps      xmm12, xmm12, xmm12
    vucomiss    xmm0, xmm12
    jbe         ASMIE_L(qq8k_zero_id)
    vdivss      xmm12, xmm9, xmm0
ASMIE_L(qq8k_zero_id):
    vbroadcastss ymm12, xmm12               /* id */

    /* Pass 2: 8 chunks of 32 floats -> qs[32*c] + bsums[2*c, 2*c+1] */
    xor         rax, rax                    /* c = 0..7 */
    lea         r9,  [rdi + ASMIE_OFF_Q8_K_QS]
    lea         r10, [rdi + ASMIE_OFF_Q8_K_BSUMS]

ASMIE_ALIGN_LOOP
ASMIE_L(qq8k_p2):
    mov         r11, rax
    shl         r11, 7                      /* c * 128 bytes in src */
    vmulps      ymm0, ymm12, ymmword ptr [rsi + r11 +  0]
    vmulps      ymm1, ymm12, ymmword ptr [rsi + r11 + 32]
    vmulps      ymm2, ymm12, ymmword ptr [rsi + r11 + 64]
    vmulps      ymm3, ymm12, ymmword ptr [rsi + r11 + 96]

    vmaxps      ymm0, ymm0, ymm10
    vminps      ymm0, ymm0, ymm9
    vmaxps      ymm1, ymm1, ymm10
    vminps      ymm1, ymm1, ymm9
    vmaxps      ymm2, ymm2, ymm10
    vminps      ymm2, ymm2, ymm9
    vmaxps      ymm3, ymm3, ymm10
    vminps      ymm3, ymm3, ymm9

    vcvtps2dq   ymm0, ymm0
    vcvtps2dq   ymm1, ymm1
    vcvtps2dq   ymm2, ymm2
    vcvtps2dq   ymm3, ymm3

    vpackssdw   ymm0, ymm0, ymm1
    vpermq      ymm0, ymm0, 0xD8
    vpackssdw   ymm2, ymm2, ymm3
    vpermq      ymm2, ymm2, 0xD8
    vpacksswb   ymm0, ymm0, ymm2
    vpermq      ymm0, ymm0, 0xD8            /* 32 contiguous int8s */
    vmovdqu     ymmword ptr [r9], ymm0

    /* Compute 2 x 16-elem exact int16 bsums directly from ymm0! */
    vpmaddubsw  ymm4, ymm11, ymm0           /* 8 x s16 (lo) | 8 x s16 (hi) */
    vphaddw     ymm4, ymm4, ymm4            /* 4 x s16      | 4 x s16 */
    vphaddw     ymm4, ymm4, ymm4            /* 2 x s16      | 2 x s16 */
    vphaddw     ymm4, ymm4, ymm4            /* bsum[2c]     | bsum[2c+1] */
    vpextrw     word ptr [r10 + 0], xmm4, 0
    vextracti128 xmm5, ymm4, 1
    vpextrw     word ptr [r10 + 2], xmm5, 0

    add         r9,  32
    add         r10, 4
    inc         rax
    cmp         rax, 8
    jb          ASMIE_L(qq8k_p2)

    add         rsi, 1024
    add         rdi, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         r8
    jnz         ASMIE_L(qq8k_blk)

ASMIE_L(qq8k_tail_chk):
    and         rdx, 255                    /* rem = n % 256 */
    jz          ASMIE_L(qq8k_done)

    /* Scalar zero-padded tail block for non-multiple-of-256 n */
    vxorps      xmm0, xmm0, xmm0            /* absmax */
    xor         rax, rax
ASMIE_L(qq8k_t_max):
    vmovss      xmm1, dword ptr [rsi + rax*4]
    vandps      xmm1, xmm1, xmm8
    vmaxss      xmm0, xmm0, xmm1
    inc         rax
    cmp         rax, rdx
    jb          ASMIE_L(qq8k_t_max)

    vdivss      xmm4, xmm0, xmm9
    vmovss      dword ptr [rdi + ASMIE_OFF_Q8_K_D], xmm4
    vxorps      xmm12, xmm12, xmm12
    vucomiss    xmm0, xmm12
    jbe         ASMIE_L(qq8k_t_zid)
    vdivss      xmm12, xmm9, xmm0
ASMIE_L(qq8k_t_zid):
    xor         r8, r8                      /* sb = 0..15 */
ASMIE_L(qq8k_t_sb):
    xor         r9d, r9d                    /* bsum */
    xor         r10, r10                    /* j = 0..15 */
ASMIE_L(qq8k_t_j):
    mov         rax, r8
    shl         rax, 4
    add         rax, r10                    /* idx = sb*16 + j */
    xor         ecx, ecx
    cmp         rax, rdx
    jae         ASMIE_L(qq8k_t_st)
    vmulss      xmm1, xmm12, dword ptr [rsi + rax*4]
    vmaxss      xmm1, xmm1, xmm10
    vminss      xmm1, xmm1, xmm9
    vcvtss2si   ecx, xmm1
ASMIE_L(qq8k_t_st):
    mov         byte ptr [rdi + ASMIE_OFF_Q8_K_QS + rax], cl
    add         r9d, ecx
    inc         r10
    cmp         r10, 16
    jb          ASMIE_L(qq8k_t_j)
    mov         word ptr [rdi + ASMIE_OFF_Q8_K_BSUMS + r8*2], r9w
    inc         r8
    cmp         r8, 16
    jb          ASMIE_L(qq8k_t_sb)

ASMIE_L(qq8k_done):
    ASMIE_X64_EPILOGUE 0, 7, 1, 0
ASMIE_FUNC_END asmie_quantize_row_q8_k_avx2

/* ============================================================================
 * 9. void asmie_dequantize_row_q4_0_avx2(float *dst, const void *src_q4, size_t n)
 *    Handles arbitrary n (exact tail without OOB writes on n % 32 != 0).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_dequantize_row_q4_0_avx2
    ASMIE_X64_PROLOGUE 3, 0, 2, 1, 0        /* xmm0..xmm7 */

    test        rdx, rdx
    jz          ASMIE_L(dq4_done)

    mov         r8, rdx
    shr         r8, 5                       /* full 32-elem blocks */
    mov         r9, rdx
    and         r9, 31                      /* tail elems (0..31) */
    test        r8, r8
    jz          ASMIE_L(dq4_tail_chk)

    vmovdqa     xmm6, xmmword ptr [rip + ASMIE_L(m_mask_0f)]
    vmovdqa     xmm7, xmmword ptr [rip + ASMIE_L(m_bias_8)]

ASMIE_ALIGN_LOOP
ASMIE_L(dq4_blk):
    movzx       eax, word ptr [rsi + ASMIE_OFF_Q4_0_D]
    vmovd       xmm0, eax
    vcvtph2ps   xmm0, xmm0
    vbroadcastss ymm0, xmm0                 /* d */

    vmovdqu     xmm1, xmmword ptr [rsi + ASMIE_OFF_Q4_0_QS]
    vpand       xmm2, xmm1, xmm6
    vpsubb      xmm2, xmm2, xmm7            /* s8 w[0..15] */
    vpsrlw      xmm3, xmm1, 4
    vpand       xmm3, xmm3, xmm6
    vpsubb      xmm3, xmm3, xmm7            /* s8 w[16..31] */

    vpmovsxbd   ymm4, xmm2                  /* w[0..7] */
    vpsrldq     xmm5, xmm2, 8
    vpmovsxbd   ymm5, xmm5                  /* w[8..15] */
    vcvtdq2ps   ymm4, ymm4
    vcvtdq2ps   ymm5, ymm5
    vmulps      ymm4, ymm4, ymm0
    vmulps      ymm5, ymm5, ymm0
    vmovups     ymmword ptr [rdi +  0], ymm4
    vmovups     ymmword ptr [rdi + 32], ymm5

    vpmovsxbd   ymm4, xmm3                  /* w[16..23] */
    vpsrldq     xmm5, xmm3, 8
    vpmovsxbd   ymm5, xmm5                  /* w[24..31] */
    vcvtdq2ps   ymm4, ymm4
    vcvtdq2ps   ymm5, ymm5
    vmulps      ymm4, ymm4, ymm0
    vmulps      ymm5, ymm5, ymm0
    vmovups     ymmword ptr [rdi + 64], ymm4
    vmovups     ymmword ptr [rdi + 96], ymm5

    add         rsi, ASMIE_SIZEOF_BLOCK_Q4_0
    add         rdi, 128
    dec         r8
    jnz         ASMIE_L(dq4_blk)

ASMIE_L(dq4_tail_chk):
    test        r9, r9
    jz          ASMIE_L(dq4_done)

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q4_0_D]
    vmovd       xmm0, eax
    vcvtph2ps   xmm0, xmm0                  /* d */

    mov         r10, r9
    cmp         r10, 16
    jbe         ASMIE_L(dq4_t_lo_init)
    mov         r10, 16
ASMIE_L(dq4_t_lo_init):
    xor         rax, rax
ASMIE_L(dq4_t_lo):
    movzx       ecx, byte ptr [rsi + ASMIE_OFF_Q4_0_QS + rax]
    and         ecx, 0x0F
    sub         ecx, 8
    vcvtsi2ss   xmm1, xmm1, ecx
    vmulss      xmm1, xmm1, xmm0
    vmovss      dword ptr [rdi + rax*4], xmm1
    inc         rax
    cmp         rax, r10
    jb          ASMIE_L(dq4_t_lo)

    cmp         r9, 16
    jbe         ASMIE_L(dq4_done)
    xor         rax, rax                    /* j = 0 .. r9 - 17 */
    sub         r9, 16
ASMIE_L(dq4_t_hi):
    movzx       ecx, byte ptr [rsi + ASMIE_OFF_Q4_0_QS + rax]
    shr         ecx, 4
    sub         ecx, 8
    vcvtsi2ss   xmm1, xmm1, ecx
    vmulss      xmm1, xmm1, xmm0
    vmovss      dword ptr [rdi + rax*4 + 64], xmm1
    inc         rax
    cmp         rax, r9
    jb          ASMIE_L(dq4_t_hi)

ASMIE_L(dq4_done):
    ASMIE_X64_EPILOGUE 0, 2, 1, 0
ASMIE_FUNC_END asmie_dequantize_row_q4_0_avx2

/* ============================================================================
 * 10. void asmie_dequantize_row_q8_0_avx2(float *dst, const void *src_q8, size_t n)
 *     Handles arbitrary n (exact tail without OOB writes on n % 32 != 0).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_dequantize_row_q8_0_avx2
    ASMIE_X64_PROLOGUE 3, 0, 0, 1, 0        /* xmm0..xmm4 */

    test        rdx, rdx
    jz          ASMIE_L(dq8_done)

    mov         r8, rdx
    shr         r8, 5                       /* full 32-elem blocks */
    mov         r9, rdx
    and         r9, 31                      /* tail elems (0..31) */
    test        r8, r8
    jz          ASMIE_L(dq8_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(dq8_blk):
    movzx       eax, word ptr [rsi + ASMIE_OFF_Q8_0_D]
    vmovd       xmm0, eax
    vcvtph2ps   xmm0, xmm0
    vbroadcastss ymm0, xmm0

    vpmovsxbd   ymm1, qword ptr [rsi + ASMIE_OFF_Q8_0_QS +  0]
    vpmovsxbd   ymm2, qword ptr [rsi + ASMIE_OFF_Q8_0_QS +  8]
    vpmovsxbd   ymm3, qword ptr [rsi + ASMIE_OFF_Q8_0_QS + 16]
    vpmovsxbd   ymm4, qword ptr [rsi + ASMIE_OFF_Q8_0_QS + 24]
    vcvtdq2ps   ymm1, ymm1
    vcvtdq2ps   ymm2, ymm2
    vcvtdq2ps   ymm3, ymm3
    vcvtdq2ps   ymm4, ymm4
    vmulps      ymm1, ymm1, ymm0
    vmulps      ymm2, ymm2, ymm0
    vmulps      ymm3, ymm3, ymm0
    vmulps      ymm4, ymm4, ymm0
    vmovups     ymmword ptr [rdi +  0], ymm1
    vmovups     ymmword ptr [rdi + 32], ymm2
    vmovups     ymmword ptr [rdi + 64], ymm3
    vmovups     ymmword ptr [rdi + 96], ymm4

    add         rsi, ASMIE_SIZEOF_BLOCK_Q8_0
    add         rdi, 128
    dec         r8
    jnz         ASMIE_L(dq8_blk)

ASMIE_L(dq8_tail_chk):
    test        r9, r9
    jz          ASMIE_L(dq8_done)

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q8_0_D]
    vmovd       xmm0, eax
    vcvtph2ps   xmm0, xmm0
    xor         rax, rax
ASMIE_L(dq8_t_lp):
    movsx       ecx, byte ptr [rsi + ASMIE_OFF_Q8_0_QS + rax]
    vcvtsi2ss   xmm1, xmm1, ecx
    vmulss      xmm1, xmm1, xmm0
    vmovss      dword ptr [rdi + rax*4], xmm1
    inc         rax
    cmp         rax, r9
    jb          ASMIE_L(dq8_t_lp)

ASMIE_L(dq8_done):
    ASMIE_X64_EPILOGUE 0, 0, 1, 0
ASMIE_FUNC_END asmie_dequantize_row_q8_0_avx2

/* ============================================================================
 * 11. void asmie_dequantize_row_f16_avx2(float *dst, const uint16_t *src, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_dequantize_row_f16_avx2
    ASMIE_X64_PROLOGUE 3, 0, 0, 1, 0        /* xmm0..xmm3 */

    xor         rax, rax
    mov         r8, rdx
    and         r8, -32
    test        r8, r8
    jz          ASMIE_L(dqf16_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(dqf16_32):
    vcvtph2ps   ymm0, xmmword ptr [rsi + rax*2 +  0]
    vcvtph2ps   ymm1, xmmword ptr [rsi + rax*2 + 16]
    vcvtph2ps   ymm2, xmmword ptr [rsi + rax*2 + 32]
    vcvtph2ps   ymm3, xmmword ptr [rsi + rax*2 + 48]
    vmovups     ymmword ptr [rdi + rax*4 +  0], ymm0
    vmovups     ymmword ptr [rdi + rax*4 + 32], ymm1
    vmovups     ymmword ptr [rdi + rax*4 + 64], ymm2
    vmovups     ymmword ptr [rdi + rax*4 + 96], ymm3
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(dqf16_32)

ASMIE_L(dqf16_rem8):
    mov         r8, rdx
    and         r8, -8
    cmp         rax, r8
    jae         ASMIE_L(dqf16_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(dqf16_8):
    vcvtph2ps   ymm0, xmmword ptr [rsi + rax*2]
    vmovups     ymmword ptr [rdi + rax*4], ymm0
    add         rax, 8
    cmp         rax, r8
    jb          ASMIE_L(dqf16_8)

ASMIE_L(dqf16_tail_chk):
    cmp         rax, rdx
    jae         ASMIE_L(dqf16_done)

ASMIE_L(dqf16_tail):
    movzx       ecx, word ptr [rsi + rax*2]
    vmovd       xmm0, ecx
    vcvtph2ps   xmm0, xmm0
    vmovss      dword ptr [rdi + rax*4], xmm0
    inc         rax
    cmp         rax, rdx
    jb          ASMIE_L(dqf16_tail)

ASMIE_L(dqf16_done):
    ASMIE_X64_EPILOGUE 0, 0, 1, 0
ASMIE_FUNC_END asmie_dequantize_row_f16_avx2

/* ============================================================================
 * 12. void asmie_dequantize_row_bf16_avx2(float *dst, const uint16_t *src, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_dequantize_row_bf16_avx2
    ASMIE_X64_PROLOGUE 3, 0, 0, 1, 0        /* xmm0..xmm3 */

    xor         rax, rax
    mov         r8, rdx
    and         r8, -32
    test        r8, r8
    jz          ASMIE_L(dqbf16_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(dqbf16_32):
    vpmovzxwd   ymm0, xmmword ptr [rsi + rax*2 +  0]
    vpmovzxwd   ymm1, xmmword ptr [rsi + rax*2 + 16]
    vpmovzxwd   ymm2, xmmword ptr [rsi + rax*2 + 32]
    vpmovzxwd   ymm3, xmmword ptr [rsi + rax*2 + 48]
    vpslld      ymm0, ymm0, 16
    vpslld      ymm1, ymm1, 16
    vpslld      ymm2, ymm2, 16
    vpslld      ymm3, ymm3, 16
    vmovups     ymmword ptr [rdi + rax*4 +  0], ymm0
    vmovups     ymmword ptr [rdi + rax*4 + 32], ymm1
    vmovups     ymmword ptr [rdi + rax*4 + 64], ymm2
    vmovups     ymmword ptr [rdi + rax*4 + 96], ymm3
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(dqbf16_32)

ASMIE_L(dqbf16_rem8):
    mov         r8, rdx
    and         r8, -8
    cmp         rax, r8
    jae         ASMIE_L(dqbf16_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(dqbf16_8):
    vpmovzxwd   ymm0, xmmword ptr [rsi + rax*2]
    vpslld      ymm0, ymm0, 16
    vmovups     ymmword ptr [rdi + rax*4], ymm0
    add         rax, 8
    cmp         rax, r8
    jb          ASMIE_L(dqbf16_8)

ASMIE_L(dqbf16_tail_chk):
    cmp         rax, rdx
    jae         ASMIE_L(dqbf16_done)

ASMIE_L(dqbf16_tail):
    movzx       ecx, word ptr [rsi + rax*2]
    shl         ecx, 16
    mov         dword ptr [rdi + rax*4], ecx
    inc         rax
    cmp         rax, rdx
    jb          ASMIE_L(dqbf16_tail)

ASMIE_L(dqbf16_done):
    ASMIE_X64_EPILOGUE 0, 0, 1, 0
ASMIE_FUNC_END asmie_dequantize_row_bf16_avx2

/* ============================================================================
 * 13. void asmie_vec_add_f32_avx2(float *dst, const float *a, const float *b, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_add_f32_avx2
    ASMIE_X64_PROLOGUE 4, 0, 0, 1, 0        /* xmm0..xmm3 */

    xor         rax, rax
    mov         r8, rcx
    and         r8, -32
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(vadd_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(vadd_32):
    vmovups     ymm0, ymmword ptr [rsi + rax +  0]
    vmovups     ymm1, ymmword ptr [rsi + rax + 32]
    vmovups     ymm2, ymmword ptr [rsi + rax + 64]
    vmovups     ymm3, ymmword ptr [rsi + rax + 96]
    vaddps      ymm0, ymm0, ymmword ptr [rdx + rax +  0]
    vaddps      ymm1, ymm1, ymmword ptr [rdx + rax + 32]
    vaddps      ymm2, ymm2, ymmword ptr [rdx + rax + 64]
    vaddps      ymm3, ymm3, ymmword ptr [rdx + rax + 96]
    vmovups     ymmword ptr [rdi + rax +  0], ymm0
    vmovups     ymmword ptr [rdi + rax + 32], ymm1
    vmovups     ymmword ptr [rdi + rax + 64], ymm2
    vmovups     ymmword ptr [rdi + rax + 96], ymm3
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(vadd_32)

ASMIE_L(vadd_rem8):
    mov         r8, rcx
    and         r8, -8
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(vadd_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(vadd_8):
    vmovups     ymm0, ymmword ptr [rsi + rax]
    vaddps      ymm0, ymm0, ymmword ptr [rdx + rax]
    vmovups     ymmword ptr [rdi + rax], ymm0
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(vadd_8)

ASMIE_L(vadd_tail_chk):
    shl         rcx, 2
    cmp         rax, rcx
    jae         ASMIE_L(vadd_done)

ASMIE_L(vadd_tail):
    vmovss      xmm0, dword ptr [rsi + rax]
    vaddss      xmm0, xmm0, dword ptr [rdx + rax]
    vmovss      dword ptr [rdi + rax], xmm0
    add         rax, 4
    cmp         rax, rcx
    jb          ASMIE_L(vadd_tail)

ASMIE_L(vadd_done):
    ASMIE_X64_EPILOGUE 0, 0, 1, 0
ASMIE_FUNC_END asmie_vec_add_f32_avx2

/* ============================================================================
 * 14. void asmie_vec_fma_scale_f32_avx2(float *dst, const float *x, size_t n, float scale)
 *     dst[i] += x[i] * scale (3P + 1F in xmm0)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_fma_scale_f32_avx2
    ASMIE_X64_PROLOGUE_3P_1F 0, 0, 1, 0     /* xmm0..xmm4 */

    vbroadcastss ymm0, xmm0
    xor         rax, rax
    mov         r8, rdx
    and         r8, -32
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(vfmas_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(vfmas_32):
    vmovups     ymm1, ymmword ptr [rdi + rax +  0]
    vmovups     ymm2, ymmword ptr [rdi + rax + 32]
    vmovups     ymm3, ymmword ptr [rdi + rax + 64]
    vmovups     ymm4, ymmword ptr [rdi + rax + 96]
    vfmadd231ps ymm1, ymm0, ymmword ptr [rsi + rax +  0]
    vfmadd231ps ymm2, ymm0, ymmword ptr [rsi + rax + 32]
    vfmadd231ps ymm3, ymm0, ymmword ptr [rsi + rax + 64]
    vfmadd231ps ymm4, ymm0, ymmword ptr [rsi + rax + 96]
    vmovups     ymmword ptr [rdi + rax +  0], ymm1
    vmovups     ymmword ptr [rdi + rax + 32], ymm2
    vmovups     ymmword ptr [rdi + rax + 64], ymm3
    vmovups     ymmword ptr [rdi + rax + 96], ymm4
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(vfmas_32)

ASMIE_L(vfmas_rem8):
    mov         r8, rdx
    and         r8, -8
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(vfmas_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(vfmas_8):
    vmovups     ymm1, ymmword ptr [rdi + rax]
    vfmadd231ps ymm1, ymm0, ymmword ptr [rsi + rax]
    vmovups     ymmword ptr [rdi + rax], ymm1
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(vfmas_8)

ASMIE_L(vfmas_tail_chk):
    shl         rdx, 2
    cmp         rax, rdx
    jae         ASMIE_L(vfmas_done)

ASMIE_L(vfmas_tail):
    vmovss      xmm1, dword ptr [rdi + rax]
    vfmadd231ss xmm1, xmm0, dword ptr [rsi + rax]
    vmovss      dword ptr [rdi + rax], xmm1
    add         rax, 4
    cmp         rax, rdx
    jb          ASMIE_L(vfmas_tail)

ASMIE_L(vfmas_done):
    ASMIE_X64_EPILOGUE 0, 0, 1, 0
ASMIE_FUNC_END asmie_vec_fma_scale_f32_avx2

/* ----------------------------------------------------------------------------
 * Read-only 32-byte aligned constants
 * ---------------------------------------------------------------------------- */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_32
ASMIE_L(m_abs_mask):
    .fill 8, 4, 0x7FFFFFFF
ASMIE_L(m_signbit):
    .fill 8, 4, 0x80000000
ASMIE_L(m_f127):
    .fill 8, 4, 0x42FE0000                  /* +127.0f */
ASMIE_L(m_neg_f127):
    .fill 8, 4, 0xC2FE0000                  /* -127.0f */
ASMIE_L(m_ones_u8):
    .fill 32, 1, 0x01
ASMIE_L(m_exp_lo):
    .fill 8, 4, ASMIE_EXPF_LO_HEX
ASMIE_L(m_exp_hi):
    .fill 8, 4, ASMIE_EXPF_HI_HEX
ASMIE_L(m_exp_log2e):
    .fill 8, 4, ASMIE_EXPF_LOG2E_HEX
ASMIE_L(m_exp_magic):
    .fill 8, 4, ASMIE_EXPF_MAGIC_HEX
ASMIE_L(m_exp_ln2_hi):
    .fill 8, 4, ASMIE_EXPF_LN2_HI_HEX
ASMIE_L(m_exp_ln2_lo):
    .fill 8, 4, ASMIE_EXPF_LN2_LO_HEX
ASMIE_L(m_exp_c6):
    .fill 8, 4, ASMIE_EXPF_C6_HEX
ASMIE_L(m_exp_c5):
    .fill 8, 4, ASMIE_EXPF_C5_HEX
ASMIE_L(m_exp_c4):
    .fill 8, 4, ASMIE_EXPF_C4_HEX
ASMIE_L(m_exp_c3):
    .fill 8, 4, ASMIE_EXPF_C3_HEX
ASMIE_L(m_exp_c2):
    .fill 8, 4, ASMIE_EXPF_C2_HEX
ASMIE_L(m_exp_one):
    .fill 8, 4, ASMIE_EXPF_ONE_HEX
ASMIE_L(m_exp_bias127):
    .fill 8, 4, ASMIE_EXPF_BIAS_INT

ASMIE_ALIGN_16
ASMIE_L(m_mask_0f):
    .fill 16, 1, 0x0F
ASMIE_L(m_bias_8):
    .fill 16, 1, 8
ASMIE_L(m_neg_two):
    .long 0xC0000000                        /* -2.0f */
ASMIE_L(m_neg_fltmax):
    .long 0xFF7FFFFF                        /* -FLT_MAX */

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
