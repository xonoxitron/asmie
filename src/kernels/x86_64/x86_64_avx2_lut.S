/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_avx2_lut.S
 *
 * Novel T-MAC / BitNet b1.58 (TQ1_58) Register-LUT Assembly Engine for x86-64
 * AVX2 + FMA + F16C (ZERO multipliers in the inner matmul loop!):
 *
 *   - asmie_lut_build_tq1_58_avx2          : AVX2 7-bit [-63,+63] pair-LUT builder
 *   - asmie_vec_dot_tq1_58_lut_avx2        : Row-major 34B block dot product
 *   - asmie_gemv_tq1_58_lut_avx2           : 16x128 tile 14-insn vpshufb GEMV
 *   - asmie_fused_gate_up_swiglu_tq1_58_avx2 : Lockstep 16-row fused Gate+Up SwiGLU
 *
 * Mathematical zero-overflow invariants:
 *   - Activations quantized to q[i] in [-63, +63] -> |q_a +/- q_b| <= 126 <= 127 (i8)
 *   - 64 pairs summed per 128-elem block -> |sum| <= 8064 < 32767 (i16)
 *   - vpmaddubsw(ones_u8, signed_lut_pairs) places unsigned 0x01 in src1!
 *
 * Strict SysV AMD64 & Microsoft Win64 ABI compliance; vzeroupper on all exits.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* ----------------------------------------------------------------------------
 * Helper Macro: Inline 8-lane Cody-Waite Degree-6 SwiGLU on ymm_g, ymm_u -> ymm_g
 *   Computes: ymm_g = (ymm_g * ymm_u) / (1.0f + expf(-ymm_g))
 *   Clobbers: ymm10, ymm11, ymm12, ymm13, ymm14, ymm15
 * ---------------------------------------------------------------------------- */
.macro ASMIE_AVX2_SWIGLU_YMM ymm_g, ymm_u
    vxorps      ymm10, \ymm_g, ymmword ptr [rip + ASMIE_L(lut_signbit)] /* -g */
    vmaxps      ymm10, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_lo)]
    vminps      ymm10, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_hi)]
    vmovaps     ymm11, ymmword ptr [rip + ASMIE_L(lut_exp_magic)]
    vfmadd231ps ymm11, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_log2e)]
    vsubps      ymm12, ymm11, ymmword ptr [rip + ASMIE_L(lut_exp_magic)]
    vpaddd      ymm11, ymm11, ymmword ptr [rip + ASMIE_L(lut_exp_bias127)]
    vpslld      ymm11, ymm11, 23                                        /* 2^k */
    vfnmadd231ps ymm10, ymm12, ymmword ptr [rip + ASMIE_L(lut_exp_ln2_hi)]
    vfnmadd231ps ymm10, ymm12, ymmword ptr [rip + ASMIE_L(lut_exp_ln2_lo)]
    vmovaps     ymm13, ymmword ptr [rip + ASMIE_L(lut_exp_c6)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_c5)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_c4)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_c3)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_c2)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_one)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_one)]
    vmulps      ymm13, ymm13, ymm11                                     /* exp(-g) */
    vaddps      ymm13, ymm13, ymmword ptr [rip + ASMIE_L(lut_exp_one)]  /* 1+exp(-g) */
    vmulps      \ymm_g, \ymm_g, \ymm_u
    vdivps      \ymm_g, \ymm_g, ymm13
.endm

/* ============================================================================
 * 1. void asmie_lut_build_tq1_58_avx2(void *lut_out, const float *x, size_t k)
 *    Builds k/128 `asmie_lut_block_tq1_58_t` (1056B) blocks using AVX2 vpsignb.
 *    ARG1=rdi(lut_out), ARG2=rsi(x), ARG3=rdx(k)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_lut_build_tq1_58_avx2
    /* Local stack (32B): holds 32 quantized int8s for current 32-elem chunk */
    ASMIE_X64_PROLOGUE 3, 0, 10, 1, 32      /* xmm0..xmm15 */

    shr         rdx, 7                      /* nb = k / 128 */
    test        rdx, rdx
    jz          ASMIE_L(lut_bld_done)

    vmovdqa     ymm8,  ymmword ptr [rip + ASMIE_L(lut_abs_mask)]
    vmovaps     ymm9,  ymmword ptr [rip + ASMIE_L(lut_f63)]
    vmovdqa     ymm10, ymmword ptr [rip + ASMIE_L(lut_sign_a)]
    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(lut_sign_b)]
    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(lut_shuf_a)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(lut_shuf_b)]
    vmovaps     ymm14, ymmword ptr [rip + ASMIE_L(lut_neg_f63)]

ASMIE_ALIGN_LOOP
ASMIE_L(lut_bld_blk):
    /* ---- Pass 1: absmax & sum_x across 128 floats (4 iterations of 32) ---- */
    vxorps      ymm0, ymm0, ymm0            /* absmax acc 0 */
    vxorps      ymm1, ymm1, ymm1            /* absmax acc 1 */
    vxorps      ymm2, ymm2, ymm2            /* sum acc 0 */
    vxorps      ymm3, ymm3, ymm3            /* sum acc 1 */
    xor         rax, rax                    /* byte offset 0..512 step 128 */

ASMIE_ALIGN_LOOP
ASMIE_L(lut_bld_p1):
    vmovups     ymm4, ymmword ptr [rsi + rax +  0]
    vmovups     ymm5, ymmword ptr [rsi + rax + 32]
    vmovups     ymm6, ymmword ptr [rsi + rax + 64]
    vmovups     ymm7, ymmword ptr [rsi + rax + 96]

    vaddps      ymm2, ymm2, ymm4
    vaddps      ymm3, ymm3, ymm5
    vaddps      ymm2, ymm2, ymm6
    vaddps      ymm3, ymm3, ymm7

    vandps      ymm4, ymm4, ymm8
    vandps      ymm5, ymm5, ymm8
    vandps      ymm6, ymm6, ymm8
    vandps      ymm7, ymm7, ymm8
    vmaxps      ymm0, ymm0, ymm4
    vmaxps      ymm1, ymm1, ymm5
    vmaxps      ymm0, ymm0, ymm6
    vmaxps      ymm1, ymm1, ymm7

    add         rax, 128
    cmp         rax, 512
    jb          ASMIE_L(lut_bld_p1)

    /* Reduce absmax -> xmm0[0] */
    vmaxps      ymm0, ymm0, ymm1
    vextractf128 xmm4, ymm0, 1
    vmaxps      xmm0, xmm0, xmm4
    vshufps     xmm4, xmm0, xmm0, 0x4E
    vmaxps      xmm0, xmm0, xmm4
    vshufps     xmm4, xmm0, xmm0, 0xB1
    vmaxps      xmm0, xmm0, xmm4            /* xmm0[0] = absmax */

    /* Reduce sum_x -> xmm2[0] */
    vaddps      ymm2, ymm2, ymm3
    vextractf128 xmm4, ymm2, 1
    vaddps      xmm2, xmm2, xmm4
    vhaddps     xmm2, xmm2, xmm2
    vhaddps     xmm2, xmm2, xmm2            /* xmm2[0] = sum_x */

    /* Store d = absmax / 63.0f, sum_x, and zero pad[24] */
    vdivss      xmm4, xmm0, xmm9            /* d = absmax / 63.0f */
    vmovss      dword ptr [rdi + ASMIE_OFF_TQ1_58_LUT_D], xmm4
    vmovss      dword ptr [rdi + ASMIE_OFF_TQ1_58_LUT_SUM_X], xmm2
    vxorps      xmm5, xmm5, xmm5
    vmovups     xmmword ptr [rdi + 1032], xmm5
    vmovq       qword ptr [rdi + 1048], xmm5

    /* Compute inv_d = (absmax > 0) ? (63.0f / absmax) : 0.0f -> ymm15 */
    vxorps      xmm15, xmm15, xmm15
    vucomiss    xmm0, xmm15
    jbe         ASMIE_L(lut_bld_zero_id)
    vdivss      xmm15, xmm9, xmm0
ASMIE_L(lut_bld_zero_id):
    vbroadcastss ymm15, xmm15

    /* ---- Pass 2: 4 chunks of 32 floats -> 16 pairs (256B LUT) per chunk ---- */
    xor         r8, r8                      /* x byte offset: 0, 128, 256, 384 */
    mov         r9, rdi                     /* dst LUT write pointer */

ASMIE_ALIGN_LOOP
ASMIE_L(lut_bld_chunk):
    /* Quantize 32 floats -> 32 int8s in [-63, +63] with AVX2 lane-order fix */
    vmulps      ymm0, ymm15, ymmword ptr [rsi + r8 +  0]
    vmulps      ymm1, ymm15, ymmword ptr [rsi + r8 + 32]
    vmulps      ymm2, ymm15, ymmword ptr [rsi + r8 + 64]
    vmulps      ymm3, ymm15, ymmword ptr [rsi + r8 + 96]

    vmaxps      ymm0, ymm0, ymm14
    vminps      ymm0, ymm0, ymm9
    vmaxps      ymm1, ymm1, ymm14
    vminps      ymm1, ymm1, ymm9
    vmaxps      ymm2, ymm2, ymm14
    vminps      ymm2, ymm2, ymm9
    vmaxps      ymm3, ymm3, ymm14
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
    vmovdqu     ymmword ptr [rsp], ymm0     /* 32 contiguous int8s: [a0,b0,...,a15,b15] */

    /* Build 16 pair LUTs (2 pairs = 32B per iteration, 8 iterations) */
    xor         r10, r10                    /* byte offset into [rsp]: 0..32 step 4 */

ASMIE_ALIGN_LOOP
ASMIE_L(lut_bld_pair2):
    vpbroadcastd ymm1, dword ptr [rsp + r10] /* each 4B lane = [a0, b0, a1, b1] */
    vpshufb     ymm2, ymm1, ymm12           /* lo128 = 16*a0, hi128 = 16*a1 */
    vpshufb     ymm3, ymm1, ymm13           /* lo128 = 16*b0, hi128 = 16*b1 */
    vpsignb     ymm2, ymm2, ymm10           /* [-a,-a,-a, 0,0,0, +a,+a,+a, 0..] */
    vpsignb     ymm3, ymm3, ymm11           /* [-b, 0,+b,-b,0,+b,-b, 0,+b, 0..] */
    vpaddb      ymm2, ymm2, ymm3            /* exact 16B LUTs for pair 2i and 2i+1! */
    vmovdqu     ymmword ptr [r9], ymm2

    add         r9,  32
    add         r10, 4
    cmp         r10, 32
    jb          ASMIE_L(lut_bld_pair2)

    add         r8, 128
    cmp         r8, 512
    jb          ASMIE_L(lut_bld_chunk)

    add         rsi, 512                    /* 128 floats */
    add         rdi, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rdx
    jnz         ASMIE_L(lut_bld_blk)

ASMIE_L(lut_bld_done):
    ASMIE_X64_EPILOGUE 0, 10, 1, 32
ASMIE_FUNC_END asmie_lut_build_tq1_58_avx2

/* ============================================================================
 * 2. void asmie_vec_dot_tq1_58_lut_avx2(float *out, const void *w_row, const void *lut, size_t n)
 *    Row-major `asmie_block_tq1_58_t` (34B) x `asmie_lut_block_tq1_58_t` (1056B).
 *    Split-half nibble layout: qs[j]&0xF -> lut[j], qs[j]>>4 -> lut[j+32].
 *    Exact bit-for-bit integer accumulation!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_tq1_58_lut_avx2
    ASMIE_X64_PROLOGUE 4, 2, 0, 1, 0        /* rbx, rbp; xmm0..xmm2 */

    vxorps      xmm0, xmm0, xmm0
    shr         rcx, 7                      /* nb = n / 128 */
    test        rcx, rcx
    jz          ASMIE_L(vdot_tq_done)

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_tq_blk):
    xor         r8d, r8d                    /* exact int32 block sum */
    xor         r9,  r9                     /* j = 0..31 */
    lea         r10, [rdx + 0]              /* lut[0..31] ptr (step 16) */
    lea         r11, [rdx + 512]            /* lut[32..63] ptr (step 16) */

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_tq_j4):
    /* Unroll 4 bytes (8 pairs = 16 ternary MACs) per iter */
    movzx       eax, byte ptr [rsi + ASMIE_OFF_TQ1_58_QS + r9 + 0]
    mov         ebx, eax
    and         eax, 0x0F
    shr         ebx, 4
    movsx       ebp, byte ptr [r10 + rax +  0]
    add         r8d, ebp
    movsx       ebp, byte ptr [r11 + rbx +  0]
    add         r8d, ebp

    movzx       eax, byte ptr [rsi + ASMIE_OFF_TQ1_58_QS + r9 + 1]
    mov         ebx, eax
    and         eax, 0x0F
    shr         ebx, 4
    movsx       ebp, byte ptr [r10 + rax + 16]
    add         r8d, ebp
    movsx       ebp, byte ptr [r11 + rbx + 16]
    add         r8d, ebp

    movzx       eax, byte ptr [rsi + ASMIE_OFF_TQ1_58_QS + r9 + 2]
    mov         ebx, eax
    and         eax, 0x0F
    shr         ebx, 4
    movsx       ebp, byte ptr [r10 + rax + 32]
    add         r8d, ebp
    movsx       ebp, byte ptr [r11 + rbx + 32]
    add         r8d, ebp

    movzx       eax, byte ptr [rsi + ASMIE_OFF_TQ1_58_QS + r9 + 3]
    mov         ebx, eax
    and         eax, 0x0F
    shr         ebx, 4
    movsx       ebp, byte ptr [r10 + rax + 48]
    add         r8d, ebp
    movsx       ebp, byte ptr [r11 + rbx + 48]
    add         r8d, ebp

    add         r10, 64
    add         r11, 64
    add         r9,  4
    cmp         r9,  32
    jb          ASMIE_L(vdot_tq_j4)

    /* Scale by f16_to_f32(w.d) * lut.d and accumulate */
    movzx       eax, word ptr [rsi + ASMIE_OFF_TQ1_58_D]
    vmovd       xmm1, eax
    vcvtph2ps   xmm1, xmm1
    vmulss      xmm1, xmm1, dword ptr [rdx + ASMIE_OFF_TQ1_58_LUT_D]
    vcvtsi2ss   xmm2, xmm2, r8d
    vfmadd231ss xmm0, xmm2, xmm1

    add         rsi, ASMIE_SIZEOF_BLOCK_TQ1_58
    add         rdx, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rcx
    jnz         ASMIE_L(vdot_tq_blk)

ASMIE_L(vdot_tq_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 2, 0, 1, 0
ASMIE_FUNC_END asmie_vec_dot_tq1_58_lut_avx2

/* ============================================================================
 * 3. void asmie_gemv_tq1_58_lut_avx2(float *y, const void *w_tiles, const void *lut,
 *                                    size_t m, size_t k)
 *    Flagship 16-row x 128-col T-MAC register-LUT GEMV:
 *      14-insn inner loop (vpshufb + vpunpck + vpmaddubsw(ones_u8) + vpaddw),
 *      ZERO multipliers, ZERO cross-lane extracts inside loop!
 *    Safely handles non-multiple-of-16 tail rows without OOB stores.
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_tq1_58_lut_avx2
    /* Local 64B buffer for partial tail tile (<16 rows) safe store */
    ASMIE_X64_PROLOGUE 5, 2, 9, 1, 64       /* rbx, rbp; xmm0..xmm14 */

    test        rcx, rcx
    jz          ASMIE_L(gv_tq_done)

    mov         r9, r8
    shr         r9, 7                       /* nb = k / 128 */
    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(lut_mask_0f)]
    vmovdqa     ymm5, ymmword ptr [rip + ASMIE_L(lut_ones_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(gv_tq_strip):
    vxorps      ymm0, ymm0, ymm0            /* FP32 acc rows 0..7 */
    vxorps      ymm1, ymm1, ymm1            /* FP32 acc rows 8..15 */

    mov         r8,  rdx                    /* r_lut = lut_base */
    mov         rbx, r9                     /* b_rem = nb */
    test        rbx, rbx
    jz          ASMIE_L(gv_tq_strip_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_tq_kblk):
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [rsi + 2 * ASMIE_SIZEOF_TILE_TQ1_58]

    vpxor       ymm2, ymm2, ymm2            /* i16 acc rows 0..7  (lo=even, hi=odd) */
    vpxor       ymm3, ymm3, ymm3            /* i16 acc rows 8..15 (lo=even, hi=odd) */
    xor         r10d, r10d                  /* g_w_off: 0..512 step 64 (2x unrolled!) */
    xor         r11d, r11d                  /* g_l_off: 0..1024 step 128 */

ASMIE_ALIGN_LOOP
ASMIE_L(gv_tq_g16):
    /* ---- 2x unrolled 14-insn T-MAC inner loop = 256 ternary MACs/iter! ---- */
    vmovdqu     ymm6,  ymmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_QS + r10 + 0]
    vpand       ymm7,  ymm6, ymm4
    vpsrlw      ymm8,  ymm6, 4
    vpand       ymm8,  ymm8, ymm4
    vmovdqu     ymm9,  ymmword ptr [r8 + r11 +  0]
    vmovdqu     ymm10, ymmword ptr [r8 + r11 + 32]
    vpshufb     ymm9,  ymm9,  ymm7
    vpshufb     ymm10, ymm10, ymm8
    vpunpcklbw  ymm11, ymm9,  ymm10
    vpunpckhbw  ymm12, ymm9,  ymm10
    vpmaddubsw  ymm11, ymm5,  ymm11
    vpmaddubsw  ymm12, ymm5,  ymm12
    vpaddw      ymm2,  ymm2,  ymm11
    vpaddw      ymm3,  ymm3,  ymm12

    vmovdqu     ymm6,  ymmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_QS + r10 + 32]
    vpand       ymm7,  ymm6, ymm4
    vpsrlw      ymm8,  ymm6, 4
    vpand       ymm8,  ymm8, ymm4
    vmovdqu     ymm9,  ymmword ptr [r8 + r11 + 64]
    vmovdqu     ymm10, ymmword ptr [r8 + r11 + 96]
    vpshufb     ymm9,  ymm9,  ymm7
    vpshufb     ymm10, ymm10, ymm8
    vpunpcklbw  ymm11, ymm9,  ymm10
    vpunpckhbw  ymm12, ymm9,  ymm10
    vpmaddubsw  ymm11, ymm5,  ymm11
    vpmaddubsw  ymm12, ymm5,  ymm12
    vpaddw      ymm2,  ymm2,  ymm11
    vpaddw      ymm3,  ymm3,  ymm12

    add         r10, 64
    add         r11, 128
    cmp         r10, 512
    jb          ASMIE_L(gv_tq_g16)

    /* Collapse lo/hi 128b lanes -> 16 exact i16 sums (<= 8064) -> FP32 FMA */
    vbroadcastss ymm13, dword ptr [r8 + ASMIE_OFF_TQ1_58_LUT_D]

    vextracti128 xmm11, ymm2, 1
    vpaddw      xmm11, xmm2, xmm11
    vpmovsxwd   ymm11, xmm11
    vcvtdq2ps   ymm11, ymm11
    vcvtph2ps   ymm12, xmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D +  0]
    vmulps      ymm12, ymm12, ymm13
    vfmadd231ps ymm0,  ymm11, ymm12

    vextracti128 xmm11, ymm3, 1
    vpaddw      xmm11, xmm3, xmm11
    vpmovsxwd   ymm11, xmm11
    vcvtdq2ps   ymm11, ymm11
    vcvtph2ps   ymm12, xmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D + 16]
    vmulps      ymm12, ymm12, ymm13
    vfmadd231ps ymm1,  ymm11, ymm12

    add         rsi, ASMIE_SIZEOF_TILE_TQ1_58
    add         r8,  ASMIE_SIZEOF_LUT_TQ1_58
    dec         rbx
    jnz         ASMIE_L(gv_tq_kblk)

ASMIE_L(gv_tq_strip_store):
    cmp         rcx, 16
    jb          ASMIE_L(gv_tq_tail_store)

    vmovups     ymmword ptr [rdi +  0], ymm0
    vmovups     ymmword ptr [rdi + 32], ymm1
    add         rdi, 64
    sub         rcx, 16
    jnz         ASMIE_L(gv_tq_strip)
    jmp         ASMIE_L(gv_tq_done)

ASMIE_L(gv_tq_tail_store):
    vmovups     ymmword ptr [rsp +  0], ymm0
    vmovups     ymmword ptr [rsp + 32], ymm1
    xor         rax, rax
ASMIE_L(gv_tq_tail_cp):
    mov         ebp, dword ptr [rsp + rax*4]
    mov         dword ptr [rdi + rax*4], ebp
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(gv_tq_tail_cp)

ASMIE_L(gv_tq_done):
    ASMIE_X64_EPILOGUE 2, 9, 1, 64
ASMIE_FUNC_END asmie_gemv_tq1_58_lut_avx2

/* ============================================================================
 * 4. void asmie_fused_gate_up_swiglu_tq1_58_avx2(float *out,
 *         const void *w_gate_tiles, const void *w_up_tiles,
 *         const void *lut, size_t m, size_t k)
 *    Lockstep 16-row T-MAC fusion: loads each 64B LUT chunk ONCE for BOTH
 *    w_gate and w_up with ZERO register spills (exact 16-YMM allocation!)
 *    + inline AVX2 8-wide degree-6 Cody-Waite SwiGLU!
 *    ARG1=rdi(out), ARG2=rsi(w_gate), ARG3=rdx(w_up), ARG4=rcx(lut),
 *    ARG5=r8(m), ARG6=r9(k)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_tq1_58_avx2
    ASMIE_X64_PROLOGUE 6, 3, 10, 1, 64      /* rbx, rbp, r12; xmm0..xmm15 */

    test        r8, r8
    jz          ASMIE_L(fgus_tq_done)

    mov         r12, r9
    shr         r12, 7                      /* nb = k / 128 */
    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(lut_mask_0f)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(lut_ones_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_tq_strip):
    vxorps      ymm0, ymm0, ymm0            /* gate FP32 rows 0..7 */
    vxorps      ymm1, ymm1, ymm1            /* gate FP32 rows 8..15 */
    vxorps      ymm2, ymm2, ymm2            /* up   FP32 rows 0..7 */
    vxorps      ymm3, ymm3, ymm3            /* up   FP32 rows 8..15 */

    mov         rax, rcx                    /* r_lut = lut_base */
    mov         rbx, r12                    /* b_rem = nb */
    test        rbx, rbx
    jz          ASMIE_L(fgus_tq_act)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_tq_kblk):
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58 + 256]

    vpxor       ymm4, ymm4, ymm4            /* gate i16 rows 0..7 */
    vpxor       ymm5, ymm5, ymm5            /* gate i16 rows 8..15 */
    vpxor       ymm6, ymm6, ymm6            /* up   i16 rows 0..7 */
    vpxor       ymm7, ymm7, ymm7            /* up   i16 rows 8..15 */

    xor         r10d, r10d                  /* g_w_off: 0..512 step 32 */
    xor         r11d, r11d                  /* g_l_off: 0..1024 step 64 */

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_tq_g16):
    /* Load 64B of LUT ONCE and reuse for BOTH gate and up! */
    vmovdqu     ymm10, ymmword ptr [rax + r11 +  0]
    vmovdqu     ymm11, ymmword ptr [rax + r11 + 32]

    /* Gate tile */
    vmovdqu     ymm12, ymmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_QS + r10]
    vpand       ymm13, ymm12, ymm8
    vpsrlw      ymm14, ymm12, 4
    vpand       ymm14, ymm14, ymm8
    vpshufb     ymm13, ymm10, ymm13
    vpshufb     ymm14, ymm11, ymm14
    vpunpcklbw  ymm12, ymm13, ymm14
    vpunpckhbw  ymm15, ymm13, ymm14
    vpmaddubsw  ymm12, ymm9,  ymm12
    vpmaddubsw  ymm15, ymm9,  ymm15
    vpaddw      ymm4,  ymm4,  ymm12
    vpaddw      ymm5,  ymm5,  ymm15

    /* Up tile (reusing ymm10, ymm11!) */
    vmovdqu     ymm12, ymmword ptr [rdx + ASMIE_OFF_TQ1_58_TILE_QS + r10]
    vpand       ymm13, ymm12, ymm8
    vpsrlw      ymm14, ymm12, 4
    vpand       ymm14, ymm14, ymm8
    vpshufb     ymm13, ymm10, ymm13
    vpshufb     ymm14, ymm11, ymm14
    vpunpcklbw  ymm12, ymm13, ymm14
    vpunpckhbw  ymm15, ymm13, ymm14
    vpmaddubsw  ymm12, ymm9,  ymm12
    vpmaddubsw  ymm15, ymm9,  ymm15
    vpaddw      ymm6,  ymm6,  ymm12
    vpaddw      ymm7,  ymm7,  ymm15

    add         r10, 32
    add         r11, 64
    cmp         r10, 512
    jb          ASMIE_L(fgus_tq_g16)

    /* Collapse & FMA for both gate (ymm0,1) and up (ymm2,3) */
    vbroadcastss ymm10, dword ptr [rax + ASMIE_OFF_TQ1_58_LUT_D]

    vextracti128 xmm12, ymm4, 1
    vpaddw      xmm12, xmm4, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D +  0]
    vmulps      ymm13, ymm13, ymm10
    vfmadd231ps ymm0,  ymm12, ymm13

    vextracti128 xmm12, ymm5, 1
    vpaddw      xmm12, xmm5, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D + 16]
    vmulps      ymm13, ymm13, ymm10
    vfmadd231ps ymm1,  ymm12, ymm13

    vextracti128 xmm12, ymm6, 1
    vpaddw      xmm12, xmm6, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [rdx + ASMIE_OFF_TQ1_58_TILE_D +  0]
    vmulps      ymm13, ymm13, ymm10
    vfmadd231ps ymm2,  ymm12, ymm13

    vextracti128 xmm12, ymm7, 1
    vpaddw      xmm12, xmm7, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [rdx + ASMIE_OFF_TQ1_58_TILE_D + 16]
    vmulps      ymm13, ymm13, ymm10
    vfmadd231ps ymm3,  ymm12, ymm13

    add         rsi, ASMIE_SIZEOF_TILE_TQ1_58
    add         rdx, ASMIE_SIZEOF_TILE_TQ1_58
    add         rax, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rbx
    jnz         ASMIE_L(fgus_tq_kblk)

ASMIE_L(fgus_tq_act):
    /* Inline 8-wide SwiGLU on rows 0..7 (ymm0, ymm2) and rows 8..15 (ymm1, ymm3) */
    ASMIE_AVX2_SWIGLU_YMM ymm0, ymm2
    ASMIE_AVX2_SWIGLU_YMM ymm1, ymm3

    cmp         r8, 16
    jb          ASMIE_L(fgus_tq_tail_store)

    vmovups     ymmword ptr [rdi +  0], ymm0
    vmovups     ymmword ptr [rdi + 32], ymm1
    add         rdi, 64
    sub         r8, 16
    jnz         ASMIE_L(fgus_tq_strip)
    jmp         ASMIE_L(fgus_tq_done)

ASMIE_L(fgus_tq_tail_store):
    vmovups     ymmword ptr [rsp +  0], ymm0
    vmovups     ymmword ptr [rsp + 32], ymm1
    xor         rax, rax
ASMIE_L(fgus_tq_tail_cp):
    mov         ebp, dword ptr [rsp + rax*4]
    mov         dword ptr [rdi + rax*4], ebp
    inc         rax
    cmp         rax, r8
    jb          ASMIE_L(fgus_tq_tail_cp)

ASMIE_L(fgus_tq_done):
    ASMIE_X64_EPILOGUE 3, 10, 1, 64
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_tq1_58_avx2

/* ----------------------------------------------------------------------------
 * Read-only 32-byte aligned constants
 * ---------------------------------------------------------------------------- */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_32
ASMIE_L(lut_mask_0f):
    .fill 32, 1, 0x0F
ASMIE_L(lut_ones_u8):
    .fill 32, 1, 0x01
ASMIE_L(lut_abs_mask):
    .fill 8, 4, 0x7FFFFFFF
ASMIE_L(lut_f63):
    .fill 8, 4, 0x427C0000                  /* +63.0f */
ASMIE_L(lut_neg_f63):
    .fill 8, 4, 0xC27C0000                  /* -63.0f */
ASMIE_L(lut_sign_a):
    .byte -1, -1, -1,  0,  0,  0,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0
    .byte -1, -1, -1,  0,  0,  0,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0
ASMIE_L(lut_sign_b):
    .byte -1,  0,  1, -1,  0,  1, -1,  0,  1,  0,  0,  0,  0,  0,  0,  0
    .byte -1,  0,  1, -1,  0,  1, -1,  0,  1,  0,  0,  0,  0,  0,  0,  0
ASMIE_L(lut_shuf_a):
    .fill 16, 1, 0
    .fill 16, 1, 2
ASMIE_L(lut_shuf_b):
    .fill 16, 1, 1
    .fill 16, 1, 3

ASMIE_L(lut_signbit):
    .fill 8, 4, 0x80000000
ASMIE_L(lut_exp_lo):
    .fill 8, 4, ASMIE_EXPF_LO_HEX
ASMIE_L(lut_exp_hi):
    .fill 8, 4, ASMIE_EXPF_HI_HEX
ASMIE_L(lut_exp_log2e):
    .fill 8, 4, ASMIE_EXPF_LOG2E_HEX
ASMIE_L(lut_exp_magic):
    .fill 8, 4, ASMIE_EXPF_MAGIC_HEX
ASMIE_L(lut_exp_ln2_hi):
    .fill 8, 4, ASMIE_EXPF_LN2_HI_HEX
ASMIE_L(lut_exp_ln2_lo):
    .fill 8, 4, ASMIE_EXPF_LN2_LO_HEX
ASMIE_L(lut_exp_c6):
    .fill 8, 4, ASMIE_EXPF_C6_HEX
ASMIE_L(lut_exp_c5):
    .fill 8, 4, ASMIE_EXPF_C5_HEX
ASMIE_L(lut_exp_c4):
    .fill 8, 4, ASMIE_EXPF_C4_HEX
ASMIE_L(lut_exp_c3):
    .fill 8, 4, ASMIE_EXPF_C3_HEX
ASMIE_L(lut_exp_c2):
    .fill 8, 4, ASMIE_EXPF_C2_HEX
ASMIE_L(lut_exp_one):
    .fill 8, 4, ASMIE_EXPF_ONE_HEX
ASMIE_L(lut_exp_bias127):
    .fill 8, 4, ASMIE_EXPF_BIAS_INT

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
