/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_avx2_gemv.S
 *
 * Hand-tuned x86-64 AVX2 + FMA + F16C Vector Dot, 4-Row Prefetched GEMV,
 * and Fused Dual-Projection Gate+Up SwiGLU microkernels:
 *
 *   Vector Dots (8):
 *     - asmie_vec_dot_f32_avx2
 *     - asmie_vec_dot_f16_avx2          (F16C vcvtph2ps)
 *     - asmie_vec_dot_bf16_avx2         (vpmovzxwd + vpslld 16)
 *     - asmie_vec_dot_q8_0_q8_0_avx2    (vpsignb + vpmaddubsw + vpmaddwd)
 *     - asmie_vec_dot_q4_0_q8_0_avx2    (zero-vpsignb vpmaddubsw - 8*sum(x))
 *     - asmie_vec_dot_q4_1_q8_0_avx2    (zero-vpsignb vpmaddubsw + m*sum(x))
 *     - asmie_vec_dot_q4_k_q8_0_avx2    (256-elem super-block, zero-vpsignb)
 *     - asmie_vec_dot_q6_k_q8_0_avx2    (256-elem super-block, zero-vpsignb)
 *
 *   4-Row Unrolled Software-Prefetched GEMVs (8):
 *     - asmie_gemv_f32_avx2
 *     - asmie_gemv_f16_avx2
 *     - asmie_gemv_bf16_avx2
 *     - asmie_gemv_q8_0_q8_0_avx2
 *     - asmie_gemv_q4_0_q8_0_avx2
 *     - asmie_gemv_q4_1_q8_0_avx2
 *     - asmie_gemv_q4_k_q8_0_avx2
 *     - asmie_gemv_q6_k_q8_0_avx2
 *
 *   Fused Dual-Projection Gate+Up SwiGLU (3):
 *     - asmie_fused_gate_up_swiglu_f32_avx2
 *     - asmie_fused_gate_up_swiglu_q8_0_avx2
 *     - asmie_fused_gate_up_swiglu_q4_0_avx2
 *
 * Strict SysV AMD64 & Microsoft Win64 ABI compliance; vzeroupper on all exits.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* ----------------------------------------------------------------------------
 * Helper Macro: Inline 4-lane Cody-Waite Degree-6 SwiGLU on xmm0 (gate), xmm1 (up)
 *   Computes: xmm0 = (gate * up) / (1.0f + expf(-gate))  (<= 2 ULP)
 *   Clobbers: xmm2, xmm3, xmm4, xmm5
 * ---------------------------------------------------------------------------- */
.macro ASMIE_AVX2_SWIGLU_XMM0_XMM1
    vxorps      xmm2, xmm0, xmmword ptr [rip + ASMIE_L(gv_signbit)]     /* -g */
    vmaxps      xmm2, xmm2, xmmword ptr [rip + ASMIE_L(gv_exp_lo)]
    vminps      xmm2, xmm2, xmmword ptr [rip + ASMIE_L(gv_exp_hi)]
    vmovaps     xmm3, xmmword ptr [rip + ASMIE_L(gv_exp_magic)]
    vfmadd231ps xmm3, xmm2, xmmword ptr [rip + ASMIE_L(gv_exp_log2e)]
    vsubps      xmm4, xmm3, xmmword ptr [rip + ASMIE_L(gv_exp_magic)]   /* kf */
    vpaddd      xmm3, xmm3, xmmword ptr [rip + ASMIE_L(gv_exp_bias127)]
    vpslld      xmm3, xmm3, 23                                          /* 2^k */
    vfnmadd231ps xmm2, xmm4, xmmword ptr [rip + ASMIE_L(gv_exp_ln2_hi)]
    vfnmadd231ps xmm2, xmm4, xmmword ptr [rip + ASMIE_L(gv_exp_ln2_lo)]
    vmovaps     xmm5, xmmword ptr [rip + ASMIE_L(gv_exp_c6)]
    vfmadd213ps xmm5, xmm2, xmmword ptr [rip + ASMIE_L(gv_exp_c5)]
    vfmadd213ps xmm5, xmm2, xmmword ptr [rip + ASMIE_L(gv_exp_c4)]
    vfmadd213ps xmm5, xmm2, xmmword ptr [rip + ASMIE_L(gv_exp_c3)]
    vfmadd213ps xmm5, xmm2, xmmword ptr [rip + ASMIE_L(gv_exp_c2)]
    vfmadd213ps xmm5, xmm2, xmmword ptr [rip + ASMIE_L(gv_exp_one)]
    vfmadd213ps xmm5, xmm2, xmmword ptr [rip + ASMIE_L(gv_exp_one)]
    vmulps      xmm5, xmm5, xmm3                                        /* exp(-g) */
    vaddps      xmm5, xmm5, xmmword ptr [rip + ASMIE_L(gv_exp_one)]     /* 1 + exp(-g) */
    vmulps      xmm0, xmm0, xmm1                                        /* g * u */
    vdivps      xmm0, xmm0, xmm5                                        /* silu(g) * u */
.endm

/* ============================================================================
 * SECTION 1: VECTOR DOT PRODUCTS (vec_dot_*)
 * ============================================================================ */

/* ----------------------------------------------------------------------------
 * 1.1 void asmie_vec_dot_f32_avx2(float *out, const float *w, const float *x, size_t n)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f32_avx2
    ASMIE_X64_PROLOGUE 4, 0, 2, 1, 0        /* xmm0..xmm7 */

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rax, rax
    mov         r8, rcx
    and         r8, -32
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(vdot_f32_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_f32_32):
    vmovups     ymm4, ymmword ptr [rsi + rax +  0]
    vmovups     ymm5, ymmword ptr [rsi + rax + 32]
    vmovups     ymm6, ymmword ptr [rsi + rax + 64]
    vmovups     ymm7, ymmword ptr [rsi + rax + 96]
    vfmadd231ps ymm0, ymm4, ymmword ptr [rdx + rax +  0]
    vfmadd231ps ymm1, ymm5, ymmword ptr [rdx + rax + 32]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + rax + 64]
    vfmadd231ps ymm3, ymm7, ymmword ptr [rdx + rax + 96]
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(vdot_f32_32)

    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2

ASMIE_L(vdot_f32_rem8):
    mov         r8, rcx
    and         r8, -8
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(vdot_f32_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_f32_8):
    vmovups     ymm4, ymmword ptr [rsi + rax]
    vfmadd231ps ymm0, ymm4, ymmword ptr [rdx + rax]
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(vdot_f32_8)

ASMIE_L(vdot_f32_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    shl         rcx, 2
    cmp         rax, rcx
    jae         ASMIE_L(vdot_f32_store)

ASMIE_L(vdot_f32_tail):
    vmovss      xmm4, dword ptr [rsi + rax]
    vfmadd231ss xmm0, xmm4, dword ptr [rdx + rax]
    add         rax, 4
    cmp         rax, rcx
    jb          ASMIE_L(vdot_f32_tail)

ASMIE_L(vdot_f32_store):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 2, 1, 0
ASMIE_FUNC_END asmie_vec_dot_f32_avx2

/* ----------------------------------------------------------------------------
 * 1.2 void asmie_vec_dot_f16_avx2(float *out, const uint16_t *w, const float *x, size_t n)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f16_avx2
    ASMIE_X64_PROLOGUE 4, 0, 2, 1, 0        /* xmm0..xmm7 */

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rax, rax                    /* element index */
    mov         r8, rcx
    and         r8, -32
    test        r8, r8
    jz          ASMIE_L(vdot_f16_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_f16_32):
    vcvtph2ps   ymm4, xmmword ptr [rsi + rax*2 +  0]
    vcvtph2ps   ymm5, xmmword ptr [rsi + rax*2 + 16]
    vcvtph2ps   ymm6, xmmword ptr [rsi + rax*2 + 32]
    vcvtph2ps   ymm7, xmmword ptr [rsi + rax*2 + 48]
    vfmadd231ps ymm0, ymm4, ymmword ptr [rdx + rax*4 +  0]
    vfmadd231ps ymm1, ymm5, ymmword ptr [rdx + rax*4 + 32]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + rax*4 + 64]
    vfmadd231ps ymm3, ymm7, ymmword ptr [rdx + rax*4 + 96]
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(vdot_f16_32)

    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2

ASMIE_L(vdot_f16_rem8):
    mov         r8, rcx
    and         r8, -8
    cmp         rax, r8
    jae         ASMIE_L(vdot_f16_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_f16_8):
    vcvtph2ps   ymm4, xmmword ptr [rsi + rax*2]
    vfmadd231ps ymm0, ymm4, ymmword ptr [rdx + rax*4]
    add         rax, 8
    cmp         rax, r8
    jb          ASMIE_L(vdot_f16_8)

ASMIE_L(vdot_f16_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    cmp         rax, rcx
    jae         ASMIE_L(vdot_f16_store)

ASMIE_L(vdot_f16_tail):
    movzx       r9d, word ptr [rsi + rax*2]
    vmovd       xmm4, r9d
    vcvtph2ps   xmm4, xmm4
    vfmadd231ss xmm0, xmm4, dword ptr [rdx + rax*4]
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(vdot_f16_tail)

ASMIE_L(vdot_f16_store):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 2, 1, 0
ASMIE_FUNC_END asmie_vec_dot_f16_avx2

/* ----------------------------------------------------------------------------
 * 1.3 void asmie_vec_dot_bf16_avx2(float *out, const uint16_t *w, const float *x, size_t n)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_bf16_avx2
    ASMIE_X64_PROLOGUE 4, 0, 2, 1, 0        /* xmm0..xmm7 */

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rax, rax
    mov         r8, rcx
    and         r8, -32
    test        r8, r8
    jz          ASMIE_L(vdot_bf16_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_bf16_32):
    vpmovzxwd   ymm4, xmmword ptr [rsi + rax*2 +  0]
    vpmovzxwd   ymm5, xmmword ptr [rsi + rax*2 + 16]
    vpmovzxwd   ymm6, xmmword ptr [rsi + rax*2 + 32]
    vpmovzxwd   ymm7, xmmword ptr [rsi + rax*2 + 48]
    vpslld      ymm4, ymm4, 16
    vpslld      ymm5, ymm5, 16
    vpslld      ymm6, ymm6, 16
    vpslld      ymm7, ymm7, 16
    vfmadd231ps ymm0, ymm4, ymmword ptr [rdx + rax*4 +  0]
    vfmadd231ps ymm1, ymm5, ymmword ptr [rdx + rax*4 + 32]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rdx + rax*4 + 64]
    vfmadd231ps ymm3, ymm7, ymmword ptr [rdx + rax*4 + 96]
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(vdot_bf16_32)

    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2

ASMIE_L(vdot_bf16_rem8):
    mov         r8, rcx
    and         r8, -8
    cmp         rax, r8
    jae         ASMIE_L(vdot_bf16_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_bf16_8):
    vpmovzxwd   ymm4, xmmword ptr [rsi + rax*2]
    vpslld      ymm4, ymm4, 16
    vfmadd231ps ymm0, ymm4, ymmword ptr [rdx + rax*4]
    add         rax, 8
    cmp         rax, r8
    jb          ASMIE_L(vdot_bf16_8)

ASMIE_L(vdot_bf16_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    cmp         rax, rcx
    jae         ASMIE_L(vdot_bf16_store)

ASMIE_L(vdot_bf16_tail):
    movzx       r9d, word ptr [rsi + rax*2]
    shl         r9d, 16
    vmovd       xmm4, r9d
    vfmadd231ss xmm0, xmm4, dword ptr [rdx + rax*4]
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(vdot_bf16_tail)

ASMIE_L(vdot_bf16_store):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 2, 1, 0
ASMIE_FUNC_END asmie_vec_dot_bf16_avx2

/* ----------------------------------------------------------------------------
 * 1.4 void asmie_vec_dot_q8_0_q8_0_avx2(float *out, const void *w, const void *x, size_t n)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_avx2
    ASMIE_X64_PROLOGUE 4, 0, 4, 1, 0        /* xmm0..xmm9 */

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    shr         rcx, 5                      /* nb = n / 32 */
    test        rcx, rcx
    jz          ASMIE_L(vdot_q8_done)

    vmovdqa     ymm2, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]

    cmp         rcx, 2
    jb          ASMIE_L(vdot_q8_1blk_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_q8_2blk):
    /* Block 0 */
    vmovdqu     ymm3, ymmword ptr [rsi + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm4, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm5, ymm3, ymm3            /* |w| as u8 (exact even for -128) */
    vpsignb     ymm4, ymm4, ymm3            /* sign(w) * x as s8 */
    vpmaddubsw  ymm5, ymm5, ymm4            /* 16 x s16 exact */
    vpmaddwd    ymm5, ymm5, ymm2            /* 8 x s32 */
    vcvtdq2ps   ymm5, ymm5

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6, eax
    vmovd       xmm7, r8d
    vcvtph2ps   xmm6, xmm6
    vcvtph2ps   xmm7, xmm7
    vmulss      xmm6, xmm6, xmm7
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm0, ymm5, ymm6

    /* Block 1 */
    vmovdqu     ymm3, ymmword ptr [rsi + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm4, ymmword ptr [rdx + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm8, ymm3, ymm3
    vpsignb     ymm4, ymm4, ymm3
    vpmaddubsw  ymm8, ymm8, ymm4
    vpmaddwd    ymm8, ymm8, ymm2
    vcvtdq2ps   ymm8, ymm8

    movzx       eax, word ptr [rsi + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6, eax
    vmovd       xmm7, r8d
    vcvtph2ps   xmm6, xmm6
    vcvtph2ps   xmm7, xmm7
    vmulss      xmm6, xmm6, xmm7
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm1, ymm8, ymm6

    add         rsi, (2 * ASMIE_SIZEOF_BLOCK_Q8_0)
    add         rdx, (2 * ASMIE_SIZEOF_BLOCK_Q8_0)
    sub         rcx, 2
    cmp         rcx, 2
    jae         ASMIE_L(vdot_q8_2blk)

    vaddps      ymm0, ymm0, ymm1

ASMIE_L(vdot_q8_1blk_chk):
    test        rcx, rcx
    jz          ASMIE_L(vdot_q8_hsum)

    vmovdqu     ymm3, ymmword ptr [rsi + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm4, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm5, ymm3, ymm3
    vpsignb     ymm4, ymm4, ymm3
    vpmaddubsw  ymm5, ymm5, ymm4
    vpmaddwd    ymm5, ymm5, ymm2
    vcvtdq2ps   ymm5, ymm5
    movzx       eax, word ptr [rsi + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6, eax
    vmovd       xmm7, r8d
    vcvtph2ps   xmm6, xmm6
    vcvtph2ps   xmm7, xmm7
    vmulss      xmm6, xmm6, xmm7
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm0, ymm5, ymm6

ASMIE_L(vdot_q8_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(vdot_q8_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 4, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q8_0_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 1.5 void asmie_vec_dot_q4_0_q8_0_avx2(float *out, const void *w, const void *x, size_t n)
 *     Zero-vpsignb algebraic identity: sum((q - 8)*x) = sum(q*x) - 8*sum(x)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_0_q8_0_avx2
    ASMIE_X64_PROLOGUE 4, 0, 4, 1, 0        /* xmm0..xmm9 */

    vxorps      ymm0, ymm0, ymm0
    shr         rcx, 5                      /* nb = n / 32 */
    test        rcx, rcx
    jz          ASMIE_L(vdot_q4_done)

    vmovdqa     ymm1, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]
    vmovdqa     ymm2, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm3, ymmword ptr [rip + ASMIE_L(gv_eight_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_q4_blk):
    vmovdqu     ymm4, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]     /* 32 x s8(x) */
    vmovdqu     xmm5, xmmword ptr [rsi + ASMIE_OFF_Q4_0_QS]     /* 16 packed bytes */
    vpsrlw      xmm6, xmm5, 4
    vinserti128 ymm5, ymm5, xmm6, 1                             /* split-half nibbles */
    vpand       ymm5, ymm5, ymm2                                /* 32 x u8 in [0..15] */

    vpmaddubsw  ymm5, ymm5, ymm4                                /* DIRECT u8*s8 -> s16 */
    vpmaddwd    ymm5, ymm5, ymm1                                /* 8 x s32 sum(q*x) */

    vpmaddubsw  ymm6, ymm3, ymm4                                /* 16 x s16 (8*x) */
    vpmaddwd    ymm6, ymm6, ymm1                                /* 8 x s32 (8*sum(x)) */
    vpsubd      ymm5, ymm5, ymm6                                /* EXACT sum((q-8)*x) */
    vcvtdq2ps   ymm5, ymm5

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q4_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm7, eax
    vmovd       xmm8, r8d
    vcvtph2ps   xmm7, xmm7
    vcvtph2ps   xmm8, xmm8
    vmulss      xmm7, xmm7, xmm8
    vbroadcastss ymm7, xmm7
    vfmadd231ps ymm0, ymm5, ymm7

    add         rsi, ASMIE_SIZEOF_BLOCK_Q4_0
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rcx
    jnz         ASMIE_L(vdot_q4_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(vdot_q4_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 4, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q4_0_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 1.6 void asmie_vec_dot_q4_1_q8_0_avx2(float *out, const void *w, const void *x, size_t n)
 *     Exact per-block int32 reduction: (d_w*sum(q*x) + m_w*sum(x)) * d_x
 *     (eliminates cross-lane FP32 cancellation between positive q*d_w and negative m_w!)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_1_q8_0_avx2
    ASMIE_X64_PROLOGUE 4, 0, 5, 1, 0        /* xmm0..xmm10 */

    vxorps      xmm0, xmm0, xmm0
    shr         rcx, 5
    test        rcx, rcx
    jz          ASMIE_L(vdot_q41_done)

    vmovdqa     ymm1, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]
    vmovdqa     ymm2, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm3, ymmword ptr [rip + ASMIE_L(gv_ones_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_q41_blk):
    vmovdqu     ymm4, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vmovdqu     xmm5, xmmword ptr [rsi + ASMIE_OFF_Q4_1_QS]
    vpsrlw      xmm6, xmm5, 4
    vinserti128 ymm5, ymm5, xmm6, 1
    vpand       ymm5, ymm5, ymm2

    /* Exact int32 block sum(q*x) -> xmm5[0] */
    vpmaddubsw  ymm5, ymm5, ymm4
    vpmaddwd    ymm5, ymm5, ymm1
    vextracti128 xmm10, ymm5, 1
    vpaddd      xmm5, xmm5, xmm10
    vphaddd     xmm5, xmm5, xmm5
    vphaddd     xmm5, xmm5, xmm5
    vcvtdq2ps   xmm5, xmm5

    /* Exact int32 block sum(x) -> xmm6[0] */
    vpmaddubsw  ymm6, ymm3, ymm4
    vpmaddwd    ymm6, ymm6, ymm1
    vextracti128 xmm10, ymm6, 1
    vpaddd      xmm6, xmm6, xmm10
    vphaddd     xmm6, xmm6, xmm6
    vphaddd     xmm6, xmm6, xmm6
    vcvtdq2ps   xmm6, xmm6

    movzx       eax, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm7, eax
    vcvtph2ps   xmm7, xmm7                  /* d_x */

    movzx       r8d, word ptr [rsi + ASMIE_OFF_Q4_1_D]
    vmovd       xmm8, r8d
    vcvtph2ps   xmm8, xmm8                  /* d_w */

    movzx       r8d, word ptr [rsi + ASMIE_OFF_Q4_1_M]
    vmovd       xmm9, r8d
    vcvtph2ps   xmm9, xmm9                  /* m_w */

    vmulss      xmm5, xmm5, xmm8            /* d_w * sum(q*x) */
    vfmadd231ss xmm5, xmm6, xmm9            /* + m_w * sum(x) */
    vfmadd231ss xmm0, xmm5, xmm7            /* acc += (...) * d_x */

    add         rsi, ASMIE_SIZEOF_BLOCK_Q4_1
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rcx
    jnz         ASMIE_L(vdot_q41_blk)

ASMIE_L(vdot_q41_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 5, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q4_1_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 1.7 void asmie_vec_dot_q4_k_q8_0_avx2(float *out, const void *w, const void *x, size_t n)
 *     256-elem Q4_K super-block (144B) x 8 consecutive Q8_0 blocks (8*34B).
 *     Zero-vpsignb unsigned 4-bit q x signed 8-bit x!
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_k_q8_0_avx2
    ASMIE_X64_PROLOGUE 4, 2, 8, 1, 0        /* rbx, rbp; xmm0..xmm13 */

    vxorps      ymm0, ymm0, ymm0
    shr         rcx, 8                      /* nb = n / 256 */
    test        rcx, rcx
    jz          ASMIE_L(vdot_q4k_done)

    vmovdqa     ymm1, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]
    vmovdqa     ymm2, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm3, ymmword ptr [rip + ASMIE_L(gv_ones_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_q4k_sblk):
    /* Super-block d and dmin */
    movzx       eax, word ptr [rsi + ASMIE_OFF_Q4_K_D]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12                /* xmm12[0] = d */
    movzx       eax, word ptr [rsi + ASMIE_OFF_Q4_K_DMIN]
    vmovd       xmm13, eax
    vcvtph2ps   xmm13, xmm13                /* xmm13[0] = dmin */

    /* Loop chunk c = 0..3 (each chunk = 32B qs -> sub-block 2c (lo) & 2c+1 (hi)) */
    xor         r8d, r8d                    /* j = 0, 2, 4, 6 (sub-block index) */
    lea         r9,  [rsi + ASMIE_OFF_Q4_K_QS]

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_q4k_chunk):
    vmovdqu     ymm4, ymmword ptr [r9]
    vpand       ymm5, ymm4, ymm2            /* lo nibbles -> sub-block j */
    vpsrlw      ymm4, ymm4, 4
    vpand       ymm4, ymm4, ymm2            /* hi nibbles -> sub-block j+1 */

    /* ---- Sub-block j (even) ---- */
    vmovdqu     ymm6, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm5, ymm5, ymm6
    vpmaddwd    ymm5, ymm5, ymm1
    vcvtdq2ps   ymm5, ymm5                  /* sum(q*x) */

    vpmaddubsw  ymm7, ymm3, ymm6
    vpmaddwd    ymm7, ymm7, ymm1
    vcvtdq2ps   ymm7, ymm7                  /* sum(x) */

    /* Decode 6-bit sc[j] -> eax, mn[j] -> r10d */
    cmp         r8d, 4
    jae         ASMIE_L(vdot_q4k_sc_hi_e)
    movzx       eax,  byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8]
    and         eax,  0x3F
    movzx       r10d, byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8 + 4]
    and         r10d, 0x3F
    jmp         ASMIE_L(vdot_q4k_sc_done_e)
ASMIE_L(vdot_q4k_sc_hi_e):
    movzx       ebx,  byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8 + 4]
    movzx       eax,  byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8 - 4]
    shr         eax,  6
    shl         eax,  4
    mov         ebp,  ebx
    and         ebp,  0x0F
    or          eax,  ebp                   /* sc[j] */
    movzx       r10d, byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8]
    shr         r10d, 6
    shl         r10d, 4
    shr         ebx,  4
    or          r10d, ebx                   /* mn[j] */
ASMIE_L(vdot_q4k_sc_done_e):
    movzx       r11d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm8, r11d
    vcvtph2ps   xmm8, xmm8                  /* d_x */
    vcvtsi2ss   xmm9, xmm9, eax             /* (float)sc[j] */
    vmulss      xmm9, xmm9, xmm12           /* d * sc[j] */
    vmulss      xmm9, xmm9, xmm8            /* d * sc[j] * d_x */
    vbroadcastss ymm9, xmm9
    vfmadd231ps ymm0, ymm5, ymm9

    vcvtsi2ss   xmm10, xmm10, r10d          /* (float)mn[j] */
    vmulss      xmm10, xmm10, xmm13         /* dmin * mn[j] */
    vmulss      xmm10, xmm10, xmm8          /* dmin * mn[j] * d_x */
    vbroadcastss ymm10, xmm10
    vfnmadd231ps ymm0, ymm7, ymm10          /* acc -= dmin * mn[j] * d_x * sum(x) */

    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    inc         r8d

    /* ---- Sub-block j+1 (odd) ---- */
    vmovdqu     ymm6, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm4, ymm4, ymm6
    vpmaddwd    ymm4, ymm4, ymm1
    vcvtdq2ps   ymm4, ymm4

    vpmaddubsw  ymm7, ymm3, ymm6
    vpmaddwd    ymm7, ymm7, ymm1
    vcvtdq2ps   ymm7, ymm7

    cmp         r8d, 4
    jae         ASMIE_L(vdot_q4k_sc_hi_o)
    movzx       eax,  byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8]
    and         eax,  0x3F
    movzx       r10d, byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8 + 4]
    and         r10d, 0x3F
    jmp         ASMIE_L(vdot_q4k_sc_done_o)
ASMIE_L(vdot_q4k_sc_hi_o):
    movzx       ebx,  byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8 + 4]
    movzx       eax,  byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8 - 4]
    shr         eax,  6
    shl         eax,  4
    mov         ebp,  ebx
    and         ebp,  0x0F
    or          eax,  ebp
    movzx       r10d, byte ptr [rsi + ASMIE_OFF_Q4_K_SCALES + r8]
    shr         r10d, 6
    shl         r10d, 4
    shr         ebx,  4
    or          r10d, ebx
ASMIE_L(vdot_q4k_sc_done_o):
    movzx       r11d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm8, r11d
    vcvtph2ps   xmm8, xmm8
    vcvtsi2ss   xmm9, xmm9, eax
    vmulss      xmm9, xmm9, xmm12
    vmulss      xmm9, xmm9, xmm8
    vbroadcastss ymm9, xmm9
    vfmadd231ps ymm0, ymm4, ymm9

    vcvtsi2ss   xmm10, xmm10, r10d
    vmulss      xmm10, xmm10, xmm13
    vmulss      xmm10, xmm10, xmm8
    vbroadcastss ymm10, xmm10
    vfnmadd231ps ymm0, ymm7, ymm10

    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    add         r9, 32
    inc         r8d
    cmp         r8d, 8
    jb          ASMIE_L(vdot_q4k_chunk)

    add         rsi, ASMIE_SIZEOF_BLOCK_Q4_K
    dec         rcx
    jnz         ASMIE_L(vdot_q4k_sblk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(vdot_q4k_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 2, 8, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q4_k_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 1.8 void asmie_vec_dot_q6_k_q8_0_avx2(float *out, const void *w, const void *x, size_t n)
 *     256-elem Q6_K super-block (210B) x 8 consecutive Q8_0 blocks (8*34B).
 *     Zero-vpsignb: u in [0..63] unsigned x s8 -> subtract 32*sum(x).
 * ---------------------------------------------------------------------------- */
.macro _ASMIE_Q6K_ACC_GROUP u_reg, x_ptr, sc_ptr, sc_off, acc_reg, d_w_xmm
    vmovdqu     ymm11, ymmword ptr [\x_ptr + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm12, \u_reg, ymm11        /* u8[0..63] * s8 -> 16 x s16 (no overflow!) */
    vpmaddwd    ymm12, ymm12, ymm1          /* 8 x s32 */
    vpmaddubsw  ymm13, ymm4, ymm11          /* 32 * x -> 16 x s16 */
    vpmaddwd    ymm13, ymm13, ymm1          /* 8 x s32 */
    vpsubd      ymm12, ymm12, ymm13         /* exact (u - 32) * x */

    movsx       eax, byte ptr [\sc_ptr + (\sc_off)]
    vmovd       xmm13, eax
    vpbroadcastd xmm13, xmm13
    movsx       eax, byte ptr [\sc_ptr + (\sc_off) + 1]
    vmovd       xmm14, eax
    vpbroadcastd xmm14, xmm14
    vinserti128 ymm13, ymm13, xmm14, 1      /* [sc0 x4 | sc1 x4] */
    vpmulld     ymm12, ymm12, ymm13
    vcvtdq2ps   ymm12, ymm12

    movzx       eax, word ptr [\x_ptr + ASMIE_OFF_Q8_0_D]
    vmovd       xmm14, eax
    vcvtph2ps   xmm14, xmm14
    vmulss      xmm14, xmm14, \d_w_xmm
    vbroadcastss ymm14, xmm14
    vfmadd231ps \acc_reg, ymm12, ymm14
.endm

ASMIE_FUNC_HIDDEN asmie_vec_dot_q6_k_q8_0_avx2
    ASMIE_X64_PROLOGUE 4, 0, 10, 1, 0       /* xmm0..xmm15 */

    vxorps      ymm0, ymm0, ymm0
    shr         rcx, 8                      /* nb = n / 256 */
    test        rcx, rcx
    jz          ASMIE_L(vdot_q6k_done)

    vmovdqa     ymm1, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]
    vmovdqa     ymm2, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm3, ymmword ptr [rip + ASMIE_L(gv_mask_30)]
    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_32_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_q6k_sblk):
    movzx       eax, word ptr [rsi + ASMIE_OFF_Q6_K_D]
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15                /* xmm15[0] = d_w */

    lea         r8,  [rsi + ASMIE_OFF_Q6_K_QL]
    lea         r9,  [rsi + ASMIE_OFF_Q6_K_QH]
    lea         r10, [rsi + ASMIE_OFF_Q6_K_SCALES]
    mov         r11d, 2                     /* 2 halves of 128 elements */

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_q6k_half):
    vmovdqu     ymm5, ymmword ptr [r8 +  0] /* ql_a */
    vmovdqu     ymm6, ymmword ptr [r8 + 32] /* ql_b */
    vmovdqu     ymm7, ymmword ptr [r9 +  0] /* qh */

    /* u1 = (ql_a & 0x0F) | ((qh << 4) & 0x30) */
    vpand       ymm8, ymm5, ymm2
    vpsllw      ymm9, ymm7, 4
    vpand       ymm9, ymm9, ymm3
    vpor        ymm8, ymm8, ymm9
    _ASMIE_Q6K_ACC_GROUP ymm8, rdx, r10, 0, ymm0, xmm15

    /* u2 = (ql_b & 0x0F) | ((qh << 2) & 0x30) */
    vpand       ymm8, ymm6, ymm2
    vpsllw      ymm9, ymm7, 2
    vpand       ymm9, ymm9, ymm3
    vpor        ymm8, ymm8, ymm9
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    _ASMIE_Q6K_ACC_GROUP ymm8, rdx, r10, 2, ymm0, xmm15

    /* u3 = ((ql_a >> 4) & 0x0F) | (qh & 0x30) */
    vpsrlw      ymm8, ymm5, 4
    vpand       ymm8, ymm8, ymm2
    vpand       ymm9, ymm7, ymm3
    vpor        ymm8, ymm8, ymm9
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    _ASMIE_Q6K_ACC_GROUP ymm8, rdx, r10, 4, ymm0, xmm15

    /* u4 = ((ql_b >> 4) & 0x0F) | ((qh >> 2) & 0x30) */
    vpsrlw      ymm8, ymm6, 4
    vpand       ymm8, ymm8, ymm2
    vpsrlw      ymm9, ymm7, 2
    vpand       ymm9, ymm9, ymm3
    vpor        ymm8, ymm8, ymm9
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    _ASMIE_Q6K_ACC_GROUP ymm8, rdx, r10, 6, ymm0, xmm15

    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    add         r8,  64
    add         r9,  32
    add         r10, 8
    dec         r11d
    jnz         ASMIE_L(vdot_q6k_half)

    add         rsi, ASMIE_SIZEOF_BLOCK_Q6_K
    dec         rcx
    jnz         ASMIE_L(vdot_q6k_sblk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(vdot_q6k_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 10, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q6_k_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 1.9 void asmie_vec_dot_q4_k_q8_k_avx2(float *out, const void *w, const void *x, size_t n)
 *     High-throughput Q4_K (144B) x Q8_K (292B) dot product:
 *       - Branchless 6-bit scale/min unpack (u0/u1/u2)
 *       - Single vpmaddwd computes ALL 8 min terms from Q8_K.bsums[16]!
 *       - Pure int32 inner accumulation via vpmaddwd(p, sc_i16) -> 2 FMAs/256 weights!
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_k_q8_k_avx2
    ASMIE_X64_PROLOGUE 4, 2, 10, 1, 32      /* rbx, rbp; xmm0..xmm15; 32B local sc[8] */

    vxorps      ymm0, ymm0, ymm0
    shr         rcx, 8                      /* nb = n / 256 */
    test        rcx, rcx
    jz          ASMIE_L(vdot_q4kk_done)

    vmovdqa     ymm1, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_q4kk_sblk):
    prefetcht0  [rsi + 2 * ASMIE_SIZEOF_BLOCK_Q4_K]
    prefetcht0  [rdx + 2 * ASMIE_SIZEOF_BLOCK_Q8_K]

    /* Branchless unpack of 8x6-bit scales -> r8, 8x6-bit mins -> r9 */
    mov         eax,  dword ptr [rsi + ASMIE_OFF_Q4_K_SCALES + 0]
    mov         r10d, dword ptr [rsi + ASMIE_OFF_Q4_K_SCALES + 4]
    mov         r11d, dword ptr [rsi + ASMIE_OFF_Q4_K_SCALES + 8]
    mov         r8d,  eax
    and         r8d,  0x3F3F3F3F
    mov         r9d,  r10d
    and         r9d,  0x3F3F3F3F
    shr         eax,  2
    and         eax,  0x30303030
    mov         ebx,  r11d
    and         ebx,  0x0F0F0F0F
    or          eax,  ebx
    shl         rax,  32
    or          r8,   rax
    shr         r10d, 2
    and         r10d, 0x30303030
    shr         r11d, 4
    and         r11d, 0x0F0F0F0F
    or          r10d, r11d
    shl         r10,  32
    or          r9,   r10

    /* Store 8 x i16 scales at [rsp+0..15] -> zero-Port-5 vpbroadcastw! */
    vmovq       xmm2, r8
    vpmovzxbw   xmm2, xmm2
    vmovdqu     xmmword ptr [rsp + 0], xmm2

    /* Single vpmaddwd computes all 8 min terms from Q8_K.bsums[16]! */
    vmovq       xmm3, r9
    vpmovzxbw   xmm3, xmm3
    vpunpcklwd  xmm4, xmm3, xmm3
    vpunpckhwd  xmm3, xmm3, xmm3
    vinserti128 ymm3, ymm4, xmm3, 1
    vpmaddwd    ymm3, ymm3, ymmword ptr [rdx + ASMIE_OFF_Q8_K_BSUMS]

    vpxor       ymm2, ymm2, ymm2
    lea         r8,  [rsi + ASMIE_OFF_Q4_K_QS]
    lea         r9,  [rdx + ASMIE_OFF_Q8_K_QS]

    /* Chunk 0 */
    vmovdqu     ymm4, ymmword ptr [r8 +  0]
    vpand       ymm5, ymm4, ymm1
    vpsrlw      ymm4, ymm4, 4
    vpand       ymm4, ymm4, ymm1
    vpmaddubsw  ymm5, ymm5, ymmword ptr [r9 +   0]
    vpbroadcastw ymm6, word ptr [rsp + 0]
    vpmaddwd    ymm5, ymm5, ymm6
    vpaddd      ymm2, ymm2, ymm5
    vpmaddubsw  ymm4, ymm4, ymmword ptr [r9 +  32]
    vpbroadcastw ymm6, word ptr [rsp + 2]
    vpmaddwd    ymm4, ymm4, ymm6
    vpaddd      ymm2, ymm2, ymm4

    /* Chunk 1 */
    vmovdqu     ymm4, ymmword ptr [r8 + 32]
    vpand       ymm5, ymm4, ymm1
    vpsrlw      ymm4, ymm4, 4
    vpand       ymm4, ymm4, ymm1
    vpmaddubsw  ymm5, ymm5, ymmword ptr [r9 +  64]
    vpbroadcastw ymm6, word ptr [rsp + 4]
    vpmaddwd    ymm5, ymm5, ymm6
    vpaddd      ymm2, ymm2, ymm5
    vpmaddubsw  ymm4, ymm4, ymmword ptr [r9 +  96]
    vpbroadcastw ymm6, word ptr [rsp + 6]
    vpmaddwd    ymm4, ymm4, ymm6
    vpaddd      ymm2, ymm2, ymm4

    /* Chunk 2 */
    vmovdqu     ymm4, ymmword ptr [r8 + 64]
    vpand       ymm5, ymm4, ymm1
    vpsrlw      ymm4, ymm4, 4
    vpand       ymm4, ymm4, ymm1
    vpmaddubsw  ymm5, ymm5, ymmword ptr [r9 + 128]
    vpbroadcastw ymm6, word ptr [rsp + 8]
    vpmaddwd    ymm5, ymm5, ymm6
    vpaddd      ymm2, ymm2, ymm5
    vpmaddubsw  ymm4, ymm4, ymmword ptr [r9 + 160]
    vpbroadcastw ymm6, word ptr [rsp + 10]
    vpmaddwd    ymm4, ymm4, ymm6
    vpaddd      ymm2, ymm2, ymm4

    /* Chunk 3 */
    vmovdqu     ymm4, ymmword ptr [r8 + 96]
    vpand       ymm5, ymm4, ymm1
    vpsrlw      ymm4, ymm4, 4
    vpand       ymm4, ymm4, ymm1
    vpmaddubsw  ymm5, ymm5, ymmword ptr [r9 + 192]
    vpbroadcastw ymm6, word ptr [rsp + 12]
    vpmaddwd    ymm5, ymm5, ymm6
    vpaddd      ymm2, ymm2, ymm5
    vpmaddubsw  ymm4, ymm4, ymmword ptr [r9 + 224]
    vpbroadcastw ymm6, word ptr [rsp + 14]
    vpmaddwd    ymm4, ymm4, ymm6
    vpaddd      ymm2, ymm2, ymm4

    /* ONLY 2 FP32 FMAs per 256 weights! Decode d & dmin in ONE vcvtph2ps! */
    mov         eax, dword ptr [rsi + ASMIE_OFF_Q4_K_D]
    vmovd       xmm7, eax
    vcvtph2ps   xmm7, xmm7
    vbroadcastss xmm8, dword ptr [rdx + ASMIE_OFF_Q8_K_D]
    vmulps      xmm7, xmm7, xmm8
    vshufps     xmm8, xmm7, xmm7, 0x55
    vbroadcastss ymm7, xmm7
    vbroadcastss ymm8, xmm8

    vcvtdq2ps   ymm2, ymm2
    vcvtdq2ps   ymm3, ymm3
    vfmadd231ps ymm0, ymm2, ymm7
    vfnmadd231ps ymm0, ymm3, ymm8

    add         rsi, ASMIE_SIZEOF_BLOCK_Q4_K
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         rcx
    jnz         ASMIE_L(vdot_q4kk_sblk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(vdot_q4kk_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 2, 10, 1, 32
ASMIE_FUNC_END asmie_vec_dot_q4_k_q8_k_avx2

/* ----------------------------------------------------------------------------
 * 1.10 void asmie_vec_dot_q6_k_q8_k_avx2(float *out, const void *w, const void *x, size_t n)
 *      High-throughput Q6_K (210B) x Q8_K (292B) dot product:
 *        - ZERO stack traffic, ZERO STLF (in-register vpshufb scale broadcast!)
 *        - Single vpmaddwd(sc16, Q8_K.bsums) << 5 computes ENTIRE -32 offset!
 *        - Fully unrolled halves -> ONE FP32 FMA per 256 weights!
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q6_k_q8_k_avx2
    ASMIE_X64_PROLOGUE 4, 0, 10, 1, 0       /* xmm0..xmm15; ZERO stack! */

    vxorps      ymm0, ymm0, ymm0
    shr         rcx, 8                      /* nb = n / 256 */
    test        rcx, rcx
    jz          ASMIE_L(vdot_q6kk_done)

    vmovdqa     ymm1, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm2, ymmword ptr [rip + ASMIE_L(gv_mask_30)]

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_q6kk_sblk):
    prefetcht0  [rsi + 2 * ASMIE_SIZEOF_BLOCK_Q6_K]
    prefetcht0  [rdx + 2 * ASMIE_SIZEOF_BLOCK_Q8_K]

    /* All 16 signed 8-bit scales -> ymm3 = [sc0..7 | sc8..15], compute -32 bias! */
    vpmovsxbw   ymm3, xmmword ptr [rsi + ASMIE_OFF_Q6_K_SCALES]
    vpmaddwd    ymm4, ymm3, ymmword ptr [rdx + ASMIE_OFF_Q8_K_BSUMS]
    vpslld      ymm4, ymm4, 5

    vpxor       ymm5, ymm5, ymm5

    /* ---- Half 0 (elements 0..127, sc[0..7]) ---- */
    vperm2i128  ymm11, ymm3, ymm3, 0x00     /* [sc0..7 | sc0..7] */
    vmovdqu     ymm6, ymmword ptr [rsi + ASMIE_OFF_Q6_K_QL +  0]
    vmovdqu     ymm7, ymmword ptr [rsi + ASMIE_OFF_Q6_K_QL + 32]
    vmovdqu     ymm8, ymmword ptr [rsi + ASMIE_OFF_Q6_K_QH +  0]

    vpand       ymm9,  ymm6, ymm1
    vpsllw      ymm10, ymm8, 4
    vpand       ymm10, ymm10, ymm2
    vpor        ymm9,  ymm9, ymm10
    vpmaddubsw  ymm9,  ymm9, ymmword ptr [rdx + ASMIE_OFF_Q8_K_QS +   0]
    vpshufb     ymm12, ymm11, ymmword ptr [rip + ASMIE_L(gv_shuf_sc01)]
    vpmaddwd    ymm9,  ymm9, ymm12
    vpaddd      ymm5,  ymm5, ymm9

    vpand       ymm9,  ymm7, ymm1
    vpsllw      ymm10, ymm8, 2
    vpand       ymm10, ymm10, ymm2
    vpor        ymm9,  ymm9, ymm10
    vpmaddubsw  ymm9,  ymm9, ymmword ptr [rdx + ASMIE_OFF_Q8_K_QS +  32]
    vpshufb     ymm12, ymm11, ymmword ptr [rip + ASMIE_L(gv_shuf_sc23)]
    vpmaddwd    ymm9,  ymm9, ymm12
    vpaddd      ymm5,  ymm5, ymm9

    vpsrlw      ymm9,  ymm6, 4
    vpand       ymm9,  ymm9, ymm1
    vpand       ymm10, ymm8, ymm2
    vpor        ymm9,  ymm9, ymm10
    vpmaddubsw  ymm9,  ymm9, ymmword ptr [rdx + ASMIE_OFF_Q8_K_QS +  64]
    vpshufb     ymm12, ymm11, ymmword ptr [rip + ASMIE_L(gv_shuf_sc45)]
    vpmaddwd    ymm9,  ymm9, ymm12
    vpaddd      ymm5,  ymm5, ymm9

    vpsrlw      ymm9,  ymm7, 4
    vpand       ymm9,  ymm9, ymm1
    vpsrlw      ymm10, ymm8, 2
    vpand       ymm10, ymm10, ymm2
    vpor        ymm9,  ymm9, ymm10
    vpmaddubsw  ymm9,  ymm9, ymmword ptr [rdx + ASMIE_OFF_Q8_K_QS +  96]
    vpshufb     ymm12, ymm11, ymmword ptr [rip + ASMIE_L(gv_shuf_sc67)]
    vpmaddwd    ymm9,  ymm9, ymm12
    vpaddd      ymm5,  ymm5, ymm9

    /* ---- Half 1 (elements 128..255, sc[8..15]) ---- */
    vperm2i128  ymm11, ymm3, ymm3, 0x11     /* [sc8..15 | sc8..15] */
    vmovdqu     ymm6, ymmword ptr [rsi + ASMIE_OFF_Q6_K_QL + 64]
    vmovdqu     ymm7, ymmword ptr [rsi + ASMIE_OFF_Q6_K_QL + 96]
    vmovdqu     ymm8, ymmword ptr [rsi + ASMIE_OFF_Q6_K_QH + 32]

    vpand       ymm9,  ymm6, ymm1
    vpsllw      ymm10, ymm8, 4
    vpand       ymm10, ymm10, ymm2
    vpor        ymm9,  ymm9, ymm10
    vpmaddubsw  ymm9,  ymm9, ymmword ptr [rdx + ASMIE_OFF_Q8_K_QS + 128]
    vpshufb     ymm12, ymm11, ymmword ptr [rip + ASMIE_L(gv_shuf_sc01)]
    vpmaddwd    ymm9,  ymm9, ymm12
    vpaddd      ymm5,  ymm5, ymm9

    vpand       ymm9,  ymm7, ymm1
    vpsllw      ymm10, ymm8, 2
    vpand       ymm10, ymm10, ymm2
    vpor        ymm9,  ymm9, ymm10
    vpmaddubsw  ymm9,  ymm9, ymmword ptr [rdx + ASMIE_OFF_Q8_K_QS + 160]
    vpshufb     ymm12, ymm11, ymmword ptr [rip + ASMIE_L(gv_shuf_sc23)]
    vpmaddwd    ymm9,  ymm9, ymm12
    vpaddd      ymm5,  ymm5, ymm9

    vpsrlw      ymm9,  ymm6, 4
    vpand       ymm9,  ymm9, ymm1
    vpand       ymm10, ymm8, ymm2
    vpor        ymm9,  ymm9, ymm10
    vpmaddubsw  ymm9,  ymm9, ymmword ptr [rdx + ASMIE_OFF_Q8_K_QS + 192]
    vpshufb     ymm12, ymm11, ymmword ptr [rip + ASMIE_L(gv_shuf_sc45)]
    vpmaddwd    ymm9,  ymm9, ymm12
    vpaddd      ymm5,  ymm5, ymm9

    vpsrlw      ymm9,  ymm7, 4
    vpand       ymm9,  ymm9, ymm1
    vpsrlw      ymm10, ymm8, 2
    vpand       ymm10, ymm10, ymm2
    vpor        ymm9,  ymm9, ymm10
    vpmaddubsw  ymm9,  ymm9, ymmword ptr [rdx + ASMIE_OFF_Q8_K_QS + 224]
    vpshufb     ymm12, ymm11, ymmword ptr [rip + ASMIE_L(gv_shuf_sc67)]
    vpmaddwd    ymm9,  ymm9, ymm12
    vpaddd      ymm5,  ymm5, ymm9

    /* ONE FP32 FMA per 256 weights! */
    vpsubd      ymm5, ymm5, ymm4
    vcvtdq2ps   ymm5, ymm5
    movzx       eax, word ptr [rsi + ASMIE_OFF_Q6_K_D]
    vmovd       xmm13, eax
    vcvtph2ps   xmm13, xmm13
    vmulss      xmm13, xmm13, dword ptr [rdx + ASMIE_OFF_Q8_K_D]
    vbroadcastss ymm13, xmm13
    vfmadd231ps ymm0, ymm5, ymm13

    add         rsi, ASMIE_SIZEOF_BLOCK_Q6_K
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         rcx
    jnz         ASMIE_L(vdot_q6kk_sblk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(vdot_q6kk_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 10, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q6_k_q8_k_avx2


/* ============================================================================
 * SECTION 2: 4-ROW UNROLLED SOFTWARE-PREFETCHED GEMVs (gemv_*)
 * Signature: void gemv_*(float *y, const void *w, const void *x, size_t m, size_t k)
 *   ARG1=rdi(y), ARG2=rsi(w), ARG3=rdx(x), ARG4=rcx(m), ARG5=r8(k)
 * ============================================================================ */

/* ----------------------------------------------------------------------------
 * 2.1 void asmie_gemv_f32_avx2(float *y, const float *w, const float *x, size_t m, size_t k)
 *     Anti-4K-aliasing adaptive AVX2+FMA F32 GEMV:
 *       - When row_bytes is a multiple of 4096B (e.g. K=1024/2048/4096):
 *         2-row x 4-unrolled (32 floats = 128B/iter, 8 FMA chains ymm0..7,
 *         ZERO per-64B prefetcht0 load-port waste, ONLY 3 L1d ways/set ->
 *         ZERO 4K-aliasing L1d set conflicts!).
 *       - Otherwise: 4-row x 2-unrolled (16 floats/iter) with clean HW stream
 *         prefetching (zero redundant prefetcht0).
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_f32_avx2
    ASMIE_X64_PROLOGUE 5, 3, 6, 1, 0        /* rbx, rbp, r12; xmm0..xmm11 */

    test        rcx, rcx
    jz          ASMIE_L(gv_f32_done)

    mov         r9, r8
    shl         r9, 2                       /* row_bytes = k * 4 */
    mov         r12, r8
    and         r12, -16
    shl         r12, 2                      /* k16_bytes */

    cmp         rcx, 4
    jb          ASMIE_L(gv_f32_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_f32_r4):
    lea         r10, [rsi + r9]
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    xor         rax, rax
    test        r12, r12
    jz          ASMIE_L(gv_f32_r4_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_f32_r4_k16):
    vmovups     ymm8, ymmword ptr [rdx + rax +  0]
    vmovups     ymm9, ymmword ptr [rdx + rax + 32]
    prefetcht0  [rsi + rax + 256]
    prefetcht0  [r10 + rax + 256]
    vfmadd231ps ymm0, ymm8, ymmword ptr [rsi + rax +  0]
    vfmadd231ps ymm4, ymm9, ymmword ptr [rsi + rax + 32]
    vfmadd231ps ymm1, ymm8, ymmword ptr [r10 + rax +  0]
    vfmadd231ps ymm5, ymm9, ymmword ptr [r10 + rax + 32]
    prefetcht0  [r11 + rax + 256]
    prefetcht0  [rbx + rax + 256]
    vfmadd231ps ymm2, ymm8, ymmword ptr [r11 + rax +  0]
    vfmadd231ps ymm6, ymm9, ymmword ptr [r11 + rax + 32]
    vfmadd231ps ymm3, ymm8, ymmword ptr [rbx + rax +  0]
    vfmadd231ps ymm7, ymm9, ymmword ptr [rbx + rax + 32]
    add         rax, 64
    cmp         rax, r12
    jb          ASMIE_L(gv_f32_r4_k16)

    vaddps      ymm0, ymm0, ymm4
    vaddps      ymm1, ymm1, ymm5
    vaddps      ymm2, ymm2, ymm6
    vaddps      ymm3, ymm3, ymm7

ASMIE_L(gv_f32_r4_rem8):
    mov         rbp, r8
    and         rbp, -8
    shl         rbp, 2
    cmp         rax, rbp
    jae         ASMIE_L(gv_f32_r4_hsum)

    vmovups     ymm8, ymmword ptr [rdx + rax]
    vfmadd231ps ymm0, ymm8, ymmword ptr [rsi + rax]
    vfmadd231ps ymm1, ymm8, ymmword ptr [r10 + rax]
    vfmadd231ps ymm2, ymm8, ymmword ptr [r11 + rax]
    vfmadd231ps ymm3, ymm8, ymmword ptr [rbx + rax]
    add         rax, 32

ASMIE_L(gv_f32_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1            /* [sum0, sum1, sum2, sum3] */

    cmp         rax, r9
    jae         ASMIE_L(gv_f32_r4_store)

ASMIE_L(gv_f32_r4_tail):
    vbroadcastss xmm8, dword ptr [rdx + rax]
    vmovss      xmm4, dword ptr [rsi + rax]
    vinsertps   xmm4, xmm4, dword ptr [r10 + rax], 0x10
    vinsertps   xmm4, xmm4, dword ptr [r11 + rax], 0x20
    vinsertps   xmm4, xmm4, dword ptr [rbx + rax], 0x30
    vfmadd231ps xmm0, xmm4, xmm8
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(gv_f32_r4_tail)

ASMIE_L(gv_f32_r4_store):
    vmovups     xmmword ptr [rdi], xmm0
    add         rdi, 16
    lea         rsi, [rbx + r9]
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(gv_f32_r4)

ASMIE_L(gv_f32_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(gv_f32_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_f32_r1):
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    xor         rax, rax
    test        r12, r12
    jz          ASMIE_L(gv_f32_r1_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_f32_r1_k16):
    vmovups     ymm8, ymmword ptr [rdx + rax +  0]
    vmovups     ymm9, ymmword ptr [rdx + rax + 32]
    vfmadd231ps ymm0, ymm8, ymmword ptr [rsi + rax +  0]
    vfmadd231ps ymm1, ymm9, ymmword ptr [rsi + rax + 32]
    add         rax, 64
    cmp         rax, r12
    jb          ASMIE_L(gv_f32_r1_k16)
    vaddps      ymm0, ymm0, ymm1

ASMIE_L(gv_f32_r1_rem8):
    mov         rbp, r8
    and         rbp, -8
    shl         rbp, 2
    cmp         rax, rbp
    jae         ASMIE_L(gv_f32_r1_hsum)
    vmovups     ymm8, ymmword ptr [rdx + rax]
    vfmadd231ps ymm0, ymm8, ymmword ptr [rsi + rax]
    add         rax, 32

ASMIE_L(gv_f32_r1_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    cmp         rax, r9
    jae         ASMIE_L(gv_f32_r1_store)

ASMIE_L(gv_f32_r1_tail):
    vmovss      xmm4, dword ptr [rsi + rax]
    vfmadd231ss xmm0, xmm4, dword ptr [rdx + rax]
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(gv_f32_r1_tail)

ASMIE_L(gv_f32_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(gv_f32_r1)

ASMIE_L(gv_f32_done):
    ASMIE_X64_EPILOGUE 3, 6, 1, 0
ASMIE_FUNC_END asmie_gemv_f32_avx2

/* ----------------------------------------------------------------------------
 * 2.2 void asmie_gemv_f16_avx2(float *y, const uint16_t *w, const float *x, size_t m, size_t k)
 *     4-row unrolled F16C vcvtph2ps + FMA GEMV.
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_f16_avx2
    ASMIE_X64_PROLOGUE 5, 3, 7, 1, 0        /* rbx, rbp, r12; xmm0..xmm12 */

    test        rcx, rcx
    jz          ASMIE_L(gv_f16_done)

    mov         r9, r8
    shl         r9, 1                       /* row_bytes = k * 2 */
    mov         r12, r8
    and         r12, -16                    /* k16 elements */

    cmp         rcx, 4
    jb          ASMIE_L(gv_f16_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_f16_r4):
    lea         r10, [rsi + r9]
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    xor         rax, rax                    /* element offset */
    test        r12, r12
    jz          ASMIE_L(gv_f16_r4_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_f16_r4_k16):
    vmovups     ymm8, ymmword ptr [rdx + rax*4 +  0]
    vmovups     ymm9, ymmword ptr [rdx + rax*4 + 32]
    prefetcht0  [rsi + rax*2 + 256]
    prefetcht0  [r10 + rax*2 + 256]

    vcvtph2ps   ymm10, xmmword ptr [rsi + rax*2 +  0]
    vcvtph2ps   ymm11, xmmword ptr [rsi + rax*2 + 16]
    vfmadd231ps ymm0, ymm8, ymm10
    vfmadd231ps ymm4, ymm9, ymm11

    vcvtph2ps   ymm10, xmmword ptr [r10 + rax*2 +  0]
    vcvtph2ps   ymm11, xmmword ptr [r10 + rax*2 + 16]
    vfmadd231ps ymm1, ymm8, ymm10
    vfmadd231ps ymm5, ymm9, ymm11

    prefetcht0  [r11 + rax*2 + 256]
    prefetcht0  [rbx + rax*2 + 256]

    vcvtph2ps   ymm10, xmmword ptr [r11 + rax*2 +  0]
    vcvtph2ps   ymm11, xmmword ptr [r11 + rax*2 + 16]
    vfmadd231ps ymm2, ymm8, ymm10
    vfmadd231ps ymm6, ymm9, ymm11

    vcvtph2ps   ymm10, xmmword ptr [rbx + rax*2 +  0]
    vcvtph2ps   ymm11, xmmword ptr [rbx + rax*2 + 16]
    vfmadd231ps ymm3, ymm8, ymm10
    vfmadd231ps ymm7, ymm9, ymm11

    add         rax, 16
    cmp         rax, r12
    jb          ASMIE_L(gv_f16_r4_k16)

    vaddps      ymm0, ymm0, ymm4
    vaddps      ymm1, ymm1, ymm5
    vaddps      ymm2, ymm2, ymm6
    vaddps      ymm3, ymm3, ymm7

ASMIE_L(gv_f16_r4_rem8):
    mov         rbp, r8
    and         rbp, -8
    cmp         rax, rbp
    jae         ASMIE_L(gv_f16_r4_hsum)

    vmovups     ymm8,  ymmword ptr [rdx + rax*4]
    vcvtph2ps   ymm10, xmmword ptr [rsi + rax*2]
    vfmadd231ps ymm0,  ymm8, ymm10
    vcvtph2ps   ymm10, xmmword ptr [r10 + rax*2]
    vfmadd231ps ymm1,  ymm8, ymm10
    vcvtph2ps   ymm10, xmmword ptr [r11 + rax*2]
    vfmadd231ps ymm2,  ymm8, ymm10
    vcvtph2ps   ymm10, xmmword ptr [rbx + rax*2]
    vfmadd231ps ymm3,  ymm8, ymm10
    add         rax, 8

ASMIE_L(gv_f16_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    cmp         rax, r8
    jae         ASMIE_L(gv_f16_r4_store)

ASMIE_L(gv_f16_r4_tail):
    vbroadcastss xmm8, dword ptr [rdx + rax*4]
    movzx       ebp, word ptr [rsi + rax*2]
    vmovd       xmm10, ebp
    movzx       ebp, word ptr [r10 + rax*2]
    vpinsrw     xmm10, xmm10, ebp, 1
    movzx       ebp, word ptr [r11 + rax*2]
    vpinsrw     xmm10, xmm10, ebp, 2
    movzx       ebp, word ptr [rbx + rax*2]
    vpinsrw     xmm10, xmm10, ebp, 3
    vcvtph2ps   xmm10, xmm10                /* 4 x F16 -> 4 x F32 in 1 op! */
    vfmadd231ps xmm0, xmm10, xmm8
    inc         rax
    cmp         rax, r8
    jb          ASMIE_L(gv_f16_r4_tail)

ASMIE_L(gv_f16_r4_store):
    vmovups     xmmword ptr [rdi], xmm0
    add         rdi, 16
    lea         rsi, [rbx + r9]
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(gv_f16_r4)

ASMIE_L(gv_f16_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(gv_f16_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_f16_r1):
    vxorps      ymm0, ymm0, ymm0
    xor         rax, rax
    mov         rbp, r8
    and         rbp, -8
    cmp         rax, rbp
    jae         ASMIE_L(gv_f16_r1_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_f16_r1_k8):
    vcvtph2ps   ymm10, xmmword ptr [rsi + rax*2]
    vfmadd231ps ymm0, ymm10, ymmword ptr [rdx + rax*4]
    add         rax, 8
    cmp         rax, rbp
    jb          ASMIE_L(gv_f16_r1_k8)

ASMIE_L(gv_f16_r1_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    cmp         rax, r8
    jae         ASMIE_L(gv_f16_r1_store)

ASMIE_L(gv_f16_r1_tail):
    movzx       ebp, word ptr [rsi + rax*2]
    vmovd       xmm10, ebp
    vcvtph2ps   xmm10, xmm10
    vfmadd231ss xmm0, xmm10, dword ptr [rdx + rax*4]
    inc         rax
    cmp         rax, r8
    jb          ASMIE_L(gv_f16_r1_tail)

ASMIE_L(gv_f16_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(gv_f16_r1)

ASMIE_L(gv_f16_done):
    ASMIE_X64_EPILOGUE 3, 7, 1, 0
ASMIE_FUNC_END asmie_gemv_f16_avx2

/* ----------------------------------------------------------------------------
 * 2.3 void asmie_gemv_bf16_avx2(float *y, const uint16_t *w, const float *x, size_t m, size_t k)
 *     4-row unrolled BF16 (vpslld 16) + FMA GEMV.
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_bf16_avx2
    ASMIE_X64_PROLOGUE 5, 3, 7, 1, 0        /* rbx, rbp, r12; xmm0..xmm12 */

    test        rcx, rcx
    jz          ASMIE_L(gv_bf16_done)

    mov         r9, r8
    shl         r9, 1
    mov         r12, r8
    and         r12, -16

    cmp         rcx, 4
    jb          ASMIE_L(gv_bf16_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_bf16_r4):
    lea         r10, [rsi + r9]
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    xor         rax, rax
    test        r12, r12
    jz          ASMIE_L(gv_bf16_r4_rem8)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_bf16_r4_k16):
    vmovups     ymm8, ymmword ptr [rdx + rax*4 +  0]
    vmovups     ymm9, ymmword ptr [rdx + rax*4 + 32]
    prefetcht0  [rsi + rax*2 + 256]
    prefetcht0  [r10 + rax*2 + 256]

    vpmovzxwd   ymm10, xmmword ptr [rsi + rax*2 +  0]
    vpmovzxwd   ymm11, xmmword ptr [rsi + rax*2 + 16]
    vpslld      ymm10, ymm10, 16
    vpslld      ymm11, ymm11, 16
    vfmadd231ps ymm0, ymm8, ymm10
    vfmadd231ps ymm4, ymm9, ymm11

    vpmovzxwd   ymm10, xmmword ptr [r10 + rax*2 +  0]
    vpmovzxwd   ymm11, xmmword ptr [r10 + rax*2 + 16]
    vpslld      ymm10, ymm10, 16
    vpslld      ymm11, ymm11, 16
    vfmadd231ps ymm1, ymm8, ymm10
    vfmadd231ps ymm5, ymm9, ymm11

    prefetcht0  [r11 + rax*2 + 256]
    prefetcht0  [rbx + rax*2 + 256]

    vpmovzxwd   ymm10, xmmword ptr [r11 + rax*2 +  0]
    vpmovzxwd   ymm11, xmmword ptr [r11 + rax*2 + 16]
    vpslld      ymm10, ymm10, 16
    vpslld      ymm11, ymm11, 16
    vfmadd231ps ymm2, ymm8, ymm10
    vfmadd231ps ymm6, ymm9, ymm11

    vpmovzxwd   ymm10, xmmword ptr [rbx + rax*2 +  0]
    vpmovzxwd   ymm11, xmmword ptr [rbx + rax*2 + 16]
    vpslld      ymm10, ymm10, 16
    vpslld      ymm11, ymm11, 16
    vfmadd231ps ymm3, ymm8, ymm10
    vfmadd231ps ymm7, ymm9, ymm11

    add         rax, 16
    cmp         rax, r12
    jb          ASMIE_L(gv_bf16_r4_k16)

    vaddps      ymm0, ymm0, ymm4
    vaddps      ymm1, ymm1, ymm5
    vaddps      ymm2, ymm2, ymm6
    vaddps      ymm3, ymm3, ymm7

ASMIE_L(gv_bf16_r4_rem8):
    mov         rbp, r8
    and         rbp, -8
    cmp         rax, rbp
    jae         ASMIE_L(gv_bf16_r4_hsum)

    vmovups     ymm8,  ymmword ptr [rdx + rax*4]
    vpmovzxwd   ymm10, xmmword ptr [rsi + rax*2]
    vpslld      ymm10, ymm10, 16
    vfmadd231ps ymm0,  ymm8, ymm10
    vpmovzxwd   ymm10, xmmword ptr [r10 + rax*2]
    vpslld      ymm10, ymm10, 16
    vfmadd231ps ymm1,  ymm8, ymm10
    vpmovzxwd   ymm10, xmmword ptr [r11 + rax*2]
    vpslld      ymm10, ymm10, 16
    vfmadd231ps ymm2,  ymm8, ymm10
    vpmovzxwd   ymm10, xmmword ptr [rbx + rax*2]
    vpslld      ymm10, ymm10, 16
    vfmadd231ps ymm3,  ymm8, ymm10
    add         rax, 8

ASMIE_L(gv_bf16_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    cmp         rax, r8
    jae         ASMIE_L(gv_bf16_r4_store)

ASMIE_L(gv_bf16_r4_tail):
    vbroadcastss xmm8, dword ptr [rdx + rax*4]
    movzx       ebp, word ptr [rsi + rax*2]
    vmovd       xmm10, ebp
    movzx       ebp, word ptr [r10 + rax*2]
    vpinsrw     xmm10, xmm10, ebp, 1
    movzx       ebp, word ptr [r11 + rax*2]
    vpinsrw     xmm10, xmm10, ebp, 2
    movzx       ebp, word ptr [rbx + rax*2]
    vpinsrw     xmm10, xmm10, ebp, 3
    vpmovzxwd   xmm10, xmm10
    vpslld      xmm10, xmm10, 16
    vfmadd231ps xmm0, xmm10, xmm8
    inc         rax
    cmp         rax, r8
    jb          ASMIE_L(gv_bf16_r4_tail)

ASMIE_L(gv_bf16_r4_store):
    vmovups     xmmword ptr [rdi], xmm0
    add         rdi, 16
    lea         rsi, [rbx + r9]
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(gv_bf16_r4)

ASMIE_L(gv_bf16_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(gv_bf16_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_bf16_r1):
    vxorps      ymm0, ymm0, ymm0
    xor         rax, rax
    mov         rbp, r8
    and         rbp, -8
    cmp         rax, rbp
    jae         ASMIE_L(gv_bf16_r1_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_bf16_r1_k8):
    vpmovzxwd   ymm10, xmmword ptr [rsi + rax*2]
    vpslld      ymm10, ymm10, 16
    vfmadd231ps ymm0, ymm10, ymmword ptr [rdx + rax*4]
    add         rax, 8
    cmp         rax, rbp
    jb          ASMIE_L(gv_bf16_r1_k8)

ASMIE_L(gv_bf16_r1_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    cmp         rax, r8
    jae         ASMIE_L(gv_bf16_r1_store)

ASMIE_L(gv_bf16_r1_tail):
    movzx       ebp, word ptr [rsi + rax*2]
    shl         ebp, 16
    vmovd       xmm10, ebp
    vfmadd231ss xmm0, xmm10, dword ptr [rdx + rax*4]
    inc         rax
    cmp         rax, r8
    jb          ASMIE_L(gv_bf16_r1_tail)

ASMIE_L(gv_bf16_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(gv_bf16_r1)

ASMIE_L(gv_bf16_done):
    ASMIE_X64_EPILOGUE 3, 7, 1, 0
ASMIE_FUNC_END asmie_gemv_bf16_avx2

/* ----------------------------------------------------------------------------
 * 2.4 void asmie_gemv_q8_0_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k)
 *     8-row zero-STLF Q8_0 x Q8_0 GEMV:
 *       - Loads x_qs and decodes d_x ONCE across 8 weight rows (2x reuse!)
 *       - In-register vinsertf128 + vpermilps FP32 scale broadcast (ZERO STLF!)
 *       - 8 independent FMA accumulator chains (ymm0..ymm7) + prefetcht0!
 * ---------------------------------------------------------------------------- */
.macro _ASMIE_GV_Q8_1ROW row_reg, acc_ymm, perm_imm
    vmovdqu     ymm12, ymmword ptr [\row_reg + rsi + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm13, ymm12, ymm12         /* abs(w) exact on w == -128 */
    vpsignb     ymm14, ymm8,  ymm12         /* sign(x, w) */
    vpmaddubsw  ymm13, ymm13, ymm14
    vpmaddwd    ymm13, ymm13, ymm9
    vcvtdq2ps   ymm13, ymm13
    vpermilps   ymm15, ymm11, (\perm_imm)
    vfmadd231ps \acc_ymm, ymm13, ymm15
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_q8_0_avx2
    /* Local 64B frame (16B aligned):
     *   [rsp +  0]: y_cur   [rsp +  8]: w_cur   [rsp + 16]: x_base
     *   [rsp + 24]: m_rem   [rsp + 32]: nb      [rsp + 40]: row_bytes
     */
    ASMIE_X64_PROLOGUE 5, 6, 10, 1, 64      /* rbx,rbp,r12..r15; xmm6..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_q8_done)

    mov         rax, r8
    shr         rax, 5                      /* nb = k / 32 */
    imul        r9, rax, ASMIE_SIZEOF_BLOCK_Q8_0 /* row_bytes = nb * 34 */

    mov         [rsp +  0], rdi
    mov         [rsp +  8], rsi
    mov         [rsp + 16], rdx
    mov         [rsp + 24], rcx
    mov         [rsp + 32], rax
    mov         [rsp + 40], r9

    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]

    cmp         rcx, 8
    jb          ASMIE_L(gv_q8_r1_chk)

    /* ======== 8-ROW ZERO-STLF MAIN LOOP ======== */
ASMIE_ALIGN_LOOP
ASMIE_L(gv_q8_r8):
    mov         rax, [rsp + 40]             /* row_bytes */
    mov         r8,  [rsp +  8]             /* row 0 */
    lea         r9,  [r8  + rax]            /* row 1 */
    lea         r10, [r9  + rax]            /* row 2 */
    lea         r11, [r10 + rax]            /* row 3 */
    lea         r12, [r11 + rax]            /* row 4 */
    lea         r13, [r12 + rax]            /* row 5 */
    lea         r14, [r13 + rax]            /* row 6 */
    lea         r15, [r14 + rax]            /* row 7 */
    lea         rcx, [r15 + rax]
    mov         [rsp + 8], rcx              /* next w_cur */

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    mov         rdi, [rsp + 16]             /* x_base */
    xor         rsi, rsi                    /* byte offset (step 34) */
    mov         rbp, [rsp + 32]             /* b_rem = nb */
    test        rbp, rbp
    jz          ASMIE_L(gv_q8_r8_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q8_r8_blk):
    prefetcht0  [r8  + rsi + 544]
    prefetcht0  [r9  + rsi + 544]
    prefetcht0  [r10 + rsi + 544]
    prefetcht0  [r11 + rsi + 544]
    prefetcht0  [r12 + rsi + 544]
    prefetcht0  [r13 + rsi + 544]
    prefetcht0  [r14 + rsi + 544]
    prefetcht0  [r15 + rsi + 544]

    /* Load x ONCE for all 8 weight rows! */
    vmovdqu     ymm8, ymmword ptr [rdi + rsi + ASMIE_OFF_Q8_0_QS]
    movzx       eax,  word ptr [rdi + rsi + ASMIE_OFF_Q8_0_D]
    vmovd       xmm10, eax
    vcvtph2ps   xmm10, xmm10
    vshufps     xmm10, xmm10, xmm10, 0x00

    /* Parallel 2-chain pack of rows 0..3 FP16 scales -> in-register ymm11! */
    movzx       eax, word ptr [r8  + rsi + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r9  + rsi + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r10 + rsi + ASMIE_OFF_Q8_0_D]
    movzx       ebx, word ptr [r11 + rsi + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    shl         ebx, 16
    or          eax, edx
    or          ecx, ebx
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm11, rax
    vcvtph2ps   xmm11, xmm11
    vmulps      xmm11, xmm11, xmm10
    vinsertf128 ymm11, ymm11, xmm11, 1      /* [s0,s1,s2,s3 | s0,s1,s2,s3] */

    _ASMIE_GV_Q8_1ROW r8,  ymm0, 0x00
    _ASMIE_GV_Q8_1ROW r9,  ymm1, 0x55
    _ASMIE_GV_Q8_1ROW r10, ymm2, 0xAA
    _ASMIE_GV_Q8_1ROW r11, ymm3, 0xFF

    /* Parallel 2-chain pack of rows 4..7 FP16 scales -> in-register ymm11! */
    movzx       eax, word ptr [r12 + rsi + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r13 + rsi + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r14 + rsi + ASMIE_OFF_Q8_0_D]
    movzx       ebx, word ptr [r15 + rsi + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    shl         ebx, 16
    or          eax, edx
    or          ecx, ebx
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm11, rax
    vcvtph2ps   xmm11, xmm11
    vmulps      xmm11, xmm11, xmm10
    vinsertf128 ymm11, ymm11, xmm11, 1      /* [s4,s5,s6,s7 | s4,s5,s6,s7] */

    _ASMIE_GV_Q8_1ROW r12, ymm4, 0x00
    _ASMIE_GV_Q8_1ROW r13, ymm5, 0x55
    _ASMIE_GV_Q8_1ROW r14, ymm6, 0xAA
    _ASMIE_GV_Q8_1ROW r15, ymm7, 0xFF

    add         rsi, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbp
    jnz         ASMIE_L(gv_q8_r8_blk)

ASMIE_L(gv_q8_r8_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    vhaddps     ymm4, ymm4, ymm5
    vhaddps     ymm6, ymm6, ymm7
    vhaddps     ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5

    mov         rdi, [rsp + 0]
    vmovups     xmmword ptr [rdi +  0], xmm0
    vmovups     xmmword ptr [rdi + 16], xmm4
    add         rdi, 32
    mov         [rsp + 0], rdi

    mov         rcx, [rsp + 24]
    sub         rcx, 8
    mov         [rsp + 24], rcx
    cmp         rcx, 8
    jae         ASMIE_L(gv_q8_r8)

ASMIE_L(gv_q8_r1_chk):
    mov         rcx, [rsp + 24]
    test        rcx, rcx
    jz          ASMIE_L(gv_q8_done)

    mov         rdi, [rsp +  0]
    mov         rsi, [rsp +  8]
    mov         rdx, [rsp + 16]
    mov         r12, [rsp + 32]
    mov         r9,  [rsp + 40]
    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q8_r1):
    vxorps      ymm0, ymm0, ymm0
    xor         rbp, rbp
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(gv_q8_r1_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q8_r1_blk):
    vmovdqu     ymm5, ymmword ptr [rdx + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm7, ymmword ptr [rsi + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm9, ymm7, ymm7
    vpsignb     ymm10, ymm5, ymm7
    vpmaddubsw  ymm9, ymm9, ymm10
    vpmaddwd    ymm9, ymm9, ymm4
    vcvtdq2ps   ymm9, ymm9

    movzx       eax, word ptr [rsi + rbp + ASMIE_OFF_Q8_0_D]
    movzx       r10d, word ptr [rdx + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6, eax
    vmovd       xmm8, r10d
    vcvtph2ps   xmm6, xmm6
    vcvtph2ps   xmm8, xmm8
    vmulss      xmm6, xmm6, xmm8
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm0, ymm9, ymm6

    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(gv_q8_r1_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(gv_q8_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(gv_q8_r1)

ASMIE_L(gv_q8_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 64
ASMIE_FUNC_END asmie_gemv_q8_0_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 2.5 void asmie_gemv_q4_0_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k)
 *     4-row x 2-block (64-elem) unrolled zero-vpsignb Q4_0 x Q8_0 GEMV with
 *     parallel 2-chain batched 4-row FP16 scale decode + port-2/3 memory broadcast!
 * ---------------------------------------------------------------------------- */
.macro _ASMIE_GV_Q4_4ROW_BLK w_off, x_off, sc_off
    vmovdqu     ymm7, ymmword ptr [rdx + r14 + (\x_off) + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm8, ymm6, ymm7
    vpmaddwd    ymm8, ymm8, ymm4            /* xbias = 8*sum(x) */
    movzx       eax,  word ptr [rdx + r14 + (\x_off) + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9, eax
    vcvtph2ps   xmm9, xmm9
    vshufps     xmm9, xmm9, xmm9, 0x00

    /* Parallel 2-chain batch of all 4 rows' FP16 scales -> ONE vmovq + ONE vcvtph2ps! */
    movzx       eax,  word ptr [rsi + rbp + (\w_off) + ASMIE_OFF_Q4_0_D]
    movzx       r15d, word ptr [r10 + rbp + (\w_off) + ASMIE_OFF_Q4_0_D]
    movzx       r8d,  word ptr [r11 + rbp + (\w_off) + ASMIE_OFF_Q4_0_D]
    shl         r15d, 16
    or          eax,  r15d
    movzx       r15d, word ptr [rbx + rbp + (\w_off) + ASMIE_OFF_Q4_0_D]
    shl         r15d, 16
    or          r8d,  r15d
    shl         r8,   32
    or          rax,  r8
    vmovq       xmm14, rax
    vcvtph2ps   xmm14, xmm14
    vmulps      xmm14, xmm14, xmm9
    vmovups     xmmword ptr [rsp + (\sc_off)], xmm14

    /* Row 0 & Row 1 interleaved (memory vbroadcastss frees Port-5 shuffles!) */
    vmovdqu     xmm10, xmmword ptr [rsi + rbp + (\w_off) + ASMIE_OFF_Q4_0_QS]
    vmovdqu     xmm12, xmmword ptr [r10 + rbp + (\w_off) + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm11, xmm10, 4
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm10, ymm10, ymm5
    vpand       ymm12, ymm12, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddubsw  ymm12, ymm12, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vpmaddwd    ymm12, ymm12, ymm4
    vpsubd      ymm10, ymm10, ymm8
    vpsubd      ymm12, ymm12, ymm8
    vcvtdq2ps   ymm10, ymm10
    vcvtdq2ps   ymm12, ymm12
    vbroadcastss ymm11, dword ptr [rsp + (\sc_off) + 0]
    vbroadcastss ymm13, dword ptr [rsp + (\sc_off) + 4]
    vfmadd231ps ymm0,  ymm10, ymm11
    vfmadd231ps ymm1,  ymm12, ymm13

    /* Row 2 & Row 3 interleaved */
    vmovdqu     xmm10, xmmword ptr [r11 + rbp + (\w_off) + ASMIE_OFF_Q4_0_QS]
    vmovdqu     xmm12, xmmword ptr [rbx + rbp + (\w_off) + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm11, xmm10, 4
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm10, ymm10, ymm5
    vpand       ymm12, ymm12, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddubsw  ymm12, ymm12, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vpmaddwd    ymm12, ymm12, ymm4
    vpsubd      ymm10, ymm10, ymm8
    vpsubd      ymm12, ymm12, ymm8
    vcvtdq2ps   ymm10, ymm10
    vcvtdq2ps   ymm12, ymm12
    vbroadcastss ymm11, dword ptr [rsp + (\sc_off) + 8]
    vbroadcastss ymm13, dword ptr [rsp + (\sc_off) + 12]
    vfmadd231ps ymm2,  ymm10, ymm11
    vfmadd231ps ymm3,  ymm12, ymm13
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_q8_0_avx2
    ASMIE_X64_PROLOGUE 5, 6, 10, 1, 32      /* rbx,rbp,r12..r15; xmm0..xmm15; 32B scales */

    test        rcx, rcx
    jz          ASMIE_L(gv_q4_done)

    mov         r12, r8
    shr         r12, 5                      /* nb = k / 32 */
    imul        r9, r12, ASMIE_SIZEOF_BLOCK_Q4_0 /* row_bytes = nb * 18 */

    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]
    vmovdqa     ymm5, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm6, ymmword ptr [rip + ASMIE_L(gv_eight_u8)]

    cmp         rcx, 4
    jb          ASMIE_L(gv_q4_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4_r4):
    lea         r10, [rsi + r9]
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rbp, rbp                    /* w byte offset (step 18) */
    xor         r14, r14                    /* x byte offset (step 34) */
    mov         r13, r12
    cmp         r13, 2
    jb          ASMIE_L(gv_q4_r4_b1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4_r4_blk2):
    prefetcht0  [rsi + rbp + 576]
    prefetcht0  [r10 + rbp + 576]
    prefetcht0  [r11 + rbp + 576]
    prefetcht0  [rbx + rbp + 576]

    _ASMIE_GV_Q4_4ROW_BLK 0, 0, 0
    _ASMIE_GV_Q4_4ROW_BLK ASMIE_SIZEOF_BLOCK_Q4_0, ASMIE_SIZEOF_BLOCK_Q8_0, 16

    add         rbp, (2 * ASMIE_SIZEOF_BLOCK_Q4_0)
    add         r14, (2 * ASMIE_SIZEOF_BLOCK_Q8_0)
    sub         r13, 2
    cmp         r13, 2
    jae         ASMIE_L(gv_q4_r4_blk2)

ASMIE_L(gv_q4_r4_b1_chk):
    test        r13, r13
    jz          ASMIE_L(gv_q4_r4_hsum)
    _ASMIE_GV_Q4_4ROW_BLK 0, 0, 0

ASMIE_L(gv_q4_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    lea         rsi, [rbx + r9]
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(gv_q4_r4)

ASMIE_L(gv_q4_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(gv_q4_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4_r1):
    vxorps      ymm0, ymm0, ymm0
    xor         rbp, rbp
    xor         r14, r14
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(gv_q4_r1_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4_r1_blk):
    vmovdqu     ymm7,  ymmword ptr [rdx + r14 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm8,  ymm6, ymm7
    vpmaddwd    ymm8,  ymm8, ymm4
    vmovdqu     xmm10, xmmword ptr [rsi + rbp + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm11, xmm10, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vpand       ymm10, ymm10, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vpsubd      ymm10, ymm10, ymm8
    vcvtdq2ps   ymm10, ymm10

    movzx       eax,   word ptr [rsi + rbp + ASMIE_OFF_Q4_0_D]
    movzx       r10d,  word ptr [rdx + r14 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm11, eax
    vmovd       xmm9,  r10d
    vcvtph2ps   xmm11, xmm11
    vcvtph2ps   xmm9,  xmm9
    vmulss      xmm11, xmm11, xmm9
    vbroadcastss ymm11, xmm11
    vfmadd231ps ymm0,  ymm10, ymm11

    add         rbp, ASMIE_SIZEOF_BLOCK_Q4_0
    add         r14, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(gv_q4_r1_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(gv_q4_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(gv_q4_r1)

ASMIE_L(gv_q4_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 32
ASMIE_FUNC_END asmie_gemv_q4_0_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 2.6 void asmie_gemv_q4_1_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k)
 *     4-row unrolled zero-vpsignb Q4_1 x Q8_0 GEMV with exact per-block int32
 *     reduction (eliminates cross-lane FP32 cancellation between d_w*q and m_w).
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_q4_1_q8_0_avx2
    ASMIE_X64_PROLOGUE 5, 5, 10, 1, 0       /* rbx, rbp, r12, r13, r14; xmm0..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_q41_done)

    mov         r12, r8
    shr         r12, 5
    imul        r9, r12, ASMIE_SIZEOF_BLOCK_Q4_1

    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]
    vmovdqa     ymm5, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm6, ymmword ptr [rip + ASMIE_L(gv_ones_u8)]

    cmp         rcx, 4
    jb          ASMIE_L(gv_q41_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q41_r4):
    lea         r10, [rsi + r9]
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]

    vxorps      xmm0, xmm0, xmm0
    vxorps      xmm1, xmm1, xmm1
    vxorps      xmm2, xmm2, xmm2
    vxorps      xmm3, xmm3, xmm3

    xor         rbp, rbp
    xor         r14, r14
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(gv_q41_r4_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q41_r4_blk):
    /* Load x ONCE and compute exact scalar float sum(x) -> xmm8[0] and d_x -> xmm9[0] */
    vmovdqu     ymm7, ymmword ptr [rdx + r14 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm8, ymm6, ymm7
    vpmaddwd    ymm8, ymm8, ymm4
    vextracti128 xmm10, ymm8, 1
    vpaddd      xmm8, xmm8, xmm10
    vphaddd     xmm8, xmm8, xmm8
    vphaddd     xmm8, xmm8, xmm8
    vcvtdq2ps   xmm8, xmm8                  /* exact sum(x) */
    movzx       eax,  word ptr [rdx + r14 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9, eax
    vcvtph2ps   xmm9, xmm9                  /* d_x */

    /* Row 0 */
    vmovdqu     xmm10, xmmword ptr [rsi + rbp + ASMIE_OFF_Q4_1_QS]
    vpsrlw      xmm11, xmm10, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vpand       ymm10, ymm10, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vextracti128 xmm11, ymm10, 1
    vpaddd      xmm10, xmm10, xmm11
    vphaddd     xmm10, xmm10, xmm10
    vphaddd     xmm10, xmm10, xmm10
    vcvtdq2ps   xmm10, xmm10
    movzx       eax, word ptr [rsi + rbp + ASMIE_OFF_Q4_1_D]
    vmovd       xmm11, eax
    vcvtph2ps   xmm11, xmm11
    movzx       eax, word ptr [rsi + rbp + ASMIE_OFF_Q4_1_M]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulss      xmm10, xmm10, xmm11
    vfmadd231ss xmm10, xmm8,  xmm12
    vfmadd231ss xmm0,  xmm10, xmm9

    /* Row 1 */
    vmovdqu     xmm10, xmmword ptr [r10 + rbp + ASMIE_OFF_Q4_1_QS]
    vpsrlw      xmm11, xmm10, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vpand       ymm10, ymm10, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vextracti128 xmm11, ymm10, 1
    vpaddd      xmm10, xmm10, xmm11
    vphaddd     xmm10, xmm10, xmm10
    vphaddd     xmm10, xmm10, xmm10
    vcvtdq2ps   xmm10, xmm10
    movzx       eax, word ptr [r10 + rbp + ASMIE_OFF_Q4_1_D]
    vmovd       xmm11, eax
    vcvtph2ps   xmm11, xmm11
    movzx       eax, word ptr [r10 + rbp + ASMIE_OFF_Q4_1_M]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulss      xmm10, xmm10, xmm11
    vfmadd231ss xmm10, xmm8,  xmm12
    vfmadd231ss xmm1,  xmm10, xmm9

    /* Row 2 */
    vmovdqu     xmm10, xmmword ptr [r11 + rbp + ASMIE_OFF_Q4_1_QS]
    vpsrlw      xmm11, xmm10, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vpand       ymm10, ymm10, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vextracti128 xmm11, ymm10, 1
    vpaddd      xmm10, xmm10, xmm11
    vphaddd     xmm10, xmm10, xmm10
    vphaddd     xmm10, xmm10, xmm10
    vcvtdq2ps   xmm10, xmm10
    movzx       eax, word ptr [r11 + rbp + ASMIE_OFF_Q4_1_D]
    vmovd       xmm11, eax
    vcvtph2ps   xmm11, xmm11
    movzx       eax, word ptr [r11 + rbp + ASMIE_OFF_Q4_1_M]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulss      xmm10, xmm10, xmm11
    vfmadd231ss xmm10, xmm8,  xmm12
    vfmadd231ss xmm2,  xmm10, xmm9

    /* Row 3 */
    vmovdqu     xmm10, xmmword ptr [rbx + rbp + ASMIE_OFF_Q4_1_QS]
    vpsrlw      xmm11, xmm10, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vpand       ymm10, ymm10, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vextracti128 xmm11, ymm10, 1
    vpaddd      xmm10, xmm10, xmm11
    vphaddd     xmm10, xmm10, xmm10
    vphaddd     xmm10, xmm10, xmm10
    vcvtdq2ps   xmm10, xmm10
    movzx       eax, word ptr [rbx + rbp + ASMIE_OFF_Q4_1_D]
    vmovd       xmm11, eax
    vcvtph2ps   xmm11, xmm11
    movzx       eax, word ptr [rbx + rbp + ASMIE_OFF_Q4_1_M]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulss      xmm10, xmm10, xmm11
    vfmadd231ss xmm10, xmm8,  xmm12
    vfmadd231ss xmm3,  xmm10, xmm9

    add         rbp, ASMIE_SIZEOF_BLOCK_Q4_1
    add         r14, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(gv_q41_r4_blk)

ASMIE_L(gv_q41_r4_store):
    vmovss      dword ptr [rdi +  0], xmm0
    vmovss      dword ptr [rdi +  4], xmm1
    vmovss      dword ptr [rdi +  8], xmm2
    vmovss      dword ptr [rdi + 12], xmm3

    add         rdi, 16
    lea         rsi, [rbx + r9]
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(gv_q41_r4)

ASMIE_L(gv_q41_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(gv_q41_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q41_r1):
    vxorps      xmm0, xmm0, xmm0
    xor         rbp, rbp
    xor         r14, r14
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(gv_q41_r1_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q41_r1_blk):
    vmovdqu     ymm7, ymmword ptr [rdx + r14 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm8, ymm6, ymm7
    vpmaddwd    ymm8, ymm8, ymm4
    vextracti128 xmm10, ymm8, 1
    vpaddd      xmm8, xmm8, xmm10
    vphaddd     xmm8, xmm8, xmm8
    vphaddd     xmm8, xmm8, xmm8
    vcvtdq2ps   xmm8, xmm8
    movzx       eax, word ptr [rdx + r14 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9, eax
    vcvtph2ps   xmm9, xmm9

    vmovdqu     xmm10, xmmword ptr [rsi + rbp + ASMIE_OFF_Q4_1_QS]
    vpsrlw      xmm11, xmm10, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vpand       ymm10, ymm10, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vextracti128 xmm11, ymm10, 1
    vpaddd      xmm10, xmm10, xmm11
    vphaddd     xmm10, xmm10, xmm10
    vphaddd     xmm10, xmm10, xmm10
    vcvtdq2ps   xmm10, xmm10
    movzx       eax, word ptr [rsi + rbp + ASMIE_OFF_Q4_1_D]
    vmovd       xmm11, eax
    vcvtph2ps   xmm11, xmm11
    movzx       eax, word ptr [rsi + rbp + ASMIE_OFF_Q4_1_M]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulss      xmm10, xmm10, xmm11
    vfmadd231ss xmm10, xmm8,  xmm12
    vfmadd231ss xmm0,  xmm10, xmm9

    add         rbp, ASMIE_SIZEOF_BLOCK_Q4_1
    add         r14, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(gv_q41_r1_blk)

ASMIE_L(gv_q41_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(gv_q41_r1)

ASMIE_L(gv_q41_done):
    ASMIE_X64_EPILOGUE 5, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_1_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 2.7 void asmie_gemv_q4_k_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k)
 *     4-row unrolled software-prefetched Q4_K x Q8_0 GEMV:
 *       - Branchless 6-bit scale/min unpack ONCE per row per 256 weights!
 *       - Single packed 8-wide vfnmadd231ps computes ALL 8 min terms at once!
 *       - Reads L1-hot Q8_0 blocks directly without stack copy!
 * ---------------------------------------------------------------------------- */
/* Helper: process 1 Q4_K super-block (256 weights) at w_ptr against 8 Q8_0 blocks at r13.
 *   ymm4 = mask_0f, ymm5 = ones_i16, ymm6 = d_x[0..7] (f32), ymm7 = xsum_d[0..7] (f32).
 *   [rsp+0..31] = eff_sc[0..7] scratch. Clobbers: eax, edx, r8, r9, r14, r15, ymm8..ymm15. */
.macro _ASMIE_GV_Q4KQ80_ROW w_ptr, acc_reg
    /* Branchless unpack 8x6-bit scales -> r9, 8x6-bit mins -> r14 */
    mov         eax,  dword ptr [\w_ptr + ASMIE_OFF_Q4_K_SCALES + 0]
    mov         edx,  dword ptr [\w_ptr + ASMIE_OFF_Q4_K_SCALES + 4]
    mov         r8d,  dword ptr [\w_ptr + ASMIE_OFF_Q4_K_SCALES + 8]
    mov         r9d,  eax
    and         r9d,  0x3F3F3F3F
    mov         r14d, edx
    and         r14d, 0x3F3F3F3F
    shr         eax,  2
    and         eax,  0x30303030
    mov         r15d, r8d
    and         r15d, 0x0F0F0F0F
    or          eax,  r15d
    shl         rax,  32
    or          r9,   rax                   /* sc[0..7] */
    shr         edx,  2
    and         edx,  0x30303030
    shr         r8d,  4
    and         r8d,  0x0F0F0F0F
    or          edx,  r8d
    shl         rdx,  32
    or          r14,  rdx                   /* mn[0..7] */

    /* Decode [d, dmin] in ONE vcvtph2ps! */
    mov         eax, dword ptr [\w_ptr + ASMIE_OFF_Q4_K_D]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vshufps     xmm13, xmm12, xmm12, 0x55
    vbroadcastss ymm12, xmm12               /* d */
    vbroadcastss ymm13, xmm13               /* dmin */

    /* ALL 8 min terms in ONE packed 8-wide vfnmadd231ps! */
    vmovq       xmm8, r14
    vpmovzxbd   ymm8, xmm8
    vcvtdq2ps   ymm8, ymm8
    vmulps      ymm8, ymm8, ymm7            /* mn[0..7] * xsum_d[0..7] */
    vfnmadd231ps \acc_reg, ymm8, ymm13

    /* Compute eff_sc[0..7] = d * sc[0..7] * d_x[0..7] -> [rsp+0..31] */
    vmovq       xmm8, r9
    vpmovzxbd   ymm8, xmm8
    vcvtdq2ps   ymm8, ymm8
    vmulps      ymm8, ymm8, ymm12
    vmulps      ymm8, ymm8, ymm6
    vmovups     ymmword ptr [rsp + 0], ymm8

    /* Chunk 0 (sub-blocks 0, 1) */
    vmovdqu     ymm9,  ymmword ptr [\w_ptr + ASMIE_OFF_Q4_K_QS +  0]
    vpand       ymm10, ymm9, ymm4
    vpsrlw      ymm9,  ymm9, 4
    vpand       ymm9,  ymm9, ymm4
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + 0*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm10, ymm10, ymm5
    vcvtdq2ps   ymm10, ymm10
    vbroadcastss ymm11, dword ptr [rsp + 0]
    vfmadd231ps \acc_reg, ymm10, ymm11
    vpmaddubsw  ymm9,  ymm9,  ymmword ptr [r13 + 1*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm9,  ymm9,  ymm5
    vcvtdq2ps   ymm9,  ymm9
    vbroadcastss ymm11, dword ptr [rsp + 4]
    vfmadd231ps \acc_reg, ymm9, ymm11

    /* Chunk 1 (sub-blocks 2, 3) */
    vmovdqu     ymm9,  ymmword ptr [\w_ptr + ASMIE_OFF_Q4_K_QS + 32]
    vpand       ymm10, ymm9, ymm4
    vpsrlw      ymm9,  ymm9, 4
    vpand       ymm9,  ymm9, ymm4
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + 2*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm10, ymm10, ymm5
    vcvtdq2ps   ymm10, ymm10
    vbroadcastss ymm11, dword ptr [rsp + 8]
    vfmadd231ps \acc_reg, ymm10, ymm11
    vpmaddubsw  ymm9,  ymm9,  ymmword ptr [r13 + 3*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm9,  ymm9,  ymm5
    vcvtdq2ps   ymm9,  ymm9
    vbroadcastss ymm11, dword ptr [rsp + 12]
    vfmadd231ps \acc_reg, ymm9, ymm11

    /* Chunk 2 (sub-blocks 4, 5) */
    vmovdqu     ymm9,  ymmword ptr [\w_ptr + ASMIE_OFF_Q4_K_QS + 64]
    vpand       ymm10, ymm9, ymm4
    vpsrlw      ymm9,  ymm9, 4
    vpand       ymm9,  ymm9, ymm4
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + 4*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm10, ymm10, ymm5
    vcvtdq2ps   ymm10, ymm10
    vbroadcastss ymm11, dword ptr [rsp + 16]
    vfmadd231ps \acc_reg, ymm10, ymm11
    vpmaddubsw  ymm9,  ymm9,  ymmword ptr [r13 + 5*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm9,  ymm9,  ymm5
    vcvtdq2ps   ymm9,  ymm9
    vbroadcastss ymm11, dword ptr [rsp + 20]
    vfmadd231ps \acc_reg, ymm9, ymm11

    /* Chunk 3 (sub-blocks 6, 7) */
    vmovdqu     ymm9,  ymmword ptr [\w_ptr + ASMIE_OFF_Q4_K_QS + 96]
    vpand       ymm10, ymm9, ymm4
    vpsrlw      ymm9,  ymm9, 4
    vpand       ymm9,  ymm9, ymm4
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + 6*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm10, ymm10, ymm5
    vcvtdq2ps   ymm10, ymm10
    vbroadcastss ymm11, dword ptr [rsp + 24]
    vfmadd231ps \acc_reg, ymm10, ymm11
    vpmaddubsw  ymm9,  ymm9,  ymmword ptr [r13 + 7*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm9,  ymm9,  ymm5
    vcvtdq2ps   ymm9,  ymm9
    vbroadcastss ymm11, dword ptr [rsp + 28]
    vfmadd231ps \acc_reg, ymm9, ymm11
.endm

/* Helper: prep 8 Q8_0 blocks at r13 -> ymm6 = d_x[0..7], ymm7 = d_x[0..7]*sum(x[0..7]).
 *   ymm5 = ones_i16. Clobbers: eax, edx, r8, ymm8..ymm15. */
.macro _ASMIE_GV_Q4KQ80_PREP_X
    /* Batch convert 8 FP16 d_x scales in ONE 8-wide vcvtph2ps! */
    movzx       eax, word ptr [r13 + 0*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r13 + 1*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [r13 + 2*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         rdx, 32
    or          rax, rdx
    movzx       edx, word ptr [r13 + 3*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         rdx, 48
    or          rax, rdx
    vmovq       xmm6, rax
    movzx       eax, word ptr [r13 + 4*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r13 + 5*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [r13 + 6*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         rdx, 32
    or          rax, rdx
    movzx       edx, word ptr [r13 + 7*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         rdx, 48
    or          rax, rdx
    vpinsrq     xmm6, xmm6, rax, 1
    vcvtph2ps   ymm6, xmm6                  /* ymm6 = d_x[0..7] */

    /* Compute exact sum(x_b) for b=0..7 into ymm7 = [s0..s7] via 2x 4-way phaddd! */
    vmovdqa     ymm15, ymmword ptr [rip + ASMIE_L(gv_ones_u8)]
    vpmaddubsw  ymm8,  ymm15, ymmword ptr [r13 + 0*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm9,  ymm15, ymmword ptr [r13 + 1*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm10, ymm15, ymmword ptr [r13 + 2*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm11, ymm15, ymmword ptr [r13 + 3*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm8,  ymm8,  ymm5
    vpmaddwd    ymm9,  ymm9,  ymm5
    vpmaddwd    ymm10, ymm10, ymm5
    vpmaddwd    ymm11, ymm11, ymm5
    vphaddd     ymm8,  ymm8,  ymm9
    vphaddd     ymm10, ymm10, ymm11
    vphaddd     ymm8,  ymm8,  ymm10
    vextracti128 xmm9, ymm8, 1
    vpaddd      xmm8,  xmm8,  xmm9          /* [sum0, sum1, sum2, sum3] */

    vpmaddubsw  ymm12, ymm15, ymmword ptr [r13 + 4*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm13, ymm15, ymmword ptr [r13 + 5*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm14, ymm15, ymmword ptr [r13 + 6*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm7,  ymm15, ymmword ptr [r13 + 7*ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS]
    vpmaddwd    ymm12, ymm12, ymm5
    vpmaddwd    ymm13, ymm13, ymm5
    vpmaddwd    ymm14, ymm14, ymm5
    vpmaddwd    ymm7,  ymm7,  ymm5
    vphaddd     ymm12, ymm12, ymm13
    vphaddd     ymm14, ymm14, ymm7
    vphaddd     ymm12, ymm12, ymm14
    vextracti128 xmm13, ymm12, 1
    vpaddd      xmm12, xmm12, xmm13         /* [sum4, sum5, sum6, sum7] */

    vinserti128 ymm7, ymm8, xmm12, 1
    vcvtdq2ps   ymm7, ymm7
    vmulps      ymm7, ymm7, ymm6            /* ymm7 = d_x[0..7] * sum(x[0..7]) */
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_q8_0_avx2
    /* Local frame (80B):
     *   [rsp+ 0..31] : eff_sc[0..7] (f32)
     *   [rsp+32] : x_base   [rsp+40] : nb
     *   [rsp+48] : row_bytes [rsp+56] : m_rem   [rsp+64] : b_rem
     */
    ASMIE_X64_PROLOGUE 5, 6, 10, 1, 80

    test        rcx, rcx
    jz          ASMIE_L(gv_q4k_done)

    mov         [rsp + 32], rdx             /* x_base */
    shr         r8, 8                       /* nb = k / 256 */
    mov         [rsp + 40], r8
    imul        r9, r8, ASMIE_SIZEOF_BLOCK_Q4_K
    mov         [rsp + 48], r9
    mov         [rsp + 56], rcx             /* m_rem */

    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm5, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]

    cmp         rcx, 4
    jb          ASMIE_L(gv_q4k_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4k_r4):
    mov         r9,  [rsp + 48]
    mov         r10, rsi
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]
    lea         rbp, [rbx + r9]
    lea         r12, [rbp + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    mov         r13, [rsp + 32]             /* x_cur */
    mov         rax, [rsp + 40]             /* b_rem */
    mov         [rsp + 64], rax
    test        rax, rax
    jz          ASMIE_L(gv_q4k_r4_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4k_r4_sblk):
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +   0]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +  64]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K + 128]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +   0]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +  64]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K + 128]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +   0]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +  64]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q4_K + 128]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +   0]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +  64]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q4_K + 128]

    _ASMIE_GV_Q4KQ80_PREP_X

    _ASMIE_GV_Q4KQ80_ROW r10, ymm0
    _ASMIE_GV_Q4KQ80_ROW r11, ymm1
    _ASMIE_GV_Q4KQ80_ROW rbx, ymm2
    _ASMIE_GV_Q4KQ80_ROW rbp, ymm3

    add         r10, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r11, ASMIE_SIZEOF_BLOCK_Q4_K
    add         rbx, ASMIE_SIZEOF_BLOCK_Q4_K
    add         rbp, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r13, (8 * ASMIE_SIZEOF_BLOCK_Q8_0)
    dec         qword ptr [rsp + 64]
    jnz         ASMIE_L(gv_q4k_r4_sblk)

ASMIE_L(gv_q4k_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    mov         rsi, r12
    mov         rcx, [rsp + 56]
    sub         rcx, 4
    mov         [rsp + 56], rcx
    cmp         rcx, 4
    jae         ASMIE_L(gv_q4k_r4)

ASMIE_L(gv_q4k_r1_chk):
    mov         rcx, [rsp + 56]
    test        rcx, rcx
    jz          ASMIE_L(gv_q4k_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4k_r1):
    mov         r10, rsi
    vxorps      ymm0, ymm0, ymm0
    mov         r13, [rsp + 32]
    mov         rax, [rsp + 40]
    mov         [rsp + 64], rax
    test        rax, rax
    jz          ASMIE_L(gv_q4k_r1_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4k_r1_sblk):
    _ASMIE_GV_Q4KQ80_PREP_X
    _ASMIE_GV_Q4KQ80_ROW r10, ymm0
    add         r10, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r13, (8 * ASMIE_SIZEOF_BLOCK_Q8_0)
    dec         qword ptr [rsp + 64]
    jnz         ASMIE_L(gv_q4k_r1_sblk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(gv_q4k_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, [rsp + 48]
    dec         qword ptr [rsp + 56]
    jnz         ASMIE_L(gv_q4k_r1)

ASMIE_L(gv_q4k_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 80
ASMIE_FUNC_END asmie_gemv_q4_k_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 2.8 void asmie_gemv_q6_k_q8_0_avx2(float *y, const void *w, const void *x, size_t m, size_t k)
 *     4-row unrolled software-prefetched Q6_K x Q8_0 GEMV:
 *       - ZERO vpmulld, ZERO movsx! Uses exact 16-bit vpsubw(dot16, 32*x16) +
 *         in-register vpshufb scale broadcast + 1-cycle vpmaddwd!
 * ---------------------------------------------------------------------------- */
/* Helper: process 1 half (128 elems) of Q6_K block at w_ptr + h_off into acc_reg.
 *   Stack layout for current half (4 x Q8_0 blocks):
 *     [rsp+  0..127] : x_qs[0..3]    (4 x 32B)
 *     [rsp+128..255] : xbias16[0..3] (4 x 32B = vpmaddubsw(32_u8, x), fits i16!)
 *     [rsp+256..271] : d_x[0..3]     (4 x 4B f32)
 *   Constants in regs: ymm5=mask_0f, ymm6=mask_30.
 *   r14 = half idx (0 or 1). Clobbers: eax, r8, r9, r15, ymm4, ymm7..ymm15. */
.macro _ASMIE_GV_Q6K_HALF w_ptr, acc_reg
    movzx       eax, word ptr [\w_ptr + ASMIE_OFF_Q6_K_D]
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vshufps     xmm15, xmm15, xmm15, 0x00
    vmulps      xmm15, xmm15, xmmword ptr [rsp + 256] /* [d_w*d_x0..3] */
    vinsertf128 ymm15, ymm15, xmm15, 1      /* in-register scale broadcast (ZERO STLF!) */

    mov         r8, r14
    shl         r8, 6                       /* 64 * h */
    lea         r8, [\w_ptr + r8 + ASMIE_OFF_Q6_K_QL]
    mov         r9, r14
    shl         r9, 5                       /* 32 * h */
    lea         r9, [\w_ptr + r9 + ASMIE_OFF_Q6_K_QH]
    mov         r15, r14
    shl         r15, 3                      /* 8 * h */
    vpmovsxbw   xmm12, qword ptr [\w_ptr + r15 + ASMIE_OFF_Q6_K_SCALES]
    vinserti128 ymm12, ymm12, xmm12, 1      /* [sc0..7 | sc0..7] */

    vmovdqu     ymm7, ymmword ptr [r8 +  0] /* ql_a */
    vmovdqu     ymm8, ymmword ptr [r8 + 32] /* ql_b */
    vmovdqu     ymm9, ymmword ptr [r9 +  0] /* qh */

    /* Group 0 */
    vpand       ymm10, ymm7, ymm5
    vpsllw      ymm11, ymm9, 4
    vpand       ymm11, ymm11, ymm6
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [rsp + 0]
    vpsubw      ymm10, ymm10, ymmword ptr [rsp + 128]
    vpshufb     ymm13, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc01)]
    vpmaddwd    ymm10, ymm10, ymm13
    vcvtdq2ps   ymm10, ymm10
    vpermilps   ymm14, ymm15, 0x00
    vfmadd231ps \acc_reg, ymm10, ymm14

    /* Group 1 */
    vpand       ymm10, ymm8, ymm5
    vpsllw      ymm11, ymm9, 2
    vpand       ymm11, ymm11, ymm6
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [rsp + 32]
    vpsubw      ymm10, ymm10, ymmword ptr [rsp + 160]
    vpshufb     ymm13, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc23)]
    vpmaddwd    ymm10, ymm10, ymm13
    vcvtdq2ps   ymm10, ymm10
    vpermilps   ymm14, ymm15, 0x55
    vfmadd231ps \acc_reg, ymm10, ymm14

    /* Group 2 */
    vpsrlw      ymm10, ymm7, 4
    vpand       ymm10, ymm10, ymm5
    vpand       ymm11, ymm9, ymm6
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [rsp + 64]
    vpsubw      ymm10, ymm10, ymmword ptr [rsp + 192]
    vpshufb     ymm13, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc45)]
    vpmaddwd    ymm10, ymm10, ymm13
    vcvtdq2ps   ymm10, ymm10
    vpermilps   ymm14, ymm15, 0xAA
    vfmadd231ps \acc_reg, ymm10, ymm14

    /* Group 3 */
    vpsrlw      ymm10, ymm8, 4
    vpand       ymm10, ymm10, ymm5
    vpsrlw      ymm11, ymm9, 2
    vpand       ymm11, ymm11, ymm6
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [rsp + 96]
    vpsubw      ymm10, ymm10, ymmword ptr [rsp + 224]
    vpshufb     ymm13, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc67)]
    vpmaddwd    ymm10, ymm10, ymm13
    vcvtdq2ps   ymm10, ymm10
    vpermilps   ymm14, ymm15, 0xFF
    vfmadd231ps \acc_reg, ymm10, ymm14
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q6_k_q8_0_avx2
    /* Local frame (336B):
     *   [rsp+  0..127] : x_qs[0..3]
     *   [rsp+128..255] : xbias16[0..3]
     *   [rsp+256..271] : d_x[0..3]
     *   [rsp+272..287] : d_w * d_x[0..3] scratch
     *   [rsp+288] : x_base   [rsp+296] : nb
     *   [rsp+304] : row_bytes [rsp+312] : m_rem
     *   [rsp+320] : b_rem    [rsp+328] : x_cur
     */
    ASMIE_X64_PROLOGUE 5, 6, 10, 1, 336

    test        rcx, rcx
    jz          ASMIE_L(gv_q6k_done)

    mov         [rsp + 288], rdx            /* x_base */
    shr         r8, 8                       /* nb = k / 256 */
    mov         [rsp + 296], r8
    imul        r9, r8, ASMIE_SIZEOF_BLOCK_Q6_K
    mov         [rsp + 304], r9
    mov         [rsp + 312], rcx

    vmovdqa     ymm5, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm6, ymmword ptr [rip + ASMIE_L(gv_mask_30)]

    cmp         rcx, 4
    jb          ASMIE_L(gv_q6k_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6k_r4):
    mov         r9,  [rsp + 304]
    mov         r10, rsi
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]
    lea         rbp, [rbx + r9]
    lea         r12, [rbp + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    mov         rax, [rsp + 288]
    mov         [rsp + 328], rax            /* x_cur */
    mov         rax, [rsp + 296]
    mov         [rsp + 320], rax            /* b_rem */
    test        rax, rax
    jz          ASMIE_L(gv_q6k_r4_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6k_r4_sblk):
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +   0]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +  64]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 128]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 192]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +   0]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +  64]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 128]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 192]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +   0]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +  64]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 128]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 192]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +   0]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +  64]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 128]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 192]

    xor         r14d, r14d                  /* half h = 0, 1 */

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6k_r4_half):
    /* Preload 4 x Q8_0 blocks & 16-bit xbias16 = vpmaddubsw(32, x) ONCE for all 4 rows */
    mov         r13, [rsp + 328]
    vmovdqa     ymm15, ymmword ptr [rip + ASMIE_L(gv_32_u8)]
    xor         edx, edx
ASMIE_L(gv_q6k_prep_x):
    mov         rax, rdx
    shl         rax, 5
    vmovdqu     ymm7, ymmword ptr [r13 + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymmword ptr [rsp + rax], ymm7
    vpmaddubsw  ymm8, ymm15, ymm7
    vmovdqu     ymmword ptr [rsp + rax + 128], ymm8
    movzx       eax, word ptr [r13 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9, eax
    vcvtph2ps   xmm9, xmm9
    vmovss      dword ptr [rsp + rdx*4 + 256], xmm9
    add         r13, ASMIE_SIZEOF_BLOCK_Q8_0
    inc         edx
    cmp         edx, 4
    jb          ASMIE_L(gv_q6k_prep_x)
    mov         [rsp + 328], r13

    _ASMIE_GV_Q6K_HALF r10, ymm0
    _ASMIE_GV_Q6K_HALF r11, ymm1
    _ASMIE_GV_Q6K_HALF rbx, ymm2
    _ASMIE_GV_Q6K_HALF rbp, ymm3

    inc         r14d
    cmp         r14d, 2
    jb          ASMIE_L(gv_q6k_r4_half)

    add         r10, ASMIE_SIZEOF_BLOCK_Q6_K
    add         r11, ASMIE_SIZEOF_BLOCK_Q6_K
    add         rbx, ASMIE_SIZEOF_BLOCK_Q6_K
    add         rbp, ASMIE_SIZEOF_BLOCK_Q6_K
    dec         qword ptr [rsp + 320]
    jnz         ASMIE_L(gv_q6k_r4_sblk)

ASMIE_L(gv_q6k_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    mov         rsi, r12
    mov         rcx, [rsp + 312]
    sub         rcx, 4
    mov         [rsp + 312], rcx
    cmp         rcx, 4
    jae         ASMIE_L(gv_q6k_r4)

ASMIE_L(gv_q6k_r1_chk):
    mov         rcx, [rsp + 312]
    test        rcx, rcx
    jz          ASMIE_L(gv_q6k_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6k_r1):
    mov         r10, rsi
    vxorps      ymm0, ymm0, ymm0
    mov         rax, [rsp + 288]
    mov         [rsp + 328], rax
    mov         rax, [rsp + 296]
    mov         [rsp + 320], rax
    test        rax, rax
    jz          ASMIE_L(gv_q6k_r1_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6k_r1_sblk):
    xor         r14d, r14d
ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6k_r1_half):
    mov         r13, [rsp + 328]
    vmovdqa     ymm15, ymmword ptr [rip + ASMIE_L(gv_32_u8)]
    xor         edx, edx
ASMIE_L(gv_q6k_r1_prep_x):
    mov         rax, rdx
    shl         rax, 5
    vmovdqu     ymm7, ymmword ptr [r13 + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymmword ptr [rsp + rax], ymm7
    vpmaddubsw  ymm8, ymm15, ymm7
    vmovdqu     ymmword ptr [rsp + rax + 128], ymm8
    movzx       eax, word ptr [r13 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9, eax
    vcvtph2ps   xmm9, xmm9
    vmovss      dword ptr [rsp + rdx*4 + 256], xmm9
    add         r13, ASMIE_SIZEOF_BLOCK_Q8_0
    inc         edx
    cmp         edx, 4
    jb          ASMIE_L(gv_q6k_r1_prep_x)
    mov         [rsp + 328], r13

    _ASMIE_GV_Q6K_HALF r10, ymm0

    inc         r14d
    cmp         r14d, 2
    jb          ASMIE_L(gv_q6k_r1_half)

    add         r10, ASMIE_SIZEOF_BLOCK_Q6_K
    dec         qword ptr [rsp + 320]
    jnz         ASMIE_L(gv_q6k_r1_sblk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(gv_q6k_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, [rsp + 304]
    dec         qword ptr [rsp + 312]
    jnz         ASMIE_L(gv_q6k_r1)

ASMIE_L(gv_q6k_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 336
ASMIE_FUNC_END asmie_gemv_q6_k_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 2.9 void asmie_gemv_q4_k_q8_k_avx2(float *y, const void *w, const void *x, size_t m, size_t k)
 *     Ultra-fast chunk-major 4-row software-prefetched Q4_K x Q8_K GEMV:
 *       - Pre-unpacks all 4 rows' 6-bit scales/mins into [rsp+0..63] BEFORE
 *         chunk loops -> ZERO 16B->2B STLF stalls on Intel Skylake/Coffee Lake!
 *       - Loads each 64B Q8_K.qs chunk ONCE across all 4 weight rows (4x reuse!)
 *       - 3-line prefetch covering full 144B Q4_K super-block + register counter
 *       - Pure int32 inner accumulation -> ONLY 2 FMAs per 256 weights/row!
 * ---------------------------------------------------------------------------- */
.macro _ASMIE_GV_Q4KK_UNPACK_SC w_ptr, sc_off, min_off
    mov         eax, dword ptr [\w_ptr + ASMIE_OFF_Q4_K_SCALES + 0]
    mov         edx, dword ptr [\w_ptr + ASMIE_OFF_Q4_K_SCALES + 4]
    mov         r8d, dword ptr [\w_ptr + ASMIE_OFF_Q4_K_SCALES + 8]
    mov         r9d, eax
    and         r9d, 0x3F3F3F3F
    mov         r14d, edx
    and         r14d, 0x3F3F3F3F
    shr         eax, 2
    and         eax, 0x30303030
    mov         r15d, r8d
    and         r15d, 0x0F0F0F0F
    or          eax, r15d
    shl         rax, 32
    or          r9,  rax
    shr         edx, 2
    and         edx, 0x30303030
    shr         r8d, 4
    and         r8d, 0x0F0F0F0F
    or          edx, r8d
    shl         rdx, 32
    or          r14, rdx

    vmovq       xmm7, r9
    vpmovzxbw   xmm7, xmm7
    vmovdqu     xmmword ptr [rsp + (\sc_off)], xmm7

    vmovq       xmm8, r14
    vpmovzxbw   xmm8, xmm8
    vpunpcklwd  xmm9, xmm8, xmm8
    vpunpckhwd  xmm8, xmm8, xmm8
    vinserti128 ymm8, ymm9, xmm8, 1
    vpmaddwd    ymm8, ymm8, ymm5
    vmovdqu     ymmword ptr [rsp + (\min_off)], ymm8
.endm

.macro _ASMIE_GV_Q4KK_CHUNK4 w_off, x_off, sc_lane
    /* Load 64B of Q8_K.qs ONCE across all 4 weight rows! */
    vmovdqu     ymm13, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + (\x_off) +  0]
    vmovdqu     ymm14, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + (\x_off) + 32]

    /* Row 0 -> ymm6 */
    vmovdqu     ymm11, ymmword ptr [r10 + ASMIE_OFF_Q4_K_QS + (\w_off)]
    vpand       ymm12, ymm11, ymm4
    vpsrlw      ymm11, ymm11, 4
    vpand       ymm11, ymm11, ymm4
    vpmaddubsw  ymm12, ymm12, ymm13
    vpmaddubsw  ymm11, ymm11, ymm14
    vpbroadcastw ymm15, word ptr [rsp +  0 + (\sc_lane) + 0]
    vpmaddwd    ymm12, ymm12, ymm15
    vpbroadcastw ymm15, word ptr [rsp +  0 + (\sc_lane) + 2]
    vpmaddwd    ymm11, ymm11, ymm15
    vpaddd      ymm12, ymm12, ymm11
    vpaddd      ymm6,  ymm6,  ymm12

    /* Row 1 -> ymm7 */
    vmovdqu     ymm11, ymmword ptr [r11 + ASMIE_OFF_Q4_K_QS + (\w_off)]
    vpand       ymm12, ymm11, ymm4
    vpsrlw      ymm11, ymm11, 4
    vpand       ymm11, ymm11, ymm4
    vpmaddubsw  ymm12, ymm12, ymm13
    vpmaddubsw  ymm11, ymm11, ymm14
    vpbroadcastw ymm15, word ptr [rsp + 16 + (\sc_lane) + 0]
    vpmaddwd    ymm12, ymm12, ymm15
    vpbroadcastw ymm15, word ptr [rsp + 16 + (\sc_lane) + 2]
    vpmaddwd    ymm11, ymm11, ymm15
    vpaddd      ymm12, ymm12, ymm11
    vpaddd      ymm7,  ymm7,  ymm12

    /* Row 2 -> ymm8 */
    vmovdqu     ymm11, ymmword ptr [rbx + ASMIE_OFF_Q4_K_QS + (\w_off)]
    vpand       ymm12, ymm11, ymm4
    vpsrlw      ymm11, ymm11, 4
    vpand       ymm11, ymm11, ymm4
    vpmaddubsw  ymm12, ymm12, ymm13
    vpmaddubsw  ymm11, ymm11, ymm14
    vpbroadcastw ymm15, word ptr [rsp + 32 + (\sc_lane) + 0]
    vpmaddwd    ymm12, ymm12, ymm15
    vpbroadcastw ymm15, word ptr [rsp + 32 + (\sc_lane) + 2]
    vpmaddwd    ymm11, ymm11, ymm15
    vpaddd      ymm12, ymm12, ymm11
    vpaddd      ymm8,  ymm8,  ymm12

    /* Row 3 -> ymm9 */
    vmovdqu     ymm11, ymmword ptr [rbp + ASMIE_OFF_Q4_K_QS + (\w_off)]
    vpand       ymm12, ymm11, ymm4
    vpsrlw      ymm11, ymm11, 4
    vpand       ymm11, ymm11, ymm4
    vpmaddubsw  ymm12, ymm12, ymm13
    vpmaddubsw  ymm11, ymm11, ymm14
    vpbroadcastw ymm15, word ptr [rsp + 48 + (\sc_lane) + 0]
    vpmaddwd    ymm12, ymm12, ymm15
    vpbroadcastw ymm15, word ptr [rsp + 48 + (\sc_lane) + 2]
    vpmaddwd    ymm11, ymm11, ymm15
    vpaddd      ymm12, ymm12, ymm11
    vpaddd      ymm9,  ymm9,  ymm12
.endm

.macro _ASMIE_GV_Q4KK_FIN_ROW w_ptr, sumi_ymm, min_off, acc_ymm
    mov         eax, dword ptr [\w_ptr + ASMIE_OFF_Q4_K_D]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulps      xmm12, xmm12, xmm10
    vshufps     xmm13, xmm12, xmm12, 0x55
    vbroadcastss ymm12, xmm12
    vbroadcastss ymm13, xmm13
    vcvtdq2ps   \sumi_ymm, \sumi_ymm
    vcvtdq2ps   ymm14, ymmword ptr [rsp + (\min_off)]
    vfmadd231ps \acc_ymm, \sumi_ymm, ymm12
    vfnmadd231ps \acc_ymm, ymm14, ymm13
.endm

.macro _ASMIE_GV_Q4KK_ROW w_ptr, acc_reg
    mov         eax, dword ptr [\w_ptr + ASMIE_OFF_Q4_K_SCALES + 0]
    mov         edx, dword ptr [\w_ptr + ASMIE_OFF_Q4_K_SCALES + 4]
    mov         r8d, dword ptr [\w_ptr + ASMIE_OFF_Q4_K_SCALES + 8]
    mov         r9d, eax
    and         r9d, 0x3F3F3F3F
    mov         r14d, edx
    and         r14d, 0x3F3F3F3F
    shr         eax, 2
    and         eax, 0x30303030
    mov         r15d, r8d
    and         r15d, 0x0F0F0F0F
    or          eax, r15d
    shl         rax, 32
    or          r9,  rax
    shr         edx, 2
    and         edx, 0x30303030
    shr         r8d, 4
    and         r8d, 0x0F0F0F0F
    or          edx, r8d
    shl         rdx, 32
    or          r14, rdx

    vmovq       xmm7, r9
    vpmovzxbw   xmm7, xmm7
    vmovdqu     xmmword ptr [rsp + 0], xmm7

    vmovq       xmm8, r14
    vpmovzxbw   xmm8, xmm8
    vpunpcklwd  xmm9, xmm8, xmm8
    vpunpckhwd  xmm8, xmm8, xmm8
    vinserti128 ymm8, ymm9, xmm8, 1
    vpmaddwd    ymm8, ymm8, ymm5

    vpxor       ymm7, ymm7, ymm7

    vmovdqu     ymm9,  ymmword ptr [\w_ptr + ASMIE_OFF_Q4_K_QS +  0]
    vpand       ymm10, ymm9, ymm4
    vpsrlw      ymm9,  ymm9, 4
    vpand       ymm9,  ymm9, ymm4
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS +   0]
    vpbroadcastw ymm11, word ptr [rsp + 0]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm7,  ymm7,  ymm10
    vpmaddubsw  ymm9,  ymm9,  ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS +  32]
    vpbroadcastw ymm11, word ptr [rsp + 2]
    vpmaddwd    ymm9,  ymm9,  ymm11
    vpaddd      ymm7,  ymm7,  ymm9

    vmovdqu     ymm9,  ymmword ptr [\w_ptr + ASMIE_OFF_Q4_K_QS + 32]
    vpand       ymm10, ymm9, ymm4
    vpsrlw      ymm9,  ymm9, 4
    vpand       ymm9,  ymm9, ymm4
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS +  64]
    vpbroadcastw ymm11, word ptr [rsp + 4]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm7,  ymm7,  ymm10
    vpmaddubsw  ymm9,  ymm9,  ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS +  96]
    vpbroadcastw ymm11, word ptr [rsp + 6]
    vpmaddwd    ymm9,  ymm9,  ymm11
    vpaddd      ymm7,  ymm7,  ymm9

    vmovdqu     ymm9,  ymmword ptr [\w_ptr + ASMIE_OFF_Q4_K_QS + 64]
    vpand       ymm10, ymm9, ymm4
    vpsrlw      ymm9,  ymm9, 4
    vpand       ymm9,  ymm9, ymm4
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + 128]
    vpbroadcastw ymm11, word ptr [rsp + 8]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm7,  ymm7,  ymm10
    vpmaddubsw  ymm9,  ymm9,  ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + 160]
    vpbroadcastw ymm11, word ptr [rsp + 10]
    vpmaddwd    ymm9,  ymm9,  ymm11
    vpaddd      ymm7,  ymm7,  ymm9

    vmovdqu     ymm9,  ymmword ptr [\w_ptr + ASMIE_OFF_Q4_K_QS + 96]
    vpand       ymm10, ymm9, ymm4
    vpsrlw      ymm9,  ymm9, 4
    vpand       ymm9,  ymm9, ymm4
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + 192]
    vpbroadcastw ymm11, word ptr [rsp + 12]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm7,  ymm7,  ymm10
    vpmaddubsw  ymm9,  ymm9,  ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + 224]
    vpbroadcastw ymm11, word ptr [rsp + 14]
    vpmaddwd    ymm9,  ymm9,  ymm11
    vpaddd      ymm7,  ymm7,  ymm9

    mov         eax, dword ptr [\w_ptr + ASMIE_OFF_Q4_K_D]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulps      xmm12, xmm12, xmm6
    vshufps     xmm13, xmm12, xmm12, 0x55
    vbroadcastss ymm12, xmm12
    vbroadcastss ymm13, xmm13
    vcvtdq2ps   ymm7, ymm7
    vcvtdq2ps   ymm8, ymm8
    vfmadd231ps \acc_reg, ymm7, ymm12
    vfnmadd231ps \acc_reg, ymm8, ymm13
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_q8_k_avx2
    /* Local frame (256B, 16B aligned):
     *   [rsp +   0.. 63] : 4 x 16B unpacked scales (rows 0..3)
     *   [rsp +  64..191] : 4 x 32B min_i32 terms (rows 0..3)
     *   [rsp + 192] : x_base   [rsp + 200] : nb
     *   [rsp + 208] : row_bytes [rsp + 216] : m_rem
     *   [rsp + 224] : next_w   [rsp + 232] : b_rem (1-row tail)
     */
    ASMIE_X64_PROLOGUE 5, 6, 10, 1, 256

    test        rcx, rcx
    jz          ASMIE_L(gv_q4kk_done)

    mov         [rsp + 192], rdx
    shr         r8, 8                       /* nb = k / 256 */
    mov         [rsp + 200], r8
    imul        r9, r8, ASMIE_SIZEOF_BLOCK_Q4_K
    mov         [rsp + 208], r9
    mov         [rsp + 216], rcx

    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]

    cmp         rcx, 4
    jb          ASMIE_L(gv_q4kk_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4kk_r4):
    mov         r9,  [rsp + 208]
    mov         r10, rsi
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]
    lea         rbp, [rbx + r9]
    lea         rax, [rbp + r9]
    mov         [rsp + 224], rax            /* next_w */

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    mov         r13, [rsp + 192]
    mov         r12, [rsp + 200]            /* register loop counter b_rem = nb */
    test        r12, r12
    jz          ASMIE_L(gv_q4kk_r4_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4kk_r4_sblk):
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +   0]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +  64]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K + 128]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +   0]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +  64]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q4_K + 128]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +   0]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +  64]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q4_K + 128]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +   0]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q4_K +  64]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q4_K + 128]

    vmovdqu     ymm5, ymmword ptr [r13 + ASMIE_OFF_Q8_K_BSUMS]
    _ASMIE_GV_Q4KK_UNPACK_SC r10,  0,  64
    _ASMIE_GV_Q4KK_UNPACK_SC r11, 16,  96
    _ASMIE_GV_Q4KK_UNPACK_SC rbx, 32, 128
    _ASMIE_GV_Q4KK_UNPACK_SC rbp, 48, 160

    vbroadcastss xmm10, dword ptr [r13 + ASMIE_OFF_Q8_K_D]
    vpxor       ymm6, ymm6, ymm6
    vpxor       ymm7, ymm7, ymm7
    vpxor       ymm8, ymm8, ymm8
    vpxor       ymm9, ymm9, ymm9

    _ASMIE_GV_Q4KK_CHUNK4  0,   0,  0
    _ASMIE_GV_Q4KK_CHUNK4 32,  64,  4
    _ASMIE_GV_Q4KK_CHUNK4 64, 128,  8
    _ASMIE_GV_Q4KK_CHUNK4 96, 192, 12

    _ASMIE_GV_Q4KK_FIN_ROW r10, ymm6,  64, ymm0
    _ASMIE_GV_Q4KK_FIN_ROW r11, ymm7,  96, ymm1
    _ASMIE_GV_Q4KK_FIN_ROW rbx, ymm8, 128, ymm2
    _ASMIE_GV_Q4KK_FIN_ROW rbp, ymm9, 160, ymm3

    add         r10, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r11, ASMIE_SIZEOF_BLOCK_Q4_K
    add         rbx, ASMIE_SIZEOF_BLOCK_Q4_K
    add         rbp, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r13, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         r12
    jnz         ASMIE_L(gv_q4kk_r4_sblk)

ASMIE_L(gv_q4kk_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    mov         rsi, [rsp + 224]
    mov         rcx, [rsp + 216]
    sub         rcx, 4
    mov         [rsp + 216], rcx
    cmp         rcx, 4
    jae         ASMIE_L(gv_q4kk_r4)

ASMIE_L(gv_q4kk_r1_chk):
    mov         rcx, [rsp + 216]
    test        rcx, rcx
    jz          ASMIE_L(gv_q4kk_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4kk_r1):
    mov         r10, rsi
    vxorps      ymm0, ymm0, ymm0
    mov         r13, [rsp + 192]
    mov         rax, [rsp + 200]
    mov         [rsp + 232], rax
    test        rax, rax
    jz          ASMIE_L(gv_q4kk_r1_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4kk_r1_sblk):
    vmovdqu     ymm5, ymmword ptr [r13 + ASMIE_OFF_Q8_K_BSUMS]
    vbroadcastss xmm6, dword ptr [r13 + ASMIE_OFF_Q8_K_D]
    _ASMIE_GV_Q4KK_ROW r10, ymm0
    add         r10, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r13, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         qword ptr [rsp + 232]
    jnz         ASMIE_L(gv_q4kk_r1_sblk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(gv_q4kk_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, [rsp + 208]
    dec         qword ptr [rsp + 216]
    jnz         ASMIE_L(gv_q4kk_r1)

ASMIE_L(gv_q4kk_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 256
ASMIE_FUNC_END asmie_gemv_q4_k_q8_k_avx2

/* ----------------------------------------------------------------------------
 * 2.10 void asmie_gemv_q6_k_q8_k_avx2(float *y, const void *w, const void *x, size_t m, size_t k)
 *      Ultra-fast 4-row software-prefetched Q6_K x Q8_K GEMV:
 *        - ZERO stack traffic, ZERO STLF (in-register vpshufb scale broadcast!)
 *        - Fully unrolled halves, single vpmaddwd(sc16, bsums) << 5 bias!
 *        - Pure int32 accumulation -> ONE FP32 FMA per 256 weights/row!
 * ---------------------------------------------------------------------------- */
.macro _ASMIE_GV_Q6KK_ROW w_ptr, acc_reg
    vpmovsxbw   ymm13, xmmword ptr [\w_ptr + ASMIE_OFF_Q6_K_SCALES]
    vpmaddwd    ymm15, ymm13, ymm6          /* sc * bsums */
    vpslld      ymm15, ymm15, 5             /* 32 * sum(sc * bsums) */

    vpxor       ymm14, ymm14, ymm14         /* pure int32 sumi across 256 weights */

    /* ---- Half 0 (elements 0..127, sc[0..7]) ---- */
    vperm2i128  ymm12, ymm13, ymm13, 0x00   /* [sc0..7 | sc0..7] */
    vmovdqu     ymm7, ymmword ptr [\w_ptr + ASMIE_OFF_Q6_K_QL +  0]
    vmovdqu     ymm8, ymmword ptr [\w_ptr + ASMIE_OFF_Q6_K_QL + 32]
    vmovdqu     ymm9, ymmword ptr [\w_ptr + ASMIE_OFF_Q6_K_QH +  0]

    vpand       ymm10, ymm7, ymm4
    vpsllw      ymm11, ymm9, 4
    vpand       ymm11, ymm11, ymm5
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS +   0]
    vpshufb     ymm11, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc01)]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm14, ymm14, ymm10

    vpand       ymm10, ymm8, ymm4
    vpsllw      ymm11, ymm9, 2
    vpand       ymm11, ymm11, ymm5
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS +  32]
    vpshufb     ymm11, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc23)]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm14, ymm14, ymm10

    vpsrlw      ymm10, ymm7, 4
    vpand       ymm10, ymm10, ymm4
    vpand       ymm11, ymm9, ymm5
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS +  64]
    vpshufb     ymm11, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc45)]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm14, ymm14, ymm10

    vpsrlw      ymm10, ymm8, 4
    vpand       ymm10, ymm10, ymm4
    vpsrlw      ymm11, ymm9, 2
    vpand       ymm11, ymm11, ymm5
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS +  96]
    vpshufb     ymm11, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc67)]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm14, ymm14, ymm10

    /* ---- Half 1 (elements 128..255, sc[8..15]) ---- */
    vperm2i128  ymm12, ymm13, ymm13, 0x11   /* [sc8..15 | sc8..15] */
    vmovdqu     ymm7, ymmword ptr [\w_ptr + ASMIE_OFF_Q6_K_QL + 64]
    vmovdqu     ymm8, ymmword ptr [\w_ptr + ASMIE_OFF_Q6_K_QL + 96]
    vmovdqu     ymm9, ymmword ptr [\w_ptr + ASMIE_OFF_Q6_K_QH + 32]

    vpand       ymm10, ymm7, ymm4
    vpsllw      ymm11, ymm9, 4
    vpand       ymm11, ymm11, ymm5
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + 128]
    vpshufb     ymm11, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc01)]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm14, ymm14, ymm10

    vpand       ymm10, ymm8, ymm4
    vpsllw      ymm11, ymm9, 2
    vpand       ymm11, ymm11, ymm5
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + 160]
    vpshufb     ymm11, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc23)]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm14, ymm14, ymm10

    vpsrlw      ymm10, ymm7, 4
    vpand       ymm10, ymm10, ymm4
    vpand       ymm11, ymm9, ymm5
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + 192]
    vpshufb     ymm11, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc45)]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm14, ymm14, ymm10

    vpsrlw      ymm10, ymm8, 4
    vpand       ymm10, ymm10, ymm4
    vpsrlw      ymm11, ymm9, 2
    vpand       ymm11, ymm11, ymm5
    vpor        ymm10, ymm10, ymm11
    vpmaddubsw  ymm10, ymm10, ymmword ptr [r13 + ASMIE_OFF_Q8_K_QS + 224]
    vpshufb     ymm11, ymm12, ymmword ptr [rip + ASMIE_L(gv_shuf_sc67)]
    vpmaddwd    ymm10, ymm10, ymm11
    vpaddd      ymm14, ymm14, ymm10

    /* ONE FP32 FMA per 256 weights! */
    vpsubd      ymm14, ymm14, ymm15
    vcvtdq2ps   ymm14, ymm14
    movzx       eax, word ptr [\w_ptr + ASMIE_OFF_Q6_K_D]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulss      xmm12, xmm12, dword ptr [r13 + ASMIE_OFF_Q8_K_D]
    vbroadcastss ymm12, xmm12
    vfmadd231ps \acc_reg, ymm14, ymm12
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q6_k_q8_k_avx2
    /* Local frame (48B):
     *   [rsp+ 0] : x_base    [rsp+ 8] : nb
     *   [rsp+16] : row_bytes [rsp+24] : m_rem   [rsp+32] : b_rem
     */
    ASMIE_X64_PROLOGUE 5, 6, 10, 1, 48

    test        rcx, rcx
    jz          ASMIE_L(gv_q6kk_done)

    mov         [rsp + 0],  rdx
    shr         r8, 8
    mov         [rsp + 8],  r8
    imul        r9, r8, ASMIE_SIZEOF_BLOCK_Q6_K
    mov         [rsp + 16], r9
    mov         [rsp + 24], rcx

    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm5, ymmword ptr [rip + ASMIE_L(gv_mask_30)]

    cmp         rcx, 4
    jb          ASMIE_L(gv_q6kk_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6kk_r4):
    mov         r9,  [rsp + 16]
    mov         r10, rsi
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]
    lea         rbp, [rbx + r9]
    lea         r12, [rbp + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    mov         r13, [rsp + 0]
    mov         r14, [rsp + 8]              /* register loop counter b_rem = nb */
    test        r14, r14
    jz          ASMIE_L(gv_q6kk_r4_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6kk_r4_sblk):
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +   0]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +  64]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 128]
    prefetcht0  [r10 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 192]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +   0]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +  64]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 128]
    prefetcht0  [r11 + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 192]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +   0]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +  64]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 128]
    prefetcht0  [rbx + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 192]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +   0]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q6_K +  64]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 128]
    prefetcht0  [rbp + 2 * ASMIE_SIZEOF_BLOCK_Q6_K + 192]

    vmovdqu     ymm6, ymmword ptr [r13 + ASMIE_OFF_Q8_K_BSUMS]

    _ASMIE_GV_Q6KK_ROW r10, ymm0
    _ASMIE_GV_Q6KK_ROW r11, ymm1
    _ASMIE_GV_Q6KK_ROW rbx, ymm2
    _ASMIE_GV_Q6KK_ROW rbp, ymm3

    add         r10, ASMIE_SIZEOF_BLOCK_Q6_K
    add         r11, ASMIE_SIZEOF_BLOCK_Q6_K
    add         rbx, ASMIE_SIZEOF_BLOCK_Q6_K
    add         rbp, ASMIE_SIZEOF_BLOCK_Q6_K
    add         r13, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         r14
    jnz         ASMIE_L(gv_q6kk_r4_sblk)

ASMIE_L(gv_q6kk_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    mov         rsi, r12
    mov         rcx, [rsp + 24]
    sub         rcx, 4
    mov         [rsp + 24], rcx
    cmp         rcx, 4
    jae         ASMIE_L(gv_q6kk_r4)

ASMIE_L(gv_q6kk_r1_chk):
    mov         rcx, [rsp + 24]
    test        rcx, rcx
    jz          ASMIE_L(gv_q6kk_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6kk_r1):
    mov         r10, rsi
    vxorps      ymm0, ymm0, ymm0
    mov         r13, [rsp + 0]
    mov         rax, [rsp + 8]
    mov         [rsp + 32], rax
    test        rax, rax
    jz          ASMIE_L(gv_q6kk_r1_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q6kk_r1_sblk):
    vmovdqu     ymm6, ymmword ptr [r13 + ASMIE_OFF_Q8_K_BSUMS]
    _ASMIE_GV_Q6KK_ROW r10, ymm0
    add         r10, ASMIE_SIZEOF_BLOCK_Q6_K
    add         r13, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         qword ptr [rsp + 32]
    jnz         ASMIE_L(gv_q6kk_r1_sblk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(gv_q6kk_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, [rsp + 16]
    dec         qword ptr [rsp + 24]
    jnz         ASMIE_L(gv_q6kk_r1)

ASMIE_L(gv_q6kk_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 48
ASMIE_FUNC_END asmie_gemv_q6_k_q8_k_avx2


/* ============================================================================
 * SECTION 3: FUSED DUAL-PROJECTION GATE+UP SWIGLU
 * Signature (6 args):
 *   void fused_gate_up_swiglu_*(float *out, const void *w_gate, const void *w_up,
 *                               const void *x, size_t m, size_t k)
 *   ARG1=rdi(out), ARG2=rsi(w_gate), ARG3=rdx(w_up), ARG4=rcx(x), ARG5=r8(m), ARG6=r9(k)
 * ============================================================================ */

/* ----------------------------------------------------------------------------
 * 3.1 void asmie_fused_gate_up_swiglu_f32_avx2(...)
 *     4-row sequential-gate-then-up in L1d + single 4-wide Cody-Waite SwiGLU:
 *       - Eliminates DRAM bank/TLB thrashing between W_gate and W_up!
 *       - Eliminates 4K-aliasing via 2-row x 4-unrolled (128B/iter) core!
 *       - Keeps x 100% hot in L1d across gate -> up, ZERO intermediate buffers!
 *       - Half as many SwiGLU divisions/expfs (4 lanes at once vs 2)!
 * ---------------------------------------------------------------------------- */
.macro _ASMIE_FGUS_F32_2ROW w_base, out_xmm
    lea         r11, [\w_base + r10]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    xor         rax, rax
    test        r12, r12
    jz          1f
2:
    vmovups     ymm8,  ymmword ptr [rcx + rax +  0]
    vmovups     ymm9,  ymmword ptr [rcx + rax + 32]
    vmovups     ymm10, ymmword ptr [rcx + rax + 64]
    vmovups     ymm11, ymmword ptr [rcx + rax + 96]
    vfmadd231ps ymm0,  ymm8,  ymmword ptr [\w_base + rax +  0]
    vfmadd231ps ymm1,  ymm9,  ymmword ptr [\w_base + rax + 32]
    vfmadd231ps ymm2,  ymm10, ymmword ptr [\w_base + rax + 64]
    vfmadd231ps ymm3,  ymm11, ymmword ptr [\w_base + rax + 96]
    vfmadd231ps ymm4,  ymm8,  ymmword ptr [r11     + rax +  0]
    vfmadd231ps ymm5,  ymm9,  ymmword ptr [r11     + rax + 32]
    vfmadd231ps ymm6,  ymm10, ymmword ptr [r11     + rax + 64]
    vfmadd231ps ymm7,  ymm11, ymmword ptr [r11     + rax + 96]
    add         rax, 128
    cmp         rax, r12
    jb          2b
    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2
    vaddps      ymm4, ymm4, ymm5
    vaddps      ymm6, ymm6, ymm7
    vaddps      ymm4, ymm4, ymm6
1:
    cmp         rax, rbx
    jae         3f
4:
    vmovups     ymm8, ymmword ptr [rcx + rax]
    vfmadd231ps ymm0, ymm8, ymmword ptr [\w_base + rax]
    vfmadd231ps ymm4, ymm8, ymmword ptr [r11     + rax]
    add         rax, 32
    cmp         rax, rbx
    jb          4b
3:
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    cmp         rax, r10
    jae         5f
6:
    vmovss      xmm8, dword ptr [rcx + rax]
    vfmadd231ss xmm0, xmm8, dword ptr [\w_base + rax]
    vfmadd231ss xmm4, xmm8, dword ptr [r11     + rax]
    add         rax, 4
    cmp         rax, r10
    jb          6b
5:
    vunpcklps   \out_xmm, xmm0, xmm4
.endm

ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_f32_avx2
    ASMIE_X64_PROLOGUE 6, 3, 9, 1, 0        /* rbx, rbp, r12; xmm0..xmm14 */

    test        r8, r8
    jz          ASMIE_L(fgus_f32_done)

    mov         r10, r9
    shl         r10, 2                      /* row_bytes = k * 4 */
    mov         r12, r9
    and         r12, -32
    shl         r12, 2                      /* k32_bytes */
    mov         rbx, r9
    and         rbx, -8
    shl         rbx, 2                      /* k8_bytes */

    cmp         r8, 4
    jb          ASMIE_L(fgus_f32_r2_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_f32_r4):
    /* Gate rows 0..3 (two 2-row anti-4K passes -> xmm12 = [g0,g1,g2,g3]) */
    _ASMIE_FGUS_F32_2ROW rsi, xmm12
    lea         rsi, [r11 + r10]
    _ASMIE_FGUS_F32_2ROW rsi, xmm13
    lea         rsi, [r11 + r10]
    vmovlhps    xmm12, xmm12, xmm13

    /* Up rows 0..3 (x hot in L1d -> xmm1 = [u0,u1,u2,u3]) */
    _ASMIE_FGUS_F32_2ROW rdx, xmm14
    lea         rdx, [r11 + r10]
    _ASMIE_FGUS_F32_2ROW rdx, xmm13
    lea         rdx, [r11 + r10]
    vmovlhps    xmm1,  xmm14, xmm13

    /* Single 4-wide SwiGLU! */
    vmovaps     xmm0, xmm12
    ASMIE_AVX2_SWIGLU_XMM0_XMM1
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    sub         r8, 4
    cmp         r8, 4
    jae         ASMIE_L(fgus_f32_r4)

ASMIE_L(fgus_f32_r2_chk):
    cmp         r8, 2
    jb          ASMIE_L(fgus_f32_r1_chk)

    _ASMIE_FGUS_F32_2ROW rsi, xmm12
    lea         rsi, [r11 + r10]
    _ASMIE_FGUS_F32_2ROW rdx, xmm1
    lea         rdx, [r11 + r10]
    vmovaps     xmm0, xmm12
    ASMIE_AVX2_SWIGLU_XMM0_XMM1
    vmovlps     qword ptr [rdi], xmm0
    add         rdi, 8
    sub         r8, 2

ASMIE_L(fgus_f32_r1_chk):
    test        r8, r8
    jz          ASMIE_L(fgus_f32_done)

    /* Single tail row */
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm2, ymm2, ymm2
    xor         rax, rax
    cmp         rax, rbx
    jae         ASMIE_L(fgus_f32_r1_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_f32_r1_k8):
    vmovups     ymm8, ymmword ptr [rcx + rax]
    vfmadd231ps ymm0, ymm8, ymmword ptr [rsi + rax]
    vfmadd231ps ymm2, ymm8, ymmword ptr [rdx + rax]
    add         rax, 32
    cmp         rax, rbx
    jb          ASMIE_L(fgus_f32_r1_k8)

ASMIE_L(fgus_f32_r1_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    vextractf128 xmm3, ymm2, 1
    vaddps      xmm1, xmm2, xmm3
    vhaddps     xmm1, xmm1, xmm1
    vhaddps     xmm1, xmm1, xmm1

    cmp         rax, r10
    jae         ASMIE_L(fgus_f32_r1_act)

ASMIE_L(fgus_f32_r1_tail):
    vmovss      xmm8, dword ptr [rcx + rax]
    vfmadd231ss xmm0, xmm8, dword ptr [rsi + rax]
    vfmadd231ss xmm1, xmm8, dword ptr [rdx + rax]
    add         rax, 4
    cmp         rax, r10
    jb          ASMIE_L(fgus_f32_r1_tail)

ASMIE_L(fgus_f32_r1_act):
    vbroadcastss xmm0, xmm0
    vbroadcastss xmm1, xmm1
    ASMIE_AVX2_SWIGLU_XMM0_XMM1
    vmovss      dword ptr [rdi], xmm0

ASMIE_L(fgus_f32_done):
    ASMIE_X64_EPILOGUE 3, 9, 1, 0
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_f32_avx2

/* ----------------------------------------------------------------------------
 * 3.2 void asmie_fused_gate_up_swiglu_q8_0_avx2(...)
 *     4-stream (g0, g1, u0, u1) x 2-block unrolled Q8_0 dual-projection:
 *       - abs(x) ONCE per block, batched 4-stream FP16 scale decode, prefetcht0!
 * ---------------------------------------------------------------------------- */
.macro _ASMIE_FGUS_Q8_BLK b_off, sc_off
    vmovdqu     ymm5,  ymmword ptr [rcx + rbp + (\b_off) + ASMIE_OFF_Q8_0_QS]
    movzx       eax,   word ptr [rcx + rbp + (\b_off) + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6,  eax
    vcvtph2ps   xmm6,  xmm6
    vshufps     xmm6,  xmm6, xmm6, 0x00

    movzx       eax,  word ptr [rsi + rbp + (\b_off) + ASMIE_OFF_Q8_0_D]
    movzx       r14d, word ptr [r11 + rbp + (\b_off) + ASMIE_OFF_Q8_0_D]
    movzx       r15d, word ptr [rdx + rbp + (\b_off) + ASMIE_OFF_Q8_0_D]
    shl         r14d, 16
    or          eax,  r14d
    movzx       r14d, word ptr [rbx + rbp + (\b_off) + ASMIE_OFF_Q8_0_D]
    shl         r14d, 16
    or          r15d, r14d
    shl         r15,  32
    or          rax,  r15
    vmovq       xmm8, rax
    vcvtph2ps   xmm8, xmm8
    vmulps      xmm8, xmm8, xmm6
    vmovups     xmmword ptr [rsp + (\sc_off)], xmm8

    /* g0 & g1 (exact on w == -128!) */
    vmovdqu     ymm7,  ymmword ptr [rsi + rbp + (\b_off) + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm11, ymmword ptr [r11 + rbp + (\b_off) + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm9,  ymm7,  ymm7
    vpsignb     ymm10, ymm5,  ymm7
    vpsignb     ymm13, ymm11, ymm11
    vpsignb     ymm14, ymm5,  ymm11
    vpmaddubsw  ymm9,  ymm9,  ymm10
    vpmaddubsw  ymm13, ymm13, ymm14
    vpmaddwd    ymm9,  ymm9,  ymm4
    vpmaddwd    ymm13, ymm13, ymm4
    vcvtdq2ps   ymm9,  ymm9
    vcvtdq2ps   ymm13, ymm13
    vbroadcastss ymm8,  dword ptr [rsp + (\sc_off) + 0]
    vbroadcastss ymm12, dword ptr [rsp + (\sc_off) + 4]
    vfmadd231ps ymm0,  ymm9,  ymm8
    vfmadd231ps ymm1,  ymm13, ymm12

    /* u0 & u1 */
    vmovdqu     ymm7,  ymmword ptr [rdx + rbp + (\b_off) + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm11, ymmword ptr [rbx + rbp + (\b_off) + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm9,  ymm7,  ymm7
    vpsignb     ymm10, ymm5,  ymm7
    vpsignb     ymm13, ymm11, ymm11
    vpsignb     ymm14, ymm5,  ymm11
    vpmaddubsw  ymm9,  ymm9,  ymm10
    vpmaddubsw  ymm13, ymm13, ymm14
    vpmaddwd    ymm9,  ymm9,  ymm4
    vpmaddwd    ymm13, ymm13, ymm4
    vcvtdq2ps   ymm9,  ymm9
    vcvtdq2ps   ymm13, ymm13
    vbroadcastss ymm8,  dword ptr [rsp + (\sc_off) + 8]
    vbroadcastss ymm12, dword ptr [rsp + (\sc_off) + 12]
    vfmadd231ps ymm2,  ymm9,  ymm8
    vfmadd231ps ymm3,  ymm13, ymm12
.endm

ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_q8_0_avx2
    ASMIE_X64_PROLOGUE 6, 6, 10, 1, 32      /* rbx,rbp,r12..r15; xmm0..xmm15; 32B scales */

    test        r8, r8
    jz          ASMIE_L(fgus_q8_done)

    mov         r12, r9
    shr         r12, 5                      /* nb = k / 32 */
    imul        r10, r12, ASMIE_SIZEOF_BLOCK_Q8_0
    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]

    cmp         r8, 2
    jb          ASMIE_L(fgus_q8_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q8_r2):
    lea         r11, [rsi + r10]            /* w_gate row 1 */
    lea         rbx, [rdx + r10]            /* w_up   row 1 */

    vxorps      ymm0, ymm0, ymm0            /* g0 */
    vxorps      ymm1, ymm1, ymm1            /* g1 */
    vxorps      ymm2, ymm2, ymm2            /* u0 */
    vxorps      ymm3, ymm3, ymm3            /* u1 */

    xor         rbp, rbp
    mov         r13, r12
    cmp         r13, 2
    jb          ASMIE_L(fgus_q8_r2_b1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q8_r2_blk2):
    prefetcht0  [rsi + rbp + 544]
    prefetcht0  [r11 + rbp + 544]
    prefetcht0  [rdx + rbp + 544]
    prefetcht0  [rbx + rbp + 544]

    _ASMIE_FGUS_Q8_BLK 0, 0
    _ASMIE_FGUS_Q8_BLK ASMIE_SIZEOF_BLOCK_Q8_0, 16

    add         rbp, (2 * ASMIE_SIZEOF_BLOCK_Q8_0)
    sub         r13, 2
    cmp         r13, 2
    jae         ASMIE_L(fgus_q8_r2_blk2)

ASMIE_L(fgus_q8_r2_b1_chk):
    test        r13, r13
    jz          ASMIE_L(fgus_q8_r2_act)
    _ASMIE_FGUS_Q8_BLK 0, 0

ASMIE_L(fgus_q8_r2_act):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1            /* [g0, g1, u0, u1] */
    vmovhlps    xmm1, xmm0, xmm0
    vmovq       xmm0, xmm0
    vmovq       xmm1, xmm1
    ASMIE_AVX2_SWIGLU_XMM0_XMM1
    vmovlps     qword ptr [rdi], xmm0

    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]

    add         rdi, 8
    lea         rsi, [r11 + r10]
    lea         rdx, [rbx + r10]
    sub         r8, 2
    cmp         r8, 2
    jae         ASMIE_L(fgus_q8_r2)

ASMIE_L(fgus_q8_r1_chk):
    test        r8, r8
    jz          ASMIE_L(fgus_q8_done)

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm2, ymm2, ymm2
    xor         rbp, rbp
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(fgus_q8_r1_act)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q8_r1_blk):
    vmovdqu     ymm5, ymmword ptr [rcx + rbp + ASMIE_OFF_Q8_0_QS]
    movzx       eax,  word ptr [rcx + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6
    vbroadcastss ymm6, xmm6

    vmovdqu     ymm7, ymmword ptr [rsi + rbp + ASMIE_OFF_Q8_0_QS]
    movzx       eax,  word ptr [rsi + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm8, eax
    vcvtph2ps   xmm8, xmm8
    vbroadcastss ymm8, xmm8
    vmulps      ymm8, ymm8, ymm6
    vpsignb     ymm9, ymm7, ymm7
    vpsignb     ymm10, ymm5, ymm7
    vpmaddubsw  ymm9, ymm9, ymm10
    vpmaddwd    ymm9, ymm9, ymm4
    vcvtdq2ps   ymm9, ymm9
    vfmadd231ps ymm0, ymm9, ymm8

    vmovdqu     ymm11, ymmword ptr [rdx + rbp + ASMIE_OFF_Q8_0_QS]
    movzx       eax,   word ptr [rdx + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vbroadcastss ymm12, xmm12
    vmulps      ymm12, ymm12, ymm6
    vpsignb     ymm13, ymm11, ymm11
    vpsignb     ymm14, ymm5, ymm11
    vpmaddubsw  ymm13, ymm13, ymm14
    vpmaddwd    ymm13, ymm13, ymm4
    vcvtdq2ps   ymm13, ymm13
    vfmadd231ps ymm2, ymm13, ymm12

    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(fgus_q8_r1_blk)

ASMIE_L(fgus_q8_r1_act):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vextractf128 xmm3, ymm2, 1
    vaddps      xmm1, xmm2, xmm3
    vhaddps     xmm1, xmm1, xmm1
    vhaddps     xmm1, xmm1, xmm1
    vbroadcastss xmm0, xmm0
    vbroadcastss xmm1, xmm1
    ASMIE_AVX2_SWIGLU_XMM0_XMM1
    vmovss      dword ptr [rdi], xmm0

ASMIE_L(fgus_q8_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 32
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_q8_0_avx2

/* ----------------------------------------------------------------------------
 * 3.3 void asmie_fused_gate_up_swiglu_q4_0_avx2(...)
 *     4-row sequential-gate-then-up in L1d + port-2/3 memory scale broadcasts
 *     (zero Port-5 shuffle saturation!) + single 4-wide Cody-Waite SwiGLU.
 *     ARG1=rdi(out), ARG2=rsi(w_gate), ARG3=rdx(w_up), ARG4=rcx(x_q8),
 *     ARG5=r8(m), ARG6=r9(k)
 * ---------------------------------------------------------------------------- */
.macro _ASMIE_FGUS_Q4_4ROW_BLK w0, w1, w2, w3, w_off, x_off, sc_off
    vmovdqu     ymm7, ymmword ptr [rcx + r14 + (\x_off) + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm8, ymm6, ymm7
    vpmaddwd    ymm8, ymm8, ymm4
    movzx       eax,  word ptr [rcx + r14 + (\x_off) + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9, eax
    vcvtph2ps   xmm9, xmm9
    vshufps     xmm9, xmm9, xmm9, 0x00

    movzx       eax,  word ptr [\w0 + rbp + (\w_off) + ASMIE_OFF_Q4_0_D]
    movzx       r15d, word ptr [\w1 + rbp + (\w_off) + ASMIE_OFF_Q4_0_D]
    shl         r15d, 16
    or          eax,  r15d
    vmovd       xmm14, eax
    movzx       eax,  word ptr [\w2 + rbp + (\w_off) + ASMIE_OFF_Q4_0_D]
    movzx       r15d, word ptr [\w3 + rbp + (\w_off) + ASMIE_OFF_Q4_0_D]
    shl         r15d, 16
    or          eax,  r15d
    vpinsrd     xmm14, xmm14, eax, 1
    vcvtph2ps   xmm14, xmm14
    vmulps      xmm14, xmm14, xmm9
    vmovups     xmmword ptr [rsp + (\sc_off)], xmm14

    /* Row 0 & Row 1 (port-2/3 memory broadcast frees Port-5 shuffles!) */
    vmovdqu     xmm10, xmmword ptr [\w0 + rbp + (\w_off) + ASMIE_OFF_Q4_0_QS]
    vmovdqu     xmm12, xmmword ptr [\w1 + rbp + (\w_off) + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm11, xmm10, 4
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm10, ymm10, ymm5
    vpand       ymm12, ymm12, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddubsw  ymm12, ymm12, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vpmaddwd    ymm12, ymm12, ymm4
    vpsubd      ymm10, ymm10, ymm8
    vpsubd      ymm12, ymm12, ymm8
    vcvtdq2ps   ymm10, ymm10
    vcvtdq2ps   ymm12, ymm12
    vbroadcastss ymm11, dword ptr [rsp + (\sc_off) + 0]
    vbroadcastss ymm13, dword ptr [rsp + (\sc_off) + 4]
    vfmadd231ps ymm0,  ymm10, ymm11
    vfmadd231ps ymm1,  ymm12, ymm13

    /* Row 2 & Row 3 */
    vmovdqu     xmm10, xmmword ptr [\w2 + rbp + (\w_off) + ASMIE_OFF_Q4_0_QS]
    vmovdqu     xmm12, xmmword ptr [\w3 + rbp + (\w_off) + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm11, xmm10, 4
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm10, ymm10, ymm5
    vpand       ymm12, ymm12, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddubsw  ymm12, ymm12, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vpmaddwd    ymm12, ymm12, ymm4
    vpsubd      ymm10, ymm10, ymm8
    vpsubd      ymm12, ymm12, ymm8
    vcvtdq2ps   ymm10, ymm10
    vcvtdq2ps   ymm12, ymm12
    vbroadcastss ymm11, dword ptr [rsp + (\sc_off) + 8]
    vbroadcastss ymm13, dword ptr [rsp + (\sc_off) + 12]
    vfmadd231ps ymm2,  ymm10, ymm11
    vfmadd231ps ymm3,  ymm12, ymm13
.endm

ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_q4_0_avx2
    ASMIE_X64_PROLOGUE 6, 6, 10, 1, 64      /* rbx,rbp,r12..r15; xmm0..xmm15; 32B scales + 32B locals */

    test        r8, r8
    jz          ASMIE_L(fgus_q4_done)

    mov         r12, r9
    shr         r12, 5                      /* nb = k / 32 */
    imul        r10, r12, ASMIE_SIZEOF_BLOCK_Q4_0 /* row_bytes */
    mov         [rsp + 48], rdx             /* save w_up ptr */
    mov         [rsp + 56], r8              /* save m_rem */

    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]
    vmovdqa     ymm5, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]
    vmovdqa     ymm6, ymmword ptr [rip + ASMIE_L(gv_eight_u8)]

    cmp         r8, 4
    jb          ASMIE_L(fgus_q4_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q4_r4):
    /* ---- Pass A: 4 contiguous rows of W_gate -> [rsp+32..47] ---- */
    lea         r11, [rsi + r10]
    lea         rbx, [r11 + r10]
    lea         r9,  [rbx + r10]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rbp, rbp
    xor         r14, r14
    mov         r13, r12
    cmp         r13, 2
    jb          ASMIE_L(fgus_q4_g_b1)
ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q4_g_blk2):
    prefetcht0  [rsi + rbp + 576]
    prefetcht0  [r11 + rbp + 576]
    prefetcht0  [rbx + rbp + 576]
    prefetcht0  [r9  + rbp + 576]
    _ASMIE_FGUS_Q4_4ROW_BLK rsi, r11, rbx, r9, 0, 0, 0
    _ASMIE_FGUS_Q4_4ROW_BLK rsi, r11, rbx, r9, ASMIE_SIZEOF_BLOCK_Q4_0, ASMIE_SIZEOF_BLOCK_Q8_0, 16
    add         rbp, (2 * ASMIE_SIZEOF_BLOCK_Q4_0)
    add         r14, (2 * ASMIE_SIZEOF_BLOCK_Q8_0)
    sub         r13, 2
    cmp         r13, 2
    jae         ASMIE_L(fgus_q4_g_blk2)
ASMIE_L(fgus_q4_g_b1):
    test        r13, r13
    jz          ASMIE_L(fgus_q4_g_hsum)
    _ASMIE_FGUS_Q4_4ROW_BLK rsi, r11, rbx, r9, 0, 0, 0
ASMIE_L(fgus_q4_g_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovaps     xmmword ptr [rsp + 32], xmm0 /* save [g0,g1,g2,g3] */
    lea         rsi, [r9 + r10]              /* advance w_gate += 4 rows */

    /* ---- Pass B: 4 contiguous rows of W_up (x 100% hot in L1d!) ---- */
    mov         rdx, [rsp + 48]
    lea         r11, [rdx + r10]
    lea         rbx, [r11 + r10]
    lea         r9,  [rbx + r10]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rbp, rbp
    xor         r14, r14
    mov         r13, r12
    cmp         r13, 2
    jb          ASMIE_L(fgus_q4_u_b1)
ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q4_u_blk2):
    prefetcht0  [rdx + rbp + 576]
    prefetcht0  [r11 + rbp + 576]
    prefetcht0  [rbx + rbp + 576]
    prefetcht0  [r9  + rbp + 576]
    _ASMIE_FGUS_Q4_4ROW_BLK rdx, r11, rbx, r9, 0, 0, 0
    _ASMIE_FGUS_Q4_4ROW_BLK rdx, r11, rbx, r9, ASMIE_SIZEOF_BLOCK_Q4_0, ASMIE_SIZEOF_BLOCK_Q8_0, 16
    add         rbp, (2 * ASMIE_SIZEOF_BLOCK_Q4_0)
    add         r14, (2 * ASMIE_SIZEOF_BLOCK_Q8_0)
    sub         r13, 2
    cmp         r13, 2
    jae         ASMIE_L(fgus_q4_u_blk2)
ASMIE_L(fgus_q4_u_b1):
    test        r13, r13
    jz          ASMIE_L(fgus_q4_u_hsum)
    _ASMIE_FGUS_Q4_4ROW_BLK rdx, r11, rbx, r9, 0, 0, 0
ASMIE_L(fgus_q4_u_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm1, xmm0, xmm1            /* [u0,u1,u2,u3] */
    lea         rax, [r9 + r10]
    mov         [rsp + 48], rax             /* advance w_up += 4 rows */

    /* ---- Single 4-wide SwiGLU! ---- */
    vmovaps     xmm0, xmmword ptr [rsp + 32] /* [g0,g1,g2,g3] */
    ASMIE_AVX2_SWIGLU_XMM0_XMM1
    vmovups     xmmword ptr [rdi], xmm0

    /* Reload ymm4, ymm5 (clobbered by SwiGLU macro) */
    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]
    vmovdqa     ymm5, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]

    add         rdi, 16
    mov         rax, [rsp + 56]
    sub         rax, 4
    mov         [rsp + 56], rax
    cmp         rax, 4
    jae         ASMIE_L(fgus_q4_r4)

ASMIE_L(fgus_q4_r1_chk):
    mov         r8,  [rsp + 56]
    mov         rdx, [rsp + 48]
    test        r8, r8
    jz          ASMIE_L(fgus_q4_done)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q4_r1_lp):
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm2, ymm2, ymm2
    xor         rbp, rbp
    xor         r14, r14
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(fgus_q4_r1_act)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q4_r1_blk):
    vmovdqu     ymm7, ymmword ptr [rcx + r14 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm8, ymm6, ymm7
    vpmaddwd    ymm8, ymm8, ymm4
    movzx       eax,  word ptr [rcx + r14 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9, eax
    vcvtph2ps   xmm9, xmm9
    vbroadcastss ymm9, xmm9

    vmovdqu     xmm10, xmmword ptr [rsi + rbp + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm11, xmm10, 4
    vinserti128 ymm10, ymm10, xmm11, 1
    vpand       ymm10, ymm10, ymm5
    vpmaddubsw  ymm10, ymm10, ymm7
    vpmaddwd    ymm10, ymm10, ymm4
    vpsubd      ymm10, ymm10, ymm8
    vcvtdq2ps   ymm10, ymm10
    movzx       eax,   word ptr [rsi + rbp + ASMIE_OFF_Q4_0_D]
    vmovd       xmm11, eax
    vcvtph2ps   xmm11, xmm11
    vbroadcastss ymm11, xmm11
    vmulps      ymm11, ymm11, ymm9
    vfmadd231ps ymm0,  ymm10, ymm11

    vmovdqu     xmm12, xmmword ptr [rdx + rbp + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm5
    vpmaddubsw  ymm12, ymm12, ymm7
    vpmaddwd    ymm12, ymm12, ymm4
    vpsubd      ymm12, ymm12, ymm8
    vcvtdq2ps   ymm12, ymm12
    movzx       eax,   word ptr [rdx + rbp + ASMIE_OFF_Q4_0_D]
    vmovd       xmm13, eax
    vcvtph2ps   xmm13, xmm13
    vbroadcastss ymm13, xmm13
    vmulps      ymm13, ymm13, ymm9
    vfmadd231ps ymm2,  ymm12, ymm13

    add         rbp, ASMIE_SIZEOF_BLOCK_Q4_0
    add         r14, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(fgus_q4_r1_blk)

ASMIE_L(fgus_q4_r1_act):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vextractf128 xmm3, ymm2, 1
    vaddps      xmm1, xmm2, xmm3
    vhaddps     xmm1, xmm1, xmm1
    vhaddps     xmm1, xmm1, xmm1
    vbroadcastss xmm0, xmm0
    vbroadcastss xmm1, xmm1
    ASMIE_AVX2_SWIGLU_XMM0_XMM1
    vmovss      dword ptr [rdi], xmm0

    vmovdqa     ymm4, ymmword ptr [rip + ASMIE_L(gv_ones_i16)]
    vmovdqa     ymm5, ymmword ptr [rip + ASMIE_L(gv_mask_0f)]

    add         rdi, 4
    add         rsi, r10
    add         rdx, r10
    dec         r8
    jnz         ASMIE_L(fgus_q4_r1_lp)

ASMIE_L(fgus_q4_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 64
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_q4_0_avx2

/* ----------------------------------------------------------------------------
 * Read-only 32-byte aligned constants
 * ---------------------------------------------------------------------------- */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_32
ASMIE_L(gv_ones_i16):
    .word 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
ASMIE_L(gv_mask_0f):
    .fill 32, 1, 0x0F
ASMIE_L(gv_mask_30):
    .fill 32, 1, 0x30
ASMIE_L(gv_ones_u8):
    .fill 32, 1, 0x01
ASMIE_L(gv_eight_u8):
    .fill 32, 1, 0x08
ASMIE_L(gv_32_u8):
    .fill 32, 1, 0x20

/* Q6_K in-register vpshufb masks: [sc_{2k} x 8 | sc_{2k+1} x 8] from [sc0..7 | sc0..7] */
ASMIE_L(gv_shuf_sc01):
    .byte  0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1
    .byte  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3
ASMIE_L(gv_shuf_sc23):
    .byte  4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5
    .byte  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7
ASMIE_L(gv_shuf_sc45):
    .byte  8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9
    .byte 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11
ASMIE_L(gv_shuf_sc67):
    .byte 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13
    .byte 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15

ASMIE_ALIGN_16
ASMIE_L(gv_signbit):
    .long 0x80000000, 0x80000000, 0x80000000, 0x80000000
ASMIE_L(gv_exp_lo):
    .long ASMIE_EXPF_LO_HEX, ASMIE_EXPF_LO_HEX, ASMIE_EXPF_LO_HEX, ASMIE_EXPF_LO_HEX
ASMIE_L(gv_exp_hi):
    .long ASMIE_EXPF_HI_HEX, ASMIE_EXPF_HI_HEX, ASMIE_EXPF_HI_HEX, ASMIE_EXPF_HI_HEX
ASMIE_L(gv_exp_log2e):
    .long ASMIE_EXPF_LOG2E_HEX, ASMIE_EXPF_LOG2E_HEX, ASMIE_EXPF_LOG2E_HEX, ASMIE_EXPF_LOG2E_HEX
ASMIE_L(gv_exp_magic):
    .long ASMIE_EXPF_MAGIC_HEX, ASMIE_EXPF_MAGIC_HEX, ASMIE_EXPF_MAGIC_HEX, ASMIE_EXPF_MAGIC_HEX
ASMIE_L(gv_exp_ln2_hi):
    .long ASMIE_EXPF_LN2_HI_HEX, ASMIE_EXPF_LN2_HI_HEX, ASMIE_EXPF_LN2_HI_HEX, ASMIE_EXPF_LN2_HI_HEX
ASMIE_L(gv_exp_ln2_lo):
    .long ASMIE_EXPF_LN2_LO_HEX, ASMIE_EXPF_LN2_LO_HEX, ASMIE_EXPF_LN2_LO_HEX, ASMIE_EXPF_LN2_LO_HEX
ASMIE_L(gv_exp_c6):
    .long ASMIE_EXPF_C6_HEX, ASMIE_EXPF_C6_HEX, ASMIE_EXPF_C6_HEX, ASMIE_EXPF_C6_HEX
ASMIE_L(gv_exp_c5):
    .long ASMIE_EXPF_C5_HEX, ASMIE_EXPF_C5_HEX, ASMIE_EXPF_C5_HEX, ASMIE_EXPF_C5_HEX
ASMIE_L(gv_exp_c4):
    .long ASMIE_EXPF_C4_HEX, ASMIE_EXPF_C4_HEX, ASMIE_EXPF_C4_HEX, ASMIE_EXPF_C4_HEX
ASMIE_L(gv_exp_c3):
    .long ASMIE_EXPF_C3_HEX, ASMIE_EXPF_C3_HEX, ASMIE_EXPF_C3_HEX, ASMIE_EXPF_C3_HEX
ASMIE_L(gv_exp_c2):
    .long ASMIE_EXPF_C2_HEX, ASMIE_EXPF_C2_HEX, ASMIE_EXPF_C2_HEX, ASMIE_EXPF_C2_HEX
ASMIE_L(gv_exp_one):
    .long ASMIE_EXPF_ONE_HEX, ASMIE_EXPF_ONE_HEX, ASMIE_EXPF_ONE_HEX, ASMIE_EXPF_ONE_HEX
ASMIE_L(gv_exp_bias127):
    .long ASMIE_EXPF_BIAS_INT, ASMIE_EXPF_BIAS_INT, ASMIE_EXPF_BIAS_INT, ASMIE_EXPF_BIAS_INT

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
