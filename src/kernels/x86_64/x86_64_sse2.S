/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_sse2.S
 *
 * Universal x86-64 baseline SSE2 assembly microkernels (zero SSSE3/SSE4/AVX
 * instructions — runs natively on ANY 64-bit x86 CPU since 2003!):
 *   - asmie_vec_dot_f32_sse2
 *   - asmie_gemv_f32_sse2
 *   - asmie_vec_dot_q8_0_q8_0_sse2
 *   - asmie_vec_dot_q4_0_q8_0_sse2
 *   - asmie_rmsnorm_f32_sse2
 *   - asmie_vec_add_f32_sse2
 *   - asmie_vec_fma_scale_f32_sse2
 *
 * Strict SysV AMD64 & Microsoft Win64 ABI compliance.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* ----------------------------------------------------------------------------
 * Helper Macro: Bit-exact IEEE-754 binary16 -> binary32 in pure x86-64/SSE2
 *   Input : in_reg32  (uint16_t zero-extended in 32-bit GPR)
 *   Output: out_xmm   (scalar float32 in lane 0)
 *   Clobbers: eax, r10d, r11d, ecx (must not overlap caller live regs!)
 * ---------------------------------------------------------------------------- */
.macro ASMIE_SSE2_F16_TO_F32 out_xmm, in_reg32, lbl_prefix
    mov         eax, \in_reg32
    mov         r10d, eax
    and         r10d, 0x8000
    shl         r10d, 16                    /* r10d = sign << 16 */
    mov         r11d, eax
    shr         r11d, 10
    and         r11d, 0x1F                  /* r11d = exp (0..31) */
    and         eax,  0x03FF                /* eax  = mant */

    test        r11d, r11d
    jz          ASMIE_L(\lbl_prefix\()_sub)
    cmp         r11d, 31
    je          ASMIE_L(\lbl_prefix\()_inf)

    /* Normal binary16 */
    add         r11d, 112
    shl         r11d, 23
    shl         eax,  13
    or          eax,  r11d
    or          eax,  r10d
    jmp         ASMIE_L(\lbl_prefix\()_done)

ASMIE_L(\lbl_prefix\()_sub):
    test        eax, eax
    jnz         ASMIE_L(\lbl_prefix\()_sub_norm)
    mov         eax, r10d                   /* signed zero */
    jmp         ASMIE_L(\lbl_prefix\()_done)

ASMIE_L(\lbl_prefix\()_sub_norm):
    mov         r11d, 113                   /* exp = 1 + 112 */
ASMIE_L(\lbl_prefix\()_sub_lp):
    dec         r11d
    shl         eax, 1
    test        eax, 0x0400
    jz          ASMIE_L(\lbl_prefix\()_sub_lp)
    and         eax, 0x03FF
    shl         r11d, 23
    shl         eax,  13
    or          eax,  r11d
    or          eax,  r10d
    jmp         ASMIE_L(\lbl_prefix\()_done)

ASMIE_L(\lbl_prefix\()_inf):
    shl         eax, 13
    or          eax, 0x7F800000
    or          eax, r10d

ASMIE_L(\lbl_prefix\()_done):
    movd        \out_xmm, eax
.endm

/* ============================================================================
 * 1. void asmie_vec_dot_f32_sse2(float *out, const float *w, const float *x, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f32_sse2
    ASMIE_X64_PROLOGUE 4, 0, 3, 0, 0        /* uses xmm0..xmm8 (n_xmm=3 -> xmm6..xmm8) */

    xorps       xmm0, xmm0
    xorps       xmm1, xmm1
    xorps       xmm2, xmm2
    xorps       xmm3, xmm3

    xor         rax, rax                    /* byte offset */
    mov         r8, rcx
    and         r8, -16                     /* n & ~15 */
    shl         r8, 2                       /* vec16 byte limit */
    test        r8, r8
    jz          ASMIE_L(s2_vdot_f32_rem4)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_vdot_f32_16):
    movups      xmm4, xmmword ptr [rsi + rax +  0]
    movups      xmm5, xmmword ptr [rdx + rax +  0]
    mulps       xmm4, xmm5
    addps       xmm0, xmm4

    movups      xmm6, xmmword ptr [rsi + rax + 16]
    movups      xmm7, xmmword ptr [rdx + rax + 16]
    mulps       xmm6, xmm7
    addps       xmm1, xmm6

    movups      xmm4, xmmword ptr [rsi + rax + 32]
    movups      xmm5, xmmword ptr [rdx + rax + 32]
    mulps       xmm4, xmm5
    addps       xmm2, xmm4

    movups      xmm6, xmmword ptr [rsi + rax + 48]
    movups      xmm7, xmmword ptr [rdx + rax + 48]
    mulps       xmm6, xmm7
    addps       xmm3, xmm6

    add         rax, 64
    cmp         rax, r8
    jb          ASMIE_L(s2_vdot_f32_16)

    addps       xmm0, xmm1
    addps       xmm2, xmm3
    addps       xmm0, xmm2

ASMIE_L(s2_vdot_f32_rem4):
    mov         r8, rcx
    and         r8, -4
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(s2_vdot_f32_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_vdot_f32_4):
    movups      xmm4, xmmword ptr [rsi + rax]
    movups      xmm5, xmmword ptr [rdx + rax]
    mulps       xmm4, xmm5
    addps       xmm0, xmm4
    add         rax, 16
    cmp         rax, r8
    jb          ASMIE_L(s2_vdot_f32_4)

ASMIE_L(s2_vdot_f32_hsum):
    /* Horizontal sum of xmm0 */
    movhlps     xmm1, xmm0
    addps       xmm0, xmm1
    movaps      xmm1, xmm0
    shufps      xmm1, xmm1, 0x55
    addss       xmm0, xmm1

    /* Scalar tail */
    shl         rcx, 2
    cmp         rax, rcx
    jae         ASMIE_L(s2_vdot_f32_store)

ASMIE_L(s2_vdot_f32_tail):
    movss       xmm4, dword ptr [rsi + rax]
    mulss       xmm4, dword ptr [rdx + rax]
    addss       xmm0, xmm4
    add         rax, 4
    cmp         rax, rcx
    jb          ASMIE_L(s2_vdot_f32_tail)

ASMIE_L(s2_vdot_f32_store):
    movss       dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 3, 0, 0
ASMIE_FUNC_END asmie_vec_dot_f32_sse2

/* ============================================================================
 * 2. void asmie_gemv_f32_sse2(float *y, const float *w, const float *x, size_t m, size_t k)
 *    4-row unrolled SSE2 GEMV (loads x once per 4 rows!) + 1-row tail.
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_f32_sse2
    ASMIE_X64_PROLOGUE 5, 3, 5, 0, 0        /* rbx, rbp, r12; xmm6..xmm10 */

    test        rcx, rcx
    jz          ASMIE_L(s2_gemv_f32_done)

    mov         r9, r8
    shl         r9, 2                       /* r9 = row_stride_bytes = k * 4 */
    mov         r12, r8
    and         r12, -8
    shl         r12, 2                      /* r12 = (k & ~7) * 4 */

    cmp         rcx, 4
    jb          ASMIE_L(s2_gemv_f32_row1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_gemv_f32_row4):
    lea         r10, [rsi + r9]             /* row 1 */
    lea         r11, [r10 + r9]             /* row 2 */
    lea         rbx, [r11 + r9]             /* row 3 */

    xorps       xmm0, xmm0
    xorps       xmm1, xmm1
    xorps       xmm2, xmm2
    xorps       xmm3, xmm3

    xor         rax, rax
    test        r12, r12
    jz          ASMIE_L(s2_gemv_f32_r4_rem4)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_gemv_f32_r4_k8):
    movups      xmm4, xmmword ptr [rdx + rax +  0]
    movups      xmm5, xmmword ptr [rdx + rax + 16]

    movups      xmm6, xmmword ptr [rsi + rax +  0]
    mulps       xmm6, xmm4
    addps       xmm0, xmm6
    movups      xmm7, xmmword ptr [rsi + rax + 16]
    mulps       xmm7, xmm5
    addps       xmm0, xmm7

    movups      xmm6, xmmword ptr [r10 + rax +  0]
    mulps       xmm6, xmm4
    addps       xmm1, xmm6
    movups      xmm7, xmmword ptr [r10 + rax + 16]
    mulps       xmm7, xmm5
    addps       xmm1, xmm7

    movups      xmm6, xmmword ptr [r11 + rax +  0]
    mulps       xmm6, xmm4
    addps       xmm2, xmm6
    movups      xmm7, xmmword ptr [r11 + rax + 16]
    mulps       xmm7, xmm5
    addps       xmm2, xmm7

    movups      xmm6, xmmword ptr [rbx + rax +  0]
    mulps       xmm6, xmm4
    addps       xmm3, xmm6
    movups      xmm7, xmmword ptr [rbx + rax + 16]
    mulps       xmm7, xmm5
    addps       xmm3, xmm7

    add         rax, 32
    cmp         rax, r12
    jb          ASMIE_L(s2_gemv_f32_r4_k8)

ASMIE_L(s2_gemv_f32_r4_rem4):
    mov         rbp, r8
    and         rbp, -4
    shl         rbp, 2
    cmp         rax, rbp
    jae         ASMIE_L(s2_gemv_f32_r4_hsum)

    movups      xmm4, xmmword ptr [rdx + rax]
    movups      xmm6, xmmword ptr [rsi + rax]
    mulps       xmm6, xmm4
    addps       xmm0, xmm6
    movups      xmm6, xmmword ptr [r10 + rax]
    mulps       xmm6, xmm4
    addps       xmm1, xmm6
    movups      xmm6, xmmword ptr [r11 + rax]
    mulps       xmm6, xmm4
    addps       xmm2, xmm6
    movups      xmm6, xmmword ptr [rbx + rax]
    mulps       xmm6, xmm4
    addps       xmm3, xmm6
    add         rax, 16

ASMIE_L(s2_gemv_f32_r4_hsum):
    /* Transpose 4x4 (xmm0..xmm3) and sum columns -> xmm0 = [s0, s1, s2, s3] */
    movaps      xmm4, xmm0
    unpcklps    xmm0, xmm1                  /* [r0_0, r1_0, r0_1, r1_1] */
    unpckhps    xmm4, xmm1                  /* [r0_2, r1_2, r0_3, r1_3] */
    movaps      xmm5, xmm2
    unpcklps    xmm2, xmm3                  /* [r2_0, r3_0, r2_1, r3_1] */
    unpckhps    xmm5, xmm3                  /* [r2_2, r3_2, r2_3, r3_3] */

    movaps      xmm6, xmm0
    movlhps     xmm0, xmm2                  /* col0: [r0_0, r1_0, r2_0, r3_0] */
    movhlps     xmm2, xmm6                  /* col1: [r0_1, r1_1, r2_1, r3_1] */
    movaps      xmm7, xmm4
    movlhps     xmm4, xmm5                  /* col2: [r0_2, r1_2, r2_2, r3_2] */
    movhlps     xmm5, xmm7                  /* col3: [r0_3, r1_3, r2_3, r3_3] */

    addps       xmm0, xmm2
    addps       xmm4, xmm5
    addps       xmm0, xmm4                  /* xmm0 = [sum0, sum1, sum2, sum3] */

    /* Scalar k tail across all 4 rows */
    cmp         rax, r9
    jae         ASMIE_L(s2_gemv_f32_r4_store)

ASMIE_L(s2_gemv_f32_r4_tail):
    movss       xmm4, dword ptr [rdx + rax]
    shufps      xmm4, xmm4, 0x00            /* broadcast x[j] */
    movss       xmm5, dword ptr [rsi + rax]
    movss       xmm6, dword ptr [r10 + rax]
    movss       xmm7, dword ptr [r11 + rax]
    movss       xmm8, dword ptr [rbx + rax]
    unpcklps    xmm5, xmm6                  /* [w0, w1, ?, ?] */
    unpcklps    xmm7, xmm8                  /* [w2, w3, ?, ?] */
    movlhps     xmm5, xmm7                  /* [w0, w1, w2, w3] */
    mulps       xmm5, xmm4
    addps       xmm0, xmm5
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(s2_gemv_f32_r4_tail)

ASMIE_L(s2_gemv_f32_r4_store):
    movups      xmmword ptr [rdi], xmm0
    add         rdi, 16
    lea         rsi, [rbx + r9]             /* advance w by 4 rows */
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(s2_gemv_f32_row4)

ASMIE_L(s2_gemv_f32_row1_chk):
    test        rcx, rcx
    jz          ASMIE_L(s2_gemv_f32_done)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_gemv_f32_row1):
    xorps       xmm0, xmm0
    xor         rax, rax
    mov         rbp, r8
    and         rbp, -4
    shl         rbp, 2
    cmp         rax, rbp
    jae         ASMIE_L(s2_gemv_f32_r1_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_gemv_f32_r1_k4):
    movups      xmm4, xmmword ptr [rsi + rax]
    movups      xmm5, xmmword ptr [rdx + rax]
    mulps       xmm4, xmm5
    addps       xmm0, xmm4
    add         rax, 16
    cmp         rax, rbp
    jb          ASMIE_L(s2_gemv_f32_r1_k4)

ASMIE_L(s2_gemv_f32_r1_hsum):
    movhlps     xmm1, xmm0
    addps       xmm0, xmm1
    movaps      xmm1, xmm0
    shufps      xmm1, xmm1, 0x55
    addss       xmm0, xmm1

    cmp         rax, r9
    jae         ASMIE_L(s2_gemv_f32_r1_store)

ASMIE_L(s2_gemv_f32_r1_tail):
    movss       xmm4, dword ptr [rsi + rax]
    mulss       xmm4, dword ptr [rdx + rax]
    addss       xmm0, xmm4
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(s2_gemv_f32_r1_tail)

ASMIE_L(s2_gemv_f32_r1_store):
    movss       dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(s2_gemv_f32_row1)

ASMIE_L(s2_gemv_f32_done):
    ASMIE_X64_EPILOGUE 3, 5, 0, 0
ASMIE_FUNC_END asmie_gemv_f32_sse2

/* ============================================================================
 * 3. void asmie_vec_dot_q8_0_q8_0_sse2(float *out, const void *w, const void *x, size_t n)
 *    Pure SSE2 signed int8 x int8 via (punpcklbw/hbw + psraw 8) + pmaddwd!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_sse2
    ASMIE_X64_PROLOGUE 4, 0, 3, 0, 0        /* xmm0..xmm8 */

    xorps       xmm0, xmm0                  /* float accumulator */
    shr         rcx, 5                      /* nb = n / 32 */
    test        rcx, rcx
    jz          ASMIE_L(s2_q8_done)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_q8_blk):
    /* First 16 bytes: w.qs[0..15] dot x.qs[0..15] */
    movdqu      xmm1, xmmword ptr [rsi + ASMIE_OFF_Q8_0_QS +  0]
    movdqu      xmm2, xmmword ptr [rdx + ASMIE_OFF_Q8_0_QS +  0]

    movdqa      xmm3, xmm1
    punpcklbw   xmm3, xmm1
    psraw       xmm3, 8                     /* 8 x s16(w[0..7]) */
    movdqa      xmm4, xmm2
    punpcklbw   xmm4, xmm2
    psraw       xmm4, 8                     /* 8 x s16(x[0..7]) */
    pmaddwd     xmm3, xmm4                  /* 4 x s32 */

    punpckhbw   xmm1, xmm1
    psraw       xmm1, 8                     /* 8 x s16(w[8..15]) */
    punpckhbw   xmm2, xmm2
    psraw       xmm2, 8                     /* 8 x s16(x[8..15]) */
    pmaddwd     xmm1, xmm2
    paddd       xmm3, xmm1

    /* Second 16 bytes: w.qs[16..31] dot x.qs[16..31] */
    movdqu      xmm1, xmmword ptr [rsi + ASMIE_OFF_Q8_0_QS + 16]
    movdqu      xmm2, xmmword ptr [rdx + ASMIE_OFF_Q8_0_QS + 16]

    movdqa      xmm5, xmm1
    punpcklbw   xmm5, xmm1
    psraw       xmm5, 8
    movdqa      xmm6, xmm2
    punpcklbw   xmm6, xmm2
    psraw       xmm6, 8
    pmaddwd     xmm5, xmm6
    paddd       xmm3, xmm5

    punpckhbw   xmm1, xmm1
    psraw       xmm1, 8
    punpckhbw   xmm2, xmm2
    psraw       xmm2, 8
    pmaddwd     xmm1, xmm2
    paddd       xmm3, xmm1

    /* Horizontal sum of 4 x s32 in xmm3 */
    pshufd      xmm4, xmm3, 0x4E
    paddd       xmm3, xmm4
    pshufd      xmm4, xmm3, 0xB1
    paddd       xmm3, xmm4
    cvtdq2ps    xmm3, xmm3                  /* lane 0 = float(isum) */

    /* Decode FP16 scales w.d and x.d */
    movzx       r8d, word ptr [rsi + ASMIE_OFF_Q8_0_D]
    ASMIE_SSE2_F16_TO_F32 xmm7, r8d, s2q8w
    movzx       r8d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    ASMIE_SSE2_F16_TO_F32 xmm8, r8d, s2q8x

    mulss       xmm7, xmm8
    mulss       xmm3, xmm7
    addss       xmm0, xmm3

    add         rsi, ASMIE_SIZEOF_BLOCK_Q8_0
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rcx
    jnz         ASMIE_L(s2_q8_blk)

ASMIE_L(s2_q8_done):
    movss       dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 3, 0, 0
ASMIE_FUNC_END asmie_vec_dot_q8_0_q8_0_sse2

/* ============================================================================
 * 4. void asmie_vec_dot_q4_0_q8_0_sse2(float *out, const void *w, const void *x, size_t n)
 *    Pure SSE2 split-half Q4_0 x Q8_0 dot product.
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_0_q8_0_sse2
    ASMIE_X64_PROLOGUE 4, 0, 5, 0, 0        /* xmm0..xmm10 */

    xorps       xmm0, xmm0
    shr         rcx, 5                      /* nb = n / 32 */
    test        rcx, rcx
    jz          ASMIE_L(s2_q4_done)

    movdqa      xmm9,  xmmword ptr [rip + ASMIE_L(s2_mask_0f)]
    movdqa      xmm10, xmmword ptr [rip + ASMIE_L(s2_bias_8)]

ASMIE_ALIGN_LOOP
ASMIE_L(s2_q4_blk):
    movdqu      xmm1, xmmword ptr [rsi + ASMIE_OFF_Q4_0_QS] /* 16 packed bytes */
    movdqa      xmm2, xmm1
    pand        xmm1, xmm9                  /* lo nibbles [0..15] */
    psubb       xmm1, xmm10                 /* signed w[0..15] in [-8..+7] */
    psrlw       xmm2, 4
    pand        xmm2, xmm9                  /* hi nibbles [16..31] */
    psubb       xmm2, xmm10                 /* signed w[16..31] in [-8..+7] */

    /* Low half: w[0..15] dot x[0..15] */
    movdqu      xmm5, xmmword ptr [rdx + ASMIE_OFF_Q8_0_QS +  0]
    movdqa      xmm3, xmm1
    punpcklbw   xmm3, xmm1
    psraw       xmm3, 8
    movdqa      xmm4, xmm5
    punpcklbw   xmm4, xmm5
    psraw       xmm4, 8
    pmaddwd     xmm3, xmm4

    punpckhbw   xmm1, xmm1
    psraw       xmm1, 8
    punpckhbw   xmm5, xmm5
    psraw       xmm5, 8
    pmaddwd     xmm1, xmm5
    paddd       xmm3, xmm1

    /* High half: w[16..31] dot x[16..31] */
    movdqu      xmm5, xmmword ptr [rdx + ASMIE_OFF_Q8_0_QS + 16]
    movdqa      xmm6, xmm2
    punpcklbw   xmm6, xmm2
    psraw       xmm6, 8
    movdqa      xmm4, xmm5
    punpcklbw   xmm4, xmm5
    psraw       xmm4, 8
    pmaddwd     xmm6, xmm4
    paddd       xmm3, xmm6

    punpckhbw   xmm2, xmm2
    psraw       xmm2, 8
    punpckhbw   xmm5, xmm5
    psraw       xmm5, 8
    pmaddwd     xmm2, xmm5
    paddd       xmm3, xmm2

    /* Horizontal sum of 4 x s32 */
    pshufd      xmm4, xmm3, 0x4E
    paddd       xmm3, xmm4
    pshufd      xmm4, xmm3, 0xB1
    paddd       xmm3, xmm4
    cvtdq2ps    xmm3, xmm3

    movzx       r8d, word ptr [rsi + ASMIE_OFF_Q4_0_D]
    ASMIE_SSE2_F16_TO_F32 xmm7, r8d, s2q4w
    movzx       r8d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    ASMIE_SSE2_F16_TO_F32 xmm8, r8d, s2q4x

    mulss       xmm7, xmm8
    mulss       xmm3, xmm7
    addss       xmm0, xmm3

    add         rsi, ASMIE_SIZEOF_BLOCK_Q4_0
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rcx
    jnz         ASMIE_L(s2_q4_blk)

ASMIE_L(s2_q4_done):
    movss       dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 5, 0, 0
ASMIE_FUNC_END asmie_vec_dot_q4_0_q8_0_sse2

/* ============================================================================
 * 5. void asmie_rmsnorm_f32_sse2(float *out, const float *x, const float *w, size_t n, float eps)
 *    4P + 1F (xmm0 = eps)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_f32_sse2
    ASMIE_X64_PROLOGUE_4P_1F 0, 2, 0, 0     /* xmm0..xmm7 */

    test        rcx, rcx
    jz          ASMIE_L(s2_rms_done)

    movss       xmm7, xmm0                  /* save eps in xmm7 */
    xorps       xmm0, xmm0
    xorps       xmm1, xmm1
    xorps       xmm2, xmm2
    xorps       xmm3, xmm3

    xor         rax, rax
    mov         r8, rcx
    and         r8, -16
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(s2_rms_p1_rem4)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_rms_p1_16):
    movups      xmm4, xmmword ptr [rsi + rax +  0]
    mulps       xmm4, xmm4
    addps       xmm0, xmm4
    movups      xmm5, xmmword ptr [rsi + rax + 16]
    mulps       xmm5, xmm5
    addps       xmm1, xmm5
    movups      xmm4, xmmword ptr [rsi + rax + 32]
    mulps       xmm4, xmm4
    addps       xmm2, xmm4
    movups      xmm5, xmmword ptr [rsi + rax + 48]
    mulps       xmm5, xmm5
    addps       xmm3, xmm5
    add         rax, 64
    cmp         rax, r8
    jb          ASMIE_L(s2_rms_p1_16)

    addps       xmm0, xmm1
    addps       xmm2, xmm3
    addps       xmm0, xmm2

ASMIE_L(s2_rms_p1_rem4):
    mov         r8, rcx
    and         r8, -4
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(s2_rms_p1_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_rms_p1_4):
    movups      xmm4, xmmword ptr [rsi + rax]
    mulps       xmm4, xmm4
    addps       xmm0, xmm4
    add         rax, 16
    cmp         rax, r8
    jb          ASMIE_L(s2_rms_p1_4)

ASMIE_L(s2_rms_p1_hsum):
    movhlps     xmm1, xmm0
    addps       xmm0, xmm1
    movaps      xmm1, xmm0
    shufps      xmm1, xmm1, 0x55
    addss       xmm0, xmm1

    mov         r9, rcx
    shl         r9, 2                       /* r9 = n * 4 */
    cmp         rax, r9
    jae         ASMIE_L(s2_rms_inv)

ASMIE_L(s2_rms_p1_tail):
    movss       xmm4, dword ptr [rsi + rax]
    mulss       xmm4, xmm4
    addss       xmm0, xmm4
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(s2_rms_p1_tail)

ASMIE_L(s2_rms_inv):
    /* mean_sq = ss / (float)n + eps */
    cvtsi2ss    xmm1, rcx
    divss       xmm0, xmm1
    addss       xmm0, xmm7                  /* xmm0 = mean_sq */

    /* Exact IEEE-754 inv_rms = (mean_sq > 0) ? (1.0f / sqrtf(mean_sq)) : 0.0f
     * Safe on x==0 && eps==0, +Inf (1/+Inf = 0), subnormals, and NaN! */
    xorps       xmm2, xmm2
    ucomiss     xmm0, xmm2
    jp          ASMIE_L(s2_rms_sqrt)        /* preserve NaN */
    jbe         ASMIE_L(s2_rms_zero_inv)    /* <= 0.0f -> 0.0f */
ASMIE_L(s2_rms_sqrt):
    sqrtss      xmm0, xmm0
    movss       xmm1, dword ptr [rip + ASMIE_L(s2_one)]
    divss       xmm1, xmm0
    jmp         ASMIE_L(s2_rms_bcast)
ASMIE_L(s2_rms_zero_inv):
    xorps       xmm1, xmm1
ASMIE_L(s2_rms_bcast):
    shufps      xmm1, xmm1, 0x00            /* broadcast inv_rms */

    /* Pass 2: out[i] = x[i] * inv_rms * (w ? w[i] : 1.0f) */
    xor         rax, rax
    test        rdx, rdx
    jz          ASMIE_L(s2_rms_p2_nw_chk)

    cmp         rax, r8                     /* r8 = (n & ~3) * 4 */
    jae         ASMIE_L(s2_rms_p2_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_rms_p2_4):
    movups      xmm4, xmmword ptr [rsi + rax]
    mulps       xmm4, xmm1
    movups      xmm5, xmmword ptr [rdx + rax]
    mulps       xmm4, xmm5
    movups      xmmword ptr [rdi + rax], xmm4
    add         rax, 16
    cmp         rax, r8
    jb          ASMIE_L(s2_rms_p2_4)

ASMIE_L(s2_rms_p2_tail_chk):
    cmp         rax, r9
    jae         ASMIE_L(s2_rms_done)

ASMIE_L(s2_rms_p2_tail):
    movss       xmm4, dword ptr [rsi + rax]
    mulss       xmm4, xmm1
    mulss       xmm4, dword ptr [rdx + rax]
    movss       dword ptr [rdi + rax], xmm4
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(s2_rms_p2_tail)
    jmp         ASMIE_L(s2_rms_done)

    /* Unit-weight path when weight == NULL */
ASMIE_L(s2_rms_p2_nw_chk):
    cmp         rax, r8
    jae         ASMIE_L(s2_rms_p2_nw_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_rms_p2_nw_4):
    movups      xmm4, xmmword ptr [rsi + rax]
    mulps       xmm4, xmm1
    movups      xmmword ptr [rdi + rax], xmm4
    add         rax, 16
    cmp         rax, r8
    jb          ASMIE_L(s2_rms_p2_nw_4)

ASMIE_L(s2_rms_p2_nw_tail_chk):
    cmp         rax, r9
    jae         ASMIE_L(s2_rms_done)

ASMIE_L(s2_rms_p2_nw_tail):
    movss       xmm4, dword ptr [rsi + rax]
    mulss       xmm4, xmm1
    movss       dword ptr [rdi + rax], xmm4
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(s2_rms_p2_nw_tail)

ASMIE_L(s2_rms_done):
    ASMIE_X64_EPILOGUE 0, 2, 0, 0
ASMIE_FUNC_END asmie_rmsnorm_f32_sse2

/* ============================================================================
 * 6. void asmie_vec_add_f32_sse2(float *dst, const float *a, const float *b, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_add_f32_sse2
    ASMIE_X64_PROLOGUE 4, 0, 0, 0, 0        /* uses only xmm0..xmm5 */

    xor         rax, rax
    mov         r8, rcx
    and         r8, -16
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(s2_add_rem4)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_add_16):
    movups      xmm0, xmmword ptr [rsi + rax +  0]
    movups      xmm4, xmmword ptr [rdx + rax +  0]
    addps       xmm0, xmm4
    movups      xmmword ptr [rdi + rax +  0], xmm0
    movups      xmm1, xmmword ptr [rsi + rax + 16]
    movups      xmm5, xmmword ptr [rdx + rax + 16]
    addps       xmm1, xmm5
    movups      xmmword ptr [rdi + rax + 16], xmm1
    movups      xmm2, xmmword ptr [rsi + rax + 32]
    movups      xmm4, xmmword ptr [rdx + rax + 32]
    addps       xmm2, xmm4
    movups      xmmword ptr [rdi + rax + 32], xmm2
    movups      xmm3, xmmword ptr [rsi + rax + 48]
    movups      xmm5, xmmword ptr [rdx + rax + 48]
    addps       xmm3, xmm5
    movups      xmmword ptr [rdi + rax + 48], xmm3
    add         rax, 64
    cmp         rax, r8
    jb          ASMIE_L(s2_add_16)

ASMIE_L(s2_add_rem4):
    mov         r8, rcx
    and         r8, -4
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(s2_add_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_add_4):
    movups      xmm0, xmmword ptr [rsi + rax]
    movups      xmm1, xmmword ptr [rdx + rax]
    addps       xmm0, xmm1
    movups      xmmword ptr [rdi + rax], xmm0
    add         rax, 16
    cmp         rax, r8
    jb          ASMIE_L(s2_add_4)

ASMIE_L(s2_add_tail_chk):
    shl         rcx, 2
    cmp         rax, rcx
    jae         ASMIE_L(s2_add_done)

ASMIE_L(s2_add_tail):
    movss       xmm0, dword ptr [rsi + rax]
    addss       xmm0, dword ptr [rdx + rax]
    movss       dword ptr [rdi + rax], xmm0
    add         rax, 4
    cmp         rax, rcx
    jb          ASMIE_L(s2_add_tail)

ASMIE_L(s2_add_done):
    ASMIE_X64_EPILOGUE 0, 0, 0, 0
ASMIE_FUNC_END asmie_vec_add_f32_sse2

/* ============================================================================
 * 7. void asmie_vec_fma_scale_f32_sse2(float *dst, const float *x, size_t n, float scale)
 *    dst[i] += x[i] * scale (3P + 1F in xmm0)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_fma_scale_f32_sse2
    ASMIE_X64_PROLOGUE_3P_1F 0, 0, 0, 0     /* uses only xmm0..xmm5 */

    shufps      xmm0, xmm0, 0x00            /* broadcast scale */
    xor         rax, rax
    mov         r8, rdx
    and         r8, -16
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(s2_fmas_rem4)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_fmas_16):
    movups      xmm1, xmmword ptr [rsi + rax +  0]
    movups      xmm2, xmmword ptr [rsi + rax + 16]
    movups      xmm3, xmmword ptr [rsi + rax + 32]
    movups      xmm4, xmmword ptr [rsi + rax + 48]
    mulps       xmm1, xmm0
    mulps       xmm2, xmm0
    mulps       xmm3, xmm0
    mulps       xmm4, xmm0
    movups      xmm5, xmmword ptr [rdi + rax +  0]
    addps       xmm1, xmm5
    movups      xmm5, xmmword ptr [rdi + rax + 16]
    addps       xmm2, xmm5
    movups      xmm5, xmmword ptr [rdi + rax + 32]
    addps       xmm3, xmm5
    movups      xmm5, xmmword ptr [rdi + rax + 48]
    addps       xmm4, xmm5
    movups      xmmword ptr [rdi + rax +  0], xmm1
    movups      xmmword ptr [rdi + rax + 16], xmm2
    movups      xmmword ptr [rdi + rax + 32], xmm3
    movups      xmmword ptr [rdi + rax + 48], xmm4
    add         rax, 64
    cmp         rax, r8
    jb          ASMIE_L(s2_fmas_16)

ASMIE_L(s2_fmas_rem4):
    mov         r8, rdx
    and         r8, -4
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(s2_fmas_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(s2_fmas_4):
    movups      xmm1, xmmword ptr [rsi + rax]
    mulps       xmm1, xmm0
    movups      xmm2, xmmword ptr [rdi + rax]
    addps       xmm1, xmm2
    movups      xmmword ptr [rdi + rax], xmm1
    add         rax, 16
    cmp         rax, r8
    jb          ASMIE_L(s2_fmas_4)

ASMIE_L(s2_fmas_tail_chk):
    shl         rdx, 2
    cmp         rax, rdx
    jae         ASMIE_L(s2_fmas_done)

ASMIE_L(s2_fmas_tail):
    movss       xmm1, dword ptr [rsi + rax]
    mulss       xmm1, xmm0
    addss       xmm1, dword ptr [rdi + rax]
    movss       dword ptr [rdi + rax], xmm1
    add         rax, 4
    cmp         rax, rdx
    jb          ASMIE_L(s2_fmas_tail)

ASMIE_L(s2_fmas_done):
    ASMIE_X64_EPILOGUE 0, 0, 0, 0
ASMIE_FUNC_END asmie_vec_fma_scale_f32_sse2

/* ----------------------------------------------------------------------------
 * Read-only constants
 * ---------------------------------------------------------------------------- */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_16
ASMIE_L(s2_mask_0f):
    .byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
    .byte 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F, 0x0F
ASMIE_L(s2_bias_8):
    .byte 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8
ASMIE_L(s2_one):
    .long 0x3F800000                        /* 1.0f */

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
