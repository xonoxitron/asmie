/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/aarch64/aarch64_neon_gemv.S
 *
 * Hand-tuned AArch64 NEON, FP16, and DotProd (sdot) dot-product, 4-row GEMV,
 * T-MAC 16-row TQ1_58 register-LUT, and fused Gate+Up SwiGLU microkernels.
 *
 * ABI: Strict AAPCS64 (ELF + Mach-O portable, ZERO x18 usage).
 * Baseline ARMv8.0 NEON kernels come first; .arch_extension fp16 and
 * .arch_extension dotprod follow so a single binary supports runtime dispatch.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if defined(__aarch64__) || defined(_M_ARM64)

ASMIE_FILE_HEADER

/* ============================================================================
 * Read-Only Constants (TQ1_58 LUT coefficients + Cody-Waite expf for SwiGLU)
 * ============================================================================ */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_16
ASMIE_L(tq_ca):
    .byte -1, -1, -1,  0,  0,  0,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0
ASMIE_L(tq_cb):
    .byte -1,  0,  1, -1,  0,  1, -1,  0,  1,  0,  0,  0,  0,  0,  0,  0
ASMIE_L(f32_63):
    .word 0x427C0000                        /* 63.0f */

ASMIE_ALIGN_16
ASMIE_L(gemv_expf_consts):
    .word ASMIE_EXPF_LO_HEX
    .word ASMIE_EXPF_HI_HEX
    .word ASMIE_EXPF_LOG2E_HEX
    .word ASMIE_EXPF_LN2_HI_HEX
    .word ASMIE_EXPF_LN2_LO_HEX
    .word ASMIE_EXPF_C6_HEX
    .word ASMIE_EXPF_C5_HEX
    .word ASMIE_EXPF_C4_HEX
    .word ASMIE_EXPF_C3_HEX
    .word ASMIE_EXPF_C2_HEX
    .word ASMIE_EXPF_ONE_HEX
    .word ASMIE_EXPF_BIAS_INT

    .text

/* Inline 4-wide SwiGLU: v_out = (v_g * v_u) / (1 + exp(-v_g)).
 * Clobbers v16..v31 and xtmp; preserves v0..v15. */
.macro A64_INLINE_SWIGLU_4S v_out, v_g, v_u, xtmp
    ASMIE_A64_ADR \xtmp, ASMIE_L(gemv_expf_consts)
    ld1r    {v20.4s}, [\xtmp], #4           /* LO */
    ld1r    {v21.4s}, [\xtmp], #4           /* HI */
    ld1r    {v22.4s}, [\xtmp], #4           /* LOG2E */
    ld1r    {v23.4s}, [\xtmp], #4           /* LN2_HI */
    ld1r    {v24.4s}, [\xtmp], #4           /* LN2_LO */
    ld1r    {v25.4s}, [\xtmp], #4           /* C6 */
    ld1r    {v26.4s}, [\xtmp], #4           /* C5 */
    ld1r    {v27.4s}, [\xtmp], #4           /* C4 */
    ld1r    {v28.4s}, [\xtmp], #4           /* C3 */
    ld1r    {v29.4s}, [\xtmp], #4           /* C2 */
    ld1r    {v30.4s}, [\xtmp], #4           /* 1.0f */
    ld1r    {v31.4s}, [\xtmp]               /* 127 */

    fneg    v16.4s, \v_g\().4s
    fmaxnm  v16.4s, v16.4s, v20.4s
    fminnm  v16.4s, v16.4s, v21.4s
    fmul    v17.4s, v16.4s, v22.4s
    frintn  v17.4s, v17.4s
    fcvtzs  v18.4s, v17.4s
    fmls    v16.4s, v17.4s, v23.4s
    fmls    v16.4s, v17.4s, v24.4s
    mov     v19.16b, v26.16b
    fmla    v19.4s, v16.4s, v25.4s
    mov     v17.16b, v27.16b
    fmla    v17.4s, v19.4s, v16.4s
    mov     v19.16b, v28.16b
    fmla    v19.4s, v17.4s, v16.4s
    mov     v17.16b, v29.16b
    fmla    v17.4s, v19.4s, v16.4s
    mov     v19.16b, v30.16b
    fmla    v19.4s, v17.4s, v16.4s
    mov     v17.16b, v30.16b
    fmla    v17.4s, v19.4s, v16.4s
    add     v18.4s, v18.4s, v31.4s
    shl     v18.4s, v18.4s, #23
    fmul    v17.4s, v17.4s, v18.4s          /* exp(-g) */
    fadd    v17.4s, v17.4s, v30.4s          /* 1 + exp(-g) */
    fmul    \v_out\().4s, \v_g\().4s, \v_u\().4s
    fdiv    \v_out\().4s, \v_out\().4s, v17.4s
    fneg    v16.4s, \v_g\().4s
    fcmge   v16.4s, v16.4s, v21.4s          /* flush g <= -88.376f (incl. -Inf) -> 0 */
    bic     \v_out\().16b, \v_out\().16b, v16.16b
.endm

/* ============================================================================
 * PART 1: BASELINE ARMv8.0 NEON KERNELS
 * ============================================================================ */

/* ----------------------------------------------------------------------------
 * 1.1 vec_dot_f32 (4-way unrolled = 16 floats/iter)
 *     void asmie_vec_dot_f32_a64_neon(float *out, const float *w,
 *                                     const float *x, size_t n)
 *     x0=out, x1=w, x2=x, x3=n
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f32_a64_neon
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

    cmp     x3, #16
    b.lo    ASMIE_L(vdf32_4)
ASMIE_ALIGN_LOOP
ASMIE_L(vdf32_16):
    ASMIE_A64_PREFETCH_STRM x1, 256
    ldp     q4,  q5,  [x1], #32
    ldp     q6,  q7,  [x1], #32
    ldp     q16, q17, [x2], #32
    ldp     q18, q19, [x2], #32
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v17.4s
    fmla    v2.4s, v6.4s, v18.4s
    fmla    v3.4s, v7.4s, v19.4s
    sub     x3, x3, #16
    cmp     x3, #16
    b.hs    ASMIE_L(vdf32_16)

    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s

ASMIE_L(vdf32_4):
    cmp     x3, #4
    b.lo    ASMIE_L(vdf32_1)
ASMIE_L(vdf32_4_loop):
    ldr     q4,  [x1], #16
    ldr     q16, [x2], #16
    fmla    v0.4s, v4.4s, v16.4s
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(vdf32_4_loop)

ASMIE_L(vdf32_1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x3, ASMIE_L(vdf32_store)
ASMIE_L(vdf32_1_loop):
    ldr     s4,  [x1], #4
    ldr     s16, [x2], #4
    fmadd   s0, s4, s16, s0
    subs    x3, x3, #1
    b.ne    ASMIE_L(vdf32_1_loop)

ASMIE_L(vdf32_store):
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_f32_a64_neon

/* ----------------------------------------------------------------------------
 * 1.2 gemv_f32 (4-row unrolled with prfm pldl1strm, 2 accs/row)
 *     void asmie_gemv_f32_a64_neon(float *y, const float *w, const float *x,
 *                                  size_t m, size_t k)
 *     x0=y, x1=w, x2=x, x3=m, x4=k
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_f32_a64_neon
    cbz     x3, ASMIE_L(gf32_exit)
    lsl     x5, x4, #2                      /* row_bytes = k * 4 */

    cmp     x3, #4
    b.lo    ASMIE_L(gf32_row1)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_row4):
    mov     x6, x1                          /* w0 */
    add     x7, x6, x5                      /* w1 */
    add     x9, x7, x5                      /* w2 */
    add     x10, x9, x5                     /* w3 */
    add     x1, x10, x5                     /* next 4-row base */
    mov     x11, x2                         /* x ptr */
    mov     x12, x4                         /* rem k */

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0

    cmp     x12, #8
    b.lo    ASMIE_L(gf32_r4_k4)
ASMIE_ALIGN_LOOP
ASMIE_L(gf32_r4_k8):
    ASMIE_A64_PREFETCH_STRM x6,  256
    ASMIE_A64_PREFETCH_STRM x7,  256
    ASMIE_A64_PREFETCH_STRM x9,  256
    ASMIE_A64_PREFETCH_STRM x10, 256
    ldp     q16, q17, [x11], #32            /* x[0..7] loaded ONCE! */
    ldp     q18, q19, [x6],  #32
    fmla    v0.4s, v16.4s, v18.4s
    fmla    v4.4s, v17.4s, v19.4s
    ldp     q20, q21, [x7],  #32
    fmla    v1.4s, v16.4s, v20.4s
    fmla    v5.4s, v17.4s, v21.4s
    ldp     q22, q23, [x9],  #32
    fmla    v2.4s, v16.4s, v22.4s
    fmla    v6.4s, v17.4s, v23.4s
    ldp     q24, q25, [x10], #32
    fmla    v3.4s, v16.4s, v24.4s
    fmla    v7.4s, v17.4s, v25.4s
    sub     x12, x12, #8
    cmp     x12, #8
    b.hs    ASMIE_L(gf32_r4_k8)

    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s

ASMIE_L(gf32_r4_k4):
    cmp     x12, #4
    b.lo    ASMIE_L(gf32_r4_red)
    ldr     q16, [x11], #16
    ldr     q18, [x6],  #16
    ldr     q20, [x7],  #16
    ldr     q22, [x9],  #16
    ldr     q24, [x10], #16
    fmla    v0.4s, v16.4s, v18.4s
    fmla    v1.4s, v16.4s, v20.4s
    fmla    v2.4s, v16.4s, v22.4s
    fmla    v3.4s, v16.4s, v24.4s
    sub     x12, x12, #4

ASMIE_L(gf32_r4_red):
    /* Horizontal reduce 4 rows -> single v0.4s = [sum0, sum1, sum2, sum3] */
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v0.4s, v0.4s, v2.4s

    cbz     x12, ASMIE_L(gf32_r4_store)
ASMIE_L(gf32_r4_k1):
    ldr     s16, [x11], #4
    ldr     s18, [x6],  #4
    ldr     s20, [x7],  #4
    ldr     s22, [x9],  #4
    ldr     s24, [x10], #4
    ins     v18.s[1], v20.s[0]
    ins     v18.s[2], v22.s[0]
    ins     v18.s[3], v24.s[0]
    fmla    v0.4s, v18.4s, v16.s[0]
    subs    x12, x12, #1
    b.ne    ASMIE_L(gf32_r4_k1)

ASMIE_L(gf32_r4_store):
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(gf32_row4)

ASMIE_L(gf32_row1):
    cbz     x3, ASMIE_L(gf32_exit)
ASMIE_ALIGN_LOOP
ASMIE_L(gf32_row1_loop):
    mov     x6, x1
    add     x1, x1, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
    movi    v1.4s, #0
    cmp     x12, #8
    b.lo    ASMIE_L(gf32_r1_k4)
ASMIE_L(gf32_r1_k8):
    ldp     q16, q17, [x11], #32
    ldp     q18, q19, [x6],  #32
    fmla    v0.4s, v16.4s, v18.4s
    fmla    v1.4s, v17.4s, v19.4s
    sub     x12, x12, #8
    cmp     x12, #8
    b.hs    ASMIE_L(gf32_r1_k8)
    fadd    v0.4s, v0.4s, v1.4s
ASMIE_L(gf32_r1_k4):
    cmp     x12, #4
    b.lo    ASMIE_L(gf32_r1_k1)
    ldr     q16, [x11], #16
    ldr     q18, [x6],  #16
    fmla    v0.4s, v16.4s, v18.4s
    sub     x12, x12, #4
ASMIE_L(gf32_r1_k1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x12, ASMIE_L(gf32_r1_st)
ASMIE_L(gf32_r1_k1_loop):
    ldr     s16, [x11], #4
    ldr     s18, [x6],  #4
    fmadd   s0, s16, s18, s0
    subs    x12, x12, #1
    b.ne    ASMIE_L(gf32_r1_k1_loop)
ASMIE_L(gf32_r1_st):
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gf32_row1_loop)

ASMIE_L(gf32_exit):
    ret
ASMIE_FUNC_END asmie_gemv_f32_a64_neon

/* ----------------------------------------------------------------------------
 * 1.3 vec_dot_f16 (Baseline ARMv8.0 fcvtl/fcvtl2 -> FP32 FMA)
 *     void asmie_vec_dot_f16_a64_neon(float *out, const asmie_f16_t *w,
 *                                     const float *x, size_t n)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f16_a64_neon
    movi    v0.4s, #0
    movi    v1.4s, #0

    cmp     x3, #8
    b.lo    ASMIE_L(vdf16_4)
ASMIE_ALIGN_LOOP
ASMIE_L(vdf16_8):
    ldr     q4, [x1], #16                   /* 8 x f16 */
    ldp     q16, q17, [x2], #32             /* 8 x f32 */
    fcvtl   v5.4s, v4.4h
    fcvtl2  v6.4s, v4.8h
    fmla    v0.4s, v5.4s, v16.4s
    fmla    v1.4s, v6.4s, v17.4s
    sub     x3, x3, #8
    cmp     x3, #8
    b.hs    ASMIE_L(vdf16_8)
    fadd    v0.4s, v0.4s, v1.4s

ASMIE_L(vdf16_4):
    cmp     x3, #4
    b.lo    ASMIE_L(vdf16_1)
    ldr     d4, [x1], #8
    ldr     q16, [x2], #16
    fcvtl   v5.4s, v4.4h
    fmla    v0.4s, v5.4s, v16.4s
    sub     x3, x3, #4

ASMIE_L(vdf16_1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x3, ASMIE_L(vdf16_st)
ASMIE_L(vdf16_1_loop):
    ldr     h4, [x1], #2
    fcvt    s4, h4
    ldr     s16, [x2], #4
    fmadd   s0, s4, s16, s0
    subs    x3, x3, #1
    b.ne    ASMIE_L(vdf16_1_loop)

ASMIE_L(vdf16_st):
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_f16_a64_neon

/* ----------------------------------------------------------------------------
 * 1.4 gemv_f16 (4-row unrolled, fcvtl/fcvtl2 + FP32 FMA + prfm pldl1strm)
 *     void asmie_gemv_f16_a64_neon(float *y, const asmie_f16_t *w,
 *                                  const float *x, size_t m, size_t k)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_f16_a64_neon
    cbz     x3, ASMIE_L(gf16_exit)
    lsl     x5, x4, #1                      /* row_bytes = k * 2 */

    cmp     x3, #4
    b.lo    ASMIE_L(gf16_row1)
ASMIE_ALIGN_LOOP
ASMIE_L(gf16_row4):
    mov     x6, x1
    add     x7, x6, x5
    add     x9, x7, x5
    add     x10, x9, x5
    add     x1, x10, x5
    mov     x11, x2
    mov     x12, x4

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0

    cmp     x12, #8
    b.lo    ASMIE_L(gf16_r4_red)
ASMIE_ALIGN_LOOP
ASMIE_L(gf16_r4_k8):
    ASMIE_A64_PREFETCH_STRM x6,  128
    ASMIE_A64_PREFETCH_STRM x7,  128
    ASMIE_A64_PREFETCH_STRM x9,  128
    ASMIE_A64_PREFETCH_STRM x10, 128
    ldp     q16, q17, [x11], #32            /* x[0..7] loaded ONCE */

    ldr     q18, [x6], #16
    fcvtl   v19.4s, v18.4h
    fcvtl2  v20.4s, v18.8h
    fmla    v0.4s, v16.4s, v19.4s
    fmla    v4.4s, v17.4s, v20.4s

    ldr     q21, [x7], #16
    fcvtl   v22.4s, v21.4h
    fcvtl2  v23.4s, v21.8h
    fmla    v1.4s, v16.4s, v22.4s
    fmla    v5.4s, v17.4s, v23.4s

    ldr     q24, [x9], #16
    fcvtl   v25.4s, v24.4h
    fcvtl2  v26.4s, v24.8h
    fmla    v2.4s, v16.4s, v25.4s
    fmla    v6.4s, v17.4s, v26.4s

    ldr     q27, [x10], #16
    fcvtl   v28.4s, v27.4h
    fcvtl2  v29.4s, v27.8h
    fmla    v3.4s, v16.4s, v28.4s
    fmla    v7.4s, v17.4s, v29.4s

    sub     x12, x12, #8
    cmp     x12, #8
    b.hs    ASMIE_L(gf16_r4_k8)

    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s

ASMIE_L(gf16_r4_red):
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v0.4s, v0.4s, v2.4s

    cbz     x12, ASMIE_L(gf16_r4_st)
ASMIE_L(gf16_r4_k1):
    ldr     s16, [x11], #4
    ldr     h18, [x6],  #2
    fcvt    s18, h18
    ldr     h20, [x7],  #2
    fcvt    s20, h20
    ldr     h22, [x9],  #2
    fcvt    s22, h22
    ldr     h24, [x10], #2
    fcvt    s24, h24
    ins     v18.s[1], v20.s[0]
    ins     v18.s[2], v22.s[0]
    ins     v18.s[3], v24.s[0]
    fmla    v0.4s, v18.4s, v16.s[0]
    subs    x12, x12, #1
    b.ne    ASMIE_L(gf16_r4_k1)

ASMIE_L(gf16_r4_st):
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(gf16_row4)

ASMIE_L(gf16_row1):
    cbz     x3, ASMIE_L(gf16_exit)
ASMIE_L(gf16_row1_loop):
    mov     x6, x1
    add     x1, x1, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
    movi    v1.4s, #0
    cmp     x12, #8
    b.lo    ASMIE_L(gf16_r1_k1)
ASMIE_L(gf16_r1_k8):
    ldr     q18, [x6], #16
    ldp     q16, q17, [x11], #32
    fcvtl   v19.4s, v18.4h
    fcvtl2  v20.4s, v18.8h
    fmla    v0.4s, v16.4s, v19.4s
    fmla    v1.4s, v17.4s, v20.4s
    sub     x12, x12, #8
    cmp     x12, #8
    b.hs    ASMIE_L(gf16_r1_k8)
    fadd    v0.4s, v0.4s, v1.4s
ASMIE_L(gf16_r1_k1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x12, ASMIE_L(gf16_r1_st)
ASMIE_L(gf16_r1_k1_loop):
    ldr     h18, [x6], #2
    fcvt    s18, h18
    ldr     s16, [x11], #4
    fmadd   s0, s18, s16, s0
    subs    x12, x12, #1
    b.ne    ASMIE_L(gf16_r1_k1_loop)
ASMIE_L(gf16_r1_st):
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gf16_row1_loop)

ASMIE_L(gf16_exit):
    ret
ASMIE_FUNC_END asmie_gemv_f16_a64_neon

/* ----------------------------------------------------------------------------
 * 1.5 vec_dot_bf16 & gemv_bf16 (1-instruction shll/shll2 #16 BF16->F32!)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_bf16_a64_neon
    movi    v0.4s, #0
    movi    v1.4s, #0

    cmp     x3, #8
    b.lo    ASMIE_L(vdbf_1)
ASMIE_ALIGN_LOOP
ASMIE_L(vdbf_8):
    ldr     q4, [x1], #16                   /* 8 x bf16 */
    ldp     q16, q17, [x2], #32             /* 8 x f32 */
    shll    v5.4s, v4.4h, #16               /* lo 4 bf16 -> f32 */
    shll2   v6.4s, v4.8h, #16               /* hi 4 bf16 -> f32 */
    fmla    v0.4s, v5.4s, v16.4s
    fmla    v1.4s, v6.4s, v17.4s
    sub     x3, x3, #8
    cmp     x3, #8
    b.hs    ASMIE_L(vdbf_8)
    fadd    v0.4s, v0.4s, v1.4s

ASMIE_L(vdbf_1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x3, ASMIE_L(vdbf_st)
ASMIE_L(vdbf_1_loop):
    ldrh    w9, [x1], #2
    lsl     w9, w9, #16
    fmov    s4, w9
    ldr     s16, [x2], #4
    fmadd   s0, s4, s16, s0
    subs    x3, x3, #1
    b.ne    ASMIE_L(vdbf_1_loop)

ASMIE_L(vdbf_st):
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_bf16_a64_neon

ASMIE_FUNC_HIDDEN asmie_gemv_bf16_a64_neon
    cbz     x3, ASMIE_L(gbf_exit)
    lsl     x5, x4, #1
ASMIE_ALIGN_LOOP
ASMIE_L(gbf_row):
    mov     x6, x1
    add     x1, x1, x5
    mov     x7, x2
    mov     x9, x4
    movi    v0.4s, #0
    movi    v1.4s, #0
    cmp     x9, #8
    b.lo    ASMIE_L(gbf_k1)
ASMIE_L(gbf_k8):
    ldr     q4, [x6], #16
    ldp     q16, q17, [x7], #32
    shll    v5.4s, v4.4h, #16
    shll2   v6.4s, v4.8h, #16
    fmla    v0.4s, v5.4s, v16.4s
    fmla    v1.4s, v6.4s, v17.4s
    sub     x9, x9, #8
    cmp     x9, #8
    b.hs    ASMIE_L(gbf_k8)
    fadd    v0.4s, v0.4s, v1.4s
ASMIE_L(gbf_k1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x9, ASMIE_L(gbf_st)
ASMIE_L(gbf_k1_loop):
    ldrh    w10, [x6], #2
    lsl     w10, w10, #16
    fmov    s4, w10
    ldr     s16, [x7], #4
    fmadd   s0, s4, s16, s0
    subs    x9, x9, #1
    b.ne    ASMIE_L(gbf_k1_loop)
ASMIE_L(gbf_st):
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gbf_row)
ASMIE_L(gbf_exit):
    ret
ASMIE_FUNC_END asmie_gemv_bf16_a64_neon

/* ----------------------------------------------------------------------------
 * 1.6 vec_dot_q8_0_q8_0 & gemv_q8_0_q8_0 (Baseline ARMv8.0 smull/smlal2)
 *     34B/block, QK=32. Max pairwise s16 sum = 2*128*127 = 32512 < 32767.
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_a64_neon
    lsr     x3, x3, #5                      /* nb = n / 32 */
    movi    v0.4s, #0
    cbz     x3, ASMIE_L(vdq8n_st)
ASMIE_ALIGN_LOOP
ASMIE_L(vdq8n_loop):
    ldr     h4, [x1], #2
    fcvt    s4, h4
    ldp     q16, q17, [x1], #32             /* w.qs */
    ldr     h5, [x2], #2
    fcvt    s5, h5
    ldp     q18, q19, [x2], #32             /* x.qs */
    fmul    s4, s4, s5                      /* d_w * d_x */

    smull   v20.8h, v16.8b,  v18.8b
    smlal2  v20.8h, v16.16b, v18.16b        /* 8 x s16 (<= 32512, exact!) */
    smull   v21.8h, v17.8b,  v19.8b
    smlal2  v21.8h, v17.16b, v19.16b
    saddlp  v22.4s, v20.8h
    sadalp  v22.4s, v21.8h                  /* 4 x s32 exact */
    scvtf   v22.4s, v22.4s
    fmla    v0.4s, v22.4s, v4.s[0]

    subs    x3, x3, #1
    b.ne    ASMIE_L(vdq8n_loop)

ASMIE_L(vdq8n_st):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_q8_0_q8_0_a64_neon

ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_q8_0_a64_neon
    cbz     x3, ASMIE_L(gq8n_exit)
    lsr     x4, x4, #5                      /* nb = k / 32 */
    mov     x5, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x5, x4, x5                      /* row_bytes = nb * 34 */

    cmp     x3, #4
    b.lo    ASMIE_L(gq8n_row1)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8n_row4):
    mov     x6, x1
    add     x7, x6, x5
    add     x9, x7, x5
    add     x10, x9, x5
    add     x1, x10, x5
    mov     x11, x2
    mov     x12, x4

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    cbz     x12, ASMIE_L(gq8n_r4_st)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8n_r4_blk):
    ASMIE_A64_PREFETCH_STRM x6,  136
    ASMIE_A64_PREFETCH_STRM x7,  136
    ASMIE_A64_PREFETCH_STRM x9,  136
    ASMIE_A64_PREFETCH_STRM x10, 136

    ldr     h4, [x11], #2
    fcvt    s4, h4                          /* d_x */
    ldp     q5, q6, [x11], #32              /* x.qs loaded ONCE! */

    /* Row 0 */
    ldr     h7, [x6], #2
    fcvt    s7, h7
    ldp     q16, q17, [x6], #32
    fmul    s7, s7, s4
    smull   v18.8h, v16.8b,  v5.8b
    smlal2  v18.8h, v16.16b, v5.16b
    smull   v19.8h, v17.8b,  v6.8b
    smlal2  v19.8h, v17.16b, v6.16b
    saddlp  v20.4s, v18.8h
    sadalp  v20.4s, v19.8h
    scvtf   v20.4s, v20.4s
    fmla    v0.4s, v20.4s, v7.s[0]

    /* Row 1 */
    ldr     h7, [x7], #2
    fcvt    s7, h7
    ldp     q16, q17, [x7], #32
    fmul    s7, s7, s4
    smull   v18.8h, v16.8b,  v5.8b
    smlal2  v18.8h, v16.16b, v5.16b
    smull   v19.8h, v17.8b,  v6.8b
    smlal2  v19.8h, v17.16b, v6.16b
    saddlp  v20.4s, v18.8h
    sadalp  v20.4s, v19.8h
    scvtf   v20.4s, v20.4s
    fmla    v1.4s, v20.4s, v7.s[0]

    /* Row 2 */
    ldr     h7, [x9], #2
    fcvt    s7, h7
    ldp     q16, q17, [x9], #32
    fmul    s7, s7, s4
    smull   v18.8h, v16.8b,  v5.8b
    smlal2  v18.8h, v16.16b, v5.16b
    smull   v19.8h, v17.8b,  v6.8b
    smlal2  v19.8h, v17.16b, v6.16b
    saddlp  v20.4s, v18.8h
    sadalp  v20.4s, v19.8h
    scvtf   v20.4s, v20.4s
    fmla    v2.4s, v20.4s, v7.s[0]

    /* Row 3 */
    ldr     h7, [x10], #2
    fcvt    s7, h7
    ldp     q16, q17, [x10], #32
    fmul    s7, s7, s4
    smull   v18.8h, v16.8b,  v5.8b
    smlal2  v18.8h, v16.16b, v5.16b
    smull   v19.8h, v17.8b,  v6.8b
    smlal2  v19.8h, v17.16b, v6.16b
    saddlp  v20.4s, v18.8h
    sadalp  v20.4s, v19.8h
    scvtf   v20.4s, v20.4s
    fmla    v3.4s, v20.4s, v7.s[0]

    subs    x12, x12, #1
    b.ne    ASMIE_L(gq8n_r4_blk)

ASMIE_L(gq8n_r4_st):
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v0.4s, v0.4s, v2.4s
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(gq8n_row4)

ASMIE_L(gq8n_row1):
    cbz     x3, ASMIE_L(gq8n_exit)
ASMIE_L(gq8n_row1_loop):
    mov     x6, x1
    add     x1, x1, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
    cbz     x12, ASMIE_L(gq8n_r1_st)
ASMIE_L(gq8n_r1_blk):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32
    ldr     h7, [x6], #2
    fcvt    s7, h7
    ldp     q16, q17, [x6], #32
    fmul    s7, s7, s4
    smull   v18.8h, v16.8b,  v5.8b
    smlal2  v18.8h, v16.16b, v5.16b
    smull   v19.8h, v17.8b,  v6.8b
    smlal2  v19.8h, v17.16b, v6.16b
    saddlp  v20.4s, v18.8h
    sadalp  v20.4s, v19.8h
    scvtf   v20.4s, v20.4s
    fmla    v0.4s, v20.4s, v7.s[0]
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq8n_r1_blk)
ASMIE_L(gq8n_r1_st):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq8n_row1_loop)

ASMIE_L(gq8n_exit):
    ret
ASMIE_FUNC_END asmie_gemv_q8_0_q8_0_a64_neon

/* ----------------------------------------------------------------------------
 * 1.7 vec_dot_q4_0_q8_0 & gemv_q4_0_q8_0 (Baseline ARMv8.0 smull + 3*smlal)
 *     18B/block, QK=32. Max 4*8*127 = 4064 << 32767 (single s16 acc!).
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_0_q8_0_a64_neon
    lsr     x3, x3, #5
    movi    v0.4s, #0
    cbz     x3, ASMIE_L(vdq4n_st)
    movi    v28.16b, #0x0f
    movi    v29.16b, #8
ASMIE_ALIGN_LOOP
ASMIE_L(vdq4n_loop):
    ldr     h4, [x1], #2
    fcvt    s4, h4
    ldr     q16, [x1], #16                  /* 16B packed nibbles */
    ldr     h5, [x2], #2
    fcvt    s5, h5
    ldp     q18, q19, [x2], #32             /* x.qs[0..31] */
    fmul    s4, s4, s5

    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b       /* lo signed [-8..+7] */
    sub     v16.16b, v16.16b, v29.16b       /* hi signed [-8..+7] */

    smull   v20.8h, v17.8b,  v18.8b
    smlal2  v20.8h, v17.16b, v18.16b
    smlal   v20.8h, v16.8b,  v19.8b
    smlal2  v20.8h, v16.16b, v19.16b        /* <= 4064, zero overflow! */
    saddlp  v21.4s, v20.8h
    scvtf   v21.4s, v21.4s
    fmla    v0.4s, v21.4s, v4.s[0]

    subs    x3, x3, #1
    b.ne    ASMIE_L(vdq4n_loop)

ASMIE_L(vdq4n_st):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_q4_0_q8_0_a64_neon

ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_q8_0_a64_neon
    cbz     x3, ASMIE_L(gq4n_exit)
    lsr     x4, x4, #5
    mov     x5, #ASMIE_SIZEOF_BLOCK_Q4_0
    mul     x5, x4, x5                      /* row_bytes = nb * 18 */
    movi    v28.16b, #0x0f
    movi    v29.16b, #8

    cmp     x3, #4
    b.lo    ASMIE_L(gq4n_row1)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4n_row4):
    mov     x6, x1
    add     x7, x6, x5
    add     x9, x7, x5
    add     x10, x9, x5
    add     x1, x10, x5
    mov     x11, x2
    mov     x12, x4

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    cbz     x12, ASMIE_L(gq4n_r4_st)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4n_r4_blk):
    ASMIE_A64_PREFETCH_STRM x6,  144
    ASMIE_A64_PREFETCH_STRM x7,  144
    ASMIE_A64_PREFETCH_STRM x9,  144
    ASMIE_A64_PREFETCH_STRM x10, 144

    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32

    /* Row 0 */
    ldr     h7, [x6], #2
    fcvt    s7, h7
    ldr     q16, [x6], #16
    fmul    s7, s7, s4
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    smull   v18.8h, v17.8b,  v5.8b
    smlal2  v18.8h, v17.16b, v5.16b
    smlal   v18.8h, v16.8b,  v6.8b
    smlal2  v18.8h, v16.16b, v6.16b
    saddlp  v19.4s, v18.8h
    scvtf   v19.4s, v19.4s
    fmla    v0.4s, v19.4s, v7.s[0]

    /* Row 1 */
    ldr     h7, [x7], #2
    fcvt    s7, h7
    ldr     q16, [x7], #16
    fmul    s7, s7, s4
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    smull   v18.8h, v17.8b,  v5.8b
    smlal2  v18.8h, v17.16b, v5.16b
    smlal   v18.8h, v16.8b,  v6.8b
    smlal2  v18.8h, v16.16b, v6.16b
    saddlp  v19.4s, v18.8h
    scvtf   v19.4s, v19.4s
    fmla    v1.4s, v19.4s, v7.s[0]

    /* Row 2 */
    ldr     h7, [x9], #2
    fcvt    s7, h7
    ldr     q16, [x9], #16
    fmul    s7, s7, s4
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    smull   v18.8h, v17.8b,  v5.8b
    smlal2  v18.8h, v17.16b, v5.16b
    smlal   v18.8h, v16.8b,  v6.8b
    smlal2  v18.8h, v16.16b, v6.16b
    saddlp  v19.4s, v18.8h
    scvtf   v19.4s, v19.4s
    fmla    v2.4s, v19.4s, v7.s[0]

    /* Row 3 */
    ldr     h7, [x10], #2
    fcvt    s7, h7
    ldr     q16, [x10], #16
    fmul    s7, s7, s4
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    smull   v18.8h, v17.8b,  v5.8b
    smlal2  v18.8h, v17.16b, v5.16b
    smlal   v18.8h, v16.8b,  v6.8b
    smlal2  v18.8h, v16.16b, v6.16b
    saddlp  v19.4s, v18.8h
    scvtf   v19.4s, v19.4s
    fmla    v3.4s, v19.4s, v7.s[0]

    subs    x12, x12, #1
    b.ne    ASMIE_L(gq4n_r4_blk)

ASMIE_L(gq4n_r4_st):
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v0.4s, v0.4s, v2.4s
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(gq4n_row4)

ASMIE_L(gq4n_row1):
    cbz     x3, ASMIE_L(gq4n_exit)
ASMIE_L(gq4n_row1_loop):
    mov     x6, x1
    add     x1, x1, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
    cbz     x12, ASMIE_L(gq4n_r1_st)
ASMIE_L(gq4n_r1_blk):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32
    ldr     h7, [x6], #2
    fcvt    s7, h7
    ldr     q16, [x6], #16
    fmul    s7, s7, s4
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    smull   v18.8h, v17.8b,  v5.8b
    smlal2  v18.8h, v17.16b, v5.16b
    smlal   v18.8h, v16.8b,  v6.8b
    smlal2  v18.8h, v16.16b, v6.16b
    saddlp  v19.4s, v18.8h
    scvtf   v19.4s, v19.4s
    fmla    v0.4s, v19.4s, v7.s[0]
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq4n_r1_blk)
ASMIE_L(gq4n_r1_st):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4n_row1_loop)

ASMIE_L(gq4n_exit):
    ret
ASMIE_FUNC_END asmie_gemv_q4_0_q8_0_a64_neon

/* ----------------------------------------------------------------------------
 * 1.8 vec_dot_q4_k_q8_0 & gemv_q4_k_q8_0 (Baseline ARMv8.0 NEON, 144B/block)
 *     Exact GGML Q4_K super-block (256 elems = 8 sub-blocks of 32 x Q8_0).
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_k_q8_0_a64_neon
    lsr     x3, x3, #8                      /* nb = n / 256 */
    fmov    s0, wzr
    cbz     x3, ASMIE_L(vdq4kn_st)
    movi    v28.16b, #0x0f

ASMIE_ALIGN_LOOP
ASMIE_L(vdq4kn_blk):
    ldr     h1, [x1, #ASMIE_OFF_Q4_K_D]
    fcvt    s1, h1                          /* s1 = d_w */
    ldr     h2, [x1, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s2, h2                          /* s2 = dmin_w */
    add     x4, x1, #ASMIE_OFF_Q4_K_SCALES  /* scales[12] */
    add     x5, x1, #ASMIE_OFF_Q4_K_QS      /* qs[128] */
    add     x1, x1, #ASMIE_SIZEOF_BLOCK_Q4_K

    mov     x6, #0                          /* j = 0, 2, 4, 6 */
ASMIE_ALIGN_LOOP
ASMIE_L(vdq4kn_chunk):
    /* Load 32 bytes of qs -> lo nibbles (sub-block j) & hi nibbles (sub-block j+1) */
    ldp     q16, q17, [x5], #32
    and     v18.16b, v16.16b, v28.16b       /* sub-block j   [0..15] */
    and     v19.16b, v17.16b, v28.16b       /* sub-block j   [16..31] */
    ushr    v20.16b, v16.16b, #4            /* sub-block j+1 [0..15] */
    ushr    v21.16b, v17.16b, #4            /* sub-block j+1 [16..31] */

    /* ---- Sub-block j (even) ---- */
    cmp     x6, #4
    b.hs    ASMIE_L(vdq4kn_sc_hi0)
    ldrb    w7, [x4, x6]
    and     w9, w7, #63                     /* sc */
    add     x10, x6, #4
    ldrb    w11, [x4, x10]
    and     w10, w11, #63                   /* mn */
    b       ASMIE_L(vdq4kn_sb0)
ASMIE_L(vdq4kn_sc_hi0):
    add     x10, x6, #4
    ldrb    w7, [x4, x10]                   /* scales[j+4] */
    sub     x11, x6, #4
    ldrb    w12, [x4, x11]                  /* scales[j-4] */
    and     w9, w7, #15
    lsr     w12, w12, #6
    orr     w9, w9, w12, lsl #4             /* sc */
    ldrb    w13, [x4, x6]                   /* scales[j] */
    lsr     w10, w7, #4
    lsr     w13, w13, #6
    orr     w10, w10, w13, lsl #4           /* mn */

ASMIE_L(vdq4kn_sb0):
    ldr     h3, [x2], #2
    fcvt    s3, h3                          /* d_x */
    ldp     q22, q23, [x2], #32             /* x.qs */
    smull   v24.8h, v18.8b,  v22.8b
    smlal2  v24.8h, v18.16b, v22.16b
    smlal   v24.8h, v19.8b,  v23.8b
    smlal2  v24.8h, v19.16b, v23.16b        /* <= 7620, exact! */
    saddlp  v24.4s, v24.8h
    addv    s24, v24.4s
    scvtf   s24, s24                        /* float(dot_q_x) */
    saddlp  v25.8h, v22.16b
    sadalp  v25.8h, v23.16b
    saddlv  s25, v25.8h
    scvtf   s25, s25                        /* float(sum_x) */
    ucvtf   s26, w9                         /* sc */
    ucvtf   s27, w10                        /* mn */
    fmul    s26, s26, s1                    /* sc * d_w */
    fmul    s26, s26, s3                    /* sc * d_w * d_x */
    fmadd   s0, s26, s24, s0
    fmul    s27, s27, s2                    /* mn * dmin_w */
    fmul    s27, s27, s3                    /* mn * dmin_w * d_x */
    fmsub   s0, s27, s25, s0

    /* ---- Sub-block j+1 (odd) ---- */
    add     x14, x6, #1
    cmp     x14, #4
    b.hs    ASMIE_L(vdq4kn_sc_hi1)
    ldrb    w7, [x4, x14]
    and     w9, w7, #63
    add     x10, x14, #4
    ldrb    w11, [x4, x10]
    and     w10, w11, #63
    b       ASMIE_L(vdq4kn_sb1)
ASMIE_L(vdq4kn_sc_hi1):
    add     x10, x14, #4
    ldrb    w7, [x4, x10]
    sub     x11, x14, #4
    ldrb    w12, [x4, x11]
    and     w9, w7, #15
    lsr     w12, w12, #6
    orr     w9, w9, w12, lsl #4
    ldrb    w13, [x4, x14]
    lsr     w10, w7, #4
    lsr     w13, w13, #6
    orr     w10, w10, w13, lsl #4

ASMIE_L(vdq4kn_sb1):
    ldr     h3, [x2], #2
    fcvt    s3, h3
    ldp     q22, q23, [x2], #32
    smull   v24.8h, v20.8b,  v22.8b
    smlal2  v24.8h, v20.16b, v22.16b
    smlal   v24.8h, v21.8b,  v23.8b
    smlal2  v24.8h, v21.16b, v23.16b
    saddlp  v24.4s, v24.8h
    addv    s24, v24.4s
    scvtf   s24, s24
    saddlp  v25.8h, v22.16b
    sadalp  v25.8h, v23.16b
    saddlv  s25, v25.8h
    scvtf   s25, s25
    ucvtf   s26, w9
    ucvtf   s27, w10
    fmul    s26, s26, s1
    fmul    s26, s26, s3
    fmadd   s0, s26, s24, s0
    fmul    s27, s27, s2
    fmul    s27, s27, s3
    fmsub   s0, s27, s25, s0

    add     x6, x6, #2
    cmp     x6, #8
    b.lo    ASMIE_L(vdq4kn_chunk)

    subs    x3, x3, #1
    b.ne    ASMIE_L(vdq4kn_blk)

ASMIE_L(vdq4kn_st):
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_q4_k_q8_0_a64_neon

ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_q8_0_a64_neon
    ASMIE_A64_PROLOGUE 3, 0, 1, 0
    cbz     x3, ASMIE_L(gq4kn_exit)
    mov     x19, x0                         /* y */
    mov     x20, x1                         /* w */
    mov     x21, x2                         /* x */
    mov     x22, x3                         /* m */
    mov     x23, x4                         /* k */
    lsr     x24, x4, #8
    mov     x9, #ASMIE_SIZEOF_BLOCK_Q4_K
    mul     x24, x24, x9                    /* row_bytes */
ASMIE_ALIGN_LOOP
ASMIE_L(gq4kn_row):
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23
    bl      ASMIE_SYM(asmie_vec_dot_q4_k_q8_0_a64_neon)
    add     x19, x19, #4
    add     x20, x20, x24
    subs    x22, x22, #1
    b.ne    ASMIE_L(gq4kn_row)
ASMIE_L(gq4kn_exit):
    ASMIE_A64_EPILOGUE 3, 0, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_k_q8_0_a64_neon

/* ============================================================================
 * 1.9 NOVEL T-MAC TQ1_58 REGISTER-LUT KERNELS (ZERO MULTIPLIERS!)
 * ============================================================================ */

/*
 * void asmie_lut_build_tq1_58_a64_neon(void *lut_out, const float *x, size_t k)
 *   x0=lut_out (asmie_lut_block_tq1_58_t[k/128]), x1=x, x2=k
 */
ASMIE_FUNC_HIDDEN asmie_lut_build_tq1_58_a64_neon
    lsr     x3, x2, #7                      /* nb = k / 128 */
    cbz     x3, ASMIE_L(lutb_done)

    ASMIE_A64_ADR x4, ASMIE_L(tq_ca)
    ldp     q26, q27, [x4]                  /* v26 = c_a, v27 = c_b */
    ldr     s28, [x4, #32]                  /* s28 = 63.0f */
    movi    v29.4s, #63                     /* +63 */
    mvni    v30.4s, #62                     /* ~62 = -63 */
    movi    v31.4s, #0                      /* zero */

ASMIE_ALIGN_LOOP
ASMIE_L(lutb_blk):
    /* Pass 1: absmax & sum_x over 128 floats (8 iterations x 16 floats) */
    mov     x5, x1
    mov     x6, #8
    movi    v0.4s, #0                       /* absmax */
    movi    v1.4s, #0                       /* absmax */
    movi    v2.4s, #0                       /* sum_x */
    movi    v3.4s, #0                       /* sum_x */
ASMIE_ALIGN_LOOP
ASMIE_L(lutb_p1):
    ldp     q4, q5, [x5], #32
    ldp     q6, q7, [x5], #32
    fadd    v2.4s, v2.4s, v4.4s
    fadd    v3.4s, v3.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    fabs    v4.4s, v4.4s
    fabs    v5.4s, v5.4s
    fabs    v6.4s, v6.4s
    fabs    v7.4s, v7.4s
    fmaxnm  v0.4s, v0.4s, v4.4s
    fmaxnm  v1.4s, v1.4s, v5.4s
    fmaxnm  v0.4s, v0.4s, v6.4s
    fmaxnm  v1.4s, v1.4s, v7.4s
    subs    x6, x6, #1
    b.ne    ASMIE_L(lutb_p1)

    fmaxnm  v0.4s, v0.4s, v1.4s
    fmaxnmv s0, v0.4s                       /* absmax */
    fadd    v2.4s, v2.4s, v3.4s
    faddp   v2.4s, v2.4s, v2.4s
    faddp   s2, v2.2s                       /* sum_x */

    /* d = absmax / 63.0f, inv_d = (absmax > 0) ? (63.0f / absmax) : 0.0f */
    fdiv    s1, s0, s28
    str     s1, [x0, #ASMIE_OFF_TQ1_58_LUT_D]
    str     s2, [x0, #ASMIE_OFF_TQ1_58_LUT_SUM_X]
    /* Zero 24 bytes of _pad at +1032..+1055 */
    add     x7, x0, #1032
    stp     xzr, xzr, [x7]
    str     xzr, [x7, #16]

    fmov    s1, wzr
    fcmp    s0, #0.0
    b.eq    ASMIE_L(lutb_zero_id)
    fdiv    s1, s28, s0                     /* inv_d = 63.0f / absmax */
ASMIE_L(lutb_zero_id):
    dup     v1.4s, v1.s[0]

    /* Pass 2: Build 64 x 16B LUTs (16 iterations x 4 pairs = 8 floats/iter) */
    mov     x6, #16
ASMIE_ALIGN_LOOP
ASMIE_L(lutb_p2):
    ldp     q4, q5, [x1], #32               /* 8 floats = 4 pairs */
    fmul    v4.4s, v4.4s, v1.4s
    fmul    v5.4s, v5.4s, v1.4s
    fcvtns  v4.4s, v4.4s
    fcvtns  v5.4s, v5.4s
    smin    v4.4s, v4.4s, v29.4s
    smax    v4.4s, v4.4s, v30.4s
    smin    v5.4s, v5.4s, v29.4s
    smax    v5.4s, v5.4s, v30.4s
    sqxtn   v4.4h, v4.4s
    sqxtn2  v4.8h, v5.4s
    sqxtn   v4.8b, v4.8h                    /* [a0,b0, a1,b1, a2,b2, a3,b3] */

    /* Pair 0 */
    dup     v16.16b, v4.b[0]
    dup     v17.16b, v4.b[1]
    mul     v16.16b, v16.16b, v26.16b
    mla     v16.16b, v17.16b, v27.16b
    /* Pair 1 */
    dup     v18.16b, v4.b[2]
    dup     v19.16b, v4.b[3]
    mul     v18.16b, v18.16b, v26.16b
    mla     v18.16b, v19.16b, v27.16b
    /* Pair 2 */
    dup     v20.16b, v4.b[4]
    dup     v21.16b, v4.b[5]
    mul     v20.16b, v20.16b, v26.16b
    mla     v20.16b, v21.16b, v27.16b
    /* Pair 3 */
    dup     v22.16b, v4.b[6]
    dup     v23.16b, v4.b[7]
    mul     v22.16b, v22.16b, v26.16b
    mla     v22.16b, v23.16b, v27.16b

    stp     q16, q18, [x0], #32
    stp     q20, q22, [x0], #32
    subs    x6, x6, #1
    b.ne    ASMIE_L(lutb_p2)

    add     x0, x0, #32                     /* skip d(4)+sum_x(4)+pad(24) -> next 1056B blk */
    subs    x3, x3, #1
    b.ne    ASMIE_L(lutb_blk)

ASMIE_L(lutb_done):
    ret
ASMIE_FUNC_END asmie_lut_build_tq1_58_a64_neon

/*
 * void asmie_vec_dot_tq1_58_lut_a64_neon(float *out, const void *w_row,
 *                                        const void *lut, size_t n)
 *   Row-major asmie_block_tq1_58_t (34B) x asmie_lut_block_tq1_58_t (1056B)
 *   Zero multipliers in inner loop!
 */
ASMIE_FUNC_HIDDEN asmie_vec_dot_tq1_58_lut_a64_neon
    lsr     x3, x3, #7                      /* nb = n / 128 */
    fmov    s0, wzr
    cbz     x3, ASMIE_L(vdtq_st)

ASMIE_ALIGN_LOOP
ASMIE_L(vdtq_blk):
    ldr     h1, [x1], #2
    fcvt    s1, h1                          /* w.d */
    ldr     s2, [x2, #ASMIE_OFF_TQ1_58_LUT_D]
    fmul    s1, s1, s2                      /* w.d * lut.d */

    mov     x4, x2                          /* lut_lo = lut[0] */
    add     x5, x2, #512                    /* lut_hi = lut[32] */
    add     x2, x2, #ASMIE_SIZEOF_LUT_TQ1_58
    mov     w6, #0                          /* int32 acc */
    mov     w7, #32
ASMIE_ALIGN_LOOP
ASMIE_L(vdtq_inner):
    ldrb    w9,  [x1], #1
    and     w10, w9, #15                    /* pair j */
    lsr     w11, w9, #4                     /* pair j+32 */
    ldrsb   w12, [x4, x10]
    ldrsb   w13, [x5, x11]
    add     w6,  w6, w12
    add     w6,  w6, w13
    add     x4,  x4, #16
    add     x5,  x5, #16
    subs    w7,  w7, #1
    b.ne    ASMIE_L(vdtq_inner)

    scvtf   s3, w6
    fmadd   s0, s3, s1, s0
    subs    x3, x3, #1
    b.ne    ASMIE_L(vdtq_blk)

ASMIE_L(vdtq_st):
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_tq1_58_lut_a64_neon

/*
 * void asmie_gemv_tq1_58_lut_a64_neon(float *y, const void *w_tiles,
 *                                     const void *lut, size_t m, size_t k)
 *   x0=y, x1=w_tiles (asmie_tile_tq1_58_t), x2=lut, x3=m, x4=k
 *   Flagship 16-row T-MAC NEON microkernel: tbl + saddw/saddw2 (ZERO multiplies!)
 */
ASMIE_FUNC_HIDDEN asmie_gemv_tq1_58_lut_a64_neon
    cbz     x3, ASMIE_L(gtq_exit)
    lsr     x4, x4, #7                      /* nb = k / 128 */
    movi    v30.16b, #0x0f                  /* nibble mask */
    sub     sp, sp, #64                     /* 64B tail store buffer */

ASMIE_ALIGN_LOOP
ASMIE_L(gtq_tile_row):
    mov     x5, x2                          /* lut ptr */
    mov     x6, x4                          /* nb */
    movi    v0.4s, #0                       /* rows 0..3 */
    movi    v1.4s, #0                       /* rows 4..7 */
    movi    v2.4s, #0                       /* rows 8..11 */
    movi    v3.4s, #0                       /* rows 12..15 */
    cbz     x6, ASMIE_L(gtq_tile_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gtq_kblk):
    mov     x7, x1                          /* save tile base for tile.d[0..15] */
    add     x9, x1, #ASMIE_OFF_TQ1_58_TILE_QS /* qs[16][32] */
    add     x1, x1, #ASMIE_SIZEOF_TILE_TQ1_58 /* advance to next tile */
    ASMIE_A64_PREFETCH_STRM x1, 0

    movi    v4.8h, #0                       /* int16 acc rows 0..7 */
    movi    v5.8h, #0                       /* int16 acc rows 8..15 */
    mov     w10, #16                        /* 16 pair-groups (64 pairs = 128 cols) */

ASMIE_ALIGN_LOOP
ASMIE_L(gtq_g16):
    ldp     q6,  q7,  [x9], #32             /* q6:(4g,4g+2), q7:(4g+1,4g+3) */
    ldp     q16, q17, [x5], #32             /* lut[4g], lut[4g+1] */
    ldp     q18, q19, [x5], #32             /* lut[4g+2], lut[4g+3] */
    and     v20.16b, v6.16b, v30.16b
    ushr    v21.16b, v6.16b, #4
    and     v22.16b, v7.16b, v30.16b
    ushr    v23.16b, v7.16b, #4
    tbl     v20.16b, {v16.16b}, v20.16b     /* 16 signed i8 lookups (pair 4g) */
    tbl     v21.16b, {v18.16b}, v21.16b     /* 16 signed i8 lookups (pair 4g+2) */
    tbl     v22.16b, {v17.16b}, v22.16b     /* 16 signed i8 lookups (pair 4g+1) */
    tbl     v23.16b, {v19.16b}, v23.16b     /* 16 signed i8 lookups (pair 4g+3) */
    saddw   v4.8h,   v4.8h,  v20.8b
    saddw2  v5.8h,   v5.8h,  v20.16b
    saddw   v4.8h,   v4.8h,  v21.8b
    saddw2  v5.8h,   v5.8h,  v21.16b
    saddw   v4.8h,   v4.8h,  v22.8b
    saddw2  v5.8h,   v5.8h,  v22.16b
    saddw   v4.8h,   v4.8h,  v23.8b
    saddw2  v5.8h,   v5.8h,  v23.16b
    subs    w10, w10, #1
    b.ne    ASMIE_L(gtq_g16)

    /* x5 is now at +1024 (lut.d)! Read lut.d and advance +32 to next LUT block */
    ldr     s24, [x5]
    add     x5, x5, #32
    ldp     q25, q26, [x7]                  /* tile.d[0..7], tile.d[8..15] */

    fcvtl   v27.4s, v25.4h
    fcvtl2  v28.4s, v25.8h
    fmul    v27.4s, v27.4s, v24.s[0]
    fmul    v28.4s, v28.4s, v24.s[0]
    sxtl    v16.4s, v4.4h
    sxtl2   v17.4s, v4.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    fmla    v0.4s, v16.4s, v27.4s
    fmla    v1.4s, v17.4s, v28.4s

    fcvtl   v27.4s, v26.4h
    fcvtl2  v28.4s, v26.8h
    fmul    v27.4s, v27.4s, v24.s[0]
    fmul    v28.4s, v28.4s, v24.s[0]
    sxtl    v18.4s, v5.4h
    sxtl2   v19.4s, v5.8h
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmla    v2.4s, v18.4s, v27.4s
    fmla    v3.4s, v19.4s, v28.4s

    subs    x6, x6, #1
    b.ne    ASMIE_L(gtq_kblk)

ASMIE_L(gtq_tile_store):
    cmp     x3, #16
    b.lo    ASMIE_L(gtq_tail_store)
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    subs    x3, x3, #16
    b.ne    ASMIE_L(gtq_tile_row)
    b       ASMIE_L(gtq_done)

ASMIE_L(gtq_tail_store):
    stp     q0, q1, [sp]
    stp     q2, q3, [sp, #32]
    mov     x9, sp
ASMIE_L(gtq_tail_cp):
    ldr     w10, [x9], #4
    str     w10, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gtq_tail_cp)

ASMIE_L(gtq_done):
    add     sp, sp, #64
ASMIE_L(gtq_exit):
    ret
ASMIE_FUNC_END asmie_gemv_tq1_58_lut_a64_neon

/* ============================================================================
 * 1.10 FUSED GATE+UP SWIGLU KERNELS (Single L1 Load of Input x!)
 *      void fused_gate_up_swiglu_*(float *out, const void *w_gate,
 *                                  const void *w_up, const void *x,
 *                                  size_t m, size_t k)
 *      x0=out, x1=w_gate, x2=w_up, x3=x, x4=m, x5=k
 * ============================================================================ */

ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_f32_a64_neon
    cbz     x4, ASMIE_L(fguf32_exit)
    lsl     x6, x5, #2                      /* row_bytes */

    cmp     x4, #2
    b.lo    ASMIE_L(fguf32_r1)
ASMIE_ALIGN_LOOP
ASMIE_L(fguf32_r2):
    mov     x7,  x1                         /* wg0 */
    add     x9,  x7, x6                     /* wg1 */
    add     x1,  x9, x6
    mov     x10, x2                         /* wu0 */
    add     x11, x10, x6                    /* wu1 */
    add     x2,  x11, x6
    mov     x12, x3                         /* x ptr */
    mov     x13, x5                         /* rem k */

    movi    v0.4s, #0                       /* g0 */
    movi    v1.4s, #0                       /* g1 */
    movi    v2.4s, #0                       /* u0 */
    movi    v3.4s, #0                       /* u1 */

    cmp     x13, #4
    b.lo    ASMIE_L(fguf32_r2_red)
ASMIE_ALIGN_LOOP
ASMIE_L(fguf32_r2_k4):
    ldr     q4, [x12], #16                  /* x loaded ONCE for 4 weight rows! */
    ldr     q5, [x7],  #16
    ldr     q6, [x9],  #16
    ldr     q7, [x10], #16
    ldr     q16,[x11], #16
    fmla    v0.4s, v4.4s, v5.4s
    fmla    v1.4s, v4.4s, v6.4s
    fmla    v2.4s, v4.4s, v7.4s
    fmla    v3.4s, v4.4s, v16.4s
    sub     x13, x13, #4
    cmp     x13, #4
    b.hs    ASMIE_L(fguf32_r2_k4)

ASMIE_L(fguf32_r2_red):
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s             /* v0 = [g0, g1, ...] */
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v2.4s, v2.4s, v2.4s             /* v2 = [u0, u1, ...] */
    cbz     x13, ASMIE_L(fguf32_r2_act)
ASMIE_L(fguf32_r2_k1):
    ldr     s4, [x12], #4
    ldr     s5, [x7],  #4
    ldr     s6, [x9],  #4
    ldr     s7, [x10], #4
    ldr     s16,[x11], #4
    ins     v5.s[1], v6.s[0]
    ins     v7.s[1], v16.s[0]
    fmla    v0.2s, v5.2s, v4.s[0]
    fmla    v2.2s, v7.2s, v4.s[0]
    subs    x13, x13, #1
    b.ne    ASMIE_L(fguf32_r2_k1)

ASMIE_L(fguf32_r2_act):
    A64_INLINE_SWIGLU_4S v4, v0, v2, x14
    str     d4, [x0], #8
    sub     x4, x4, #2
    cmp     x4, #2
    b.hs    ASMIE_L(fguf32_r2)

ASMIE_L(fguf32_r1):
    cbz     x4, ASMIE_L(fguf32_exit)
    mov     x7,  x1
    mov     x10, x2
    mov     x12, x3
    mov     x13, x5
    movi    v0.4s, #0
    movi    v2.4s, #0
    cmp     x13, #4
    b.lo    ASMIE_L(fguf32_r1_k1)
ASMIE_L(fguf32_r1_k4):
    ldr     q4, [x12], #16
    ldr     q5, [x7],  #16
    ldr     q7, [x10], #16
    fmla    v0.4s, v4.4s, v5.4s
    fmla    v2.4s, v4.4s, v7.4s
    sub     x13, x13, #4
    cmp     x13, #4
    b.hs    ASMIE_L(fguf32_r1_k4)
ASMIE_L(fguf32_r1_k1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v2.4s, v2.4s, v2.4s
    faddp   s2, v2.2s
    cbz     x13, ASMIE_L(fguf32_r1_act)
ASMIE_L(fguf32_r1_k1_loop):
    ldr     s4, [x12], #4
    ldr     s5, [x7],  #4
    ldr     s7, [x10], #4
    fmadd   s0, s4, s5, s0
    fmadd   s2, s4, s7, s2
    subs    x13, x13, #1
    b.ne    ASMIE_L(fguf32_r1_k1_loop)
ASMIE_L(fguf32_r1_act):
    dup     v0.4s, v0.s[0]
    dup     v2.4s, v2.s[0]
    A64_INLINE_SWIGLU_4S v4, v0, v2, x14
    str     s4, [x0]
ASMIE_L(fguf32_exit):
    ret
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_f32_a64_neon

ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_q8_0_a64_neon
    cbz     x4, ASMIE_L(fguq8n_exit)
    lsr     x5, x5, #5                      /* nb = k / 32 */
    mov     x6, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x6, x5, x6                      /* row_bytes */

ASMIE_ALIGN_LOOP
ASMIE_L(fguq8n_row):
    mov     x7,  x1                         /* wg */
    add     x1,  x1, x6
    mov     x9,  x2                         /* wu */
    add     x2,  x2, x6
    mov     x10, x3                         /* x */
    mov     x11, x5                         /* nb */
    movi    v0.4s, #0                       /* g */
    movi    v1.4s, #0                       /* u */
    cbz     x11, ASMIE_L(fguq8n_act)
ASMIE_ALIGN_LOOP
ASMIE_L(fguq8n_blk):
    ldr     h4, [x10], #2
    fcvt    s4, h4
    ldp     q5, q6, [x10], #32              /* x.qs loaded ONCE! */

    ldr     h7, [x7], #2
    fcvt    s7, h7
    ldp     q16, q17, [x7], #32
    fmul    s7, s7, s4
    smull   v18.8h, v16.8b,  v5.8b
    smlal2  v18.8h, v16.16b, v5.16b
    smull   v19.8h, v17.8b,  v6.8b
    smlal2  v19.8h, v17.16b, v6.16b
    saddlp  v20.4s, v18.8h
    sadalp  v20.4s, v19.8h
    scvtf   v20.4s, v20.4s
    fmla    v0.4s, v20.4s, v7.s[0]

    ldr     h7, [x9], #2
    fcvt    s7, h7
    ldp     q16, q17, [x9], #32
    fmul    s7, s7, s4
    smull   v18.8h, v16.8b,  v5.8b
    smlal2  v18.8h, v16.16b, v5.16b
    smull   v19.8h, v17.8b,  v6.8b
    smlal2  v19.8h, v17.16b, v6.16b
    saddlp  v20.4s, v18.8h
    sadalp  v20.4s, v19.8h
    scvtf   v20.4s, v20.4s
    fmla    v1.4s, v20.4s, v7.s[0]

    subs    x11, x11, #1
    b.ne    ASMIE_L(fguq8n_blk)

ASMIE_L(fguq8n_act):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    dup     v0.4s, v0.s[0]
    dup     v1.4s, v1.s[0]
    A64_INLINE_SWIGLU_4S v2, v0, v1, x14
    str     s2, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(fguq8n_row)
ASMIE_L(fguq8n_exit):
    ret
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_q8_0_a64_neon

ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_q4_0_a64_neon
    cbz     x4, ASMIE_L(fguq4n_exit)
    lsr     x5, x5, #5
    mov     x6, #ASMIE_SIZEOF_BLOCK_Q4_0
    mul     x6, x5, x6
    movi    v2.16b, #0x0f
    movi    v3.16b, #8

ASMIE_ALIGN_LOOP
ASMIE_L(fguq4n_row):
    mov     x7,  x1
    add     x1,  x1, x6
    mov     x9,  x2
    add     x2,  x2, x6
    mov     x10, x3
    mov     x11, x5
    movi    v0.4s, #0
    movi    v1.4s, #0
    cbz     x11, ASMIE_L(fguq4n_act)
ASMIE_ALIGN_LOOP
ASMIE_L(fguq4n_blk):
    ldr     h4, [x10], #2
    fcvt    s4, h4
    ldp     q5, q6, [x10], #32

    ldr     h7, [x7], #2
    fcvt    s7, h7
    ldr     q16, [x7], #16
    fmul    s7, s7, s4
    and     v17.16b, v16.16b, v2.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v3.16b
    sub     v16.16b, v16.16b, v3.16b
    smull   v18.8h, v17.8b,  v5.8b
    smlal2  v18.8h, v17.16b, v5.16b
    smlal   v18.8h, v16.8b,  v6.8b
    smlal2  v18.8h, v16.16b, v6.16b
    saddlp  v19.4s, v18.8h
    scvtf   v19.4s, v19.4s
    fmla    v0.4s, v19.4s, v7.s[0]

    ldr     h7, [x9], #2
    fcvt    s7, h7
    ldr     q16, [x9], #16
    fmul    s7, s7, s4
    and     v17.16b, v16.16b, v2.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v3.16b
    sub     v16.16b, v16.16b, v3.16b
    smull   v18.8h, v17.8b,  v5.8b
    smlal2  v18.8h, v17.16b, v5.16b
    smlal   v18.8h, v16.8b,  v6.8b
    smlal2  v18.8h, v16.16b, v6.16b
    saddlp  v19.4s, v18.8h
    scvtf   v19.4s, v19.4s
    fmla    v1.4s, v19.4s, v7.s[0]

    subs    x11, x11, #1
    b.ne    ASMIE_L(fguq4n_blk)

ASMIE_L(fguq4n_act):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    dup     v0.4s, v0.s[0]
    dup     v1.4s, v1.s[0]
    A64_INLINE_SWIGLU_4S v4, v0, v1, x14
    str     s4, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(fguq4n_row)
ASMIE_L(fguq4n_exit):
    ret
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_q4_0_a64_neon

/*
 * 1.11 Fused Gate+Up SwiGLU TQ1_58 (16-row T-MAC tbl + inline NEON Cody-Waite SiLU)
 *      void asmie_fused_gate_up_swiglu_tq1_58_neon(float *out,
 *                                                  const void *w_gate_tiles,
 *                                                  const void *w_up_tiles,
 *                                                  const void *lut,
 *                                                  size_t m, size_t k)
 *      x0=out, x1=w_gate_tiles, x2=w_up_tiles, x3=lut, x4=m, x5=k
 *      Reads activation LUT ONCE for both gate & up 16-row tiles (2x LUT BW cut!).
 */
ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_tq1_58_neon
    cbz     x0, ASMIE_L(fgutq_exit)
    cbz     x4, ASMIE_L(fgutq_exit)
    lsr     x5, x5, #7                      /* nb = k / 128 */
    cbz     x5, ASMIE_L(fgutq_zero_all)
    cbz     x1, ASMIE_L(fgutq_zero_all)
    cbz     x2, ASMIE_L(fgutq_zero_all)
    cbz     x3, ASMIE_L(fgutq_zero_all)

    /* Stack: [sp, #0..#63] = up_acc[0..15], [sp, #64..#127] = <16-row tail buf */
    sub     sp, sp, #128

ASMIE_ALIGN_LOOP
ASMIE_L(fgutq_tile_row):
    movi    v30.16b, #0x0f                  /* reload nibble mask (clobbered by SwiGLU) */
    movi    v0.4s, #0                       /* gate rows 0..3 */
    movi    v1.4s, #0                       /* gate rows 4..7 */
    movi    v2.4s, #0                       /* gate rows 8..11 */
    movi    v3.4s, #0                       /* gate rows 12..15 */
    stp     q0, q1, [sp, #0]                /* up rows 0..7 = 0 */
    stp     q2, q3, [sp, #32]               /* up rows 8..15 = 0 */

    mov     x6, x3                          /* lut ptr */
    mov     x7, x5                          /* nb */

ASMIE_ALIGN_LOOP
ASMIE_L(fgutq_kblk):
    mov     x9,  x1                         /* gate tile base (d[0..15]) */
    add     x10, x1, #ASMIE_OFF_TQ1_58_TILE_QS
    add     x1,  x1, #ASMIE_SIZEOF_TILE_TQ1_58
    ASMIE_A64_PREFETCH_STRM x1, 0

    mov     x11, x2                         /* up tile base (d[0..15]) */
    add     x12, x2, #ASMIE_OFF_TQ1_58_TILE_QS
    add     x2,  x2, #ASMIE_SIZEOF_TILE_TQ1_58
    ASMIE_A64_PREFETCH_STRM x2, 0

    movi    v4.8h, #0                       /* gate int16 rows 0..7 */
    movi    v5.8h, #0                       /* gate int16 rows 8..15 */
    movi    v6.8h, #0                       /* up   int16 rows 0..7 */
    movi    v7.8h, #0                       /* up   int16 rows 8..15 */
    mov     w13, #16                        /* 16 pair-groups */

ASMIE_ALIGN_LOOP
ASMIE_L(fgutq_g16):
    /* Load 4 activation LUT vectors ONCE for both gate & up tiles */
    ldp     q16, q17, [x6], #32             /* lut[4g], lut[4g+1] */
    ldp     q18, q19, [x6], #32             /* lut[4g+2], lut[4g+3] */

    /* Gate tile lookup & int16 accumulate */
    ldp     q20, q21, [x10], #32
    and     v22.16b, v20.16b, v30.16b
    ushr    v23.16b, v20.16b, #4
    and     v24.16b, v21.16b, v30.16b
    ushr    v25.16b, v21.16b, #4
    tbl     v22.16b, {v16.16b}, v22.16b
    tbl     v23.16b, {v18.16b}, v23.16b
    tbl     v24.16b, {v17.16b}, v24.16b
    tbl     v25.16b, {v19.16b}, v25.16b
    saddw   v4.8h,   v4.8h,  v22.8b
    saddw2  v5.8h,   v5.8h,  v22.16b
    saddw   v4.8h,   v4.8h,  v23.8b
    saddw2  v5.8h,   v5.8h,  v23.16b
    saddw   v4.8h,   v4.8h,  v24.8b
    saddw2  v5.8h,   v5.8h,  v24.16b
    saddw   v4.8h,   v4.8h,  v25.8b
    saddw2  v5.8h,   v5.8h,  v25.16b

    /* Up tile lookup & int16 accumulate (reuses resident v16..v19 LUTs!) */
    ldp     q20, q21, [x12], #32
    and     v22.16b, v20.16b, v30.16b
    ushr    v23.16b, v20.16b, #4
    and     v24.16b, v21.16b, v30.16b
    ushr    v25.16b, v21.16b, #4
    tbl     v22.16b, {v16.16b}, v22.16b
    tbl     v23.16b, {v18.16b}, v23.16b
    tbl     v24.16b, {v17.16b}, v24.16b
    tbl     v25.16b, {v19.16b}, v25.16b
    saddw   v6.8h,   v6.8h,  v22.8b
    saddw2  v7.8h,   v7.8h,  v22.16b
    saddw   v6.8h,   v6.8h,  v23.8b
    saddw2  v7.8h,   v7.8h,  v23.16b
    saddw   v6.8h,   v6.8h,  v24.8b
    saddw2  v7.8h,   v7.8h,  v24.16b
    saddw   v6.8h,   v6.8h,  v25.8b
    saddw2  v7.8h,   v7.8h,  v25.16b

    subs    w13, w13, #1
    b.ne    ASMIE_L(fgutq_g16)

    /* x6 is at +1024 (lut.d); read lut.d and advance +32 to next LUT block */
    ldr     s24, [x6]
    add     x6, x6, #32

    /* Scale & accumulate Gate into v0..v3 */
    ldp     q25, q26, [x9]
    fcvtl   v27.4s, v25.4h
    fcvtl2  v28.4s, v25.8h
    fmul    v27.4s, v27.4s, v24.s[0]
    fmul    v28.4s, v28.4s, v24.s[0]
    sxtl    v16.4s, v4.4h
    sxtl2   v17.4s, v4.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    fmla    v0.4s, v16.4s, v27.4s
    fmla    v1.4s, v17.4s, v28.4s

    fcvtl   v27.4s, v26.4h
    fcvtl2  v28.4s, v26.8h
    fmul    v27.4s, v27.4s, v24.s[0]
    fmul    v28.4s, v28.4s, v24.s[0]
    sxtl    v18.4s, v5.4h
    sxtl2   v19.4s, v5.8h
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmla    v2.4s, v18.4s, v27.4s
    fmla    v3.4s, v19.4s, v28.4s

    /* Scale & accumulate Up into [sp, #0..#63] */
    ldp     q20, q21, [sp, #0]
    ldp     q22, q23, [sp, #32]
    ldp     q25, q26, [x11]
    fcvtl   v27.4s, v25.4h
    fcvtl2  v28.4s, v25.8h
    fmul    v27.4s, v27.4s, v24.s[0]
    fmul    v28.4s, v28.4s, v24.s[0]
    sxtl    v16.4s, v6.4h
    sxtl2   v17.4s, v6.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    fmla    v20.4s, v16.4s, v27.4s
    fmla    v21.4s, v17.4s, v28.4s

    fcvtl   v27.4s, v26.4h
    fcvtl2  v28.4s, v26.8h
    fmul    v27.4s, v27.4s, v24.s[0]
    fmul    v28.4s, v28.4s, v24.s[0]
    sxtl    v18.4s, v7.4h
    sxtl2   v19.4s, v7.8h
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmla    v22.4s, v18.4s, v27.4s
    fmla    v23.4s, v19.4s, v28.4s
    stp     q20, q21, [sp, #0]
    stp     q22, q23, [sp, #32]

    subs    x7, x7, #1
    b.ne    ASMIE_L(fgutq_kblk)

    /* Load up[0..15] into v4..v7 and apply 4x inline NEON Cody-Waite SwiGLU */
    ldp     q4, q5, [sp, #0]
    ldp     q6, q7, [sp, #32]
    A64_INLINE_SWIGLU_4S v0, v0, v4, x14
    A64_INLINE_SWIGLU_4S v1, v1, v5, x14
    A64_INLINE_SWIGLU_4S v2, v2, v6, x14
    A64_INLINE_SWIGLU_4S v3, v3, v7, x14

    cmp     x4, #16
    b.lo    ASMIE_L(fgutq_tail_store)
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    subs    x4, x4, #16
    b.ne    ASMIE_L(fgutq_tile_row)
    b       ASMIE_L(fgutq_done)

ASMIE_L(fgutq_tail_store):
    stp     q0, q1, [sp, #64]
    stp     q2, q3, [sp, #96]
    add     x9, sp, #64
ASMIE_L(fgutq_tail_cp):
    ldr     w10, [x9], #4
    str     w10, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(fgutq_tail_cp)

ASMIE_L(fgutq_done):
    add     sp, sp, #128
ASMIE_L(fgutq_exit):
    ret

ASMIE_L(fgutq_zero_all):
    str     wzr, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(fgutq_zero_all)
    ret
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_tq1_58_neon

/* ============================================================================
 * PART 2: FP16 ARITHMETIC EXTENSION (.arch_extension fp16)
 * ============================================================================ */
ASMIE_A64_EXT_FP16

/*
 * void asmie_vec_dot_f16_a64_fp16(float *out, const asmie_f16_t *w,
 *                                 const float *x, size_t n)
 * Native FP16 fmla v.8h flushed to FP32 every 32 elements (overflow-free!).
 */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f16_a64_fp16
    movi    v0.4s, #0
    movi    v1.4s, #0

    cmp     x3, #32
    b.lo    ASMIE_L(vdf16h_8)
ASMIE_ALIGN_LOOP
ASMIE_L(vdf16h_32):
    movi    v2.8h, #0
    movi    v3.8h, #0
    mov     w4, #2
ASMIE_L(vdf16h_chunk):
    ldp     q4,  q5,  [x1], #32             /* 16 x f16 weights */
    ldp     q16, q17, [x2], #32
    ldp     q18, q19, [x2], #32
    fcvtn   v20.4h, v16.4s
    fcvtn2  v20.8h, v17.4s
    fcvtn   v21.4h, v18.4s
    fcvtn2  v21.8h, v19.4s
    fmla    v2.8h, v4.8h, v20.8h            /* native FP16 8-wide FMA! */
    fmla    v3.8h, v5.8h, v21.8h
    subs    w4, w4, #1
    b.ne    ASMIE_L(vdf16h_chunk)

    /* Flush FP16 partial sums to FP32 accumulators (zero FP16 overflow!) */
    fcvtl   v6.4s, v2.4h
    fcvtl2  v7.4s, v2.8h
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s
    fcvtl   v6.4s, v3.4h
    fcvtl2  v7.4s, v3.8h
    fadd    v0.4s, v0.4s, v6.4s
    fadd    v1.4s, v1.4s, v7.4s

    sub     x3, x3, #32
    cmp     x3, #32
    b.hs    ASMIE_L(vdf16h_32)

ASMIE_L(vdf16h_8):
    cmp     x3, #8
    b.lo    ASMIE_L(vdf16h_1)
ASMIE_L(vdf16h_8_loop):
    ldr     q4, [x1], #16
    ldp     q16, q17, [x2], #32
    fcvtl   v5.4s, v4.4h
    fcvtl2  v6.4s, v4.8h
    fmla    v0.4s, v5.4s, v16.4s
    fmla    v1.4s, v6.4s, v17.4s
    sub     x3, x3, #8
    cmp     x3, #8
    b.hs    ASMIE_L(vdf16h_8_loop)

ASMIE_L(vdf16h_1):
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x3, ASMIE_L(vdf16h_st)
ASMIE_L(vdf16h_1_loop):
    ldr     h4, [x1], #2
    fcvt    s4, h4
    ldr     s16, [x2], #4
    fmadd   s0, s4, s16, s0
    subs    x3, x3, #1
    b.ne    ASMIE_L(vdf16h_1_loop)

ASMIE_L(vdf16h_st):
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_f16_a64_fp16

/* ============================================================================
 * PART 3: DOTPROD EXTENSION (.arch_extension dotprod: sdot 16 MACs/insn!)
 * ============================================================================ */
ASMIE_A64_EXT_DOTPROD

ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_a64_dotprod
    lsr     x3, x3, #5
    movi    v0.4s, #0
    cbz     x3, ASMIE_L(vdq8d_st)
ASMIE_ALIGN_LOOP
ASMIE_L(vdq8d_loop):
    ldr     h4, [x1], #2
    fcvt    s4, h4
    ldp     q16, q17, [x1], #32
    ldr     h5, [x2], #2
    fcvt    s5, h5
    ldp     q18, q19, [x2], #32
    fmul    s4, s4, s5
    movi    v20.4s, #0
    sdot    v20.4s, v16.16b, v18.16b
    sdot    v20.4s, v17.16b, v19.16b
    scvtf   v20.4s, v20.4s
    fmla    v0.4s, v20.4s, v4.s[0]
    subs    x3, x3, #1
    b.ne    ASMIE_L(vdq8d_loop)
ASMIE_L(vdq8d_st):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_q8_0_q8_0_a64_dotprod

ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_q8_0_a64_dotprod
    cbz     x3, ASMIE_L(gq8d_exit)
    lsr     x4, x4, #5
    mov     x5, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x5, x4, x5

    cmp     x3, #4
    b.lo    ASMIE_L(gq8d_row1)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8d_row4):
    mov     x6, x1
    add     x7, x6, x5
    add     x9, x7, x5
    add     x10, x9, x5
    add     x1, x10, x5
    mov     x11, x2
    mov     x12, x4

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    cbz     x12, ASMIE_L(gq8d_r4_st)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8d_r4_blk):
    ASMIE_A64_PREFETCH_STRM x6,  136
    ASMIE_A64_PREFETCH_STRM x7,  136
    ASMIE_A64_PREFETCH_STRM x9,  136
    ASMIE_A64_PREFETCH_STRM x10, 136

    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32              /* x.qs loaded ONCE! */

    /* Row 0 */
    ldr     h7, [x6], #2
    fcvt    s7, h7
    ldp     q16, q17, [x6], #32
    movi    v24.4s, #0
    sdot    v24.4s, v16.16b, v5.16b
    sdot    v24.4s, v17.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v7.s[0]

    /* Row 1 */
    ldr     h7, [x7], #2
    fcvt    s7, h7
    ldp     q18, q19, [x7], #32
    movi    v25.4s, #0
    sdot    v25.4s, v18.16b, v5.16b
    sdot    v25.4s, v19.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v25.4s, v25.4s
    fmla    v1.4s, v25.4s, v7.s[0]

    /* Row 2 */
    ldr     h7, [x9], #2
    fcvt    s7, h7
    ldp     q20, q21, [x9], #32
    movi    v26.4s, #0
    sdot    v26.4s, v20.16b, v5.16b
    sdot    v26.4s, v21.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v26.4s, v26.4s
    fmla    v2.4s, v26.4s, v7.s[0]

    /* Row 3 */
    ldr     h7, [x10], #2
    fcvt    s7, h7
    ldp     q22, q23, [x10], #32
    movi    v27.4s, #0
    sdot    v27.4s, v22.16b, v5.16b
    sdot    v27.4s, v23.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v27.4s, v27.4s
    fmla    v3.4s, v27.4s, v7.s[0]

    subs    x12, x12, #1
    b.ne    ASMIE_L(gq8d_r4_blk)

ASMIE_L(gq8d_r4_st):
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v0.4s, v0.4s, v2.4s
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(gq8d_row4)

ASMIE_L(gq8d_row1):
    cbz     x3, ASMIE_L(gq8d_exit)
ASMIE_L(gq8d_row1_loop):
    mov     x6, x1
    add     x1, x1, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
    cbz     x12, ASMIE_L(gq8d_r1_st)
ASMIE_L(gq8d_r1_blk):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32
    ldr     h7, [x6], #2
    fcvt    s7, h7
    ldp     q16, q17, [x6], #32
    movi    v24.4s, #0
    sdot    v24.4s, v16.16b, v5.16b
    sdot    v24.4s, v17.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v7.s[0]
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq8d_r1_blk)
ASMIE_L(gq8d_r1_st):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq8d_row1_loop)

ASMIE_L(gq8d_exit):
    ret
ASMIE_FUNC_END asmie_gemv_q8_0_q8_0_a64_dotprod

ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_0_q8_0_a64_dotprod
    lsr     x3, x3, #5
    movi    v0.4s, #0
    cbz     x3, ASMIE_L(vdq4d_st)
    movi    v28.16b, #0x0f
    movi    v29.16b, #8
ASMIE_ALIGN_LOOP
ASMIE_L(vdq4d_loop):
    ldr     h4, [x1], #2
    fcvt    s4, h4
    ldr     q16, [x1], #16
    ldr     h5, [x2], #2
    fcvt    s5, h5
    ldp     q18, q19, [x2], #32
    fmul    s4, s4, s5
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    movi    v20.4s, #0
    sdot    v20.4s, v17.16b, v18.16b
    sdot    v20.4s, v16.16b, v19.16b
    scvtf   v20.4s, v20.4s
    fmla    v0.4s, v20.4s, v4.s[0]
    subs    x3, x3, #1
    b.ne    ASMIE_L(vdq4d_loop)
ASMIE_L(vdq4d_st):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_q4_0_q8_0_a64_dotprod

ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_q8_0_a64_dotprod
    cbz     x3, ASMIE_L(gq4d_exit)
    lsr     x4, x4, #5
    mov     x5, #ASMIE_SIZEOF_BLOCK_Q4_0
    mul     x5, x4, x5
    movi    v28.16b, #0x0f
    movi    v29.16b, #8

    cmp     x3, #4
    b.lo    ASMIE_L(gq4d_row1)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4d_row4):
    mov     x6, x1
    add     x7, x6, x5
    add     x9, x7, x5
    add     x10, x9, x5
    add     x1, x10, x5
    mov     x11, x2
    mov     x12, x4

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    cbz     x12, ASMIE_L(gq4d_r4_st)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4d_r4_blk):
    ASMIE_A64_PREFETCH_STRM x6,  144
    ASMIE_A64_PREFETCH_STRM x7,  144
    ASMIE_A64_PREFETCH_STRM x9,  144
    ASMIE_A64_PREFETCH_STRM x10, 144

    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32

    /* Row 0 */
    ldr     h7, [x6], #2
    fcvt    s7, h7
    ldr     q16, [x6], #16
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    movi    v24.4s, #0
    sdot    v24.4s, v17.16b, v5.16b
    sdot    v24.4s, v16.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v7.s[0]

    /* Row 1 */
    ldr     h7, [x7], #2
    fcvt    s7, h7
    ldr     q16, [x7], #16
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    movi    v25.4s, #0
    sdot    v25.4s, v17.16b, v5.16b
    sdot    v25.4s, v16.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v25.4s, v25.4s
    fmla    v1.4s, v25.4s, v7.s[0]

    /* Row 2 */
    ldr     h7, [x9], #2
    fcvt    s7, h7
    ldr     q16, [x9], #16
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    movi    v26.4s, #0
    sdot    v26.4s, v17.16b, v5.16b
    sdot    v26.4s, v16.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v26.4s, v26.4s
    fmla    v2.4s, v26.4s, v7.s[0]

    /* Row 3 */
    ldr     h7, [x10], #2
    fcvt    s7, h7
    ldr     q16, [x10], #16
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    movi    v27.4s, #0
    sdot    v27.4s, v17.16b, v5.16b
    sdot    v27.4s, v16.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v27.4s, v27.4s
    fmla    v3.4s, v27.4s, v7.s[0]

    subs    x12, x12, #1
    b.ne    ASMIE_L(gq4d_r4_blk)

ASMIE_L(gq4d_r4_st):
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v0.4s, v0.4s, v2.4s
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(gq4d_row4)

ASMIE_L(gq4d_row1):
    cbz     x3, ASMIE_L(gq4d_exit)
ASMIE_L(gq4d_row1_loop):
    mov     x6, x1
    add     x1, x1, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
    cbz     x12, ASMIE_L(gq4d_r1_st)
ASMIE_L(gq4d_r1_blk):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32
    ldr     h7, [x6], #2
    fcvt    s7, h7
    ldr     q16, [x6], #16
    and     v17.16b, v16.16b, v28.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v29.16b
    sub     v16.16b, v16.16b, v29.16b
    movi    v24.4s, #0
    sdot    v24.4s, v17.16b, v5.16b
    sdot    v24.4s, v16.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v7.s[0]
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq4d_r1_blk)
ASMIE_L(gq4d_r1_st):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4d_row1_loop)

ASMIE_L(gq4d_exit):
    ret
ASMIE_FUNC_END asmie_gemv_q4_0_q8_0_a64_dotprod

/* DotProd Q4_K x Q8_0 (sdot directly on [0..15] nibbles!) */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_k_q8_0_a64_dotprod
    lsr     x3, x3, #8
    fmov    s0, wzr
    cbz     x3, ASMIE_L(vdq4kd_st)
    movi    v28.16b, #0x0f

ASMIE_ALIGN_LOOP
ASMIE_L(vdq4kd_blk):
    ldr     h1, [x1, #ASMIE_OFF_Q4_K_D]
    fcvt    s1, h1
    ldr     h2, [x1, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s2, h2
    add     x4, x1, #ASMIE_OFF_Q4_K_SCALES
    add     x5, x1, #ASMIE_OFF_Q4_K_QS
    add     x1, x1, #ASMIE_SIZEOF_BLOCK_Q4_K

    mov     x6, #0
ASMIE_ALIGN_LOOP
ASMIE_L(vdq4kd_chunk):
    ldp     q16, q17, [x5], #32
    and     v18.16b, v16.16b, v28.16b
    and     v19.16b, v17.16b, v28.16b
    ushr    v20.16b, v16.16b, #4
    ushr    v21.16b, v17.16b, #4

    cmp     x6, #4
    b.hs    ASMIE_L(vdq4kd_sc_hi0)
    ldrb    w7, [x4, x6]
    and     w9, w7, #63
    add     x10, x6, #4
    ldrb    w11, [x4, x10]
    and     w10, w11, #63
    b       ASMIE_L(vdq4kd_sb0)
ASMIE_L(vdq4kd_sc_hi0):
    add     x10, x6, #4
    ldrb    w7, [x4, x10]
    sub     x11, x6, #4
    ldrb    w12, [x4, x11]
    and     w9, w7, #15
    lsr     w12, w12, #6
    orr     w9, w9, w12, lsl #4
    ldrb    w13, [x4, x6]
    lsr     w10, w7, #4
    lsr     w13, w13, #6
    orr     w10, w10, w13, lsl #4

ASMIE_L(vdq4kd_sb0):
    ldr     h3, [x2], #2
    fcvt    s3, h3
    ldp     q22, q23, [x2], #32
    movi    v24.4s, #0
    sdot    v24.4s, v18.16b, v22.16b
    sdot    v24.4s, v19.16b, v23.16b
    addv    s24, v24.4s
    scvtf   s24, s24
    saddlp  v25.8h, v22.16b
    sadalp  v25.8h, v23.16b
    saddlv  s25, v25.8h
    scvtf   s25, s25
    ucvtf   s26, w9
    ucvtf   s27, w10
    fmul    s26, s26, s1
    fmul    s26, s26, s3
    fmadd   s0, s26, s24, s0
    fmul    s27, s27, s2
    fmul    s27, s27, s3
    fmsub   s0, s27, s25, s0

    add     x14, x6, #1
    cmp     x14, #4
    b.hs    ASMIE_L(vdq4kd_sc_hi1)
    ldrb    w7, [x4, x14]
    and     w9, w7, #63
    add     x10, x14, #4
    ldrb    w11, [x4, x10]
    and     w10, w11, #63
    b       ASMIE_L(vdq4kd_sb1)
ASMIE_L(vdq4kd_sc_hi1):
    add     x10, x14, #4
    ldrb    w7, [x4, x10]
    sub     x11, x14, #4
    ldrb    w12, [x4, x11]
    and     w9, w7, #15
    lsr     w12, w12, #6
    orr     w9, w9, w12, lsl #4
    ldrb    w13, [x4, x14]
    lsr     w10, w7, #4
    lsr     w13, w13, #6
    orr     w10, w10, w13, lsl #4

ASMIE_L(vdq4kd_sb1):
    ldr     h3, [x2], #2
    fcvt    s3, h3
    ldp     q22, q23, [x2], #32
    movi    v24.4s, #0
    sdot    v24.4s, v20.16b, v22.16b
    sdot    v24.4s, v21.16b, v23.16b
    addv    s24, v24.4s
    scvtf   s24, s24
    saddlp  v25.8h, v22.16b
    sadalp  v25.8h, v23.16b
    saddlv  s25, v25.8h
    scvtf   s25, s25
    ucvtf   s26, w9
    ucvtf   s27, w10
    fmul    s26, s26, s1
    fmul    s26, s26, s3
    fmadd   s0, s26, s24, s0
    fmul    s27, s27, s2
    fmul    s27, s27, s3
    fmsub   s0, s27, s25, s0

    add     x6, x6, #2
    cmp     x6, #8
    b.lo    ASMIE_L(vdq4kd_chunk)

    subs    x3, x3, #1
    b.ne    ASMIE_L(vdq4kd_blk)

ASMIE_L(vdq4kd_st):
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_q4_k_q8_0_a64_dotprod

ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_q8_0_a64_dotprod
    ASMIE_A64_PROLOGUE 3, 0, 1, 0
    cbz     x3, ASMIE_L(gq4kd_exit)
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    lsr     x24, x4, #8
    mov     x9, #ASMIE_SIZEOF_BLOCK_Q4_K
    mul     x24, x24, x9
ASMIE_ALIGN_LOOP
ASMIE_L(gq4kd_row):
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23
    bl      ASMIE_SYM(asmie_vec_dot_q4_k_q8_0_a64_dotprod)
    add     x19, x19, #4
    add     x20, x20, x24
    subs    x22, x22, #1
    b.ne    ASMIE_L(gq4kd_row)
ASMIE_L(gq4kd_exit):
    ASMIE_A64_EPILOGUE 3, 0, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_k_q8_0_a64_dotprod

/* DotProd Fused Gate+Up SwiGLU Q8_0 and Q4_0 */
ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_q8_0_a64_dotprod
    cbz     x4, ASMIE_L(fguq8d_exit)
    lsr     x5, x5, #5
    mov     x6, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x6, x5, x6
ASMIE_ALIGN_LOOP
ASMIE_L(fguq8d_row):
    mov     x7,  x1
    add     x1,  x1, x6
    mov     x9,  x2
    add     x2,  x2, x6
    mov     x10, x3
    mov     x11, x5
    movi    v0.4s, #0
    movi    v1.4s, #0
    cbz     x11, ASMIE_L(fguq8d_act)
ASMIE_ALIGN_LOOP
ASMIE_L(fguq8d_blk):
    ldr     h4, [x10], #2
    fcvt    s4, h4
    ldp     q5, q6, [x10], #32

    ldr     h7, [x7], #2
    fcvt    s7, h7
    ldp     q16, q17, [x7], #32
    movi    v18.4s, #0
    sdot    v18.4s, v16.16b, v5.16b
    sdot    v18.4s, v17.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v18.4s, v18.4s
    fmla    v0.4s, v18.4s, v7.s[0]

    ldr     h7, [x9], #2
    fcvt    s7, h7
    ldp     q16, q17, [x9], #32
    movi    v18.4s, #0
    sdot    v18.4s, v16.16b, v5.16b
    sdot    v18.4s, v17.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v18.4s, v18.4s
    fmla    v1.4s, v18.4s, v7.s[0]

    subs    x11, x11, #1
    b.ne    ASMIE_L(fguq8d_blk)

ASMIE_L(fguq8d_act):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    dup     v0.4s, v0.s[0]
    dup     v1.4s, v1.s[0]
    A64_INLINE_SWIGLU_4S v2, v0, v1, x14
    str     s2, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(fguq8d_row)
ASMIE_L(fguq8d_exit):
    ret
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_q8_0_a64_dotprod

ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_q4_0_a64_dotprod
    cbz     x4, ASMIE_L(fguq4d_exit)
    lsr     x5, x5, #5
    mov     x6, #ASMIE_SIZEOF_BLOCK_Q4_0
    mul     x6, x5, x6
    movi    v2.16b, #0x0f
    movi    v3.16b, #8
ASMIE_ALIGN_LOOP
ASMIE_L(fguq4d_row):
    mov     x7,  x1
    add     x1,  x1, x6
    mov     x9,  x2
    add     x2,  x2, x6
    mov     x10, x3
    mov     x11, x5
    movi    v0.4s, #0
    movi    v1.4s, #0
    cbz     x11, ASMIE_L(fguq4d_act)
ASMIE_ALIGN_LOOP
ASMIE_L(fguq4d_blk):
    ldr     h4, [x10], #2
    fcvt    s4, h4
    ldp     q5, q6, [x10], #32

    ldr     h7, [x7], #2
    fcvt    s7, h7
    ldr     q16, [x7], #16
    and     v17.16b, v16.16b, v2.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v3.16b
    sub     v16.16b, v16.16b, v3.16b
    movi    v18.4s, #0
    sdot    v18.4s, v17.16b, v5.16b
    sdot    v18.4s, v16.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v18.4s, v18.4s
    fmla    v0.4s, v18.4s, v7.s[0]

    ldr     h7, [x9], #2
    fcvt    s7, h7
    ldr     q16, [x9], #16
    and     v17.16b, v16.16b, v2.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v3.16b
    sub     v16.16b, v16.16b, v3.16b
    movi    v18.4s, #0
    sdot    v18.4s, v17.16b, v5.16b
    sdot    v18.4s, v16.16b, v6.16b
    fmul    s7, s7, s4
    scvtf   v18.4s, v18.4s
    fmla    v1.4s, v18.4s, v7.s[0]

    subs    x11, x11, #1
    b.ne    ASMIE_L(fguq4d_blk)

ASMIE_L(fguq4d_act):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    dup     v0.4s, v0.s[0]
    dup     v1.4s, v1.s[0]
    A64_INLINE_SWIGLU_4S v4, v0, v1, x14
    str     s4, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(fguq4d_row)
ASMIE_L(fguq4d_exit):
    ret
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_q4_0_a64_dotprod

/* ----------------------------------------------------------------------------
 * 3.5 DotProd Q4_K x Q8_K (sdot + precomputed Q8_K bsums, integer inner sum!)
 *     void asmie_vec_dot_q4_k_q8_k_dotprod(float *out, const void *w,
 *                                          const void *x_q8k, size_t n)
 *     x0=out, x1=w (asmie_block_q4_k_t), x2=x_q8k (asmie_block_q8_k_t), x3=n
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_k_q8_k_dotprod
    cbz     x0, ASMIE_L(vdq4kk_ret)
    lsr     x3, x3, #8                      /* nb = n / 256 */
    fmov    s0, wzr
    cbz     x3, ASMIE_L(vdq4kk_st)
    cbz     x1, ASMIE_L(vdq4kk_st)
    cbz     x2, ASMIE_L(vdq4kk_st)
    movi    v28.16b, #0x0f

ASMIE_ALIGN_LOOP
ASMIE_L(vdq4kk_blk):
    ldr     h1, [x1, #ASMIE_OFF_Q4_K_D]
    fcvt    s1, h1                          /* d_w */
    ldr     h2, [x1, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s2, h2                          /* dmin_w */
    add     x4, x1, #ASMIE_OFF_Q4_K_SCALES
    add     x5, x1, #ASMIE_OFF_Q4_K_QS
    add     x1, x1, #ASMIE_SIZEOF_BLOCK_Q4_K

    ldr     s3, [x2, #ASMIE_OFF_Q8_K_D]     /* d_x (FP32) */
    add     x15, x2, #ASMIE_OFF_Q8_K_QS     /* x_q ptr */
    add     x16, x2, #ASMIE_OFF_Q8_K_BSUMS  /* bsums ptr */
    add     x2, x2, #ASMIE_SIZEOF_BLOCK_Q8_K

    mov     w17, #0                         /* sumi (int32) */
    mov     w8,  #0                         /* sum_min (int32) */
    mov     x6,  #0                         /* sub-block pair index 0, 2, 4, 6 */

ASMIE_ALIGN_LOOP
ASMIE_L(vdq4kk_chunk):
    ldp     q16, q17, [x5], #32             /* 32 bytes = 64 nibbles */
    and     v18.16b, v16.16b, v28.16b       /* lo 32 weights [0..15] */
    and     v19.16b, v17.16b, v28.16b
    ushr    v20.16b, v16.16b, #4            /* hi 32 weights [0..15] */
    ushr    v21.16b, v17.16b, #4

    /* Unpack (sc0=w9, mn0=w10) for sub-block x6 */
    cmp     x6, #4
    b.hs    ASMIE_L(vdq4kk_sc_hi0)
    ldrb    w7,  [x4, x6]
    and     w9,  w7, #63
    add     x10, x6, #4
    ldrb    w11, [x4, x10]
    and     w10, w11, #63
    b       ASMIE_L(vdq4kk_sb0)
ASMIE_L(vdq4kk_sc_hi0):
    add     x10, x6, #4
    ldrb    w7,  [x4, x10]
    sub     x11, x6, #4
    ldrb    w12, [x4, x11]
    and     w9,  w7, #15
    lsr     w12, w12, #6
    orr     w9,  w9, w12, lsl #4
    ldrb    w13, [x4, x6]
    lsr     w10, w7, #4
    lsr     w13, w13, #6
    orr     w10, w10, w13, lsl #4

ASMIE_L(vdq4kk_sb0):
    ldp     q22, q23, [x15], #32            /* x0[0..31] */
    movi    v24.4s, #0
    sdot    v24.4s, v18.16b, v22.16b
    sdot    v24.4s, v19.16b, v23.16b
    addv    s24, v24.4s
    fmov    w7, s24
    madd    w17, w9, w7, w17                /* sumi += sc0 * isum0 */

    /* Load 4 int16 bsums[4c..4c+3], pairwise-sum to (xsum0, xsum1) */
    ldr     d25, [x16], #8
    saddlp  v25.2s, v25.4h
    umov    w7, v25.s[0]
    madd    w8, w10, w7, w8                 /* sum_min += mn0 * xsum0 */

    /* Unpack (sc1=w9, mn1=w10) for sub-block x14 = x6 + 1 */
    add     x14, x6, #1
    cmp     x14, #4
    b.hs    ASMIE_L(vdq4kk_sc_hi1)
    ldrb    w7,  [x4, x14]
    and     w9,  w7, #63
    add     x10, x14, #4
    ldrb    w11, [x4, x10]
    and     w10, w11, #63
    b       ASMIE_L(vdq4kk_sb1)
ASMIE_L(vdq4kk_sc_hi1):
    add     x10, x14, #4
    ldrb    w7,  [x4, x10]
    sub     x11, x14, #4
    ldrb    w12, [x4, x11]
    and     w9,  w7, #15
    lsr     w12, w12, #6
    orr     w9,  w9, w12, lsl #4
    ldrb    w13, [x4, x14]
    lsr     w10, w7, #4
    lsr     w13, w13, #6
    orr     w10, w10, w13, lsl #4

ASMIE_L(vdq4kk_sb1):
    ldp     q22, q23, [x15], #32            /* x1[0..31] */
    movi    v24.4s, #0
    sdot    v24.4s, v20.16b, v22.16b
    sdot    v24.4s, v21.16b, v23.16b
    addv    s24, v24.4s
    fmov    w7, s24
    madd    w17, w9, w7, w17                /* sumi += sc1 * isum1 */
    umov    w7, v25.s[1]
    madd    w8, w10, w7, w8                 /* sum_min += mn1 * xsum1 */

    add     x6, x6, #2
    cmp     x6, #8
    b.lo    ASMIE_L(vdq4kk_chunk)

    /* acc += d_x * (d_w * (float)sumi - dmin_w * (float)sum_min) */
    scvtf   s24, w17
    scvtf   s25, w8
    fmul    s24, s1, s24
    fmsub   s24, s2, s25, s24
    fmadd   s0,  s3, s24, s0

    subs    x3, x3, #1
    b.ne    ASMIE_L(vdq4kk_blk)

ASMIE_L(vdq4kk_st):
    str     s0, [x0]
ASMIE_L(vdq4kk_ret):
    ret
ASMIE_FUNC_END asmie_vec_dot_q4_k_q8_k_dotprod

ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_q8_k_dotprod
    ASMIE_A64_PROLOGUE 3, 0, 1, 0
    cbz     x0, ASMIE_L(gq4kk_exit)
    cbz     x3, ASMIE_L(gq4kk_exit)
    lsr     x24, x4, #8                     /* nb = k / 256 */
    cbz     x24, ASMIE_L(gq4kk_zero)
    cbz     x1, ASMIE_L(gq4kk_zero)
    cbz     x2, ASMIE_L(gq4kk_zero)
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x9, #ASMIE_SIZEOF_BLOCK_Q4_K
    mul     x24, x24, x9
ASMIE_ALIGN_LOOP
ASMIE_L(gq4kk_row):
    add     x10, x20, x24
    ASMIE_A64_PREFETCH_STRM x10, 0
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23
    bl      ASMIE_SYM(asmie_vec_dot_q4_k_q8_k_dotprod)
    add     x19, x19, #4
    add     x20, x20, x24
    subs    x22, x22, #1
    b.ne    ASMIE_L(gq4kk_row)
    b       ASMIE_L(gq4kk_exit)
ASMIE_L(gq4kk_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4kk_zero)
ASMIE_L(gq4kk_exit):
    ASMIE_A64_EPILOGUE 3, 0, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_k_q8_k_dotprod

/* ----------------------------------------------------------------------------
 * 3.6 DotProd Q6_K x Q8_K (6-bit signed unpack + sdot + signed i8 scales)
 *     void asmie_vec_dot_q6_k_q8_k_dotprod(float *out, const void *w,
 *                                          const void *x_q8k, size_t n)
 *     x0=out, x1=w (asmie_block_q6_k_t), x2=x_q8k (asmie_block_q8_k_t), x3=n
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q6_k_q8_k_dotprod
    cbz     x0, ASMIE_L(vdq6kk_ret)
    lsr     x3, x3, #8                      /* nb = n / 256 */
    fmov    s0, wzr
    cbz     x3, ASMIE_L(vdq6kk_st)
    cbz     x1, ASMIE_L(vdq6kk_st)
    cbz     x2, ASMIE_L(vdq6kk_st)
    movi    v28.16b, #0x0f
    movi    v29.16b, #0x03
    movi    v30.16b, #32

ASMIE_ALIGN_LOOP
ASMIE_L(vdq6kk_blk):
    ldr     h1, [x1, #ASMIE_OFF_Q6_K_D]
    fcvt    s1, h1                          /* d_w */
    ldr     s2, [x2, #ASMIE_OFF_Q8_K_D]     /* d_x (FP32) */
    mov     x4, x1                          /* ql ptr */
    add     x5, x1, #ASMIE_OFF_Q6_K_QH      /* qh ptr */
    add     x6, x1, #ASMIE_OFF_Q6_K_SCALES  /* sc ptr */
    add     x1, x1, #ASMIE_SIZEOF_BLOCK_Q6_K
    add     x7, x2, #ASMIE_OFF_Q8_K_QS      /* xq ptr */
    add     x2, x2, #ASMIE_SIZEOF_BLOCK_Q8_K

    mov     w9,  #0                         /* sumi (int32) */
    mov     w12, #2                         /* 2 halves of 128 weights */

ASMIE_ALIGN_LOOP
ASMIE_L(vdq6kk_half):
    mov     w13, #2                         /* 2 parts: l=0..15, l=16..31 */

ASMIE_ALIGN_LOOP
ASMIE_L(vdq6kk_part):
    ldr     q16, [x4]                       /* ql[0..15] */
    ldr     q17, [x4, #32]                  /* ql[32..47] */
    ldr     q18, [x5]                       /* qh[0..15] */

    /* q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) - 32 */
    and     v19.16b, v16.16b, v28.16b
    and     v23.16b, v18.16b, v29.16b
    shl     v23.16b, v23.16b, #4
    orr     v19.16b, v19.16b, v23.16b
    sub     v19.16b, v19.16b, v30.16b

    /* q2 = ((ql[l+32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32 */
    and     v20.16b, v17.16b, v28.16b
    ushr    v23.16b, v18.16b, #2
    and     v23.16b, v23.16b, v29.16b
    shl     v23.16b, v23.16b, #4
    orr     v20.16b, v20.16b, v23.16b
    sub     v20.16b, v20.16b, v30.16b

    /* q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32 */
    ushr    v21.16b, v16.16b, #4
    ushr    v23.16b, v18.16b, #4
    and     v23.16b, v23.16b, v29.16b
    shl     v23.16b, v23.16b, #4
    orr     v21.16b, v21.16b, v23.16b
    sub     v21.16b, v21.16b, v30.16b

    /* q4 = ((ql[l+32] >> 4) | ((qh[l] >> 6) << 4)) - 32 */
    ushr    v22.16b, v17.16b, #4
    ushr    v23.16b, v18.16b, #6
    shl     v23.16b, v23.16b, #4
    orr     v22.16b, v22.16b, v23.16b
    sub     v22.16b, v22.16b, v30.16b

    ldr     q4, [x7]                        /* xq[0..15] */
    ldr     q5, [x7, #32]                   /* xq[32..47] */
    ldr     q6, [x7, #64]                   /* xq[64..79] */
    ldr     q7, [x7, #96]                   /* xq[96..111] */

    movi    v24.4s, #0
    sdot    v24.4s, v19.16b, v4.16b
    addv    s24, v24.4s
    fmov    w10, s24
    ldrsb   w11, [x6, #0]
    madd    w9,  w11, w10, w9

    movi    v24.4s, #0
    sdot    v24.4s, v20.16b, v5.16b
    addv    s24, v24.4s
    fmov    w10, s24
    ldrsb   w11, [x6, #2]
    madd    w9,  w11, w10, w9

    movi    v24.4s, #0
    sdot    v24.4s, v21.16b, v6.16b
    addv    s24, v24.4s
    fmov    w10, s24
    ldrsb   w11, [x6, #4]
    madd    w9,  w11, w10, w9

    movi    v24.4s, #0
    sdot    v24.4s, v22.16b, v7.16b
    addv    s24, v24.4s
    fmov    w10, s24
    ldrsb   w11, [x6, #6]
    madd    w9,  w11, w10, w9

    add     x4, x4, #16
    add     x5, x5, #16
    add     x7, x7, #16
    add     x6, x6, #1
    subs    w13, w13, #1
    b.ne    ASMIE_L(vdq6kk_part)

    /* Advance past rest of half: ql += 32 (total 64), qh += 0 (total 32), xq += 96 (128), sc += 6 (8) */
    add     x4, x4, #32
    add     x7, x7, #96
    add     x6, x6, #6
    subs    w12, w12, #1
    b.ne    ASMIE_L(vdq6kk_half)

    fmul    s4, s1, s2
    scvtf   s5, w9
    fmadd   s0, s4, s5, s0

    subs    x3, x3, #1
    b.ne    ASMIE_L(vdq6kk_blk)

ASMIE_L(vdq6kk_st):
    str     s0, [x0]
ASMIE_L(vdq6kk_ret):
    ret
ASMIE_FUNC_END asmie_vec_dot_q6_k_q8_k_dotprod

ASMIE_FUNC_HIDDEN asmie_gemv_q6_k_q8_k_dotprod
    ASMIE_A64_PROLOGUE 3, 0, 1, 0
    cbz     x0, ASMIE_L(gq6kk_exit)
    cbz     x3, ASMIE_L(gq6kk_exit)
    lsr     x24, x4, #8                     /* nb = k / 256 */
    cbz     x24, ASMIE_L(gq6kk_zero)
    cbz     x1, ASMIE_L(gq6kk_zero)
    cbz     x2, ASMIE_L(gq6kk_zero)
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x9, #ASMIE_SIZEOF_BLOCK_Q6_K
    mul     x24, x24, x9
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kk_row):
    add     x10, x20, x24
    ASMIE_A64_PREFETCH_STRM x10, 0
    mov     x0, x19
    mov     x1, x20
    mov     x2, x21
    mov     x3, x23
    bl      ASMIE_SYM(asmie_vec_dot_q6_k_q8_k_dotprod)
    add     x19, x19, #4
    add     x20, x20, x24
    subs    x22, x22, #1
    b.ne    ASMIE_L(gq6kk_row)
    b       ASMIE_L(gq6kk_exit)
ASMIE_L(gq6kk_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq6kk_zero)
ASMIE_L(gq6kk_exit):
    ASMIE_A64_EPILOGUE 3, 0, 1, 0
ASMIE_FUNC_END asmie_gemv_q6_k_q8_k_dotprod

#endif /* __aarch64__ || _M_ARM64 */

ASMIE_FILE_FOOTER
