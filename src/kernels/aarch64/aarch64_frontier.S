/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/aarch64/aarch64_frontier.S
 *
 * Hand-tuned AArch64 NEON 2026 Frontier Inference Microkernels (ARMv8.0+):
 *   1. asmie_fwht_f32_neon          : In-place unscaled Walsh-Hadamard (fused
 *                                     8-point register stages 1..3 + 8-wide
 *                                     vector stages h >= 8)
 *   2. asmie_vec_dot_mxfp4_f32_neon : OCP MX v1.0 MXFP4 (E8M0 + E2M1) dot via
 *                                     single-register NEON tbl LUT (zero branch
 *                                     in inner nibble decode!)
 *   3. asmie_gemv_mxfp4_f32_neon    : 2-row unrolled OCP MXFP4 GEMV (reuses
 *                                     resident x[0..31] across 2 weight rows)
 *   4. asmie_deltanet_step_f32_neon : Register-blocked 16-col L1-hot 2-pass
 *                                     Gated DeltaNet recurrent state update
 *                                     (zero malloc, zero scratch buffer!)
 *
 * ABI: Strict AAPCS64 (ELF BTI + Apple Silicon Mach-O portable, ZERO x18/w18).
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if defined(__aarch64__) || defined(_M_ARM64)

ASMIE_FILE_HEADER

/* ============================================================================
 * Read-Only Constants: OCP MX v1.0 FP4 E2M1 x 2 Signed Int8 LUT (16 bytes)
 * Exact values: 2 * {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
 * ============================================================================ */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_16
ASMIE_L(mxfp4_e2m1_x2_lut):
    .byte  0,  1,  2,  3,  4,  6,  8, 12
    .byte  0, -1, -2, -3, -4, -6, -8, -12

    .text

/* ============================================================================
 * Helper Macros for Register-Resident 64-Point FWHT (Stages 1..6 in 16 Q-regs)
 * ============================================================================ */

/* Complete 8-point FWHT on (va, vb) in place; uses v24..v29 as scratch. */
.macro A64_FWHT8 va, vb
    uzp1    v24.4s, \va\().4s, \vb\().4s
    uzp2    v25.4s, \va\().4s, \vb\().4s
    fadd    v26.4s, v24.4s, v25.4s
    fsub    v27.4s, v24.4s, v25.4s
    zip1    v28.4s, v26.4s, v27.4s
    zip2    v29.4s, v26.4s, v27.4s
    trn1    v24.2d, v28.2d, v29.2d
    trn2    v25.2d, v28.2d, v29.2d
    fadd    v26.4s, v24.4s, v25.4s
    fsub    v27.4s, v24.4s, v25.4s
    zip1    v28.2d, v26.2d, v27.2d
    zip2    v29.2d, v26.2d, v27.2d
    fadd    \va\().4s, v28.4s, v29.4s
    fsub    \vb\().4s, v28.4s, v29.4s
.endm

/* In-place butterfly (va, vb) -> (va + vb, va - vb) using v24 scratch. */
.macro A64_FWHT_BFLY va, vb
    fadd    v24.4s, \va\().4s, \vb\().4s
    fsub    \vb\().4s, \va\().4s, \vb\().4s
    mov     \va\().16b, v24.16b
.endm

/* ============================================================================
 * 1. In-Place Unscaled Fast Walsh-Hadamard Transform (FWHT)
 *    void asmie_fwht_f32_neon(float *x, uint32_t n)
 *    x0 = x, w1 = n (power of 2)
 *    - n >= 64 : Fused 6-stage 64-pt register-resident kernel (16 Q-regs
 *                v0..v7, v16..v23 -> 1 load + 1 store for d=64, 0 spills!)
 *    - n = 16,32 : Fused 4-stage 16-pt register-resident kernel
 *    - n = 2,4,8 : Dedicated zero-spill fast paths
 *    Leaf function: ZERO stack spills, ZERO callee-saved regs clobbered!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_fwht_f32_neon
    cbz     x0, ASMIE_L(fwht_done)
    mov     w1, w1                          /* zero-extend n into x1 */
    cmp     x1, #2
    b.lo    ASMIE_L(fwht_done)
    cmp     x1, #64
    b.lo    ASMIE_L(fwht_lt64)

    /* --- Fused Stages 1..6 (complete 64-pt FWHT purely in v0..v7, v16..v23!) --- */
    mov     x2, x0
    lsr     x3, x1, #6                      /* n / 64 blocks */
ASMIE_ALIGN_LOOP
ASMIE_L(fwht_64_blk):
    ldp     q0,  q1,  [x2, #0]
    ldp     q2,  q3,  [x2, #32]
    ldp     q4,  q5,  [x2, #64]
    ldp     q6,  q7,  [x2, #96]
    ldp     q16, q17, [x2, #128]
    ldp     q18, q19, [x2, #160]
    ldp     q20, q21, [x2, #192]
    ldp     q22, q23, [x2, #224]

    /* Stages 1, 2, 3 (8-pt FWHT on each pair) */
    A64_FWHT8 v0,  v1
    A64_FWHT8 v2,  v3
    A64_FWHT8 v4,  v5
    A64_FWHT8 v6,  v7
    A64_FWHT8 v16, v17
    A64_FWHT8 v18, v19
    A64_FWHT8 v20, v21
    A64_FWHT8 v22, v23

    /* Stage 4 (stride 8 = 2 Q-regs) */
    A64_FWHT_BFLY v0,  v2
    A64_FWHT_BFLY v1,  v3
    A64_FWHT_BFLY v4,  v6
    A64_FWHT_BFLY v5,  v7
    A64_FWHT_BFLY v16, v18
    A64_FWHT_BFLY v17, v19
    A64_FWHT_BFLY v20, v22
    A64_FWHT_BFLY v21, v23

    /* Stage 5 (stride 16 = 4 Q-regs) */
    A64_FWHT_BFLY v0,  v4
    A64_FWHT_BFLY v1,  v5
    A64_FWHT_BFLY v2,  v6
    A64_FWHT_BFLY v3,  v7
    A64_FWHT_BFLY v16, v20
    A64_FWHT_BFLY v17, v21
    A64_FWHT_BFLY v18, v22
    A64_FWHT_BFLY v19, v23

    /* Stage 6 (stride 32 = 8 Q-regs) */
    A64_FWHT_BFLY v0,  v16
    A64_FWHT_BFLY v1,  v17
    A64_FWHT_BFLY v2,  v18
    A64_FWHT_BFLY v3,  v19
    A64_FWHT_BFLY v4,  v20
    A64_FWHT_BFLY v5,  v21
    A64_FWHT_BFLY v6,  v22
    A64_FWHT_BFLY v7,  v23

    stp     q0,  q1,  [x2, #0]
    stp     q2,  q3,  [x2, #32]
    stp     q4,  q5,  [x2, #64]
    stp     q6,  q7,  [x2, #96]
    stp     q16, q17, [x2, #128]
    stp     q18, q19, [x2, #160]
    stp     q20, q21, [x2, #192]
    stp     q22, q23, [x2, #224]
    add     x2, x2, #256
    subs    x3, x3, #1
    b.ne    ASMIE_L(fwht_64_blk)

    mov     x4, #64                         /* resume outer stages at h = 64 */
    b       ASMIE_L(fwht_stage_chk)

ASMIE_L(fwht_lt64):
    cmp     x1, #8
    b.lo    ASMIE_L(fwht_small)

    /* --- Fused Stages 1..3 (8-pt FWHT) for n = 8, 16, 32 --- */
    mov     x2, x0
    lsr     x3, x1, #3
ASMIE_ALIGN_LOOP
ASMIE_L(fwht_s123):
    ldp     q0, q1, [x2]
    A64_FWHT8 v0, v1
    stp     q0, q1, [x2], #32
    subs    x3, x3, #1
    b.ne    ASMIE_L(fwht_s123)

    mov     x4, #8                          /* h = 8 */

    /* --- Outer stages h = 8/64, ... < n (all h multiples of 8 floats!) --- */
ASMIE_L(fwht_stage_chk):
    cmp     x4, x1
    b.hs    ASMIE_L(fwht_done)
    lsl     x5, x4, #2                      /* h_bytes = h * 4 */
    lsl     x6, x4, #1                      /* step = 2 * h */
    mov     x7, #0                          /* i = 0 */

ASMIE_ALIGN_LOOP
ASMIE_L(fwht_outer):
    add     x9,  x0, x7, lsl #2             /* p_lo = x + i */
    add     x10, x9, x5                     /* p_hi = p_lo + h */
    lsr     x11, x4, #3                     /* h / 8 vector pairs */

ASMIE_ALIGN_LOOP
ASMIE_L(fwht_inner):
    ldp     q0, q1, [x9]
    ldp     q2, q3, [x10]
    fadd    v4.4s, v0.4s, v2.4s
    fsub    v5.4s, v0.4s, v2.4s
    fadd    v6.4s, v1.4s, v3.4s
    fsub    v7.4s, v1.4s, v3.4s
    stp     q4, q6, [x9],  #32
    stp     q5, q7, [x10], #32
    subs    x11, x11, #1
    b.ne    ASMIE_L(fwht_inner)

    add     x7, x7, x6
    cmp     x7, x1
    b.lo    ASMIE_L(fwht_outer)

    lsl     x4, x4, #1                      /* h <<= 1 */
    b       ASMIE_L(fwht_stage_chk)

    /* --- Small power-of-2 fallback: n == 2 or n == 4 --- */
ASMIE_L(fwht_small):
    cmp     x1, #4
    b.eq    ASMIE_L(fwht_n4)
    /* n == 2 */
    ldr     s0, [x0]
    ldr     s1, [x0, #4]
    fadd    s2, s0, s1
    fsub    s3, s0, s1
    str     s2, [x0]
    str     s3, [x0, #4]
    ret

ASMIE_L(fwht_n4):
    ldp     s0, s1, [x0]
    ldp     s2, s3, [x0, #8]
    fadd    s4, s0, s1                      /* s0 */
    fsub    s5, s0, s1                      /* d0 */
    fadd    s6, s2, s3                      /* s2 */
    fsub    s7, s2, s3                      /* d2 */
    fadd    s0, s4, s6
    fadd    s1, s5, s7
    fsub    s2, s4, s6
    fsub    s3, s5, s7
    stp     s0, s1, [x0]
    stp     s2, s3, [x0, #8]

ASMIE_L(fwht_done):
    ret
ASMIE_FUNC_END asmie_fwht_f32_neon

/* ============================================================================
 * 1b. Vectorized NEON Rademacher Sign-Flip + Optional Scale Pass for FWHT
 *     void asmie_fwht_sign_scale_f32_neon(float *x, const uint32_t *masks,
 *                                         uint32_t n, float scale)
 *     x0 = x, x1 = sign_masks (each 0x00000000 or 0x80000000; NULL = scale only),
 *     w2 = n, s0 = scale (1.0f = sign flip only).
 *     Processes 16 floats/iter purely in NEON (eor + fmul)!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_fwht_sign_scale_f32_neon
    cbz     x0, ASMIE_L(fwss_done)
    mov     w2, w2
    cbz     x2, ASMIE_L(fwss_done)
    dup     v16.4s, v0.s[0]                 /* scale */
    cbz     x1, ASMIE_L(fwss_scale_only)

    cmp     x2, #16
    b.lo    ASMIE_L(fwss_m4)
ASMIE_ALIGN_LOOP
ASMIE_L(fwss_m16):
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    fmul    v0.4s, v0.4s, v16.4s
    fmul    v1.4s, v1.4s, v16.4s
    fmul    v2.4s, v2.4s, v16.4s
    fmul    v3.4s, v3.4s, v16.4s
    eor     v0.16b, v0.16b, v4.16b
    eor     v1.16b, v1.16b, v5.16b
    eor     v2.16b, v2.16b, v6.16b
    eor     v3.16b, v3.16b, v7.16b
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    sub     x2, x2, #16
    cmp     x2, #16
    b.hs    ASMIE_L(fwss_m16)

ASMIE_L(fwss_m4):
    cmp     x2, #4
    b.lo    ASMIE_L(fwss_m1)
ASMIE_L(fwss_m4l):
    ldr     q0, [x0]
    ldr     q4, [x1], #16
    fmul    v0.4s, v0.4s, v16.4s
    eor     v0.16b, v0.16b, v4.16b
    str     q0, [x0], #16
    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    ASMIE_L(fwss_m4l)

ASMIE_L(fwss_m1):
    cbz     x2, ASMIE_L(fwss_done)
ASMIE_L(fwss_m1l):
    ldr     s0, [x0]
    ldr     w4, [x1], #4
    fmul    s0, s0, s16
    fmov    w5, s0
    eor     w5, w5, w4
    str     w5, [x0], #4
    subs    x2, x2, #1
    b.ne    ASMIE_L(fwss_m1l)
    ret

ASMIE_L(fwss_scale_only):
    cmp     x2, #16
    b.lo    ASMIE_L(fwss_s4)
ASMIE_ALIGN_LOOP
ASMIE_L(fwss_s16):
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    fmul    v0.4s, v0.4s, v16.4s
    fmul    v1.4s, v1.4s, v16.4s
    fmul    v2.4s, v2.4s, v16.4s
    fmul    v3.4s, v3.4s, v16.4s
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    sub     x2, x2, #16
    cmp     x2, #16
    b.hs    ASMIE_L(fwss_s16)

ASMIE_L(fwss_s4):
    cmp     x2, #4
    b.lo    ASMIE_L(fwss_s1)
ASMIE_L(fwss_s4l):
    ldr     q0, [x0]
    fmul    v0.4s, v0.4s, v16.4s
    str     q0, [x0], #16
    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    ASMIE_L(fwss_s4l)

ASMIE_L(fwss_s1):
    cbz     x2, ASMIE_L(fwss_done)
ASMIE_L(fwss_s1l):
    ldr     s0, [x0]
    fmul    s0, s0, s16
    str     s0, [x0], #4
    subs    x2, x2, #1
    b.ne    ASMIE_L(fwss_s1l)

ASMIE_L(fwss_done):
    ret
ASMIE_FUNC_END asmie_fwht_sign_scale_f32_neon

/* ============================================================================
 * Helper Macro: Decode OCP MX v1.0 E8M0 exponent in \wreg -> 0.5 * 2^(e-127)
 * in FP32 register \sreg (bit-exact across all e in 0..255, incl. e=0,1,255!).
 * Uses scratch GPRs \wt1, \wt2.
 * ============================================================================ */
.macro A64_E8M0_HALF_F32 sreg, wreg, wt1, wt2, lbl_prefix
    cmp     \wreg, #2
    b.lo    ASMIE_L(\lbl_prefix\()_sub)
    cmp     \wreg, #255
    b.eq    ASMIE_L(\lbl_prefix\()_nan)
    sub     \wreg, \wreg, #1
    lsl     \wreg, \wreg, #23               /* 2^(e - 128) = 0.5 * 2^(e - 127) */
    b       ASMIE_L(\lbl_prefix\()_ok)
ASMIE_L(\lbl_prefix\()_sub):
    movz    \wt1, #0x0020, lsl #16          /* e == 0 -> 2^-128 (0.5 * 2^-127) */
    movz    \wt2, #0x0040, lsl #16          /* e == 1 -> 2^-127 (0.5 * 2^-126) */
    cmp     \wreg, #0
    csel    \wreg, \wt1, \wt2, eq
    b       ASMIE_L(\lbl_prefix\()_ok)
ASMIE_L(\lbl_prefix\()_nan):
    movz    \wreg, #0x7FC0, lsl #16         /* OCP MX v1.0 NaN */
ASMIE_L(\lbl_prefix\()_ok):
    fmov    \sreg, \wreg
.endm

/* ============================================================================
 * 2. OCP MXFP4 x F32 Dot Product (NEON single-register tbl E2M1 LUT)
 *    float asmie_vec_dot_mxfp4_f32_neon(const void *w_mxfp4,
 *                                       const float *x, size_t k)
 *    x0 = w_mxfp4 (17B blocks), x1 = x, x2 = k -> returns float in s0
 *    Leaf function: ZERO stack spills, ZERO callee-saved regs clobbered!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_mxfp4_f32_neon
    movi    v0.4s, #0                       /* running 4-lane FP32 accumulator */
    cbz     x0, ASMIE_L(vdmxf_done)
    cbz     x1, ASMIE_L(vdmxf_done)
    lsr     x2, x2, #5                      /* nb = k / 32 */
    cbz     x2, ASMIE_L(vdmxf_done)

    ASMIE_A64_ADR x3, ASMIE_L(mxfp4_e2m1_x2_lut)
    ldr     q30, [x3]                       /* 16-byte signed int8 (2*E2M1) LUT */
    movi    v29.16b, #0x0f                  /* low-nibble mask */

ASMIE_ALIGN_LOOP
ASMIE_L(vdmxf_blk):
    ASMIE_A64_PREFETCH_STRM x0, 64
    ldrb    w4, [x0, #ASMIE_OFF_MXFP4_E]
    ldur    q16, [x0, #ASMIE_OFF_MXFP4_QS]  /* 16B = 32 E2M1 nibbles (unaligned-safe!) */
    add     x0, x0, #ASMIE_SIZEOF_BLOCK_MXFP4

    A64_E8M0_HALF_F32 s28, w4, w5, w6, vdmxf_e

    /* Split-half nibble decode via 2x tbl -> 32 signed int8 (2 * E2M1) */
    and     v17.16b, v16.16b, v29.16b       /* lo nibbles -> w[0..15] */
    ushr    v18.16b, v16.16b, #4            /* hi nibbles -> w[16..31] */
    tbl     v17.16b, {v30.16b}, v17.16b
    tbl     v18.16b, {v30.16b}, v18.16b

    /* Low 16 weights w[0..15] * x[0..15] */
    sxtl    v19.8h, v17.8b
    sxtl2   v20.8h, v17.16b
    sxtl    v21.4s, v19.4h
    sxtl2   v22.4s, v19.8h
    sxtl    v23.4s, v20.4h
    sxtl2   v24.4s, v20.8h
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    fmul    v1.4s, v21.4s, v4.4s
    fmul    v2.4s, v22.4s, v5.4s
    fmul    v3.4s, v23.4s, v6.4s
    fmul    v25.4s, v24.4s, v7.4s

    /* High 16 weights w[16..31] * x[16..31] */
    sxtl    v19.8h, v18.8b
    sxtl2   v20.8h, v18.16b
    sxtl    v21.4s, v19.4h
    sxtl2   v22.4s, v19.8h
    sxtl    v23.4s, v20.4h
    sxtl2   v24.4s, v20.8h
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    fmla    v1.4s, v21.4s, v4.4s
    fmla    v2.4s, v22.4s, v5.4s
    fmla    v3.4s, v23.4s, v6.4s
    fmla    v25.4s, v24.4s, v7.4s

    /* Fold 4 block accumulators & scale ONCE by 0.5 * e8m0(e) */
    fadd    v1.4s, v1.4s, v2.4s
    fadd    v3.4s, v3.4s, v25.4s
    fadd    v1.4s, v1.4s, v3.4s
    fmla    v0.4s, v1.4s, v28.s[0]

    subs    x2, x2, #1
    b.ne    ASMIE_L(vdmxf_blk)

ASMIE_L(vdmxf_done):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    ret
ASMIE_FUNC_END asmie_vec_dot_mxfp4_f32_neon

/* ============================================================================
 * 3. 2-Row Unrolled OCP MXFP4 GEMV (Loads x[0..31] ONCE for 2 rows!)
 *    void asmie_gemv_mxfp4_f32_neon(float *y, const void *w_mxfp4,
 *                                   const float *x, size_t m, size_t k)
 *    x0 = y, x1 = w_mxfp4, x2 = x, x3 = m, x4 = k
 *    Leaf function: ZERO stack spills, ZERO callee-saved regs clobbered!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_mxfp4_f32_neon
    cbz     x0, ASMIE_L(gmxf_exit)
    cbz     x3, ASMIE_L(gmxf_exit)
    lsr     x5, x4, #5                      /* nb = k / 32 */
    cbz     x5, ASMIE_L(gmxf_zero)
    cbz     x1, ASMIE_L(gmxf_zero)
    cbz     x2, ASMIE_L(gmxf_zero)

    mov     x6, #ASMIE_SIZEOF_BLOCK_MXFP4
    mul     x6, x5, x6                      /* row_bytes = nb * 17 */

    ASMIE_A64_ADR x7, ASMIE_L(mxfp4_e2m1_x2_lut)
    ldr     q30, [x7]                       /* 2 * E2M1 signed int8 LUT */
    movi    v29.16b, #0x0f

    cmp     x3, #2
    b.lo    ASMIE_L(gmxf_r1)

ASMIE_ALIGN_LOOP
ASMIE_L(gmxf_r2):
    mov     x7, x1                          /* w0 */
    add     x9, x1, x6                      /* w1 */
    add     x1, x9, x6                      /* advance w by 2 rows */
    mov     x10, x2                         /* x ptr */
    mov     x11, x5                         /* rem nb */
    movi    v0.4s, #0                       /* acc row 0 */
    movi    v1.4s, #0                       /* acc row 1 */

ASMIE_ALIGN_LOOP
ASMIE_L(gmxf_r2_blk):
    ASMIE_A64_PREFETCH_STRM x7, 64
    ASMIE_A64_PREFETCH_STRM x9, 64

    /* Load x[0..15] ONCE into v4..v7 for both rows */
    ldp     q4, q5, [x10], #32
    ldp     q6, q7, [x10], #32

    /* --- Row 0, low 16 weights --- */
    ldrb    w12, [x7, #ASMIE_OFF_MXFP4_E]
    ldur    q16, [x7, #ASMIE_OFF_MXFP4_QS]
    add     x7, x7, #ASMIE_SIZEOF_BLOCK_MXFP4
    A64_E8M0_HALF_F32 s27, w12, w13, w14, gmxf_e0

    and     v17.16b, v16.16b, v29.16b
    ushr    v16.16b, v16.16b, #4            /* save row 0 hi nibbles in v16 */
    tbl     v17.16b, {v30.16b}, v17.16b
    sxtl    v19.8h, v17.8b
    sxtl2   v20.8h, v17.16b
    sxtl    v21.4s, v19.4h
    sxtl2   v22.4s, v19.8h
    sxtl    v23.4s, v20.4h
    sxtl2   v24.4s, v20.8h
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    fmul    v2.4s,  v21.4s, v4.4s
    fmla    v2.4s,  v22.4s, v5.4s
    fmla    v2.4s,  v23.4s, v6.4s
    fmla    v2.4s,  v24.4s, v7.4s

    /* --- Row 1, low 16 weights (reusing resident v4..v7!) --- */
    ldrb    w12, [x9, #ASMIE_OFF_MXFP4_E]
    ldur    q18, [x9, #ASMIE_OFF_MXFP4_QS]
    add     x9, x9, #ASMIE_SIZEOF_BLOCK_MXFP4
    A64_E8M0_HALF_F32 s28, w12, w13, w14, gmxf_e1

    and     v17.16b, v18.16b, v29.16b
    ushr    v18.16b, v18.16b, #4            /* save row 1 hi nibbles in v18 */
    tbl     v17.16b, {v30.16b}, v17.16b
    sxtl    v19.8h, v17.8b
    sxtl2   v20.8h, v17.16b
    sxtl    v21.4s, v19.4h
    sxtl2   v22.4s, v19.8h
    sxtl    v23.4s, v20.4h
    sxtl2   v24.4s, v20.8h
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    fmul    v3.4s,  v21.4s, v4.4s
    fmla    v3.4s,  v22.4s, v5.4s
    fmla    v3.4s,  v23.4s, v6.4s
    fmla    v3.4s,  v24.4s, v7.4s

    /* Load x[16..31] ONCE into v4..v7 for both rows */
    ldp     q4, q5, [x10], #32
    ldp     q6, q7, [x10], #32

    /* --- Row 0, high 16 weights --- */
    tbl     v16.16b, {v30.16b}, v16.16b
    sxtl    v19.8h, v16.8b
    sxtl2   v20.8h, v16.16b
    sxtl    v21.4s, v19.4h
    sxtl2   v22.4s, v19.8h
    sxtl    v23.4s, v20.4h
    sxtl2   v24.4s, v20.8h
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    fmla    v2.4s, v21.4s, v4.4s
    fmla    v2.4s, v22.4s, v5.4s
    fmla    v2.4s, v23.4s, v6.4s
    fmla    v2.4s, v24.4s, v7.4s
    fmla    v0.4s, v2.4s,  v27.s[0]

    /* --- Row 1, high 16 weights (reusing resident v4..v7!) --- */
    tbl     v18.16b, {v30.16b}, v18.16b
    sxtl    v19.8h, v18.8b
    sxtl2   v20.8h, v18.16b
    sxtl    v21.4s, v19.4h
    sxtl2   v22.4s, v19.8h
    sxtl    v23.4s, v20.4h
    sxtl2   v24.4s, v20.8h
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    fmla    v3.4s, v21.4s, v4.4s
    fmla    v3.4s, v22.4s, v5.4s
    fmla    v3.4s, v23.4s, v6.4s
    fmla    v3.4s, v24.4s, v7.4s
    fmla    v1.4s, v3.4s,  v28.s[0]

    subs    x11, x11, #1
    b.ne    ASMIE_L(gmxf_r2_blk)

    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    stp     s0, s1, [x0], #8
    sub     x3, x3, #2
    cmp     x3, #2
    b.hs    ASMIE_L(gmxf_r2)

ASMIE_L(gmxf_r1):
    cbz     x3, ASMIE_L(gmxf_exit)
    /* Single trailing odd row */
    mov     x7,  x1
    mov     x10, x2
    mov     x11, x5
    movi    v0.4s, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gmxf_r1_blk):
    ldrb    w12, [x7, #ASMIE_OFF_MXFP4_E]
    ldur    q16, [x7, #ASMIE_OFF_MXFP4_QS]
    add     x7, x7, #ASMIE_SIZEOF_BLOCK_MXFP4
    A64_E8M0_HALF_F32 s27, w12, w13, w14, gmxf_e2

    and     v17.16b, v16.16b, v29.16b
    ushr    v16.16b, v16.16b, #4
    tbl     v17.16b, {v30.16b}, v17.16b
    tbl     v16.16b, {v30.16b}, v16.16b

    sxtl    v19.8h, v17.8b
    sxtl2   v20.8h, v17.16b
    sxtl    v21.4s, v19.4h
    sxtl2   v22.4s, v19.8h
    sxtl    v23.4s, v20.4h
    sxtl2   v24.4s, v20.8h
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    ldp     q4, q5, [x10], #32
    ldp     q6, q7, [x10], #32
    fmul    v2.4s,  v21.4s, v4.4s
    fmla    v2.4s,  v22.4s, v5.4s
    fmla    v2.4s,  v23.4s, v6.4s
    fmla    v2.4s,  v24.4s, v7.4s

    sxtl    v19.8h, v16.8b
    sxtl2   v20.8h, v16.16b
    sxtl    v21.4s, v19.4h
    sxtl2   v22.4s, v19.8h
    sxtl    v23.4s, v20.4h
    sxtl2   v24.4s, v20.8h
    scvtf   v21.4s, v21.4s
    scvtf   v22.4s, v22.4s
    scvtf   v23.4s, v23.4s
    scvtf   v24.4s, v24.4s
    ldp     q4, q5, [x10], #32
    ldp     q6, q7, [x10], #32
    fmla    v2.4s, v21.4s, v4.4s
    fmla    v2.4s, v22.4s, v5.4s
    fmla    v2.4s, v23.4s, v6.4s
    fmla    v2.4s, v24.4s, v7.4s
    fmla    v0.4s, v2.4s,  v27.s[0]

    subs    x11, x11, #1
    b.ne    ASMIE_L(gmxf_r1_blk)

    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0]
    ret

ASMIE_L(gmxf_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gmxf_zero)

ASMIE_L(gmxf_exit):
    ret
ASMIE_FUNC_END asmie_gemv_mxfp4_f32_neon

/* ============================================================================
 * 4. Gated DeltaNet Linear-Time Recurrent Attention Step (Qwen3-Next)
 *    void asmie_deltanet_step_f32_neon(float *out, float *state,
 *                                      const float *q, const float *k,
 *                                      const float *v, float alpha,
 *                                      float beta, uint32_t d_k, uint32_t d_v)
 *    AAPCS64:
 *      x0 = out, x1 = state (row-major S[d_k, d_v]), x2 = q, x3 = k, x4 = v,
 *      w5 = d_k, w6 = d_v, s0 = alpha, s1 = beta
 *
 *    Register-blocked 16-column L1-hot 2-pass algorithm:
 *      For each 16-col strip j..j+15 (with 4-col and 1-col tails):
 *        Pass 1 (i=0..d_k-1): S[i,j..] *= alpha; pred[j..] += S[i,j..] * k[i]
 *        In regs            : delta[j..] = beta * (v[j..] - pred[j..])
 *        Pass 2 (i=0..d_k-1): S[i,j..] += k[i] * delta[j..];
 *                             y[j..]   += S[i,j..] * q[i]
 *        Store out[j..] = y[j..]
 *    ZERO malloc, ZERO scratch, ZERO callee-saved spills, alias-safe (out==v)!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_deltanet_step_f32_neon
    cbz     x0, ASMIE_L(dn_done)
    cbz     x1, ASMIE_L(dn_done)
    cbz     x2, ASMIE_L(dn_done)
    cbz     x3, ASMIE_L(dn_done)
    cbz     x4, ASMIE_L(dn_done)
    mov     w5, w5                          /* zero-extend d_k -> x5 */
    mov     w6, w6                          /* zero-extend d_v -> x6 */
    cbz     x5, ASMIE_L(dn_done)
    cbz     x6, ASMIE_L(dn_done)

    dup     v20.4s, v0.s[0]                 /* v20 = alpha (s20 = alpha) */
    dup     v21.4s, v1.s[0]                 /* v21 = beta  (s21 = beta)  */
    lsl     x7, x6, #2                      /* row_stride = d_v * 4 bytes */

    /* ---- 16-column strips ---- */
    cmp     x6, #16
    b.lo    ASMIE_L(dn_c4_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c16):
    /* Pass 1: S *= alpha and pred = S^T k (v0..v3 = pred[0..15]) */
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    mov     x9,  x1                         /* sp_ptr = &S[0, j] */
    mov     x10, x3                         /* kp = k */
    mov     x11, x5                         /* i_rem = d_k */

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c16_p1):
    ldr     s22, [x10], #4                  /* k[i] */
    ldp     q16, q17, [x9]
    ldp     q18, q19, [x9, #32]
    fmul    v16.4s, v16.4s, v20.4s
    fmul    v17.4s, v17.4s, v20.4s
    fmul    v18.4s, v18.4s, v20.4s
    fmul    v19.4s, v19.4s, v20.4s
    stp     q16, q17, [x9]
    stp     q18, q19, [x9, #32]
    fmla    v0.4s, v16.4s, v22.s[0]
    fmla    v1.4s, v17.4s, v22.s[0]
    fmla    v2.4s, v18.4s, v22.s[0]
    fmla    v3.4s, v19.4s, v22.s[0]
    add     x9, x9, x7
    subs    x11, x11, #1
    b.ne    ASMIE_L(dn_c16_p1)

    /* delta[0..15] = beta * (v[j..j+15] - pred[0..15]) in v0..v3 */
    ldp     q16, q17, [x4], #32
    ldp     q18, q19, [x4], #32
    fsub    v0.4s, v16.4s, v0.4s
    fsub    v1.4s, v17.4s, v1.4s
    fsub    v2.4s, v18.4s, v2.4s
    fsub    v3.4s, v19.4s, v3.4s
    fmul    v0.4s, v0.4s, v21.4s
    fmul    v1.4s, v1.4s, v21.4s
    fmul    v2.4s, v2.4s, v21.4s
    fmul    v3.4s, v3.4s, v21.4s

    /* Pass 2: S += k[i] * delta; y += S_updated * q[i] (v4..v7 = y[0..15]) */
    movi    v4.4s, #0
    movi    v5.4s, #0
    movi    v6.4s, #0
    movi    v7.4s, #0
    mov     x9,  x1                         /* sp_ptr = &S[0, j] */
    mov     x10, x3                         /* kp = k */
    mov     x12, x2                         /* qp = q */
    mov     x11, x5                         /* i_rem = d_k */

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c16_p2):
    ldr     s22, [x10], #4                  /* k[i] */
    ldr     s23, [x12], #4                  /* q[i] */
    ldp     q16, q17, [x9]
    ldp     q18, q19, [x9, #32]
    fmla    v16.4s, v0.4s, v22.s[0]
    fmla    v17.4s, v1.4s, v22.s[0]
    fmla    v18.4s, v2.4s, v22.s[0]
    fmla    v19.4s, v3.4s, v22.s[0]
    stp     q16, q17, [x9]
    stp     q18, q19, [x9, #32]
    fmla    v4.4s, v16.4s, v23.s[0]
    fmla    v5.4s, v17.4s, v23.s[0]
    fmla    v6.4s, v18.4s, v23.s[0]
    fmla    v7.4s, v19.4s, v23.s[0]
    add     x9, x9, x7
    subs    x11, x11, #1
    b.ne    ASMIE_L(dn_c16_p2)

    stp     q4, q5, [x0], #32
    stp     q6, q7, [x0], #32
    add     x1, x1, #64                     /* advance state base by 16 floats */
    sub     x6, x6, #16
    cmp     x6, #16
    b.hs    ASMIE_L(dn_c16)

    /* ---- 4-column strips ---- */
ASMIE_L(dn_c4_chk):
    cmp     x6, #4
    b.lo    ASMIE_L(dn_c1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c4):
    movi    v0.4s, #0
    mov     x9,  x1
    mov     x10, x3
    mov     x11, x5
ASMIE_ALIGN_LOOP
ASMIE_L(dn_c4_p1):
    ldr     s22, [x10], #4
    ldr     q16, [x9]
    fmul    v16.4s, v16.4s, v20.4s
    str     q16, [x9]
    fmla    v0.4s, v16.4s, v22.s[0]
    add     x9, x9, x7
    subs    x11, x11, #1
    b.ne    ASMIE_L(dn_c4_p1)

    ldr     q16, [x4], #16
    fsub    v0.4s, v16.4s, v0.4s
    fmul    v0.4s, v0.4s, v21.4s

    movi    v4.4s, #0
    mov     x9,  x1
    mov     x10, x3
    mov     x12, x2
    mov     x11, x5
ASMIE_ALIGN_LOOP
ASMIE_L(dn_c4_p2):
    ldr     s22, [x10], #4
    ldr     s23, [x12], #4
    ldr     q16, [x9]
    fmla    v16.4s, v0.4s, v22.s[0]
    str     q16, [x9]
    fmla    v4.4s, v16.4s, v23.s[0]
    add     x9, x9, x7
    subs    x11, x11, #1
    b.ne    ASMIE_L(dn_c4_p2)

    str     q4, [x0], #16
    add     x1, x1, #16
    sub     x6, x6, #4
    cmp     x6, #4
    b.hs    ASMIE_L(dn_c4)

    /* ---- 1-column scalar tail ---- */
ASMIE_L(dn_c1_chk):
    cbz     x6, ASMIE_L(dn_done)

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c1):
    fmov    s0, wzr
    mov     x9,  x1
    mov     x10, x3
    mov     x11, x5
ASMIE_ALIGN_LOOP
ASMIE_L(dn_c1_p1):
    ldr     s22, [x10], #4
    ldr     s16, [x9]
    fmul    s16, s16, s20
    str     s16, [x9]
    fmadd   s0, s16, s22, s0
    add     x9, x9, x7
    subs    x11, x11, #1
    b.ne    ASMIE_L(dn_c1_p1)

    ldr     s16, [x4], #4
    fsub    s0, s16, s0
    fmul    s0, s0, s21

    fmov    s4, wzr
    mov     x9,  x1
    mov     x10, x3
    mov     x12, x2
    mov     x11, x5
ASMIE_ALIGN_LOOP
ASMIE_L(dn_c1_p2):
    ldr     s22, [x10], #4
    ldr     s23, [x12], #4
    ldr     s16, [x9]
    fmadd   s16, s0, s22, s16
    str     s16, [x9]
    fmadd   s4, s16, s23, s4
    add     x9, x9, x7
    subs    x11, x11, #1
    b.ne    ASMIE_L(dn_c1_p2)

    str     s4, [x0], #4
    add     x1, x1, #4
    subs    x6, x6, #1
    b.ne    ASMIE_L(dn_c1)

ASMIE_L(dn_done):
    ret
ASMIE_FUNC_END asmie_deltanet_step_f32_neon

#endif /* __aarch64__ || _M_ARM64 */

ASMIE_FILE_FOOTER
