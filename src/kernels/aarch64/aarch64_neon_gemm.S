/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/aarch64/aarch64_neon_gemm.S
 *
 * Register-blocked multi-token prefill GEMM microkernels for AArch64:
 *   1. asmie_gemm_tiled_f32_a64_neon          : 8x12 NEON (24 accumulators v8..v31)
 *   2. asmie_gemm_tiled_q8_0_q8_0_a64_dotprod : 4x8 DotProd sdot (8 col accumulators)
 *   3. asmie_gemm_tiled_q4_0_q8_0_a64_dotprod : 4x8 DotProd sdot (4x nibble reuse!)
 *   4. asmie_gemm_tiled_q8_0_q8_0_a64_i8mm    : KleidiAI 8x8 I8MM smmla (16 accs!)
 *   5. asmie_gemm_tiled_q4_0_q8_0_a64_i8mm    : KleidiAI 8x8 I8MM smmla (16 accs!)
 *
 * Computes C[M, N] = A[M, K] * B[N, K]^T (or C += A * B^T if ASMIE_GEMM_FLAG_ACCUM).
 * Handles arbitrary M, N, K tails (no M=1..7 speculative cliff!) and byte strides.
 * Strict AAPCS64 (ELF BTI + Apple Silicon Mach-O portable, ZERO x18/w18 usage).
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if defined(__aarch64__) || defined(_M_ARM64)

ASMIE_FILE_HEADER

/* ============================================================================
 * 1. Register-Blocked 8x12 NEON Prefill GEMM (Baseline ARMv8.0)
 *    void asmie_gemm_tiled_f32_a64_neon(float *c, const void *a,
 *                                       const void *b, const asmie_gemm_params_t *p)
 *    x0=c, x1=a, x2=b, x3=p
 *
 * Stack scratch (2560 B, 16B aligned):
 *   [sp +    0 .. +1023] : Ap[32][8]  (32 k-steps x 8 floats = 1024 B)
 *                          (also reused as 8x12 = 384 B edge C stage buffer!)
 *   [sp + 1024 .. +2559] : Bp[32][12] (32 k-steps x 12 floats = 1536 B)
 *
 * Callee-saved GPRs:
 *   x19=c, x20=a, x21=b, x22=m, x23=n, x24=k, x25=flags, x26=ldc, x27=lda, x28=ldb
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemm_tiled_f32_a64_neon
    cbz     x3, ASMIE_L(gemm_f32_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 0
    sub     sp, sp, #2560

    mov     x19, x0                         /* C base */
    mov     x20, x1                         /* A base */
    mov     x21, x2                         /* B base */
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]    /* M */
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]    /* N */
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]    /* K */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]  /* ldc_bytes */
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]  /* lda_bytes */
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]  /* ldb_bytes */

    cbz     x22, ASMIE_L(gemm_f32_exit)
    cbz     x23, ASMIE_L(gemm_f32_exit)

    mov     x0, #0                          /* i0 = 0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gemm_i_loop):
    sub     x1, x22, x0
    cmp     x1, #8
    mov     x2, #8
    csel    x1, x2, x1, hs                  /* x1 = mr = min(8, M - i0) */

    mov     x2, #0                          /* j0 = 0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gemm_j_loop):
    sub     x3, x23, x2
    cmp     x3, #12
    mov     x4, #12
    csel    x3, x4, x3, hs                  /* x3 = nr = min(12, N - j0) */

    /* ---- Initialize 24 accumulators v8..v31 (zero or load C if ACCUM) ---- */
    tst     w25, #1
    b.ne    ASMIE_L(gemm_load_c)

    movi    v8.4s, #0
    movi    v9.4s, #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    b       ASMIE_L(gemm_k_start)

ASMIE_L(gemm_load_c):
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2              /* x4 = &C[i0, j0] */
    cmp     x1, #8
    b.ne    ASMIE_L(gemm_load_c_edge)
    cmp     x3, #12
    b.ne    ASMIE_L(gemm_load_c_edge)
    /* Fast full 8x12 load */
    ld1     {v8.4s,  v9.4s,  v10.4s}, [x4], x26
    ld1     {v11.4s, v12.4s, v13.4s}, [x4], x26
    ld1     {v14.4s, v15.4s, v16.4s}, [x4], x26
    ld1     {v17.4s, v18.4s, v19.4s}, [x4], x26
    ld1     {v20.4s, v21.4s, v22.4s}, [x4], x26
    ld1     {v23.4s, v24.4s, v25.4s}, [x4], x26
    ld1     {v26.4s, v27.4s, v28.4s}, [x4], x26
    ld1     {v29.4s, v30.4s, v31.4s}, [x4]
    b       ASMIE_L(gemm_k_start)

ASMIE_L(gemm_load_c_edge):
    /* Zero 384B stage at [sp], copy mr x nr from C, then load v8..v31 */
    mov     x5, sp
    mov     x6, #12                         /* 12 * 32B = 384B */
    movi    v0.4s, #0
ASMIE_L(gemm_lc_zero):
    stp     q0, q0, [x5], #32
    subs    x6, x6, #1
    b.ne    ASMIE_L(gemm_lc_zero)

    mov     x5, sp                          /* dst row in stage (stride 48B) */
    mov     x6, x1                          /* row cnt */
ASMIE_L(gemm_lc_r):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3                         /* col cnt */
ASMIE_L(gemm_lc_c):
    ldr     w11, [x7], #4
    str     w11, [x9], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gemm_lc_c)
    add     x4, x4, x26
    add     x5, x5, #48
    subs    x6, x6, #1
    b.ne    ASMIE_L(gemm_lc_r)

    mov     x5, sp
    ld1     {v8.4s,  v9.4s,  v10.4s}, [x5], #48
    ld1     {v11.4s, v12.4s, v13.4s}, [x5], #48
    ld1     {v14.4s, v15.4s, v16.4s}, [x5], #48
    ld1     {v17.4s, v18.4s, v19.4s}, [x5], #48
    ld1     {v20.4s, v21.4s, v22.4s}, [x5], #48
    ld1     {v23.4s, v24.4s, v25.4s}, [x5], #48
    ld1     {v26.4s, v27.4s, v28.4s}, [x5], #48
    ld1     {v29.4s, v30.4s, v31.4s}, [x5]

ASMIE_L(gemm_k_start):
    cbz     x24, ASMIE_L(gemm_store_c)
    mov     x4, #0                          /* k0 = 0 */

ASMIE_ALIGN_LOOP
ASMIE_L(gemm_k0_loop):
    sub     x5, x24, x4
    cmp     x5, #32
    mov     x6, #32
    csel    x5, x6, x5, hs                  /* x5 = kc = min(32, K - k0) */

    /* ---- Pack Ap[kc][8] at [sp + 0] (preserves v8..v31!) ---- */
    madd    x6, x0, x27, x20
    add     x6, x6, x4, lsl #2              /* x6 = &A[i0, k0] */
    mov     x7, sp                          /* dst Ap */

    cmp     x1, #8
    b.ne    ASMIE_L(gemm_pack_a_gen)
    tst     x5, #3
    b.ne    ASMIE_L(gemm_pack_a_gen)

    /* Fast NEON 4x4 transpose pack for mr == 8 and kc % 4 == 0 */
    add     x9,  x6, x27                    /* row 1 */
    add     x10, x9, x27                    /* row 2 */
    add     x11, x10, x27                   /* row 3 */
    add     x12, x11, x27                   /* row 4 */
    add     x13, x12, x27                   /* row 5 */
    add     x14, x13, x27                   /* row 6 */
    add     x15, x14, x27                   /* row 7 */
    lsr     x16, x5, #2                     /* kc / 4 */
ASMIE_ALIGN_LOOP
ASMIE_L(gemm_pa_fast):
    /* Rows 0..3 x 4 cols -> transpose into Ap[k..k+3][0..3] */
    ldr     q0, [x6],  #16
    ldr     q1, [x9],  #16
    ldr     q2, [x10], #16
    ldr     q3, [x11], #16
    trn1    v4.4s, v0.4s, v1.4s
    trn2    v5.4s, v0.4s, v1.4s
    trn1    v6.4s, v2.4s, v3.4s
    trn2    v7.4s, v2.4s, v3.4s
    trn1    v0.2d, v4.2d, v6.2d             /* k+0 rows 0..3 */
    trn1    v1.2d, v5.2d, v7.2d             /* k+1 rows 0..3 */
    trn2    v2.2d, v4.2d, v6.2d             /* k+2 rows 0..3 */
    trn2    v3.2d, v5.2d, v7.2d             /* k+3 rows 0..3 */
    str     q0, [x7, #0]
    str     q1, [x7, #32]
    str     q2, [x7, #64]
    str     q3, [x7, #96]

    /* Rows 4..7 x 4 cols -> transpose into Ap[k..k+3][4..7] */
    ldr     q0, [x12], #16
    ldr     q1, [x13], #16
    ldr     q2, [x14], #16
    ldr     q3, [x15], #16
    trn1    v4.4s, v0.4s, v1.4s
    trn2    v5.4s, v0.4s, v1.4s
    trn1    v6.4s, v2.4s, v3.4s
    trn2    v7.4s, v2.4s, v3.4s
    trn1    v0.2d, v4.2d, v6.2d             /* k+0 rows 4..7 */
    trn1    v1.2d, v5.2d, v7.2d             /* k+1 rows 4..7 */
    trn2    v2.2d, v4.2d, v6.2d             /* k+2 rows 4..7 */
    trn2    v3.2d, v5.2d, v7.2d             /* k+3 rows 4..7 */
    str     q0, [x7, #16]
    str     q1, [x7, #48]
    str     q2, [x7, #80]
    str     q3, [x7, #112]

    add     x7, x7, #128
    subs    x16, x16, #1
    b.ne    ASMIE_L(gemm_pa_fast)
    b       ASMIE_L(gemm_pack_b)

ASMIE_L(gemm_pack_a_gen):
    /* General pack Ap[kc][8]: zero Ap[0..kc-1][0..7], then copy mr rows */
    mov     x9, x7
    mov     x10, x5
    movi    v0.4s, #0
ASMIE_L(gemm_pa_zero):
    stp     q0, q0, [x9], #32
    subs    x10, x10, #1
    b.ne    ASMIE_L(gemm_pa_zero)

    mov     x9, #0                          /* r = 0..mr-1 */
ASMIE_L(gemm_pa_r):
    mov     x10, x6                         /* src = &A[i0+r, k0] */
    add     x11, x7, x9, lsl #2             /* dst = &Ap[0][r] */
    mov     x12, x5                         /* kc */
ASMIE_L(gemm_pa_k):
    ldr     w13, [x10], #4
    str     w13, [x11]
    add     x11, x11, #32
    subs    x12, x12, #1
    b.ne    ASMIE_L(gemm_pa_k)
    add     x6, x6, x27
    add     x9, x9, #1
    cmp     x9, x1
    b.lo    ASMIE_L(gemm_pa_r)

    /* ---- Pack Bp[kc][12] at [sp + 1024] (preserves v8..v31!) ---- */
ASMIE_L(gemm_pack_b):
    madd    x6, x2, x28, x21
    add     x6, x6, x4, lsl #2              /* x6 = &B[j0, k0] */
    add     x7, sp, #1024                   /* dst Bp */

    cmp     x3, #12
    b.ne    ASMIE_L(gemm_pack_b_gen)
    tst     x5, #3
    b.ne    ASMIE_L(gemm_pack_b_gen)

    /* Fast NEON 4x4 transpose pack for nr == 12 (3 groups of 4 rows) */
    mov     x17, #0                         /* group offset in Bp: 0, 16, 32 */
ASMIE_L(gemm_pb_grp):
    add     x9,  x6, x28
    add     x10, x9, x28
    add     x11, x10, x28
    add     x12, x7, x17                    /* dst + group_off */
    lsr     x16, x5, #2                     /* kc / 4 */
    mov     x13, x6
    mov     x14, x9
    mov     x15, x10
ASMIE_ALIGN_LOOP
ASMIE_L(gemm_pb_fast):
    ldr     q0, [x13], #16
    ldr     q1, [x14], #16
    ldr     q2, [x15], #16
    ldr     q3, [x11], #16
    trn1    v4.4s, v0.4s, v1.4s
    trn2    v5.4s, v0.4s, v1.4s
    trn1    v6.4s, v2.4s, v3.4s
    trn2    v7.4s, v2.4s, v3.4s
    trn1    v0.2d, v4.2d, v6.2d
    trn1    v1.2d, v5.2d, v7.2d
    trn2    v2.2d, v4.2d, v6.2d
    trn2    v3.2d, v5.2d, v7.2d
    str     q0, [x12, #0]
    str     q1, [x12, #48]
    str     q2, [x12, #96]
    str     q3, [x12, #144]
    add     x12, x12, #192
    subs    x16, x16, #1
    b.ne    ASMIE_L(gemm_pb_fast)

    add     x6, x6, x28, lsl #2             /* advance 4 rows of B */
    add     x17, x17, #16
    cmp     x17, #48
    b.lo    ASMIE_L(gemm_pb_grp)
    b       ASMIE_L(gemm_ukernel)

ASMIE_L(gemm_pack_b_gen):
    /* General pack Bp[kc][12]: zero Bp[0..kc-1][0..11], then copy nr rows */
    mov     x9, x7
    mov     x10, x5
    movi    v0.4s, #0
ASMIE_L(gemm_pb_zero):
    stp     q0, q0, [x9], #32
    str     q0, [x9], #16
    subs    x10, x10, #1
    b.ne    ASMIE_L(gemm_pb_zero)

    mov     x9, #0                          /* c = 0..nr-1 */
ASMIE_L(gemm_pb_r):
    mov     x10, x6
    add     x11, x7, x9, lsl #2
    mov     x12, x5
ASMIE_L(gemm_pb_k):
    ldr     w13, [x10], #4
    str     w13, [x11]
    add     x11, x11, #48
    subs    x12, x12, #1
    b.ne    ASMIE_L(gemm_pb_k)
    add     x6, x6, x28
    add     x9, x9, #1
    cmp     x9, x3
    b.lo    ASMIE_L(gemm_pb_r)

    /* ---- 8x12 NEON Microkernel (24 indexed FMAs = 192 FLOPs/step!) ---- */
ASMIE_L(gemm_ukernel):
    mov     x6, sp                          /* Ap */
    add     x7, sp, #1024                   /* Bp */
    mov     x9, x5                          /* kc */
ASMIE_ALIGN_LOOP
ASMIE_L(gemm_uk_k):
    ldp     q0, q1, [x6], #32               /* A[0..3, k], A[4..7, k] */
    ld1     {v4.4s, v5.4s, v6.4s}, [x7], #48 /* B[k, 0..11] */

    fmla    v8.4s,  v4.4s, v0.s[0]
    fmla    v9.4s,  v5.4s, v0.s[0]
    fmla    v10.4s, v6.4s, v0.s[0]
    fmla    v11.4s, v4.4s, v0.s[1]
    fmla    v12.4s, v5.4s, v0.s[1]
    fmla    v13.4s, v6.4s, v0.s[1]
    fmla    v14.4s, v4.4s, v0.s[2]
    fmla    v15.4s, v5.4s, v0.s[2]
    fmla    v16.4s, v6.4s, v0.s[2]
    fmla    v17.4s, v4.4s, v0.s[3]
    fmla    v18.4s, v5.4s, v0.s[3]
    fmla    v19.4s, v6.4s, v0.s[3]

    fmla    v20.4s, v4.4s, v1.s[0]
    fmla    v21.4s, v5.4s, v1.s[0]
    fmla    v22.4s, v6.4s, v1.s[0]
    fmla    v23.4s, v4.4s, v1.s[1]
    fmla    v24.4s, v5.4s, v1.s[1]
    fmla    v25.4s, v6.4s, v1.s[1]
    fmla    v26.4s, v4.4s, v1.s[2]
    fmla    v27.4s, v5.4s, v1.s[2]
    fmla    v28.4s, v6.4s, v1.s[2]
    fmla    v29.4s, v4.4s, v1.s[3]
    fmla    v30.4s, v5.4s, v1.s[3]
    fmla    v31.4s, v6.4s, v1.s[3]

    subs    x9, x9, #1
    b.ne    ASMIE_L(gemm_uk_k)

    add     x4, x4, x5
    cmp     x4, x24
    b.lo    ASMIE_L(gemm_k0_loop)

    /* ---- Store 8x12 tile v8..v31 to C[i0..i0+mr-1, j0..j0+nr-1] ---- */
ASMIE_L(gemm_store_c):
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2              /* &C[i0, j0] */
    cmp     x1, #8
    b.ne    ASMIE_L(gemm_store_c_edge)
    cmp     x3, #12
    b.ne    ASMIE_L(gemm_store_c_edge)

    st1     {v8.4s,  v9.4s,  v10.4s}, [x4], x26
    st1     {v11.4s, v12.4s, v13.4s}, [x4], x26
    st1     {v14.4s, v15.4s, v16.4s}, [x4], x26
    st1     {v17.4s, v18.4s, v19.4s}, [x4], x26
    st1     {v20.4s, v21.4s, v22.4s}, [x4], x26
    st1     {v23.4s, v24.4s, v25.4s}, [x4], x26
    st1     {v26.4s, v27.4s, v28.4s}, [x4], x26
    st1     {v29.4s, v30.4s, v31.4s}, [x4]
    b       ASMIE_L(gemm_j_next)

ASMIE_L(gemm_store_c_edge):
    mov     x5, sp
    st1     {v8.4s,  v9.4s,  v10.4s}, [x5], #48
    st1     {v11.4s, v12.4s, v13.4s}, [x5], #48
    st1     {v14.4s, v15.4s, v16.4s}, [x5], #48
    st1     {v17.4s, v18.4s, v19.4s}, [x5], #48
    st1     {v20.4s, v21.4s, v22.4s}, [x5], #48
    st1     {v23.4s, v24.4s, v25.4s}, [x5], #48
    st1     {v26.4s, v27.4s, v28.4s}, [x5], #48
    st1     {v29.4s, v30.4s, v31.4s}, [x5]

    mov     x5, sp
    mov     x6, x1                          /* row cnt */
ASMIE_L(gemm_sc_r):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3                         /* col cnt */
ASMIE_L(gemm_sc_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gemm_sc_c)
    add     x4, x4, x26
    add     x5, x5, #48
    subs    x6, x6, #1
    b.ne    ASMIE_L(gemm_sc_r)

ASMIE_L(gemm_j_next):
    add     x2, x2, #12
    cmp     x2, x23
    b.lo    ASMIE_L(gemm_j_loop)

    add     x0, x0, #8
    cmp     x0, x22
    b.lo    ASMIE_L(gemm_i_loop)

ASMIE_L(gemm_f32_exit):
    add     sp, sp, #2560
    ASMIE_A64_EPILOGUE 5, 4, 0, 0
ASMIE_L(gemm_f32_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_f32_a64_neon

/* ============================================================================
 * 2. Wide 4x8 DotProd (sdot) Prefill Tiled Quantized GEMM (Q8_0 & Q4_0)
 *    Holds 8 column-oriented FP32 accumulators v8..v15 (v(8+c) = C[0..3, c]).
 *    Loads 4 A blocks ONCE into v16..v23 and reuses them across 8 B rows!
 *    Handles M=1..3 & N=1..7 tails cleanly (zero speculative cliff!).
 * ============================================================================ */
ASMIE_A64_EXT_DOTPROD

/* DotProd 4x8 Q8_0 column helper: dots resident A rows v16..v23 (da in v0.4s)
 * against B column at [sp + \b_off] + x14, accumulating into \acc.4s. */
.macro A64_DOT4X8_Q8_COL b_off, acc
    ldr     x9, [sp, #\b_off]
    add     x9, x9, x14
    ldr     h1, [x9], #2
    fcvt    s1, h1
    ldp     q24, q25, [x9]
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    sdot    v26.4s, v16.16b, v24.16b
    sdot    v26.4s, v17.16b, v25.16b
    sdot    v27.4s, v18.16b, v24.16b
    sdot    v27.4s, v19.16b, v25.16b
    sdot    v28.4s, v20.16b, v24.16b
    sdot    v28.4s, v21.16b, v25.16b
    sdot    v29.4s, v22.16b, v24.16b
    sdot    v29.4s, v23.16b, v25.16b
    addp    v26.4s, v26.4s, v27.4s
    addp    v28.4s, v28.4s, v29.4s
    addp    v26.4s, v26.4s, v28.4s
    scvtf   v26.4s, v26.4s
    fmul    v27.4s, v0.4s, v1.s[0]
    fmla    \acc\().4s, v26.4s, v27.4s
.endm

/* DotProd 4x8 Q4_0 column helper: unpacks B nibbles ONCE using v2=#0x0f, v3=#8
 * and reuses unpacked signed int8 weights across all 4 A rows v16..v23! */
.macro A64_DOT4X8_Q4_COL b_off, acc
    ldr     x9, [sp, #\b_off]
    add     x9, x9, x14
    ldr     h1, [x9], #2
    fcvt    s1, h1
    ldr     q25, [x9]
    and     v24.16b, v25.16b, v2.16b
    ushr    v25.16b, v25.16b, #4
    sub     v24.16b, v24.16b, v3.16b
    sub     v25.16b, v25.16b, v3.16b
    movi    v26.4s, #0
    movi    v27.4s, #0
    movi    v28.4s, #0
    movi    v29.4s, #0
    sdot    v26.4s, v16.16b, v24.16b
    sdot    v26.4s, v17.16b, v25.16b
    sdot    v27.4s, v18.16b, v24.16b
    sdot    v27.4s, v19.16b, v25.16b
    sdot    v28.4s, v20.16b, v24.16b
    sdot    v28.4s, v21.16b, v25.16b
    sdot    v29.4s, v22.16b, v24.16b
    sdot    v29.4s, v23.16b, v25.16b
    addp    v26.4s, v26.4s, v27.4s
    addp    v28.4s, v28.4s, v29.4s
    addp    v26.4s, v26.4s, v28.4s
    scvtf   v26.4s, v26.4s
    fmul    v27.4s, v0.4s, v1.s[0]
    fmla    \acc\().4s, v26.4s, v27.4s
.endm

/*
 * void asmie_gemm_tiled_q8_0_q8_0_a64_dotprod(float *c, const void *a_q8,
 *                                             const void *b_q8,
 *                                             const asmie_gemm_params_t *p)
 */
ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q8_0_q8_0_a64_dotprod
    cbz     x0, ASMIE_L(gq8d_null)
    cbz     x3, ASMIE_L(gq8d_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 0
    sub     sp, sp, #128

    mov     x19, x0                         /* C */
    mov     x20, x1                         /* A */
    mov     x21, x2                         /* B */
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #5                    /* nb = K / 32 */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq8d_done)
    cbz     x23, ASMIE_L(gq8d_done)

    /* Default zero strides cleanly */
    cbnz    x26, ASMIE_L(gq8d_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gq8d_ldc_ok):
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x4, x24, x4
    cbnz    x27, ASMIE_L(gq8d_lda_ok)
    mov     x27, x4
ASMIE_L(gq8d_lda_ok):
    cbnz    x28, ASMIE_L(gq8d_ldb_ok)
    mov     x28, x4
ASMIE_L(gq8d_ldb_ok):

    cbz     x24, ASMIE_L(gq8d_zero_c)
    cbz     x20, ASMIE_L(gq8d_zero_c)
    cbz     x21, ASMIE_L(gq8d_zero_c)

    mov     x0, #0                          /* i0 = 0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq8d_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs                  /* x1 = mr = min(4, M - i0) */

    mov     x2, #0                          /* j0 = 0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq8d_j_loop):
    sub     x3, x23, x2
    cmp     x3, #8
    mov     x4, #8
    csel    x3, x4, x3, hs                  /* x3 = nr = min(8, N - j0) */

    /* Build clamped A row pointers [sp + 0..31] */
    madd    x4, x0, x27, x20
    cmp     x1, #1
    add     x5, x4, x27
    csel    x5, x5, x4, hi
    cmp     x1, #2
    add     x6, x5, x27
    csel    x6, x6, x4, hi
    cmp     x1, #3
    add     x7, x6, x27
    csel    x7, x7, x4, hi
    stp     x4, x5, [sp, #0]
    stp     x6, x7, [sp, #16]

    /* Build clamped B row pointers [sp + 32..95] */
    madd    x4, x2, x28, x21
    cmp     x3, #1
    add     x5, x4, x28
    csel    x5, x5, x4, hi
    cmp     x3, #2
    add     x6, x5, x28
    csel    x6, x6, x4, hi
    cmp     x3, #3
    add     x7, x6, x28
    csel    x7, x7, x4, hi
    stp     x4, x5, [sp, #32]
    stp     x6, x7, [sp, #48]

    cmp     x3, #4
    add     x9, x7, x28
    csel    x9, x9, x4, hi
    cmp     x3, #5
    add     x10, x9, x28
    csel    x10, x10, x4, hi
    cmp     x3, #6
    add     x11, x10, x28
    csel    x11, x11, x4, hi
    cmp     x3, #7
    add     x15, x11, x28
    csel    x15, x15, x4, hi
    stp     x9, x10, [sp, #64]
    stp     x11, x15, [sp, #80]

    /* Zero 8 column-oriented FP32 accumulators v8..v15 */
    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0

    mov     x12, x24                        /* rem nb */
    mov     x13, #0                         /* A block byte offset */
    mov     x14, #0                         /* B block byte offset */

ASMIE_ALIGN_LOOP
ASMIE_L(gq8d_k_loop):
    /* Load 4 A rows ONCE into v16..v23 and da[0..3] into v0.4s */
    ldp     x4, x5, [sp, #0]
    ldp     x6, x7, [sp, #16]
    add     x4, x4, x13
    add     x5, x5, x13
    add     x6, x6, x13
    add     x7, x7, x13
    ldr     h0, [x4], #2
    fcvt    s0, h0
    ldp     q16, q17, [x4]
    ldr     h4, [x5], #2
    fcvt    s4, h4
    ins     v0.s[1], v4.s[0]
    ldp     q18, q19, [x5]
    ldr     h5, [x6], #2
    fcvt    s5, h5
    ins     v0.s[2], v5.s[0]
    ldp     q20, q21, [x6]
    ldr     h6, [x7], #2
    fcvt    s6, h6
    ins     v0.s[3], v6.s[0]
    ldp     q22, q23, [x7]

    /* 8 B columns against all 4 resident A rows (32 dot products / K-block!) */
    A64_DOT4X8_Q8_COL 32, v8
    A64_DOT4X8_Q8_COL 40, v9
    A64_DOT4X8_Q8_COL 48, v10
    A64_DOT4X8_Q8_COL 56, v11
    A64_DOT4X8_Q8_COL 64, v12
    A64_DOT4X8_Q8_COL 72, v13
    A64_DOT4X8_Q8_COL 80, v14
    A64_DOT4X8_Q8_COL 88, v15

    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_0
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_Q8_0
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq8d_k_loop)

    /* Transpose 2x 4x4: v8..v11 -> rows 0..3 cols 0..3, v12..v15 -> cols 4..7 */
    trn1    v16.4s, v8.4s,  v9.4s
    trn2    v17.4s, v8.4s,  v9.4s
    trn1    v18.4s, v10.4s, v11.4s
    trn2    v19.4s, v10.4s, v11.4s
    trn1    v8.2d,  v16.2d, v18.2d
    trn1    v9.2d,  v17.2d, v19.2d
    trn2    v10.2d, v16.2d, v18.2d
    trn2    v11.2d, v17.2d, v19.2d

    trn1    v16.4s, v12.4s, v13.4s
    trn2    v17.4s, v12.4s, v13.4s
    trn1    v18.4s, v14.4s, v15.4s
    trn2    v19.4s, v14.4s, v15.4s
    trn1    v12.2d, v16.2d, v18.2d
    trn1    v13.2d, v17.2d, v19.2d
    trn2    v14.2d, v16.2d, v18.2d
    trn2    v15.2d, v17.2d, v19.2d

    /* Store 4x8 tile (fast path for full 4x8; staged for mr < 4 || nr < 8) */
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    cmp     x1, #4
    b.ne    ASMIE_L(gq8d_st_edge)
    cmp     x3, #8
    b.ne    ASMIE_L(gq8d_st_edge)

    tst     w25, #1
    b.ne    ASMIE_L(gq8d_st_full_acc)
    stp     q8,  q12, [x4]
    add     x4, x4, x26
    stp     q9,  q13, [x4]
    add     x4, x4, x26
    stp     q10, q14, [x4]
    add     x4, x4, x26
    stp     q11, q15, [x4]
    b       ASMIE_L(gq8d_j_next)

ASMIE_L(gq8d_st_full_acc):
    ldp     q0, q1, [x4]
    fadd    v8.4s,  v8.4s,  v0.4s
    fadd    v12.4s, v12.4s, v1.4s
    stp     q8, q12, [x4]
    add     x4, x4, x26
    ldp     q0, q1, [x4]
    fadd    v9.4s,  v9.4s,  v0.4s
    fadd    v13.4s, v13.4s, v1.4s
    stp     q9, q13, [x4]
    add     x4, x4, x26
    ldp     q0, q1, [x4]
    fadd    v10.4s, v10.4s, v0.4s
    fadd    v14.4s, v14.4s, v1.4s
    stp     q10, q14, [x4]
    add     x4, x4, x26
    ldp     q0, q1, [x4]
    fadd    v11.4s, v11.4s, v0.4s
    fadd    v15.4s, v15.4s, v1.4s
    stp     q11, q15, [x4]
    b       ASMIE_L(gq8d_j_next)

ASMIE_L(gq8d_st_edge):
    stp     q8,  q12, [sp, #0]
    stp     q9,  q13, [sp, #32]
    stp     q10, q14, [sp, #64]
    stp     q11, q15, [sp, #96]
    mov     x5, sp                          /* src row (stride 32B) */
    mov     x6, x1                          /* row cnt */
ASMIE_L(gq8d_se_r):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3                         /* col cnt */
    tst     w25, #1
    b.ne    ASMIE_L(gq8d_se_ca)
ASMIE_L(gq8d_se_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq8d_se_c)
    b       ASMIE_L(gq8d_se_rn)
ASMIE_L(gq8d_se_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq8d_se_ca)
ASMIE_L(gq8d_se_rn):
    add     x4, x4, x26
    add     x5, x5, #32
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq8d_se_r)

ASMIE_L(gq8d_j_next):
    add     x2, x2, #8
    cmp     x2, x23
    b.lo    ASMIE_L(gq8d_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gq8d_i_loop)
    b       ASMIE_L(gq8d_done)

ASMIE_L(gq8d_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gq8d_done)
    mov     x0, #0
ASMIE_L(gq8d_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gq8d_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gq8d_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gq8d_zc_r)

ASMIE_L(gq8d_done):
    add     sp, sp, #128
    ASMIE_A64_EPILOGUE 5, 4, 0, 0
ASMIE_L(gq8d_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q8_0_q8_0_a64_dotprod

/*
 * void asmie_gemm_tiled_q4_0_q8_0_a64_dotprod(float *c, const void *a_q8,
 *                                             const void *b_q4,
 *                                             const asmie_gemm_params_t *p)
 */
ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_0_q8_0_a64_dotprod
    cbz     x0, ASMIE_L(gq4d_null)
    cbz     x3, ASMIE_L(gq4d_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 0
    sub     sp, sp, #128

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #5                    /* nb = K / 32 */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq4d_done)
    cbz     x23, ASMIE_L(gq4d_done)

    cbnz    x26, ASMIE_L(gq4d_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gq4d_ldc_ok):
    cbnz    x27, ASMIE_L(gq4d_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x27, x24, x4
ASMIE_L(gq4d_lda_ok):
    cbnz    x28, ASMIE_L(gq4d_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q4_0
    mul     x28, x24, x4
ASMIE_L(gq4d_ldb_ok):

    cbz     x24, ASMIE_L(gq4d_zero_c)
    cbz     x20, ASMIE_L(gq4d_zero_c)
    cbz     x21, ASMIE_L(gq4d_zero_c)

    movi    v2.16b, #0x0f                   /* nibble mask (persistent) */
    movi    v3.16b, #8                      /* zero-point 8 (persistent) */

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4d_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs                  /* mr = min(4, M - i0) */

    mov     x2, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4d_j_loop):
    sub     x3, x23, x2
    cmp     x3, #8
    mov     x4, #8
    csel    x3, x4, x3, hs                  /* nr = min(8, N - j0) */

    madd    x4, x0, x27, x20
    cmp     x1, #1
    add     x5, x4, x27
    csel    x5, x5, x4, hi
    cmp     x1, #2
    add     x6, x5, x27
    csel    x6, x6, x4, hi
    cmp     x1, #3
    add     x7, x6, x27
    csel    x7, x7, x4, hi
    stp     x4, x5, [sp, #0]
    stp     x6, x7, [sp, #16]

    madd    x4, x2, x28, x21
    cmp     x3, #1
    add     x5, x4, x28
    csel    x5, x5, x4, hi
    cmp     x3, #2
    add     x6, x5, x28
    csel    x6, x6, x4, hi
    cmp     x3, #3
    add     x7, x6, x28
    csel    x7, x7, x4, hi
    stp     x4, x5, [sp, #32]
    stp     x6, x7, [sp, #48]

    cmp     x3, #4
    add     x9, x7, x28
    csel    x9, x9, x4, hi
    cmp     x3, #5
    add     x10, x9, x28
    csel    x10, x10, x4, hi
    cmp     x3, #6
    add     x11, x10, x28
    csel    x11, x11, x4, hi
    cmp     x3, #7
    add     x15, x11, x28
    csel    x15, x15, x4, hi
    stp     x9, x10, [sp, #64]
    stp     x11, x15, [sp, #80]

    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0

    mov     x12, x24
    mov     x13, #0                         /* A byte offset (Q8_0: +34) */
    mov     x14, #0                         /* B byte offset (Q4_0: +18) */

ASMIE_ALIGN_LOOP
ASMIE_L(gq4d_k_loop):
    ldp     x4, x5, [sp, #0]
    ldp     x6, x7, [sp, #16]
    add     x4, x4, x13
    add     x5, x5, x13
    add     x6, x6, x13
    add     x7, x7, x13
    ldr     h0, [x4], #2
    fcvt    s0, h0
    ldp     q16, q17, [x4]
    ldr     h4, [x5], #2
    fcvt    s4, h4
    ins     v0.s[1], v4.s[0]
    ldp     q18, q19, [x5]
    ldr     h5, [x6], #2
    fcvt    s5, h5
    ins     v0.s[2], v5.s[0]
    ldp     q20, q21, [x6]
    ldr     h6, [x7], #2
    fcvt    s6, h6
    ins     v0.s[3], v6.s[0]
    ldp     q22, q23, [x7]

    A64_DOT4X8_Q4_COL 32, v8
    A64_DOT4X8_Q4_COL 40, v9
    A64_DOT4X8_Q4_COL 48, v10
    A64_DOT4X8_Q4_COL 56, v11
    A64_DOT4X8_Q4_COL 64, v12
    A64_DOT4X8_Q4_COL 72, v13
    A64_DOT4X8_Q4_COL 80, v14
    A64_DOT4X8_Q4_COL 88, v15

    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_0
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_Q4_0
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq4d_k_loop)

    /* Transpose 2x 4x4 into row-major C */
    trn1    v16.4s, v8.4s,  v9.4s
    trn2    v17.4s, v8.4s,  v9.4s
    trn1    v18.4s, v10.4s, v11.4s
    trn2    v19.4s, v10.4s, v11.4s
    trn1    v8.2d,  v16.2d, v18.2d
    trn1    v9.2d,  v17.2d, v19.2d
    trn2    v10.2d, v16.2d, v18.2d
    trn2    v11.2d, v17.2d, v19.2d

    trn1    v16.4s, v12.4s, v13.4s
    trn2    v17.4s, v12.4s, v13.4s
    trn1    v18.4s, v14.4s, v15.4s
    trn2    v19.4s, v14.4s, v15.4s
    trn1    v12.2d, v16.2d, v18.2d
    trn1    v13.2d, v17.2d, v19.2d
    trn2    v14.2d, v16.2d, v18.2d
    trn2    v15.2d, v17.2d, v19.2d

    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    cmp     x1, #4
    b.ne    ASMIE_L(gq4d_st_edge)
    cmp     x3, #8
    b.ne    ASMIE_L(gq4d_st_edge)

    tst     w25, #1
    b.ne    ASMIE_L(gq4d_st_full_acc)
    stp     q8,  q12, [x4]
    add     x4, x4, x26
    stp     q9,  q13, [x4]
    add     x4, x4, x26
    stp     q10, q14, [x4]
    add     x4, x4, x26
    stp     q11, q15, [x4]
    b       ASMIE_L(gq4d_j_next)

ASMIE_L(gq4d_st_full_acc):
    ldp     q0, q1, [x4]
    fadd    v8.4s,  v8.4s,  v0.4s
    fadd    v12.4s, v12.4s, v1.4s
    stp     q8, q12, [x4]
    add     x4, x4, x26
    ldp     q0, q1, [x4]
    fadd    v9.4s,  v9.4s,  v0.4s
    fadd    v13.4s, v13.4s, v1.4s
    stp     q9, q13, [x4]
    add     x4, x4, x26
    ldp     q0, q1, [x4]
    fadd    v10.4s, v10.4s, v0.4s
    fadd    v14.4s, v14.4s, v1.4s
    stp     q10, q14, [x4]
    add     x4, x4, x26
    ldp     q0, q1, [x4]
    fadd    v11.4s, v11.4s, v0.4s
    fadd    v15.4s, v15.4s, v1.4s
    stp     q11, q15, [x4]
    b       ASMIE_L(gq4d_j_next)

ASMIE_L(gq4d_st_edge):
    stp     q8,  q12, [sp, #0]
    stp     q9,  q13, [sp, #32]
    stp     q10, q14, [sp, #64]
    stp     q11, q15, [sp, #96]
    mov     x5, sp
    mov     x6, x1
ASMIE_L(gq4d_se_r):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gq4d_se_ca)
ASMIE_L(gq4d_se_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq4d_se_c)
    b       ASMIE_L(gq4d_se_rn)
ASMIE_L(gq4d_se_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq4d_se_ca)
ASMIE_L(gq4d_se_rn):
    add     x4, x4, x26
    add     x5, x5, #32
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4d_se_r)

ASMIE_L(gq4d_j_next):
    add     x2, x2, #8
    cmp     x2, x23
    b.lo    ASMIE_L(gq4d_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gq4d_i_loop)
    b       ASMIE_L(gq4d_done)

ASMIE_L(gq4d_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gq4d_done)
    mov     x0, #0
ASMIE_L(gq4d_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gq4d_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gq4d_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gq4d_zc_r)

ASMIE_L(gq4d_done):
    add     sp, sp, #128
    ASMIE_A64_EPILOGUE 5, 4, 0, 0
ASMIE_L(gq4d_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q4_0_q8_0_a64_dotprod

/* ============================================================================
 * 3. KleidiAI-Grade 8x8 I8MM (smmla) Prefill Tiled Quantized GEMM
 *    Holds ALL 16 FP32 v accumulators v8..v23 (4x4 grid of 2x2 smmla tiles)!
 *    Each 32-elem K-block executes 64 smmla insns = 2,048 int8 MACs with 8x
 *    activation and 8x weight reuse!
 *    Dynamic A-pair dispatch (np_a = (mr+1)>>1 in 1..4) reads B weights ONCE
 *    for every M=1..8 tail -> ZERO speculative cliff!
 *
 *    Stack frame (720 B, L1-hot, all x-offsets <= 504 & q-offsets <= 1008):
 *      [sp +   0 ..  +63] : a_ptrs[8] (clamped A row pointers)
 *      [sp +  64 .. +127] : b_ptrs[8] (clamped B row pointers)
 *      [sp + 128 .. +383] : A_p[4 pairs][4 chunks of 2x8] (reused as C_stage)
 *      [sp + 384 .. +639] : B_p[4 chunks][4 B-pairs of 2x8] (chunk-major!)
 *      [sp + 640 .. +703] : da_vec[4] ([da_e, da_e, da_o, da_o])
 *    (db_vec[0..3] live directly in v28..v31 across all 4 A-pairs!)
 * ============================================================================ */
ASMIE_A64_EXT_I8MM

/* Pack 1 Q8_0 A-pair (2 rows) at [sp + ptr_off] + x13 -> A_p[a_off] + da_vec[da_off] */
.macro A64_I8MM_PACK_APAIR ptr_off, a_off0, a_off32, da_off
    ldp     x4, x5, [sp, #\ptr_off]
    add     x4, x4, x13
    add     x5, x5, x13
    ldr     h0, [x4], #2
    fcvt    s0, h0
    ldp     q1, q2, [x4]
    ldr     h3, [x5], #2
    fcvt    s3, h3
    ldp     q4, q5, [x5]
    zip1    v6.2d, v1.2d, v4.2d
    zip2    v7.2d, v1.2d, v4.2d
    stp     q6, q7, [sp, #\a_off0]
    zip1    v6.2d, v2.2d, v5.2d
    zip2    v7.2d, v2.2d, v5.2d
    stp     q6, q7, [sp, #\a_off32]
    ins     v0.s[1], v0.s[0]
    ins     v0.s[2], v3.s[0]
    ins     v0.s[3], v3.s[0]
    str     q0, [sp, #\da_off]
.endm

/* Pack 1 Q8_0 B-pair (2 cols) -> chunk-major B_p[c][q] + db_vec directly into \db_v */
.macro A64_I8MM_PACK_BPAIR_Q8 ptr_off, c0_off, c1_off, c2_off, c3_off, db_v
    ldp     x4, x5, [sp, #\ptr_off]
    add     x4, x4, x14
    add     x5, x5, x14
    ldr     h0, [x4], #2
    fcvt    s0, h0
    ldp     q1, q2, [x4]
    ldr     h3, [x5], #2
    fcvt    s3, h3
    ldp     q4, q5, [x5]
    zip1    v6.2d, v1.2d, v4.2d
    zip2    v7.2d, v1.2d, v4.2d
    str     q6, [sp, #\c0_off]
    str     q7, [sp, #\c1_off]
    zip1    v6.2d, v2.2d, v5.2d
    zip2    v7.2d, v2.2d, v5.2d
    str     q6, [sp, #\c2_off]
    str     q7, [sp, #\c3_off]
    ins     v0.s[1], v3.s[0]
    ins     v0.d[1], v0.d[0]
    mov     \db_v\().16b, v0.16b
.endm

/* Pack 1 Q4_0 B-pair (2 cols, unpack nibbles ONCE for all 8 A rows!)
 * Requires v26.16b = #0x0f, v27.16b = #8. */
.macro A64_I8MM_PACK_BPAIR_Q4 ptr_off, c0_off, c1_off, c2_off, c3_off, db_v
    ldp     x4, x5, [sp, #\ptr_off]
    add     x4, x4, x14
    add     x5, x5, x14
    ldr     h0, [x4], #2
    fcvt    s0, h0
    ldr     q24, [x4]
    and     v1.16b, v24.16b, v26.16b
    ushr    v2.16b, v24.16b, #4
    sub     v1.16b, v1.16b, v27.16b
    sub     v2.16b, v2.16b, v27.16b
    ldr     h3, [x5], #2
    fcvt    s3, h3
    ldr     q25, [x5]
    and     v4.16b, v25.16b, v26.16b
    ushr    v5.16b, v25.16b, #4
    sub     v4.16b, v4.16b, v27.16b
    sub     v5.16b, v5.16b, v27.16b
    zip1    v6.2d, v1.2d, v4.2d
    zip2    v7.2d, v1.2d, v4.2d
    str     q6, [sp, #\c0_off]
    str     q7, [sp, #\c1_off]
    zip1    v6.2d, v2.2d, v5.2d
    zip2    v7.2d, v2.2d, v5.2d
    str     q6, [sp, #\c2_off]
    str     q7, [sp, #\c3_off]
    ins     v0.s[1], v3.s[0]
    ins     v0.d[1], v0.d[0]
    mov     \db_v\().16b, v0.16b
.endm

/* Execute 16 smmla insns (512 MACs) for 1 A-pair against all 4 B-pairs (8 cols)
 * and scale-accumulate into FP32 2x2 accumulators acc0..acc3.
 * Uses v28..v31 = db_vec[0..3]; touches ONLY v0..v7, v24..v27, and acc0..acc3! */
.macro A64_I8MM_APAIR a_off0, a_off32, da_off, acc0, acc1, acc2, acc3
    ldp     q4, q5, [sp, #\a_off0]
    ldp     q6, q7, [sp, #\a_off32]
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

    ldp     q24, q25, [sp, #384]
    ldp     q26, q27, [sp, #416]
    smmla   v0.4s, v4.16b, v24.16b
    smmla   v1.4s, v4.16b, v25.16b
    smmla   v2.4s, v4.16b, v26.16b
    smmla   v3.4s, v4.16b, v27.16b

    ldp     q24, q25, [sp, #448]
    ldp     q26, q27, [sp, #480]
    smmla   v0.4s, v5.16b, v24.16b
    smmla   v1.4s, v5.16b, v25.16b
    smmla   v2.4s, v5.16b, v26.16b
    smmla   v3.4s, v5.16b, v27.16b

    ldp     q24, q25, [sp, #512]
    ldp     q26, q27, [sp, #544]
    smmla   v0.4s, v6.16b, v24.16b
    smmla   v1.4s, v6.16b, v25.16b
    smmla   v2.4s, v6.16b, v26.16b
    smmla   v3.4s, v6.16b, v27.16b

    ldp     q24, q25, [sp, #576]
    ldp     q26, q27, [sp, #608]
    smmla   v0.4s, v7.16b, v24.16b
    smmla   v1.4s, v7.16b, v25.16b
    smmla   v2.4s, v7.16b, v26.16b
    smmla   v3.4s, v7.16b, v27.16b

    ldr     q4, [sp, #\da_off]
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    fmul    v24.4s, v4.4s, v28.4s
    fmul    v25.4s, v4.4s, v29.4s
    fmul    v26.4s, v4.4s, v30.4s
    fmul    v27.4s, v4.4s, v31.4s
    fmla    \acc0\().4s, v0.4s, v24.4s
    fmla    \acc1\().4s, v1.4s, v25.4s
    fmla    \acc2\().4s, v2.4s, v26.4s
    fmla    \acc3\().4s, v3.4s, v27.4s
.endm

/* De-interleave 4x 2x2 smmla accumulators into 2 contiguous 8-float rows in [sp + off] */
.macro A64_I8MM_UNPACK_2ROWS acc0, acc1, acc2, acc3, st_off0, st_off32
    uzp1    v0.2d, \acc0\().2d, \acc1\().2d
    uzp1    v1.2d, \acc2\().2d, \acc3\().2d
    uzp2    v2.2d, \acc0\().2d, \acc1\().2d
    uzp2    v3.2d, \acc2\().2d, \acc3\().2d
    stp     q0, q1, [sp, #\st_off0]
    stp     q2, q3, [sp, #\st_off32]
.endm

/*
 * void asmie_gemm_tiled_q8_0_q8_0_a64_i8mm(float *c, const void *a_q8,
 *                                          const void *b_q8,
 *                                          const asmie_gemm_params_t *p)
 */
ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q8_0_q8_0_a64_i8mm
    cbz     x0, ASMIE_L(gq8m_null)
    cbz     x3, ASMIE_L(gq8m_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 0
    sub     sp, sp, #720

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #5                    /* nb = K / 32 */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq8m_done)
    cbz     x23, ASMIE_L(gq8m_done)

    cbnz    x26, ASMIE_L(gq8m_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gq8m_ldc_ok):
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x4, x24, x4
    cbnz    x27, ASMIE_L(gq8m_lda_ok)
    mov     x27, x4
ASMIE_L(gq8m_lda_ok):
    cbnz    x28, ASMIE_L(gq8m_ldb_ok)
    mov     x28, x4
ASMIE_L(gq8m_ldb_ok):

    cbz     x24, ASMIE_L(gq8m_zero_c)
    cbz     x20, ASMIE_L(gq8m_zero_c)
    cbz     x21, ASMIE_L(gq8m_zero_c)

    mov     x0, #0                          /* i0 = 0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq8m_i_loop):
    sub     x1, x22, x0
    cmp     x1, #8
    mov     x4, #8
    csel    x1, x4, x1, hs                  /* x1 = mr = min(8, M - i0) */

    /* Build clamped a_ptrs[0..7] at [sp + 0..63] ONCE per i0 */
    madd    x4, x0, x27, x20
    cmp     x1, #1
    add     x5, x4, x27
    csel    x5, x5, x4, hi
    cmp     x1, #2
    add     x6, x5, x27
    csel    x6, x6, x4, hi
    cmp     x1, #3
    add     x7, x6, x27
    csel    x7, x7, x4, hi
    stp     x4, x5, [sp, #0]
    stp     x6, x7, [sp, #16]

    cmp     x1, #4
    add     x9, x7, x27
    csel    x9, x9, x4, hi
    cmp     x1, #5
    add     x10, x9, x27
    csel    x10, x10, x4, hi
    cmp     x1, #6
    add     x11, x10, x27
    csel    x11, x11, x4, hi
    cmp     x1, #7
    add     x15, x11, x27
    csel    x15, x15, x4, hi
    stp     x9, x10, [sp, #32]
    stp     x11, x15, [sp, #48]

    mov     x2, #0                          /* j0 = 0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq8m_j_loop):
    sub     x3, x23, x2
    cmp     x3, #8
    mov     x4, #8
    csel    x3, x4, x3, hs                  /* x3 = nr = min(8, N - j0) */

    /* Build clamped b_ptrs[0..7] at [sp + 64..127] */
    madd    x4, x2, x28, x21
    cmp     x3, #1
    add     x5, x4, x28
    csel    x5, x5, x4, hi
    cmp     x3, #2
    add     x6, x5, x28
    csel    x6, x6, x4, hi
    cmp     x3, #3
    add     x7, x6, x28
    csel    x7, x7, x4, hi
    stp     x4, x5, [sp, #64]
    stp     x6, x7, [sp, #80]

    cmp     x3, #4
    add     x9, x7, x28
    csel    x9, x9, x4, hi
    cmp     x3, #5
    add     x10, x9, x28
    csel    x10, x10, x4, hi
    cmp     x3, #6
    add     x11, x10, x28
    csel    x11, x11, x4, hi
    cmp     x3, #7
    add     x15, x11, x28
    csel    x15, x15, x4, hi
    stp     x9, x10, [sp, #96]
    stp     x11, x15, [sp, #112]

    /* Zero all 16 FP32 v accumulators v8..v23 */
    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0

    mov     x12, x24                        /* rem nb */
    mov     x13, #0                         /* A byte offset */
    mov     x14, #0                         /* B byte offset */

ASMIE_ALIGN_LOOP
ASMIE_L(gq8m_k_loop):
    /* Step 1: Pack active A-pairs (skipping unused pairs when mr < 7!) */
    A64_I8MM_PACK_APAIR 0,  128, 160, 640
    cmp     x1, #2
    b.ls    ASMIE_L(gq8m_pack_b)
    A64_I8MM_PACK_APAIR 16, 192, 224, 656
    cmp     x1, #4
    b.ls    ASMIE_L(gq8m_pack_b)
    A64_I8MM_PACK_APAIR 32, 256, 288, 672
    cmp     x1, #6
    b.ls    ASMIE_L(gq8m_pack_b)
    A64_I8MM_PACK_APAIR 48, 320, 352, 688

ASMIE_L(gq8m_pack_b):
    /* Step 2: Pack 8 B rows ONCE into chunk-major B_p + db_vec in v28..v31 */
    A64_I8MM_PACK_BPAIR_Q8 64,  384, 448, 512, 576, v28
    A64_I8MM_PACK_BPAIR_Q8 80,  400, 464, 528, 592, v29
    A64_I8MM_PACK_BPAIR_Q8 96,  416, 480, 544, 608, v30
    A64_I8MM_PACK_BPAIR_Q8 112, 432, 496, 560, 624, v31

    /* Step 3: 8x8 smmla core (up to 64 smmla insns = 2048 MACs/block!) */
    A64_I8MM_APAIR 128, 160, 640, v8,  v9,  v10, v11
    cmp     x1, #2
    b.ls    ASMIE_L(gq8m_k_next)
    A64_I8MM_APAIR 192, 224, 656, v12, v13, v14, v15
    cmp     x1, #4
    b.ls    ASMIE_L(gq8m_k_next)
    A64_I8MM_APAIR 256, 288, 672, v16, v17, v18, v19
    cmp     x1, #6
    b.ls    ASMIE_L(gq8m_k_next)
    A64_I8MM_APAIR 320, 352, 688, v20, v21, v22, v23

ASMIE_L(gq8m_k_next):
    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_0
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_Q8_0
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq8m_k_loop)

    /* Unpack 16 smmla tiles into row-major C[0..7][0..7] at [sp + 128..383] */
    A64_I8MM_UNPACK_2ROWS v8,  v9,  v10, v11, 128, 160
    A64_I8MM_UNPACK_2ROWS v12, v13, v14, v15, 192, 224
    A64_I8MM_UNPACK_2ROWS v16, v17, v18, v19, 256, 288
    A64_I8MM_UNPACK_2ROWS v20, v21, v22, v23, 320, 352

    /* Store mr x nr tile to C[i0..i0+mr-1, j0..j0+nr-1] */
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    add     x5, sp, #128                    /* staged row ptr (stride 32B) */
    mov     x6, x1                          /* mr rows */
    cmp     x3, #8
    b.ne    ASMIE_L(gq8m_st_edge)

    tst     w25, #1
    b.ne    ASMIE_L(gq8m_st_r8_acc)
ASMIE_L(gq8m_st_r8):
    ldp     q0, q1, [x5], #32
    stp     q0, q1, [x4]
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq8m_st_r8)
    b       ASMIE_L(gq8m_j_next)

ASMIE_L(gq8m_st_r8_acc):
    ldp     q0, q1, [x5], #32
    ldp     q2, q3, [x4]
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x4]
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq8m_st_r8_acc)
    b       ASMIE_L(gq8m_j_next)

ASMIE_L(gq8m_st_edge):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gq8m_se_ca)
ASMIE_L(gq8m_se_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq8m_se_c)
    b       ASMIE_L(gq8m_se_rn)
ASMIE_L(gq8m_se_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq8m_se_ca)
ASMIE_L(gq8m_se_rn):
    add     x4, x4, x26
    add     x5, x5, #32
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq8m_st_edge)

ASMIE_L(gq8m_j_next):
    add     x2, x2, #8
    cmp     x2, x23
    b.lo    ASMIE_L(gq8m_j_loop)

    add     x0, x0, #8
    cmp     x0, x22
    b.lo    ASMIE_L(gq8m_i_loop)
    b       ASMIE_L(gq8m_done)

ASMIE_L(gq8m_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gq8m_done)
    mov     x0, #0
ASMIE_L(gq8m_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gq8m_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gq8m_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gq8m_zc_r)

ASMIE_L(gq8m_done):
    add     sp, sp, #720
    ASMIE_A64_EPILOGUE 5, 4, 0, 0
ASMIE_L(gq8m_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q8_0_q8_0_a64_i8mm

/*
 * void asmie_gemm_tiled_q4_0_q8_0_a64_i8mm(float *c, const void *a_q8,
 *                                          const void *b_q4,
 *                                          const asmie_gemm_params_t *p)
 */
ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_0_q8_0_a64_i8mm
    cbz     x0, ASMIE_L(gq4m_null)
    cbz     x3, ASMIE_L(gq4m_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 0
    sub     sp, sp, #720

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #5                    /* nb = K / 32 */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq4m_done)
    cbz     x23, ASMIE_L(gq4m_done)

    cbnz    x26, ASMIE_L(gq4m_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gq4m_ldc_ok):
    cbnz    x27, ASMIE_L(gq4m_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x27, x24, x4
ASMIE_L(gq4m_lda_ok):
    cbnz    x28, ASMIE_L(gq4m_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q4_0
    mul     x28, x24, x4
ASMIE_L(gq4m_ldb_ok):

    cbz     x24, ASMIE_L(gq4m_zero_c)
    cbz     x20, ASMIE_L(gq4m_zero_c)
    cbz     x21, ASMIE_L(gq4m_zero_c)

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4m_i_loop):
    sub     x1, x22, x0
    cmp     x1, #8
    mov     x4, #8
    csel    x1, x4, x1, hs                  /* mr = min(8, M - i0) */

    madd    x4, x0, x27, x20
    cmp     x1, #1
    add     x5, x4, x27
    csel    x5, x5, x4, hi
    cmp     x1, #2
    add     x6, x5, x27
    csel    x6, x6, x4, hi
    cmp     x1, #3
    add     x7, x6, x27
    csel    x7, x7, x4, hi
    stp     x4, x5, [sp, #0]
    stp     x6, x7, [sp, #16]

    cmp     x1, #4
    add     x9, x7, x27
    csel    x9, x9, x4, hi
    cmp     x1, #5
    add     x10, x9, x27
    csel    x10, x10, x4, hi
    cmp     x1, #6
    add     x11, x10, x27
    csel    x11, x11, x4, hi
    cmp     x1, #7
    add     x15, x11, x27
    csel    x15, x15, x4, hi
    stp     x9, x10, [sp, #32]
    stp     x11, x15, [sp, #48]

    mov     x2, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4m_j_loop):
    sub     x3, x23, x2
    cmp     x3, #8
    mov     x4, #8
    csel    x3, x4, x3, hs                  /* nr = min(8, N - j0) */

    madd    x4, x2, x28, x21
    cmp     x3, #1
    add     x5, x4, x28
    csel    x5, x5, x4, hi
    cmp     x3, #2
    add     x6, x5, x28
    csel    x6, x6, x4, hi
    cmp     x3, #3
    add     x7, x6, x28
    csel    x7, x7, x4, hi
    stp     x4, x5, [sp, #64]
    stp     x6, x7, [sp, #80]

    cmp     x3, #4
    add     x9, x7, x28
    csel    x9, x9, x4, hi
    cmp     x3, #5
    add     x10, x9, x28
    csel    x10, x10, x4, hi
    cmp     x3, #6
    add     x11, x10, x28
    csel    x11, x11, x4, hi
    cmp     x3, #7
    add     x15, x11, x28
    csel    x15, x15, x4, hi
    stp     x9, x10, [sp, #96]
    stp     x11, x15, [sp, #112]

    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    movi    v12.4s, #0
    movi    v13.4s, #0
    movi    v14.4s, #0
    movi    v15.4s, #0
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    movi    v20.4s, #0
    movi    v21.4s, #0
    movi    v22.4s, #0
    movi    v23.4s, #0

    mov     x12, x24
    mov     x13, #0                         /* A byte offset (+34) */
    mov     x14, #0                         /* B byte offset (+18) */

ASMIE_ALIGN_LOOP
ASMIE_L(gq4m_k_loop):
    /* Step 1: Pack active A-pairs */
    A64_I8MM_PACK_APAIR 0,  128, 160, 640
    cmp     x1, #2
    b.ls    ASMIE_L(gq4m_pack_b)
    A64_I8MM_PACK_APAIR 16, 192, 224, 656
    cmp     x1, #4
    b.ls    ASMIE_L(gq4m_pack_b)
    A64_I8MM_PACK_APAIR 32, 256, 288, 672
    cmp     x1, #6
    b.ls    ASMIE_L(gq4m_pack_b)
    A64_I8MM_PACK_APAIR 48, 320, 352, 688

ASMIE_L(gq4m_pack_b):
    /* Step 2: Unpack 8 Q4_0 B rows ONCE into chunk-major B_p + db_vec in v28..v31 */
    movi    v26.16b, #0x0f
    movi    v27.16b, #8
    A64_I8MM_PACK_BPAIR_Q4 64,  384, 448, 512, 576, v28
    A64_I8MM_PACK_BPAIR_Q4 80,  400, 464, 528, 592, v29
    A64_I8MM_PACK_BPAIR_Q4 96,  416, 480, 544, 608, v30
    A64_I8MM_PACK_BPAIR_Q4 112, 432, 496, 560, 624, v31

    /* Step 3: 8x8 smmla core (64 smmla insns = 2048 MACs/block!) */
    A64_I8MM_APAIR 128, 160, 640, v8,  v9,  v10, v11
    cmp     x1, #2
    b.ls    ASMIE_L(gq4m_k_next)
    A64_I8MM_APAIR 192, 224, 656, v12, v13, v14, v15
    cmp     x1, #4
    b.ls    ASMIE_L(gq4m_k_next)
    A64_I8MM_APAIR 256, 288, 672, v16, v17, v18, v19
    cmp     x1, #6
    b.ls    ASMIE_L(gq4m_k_next)
    A64_I8MM_APAIR 320, 352, 688, v20, v21, v22, v23

ASMIE_L(gq4m_k_next):
    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_0
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_Q4_0
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq4m_k_loop)

    A64_I8MM_UNPACK_2ROWS v8,  v9,  v10, v11, 128, 160
    A64_I8MM_UNPACK_2ROWS v12, v13, v14, v15, 192, 224
    A64_I8MM_UNPACK_2ROWS v16, v17, v18, v19, 256, 288
    A64_I8MM_UNPACK_2ROWS v20, v21, v22, v23, 320, 352

    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    add     x5, sp, #128
    mov     x6, x1
    cmp     x3, #8
    b.ne    ASMIE_L(gq4m_st_edge)

    tst     w25, #1
    b.ne    ASMIE_L(gq4m_st_r8_acc)
ASMIE_L(gq4m_st_r8):
    ldp     q0, q1, [x5], #32
    stp     q0, q1, [x4]
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4m_st_r8)
    b       ASMIE_L(gq4m_j_next)

ASMIE_L(gq4m_st_r8_acc):
    ldp     q0, q1, [x5], #32
    ldp     q2, q3, [x4]
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x4]
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4m_st_r8_acc)
    b       ASMIE_L(gq4m_j_next)

ASMIE_L(gq4m_st_edge):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gq4m_se_ca)
ASMIE_L(gq4m_se_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq4m_se_c)
    b       ASMIE_L(gq4m_se_rn)
ASMIE_L(gq4m_se_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq4m_se_ca)
ASMIE_L(gq4m_se_rn):
    add     x4, x4, x26
    add     x5, x5, #32
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4m_st_edge)

ASMIE_L(gq4m_j_next):
    add     x2, x2, #8
    cmp     x2, x23
    b.lo    ASMIE_L(gq4m_j_loop)

    add     x0, x0, #8
    cmp     x0, x22
    b.lo    ASMIE_L(gq4m_i_loop)
    b       ASMIE_L(gq4m_done)

ASMIE_L(gq4m_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gq4m_done)
    mov     x0, #0
ASMIE_L(gq4m_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gq4m_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gq4m_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gq4m_zc_r)

ASMIE_L(gq4m_done):
    add     sp, sp, #720
    ASMIE_A64_EPILOGUE 5, 4, 0, 0
ASMIE_L(gq4m_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q4_0_q8_0_a64_i8mm

#endif /* __aarch64__ || _M_ARM64 */

ASMIE_FILE_FOOTER
