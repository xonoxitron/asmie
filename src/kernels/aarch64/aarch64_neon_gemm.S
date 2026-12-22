/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/aarch64/aarch64_neon_gemm.S
 *
 * Register-blocked multi-token prefill GEMM microkernels for AArch64:
 *   1. asmie_gemm_tiled_f32_a64_neon       : 8x12 NEON (24 accumulators v8..v31)
 *   2. asmie_gemm_tiled_q8_0_q8_0_a64_dotprod : 2x2 DotProd sdot prefill GEMM
 *   3. asmie_gemm_tiled_q4_0_q8_0_a64_dotprod : 2x2 DotProd sdot prefill GEMM
 *   4. asmie_gemm_tiled_q8_0_q8_0_a64_i8mm : 2x2 I8MM smmla (32 MACs/insn!)
 *   5. asmie_gemm_tiled_q4_0_q8_0_a64_i8mm : 2x2 I8MM smmla (32 MACs/insn!)
 *
 * Computes C[M, N] = A[M, K] * B[N, K]^T (or C += A * B^T if ASMIE_GEMM_FLAG_ACCUM).
 * Handles arbitrary M, N, K tails and byte strides (lda_bytes, ldb_bytes, ldc_bytes).
 * Strict AAPCS64 (ELF + Mach-O portable, ZERO x18 usage).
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
 * 2. DotProd (sdot) Prefill Tiled Quantized GEMM (Q8_0 x Q8_0 and Q4_0 x Q8_0)
 * ============================================================================ */
ASMIE_A64_EXT_DOTPROD

/*
 * void asmie_gemm_tiled_q8_0_q8_0_a64_dotprod(float *c, const void *a_q8,
 *                                             const void *b_q8,
 *                                             const asmie_gemm_params_t *p)
 * 2 tokens (A) x 2 rows (B) micro-tile using sdot; handles odd M/N tails & ACCUM.
 */
ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q8_0_q8_0_a64_dotprod
    cbz     x3, ASMIE_L(gq8d_null)
    ASMIE_A64_PROLOGUE 5, 0, 0, 0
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

    mov     x0, #0                          /* i = 0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq8d_i_loop):
    add     x1, x0, #1
    cmp     x1, x22
    b.hs    ASMIE_L(gq8d_i_tail)

    /* --- 2 rows of A: i, i+1 --- */
    madd    x2, x0, x27, x20                /* a0 */
    add     x3, x2, x27                     /* a1 */
    madd    x4, x0, x26, x19                /* c0 */
    add     x5, x4, x26                     /* c1 */

    mov     x6, #0                          /* j = 0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq8d_j2_loop):
    add     x7, x6, #1
    cmp     x7, x23
    b.hs    ASMIE_L(gq8d_j1_from_i2)

    madd    x9,  x6, x28, x21               /* b0 */
    add     x10, x9, x28                    /* b1 */
    mov     x11, x2                         /* a0 ptr */
    mov     x12, x3                         /* a1 ptr */
    mov     x13, x24                        /* nb */

    movi    v0.4s, #0                       /* acc00 (a0.b0) */
    movi    v1.4s, #0                       /* acc01 (a0.b1) */
    movi    v2.4s, #0                       /* acc10 (a1.b0) */
    movi    v3.4s, #0                       /* acc11 (a1.b1) */
    cbz     x13, ASMIE_L(gq8d_j2_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8d_k_2x2):
    ldr     h4, [x11], #2
    fcvt    s4, h4                          /* da0 */
    ldp     q16, q17, [x11], #32            /* a0.qs */
    ldr     h5, [x12], #2
    fcvt    s5, h5                          /* da1 */
    ldp     q18, q19, [x12], #32            /* a1.qs */

    ldr     h6, [x9], #2
    fcvt    s6, h6                          /* db0 */
    ldp     q20, q21, [x9], #32             /* b0.qs */
    ldr     h7, [x10], #2
    fcvt    s7, h7                          /* db1 */
    ldp     q22, q23, [x10], #32            /* b1.qs */

    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    sdot    v24.4s, v16.16b, v20.16b
    sdot    v24.4s, v17.16b, v21.16b
    sdot    v25.4s, v16.16b, v22.16b
    sdot    v25.4s, v17.16b, v23.16b
    sdot    v26.4s, v18.16b, v20.16b
    sdot    v26.4s, v19.16b, v21.16b
    sdot    v27.4s, v18.16b, v22.16b
    sdot    v27.4s, v19.16b, v23.16b

    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s

    fmul    s28, s4, s6
    fmul    s29, s4, s7
    fmul    s30, s5, s6
    fmul    s31, s5, s7

    fmla    v0.4s, v24.4s, v28.s[0]
    fmla    v1.4s, v25.4s, v29.s[0]
    fmla    v2.4s, v26.4s, v30.s[0]
    fmla    v3.4s, v27.4s, v31.s[0]

    subs    x13, x13, #1
    b.ne    ASMIE_L(gq8d_k_2x2)

ASMIE_L(gq8d_j2_store):
    faddp   v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s             /* d0 = [c00, c01] */
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v2.4s, v2.4s, v2.4s             /* d2 = [c10, c11] */
    add     x14, x4, x6, lsl #2
    add     x15, x5, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq8d_j2_wr)
    ldr     d4, [x14]
    ldr     d5, [x15]
    fadd    v0.2s, v0.2s, v4.2s
    fadd    v2.2s, v2.2s, v5.2s
ASMIE_L(gq8d_j2_wr):
    str     d0, [x14]
    str     d2, [x15]
    add     x6, x6, #2
    cmp     x6, x23
    b.lo    ASMIE_L(gq8d_j2_loop)
    b       ASMIE_L(gq8d_i_next)

ASMIE_L(gq8d_j1_from_i2):
    /* Odd trailing column j for 2 rows of A */
    madd    x9, x6, x28, x21
    mov     x11, x2
    mov     x12, x3
    mov     x13, x24
    movi    v0.4s, #0
    movi    v2.4s, #0
    cbz     x13, ASMIE_L(gq8d_j1_wr)
ASMIE_L(gq8d_k_2x1):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q16, q17, [x11], #32
    ldr     h5, [x12], #2
    fcvt    s5, h5
    ldp     q18, q19, [x12], #32
    ldr     h6, [x9], #2
    fcvt    s6, h6
    ldp     q20, q21, [x9], #32
    movi    v24.4s, #0
    movi    v26.4s, #0
    sdot    v24.4s, v16.16b, v20.16b
    sdot    v24.4s, v17.16b, v21.16b
    sdot    v26.4s, v18.16b, v20.16b
    sdot    v26.4s, v19.16b, v21.16b
    scvtf   v24.4s, v24.4s
    scvtf   v26.4s, v26.4s
    fmul    s28, s4, s6
    fmul    s30, s5, s6
    fmla    v0.4s, v24.4s, v28.s[0]
    fmla    v2.4s, v26.4s, v30.s[0]
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq8d_k_2x1)
ASMIE_L(gq8d_j1_wr):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v2.4s, v2.4s, v2.4s
    faddp   s2, v2.2s
    add     x14, x4, x6, lsl #2
    add     x15, x5, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq8d_j1_st)
    ldr     s4, [x14]
    ldr     s5, [x15]
    fadd    s0, s0, s4
    fadd    s2, s2, s5
ASMIE_L(gq8d_j1_st):
    str     s0, [x14]
    str     s2, [x15]

ASMIE_L(gq8d_i_next):
    add     x0, x0, #2
    cmp     x0, x22
    b.lo    ASMIE_L(gq8d_i_loop)
    b       ASMIE_L(gq8d_done)

ASMIE_L(gq8d_i_tail):
    /* Single trailing row of A (i = M - 1) */
    madd    x2, x0, x27, x20
    madd    x4, x0, x26, x19
    mov     x6, #0
ASMIE_L(gq8d_it_j):
    madd    x9, x6, x28, x21
    mov     x11, x2
    mov     x13, x24
    movi    v0.4s, #0
    cbz     x13, ASMIE_L(gq8d_it_wr)
ASMIE_L(gq8d_it_k):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q16, q17, [x11], #32
    ldr     h6, [x9], #2
    fcvt    s6, h6
    ldp     q20, q21, [x9], #32
    movi    v24.4s, #0
    sdot    v24.4s, v16.16b, v20.16b
    sdot    v24.4s, v17.16b, v21.16b
    scvtf   v24.4s, v24.4s
    fmul    s28, s4, s6
    fmla    v0.4s, v24.4s, v28.s[0]
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq8d_it_k)
ASMIE_L(gq8d_it_wr):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    add     x14, x4, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq8d_it_st)
    ldr     s4, [x14]
    fadd    s0, s0, s4
ASMIE_L(gq8d_it_st):
    str     s0, [x14]
    add     x6, x6, #1
    cmp     x6, x23
    b.lo    ASMIE_L(gq8d_it_j)

ASMIE_L(gq8d_done):
    ASMIE_A64_EPILOGUE 5, 0, 0, 0
ASMIE_L(gq8d_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q8_0_q8_0_a64_dotprod

/*
 * void asmie_gemm_tiled_q4_0_q8_0_a64_dotprod(float *c, const void *a_q8,
 *                                             const void *b_q4,
 *                                             const asmie_gemm_params_t *p)
 */
ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_0_q8_0_a64_dotprod
    cbz     x3, ASMIE_L(gq4d_null)
    ASMIE_A64_PROLOGUE 5, 0, 0, 0
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #5
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq4d_done)
    cbz     x23, ASMIE_L(gq4d_done)

    movi    v6.16b, #0x0f
    movi    v7.16b, #8

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4d_i_loop):
    add     x1, x0, #1
    cmp     x1, x22
    b.hs    ASMIE_L(gq4d_i_tail)

    madd    x2, x0, x27, x20
    add     x3, x2, x27
    madd    x4, x0, x26, x19
    add     x5, x4, x26

    mov     x6, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4d_j_loop):
    madd    x9, x6, x28, x21
    mov     x11, x2
    mov     x12, x3
    mov     x13, x24
    movi    v0.4s, #0
    movi    v1.4s, #0
    cbz     x13, ASMIE_L(gq4d_j_wr)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4d_k_2x1):
    ldr     h2, [x11], #2
    fcvt    s2, h2
    ldp     q16, q17, [x11], #32
    ldr     h3, [x12], #2
    fcvt    s3, h3
    ldp     q18, q19, [x12], #32

    ldr     h4, [x9], #2
    fcvt    s4, h4
    ldr     q20, [x9], #16
    and     v21.16b, v20.16b, v6.16b
    ushr    v22.16b, v20.16b, #4
    sub     v21.16b, v21.16b, v7.16b
    sub     v22.16b, v22.16b, v7.16b

    movi    v24.4s, #0
    movi    v25.4s, #0
    sdot    v24.4s, v16.16b, v21.16b
    sdot    v24.4s, v17.16b, v22.16b
    sdot    v25.4s, v18.16b, v21.16b
    sdot    v25.4s, v19.16b, v22.16b
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    fmul    s26, s2, s4
    fmul    s27, s3, s4
    fmla    v0.4s, v24.4s, v26.s[0]
    fmla    v1.4s, v25.4s, v27.s[0]
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq4d_k_2x1)

ASMIE_L(gq4d_j_wr):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    add     x14, x4, x6, lsl #2
    add     x15, x5, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq4d_j_st)
    ldr     s2, [x14]
    ldr     s3, [x15]
    fadd    s0, s0, s2
    fadd    s1, s1, s3
ASMIE_L(gq4d_j_st):
    str     s0, [x14]
    str     s1, [x15]
    add     x6, x6, #1
    cmp     x6, x23
    b.lo    ASMIE_L(gq4d_j_loop)

    add     x0, x0, #2
    cmp     x0, x22
    b.lo    ASMIE_L(gq4d_i_loop)
    b       ASMIE_L(gq4d_done)

ASMIE_L(gq4d_i_tail):
    madd    x2, x0, x27, x20
    madd    x4, x0, x26, x19
    mov     x6, #0
ASMIE_L(gq4d_it_j):
    madd    x9, x6, x28, x21
    mov     x11, x2
    mov     x13, x24
    movi    v0.4s, #0
    cbz     x13, ASMIE_L(gq4d_it_wr)
ASMIE_L(gq4d_it_k):
    ldr     h2, [x11], #2
    fcvt    s2, h2
    ldp     q16, q17, [x11], #32
    ldr     h4, [x9], #2
    fcvt    s4, h4
    ldr     q20, [x9], #16
    and     v21.16b, v20.16b, v6.16b
    ushr    v22.16b, v20.16b, #4
    sub     v21.16b, v21.16b, v7.16b
    sub     v22.16b, v22.16b, v7.16b
    movi    v24.4s, #0
    sdot    v24.4s, v16.16b, v21.16b
    sdot    v24.4s, v17.16b, v22.16b
    scvtf   v24.4s, v24.4s
    fmul    s26, s2, s4
    fmla    v0.4s, v24.4s, v26.s[0]
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq4d_it_k)
ASMIE_L(gq4d_it_wr):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    add     x14, x4, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq4d_it_st)
    ldr     s2, [x14]
    fadd    s0, s0, s2
ASMIE_L(gq4d_it_st):
    str     s0, [x14]
    add     x6, x6, #1
    cmp     x6, x23
    b.lo    ASMIE_L(gq4d_it_j)

ASMIE_L(gq4d_done):
    ASMIE_A64_EPILOGUE 5, 0, 0, 0
ASMIE_L(gq4d_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q4_0_q8_0_a64_dotprod

/* ============================================================================
 * 3. I8MM (smmla) Prefill Tiled Quantized GEMM (32 int8 MACs/instruction!)
 * ============================================================================ */
ASMIE_A64_EXT_I8MM

/*
 * void asmie_gemm_tiled_q8_0_q8_0_a64_i8mm(float *c, const void *a_q8,
 *                                          const void *b_q8,
 *                                          const asmie_gemm_params_t *p)
 * 2x2 tile via smmla: v_acc.4s = [a0.b0, a0.b1, a1.b0, a1.b1]!
 */
ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q8_0_q8_0_a64_i8mm
    cbz     x3, ASMIE_L(gq8m_null)
    ASMIE_A64_PROLOGUE 5, 0, 0, 0
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #5
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq8m_done)
    cbz     x23, ASMIE_L(gq8m_done)

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq8m_i_loop):
    add     x1, x0, #1
    cmp     x1, x22
    b.hs    ASMIE_L(gq8m_i_tail)

    madd    x2, x0, x27, x20                /* a0 */
    add     x3, x2, x27                     /* a1 */
    madd    x4, x0, x26, x19                /* c0 */
    add     x5, x4, x26                     /* c1 */

    mov     x6, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq8m_j2_loop):
    add     x7, x6, #1
    cmp     x7, x23
    b.hs    ASMIE_L(gq8m_j1_from_i2)

    madd    x9,  x6, x28, x21               /* b0 */
    add     x10, x9, x28                    /* b1 */
    mov     x11, x2
    mov     x12, x3
    mov     x13, x24
    movi    v0.4s, #0                       /* [c00, c01, c10, c11] */
    cbz     x13, ASMIE_L(gq8m_j2_wr)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8m_k_2x2):
    ldr     h4, [x11], #2
    fcvt    s4, h4                          /* da0 */
    ldp     q16, q17, [x11], #32            /* a0[0..15], a0[16..31] */
    ldr     h5, [x12], #2
    fcvt    s5, h5                          /* da1 */
    ldp     q18, q19, [x12], #32            /* a1[0..15], a1[16..31] */

    ldr     h6, [x9], #2
    fcvt    s6, h6                          /* db0 */
    ldp     q20, q21, [x9], #32             /* b0[0..15], b0[16..31] */
    ldr     h7, [x10], #2
    fcvt    s7, h7                          /* db1 */
    ldp     q22, q23, [x10], #32            /* b1[0..15], b1[16..31] */

    /* Pack 4x 8-byte chunks into 2x8 matrices for smmla */
    movi    v1.4s, #0
    zip1    v24.2d, v16.2d, v18.2d          /* [a0[0..7],   a1[0..7]] */
    zip1    v25.2d, v20.2d, v22.2d          /* [b0[0..7],   b1[0..7]] */
    smmla   v1.4s, v24.16b, v25.16b
    zip2    v26.2d, v16.2d, v18.2d          /* [a0[8..15],  a1[8..15]] */
    zip2    v27.2d, v20.2d, v22.2d          /* [b0[8..15],  b1[8..15]] */
    smmla   v1.4s, v26.16b, v27.16b
    zip1    v28.2d, v17.2d, v19.2d          /* [a0[16..23], a1[16..23]] */
    zip1    v29.2d, v21.2d, v23.2d          /* [b0[16..23], b1[16..23]] */
    smmla   v1.4s, v28.16b, v29.16b
    zip2    v30.2d, v17.2d, v19.2d          /* [a0[24..31], a1[24..31]] */
    zip2    v31.2d, v21.2d, v23.2d          /* [b0[24..31], b1[24..31]] */
    smmla   v1.4s, v30.16b, v31.16b

    /* Build scale vector [da0*db0, da0*db1, da1*db0, da1*db1] */
    ins     v4.s[1], v4.s[0]                /* [da0, da0, ?, ?] */
    ins     v4.s[2], v5.s[0]                /* [da0, da0, da1, ?] */
    ins     v4.s[3], v5.s[0]                /* [da0, da0, da1, da1] */
    ins     v6.s[1], v7.s[0]                /* [db0, db1, ?, ?] */
    ins     v6.d[1], v6.d[0]                /* [db0, db1, db0, db1] */
    fmul    v4.4s, v4.4s, v6.4s

    scvtf   v1.4s, v1.4s
    fmla    v0.4s, v1.4s, v4.4s
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq8m_k_2x2)

ASMIE_L(gq8m_j2_wr):
    ext     v2.16b, v0.16b, v0.16b, #8      /* d2 = [c10, c11], d0 = [c00, c01] */
    add     x14, x4, x6, lsl #2
    add     x15, x5, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq8m_j2_st)
    ldr     d4, [x14]
    ldr     d5, [x15]
    fadd    v0.2s, v0.2s, v4.2s
    fadd    v2.2s, v2.2s, v5.2s
ASMIE_L(gq8m_j2_st):
    str     d0, [x14]
    str     d2, [x15]
    add     x6, x6, #2
    cmp     x6, x23
    b.lo    ASMIE_L(gq8m_j2_loop)
    b       ASMIE_L(gq8m_i_next)

ASMIE_L(gq8m_j1_from_i2):
    madd    x9, x6, x28, x21
    mov     x11, x2
    mov     x12, x3
    mov     x13, x24
    movi    v0.4s, #0
    movi    v2.4s, #0
    cbz     x13, ASMIE_L(gq8m_j1_wr)
ASMIE_L(gq8m_k_2x1):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q16, q17, [x11], #32
    ldr     h5, [x12], #2
    fcvt    s5, h5
    ldp     q18, q19, [x12], #32
    ldr     h6, [x9], #2
    fcvt    s6, h6
    ldp     q20, q21, [x9], #32
    movi    v24.4s, #0
    movi    v26.4s, #0
    sdot    v24.4s, v16.16b, v20.16b
    sdot    v24.4s, v17.16b, v21.16b
    sdot    v26.4s, v18.16b, v20.16b
    sdot    v26.4s, v19.16b, v21.16b
    scvtf   v24.4s, v24.4s
    scvtf   v26.4s, v26.4s
    fmul    s28, s4, s6
    fmul    s30, s5, s6
    fmla    v0.4s, v24.4s, v28.s[0]
    fmla    v2.4s, v26.4s, v30.s[0]
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq8m_k_2x1)
ASMIE_L(gq8m_j1_wr):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v2.4s, v2.4s, v2.4s
    faddp   s2, v2.2s
    add     x14, x4, x6, lsl #2
    add     x15, x5, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq8m_j1_st)
    ldr     s4, [x14]
    ldr     s5, [x15]
    fadd    s0, s0, s4
    fadd    s2, s2, s5
ASMIE_L(gq8m_j1_st):
    str     s0, [x14]
    str     s2, [x15]

ASMIE_L(gq8m_i_next):
    add     x0, x0, #2
    cmp     x0, x22
    b.lo    ASMIE_L(gq8m_i_loop)
    b       ASMIE_L(gq8m_done)

ASMIE_L(gq8m_i_tail):
    madd    x2, x0, x27, x20
    madd    x4, x0, x26, x19
    mov     x6, #0
ASMIE_L(gq8m_it_j):
    madd    x9, x6, x28, x21
    mov     x11, x2
    mov     x13, x24
    movi    v0.4s, #0
    cbz     x13, ASMIE_L(gq8m_it_wr)
ASMIE_L(gq8m_it_k):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q16, q17, [x11], #32
    ldr     h6, [x9], #2
    fcvt    s6, h6
    ldp     q20, q21, [x9], #32
    movi    v24.4s, #0
    sdot    v24.4s, v16.16b, v20.16b
    sdot    v24.4s, v17.16b, v21.16b
    scvtf   v24.4s, v24.4s
    fmul    s28, s4, s6
    fmla    v0.4s, v24.4s, v28.s[0]
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq8m_it_k)
ASMIE_L(gq8m_it_wr):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    add     x14, x4, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq8m_it_st)
    ldr     s4, [x14]
    fadd    s0, s0, s4
ASMIE_L(gq8m_it_st):
    str     s0, [x14]
    add     x6, x6, #1
    cmp     x6, x23
    b.lo    ASMIE_L(gq8m_it_j)

ASMIE_L(gq8m_done):
    ASMIE_A64_EPILOGUE 5, 0, 0, 0
ASMIE_L(gq8m_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q8_0_q8_0_a64_i8mm

/*
 * void asmie_gemm_tiled_q4_0_q8_0_a64_i8mm(float *c, const void *a_q8,
 *                                          const void *b_q4,
 *                                          const asmie_gemm_params_t *p)
 * 2x2 tile via smmla unpacking B_q4 nibbles once for both A tokens!
 */
ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_0_q8_0_a64_i8mm
    cbz     x3, ASMIE_L(gq4m_null)
    ASMIE_A64_PROLOGUE 5, 0, 0, 0
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #5
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq4m_done)
    cbz     x23, ASMIE_L(gq4m_done)

    movi    v2.16b, #0x0f
    movi    v3.16b, #8

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4m_i_loop):
    add     x1, x0, #1
    cmp     x1, x22
    b.hs    ASMIE_L(gq4m_i_tail)

    madd    x2, x0, x27, x20
    add     x3, x2, x27
    madd    x4, x0, x26, x19
    add     x5, x4, x26

    mov     x6, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4m_j2_loop):
    add     x7, x6, #1
    cmp     x7, x23
    b.hs    ASMIE_L(gq4m_j1_from_i2)

    madd    x9,  x6, x28, x21
    add     x10, x9, x28
    mov     x11, x2
    mov     x12, x3
    mov     x13, x24
    movi    v0.4s, #0
    cbz     x13, ASMIE_L(gq4m_j2_wr)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4m_k_2x2):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q16, q17, [x11], #32
    ldr     h5, [x12], #2
    fcvt    s5, h5
    ldp     q18, q19, [x12], #32

    /* Unpack b0 and b1 Q4_0 -> signed int8 [-8..+7] */
    ldr     h6, [x9], #2
    fcvt    s6, h6
    ldr     q24, [x9], #16
    and     v20.16b, v24.16b, v2.16b
    ushr    v21.16b, v24.16b, #4
    sub     v20.16b, v20.16b, v3.16b
    sub     v21.16b, v21.16b, v3.16b

    ldr     h7, [x10], #2
    fcvt    s7, h7
    ldr     q25, [x10], #16
    and     v22.16b, v25.16b, v2.16b
    ushr    v23.16b, v25.16b, #4
    sub     v22.16b, v22.16b, v3.16b
    sub     v23.16b, v23.16b, v3.16b

    movi    v1.4s, #0
    zip1    v24.2d, v16.2d, v18.2d
    zip1    v25.2d, v20.2d, v22.2d
    smmla   v1.4s, v24.16b, v25.16b
    zip2    v26.2d, v16.2d, v18.2d
    zip2    v27.2d, v20.2d, v22.2d
    smmla   v1.4s, v26.16b, v27.16b
    zip1    v28.2d, v17.2d, v19.2d
    zip1    v29.2d, v21.2d, v23.2d
    smmla   v1.4s, v28.16b, v29.16b
    zip2    v30.2d, v17.2d, v19.2d
    zip2    v31.2d, v21.2d, v23.2d
    smmla   v1.4s, v30.16b, v31.16b

    ins     v4.s[1], v4.s[0]
    ins     v4.s[2], v5.s[0]
    ins     v4.s[3], v5.s[0]
    ins     v6.s[1], v7.s[0]
    ins     v6.d[1], v6.d[0]
    fmul    v4.4s, v4.4s, v6.4s

    scvtf   v1.4s, v1.4s
    fmla    v0.4s, v1.4s, v4.4s
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq4m_k_2x2)

ASMIE_L(gq4m_j2_wr):
    ext     v1.16b, v0.16b, v0.16b, #8
    add     x14, x4, x6, lsl #2
    add     x15, x5, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq4m_j2_st)
    ldr     d4, [x14]
    ldr     d5, [x15]
    fadd    v0.2s, v0.2s, v4.2s
    fadd    v1.2s, v1.2s, v5.2s
ASMIE_L(gq4m_j2_st):
    str     d0, [x14]
    str     d1, [x15]
    add     x6, x6, #2
    cmp     x6, x23
    b.lo    ASMIE_L(gq4m_j2_loop)
    b       ASMIE_L(gq4m_i_next)

ASMIE_L(gq4m_j1_from_i2):
    madd    x9, x6, x28, x21
    mov     x11, x2
    mov     x12, x3
    mov     x13, x24
    movi    v0.4s, #0
    movi    v1.4s, #0
    cbz     x13, ASMIE_L(gq4m_j1_wr)
ASMIE_L(gq4m_k_2x1):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q16, q17, [x11], #32
    ldr     h5, [x12], #2
    fcvt    s5, h5
    ldp     q18, q19, [x12], #32
    ldr     h6, [x9], #2
    fcvt    s6, h6
    ldr     q24, [x9], #16
    and     v20.16b, v24.16b, v2.16b
    ushr    v21.16b, v24.16b, #4
    sub     v20.16b, v20.16b, v3.16b
    sub     v21.16b, v21.16b, v3.16b
    movi    v26.4s, #0
    movi    v27.4s, #0
    sdot    v26.4s, v16.16b, v20.16b
    sdot    v26.4s, v17.16b, v21.16b
    sdot    v27.4s, v18.16b, v20.16b
    sdot    v27.4s, v19.16b, v21.16b
    scvtf   v26.4s, v26.4s
    scvtf   v27.4s, v27.4s
    fmul    s28, s4, s6
    fmul    s29, s5, s6
    fmla    v0.4s, v26.4s, v28.s[0]
    fmla    v1.4s, v27.4s, v29.s[0]
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq4m_k_2x1)
ASMIE_L(gq4m_j1_wr):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    faddp   v1.4s, v1.4s, v1.4s
    faddp   s1, v1.2s
    add     x14, x4, x6, lsl #2
    add     x15, x5, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq4m_j1_st)
    ldr     s4, [x14]
    ldr     s5, [x15]
    fadd    s0, s0, s4
    fadd    s1, s1, s5
ASMIE_L(gq4m_j1_st):
    str     s0, [x14]
    str     s1, [x15]

ASMIE_L(gq4m_i_next):
    add     x0, x0, #2
    cmp     x0, x22
    b.lo    ASMIE_L(gq4m_i_loop)
    b       ASMIE_L(gq4m_done)

ASMIE_L(gq4m_i_tail):
    madd    x2, x0, x27, x20
    madd    x4, x0, x26, x19
    mov     x6, #0
ASMIE_L(gq4m_it_j):
    madd    x9, x6, x28, x21
    mov     x11, x2
    mov     x13, x24
    movi    v0.4s, #0
    cbz     x13, ASMIE_L(gq4m_it_wr)
ASMIE_L(gq4m_it_k):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q16, q17, [x11], #32
    ldr     h6, [x9], #2
    fcvt    s6, h6
    ldr     q24, [x9], #16
    and     v20.16b, v24.16b, v2.16b
    ushr    v21.16b, v24.16b, #4
    sub     v20.16b, v20.16b, v3.16b
    sub     v21.16b, v21.16b, v3.16b
    movi    v26.4s, #0
    sdot    v26.4s, v16.16b, v20.16b
    sdot    v26.4s, v17.16b, v21.16b
    scvtf   v26.4s, v26.4s
    fmul    s28, s4, s6
    fmla    v0.4s, v26.4s, v28.s[0]
    subs    x13, x13, #1
    b.ne    ASMIE_L(gq4m_it_k)
ASMIE_L(gq4m_it_wr):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    add     x14, x4, x6, lsl #2
    tst     w25, #1
    b.eq    ASMIE_L(gq4m_it_st)
    ldr     s4, [x14]
    fadd    s0, s0, s4
ASMIE_L(gq4m_it_st):
    str     s0, [x14]
    add     x6, x6, #1
    cmp     x6, x23
    b.lo    ASMIE_L(gq4m_it_j)

ASMIE_L(gq4m_done):
    ASMIE_A64_EPILOGUE 5, 0, 0, 0
ASMIE_L(gq4m_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q4_0_q8_0_a64_i8mm

#endif /* __aarch64__ || _M_ARM64 */

ASMIE_FILE_FOOTER
