/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/aarch64/aarch64_sve2.S
 *
 * Vector-Length-Agnostic (VLA) SVE2 microkernels for AArch64 (128b..2048b VL).
 * Assembles under base -march=armv8.2-a+dotprod+fp16 via .arch_extension sve2.
 *
 * Kernels:
 *   - asmie_vec_dot_f32_sve
 *   - asmie_gemv_f32_sve
 *   - asmie_vec_dot_q8_0_q8_0_sve  (SVE sdot Z-regs, exact for any VL >= 128b)
 *   - asmie_gemv_tq1_58_lut_sve    (SVE2 tbl + saddwb/saddwt Z-regs, zero mul!)
 *   - asmie_rmsnorm_f32_sve        (VLA pass 1 + frsqrte/2x frsqrts + VLA pass 2)
 *   - asmie_vec_add_f32_sve        (VLA predicated vector add)
 *
 * ABI: Strict AAPCS64 (ZERO x18 usage; uses only caller-saved z0..z7, z16..z31).
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__APPLE__)

ASMIE_FILE_HEADER
ASMIE_A64_EXT_SVE2

/* ============================================================================
 * 1. vec_dot_f32_sve (VLA 128b..2048b)
 *    void asmie_vec_dot_f32_sve(float *out, const float *w,
 *                               const float *x, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f32_sve
    mov     z0.s, #0
    mov     x4, #0
    whilelt p0.s, x4, x3
    b.none  ASMIE_L(sve_vdf32_done)
ASMIE_ALIGN_LOOP
ASMIE_L(sve_vdf32_loop):
    ld1w    z1.s, p0/z, [x1, x4, lsl #2]
    ld1w    z2.s, p0/z, [x2, x4, lsl #2]
    fmla    z0.s, p0/m, z1.s, z2.s
    incw    x4
    whilelt p0.s, x4, x3
    b.first ASMIE_L(sve_vdf32_loop)

ASMIE_L(sve_vdf32_done):
    ptrue   p0.s
    faddv   s0, p0, z0.s
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_f32_sve

/* ============================================================================
 * 2. gemv_f32_sve (4-row unrolled VLA with single x load per step)
 *    void asmie_gemv_f32_sve(float *y, const float *w, const float *x,
 *                            size_t m, size_t k)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_f32_sve
    cbz     x3, ASMIE_L(sve_gf32_exit)
    lsl     x5, x4, #2                      /* row_bytes */
    ptrue   p1.s

    cmp     x3, #4
    b.lo    ASMIE_L(sve_gf32_row1)
ASMIE_ALIGN_LOOP
ASMIE_L(sve_gf32_row4):
    mov     x6, x1
    add     x7, x6, x5
    add     x9, x7, x5
    add     x10, x9, x5
    add     x1, x10, x5

    mov     z0.s, #0
    mov     z1.s, #0
    mov     z2.s, #0
    mov     z3.s, #0
    mov     x11, #0
    whilelt p0.s, x11, x4
    b.none  ASMIE_L(sve_gf32_r4_st)
ASMIE_ALIGN_LOOP
ASMIE_L(sve_gf32_r4_loop):
    ld1w    z4.s,  p0/z, [x2,  x11, lsl #2] /* x loaded ONCE for 4 rows! */
    ld1w    z16.s, p0/z, [x6,  x11, lsl #2]
    ld1w    z17.s, p0/z, [x7,  x11, lsl #2]
    ld1w    z18.s, p0/z, [x9,  x11, lsl #2]
    ld1w    z19.s, p0/z, [x10, x11, lsl #2]
    fmla    z0.s, p0/m, z16.s, z4.s
    fmla    z1.s, p0/m, z17.s, z4.s
    fmla    z2.s, p0/m, z18.s, z4.s
    fmla    z3.s, p0/m, z19.s, z4.s
    incw    x11
    whilelt p0.s, x11, x4
    b.first ASMIE_L(sve_gf32_r4_loop)

ASMIE_L(sve_gf32_r4_st):
    faddv   s0, p1, z0.s
    faddv   s1, p1, z1.s
    faddv   s2, p1, z2.s
    faddv   s3, p1, z3.s
    stp     s0, s1, [x0], #8
    stp     s2, s3, [x0], #8
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(sve_gf32_row4)

ASMIE_L(sve_gf32_row1):
    cbz     x3, ASMIE_L(sve_gf32_exit)
ASMIE_ALIGN_LOOP
ASMIE_L(sve_gf32_row1_loop):
    mov     z0.s, #0
    mov     x11, #0
    whilelt p0.s, x11, x4
    b.none  ASMIE_L(sve_gf32_r1_st)
ASMIE_L(sve_gf32_r1_k):
    ld1w    z4.s,  p0/z, [x2, x11, lsl #2]
    ld1w    z16.s, p0/z, [x1, x11, lsl #2]
    fmla    z0.s,  p0/m, z16.s, z4.s
    incw    x11
    whilelt p0.s, x11, x4
    b.first ASMIE_L(sve_gf32_r1_k)
ASMIE_L(sve_gf32_r1_st):
    faddv   s0, p1, z0.s
    str     s0, [x0], #4
    add     x1, x1, x5
    subs    x3, x3, #1
    b.ne    ASMIE_L(sve_gf32_row1_loop)

ASMIE_L(sve_gf32_exit):
    ret
ASMIE_FUNC_END asmie_gemv_f32_sve

/* ============================================================================
 * 3. vec_dot_q8_0_q8_0_sve (VLA SVE sdot Z-regs, exact for VL = 128..2048b!)
 *    void asmie_vec_dot_q8_0_q8_0_sve(float *out, const void *w,
 *                                     const void *x_q8, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_sve
    lsr     x3, x3, #5                      /* nb = n / 32 */
    fmov    s0, wzr
    cbz     x3, ASMIE_L(sve_q8_st)
    mov     x6, #32
    ptrue   p1.s

ASMIE_ALIGN_LOOP
ASMIE_L(sve_q8_blk):
    ldr     h1, [x1], #2
    fcvt    s1, h1
    ldr     h2, [x2], #2
    fcvt    s2, h2
    fmul    s1, s1, s2

    mov     z16.s, #0
    mov     x5, #0
ASMIE_L(sve_q8_inner):
    whilelt p0.b, x5, x6                    /* 16B on 128b VL, 32B on >=256b VL */
    ld1b    z17.b, p0/z, [x1, x5]           /* zero-extended inactive bytes */
    ld1b    z18.b, p0/z, [x2, x5]
    sdot    z16.s, z17.b, z18.b             /* exact s8*s8 -> s32 */
    incb    x5
    cmp     x5, #32
    b.lo    ASMIE_L(sve_q8_inner)

    add     x1, x1, #32
    add     x2, x2, #32
    saddv   d16, p1, z16.s                  /* signed 64-bit exact block sum */
    fmov    x7, d16
    scvtf   s16, x7
    fmadd   s0, s16, s1, s0

    subs    x3, x3, #1
    b.ne    ASMIE_L(sve_q8_blk)

ASMIE_L(sve_q8_st):
    str     s0, [x0]
    ret
ASMIE_FUNC_END asmie_vec_dot_q8_0_q8_0_sve

/* ============================================================================
 * 4. gemv_tq1_58_lut_sve (SVE2 tbl + saddwb/saddwt Z-regs, ZERO multiplies!)
 *    void asmie_gemv_tq1_58_lut_sve(float *y, const void *w_tiles,
 *                                   const void *lut, size_t m, size_t k)
 *
 *    100% VLA across any VL >= 128b:
 *      - Uses p0 = first 16 bytes (16 rows per tile)
 *      - tbl z_out.b, {z_lut.b}, z_idx.b looks up all 16 rows in 1 SVE2 op
 *      - saddwb/saddwt widens even/odd row bytes directly into signed int16!
 *      - At block end, zip1/zip2 de-interleaves rows [0..7] and [8..15].
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_tq1_58_lut_sve
    cbz     x3, ASMIE_L(sve_tq_exit)
    lsr     x4, x4, #7                      /* nb = k / 128 */
    mov     x12, #16
    whilelt p0.b, xzr, x12                  /* first 16 byte lanes (any VL!) */
    mov     z30.b, #0x0f
    sub     sp, sp, #64

ASMIE_ALIGN_LOOP
ASMIE_L(sve_tq_tile):
    mov     x5, x2                          /* lut ptr */
    mov     x6, x4                          /* nb */
    movi    v0.4s, #0                       /* rows 0..3 */
    movi    v1.4s, #0                       /* rows 4..7 */
    movi    v2.4s, #0                       /* rows 8..11 */
    movi    v3.4s, #0                       /* rows 12..15 */
    cbz     x6, ASMIE_L(sve_tq_store)

ASMIE_ALIGN_LOOP
ASMIE_L(sve_tq_kblk):
    mov     x7, x1                          /* tile base (tile.d[0..15]) */
    add     x9, x1, #ASMIE_OFF_TQ1_58_TILE_QS
    add     x1, x1, #ASMIE_SIZEOF_TILE_TQ1_58

    mov     z4.h, #0                        /* even rows: 0,2,4,6,8,10,12,14 */
    mov     z5.h, #0                        /* odd  rows: 1,3,5,7,9,11,13,15 */
    mov     w10, #16

ASMIE_ALIGN_LOOP
ASMIE_L(sve_tq_g16):
    ld1b    z6.b,  p0/z, [x9]               /* rows 0..15: (4g, 4g+2) */
    add     x9, x9, #16
    ld1b    z7.b,  p0/z, [x9]               /* rows 0..15: (4g+1, 4g+3) */
    add     x9, x9, #16

    ld1b    z16.b, p0/z, [x5]               /* lut[4g] */
    add     x5, x5, #16
    ld1b    z17.b, p0/z, [x5]               /* lut[4g+1] */
    add     x5, x5, #16
    ld1b    z18.b, p0/z, [x5]               /* lut[4g+2] */
    add     x5, x5, #16
    ld1b    z19.b, p0/z, [x5]               /* lut[4g+3] */
    add     x5, x5, #16

    and     z20.d, z6.d, z30.d              /* lo nibs (4g) */
    lsr     z21.b, z6.b, #4                 /* hi nibs (4g+2) */
    and     z22.d, z7.d, z30.d              /* lo nibs (4g+1) */
    lsr     z23.b, z7.b, #4                 /* hi nibs (4g+3) */

    tbl     z20.b, {z16.b}, z20.b           /* SVE2 Z-reg table lookup! */
    tbl     z21.b, {z18.b}, z21.b
    tbl     z22.b, {z17.b}, z22.b
    tbl     z23.b, {z19.b}, z23.b

    saddwb  z4.h, z4.h, z20.b               /* SVE2 widening add even rows */
    saddwt  z5.h, z5.h, z20.b               /* SVE2 widening add odd  rows */
    saddwb  z4.h, z4.h, z21.b
    saddwt  z5.h, z5.h, z21.b
    saddwb  z4.h, z4.h, z22.b
    saddwt  z5.h, z5.h, z22.b
    saddwb  z4.h, z4.h, z23.b
    saddwt  z5.h, z5.h, z23.b

    subs    w10, w10, #1
    b.ne    ASMIE_L(sve_tq_g16)

    /* De-interleave low 128b of z4 (even) & z5 (odd) -> v16=[0..7], v17=[8..15] */
    zip1    v16.8h, v4.8h, v5.8h            /* exact rows 0..7  in int16! */
    zip2    v17.8h, v4.8h, v5.8h            /* exact rows 8..15 in int16! */

    ldr     s24, [x5]                       /* lut.d */
    add     x5, x5, #32
    ldp     q25, q26, [x7]                  /* tile.d[0..15] */

    fcvtl   v27.4s, v25.4h
    fcvtl2  v28.4s, v25.8h
    fmul    v27.4s, v27.4s, v24.s[0]
    fmul    v28.4s, v28.4s, v24.s[0]
    sxtl    v18.4s, v16.4h
    sxtl2   v19.4s, v16.8h
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmla    v0.4s, v18.4s, v27.4s
    fmla    v1.4s, v19.4s, v28.4s

    fcvtl   v27.4s, v26.4h
    fcvtl2  v28.4s, v26.8h
    fmul    v27.4s, v27.4s, v24.s[0]
    fmul    v28.4s, v28.4s, v24.s[0]
    sxtl    v18.4s, v17.4h
    sxtl2   v19.4s, v17.8h
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmla    v2.4s, v18.4s, v27.4s
    fmla    v3.4s, v19.4s, v28.4s

    subs    x6, x6, #1
    b.ne    ASMIE_L(sve_tq_kblk)

ASMIE_L(sve_tq_store):
    cmp     x3, #16
    b.lo    ASMIE_L(sve_tq_tail)
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    subs    x3, x3, #16
    b.ne    ASMIE_L(sve_tq_tile)
    b       ASMIE_L(sve_tq_done)

ASMIE_L(sve_tq_tail):
    stp     q0, q1, [sp]
    stp     q2, q3, [sp, #32]
    mov     x9, sp
ASMIE_L(sve_tq_tail_cp):
    ldr     w10, [x9], #4
    str     w10, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(sve_tq_tail_cp)

ASMIE_L(sve_tq_done):
    add     sp, sp, #64
ASMIE_L(sve_tq_exit):
    ret
ASMIE_FUNC_END asmie_gemv_tq1_58_lut_sve

/* ============================================================================
 * 5. rmsnorm_f32_sve (VLA Pass 1 + frsqrte/2x frsqrts + VLA Pass 2)
 *    void asmie_rmsnorm_f32_sve(float *out, const float *x,
 *                               const float *weight, size_t n, float eps)
 *    x0=out, x1=x, x2=weight, x3=n, s0=eps
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_f32_sve
    cbz     x3, ASMIE_L(sve_rms_done)

    /* Pass 1: VLA sum of squares */
    mov     z1.s, #0
    mov     x4, #0
    whilelt p0.s, x4, x3
ASMIE_ALIGN_LOOP
ASMIE_L(sve_rms_p1):
    ld1w    z2.s, p0/z, [x1, x4, lsl #2]
    fmla    z1.s, p0/m, z2.s, z2.s
    incw    x4
    whilelt p0.s, x4, x3
    b.first ASMIE_L(sve_rms_p1)

    ptrue   p1.s
    faddv   s1, p1, z1.s
    ucvtf   s2, x3
    fdiv    s1, s1, s2
    fadd    s1, s1, s0

    /* Guard mean_sq <= 0.0f -> inv_rms = 0.0f (no NaN!) */
    fmov    s2, wzr
    fcmp    s1, #0.0
    b.le    ASMIE_L(sve_rms_inv_ready)

    /* inv_rms via frsqrte + 2x frsqrts (< 1 ULP) */
    frsqrte s2, s1
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
ASMIE_L(sve_rms_inv_ready):
    dup     z2.s, z2.s[0]                   /* broadcast inv_rms across Z */

    /* Pass 2: VLA normalize & scale */
    mov     x4, #0
    whilelt p0.s, x4, x3
    cbz     x2, ASMIE_L(sve_rms_now)
ASMIE_ALIGN_LOOP
ASMIE_L(sve_rms_p2):
    ld1w    z3.s, p0/z, [x1, x4, lsl #2]
    ld1w    z4.s, p0/z, [x2, x4, lsl #2]
    fmul    z3.s, z3.s, z2.s
    fmul    z3.s, z3.s, z4.s
    st1w    z3.s, p0, [x0, x4, lsl #2]
    incw    x4
    whilelt p0.s, x4, x3
    b.first ASMIE_L(sve_rms_p2)
    ret

ASMIE_ALIGN_LOOP
ASMIE_L(sve_rms_now):
    ld1w    z3.s, p0/z, [x1, x4, lsl #2]
    fmul    z3.s, z3.s, z2.s
    st1w    z3.s, p0, [x0, x4, lsl #2]
    incw    x4
    whilelt p0.s, x4, x3
    b.first ASMIE_L(sve_rms_now)

ASMIE_L(sve_rms_done):
    ret
ASMIE_FUNC_END asmie_rmsnorm_f32_sve

/* ============================================================================
 * 6. vec_add_f32_sve (VLA predicated vector addition)
 *    void asmie_vec_add_f32_sve(float *dst, const float *a,
 *                               const float *b, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_add_f32_sve
    mov     x4, #0
    whilelt p0.s, x4, x3
    b.none  ASMIE_L(sve_vadd_done)
ASMIE_ALIGN_LOOP
ASMIE_L(sve_vadd_loop):
    ld1w    z0.s, p0/z, [x1, x4, lsl #2]
    ld1w    z1.s, p0/z, [x2, x4, lsl #2]
    fadd    z0.s, z0.s, z1.s
    st1w    z0.s, p0, [x0, x4, lsl #2]
    incw    x4
    whilelt p0.s, x4, x3
    b.first ASMIE_L(sve_vadd_loop)
ASMIE_L(sve_vadd_done):
    ret
ASMIE_FUNC_END asmie_vec_add_f32_sve

#endif /* (__aarch64__ || _M_ARM64) && !__APPLE__ */

ASMIE_FILE_FOOTER
