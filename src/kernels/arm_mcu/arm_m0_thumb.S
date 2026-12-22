/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/arm_mcu/arm_m0_thumb.S
 *
 * Ultra-tiny pure ARMv6-M Thumb-1 kernels for Cortex-M0 / M0+
 * (NO DSP, NO FPU, ONLY low registers r0-r7 in ALU/memory ops, NO unaligned
 *  word/halfword accesses!).
 *
 * Kernels:
 *   - asmie_vec_dot_tq1_58_lut_m0 : 100% multiplier-free 26-byte inner LUT loop
 *   - asmie_gemv_tq1_58_lut_m0    : 100% multiplier-free 16x128 tile LUT GEMV
 *   - asmie_vec_dot_q8_0_q8_0_m0  : 12-byte compact Thumb-1 Q8_0 dot loop
 *   - asmie_vec_dot_q4_0_q8_0_m0  : 28-byte compact Thumb-1 Q4_0 dot loop
 *   - asmie_arm_mcu_spin_barrier_wait_m0 : 2-byte single-core NOP
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if defined(__arm__) && !defined(__ARM_FEATURE_DSP)

ASMIE_FILE_HEADER

/* ============================================================================
 * Shared Ultra-Tiny Pure Thumb-1 Internal Helpers
 * ============================================================================ */

/*
 * m0_f16_to_f32: IEEE-754 binary16 (r0) -> binary32 bits (r0).
 * Clobbers ONLY r0-r3; preserves r4-r11. Pure 16-bit Thumb-1!
 */
ASMIE_FUNC_LOCAL m0_f16_to_f32
    push    {r4, lr}
    lsrs    r1, r0, #15
    lsls    r1, r1, #31                     @ sign << 31
    lsrs    r2, r0, #10
    movs    r3, #31
    ands    r2, r2, r3                      @ exp (0..31)
    lsls    r0, r0, #22
    lsrs    r0, r0, #22                     @ mant (0..1023)
    cmp     r2, #0
    beq     ASMIE_L(m0_f16_sub)
    cmp     r2, #31
    beq     ASMIE_L(m0_f16_inf)
    adds    r2, r2, #112
    lsls    r2, r2, #23
    lsls    r0, r0, #13
    orrs    r0, r0, r2
    orrs    r0, r0, r1
    pop     {r4, pc}
ASMIE_L(m0_f16_inf):
    ldr     r3, =0x7F800000
    lsls    r0, r0, #13
    orrs    r0, r0, r3
    orrs    r0, r0, r1
    pop     {r4, pc}
ASMIE_L(m0_f16_sub):
    cmp     r0, #0
    beq     ASMIE_L(m0_f16_zero)
    movs    r2, #1
    movs    r4, #1
    lsls    r4, r4, #10                     @ 0x0400
ASMIE_L(m0_f16_norm):
    lsls    r0, r0, #1
    subs    r2, r2, #1
    tst     r0, r4
    beq     ASMIE_L(m0_f16_norm)
    lsls    r0, r0, #22
    lsrs    r0, r0, #22
    adds    r2, r2, #112
    lsls    r2, r2, #23
    lsls    r0, r0, #13
    orrs    r0, r0, r2
    orrs    r0, r0, r1
    pop     {r4, pc}
ASMIE_L(m0_f16_zero):
    movs    r0, r1
    pop     {r4, pc}
ASMIE_FUNC_END m0_f16_to_f32
    .ltorg

/*
 * m0_accum_scaled_i32: r0 = acc_f32 + (float)r1 * r2_f32 * r3_f32
 */
ASMIE_FUNC_LOCAL m0_accum_scaled_i32
    push    {r4, r5, r6, lr}
    movs    r4, r0                          @ acc_f32
    movs    r5, r1                          @ int32 dot
    movs    r0, r2                          @ d_w
    movs    r1, r3                          @ d_x
    bl      __aeabi_fmul                    @ d_w * d_x
    movs    r6, r0
    movs    r0, r5
    bl      __aeabi_i2f                     @ (float)dot
    movs    r1, r6
    bl      __aeabi_fmul
    movs    r1, r4
    bl      __aeabi_fadd
    pop     {r4, r5, r6, pc}
ASMIE_FUNC_END m0_accum_scaled_i32

/* ============================================================================
 * 1. vec_dot_tq1_58_lut (100% MULTIPLIER-FREE 26-BYTE THUMB-1 INNER LOOP!)
 *    void asmie_vec_dot_tq1_58_lut_m0(float *out, const void *w_row,
 *                                     const void *lut, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_tq1_58_lut_m0
    ASMIE_M0_PROLOGUE 1, 1
    mov     r8, r0                          @ out
    mov     r9, r1                          @ w_row
    mov     r10, r2                         @ lut
    lsrs    r3, r3, #7                      @ nb = n / 128
    mov     r11, r3
    movs    r4, #0                          @ fp32 acc = 0.0f
    cmp     r3, #0
    beq     ASMIE_L(m0_vdtq_done)

ASMIE_ALIGN_LOOP
ASMIE_L(m0_vdtq_blk):
    mov     r0, r9
    ldrh    r0, [r0, #0]                    @ w.d (2-byte aligned)
    bl      m0_f16_to_f32
    movs    r2, r0                          @ d_w
    movs    r0, r4                          @ acc_f32
    push    {r0, r2}                        @ [sp+0]=acc_f32, [sp+4]=d_w (8B aligned)

    /* Inner 26-byte zero-multiply Thumb-1 LUT loop! */
    mov     r0, r9
    adds    r0, r0, #2                      @ r0 = &w.qs[0]
    mov     r1, r10                         @ r1 = &lut[0][0]
    ldr     r2, =512
    adds    r2, r1, r2                      @ r2 = &lut[32][0]
    movs    r3, #0                          @ int32 acc
    movs    r4, #32                         @ 32 bytes = 64 pairs
    movs    r5, #15                         @ nibble mask 0x0F
ASMIE_ALIGN_LOOP
ASMIE_L(m0_vdtq_in):
    ldrb    r6, [r0]
    adds    r0, r0, #1
    movs    r7, r6
    ands    r7, r7, r5                      @ lo nibble = pair j
    lsrs    r6, r6, #4                      @ hi nibble = pair j+32
    ldrsb   r7, [r1, r7]                    @ 1-cycle signed LUT lookup!
    ldrsb   r6, [r2, r6]                    @ 1-cycle signed LUT lookup!
    adds    r3, r3, r7
    adds    r3, r3, r6
    adds    r1, r1, #16
    adds    r2, r2, #16
    subs    r4, r4, #1
    bne     ASMIE_L(m0_vdtq_in)

    mov     r9, r0                          @ advance w_row (+34 total)
    ldr     r1, [r2, #0]                    @ r2 is now at lut + 1024 = lut.d!
    adds    r2, r2, #32
    mov     r10, r2                         @ advance lut (+1056 total)

    movs    r5, r3                          @ int32 dot
    movs    r3, r1                          @ d_x = lut.d
    pop     {r0, r2}                        @ r0 = acc_f32, r2 = d_w
    movs    r1, r5                          @ int32 dot
    bl      m0_accum_scaled_i32
    movs    r4, r0

    mov     r0, r11
    subs    r0, r0, #1
    mov     r11, r0
    bne     ASMIE_L(m0_vdtq_blk)

ASMIE_L(m0_vdtq_done):
    mov     r0, r8
    str     r4, [r0, #0]
    ASMIE_M0_EPILOGUE 1, 1
ASMIE_FUNC_END asmie_vec_dot_tq1_58_lut_m0
    .ltorg

/* ============================================================================
 * 2. gemv_tq1_58_lut (100% MULTIPLIER-FREE THUMB-1 16x128 TILE LUT GEMV!)
 *    void asmie_gemv_tq1_58_lut_m0(float *y, const void *w_tiles,
 *                                  const void *lut, size_t m, size_t k)
 *
 * Local stack slots (after sub sp, #32):
 *   [sp +  0] : y
 *   [sp +  4] : tile_strip
 *   [sp +  8] : lut_base
 *   [sp + 12] : m_rem
 *   [sp + 16] : nb (k / 128)
 *   [sp + 20] : rem (min(16, m_rem))
 *   [sp + 24] : row r (0..rem-1)
 *   [sp + 28] : fp32 acc
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_tq1_58_lut_m0
    ASMIE_M0_PROLOGUE 1, 1
    ASMIE_ARM32_LOAD_ARG5 r4                @ k
    sub     sp, sp, #32
    str     r0, [sp, #0]                    @ y
    str     r1, [sp, #4]                    @ tile_strip
    str     r2, [sp, #8]                    @ lut_base
    str     r3, [sp, #12]                   @ m_rem
    lsrs    r4, r4, #7                      @ nb = k / 128
    str     r4, [sp, #16]
    cmp     r3, #0
    beq     ASMIE_L(m0_gtq_exit)

ASMIE_ALIGN_LOOP
ASMIE_L(m0_gtq_strip):
    ldr     r3, [sp, #12]                   @ m_rem
    movs    r0, #16
    cmp     r3, r0
    bhs     ASMIE_L(m0_gtq_rem_ok)
    movs    r0, r3
ASMIE_L(m0_gtq_rem_ok):
    str     r0, [sp, #20]                   @ rem = min(16, m_rem)
    movs    r0, #0
    str     r0, [sp, #24]                   @ r = 0

ASMIE_ALIGN_LOOP
ASMIE_L(m0_gtq_row):
    movs    r0, #0
    str     r0, [sp, #28]                   @ fp32 acc = 0.0f
    ldr     r0, [sp, #4]
    mov     r8, r0                          @ tile_b = tile_strip
    ldr     r0, [sp, #8]
    mov     r9, r0                          @ lut_b  = lut_base
    ldr     r0, [sp, #16]
    mov     r10, r0                         @ b = nb
    cmp     r0, #0
    beq     ASMIE_L(m0_gtq_row_st)

ASMIE_ALIGN_LOOP
ASMIE_L(m0_gtq_blk):
    ldr     r1, [sp, #24]                   @ r
    lsls    r2, r1, #1                      @ r * 2
    mov     r0, r8                          @ tile_b
    ldrh    r0, [r0, r2]                    @ tile_b.d[r] (2-byte aligned)
    bl      m0_f16_to_f32
    mov     r11, r0                         @ d_w

    /* Inner 16-group zero-multiply Thumb-1 LUT loop! */
    mov     r0, r8
    adds    r0, r0, #32                     @ &tile_b.qs[0][0]
    ldr     r2, [sp, #24]                   @ r
    adds    r0, r0, r2                      @ r0 = &tile_b.qs[0][r]
    mov     r1, r9                          @ r1 = &lut_b.lut[0][0]
    movs    r3, #0                          @ int32 acc
    movs    r4, #16                         @ 16 groups
    movs    r5, #15                         @ 0x0F mask
ASMIE_ALIGN_LOOP
ASMIE_L(m0_gtq_g16):
    ldrb    r6, [r0, #0]                    @ b0: lo=4g, hi=4g+2
    movs    r7, r6
    ands    r7, r7, r5                      @ lo = 4g
    ldrsb   r7, [r1, r7]                    @ lut[4g][lo]
    adds    r3, r3, r7
    adds    r1, r1, #16                     @ lut[4g+1]

    ldrb    r2, [r0, #16]                   @ b1: lo=4g+1, hi=4g+3
    movs    r7, r2
    ands    r7, r7, r5                      @ lo = 4g+1
    ldrsb   r7, [r1, r7]                    @ lut[4g+1][lo]
    adds    r3, r3, r7
    adds    r1, r1, #16                     @ lut[4g+2]

    lsrs    r6, r6, #4                      @ hi = 4g+2
    ldrsb   r6, [r1, r6]                    @ lut[4g+2][hi]
    adds    r3, r3, r6
    adds    r1, r1, #16                     @ lut[4g+3]

    lsrs    r2, r2, #4                      @ hi = 4g+3
    ldrsb   r2, [r1, r2]                    @ lut[4g+3][hi]
    adds    r3, r3, r2
    adds    r1, r1, #16                     @ next group lut

    adds    r0, r0, #32                     @ next group qs
    subs    r4, r4, #1
    bne     ASMIE_L(m0_gtq_g16)

    /* r1 is now at lut_b + 1024 = lut_b.d! */
    movs    r4, r3                          @ int32 dot
    ldr     r3, [r1, #0]                    @ d_x = lut_b.d
    adds    r1, r1, #32
    mov     r9, r1                          @ next lut_b
    ldr     r0, =ASMIE_SIZEOF_TILE_TQ1_58
    add     r8, r8, r0                      @ next tile_b (+544)

    ldr     r0, [sp, #28]                   @ acc_f32
    movs    r1, r4                          @ int32 dot
    mov     r2, r11                         @ d_w
    bl      m0_accum_scaled_i32
    str     r0, [sp, #28]

    mov     r0, r10
    subs    r0, r0, #1
    mov     r10, r0
    bne     ASMIE_L(m0_gtq_blk)

ASMIE_L(m0_gtq_row_st):
    ldr     r0, [sp, #0]                    @ y
    ldr     r1, [sp, #28]                   @ acc_f32
    str     r1, [r0, #0]
    adds    r0, r0, #4
    str     r0, [sp, #0]

    ldr     r0, [sp, #24]                   @ r
    adds    r0, r0, #1
    str     r0, [sp, #24]
    ldr     r1, [sp, #20]                   @ rem
    cmp     r0, r1
    blo     ASMIE_L(m0_gtq_row)

    /* Advance tile_strip by nb * 544 */
    ldr     r0, [sp, #16]                   @ nb
    ldr     r1, =ASMIE_SIZEOF_TILE_TQ1_58
    muls    r0, r1, r0
    ldr     r2, [sp, #4]
    adds    r2, r2, r0
    str     r2, [sp, #4]

    ldr     r0, [sp, #12]                   @ m_rem
    ldr     r1, [sp, #20]                   @ rem
    subs    r0, r0, r1
    str     r0, [sp, #12]
    bne     ASMIE_L(m0_gtq_strip)

ASMIE_L(m0_gtq_exit):
    add     sp, sp, #32
    ASMIE_M0_EPILOGUE 1, 1
ASMIE_FUNC_END asmie_gemv_tq1_58_lut_m0
    .ltorg

/* ============================================================================
 * 3. vec_dot_q8_0_q8_0 (12-byte pure Thumb-1 inner loop, zero unaligned traps!)
 *    void asmie_vec_dot_q8_0_q8_0_m0(float *out, const void *w,
 *                                    const void *x_q8, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_m0
    ASMIE_M0_PROLOGUE 1, 1
    mov     r8, r0                          @ out
    mov     r9, r1                          @ w
    mov     r10, r2                         @ x
    lsrs    r3, r3, #5                      @ nb = n / 32
    mov     r11, r3
    movs    r4, #0                          @ acc_f32 = 0.0f
    cmp     r3, #0
    beq     ASMIE_L(m0_q8_done)

ASMIE_ALIGN_LOOP
ASMIE_L(m0_q8_blk):
    mov     r0, r9
    ldrh    r0, [r0, #0]
    bl      m0_f16_to_f32
    movs    r5, r0                          @ d_w
    mov     r0, r10
    ldrh    r0, [r0, #0]
    bl      m0_f16_to_f32
    movs    r3, r0                          @ d_x
    movs    r0, r4                          @ acc_f32
    movs    r2, r5                          @ d_w
    push    {r0, r2, r3}                    @ [sp+0]=acc_f32, [sp+4]=d_w, [sp+8]=d_x

    mov     r1, r9
    adds    r1, r1, #2                      @ w.qs
    mov     r2, r10
    adds    r2, r2, #2                      @ x.qs
    movs    r3, #0                          @ int32 dot
    movs    r4, #31                         @ idx = 31..0
ASMIE_ALIGN_LOOP
ASMIE_L(m0_q8_in):
    ldrsb   r6, [r1, r4]
    ldrsb   r7, [r2, r4]
    muls    r6, r7, r6
    adds    r3, r3, r6
    subs    r4, r4, #1
    bpl     ASMIE_L(m0_q8_in)

    adds    r1, r1, #32
    mov     r9, r1
    adds    r2, r2, #32
    mov     r10, r2

    movs    r1, r3                          @ int32 dot
    pop     {r0, r2, r3}                    @ r0=acc_f32, r2=d_w, r3=d_x
    bl      m0_accum_scaled_i32
    movs    r4, r0

    mov     r0, r11
    subs    r0, r0, #1
    mov     r11, r0
    bne     ASMIE_L(m0_q8_blk)

ASMIE_L(m0_q8_done):
    mov     r0, r8
    str     r4, [r0, #0]
    ASMIE_M0_EPILOGUE 1, 1
ASMIE_FUNC_END asmie_vec_dot_q8_0_q8_0_m0

/* ============================================================================
 * 4. vec_dot_q4_0_q8_0 (28-byte pure Thumb-1 split-half loop, zero traps!)
 *    void asmie_vec_dot_q4_0_q8_0_m0(float *out, const void *w,
 *                                    const void *x_q8, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_0_q8_0_m0
    ASMIE_M0_PROLOGUE 1, 1
    mov     r8, r0                          @ out
    mov     r9, r1                          @ w_q4
    mov     r10, r2                         @ x_q8
    lsrs    r3, r3, #5                      @ nb = n / 32
    mov     r11, r3
    movs    r4, #0                          @ acc_f32 = 0.0f
    cmp     r3, #0
    beq     ASMIE_L(m0_q4_done)

ASMIE_ALIGN_LOOP
ASMIE_L(m0_q4_blk):
    mov     r0, r9
    ldrh    r0, [r0, #0]
    bl      m0_f16_to_f32
    movs    r5, r0                          @ d_w
    mov     r0, r10
    ldrh    r0, [r0, #0]
    bl      m0_f16_to_f32
    movs    r3, r0                          @ d_x
    movs    r0, r4                          @ acc_f32
    movs    r2, r5                          @ d_w
    push    {r0, r2, r3}                    @ [sp+0]=acc_f32, [sp+4]=d_w, [sp+8]=d_x

    mov     r1, r9
    adds    r1, r1, #2                      @ w.qs[0..15]
    mov     r2, r10
    adds    r2, r2, #2                      @ x.qs[0..15]
    movs    r5, r2
    adds    r5, r5, #16                     @ x.qs[16..31]
    movs    r3, #0                          @ int32 dot
    movs    r4, #15                         @ j = 15..0
ASMIE_ALIGN_LOOP
ASMIE_L(m0_q4_in):
    ldrb    r6, [r1, r4]                    @ packed byte
    movs    r7, #15
    ands    r7, r7, r6                      @ lo nibble
    subs    r7, r7, #8                      @ signed [-8..+7]
    lsrs    r6, r6, #4                      @ hi nibble
    subs    r6, r6, #8                      @ signed [-8..+7]
    ldrsb   r0, [r2, r4]                    @ x[j]
    muls    r7, r0, r7
    adds    r3, r3, r7
    ldrsb   r0, [r5, r4]                    @ x[j+16]
    muls    r6, r0, r6
    adds    r3, r3, r6
    subs    r4, r4, #1
    bpl     ASMIE_L(m0_q4_in)

    adds    r1, r1, #16
    mov     r9, r1
    adds    r5, r5, #16
    mov     r10, r5

    movs    r1, r3                          @ int32 dot
    pop     {r0, r2, r3}                    @ r0=acc_f32, r2=d_w, r3=d_x
    bl      m0_accum_scaled_i32
    movs    r4, r0

    mov     r0, r11
    subs    r0, r0, #1
    mov     r11, r0
    bne     ASMIE_L(m0_q4_blk)

ASMIE_L(m0_q4_done):
    mov     r0, r8
    str     r4, [r0, #0]
    ASMIE_M0_EPILOGUE 1, 1
ASMIE_FUNC_END asmie_vec_dot_q4_0_q8_0_m0

/* ============================================================================
 * 5. spin_barrier_wait (Single-core Cortex-M0+: 2 bytes!)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_arm_mcu_spin_barrier_wait_m0
    bx      lr
ASMIE_FUNC_END asmie_arm_mcu_spin_barrier_wait_m0

#endif /* __arm__ && !__ARM_FEATURE_DSP */

ASMIE_FILE_FOOTER
