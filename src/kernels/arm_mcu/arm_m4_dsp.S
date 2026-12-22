/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/arm_mcu/arm_m4_dsp.S
 *
 * ARM Cortex-M4 / M4F / M7 / M33 (ARMv7E-M) & ARMv7-A (Linux armhf) Thumb-2
 * + DSP SIMD microkernels:
 *   - vec_dot_q8_0_q8_0 & gemv_q8_0_q8_0 (sxtb16 + smlad, 2 MACs/cycle!)
 *   - vec_dot_q4_0_q8_0 & gemv_q4_0_q8_0 (uxtb16 + sxtb16 + smlad + sadd16!)
 *   - vec_dot_tq1_58_lut & gemv_tq1_58_lut (zero-multiply Thumb-2 LUT!)
 *   - vec_dot_f32, gemv_f32, vec_add_f32, rmsnorm_f32
 *     (supports soft-float, softfp, hardfp FPv4-SP vfma.f32, AND ARMv7-A VFPv3
 *      vmla.f32; 100% safe on arbitrary unaligned pointers & eps=0!)
 *   - spin_barrier_wait: 2-byte NOP on single-core MCU; real ldrex/strex +
 *     dmb ish + wfe/sev multi-core barrier on hosted ARMv7-A Linux!
 *
 * Optimized for ultra-tiny Flash footprint, PIC shared-lib safety, and zero
 * dynamic allocation.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if defined(__ARM_FEATURE_DSP)

ASMIE_FILE_HEADER

/* Portable VFPv4 (vfma.f32) vs VFPv3 (vmla.f32) multiply-accumulate macro */
#if ASMIE_HAVE_ARM_FPU
#  if defined(__ARM_FEATURE_FMA)
.macro M4_FMA_F32 sd, sn, sm
    vfma.f32 \sd, \sn, \sm
.endm
#  else
.macro M4_FMA_F32 sd, sn, sm
    vmla.f32 \sd, \sn, \sm
.endm
#  endif
#endif

/* ============================================================================
 * Shared Compact Internal Helpers (saves Flash across all quantized kernels)
 * ============================================================================ */

/*
 * m4_f16_to_f32: Convert IEEE-754 binary16 (in r0[15:0]) to binary32 bits (in r0).
 * Clobbers ONLY r0, r1, r2, r3; preserves r4..r11 and all FPU regs.
 */
ASMIE_FUNC_LOCAL m4_f16_to_f32
    and     r1, r0, #0x8000
    lsls    r1, r1, #16                     @ sign << 16
    ubfx    r2, r0, #10, #5                 @ exp (0..31)
    bfc     r0, #10, #22                    @ mant (0..1023)
    cbz     r2, ASMIE_L(m4_f16_sub)
    cmp     r2, #31
    beq     ASMIE_L(m4_f16_inf)
    add     r2, r2, #112
    orr     r0, r1, r0, lsl #13
    orr     r0, r0, r2, lsl #23
    bx      lr
ASMIE_L(m4_f16_inf):
    orr     r0, r1, r0, lsl #13
    orr     r0, r0, #0x7F800000
    bx      lr
ASMIE_L(m4_f16_sub):
    cbz     r0, ASMIE_L(m4_f16_zero)
    movs    r2, #1
ASMIE_L(m4_f16_norm):
    lsls    r0, r0, #1
    subs    r2, r2, #1
    tst     r0, #0x0400
    beq     ASMIE_L(m4_f16_norm)
    bfc     r0, #10, #22
    add     r2, r2, #112
    orr     r0, r1, r0, lsl #13
    orr     r0, r0, r2, lsl #23
    bx      lr
ASMIE_L(m4_f16_zero):
    mov     r0, r1
    bx      lr
ASMIE_FUNC_END m4_f16_to_f32

#if !ASMIE_HAVE_ARM_FPU
/*
 * Soft-float helper: r0 = acc_f32 + (float)r1 * r2_f32 * r3_f32
 * Uses standard EABI libgcc soft-float calls; preserves r4..r11.
 */
ASMIE_FUNC_LOCAL m4_accum_scaled_i32
    push    {r4, r5, r6, lr}
    mov     r4, r0                          @ acc_f32
    mov     r5, r1                          @ int32 dot
    mov     r0, r2                          @ d_w
    mov     r1, r3                          @ d_x
    bl      __aeabi_fmul                    @ r0 = d_w * d_x
    mov     r6, r0
    mov     r0, r5
    bl      __aeabi_i2f                     @ r0 = (float)dot
    mov     r1, r6
    bl      __aeabi_fmul                    @ r0 = dot * scale
    mov     r1, r4
    bl      __aeabi_fadd                    @ r0 = acc + dot * scale
    pop     {r4, r5, r6, pc}
ASMIE_FUNC_END m4_accum_scaled_i32
#endif

/* ============================================================================
 * 1. vec_dot_q8_0_q8_0 (sxtb16 + smlad: 2 signed int8 MACs/cycle!)
 *    void asmie_vec_dot_q8_0_q8_0_m4(float *out, const void *w,
 *                                    const void *x_q8, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_m4
ASMIE_L(m4_q8_entry):
    ASMIE_THUMB2_PROLOGUE 1, 1, 0
    mov     r4, r0                          @ out
    mov     r5, r1                          @ w
    mov     r6, r2                          @ x
    lsrs    r7, r3, #5                      @ nb = n / 32

#if ASMIE_HAVE_ARM_FPU
    movs    r0, #0
    vmov    s16, r0                         @ fp32 acc = 0.0f
#else
    movs    r8, #0                          @ fp32 acc bits = 0.0f
#endif
    cmp     r7, #0
    beq     ASMIE_L(m4_q8_done)

ASMIE_ALIGN_LOOP
ASMIE_L(m4_q8_blk):
    ldrh    r0, [r5], #2                    @ w.d (f16)
    bl      m4_f16_to_f32
    mov     r9, r0                          @ d_w (f32 bits)
    ldrh    r0, [r6], #2                    @ x.d (f16)
    bl      m4_f16_to_f32
    mov     r12, r0                         @ d_x (f32 bits)

    movs    r10, #0                         @ int32 block dot
    movs    r11, #8                         @ 8 x 4 bytes = 32 weights
ASMIE_ALIGN_LOOP
ASMIE_L(m4_q8_inner):
    ldr     r0, [r5], #4                    @ 4 x int8 weights (unaligned OK on M4/v7)
    ldr     r1, [r6], #4                    @ 4 x int8 activations
    sxtb16  r2, r0                          @ [w2, w0] dual s16
    sxtb16  r3, r1                          @ [x2, x0] dual s16
    smlad   r10, r2, r3, r10                @ acc += w0*x0 + w2*x2
    sxtb16  r2, r0, ror #8                  @ [w3, w1]
    sxtb16  r3, r1, ror #8                  @ [x3, x1]
    smlad   r10, r2, r3, r10                @ acc += w1*x1 + w3*x3
    subs    r11, r11, #1
    bne     ASMIE_L(m4_q8_inner)

#if ASMIE_HAVE_ARM_FPU
    vmov    s0, r9
    vmov    s1, r12
    vmov    s2, r10
    vmul.f32 s0, s0, s1
    vcvt.f32.s32 s2, s2
    M4_FMA_F32 s16, s2, s0
#else
    mov     r0, r8
    mov     r1, r10
    mov     r2, r9
    mov     r3, r12
    bl      m4_accum_scaled_i32
    mov     r8, r0
#endif

    subs    r7, r7, #1
    bne     ASMIE_L(m4_q8_blk)

ASMIE_L(m4_q8_done):
#if ASMIE_HAVE_ARM_FPU
    vmov    r0, s16
    str     r0, [r4]                        @ unaligned-safe 32-bit store
#else
    str     r8, [r4]
#endif
    ASMIE_THUMB2_EPILOGUE 1, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q8_0_q8_0_m4

/* ============================================================================
 * 2. gemv_q8_0_q8_0 (2-row register-tiled DSP: loads x ONCE per 2 rows!)
 *    void asmie_gemv_q8_0_q8_0_m4(float *y, const void *w, const void *x_q8,
 *                                 size_t m, size_t k)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_q8_0_m4
    ASMIE_THUMB2_PROLOGUE 1, 2, 16
    ASMIE_ARM32_LOAD_ARG5 r12               @ k
    mov     r4, r0                          @ y
    mov     r5, r1                          @ w
    mov     r6, r2                          @ x
    mov     r7, r3                          @ m
    lsrs    r8, r12, #5                     @ nb = k / 32
    movs    r0, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     r9, r8, r0                      @ row_bytes = nb * 34

    cmp     r7, #2
    blo     ASMIE_L(m4_gq8_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(m4_gq8_row2):
    mov     r10, r5                         @ w0
    add     r11, r5, r9                     @ w1
    add     r5, r11, r9                     @ next 2-row base
    str     r5, [sp, #0]                    @ spill next w base
    str     r7, [sp, #4]                    @ spill m remaining
    mov     r5, r6                          @ x ptr
    mov     r7, r8                          @ nb counter

#if ASMIE_HAVE_ARM_FPU
    movs    r0, #0
    vmov    s16, r0                         @ acc0
    vmov    s17, r0                         @ acc1
#else
    movs    r0, #0
    str     r0, [sp, #8]                    @ acc0
    str     r0, [sp, #12]                   @ acc1
#endif
    cmp     r7, #0
    beq     ASMIE_L(m4_gq8_r2_st)

ASMIE_ALIGN_LOOP
ASMIE_L(m4_gq8_r2_blk):
    /* Decode x.d, w0.d, w1.d */
    ldrh    r0, [r5], #2                    @ x.d
    bl      m4_f16_to_f32
#if ASMIE_HAVE_ARM_FPU
    vmov    s18, r0                         @ d_x
    ldrh    r0, [r10], #2                   @ w0.d
    bl      m4_f16_to_f32
    vmov    s19, r0                         @ d_w0
    ldrh    r0, [r11], #2                   @ w1.d
    bl      m4_f16_to_f32
    vmov    s2, r0                          @ d_w1
#else
    push    {r0}                            @ [sp_tmp+8] = d_x
    ldrh    r0, [r10], #2
    bl      m4_f16_to_f32
    push    {r0}                            @ [sp_tmp+4] = d_w0
    ldrh    r0, [r11], #2
    bl      m4_f16_to_f32
    push    {r0}                            @ [sp_tmp+0] = d_w1
#endif

    /* Inner 2-row tiled DSP loop: load x ONCE, smlad into BOTH rows! */
    push    {r4, r6, r7, r8, r9}
    movs    r8, #0                          @ dot0
    movs    r9, #0                          @ dot1
    movs    r7, #8                          @ 8 x 4 bytes
ASMIE_ALIGN_LOOP
ASMIE_L(m4_gq8_r2_in):
    ldr     r0, [r5],  #4                   @ x[0..3] loaded ONCE!
    ldr     r1, [r10], #4                   @ w0[0..3]
    ldr     r2, [r11], #4                   @ w1[0..3]
    sxtb16  r3, r0                          @ [x2, x0]
    sxtb16  r4, r1                          @ [w0_2, w0_0]
    smlad   r8, r4, r3, r8                  @ dot0 += w0*x (even)
    sxtb16  r6, r2                          @ [w1_2, w1_0]
    smlad   r9, r6, r3, r9                  @ dot1 += w1*x (even)
    sxtb16  r3, r0, ror #8                  @ [x3, x1]
    sxtb16  r4, r1, ror #8                  @ [w0_3, w0_1]
    smlad   r8, r4, r3, r8                  @ dot0 += w0*x (odd)
    sxtb16  r6, r2, ror #8                  @ [w1_3, w1_1]
    smlad   r9, r6, r3, r9                  @ dot1 += w1*x (odd)
    subs    r7, r7, #1
    bne     ASMIE_L(m4_gq8_r2_in)

    mov     r0, r8                          @ dot0
    mov     r1, r9                          @ dot1
    pop     {r4, r6, r7, r8, r9}

#if ASMIE_HAVE_ARM_FPU
    vmov    s0, r0
    vmov    s1, r1
    vcvt.f32.s32 s0, s0
    vcvt.f32.s32 s1, s1
    vmul.f32 s3, s19, s18                   @ d_w0 * d_x
    vmul.f32 s4, s2,  s18                   @ d_w1 * d_x
    M4_FMA_F32 s16, s0, s3
    M4_FMA_F32 s17, s1, s4
#else
    mov     r12, r1                         @ save dot1
    mov     r1, r0                          @ dot0
    pop     {r2}                            @ d_w1
    pop     {r3}                            @ d_w0
    pop     {r0}                            @ d_x
    push    {r0, r2, r4, r12}               @ 16B (8B-aligned!): d_x, d_w1, pad, dot1
    mov     r2, r3                          @ d_w0
    mov     r3, r0                          @ d_x
    ldr     r0, [sp, #(16 + 8)]             @ acc0
    bl      m4_accum_scaled_i32
    str     r0, [sp, #(16 + 8)]
    pop     {r0, r2, r4, r12}               @ r0=d_x, r2=d_w1, r12=dot1
    mov     r3, r0                          @ d_x
    mov     r1, r12                         @ dot1
    ldr     r0, [sp, #12]                   @ acc1
    bl      m4_accum_scaled_i32
    str     r0, [sp, #12]
#endif

    subs    r7, r7, #1
    bne     ASMIE_L(m4_gq8_r2_blk)

ASMIE_L(m4_gq8_r2_st):
#if ASMIE_HAVE_ARM_FPU
    vmov    r0, s16
    vmov    r1, s17
    str     r0, [r4], #4                    @ unaligned-safe store
    str     r1, [r4], #4
#else
    ldr     r0, [sp, #8]
    ldr     r1, [sp, #12]
    str     r0, [r4], #4
    str     r1, [r4], #4
#endif
    ldr     r5, [sp, #0]
    ldr     r7, [sp, #4]
    subs    r7, r7, #2
    cmp     r7, #2
    bhs     ASMIE_L(m4_gq8_row2)

ASMIE_L(m4_gq8_tail):
    cbz     r7, ASMIE_L(m4_gq8_exit)
    mov     r0, r4
    mov     r1, r5
    mov     r2, r6
    lsl     r3, r8, #5                      @ k = nb * 32
    bl      ASMIE_L(m4_q8_entry)

ASMIE_L(m4_gq8_exit):
    ASMIE_THUMB2_EPILOGUE 1, 2, 16
ASMIE_FUNC_END asmie_gemv_q8_0_q8_0_m4

/* ============================================================================
 * 3. vec_dot_q4_0_q8_0 (uxtb16 + sxtb16 + smlad + sadd16 offset identity!)
 *    void asmie_vec_dot_q4_0_q8_0_m4(float *out, const void *w,
 *                                    const void *x_q8, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_0_q8_0_m4
ASMIE_L(m4_q4_entry):
    ASMIE_THUMB2_PROLOGUE 1, 1, 0
    mov     r4, r0                          @ out
    mov     r5, r1                          @ w_q4
    mov     r6, r2                          @ x_q8
    lsrs    r7, r3, #5                      @ nb = n / 32

#if ASMIE_HAVE_ARM_FPU
    movs    r0, #0
    vmov    s16, r0
#else
    movs    r8, #0
#endif
    cmp     r7, #0
    beq     ASMIE_L(m4_q4_done)

ASMIE_ALIGN_LOOP
ASMIE_L(m4_q4_blk):
    ldrh    r0, [r5], #2                    @ w.d
    bl      m4_f16_to_f32
    mov     r9, r0                          @ d_w
    ldrh    r0, [r6], #2                    @ x.d
    bl      m4_f16_to_f32
    push    {r0, r4, r7, r8, r9}            @ preserve scales & outer regs

    movs    r10, #0                         @ acc = sum(q_u4 * x_s8)
    movs    r11, #0                         @ dual-s16 sum_x via sadd16
    movs    r7, #4                          @ 4 x 4 bytes = 16B qs = 32 weights
    mov     r12, #0x0F0F0F0F                @ nibble mask
ASMIE_ALIGN_LOOP
ASMIE_L(m4_q4_inner):
    ldr     r0, [r5], #4                    @ 4 packed bytes = 8 nibbles
    ldr     r1, [r6, #0]                    @ x[i..i+3]
    ldr     r2, [r6, #16]                   @ x[i+16..i+19]
    adds    r6, r6, #4

    /* Low nibbles -> x[i..i+3] */
    and     r3, r0, r12
    uxtb16  r4, r3
    sxtb16  r8, r1
    smlad   r10, r4, r8, r10
    sadd16  r11, r11, r8
    uxtb16  r4, r3, ror #8
    sxtb16  r8, r1, ror #8
    smlad   r10, r4, r8, r10
    sadd16  r11, r11, r8

    /* High nibbles -> x[i+16..i+19] */
    lsrs    r3, r0, #4
    and     r3, r3, r12
    uxtb16  r4, r3
    sxtb16  r8, r2
    smlad   r10, r4, r8, r10
    sadd16  r11, r11, r8
    uxtb16  r4, r3, ror #8
    sxtb16  r8, r2, ror #8
    smlad   r10, r4, r8, r10
    sadd16  r11, r11, r8

    subs    r7, r7, #1
    bne     ASMIE_L(m4_q4_inner)

    adds    r6, r6, #16                     @ advance x past hi 16B to next blk
    sxth    r0, r11                         @ low s16 of sum_x
    add     r0, r0, r11, asr #16            @ exact sum_x = sum(x[0..31])
    sub     r10, r10, r0, lsl #3            @ dot = sum(q*x) - 8*sum(x)

    pop     {r3, r4, r7, r8, r9}            @ r3=d_x, r9=d_w

#if ASMIE_HAVE_ARM_FPU
    vmov    s0, r9
    vmov    s1, r3
    vmov    s2, r10
    vmul.f32 s0, s0, s1
    vcvt.f32.s32 s2, s2
    M4_FMA_F32 s16, s2, s0
#else
    mov     r0, r8
    mov     r1, r10
    mov     r2, r9
    bl      m4_accum_scaled_i32
    mov     r8, r0
#endif

    subs    r7, r7, #1
    bne     ASMIE_L(m4_q4_blk)

ASMIE_L(m4_q4_done):
#if ASMIE_HAVE_ARM_FPU
    vmov    r0, s16
    str     r0, [r4]
#else
    str     r8, [r4]
#endif
    ASMIE_THUMB2_EPILOGUE 1, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q4_0_q8_0_m4

/* ============================================================================
 * 4. gemv_q4_0_q8_0 (compact Thumb-2 DSP row loop)
 *    void asmie_gemv_q4_0_q8_0_m4(float *y, const void *w, const void *x_q8,
 *                                 size_t m, size_t k)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_q8_0_m4
    ASMIE_THUMB2_PROLOGUE 1, 0, 0
    ASMIE_ARM32_LOAD_ARG5 r8                @ k
    mov     r4, r0                          @ y
    mov     r5, r1                          @ w
    mov     r6, r2                          @ x
    mov     r7, r3                          @ m
    lsrs    r9, r8, #5
    movs    r0, #ASMIE_SIZEOF_BLOCK_Q4_0
    mul     r9, r9, r0                      @ row_bytes = (k/32) * 18
    cbz     r7, ASMIE_L(m4_gq4_done)
ASMIE_ALIGN_LOOP
ASMIE_L(m4_gq4_row):
    mov     r0, r4
    mov     r1, r5
    mov     r2, r6
    mov     r3, r8
    bl      ASMIE_L(m4_q4_entry)
    adds    r4, r4, #4
    add     r5, r5, r9
    subs    r7, r7, #1
    bne     ASMIE_L(m4_gq4_row)
ASMIE_L(m4_gq4_done):
    ASMIE_THUMB2_EPILOGUE 1, 0, 0
ASMIE_FUNC_END asmie_gemv_q4_0_q8_0_m4

/* ============================================================================
 * 5. vec_dot_tq1_58_lut (Zero-Multiply Thumb-2 LUT!)
 *    void asmie_vec_dot_tq1_58_lut_m4(float *out, const void *w_row,
 *                                     const void *lut, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_tq1_58_lut_m4
    ASMIE_THUMB2_PROLOGUE 1, 1, 0
    mov     r4, r0                          @ out
    mov     r5, r1                          @ w_row (asmie_block_tq1_58_t)
    mov     r6, r2                          @ lut   (asmie_lut_block_tq1_58_t)
    lsrs    r7, r3, #7                      @ nb = n / 128

#if ASMIE_HAVE_ARM_FPU
    movs    r0, #0
    vmov    s16, r0
#else
    movs    r8, #0
#endif
    cmp     r7, #0
    beq     ASMIE_L(m4_vdtq_done)

ASMIE_ALIGN_LOOP
ASMIE_L(m4_vdtq_blk):
    ldrh    r0, [r5], #2                    @ w.d (f16)
    bl      m4_f16_to_f32
    mov     r9, r0                          @ d_w
    ldr     r12, [r6, #ASMIE_OFF_TQ1_58_LUT_D] @ lut.d

    mov     r1, r6                          @ lut_lo = lut[0]
    add     r2, r6, #512                    @ lut_hi = lut[32]
    add     r6, r6, #ASMIE_SIZEOF_LUT_TQ1_58
    movs    r10, #0                         @ int32 acc
    movs    r11, #32                        @ 32 bytes = 64 pairs = 128 MACs
ASMIE_ALIGN_LOOP
ASMIE_L(m4_vdtq_in):
    ldrb    r0, [r5], #1
    and     r3, r0, #15
    lsrs    r0, r0, #4
    ldrsb   r3, [r1, r3]
    ldrsb   r0, [r2, r0]
    add     r10, r10, r3
    add     r10, r10, r0
    adds    r1, r1, #16
    adds    r2, r2, #16
    subs    r11, r11, #1
    bne     ASMIE_L(m4_vdtq_in)

#if ASMIE_HAVE_ARM_FPU
    vmov    s0, r9
    vmov    s1, r12
    vmov    s2, r10
    vmul.f32 s0, s0, s1
    vcvt.f32.s32 s2, s2
    M4_FMA_F32 s16, s2, s0
#else
    mov     r0, r8
    mov     r1, r10
    mov     r2, r9
    mov     r3, r12
    bl      m4_accum_scaled_i32
    mov     r8, r0
#endif

    subs    r7, r7, #1
    bne     ASMIE_L(m4_vdtq_blk)

ASMIE_L(m4_vdtq_done):
#if ASMIE_HAVE_ARM_FPU
    vmov    r0, s16
    str     r0, [r4]
#else
    str     r8, [r4]
#endif
    ASMIE_THUMB2_EPILOGUE 1, 1, 0
ASMIE_FUNC_END asmie_vec_dot_tq1_58_lut_m4

/* ============================================================================
 * 6. gemv_tq1_58_lut (Zero-Multiply Thumb-2 LUT over 16x128 T-MAC Tiles!)
 *    void asmie_gemv_tq1_58_lut_m4(float *y, const void *w_tiles,
 *                                  const void *lut, size_t m, size_t k)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_tq1_58_lut_m4
    ASMIE_THUMB2_PROLOGUE 1, 1, 16
    ASMIE_ARM32_LOAD_ARG5 r12               @ k
    mov     r4, r0                          @ y
    mov     r5, r1                          @ tile_strip
    mov     r6, r2                          @ lut base
    mov     r7, r3                          @ m remaining
    lsrs    r8, r12, #7                     @ nb = k / 128
    movw    r0, #ASMIE_SIZEOF_TILE_TQ1_58
    mul     r0, r8, r0
    str     r0, [sp, #0]                    @ [sp+0] = tile_strip_bytes = nb * 544
    cmp     r7, #0
    beq     ASMIE_L(m4_gtq_exit)

ASMIE_ALIGN_LOOP
ASMIE_L(m4_gtq_strip):
    cmp     r7, #16
    ite     hs
    movhs   r9, #16
    movlo   r9, r7                          @ rem = min(16, m_rem)
    movs    r10, #0                         @ row r = 0 .. rem-1

ASMIE_ALIGN_LOOP
ASMIE_L(m4_gtq_row):
    str     r7,  [sp, #4]                   @ spill m_rem
    str     r9,  [sp, #8]                   @ spill rem
    str     r10, [sp, #12]                  @ spill r

#if ASMIE_HAVE_ARM_FPU
    movs    r0, #0
    vmov    s16, r0
#else
    movs    r9, #0                          @ fp32 acc bits
#endif
    mov     r11, r5                         @ tile_b = tile_strip
    mov     r12, r6                         @ lut_b  = lut
    mov     r7,  r8                         @ b = nb
    cmp     r7, #0
    beq     ASMIE_L(m4_gtq_row_st)

ASMIE_ALIGN_LOOP
ASMIE_L(m4_gtq_blk):
    ldr     r10, [sp, #12]                  @ r
    ldrh    r0, [r11, r10, lsl #1]          @ tile_b.d[r] (f16)
    bl      m4_f16_to_f32
    push    {r0, r4, r5, r6, r7, r8, r9}    @ save d_w & outer regs

    add     r4, r11, #ASMIE_OFF_TQ1_58_TILE_QS
    add     r4, r4, r10                     @ qs_ptr = &tile_b.qs[0][r]
    mov     r5, r12                         @ lut_p  = &lut_b.lut[0][0]
    movs    r6, #0                          @ int32 acc
    movs    r7, #16                         @ 16 groups x 4 pairs = 128 MACs
ASMIE_ALIGN_LOOP
ASMIE_L(m4_gtq_g16):
    ldrb    r0, [r4, #0]                    @ b0: lo=4g, hi=4g+2
    ldrb    r1, [r4, #16]                   @ b1: lo=4g+1, hi=4g+3
    adds    r4, r4, #32                     @ next group

    and     r2, r0, #15
    lsrs    r0, r0, #4
    and     r3, r1, #15
    lsrs    r1, r1, #4

    ldrsb   r2, [r5, r2]                    @ lut[4g][lo]
    adds    r5, r5, #16
    ldrsb   r3, [r5, r3]                    @ lut[4g+1][lo]
    adds    r5, r5, #16
    ldrsb   r0, [r5, r0]                    @ lut[4g+2][hi]
    adds    r5, r5, #16
    ldrsb   r1, [r5, r1]                    @ lut[4g+3][hi]
    adds    r5, r5, #16

    add     r6, r6, r2
    add     r6, r6, r3
    add     r6, r6, r0
    add     r6, r6, r1
    subs    r7, r7, #1
    bne     ASMIE_L(m4_gtq_g16)

    mov     r10, r6                         @ exact int32 block sum
    ldr     r3, [r5]                        @ lut_b.d (r5 is now at +1024!)
    add     r12, r5, #32                    @ next lut block (+1056)
    add     r11, r11, #ASMIE_SIZEOF_TILE_TQ1_58
    pop     {r2, r4, r5, r6, r7, r8, r9}    @ r2=d_w

#if ASMIE_HAVE_ARM_FPU
    vmov    s0, r2
    vmov    s1, r3
    vmov    s2, r10
    vmul.f32 s0, s0, s1
    vcvt.f32.s32 s2, s2
    M4_FMA_F32 s16, s2, s0
#else
    push    {r4, r12}                       @ preserve lut_b (r12) across EABI call (8B aligned)
    mov     r0, r9
    mov     r1, r10
    bl      m4_accum_scaled_i32
    mov     r9, r0
    pop     {r4, r12}
#endif

    subs    r7, r7, #1
    bne     ASMIE_L(m4_gtq_blk)

ASMIE_L(m4_gtq_row_st):
#if ASMIE_HAVE_ARM_FPU
    vmov    r0, s16
    str     r0, [r4], #4
#else
    str     r9, [r4], #4
#endif
    ldr     r7,  [sp, #4]
    ldr     r9,  [sp, #8]
    ldr     r10, [sp, #12]
    adds    r10, r10, #1
    cmp     r10, r9
    blo     ASMIE_L(m4_gtq_row)

    ldr     r0, [sp, #0]
    add     r5, r5, r0                      @ next 16-row tile strip
    subs    r7, r7, r9
    bne     ASMIE_L(m4_gtq_strip)

ASMIE_L(m4_gtq_exit):
    ASMIE_THUMB2_EPILOGUE 1, 1, 16
ASMIE_FUNC_END asmie_gemv_tq1_58_lut_m4

/* ============================================================================
 * 7. vec_dot_f32 (VFP 4x unrolled + unaligned-safe fallback OR soft-float)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f32_m4
ASMIE_L(m4_vdf_entry):
#if ASMIE_HAVE_ARM_FPU
    movs    r12, #0
    vmov    s0, r12                         @ acc = 0.0f
    cbz     r3, ASMIE_L(m4_vdf_st)
    orr     r12, r1, r2
    tst     r12, #3
    bne     ASMIE_L(m4_vdf_unaligned)

    cmp     r3, #4
    blo     ASMIE_L(m4_vdf_1)
ASMIE_ALIGN_LOOP
ASMIE_L(m4_vdf_4):
    vldmia  r1!, {s4-s7}
    vldmia  r2!, {s8-s11}
    M4_FMA_F32 s0, s4, s8
    M4_FMA_F32 s0, s5, s9
    M4_FMA_F32 s0, s6, s10
    M4_FMA_F32 s0, s7, s11
    subs    r3, r3, #4
    cmp     r3, #4
    bhs     ASMIE_L(m4_vdf_4)
ASMIE_L(m4_vdf_1):
    cbz     r3, ASMIE_L(m4_vdf_st)
ASMIE_L(m4_vdf_1_loop):
    vldmia  r1!, {s4}
    vldmia  r2!, {s8}
    M4_FMA_F32 s0, s4, s8
    subs    r3, r3, #1
    bne     ASMIE_L(m4_vdf_1_loop)
    b       ASMIE_L(m4_vdf_st)

ASMIE_L(m4_vdf_unaligned):
    push    {r4, lr}
ASMIE_L(m4_vdf_ua_loop):
    ldr     r12, [r1], #4
    ldr     r4,  [r2], #4
    vmov    s4, r12
    vmov    s8, r4
    M4_FMA_F32 s0, s4, s8
    subs    r3, r3, #1
    bne     ASMIE_L(m4_vdf_ua_loop)
    pop     {r4, lr}

ASMIE_L(m4_vdf_st):
    vmov    r12, s0
    str     r12, [r0]                       @ unaligned-safe store
    bx      lr
#else
    ASMIE_THUMB2_PROLOGUE 1, 0, 0
    mov     r4, r0
    mov     r5, r1
    mov     r6, r2
    mov     r7, r3
    movs    r8, #0
    cbz     r7, ASMIE_L(m4_vdf_sf_st)
ASMIE_ALIGN_LOOP
ASMIE_L(m4_vdf_sf_loop):
    ldr     r0, [r5], #4
    ldr     r1, [r6], #4
    bl      __aeabi_fmul
    mov     r1, r8
    bl      __aeabi_fadd
    mov     r8, r0
    subs    r7, r7, #1
    bne     ASMIE_L(m4_vdf_sf_loop)
ASMIE_L(m4_vdf_sf_st):
    str     r8, [r4]
    ASMIE_THUMB2_EPILOGUE 1, 0, 0
#endif
ASMIE_FUNC_END asmie_vec_dot_f32_m4

/* ============================================================================
 * 8. gemv_f32 (2-row unrolled VFP + unaligned-safe fallback OR soft-float)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_f32_m4
#if ASMIE_HAVE_ARM_FPU
    ASMIE_THUMB2_PROLOGUE 1, 0, 0
    ASMIE_ARM32_LOAD_ARG5 r8                @ k
    mov     r4, r0                          @ y
    mov     r5, r1                          @ w
    mov     r6, r2                          @ x
    mov     r7, r3                          @ m
    lsls    r9, r8, #2                      @ row_bytes = k * 4
    orr     r0, r5, r6
    tst     r0, #3
    bne     ASMIE_L(m4_gf_ua_row)

    cmp     r7, #2
    blo     ASMIE_L(m4_gf_tail)
ASMIE_ALIGN_LOOP
ASMIE_L(m4_gf_r2):
    mov     r10, r5                         @ w0
    add     r11, r5, r9                     @ w1
    add     r5, r11, r9                     @ next 2 rows
    mov     r12, r6                         @ x ptr
    mov     r3, r8                          @ rem k
    movs    r0, #0
    vmov    s0, r0
    vmov    s1, r0

    cmp     r3, #4
    blo     ASMIE_L(m4_gf_r2_1)
ASMIE_ALIGN_LOOP
ASMIE_L(m4_gf_r2_4):
    vldmia  r12!, {s4-s7}                   @ x[0..3] loaded ONCE!
    vldmia  r10!, {s8-s11}
    M4_FMA_F32 s0, s4, s8
    M4_FMA_F32 s0, s5, s9
    M4_FMA_F32 s0, s6, s10
    M4_FMA_F32 s0, s7, s11
    vldmia  r11!, {s8-s11}
    M4_FMA_F32 s1, s4, s8
    M4_FMA_F32 s1, s5, s9
    M4_FMA_F32 s1, s6, s10
    M4_FMA_F32 s1, s7, s11
    subs    r3, r3, #4
    cmp     r3, #4
    bhs     ASMIE_L(m4_gf_r2_4)
ASMIE_L(m4_gf_r2_1):
    cbz     r3, ASMIE_L(m4_gf_r2_st)
ASMIE_L(m4_gf_r2_1_loop):
    vldmia  r12!, {s4}
    vldmia  r10!, {s8}
    vldmia  r11!, {s9}
    M4_FMA_F32 s0, s4, s8
    M4_FMA_F32 s1, s4, s9
    subs    r3, r3, #1
    bne     ASMIE_L(m4_gf_r2_1_loop)
ASMIE_L(m4_gf_r2_st):
    vmov    r0, s0
    vmov    r1, s1
    str     r0, [r4], #4
    str     r1, [r4], #4
    subs    r7, r7, #2
    cmp     r7, #2
    bhs     ASMIE_L(m4_gf_r2)

ASMIE_L(m4_gf_tail):
    cbz     r7, ASMIE_L(m4_gf_done)
ASMIE_L(m4_gf_ua_row):
    cbz     r7, ASMIE_L(m4_gf_done)
ASMIE_L(m4_gf_ua_loop):
    mov     r0, r4
    mov     r1, r5
    mov     r2, r6
    mov     r3, r8
    bl      ASMIE_L(m4_vdf_entry)
    adds    r4, r4, #4
    add     r5, r5, r9
    subs    r7, r7, #1
    bne     ASMIE_L(m4_gf_ua_loop)
ASMIE_L(m4_gf_done):
    ASMIE_THUMB2_EPILOGUE 1, 0, 0
#else
    ASMIE_THUMB2_PROLOGUE 1, 0, 0
    ASMIE_ARM32_LOAD_ARG5 r8
    mov     r4, r0
    mov     r5, r1
    mov     r6, r2
    mov     r7, r3
    lsls    r9, r8, #2
    cbz     r7, ASMIE_L(m4_gf_sf_done)
ASMIE_ALIGN_LOOP
ASMIE_L(m4_gf_sf_row):
    mov     r0, r4
    mov     r1, r5
    mov     r2, r6
    mov     r3, r8
    bl      ASMIE_L(m4_vdf_entry)
    adds    r4, r4, #4
    add     r5, r5, r9
    subs    r7, r7, #1
    bne     ASMIE_L(m4_gf_sf_row)
ASMIE_L(m4_gf_sf_done):
    ASMIE_THUMB2_EPILOGUE 1, 0, 0
#endif
ASMIE_FUNC_END asmie_gemv_f32_m4

/* ============================================================================
 * 9. vec_add_f32 (VFP 4x unrolled + unaligned-safe fallback OR soft-float)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_add_f32_m4
#if ASMIE_HAVE_ARM_FPU
    cbz     r3, ASMIE_L(m4_vadd_done)
    orr     r12, r0, r1
    orr     r12, r12, r2
    tst     r12, #3
    bne     ASMIE_L(m4_vadd_ua)

    cmp     r3, #4
    blo     ASMIE_L(m4_vadd_1)
ASMIE_ALIGN_LOOP
ASMIE_L(m4_vadd_4):
    vldmia  r1!, {s0-s3}
    vldmia  r2!, {s4-s7}
    vadd.f32 s0, s0, s4
    vadd.f32 s1, s1, s5
    vadd.f32 s2, s2, s6
    vadd.f32 s3, s3, s7
    vstmia  r0!, {s0-s3}
    subs    r3, r3, #4
    cmp     r3, #4
    bhs     ASMIE_L(m4_vadd_4)
ASMIE_L(m4_vadd_1):
    cbz     r3, ASMIE_L(m4_vadd_done)
ASMIE_L(m4_vadd_1_loop):
    vldmia  r1!, {s0}
    vldmia  r2!, {s4}
    vadd.f32 s0, s0, s4
    vstmia  r0!, {s0}
    subs    r3, r3, #1
    bne     ASMIE_L(m4_vadd_1_loop)
    bx      lr

ASMIE_L(m4_vadd_ua):
    push    {r4, lr}
ASMIE_L(m4_vadd_ua_loop):
    ldr     r12, [r1], #4
    ldr     r4,  [r2], #4
    vmov    s0, r12
    vmov    s4, r4
    vadd.f32 s0, s0, s4
    vmov    r12, s0
    str     r12, [r0], #4
    subs    r3, r3, #1
    bne     ASMIE_L(m4_vadd_ua_loop)
    pop     {r4, pc}

ASMIE_L(m4_vadd_done):
    bx      lr
#else
    ASMIE_THUMB2_PROLOGUE 0, 0, 0
    mov     r4, r0
    mov     r5, r1
    mov     r6, r2
    mov     r7, r3
    cbz     r7, ASMIE_L(m4_vadd_sf_done)
ASMIE_ALIGN_LOOP
ASMIE_L(m4_vadd_sf_loop):
    ldr     r0, [r5], #4
    ldr     r1, [r6], #4
    bl      __aeabi_fadd
    str     r0, [r4], #4
    subs    r7, r7, #1
    bne     ASMIE_L(m4_vadd_sf_loop)
ASMIE_L(m4_vadd_sf_done):
    ASMIE_THUMB2_EPILOGUE 0, 0, 0
#endif
ASMIE_FUNC_END asmie_vec_add_f32_m4

/* ============================================================================
 * 10. rmsnorm_f32 (hardfp / softfp / soft-float; eps=0 & unaligned safe!)
 *     void asmie_rmsnorm_f32_m4(float *out, const float *x,
 *                               const float *weight, size_t n, float eps)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_f32_m4
#if ASMIE_HAVE_ARM_FPU
    ASMIE_THUMB2_PROLOGUE 0, 0, 0
    ASMIE_ARM32_LOAD_F32_ARG5 s1, r12       @ s1 = eps (hardfp s0 OR softfp stack!)
    cmp     r3, #0
    beq     ASMIE_L(m4_rms_done)

    mov     r4, r1                          @ x scan
    mov     r5, r3                          @ n
    movs    r6, #0
    vmov    s0, r6                          @ ss = 0.0f
ASMIE_ALIGN_LOOP
ASMIE_L(m4_rms_ss):
    ldr     r7, [r4], #4                    @ unaligned-safe load
    vmov    s2, r7
    M4_FMA_F32 s0, s2, s2
    subs    r5, r5, #1
    bne     ASMIE_L(m4_rms_ss)

    vmov    s2, r3
    vcvt.f32.u32 s2, s2                     @ (float)n
    vdiv.f32 s0, s0, s2                     @ ss / n
    vadd.f32 s0, s0, s1                     @ mean_sq = ss/n + eps

    /* Guard mean_sq <= 0.0f (e.g. x == 0 && eps == 0) -> inv_rms = 0.0f */
    vcmp.f32 s0, #0.0
    vmrs    APSR_nzcv, FPSCR
    bgt     ASMIE_L(m4_rms_pos)
    movs    r6, #0
    vmov    s0, r6
    b       ASMIE_L(m4_rms_scale)
ASMIE_L(m4_rms_pos):
    vsqrt.f32 s0, s0                        @ rms
    vmov.f32 s2, #1.0
    vdiv.f32 s0, s2, s0                     @ inv_rms = 1.0f / rms

ASMIE_L(m4_rms_scale):
    cbz     r2, ASMIE_L(m4_rms_now)
ASMIE_ALIGN_LOOP
ASMIE_L(m4_rms_w):
    ldr     r6, [r1], #4
    ldr     r7, [r2], #4
    vmov    s2, r6
    vmov    s3, r7
    vmul.f32 s2, s2, s0
    vmul.f32 s2, s2, s3
    vmov    r6, s2
    str     r6, [r0], #4
    subs    r3, r3, #1
    bne     ASMIE_L(m4_rms_w)
    b       ASMIE_L(m4_rms_done)
ASMIE_L(m4_rms_now):
    ldr     r6, [r1], #4
    vmov    s2, r6
    vmul.f32 s2, s2, s0
    vmov    r6, s2
    str     r6, [r0], #4
    subs    r3, r3, #1
    bne     ASMIE_L(m4_rms_now)
ASMIE_L(m4_rms_done):
    ASMIE_THUMB2_EPILOGUE 0, 0, 0

#else /* Soft-float Cortex-M4: Lomont 0x5F375A86 + 3x NR (< 1 ULP, zero sqrtf!) */
    ASMIE_THUMB2_PROLOGUE 1, 0, 0
    ASMIE_ARM32_LOAD_F32_ARG5 s0, r10       @ r10 = eps bits from stack
    mov     r4, r0                          @ out
    mov     r5, r1                          @ x
    mov     r6, r2                          @ weight
    mov     r7, r3                          @ n
    cmp     r7, #0
    beq     ASMIE_L(m4_rmssf_done)

    /* Pass 1: sum of squares */
    mov     r8, r5
    mov     r9, r7
    movs    r11, #0                         @ ss = 0.0f
ASMIE_ALIGN_LOOP
ASMIE_L(m4_rmssf_ss):
    ldr     r0, [r8], #4
    mov     r1, r0
    bl      __aeabi_fmul
    mov     r1, r11
    bl      __aeabi_fadd
    mov     r11, r0
    subs    r9, r9, #1
    bne     ASMIE_L(m4_rmssf_ss)

    /* mean_sq = ss / (float)n + eps */
    mov     r0, r7
    bl      __aeabi_ui2f
    mov     r1, r0
    mov     r0, r11
    bl      __aeabi_fdiv
    mov     r1, r10
    bl      __aeabi_fadd
    mov     r8, r0                          @ r8 = mean_sq

    /* Guard mean_sq <= 0.0f or +Inf -> inv_rms = 0.0f (no NaN/Inf!) */
    movs    r1, #0
    bl      __aeabi_fcmpgt
    cmp     r0, #0
    beq     ASMIE_L(m4_rmssf_zero)
    lsrs    r1, r8, #23
    cmp     r1, #255
    bne     ASMIE_L(m4_rmssf_pos)
ASMIE_L(m4_rmssf_zero):
    movs    r10, #0
    b       ASMIE_L(m4_rmssf_p2)

ASMIE_L(m4_rmssf_pos):
    /* half_x = 0.5f * mean_sq */
    mov     r0, r8
    ldr     r1, =0x3F000000                 @ 0.5f
    bl      __aeabi_fmul
    mov     r9, r0                          @ r9 = half_x

    /* Lomont magic seed: y = 0x5F375A86 - (mean_sq >> 1) */
    ldr     r10, =0x5F375A86
    sub     r10, r10, r8, lsr #1            @ r10 = y

    /* 3 Newton-Raphson iterations: y = y * (1.5f - half_x * y * y) */
    movs    r11, #3
ASMIE_L(m4_rmssf_nr):
    mov     r0, r10
    mov     r1, r10
    bl      __aeabi_fmul                    @ y * y
    mov     r1, r9
    bl      __aeabi_fmul                    @ half_x * y * y
    mov     r1, r0
    ldr     r0, =0x3FC00000                 @ 1.5f
    bl      __aeabi_fsub                    @ 1.5f - half_x*y*y
    mov     r1, r10
    bl      __aeabi_fmul
    mov     r10, r0
    subs    r11, r11, #1
    bne     ASMIE_L(m4_rmssf_nr)

    /* Pass 2: out[i] = x[i] * inv_rms * weight[i] */
ASMIE_ALIGN_LOOP
ASMIE_L(m4_rmssf_p2):
    ldr     r0, [r5], #4
    mov     r1, r10
    bl      __aeabi_fmul
    cbz     r6, ASMIE_L(m4_rmssf_st)
    ldr     r1, [r6], #4
    bl      __aeabi_fmul
ASMIE_L(m4_rmssf_st):
    str     r0, [r4], #4
    subs    r7, r7, #1
    bne     ASMIE_L(m4_rmssf_p2)

ASMIE_L(m4_rmssf_done):
    ASMIE_THUMB2_EPILOGUE 1, 0, 0
    .ltorg
#endif
ASMIE_FUNC_END asmie_rmsnorm_f32_m4

/* ============================================================================
 * 11. spin_barrier_wait:
 *     - Bare-metal / single-core MCU: 2-byte bx lr
 *     - Hosted multi-core ARMv7-A Linux: real ldrex/strex + dmb ish + wfe/sev
 * ============================================================================ */
#if ASMIE_MCU || ASMIE_NO_THREADS
ASMIE_FUNC_HIDDEN asmie_arm_mcu_spin_barrier_wait_m4
    bx      lr
ASMIE_FUNC_END asmie_arm_mcu_spin_barrier_wait_m4
#else
ASMIE_FUNC_HIDDEN asmie_armv7_spin_barrier_wait
    cmp     r0, #0
    beq     ASMIE_L(v7_bar_done)
    cmp     r1, #1
    bls     ASMIE_L(v7_bar_done)
    push    {r4, r5, lr}
    adds    r2, r0, #ASMIE_OFF_BARRIER_GEN
    ldr     r3, [r2]                        @ snapshot old gen BEFORE arrival
    dmb     ish
ASMIE_ALIGN_LOOP
ASMIE_L(v7_bar_retry):
    ldrex   r4, [r0]
    adds    r5, r4, #1
    strex   r4, r5, [r0]
    cmp     r4, #0
    bne     ASMIE_L(v7_bar_retry)
    dmb     ish
    cmp     r5, r1
    beq     ASMIE_L(v7_bar_last)
ASMIE_ALIGN_LOOP
ASMIE_L(v7_bar_spin):
    ldrex   r4, [r2]                        @ arm global monitor on gen cacheline
    cmp     r4, r3
    bne     ASMIE_L(v7_bar_wake)
    wfe                                     @ low-power wait until monitor clear / sev
    b       ASMIE_L(v7_bar_spin)
ASMIE_L(v7_bar_wake):
    clrex
    dmb     ish
    pop     {r4, r5, pc}
ASMIE_L(v7_bar_last):
    movs    r4, #0
    str     r4, [r0]                        @ reset count = 0
    dmb     ish
    adds    r3, r3, #1
    str     r3, [r2]                        @ release gen + 1
    dsb     ish
    sev                                     @ wake all waiting cores
    pop     {r4, r5, pc}
ASMIE_L(v7_bar_done):
    bx      lr
ASMIE_FUNC_END asmie_armv7_spin_barrier_wait
#endif

#endif /* __ARM_FEATURE_DSP */

ASMIE_FILE_FOOTER
