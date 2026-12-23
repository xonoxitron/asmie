/* ============================================================================
 * ASMIE-NANO - ARMv7E-M / ARMv7-A Thumb-2 DSP Zero-Float Tiny-LLM Kernels
 * File: src/kernels/arm_mcu/arm_cm4_nano.S
 *
 * Targets: ARM Cortex-M4, Cortex-M4F, Cortex-M7, Cortex-M33 (ARMv7E-M DSP),
 *          and hosted ARMv7-A Linux (armhf).
 * Strict constraints:
 *   - ZERO float/VFP instructions (pure integer Thumb-2 + DSP SIMD).
 *   - ZERO hardware multiply in TQ2 ternary GEMV (predicated IT add/sub).
 *   - 2 MACs/cycle signed int8 dot product via sxtb16 + smlad.
 *   - 100% XIP Flash safe and unaligned-pointer safe.
 *
 * Kernels:
 *   - asmie_nano_gemv_tq2_cm4 : 4-col unrolled branchless IT zero-mul TQ2 GEMV
 *   - asmie_nano_dot_i8_cm4   : sxtb16 + smlad (4 int8 MACs/iter) dot product
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if defined(__ARM_FEATURE_DSP) && !defined(__ARM_ARCH_6M__)

ASMIE_FILE_HEADER

/* ============================================================================
 * 1. Zero-Multiply 2-Bit Ternary GEMV (4 trits/byte: 00=0, 01=+1, 10=-1, 11=0)
 *    void asmie_nano_gemv_tq2_cm4(int32_t *y, const uint8_t *w_tq2,
 *                                 const int8_t *x, uint32_t rows,
 *                                 uint32_t cols)
 *    r0=y, r1=w_tq2, r2=x, r3=rows, [sp, #0]=cols
 *
 *    Uses trit(b1, b0) = b0 - b1 with hardware Thumb-2 IT predication
 *    (zero mispredicts inside 4-trit decode, zero multiplies, cbz zero-skip!).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_nano_gemv_tq2_cm4
    ASMIE_THUMB2_PROLOGUE 1, 0, 0           @ saves r4-r11, lr; args intact
    ASMIE_ARM32_LOAD_ARG5 r9                @ r9 = cols

    cmp     r0, #0
    beq     ASMIE_L(nm4_exit)
    cmp     r3, #0
    beq     ASMIE_L(nm4_exit)
    cmp     r9, #0
    beq     ASMIE_L(nm4_zero_rows)
    cmp     r1, #0
    beq     ASMIE_L(nm4_zero_rows)
    cmp     r2, #0
    beq     ASMIE_L(nm4_zero_rows)

    mov     r10, r2                         @ r10 = x_base

ASMIE_ALIGN_LOOP
ASMIE_L(nm4_row):
    mov     r5, r10                         @ x scan ptr
    mov     r6, r9                          @ cols remaining
    movs    r4, #0                          @ int32 row accumulator

    cmp     r6, #4
    blo     ASMIE_L(nm4_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(nm4_c4):
    ldrb    r7, [r1], #1                    @ load 4 packed trits from XIP Flash
    cbz     r7, ASMIE_L(nm4_c4_next)        @ 1-cycle skip for 4 zero weights

    /* Trit 0: bits [1:0] * x[0] */
    ldrsb   r8, [r5, #0]
    tst     r7, #1
    it      ne
    addne   r4, r4, r8
    tst     r7, #2
    it      ne
    subne   r4, r4, r8

    /* Trit 1: bits [3:2] * x[1] */
    ldrsb   r8, [r5, #1]
    tst     r7, #4
    it      ne
    addne   r4, r4, r8
    tst     r7, #8
    it      ne
    subne   r4, r4, r8

    /* Trit 2: bits [5:4] * x[2] */
    ldrsb   r8, [r5, #2]
    tst     r7, #16
    it      ne
    addne   r4, r4, r8
    tst     r7, #32
    it      ne
    subne   r4, r4, r8

    /* Trit 3: bits [7:6] * x[3] */
    ldrsb   r8, [r5, #3]
    tst     r7, #64
    it      ne
    addne   r4, r4, r8
    tst     r7, #128
    it      ne
    subne   r4, r4, r8

ASMIE_L(nm4_c4_next):
    adds    r5, r5, #4
    subs    r6, r6, #4
    cmp     r6, #4
    bhs     ASMIE_L(nm4_c4)

ASMIE_L(nm4_tail_chk):
    cbz     r6, ASMIE_L(nm4_st)
    ldrb    r7, [r1], #1                    @ final partial byte (1..3 trits)
ASMIE_L(nm4_tail):
    ldrsb   r8, [r5], #1
    ubfx    r12, r7, #0, #2
    lsrs    r7, r7, #2
    tst     r12, #1
    it      ne
    addne   r4, r4, r8
    tst     r12, #2
    it      ne
    subne   r4, r4, r8
    subs    r6, r6, #1
    bne     ASMIE_L(nm4_tail)

ASMIE_L(nm4_st):
    str     r4, [r0], #4
    subs    r3, r3, #1
    bne     ASMIE_L(nm4_row)
    b       ASMIE_L(nm4_exit)

ASMIE_L(nm4_zero_rows):
    movs    r4, #0
ASMIE_L(nm4_zr_loop):
    str     r4, [r0], #4
    subs    r3, r3, #1
    bne     ASMIE_L(nm4_zr_loop)

ASMIE_L(nm4_exit):
    ASMIE_THUMB2_EPILOGUE 1, 0, 0
ASMIE_FUNC_END asmie_nano_gemv_tq2_cm4

/* ============================================================================
 * 2. DSP Signed Int8 Dot Product (sxtb16 + smlad, 2 MACs/cycle!)
 *    int32_t asmie_nano_dot_i8_cm4(const int8_t *a, const int8_t *b,
 *                                  uint32_t n)
 *    r0=a, r1=b, r2=n -> returns int32_t in r0 (unaligned-pointer safe!)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_nano_dot_i8_cm4
    push    {r4, r5, r6, r7}                @ 16B (8B aligned, leaf function)
    movs    r3, #0                          @ int32 acc = 0
    cbz     r2, ASMIE_L(nm4_dot_done)
    cbz     r0, ASMIE_L(nm4_dot_done)
    cbz     r1, ASMIE_L(nm4_dot_done)

    cmp     r2, #4
    blo     ASMIE_L(nm4_dot_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(nm4_dot_4):
    ldr     r4, [r0], #4                    @ 4x int8 a[0..3] (unaligned-safe ldr)
    ldr     r5, [r1], #4                    @ 4x int8 b[0..3]
    sxtb16  r6, r4                          @ (a[2], a[0]) as 2x int16
    sxtb16  r7, r5                          @ (b[2], b[0]) as 2x int16
    smlad   r3, r6, r7, r3                  @ acc += a[0]*b[0] + a[2]*b[2]
    sxtb16  r6, r4, ror #8                  @ (a[3], a[1]) as 2x int16
    sxtb16  r7, r5, ror #8                  @ (b[3], b[1]) as 2x int16
    smlad   r3, r6, r7, r3                  @ acc += a[1]*b[1] + a[3]*b[3]
    subs    r2, r2, #4
    cmp     r2, #4
    bhs     ASMIE_L(nm4_dot_4)

ASMIE_L(nm4_dot_tail):
    cbz     r2, ASMIE_L(nm4_dot_done)
ASMIE_L(nm4_dot_1):
    ldrsb   r4, [r0], #1
    ldrsb   r5, [r1], #1
    mla     r3, r4, r5, r3
    subs    r2, r2, #1
    bne     ASMIE_L(nm4_dot_1)

ASMIE_L(nm4_dot_done):
    mov     r0, r3
    pop     {r4, r5, r6, r7}
    bx      lr
ASMIE_FUNC_END asmie_nano_dot_i8_cm4

#endif /* __ARM_FEATURE_DSP */

ASMIE_FILE_FOOTER
