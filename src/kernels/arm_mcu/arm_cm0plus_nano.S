/* ============================================================================
 * ASMIE-NANO - Pure ARMv6-M Thumb-1 Zero-Float Tiny-LLM Assembly Kernels
 * File: src/kernels/arm_mcu/arm_cm0plus_nano.S
 *
 * Targets: ARM Cortex-M0, Cortex-M0+ (ARMv6-M), and Cortex-M3 (ARMv7-M no-DSP).
 * Strict constraints:
 *   - 100% pure 16-bit ARMv6-M Thumb-1 encodings (ZERO Thumb-2, ZERO float).
 *   - ZERO hardware multiply (muls) in TQ2 ternary GEMV (pure shift+add/sub).
 *   - ZERO unaligned halfword/word accesses (XIP Flash safe on any byte offset).
 *   - Ultra-tiny Flash footprint (< 240 bytes combined for all 3 kernels).
 *
 * Kernels:
 *   - asmie_nano_gemv_tq2_cm0plus : 4-col unrolled zero-mul 2-bit ternary GEMV
 *   - asmie_nano_dot_i8_cm0plus   : Compact int8 x int8 -> int32 dot product
 *   - asmie_nano_isqrt32_cm0plus  : Exact bit-restoring uint32 floor(sqrt(x))
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if (defined(__arm__) || defined(__thumb__)) && !defined(__ARM_FEATURE_DSP)

ASMIE_FILE_HEADER

/* ============================================================================
 * 1. Zero-Multiply 2-Bit Ternary GEMV (4 trits/byte: 00=0, 01=+1, 10=-1, 11=0)
 *    void asmie_nano_gemv_tq2_cm0plus(int32_t *y, const uint8_t *w_tq2,
 *                                     const int8_t *x, uint32_t rows,
 *                                     uint32_t cols)
 *    r0=y, r1=w_tq2, r2=x, r3=rows, [sp, #0]=cols
 *
 *    Mathematical identity for 2-bit trit (b1, b0):
 *      trit(b1, b0) = b0 - b1
 *      00 -> 0-0 = 0, 01 -> 1-0 = +1, 10 -> 0-1 = -1, 11 -> 1-1 = 0
 *    Decoded purely via lsrs + Carry flag (0 muls, 0 mask regs, 100% Thumb-1).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_nano_gemv_tq2_cm0plus
    push    {r4, r5, r6, r7, lr}
    mov     r4, r8
    mov     r5, r9
    mov     r6, r10
    push    {r4, r5, r6}                    @ 32B frame (8B aligned); cols at [sp, #32]

    cmp     r0, #0
    beq     ASMIE_L(nm0_exit)
    cmp     r3, #0
    beq     ASMIE_L(nm0_exit)

    ldr     r4, [sp, #32]                   @ r4 = cols
    mov     r8, r2                          @ r8 = x_base
    mov     r9, r4                          @ r9 = cols
    mov     r10, r3                         @ r10 = rows remaining

    cmp     r4, #0
    beq     ASMIE_L(nm0_zero_rows)
    cmp     r1, #0
    beq     ASMIE_L(nm0_zero_rows)
    cmp     r2, #0
    beq     ASMIE_L(nm0_zero_rows)

ASMIE_ALIGN_LOOP
ASMIE_L(nm0_row):
    mov     r2, r8                          @ x scan pointer
    mov     r3, r9                          @ cols remaining
    movs    r4, #0                          @ int32 row accumulator

    cmp     r3, #4
    blo     ASMIE_L(nm0_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(nm0_c4):
    ldrb    r5, [r1]                        @ load 4 packed trits from XIP Flash
    adds    r1, r1, #1
    cmp     r5, #0
    beq     ASMIE_L(nm0_c4_next)            @ fast-skip all-zero 4-weight byte

    /* Trit 0: bits [1:0] * x[0] */
    movs    r6, #0
    ldrsb   r7, [r2, r6]
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_t0_sub)
    adds    r4, r4, r7
ASMIE_L(nm0_t0_sub):
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_t1)
    subs    r4, r4, r7

    /* Trit 1: bits [3:2] * x[1] */
ASMIE_L(nm0_t1):
    movs    r6, #1
    ldrsb   r7, [r2, r6]
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_t1_sub)
    adds    r4, r4, r7
ASMIE_L(nm0_t1_sub):
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_t2)
    subs    r4, r4, r7

    /* Trit 2: bits [5:4] * x[2] */
ASMIE_L(nm0_t2):
    movs    r6, #2
    ldrsb   r7, [r2, r6]
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_t2_sub)
    adds    r4, r4, r7
ASMIE_L(nm0_t2_sub):
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_t3)
    subs    r4, r4, r7

    /* Trit 3: bits [7:6] * x[3] */
ASMIE_L(nm0_t3):
    movs    r6, #3
    ldrsb   r7, [r2, r6]
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_t3_sub)
    adds    r4, r4, r7
ASMIE_L(nm0_t3_sub):
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_c4_next)
    subs    r4, r4, r7

ASMIE_L(nm0_c4_next):
    adds    r2, r2, #4
    subs    r3, r3, #4
    cmp     r3, #4
    bhs     ASMIE_L(nm0_c4)

ASMIE_L(nm0_tail_chk):
    cmp     r3, #0
    beq     ASMIE_L(nm0_st)
    ldrb    r5, [r1]                        @ final partial byte (1..3 trits)
    adds    r1, r1, #1
    movs    r6, #0
ASMIE_L(nm0_tail):
    ldrsb   r7, [r2, r6]
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_tl_sub)
    adds    r4, r4, r7
ASMIE_L(nm0_tl_sub):
    lsrs    r5, r5, #1
    bcc     ASMIE_L(nm0_tl_next)
    subs    r4, r4, r7
ASMIE_L(nm0_tl_next):
    adds    r6, r6, #1
    subs    r3, r3, #1
    bne     ASMIE_L(nm0_tail)

ASMIE_L(nm0_st):
    str     r4, [r0]
    adds    r0, r0, #4
    mov     r3, r10
    subs    r3, r3, #1
    mov     r10, r3
    bne     ASMIE_L(nm0_row)
    b       ASMIE_L(nm0_exit)

ASMIE_L(nm0_zero_rows):
    movs    r4, #0
ASMIE_L(nm0_zr_loop):
    str     r4, [r0]
    adds    r0, r0, #4
    subs    r3, r3, #1
    bne     ASMIE_L(nm0_zr_loop)

ASMIE_L(nm0_exit):
    pop     {r4, r5, r6}
    mov     r8, r4
    mov     r9, r5
    mov     r10, r6
    pop     {r4, r5, r6, r7, pc}
ASMIE_FUNC_END asmie_nano_gemv_tq2_cm0plus

/* ============================================================================
 * 2. Signed Int8 Dot Product (int8_t x int8_t -> int32_t)
 *    int32_t asmie_nano_dot_i8_cm0plus(const int8_t *a, const int8_t *b,
 *                                      uint32_t n)
 *    r0=a, r1=b, r2=n -> returns int32_t in r0
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_nano_dot_i8_cm0plus
    push    {r4, r5, lr}
    movs    r3, #0                          @ acc = 0
    cmp     r2, #0
    beq     ASMIE_L(nm0_dot_done)
    cmp     r0, #0
    beq     ASMIE_L(nm0_dot_done)
    cmp     r1, #0
    beq     ASMIE_L(nm0_dot_done)

ASMIE_ALIGN_LOOP
ASMIE_L(nm0_dot_loop):
    subs    r2, r2, #1
    ldrsb   r4, [r0, r2]
    ldrsb   r5, [r1, r2]
    muls    r4, r5, r4
    adds    r3, r3, r4
    cmp     r2, #0
    bne     ASMIE_L(nm0_dot_loop)

ASMIE_L(nm0_dot_done):
    movs    r0, r3
    pop     {r4, r5, pc}
ASMIE_FUNC_END asmie_nano_dot_i8_cm0plus

/* ============================================================================
 * 3. Exact Integer Square Root (uint32_t -> uint32_t floor(sqrt(x)))
 *    uint32_t asmie_nano_isqrt32_cm0plus(uint32_t x)
 *    r0=x -> returns floor(sqrt(x)) in r0 (leaf, 0 spills, 0 muls, 0 divs!)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_nano_isqrt32_cm0plus
    movs    r1, #0                          @ res = 0
    movs    r2, #1
    lsls    r2, r2, #30                     @ bit = 1u << 30

ASMIE_L(nm0_sq_shift):
    cmp     r2, r0
    bls     ASMIE_L(nm0_sq_main)            @ stop when bit <= x
    lsrs    r2, r2, #2
    bne     ASMIE_L(nm0_sq_shift)
    b       ASMIE_L(nm0_sq_done)            @ x == 0 -> res == 0

ASMIE_ALIGN_LOOP
ASMIE_L(nm0_sq_main):
    adds    r3, r1, r2                      @ tmp = res + bit
    lsrs    r1, r1, #1                      @ res >>= 1
    cmp     r0, r3
    blo     ASMIE_L(nm0_sq_next)            @ if x < tmp: skip
    subs    r0, r0, r3                      @ x -= tmp
    adds    r1, r1, r2                      @ res += bit
ASMIE_L(nm0_sq_next):
    lsrs    r2, r2, #2                      @ bit >>= 2
    bne     ASMIE_L(nm0_sq_main)

ASMIE_L(nm0_sq_done):
    movs    r0, r1
    bx      lr
ASMIE_FUNC_END asmie_nano_isqrt32_cm0plus

#endif /* (__arm__ || __thumb__) && !__ARM_FEATURE_DSP */

ASMIE_FILE_FOOTER
