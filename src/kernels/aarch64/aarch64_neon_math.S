/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/aarch64/aarch64_neon_math.S
 *
 * Hand-tuned AArch64 NEON math, normalization, quantization, RoPE, Softmax,
 * SwiGLU, SiLU, and elementwise kernels (ARMv8.0 baseline NEON).
 *
 * ABI: Strict AAPCS64 (ELF + Mach-O portable, ZERO x18 usage).
 *      Uses caller-saved v0..v7, v16..v31 so zero callee-saved FP spills.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if defined(__aarch64__) || defined(_M_ARM64)

ASMIE_FILE_HEADER

/* ============================================================================
 * Shared Read-Only Constants (Cody-Waite Degree-6 Minimax expf, <= 2 ULP)
 * ============================================================================ */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_16
ASMIE_L(a64_expf_consts):
    .word ASMIE_EXPF_LO_HEX         /* +0  : v20 = -87.33654475f */
    .word ASMIE_EXPF_HI_HEX         /* +4  : v21 = +88.37626266f */
    .word ASMIE_EXPF_LOG2E_HEX      /* +8  : v22 =  1.442695022f */
    .word ASMIE_EXPF_LN2_HI_HEX     /* +12 : v23 =  0.693145752f */
    .word ASMIE_EXPF_LN2_LO_HEX     /* +16 : v24 =  1.428606765e-6f */
    .word ASMIE_EXPF_C6_HEX         /* +20 : v25 =  1/720 */
    .word ASMIE_EXPF_C5_HEX         /* +24 : v26 =  1/120 */
    .word ASMIE_EXPF_C4_HEX         /* +28 : v27 =  1/24  */
    .word ASMIE_EXPF_C3_HEX         /* +32 : v28 =  1/6   */
    .word ASMIE_EXPF_C2_HEX         /* +36 : v29 =  0.5f  */
    .word ASMIE_EXPF_ONE_HEX        /* +40 : v30 =  1.0f  */
    .word ASMIE_EXPF_BIAS_INT       /* +44 : v31 =  127   */

ASMIE_ALIGN_16
ASMIE_L(a64_f32_127):
    .word 0x42FE0000                /* 127.0f */

ASMIE_ALIGN_16
ASMIE_L(a64_tanh_consts):
    .word 0x41200000                /* +0  : 10.0f */
    .word 0x3D800000                /* +4  : 0.0625f */
    .word 0x3EAAAAAB                /* +8  : 0.333333343f (1/3) */
    .word 0x3E088889                /* +12 : 0.133333340f (2/15) */

    .text

/* Load all 12 Cody-Waite expf constants into v20..v31 using scratch GPR \xtmp */
.macro A64_LOAD_EXPF_CONSTS xtmp
    ASMIE_A64_ADR \xtmp, ASMIE_L(a64_expf_consts)
    ld1r    {v20.4s}, [\xtmp], #4
    ld1r    {v21.4s}, [\xtmp], #4
    ld1r    {v22.4s}, [\xtmp], #4
    ld1r    {v23.4s}, [\xtmp], #4
    ld1r    {v24.4s}, [\xtmp], #4
    ld1r    {v25.4s}, [\xtmp], #4
    ld1r    {v26.4s}, [\xtmp], #4
    ld1r    {v27.4s}, [\xtmp], #4
    ld1r    {v28.4s}, [\xtmp], #4
    ld1r    {v29.4s}, [\xtmp], #4
    ld1r    {v30.4s}, [\xtmp], #4
    ld1r    {v31.4s}, [\xtmp]
.endm

/*
 * Vectorized 4-wide Cody-Waite degree-6 expf(v_in) -> v_out (<= 2 ULP).
 * Requires A64_LOAD_EXPF_CONSTS in v20..v31.
 * v_t1, v_t2, v_t3 must be distinct from each other and from v_out.
 * v_out may alias v_in.
 */
.macro A64_NEON_EXPF_4S v_out, v_in, v_t1, v_t2, v_t3
    fmaxnm  \v_t1\().4s, \v_in\().4s, v20.4s
    fminnm  \v_t1\().4s, \v_t1\().4s, v21.4s
    fmul    \v_t2\().4s, \v_t1\().4s, v22.4s
    frintn  \v_t2\().4s, \v_t2\().4s
    fcvtzs  \v_t3\().4s, \v_t2\().4s
    fmls    \v_t1\().4s, \v_t2\().4s, v23.4s
    fmls    \v_t1\().4s, \v_t2\().4s, v24.4s
    mov     \v_out\().16b, v26.16b
    fmla    \v_out\().4s, \v_t1\().4s, v25.4s
    mov     \v_t2\().16b, v27.16b
    fmla    \v_t2\().4s, \v_out\().4s, \v_t1\().4s
    mov     \v_out\().16b, v28.16b
    fmla    \v_out\().4s, \v_t2\().4s, \v_t1\().4s
    mov     \v_t2\().16b, v29.16b
    fmla    \v_t2\().4s, \v_out\().4s, \v_t1\().4s
    mov     \v_out\().16b, v30.16b
    fmla    \v_out\().4s, \v_t2\().4s, \v_t1\().4s
    mov     \v_t2\().16b, v30.16b
    fmla    \v_t2\().4s, \v_out\().4s, \v_t1\().4s
    add     \v_t3\().4s, \v_t3\().4s, v31.4s
    shl     \v_t3\().4s, \v_t3\().4s, #23
    fmul    \v_out\().4s, \v_t2\().4s, \v_t3\().4s
.endm

/* ============================================================================
 * 1. rmsnorm_f32 (frsqrte + 2x frsqrts full 24-bit accuracy)
 *    void asmie_rmsnorm_f32_a64_neon(float *out, const float *x,
 *                                    const float *weight, size_t n, float eps)
 *    x0=out, x1=x, x2=weight, x3=n, s0=eps
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_f32_a64_neon
    cbz     x3, ASMIE_L(rms_done)

    /* Pass 1: sum of squares (4-way unrolled = 16 floats/iter) */
    mov     x4, x1
    mov     x5, x3
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0

    cmp     x5, #16
    b.lo    ASMIE_L(rms_ss_4)
ASMIE_ALIGN_LOOP
ASMIE_L(rms_ss_16):
    ldp     q4, q5, [x4], #32
    ldp     q6, q7, [x4], #32
    fmla    v16.4s, v4.4s, v4.4s
    fmla    v17.4s, v5.4s, v5.4s
    fmla    v18.4s, v6.4s, v6.4s
    fmla    v19.4s, v7.4s, v7.4s
    sub     x5, x5, #16
    cmp     x5, #16
    b.hs    ASMIE_L(rms_ss_16)

    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s

ASMIE_L(rms_ss_4):
    cmp     x5, #4
    b.lo    ASMIE_L(rms_ss_1)
ASMIE_L(rms_ss_4_loop):
    ldr     q4, [x4], #16
    fmla    v16.4s, v4.4s, v4.4s
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(rms_ss_4_loop)

ASMIE_L(rms_ss_1):
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s1, v16.2s
    cbz     x5, ASMIE_L(rms_rsqrt)
ASMIE_L(rms_ss_1_loop):
    ldr     s4, [x4], #4
    fmadd   s1, s4, s4, s1
    subs    x5, x5, #1
    b.ne    ASMIE_L(rms_ss_1_loop)

ASMIE_L(rms_rsqrt):
    /* mean_sq = ss / (float)n + eps */
    ucvtf   s2, x3
    fdiv    s1, s1, s2
    fadd    s1, s1, s0

    /* Guard mean_sq <= 0.0f (e.g. x == 0 && eps == 0) -> inv_rms = 0.0f (no NaN!) */
    fmov    s2, wzr
    fcmp    s1, #0.0
    b.le    ASMIE_L(rms_inv_ready)

    /* inv_rms = rsqrtf(mean_sq) via frsqrte + 2x frsqrts (< 1 ULP) */
    frsqrte s2, s1
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
ASMIE_L(rms_inv_ready):
    dup     v2.4s, v2.s[0]

    /* Pass 2: out[i] = x[i] * inv_rms * weight[i] (or without weight if NULL) */
    cbz     x2, ASMIE_L(rms_now_16_chk)

    cmp     x3, #16
    b.lo    ASMIE_L(rms_w_4)
ASMIE_ALIGN_LOOP
ASMIE_L(rms_w_16):
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    ldp     q16, q17, [x2], #32
    ldp     q18, q19, [x2], #32
    fmul    v4.4s, v4.4s, v2.4s
    fmul    v5.4s, v5.4s, v2.4s
    fmul    v6.4s, v6.4s, v2.4s
    fmul    v7.4s, v7.4s, v2.4s
    fmul    v4.4s, v4.4s, v16.4s
    fmul    v5.4s, v5.4s, v17.4s
    fmul    v6.4s, v6.4s, v18.4s
    fmul    v7.4s, v7.4s, v19.4s
    stp     q4, q5, [x0], #32
    stp     q6, q7, [x0], #32
    sub     x3, x3, #16
    cmp     x3, #16
    b.hs    ASMIE_L(rms_w_16)

ASMIE_L(rms_w_4):
    cmp     x3, #4
    b.lo    ASMIE_L(rms_w_1)
ASMIE_L(rms_w_4_loop):
    ldr     q4, [x1], #16
    ldr     q16, [x2], #16
    fmul    v4.4s, v4.4s, v2.4s
    fmul    v4.4s, v4.4s, v16.4s
    str     q4, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(rms_w_4_loop)

ASMIE_L(rms_w_1):
    cbz     x3, ASMIE_L(rms_done)
ASMIE_L(rms_w_1_loop):
    ldr     s4, [x1], #4
    ldr     s16, [x2], #4
    fmul    s4, s4, s2
    fmul    s4, s4, s16
    str     s4, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(rms_w_1_loop)
    ret

ASMIE_L(rms_now_16_chk):
    cmp     x3, #4
    b.lo    ASMIE_L(rms_now_1)
ASMIE_L(rms_now_4_loop):
    ldr     q4, [x1], #16
    fmul    v4.4s, v4.4s, v2.4s
    str     q4, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(rms_now_4_loop)
ASMIE_L(rms_now_1):
    cbz     x3, ASMIE_L(rms_done)
ASMIE_L(rms_now_1_loop):
    ldr     s4, [x1], #4
    fmul    s4, s4, s2
    str     s4, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(rms_now_1_loop)

ASMIE_L(rms_done):
    ret
ASMIE_FUNC_END asmie_rmsnorm_f32_a64_neon

/* ============================================================================
 * 2. Fused rmsnorm_quant_q8_0 (zero intermediate F32 RAM traffic!)
 *    void asmie_rmsnorm_quant_q8_0_a64_neon(void *out_q8, const float *x,
 *                                           const float *weight, size_t n, float eps)
 *    x0=out_q8, x1=x, x2=weight, x3=n (multiple of 32), s0=eps
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_quant_q8_0_a64_neon
    cbz     x3, ASMIE_L(rmsq_done)

    /* Pass 1: sum of squares (supports arbitrary n, including n % 32 != 0!) */
    mov     x4, x1
    mov     x5, x3
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0

    cmp     x5, #16
    b.lo    ASMIE_L(rmsq_ss_4)
ASMIE_ALIGN_LOOP
ASMIE_L(rmsq_ss_loop):
    ldp     q4, q5, [x4], #32
    ldp     q6, q7, [x4], #32
    fmla    v16.4s, v4.4s, v4.4s
    fmla    v17.4s, v5.4s, v5.4s
    fmla    v18.4s, v6.4s, v6.4s
    fmla    v19.4s, v7.4s, v7.4s
    sub     x5, x5, #16
    cmp     x5, #16
    b.hs    ASMIE_L(rmsq_ss_loop)

    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s

ASMIE_L(rmsq_ss_4):
    cmp     x5, #4
    b.lo    ASMIE_L(rmsq_ss_1)
ASMIE_L(rmsq_ss_4_loop):
    ldr     q4, [x4], #16
    fmla    v16.4s, v4.4s, v4.4s
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(rmsq_ss_4_loop)

ASMIE_L(rmsq_ss_1):
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s1, v16.2s
    cbz     x5, ASMIE_L(rmsq_rsqrt)
ASMIE_L(rmsq_ss_1_loop):
    ldr     s4, [x4], #4
    fmadd   s1, s4, s4, s1
    subs    x5, x5, #1
    b.ne    ASMIE_L(rmsq_ss_1_loop)

ASMIE_L(rmsq_rsqrt):
    /* mean_sq = ss / (float)n + eps */
    ucvtf   s2, x3
    fdiv    s1, s1, s2
    fadd    s1, s1, s0

    /* Guard mean_sq <= 0.0f -> inv_rms = 0.0f (no NaN!) */
    fmov    s2, wzr
    fcmp    s1, #0.0
    b.le    ASMIE_L(rmsq_inv_ready)

    /* inv_rms = rsqrtf(mean_sq) via frsqrte + 2x frsqrts */
    frsqrte s2, s1
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
ASMIE_L(rmsq_inv_ready):
    dup     v2.4s, v2.s[0]                  /* v2 = inv_rms */

    /* Load 127.0f in s3 and int32 clamp bounds [+127, -127] in v29, v30 */
    ASMIE_A64_ADR x7, ASMIE_L(a64_f32_127)
    ldr     s3, [x7]                        /* s3 = 127.0f */
    movi    v29.4s, #127                    /* +127 */
    mvni    v30.4s, #126                    /* ~126 = -127 */

    lsr     x6, x3, #5                      /* full 32-elem blocks */
    and     x9, x3, #31                     /* trailing <32 elements */
    cbz     x6, ASMIE_L(rmsq_tail_chk)

    /* Pass 2: Normalize 32 floats in v16..v23 + absmax + quantize to Q8_0 */
ASMIE_ALIGN_LOOP
ASMIE_L(rmsq_blk_loop):
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    ldp     q20, q21, [x1], #32
    ldp     q22, q23, [x1], #32

    fmul    v16.4s, v16.4s, v2.4s
    fmul    v17.4s, v17.4s, v2.4s
    fmul    v18.4s, v18.4s, v2.4s
    fmul    v19.4s, v19.4s, v2.4s
    fmul    v20.4s, v20.4s, v2.4s
    fmul    v21.4s, v21.4s, v2.4s
    fmul    v22.4s, v22.4s, v2.4s
    fmul    v23.4s, v23.4s, v2.4s

    cbz     x2, ASMIE_L(rmsq_skip_w)
    ldp     q4, q5, [x2], #32
    ldp     q6, q7, [x2], #32
    fmul    v16.4s, v16.4s, v4.4s
    fmul    v17.4s, v17.4s, v5.4s
    fmul    v18.4s, v18.4s, v6.4s
    fmul    v19.4s, v19.4s, v7.4s
    ldp     q4, q5, [x2], #32
    ldp     q6, q7, [x2], #32
    fmul    v20.4s, v20.4s, v4.4s
    fmul    v21.4s, v21.4s, v5.4s
    fmul    v22.4s, v22.4s, v6.4s
    fmul    v23.4s, v23.4s, v7.4s

ASMIE_L(rmsq_skip_w):
    /* Block absmax across all 32 floats */
    fabs    v24.4s, v16.4s
    fabs    v25.4s, v17.4s
    fmaxnm  v24.4s, v24.4s, v25.4s
    fabs    v26.4s, v18.4s
    fabs    v27.4s, v19.4s
    fmaxnm  v26.4s, v26.4s, v27.4s
    fmaxnm  v24.4s, v24.4s, v26.4s

    fabs    v25.4s, v20.4s
    fabs    v26.4s, v21.4s
    fmaxnm  v25.4s, v25.4s, v26.4s
    fabs    v27.4s, v22.4s
    fabs    v28.4s, v23.4s
    fmaxnm  v27.4s, v27.4s, v28.4s
    fmaxnm  v25.4s, v25.4s, v27.4s

    fmaxnm  v24.4s, v24.4s, v25.4s
    fmaxnmv s4, v24.4s                      /* s4 = absmax */

    /* d = absmax / 127.0f -> FP16 store at [x0], x0 += 2 */
    fdiv    s5, s4, s3
    fcvt    h5, s5
    str     h5, [x0], #2

    /* id = (absmax > 0.0f) ? (127.0f / absmax) : 0.0f */
    fmov    s5, wzr
    fcmp    s4, #0.0
    b.eq    ASMIE_L(rmsq_zero_id)
    fdiv    s5, s3, s4
ASMIE_L(rmsq_zero_id):
    dup     v5.4s, v5.s[0]

    /* Scale, round-to-nearest-even, clamp [-127,+127], narrow i32->i16->i8 */
    fmul    v16.4s, v16.4s, v5.4s
    fmul    v17.4s, v17.4s, v5.4s
    fmul    v18.4s, v18.4s, v5.4s
    fmul    v19.4s, v19.4s, v5.4s
    fmul    v20.4s, v20.4s, v5.4s
    fmul    v21.4s, v21.4s, v5.4s
    fmul    v22.4s, v22.4s, v5.4s
    fmul    v23.4s, v23.4s, v5.4s

    fcvtns  v16.4s, v16.4s
    fcvtns  v17.4s, v17.4s
    fcvtns  v18.4s, v18.4s
    fcvtns  v19.4s, v19.4s
    fcvtns  v20.4s, v20.4s
    fcvtns  v21.4s, v21.4s
    fcvtns  v22.4s, v22.4s
    fcvtns  v23.4s, v23.4s

    smin    v16.4s, v16.4s, v29.4s
    smax    v16.4s, v16.4s, v30.4s
    smin    v17.4s, v17.4s, v29.4s
    smax    v17.4s, v17.4s, v30.4s
    smin    v18.4s, v18.4s, v29.4s
    smax    v18.4s, v18.4s, v30.4s
    smin    v19.4s, v19.4s, v29.4s
    smax    v19.4s, v19.4s, v30.4s
    smin    v20.4s, v20.4s, v29.4s
    smax    v20.4s, v20.4s, v30.4s
    smin    v21.4s, v21.4s, v29.4s
    smax    v21.4s, v21.4s, v30.4s
    smin    v22.4s, v22.4s, v29.4s
    smax    v22.4s, v22.4s, v30.4s
    smin    v23.4s, v23.4s, v29.4s
    smax    v23.4s, v23.4s, v30.4s

    sqxtn   v16.4h, v16.4s
    sqxtn2  v16.8h, v17.4s
    sqxtn   v18.4h, v18.4s
    sqxtn2  v18.8h, v19.4s
    sqxtn   v16.8b, v16.8h
    sqxtn2  v16.16b, v18.8h

    sqxtn   v20.4h, v20.4s
    sqxtn2  v20.8h, v21.4s
    sqxtn   v22.4h, v22.4s
    sqxtn2  v22.8h, v23.4s
    sqxtn   v20.8b, v20.8h
    sqxtn2  v20.16b, v22.8h

    stp     q16, q20, [x0], #32             /* store qs[0..31], advance to next blk */
    subs    x6, x6, #1
    b.ne    ASMIE_L(rmsq_blk_loop)

ASMIE_L(rmsq_tail_chk):
    cbz     x9, ASMIE_L(rmsq_done)
    /* Zero-padded final block for trailing rem = (n & 31) elements */
    sub     sp, sp, #128
    movi    v0.4s, #0
    stp     q0, q0, [sp, #0]
    stp     q0, q0, [sp, #32]
    stp     q0, q0, [sp, #64]
    stp     q0, q0, [sp, #96]
    mov     x10, sp
ASMIE_L(rmsq_tail_cp):
    ldr     s4, [x1], #4
    fmul    s4, s4, s2
    cbz     x2, ASMIE_L(rmsq_tail_nw)
    ldr     s5, [x2], #4
    fmul    s4, s4, s5
ASMIE_L(rmsq_tail_nw):
    str     s4, [x10], #4
    subs    x9, x9, #1
    b.ne    ASMIE_L(rmsq_tail_cp)
    /* Quantize the 32-float padded block on stack into [x0] */
    ldp     q16, q17, [sp, #0]
    ldp     q18, q19, [sp, #32]
    ldp     q20, q21, [sp, #64]
    ldp     q22, q23, [sp, #96]
    add     sp, sp, #128
    mov     x6, #1
    mov     x9, #0
    b       ASMIE_L(rmsq_skip_w)

ASMIE_L(rmsq_done):
    ret
ASMIE_FUNC_END asmie_rmsnorm_quant_q8_0_a64_neon

/* ============================================================================
 * 3. swiglu_f32: out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]
 *    void asmie_swiglu_f32_a64_neon(float *out, const float *gate,
 *                                   const float *up, size_t n)
 *    x0=out, x1=gate, x2=up, x3=n
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_swiglu_f32_a64_neon
    cbz     x3, ASMIE_L(swi_done)
    A64_LOAD_EXPF_CONSTS x9

    cmp     x3, #4
    b.lo    ASMIE_L(swi_tail)
ASMIE_ALIGN_LOOP
ASMIE_L(swi_loop4):
    ldr     q0, [x1], #16                   /* g */
    ldr     q1, [x2], #16                   /* u */
    fneg    v2.4s, v0.4s                    /* -g */
    A64_NEON_EXPF_4S v3, v2, v4, v5, v6     /* v3 = exp(-g) */
    fadd    v3.4s, v3.4s, v30.4s            /* 1.0 + exp(-g) */
    fmul    v0.4s, v0.4s, v1.4s             /* g * u */
    fdiv    v0.4s, v0.4s, v3.4s             /* (g * u) / (1 + exp(-g)) */
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(swi_loop4)

ASMIE_L(swi_tail):
    cbz     x3, ASMIE_L(swi_done)
ASMIE_L(swi_loop1):
    ldr     s0, [x1], #4
    ldr     s1, [x2], #4
    dup     v0.4s, v0.s[0]
    fneg    v2.4s, v0.4s
    A64_NEON_EXPF_4S v3, v2, v4, v5, v6
    fadd    s3, s3, s30
    fmul    s0, s0, s1
    fdiv    s0, s0, s3
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(swi_loop1)

ASMIE_L(swi_done):
    ret
ASMIE_FUNC_END asmie_swiglu_f32_a64_neon

/* ============================================================================
 * 4. silu_f32: out[i] = x[i] / (1 + exp(-x[i]))
 *    void asmie_silu_f32_a64_neon(float *out, const float *x, size_t n)
 *    x0=out, x1=x, x2=n
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_silu_f32_a64_neon
    cbz     x2, ASMIE_L(silu_done)
    A64_LOAD_EXPF_CONSTS x9

    cmp     x2, #4
    b.lo    ASMIE_L(silu_tail)
ASMIE_ALIGN_LOOP
ASMIE_L(silu_loop4):
    ldr     q0, [x1], #16
    fneg    v2.4s, v0.4s
    A64_NEON_EXPF_4S v3, v2, v4, v5, v6
    fadd    v3.4s, v3.4s, v30.4s
    fdiv    v0.4s, v0.4s, v3.4s
    str     q0, [x0], #16
    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    ASMIE_L(silu_loop4)

ASMIE_L(silu_tail):
    cbz     x2, ASMIE_L(silu_done)
ASMIE_L(silu_loop1):
    ldr     s0, [x1], #4
    dup     v0.4s, v0.s[0]
    fneg    v2.4s, v0.4s
    A64_NEON_EXPF_4S v3, v2, v4, v5, v6
    fadd    s3, s3, s30
    fdiv    s0, s0, s3
    str     s0, [x0], #4
    subs    x2, x2, #1
    b.ne    ASMIE_L(silu_loop1)

ASMIE_L(silu_done):
    ret
ASMIE_FUNC_END asmie_silu_f32_a64_neon

/* ============================================================================
 * 5. softmax_f32 (Safe 3-Pass NEON Softmax with Degree-6 Cody-Waite expf)
 *    void asmie_softmax_f32_a64_neon(float *out, const float *x, size_t n)
 *    x0=out, x1=x, x2=n
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_softmax_f32_a64_neon
    cbz     x2, ASMIE_L(sm_done)

    /* Pass 1: find max(x[0..n-1]) seeded with x[0] */
    ldr     s0, [x1]
    dup     v0.4s, v0.s[0]
    mov     v1.16b, v0.16b
    mov     v2.16b, v0.16b
    mov     v3.16b, v0.16b
    mov     x3, x1
    mov     x4, x2

    cmp     x4, #16
    b.lo    ASMIE_L(sm_max_4)
ASMIE_ALIGN_LOOP
ASMIE_L(sm_max_16):
    ldp     q4, q5, [x3], #32
    ldp     q6, q7, [x3], #32
    fmaxnm  v0.4s, v0.4s, v4.4s
    fmaxnm  v1.4s, v1.4s, v5.4s
    fmaxnm  v2.4s, v2.4s, v6.4s
    fmaxnm  v3.4s, v3.4s, v7.4s
    sub     x4, x4, #16
    cmp     x4, #16
    b.hs    ASMIE_L(sm_max_16)

    fmaxnm  v0.4s, v0.4s, v1.4s
    fmaxnm  v2.4s, v2.4s, v3.4s
    fmaxnm  v0.4s, v0.4s, v2.4s

ASMIE_L(sm_max_4):
    cmp     x4, #4
    b.lo    ASMIE_L(sm_max_1)
ASMIE_L(sm_max_4_loop):
    ldr     q4, [x3], #16
    fmaxnm  v0.4s, v0.4s, v4.4s
    sub     x4, x4, #4
    cmp     x4, #4
    b.hs    ASMIE_L(sm_max_4_loop)

ASMIE_L(sm_max_1):
    fmaxnmv s0, v0.4s
    cbz     x4, ASMIE_L(sm_pass2)
ASMIE_L(sm_max_1_loop):
    ldr     s4, [x3], #4
    fmaxnm  s0, s0, s4
    subs    x4, x4, #1
    b.ne    ASMIE_L(sm_max_1_loop)

ASMIE_L(sm_pass2):
    /* Pass 2: out[i] = expf(x[i] - max_val), accumulate sum */
    dup     v16.4s, v0.s[0]                 /* v16 = max_val */
    A64_LOAD_EXPF_CONSTS x9                 /* loads v20..v31 */
    movi    v17.4s, #0                      /* v17 = sum_vec */
    mov     x3, x1                          /* src */
    mov     x4, x0                          /* dst */
    mov     x5, x2                          /* rem */

    cmp     x5, #4
    b.lo    ASMIE_L(sm_exp_1)
ASMIE_ALIGN_LOOP
ASMIE_L(sm_exp_4_loop):
    ldr     q1, [x3], #16
    fsub    v1.4s, v1.4s, v16.4s
    A64_NEON_EXPF_4S v2, v1, v3, v4, v5
    str     q2, [x4], #16
    fadd    v17.4s, v17.4s, v2.4s
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(sm_exp_4_loop)

ASMIE_L(sm_exp_1):
    faddp   v17.4s, v17.4s, v17.4s
    faddp   s17, v17.2s
    cbz     x5, ASMIE_L(sm_pass3)
ASMIE_L(sm_exp_1_loop):
    ldr     s1, [x3], #4
    fsub    s1, s1, s16
    dup     v1.4s, v1.s[0]
    A64_NEON_EXPF_4S v2, v1, v3, v4, v5
    str     s2, [x4], #4
    fadd    s17, s17, s2
    subs    x5, x5, #1
    b.ne    ASMIE_L(sm_exp_1_loop)

ASMIE_L(sm_pass3):
    /* Pass 3: out[i] *= (sum > 0 ? 1.0f / sum : 0.0f) */
    fcmp    s17, #0.0
    b.gt    ASMIE_L(sm_inv_ok)
    fmov    s17, wzr
    b       ASMIE_L(sm_inv_ready)
ASMIE_L(sm_inv_ok):
    fdiv    s17, s30, s17                   /* s30 = 1.0f */
ASMIE_L(sm_inv_ready):
    dup     v17.4s, v17.s[0]
    mov     x4, x0
    mov     x5, x2

    cmp     x5, #16
    b.lo    ASMIE_L(sm_mul_4)
ASMIE_ALIGN_LOOP
ASMIE_L(sm_mul_16):
    ldp     q0, q1, [x4]
    ldp     q2, q3, [x4, #32]
    fmul    v0.4s, v0.4s, v17.4s
    fmul    v1.4s, v1.4s, v17.4s
    fmul    v2.4s, v2.4s, v17.4s
    fmul    v3.4s, v3.4s, v17.4s
    stp     q0, q1, [x4], #32
    stp     q2, q3, [x4], #32
    sub     x5, x5, #16
    cmp     x5, #16
    b.hs    ASMIE_L(sm_mul_16)

ASMIE_L(sm_mul_4):
    cmp     x5, #4
    b.lo    ASMIE_L(sm_mul_1)
ASMIE_L(sm_mul_4_loop):
    ldr     q0, [x4]
    fmul    v0.4s, v0.4s, v17.4s
    str     q0, [x4], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(sm_mul_4_loop)

ASMIE_L(sm_mul_1):
    cbz     x5, ASMIE_L(sm_done)
ASMIE_L(sm_mul_1_loop):
    ldr     s0, [x4]
    fmul    s0, s0, s17
    str     s0, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(sm_mul_1_loop)

ASMIE_L(sm_done):
    ret
ASMIE_FUNC_END asmie_softmax_f32_a64_neon

/* ============================================================================
 * 6. rope_f32 (LLaMA interleaved via ld2/st2 AND NeoX split-half)
 *    void asmie_rope_f32_a64_neon(float *x, const asmie_rope_params_t *p)
 *    x0=x, x1=p
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rope_f32_a64_neon
    cbz     x0, ASMIE_L(rope_done)
    cbz     x1, ASMIE_L(rope_done)
    ldr     x2, [x1, #ASMIE_OFF_ROPE_COS_ROW]
    ldr     x3, [x1, #ASMIE_OFF_ROPE_SIN_ROW]
    cbz     x2, ASMIE_L(rope_fallback)
    cbz     x3, ASMIE_L(rope_fallback)

    ldr     w4, [x1, #ASMIE_OFF_ROPE_N_HEADS]
    cbz     w4, ASMIE_L(rope_done)
    ldr     w14, [x1, #ASMIE_OFF_ROPE_HEAD_DIM]
    ldr     w5, [x1, #ASMIE_OFF_ROPE_ROT_DIM]
    cmp     w5, #0
    csel    w5, w14, w5, eq                 /* default rot_dim = head_dim */
    lsr     w5, w5, #1                      /* half = rot_dim / 2 (number of pairs) */
    cbz     w5, ASMIE_L(rope_done)
    ldr     w6, [x1, #ASMIE_OFF_ROPE_HEAD_STRIDE]
    cmp     w6, #0
    csel    w6, w14, w6, eq                 /* default head_stride = head_dim */
    lsl     x6, x6, #2                      /* head_stride_bytes */
    ldr     w7, [x1, #ASMIE_OFF_ROPE_MODE]

    cbnz    w7, ASMIE_L(rope_neox_head)

    /* --- Mode 0: LLaMA Interleaved (2i, 2i+1) using hardware ld2/st2 --- */
ASMIE_ALIGN_LOOP
ASMIE_L(rope_llama_head):
    mov     x9, x0                          /* head_ptr */
    mov     x10, x2                         /* cos_ptr */
    mov     x11, x3                         /* sin_ptr */
    mov     w12, w5                         /* pairs remaining */

    cmp     w12, #4
    b.lo    ASMIE_L(rope_llama_1)
ASMIE_ALIGN_LOOP
ASMIE_L(rope_llama_4):
    ld2     {v0.4s, v1.4s}, [x9]            /* v0=evens, v1=odds */
    ldr     q2, [x10], #16                  /* cos[0..3] */
    ldr     q3, [x11], #16                  /* sin[0..3] */
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s             /* out_even = x0*c - x1*s */
    fmul    v5.4s, v0.4s, v3.4s
    fmla    v5.4s, v1.4s, v2.4s             /* out_odd  = x0*s + x1*c */
    st2     {v4.4s, v5.4s}, [x9], #32
    sub     w12, w12, #4
    cmp     w12, #4
    b.hs    ASMIE_L(rope_llama_4)

ASMIE_L(rope_llama_1):
    cbz     w12, ASMIE_L(rope_llama_next)
ASMIE_L(rope_llama_1_loop):
    ldp     s0, s1, [x9]
    ldr     s2, [x10], #4
    ldr     s3, [x11], #4
    fmul    s4, s0, s2
    fmsub   s4, s1, s3, s4                  /* s0*c - s1*s */
    fmul    s5, s0, s3
    fmadd   s5, s1, s2, s5                  /* s0*s + s1*c */
    stp     s4, s5, [x9], #8
    subs    w12, w12, #1
    b.ne    ASMIE_L(rope_llama_1_loop)

ASMIE_L(rope_llama_next):
    add     x0, x0, x6
    subs    w4, w4, #1
    b.ne    ASMIE_L(rope_llama_head)
    ret

    /* --- Mode 1: NeoX Split-Half (i, i + half) --- */
ASMIE_ALIGN_LOOP
ASMIE_L(rope_neox_head):
    mov     x9, x0                          /* x_lo = head_ptr */
    add     x13, x0, x5, lsl #2             /* x_hi = head_ptr + half*4 */
    mov     x10, x2                         /* cos_ptr */
    mov     x11, x3                         /* sin_ptr */
    mov     w12, w5                         /* pairs remaining */

    cmp     w12, #4
    b.lo    ASMIE_L(rope_neox_1)
ASMIE_ALIGN_LOOP
ASMIE_L(rope_neox_4):
    ldr     q0, [x9]                        /* x_lo[0..3] */
    ldr     q1, [x13]                       /* x_hi[0..3] */
    ldr     q2, [x10], #16                  /* cos[0..3] */
    ldr     q3, [x11], #16                  /* sin[0..3] */
    fmul    v4.4s, v0.4s, v2.4s
    fmls    v4.4s, v1.4s, v3.4s             /* out_lo = x_lo*c - x_hi*s */
    fmul    v5.4s, v0.4s, v3.4s
    fmla    v5.4s, v1.4s, v2.4s             /* out_hi = x_lo*s + x_hi*c */
    str     q4, [x9], #16
    str     q5, [x13], #16
    sub     w12, w12, #4
    cmp     w12, #4
    b.hs    ASMIE_L(rope_neox_4)

ASMIE_L(rope_neox_1):
    cbz     w12, ASMIE_L(rope_neox_next)
ASMIE_L(rope_neox_1_loop):
    ldr     s0, [x9]
    ldr     s1, [x13]
    ldr     s2, [x10], #4
    ldr     s3, [x11], #4
    fmul    s4, s0, s2
    fmsub   s4, s1, s3, s4
    fmul    s5, s0, s3
    fmadd   s5, s1, s2, s5
    str     s4, [x9], #4
    str     s5, [x13], #4
    subs    w12, w12, #1
    b.ne    ASMIE_L(rope_neox_1_loop)

ASMIE_L(rope_neox_next):
    add     x0, x0, x6
    subs    w4, w4, #1
    b.ne    ASMIE_L(rope_neox_head)

ASMIE_L(rope_done):
    ret

ASMIE_L(rope_fallback):
    b       ASMIE_SYM(asmie_rope_f32_a64_fallback)
ASMIE_FUNC_END asmie_rope_f32_a64_neon

/* ============================================================================
 * 7. quantize_row_q8_0
 *    void asmie_quantize_row_q8_0_a64_neon(void *dst_q8, const float *src, size_t n)
 *    x0=dst_q8, x1=src, x2=n (multiple of 32)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_quantize_row_q8_0_a64_neon
    cbz     x2, ASMIE_L(qq8_done)
    lsr     x3, x2, #5                      /* full 32-elem blocks */
    and     x5, x2, #31                     /* trailing <32 elements */

    ASMIE_A64_ADR x4, ASMIE_L(a64_f32_127)
    ldr     s3, [x4]                        /* 127.0f */
    movi    v29.4s, #127
    mvni    v30.4s, #126                    /* -127 */

    cbz     x3, ASMIE_L(qq8_tail_chk)
ASMIE_ALIGN_LOOP
ASMIE_L(qq8_loop):
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    ldp     q20, q21, [x1], #32
    ldp     q22, q23, [x1], #32

ASMIE_L(qq8_quant_regs):

    fabs    v24.4s, v16.4s
    fabs    v25.4s, v17.4s
    fmaxnm  v24.4s, v24.4s, v25.4s
    fabs    v26.4s, v18.4s
    fabs    v27.4s, v19.4s
    fmaxnm  v26.4s, v26.4s, v27.4s
    fmaxnm  v24.4s, v24.4s, v26.4s

    fabs    v25.4s, v20.4s
    fabs    v26.4s, v21.4s
    fmaxnm  v25.4s, v25.4s, v26.4s
    fabs    v27.4s, v22.4s
    fabs    v28.4s, v23.4s
    fmaxnm  v27.4s, v27.4s, v28.4s
    fmaxnm  v25.4s, v25.4s, v27.4s

    fmaxnm  v24.4s, v24.4s, v25.4s
    fmaxnmv s4, v24.4s

    fdiv    s5, s4, s3
    fcvt    h5, s5
    str     h5, [x0], #2

    fmov    s5, wzr
    fcmp    s4, #0.0
    b.eq    ASMIE_L(qq8_zero_id)
    fdiv    s5, s3, s4
ASMIE_L(qq8_zero_id):
    dup     v5.4s, v5.s[0]

    fmul    v16.4s, v16.4s, v5.4s
    fmul    v17.4s, v17.4s, v5.4s
    fmul    v18.4s, v18.4s, v5.4s
    fmul    v19.4s, v19.4s, v5.4s
    fmul    v20.4s, v20.4s, v5.4s
    fmul    v21.4s, v21.4s, v5.4s
    fmul    v22.4s, v22.4s, v5.4s
    fmul    v23.4s, v23.4s, v5.4s

    fcvtns  v16.4s, v16.4s
    fcvtns  v17.4s, v17.4s
    fcvtns  v18.4s, v18.4s
    fcvtns  v19.4s, v19.4s
    fcvtns  v20.4s, v20.4s
    fcvtns  v21.4s, v21.4s
    fcvtns  v22.4s, v22.4s
    fcvtns  v23.4s, v23.4s

    smin    v16.4s, v16.4s, v29.4s
    smax    v16.4s, v16.4s, v30.4s
    smin    v17.4s, v17.4s, v29.4s
    smax    v17.4s, v17.4s, v30.4s
    smin    v18.4s, v18.4s, v29.4s
    smax    v18.4s, v18.4s, v30.4s
    smin    v19.4s, v19.4s, v29.4s
    smax    v19.4s, v19.4s, v30.4s
    smin    v20.4s, v20.4s, v29.4s
    smax    v20.4s, v20.4s, v30.4s
    smin    v21.4s, v21.4s, v29.4s
    smax    v21.4s, v21.4s, v30.4s
    smin    v22.4s, v22.4s, v29.4s
    smax    v22.4s, v22.4s, v30.4s
    smin    v23.4s, v23.4s, v29.4s
    smax    v23.4s, v23.4s, v30.4s

    sqxtn   v16.4h, v16.4s
    sqxtn2  v16.8h, v17.4s
    sqxtn   v18.4h, v18.4s
    sqxtn2  v18.8h, v19.4s
    sqxtn   v16.8b, v16.8h
    sqxtn2  v16.16b, v18.8h

    sqxtn   v20.4h, v20.4s
    sqxtn2  v20.8h, v21.4s
    sqxtn   v22.4h, v22.4s
    sqxtn2  v22.8h, v23.4s
    sqxtn   v20.8b, v20.8h
    sqxtn2  v20.16b, v22.8h

    stp     q16, q20, [x0], #32
    subs    x3, x3, #1
    b.ne    ASMIE_L(qq8_loop)

ASMIE_L(qq8_tail_chk):
    cbz     x5, ASMIE_L(qq8_done)
    sub     sp, sp, #128
    movi    v0.4s, #0
    stp     q0, q0, [sp, #0]
    stp     q0, q0, [sp, #32]
    stp     q0, q0, [sp, #64]
    stp     q0, q0, [sp, #96]
    mov     x6, sp
ASMIE_L(qq8_tail_cp):
    ldr     w7, [x1], #4
    str     w7, [x6], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(qq8_tail_cp)
    ldp     q16, q17, [sp, #0]
    ldp     q18, q19, [sp, #32]
    ldp     q20, q21, [sp, #64]
    ldp     q22, q23, [sp, #96]
    add     sp, sp, #128
    mov     x3, #1
    mov     x5, #0
    b       ASMIE_L(qq8_quant_regs)

ASMIE_L(qq8_done):
    ret
ASMIE_FUNC_END asmie_quantize_row_q8_0_a64_neon

/* ============================================================================
 * 8. dequantize_row_f16 / dequantize_row_q8_0 / dequantize_row_q4_0
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_dequantize_row_f16_a64_neon
    cmp     x2, #8
    b.lo    ASMIE_L(dqf16_1)
ASMIE_ALIGN_LOOP
ASMIE_L(dqf16_8):
    ldr     q0, [x1], #16
    fcvtl   v1.4s, v0.4h
    fcvtl2  v2.4s, v0.8h
    stp     q1, q2, [x0], #32
    sub     x2, x2, #8
    cmp     x2, #8
    b.hs    ASMIE_L(dqf16_8)
ASMIE_L(dqf16_1):
    cbz     x2, ASMIE_L(dqf16_done)
ASMIE_L(dqf16_1_loop):
    ldr     h0, [x1], #2
    fcvt    s0, h0
    str     s0, [x0], #4
    subs    x2, x2, #1
    b.ne    ASMIE_L(dqf16_1_loop)
ASMIE_L(dqf16_done):
    ret
ASMIE_FUNC_END asmie_dequantize_row_f16_a64_neon

ASMIE_FUNC_HIDDEN asmie_dequantize_row_q8_0_a64_neon
    cbz     x2, ASMIE_L(dqq8_done)
    and     x4, x2, #31                     /* tail < 32 */
    lsr     x2, x2, #5
    cbz     x2, ASMIE_L(dqq8_tail_chk)
ASMIE_ALIGN_LOOP
ASMIE_L(dqq8_loop):
    ldr     h0, [x1], #2
    fcvt    s0, h0
    dup     v0.4s, v0.s[0]
    ldp     q1, q2, [x1], #32
    sxtl    v3.8h, v1.8b
    sxtl2   v4.8h, v1.16b
    sxtl    v5.8h, v2.8b
    sxtl2   v6.8h, v2.16b

    sxtl    v16.4s, v3.4h
    sxtl2   v17.4s, v3.8h
    sxtl    v18.4s, v4.4h
    sxtl2   v19.4s, v4.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v0.4s
    fmul    v18.4s, v18.4s, v0.4s
    fmul    v19.4s, v19.4s, v0.4s
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x0], #32

    sxtl    v16.4s, v5.4h
    sxtl2   v17.4s, v5.8h
    sxtl    v18.4s, v6.4h
    sxtl2   v19.4s, v6.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v0.4s
    fmul    v18.4s, v18.4s, v0.4s
    fmul    v19.4s, v19.4s, v0.4s
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x0], #32

    subs    x2, x2, #1
    b.ne    ASMIE_L(dqq8_loop)

ASMIE_L(dqq8_tail_chk):
    cbz     x4, ASMIE_L(dqq8_done)
    ldr     h0, [x1], #2
    fcvt    s0, h0
ASMIE_L(dqq8_tail_loop):
    ldrsb   w5, [x1], #1
    scvtf   s1, w5
    fmul    s1, s1, s0
    str     s1, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(dqq8_tail_loop)
ASMIE_L(dqq8_done):
    ret
ASMIE_FUNC_END asmie_dequantize_row_q8_0_a64_neon

ASMIE_FUNC_HIDDEN asmie_dequantize_row_q4_0_a64_neon
    cbz     x2, ASMIE_L(dqq4_done)
    and     x4, x2, #31                     /* tail < 32 */
    lsr     x2, x2, #5
    movi    v28.16b, #0x0f
    movi    v29.16b, #8
    cbz     x2, ASMIE_L(dqq4_tail_chk)
ASMIE_ALIGN_LOOP
ASMIE_L(dqq4_loop):
    ldr     h0, [x1], #2
    fcvt    s0, h0
    dup     v0.4s, v0.s[0]
    ldr     q7, [x1], #16
    and     v1.16b, v7.16b, v28.16b
    ushr    v2.16b, v7.16b, #4
    sub     v1.16b, v1.16b, v29.16b
    sub     v2.16b, v2.16b, v29.16b

    sxtl    v3.8h, v1.8b
    sxtl2   v4.8h, v1.16b
    sxtl    v5.8h, v2.8b
    sxtl2   v6.8h, v2.16b

    sxtl    v16.4s, v3.4h
    sxtl2   v17.4s, v3.8h
    sxtl    v18.4s, v4.4h
    sxtl2   v19.4s, v4.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v0.4s
    fmul    v18.4s, v18.4s, v0.4s
    fmul    v19.4s, v19.4s, v0.4s
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x0], #32

    sxtl    v16.4s, v5.4h
    sxtl2   v17.4s, v5.8h
    sxtl    v18.4s, v6.4h
    sxtl2   v19.4s, v6.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v0.4s
    fmul    v18.4s, v18.4s, v0.4s
    fmul    v19.4s, v19.4s, v0.4s
    stp     q16, q17, [x0], #32
    stp     q18, q19, [x0], #32

    subs    x2, x2, #1
    b.ne    ASMIE_L(dqq4_loop)

ASMIE_L(dqq4_tail_chk):
    cbz     x4, ASMIE_L(dqq4_done)
    /* Decode final partial Q4_0 block into 128B stack buf, copy rem floats */
    sub     sp, sp, #128
    mov     x5, sp
    ldr     h0, [x1], #2
    fcvt    s0, h0
    dup     v0.4s, v0.s[0]
    ldr     q7, [x1]
    and     v1.16b, v7.16b, v28.16b
    ushr    v2.16b, v7.16b, #4
    sub     v1.16b, v1.16b, v29.16b
    sub     v2.16b, v2.16b, v29.16b
    sxtl    v3.8h, v1.8b
    sxtl2   v4.8h, v1.16b
    sxtl    v5.8h, v2.8b
    sxtl2   v6.8h, v2.16b
    sxtl    v16.4s, v3.4h
    sxtl2   v17.4s, v3.8h
    sxtl    v18.4s, v4.4h
    sxtl2   v19.4s, v4.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v0.4s
    fmul    v18.4s, v18.4s, v0.4s
    fmul    v19.4s, v19.4s, v0.4s
    stp     q16, q17, [x5], #32
    stp     q18, q19, [x5], #32
    sxtl    v16.4s, v5.4h
    sxtl2   v17.4s, v5.8h
    sxtl    v18.4s, v6.4h
    sxtl2   v19.4s, v6.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v18.4s, v18.4s
    scvtf   v19.4s, v19.4s
    fmul    v16.4s, v16.4s, v0.4s
    fmul    v17.4s, v17.4s, v0.4s
    fmul    v18.4s, v18.4s, v0.4s
    fmul    v19.4s, v19.4s, v0.4s
    stp     q16, q17, [x5], #32
    stp     q18, q19, [x5]
    mov     x5, sp
ASMIE_L(dqq4_tail_cp):
    ldr     w6, [x5], #4
    str     w6, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(dqq4_tail_cp)
    add     sp, sp, #128
ASMIE_L(dqq4_done):
    ret
ASMIE_FUNC_END asmie_dequantize_row_q4_0_a64_neon

/* ============================================================================
 * 9. vec_add_f32: dst[i] = a[i] + b[i]
 *    void asmie_vec_add_f32_a64_neon(float *dst, const float *a,
 *                                    const float *b, size_t n)
 *    x0=dst, x1=a, x2=b, x3=n
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_add_f32_a64_neon
    cmp     x3, #16
    b.lo    ASMIE_L(vadd_4)
ASMIE_ALIGN_LOOP
ASMIE_L(vadd_16):
    ldp     q0, q1, [x1], #32
    ldp     q2, q3, [x1], #32
    ldp     q4, q5, [x2], #32
    ldp     q6, q7, [x2], #32
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    sub     x3, x3, #16
    cmp     x3, #16
    b.hs    ASMIE_L(vadd_16)

ASMIE_L(vadd_4):
    cmp     x3, #4
    b.lo    ASMIE_L(vadd_1)
ASMIE_L(vadd_4_loop):
    ldr     q0, [x1], #16
    ldr     q4, [x2], #16
    fadd    v0.4s, v0.4s, v4.4s
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(vadd_4_loop)

ASMIE_L(vadd_1):
    cbz     x3, ASMIE_L(vadd_done)
ASMIE_L(vadd_1_loop):
    ldr     s0, [x1], #4
    ldr     s4, [x2], #4
    fadd    s0, s0, s4
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(vadd_1_loop)

ASMIE_L(vadd_done):
    ret
ASMIE_FUNC_END asmie_vec_add_f32_a64_neon

/* ============================================================================
 * 10. vec_fma_scale_f32: dst[i] += x[i] * scale
 *     void asmie_vec_fma_scale_f32_a64_neon(float *dst, const float *x,
 *                                           size_t n, float scale)
 *     x0=dst, x1=x, x2=n, s0=scale
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_fma_scale_f32_a64_neon
    dup     v16.4s, v0.s[0]

    cmp     x2, #16
    b.lo    ASMIE_L(vfma_4)
ASMIE_ALIGN_LOOP
ASMIE_L(vfma_16):
    ldp     q0, q1, [x0]
    ldp     q2, q3, [x0, #32]
    ldp     q4, q5, [x1], #32
    ldp     q6, q7, [x1], #32
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v16.4s
    fmla    v2.4s, v6.4s, v16.4s
    fmla    v3.4s, v7.4s, v16.4s
    stp     q0, q1, [x0], #32
    stp     q2, q3, [x0], #32
    sub     x2, x2, #16
    cmp     x2, #16
    b.hs    ASMIE_L(vfma_16)

ASMIE_L(vfma_4):
    cmp     x2, #4
    b.lo    ASMIE_L(vfma_1)
ASMIE_L(vfma_4_loop):
    ldr     q0, [x0]
    ldr     q4, [x1], #16
    fmla    v0.4s, v4.4s, v16.4s
    str     q0, [x0], #16
    sub     x2, x2, #4
    cmp     x2, #4
    b.hs    ASMIE_L(vfma_4_loop)

ASMIE_L(vfma_1):
    cbz     x2, ASMIE_L(vfma_done)
ASMIE_L(vfma_1_loop):
    ldr     s0, [x0]
    ldr     s4, [x1], #4
    fmadd   s0, s4, s16, s0
    str     s0, [x0], #4
    subs    x2, x2, #1
    b.ne    ASMIE_L(vfma_1_loop)

ASMIE_L(vfma_done):
    ret
ASMIE_FUNC_END asmie_vec_fma_scale_f32_a64_neon

/* ============================================================================
 * 11. quantize_row_q8_k (NEON 256-elem superblock + exact saddlv bsums[16])
 *     void asmie_quantize_row_q8_k_neon(void *dst_q8k, const float *src, size_t n)
 *     x0=dst_q8k (asmie_block_q8_k_t), x1=src, x2=n
 *     Handles arbitrary n (incl. n % 256 != 0 zero-padded tail, Inf/NaN/0 safe).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_quantize_row_q8_k_neon
    cbz     x0, ASMIE_L(qq8k_done)
    cbz     x1, ASMIE_L(qq8k_done)
    cbz     x2, ASMIE_L(qq8k_done)

    lsr     x3, x2, #8                      /* full 256-elem blocks */
    and     x4, x2, #255                    /* trailing <256 elems */

    ASMIE_A64_ADR x5, ASMIE_L(a64_f32_127)
    ldr     s3, [x5]                        /* 127.0f */
    movi    v29.4s, #127
    mvni    v30.4s, #126                    /* -127 */

    cbz     x3, ASMIE_L(qq8k_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(qq8k_blk):
    mov     x5, x1                          /* scan ptr for amax */
    mov     w6, #16                         /* 16 x 16 = 256 floats */
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
ASMIE_ALIGN_LOOP
ASMIE_L(qq8k_amax):
    ldp     q16, q17, [x5], #32
    ldp     q18, q19, [x5], #32
    fabs    v16.4s, v16.4s
    fabs    v17.4s, v17.4s
    fabs    v18.4s, v18.4s
    fabs    v19.4s, v19.4s
    fmaxnm  v24.4s, v24.4s, v16.4s
    fmaxnm  v25.4s, v25.4s, v17.4s
    fmaxnm  v26.4s, v26.4s, v18.4s
    fmaxnm  v27.4s, v27.4s, v19.4s
    subs    w6, w6, #1
    b.ne    ASMIE_L(qq8k_amax)

    fmaxnm  v24.4s, v24.4s, v25.4s
    fmaxnm  v26.4s, v26.4s, v27.4s
    fmaxnm  v24.4s, v24.4s, v26.4s
    fmaxnmv s4, v24.4s                      /* amax */

    fdiv    s5, s4, s3                      /* d = amax / 127.0f */
    str     s5, [x0], #4                    /* dst[b].d, x0 now at qs[0] */

    /* id = is_pos_finite(amax) ? (127.0f / amax) : 0.0f */
    fmov    w6, s4
    ubfx    w7, w6, #23, #8
    cmp     w7, #0xFF
    b.eq    ASMIE_L(qq8k_zero_id)
    fcmp    s4, #0.0
    b.le    ASMIE_L(qq8k_zero_id)
    fdiv    s5, s3, s4
    b       ASMIE_L(qq8k_have_id)
ASMIE_L(qq8k_zero_id):
    fmov    s5, wzr
ASMIE_L(qq8k_have_id):
    dup     v5.4s, v5.s[0]

    add     x7, x0, #256                    /* x7 = dst[b].bsums[0] */
    mov     w6, #16                         /* 16 sub-blocks of 16 elems */
ASMIE_ALIGN_LOOP
ASMIE_L(qq8k_sb):
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    fmul    v16.4s, v16.4s, v5.4s
    fmul    v17.4s, v17.4s, v5.4s
    fmul    v18.4s, v18.4s, v5.4s
    fmul    v19.4s, v19.4s, v5.4s
    fcvtas  v16.4s, v16.4s                  /* round half away from zero */
    fcvtas  v17.4s, v17.4s
    fcvtas  v18.4s, v18.4s
    fcvtas  v19.4s, v19.4s
    smin    v16.4s, v16.4s, v29.4s
    smax    v16.4s, v16.4s, v30.4s
    smin    v17.4s, v17.4s, v29.4s
    smax    v17.4s, v17.4s, v30.4s
    smin    v18.4s, v18.4s, v29.4s
    smax    v18.4s, v18.4s, v30.4s
    smin    v19.4s, v19.4s, v29.4s
    smax    v19.4s, v19.4s, v30.4s
    sqxtn   v16.4h, v16.4s
    sqxtn2  v16.8h, v17.4s
    sqxtn   v18.4h, v18.4s
    sqxtn2  v18.8h, v19.4s
    sqxtn   v16.8b, v16.8h
    sqxtn2  v16.16b, v18.8h
    str     q16, [x0], #16
    saddlv  h20, v16.16b                    /* exact int16 sum of 16 int8s */
    str     h20, [x7], #2
    subs    w6, w6, #1
    b.ne    ASMIE_L(qq8k_sb)

    add     x0, x0, #32                     /* skip bsums[16] to next block */
    subs    x3, x3, #1
    b.ne    ASMIE_L(qq8k_blk)

ASMIE_L(qq8k_tail_chk):
    cbz     x4, ASMIE_L(qq8k_done)
    /* Zero-padded 256-float stack staging buffer for n % 256 != 0 */
    sub     sp, sp, #1024
    mov     x5, sp
    mov     w6, #32                         /* 32 x 32B = 1024B */
    movi    v0.4s, #0
ASMIE_L(qq8k_zbuf):
    stp     q0, q0, [x5], #32
    subs    w6, w6, #1
    b.ne    ASMIE_L(qq8k_zbuf)

    mov     x5, sp
ASMIE_L(qq8k_cp):
    ldr     w7, [x1], #4
    str     w7, [x5], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(qq8k_cp)

    /* Quantize staged block in [sp, #0..#1023] */
    mov     x1, sp
    mov     x5, sp
    mov     w6, #16
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
ASMIE_L(qq8k_tamax):
    ldp     q16, q17, [x5], #32
    ldp     q18, q19, [x5], #32
    fabs    v16.4s, v16.4s
    fabs    v17.4s, v17.4s
    fabs    v18.4s, v18.4s
    fabs    v19.4s, v19.4s
    fmaxnm  v24.4s, v24.4s, v16.4s
    fmaxnm  v25.4s, v25.4s, v17.4s
    fmaxnm  v26.4s, v26.4s, v18.4s
    fmaxnm  v27.4s, v27.4s, v19.4s
    subs    w6, w6, #1
    b.ne    ASMIE_L(qq8k_tamax)

    fmaxnm  v24.4s, v24.4s, v25.4s
    fmaxnm  v26.4s, v26.4s, v27.4s
    fmaxnm  v24.4s, v24.4s, v26.4s
    fmaxnmv s4, v24.4s

    fdiv    s5, s4, s3
    str     s5, [x0], #4

    fmov    w6, s4
    ubfx    w7, w6, #23, #8
    cmp     w7, #0xFF
    b.eq    ASMIE_L(qq8k_tzero_id)
    fcmp    s4, #0.0
    b.le    ASMIE_L(qq8k_tzero_id)
    fdiv    s5, s3, s4
    b       ASMIE_L(qq8k_thave_id)
ASMIE_L(qq8k_tzero_id):
    fmov    s5, wzr
ASMIE_L(qq8k_thave_id):
    dup     v5.4s, v5.s[0]

    add     x7, x0, #256
    mov     w6, #16
ASMIE_L(qq8k_tsb):
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    fmul    v16.4s, v16.4s, v5.4s
    fmul    v17.4s, v17.4s, v5.4s
    fmul    v18.4s, v18.4s, v5.4s
    fmul    v19.4s, v19.4s, v5.4s
    fcvtas  v16.4s, v16.4s
    fcvtas  v17.4s, v17.4s
    fcvtas  v18.4s, v18.4s
    fcvtas  v19.4s, v19.4s
    smin    v16.4s, v16.4s, v29.4s
    smax    v16.4s, v16.4s, v30.4s
    smin    v17.4s, v17.4s, v29.4s
    smax    v17.4s, v17.4s, v30.4s
    smin    v18.4s, v18.4s, v29.4s
    smax    v18.4s, v18.4s, v30.4s
    smin    v19.4s, v19.4s, v29.4s
    smax    v19.4s, v19.4s, v30.4s
    sqxtn   v16.4h, v16.4s
    sqxtn2  v16.8h, v17.4s
    sqxtn   v18.4h, v18.4s
    sqxtn2  v18.8h, v19.4s
    sqxtn   v16.8b, v16.8h
    sqxtn2  v16.16b, v18.8h
    str     q16, [x0], #16
    saddlv  h20, v16.16b
    str     h20, [x7], #2
    subs    w6, w6, #1
    b.ne    ASMIE_L(qq8k_tsb)

    add     sp, sp, #1024

ASMIE_L(qq8k_done):
    ret
ASMIE_FUNC_END asmie_quantize_row_q8_k_neon

/* ============================================================================
 * 12. Online-Tiled FlashAttention Head (B_c = 16, NEON F32 / F16 / I8 KV)
 *     void asmie_flash_attn_head_f32_neon(float *out, const float *q,
 *                                         const asmie_attn_params_t *p)
 *     x0=out, x1=q, x2=p
 *     Supports: F32, F16, I8 KV caches, StreamingLLM sink-ring, Gemma-2
 *               logit softcapping, DeepSeek MLA (head_dim != v_head_dim),
 *               out == q aliasing via p->scratch, arbitrary byte alignment.
 *     (Q8_0 / Q4_0 KV dispatched to portable fallback via aarch64_dispatch.c.)
 *
 *     Local stack (224B at [sp, #0..#223]):
 *       [sp, #0..#63]    : float    scores[16]
 *       [sp, #64..#127]  : uint32_t phys_idx[16]
 *       [sp, #128..#191] : float    weights[16]
 *       [sp, #192]       : uint64_t k_stride
 *       [sp, #200]       : uint64_t v_stride
 *       [sp, #208]       : float   *orig_out
 *       [sp, #216]       : const asmie_attn_params_t *p
 *     Callee-saved:
 *       x19=o_acc, x20=q, x21=k_cache, x22=v_cache, x23=head_dim,
 *       x24=v_head_dim, x25=kv_len, x26=t0, x27=kv_dtype, x28=k_scales
 *       s8=scale, s9=softcap, s10=inv_softcap, s11=m_run, s12=l_run,
 *       s13=m_tile, s14=m_new
 *     Permanent expf constants in v20..v31 (untouched by dot/axpy loops!).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_flash_attn_head_f32_neon
    cbz     x0, ASMIE_L(fa_early_ret)
    cbz     x1, ASMIE_L(fa_early_ret)
    cbz     x2, ASMIE_L(fa_early_ret)

    ASMIE_A64_PROLOGUE 5, 4, 0, 224

    str     x0, [sp, #208]                  /* orig_out */
    str     x2, [sp, #216]                  /* p */
    mov     x20, x1                         /* q */

    ldr     w23, [x2, #ASMIE_OFF_ATTN_HEAD_DIM]
    ldr     w24, [x2, #ASMIE_OFF_ATTN_V_HEAD_DIM]
    cbnz    w24, ASMIE_L(fa_have_vhd)
    mov     w24, w23
ASMIE_L(fa_have_vhd):
    cbz     x23, ASMIE_L(fa_epilogue)
    cbz     x24, ASMIE_L(fa_epilogue)

    ldr     x21, [x2, #ASMIE_OFF_ATTN_K_CACHE]
    ldr     x22, [x2, #ASMIE_OFF_ATTN_V_CACHE]
    ldr     x28, [x2, #ASMIE_OFF_ATTN_K_SCALES]
    ldr     x9,  [x2, #ASMIE_OFF_ATTN_SCRATCH]
    ldr     w25, [x2, #ASMIE_OFF_ATTN_KV_LEN]
    ldr     w27, [x2, #ASMIE_OFF_ATTN_KV_DTYPE]

    /* o_acc = (out == q && scratch != NULL) ? scratch : out */
    mov     x19, x0
    cmp     x0, x1
    b.ne    ASMIE_L(fa_zero_o)
    cbz     x9, ASMIE_L(fa_zero_o)
    mov     x19, x9

ASMIE_L(fa_zero_o):
    /* Zero o_acc[0..v_head_dim-1] */
    mov     x4, x19
    mov     x5, x24
    movi    v0.4s, #0
    cmp     x5, #4
    b.lo    ASMIE_L(fa_zo_1)
ASMIE_L(fa_zo_4):
    str     q0, [x4], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(fa_zo_4)
ASMIE_L(fa_zo_1):
    cbz     x5, ASMIE_L(fa_chk_empty)
ASMIE_L(fa_zo_1l):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(fa_zo_1l)

ASMIE_L(fa_chk_empty):
    cbz     x25, ASMIE_L(fa_empty_out)
    cbz     x21, ASMIE_L(fa_empty_out)
    cbz     x22, ASMIE_L(fa_empty_out)
    b       ASMIE_L(fa_setup)

ASMIE_L(fa_empty_out):
    ldr     x4, [sp, #208]
    cmp     x4, x19
    b.eq    ASMIE_L(fa_epilogue)
    mov     x5, x24
ASMIE_L(fa_eo_loop):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(fa_eo_loop)
    b       ASMIE_L(fa_epilogue)

ASMIE_L(fa_setup):
    /* Resolve k_stride & v_stride */
    ldr     w4, [x2, #ASMIE_OFF_ATTN_KV_STRIDE_BYTES]
    cbz     w4, ASMIE_L(fa_def_stride)
    mov     x5, x4
    mov     x6, x4
    b       ASMIE_L(fa_store_stride)
ASMIE_L(fa_def_stride):
    cmp     w27, #ASMIE_DTYPE_VAL_I8
    b.eq    ASMIE_L(fa_stride_i8)
    cmp     w27, #ASMIE_DTYPE_VAL_F16
    b.eq    ASMIE_L(fa_stride_f16)
    lsl     x5, x23, #2                     /* F32: dim * 4 */
    lsl     x6, x24, #2
    b       ASMIE_L(fa_store_stride)
ASMIE_L(fa_stride_f16):
    lsl     x5, x23, #1                     /* F16: dim * 2 */
    lsl     x6, x24, #1
    b       ASMIE_L(fa_store_stride)
ASMIE_L(fa_stride_i8):
    mov     x5, x23                         /* I8: dim * 1 */
    mov     x6, x24
ASMIE_L(fa_store_stride):
    str     x5, [sp, #192]                  /* k_stride */
    str     x6, [sp, #200]                  /* v_stride */

    /* Load permanent Cody-Waite expf constants into v20..v31 (s30 = 1.0f!) */
    A64_LOAD_EXPF_CONSTS x4

    /* scale = (p->scale != 0.0f) ? p->scale : 1.0f / sqrtf((float)head_dim) */
    ldr     s8, [x2, #ASMIE_OFF_ATTN_SCALE]
    fcmp    s8, #0.0
    b.ne    ASMIE_L(fa_have_scale)
    ucvtf   s0, x23
    fsqrt   s0, s0
    fdiv    s8, s30, s0
ASMIE_L(fa_have_scale):

    /* softcap & inv_softcap */
    ldr     s9, [x2, #ASMIE_OFF_ATTN_SOFTCAP]
    fmov    s10, wzr
    fcmp    s9, #0.0
    b.le    ASMIE_L(fa_no_cap)
    fdiv    s10, s30, s9
ASMIE_L(fa_no_cap):

    fmov    s11, wzr                        /* m_run = 0.0f */
    fmov    s12, wzr                        /* l_run = 0.0f */
    mov     x26, #0                         /* t0 = 0 */

/* ---- Outer Tile Loop: t0 = 0, 16, 32, ... < kv_len ---- */
ASMIE_ALIGN_LOOP
ASMIE_L(fa_tile_loop):
    sub     x13, x25, x26                   /* remaining = kv_len - t0 */
    cmp     x13, #16
    b.ls    ASMIE_L(fa_tile_n_ok)
    mov     x13, #16                        /* tile_n = min(16, kv_len - t0) */
ASMIE_L(fa_tile_n_ok):

    ldr     x2, [sp, #216]                  /* p */
    ldr     w9,  [x2, #ASMIE_OFF_ATTN_SINK_LEN]
    ldr     w10, [x2, #ASMIE_OFF_ATTN_RING_START]
    ldr     w11, [x2, #ASMIE_OFF_ATTN_RING_CAP]
    ldr     x12, [sp, #192]                 /* k_stride */

    mov     x14, #0                         /* j = 0 */
    fmov    s13, wzr                        /* m_tile */

/* ---- Step 1: Compute scores[0..tile_n-1] & resolve StreamingLLM phys_idx ---- */
ASMIE_ALIGN_LOOP
ASMIE_L(fa_score_j):
    add     w4, w26, w14                    /* t = t0 + j */
    cbz     w11, ASMIE_L(fa_phys_lin)       /* ring_cap == 0 -> linear */
    cmp     w4, w9                          /* t < sink_len -> linear */
    b.lo    ASMIE_L(fa_phys_lin)
    sub     w5, w4, w9                      /* t - sink_len */
    add     w5, w5, w10                     /* ring_start + (t - sink_len) */
    udiv    w6, w5, w11
    msub    w5, w6, w11, w5                 /* % ring_cap */
    add     w4, w9, w5                      /* phys = sink_len + rem */
ASMIE_L(fa_phys_lin):
    /* Store phys_idx[j] at [sp, #64 + j*4] */
    add     x5, sp, #64
    str     w4, [x5, x14, lsl #2]

    /* k_ptr = k_cache + (uint64_t)phys * k_stride */
    mov     w6, w4                          /* zero-extend phys into x6 */
    madd    x7, x6, x12, x21                /* x7 = k_ptr */
    mov     x3, x20                         /* q ptr */
    mov     x8, x23                         /* rem = head_dim */

    /* Dispatch Q . K dot by kv_dtype (strictly uses v0..v7, v16..v19; keeps v20..v31!) */
    cmp     w27, #ASMIE_DTYPE_VAL_I8
    b.eq    ASMIE_L(fa_dot_i8)
    cmp     w27, #ASMIE_DTYPE_VAL_F16
    b.eq    ASMIE_L(fa_dot_f16)

    /* --- Q . K (F32 KV, 16-wide NEON + 4 + 1) --- */
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    cmp     x8, #16
    b.lo    ASMIE_L(fa_df32_4)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_df32_16):
    ldp     q4,  q5,  [x3], #32
    ldp     q6,  q7,  [x3], #32
    ldp     q16, q17, [x7], #32
    ldp     q18, q19, [x7], #32
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v17.4s
    fmla    v2.4s, v6.4s, v18.4s
    fmla    v3.4s, v7.4s, v19.4s
    sub     x8, x8, #16
    cmp     x8, #16
    b.hs    ASMIE_L(fa_df32_16)
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
ASMIE_L(fa_df32_4):
    cmp     x8, #4
    b.lo    ASMIE_L(fa_df32_1)
ASMIE_L(fa_df32_4l):
    ldr     q4,  [x3], #16
    ldr     q16, [x7], #16
    fmla    v0.4s, v4.4s, v16.4s
    sub     x8, x8, #4
    cmp     x8, #4
    b.hs    ASMIE_L(fa_df32_4l)
ASMIE_L(fa_df32_1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x8, ASMIE_L(fa_dot_done)
ASMIE_L(fa_df32_1l):
    ldr     s4, [x3], #4
    ldr     s5, [x7], #4
    fmadd   s0, s4, s5, s0
    subs    x8, x8, #1
    b.ne    ASMIE_L(fa_df32_1l)
    b       ASMIE_L(fa_dot_done)

    /* --- Q . K (I8 KV, 16-wide NEON + 4 + 1, arbitrary byte alignment safe!) --- */
ASMIE_L(fa_dot_i8):
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    cmp     x8, #16
    b.lo    ASMIE_L(fa_di8_4)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_di8_16):
    ldr     q16, [x7], #16                  /* 16 signed int8 (unaligned-safe!) */
    sxtl    v17.8h, v16.8b
    sxtl2   v18.8h, v16.16b
    sxtl    v16.4s, v17.4h
    sxtl2   v17.4s, v17.8h
    sxtl    v19.4s, v18.4h
    sxtl2   v18.4s, v18.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v19.4s, v19.4s
    scvtf   v18.4s, v18.4s
    ldp     q4, q5, [x3], #32
    ldp     q6, q7, [x3], #32
    fmla    v0.4s, v4.4s, v16.4s
    fmla    v1.4s, v5.4s, v17.4s
    fmla    v2.4s, v6.4s, v19.4s
    fmla    v3.4s, v7.4s, v18.4s
    sub     x8, x8, #16
    cmp     x8, #16
    b.hs    ASMIE_L(fa_di8_16)
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
ASMIE_L(fa_di8_4):
    cmp     x8, #4
    b.lo    ASMIE_L(fa_di8_1)
ASMIE_L(fa_di8_4l):
    ldr     s16, [x7], #4
    sxtl    v16.8h, v16.8b
    sxtl    v16.4s, v16.4h
    scvtf   v16.4s, v16.4s
    ldr     q4, [x3], #16
    fmla    v0.4s, v4.4s, v16.4s
    sub     x8, x8, #4
    cmp     x8, #4
    b.hs    ASMIE_L(fa_di8_4l)
ASMIE_L(fa_di8_1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x8, ASMIE_L(fa_di8_sc)
ASMIE_L(fa_di8_1l):
    ldrsb   w5, [x7], #1
    scvtf   s5, w5
    ldr     s4, [x3], #4
    fmadd   s0, s4, s5, s0
    subs    x8, x8, #1
    b.ne    ASMIE_L(fa_di8_1l)
ASMIE_L(fa_di8_sc):
    cbz     x28, ASMIE_L(fa_dot_done)
    ldr     s5, [x28, x6, lsl #2]           /* k_scales[phys] */
    fmul    s0, s0, s5
    b       ASMIE_L(fa_dot_done)

    /* --- Q . K (F16 KV, 16-wide NEON fcvtl + fmla) --- */
ASMIE_L(fa_dot_f16):
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0
    cmp     x8, #16
    b.lo    ASMIE_L(fa_df16_4)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_df16_16):
    ldp     q16, q17, [x7], #32
    fcvtl   v18.4s, v16.4h
    fcvtl2  v19.4s, v16.8h
    ldp     q4,  q5,  [x3], #32
    fmla    v0.4s, v4.4s, v18.4s
    fmla    v1.4s, v5.4s, v19.4s
    fcvtl   v18.4s, v17.4h
    fcvtl2  v19.4s, v17.8h
    ldp     q6,  q7,  [x3], #32
    fmla    v2.4s, v6.4s, v18.4s
    fmla    v3.4s, v7.4s, v19.4s
    sub     x8, x8, #16
    cmp     x8, #16
    b.hs    ASMIE_L(fa_df16_16)
    fadd    v0.4s, v0.4s, v1.4s
    fadd    v2.4s, v2.4s, v3.4s
    fadd    v0.4s, v0.4s, v2.4s
ASMIE_L(fa_df16_4):
    cmp     x8, #4
    b.lo    ASMIE_L(fa_df16_1)
ASMIE_L(fa_df16_4l):
    ldr     d16, [x7], #8
    fcvtl   v16.4s, v16.4h
    ldr     q4, [x3], #16
    fmla    v0.4s, v4.4s, v16.4s
    sub     x8, x8, #4
    cmp     x8, #4
    b.hs    ASMIE_L(fa_df16_4l)
ASMIE_L(fa_df16_1):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x8, ASMIE_L(fa_dot_done)
ASMIE_L(fa_df16_1l):
    ldr     h5, [x7], #2
    fcvt    s5, h5
    ldr     s4, [x3], #4
    fmadd   s0, s4, s5, s0
    subs    x8, x8, #1
    b.ne    ASMIE_L(fa_df16_1l)

ASMIE_L(fa_dot_done):
    fmul    s0, s0, s8                      /* s *= scale */

    /* Optional Gemma-2 logit softcap: s = softcap * tanh(s * inv_softcap) */
    fcmp    s9, #0.0
    b.le    ASMIE_L(fa_store_score)
    fmul    s0, s0, s10
    fcmp    s0, s0
    b.vs    ASMIE_L(fa_cap_mul)             /* preserve NaN */
    fabs    s1, s0
    ASMIE_A64_ADR x15, ASMIE_L(a64_tanh_consts)
    ldr     s2, [x15, #0]                   /* 10.0f */
    fcmp    s1, s2
    b.gt    ASMIE_L(fa_tanh_sat)
    ldr     s2, [x15, #4]                   /* 0.0625f */
    fcmp    s1, s2
    b.lt    ASMIE_L(fa_tanh_small)
    fadd    s2, s1, s1
    fneg    s2, s2                          /* -2 * |x| */
    dup     v2.4s, v2.s[0]
    A64_NEON_EXPF_4S v3, v2, v4, v5, v6     /* s3 = exp(-2|x|) */
    fsub    s4, s30, s3
    fadd    s5, s30, s3
    fdiv    s1, s4, s5
    b       ASMIE_L(fa_tanh_sign)
ASMIE_L(fa_tanh_small):
    fmul    s2, s1, s1                      /* x^2 */
    ldr     s3, [x15, #8]                   /* 1/3 */
    ldr     s4, [x15, #12]                  /* 2/15 */
    fmsub   s3, s2, s4, s3                  /* 1/3 - x^2 * 2/15 */
    fmsub   s2, s2, s3, s30                 /* 1 - x^2 * (...) */
    fmul    s1, s1, s2
    b       ASMIE_L(fa_tanh_sign)
ASMIE_L(fa_tanh_sat):
    fmov    s1, s30
ASMIE_L(fa_tanh_sign):
    fcmp    s0, #0.0
    fneg    s2, s1
    fcsel   s0, s2, s1, mi
ASMIE_L(fa_cap_mul):
    fmul    s0, s0, s9

ASMIE_L(fa_store_score):
    str     s0, [sp, x14, lsl #2]           /* scores[j] = s */
    cbnz    x14, ASMIE_L(fa_upd_mtile)
    fmov    s13, s0
    b       ASMIE_L(fa_next_j)
ASMIE_L(fa_upd_mtile):
    fcmp    s0, s13
    fcsel   s13, s0, s13, gt
ASMIE_L(fa_next_j):
    add     x14, x14, #1
    cmp     x14, x13
    b.lo    ASMIE_L(fa_score_j)

    /* ---- Step 2: Single online softmax rescale per tile ---- */
    cbnz    x26, ASMIE_L(fa_chk_rescale)
    fmov    s14, s13                        /* t0 == 0: m_new = m_tile */
    b       ASMIE_L(fa_exp_weights)

ASMIE_L(fa_chk_rescale):
    fcmp    s13, s11
    fcsel   s14, s13, s11, gt               /* m_new = max(m_tile, m_run) */
    fcmp    s14, s11
    b.le    ASMIE_L(fa_exp_weights)

    fsub    s0, s11, s14                    /* m_run - m_new */
    dup     v0.4s, v0.s[0]
    A64_NEON_EXPF_4S v1, v0, v2, v3, v4     /* s1 = alpha */
    fmul    s12, s12, s1                    /* l_run *= alpha */
    dup     v1.4s, v1.s[0]

    /* Rescale o_acc[0..v_head_dim-1] *= alpha */
    mov     x4, x19
    mov     x5, x24
    cmp     x5, #16
    b.lo    ASMIE_L(fa_rsc_4)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_rsc_16):
    ldp     q2, q3, [x4]
    ldp     q4, q5, [x4, #32]
    fmul    v2.4s, v2.4s, v1.4s
    fmul    v3.4s, v3.4s, v1.4s
    fmul    v4.4s, v4.4s, v1.4s
    fmul    v5.4s, v5.4s, v1.4s
    stp     q2, q3, [x4], #32
    stp     q4, q5, [x4], #32
    sub     x5, x5, #16
    cmp     x5, #16
    b.hs    ASMIE_L(fa_rsc_16)
ASMIE_L(fa_rsc_4):
    cmp     x5, #4
    b.lo    ASMIE_L(fa_rsc_1)
ASMIE_L(fa_rsc_4l):
    ldr     q2, [x4]
    fmul    v2.4s, v2.4s, v1.4s
    str     q2, [x4], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(fa_rsc_4l)
ASMIE_L(fa_rsc_1):
    cbz     x5, ASMIE_L(fa_exp_weights)
ASMIE_L(fa_rsc_1l):
    ldr     s2, [x4]
    fmul    s2, s2, s1
    str     s2, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(fa_rsc_1l)

    /* ---- Step 3a: Vectorized 4-wide weights[j] = expf(scores[j] - m_new) ---- */
ASMIE_L(fa_exp_weights):
    /* Pad unused tail slots scores[tile_n..15] with m_new (zero uninit reads) */
    mov     x4, x13
ASMIE_L(fa_pad_sc):
    cmp     x4, #16
    b.hs    ASMIE_L(fa_vec_exp)
    str     s14, [sp, x4, lsl #2]
    add     x4, x4, #1
    b       ASMIE_L(fa_pad_sc)

ASMIE_L(fa_vec_exp):
    dup     v0.4s, v14.s[0]                 /* broadcast m_new */
    mov     x4, #0
    add     x5, sp, #128                    /* weights[16] */
ASMIE_L(fa_vexp_4):
    ldr     q1, [sp, x4]
    fcmeq   v2.4s, v1.4s, v0.4s             /* scores == m_new -> diff = 0.0f (-Inf safe!) */
    fsub    v1.4s, v1.4s, v0.4s
    bic     v1.16b, v1.16b, v2.16b
    A64_NEON_EXPF_4S v3, v1, v4, v5, v6
    str     q3, [x5, x4]
    add     x4, x4, #16
    cmp     x4, #64
    b.lo    ASMIE_L(fa_vexp_4)

    /* ---- Step 3b: Accumulate l_run += w and o_acc += w * V[phys_idx[j]] ---- */
    ldr     x2,  [sp, #216]                 /* p */
    ldr     x9,  [x2, #ASMIE_OFF_ATTN_V_SCALES]
    ldr     x12, [sp, #200]                 /* v_stride */
    mov     x14, #0                         /* j = 0 */

ASMIE_ALIGN_LOOP
ASMIE_L(fa_axpy_j):
    add     x5, sp, #128
    ldr     s0, [x5, x14, lsl #2]           /* w */
    fadd    s12, s12, s0                    /* l_run += w */

    add     x5, sp, #64
    ldr     w6, [x5, x14, lsl #2]           /* phys (zero-extended in x6) */
    madd    x7, x6, x12, x22                /* v_ptr = v_cache + phys * v_stride */
    mov     x3, x19                         /* o_acc ptr */
    mov     x8, x24                         /* rem = v_head_dim */

    cmp     w27, #ASMIE_DTYPE_VAL_I8
    b.eq    ASMIE_L(fa_ax_i8)
    cmp     w27, #ASMIE_DTYPE_VAL_F16
    b.eq    ASMIE_L(fa_ax_f16)

    /* --- AXPY F32 V (16-wide NEON + 4 + 1) --- */
    dup     v0.4s, v0.s[0]
    cmp     x8, #16
    b.lo    ASMIE_L(fa_af32_4)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_af32_16):
    ldp     q2, q3, [x3]
    ldp     q4, q5, [x3, #32]
    ldp     q16, q17, [x7], #32
    ldp     q18, q19, [x7], #32
    fmla    v2.4s, v16.4s, v0.4s
    fmla    v3.4s, v17.4s, v0.4s
    fmla    v4.4s, v18.4s, v0.4s
    fmla    v5.4s, v19.4s, v0.4s
    stp     q2, q3, [x3], #32
    stp     q4, q5, [x3], #32
    sub     x8, x8, #16
    cmp     x8, #16
    b.hs    ASMIE_L(fa_af32_16)
ASMIE_L(fa_af32_4):
    cmp     x8, #4
    b.lo    ASMIE_L(fa_af32_1)
ASMIE_L(fa_af32_4l):
    ldr     q2,  [x3]
    ldr     q16, [x7], #16
    fmla    v2.4s, v16.4s, v0.4s
    str     q2,  [x3], #16
    sub     x8, x8, #4
    cmp     x8, #4
    b.hs    ASMIE_L(fa_af32_4l)
ASMIE_L(fa_af32_1):
    cbz     x8, ASMIE_L(fa_axpy_next)
ASMIE_L(fa_af32_1l):
    ldr     s2,  [x3]
    ldr     s16, [x7], #4
    fmadd   s2, s16, s0, s2
    str     s2,  [x3], #4
    subs    x8, x8, #1
    b.ne    ASMIE_L(fa_af32_1l)
    b       ASMIE_L(fa_axpy_next)

    /* --- AXPY I8 V (16-wide NEON + 4 + 1, arbitrary byte alignment safe!) --- */
ASMIE_L(fa_ax_i8):
    cbz     x9, ASMIE_L(fa_ai8_nosc)
    ldr     s1, [x9, x6, lsl #2]            /* v_scales[phys] */
    fmul    s0, s0, s1
ASMIE_L(fa_ai8_nosc):
    dup     v0.4s, v0.s[0]
    cmp     x8, #16
    b.lo    ASMIE_L(fa_ai8_4)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_ai8_16):
    ldr     q16, [x7], #16
    sxtl    v17.8h, v16.8b
    sxtl2   v18.8h, v16.16b
    sxtl    v16.4s, v17.4h
    sxtl2   v17.4s, v17.8h
    sxtl    v19.4s, v18.4h
    sxtl2   v18.4s, v18.8h
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v19.4s, v19.4s
    scvtf   v18.4s, v18.4s
    ldp     q2, q3, [x3]
    ldp     q4, q5, [x3, #32]
    fmla    v2.4s, v16.4s, v0.4s
    fmla    v3.4s, v17.4s, v0.4s
    fmla    v4.4s, v19.4s, v0.4s
    fmla    v5.4s, v18.4s, v0.4s
    stp     q2, q3, [x3], #32
    stp     q4, q5, [x3], #32
    sub     x8, x8, #16
    cmp     x8, #16
    b.hs    ASMIE_L(fa_ai8_16)
ASMIE_L(fa_ai8_4):
    cmp     x8, #4
    b.lo    ASMIE_L(fa_ai8_1)
ASMIE_L(fa_ai8_4l):
    ldr     s16, [x7], #4
    sxtl    v16.8h, v16.8b
    sxtl    v16.4s, v16.4h
    scvtf   v16.4s, v16.4s
    ldr     q2, [x3]
    fmla    v2.4s, v16.4s, v0.4s
    str     q2, [x3], #16
    sub     x8, x8, #4
    cmp     x8, #4
    b.hs    ASMIE_L(fa_ai8_4l)
ASMIE_L(fa_ai8_1):
    cbz     x8, ASMIE_L(fa_axpy_next)
ASMIE_L(fa_ai8_1l):
    ldrsb   w5, [x7], #1
    scvtf   s16, w5
    ldr     s2, [x3]
    fmadd   s2, s16, s0, s2
    str     s2, [x3], #4
    subs    x8, x8, #1
    b.ne    ASMIE_L(fa_ai8_1l)
    b       ASMIE_L(fa_axpy_next)

    /* --- AXPY F16 V (16-wide NEON fcvtl + fmla) --- */
ASMIE_L(fa_ax_f16):
    dup     v0.4s, v0.s[0]
    cmp     x8, #16
    b.lo    ASMIE_L(fa_af16_4)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_af16_16):
    ldp     q16, q17, [x7], #32
    fcvtl   v18.4s, v16.4h
    fcvtl2  v19.4s, v16.8h
    ldp     q2, q3, [x3]
    fmla    v2.4s, v18.4s, v0.4s
    fmla    v3.4s, v19.4s, v0.4s
    stp     q2, q3, [x3], #32
    fcvtl   v18.4s, v17.4h
    fcvtl2  v19.4s, v17.8h
    ldp     q4, q5, [x3]
    fmla    v4.4s, v18.4s, v0.4s
    fmla    v5.4s, v19.4s, v0.4s
    stp     q4, q5, [x3], #32
    sub     x8, x8, #16
    cmp     x8, #16
    b.hs    ASMIE_L(fa_af16_16)
ASMIE_L(fa_af16_4):
    cmp     x8, #4
    b.lo    ASMIE_L(fa_af16_1)
ASMIE_L(fa_af16_4l):
    ldr     d16, [x7], #8
    fcvtl   v16.4s, v16.4h
    ldr     q2, [x3]
    fmla    v2.4s, v16.4s, v0.4s
    str     q2, [x3], #16
    sub     x8, x8, #4
    cmp     x8, #4
    b.hs    ASMIE_L(fa_af16_4l)
ASMIE_L(fa_af16_1):
    cbz     x8, ASMIE_L(fa_axpy_next)
ASMIE_L(fa_af16_1l):
    ldr     h16, [x7], #2
    fcvt    s16, h16
    ldr     s2, [x3]
    fmadd   s2, s16, s0, s2
    str     s2, [x3], #4
    subs    x8, x8, #1
    b.ne    ASMIE_L(fa_af16_1l)

ASMIE_L(fa_axpy_next):
    add     x14, x14, #1
    cmp     x14, x13
    b.lo    ASMIE_L(fa_axpy_j)

    fmov    s11, s14                        /* m_run = m_new */
    add     x26, x26, #16
    cmp     x26, x25
    b.lo    ASMIE_L(fa_tile_loop)

    /* ---- Step 4: Single deferred normalization out[d] = o_acc[d] * inv_l ---- */
    fmov    s0, wzr
    fcmp    s12, #0.0
    b.le    ASMIE_L(fa_norm_apply)
    fdiv    s0, s30, s12                    /* inv_l = 1.0f / l_run */
ASMIE_L(fa_norm_apply):
    dup     v0.4s, v0.s[0]
    ldr     x0, [sp, #208]                  /* orig_out */
    mov     x4, x19                         /* o_acc */
    mov     x5, x24                         /* v_head_dim */
    cmp     x5, #16
    b.lo    ASMIE_L(fa_norm_4)
ASMIE_ALIGN_LOOP
ASMIE_L(fa_norm_16):
    ldp     q2, q3, [x4], #32
    ldp     q4, q5, [x4], #32
    fmul    v2.4s, v2.4s, v0.4s
    fmul    v3.4s, v3.4s, v0.4s
    fmul    v4.4s, v4.4s, v0.4s
    fmul    v5.4s, v5.4s, v0.4s
    stp     q2, q3, [x0], #32
    stp     q4, q5, [x0], #32
    sub     x5, x5, #16
    cmp     x5, #16
    b.hs    ASMIE_L(fa_norm_16)
ASMIE_L(fa_norm_4):
    cmp     x5, #4
    b.lo    ASMIE_L(fa_norm_1)
ASMIE_L(fa_norm_4l):
    ldr     q2, [x4], #16
    fmul    v2.4s, v2.4s, v0.4s
    str     q2, [x0], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(fa_norm_4l)
ASMIE_L(fa_norm_1):
    cbz     x5, ASMIE_L(fa_epilogue)
ASMIE_L(fa_norm_1l):
    ldr     s2, [x4], #4
    fmul    s2, s2, s0
    str     s2, [x0], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(fa_norm_1l)

ASMIE_L(fa_epilogue):
    ASMIE_A64_EPILOGUE 5, 4, 0, 224
ASMIE_L(fa_early_ret):
    ret
ASMIE_FUNC_END asmie_flash_attn_head_f32_neon

#endif /* __aarch64__ || _M_ARM64 */

ASMIE_FILE_FOOTER
