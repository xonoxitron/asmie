/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/aarch64/aarch64_v5_kernels.S
 *
 * ASMIE v0.5.0 High-Performance AArch64 Microkernels (NEON / DotProd / I8MM):
 *
 *   Tier 1 - Baseline ARMv8.0 NEON (all AArch64 CPUs incl. Cortex-A53):
 *     1.  asmie_apply_token_mask_f32_a64_neon   (64-bit fast-skip + 8-wide bsl)
 *     2.  asmie_argmax_f32_a64_neon             (16-wide NaN/tie-exact argmax)
 *     3.  asmie_turboquant_dot_3bit_a64_neon    (2-reg tbl centroid LUT!)
 *     4.  asmie_turboquant_dot_qjl_1bit_a64_neon(8-wide branchless sign XOR)
 *     5.  asmie_rmsnorm_quant_q8_k_a64_neon     (fused RMSNorm + Q8_K bsums)
 *     6.  asmie_add_rmsnorm_quant_q8_0_a64_neon (fused Add + RMSNorm + Q8_0)
 *     7.  asmie_add_rmsnorm_quant_q8_k_a64_neon (fused Add + RMSNorm + Q8_K)
 *     8.  asmie_flash_attn_q8_0_head_f32_a64_neon (B_c=16 online FA, Q8_0 KV)
 *     9.  asmie_flash_attn_q4_0_head_f32_a64_neon (B_c=16 online FA, Q4_0 KV)
 *     10. asmie_gemv_q4_0_r4_q8_0_a64_neon      (72B 4-row sequential stream)
 *     11. asmie_gemv_q4_0_r8_q8_0_a64_neon      (144B 8-row sequential stream)
 *     12. asmie_gemv_q8_0_r8_q8_0_a64_neon      (272B 8-row sequential stream)
 *     13. asmie_gemv_q4_k_r4_q8_k_a64_neon      (608B 4-row, 0 bit-twiddling!)
 *     14. asmie_gemv_q4_k_r8_q8_k_a64_neon      (1216B 8-row, 0 bit-twiddling!)
 *     15. asmie_gemv_mxfp4_q8_0_a64_neon        (tbl E2M1*2 int8 GEMV)
 *     16. asmie_fused_gate_up_swiglu_q4_k_a64_neon (fused Q4_K SwiGLU)
 *     17. asmie_gemm_tiled_tq1_58_lut_a64_neon  (4x16 T-MAC tbl tiled GEMM)
 *     18. asmie_gemm_tiled_mxfp4_q8_0_a64_neon  (4x4 MXFP4xQ8_0 tiled GEMM)
 *     19. asmie_gemm_tiled_q4_k_q8_k_a64_neon   (4x2 Q4_KxQ8_K tiled GEMM)
 *     20. asmie_gemm_tiled_q6_k_q8_k_a64_neon   (4x2 Q6_KxQ8_K tiled GEMM)
 *
 *   Tier 2 - ARMv8.2 DotProd (.arch_extension dotprod, sdot 16 MACs/insn):
 *     21. asmie_gemv_q4_0_r4_q8_0_a64_dotprod
 *     22. asmie_gemv_q4_0_r8_q8_0_a64_dotprod
 *     23. asmie_gemv_q8_0_r8_q8_0_a64_dotprod
 *     24. asmie_gemv_q4_k_r4_q8_k_a64_dotprod
 *     25. asmie_gemv_q4_k_r8_q8_k_a64_dotprod
 *     26. asmie_gemv_mxfp4_q8_0_a64_dotprod
 *     27. asmie_fused_gate_up_swiglu_q4_k_a64_dotprod
 *     28. asmie_gemm_tiled_q4_k_q8_k_a64_dotprod  (4x4 sdot tiled GEMM)
 *     29. asmie_gemm_tiled_q6_k_q8_k_a64_dotprod  (4x4 sdot tiled GEMM)
 *     30. asmie_gemm_tiled_mxfp4_q8_0_a64_dotprod (4x8 sdot tiled GEMM)
 *
 *   Tier 3 - ARMv8.6 I8MM (.arch_extension i8mm, smmla 32 MACs/insn):
 *     31. asmie_gemm_tiled_mxfp4_q8_0_a64_i8mm    (KleidiAI 8x8 smmla, 16 accs!)
 *     32. asmie_gemm_tiled_q4_k_q8_k_a64_i8mm     (KleidiAI 4x4 smmla Q4_K!)
 *
 * ABI: Strict AAPCS64 (Linux ELF BTI + Apple Silicon Mach-O clean, ZERO x18/w18).
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if defined(__aarch64__) || defined(_M_ARM64)

ASMIE_FILE_HEADER

/* ============================================================================
 * Shared Read-Only Constants (Mach-O & ELF portable via ASMIE_SECTION_RODATA)
 * ============================================================================ */
ASMIE_SECTION_RODATA

ASMIE_ALIGN_16
ASMIE_L(v5_tq3_centroids):
    .float -2.1520, -1.3440, -0.7560, -0.2451
    .float  0.2451,  0.7560,  1.3440,  2.1520

ASMIE_ALIGN_16
ASMIE_L(v5_tq3_shifts_lo):
    .word 0, -3, -6, -9
ASMIE_L(v5_tq3_shifts_hi):
    .word -12, -15, -18, -21
ASMIE_L(v5_tq3_mul04):
    .word 0x04040404, 0x04040404, 0x04040404, 0x04040404
ASMIE_L(v5_tq3_lane0123):
    .byte 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3

ASMIE_ALIGN_16
ASMIE_L(v5_bit_masks_lo):
    .word 1, 2, 4, 8
ASMIE_L(v5_bit_masks_hi):
    .word 16, 32, 64, 128

ASMIE_ALIGN_16
ASMIE_L(v5_idx_0123):
    .word 0, 1, 2, 3
ASMIE_L(v5_idx_4567):
    .word 4, 5, 6, 7
ASMIE_L(v5_idx_89ab):
    .word 8, 9, 10, 11
ASMIE_L(v5_idx_cdef):
    .word 12, 13, 14, 15

ASMIE_ALIGN_16
ASMIE_L(v5_mxfp4_e2m1_x2):
    .byte  0,  1,  2,  3,  4,  6,  8, 12
    .byte  0, -1, -2, -3, -4, -6, -8, -12

ASMIE_ALIGN_16
ASMIE_L(v5_f32_127):
    .word 0x42FE0000                        /* 127.0f */

ASMIE_ALIGN_16
ASMIE_L(v5_expf_consts):
    .word ASMIE_EXPF_LO_HEX                 /* +0  : v20 */
    .word ASMIE_EXPF_HI_HEX                 /* +4  : v21 */
    .word ASMIE_EXPF_LOG2E_HEX              /* +8  : v22 */
    .word ASMIE_EXPF_LN2_HI_HEX             /* +12 : v23 */
    .word ASMIE_EXPF_LN2_LO_HEX             /* +16 : v24 */
    .word ASMIE_EXPF_C6_HEX                 /* +20 : v25 */
    .word ASMIE_EXPF_C5_HEX                 /* +24 : v26 */
    .word ASMIE_EXPF_C4_HEX                 /* +28 : v27 */
    .word ASMIE_EXPF_C3_HEX                 /* +32 : v28 */
    .word ASMIE_EXPF_C2_HEX                 /* +36 : v29 */
    .word ASMIE_EXPF_ONE_HEX                /* +40 : v30 = 1.0f */
    .word ASMIE_EXPF_BIAS_INT               /* +44 : v31 = 127 */

ASMIE_ALIGN_16
ASMIE_L(v5_tanh_consts):
    .word 0x41200000                        /* 10.0f */
    .word 0x3D800000                        /* 0.0625f */
    .word 0x3EAAAAAB                        /* 1/3 */
    .word 0x3E088889                        /* 2/15 */

    .text

/* ============================================================================
 * Shared Helper Macros (E8M0 decode, Cody-Waite expf, Inline SwiGLU)
 * ============================================================================ */

/* Decode OCP MX v1.0 E8M0 exponent in \wreg -> 0.5 * 2^(e-127) in \sreg */
.macro V5_E8M0_HALF_F32 sreg, wreg, wt1, wt2, lbl_prefix
    cmp     \wreg, #2
    b.lo    ASMIE_L(\lbl_prefix\()_sub)
    cmp     \wreg, #255
    b.eq    ASMIE_L(\lbl_prefix\()_nan)
    sub     \wreg, \wreg, #1
    lsl     \wreg, \wreg, #23
    b       ASMIE_L(\lbl_prefix\()_ok)
ASMIE_L(\lbl_prefix\()_sub):
    movz    \wt1, #0x0020, lsl #16
    movz    \wt2, #0x0040, lsl #16
    cmp     \wreg, #0
    csel    \wreg, \wt1, \wt2, eq
    b       ASMIE_L(\lbl_prefix\()_ok)
ASMIE_L(\lbl_prefix\()_nan):
    movz    \wreg, #0x7FC0, lsl #16
ASMIE_L(\lbl_prefix\()_ok):
    fmov    \sreg, \wreg
.endm

/* Load all 12 Cody-Waite expf constants into v20..v31 */
.macro V5_LOAD_EXPF_CONSTS xtmp
    ASMIE_A64_ADR \xtmp, ASMIE_L(v5_expf_consts)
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

/* 4-wide Cody-Waite degree-6 expf(v_in) -> v_out (requires v20..v31 loaded) */
.macro V5_NEON_EXPF_4S v_out, v_in, v_t1, v_t2, v_t3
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

/* Inline 4-wide SwiGLU: v_out = (v_g * v_u) / (1 + exp(-v_g)).
 * Clobbers v16..v31 and xtmp; preserves v0..v15. */
.macro V5_INLINE_SWIGLU_4S v_out, v_g, v_u, xtmp
    V5_LOAD_EXPF_CONSTS \xtmp
    fneg    v16.4s, \v_g\().4s
    V5_NEON_EXPF_4S v17, v16, v18, v19, v16
    fadd    v17.4s, v17.4s, v30.4s
    fmul    \v_out\().4s, \v_g\().4s, \v_u\().4s
    fdiv    \v_out\().4s, \v_out\().4s, v17.4s
    fneg    v16.4s, \v_g\().4s
    fcmge   v16.4s, v16.4s, v21.4s
    bic     \v_out\().16b, \v_out\().16b, v16.16b
.endm

/* ============================================================================
 * PART 1: BASELINE ARMv8.0 NEON KERNELS
 * ============================================================================ */

/* ----------------------------------------------------------------------------
 * 1. apply_token_mask_f32 (64-bit word fast-skip + 8-wide branchless NEON bsl)
 *    void asmie_apply_token_mask_f32_a64_neon(float *logits,
 *                                             const uint64_t *bitset,
 *                                             uint32_t vocab_size)
 *    x0 = logits, x1 = bitset, w2 = vocab_size
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_apply_token_mask_f32_a64_neon
    cbz     x0, ASMIE_L(atm_done)
    cbz     x1, ASMIE_L(atm_done)
    mov     w2, w2
    cbz     x2, ASMIE_L(atm_done)

    movz    w3, #0xFF80, lsl #16            /* -Inf (0xFF800000) */
    dup     v16.4s, w3
    ASMIE_A64_ADR x4, ASMIE_L(v5_bit_masks_lo)
    ldp     q17, q18, [x4]                  /* v17={1,2,4,8}, v18={16,32,64,128} */

    lsr     x5, x2, #6                      /* full 64-token words */
    and     x2, x2, #63                     /* trailing < 64 tokens */
    cbz     x5, ASMIE_L(atm_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(atm_w64):
    ldr     x6, [x1], #8                    /* 64-bit mask word */
    cmn     x6, #1                          /* all 64 allowed (~0ULL)? */
    b.eq    ASMIE_L(atm_skip64)
    cbz     x6, ASMIE_L(atm_fill64)         /* all 64 forbidden (0ULL)? */

    /* Mixed 64-bit word: 8 bytes x 8 floats via branchless cmtst + bsl */
    mov     w7, #8
ASMIE_ALIGN_LOOP
ASMIE_L(atm_b8):
    and     w9, w6, #0xFF
    lsr     x6, x6, #8
    dup     v4.4s, w9
    cmtst   v5.4s, v4.4s, v17.4s            /* 0xFFFFFFFF where bit==1 */
    cmtst   v6.4s, v4.4s, v18.4s
    ldp     q0, q1, [x0]
    bsl     v5.16b, v0.16b, v16.16b
    bsl     v6.16b, v1.16b, v16.16b
    stp     q5, q6, [x0], #32
    subs    w7, w7, #1
    b.ne    ASMIE_L(atm_b8)
    subs    x5, x5, #1
    b.ne    ASMIE_L(atm_w64)
    b       ASMIE_L(atm_tail)

ASMIE_L(atm_skip64):
    add     x0, x0, #256                    /* skip 64 floats untouched! */
    subs    x5, x5, #1
    b.ne    ASMIE_L(atm_w64)
    b       ASMIE_L(atm_tail)

ASMIE_L(atm_fill64):
    stp     q16, q16, [x0, #0]
    stp     q16, q16, [x0, #32]
    stp     q16, q16, [x0, #64]
    stp     q16, q16, [x0, #96]
    stp     q16, q16, [x0, #128]
    stp     q16, q16, [x0, #160]
    stp     q16, q16, [x0, #192]
    stp     q16, q16, [x0, #224]
    add     x0, x0, #256
    subs    x5, x5, #1
    b.ne    ASMIE_L(atm_w64)

ASMIE_L(atm_tail):
    cbz     x2, ASMIE_L(atm_done)
    ldr     x6, [x1]
ASMIE_L(atm_t1):
    tst     x6, #1
    b.ne    ASMIE_L(atm_t1_ok)
    str     w3, [x0]
ASMIE_L(atm_t1_ok):
    add     x0, x0, #4
    lsr     x6, x6, #1
    subs    x2, x2, #1
    b.ne    ASMIE_L(atm_t1)

ASMIE_L(atm_done):
    ret
ASMIE_FUNC_END asmie_apply_token_mask_f32_a64_neon

/* ----------------------------------------------------------------------------
 * 2. argmax_f32 (16-wide NEON, 100% bit-exact NaN & lower-index tie parity)
 *    int32_t asmie_argmax_f32_a64_neon(const float *x, uint32_t n)
 *    x0 = x, w1 = n -> returns int32_t in w0
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_argmax_f32_a64_neon
    cbz     x0, ASMIE_L(amx_ret0)
    mov     w1, w1
    cbz     x1, ASMIE_L(amx_ret0)

    cmp     x1, #16
    b.lo    ASMIE_L(amx_scalar_all)

    /* Save orig ptr & n in x9, x10 in case all inputs are NaN or -Inf */
    mov     x9, x0
    mov     x10, x1

    movz    w2, #0xFF80, lsl #16            /* -Inf */
    dup     v0.4s, w2                       /* max0 */
    dup     v1.4s, w2                       /* max1 */
    dup     v2.4s, w2                       /* max2 */
    dup     v3.4s, w2                       /* max3 */

    mov     w3, #0x7FFFFFFF                 /* sentinel: no finite value > -Inf */
    dup     v4.4s, w3                       /* idx0 */
    dup     v5.4s, w3                       /* idx1 */
    dup     v6.4s, w3                       /* idx2 */
    dup     v7.4s, w3                       /* idx3 */

    ASMIE_A64_ADR x4, ASMIE_L(v5_idx_0123)
    ldp     q16, q17, [x4, #0]              /* cur_idx 0..3, 4..7 */
    ldp     q18, q19, [x4, #32]             /* cur_idx 8..11, 12..15 */
    movi    v20.4s, #16                     /* index step +16 */

    lsr     x5, x1, #4                      /* n / 16 blocks */
    and     x6, x1, #15                     /* tail < 16 */

ASMIE_ALIGN_LOOP
ASMIE_L(amx_v16):
    ldp     q24, q25, [x0], #32
    ldp     q26, q27, [x0], #32

    /* Strict fcmgt: NaN -> false, equal -> false (keeps lower index!) */
    fcmgt   v28.4s, v24.4s, v0.4s
    fcmgt   v29.4s, v25.4s, v1.4s
    fcmgt   v30.4s, v26.4s, v2.4s
    fcmgt   v31.4s, v27.4s, v3.4s

    bit     v0.16b, v24.16b, v28.16b
    bit     v4.16b, v16.16b, v28.16b
    bit     v1.16b, v25.16b, v29.16b
    bit     v5.16b, v17.16b, v29.16b
    bit     v2.16b, v26.16b, v30.16b
    bit     v6.16b, v18.16b, v30.16b
    bit     v3.16b, v27.16b, v31.16b
    bit     v7.16b, v19.16b, v31.16b

    add     v16.4s, v16.4s, v20.4s
    add     v17.4s, v17.4s, v20.4s
    add     v18.4s, v18.4s, v20.4s
    add     v19.4s, v19.4s, v20.4s

    subs    x5, x5, #1
    b.ne    ASMIE_L(amx_v16)

    /* Reduce 16 (val, idx) candidates on 128B stack with exact tie-break */
    sub     sp, sp, #128
    stp     q0, q1, [sp, #0]
    stp     q2, q3, [sp, #32]
    stp     q4, q5, [sp, #64]
    stp     q6, q7, [sp, #96]

    fmov    s0, w2                          /* best_val = -Inf */
    mov     w12, #0x7FFFFFFF                /* best_idx = sentinel (preserve x0 tail ptr!) */
    mov     x4, sp
    add     x5, sp, #64
    mov     w7, #16
ASMIE_L(amx_red16):
    ldr     s1, [x4], #4
    ldr     w11, [x5], #4
    cmp     w11, w3
    b.eq    ASMIE_L(amx_red16_n)
    fcmp    s1, s0
    b.gt    ASMIE_L(amx_red16_take)
    b.ne    ASMIE_L(amx_red16_n)
    cmp     w11, w12
    b.ge    ASMIE_L(amx_red16_n)
ASMIE_L(amx_red16_take):
    fmov    s0, s1
    mov     w12, w11
ASMIE_L(amx_red16_n):
    subs    w7, w7, #1
    b.ne    ASMIE_L(amx_red16)
    add     sp, sp, #128

    /* Scan trailing < 16 elements (strictly higher indices -> only '>' wins) */
    sub     x11, x10, x6                    /* start index of tail */
    cbz     x6, ASMIE_L(amx_chk_sent)
ASMIE_L(amx_tail):
    ldr     s1, [x0], #4
    fcmp    s1, s0
    b.le    ASMIE_L(amx_tail_n)             /* LE (Z==1 || N!=V): skips <= and unordered NaN */
    fmov    s0, s1
    mov     w12, w11
ASMIE_L(amx_tail_n):
    add     x11, x11, #1
    subs    x6, x6, #1
    b.ne    ASMIE_L(amx_tail)

ASMIE_L(amx_chk_sent):
    cmp     w12, w3
    b.eq    ASMIE_L(amx_all_bad)
    mov     w0, w12
    ret
ASMIE_L(amx_all_bad):
    /* All elements were NaN or -Inf -> exact scalar fallback matches portable */
    mov     x0, x9
    mov     x1, x10

ASMIE_L(amx_scalar_all):
    mov     w2, #0                          /* best_id = 0 */
    mov     w3, #0                          /* have_any = 0 */
    mov     x4, #0                          /* i = 0 */
    fmov    s0, wzr
ASMIE_L(amx_sc_loop):
    ldr     s1, [x0, x4, lsl #2]
    fcmp    s1, s1
    b.vs    ASMIE_L(amx_sc_next)            /* skip NaN */
    cbz     w3, ASMIE_L(amx_sc_take)
    fcmp    s1, s0
    b.le    ASMIE_L(amx_sc_next)
ASMIE_L(amx_sc_take):
    fmov    s0, s1
    mov     w2, w4
    mov     w3, #1
ASMIE_L(amx_sc_next):
    add     x4, x4, #1
    cmp     x4, x1
    b.lo    ASMIE_L(amx_sc_loop)
    mov     w0, w2
    ret

ASMIE_L(amx_ret0):
    mov     w0, #0
ASMIE_L(amx_ret):
    ret
ASMIE_FUNC_END asmie_argmax_f32_a64_neon

/* ----------------------------------------------------------------------------
 * 3. turboquant_dot_3bit_simd (NEON 2-reg tbl centroid LUT, 0 branches!)
 *    void asmie_turboquant_dot_3bit_a64_neon(float *out, const float *q_rot,
 *                                            const uint8_t *k_packed, uint32_t d)
 *    x0 = out, x1 = q_rot, x2 = k_packed, w3 = d
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_turboquant_dot_3bit_a64_neon
    cbz     x0, ASMIE_L(tq3_ret)
    mov     w3, w3
    cbz     x1, ASMIE_L(tq3_zero)
    cbz     x2, ASMIE_L(tq3_zero)
    cbz     x3, ASMIE_L(tq3_zero)

    /* Read f16 norm at k_packed[0..1], guard !is_pos_finite(norm_eff) */
    ldr     h4, [x2], #2
    fcvt    s4, h4
    fmov    w4, s4
    ubfx    w5, w4, #23, #8
    cmp     w5, #0xFF
    b.eq    ASMIE_L(tq3_zero)
    fcmp    s4, #0.0
    b.le    ASMIE_L(tq3_zero)

    /* sigma = norm_eff / sqrtf((float)d) */
    ucvtf   s5, x3
    fsqrt   s5, s5
    fdiv    s4, s4, s5                      /* s4 = sigma */

    /* Load 8 FP32 centroids into consecutive 2-reg tbl table {v28, v29} */
    ASMIE_A64_ADR x4, ASMIE_L(v5_tq3_centroids)
    ldp     q28, q29, [x4]
    ASMIE_A64_ADR x5, ASMIE_L(v5_tq3_shifts_lo)
    ldp     q24, q25, [x5, #0]              /* v24=[0,-3,-6,-9], v25=[-12,-15,-18,-21] */
    ldp     q26, q27, [x5, #32]             /* v26=0x04040404, v27=[0,1,2,3,...] */
    movi    v30.4s, #7                      /* 3-bit mask */

    movi    v0.4s, #0
    movi    v1.4s, #0
    lsr     x6, x3, #3                      /* d / 8 full 3-byte groups */
    and     x7, x3, #7                      /* tail < 8 */
    mov     x9, x2                          /* bits base for tail */
    cbz     x6, ASMIE_L(tq3_tail_prep)

ASMIE_ALIGN_LOOP
ASMIE_L(tq3_g8):
    /* ASan-safe 3-byte load: ldrh + ldrb (zero OOB read on final group!) */
    ldrh    w10, [x2]
    ldrb    w11, [x2, #2]
    add     x2, x2, #3
    orr     w10, w10, w11, lsl #16          /* w24 */

    dup     v16.4s, w10
    ushl    v17.4s, v16.4s, v24.4s          /* >> 0, 3, 6, 9 */
    ushl    v18.4s, v16.4s, v25.4s          /* >> 12, 15, 18, 21 */
    and     v17.16b, v17.16b, v30.16b       /* c[0..3] in 0..7 */
    and     v18.16b, v18.16b, v30.16b       /* c[4..7] in 0..7 */

    mul     v17.4s, v17.4s, v26.4s          /* byte offsets 4*c replicated x4 */
    mul     v18.4s, v18.4s, v26.4s
    orr     v17.16b, v17.16b, v27.16b       /* +[0,1,2,3] per lane */
    orr     v18.16b, v18.16b, v27.16b

    tbl     v17.16b, {v28.16b, v29.16b}, v17.16b
    tbl     v18.16b, {v28.16b, v29.16b}, v18.16b

    ldp     q2, q3, [x1], #32
    fmla    v0.4s, v2.4s, v17.4s
    fmla    v1.4s, v3.4s, v18.4s

    subs    x6, x6, #1
    b.ne    ASMIE_L(tq3_g8)

ASMIE_L(tq3_tail_prep):
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x7, ASMIE_L(tq3_scale)

    /* Scalar tail for d % 8 != 0 (x4 = &v5_tq3_centroids, x9 = bits base) */
    sub     x10, x3, x7                     /* i = d - tail */
ASMIE_L(tq3_tail_l):
    add     x11, x10, x10, lsl #1           /* bit_pos = i * 3 */
    lsr     x12, x11, #3                    /* byte_idx */
    and     w13, w11, #7                    /* bit_off */
    ldrb    w14, [x9, x12]
    lsr     w14, w14, w13
    cmp     w13, #5
    b.ls    ASMIE_L(tq3_tail_ok)
    add     x12, x12, #1
    ldrb    w15, [x9, x12]
    mov     w16, #8
    sub     w16, w16, w13
    lsl     w15, w15, w16
    orr     w14, w14, w15
ASMIE_L(tq3_tail_ok):
    and     w14, w14, #7
    ldr     s2, [x4, x14, lsl #2]
    ldr     s3, [x1], #4
    fmadd   s0, s3, s2, s0
    add     x10, x10, #1
    subs    x7, x7, #1
    b.ne    ASMIE_L(tq3_tail_l)

ASMIE_L(tq3_scale):
    fmul    s0, s0, s4
    str     s0, [x0]
    ret

ASMIE_L(tq3_zero):
    str     wzr, [x0]
ASMIE_L(tq3_ret):
    ret
ASMIE_FUNC_END asmie_turboquant_dot_3bit_a64_neon

/* ----------------------------------------------------------------------------
 * 4. turboquant_dot_qjl_1bit (8-wide branchless NEON sign-XOR dot product)
 *    void asmie_turboquant_dot_qjl_1bit_a64_neon(float *out, const float *q_s,
 *                                                const uint8_t *z_bits, uint32_t d)
 *    Bit == 1 -> +q_s[i], Bit == 0 -> -q_s[i] (standard QJL sign sketch)
 *    x0 = out, x1 = q_s, x2 = z_bits, w3 = d
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_turboquant_dot_qjl_1bit_a64_neon
    cbz     x0, ASMIE_L(qjl_ret)
    mov     w3, w3
    cbz     x1, ASMIE_L(qjl_zero)
    cbz     x2, ASMIE_L(qjl_zero)
    cbz     x3, ASMIE_L(qjl_zero)

    ASMIE_A64_ADR x4, ASMIE_L(v5_bit_masks_lo)
    ldp     q16, q17, [x4]                  /* {1,2,4,8}, {16,32,64,128} */
    movz    w5, #0x8000, lsl #16
    dup     v18.4s, w5                      /* sign bit 0x80000000 */

    movi    v0.4s, #0
    movi    v1.4s, #0
    lsr     x6, x3, #3                      /* d / 8 bytes */
    and     x7, x3, #7                      /* tail < 8 */
    cbz     x6, ASMIE_L(qjl_tail_prep)

ASMIE_ALIGN_LOOP
ASMIE_L(qjl_b8):
    ldrb    w9, [x2], #1
    dup     v4.4s, w9
    and     v5.16b, v4.16b, v16.16b
    and     v6.16b, v4.16b, v17.16b
    cmeq    v5.4s, v5.4s, #0                /* 0xFFFFFFFF where bit == 0 */
    cmeq    v6.4s, v6.4s, #0
    and     v5.16b, v5.16b, v18.16b         /* 0x80000000 where bit == 0 */
    and     v6.16b, v6.16b, v18.16b
    ldp     q2, q3, [x1], #32
    eor     v2.16b, v2.16b, v5.16b          /* flip sign when bit == 0 */
    eor     v3.16b, v3.16b, v6.16b
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    subs    x6, x6, #1
    b.ne    ASMIE_L(qjl_b8)

ASMIE_L(qjl_tail_prep):
    fadd    v0.4s, v0.4s, v1.4s
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x7, ASMIE_L(qjl_st)

    ldrb    w9, [x2]
ASMIE_L(qjl_t1):
    ldr     s2, [x1], #4
    tst     w9, #1
    fneg    s3, s2
    fcsel   s2, s2, s3, ne
    fadd    s0, s0, s2
    lsr     w9, w9, #1
    subs    x7, x7, #1
    b.ne    ASMIE_L(qjl_t1)

ASMIE_L(qjl_st):
    str     s0, [x0]
    ret

ASMIE_L(qjl_zero):
    str     wzr, [x0]
ASMIE_L(qjl_ret):
    ret
ASMIE_FUNC_END asmie_turboquant_dot_qjl_1bit_a64_neon

/* ----------------------------------------------------------------------------
 * 5. Fused rmsnorm_quant_q8_k (L1-staged 256-elem Q8_K + exact saddlv bsums)
 *    void asmie_rmsnorm_quant_q8_k_a64_neon(void *out_q8k, const float *x,
 *                                           const float *w, size_t n, float eps)
 *    x0 = out_q8k, x1 = x, x2 = w (optional), x3 = n, s0 = eps
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_quant_q8_k_a64_neon
    cbz     x0, ASMIE_L(rq8k_ret)
    cbz     x1, ASMIE_L(rq8k_ret)
    cbz     x3, ASMIE_L(rq8k_ret)

    /* Pass 1: 16-wide sum of squares */
    mov     x4, x1
    mov     x5, x3
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0

    cmp     x5, #16
    b.lo    ASMIE_L(rq8k_ss4)
ASMIE_ALIGN_LOOP
ASMIE_L(rq8k_ss16):
    ldp     q4, q5, [x4], #32
    ldp     q6, q7, [x4], #32
    fmla    v16.4s, v4.4s, v4.4s
    fmla    v17.4s, v5.4s, v5.4s
    fmla    v18.4s, v6.4s, v6.4s
    fmla    v19.4s, v7.4s, v7.4s
    sub     x5, x5, #16
    cmp     x5, #16
    b.hs    ASMIE_L(rq8k_ss16)
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s

ASMIE_L(rq8k_ss4):
    cmp     x5, #4
    b.lo    ASMIE_L(rq8k_ss1)
ASMIE_L(rq8k_ss4l):
    ldr     q4, [x4], #16
    fmla    v16.4s, v4.4s, v4.4s
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(rq8k_ss4l)

ASMIE_L(rq8k_ss1):
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s1, v16.2s
    cbz     x5, ASMIE_L(rq8k_rsqrt)
ASMIE_L(rq8k_ss1l):
    ldr     s4, [x4], #4
    fmadd   s1, s4, s4, s1
    subs    x5, x5, #1
    b.ne    ASMIE_L(rq8k_ss1l)

ASMIE_L(rq8k_rsqrt):
    ucvtf   s2, x3
    fdiv    s1, s1, s2
    fadd    s1, s1, s0
    fmov    s2, wzr
    fcmp    s1, #0.0
    b.le    ASMIE_L(rq8k_inv_ok)
    frsqrte s2, s1
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
ASMIE_L(rq8k_inv_ok):
    dup     v2.4s, v2.s[0]                  /* v2 = inv_rms */

    ASMIE_A64_ADR x4, ASMIE_L(v5_f32_127)
    ldr     s3, [x4]                        /* s3 = 127.0f */
    movi    v29.4s, #127
    mvni    v30.4s, #126                    /* -127 */

    sub     sp, sp, #1024                   /* 256-float L1-hot staging buffer */
    lsr     x4, x3, #8                      /* full 256-elem blocks */
    and     x5, x3, #255                    /* trailing < 256 elems */
    cbz     x4, ASMIE_L(rq8k_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(rq8k_blk):
    /* Normalize 256 floats into [sp] while tracking block absmax */
    mov     x6, sp
    mov     w7, #16                         /* 16 x 16 = 256 floats */
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    cbz     x2, ASMIE_L(rq8k_norm_nw)

ASMIE_ALIGN_LOOP
ASMIE_L(rq8k_norm_w):
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    ldp     q4,  q5,  [x2], #32
    ldp     q6,  q7,  [x2], #32
    fmul    v16.4s, v16.4s, v2.4s
    fmul    v17.4s, v17.4s, v2.4s
    fmul    v18.4s, v18.4s, v2.4s
    fmul    v19.4s, v19.4s, v2.4s
    fmul    v16.4s, v16.4s, v4.4s
    fmul    v17.4s, v17.4s, v5.4s
    fmul    v18.4s, v18.4s, v6.4s
    fmul    v19.4s, v19.4s, v7.4s
    stp     q16, q17, [x6], #32
    stp     q18, q19, [x6], #32
    fabs    v16.4s, v16.4s
    fabs    v17.4s, v17.4s
    fabs    v18.4s, v18.4s
    fabs    v19.4s, v19.4s
    fmaxnm  v24.4s, v24.4s, v16.4s
    fmaxnm  v25.4s, v25.4s, v17.4s
    fmaxnm  v26.4s, v26.4s, v18.4s
    fmaxnm  v27.4s, v27.4s, v19.4s
    subs    w7, w7, #1
    b.ne    ASMIE_L(rq8k_norm_w)
    b       ASMIE_L(rq8k_quant_stage)

ASMIE_ALIGN_LOOP
ASMIE_L(rq8k_norm_nw):
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    fmul    v16.4s, v16.4s, v2.4s
    fmul    v17.4s, v17.4s, v2.4s
    fmul    v18.4s, v18.4s, v2.4s
    fmul    v19.4s, v19.4s, v2.4s
    stp     q16, q17, [x6], #32
    stp     q18, q19, [x6], #32
    fabs    v16.4s, v16.4s
    fabs    v17.4s, v17.4s
    fabs    v18.4s, v18.4s
    fabs    v19.4s, v19.4s
    fmaxnm  v24.4s, v24.4s, v16.4s
    fmaxnm  v25.4s, v25.4s, v17.4s
    fmaxnm  v26.4s, v26.4s, v18.4s
    fmaxnm  v27.4s, v27.4s, v19.4s
    subs    w7, w7, #1
    b.ne    ASMIE_L(rq8k_norm_nw)

ASMIE_L(rq8k_quant_stage):
    fmaxnm  v24.4s, v24.4s, v25.4s
    fmaxnm  v26.4s, v26.4s, v27.4s
    fmaxnm  v24.4s, v24.4s, v26.4s
    fmaxnmv s4, v24.4s                      /* amax */

    fdiv    s5, s4, s3                      /* d = amax / 127.0f */
    str     s5, [x0], #4

    fmov    w6, s4
    ubfx    w7, w6, #23, #8
    cmp     w7, #0xFF
    b.eq    ASMIE_L(rq8k_zid)
    fcmp    s4, #0.0
    b.le    ASMIE_L(rq8k_zid)
    fdiv    s5, s3, s4
    b       ASMIE_L(rq8k_hid)
ASMIE_L(rq8k_zid):
    fmov    s5, wzr
ASMIE_L(rq8k_hid):
    dup     v5.4s, v5.s[0]

    mov     x6, sp                          /* staged floats */
    add     x7, x0, #256                    /* bsums[16] */
    mov     w9, #16
ASMIE_ALIGN_LOOP
ASMIE_L(rq8k_sb):
    ldp     q16, q17, [x6], #32
    ldp     q18, q19, [x6], #32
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
    subs    w9, w9, #1
    b.ne    ASMIE_L(rq8k_sb)

    add     x0, x0, #32                     /* skip bsums[16] */
    subs    x4, x4, #1
    b.ne    ASMIE_L(rq8k_blk)

ASMIE_L(rq8k_tail_chk):
    cbz     x5, ASMIE_L(rq8k_done)
    /* Zero 1024B stage, normalize tail elements, then reuse rq8k_quant_stage */
    mov     x6, sp
    mov     w7, #32
    movi    v0.4s, #0
ASMIE_L(rq8k_tz):
    stp     q0, q0, [x6], #32
    subs    w7, w7, #1
    b.ne    ASMIE_L(rq8k_tz)

    mov     x6, sp
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
ASMIE_L(rq8k_tc):
    ldr     s16, [x1], #4
    fmul    s16, s16, s2
    cbz     x2, ASMIE_L(rq8k_tcnw)
    ldr     s17, [x2], #4
    fmul    s16, s16, s17
ASMIE_L(rq8k_tcnw):
    str     s16, [x6], #4
    fabs    s16, s16
    fmaxnm  s24, s24, s16
    subs    x5, x5, #1
    b.ne    ASMIE_L(rq8k_tc)
    mov     x4, #1
    b       ASMIE_L(rq8k_quant_stage)

ASMIE_L(rq8k_done):
    add     sp, sp, #1024
ASMIE_L(rq8k_ret):
    ret
ASMIE_FUNC_END asmie_rmsnorm_quant_q8_k_a64_neon

/* ----------------------------------------------------------------------------
 * 6. Fused add_rmsnorm_quant_q8_0 (x_inout += res, RMSNorm, Q8_0 quantize)
 *    void asmie_add_rmsnorm_quant_q8_0_a64_neon(float *x_inout, const float *res,
 *                                               void *out_q8, const float *w,
 *                                               size_t n, float eps)
 *    x0 = x_inout, x1 = res (optional), x2 = out_q8, x3 = w (optional),
 *    x4 = n, s0 = eps
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_add_rmsnorm_quant_q8_0_a64_neon
    cbz     x0, ASMIE_L(arq8_ret)
    cbz     x2, ASMIE_L(arq8_ret)
    cbz     x4, ASMIE_L(arq8_ret)

    /* Pass 1: x_inout[i] += res[i] (if res != NULL) AND sum of squares */
    mov     x5, x0
    mov     x6, x1
    mov     x7, x4
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    cbz     x6, ASMIE_L(arq8_noadd_16)

    cmp     x7, #16
    b.lo    ASMIE_L(arq8_add_4)
ASMIE_ALIGN_LOOP
ASMIE_L(arq8_add_16):
    ldp     q4, q5, [x5]
    ldp     q6, q7, [x5, #32]
    ldp     q20, q21, [x6], #32
    ldp     q22, q23, [x6], #32
    fadd    v4.4s, v4.4s, v20.4s
    fadd    v5.4s, v5.4s, v21.4s
    fadd    v6.4s, v6.4s, v22.4s
    fadd    v7.4s, v7.4s, v23.4s
    stp     q4, q5, [x5], #32
    stp     q6, q7, [x5], #32
    fmla    v16.4s, v4.4s, v4.4s
    fmla    v17.4s, v5.4s, v5.4s
    fmla    v18.4s, v6.4s, v6.4s
    fmla    v19.4s, v7.4s, v7.4s
    sub     x7, x7, #16
    cmp     x7, #16
    b.hs    ASMIE_L(arq8_add_16)
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s

ASMIE_L(arq8_add_4):
    cmp     x7, #4
    b.lo    ASMIE_L(arq8_add_1)
ASMIE_L(arq8_add_4l):
    ldr     q4, [x5]
    ldr     q20, [x6], #16
    fadd    v4.4s, v4.4s, v20.4s
    str     q4, [x5], #16
    fmla    v16.4s, v4.4s, v4.4s
    sub     x7, x7, #4
    cmp     x7, #4
    b.hs    ASMIE_L(arq8_add_4l)

ASMIE_L(arq8_add_1):
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s1, v16.2s
    cbz     x7, ASMIE_L(arq8_rsqrt)
ASMIE_L(arq8_add_1l):
    ldr     s4, [x5]
    ldr     s20, [x6], #4
    fadd    s4, s4, s20
    str     s4, [x5], #4
    fmadd   s1, s4, s4, s1
    subs    x7, x7, #1
    b.ne    ASMIE_L(arq8_add_1l)
    b       ASMIE_L(arq8_rsqrt)

ASMIE_L(arq8_noadd_16):
    cmp     x7, #16
    b.lo    ASMIE_L(arq8_na_4)
ASMIE_ALIGN_LOOP
ASMIE_L(arq8_na_16l):
    ldp     q4, q5, [x5], #32
    ldp     q6, q7, [x5], #32
    fmla    v16.4s, v4.4s, v4.4s
    fmla    v17.4s, v5.4s, v5.4s
    fmla    v18.4s, v6.4s, v6.4s
    fmla    v19.4s, v7.4s, v7.4s
    sub     x7, x7, #16
    cmp     x7, #16
    b.hs    ASMIE_L(arq8_na_16l)
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s
ASMIE_L(arq8_na_4):
    cmp     x7, #4
    b.lo    ASMIE_L(arq8_na_1)
ASMIE_L(arq8_na_4l):
    ldr     q4, [x5], #16
    fmla    v16.4s, v4.4s, v4.4s
    sub     x7, x7, #4
    cmp     x7, #4
    b.hs    ASMIE_L(arq8_na_4l)
ASMIE_L(arq8_na_1):
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s1, v16.2s
    cbz     x7, ASMIE_L(arq8_rsqrt)
ASMIE_L(arq8_na_1l):
    ldr     s4, [x5], #4
    fmadd   s1, s4, s4, s1
    subs    x7, x7, #1
    b.ne    ASMIE_L(arq8_na_1l)

ASMIE_L(arq8_rsqrt):
    ucvtf   s2, x4
    fdiv    s1, s1, s2
    fadd    s1, s1, s0
    fmov    s2, wzr
    fcmp    s1, #0.0
    b.le    ASMIE_L(arq8_inv_ok)
    frsqrte s2, s1
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
    fmul    s3, s2, s2
    frsqrts s3, s1, s3
    fmul    s2, s2, s3
ASMIE_L(arq8_inv_ok):
    dup     v2.4s, v2.s[0]

    ASMIE_A64_ADR x7, ASMIE_L(v5_f32_127)
    ldr     s3, [x7]
    movi    v29.4s, #127
    mvni    v30.4s, #126

    lsr     x6, x4, #5                      /* full 32-elem blocks */
    and     x9, x4, #31                     /* trailing < 32 elems */
    cbz     x6, ASMIE_L(arq8_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(arq8_blk):
    ldp     q16, q17, [x0], #32
    ldp     q18, q19, [x0], #32
    ldp     q20, q21, [x0], #32
    ldp     q22, q23, [x0], #32

    fmul    v16.4s, v16.4s, v2.4s
    fmul    v17.4s, v17.4s, v2.4s
    fmul    v18.4s, v18.4s, v2.4s
    fmul    v19.4s, v19.4s, v2.4s
    fmul    v20.4s, v20.4s, v2.4s
    fmul    v21.4s, v21.4s, v2.4s
    fmul    v22.4s, v22.4s, v2.4s
    fmul    v23.4s, v23.4s, v2.4s

    cbz     x3, ASMIE_L(arq8_qregs)
    ldp     q4, q5, [x3], #32
    ldp     q6, q7, [x3], #32
    fmul    v16.4s, v16.4s, v4.4s
    fmul    v17.4s, v17.4s, v5.4s
    fmul    v18.4s, v18.4s, v6.4s
    fmul    v19.4s, v19.4s, v7.4s
    ldp     q4, q5, [x3], #32
    ldp     q6, q7, [x3], #32
    fmul    v20.4s, v20.4s, v4.4s
    fmul    v21.4s, v21.4s, v5.4s
    fmul    v22.4s, v22.4s, v6.4s
    fmul    v23.4s, v23.4s, v7.4s

ASMIE_L(arq8_qregs):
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
    str     h5, [x2], #2

    fmov    s5, wzr
    fcmp    s4, #0.0
    b.le    ASMIE_L(arq8_zid)
    fdiv    s5, s3, s4
ASMIE_L(arq8_zid):
    dup     v5.4s, v5.s[0]

    fmul    v16.4s, v16.4s, v5.4s
    fmul    v17.4s, v17.4s, v5.4s
    fmul    v18.4s, v18.4s, v5.4s
    fmul    v19.4s, v19.4s, v5.4s
    fmul    v20.4s, v20.4s, v5.4s
    fmul    v21.4s, v21.4s, v5.4s
    fmul    v22.4s, v22.4s, v5.4s
    fmul    v23.4s, v23.4s, v5.4s

    fcvtas  v16.4s, v16.4s
    fcvtas  v17.4s, v17.4s
    fcvtas  v18.4s, v18.4s
    fcvtas  v19.4s, v19.4s
    fcvtas  v20.4s, v20.4s
    fcvtas  v21.4s, v21.4s
    fcvtas  v22.4s, v22.4s
    fcvtas  v23.4s, v23.4s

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

    stp     q16, q20, [x2], #32
    subs    x6, x6, #1
    b.ne    ASMIE_L(arq8_blk)

ASMIE_L(arq8_tail_chk):
    cbz     x9, ASMIE_L(arq8_ret)
    sub     sp, sp, #128
    movi    v0.4s, #0
    stp     q0, q0, [sp, #0]
    stp     q0, q0, [sp, #32]
    stp     q0, q0, [sp, #64]
    stp     q0, q0, [sp, #96]
    mov     x10, sp
ASMIE_L(arq8_tcp):
    ldr     s4, [x0], #4
    fmul    s4, s4, s2
    cbz     x3, ASMIE_L(arq8_tcnw)
    ldr     s5, [x3], #4
    fmul    s4, s4, s5
ASMIE_L(arq8_tcnw):
    str     s4, [x10], #4
    subs    x9, x9, #1
    b.ne    ASMIE_L(arq8_tcp)
    ldp     q16, q17, [sp, #0]
    ldp     q18, q19, [sp, #32]
    ldp     q20, q21, [sp, #64]
    ldp     q22, q23, [sp, #96]
    add     sp, sp, #128
    mov     x6, #1
    mov     x9, #0
    b       ASMIE_L(arq8_qregs)

ASMIE_L(arq8_ret):
    ret
ASMIE_FUNC_END asmie_add_rmsnorm_quant_q8_0_a64_neon

/* ----------------------------------------------------------------------------
 * 7. Fused add_rmsnorm_quant_q8_k (x_inout += res, RMSNorm, Q8_K quantize)
 *    void asmie_add_rmsnorm_quant_q8_k_a64_neon(float *x_inout, const float *res,
 *                                               void *out_q8k, const float *w,
 *                                               size_t n, float eps)
 *    x0 = x_inout, x1 = res (optional), x2 = out_q8k, x3 = w (optional),
 *    x4 = n, s0 = eps
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_add_rmsnorm_quant_q8_k_a64_neon
    cbz     x0, ASMIE_L(arq8k_ret)
    cbz     x2, ASMIE_L(arq8k_ret)
    cbz     x4, ASMIE_L(arq8k_ret)

    /* Pass 1: fused x_inout += res + sum_sq */
    mov     x5, x0
    mov     x6, x1
    mov     x7, x4
    movi    v16.4s, #0
    movi    v17.4s, #0
    movi    v18.4s, #0
    movi    v19.4s, #0
    cbz     x6, ASMIE_L(arq8k_na_16)

    cmp     x7, #16
    b.lo    ASMIE_L(arq8k_add_4)
ASMIE_ALIGN_LOOP
ASMIE_L(arq8k_add_16):
    ldp     q4, q5, [x5]
    ldp     q6, q7, [x5, #32]
    ldp     q20, q21, [x6], #32
    ldp     q22, q23, [x6], #32
    fadd    v4.4s, v4.4s, v20.4s
    fadd    v5.4s, v5.4s, v21.4s
    fadd    v6.4s, v6.4s, v22.4s
    fadd    v7.4s, v7.4s, v23.4s
    stp     q4, q5, [x5], #32
    stp     q6, q7, [x5], #32
    fmla    v16.4s, v4.4s, v4.4s
    fmla    v17.4s, v5.4s, v5.4s
    fmla    v18.4s, v6.4s, v6.4s
    fmla    v19.4s, v7.4s, v7.4s
    sub     x7, x7, #16
    cmp     x7, #16
    b.hs    ASMIE_L(arq8k_add_16)
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s

ASMIE_L(arq8k_add_4):
    cmp     x7, #4
    b.lo    ASMIE_L(arq8k_add_1)
ASMIE_L(arq8k_add_4l):
    ldr     q4, [x5]
    ldr     q20, [x6], #16
    fadd    v4.4s, v4.4s, v20.4s
    str     q4, [x5], #16
    fmla    v16.4s, v4.4s, v4.4s
    sub     x7, x7, #4
    cmp     x7, #4
    b.hs    ASMIE_L(arq8k_add_4l)

ASMIE_L(arq8k_add_1):
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s1, v16.2s
    cbz     x7, ASMIE_L(arq8k_rsqrt)
ASMIE_L(arq8k_add_1l):
    ldr     s4, [x5]
    ldr     s20, [x6], #4
    fadd    s4, s4, s20
    str     s4, [x5], #4
    fmadd   s1, s4, s4, s1
    subs    x7, x7, #1
    b.ne    ASMIE_L(arq8k_add_1l)
    b       ASMIE_L(arq8k_rsqrt)

ASMIE_L(arq8k_na_16):
    cmp     x7, #16
    b.lo    ASMIE_L(arq8k_na_4)
ASMIE_ALIGN_LOOP
ASMIE_L(arq8k_na_16l):
    ldp     q4, q5, [x5], #32
    ldp     q6, q7, [x5], #32
    fmla    v16.4s, v4.4s, v4.4s
    fmla    v17.4s, v5.4s, v5.4s
    fmla    v18.4s, v6.4s, v6.4s
    fmla    v19.4s, v7.4s, v7.4s
    sub     x7, x7, #16
    cmp     x7, #16
    b.hs    ASMIE_L(arq8k_na_16l)
    fadd    v16.4s, v16.4s, v17.4s
    fadd    v18.4s, v18.4s, v19.4s
    fadd    v16.4s, v16.4s, v18.4s
ASMIE_L(arq8k_na_4):
    cmp     x7, #4
    b.lo    ASMIE_L(arq8k_na_1)
ASMIE_L(arq8k_na_4l):
    ldr     q4, [x5], #16
    fmla    v16.4s, v4.4s, v4.4s
    sub     x7, x7, #4
    cmp     x7, #4
    b.hs    ASMIE_L(arq8k_na_4l)
ASMIE_L(arq8k_na_1):
    faddp   v16.4s, v16.4s, v16.4s
    faddp   s1, v16.2s
    cbz     x7, ASMIE_L(arq8k_rsqrt)
ASMIE_L(arq8k_na_1l):
    ldr     s4, [x5], #4
    fmadd   s1, s4, s4, s1
    subs    x7, x7, #1
    b.ne    ASMIE_L(arq8k_na_1l)

ASMIE_L(arq8k_rsqrt):
    /* Rearrange args to match rmsnorm_quant_q8_k Pass 2:
     * x0=out_q8k, x1=x_inout, x2=w, x3=n, s1=ss, s0=eps -> reuse Pass 2! */
    mov     x5, x0                          /* x_inout */
    mov     x0, x2                          /* out_q8k */
    mov     x1, x5                          /* x */
    mov     x2, x3                          /* w */
    mov     x3, x4                          /* n */
    b       ASMIE_L(rq8k_rsqrt)

ASMIE_L(arq8k_ret):
    ret
ASMIE_FUNC_END asmie_add_rmsnorm_quant_q8_k_a64_neon

/* ----------------------------------------------------------------------------
 * 8. Online-Tiled NEON FlashAttention for Q8_0 KV Cache (B_c = 16)
 *    void asmie_flash_attn_q8_0_head_f32_a64_neon(float *out, const float *q,
 *                                                 const asmie_attn_params_t *p)
 *    Exact FP32 Q dot dequant(K_q8_0) & weighted V_q8_0 AXPY (<= 1e-5 vs C!).
 *    Supports StreamingLLM sink-ring, Gemma-2 softcap, MLA, out==q aliasing,
 *    and arbitrary head_dim (including head_dim % 32 != 0).
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_flash_attn_q8_0_head_f32_a64_neon
    cbz     x0, ASMIE_L(faq8_early)
    cbz     x1, ASMIE_L(faq8_early)
    cbz     x2, ASMIE_L(faq8_early)

    ASMIE_A64_PROLOGUE 5, 4, 0, 224
    str     x0, [sp, #208]                  /* orig_out */
    str     x2, [sp, #216]                  /* p */
    mov     x20, x1                         /* q */

    ldr     w23, [x2, #ASMIE_OFF_ATTN_HEAD_DIM]
    ldr     w24, [x2, #ASMIE_OFF_ATTN_V_HEAD_DIM]
    cbnz    w24, ASMIE_L(faq8_vhd_ok)
    mov     w24, w23
ASMIE_L(faq8_vhd_ok):
    cbz     x23, ASMIE_L(faq8_epi)
    cbz     x24, ASMIE_L(faq8_epi)

    ldr     x21, [x2, #ASMIE_OFF_ATTN_K_CACHE]
    ldr     x22, [x2, #ASMIE_OFF_ATTN_V_CACHE]
    ldr     x9,  [x2, #ASMIE_OFF_ATTN_SCRATCH]
    ldr     w25, [x2, #ASMIE_OFF_ATTN_KV_LEN]

    mov     x19, x0
    cmp     x0, x1
    b.ne    ASMIE_L(faq8_zo)
    cbz     x9, ASMIE_L(faq8_zo)
    mov     x19, x9

ASMIE_L(faq8_zo):
    mov     x4, x19
    mov     x5, x24
    movi    v0.4s, #0
    cmp     x5, #4
    b.lo    ASMIE_L(faq8_zo1)
ASMIE_L(faq8_zo4):
    str     q0, [x4], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(faq8_zo4)
ASMIE_L(faq8_zo1):
    cbz     x5, ASMIE_L(faq8_chk_e)
ASMIE_L(faq8_zo1l):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(faq8_zo1l)

ASMIE_L(faq8_chk_e):
    cbz     x25, ASMIE_L(faq8_empty)
    cbz     x21, ASMIE_L(faq8_empty)
    cbz     x22, ASMIE_L(faq8_empty)
    b       ASMIE_L(faq8_setup)

ASMIE_L(faq8_empty):
    ldr     x4, [sp, #208]
    cmp     x4, x19
    b.eq    ASMIE_L(faq8_epi)
    mov     x5, x24
ASMIE_L(faq8_eo):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(faq8_eo)
    b       ASMIE_L(faq8_epi)

ASMIE_L(faq8_setup):
    /* k_stride & v_stride: explicit kv_stride_bytes or ceil(dim/32) * 34 */
    ldr     w4, [x2, #ASMIE_OFF_ATTN_KV_STRIDE_BYTES]
    cbz     w4, ASMIE_L(faq8_def_st)
    mov     x5, x4
    mov     x6, x4
    b       ASMIE_L(faq8_st_ok)
ASMIE_L(faq8_def_st):
    add     x5, x23, #31
    lsr     x5, x5, #5
    mov     x7, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x5, x5, x7
    add     x6, x24, #31
    lsr     x6, x6, #5
    mul     x6, x6, x7
ASMIE_L(faq8_st_ok):
    str     x5, [sp, #192]
    str     x6, [sp, #200]

    V5_LOAD_EXPF_CONSTS x4                  /* v20..v31 permanent (s30 = 1.0f) */

    ldr     s8, [x2, #ASMIE_OFF_ATTN_SCALE]
    fcmp    s8, #0.0
    b.ne    ASMIE_L(faq8_sc_ok)
    ucvtf   s0, x23
    fsqrt   s0, s0
    fdiv    s8, s30, s0
ASMIE_L(faq8_sc_ok):
    ldr     s9, [x2, #ASMIE_OFF_ATTN_SOFTCAP]
    fmov    s10, wzr
    fcmp    s9, #0.0
    b.le    ASMIE_L(faq8_ncap)
    fdiv    s10, s30, s9
ASMIE_L(faq8_ncap):
    fmov    s11, wzr                        /* m_run */
    fmov    s12, wzr                        /* l_run */
    mov     x26, #0                         /* t0 */

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_tile):
    sub     x13, x25, x26
    cmp     x13, #16
    b.ls    ASMIE_L(faq8_tn_ok)
    mov     x13, #16
ASMIE_L(faq8_tn_ok):
    ldr     x2, [sp, #216]
    ldr     w9,  [x2, #ASMIE_OFF_ATTN_SINK_LEN]
    ldr     w10, [x2, #ASMIE_OFF_ATTN_RING_START]
    ldr     w11, [x2, #ASMIE_OFF_ATTN_RING_CAP]
    ldr     x12, [sp, #192]                 /* k_stride */

    mov     x14, #0                         /* j = 0 */
    fmov    s13, wzr                        /* m_tile */

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_sc_j):
    add     w4, w26, w14
    cbz     w11, ASMIE_L(faq8_plin)
    cmp     w4, w9
    b.lo    ASMIE_L(faq8_plin)
    sub     w5, w4, w9
    add     w5, w5, w10
    udiv    w6, w5, w11
    msub    w5, w6, w11, w5
    add     w4, w9, w5
ASMIE_L(faq8_plin):
    add     x5, sp, #64
    str     w4, [x5, x14, lsl #2]

    mov     w6, w4
    madd    x7, x6, x12, x21                /* k_ptr */
    mov     x3, x20                         /* q ptr */
    lsr     x8, x23, #5                     /* full 32-elem Q8_0 blocks */
    and     x15, x23, #31                   /* tail < 32 */
    movi    v0.4s, #0                       /* acc */
    cbz     x8, ASMIE_L(faq8_dot_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_dot_b32):
    ldr     h1, [x7], #2
    fcvt    s1, h1                          /* dk */
    ldp     q16, q17, [x7], #32             /* 32 signed int8 */

    sxtl    v18.8h, v16.8b
    sxtl2   v19.8h, v16.16b
    sxtl    v2.4s,  v18.4h
    sxtl2   v3.4s,  v18.8h
    sxtl    v16.4s, v19.4h
    sxtl2   v19.4s, v19.8h
    scvtf   v2.4s,  v2.4s
    scvtf   v3.4s,  v3.4s
    scvtf   v16.4s, v16.4s
    scvtf   v19.4s, v19.4s
    ldp     q4, q5, [x3], #32
    ldp     q6, q7, [x3], #32
    fmul    v2.4s,  v2.4s,  v4.4s
    fmla    v2.4s,  v3.4s,  v5.4s
    fmla    v2.4s,  v16.4s, v6.4s
    fmla    v2.4s,  v19.4s, v7.4s

    sxtl    v18.8h, v17.8b
    sxtl2   v19.8h, v17.16b
    sxtl    v3.4s,  v18.4h
    sxtl2   v16.4s, v18.8h
    sxtl    v17.4s, v19.4h
    sxtl2   v19.4s, v19.8h
    scvtf   v3.4s,  v3.4s
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v19.4s, v19.4s
    ldp     q4, q5, [x3], #32
    ldp     q6, q7, [x3], #32
    fmla    v2.4s,  v3.4s,  v4.4s
    fmla    v2.4s,  v16.4s, v5.4s
    fmla    v2.4s,  v17.4s, v6.4s
    fmla    v2.4s,  v19.4s, v7.4s

    fmla    v0.4s,  v2.4s,  v1.s[0]
    subs    x8, x8, #1
    b.ne    ASMIE_L(faq8_dot_b32)

ASMIE_L(faq8_dot_tail):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x15, ASMIE_L(faq8_dot_ok)
    ldr     h1, [x7], #2
    fcvt    s1, h1
    fmov    s2, wzr
ASMIE_L(faq8_dt_l):
    ldrsb   w5, [x7], #1
    scvtf   s3, w5
    ldr     s4, [x3], #4
    fmadd   s2, s4, s3, s2
    subs    x15, x15, #1
    b.ne    ASMIE_L(faq8_dt_l)
    fmadd   s0, s2, s1, s0

ASMIE_L(faq8_dot_ok):
    fmul    s0, s0, s8
    fcmp    s9, #0.0
    b.le    ASMIE_L(faq8_st_sc)
    fmul    s0, s0, s10
    fcmp    s0, s0
    b.vs    ASMIE_L(faq8_cap_m)
    fabs    s1, s0
    ASMIE_A64_ADR x15, ASMIE_L(v5_tanh_consts)
    ldr     s2, [x15, #0]
    fcmp    s1, s2
    b.gt    ASMIE_L(faq8_tsat)
    ldr     s2, [x15, #4]
    fcmp    s1, s2
    b.lt    ASMIE_L(faq8_tsm)
    fadd    s2, s1, s1
    fneg    s2, s2
    dup     v2.4s, v2.s[0]
    V5_NEON_EXPF_4S v3, v2, v4, v5, v6
    fsub    s4, s30, s3
    fadd    s5, s30, s3
    fdiv    s1, s4, s5
    b       ASMIE_L(faq8_tsgn)
ASMIE_L(faq8_tsm):
    fmul    s2, s1, s1
    ldr     s3, [x15, #8]
    ldr     s4, [x15, #12]
    fmsub   s3, s2, s4, s3
    fmsub   s2, s2, s3, s30
    fmul    s1, s1, s2
    b       ASMIE_L(faq8_tsgn)
ASMIE_L(faq8_tsat):
    fmov    s1, s30
ASMIE_L(faq8_tsgn):
    fcmp    s0, #0.0
    fneg    s2, s1
    fcsel   s0, s2, s1, mi
ASMIE_L(faq8_cap_m):
    fmul    s0, s0, s9

ASMIE_L(faq8_st_sc):
    str     s0, [sp, x14, lsl #2]
    cbnz    x14, ASMIE_L(faq8_umt)
    fmov    s13, s0
    b       ASMIE_L(faq8_nj)
ASMIE_L(faq8_umt):
    fcmp    s0, s13
    fcsel   s13, s0, s13, gt
ASMIE_L(faq8_nj):
    add     x14, x14, #1
    cmp     x14, x13
    b.lo    ASMIE_L(faq8_sc_j)

    /* Online softmax rescale */
    cbnz    x26, ASMIE_L(faq8_crsc)
    fmov    s14, s13
    b       ASMIE_L(faq8_ew)
ASMIE_L(faq8_crsc):
    fcmp    s13, s11
    fcsel   s14, s13, s11, gt
    fcmp    s14, s11
    b.le    ASMIE_L(faq8_ew)
    fsub    s0, s11, s14
    dup     v0.4s, v0.s[0]
    V5_NEON_EXPF_4S v1, v0, v2, v3, v4
    fmul    s12, s12, s1
    dup     v1.4s, v1.s[0]
    mov     x4, x19
    mov     x5, x24
    cmp     x5, #4
    b.lo    ASMIE_L(faq8_r1)
ASMIE_L(faq8_r4):
    ldr     q2, [x4]
    fmul    v2.4s, v2.4s, v1.4s
    str     q2, [x4], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(faq8_r4)
ASMIE_L(faq8_r1):
    cbz     x5, ASMIE_L(faq8_ew)
ASMIE_L(faq8_r1l):
    ldr     s2, [x4]
    fmul    s2, s2, s1
    str     s2, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(faq8_r1l)

ASMIE_L(faq8_ew):
    mov     x4, x13
ASMIE_L(faq8_pad):
    cmp     x4, #16
    b.hs    ASMIE_L(faq8_ve)
    str     s14, [sp, x4, lsl #2]
    add     x4, x4, #1
    b       ASMIE_L(faq8_pad)
ASMIE_L(faq8_ve):
    dup     v0.4s, v14.s[0]
    mov     x4, #0
    add     x5, sp, #128
ASMIE_L(faq8_ve4):
    ldr     q1, [sp, x4]
    fcmeq   v2.4s, v1.4s, v0.4s
    fsub    v1.4s, v1.4s, v0.4s
    bic     v1.16b, v1.16b, v2.16b
    V5_NEON_EXPF_4S v3, v1, v4, v5, v6
    str     q3, [x5, x4]
    add     x4, x4, #16
    cmp     x4, #64
    b.lo    ASMIE_L(faq8_ve4)

    /* AXPY V_q8_0 (32-wide NEON blocks + <32 tail) */
    ldr     x12, [sp, #200]                 /* v_stride */
    mov     x14, #0
ASMIE_ALIGN_LOOP
ASMIE_L(faq8_ax_j):
    add     x5, sp, #128
    ldr     s0, [x5, x14, lsl #2]
    fadd    s12, s12, s0
    add     x5, sp, #64
    ldr     w6, [x5, x14, lsl #2]
    madd    x7, x6, x12, x22                /* v_ptr */
    mov     x3, x19                         /* o_acc */
    lsr     x8, x24, #5
    and     x15, x24, #31
    cbz     x8, ASMIE_L(faq8_ax_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_ax_b32):
    ldr     h1, [x7], #2
    fcvt    s1, h1
    fmul    s1, s1, s0                      /* wv = w * dv */
    ldp     q16, q17, [x7], #32

    sxtl    v18.8h, v16.8b
    sxtl2   v19.8h, v16.16b
    sxtl    v2.4s,  v18.4h
    sxtl2   v3.4s,  v18.8h
    sxtl    v16.4s, v19.4h
    sxtl2   v19.4s, v19.8h
    scvtf   v2.4s,  v2.4s
    scvtf   v3.4s,  v3.4s
    scvtf   v16.4s, v16.4s
    scvtf   v19.4s, v19.4s
    ldp     q4, q5, [x3]
    ldp     q6, q7, [x3, #32]
    fmla    v4.4s, v2.4s,  v1.s[0]
    fmla    v5.4s, v3.4s,  v1.s[0]
    fmla    v6.4s, v16.4s, v1.s[0]
    fmla    v7.4s, v19.4s, v1.s[0]
    stp     q4, q5, [x3], #32
    stp     q6, q7, [x3], #32

    sxtl    v18.8h, v17.8b
    sxtl2   v19.8h, v17.16b
    sxtl    v2.4s,  v18.4h
    sxtl2   v3.4s,  v18.8h
    sxtl    v16.4s, v19.4h
    sxtl2   v19.4s, v19.8h
    scvtf   v2.4s,  v2.4s
    scvtf   v3.4s,  v3.4s
    scvtf   v16.4s, v16.4s
    scvtf   v19.4s, v19.4s
    ldp     q4, q5, [x3]
    ldp     q6, q7, [x3, #32]
    fmla    v4.4s, v2.4s,  v1.s[0]
    fmla    v5.4s, v3.4s,  v1.s[0]
    fmla    v6.4s, v16.4s, v1.s[0]
    fmla    v7.4s, v19.4s, v1.s[0]
    stp     q4, q5, [x3], #32
    stp     q6, q7, [x3], #32

    subs    x8, x8, #1
    b.ne    ASMIE_L(faq8_ax_b32)

ASMIE_L(faq8_ax_tail):
    cbz     x15, ASMIE_L(faq8_ax_n)
    ldr     h1, [x7], #2
    fcvt    s1, h1
    fmul    s1, s1, s0
ASMIE_L(faq8_axt_l):
    ldrsb   w5, [x7], #1
    scvtf   s2, w5
    ldr     s3, [x3]
    fmadd   s3, s2, s1, s3
    str     s3, [x3], #4
    subs    x15, x15, #1
    b.ne    ASMIE_L(faq8_axt_l)

ASMIE_L(faq8_ax_n):
    add     x14, x14, #1
    cmp     x14, x13
    b.lo    ASMIE_L(faq8_ax_j)

    fmov    s11, s14
    add     x26, x26, #16
    cmp     x26, x25
    b.lo    ASMIE_L(faq8_tile)

    /* Final deferred normalization */
    fmov    s0, wzr
    fcmp    s12, #0.0
    b.le    ASMIE_L(faq8_na)
    fdiv    s0, s30, s12
ASMIE_L(faq8_na):
    dup     v0.4s, v0.s[0]
    ldr     x0, [sp, #208]
    mov     x4, x19
    mov     x5, x24
    cmp     x5, #4
    b.lo    ASMIE_L(faq8_n1)
ASMIE_L(faq8_n4):
    ldr     q2, [x4], #16
    fmul    v2.4s, v2.4s, v0.4s
    str     q2, [x0], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(faq8_n4)
ASMIE_L(faq8_n1):
    cbz     x5, ASMIE_L(faq8_epi)
ASMIE_L(faq8_n1l):
    ldr     s2, [x4], #4
    fmul    s2, s2, s0
    str     s2, [x0], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(faq8_n1l)

ASMIE_L(faq8_epi):
    ASMIE_A64_EPILOGUE 5, 4, 0, 224
ASMIE_L(faq8_early):
    ret
ASMIE_FUNC_END asmie_flash_attn_q8_0_head_f32_a64_neon

/* ----------------------------------------------------------------------------
 * 9. Online-Tiled NEON FlashAttention for Q4_0 KV Cache (B_c = 16)
 *    void asmie_flash_attn_q4_0_head_f32_a64_neon(float *out, const float *q,
 *                                                 const asmie_attn_params_t *p)
 *    Vectorized 32-wide nibble unpack + exact FP32 Q dot & V AXPY (<= 1e-5 vs C!)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_flash_attn_q4_0_head_f32_a64_neon
    cbz     x0, ASMIE_L(faq4_early)
    cbz     x1, ASMIE_L(faq4_early)
    cbz     x2, ASMIE_L(faq4_early)

    ASMIE_A64_PROLOGUE 5, 4, 0, 224
    str     x0, [sp, #208]
    str     x2, [sp, #216]
    mov     x20, x1

    ldr     w23, [x2, #ASMIE_OFF_ATTN_HEAD_DIM]
    ldr     w24, [x2, #ASMIE_OFF_ATTN_V_HEAD_DIM]
    cbnz    w24, ASMIE_L(faq4_vhd_ok)
    mov     w24, w23
ASMIE_L(faq4_vhd_ok):
    cbz     x23, ASMIE_L(faq4_epi)
    cbz     x24, ASMIE_L(faq4_epi)

    ldr     x21, [x2, #ASMIE_OFF_ATTN_K_CACHE]
    ldr     x22, [x2, #ASMIE_OFF_ATTN_V_CACHE]
    ldr     x9,  [x2, #ASMIE_OFF_ATTN_SCRATCH]
    ldr     w25, [x2, #ASMIE_OFF_ATTN_KV_LEN]

    mov     x19, x0
    cmp     x0, x1
    b.ne    ASMIE_L(faq4_zo)
    cbz     x9, ASMIE_L(faq4_zo)
    mov     x19, x9

ASMIE_L(faq4_zo):
    mov     x4, x19
    mov     x5, x24
    movi    v0.4s, #0
    cmp     x5, #4
    b.lo    ASMIE_L(faq4_zo1)
ASMIE_L(faq4_zo4):
    str     q0, [x4], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(faq4_zo4)
ASMIE_L(faq4_zo1):
    cbz     x5, ASMIE_L(faq4_chk_e)
ASMIE_L(faq4_zo1l):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(faq4_zo1l)

ASMIE_L(faq4_chk_e):
    cbz     x25, ASMIE_L(faq4_empty)
    cbz     x21, ASMIE_L(faq4_empty)
    cbz     x22, ASMIE_L(faq4_empty)
    b       ASMIE_L(faq4_setup)

ASMIE_L(faq4_empty):
    ldr     x4, [sp, #208]
    cmp     x4, x19
    b.eq    ASMIE_L(faq4_epi)
    mov     x5, x24
ASMIE_L(faq4_eo):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(faq4_eo)
    b       ASMIE_L(faq4_epi)

ASMIE_L(faq4_setup):
    ldr     w4, [x2, #ASMIE_OFF_ATTN_KV_STRIDE_BYTES]
    cbz     w4, ASMIE_L(faq4_def_st)
    mov     x5, x4
    mov     x6, x4
    b       ASMIE_L(faq4_st_ok)
ASMIE_L(faq4_def_st):
    add     x5, x23, #31
    lsr     x5, x5, #5
    mov     x7, #ASMIE_SIZEOF_BLOCK_Q4_0
    mul     x5, x5, x7
    add     x6, x24, #31
    lsr     x6, x6, #5
    mul     x6, x6, x7
ASMIE_L(faq4_st_ok):
    str     x5, [sp, #192]
    str     x6, [sp, #200]

    V5_LOAD_EXPF_CONSTS x4                  /* v20..v31 permanent (s30 = 1.0f) */

    ldr     s8, [x2, #ASMIE_OFF_ATTN_SCALE]
    fcmp    s8, #0.0
    b.ne    ASMIE_L(faq4_sc_ok)
    ucvtf   s0, x23
    fsqrt   s0, s0
    fdiv    s8, s30, s0
ASMIE_L(faq4_sc_ok):
    ldr     s9, [x2, #ASMIE_OFF_ATTN_SOFTCAP]
    fmov    s10, wzr
    fcmp    s9, #0.0
    b.le    ASMIE_L(faq4_ncap)
    fdiv    s10, s30, s9
ASMIE_L(faq4_ncap):
    fmov    s11, wzr
    fmov    s12, wzr
    mov     x26, #0

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_tile):
    sub     x13, x25, x26
    cmp     x13, #16
    b.ls    ASMIE_L(faq4_tn_ok)
    mov     x13, #16
ASMIE_L(faq4_tn_ok):
    ldr     x2, [sp, #216]
    ldr     w9,  [x2, #ASMIE_OFF_ATTN_SINK_LEN]
    ldr     w10, [x2, #ASMIE_OFF_ATTN_RING_START]
    ldr     w11, [x2, #ASMIE_OFF_ATTN_RING_CAP]
    ldr     x12, [sp, #192]

    mov     x14, #0
    fmov    s13, wzr

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_sc_j):
    add     w4, w26, w14
    cbz     w11, ASMIE_L(faq4_plin)
    cmp     w4, w9
    b.lo    ASMIE_L(faq4_plin)
    sub     w5, w4, w9
    add     w5, w5, w10
    udiv    w6, w5, w11
    msub    w5, w6, w11, w5
    add     w4, w9, w5
ASMIE_L(faq4_plin):
    add     x5, sp, #64
    str     w4, [x5, x14, lsl #2]

    mov     w6, w4
    madd    x7, x6, x12, x21
    mov     x3, x20
    lsr     x8, x23, #5
    and     x15, x23, #31
    movi    v0.4s, #0
    cbz     x8, ASMIE_L(faq4_dot_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_dot_b32):
    ldr     h1, [x7], #2
    fcvt    s1, h1
    ldr     q16, [x7], #16
    movi    v18.16b, #0x0f
    movi    v19.16b, #8
    and     v17.16b, v16.16b, v18.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v19.16b       /* lo 16 signed int8 [-8..+7] */
    sub     v16.16b, v16.16b, v19.16b       /* hi 16 signed int8 [-8..+7] */

    /* Lo 16 */
    sxtl    v18.8h, v17.8b
    sxtl2   v19.8h, v17.16b
    sxtl    v2.4s,  v18.4h
    sxtl2   v3.4s,  v18.8h
    sxtl    v17.4s, v19.4h
    sxtl2   v19.4s, v19.8h
    scvtf   v2.4s,  v2.4s
    scvtf   v3.4s,  v3.4s
    scvtf   v17.4s, v17.4s
    scvtf   v19.4s, v19.4s
    ldp     q4, q5, [x3], #32
    ldp     q6, q7, [x3], #32
    fmul    v2.4s,  v2.4s,  v4.4s
    fmla    v2.4s,  v3.4s,  v5.4s
    fmla    v2.4s,  v17.4s, v6.4s
    fmla    v2.4s,  v19.4s, v7.4s

    /* Hi 16 */
    sxtl    v18.8h, v16.8b
    sxtl2   v19.8h, v16.16b
    sxtl    v3.4s,  v18.4h
    sxtl2   v16.4s, v18.8h
    sxtl    v17.4s, v19.4h
    sxtl2   v19.4s, v19.8h
    scvtf   v3.4s,  v3.4s
    scvtf   v16.4s, v16.4s
    scvtf   v17.4s, v17.4s
    scvtf   v19.4s, v19.4s
    ldp     q4, q5, [x3], #32
    ldp     q6, q7, [x3], #32
    fmla    v2.4s,  v3.4s,  v4.4s
    fmla    v2.4s,  v16.4s, v5.4s
    fmla    v2.4s,  v17.4s, v6.4s
    fmla    v2.4s,  v19.4s, v7.4s

    fmla    v0.4s,  v2.4s,  v1.s[0]
    subs    x8, x8, #1
    b.ne    ASMIE_L(faq4_dot_b32)

ASMIE_L(faq4_dot_tail):
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    cbz     x15, ASMIE_L(faq4_dot_ok)
    /* Partial Q4_0 tail block: j in 0..15 -> lo at [j], hi at [j+16] */
    ldr     h1, [x7], #2
    fcvt    s1, h1
    fmov    s2, wzr
    mov     x8, #0
ASMIE_L(faq4_dt_l):
    ldrb    w5, [x7, x8]
    cmp     x8, x15
    b.hs    ASMIE_L(faq4_dt_hi)
    and     w6, w5, #0x0f
    sub     w6, w6, #8
    scvtf   s3, w6
    ldr     s4, [x3, x8, lsl #2]
    fmadd   s2, s4, s3, s2
ASMIE_L(faq4_dt_hi):
    add     x16, x8, #16
    cmp     x16, x15
    b.hs    ASMIE_L(faq4_dt_n)
    lsr     w6, w5, #4
    sub     w6, w6, #8
    scvtf   s3, w6
    ldr     s4, [x3, x16, lsl #2]
    fmadd   s2, s4, s3, s2
ASMIE_L(faq4_dt_n):
    add     x8, x8, #1
    cmp     x8, #16
    b.lo    ASMIE_L(faq4_dt_l)
    fmadd   s0, s2, s1, s0

ASMIE_L(faq4_dot_ok):
    fmul    s0, s0, s8
    fcmp    s9, #0.0
    b.le    ASMIE_L(faq4_st_sc)
    fmul    s0, s0, s10
    fcmp    s0, s0
    b.vs    ASMIE_L(faq4_cap_m)
    fabs    s1, s0
    ASMIE_A64_ADR x15, ASMIE_L(v5_tanh_consts)
    ldr     s2, [x15, #0]
    fcmp    s1, s2
    b.gt    ASMIE_L(faq4_tsat)
    ldr     s2, [x15, #4]
    fcmp    s1, s2
    b.lt    ASMIE_L(faq4_tsm)
    fadd    s2, s1, s1
    fneg    s2, s2
    dup     v2.4s, v2.s[0]
    V5_NEON_EXPF_4S v3, v2, v4, v5, v6
    fsub    s4, s30, s3
    fadd    s5, s30, s3
    fdiv    s1, s4, s5
    b       ASMIE_L(faq4_tsgn)
ASMIE_L(faq4_tsm):
    fmul    s2, s1, s1
    ldr     s3, [x15, #8]
    ldr     s4, [x15, #12]
    fmsub   s3, s2, s4, s3
    fmsub   s2, s2, s3, s30
    fmul    s1, s1, s2
    b       ASMIE_L(faq4_tsgn)
ASMIE_L(faq4_tsat):
    fmov    s1, s30
ASMIE_L(faq4_tsgn):
    fcmp    s0, #0.0
    fneg    s2, s1
    fcsel   s0, s2, s1, mi
ASMIE_L(faq4_cap_m):
    fmul    s0, s0, s9

ASMIE_L(faq4_st_sc):
    str     s0, [sp, x14, lsl #2]
    cbnz    x14, ASMIE_L(faq4_umt)
    fmov    s13, s0
    b       ASMIE_L(faq4_nj)
ASMIE_L(faq4_umt):
    fcmp    s0, s13
    fcsel   s13, s0, s13, gt
ASMIE_L(faq4_nj):
    add     x14, x14, #1
    cmp     x14, x13
    b.lo    ASMIE_L(faq4_sc_j)

    /* Online softmax rescale */
    cbnz    x26, ASMIE_L(faq4_crsc)
    fmov    s14, s13
    b       ASMIE_L(faq4_ew)
ASMIE_L(faq4_crsc):
    fcmp    s13, s11
    fcsel   s14, s13, s11, gt
    fcmp    s14, s11
    b.le    ASMIE_L(faq4_ew)
    fsub    s0, s11, s14
    dup     v0.4s, v0.s[0]
    V5_NEON_EXPF_4S v1, v0, v2, v3, v4
    fmul    s12, s12, s1
    dup     v1.4s, v1.s[0]
    mov     x4, x19
    mov     x5, x24
    cmp     x5, #4
    b.lo    ASMIE_L(faq4_r1)
ASMIE_L(faq4_r4):
    ldr     q2, [x4]
    fmul    v2.4s, v2.4s, v1.4s
    str     q2, [x4], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(faq4_r4)
ASMIE_L(faq4_r1):
    cbz     x5, ASMIE_L(faq4_ew)
ASMIE_L(faq4_r1l):
    ldr     s2, [x4]
    fmul    s2, s2, s1
    str     s2, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(faq4_r1l)

ASMIE_L(faq4_ew):
    mov     x4, x13
ASMIE_L(faq4_pad):
    cmp     x4, #16
    b.hs    ASMIE_L(faq4_ve)
    str     s14, [sp, x4, lsl #2]
    add     x4, x4, #1
    b       ASMIE_L(faq4_pad)
ASMIE_L(faq4_ve):
    dup     v0.4s, v14.s[0]
    mov     x4, #0
    add     x5, sp, #128
ASMIE_L(faq4_ve4):
    ldr     q1, [sp, x4]
    fcmeq   v2.4s, v1.4s, v0.4s
    fsub    v1.4s, v1.4s, v0.4s
    bic     v1.16b, v1.16b, v2.16b
    V5_NEON_EXPF_4S v3, v1, v4, v5, v6
    str     q3, [x5, x4]
    add     x4, x4, #16
    cmp     x4, #64
    b.lo    ASMIE_L(faq4_ve4)

    /* AXPY V_q4_0 (32-wide NEON blocks + <32 tail) */
    ldr     x12, [sp, #200]
    mov     x14, #0
ASMIE_ALIGN_LOOP
ASMIE_L(faq4_ax_j):
    add     x5, sp, #128
    ldr     s0, [x5, x14, lsl #2]
    fadd    s12, s12, s0
    add     x5, sp, #64
    ldr     w6, [x5, x14, lsl #2]
    madd    x7, x6, x12, x22
    mov     x3, x19
    lsr     x8, x24, #5
    and     x15, x24, #31
    cbz     x8, ASMIE_L(faq4_ax_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_ax_b32):
    ldr     h1, [x7], #2
    fcvt    s1, h1
    fmul    s1, s1, s0
    ldr     q16, [x7], #16
    movi    v18.16b, #0x0f
    movi    v19.16b, #8
    and     v17.16b, v16.16b, v18.16b
    ushr    v16.16b, v16.16b, #4
    sub     v17.16b, v17.16b, v19.16b
    sub     v16.16b, v16.16b, v19.16b

    sxtl    v18.8h, v17.8b
    sxtl2   v19.8h, v17.16b
    sxtl    v2.4s,  v18.4h
    sxtl2   v3.4s,  v18.8h
    sxtl    v17.4s, v19.4h
    sxtl2   v19.4s, v19.8h
    scvtf   v2.4s,  v2.4s
    scvtf   v3.4s,  v3.4s
    scvtf   v17.4s, v17.4s
    scvtf   v19.4s, v19.4s
    ldp     q4, q5, [x3]
    ldp     q6, q7, [x3, #32]
    fmla    v4.4s, v2.4s,  v1.s[0]
    fmla    v5.4s, v3.4s,  v1.s[0]
    fmla    v6.4s, v17.4s, v1.s[0]
    fmla    v7.4s, v19.4s, v1.s[0]
    stp     q4, q5, [x3], #32
    stp     q6, q7, [x3], #32

    sxtl    v18.8h, v16.8b
    sxtl2   v19.8h, v16.16b
    sxtl    v2.4s,  v18.4h
    sxtl2   v3.4s,  v18.8h
    sxtl    v17.4s, v19.4h
    sxtl2   v19.4s, v19.8h
    scvtf   v2.4s,  v2.4s
    scvtf   v3.4s,  v3.4s
    scvtf   v17.4s, v17.4s
    scvtf   v19.4s, v19.4s
    ldp     q4, q5, [x3]
    ldp     q6, q7, [x3, #32]
    fmla    v4.4s, v2.4s,  v1.s[0]
    fmla    v5.4s, v3.4s,  v1.s[0]
    fmla    v6.4s, v17.4s, v1.s[0]
    fmla    v7.4s, v19.4s, v1.s[0]
    stp     q4, q5, [x3], #32
    stp     q6, q7, [x3], #32

    subs    x8, x8, #1
    b.ne    ASMIE_L(faq4_ax_b32)

ASMIE_L(faq4_ax_tail):
    cbz     x15, ASMIE_L(faq4_ax_n)
    ldr     h1, [x7], #2
    fcvt    s1, h1
    fmul    s1, s1, s0
    mov     x8, #0
ASMIE_L(faq4_axt_l):
    ldrb    w5, [x7, x8]
    cmp     x8, x15
    b.hs    ASMIE_L(faq4_axt_hi)
    and     w6, w5, #0x0f
    sub     w6, w6, #8
    scvtf   s2, w6
    ldr     s3, [x3, x8, lsl #2]
    fmadd   s3, s2, s1, s3
    str     s3, [x3, x8, lsl #2]
ASMIE_L(faq4_axt_hi):
    add     x16, x8, #16
    cmp     x16, x15
    b.hs    ASMIE_L(faq4_axt_n)
    lsr     w6, w5, #4
    sub     w6, w6, #8
    scvtf   s2, w6
    ldr     s3, [x3, x16, lsl #2]
    fmadd   s3, s2, s1, s3
    str     s3, [x3, x16, lsl #2]
ASMIE_L(faq4_axt_n):
    add     x8, x8, #1
    cmp     x8, #16
    b.lo    ASMIE_L(faq4_axt_l)

ASMIE_L(faq4_ax_n):
    add     x14, x14, #1
    cmp     x14, x13
    b.lo    ASMIE_L(faq4_ax_j)

    fmov    s11, s14
    add     x26, x26, #16
    cmp     x26, x25
    b.lo    ASMIE_L(faq4_tile)

    fmov    s0, wzr
    fcmp    s12, #0.0
    b.le    ASMIE_L(faq4_na)
    fdiv    s0, s30, s12
ASMIE_L(faq4_na):
    dup     v0.4s, v0.s[0]
    ldr     x0, [sp, #208]
    mov     x4, x19
    mov     x5, x24
    cmp     x5, #4
    b.lo    ASMIE_L(faq4_n1)
ASMIE_L(faq4_n4):
    ldr     q2, [x4], #16
    fmul    v2.4s, v2.4s, v0.4s
    str     q2, [x0], #16
    sub     x5, x5, #4
    cmp     x5, #4
    b.hs    ASMIE_L(faq4_n4)
ASMIE_L(faq4_n1):
    cbz     x5, ASMIE_L(faq4_epi)
ASMIE_L(faq4_n1l):
    ldr     s2, [x4], #4
    fmul    s2, s2, s0
    str     s2, [x0], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(faq4_n1l)

ASMIE_L(faq4_epi):
    ASMIE_A64_EPILOGUE 5, 4, 0, 224
ASMIE_L(faq4_early):
    ret
ASMIE_FUNC_END asmie_flash_attn_q4_0_head_f32_a64_neon

/* ----------------------------------------------------------------------------
 * 10. Repacked Q4_0_R4 x Q8_0 GEMV (Baseline NEON, 72B single sequential stream)
 *     void asmie_gemv_q4_0_r4_q8_0_a64_neon(float *y, const void *w_r4,
 *                                           const void *x_q8, size_t m, size_t k)
 *     Tile (72B): d[4] (8B) | qs_r0[16] | qs_r1[16] | qs_r2[16] | qs_r3[16]
 *     x0=y, x1=w_r4, x2=x_q8, x3=m, x4=k
 * ---------------------------------------------------------------------------- */
.macro V5_NEON_Q4_DOT_ROW v_w, v_out
    and     v20.16b, \v_w\().16b, v28.16b
    ushr    v21.16b, \v_w\().16b, #4
    sub     v20.16b, v20.16b, v29.16b
    sub     v21.16b, v21.16b, v29.16b
    smull   v22.8h,  v20.8b,  v5.8b
    smlal2  v22.8h,  v20.16b, v5.16b
    smlal   v22.8h,  v21.8b,  v6.8b
    smlal2  v22.8h,  v21.16b, v6.16b
    saddlp  \v_out\().4s, v22.8h
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_r4_q8_0_a64_neon
    cbz     x0, ASMIE_L(gr4n_ret)
    cbz     x3, ASMIE_L(gr4n_ret)
    lsr     x4, x4, #5                      /* nb = k / 32 */
    cbz     x4, ASMIE_L(gr4n_zero)
    cbz     x1, ASMIE_L(gr4n_zero)
    cbz     x2, ASMIE_L(gr4n_zero)

    movi    v28.16b, #0x0f
    movi    v29.16b, #8

ASMIE_ALIGN_LOOP
ASMIE_L(gr4n_grp):
    mov     x5, x2                          /* x_q8 ptr */
    mov     x6, x4                          /* rem nb */
    movi    v0.4s, #0                       /* acc[r0..r3] */

ASMIE_ALIGN_LOOP
ASMIE_L(gr4n_blk):
    ASMIE_A64_PREFETCH_STRM x1, 144
    ldr     d7, [x1], #8                    /* d[0..3] (4 x f16) */
    ldp     q16, q17, [x1], #32             /* qs_r0, qs_r1 */
    ldp     q18, q19, [x1], #32             /* qs_r2, qs_r3 */
    fcvtl   v7.4s, v7.4h

    ldr     h4, [x5], #2
    fcvt    s4, h4
    ldp     q5, q6, [x5], #32               /* x_q8.qs loaded ONCE for 4 rows! */
    fmul    v7.4s, v7.4s, v4.s[0]

    V5_NEON_Q4_DOT_ROW v16, v24
    V5_NEON_Q4_DOT_ROW v17, v25
    V5_NEON_Q4_DOT_ROW v18, v26
    V5_NEON_Q4_DOT_ROW v19, v27
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v7.4s

    subs    x6, x6, #1
    b.ne    ASMIE_L(gr4n_blk)

    cmp     x3, #4
    b.lo    ASMIE_L(gr4n_tail)
    str     q0, [x0], #16
    subs    x3, x3, #4
    b.ne    ASMIE_L(gr4n_grp)
    ret

ASMIE_L(gr4n_tail):
    sub     sp, sp, #16
    str     q0, [sp]
    mov     x7, sp
ASMIE_L(gr4n_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gr4n_tl)
    add     sp, sp, #16
    ret

ASMIE_L(gr4n_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gr4n_zero)
ASMIE_L(gr4n_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q4_0_r4_q8_0_a64_neon

/* ----------------------------------------------------------------------------
 * 11. Repacked Q4_0_R8 x Q8_0 GEMV (Baseline NEON, 144B 8-row stream)
 *     void asmie_gemv_q4_0_r8_q8_0_a64_neon(float *y, const void *w_r8,
 *                                           const void *x_q8, size_t m, size_t k)
 *     Tile (144B): d[8] (16B) | qs_r0[16] .. qs_r7[16]
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_r8_q8_0_a64_neon
    cbz     x0, ASMIE_L(gr8n_ret)
    cbz     x3, ASMIE_L(gr8n_ret)
    lsr     x4, x4, #5
    cbz     x4, ASMIE_L(gr8n_zero)
    cbz     x1, ASMIE_L(gr8n_zero)
    cbz     x2, ASMIE_L(gr8n_zero)

    movi    v28.16b, #0x0f
    movi    v29.16b, #8

ASMIE_ALIGN_LOOP
ASMIE_L(gr8n_grp):
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0                       /* acc rows 0..3 */
    movi    v1.4s, #0                       /* acc rows 4..7 */

ASMIE_ALIGN_LOOP
ASMIE_L(gr8n_blk):
    ASMIE_A64_PREFETCH_STRM x1, 288
    ldr     q7, [x1], #16                   /* d[0..7] */
    fcvtl   v2.4s,  v7.4h
    fcvtl2  v3.4s,  v7.8h

    ldr     h4, [x5], #2
    fcvt    s4, h4
    ldp     q5, q6, [x5], #32               /* x_q8.qs loaded ONCE for 8 rows! */
    fmul    v2.4s, v2.4s, v4.s[0]
    fmul    v3.4s, v3.4s, v4.s[0]

    ldp     q16, q17, [x1], #32             /* qs_r0..r1 */
    ldp     q18, q19, [x1], #32             /* qs_r2..r3 */
    V5_NEON_Q4_DOT_ROW v16, v24
    V5_NEON_Q4_DOT_ROW v17, v25
    V5_NEON_Q4_DOT_ROW v18, v26
    V5_NEON_Q4_DOT_ROW v19, v27
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v2.4s

    ldp     q16, q17, [x1], #32             /* qs_r4..r5 */
    ldp     q18, q19, [x1], #32             /* qs_r6..r7 */
    V5_NEON_Q4_DOT_ROW v16, v24
    V5_NEON_Q4_DOT_ROW v17, v25
    V5_NEON_Q4_DOT_ROW v18, v26
    V5_NEON_Q4_DOT_ROW v19, v27
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v1.4s, v24.4s, v3.4s

    subs    x6, x6, #1
    b.ne    ASMIE_L(gr8n_blk)

    cmp     x3, #8
    b.lo    ASMIE_L(gr8n_tail)
    stp     q0, q1, [x0], #32
    subs    x3, x3, #8
    b.ne    ASMIE_L(gr8n_grp)
    ret

ASMIE_L(gr8n_tail):
    sub     sp, sp, #32
    stp     q0, q1, [sp]
    mov     x7, sp
ASMIE_L(gr8n_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gr8n_tl)
    add     sp, sp, #32
    ret

ASMIE_L(gr8n_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gr8n_zero)
ASMIE_L(gr8n_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q4_0_r8_q8_0_a64_neon

/* ----------------------------------------------------------------------------
 * 12. Repacked Q8_0_R8 x Q8_0 GEMV (Baseline NEON, 272B 8-row stream)
 *     void asmie_gemv_q8_0_r8_q8_0_a64_neon(float *y, const void *w_r8,
 *                                           const void *x_q8, size_t m, size_t k)
 *     Tile (272B): d[8] (16B) | qs_r0[32] .. qs_r7[32]
 * ---------------------------------------------------------------------------- */
.macro V5_NEON_Q8_DOT_ROW v_lo, v_hi, v_out
    smull   v20.8h, \v_lo\().8b,  v5.8b
    smull2  v21.8h, \v_lo\().16b, v5.16b
    saddlp  \v_out\().4s, v20.8h
    sadalp  \v_out\().4s, v21.8h
    smull   v20.8h, \v_hi\().8b,  v6.8b
    smull2  v21.8h, \v_hi\().16b, v6.16b
    sadalp  \v_out\().4s, v20.8h
    sadalp  \v_out\().4s, v21.8h
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_r8_q8_0_a64_neon
    cbz     x0, ASMIE_L(gq8r8n_ret)
    cbz     x3, ASMIE_L(gq8r8n_ret)
    lsr     x4, x4, #5
    cbz     x4, ASMIE_L(gq8r8n_zero)
    cbz     x1, ASMIE_L(gq8r8n_zero)
    cbz     x2, ASMIE_L(gq8r8n_zero)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8r8n_grp):
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0
    movi    v1.4s, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gq8r8n_blk):
    ASMIE_A64_PREFETCH_STRM x1, 272
    ldr     q7, [x1], #16                   /* d[0..7] */
    fcvtl   v2.4s,  v7.4h
    fcvtl2  v3.4s,  v7.8h

    ldr     h4, [x5], #2
    fcvt    s4, h4
    ldp     q5, q6, [x5], #32
    fmul    v2.4s, v2.4s, v4.s[0]
    fmul    v3.4s, v3.4s, v4.s[0]

    ldp     q16, q17, [x1], #32
    V5_NEON_Q8_DOT_ROW v16, v17, v24
    ldp     q16, q17, [x1], #32
    V5_NEON_Q8_DOT_ROW v16, v17, v25
    ldp     q16, q17, [x1], #32
    V5_NEON_Q8_DOT_ROW v16, v17, v26
    ldp     q16, q17, [x1], #32
    V5_NEON_Q8_DOT_ROW v16, v17, v27
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v2.4s

    ldp     q16, q17, [x1], #32
    V5_NEON_Q8_DOT_ROW v16, v17, v24
    ldp     q16, q17, [x1], #32
    V5_NEON_Q8_DOT_ROW v16, v17, v25
    ldp     q16, q17, [x1], #32
    V5_NEON_Q8_DOT_ROW v16, v17, v26
    ldp     q16, q17, [x1], #32
    V5_NEON_Q8_DOT_ROW v16, v17, v27
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v1.4s, v24.4s, v3.4s

    subs    x6, x6, #1
    b.ne    ASMIE_L(gq8r8n_blk)

    cmp     x3, #8
    b.lo    ASMIE_L(gq8r8n_tail)
    stp     q0, q1, [x0], #32
    subs    x3, x3, #8
    b.ne    ASMIE_L(gq8r8n_grp)
    ret

ASMIE_L(gq8r8n_tail):
    sub     sp, sp, #32
    stp     q0, q1, [sp]
    mov     x7, sp
ASMIE_L(gq8r8n_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq8r8n_tl)
    add     sp, sp, #32
    ret

ASMIE_L(gq8r8n_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq8r8n_zero)
ASMIE_L(gq8r8n_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q8_0_r8_q8_0_a64_neon

/* ----------------------------------------------------------------------------
 * 13. Repacked Q4_K_R4 x Q8_K GEMV (Baseline NEON, 608B 4-row, 0 scale unpack!)
 *     void asmie_gemv_q4_k_r4_q8_k_a64_neon(float *y, const void *w_r4,
 *                                           const void *x_q8k, size_t m, size_t k)
 *     Tile (608B):
 *       [0..7]   : d[4] (f16)     | [8..15]  : dmin[4] (f16)
 *       [16..47] : sc[4][8] (u8)  | [48..79] : m[4][8] (u8)
 *       [80..591]: qs[4][128]     | [592..607]: pad[16]
 * ---------------------------------------------------------------------------- */
.macro V5_NEON_Q4K_CHUNK_ROW qs_reg, sc_base, sc_off, acc_w
    ldp     q16, q17, [\qs_reg]
    and     v18.16b, v16.16b, v28.16b
    and     v19.16b, v17.16b, v28.16b
    ushr    v20.16b, v16.16b, #4
    ushr    v21.16b, v17.16b, #4

    smull   v22.8h, v18.8b,  v4.8b
    smlal2  v22.8h, v18.16b, v4.16b
    smlal   v22.8h, v19.8b,  v5.8b
    smlal2  v22.8h, v19.16b, v5.16b
    saddlp  v22.4s, v22.8h
    addv    s22, v22.4s
    fmov    w17, s22
    ldrb    w8, [\sc_base, #\sc_off]
    madd    \acc_w, w8, w17, \acc_w

    smull   v22.8h, v20.8b,  v6.8b
    smlal2  v22.8h, v20.16b, v6.16b
    smlal   v22.8h, v21.8b,  v7.8b
    smlal2  v22.8h, v21.16b, v7.16b
    saddlp  v22.4s, v22.8h
    addv    s22, v22.4s
    fmov    w17, s22
    ldrb    w8, [\sc_base, #(\sc_off + 1)]
    madd    \acc_w, w8, w17, \acc_w
.endm

/* Compute dot(m[r][0..7], xsum[0..7]) where xsum[0..7] is in v26.4s, v27.4s */
.macro V5_Q4K_ROW_SUMMIN m_base, m_off, out_w
    ldr     d22, [\m_base, #\m_off]
    uxtl    v22.8h, v22.8b
    uxtl    v23.4s, v22.4h
    uxtl2   v22.4s, v22.8h
    mul     v23.4s, v23.4s, v26.4s
    mla     v23.4s, v22.4s, v27.4s
    addv    s23, v23.4s
    fmov    \out_w, s23
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_r4_q8_k_a64_neon
    cbz     x0, ASMIE_L(gq4kr4n_ret)
    cbz     x3, ASMIE_L(gq4kr4n_ret)
    lsr     x4, x4, #8                      /* nb = k / 256 */
    cbz     x4, ASMIE_L(gq4kr4n_zero)
    cbz     x1, ASMIE_L(gq4kr4n_zero)
    cbz     x2, ASMIE_L(gq4kr4n_zero)

    movi    v28.16b, #0x0f

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr4n_grp):
    mov     x5, x2                          /* x_q8k ptr */
    mov     x6, x4                          /* rem nb */
    movi    v0.4s, #0                       /* acc[r0..r3] */

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr4n_blk):
    ASMIE_A64_PREFETCH_STRM x1, 608
    ldr     s3, [x5, #ASMIE_OFF_Q8_K_D]     /* d_x */
    add     x9, x5, #ASMIE_OFF_Q8_K_QS      /* x_qs ptr */
    add     x10, x5, #ASMIE_OFF_Q8_K_BSUMS
    ldp     q26, q27, [x10]                 /* 16 int16 bsums */
    saddlp  v26.4s, v26.8h                  /* xsum[0..3] */
    saddlp  v27.4s, v27.8h                  /* xsum[4..7] */
    add     x5, x5, #ASMIE_SIZEOF_BLOCK_Q8_K

    /* sum_min[0..3] from pre-unpacked m[4][8] at [x1 + 48] */
    add     x10, x1, #48
    V5_Q4K_ROW_SUMMIN x10, 0,  w12
    V5_Q4K_ROW_SUMMIN x10, 8,  w13
    V5_Q4K_ROW_SUMMIN x10, 16, w14
    V5_Q4K_ROW_SUMMIN x10, 24, w15
    ins     v25.s[0], w12
    ins     v25.s[1], w13
    ins     v25.s[2], w14
    ins     v25.s[3], w15                   /* v25 = sum_min[0..3] */

    mov     w12, #0                         /* sumi[0] */
    mov     w13, #0                         /* sumi[1] */
    mov     w14, #0                         /* sumi[2] */
    mov     w15, #0                         /* sumi[3] */
    add     x10, x1, #16                    /* sc[0][0] */
    add     x7,  x1, #80                    /* qs[0][0] */
    mov     w16, #4                         /* 4 chunks of 64 elems */

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr4n_c):
    ldp     q4, q5, [x9], #32               /* x_lo[0..31] ONCE for 4 rows! */
    ldp     q6, q7, [x9], #32               /* x_hi[0..31] ONCE for 4 rows! */

    V5_NEON_Q4K_CHUNK_ROW x7, x10, 0, w12
    add     x11, x7, #128
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 8, w13
    add     x11, x7, #256
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 16, w14
    add     x11, x7, #384
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 24, w15

    add     x7,  x7,  #32
    add     x10, x10, #2
    subs    w16, w16, #1
    b.ne    ASMIE_L(gq4kr4n_c)

    ins     v24.s[0], w12
    ins     v24.s[1], w13
    ins     v24.s[2], w14
    ins     v24.s[3], w15
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s

    ldp     d16, d17, [x1]                  /* d[0..3], dmin[0..3] */
    add     x1, x1, #608                    /* advance to next 608B tile */
    fcvtl   v16.4s, v16.4h
    fcvtl   v17.4s, v17.4h
    fmul    v24.4s, v24.4s, v16.4s
    fmls    v24.4s, v25.4s, v17.4s
    fmla    v0.4s,  v24.4s, v3.s[0]

    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4kr4n_blk)

    cmp     x3, #4
    b.lo    ASMIE_L(gq4kr4n_tail)
    str     q0, [x0], #16
    subs    x3, x3, #4
    b.ne    ASMIE_L(gq4kr4n_grp)
    ret

ASMIE_L(gq4kr4n_tail):
    sub     sp, sp, #16
    str     q0, [sp]
    mov     x7, sp
ASMIE_L(gq4kr4n_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4kr4n_tl)
    add     sp, sp, #16
    ret

ASMIE_L(gq4kr4n_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4kr4n_zero)
ASMIE_L(gq4kr4n_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q4_k_r4_q8_k_a64_neon

/* ----------------------------------------------------------------------------
 * 14. Repacked Q4_K_R8 x Q8_K GEMV (Baseline NEON, 1216B 8-row, 0 scale unpack!)
 *     void asmie_gemv_q4_k_r8_q8_k_a64_neon(float *y, const void *w_r8,
 *                                           const void *x_q8k, size_t m, size_t k)
 *     Tile (1216B):
 *       [0..15]   : d[8] (f16)     | [16..31]  : dmin[8] (f16)
 *       [32..95]  : sc[8][8] (u8)  | [96..159] : m[8][8] (u8)
 *       [160..1183]: qs[8][128]    | [1184..1215]: pad[32]
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_r8_q8_k_a64_neon
    cbz     x0, ASMIE_L(gq4kr8n_ret)
    cbz     x3, ASMIE_L(gq4kr8n_ret)
    lsr     x4, x4, #8
    cbz     x4, ASMIE_L(gq4kr8n_zero)
    cbz     x1, ASMIE_L(gq4kr8n_zero)
    cbz     x2, ASMIE_L(gq4kr8n_zero)

    ASMIE_A64_PROLOGUE 2, 0, 0, 32
    movi    v28.16b, #0x0f

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr8n_grp):
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0
    movi    v1.4s, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr8n_blk):
    ASMIE_A64_PREFETCH_STRM x1, 608
    ldr     s3, [x5, #ASMIE_OFF_Q8_K_D]
    add     x9, x5, #ASMIE_OFF_Q8_K_QS
    add     x10, x5, #ASMIE_OFF_Q8_K_BSUMS
    ldp     q26, q27, [x10]
    saddlp  v26.4s, v26.8h
    saddlp  v27.4s, v27.8h
    add     x5, x5, #ASMIE_SIZEOF_BLOCK_Q8_K

    /* sum_min[0..3] -> v2, sum_min[4..7] -> v25 */
    add     x10, x1, #96
    V5_Q4K_ROW_SUMMIN x10, 0,  w12
    V5_Q4K_ROW_SUMMIN x10, 8,  w13
    V5_Q4K_ROW_SUMMIN x10, 16, w14
    V5_Q4K_ROW_SUMMIN x10, 24, w15
    ins     v2.s[0], w12
    ins     v2.s[1], w13
    ins     v2.s[2], w14
    ins     v2.s[3], w15
    V5_Q4K_ROW_SUMMIN x10, 32, w12
    V5_Q4K_ROW_SUMMIN x10, 40, w13
    V5_Q4K_ROW_SUMMIN x10, 48, w14
    V5_Q4K_ROW_SUMMIN x10, 56, w15
    ins     v25.s[0], w12
    ins     v25.s[1], w13
    ins     v25.s[2], w14
    ins     v25.s[3], w15

    mov     w12, #0
    mov     w13, #0
    mov     w14, #0
    mov     w15, #0
    mov     w19, #0
    mov     w20, #0
    mov     w21, #0
    mov     w22, #0
    add     x10, x1, #32                    /* sc[0][0] */
    add     x7,  x1, #160                   /* qs[0][0] */
    mov     w16, #4

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr8n_c):
    ldp     q4, q5, [x9], #32               /* x_lo ONCE for all 8 rows! */
    ldp     q6, q7, [x9], #32               /* x_hi ONCE for all 8 rows! */

    V5_NEON_Q4K_CHUNK_ROW x7, x10, 0, w12
    add     x11, x7, #128
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 8, w13
    add     x11, x7, #256
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 16, w14
    add     x11, x7, #384
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 24, w15
    add     x11, x7, #512
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 32, w19
    add     x11, x7, #640
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 40, w20
    add     x11, x7, #768
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 48, w21
    add     x11, x7, #896
    V5_NEON_Q4K_CHUNK_ROW x11, x10, 56, w22

    add     x7,  x7,  #32
    add     x10, x10, #2
    subs    w16, w16, #1
    b.ne    ASMIE_L(gq4kr8n_c)

    ins     v24.s[0], w12
    ins     v24.s[1], w13
    ins     v24.s[2], w14
    ins     v24.s[3], w15
    scvtf   v24.4s, v24.4s
    scvtf   v2.4s,  v2.4s
    ldp     q16, q17, [x1]                  /* d[0..7], dmin[0..7] */
    add     x1, x1, #1216
    fcvtl   v18.4s, v16.4h
    fcvtl   v19.4s, v17.4h
    fmul    v24.4s, v24.4s, v18.4s
    fmls    v24.4s, v2.4s,  v19.4s
    fmla    v0.4s,  v24.4s, v3.s[0]

    ins     v24.s[0], w19
    ins     v24.s[1], w20
    ins     v24.s[2], w21
    ins     v24.s[3], w22
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    fcvtl2  v18.4s, v16.8h
    fcvtl2  v19.4s, v17.8h
    fmul    v24.4s, v24.4s, v18.4s
    fmls    v24.4s, v25.4s, v19.4s
    fmla    v1.4s,  v24.4s, v3.s[0]

    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4kr8n_blk)

    cmp     x3, #8
    b.lo    ASMIE_L(gq4kr8n_tail)
    stp     q0, q1, [x0], #32
    subs    x3, x3, #8
    b.ne    ASMIE_L(gq4kr8n_grp)
    ASMIE_A64_EPILOGUE 2, 0, 0, 32

ASMIE_L(gq4kr8n_tail):
    stp     q0, q1, [sp]
    mov     x7, sp
ASMIE_L(gq4kr8n_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4kr8n_tl)
    ASMIE_A64_EPILOGUE 2, 0, 0, 32

ASMIE_L(gq4kr8n_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4kr8n_zero)
ASMIE_L(gq4kr8n_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q4_k_r8_q8_k_a64_neon

/* ----------------------------------------------------------------------------
 * 15. Integer MXFP4 x Q8_0 GEMV (Baseline NEON tbl E2M1*2 + smull/smlal2)
 *     void asmie_gemv_mxfp4_q8_0_a64_neon(float *y, const void *w_mxfp4,
 *                                         const void *x_q8, size_t m, size_t k)
 *     4-row unrolled; loads x_q8 ONCE for 4 MXFP4 rows!
 * ---------------------------------------------------------------------------- */
.macro V5_NEON_MXFP4_ROW wptr, acc, lbl_tag
    ldrb    w13, [\wptr, #ASMIE_OFF_MXFP4_E]
    ldur    q16, [\wptr, #ASMIE_OFF_MXFP4_QS]
    add     \wptr, \wptr, #ASMIE_SIZEOF_BLOCK_MXFP4
    V5_E8M0_HALF_F32 s7, w13, w14, w15, \lbl_tag
    fmul    s7, s7, s4
    and     v17.16b, v16.16b, v29.16b
    ushr    v16.16b, v16.16b, #4
    tbl     v17.16b, {v30.16b}, v17.16b
    tbl     v16.16b, {v30.16b}, v16.16b
    smull   v18.8h,  v17.8b,  v5.8b
    smlal2  v18.8h,  v17.16b, v5.16b
    smlal   v18.8h,  v16.8b,  v6.8b
    smlal2  v18.8h,  v16.16b, v6.16b
    saddlp  v19.4s,  v18.8h
    scvtf   v19.4s,  v19.4s
    fmla    \acc\().4s, v19.4s, v7.s[0]
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_mxfp4_q8_0_a64_neon
    cbz     x0, ASMIE_L(gmxfq8n_ret)
    cbz     x3, ASMIE_L(gmxfq8n_ret)
    lsr     x4, x4, #5                      /* nb = k / 32 */
    cbz     x4, ASMIE_L(gmxfq8n_zero)
    cbz     x1, ASMIE_L(gmxfq8n_zero)
    cbz     x2, ASMIE_L(gmxfq8n_zero)

    mov     x5, #ASMIE_SIZEOF_BLOCK_MXFP4
    mul     x5, x4, x5                      /* row_bytes = nb * 17 */
    ASMIE_A64_ADR x6, ASMIE_L(v5_mxfp4_e2m1_x2)
    ldr     q30, [x6]
    movi    v29.16b, #0x0f

    cmp     x3, #4
    b.lo    ASMIE_L(gmxfq8n_r1)
ASMIE_ALIGN_LOOP
ASMIE_L(gmxfq8n_r4):
    mov     x6,  x1
    add     x7,  x6,  x5
    add     x9,  x7,  x5
    add     x10, x9,  x5
    add     x1,  x10, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gmxfq8n_r4_b):
    ASMIE_A64_PREFETCH_STRM x6,  64
    ASMIE_A64_PREFETCH_STRM x7,  64
    ASMIE_A64_PREFETCH_STRM x9,  64
    ASMIE_A64_PREFETCH_STRM x10, 64
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32
    V5_NEON_MXFP4_ROW x6,  v0, gmxfq8n_e0
    V5_NEON_MXFP4_ROW x7,  v1, gmxfq8n_e1
    V5_NEON_MXFP4_ROW x9,  v2, gmxfq8n_e2
    V5_NEON_MXFP4_ROW x10, v3, gmxfq8n_e3
    subs    x12, x12, #1
    b.ne    ASMIE_L(gmxfq8n_r4_b)

    faddp   v0.4s, v0.4s, v1.4s
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v0.4s, v0.4s, v2.4s
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(gmxfq8n_r4)

ASMIE_L(gmxfq8n_r1):
    cbz     x3, ASMIE_L(gmxfq8n_ret)
ASMIE_ALIGN_LOOP
ASMIE_L(gmxfq8n_r1_l):
    mov     x6,  x1
    add     x1,  x1, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gmxfq8n_r1_b):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32
    V5_NEON_MXFP4_ROW x6, v0, gmxfq8n_e4
    subs    x12, x12, #1
    b.ne    ASMIE_L(gmxfq8n_r1_b)
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gmxfq8n_r1_l)
    ret

ASMIE_L(gmxfq8n_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gmxfq8n_zero)
ASMIE_L(gmxfq8n_ret):
    ret
ASMIE_FUNC_END asmie_gemv_mxfp4_q8_0_a64_neon

/* ----------------------------------------------------------------------------
 * 16. Fused Gate+Up SwiGLU Q4_K x Q8_K (Baseline NEON)
 *     void asmie_fused_gate_up_swiglu_q4_k_a64_neon(float *out,
 *                                                   const void *w_gate,
 *                                                   const void *w_up,
 *                                                   const void *x_q8k,
 *                                                   size_t m, size_t k)
 *     x0=out, x1=w_gate, x2=w_up, x3=x_q8k, x4=m, x5=k
 *     Loads x_q8k ONCE per block for BOTH w_gate and w_up + inline NEON SwiGLU!
 * ---------------------------------------------------------------------------- */
/* Unpack Q4_K 6-bit (sc, mn) for sub-block idx in \idx_r (0..7) from \sc_p */
.macro V5_Q4K_UNPACK_SC sc_p, idx_r, sc_w, mn_w, t1_x, t2_w, lbl_tag
    cmp     \idx_r, #4
    b.hs    ASMIE_L(\lbl_tag\()_hi)
    ldrb    \t2_w, [\sc_p, \idx_r]
    and     \sc_w, \t2_w, #63
    add     \t1_x, \idx_r, #4
    ldrb    \t2_w, [\sc_p, \t1_x]
    and     \mn_w, \t2_w, #63
    b       ASMIE_L(\lbl_tag\()_ok)
ASMIE_L(\lbl_tag\()_hi):
    add     \t1_x, \idx_r, #4
    ldrb    \t2_w, [\sc_p, \t1_x]
    sub     \t1_x, \idx_r, #4
    ldrb    \sc_w, [\sc_p, \t1_x]
    and     \mn_w, \t2_w, #15
    lsr     \sc_w, \sc_w, #6
    orr     \sc_w, \mn_w, \sc_w, lsl #4
    ldrb    \mn_w, [\sc_p, \idx_r]
    lsr     \t2_w, \t2_w, #4
    lsr     \mn_w, \mn_w, #6
    orr     \mn_w, \t2_w, \mn_w, lsl #4
ASMIE_L(\lbl_tag\()_ok):
.endm

ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_q4_k_a64_neon
    cbz     x0, ASMIE_L(fguq4kn_ret)
    cbz     x4, ASMIE_L(fguq4kn_ret)
    lsr     x5, x5, #8                      /* nb = k / 256 */
    cbz     x5, ASMIE_L(fguq4kn_zero)
    cbz     x1, ASMIE_L(fguq4kn_zero)
    cbz     x2, ASMIE_L(fguq4kn_zero)
    cbz     x3, ASMIE_L(fguq4kn_zero)

    ASMIE_A64_PROLOGUE 5, 0, 0, 0
    mov     x19, x0                         /* out */
    mov     x20, x1                         /* w_gate */
    mov     x21, x2                         /* w_up */
    mov     x22, x3                         /* x_q8k */
    mov     x23, x4                         /* m */
    mov     x24, x5                         /* nb */
    mov     x6, #ASMIE_SIZEOF_BLOCK_Q4_K
    mul     x25, x24, x6                    /* row_bytes */

ASMIE_ALIGN_LOOP
ASMIE_L(fguq4kn_row):
    movi    v7.16b, #0x0f                   /* reload nibble mask (caller-saved v7) */
    mov     x26, x20                        /* gate ptr */
    add     x20, x20, x25
    mov     x27, x21                        /* up ptr */
    add     x21, x21, x25
    mov     x28, x22                        /* x_q8k ptr */
    mov     x6,  x24                        /* rem nb */
    fmov    s0, wzr                         /* gate acc */
    fmov    s1, wzr                         /* up   acc */

ASMIE_ALIGN_LOOP
ASMIE_L(fguq4kn_blk):
    ldr     s2, [x28, #ASMIE_OFF_Q8_K_D]    /* d_x */
    add     x7,  x28, #ASMIE_OFF_Q8_K_QS
    add     x9,  x28, #ASMIE_OFF_Q8_K_BSUMS
    add     x28, x28, #ASMIE_SIZEOF_BLOCK_Q8_K

    ldr     h3, [x26, #ASMIE_OFF_Q4_K_D]
    fcvt    s3, h3                          /* d_g */
    ldr     h4, [x26, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s4, h4                          /* dm_g */
    ldr     h5, [x27, #ASMIE_OFF_Q4_K_D]
    fcvt    s5, h5                          /* d_u */
    ldr     h6, [x27, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s6, h6                          /* dm_u */

    add     x10, x26, #ASMIE_OFF_Q4_K_SCALES
    add     x11, x26, #ASMIE_OFF_Q4_K_QS
    add     x12, x27, #ASMIE_OFF_Q4_K_SCALES
    add     x13, x27, #ASMIE_OFF_Q4_K_QS
    add     x26, x26, #ASMIE_SIZEOF_BLOCK_Q4_K
    add     x27, x27, #ASMIE_SIZEOF_BLOCK_Q4_K

    mov     w0, #0                          /* sumi_g */
    mov     w1, #0                          /* summ_g */
    mov     w2, #0                          /* sumi_u */
    mov     w3, #0                          /* summ_u */
    mov     x14, #0                         /* sb = 0..7 */

ASMIE_ALIGN_LOOP
ASMIE_L(fguq4kn_c):
    ldp     q16, q17, [x7], #32             /* x_lo[0..31] */
    ldp     q18, q19, [x7], #32             /* x_hi[0..31] */
    ldr     d20, [x9], #8                   /* 4 int16 bsums */
    saddlp  v20.2s, v20.4h
    umov    w4, v20.s[0]                    /* xsum0 */
    umov    w5, v20.s[1]                    /* xsum1 */

    /* --- Gate lo (sb = even) --- */
    ldp     q21, q22, [x11], #32
    and     v23.16b, v21.16b, v7.16b
    and     v24.16b, v22.16b, v7.16b
    ushr    v25.16b, v21.16b, #4
    ushr    v26.16b, v22.16b, #4
    smull   v27.8h, v23.8b,  v16.8b
    smlal2  v27.8h, v23.16b, v16.16b
    smlal   v27.8h, v24.8b,  v17.8b
    smlal2  v27.8h, v24.16b, v17.16b
    saddlp  v27.4s, v27.8h
    addv    s27, v27.4s
    V5_Q4K_UNPACK_SC x10, x14, w16, w17, x8, w15, fgu4kn_g0
    fmov    w15, s27
    madd    w0, w16, w15, w0
    madd    w1, w17, w4,  w1

    /* --- Up lo (sb = even) --- */
    ldp     q21, q22, [x13], #32
    and     v23.16b, v21.16b, v7.16b
    and     v24.16b, v22.16b, v7.16b
    ushr    v28.16b, v21.16b, #4
    ushr    v29.16b, v22.16b, #4
    smull   v27.8h, v23.8b,  v16.8b
    smlal2  v27.8h, v23.16b, v16.16b
    smlal   v27.8h, v24.8b,  v17.8b
    smlal2  v27.8h, v24.16b, v17.16b
    saddlp  v27.4s, v27.8h
    addv    s27, v27.4s
    V5_Q4K_UNPACK_SC x12, x14, w16, w17, x8, w15, fgu4kn_u0
    fmov    w15, s27
    madd    w2, w16, w15, w2
    madd    w3, w17, w4,  w3

    add     x14, x14, #1                    /* sb = odd */

    /* --- Gate hi (sb = odd) --- */
    smull   v27.8h, v25.8b,  v18.8b
    smlal2  v27.8h, v25.16b, v18.16b
    smlal   v27.8h, v26.8b,  v19.8b
    smlal2  v27.8h, v26.16b, v19.16b
    saddlp  v27.4s, v27.8h
    addv    s27, v27.4s
    V5_Q4K_UNPACK_SC x10, x14, w16, w17, x8, w15, fgu4kn_g1
    fmov    w15, s27
    madd    w0, w16, w15, w0
    madd    w1, w17, w5,  w1

    /* --- Up hi (sb = odd) --- */
    smull   v27.8h, v28.8b,  v18.8b
    smlal2  v27.8h, v28.16b, v18.16b
    smlal   v27.8h, v29.8b,  v19.8b
    smlal2  v27.8h, v29.16b, v19.16b
    saddlp  v27.4s, v27.8h
    addv    s27, v27.4s
    V5_Q4K_UNPACK_SC x12, x14, w16, w17, x8, w15, fgu4kn_u1
    fmov    w15, s27
    madd    w2, w16, w15, w2
    madd    w3, w17, w5,  w3

    add     x14, x14, #1
    cmp     x14, #8
    b.lo    ASMIE_L(fguq4kn_c)

    scvtf   s16, w0
    scvtf   s17, w1
    fmul    s16, s3, s16
    fmsub   s16, s4, s17, s16
    fmadd   s0,  s2, s16, s0

    scvtf   s16, w2
    scvtf   s17, w3
    fmul    s16, s5, s16
    fmsub   s16, s6, s17, s16
    fmadd   s1,  s2, s16, s1

    subs    x6, x6, #1
    b.ne    ASMIE_L(fguq4kn_blk)

    dup     v0.4s, v0.s[0]
    dup     v1.4s, v1.s[0]
    V5_INLINE_SWIGLU_4S v2, v0, v1, x14
    str     s2, [x19], #4
    subs    x23, x23, #1
    b.ne    ASMIE_L(fguq4kn_row)

    ASMIE_A64_EPILOGUE 5, 0, 0, 0

ASMIE_L(fguq4kn_zero):
    str     wzr, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(fguq4kn_zero)
ASMIE_L(fguq4kn_ret):
    ret
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_q4_k_a64_neon

/* ----------------------------------------------------------------------------
 * 17. Tiled 4x16 T-MAC TQ1_58 LUT Prefill GEMM (Baseline ARMv8.0 NEON)
 *     void asmie_gemm_tiled_tq1_58_lut_a64_neon(float *c, const void *a_lut,
 *                                               const void *b_tiles,
 *                                               const asmie_gemm_params_t *p)
 *     Streams each 16-row b_tile strip ONCE across 4 tokens (4x BW cut!).
 *     Zero M=1..3 cliff; handles arbitrary N tail & ASMIE_GEMM_FLAG_ACCUM.
 *     Stack (288 B):
 *       [sp +  0 .. + 31] : a_ptrs[4] (active token LUT pointers)
 *       [sp + 32 .. +287] : C_acc[4][16] (4 tokens x 16 FP32 accumulators)
 * ---------------------------------------------------------------------------- */
.macro V5_TQ_TOK_G16 aptr, acc_lo, acc_hi
    ldp     q16, q17, [\aptr], #32          /* lut[4g], lut[4g+1] */
    ldp     q18, q19, [\aptr], #32          /* lut[4g+2], lut[4g+3] */
    tbl     v0.16b, {v16.16b}, v22.16b
    tbl     v1.16b, {v18.16b}, v23.16b
    tbl     v2.16b, {v17.16b}, v24.16b
    tbl     v3.16b, {v19.16b}, v25.16b
    saddw   \acc_lo\().8h, \acc_lo\().8h, v0.8b
    saddw2  \acc_hi\().8h, \acc_hi\().8h, v0.16b
    saddw   \acc_lo\().8h, \acc_lo\().8h, v1.8b
    saddw2  \acc_hi\().8h, \acc_hi\().8h, v1.16b
    saddw   \acc_lo\().8h, \acc_lo\().8h, v2.8b
    saddw2  \acc_hi\().8h, \acc_hi\().8h, v2.16b
    saddw   \acc_lo\().8h, \acc_lo\().8h, v3.8b
    saddw2  \acc_hi\().8h, \acc_hi\().8h, v3.16b
.endm

.macro V5_TQ_TOK_FLUSH aptr, acc_lo, acc_hi, c_off0, c_off32
    ldr     s0, [\aptr]                     /* lut_t.d */
    add     \aptr, \aptr, #32               /* advance past d + sum_x + pad[24] */
    ldp     q16, q17, [sp, #\c_off0]
    ldp     q18, q19, [sp, #\c_off32]
    fmul    v1.4s, v26.4s, v0.s[0]
    fmul    v2.4s, v27.4s, v0.s[0]
    fmul    v3.4s, v28.4s, v0.s[0]
    fmul    v4.4s, v29.4s, v0.s[0]
    sxtl    v5.4s,  \acc_lo\().4h
    sxtl2   v6.4s,  \acc_lo\().8h
    sxtl    v7.4s,  \acc_hi\().4h
    sxtl2   v20.4s, \acc_hi\().8h
    scvtf   v5.4s,  v5.4s
    scvtf   v6.4s,  v6.4s
    scvtf   v7.4s,  v7.4s
    scvtf   v20.4s, v20.4s
    fmla    v16.4s, v5.4s,  v1.4s
    fmla    v17.4s, v6.4s,  v2.4s
    fmla    v18.4s, v7.4s,  v3.4s
    fmla    v19.4s, v20.4s, v4.4s
    stp     q16, q17, [sp, #\c_off0]
    stp     q18, q19, [sp, #\c_off32]
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_tq1_58_lut_a64_neon
    cbz     x0, ASMIE_L(gtq_null)
    cbz     x3, ASMIE_L(gtq_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 0
    sub     sp, sp, #288

    mov     x19, x0                         /* C */
    mov     x20, x1                         /* a_lut */
    mov     x21, x2                         /* b_tiles */
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #7                    /* nb = K / 128 */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]

    cbz     x22, ASMIE_L(gtq_done)
    cbz     x23, ASMIE_L(gtq_done)

    cbnz    x26, ASMIE_L(gtq_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gtq_ldc_ok):
    cbnz    x27, ASMIE_L(gtq_lda_ok)
    mov     x4, #ASMIE_SIZEOF_LUT_TQ1_58
    mul     x27, x24, x4
ASMIE_L(gtq_lda_ok):
    mov     x4, #ASMIE_SIZEOF_TILE_TQ1_58
    mul     x28, x24, x4                    /* strip_bytes = nb * 544 */

    cbz     x24, ASMIE_L(gtq_zero_c)
    cbz     x20, ASMIE_L(gtq_zero_c)
    cbz     x21, ASMIE_L(gtq_zero_c)

    movi    v30.16b, #0x0f                  /* persistent nibble mask */
    mov     x0, #0                          /* i0 = 0 */

ASMIE_ALIGN_LOOP
ASMIE_L(gtq_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs                  /* mr = min(4, M - i0) */

    mov     x2, #0                          /* j0 = 0 (step 16) */
    mov     x15, x21                        /* b_strip ptr */

ASMIE_ALIGN_LOOP
ASMIE_L(gtq_j_loop):
    sub     x3, x23, x2
    cmp     x3, #16
    mov     x4, #16
    csel    x3, x4, x3, hs                  /* nr = min(16, N - j0) */

    /* Zero C_acc[4][16] at [sp + 32..287] */
    movi    v0.4s, #0
    add     x4, sp, #32
    mov     w5, #8
ASMIE_L(gtq_zc_acc):
    stp     q0, q0, [x4], #32
    subs    w5, w5, #1
    b.ne    ASMIE_L(gtq_zc_acc)

    /* Initialize token LUT pointers x6..x9 for tokens 0..3 */
    madd    x6, x0, x27, x20                /* tok 0 */
    add     x7, x6, x27                     /* tok 1 */
    add     x8, x7, x27                     /* tok 2 */
    add     x9, x8, x27                     /* tok 3 */

    mov     x10, x15                        /* tile ptr */
    mov     x11, x24                        /* rem nb */

ASMIE_ALIGN_LOOP
ASMIE_L(gtq_kblk):
    mov     x12, x10                        /* tile.d[0..15] */
    add     x13, x10, #ASMIE_OFF_TQ1_58_TILE_QS
    add     x10, x10, #ASMIE_SIZEOF_TILE_TQ1_58
    ASMIE_A64_PREFETCH_STRM x10, 0

    movi    v8.8h,  #0
    movi    v9.8h,  #0
    movi    v10.8h, #0
    movi    v11.8h, #0
    movi    v12.8h, #0
    movi    v13.8h, #0
    movi    v14.8h, #0
    movi    v15.8h, #0
    mov     w14, #16                        /* 16 pair-groups */

ASMIE_ALIGN_LOOP
ASMIE_L(gtq_g16):
    /* Load & extract weight tile nibbles ONCE for all mr tokens! */
    ldp     q20, q21, [x13], #32
    and     v22.16b, v20.16b, v30.16b
    ushr    v23.16b, v20.16b, #4
    and     v24.16b, v21.16b, v30.16b
    ushr    v25.16b, v21.16b, #4

    V5_TQ_TOK_G16 x6, v8, v9
    cmp     x1, #1
    b.ls    ASMIE_L(gtq_g16_n)
    V5_TQ_TOK_G16 x7, v10, v11
    cmp     x1, #2
    b.ls    ASMIE_L(gtq_g16_n)
    V5_TQ_TOK_G16 x8, v12, v13
    cmp     x1, #3
    b.ls    ASMIE_L(gtq_g16_n)
    V5_TQ_TOK_G16 x9, v14, v15

ASMIE_L(gtq_g16_n):
    subs    w14, w14, #1
    b.ne    ASMIE_L(gtq_g16)

    /* Unpack tile.d[0..15] ONCE into v26..v29 */
    ldp     q24, q25, [x12]
    fcvtl   v26.4s, v24.4h
    fcvtl2  v27.4s, v24.8h
    fcvtl   v28.4s, v25.4h
    fcvtl2  v29.4s, v25.8h

    V5_TQ_TOK_FLUSH x6, v8,  v9,  32,  64
    cmp     x1, #1
    b.ls    ASMIE_L(gtq_kblk_n)
    V5_TQ_TOK_FLUSH x7, v10, v11, 96,  128
    cmp     x1, #2
    b.ls    ASMIE_L(gtq_kblk_n)
    V5_TQ_TOK_FLUSH x8, v12, v13, 160, 192
    cmp     x1, #3
    b.ls    ASMIE_L(gtq_kblk_n)
    V5_TQ_TOK_FLUSH x9, v14, v15, 224, 256

ASMIE_L(gtq_kblk_n):
    subs    x11, x11, #1
    b.ne    ASMIE_L(gtq_kblk)

    /* Store mr x nr tile from [sp + 32] into C[i0..i0+mr-1, j0..j0+nr-1] */
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    add     x5, sp, #32
    mov     x6, x1                          /* row cnt */
    cmp     x3, #16
    b.ne    ASMIE_L(gtq_st_edge)

    tst     w25, #1
    b.ne    ASMIE_L(gtq_st16_acc)
ASMIE_L(gtq_st16):
    ldp     q0, q1, [x5], #32
    ldp     q2, q3, [x5], #32
    stp     q0, q1, [x4, #0]
    stp     q2, q3, [x4, #32]
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gtq_st16)
    b       ASMIE_L(gtq_j_next)

ASMIE_L(gtq_st16_acc):
    ldp     q0, q1, [x5], #32
    ldp     q2, q3, [x5], #32
    ldp     q4, q5, [x4, #0]
    ldp     q6, q7, [x4, #32]
    fadd    v0.4s, v0.4s, v4.4s
    fadd    v1.4s, v1.4s, v5.4s
    fadd    v2.4s, v2.4s, v6.4s
    fadd    v3.4s, v3.4s, v7.4s
    stp     q0, q1, [x4, #0]
    stp     q2, q3, [x4, #32]
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gtq_st16_acc)
    b       ASMIE_L(gtq_j_next)

ASMIE_L(gtq_st_edge):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gtq_se_ca)
ASMIE_L(gtq_se_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gtq_se_c)
    b       ASMIE_L(gtq_se_rn)
ASMIE_L(gtq_se_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gtq_se_ca)
ASMIE_L(gtq_se_rn):
    add     x4, x4, x26
    add     x5, x5, #64
    subs    x6, x6, #1
    b.ne    ASMIE_L(gtq_st_edge)

ASMIE_L(gtq_j_next):
    add     x15, x15, x28                   /* next 16-row tile strip */
    add     x2, x2, #16
    cmp     x2, x23
    b.lo    ASMIE_L(gtq_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gtq_i_loop)
    b       ASMIE_L(gtq_done)

ASMIE_L(gtq_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gtq_done)
    mov     x0, #0
ASMIE_L(gtq_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gtq_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gtq_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gtq_zc_r)

ASMIE_L(gtq_done):
    add     sp, sp, #288
    ASMIE_A64_EPILOGUE 5, 4, 0, 0
ASMIE_L(gtq_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_tq1_58_lut_a64_neon

/* ----------------------------------------------------------------------------
 * 18. Tiled 4x4 MXFP4 x Q8_0 Prefill GEMM (Baseline ARMv8.0 NEON)
 *     void asmie_gemm_tiled_mxfp4_q8_0_a64_neon(float *c, const void *a_q8,
 *                                               const void *b_mxfp4,
 *                                               const asmie_gemm_params_t *p)
 *     Column-oriented FP32 accumulators v8..v11; tbl unpacks B ONCE per 4 A rows!
 * ---------------------------------------------------------------------------- */
.macro V5_NEON4X4_MX_COL b_off, acc, lbl_tag
    ldr     x9, [sp, #\b_off]
    add     x9, x9, x14
    ldrb    w10, [x9, #ASMIE_OFF_MXFP4_E]
    ldur    q25, [x9, #ASMIE_OFF_MXFP4_QS]
    V5_E8M0_HALF_F32 s1, w10, w11, w15, \lbl_tag
    and     v24.16b, v25.16b, v2.16b
    ushr    v25.16b, v25.16b, #4
    tbl     v24.16b, {v3.16b}, v24.16b      /* lo 16 signed int8 (2*E2M1) */
    tbl     v25.16b, {v3.16b}, v25.16b      /* hi 16 signed int8 (2*E2M1) */

    smull   v26.8h, v16.8b,  v24.8b
    smlal2  v26.8h, v16.16b, v24.16b
    smlal   v26.8h, v17.8b,  v25.8b
    smlal2  v26.8h, v17.16b, v25.16b
    saddlp  v26.4s, v26.8h

    smull   v27.8h, v18.8b,  v24.8b
    smlal2  v27.8h, v18.16b, v24.16b
    smlal   v27.8h, v19.8b,  v25.8b
    smlal2  v27.8h, v19.16b, v25.16b
    saddlp  v27.4s, v27.8h

    smull   v28.8h, v20.8b,  v24.8b
    smlal2  v28.8h, v20.16b, v24.16b
    smlal   v28.8h, v21.8b,  v25.8b
    smlal2  v28.8h, v21.16b, v25.16b
    saddlp  v28.4s, v28.8h

    smull   v29.8h, v22.8b,  v24.8b
    smlal2  v29.8h, v22.16b, v24.16b
    smlal   v29.8h, v23.8b,  v25.8b
    smlal2  v29.8h, v23.16b, v25.16b
    saddlp  v29.4s, v29.8h

    addp    v26.4s, v26.4s, v27.4s
    addp    v28.4s, v28.4s, v29.4s
    addp    v26.4s, v26.4s, v28.4s
    scvtf   v26.4s, v26.4s
    fmul    v27.4s, v0.4s, v1.s[0]
    fmla    \acc\().4s, v26.4s, v27.4s
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_mxfp4_q8_0_a64_neon
    cbz     x0, ASMIE_L(gmxn_null)
    cbz     x3, ASMIE_L(gmxn_null)
    ASMIE_A64_PROLOGUE 5, 2, 0, 64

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

    cbz     x22, ASMIE_L(gmxn_done)
    cbz     x23, ASMIE_L(gmxn_done)

    cbnz    x26, ASMIE_L(gmxn_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gmxn_ldc_ok):
    cbnz    x27, ASMIE_L(gmxn_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x27, x24, x4
ASMIE_L(gmxn_lda_ok):
    cbnz    x28, ASMIE_L(gmxn_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_MXFP4
    mul     x28, x24, x4
ASMIE_L(gmxn_ldb_ok):

    cbz     x24, ASMIE_L(gmxn_zero_c)
    cbz     x20, ASMIE_L(gmxn_zero_c)
    cbz     x21, ASMIE_L(gmxn_zero_c)

    movi    v2.16b, #0x0f
    ASMIE_A64_ADR x4, ASMIE_L(v5_mxfp4_e2m1_x2)
    ldr     q3, [x4]

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gmxn_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs

    mov     x2, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gmxn_j_loop):
    sub     x3, x23, x2
    cmp     x3, #4
    mov     x4, #4
    csel    x3, x4, x3, hs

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

    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0
    mov     x12, x24
    mov     x13, #0
    mov     x14, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gmxn_k_loop):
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

    V5_NEON4X4_MX_COL 32, v8,  gmxn_e0
    V5_NEON4X4_MX_COL 40, v9,  gmxn_e1
    V5_NEON4X4_MX_COL 48, v10, gmxn_e2
    V5_NEON4X4_MX_COL 56, v11, gmxn_e3

    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_0
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_MXFP4
    subs    x12, x12, #1
    b.ne    ASMIE_L(gmxn_k_loop)

    /* Transpose 4x4 v8..v11 -> rows 0..3 */
    trn1    v16.4s, v8.4s,  v9.4s
    trn2    v17.4s, v8.4s,  v9.4s
    trn1    v18.4s, v10.4s, v11.4s
    trn2    v19.4s, v10.4s, v11.4s
    trn1    v8.2d,  v16.2d, v18.2d
    trn1    v9.2d,  v17.2d, v19.2d
    trn2    v10.2d, v16.2d, v18.2d
    trn2    v11.2d, v17.2d, v19.2d

    stp     q8,  q9,  [sp, #0]
    stp     q10, q11, [sp, #32]
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    mov     x5, sp
    mov     x6, x1
ASMIE_L(gmxn_st_r):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gmxn_st_ca)
ASMIE_L(gmxn_st_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gmxn_st_c)
    b       ASMIE_L(gmxn_st_rn)
ASMIE_L(gmxn_st_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gmxn_st_ca)
ASMIE_L(gmxn_st_rn):
    add     x4, x4, x26
    add     x5, x5, #16
    subs    x6, x6, #1
    b.ne    ASMIE_L(gmxn_st_r)

    add     x2, x2, #4
    cmp     x2, x23
    b.lo    ASMIE_L(gmxn_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gmxn_i_loop)
    b       ASMIE_L(gmxn_done)

ASMIE_L(gmxn_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gmxn_done)
    mov     x0, #0
ASMIE_L(gmxn_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gmxn_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gmxn_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gmxn_zc_r)

ASMIE_L(gmxn_done):
    ASMIE_A64_EPILOGUE 5, 2, 0, 64
ASMIE_L(gmxn_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_mxfp4_q8_0_a64_neon

/* ----------------------------------------------------------------------------
 * 19. Tiled 4x2 Q4_K x Q8_K Prefill GEMM (Baseline ARMv8.0 NEON)
 *     void asmie_gemm_tiled_q4_k_q8_k_a64_neon(float *c, const void *a_q8k,
 *                                              const void *b_q4k,
 *                                              const asmie_gemm_params_t *p)
 *     Unpacks each Q4_K B block (scales + nibbles) ONCE across 4 A tokens!
 *     Column-oriented accumulators v8 (col0) & v9 (col1); zero M=1..3 cliff.
 * ---------------------------------------------------------------------------- */
.macro V5_NEON_Q4K_4A_DOT b_lo, b_hi, sc_w, acc_v
    smull   v24.8h, v16.8b,  \b_lo\().8b
    smlal2  v24.8h, v16.16b, \b_lo\().16b
    smlal   v24.8h, v17.8b,  \b_hi\().8b
    smlal2  v24.8h, v17.16b, \b_hi\().16b
    saddlp  v24.4s, v24.8h

    smull   v25.8h, v18.8b,  \b_lo\().8b
    smlal2  v25.8h, v18.16b, \b_lo\().16b
    smlal   v25.8h, v19.8b,  \b_hi\().8b
    smlal2  v25.8h, v19.16b, \b_hi\().16b
    saddlp  v25.4s, v25.8h

    smull   v26.8h, v20.8b,  \b_lo\().8b
    smlal2  v26.8h, v20.16b, \b_lo\().16b
    smlal   v26.8h, v21.8b,  \b_hi\().8b
    smlal2  v26.8h, v21.16b, \b_hi\().16b
    saddlp  v26.4s, v26.8h

    smull   v27.8h, v22.8b,  \b_lo\().8b
    smlal2  v27.8h, v22.16b, \b_lo\().16b
    smlal   v27.8h, v23.8b,  \b_hi\().8b
    smlal2  v27.8h, v23.16b, \b_hi\().16b
    saddlp  v27.4s, v27.8h

    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    dup     v25.4s, \sc_w
    mla     \acc_v\().4s, v24.4s, v25.4s
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_k_q8_k_a64_neon
    cbz     x0, ASMIE_L(gq4kn_null)
    cbz     x3, ASMIE_L(gq4kn_null)
    ASMIE_A64_PROLOGUE 5, 4, 1, 64

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #8                    /* nb = K / 256 */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq4kn_done)
    cbz     x23, ASMIE_L(gq4kn_done)

    cbnz    x26, ASMIE_L(gq4kn_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gq4kn_ldc_ok):
    cbnz    x27, ASMIE_L(gq4kn_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_K
    mul     x27, x24, x4
ASMIE_L(gq4kn_lda_ok):
    cbnz    x28, ASMIE_L(gq4kn_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q4_K
    mul     x28, x24, x4
ASMIE_L(gq4kn_ldb_ok):

    cbz     x24, ASMIE_L(gq4kn_zero_c)
    cbz     x20, ASMIE_L(gq4kn_zero_c)
    cbz     x21, ASMIE_L(gq4kn_zero_c)

    movi    v15.16b, #0x0f

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4kn_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs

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

    mov     x2, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4kn_j_loop):
    sub     x3, x23, x2
    cmp     x3, #2
    mov     x4, #2
    csel    x3, x4, x3, hs

    madd    x4, x2, x28, x21
    cmp     x3, #1
    add     x5, x4, x28
    csel    x5, x5, x4, hi
    stp     x4, x5, [sp, #32]

    movi    v8.4s, #0                       /* C[0..3, j0+0] */
    movi    v9.4s, #0                       /* C[0..3, j0+1] */

    mov     x12, x24
    mov     x13, #0                         /* A block byte offset */
    mov     x14, #0                         /* B block byte offset */

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kn_k_loop):
    /* Load 4 A block d_x scales into v14.4s */
    ldp     x4, x5, [sp, #0]
    ldp     x6, x7, [sp, #16]
    add     x4, x4, x13
    add     x5, x5, x13
    add     x6, x6, x13
    add     x7, x7, x13
    ldr     s0, [x4, #ASMIE_OFF_Q8_K_D]
    ldr     s1, [x5, #ASMIE_OFF_Q8_K_D]
    ldr     s2, [x6, #ASMIE_OFF_Q8_K_D]
    ldr     s3, [x7, #ASMIE_OFF_Q8_K_D]
    ins     v14.s[0], v0.s[0]
    ins     v14.s[1], v1.s[0]
    ins     v14.s[2], v2.s[0]
    ins     v14.s[3], v3.s[0]

    movi    v10.4s, #0                      /* sumi_b0[0..3] */
    movi    v11.4s, #0                      /* summ_b0[0..3] */
    movi    v12.4s, #0                      /* sumi_b1[0..3] */
    movi    v13.4s, #0                      /* summ_b1[0..3] */

    ldp     x9, x10, [sp, #32]
    add     x9,  x9,  x14                   /* b0 */
    add     x10, x10, x14                   /* b1 */

    /* Sub-block loop: sb = 0, 2, 4, 6 */
    mov     x11, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4kn_sb):
    /* ---- Even sub-block (lo nibbles of qs[16*sb..16*sb+31]) ---- */
    lsl     x15, x11, #5                    /* 32 * sb = byte off into A.qs */
    add     x15, x15, #ASMIE_OFF_Q8_K_QS
    add     x16, x4, x15
    ldp     q16, q17, [x16]
    add     x16, x5, x15
    ldp     q18, q19, [x16]
    add     x16, x6, x15
    ldp     q20, q21, [x16]
    add     x16, x7, x15
    ldp     q22, q23, [x16]

    /* xsum_even[0..3] in v7.4s from bsums[2*sb, 2*sb+1] */
    lsl     x15, x11, #2                    /* 4 * sb = byte off into bsums */
    add     x15, x15, #ASMIE_OFF_Q8_K_BSUMS
    ldr     s0, [x4, x15]
    ldr     s1, [x5, x15]
    ldr     s2, [x6, x15]
    ldr     s3, [x7, x15]
    ins     v7.s[0], v0.s[0]
    ins     v7.s[1], v1.s[0]
    ins     v7.s[2], v2.s[0]
    ins     v7.s[3], v3.s[0]
    saddlp  v7.4s, v7.8h                    /* xsum_even[a0..a3] */

    /* b0 lo */
    lsl     x15, x11, #4                    /* 16 * sb = 32 * c */
    add     x15, x15, #ASMIE_OFF_Q4_K_QS
    add     x16, x9, x15
    ldp     q0, q1, [x16]
    and     v28.16b, v0.16b, v15.16b
    and     v29.16b, v1.16b, v15.16b
    ushr    v30.16b, v0.16b, #4
    ushr    v31.16b, v1.16b, #4
    add     x16, x9, #ASMIE_OFF_Q4_K_SCALES
    V5_Q4K_UNPACK_SC x16, x11, w17, w8, x15, w30, gq4kn_b0e
    V5_NEON_Q4K_4A_DOT v28, v29, w17, v10
    dup     v25.4s, w8
    mla     v11.4s, v7.4s, v25.4s

    /* b1 lo */
    lsl     x15, x11, #4
    add     x15, x15, #ASMIE_OFF_Q4_K_QS
    add     x16, x10, x15
    ldp     q2, q3, [x16]
    and     v28.16b, v2.16b, v15.16b
    and     v29.16b, v3.16b, v15.16b
    ushr    v4.16b,  v2.16b, #4
    ushr    v5.16b,  v3.16b, #4
    add     x16, x10, #ASMIE_OFF_Q4_K_SCALES
    V5_Q4K_UNPACK_SC x16, x11, w17, w8, x15, w30, gq4kn_b1e
    V5_NEON_Q4K_4A_DOT v28, v29, w17, v12
    dup     v25.4s, w8
    mla     v13.4s, v7.4s, v25.4s

    /* ---- Odd sub-block (hi nibbles already in v30,v31 and v4,v5!) ---- */
    add     x11, x11, #1
    lsl     x15, x11, #5
    add     x15, x15, #ASMIE_OFF_Q8_K_QS
    add     x16, x4, x15
    ldp     q16, q17, [x16]
    add     x16, x5, x15
    ldp     q18, q19, [x16]
    add     x16, x6, x15
    ldp     q20, q21, [x16]
    add     x16, x7, x15
    ldp     q22, q23, [x16]

    lsl     x15, x11, #2
    add     x15, x15, #ASMIE_OFF_Q8_K_BSUMS
    ldr     s0, [x4, x15]
    ldr     s1, [x5, x15]
    ldr     s2, [x6, x15]
    ldr     s3, [x7, x15]
    ins     v7.s[0], v0.s[0]
    ins     v7.s[1], v1.s[0]
    ins     v7.s[2], v2.s[0]
    ins     v7.s[3], v3.s[0]
    saddlp  v7.4s, v7.8h

    /* b0 hi (v30, v31) */
    add     x16, x9, #ASMIE_OFF_Q4_K_SCALES
    V5_Q4K_UNPACK_SC x16, x11, w17, w8, x15, w30, gq4kn_b0o
    V5_NEON_Q4K_4A_DOT v30, v31, w17, v10
    dup     v25.4s, w8
    mla     v11.4s, v7.4s, v25.4s

    /* b1 hi (v4, v5) */
    add     x16, x10, #ASMIE_OFF_Q4_K_SCALES
    V5_Q4K_UNPACK_SC x16, x11, w17, w8, x15, w30, gq4kn_b1o
    V5_NEON_Q4K_4A_DOT v4, v5, w17, v12
    dup     v25.4s, w8
    mla     v13.4s, v7.4s, v25.4s

    add     x11, x11, #1
    cmp     x11, #8
    b.lo    ASMIE_L(gq4kn_sb)

    /* Finalize 256-elem block into v8 (col0) and v9 (col1) */
    ldr     h0, [x9, #ASMIE_OFF_Q4_K_D]
    fcvt    s0, h0
    ldr     h1, [x9, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s1, h1
    scvtf   v10.4s, v10.4s
    scvtf   v11.4s, v11.4s
    fmul    v10.4s, v10.4s, v0.s[0]
    fmls    v10.4s, v11.4s, v1.s[0]
    fmla    v8.4s,  v10.4s, v14.4s

    ldr     h0, [x10, #ASMIE_OFF_Q4_K_D]
    fcvt    s0, h0
    ldr     h1, [x10, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s1, h1
    scvtf   v12.4s, v12.4s
    scvtf   v13.4s, v13.4s
    fmul    v12.4s, v12.4s, v0.s[0]
    fmls    v12.4s, v13.4s, v1.s[0]
    fmla    v9.4s,  v12.4s, v14.4s

    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_K
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_Q4_K
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq4kn_k_loop)

    /* Transpose 4x2 (v8, v9) -> store mr x nr into C */
    zip1    v16.4s, v8.4s, v9.4s            /* [c00,c01, c10,c11] */
    zip2    v17.4s, v8.4s, v9.4s            /* [c20,c21, c30,c31] */
    stp     q16, q17, [sp, #32]             /* 4 rows x 2 floats (stride 8B) */
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    add     x5, sp, #32
    mov     x6, x1
ASMIE_L(gq4kn_st_r):
    cmp     x3, #2
    b.lo    ASMIE_L(gq4kn_st1)
    ldr     d0, [x5], #8
    tst     w25, #1
    b.eq    ASMIE_L(gq4kn_st2_w)
    ldr     d1, [x4]
    fadd    v0.2s, v0.2s, v1.2s
ASMIE_L(gq4kn_st2_w):
    str     d0, [x4]
    b       ASMIE_L(gq4kn_st_rn)
ASMIE_L(gq4kn_st1):
    ldr     s0, [x5], #8
    tst     w25, #1
    b.eq    ASMIE_L(gq4kn_st1_w)
    ldr     s1, [x4]
    fadd    s0, s0, s1
ASMIE_L(gq4kn_st1_w):
    str     s0, [x4]
ASMIE_L(gq4kn_st_rn):
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4kn_st_r)

    add     x2, x2, #2
    cmp     x2, x23
    b.lo    ASMIE_L(gq4kn_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gq4kn_i_loop)
    b       ASMIE_L(gq4kn_done)

ASMIE_L(gq4kn_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gq4kn_done)
    mov     x0, #0
ASMIE_L(gq4kn_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gq4kn_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gq4kn_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gq4kn_zc_r)

ASMIE_L(gq4kn_done):
    ASMIE_A64_EPILOGUE 5, 4, 1, 64
ASMIE_L(gq4kn_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q4_k_q8_k_a64_neon

/* ----------------------------------------------------------------------------
 * 20. Tiled 4x2 Q6_K x Q8_K Prefill GEMM (Baseline ARMv8.0 NEON)
 *     void asmie_gemm_tiled_q6_k_q8_k_a64_neon(float *c, const void *a_q8k,
 *                                              const void *b_q6k,
 *                                              const asmie_gemm_params_t *p)
 *     Unpacks 6-bit Q6_K weights ONCE per 4 A tokens; handles M=1..3 & N tails!
 * ---------------------------------------------------------------------------- */
.macro V5_NEON_Q6K_16_4A q_w, a_off, sc_p, sc_off, acc_v
    ldr     q24, [x4, #\a_off]
    ldr     q25, [x5, #\a_off]
    ldr     q26, [x6, #\a_off]
    ldr     q27, [x7, #\a_off]

    smull   v28.8h, \q_w\().8b,  v24.8b
    smlal2  v28.8h, \q_w\().16b, v24.16b
    saddlp  v28.4s, v28.8h

    smull   v29.8h, \q_w\().8b,  v25.8b
    smlal2  v29.8h, \q_w\().16b, v25.16b
    saddlp  v29.4s, v29.8h

    smull   v30.8h, \q_w\().8b,  v26.8b
    smlal2  v30.8h, \q_w\().16b, v26.16b
    saddlp  v30.4s, v30.8h

    smull   v31.8h, \q_w\().8b,  v27.8b
    smlal2  v31.8h, \q_w\().16b, v27.16b
    saddlp  v31.4s, v31.8h

    addp    v28.4s, v28.4s, v29.4s
    addp    v30.4s, v30.4s, v31.4s
    addp    v28.4s, v28.4s, v30.4s
    ldrsb   w17, [\sc_p, #\sc_off]
    dup     v29.4s, w17
    mla     \acc_v\().4s, v28.4s, v29.4s
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q6_k_q8_k_a64_neon
    cbz     x0, ASMIE_L(gq6kn_null)
    cbz     x3, ASMIE_L(gq6kn_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 64

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #8                    /* nb = K / 256 */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq6kn_done)
    cbz     x23, ASMIE_L(gq6kn_done)

    cbnz    x26, ASMIE_L(gq6kn_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gq6kn_ldc_ok):
    cbnz    x27, ASMIE_L(gq6kn_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_K
    mul     x27, x24, x4
ASMIE_L(gq6kn_lda_ok):
    cbnz    x28, ASMIE_L(gq6kn_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q6_K
    mul     x28, x24, x4
ASMIE_L(gq6kn_ldb_ok):

    cbz     x24, ASMIE_L(gq6kn_zero_c)
    cbz     x20, ASMIE_L(gq6kn_zero_c)
    cbz     x21, ASMIE_L(gq6kn_zero_c)

    movi    v12.16b, #0x0f
    movi    v13.16b, #0x03
    movi    v14.16b, #32

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kn_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs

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

    mov     x2, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kn_j_loop):
    sub     x3, x23, x2
    cmp     x3, #2
    mov     x4, #2
    csel    x3, x4, x3, hs

    madd    x4, x2, x28, x21
    cmp     x3, #1
    add     x5, x4, x28
    csel    x5, x5, x4, hi
    stp     x4, x5, [sp, #32]

    movi    v8.4s, #0
    movi    v9.4s, #0
    mov     x12, x24
    mov     x13, #0
    mov     x14, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gq6kn_k_loop):
    ldp     x4, x5, [sp, #0]
    ldp     x6, x7, [sp, #16]
    add     x4, x4, x13
    add     x5, x5, x13
    add     x6, x6, x13
    add     x7, x7, x13
    ldr     s0, [x4, #ASMIE_OFF_Q8_K_D]
    ldr     s1, [x5, #ASMIE_OFF_Q8_K_D]
    ldr     s2, [x6, #ASMIE_OFF_Q8_K_D]
    ldr     s3, [x7, #ASMIE_OFF_Q8_K_D]
    ins     v15.s[0], v0.s[0]
    ins     v15.s[1], v1.s[0]
    ins     v15.s[2], v2.s[0]
    ins     v15.s[3], v3.s[0]
    add     x4, x4, #ASMIE_OFF_Q8_K_QS
    add     x5, x5, #ASMIE_OFF_Q8_K_QS
    add     x6, x6, #ASMIE_OFF_Q8_K_QS
    add     x7, x7, #ASMIE_OFF_Q8_K_QS

    /* Process col 0 then col 1 cleanly */
    mov     w15, #0                         /* col idx 0 or 1 */
ASMIE_L(gq6kn_col):
    add     x9, sp, #32
    ldr     x9, [x9, x15, lsl #3]
    add     x9, x9, x14                     /* b_blk */
    ldr     h0, [x9, #ASMIE_OFF_Q6_K_D]
    fcvt    s0, h0                          /* d_b */
    mov     x10, x9                         /* ql */
    add     x11, x9, #ASMIE_OFF_Q6_K_QH     /* qh */
    add     x16, x9, #ASMIE_OFF_Q6_K_SCALES /* sc */

    movi    v10.4s, #0                      /* sumi[0..3] */
    mov     w8, #2                          /* 2 halves of 128 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kn_half):
    mov     w9, #2                          /* 2 parts of 16 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kn_part):
    ldr     q16, [x10]
    ldr     q17, [x10, #32]
    ldr     q18, [x11]

    and     v19.16b, v16.16b, v12.16b
    and     v23.16b, v18.16b, v13.16b
    shl     v23.16b, v23.16b, #4
    orr     v19.16b, v19.16b, v23.16b
    sub     v19.16b, v19.16b, v14.16b       /* q1 */

    and     v20.16b, v17.16b, v12.16b
    ushr    v23.16b, v18.16b, #2
    and     v23.16b, v23.16b, v13.16b
    shl     v23.16b, v23.16b, #4
    orr     v20.16b, v20.16b, v23.16b
    sub     v20.16b, v20.16b, v14.16b       /* q2 */

    ushr    v21.16b, v16.16b, #4
    ushr    v23.16b, v18.16b, #4
    and     v23.16b, v23.16b, v13.16b
    shl     v23.16b, v23.16b, #4
    orr     v21.16b, v21.16b, v23.16b
    sub     v21.16b, v21.16b, v14.16b       /* q3 */

    ushr    v22.16b, v17.16b, #4
    ushr    v23.16b, v18.16b, #6
    shl     v23.16b, v23.16b, #4
    orr     v22.16b, v22.16b, v23.16b
    sub     v22.16b, v22.16b, v14.16b       /* q4 */

    V5_NEON_Q6K_16_4A v19, 0,  x16, 0, v10
    V5_NEON_Q6K_16_4A v20, 32, x16, 2, v10
    V5_NEON_Q6K_16_4A v21, 64, x16, 4, v10
    V5_NEON_Q6K_16_4A v22, 96, x16, 6, v10

    add     x10, x10, #16
    add     x11, x11, #16
    add     x16, x16, #1
    add     x4,  x4,  #16
    add     x5,  x5,  #16
    add     x6,  x6,  #16
    add     x7,  x7,  #16
    subs    w9, w9, #1
    b.ne    ASMIE_L(gq6kn_part)

    add     x10, x10, #32
    add     x16, x16, #6
    add     x4,  x4,  #96
    add     x5,  x5,  #96
    add     x6,  x6,  #96
    add     x7,  x7,  #96
    subs    w8, w8, #1
    b.ne    ASMIE_L(gq6kn_half)

    /* Reset x4..x7 back by 256B for col 1 */
    sub     x4, x4, #256
    sub     x5, x5, #256
    sub     x6, x6, #256
    sub     x7, x7, #256

    scvtf   v10.4s, v10.4s
    fmul    v11.4s, v15.4s, v0.s[0]
    cbnz    w15, ASMIE_L(gq6kn_acc1)
    fmla    v8.4s, v10.4s, v11.4s
    mov     w15, #1
    cmp     x3, #2
    b.hs    ASMIE_L(gq6kn_col)
    b       ASMIE_L(gq6kn_kn)
ASMIE_L(gq6kn_acc1):
    fmla    v9.4s, v10.4s, v11.4s

ASMIE_L(gq6kn_kn):
    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_K
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_Q6_K
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq6kn_k_loop)

    zip1    v16.4s, v8.4s, v9.4s
    zip2    v17.4s, v8.4s, v9.4s
    stp     q16, q17, [sp, #32]
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    add     x5, sp, #32
    mov     x6, x1
ASMIE_L(gq6kn_st_r):
    cmp     x3, #2
    b.lo    ASMIE_L(gq6kn_st1)
    ldr     d0, [x5], #8
    tst     w25, #1
    b.eq    ASMIE_L(gq6kn_st2_w)
    ldr     d1, [x4]
    fadd    v0.2s, v0.2s, v1.2s
ASMIE_L(gq6kn_st2_w):
    str     d0, [x4]
    b       ASMIE_L(gq6kn_st_rn)
ASMIE_L(gq6kn_st1):
    ldr     s0, [x5], #8
    tst     w25, #1
    b.eq    ASMIE_L(gq6kn_st1_w)
    ldr     s1, [x4]
    fadd    s0, s0, s1
ASMIE_L(gq6kn_st1_w):
    str     s0, [x4]
ASMIE_L(gq6kn_st_rn):
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq6kn_st_r)

    add     x2, x2, #2
    cmp     x2, x23
    b.lo    ASMIE_L(gq6kn_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gq6kn_i_loop)
    b       ASMIE_L(gq6kn_done)

ASMIE_L(gq6kn_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gq6kn_done)
    mov     x0, #0
ASMIE_L(gq6kn_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gq6kn_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gq6kn_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gq6kn_zc_r)

ASMIE_L(gq6kn_done):
    ASMIE_A64_EPILOGUE 5, 4, 0, 64
ASMIE_L(gq6kn_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q6_k_q8_k_a64_neon

/* ============================================================================
 * PART 2: DOTPROD EXTENSION (.arch_extension dotprod: sdot 16 MACs/insn!)
 * ============================================================================ */
ASMIE_A64_EXT_DOTPROD

/* ----------------------------------------------------------------------------
 * 21. Repacked Q4_0_R4 x Q8_0 GEMV (DotProd sdot, 72B single sequential stream)
 *     void asmie_gemv_q4_0_r4_q8_0_a64_dotprod(float *y, const void *w_r4,
 *                                              const void *x_q8, size_t m, size_t k)
 * ---------------------------------------------------------------------------- */
.macro V5_DOT_Q4_ROW v_w, v_out
    and     v20.16b, \v_w\().16b, v28.16b
    ushr    v21.16b, \v_w\().16b, #4
    sub     v20.16b, v20.16b, v29.16b
    sub     v21.16b, v21.16b, v29.16b
    movi    \v_out\().4s, #0
    sdot    \v_out\().4s, v20.16b, v5.16b
    sdot    \v_out\().4s, v21.16b, v6.16b
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_r4_q8_0_a64_dotprod
    cbz     x0, ASMIE_L(gr4d_ret)
    cbz     x3, ASMIE_L(gr4d_ret)
    lsr     x4, x4, #5
    cbz     x4, ASMIE_L(gr4d_zero)
    cbz     x1, ASMIE_L(gr4d_zero)
    cbz     x2, ASMIE_L(gr4d_zero)

    movi    v28.16b, #0x0f
    movi    v29.16b, #8

ASMIE_ALIGN_LOOP
ASMIE_L(gr4d_grp):
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gr4d_blk):
    ASMIE_A64_PREFETCH_STRM x1, 144
    ldr     d7, [x1], #8
    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    fcvtl   v7.4s, v7.4h

    ldr     h4, [x5], #2
    fcvt    s4, h4
    ldp     q5, q6, [x5], #32
    fmul    v7.4s, v7.4s, v4.s[0]

    V5_DOT_Q4_ROW v16, v24
    V5_DOT_Q4_ROW v17, v25
    V5_DOT_Q4_ROW v18, v26
    V5_DOT_Q4_ROW v19, v27
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v7.4s

    subs    x6, x6, #1
    b.ne    ASMIE_L(gr4d_blk)

    cmp     x3, #4
    b.lo    ASMIE_L(gr4d_tail)
    str     q0, [x0], #16
    subs    x3, x3, #4
    b.ne    ASMIE_L(gr4d_grp)
    ret

ASMIE_L(gr4d_tail):
    sub     sp, sp, #16
    str     q0, [sp]
    mov     x7, sp
ASMIE_L(gr4d_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gr4d_tl)
    add     sp, sp, #16
    ret

ASMIE_L(gr4d_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gr4d_zero)
ASMIE_L(gr4d_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q4_0_r4_q8_0_a64_dotprod

/* ----------------------------------------------------------------------------
 * 22. Repacked Q4_0_R8 x Q8_0 GEMV (DotProd sdot, 144B 8-row sequential stream)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_r8_q8_0_a64_dotprod
    cbz     x0, ASMIE_L(gr8d_ret)
    cbz     x3, ASMIE_L(gr8d_ret)
    lsr     x4, x4, #5
    cbz     x4, ASMIE_L(gr8d_zero)
    cbz     x1, ASMIE_L(gr8d_zero)
    cbz     x2, ASMIE_L(gr8d_zero)

    movi    v28.16b, #0x0f
    movi    v29.16b, #8

ASMIE_ALIGN_LOOP
ASMIE_L(gr8d_grp):
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0
    movi    v1.4s, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gr8d_blk):
    ASMIE_A64_PREFETCH_STRM x1, 288
    ldr     q7, [x1], #16
    fcvtl   v2.4s,  v7.4h
    fcvtl2  v3.4s,  v7.8h

    ldr     h4, [x5], #2
    fcvt    s4, h4
    ldp     q5, q6, [x5], #32
    fmul    v2.4s, v2.4s, v4.s[0]
    fmul    v3.4s, v3.4s, v4.s[0]

    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    V5_DOT_Q4_ROW v16, v24
    V5_DOT_Q4_ROW v17, v25
    V5_DOT_Q4_ROW v18, v26
    V5_DOT_Q4_ROW v19, v27
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v2.4s

    ldp     q16, q17, [x1], #32
    ldp     q18, q19, [x1], #32
    V5_DOT_Q4_ROW v16, v24
    V5_DOT_Q4_ROW v17, v25
    V5_DOT_Q4_ROW v18, v26
    V5_DOT_Q4_ROW v19, v27
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v1.4s, v24.4s, v3.4s

    subs    x6, x6, #1
    b.ne    ASMIE_L(gr8d_blk)

    cmp     x3, #8
    b.lo    ASMIE_L(gr8d_tail)
    stp     q0, q1, [x0], #32
    subs    x3, x3, #8
    b.ne    ASMIE_L(gr8d_grp)
    ret

ASMIE_L(gr8d_tail):
    sub     sp, sp, #32
    stp     q0, q1, [sp]
    mov     x7, sp
ASMIE_L(gr8d_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gr8d_tl)
    add     sp, sp, #32
    ret

ASMIE_L(gr8d_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gr8d_zero)
ASMIE_L(gr8d_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q4_0_r8_q8_0_a64_dotprod

/* ----------------------------------------------------------------------------
 * 23. Repacked Q8_0_R8 x Q8_0 GEMV (DotProd sdot, 272B 8-row sequential stream)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_r8_q8_0_a64_dotprod
    cbz     x0, ASMIE_L(gq8r8d_ret)
    cbz     x3, ASMIE_L(gq8r8d_ret)
    lsr     x4, x4, #5
    cbz     x4, ASMIE_L(gq8r8d_zero)
    cbz     x1, ASMIE_L(gq8r8d_zero)
    cbz     x2, ASMIE_L(gq8r8d_zero)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8r8d_grp):
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0
    movi    v1.4s, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gq8r8d_blk):
    ASMIE_A64_PREFETCH_STRM x1, 272
    ldr     q7, [x1], #16
    fcvtl   v2.4s,  v7.4h
    fcvtl2  v3.4s,  v7.8h

    ldr     h4, [x5], #2
    fcvt    s4, h4
    ldp     q5, q6, [x5], #32
    fmul    v2.4s, v2.4s, v4.s[0]
    fmul    v3.4s, v3.4s, v4.s[0]

    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    ldp     q16, q17, [x1], #32
    sdot    v24.4s, v16.16b, v5.16b
    sdot    v24.4s, v17.16b, v6.16b
    ldp     q18, q19, [x1], #32
    sdot    v25.4s, v18.16b, v5.16b
    sdot    v25.4s, v19.16b, v6.16b
    ldp     q20, q21, [x1], #32
    sdot    v26.4s, v20.16b, v5.16b
    sdot    v26.4s, v21.16b, v6.16b
    ldp     q22, q23, [x1], #32
    sdot    v27.4s, v22.16b, v5.16b
    sdot    v27.4s, v23.16b, v6.16b
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v0.4s, v24.4s, v2.4s

    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    ldp     q16, q17, [x1], #32
    sdot    v24.4s, v16.16b, v5.16b
    sdot    v24.4s, v17.16b, v6.16b
    ldp     q18, q19, [x1], #32
    sdot    v25.4s, v18.16b, v5.16b
    sdot    v25.4s, v19.16b, v6.16b
    ldp     q20, q21, [x1], #32
    sdot    v26.4s, v20.16b, v5.16b
    sdot    v26.4s, v21.16b, v6.16b
    ldp     q22, q23, [x1], #32
    sdot    v27.4s, v22.16b, v5.16b
    sdot    v27.4s, v23.16b, v6.16b
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    scvtf   v24.4s, v24.4s
    fmla    v1.4s, v24.4s, v3.4s

    subs    x6, x6, #1
    b.ne    ASMIE_L(gq8r8d_blk)

    cmp     x3, #8
    b.lo    ASMIE_L(gq8r8d_tail)
    stp     q0, q1, [x0], #32
    subs    x3, x3, #8
    b.ne    ASMIE_L(gq8r8d_grp)
    ret

ASMIE_L(gq8r8d_tail):
    sub     sp, sp, #32
    stp     q0, q1, [sp]
    mov     x7, sp
ASMIE_L(gq8r8d_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq8r8d_tl)
    add     sp, sp, #32
    ret

ASMIE_L(gq8r8d_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq8r8d_zero)
ASMIE_L(gq8r8d_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q8_0_r8_q8_0_a64_dotprod

/* ----------------------------------------------------------------------------
 * 24. Repacked Q4_K_R4 x Q8_K GEMV (DotProd sdot, 608B 4-row, 0 scale unpack!)
 * ---------------------------------------------------------------------------- */
.macro V5_DOT_Q4K_CHUNK_ROW qs_reg, sc_base, sc_off, acc_w
    ldp     q16, q17, [\qs_reg]
    and     v18.16b, v16.16b, v28.16b
    and     v19.16b, v17.16b, v28.16b
    ushr    v20.16b, v16.16b, #4
    ushr    v21.16b, v17.16b, #4

    movi    v22.4s, #0
    sdot    v22.4s, v18.16b, v4.16b
    sdot    v22.4s, v19.16b, v5.16b
    addv    s22, v22.4s
    fmov    w17, s22
    ldrb    w8, [\sc_base, #\sc_off]
    madd    \acc_w, w8, w17, \acc_w

    movi    v22.4s, #0
    sdot    v22.4s, v20.16b, v6.16b
    sdot    v22.4s, v21.16b, v7.16b
    addv    s22, v22.4s
    fmov    w17, s22
    ldrb    w8, [\sc_base, #(\sc_off + 1)]
    madd    \acc_w, w8, w17, \acc_w
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_r4_q8_k_a64_dotprod
    cbz     x0, ASMIE_L(gq4kr4d_ret)
    cbz     x3, ASMIE_L(gq4kr4d_ret)
    lsr     x4, x4, #8
    cbz     x4, ASMIE_L(gq4kr4d_zero)
    cbz     x1, ASMIE_L(gq4kr4d_zero)
    cbz     x2, ASMIE_L(gq4kr4d_zero)

    movi    v28.16b, #0x0f

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr4d_grp):
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr4d_blk):
    ASMIE_A64_PREFETCH_STRM x1, 608
    ldr     s3, [x5, #ASMIE_OFF_Q8_K_D]
    add     x9, x5, #ASMIE_OFF_Q8_K_QS
    add     x10, x5, #ASMIE_OFF_Q8_K_BSUMS
    ldp     q26, q27, [x10]
    saddlp  v26.4s, v26.8h
    saddlp  v27.4s, v27.8h
    add     x5, x5, #ASMIE_SIZEOF_BLOCK_Q8_K

    add     x10, x1, #48
    V5_Q4K_ROW_SUMMIN x10, 0,  w12
    V5_Q4K_ROW_SUMMIN x10, 8,  w13
    V5_Q4K_ROW_SUMMIN x10, 16, w14
    V5_Q4K_ROW_SUMMIN x10, 24, w15
    ins     v25.s[0], w12
    ins     v25.s[1], w13
    ins     v25.s[2], w14
    ins     v25.s[3], w15

    mov     w12, #0
    mov     w13, #0
    mov     w14, #0
    mov     w15, #0
    add     x10, x1, #16
    add     x7,  x1, #80
    mov     w16, #4

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr4d_c):
    ldp     q4, q5, [x9], #32
    ldp     q6, q7, [x9], #32

    V5_DOT_Q4K_CHUNK_ROW x7, x10, 0, w12
    add     x11, x7, #128
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 8, w13
    add     x11, x7, #256
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 16, w14
    add     x11, x7, #384
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 24, w15

    add     x7,  x7,  #32
    add     x10, x10, #2
    subs    w16, w16, #1
    b.ne    ASMIE_L(gq4kr4d_c)

    ins     v24.s[0], w12
    ins     v24.s[1], w13
    ins     v24.s[2], w14
    ins     v24.s[3], w15
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s

    ldp     d16, d17, [x1]
    add     x1, x1, #608
    fcvtl   v16.4s, v16.4h
    fcvtl   v17.4s, v17.4h
    fmul    v24.4s, v24.4s, v16.4s
    fmls    v24.4s, v25.4s, v17.4s
    fmla    v0.4s,  v24.4s, v3.s[0]

    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4kr4d_blk)

    cmp     x3, #4
    b.lo    ASMIE_L(gq4kr4d_tail)
    str     q0, [x0], #16
    subs    x3, x3, #4
    b.ne    ASMIE_L(gq4kr4d_grp)
    ret

ASMIE_L(gq4kr4d_tail):
    sub     sp, sp, #16
    str     q0, [sp]
    mov     x7, sp
ASMIE_L(gq4kr4d_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4kr4d_tl)
    add     sp, sp, #16
    ret

ASMIE_L(gq4kr4d_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4kr4d_zero)
ASMIE_L(gq4kr4d_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q4_k_r4_q8_k_a64_dotprod

/* ----------------------------------------------------------------------------
 * 25. Repacked Q4_K_R8 x Q8_K GEMV (DotProd sdot, 1216B 8-row, 0 scale unpack!)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_r8_q8_k_a64_dotprod
    cbz     x0, ASMIE_L(gq4kr8d_ret)
    cbz     x3, ASMIE_L(gq4kr8d_ret)
    lsr     x4, x4, #8
    cbz     x4, ASMIE_L(gq4kr8d_zero)
    cbz     x1, ASMIE_L(gq4kr8d_zero)
    cbz     x2, ASMIE_L(gq4kr8d_zero)

    ASMIE_A64_PROLOGUE 2, 0, 0, 32
    movi    v28.16b, #0x0f

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr8d_grp):
    mov     x5, x2
    mov     x6, x4
    movi    v0.4s, #0
    movi    v1.4s, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr8d_blk):
    ASMIE_A64_PREFETCH_STRM x1, 608
    ldr     s3, [x5, #ASMIE_OFF_Q8_K_D]
    add     x9, x5, #ASMIE_OFF_Q8_K_QS
    add     x10, x5, #ASMIE_OFF_Q8_K_BSUMS
    ldp     q26, q27, [x10]
    saddlp  v26.4s, v26.8h
    saddlp  v27.4s, v27.8h
    add     x5, x5, #ASMIE_SIZEOF_BLOCK_Q8_K

    add     x10, x1, #96
    V5_Q4K_ROW_SUMMIN x10, 0,  w12
    V5_Q4K_ROW_SUMMIN x10, 8,  w13
    V5_Q4K_ROW_SUMMIN x10, 16, w14
    V5_Q4K_ROW_SUMMIN x10, 24, w15
    ins     v2.s[0], w12
    ins     v2.s[1], w13
    ins     v2.s[2], w14
    ins     v2.s[3], w15
    V5_Q4K_ROW_SUMMIN x10, 32, w12
    V5_Q4K_ROW_SUMMIN x10, 40, w13
    V5_Q4K_ROW_SUMMIN x10, 48, w14
    V5_Q4K_ROW_SUMMIN x10, 56, w15
    ins     v25.s[0], w12
    ins     v25.s[1], w13
    ins     v25.s[2], w14
    ins     v25.s[3], w15

    mov     w12, #0
    mov     w13, #0
    mov     w14, #0
    mov     w15, #0
    mov     w19, #0
    mov     w20, #0
    mov     w21, #0
    mov     w22, #0
    add     x10, x1, #32
    add     x7,  x1, #160
    mov     w16, #4

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kr8d_c):
    ldp     q4, q5, [x9], #32
    ldp     q6, q7, [x9], #32

    V5_DOT_Q4K_CHUNK_ROW x7, x10, 0, w12
    add     x11, x7, #128
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 8, w13
    add     x11, x7, #256
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 16, w14
    add     x11, x7, #384
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 24, w15
    add     x11, x7, #512
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 32, w19
    add     x11, x7, #640
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 40, w20
    add     x11, x7, #768
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 48, w21
    add     x11, x7, #896
    V5_DOT_Q4K_CHUNK_ROW x11, x10, 56, w22

    add     x7,  x7,  #32
    add     x10, x10, #2
    subs    w16, w16, #1
    b.ne    ASMIE_L(gq4kr8d_c)

    ins     v24.s[0], w12
    ins     v24.s[1], w13
    ins     v24.s[2], w14
    ins     v24.s[3], w15
    scvtf   v24.4s, v24.4s
    scvtf   v2.4s,  v2.4s
    ldp     q16, q17, [x1]
    add     x1, x1, #1216
    fcvtl   v18.4s, v16.4h
    fcvtl   v19.4s, v17.4h
    fmul    v24.4s, v24.4s, v18.4s
    fmls    v24.4s, v2.4s,  v19.4s
    fmla    v0.4s,  v24.4s, v3.s[0]

    ins     v24.s[0], w19
    ins     v24.s[1], w20
    ins     v24.s[2], w21
    ins     v24.s[3], w22
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    fcvtl2  v18.4s, v16.8h
    fcvtl2  v19.4s, v17.8h
    fmul    v24.4s, v24.4s, v18.4s
    fmls    v24.4s, v25.4s, v19.4s
    fmla    v1.4s,  v24.4s, v3.s[0]

    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4kr8d_blk)

    cmp     x3, #8
    b.lo    ASMIE_L(gq4kr8d_tail)
    stp     q0, q1, [x0], #32
    subs    x3, x3, #8
    b.ne    ASMIE_L(gq4kr8d_grp)
    ASMIE_A64_EPILOGUE 2, 0, 0, 32

ASMIE_L(gq4kr8d_tail):
    stp     q0, q1, [sp]
    mov     x7, sp
ASMIE_L(gq4kr8d_tl):
    ldr     w9, [x7], #4
    str     w9, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4kr8d_tl)
    ASMIE_A64_EPILOGUE 2, 0, 0, 32

ASMIE_L(gq4kr8d_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gq4kr8d_zero)
ASMIE_L(gq4kr8d_ret):
    ret
ASMIE_FUNC_END asmie_gemv_q4_k_r8_q8_k_a64_dotprod

/* ----------------------------------------------------------------------------
 * 26. Integer MXFP4 x Q8_0 GEMV (DotProd tbl E2M1*2 + sdot, 4-row unrolled!)
 *     void asmie_gemv_mxfp4_q8_0_a64_dotprod(float *y, const void *w_mxfp4,
 *                                            const void *x_q8, size_t m, size_t k)
 * ---------------------------------------------------------------------------- */
.macro V5_DOT_MXFP4_ROW wptr, acc, lbl_tag
    ldrb    w13, [\wptr, #ASMIE_OFF_MXFP4_E]
    ldur    q16, [\wptr, #ASMIE_OFF_MXFP4_QS]
    add     \wptr, \wptr, #ASMIE_SIZEOF_BLOCK_MXFP4
    V5_E8M0_HALF_F32 s7, w13, w14, w15, \lbl_tag
    fmul    s7, s7, s4
    and     v17.16b, v16.16b, v29.16b
    ushr    v16.16b, v16.16b, #4
    tbl     v17.16b, {v30.16b}, v17.16b
    tbl     v16.16b, {v30.16b}, v16.16b
    movi    v19.4s, #0
    sdot    v19.4s, v17.16b, v5.16b
    sdot    v19.4s, v16.16b, v6.16b
    scvtf   v19.4s, v19.4s
    fmla    \acc\().4s, v19.4s, v7.s[0]
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_mxfp4_q8_0_a64_dotprod
    cbz     x0, ASMIE_L(gmxfq8d_ret)
    cbz     x3, ASMIE_L(gmxfq8d_ret)
    lsr     x4, x4, #5
    cbz     x4, ASMIE_L(gmxfq8d_zero)
    cbz     x1, ASMIE_L(gmxfq8d_zero)
    cbz     x2, ASMIE_L(gmxfq8d_zero)

    mov     x5, #ASMIE_SIZEOF_BLOCK_MXFP4
    mul     x5, x4, x5
    ASMIE_A64_ADR x6, ASMIE_L(v5_mxfp4_e2m1_x2)
    ldr     q30, [x6]
    movi    v29.16b, #0x0f

    cmp     x3, #4
    b.lo    ASMIE_L(gmxfq8d_r1)
ASMIE_ALIGN_LOOP
ASMIE_L(gmxfq8d_r4):
    mov     x6,  x1
    add     x7,  x6,  x5
    add     x9,  x7,  x5
    add     x10, x9,  x5
    add     x1,  x10, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gmxfq8d_r4_b):
    ASMIE_A64_PREFETCH_STRM x6,  64
    ASMIE_A64_PREFETCH_STRM x7,  64
    ASMIE_A64_PREFETCH_STRM x9,  64
    ASMIE_A64_PREFETCH_STRM x10, 64
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32
    V5_DOT_MXFP4_ROW x6,  v0, gmxfq8d_e0
    V5_DOT_MXFP4_ROW x7,  v1, gmxfq8d_e1
    V5_DOT_MXFP4_ROW x9,  v2, gmxfq8d_e2
    V5_DOT_MXFP4_ROW x10, v3, gmxfq8d_e3
    subs    x12, x12, #1
    b.ne    ASMIE_L(gmxfq8d_r4_b)

    faddp   v0.4s, v0.4s, v1.4s
    faddp   v2.4s, v2.4s, v3.4s
    faddp   v0.4s, v0.4s, v2.4s
    str     q0, [x0], #16
    sub     x3, x3, #4
    cmp     x3, #4
    b.hs    ASMIE_L(gmxfq8d_r4)

ASMIE_L(gmxfq8d_r1):
    cbz     x3, ASMIE_L(gmxfq8d_ret)
ASMIE_ALIGN_LOOP
ASMIE_L(gmxfq8d_r1_l):
    mov     x6,  x1
    add     x1,  x1, x5
    mov     x11, x2
    mov     x12, x4
    movi    v0.4s, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gmxfq8d_r1_b):
    ldr     h4, [x11], #2
    fcvt    s4, h4
    ldp     q5, q6, [x11], #32
    V5_DOT_MXFP4_ROW x6, v0, gmxfq8d_e4
    subs    x12, x12, #1
    b.ne    ASMIE_L(gmxfq8d_r1_b)
    faddp   v0.4s, v0.4s, v0.4s
    faddp   s0, v0.2s
    str     s0, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gmxfq8d_r1_l)
    ret

ASMIE_L(gmxfq8d_zero):
    str     wzr, [x0], #4
    subs    x3, x3, #1
    b.ne    ASMIE_L(gmxfq8d_zero)
ASMIE_L(gmxfq8d_ret):
    ret
ASMIE_FUNC_END asmie_gemv_mxfp4_q8_0_a64_dotprod

/* ----------------------------------------------------------------------------
 * 27. Fused Gate+Up SwiGLU Q4_K x Q8_K (DotProd sdot)
 * ---------------------------------------------------------------------------- */
ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_q4_k_a64_dotprod
    cbz     x0, ASMIE_L(fguq4kd_ret)
    cbz     x4, ASMIE_L(fguq4kd_ret)
    lsr     x5, x5, #8
    cbz     x5, ASMIE_L(fguq4kd_zero)
    cbz     x1, ASMIE_L(fguq4kd_zero)
    cbz     x2, ASMIE_L(fguq4kd_zero)
    cbz     x3, ASMIE_L(fguq4kd_zero)

    ASMIE_A64_PROLOGUE 5, 0, 0, 0
    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    mov     x22, x3
    mov     x23, x4
    mov     x24, x5
    mov     x6, #ASMIE_SIZEOF_BLOCK_Q4_K
    mul     x25, x24, x6

ASMIE_ALIGN_LOOP
ASMIE_L(fguq4kd_row):
    movi    v7.16b, #0x0f
    mov     x26, x20
    add     x20, x20, x25
    mov     x27, x21
    add     x21, x21, x25
    mov     x28, x22
    mov     x6,  x24
    fmov    s0, wzr
    fmov    s1, wzr

ASMIE_ALIGN_LOOP
ASMIE_L(fguq4kd_blk):
    ldr     s2, [x28, #ASMIE_OFF_Q8_K_D]
    add     x7,  x28, #ASMIE_OFF_Q8_K_QS
    add     x9,  x28, #ASMIE_OFF_Q8_K_BSUMS
    add     x28, x28, #ASMIE_SIZEOF_BLOCK_Q8_K

    ldr     h3, [x26, #ASMIE_OFF_Q4_K_D]
    fcvt    s3, h3
    ldr     h4, [x26, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s4, h4
    ldr     h5, [x27, #ASMIE_OFF_Q4_K_D]
    fcvt    s5, h5
    ldr     h6, [x27, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s6, h6

    add     x10, x26, #ASMIE_OFF_Q4_K_SCALES
    add     x11, x26, #ASMIE_OFF_Q4_K_QS
    add     x12, x27, #ASMIE_OFF_Q4_K_SCALES
    add     x13, x27, #ASMIE_OFF_Q4_K_QS
    add     x26, x26, #ASMIE_SIZEOF_BLOCK_Q4_K
    add     x27, x27, #ASMIE_SIZEOF_BLOCK_Q4_K

    mov     w0, #0
    mov     w1, #0
    mov     w2, #0
    mov     w3, #0
    mov     x14, #0

ASMIE_ALIGN_LOOP
ASMIE_L(fguq4kd_c):
    ldp     q16, q17, [x7], #32
    ldp     q18, q19, [x7], #32
    ldr     d20, [x9], #8
    saddlp  v20.2s, v20.4h
    umov    w4, v20.s[0]
    umov    w5, v20.s[1]

    /* Gate lo */
    ldp     q21, q22, [x11], #32
    and     v23.16b, v21.16b, v7.16b
    and     v24.16b, v22.16b, v7.16b
    ushr    v25.16b, v21.16b, #4
    ushr    v26.16b, v22.16b, #4
    movi    v27.4s, #0
    sdot    v27.4s, v23.16b, v16.16b
    sdot    v27.4s, v24.16b, v17.16b
    addv    s27, v27.4s
    V5_Q4K_UNPACK_SC x10, x14, w16, w17, x8, w15, fgu4kd_g0
    fmov    w15, s27
    madd    w0, w16, w15, w0
    madd    w1, w17, w4,  w1

    /* Up lo */
    ldp     q21, q22, [x13], #32
    and     v23.16b, v21.16b, v7.16b
    and     v24.16b, v22.16b, v7.16b
    ushr    v28.16b, v21.16b, #4
    ushr    v29.16b, v22.16b, #4
    movi    v27.4s, #0
    sdot    v27.4s, v23.16b, v16.16b
    sdot    v27.4s, v24.16b, v17.16b
    addv    s27, v27.4s
    V5_Q4K_UNPACK_SC x12, x14, w16, w17, x8, w15, fgu4kd_u0
    fmov    w15, s27
    madd    w2, w16, w15, w2
    madd    w3, w17, w4,  w3

    add     x14, x14, #1

    /* Gate hi */
    movi    v27.4s, #0
    sdot    v27.4s, v25.16b, v18.16b
    sdot    v27.4s, v26.16b, v19.16b
    addv    s27, v27.4s
    V5_Q4K_UNPACK_SC x10, x14, w16, w17, x8, w15, fgu4kd_g1
    fmov    w15, s27
    madd    w0, w16, w15, w0
    madd    w1, w17, w5,  w1

    /* Up hi */
    movi    v27.4s, #0
    sdot    v27.4s, v28.16b, v18.16b
    sdot    v27.4s, v29.16b, v19.16b
    addv    s27, v27.4s
    V5_Q4K_UNPACK_SC x12, x14, w16, w17, x8, w15, fgu4kd_u1
    fmov    w15, s27
    madd    w2, w16, w15, w2
    madd    w3, w17, w5,  w3

    add     x14, x14, #1
    cmp     x14, #8
    b.lo    ASMIE_L(fguq4kd_c)

    scvtf   s16, w0
    scvtf   s17, w1
    fmul    s16, s3, s16
    fmsub   s16, s4, s17, s16
    fmadd   s0,  s2, s16, s0

    scvtf   s16, w2
    scvtf   s17, w3
    fmul    s16, s5, s16
    fmsub   s16, s6, s17, s16
    fmadd   s1,  s2, s16, s1

    subs    x6, x6, #1
    b.ne    ASMIE_L(fguq4kd_blk)

    dup     v0.4s, v0.s[0]
    dup     v1.4s, v1.s[0]
    V5_INLINE_SWIGLU_4S v2, v0, v1, x14
    str     s2, [x19], #4
    subs    x23, x23, #1
    b.ne    ASMIE_L(fguq4kd_row)

    ASMIE_A64_EPILOGUE 5, 0, 0, 0

ASMIE_L(fguq4kd_zero):
    str     wzr, [x0], #4
    subs    x4, x4, #1
    b.ne    ASMIE_L(fguq4kd_zero)
ASMIE_L(fguq4kd_ret):
    ret
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_q4_k_a64_dotprod

/* ----------------------------------------------------------------------------
 * 28. Tiled 4x4 DotProd Q4_K x Q8_K Prefill GEMM (sdot, 4x A & B reuse!)
 *     void asmie_gemm_tiled_q4_k_q8_k_a64_dotprod(float *c, const void *a_q8k,
 *                                                 const void *b_q4k,
 *                                                 const asmie_gemm_params_t *p)
 *     Holds 4 column-oriented FP32 accumulators v8..v11 (C[0..3, j0..j0+3]).
 *     Stack (192 B):
 *       [sp +   0 .. + 31] : a_ptrs[4]
 *       [sp +  32 .. + 63] : b_ptrs[4]
 *       [sp +  64 .. +127] : sumi[4 cols][4 rows] (int32)
 *       [sp + 128 .. +191] : summ[4 cols][4 rows] (int32)
 * ---------------------------------------------------------------------------- */
.macro V5_DOT_Q4K_4A_SUB b_lo, b_hi, sc_w, mn_w, sumi_off, summ_off
    movi    v24.4s, #0
    movi    v25.4s, #0
    movi    v26.4s, #0
    movi    v27.4s, #0
    sdot    v24.4s, v16.16b, \b_lo\().16b
    sdot    v24.4s, v17.16b, \b_hi\().16b
    sdot    v25.4s, v18.16b, \b_lo\().16b
    sdot    v25.4s, v19.16b, \b_hi\().16b
    sdot    v26.4s, v20.16b, \b_lo\().16b
    sdot    v26.4s, v21.16b, \b_hi\().16b
    sdot    v27.4s, v22.16b, \b_lo\().16b
    sdot    v27.4s, v23.16b, \b_hi\().16b
    addp    v24.4s, v24.4s, v25.4s
    addp    v26.4s, v26.4s, v27.4s
    addp    v24.4s, v24.4s, v26.4s
    ldr     q25, [sp, #\sumi_off]
    dup     v26.4s, \sc_w
    mla     v25.4s, v24.4s, v26.4s
    str     q25, [sp, #\sumi_off]
    ldr     q25, [sp, #\summ_off]
    dup     v26.4s, \mn_w
    mla     v25.4s, v7.4s, v26.4s
    str     q25, [sp, #\summ_off]
.endm

.macro V5_DOT_Q4K_COL_FIN b_sp_off, sumi_off, summ_off, acc_v
    ldr     x9, [sp, #\b_sp_off]
    add     x9, x9, x14
    ldr     h0, [x9, #ASMIE_OFF_Q4_K_D]
    fcvt    s0, h0
    ldr     h1, [x9, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s1, h1
    ldr     q24, [sp, #\sumi_off]
    ldr     q25, [sp, #\summ_off]
    scvtf   v24.4s, v24.4s
    scvtf   v25.4s, v25.4s
    fmul    v24.4s, v24.4s, v0.s[0]
    fmls    v24.4s, v25.4s, v1.s[0]
    fmla    \acc_v\().4s, v24.4s, v14.4s
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_k_q8_k_a64_dotprod
    cbz     x0, ASMIE_L(gq4kd_null)
    cbz     x3, ASMIE_L(gq4kd_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 192

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #8
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq4kd_done)
    cbz     x23, ASMIE_L(gq4kd_done)

    cbnz    x26, ASMIE_L(gq4kd_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gq4kd_ldc_ok):
    cbnz    x27, ASMIE_L(gq4kd_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_K
    mul     x27, x24, x4
ASMIE_L(gq4kd_lda_ok):
    cbnz    x28, ASMIE_L(gq4kd_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q4_K
    mul     x28, x24, x4
ASMIE_L(gq4kd_ldb_ok):

    cbz     x24, ASMIE_L(gq4kd_zero_c)
    cbz     x20, ASMIE_L(gq4kd_zero_c)
    cbz     x21, ASMIE_L(gq4kd_zero_c)

    movi    v15.16b, #0x0f

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4kd_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs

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

    mov     x2, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4kd_j_loop):
    sub     x3, x23, x2
    cmp     x3, #4
    mov     x4, #4
    csel    x3, x4, x3, hs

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

    movi    v8.4s,  #0
    movi    v9.4s,  #0
    movi    v10.4s, #0
    movi    v11.4s, #0

    mov     x12, x24
    mov     x13, #0
    mov     x14, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gq4kd_k_loop):
    ldp     x4, x5, [sp, #0]
    ldp     x6, x7, [sp, #16]
    add     x4, x4, x13
    add     x5, x5, x13
    add     x6, x6, x13
    add     x7, x7, x13
    ldr     s0, [x4, #ASMIE_OFF_Q8_K_D]
    ldr     s1, [x5, #ASMIE_OFF_Q8_K_D]
    ldr     s2, [x6, #ASMIE_OFF_Q8_K_D]
    ldr     s3, [x7, #ASMIE_OFF_Q8_K_D]
    ins     v14.s[0], v0.s[0]
    ins     v14.s[1], v1.s[0]
    ins     v14.s[2], v2.s[0]
    ins     v14.s[3], v3.s[0]

    movi    v0.4s, #0
    stp     q0, q0, [sp, #64]
    stp     q0, q0, [sp, #96]
    stp     q0, q0, [sp, #128]
    stp     q0, q0, [sp, #160]

    /* 8 sub-blocks: sb = 0..7 (loads 4 A sub-blocks ONCE for all 4 B columns!) */
    mov     x11, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4kd_sb):
    /* Load 4 A rows x 32B into v16..v23 */
    lsl     x15, x11, #5
    add     x15, x15, #ASMIE_OFF_Q8_K_QS
    add     x16, x4, x15
    ldp     q16, q17, [x16]
    add     x16, x5, x15
    ldp     q18, q19, [x16]
    add     x16, x6, x15
    ldp     q20, q21, [x16]
    add     x16, x7, x15
    ldp     q22, q23, [x16]

    /* Load xsum[a0..a3] into v7.4s */
    lsl     x15, x11, #2
    add     x15, x15, #ASMIE_OFF_Q8_K_BSUMS
    ldr     s0, [x4, x15]
    ldr     s1, [x5, x15]
    ldr     s2, [x6, x15]
    ldr     s3, [x7, x15]
    ins     v7.s[0], v0.s[0]
    ins     v7.s[1], v1.s[0]
    ins     v7.s[2], v2.s[0]
    ins     v7.s[3], v3.s[0]
    saddlp  v7.4s, v7.8h

    /* Loop 4 B cols: extract lo (if sb even) or hi (if sb odd) */
    lsr     x10, x11, #1
    lsl     x10, x10, #5
    add     x10, x10, #ASMIE_OFF_Q4_K_QS    /* byte offset into B.qs */

    /* Col 0 */
    ldr     x9, [sp, #32]
    add     x9, x9, x14
    add     x16, x9, x10
    ldp     q0, q1, [x16]
    tst     x11, #1
    b.ne    ASMIE_L(gq4kd_c0_hi)
    and     v0.16b, v0.16b, v15.16b
    and     v1.16b, v1.16b, v15.16b
    b       ASMIE_L(gq4kd_c0_go)
ASMIE_L(gq4kd_c0_hi):
    ushr    v0.16b, v0.16b, #4
    ushr    v1.16b, v1.16b, #4
ASMIE_L(gq4kd_c0_go):
    add     x16, x9, #ASMIE_OFF_Q4_K_SCALES
    V5_Q4K_UNPACK_SC x16, x11, w17, w8, x15, w9, gq4kd_sc0
    V5_DOT_Q4K_4A_SUB v0, v1, w17, w8, 64, 128

    /* Col 1 */
    ldr     x9, [sp, #40]
    add     x9, x9, x14
    add     x16, x9, x10
    ldp     q0, q1, [x16]
    tst     x11, #1
    b.ne    ASMIE_L(gq4kd_c1_hi)
    and     v0.16b, v0.16b, v15.16b
    and     v1.16b, v1.16b, v15.16b
    b       ASMIE_L(gq4kd_c1_go)
ASMIE_L(gq4kd_c1_hi):
    ushr    v0.16b, v0.16b, #4
    ushr    v1.16b, v1.16b, #4
ASMIE_L(gq4kd_c1_go):
    add     x16, x9, #ASMIE_OFF_Q4_K_SCALES
    V5_Q4K_UNPACK_SC x16, x11, w17, w8, x15, w9, gq4kd_sc1
    V5_DOT_Q4K_4A_SUB v0, v1, w17, w8, 80, 144

    /* Col 2 */
    ldr     x9, [sp, #48]
    add     x9, x9, x14
    add     x16, x9, x10
    ldp     q0, q1, [x16]
    tst     x11, #1
    b.ne    ASMIE_L(gq4kd_c2_hi)
    and     v0.16b, v0.16b, v15.16b
    and     v1.16b, v1.16b, v15.16b
    b       ASMIE_L(gq4kd_c2_go)
ASMIE_L(gq4kd_c2_hi):
    ushr    v0.16b, v0.16b, #4
    ushr    v1.16b, v1.16b, #4
ASMIE_L(gq4kd_c2_go):
    add     x16, x9, #ASMIE_OFF_Q4_K_SCALES
    V5_Q4K_UNPACK_SC x16, x11, w17, w8, x15, w9, gq4kd_sc2
    V5_DOT_Q4K_4A_SUB v0, v1, w17, w8, 96, 160

    /* Col 3 */
    ldr     x9, [sp, #56]
    add     x9, x9, x14
    add     x16, x9, x10
    ldp     q0, q1, [x16]
    tst     x11, #1
    b.ne    ASMIE_L(gq4kd_c3_hi)
    and     v0.16b, v0.16b, v15.16b
    and     v1.16b, v1.16b, v15.16b
    b       ASMIE_L(gq4kd_c3_go)
ASMIE_L(gq4kd_c3_hi):
    ushr    v0.16b, v0.16b, #4
    ushr    v1.16b, v1.16b, #4
ASMIE_L(gq4kd_c3_go):
    add     x16, x9, #ASMIE_OFF_Q4_K_SCALES
    V5_Q4K_UNPACK_SC x16, x11, w17, w8, x15, w9, gq4kd_sc3
    V5_DOT_Q4K_4A_SUB v0, v1, w17, w8, 112, 176

    add     x11, x11, #1
    cmp     x11, #8
    b.lo    ASMIE_L(gq4kd_sb)

    V5_DOT_Q4K_COL_FIN 32, 64,  128, v8
    V5_DOT_Q4K_COL_FIN 40, 80,  144, v9
    V5_DOT_Q4K_COL_FIN 48, 96,  160, v10
    V5_DOT_Q4K_COL_FIN 56, 112, 176, v11

    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_K
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_Q4_K
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq4kd_k_loop)

    /* Transpose 4x4 v8..v11 -> rows 0..3 */
    trn1    v16.4s, v8.4s,  v9.4s
    trn2    v17.4s, v8.4s,  v9.4s
    trn1    v18.4s, v10.4s, v11.4s
    trn2    v19.4s, v10.4s, v11.4s
    trn1    v8.2d,  v16.2d, v18.2d
    trn1    v9.2d,  v17.2d, v19.2d
    trn2    v10.2d, v16.2d, v18.2d
    trn2    v11.2d, v17.2d, v19.2d

    stp     q8,  q9,  [sp, #64]
    stp     q10, q11, [sp, #96]
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    add     x5, sp, #64
    mov     x6, x1
ASMIE_L(gq4kd_st_r):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gq4kd_st_ca)
ASMIE_L(gq4kd_st_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq4kd_st_c)
    b       ASMIE_L(gq4kd_st_rn)
ASMIE_L(gq4kd_st_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq4kd_st_ca)
ASMIE_L(gq4kd_st_rn):
    add     x4, x4, x26
    add     x5, x5, #16
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4kd_st_r)

    add     x2, x2, #4
    cmp     x2, x23
    b.lo    ASMIE_L(gq4kd_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gq4kd_i_loop)
    b       ASMIE_L(gq4kd_done)

ASMIE_L(gq4kd_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gq4kd_done)
    mov     x0, #0
ASMIE_L(gq4kd_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gq4kd_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gq4kd_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gq4kd_zc_r)

ASMIE_L(gq4kd_done):
    ASMIE_A64_EPILOGUE 5, 4, 0, 192
ASMIE_L(gq4kd_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q4_k_q8_k_a64_dotprod

/* ----------------------------------------------------------------------------
 * 29. Tiled 4x4 DotProd Q6_K x Q8_K Prefill GEMM (sdot, 4x A reuse!)
 *     void asmie_gemm_tiled_q6_k_q8_k_a64_dotprod(float *c, const void *a_q8k,
 *                                                 const void *b_q6k,
 *                                                 const asmie_gemm_params_t *p)
 * ---------------------------------------------------------------------------- */
.macro V5_DOT_Q6K_16_4A q_w, a_off, sc_p, sc_off, acc_v
    ldr     q24, [x4, #\a_off]
    ldr     q25, [x5, #\a_off]
    ldr     q26, [x6, #\a_off]
    ldr     q27, [x7, #\a_off]
    movi    v28.4s, #0
    movi    v29.4s, #0
    movi    v30.4s, #0
    movi    v31.4s, #0
    sdot    v28.4s, \q_w\().16b, v24.16b
    sdot    v29.4s, \q_w\().16b, v25.16b
    sdot    v30.4s, \q_w\().16b, v26.16b
    sdot    v31.4s, \q_w\().16b, v27.16b
    addp    v28.4s, v28.4s, v29.4s
    addp    v30.4s, v30.4s, v31.4s
    addp    v28.4s, v28.4s, v30.4s
    ldrsb   w17, [\sc_p, #\sc_off]
    dup     v29.4s, w17
    mla     \acc_v\().4s, v28.4s, v29.4s
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q6_k_q8_k_a64_dotprod
    cbz     x0, ASMIE_L(gq6kd_null)
    cbz     x3, ASMIE_L(gq6kd_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 128

    mov     x19, x0
    mov     x20, x1
    mov     x21, x2
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #8
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq6kd_done)
    cbz     x23, ASMIE_L(gq6kd_done)

    cbnz    x26, ASMIE_L(gq6kd_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gq6kd_ldc_ok):
    cbnz    x27, ASMIE_L(gq6kd_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_K
    mul     x27, x24, x4
ASMIE_L(gq6kd_lda_ok):
    cbnz    x28, ASMIE_L(gq6kd_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q6_K
    mul     x28, x24, x4
ASMIE_L(gq6kd_ldb_ok):

    cbz     x24, ASMIE_L(gq6kd_zero_c)
    cbz     x20, ASMIE_L(gq6kd_zero_c)
    cbz     x21, ASMIE_L(gq6kd_zero_c)

    movi    v12.16b, #0x0f
    movi    v13.16b, #0x03
    movi    v14.16b, #32

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kd_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs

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

    mov     x2, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kd_j_loop):
    sub     x3, x23, x2
    cmp     x3, #4
    mov     x4, #4
    csel    x3, x4, x3, hs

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

    /* Zero 4 column accumulators in [sp + 64..127] */
    movi    v0.4s, #0
    stp     q0, q0, [sp, #64]
    stp     q0, q0, [sp, #96]

    mov     x12, x24
    mov     x13, #0
    mov     x14, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gq6kd_k_loop):
    ldp     x4, x5, [sp, #0]
    ldp     x6, x7, [sp, #16]
    add     x4, x4, x13
    add     x5, x5, x13
    add     x6, x6, x13
    add     x7, x7, x13
    ldr     s0, [x4, #ASMIE_OFF_Q8_K_D]
    ldr     s1, [x5, #ASMIE_OFF_Q8_K_D]
    ldr     s2, [x6, #ASMIE_OFF_Q8_K_D]
    ldr     s3, [x7, #ASMIE_OFF_Q8_K_D]
    ins     v15.s[0], v0.s[0]
    ins     v15.s[1], v1.s[0]
    ins     v15.s[2], v2.s[0]
    ins     v15.s[3], v3.s[0]
    add     x4, x4, #ASMIE_OFF_Q8_K_QS
    add     x5, x5, #ASMIE_OFF_Q8_K_QS
    add     x6, x6, #ASMIE_OFF_Q8_K_QS
    add     x7, x7, #ASMIE_OFF_Q8_K_QS

    mov     x15, #0                         /* col = 0..nr-1 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kd_col):
    add     x9, sp, #32
    ldr     x9, [x9, x15, lsl #3]
    add     x9, x9, x14
    ldr     h0, [x9, #ASMIE_OFF_Q6_K_D]
    fcvt    s0, h0
    mov     x10, x9
    add     x11, x9, #ASMIE_OFF_Q6_K_QH
    add     x16, x9, #ASMIE_OFF_Q6_K_SCALES

    movi    v10.4s, #0
    mov     w8, #2
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kd_half):
    mov     w9, #2
ASMIE_ALIGN_LOOP
ASMIE_L(gq6kd_part):
    ldr     q16, [x10]
    ldr     q17, [x10, #32]
    ldr     q18, [x11]

    and     v19.16b, v16.16b, v12.16b
    and     v23.16b, v18.16b, v13.16b
    shl     v23.16b, v23.16b, #4
    orr     v19.16b, v19.16b, v23.16b
    sub     v19.16b, v19.16b, v14.16b

    and     v20.16b, v17.16b, v12.16b
    ushr    v23.16b, v18.16b, #2
    and     v23.16b, v23.16b, v13.16b
    shl     v23.16b, v23.16b, #4
    orr     v20.16b, v20.16b, v23.16b
    sub     v20.16b, v20.16b, v14.16b

    ushr    v21.16b, v16.16b, #4
    ushr    v23.16b, v18.16b, #4
    and     v23.16b, v23.16b, v13.16b
    shl     v23.16b, v23.16b, #4
    orr     v21.16b, v21.16b, v23.16b
    sub     v21.16b, v21.16b, v14.16b

    ushr    v22.16b, v17.16b, #4
    ushr    v23.16b, v18.16b, #6
    shl     v23.16b, v23.16b, #4
    orr     v22.16b, v22.16b, v23.16b
    sub     v22.16b, v22.16b, v14.16b

    V5_DOT_Q6K_16_4A v19, 0,  x16, 0, v10
    V5_DOT_Q6K_16_4A v20, 32, x16, 2, v10
    V5_DOT_Q6K_16_4A v21, 64, x16, 4, v10
    V5_DOT_Q6K_16_4A v22, 96, x16, 6, v10

    add     x10, x10, #16
    add     x11, x11, #16
    add     x16, x16, #1
    add     x4,  x4,  #16
    add     x5,  x5,  #16
    add     x6,  x6,  #16
    add     x7,  x7,  #16
    subs    w9, w9, #1
    b.ne    ASMIE_L(gq6kd_part)

    add     x10, x10, #32
    add     x16, x16, #6
    add     x4,  x4,  #96
    add     x5,  x5,  #96
    add     x6,  x6,  #96
    add     x7,  x7,  #96
    subs    w8, w8, #1
    b.ne    ASMIE_L(gq6kd_half)

    sub     x4, x4, #256
    sub     x5, x5, #256
    sub     x6, x6, #256
    sub     x7, x7, #256

    add     x9, sp, #64
    add     x9, x9, x15, lsl #4
    ldr     q8, [x9]
    scvtf   v10.4s, v10.4s
    fmul    v11.4s, v15.4s, v0.s[0]
    fmla    v8.4s,  v10.4s, v11.4s
    str     q8, [x9]

    add     x15, x15, #1
    cmp     x15, x3
    b.lo    ASMIE_L(gq6kd_col)

    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_K
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_Q6_K
    subs    x12, x12, #1
    b.ne    ASMIE_L(gq6kd_k_loop)

    ldp     q8,  q9,  [sp, #64]
    ldp     q10, q11, [sp, #96]
    trn1    v16.4s, v8.4s,  v9.4s
    trn2    v17.4s, v8.4s,  v9.4s
    trn1    v18.4s, v10.4s, v11.4s
    trn2    v19.4s, v10.4s, v11.4s
    trn1    v8.2d,  v16.2d, v18.2d
    trn1    v9.2d,  v17.2d, v19.2d
    trn2    v10.2d, v16.2d, v18.2d
    trn2    v11.2d, v17.2d, v19.2d

    stp     q8,  q9,  [sp, #64]
    stp     q10, q11, [sp, #96]
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    add     x5, sp, #64
    mov     x6, x1
ASMIE_L(gq6kd_st_r):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gq6kd_st_ca)
ASMIE_L(gq6kd_st_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq6kd_st_c)
    b       ASMIE_L(gq6kd_st_rn)
ASMIE_L(gq6kd_st_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq6kd_st_ca)
ASMIE_L(gq6kd_st_rn):
    add     x4, x4, x26
    add     x5, x5, #16
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq6kd_st_r)

    add     x2, x2, #4
    cmp     x2, x23
    b.lo    ASMIE_L(gq6kd_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gq6kd_i_loop)
    b       ASMIE_L(gq6kd_done)

ASMIE_L(gq6kd_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gq6kd_done)
    mov     x0, #0
ASMIE_L(gq6kd_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gq6kd_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gq6kd_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gq6kd_zc_r)

ASMIE_L(gq6kd_done):
    ASMIE_A64_EPILOGUE 5, 4, 0, 128
ASMIE_L(gq6kd_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q6_k_q8_k_a64_dotprod

/* ----------------------------------------------------------------------------
 * 30. Wide 4x8 DotProd MXFP4 x Q8_0 Prefill GEMM (sdot, 8 col accumulators!)
 *     void asmie_gemm_tiled_mxfp4_q8_0_a64_dotprod(float *c, const void *a_q8,
 *                                                  const void *b_mxfp4,
 *                                                  const asmie_gemm_params_t *p)
 * ---------------------------------------------------------------------------- */
.macro V5_DOT4X8_MX_COL b_off, acc, lbl_tag
    ldr     x9, [sp, #\b_off]
    add     x9, x9, x14
    ldrb    w10, [x9, #ASMIE_OFF_MXFP4_E]
    ldur    q25, [x9, #ASMIE_OFF_MXFP4_QS]
    V5_E8M0_HALF_F32 s1, w10, w11, w15, \lbl_tag
    and     v24.16b, v25.16b, v2.16b
    ushr    v25.16b, v25.16b, #4
    tbl     v24.16b, {v3.16b}, v24.16b
    tbl     v25.16b, {v3.16b}, v25.16b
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

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_mxfp4_q8_0_a64_dotprod
    cbz     x0, ASMIE_L(gmxd_null)
    cbz     x3, ASMIE_L(gmxd_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 0
    sub     sp, sp, #128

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

    cbz     x22, ASMIE_L(gmxd_done)
    cbz     x23, ASMIE_L(gmxd_done)

    cbnz    x26, ASMIE_L(gmxd_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gmxd_ldc_ok):
    cbnz    x27, ASMIE_L(gmxd_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x27, x24, x4
ASMIE_L(gmxd_lda_ok):
    cbnz    x28, ASMIE_L(gmxd_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_MXFP4
    mul     x28, x24, x4
ASMIE_L(gmxd_ldb_ok):

    cbz     x24, ASMIE_L(gmxd_zero_c)
    cbz     x20, ASMIE_L(gmxd_zero_c)
    cbz     x21, ASMIE_L(gmxd_zero_c)

    movi    v2.16b, #0x0f
    ASMIE_A64_ADR x4, ASMIE_L(v5_mxfp4_e2m1_x2)
    ldr     q3, [x4]

    mov     x0, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gmxd_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs

    mov     x2, #0
ASMIE_ALIGN_LOOP
ASMIE_L(gmxd_j_loop):
    sub     x3, x23, x2
    cmp     x3, #8
    mov     x4, #8
    csel    x3, x4, x3, hs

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
    mov     x13, #0
    mov     x14, #0

ASMIE_ALIGN_LOOP
ASMIE_L(gmxd_k_loop):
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

    V5_DOT4X8_MX_COL 32, v8,  gmxd_e0
    V5_DOT4X8_MX_COL 40, v9,  gmxd_e1
    V5_DOT4X8_MX_COL 48, v10, gmxd_e2
    V5_DOT4X8_MX_COL 56, v11, gmxd_e3
    V5_DOT4X8_MX_COL 64, v12, gmxd_e4
    V5_DOT4X8_MX_COL 72, v13, gmxd_e5
    V5_DOT4X8_MX_COL 80, v14, gmxd_e6
    V5_DOT4X8_MX_COL 88, v15, gmxd_e7

    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_0
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_MXFP4
    subs    x12, x12, #1
    b.ne    ASMIE_L(gmxd_k_loop)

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

    stp     q8,  q12, [sp, #0]
    stp     q9,  q13, [sp, #32]
    stp     q10, q14, [sp, #64]
    stp     q11, q15, [sp, #96]
    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    mov     x5, sp
    mov     x6, x1
ASMIE_L(gmxd_st_r):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gmxd_st_ca)
ASMIE_L(gmxd_st_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gmxd_st_c)
    b       ASMIE_L(gmxd_st_rn)
ASMIE_L(gmxd_st_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gmxd_st_ca)
ASMIE_L(gmxd_st_rn):
    add     x4, x4, x26
    add     x5, x5, #32
    subs    x6, x6, #1
    b.ne    ASMIE_L(gmxd_st_r)

    add     x2, x2, #8
    cmp     x2, x23
    b.lo    ASMIE_L(gmxd_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gmxd_i_loop)
    b       ASMIE_L(gmxd_done)

ASMIE_L(gmxd_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gmxd_done)
    mov     x0, #0
ASMIE_L(gmxd_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gmxd_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gmxd_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gmxd_zc_r)

ASMIE_L(gmxd_done):
    add     sp, sp, #128
    ASMIE_A64_EPILOGUE 5, 4, 0, 0
ASMIE_L(gmxd_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_mxfp4_q8_0_a64_dotprod


/* ============================================================================
 * PART 3: ARMv8.6 I8MM TILED GEMMs (.arch_extension i8mm, smmla 32 MACs/insn)
 * ============================================================================ */
ASMIE_A64_EXT_I8MM

/* ----------------------------------------------------------------------------
 * 31. KleidiAI-Grade 8x8 I8MM MXFP4 x Q8_0 Prefill GEMM (16 v-accumulators!)
 *     void asmie_gemm_tiled_mxfp4_q8_0_a64_i8mm(float *c, const void *a_q8,
 *                                               const void *b_mxfp4,
 *                                               const asmie_gemm_params_t *p)
 *     Holds all 16 FP32 accumulators (v8..v23) live across the entire K-loop.
 *     Unpacks each MXFP4 B row ONCE via tbl across all 8 A rows (8x BW cut!).
 *     Dynamic A-pair skip for mr = 1..8 -> zero speculative tail cliff!
 *
 *     Stack layout (768 B, all offsets within ARM64 immediate limits):
 *       [sp +   0 .. + 63] : a_ptrs[8]
 *       [sp +  64 .. +127] : b_ptrs[8]
 *       [sp + 128 .. +383] : A_p[4][4] (unused here; packed on the fly into v0..v3)
 *                            -> actually B_p[4][4] chunk-major at [sp + 128 .. +383] (256B)
 *       [sp + 384 .. +639] : C_stage[8][8] on store (256B)
 *       [sp + 640 .. +703] : da_pair[4] = {da_2a, da_2a, da_2a+1, da_2a+1} (64B)
 *       [sp + 704 .. +767] : db_pair[4] = {db_2b, db_2b+1, db_2b, db_2b+1} (64B)
 * ---------------------------------------------------------------------------- */
.macro V5_I8MM_PACK_MX_BPAIR b_off0, b_off1, p_idx, db_off, tag0, tag1
    ldr     x9,  [sp, #\b_off0]
    ldr     x10, [sp, #\b_off1]
    add     x9,  x9,  x14
    add     x10, x10, x14
    ldrb    w11, [x9,  #ASMIE_OFF_MXFP4_E]
    ldrb    w12, [x10, #ASMIE_OFF_MXFP4_E]
    ldur    q1,  [x9,  #ASMIE_OFF_MXFP4_QS]
    ldur    q3,  [x10, #ASMIE_OFF_MXFP4_QS]
    V5_E8M0_HALF_F32 s4, w11, w15, w16, \tag0
    V5_E8M0_HALF_F32 s5, w12, w15, w16, \tag1
    ins     v4.s[1], v5.s[0]
    ins     v4.s[2], v4.s[0]
    ins     v4.s[3], v5.s[0]
    str     q4, [sp, #\db_off]
    and     v0.16b, v1.16b, v31.16b
    ushr    v1.16b, v1.16b, #4
    and     v2.16b, v3.16b, v31.16b
    ushr    v3.16b, v3.16b, #4
    tbl     v0.16b, {v30.16b}, v0.16b
    tbl     v1.16b, {v30.16b}, v1.16b
    tbl     v2.16b, {v30.16b}, v2.16b
    tbl     v3.16b, {v30.16b}, v3.16b
    trn1    v4.2d, v0.2d, v2.2d
    trn2    v5.2d, v0.2d, v2.2d
    trn1    v6.2d, v1.2d, v3.2d
    trn2    v7.2d, v1.2d, v3.2d
    str     q4, [sp, #(128 + 0   + \p_idx * 16)]
    str     q5, [sp, #(128 + 64  + \p_idx * 16)]
    str     q6, [sp, #(128 + 128 + \p_idx * 16)]
    str     q7, [sp, #(128 + 192 + \p_idx * 16)]
.endm

.macro V5_I8MM_RUN_APAIR a_off0, a_off1, c0, c1, c2, c3
    ldr     x9,  [sp, #\a_off0]
    ldr     x10, [sp, #\a_off1]
    add     x9,  x9,  x13
    add     x10, x10, x13
    ldr     h4, [x9],  #2
    fcvt    s4, h4
    ldp     q0, q1, [x9]
    ldr     h5, [x10], #2
    fcvt    s5, h5
    ldp     q2, q3, [x10]
    ins     v4.s[1], v4.s[0]
    ins     v4.s[2], v5.s[0]
    ins     v4.s[3], v5.s[0]                /* v4 = {da0, da0, da1, da1} */
    trn1    v5.2d, v0.2d, v2.2d             /* A chunk 0 */
    trn2    v6.2d, v0.2d, v2.2d             /* A chunk 1 */
    trn1    v7.2d, v1.2d, v3.2d             /* A chunk 2 */
    trn2    v29.2d, v1.2d, v3.2d            /* A chunk 3 */

    movi    v0.4s, #0
    movi    v1.4s, #0
    movi    v2.4s, #0
    movi    v3.4s, #0

    /* Chunk 0 across 4 B-pairs */
    ldp     q24, q25, [sp, #(128 + 0)]
    ldp     q26, q27, [sp, #(128 + 32)]
    smmla   v0.4s, v5.16b, v24.16b
    smmla   v1.4s, v5.16b, v25.16b
    smmla   v2.4s, v5.16b, v26.16b
    smmla   v3.4s, v5.16b, v27.16b

    /* Chunk 1 across 4 B-pairs */
    ldp     q24, q25, [sp, #(128 + 64)]
    ldp     q26, q27, [sp, #(128 + 96)]
    smmla   v0.4s, v6.16b, v24.16b
    smmla   v1.4s, v6.16b, v25.16b
    smmla   v2.4s, v6.16b, v26.16b
    smmla   v3.4s, v6.16b, v27.16b

    /* Chunk 2 across 4 B-pairs */
    ldp     q24, q25, [sp, #(128 + 128)]
    ldp     q26, q27, [sp, #(128 + 160)]
    smmla   v0.4s, v7.16b, v24.16b
    smmla   v1.4s, v7.16b, v25.16b
    smmla   v2.4s, v7.16b, v26.16b
    smmla   v3.4s, v7.16b, v27.16b

    /* Chunk 3 across 4 B-pairs */
    ldp     q24, q25, [sp, #(128 + 192)]
    ldp     q26, q27, [sp, #(128 + 224)]
    smmla   v0.4s, v29.16b, v24.16b
    smmla   v1.4s, v29.16b, v25.16b
    smmla   v2.4s, v29.16b, v26.16b
    smmla   v3.4s, v29.16b, v27.16b

    /* Scale and accumulate into FP32 tile accumulators */
    ldp     q24, q25, [sp, #704]
    ldp     q26, q27, [sp, #736]
    scvtf   v0.4s, v0.4s
    scvtf   v1.4s, v1.4s
    scvtf   v2.4s, v2.4s
    scvtf   v3.4s, v3.4s
    fmul    v24.4s, v24.4s, v4.4s
    fmul    v25.4s, v25.4s, v4.4s
    fmul    v26.4s, v26.4s, v4.4s
    fmul    v27.4s, v27.4s, v4.4s
    fmla    \c0\().4s, v0.4s, v24.4s
    fmla    \c1\().4s, v1.4s, v25.4s
    fmla    \c2\().4s, v2.4s, v26.4s
    fmla    \c3\().4s, v3.4s, v27.4s
.endm

.macro V5_I8MM_UNTWIST_PAIR c0, c1, c2, c3, st_off
    trn1    v0.2d, \c0\().2d, \c1\().2d
    trn1    v1.2d, \c2\().2d, \c3\().2d
    trn2    v2.2d, \c0\().2d, \c1\().2d
    trn2    v3.2d, \c2\().2d, \c3\().2d
    stp     q0, q1, [sp, #\st_off]
    stp     q2, q3, [sp, #(\st_off + 32)]
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_mxfp4_q8_0_a64_i8mm
    cbz     x0, ASMIE_L(gmxm_null)
    cbz     x3, ASMIE_L(gmxm_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 0
    sub     sp, sp, #768

    mov     x19, x0                         /* C */
    mov     x20, x1                         /* A (Q8_0) */
    mov     x21, x2                         /* B (MXFP4) */
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #5                    /* nb = K / 32 */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gmxm_done)
    cbz     x23, ASMIE_L(gmxm_done)

    cbnz    x26, ASMIE_L(gmxm_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gmxm_ldc_ok):
    cbnz    x27, ASMIE_L(gmxm_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_0
    mul     x27, x24, x4
ASMIE_L(gmxm_lda_ok):
    cbnz    x28, ASMIE_L(gmxm_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_MXFP4
    mul     x28, x24, x4
ASMIE_L(gmxm_ldb_ok):

    cbz     x24, ASMIE_L(gmxm_zero_c)
    cbz     x20, ASMIE_L(gmxm_zero_c)
    cbz     x21, ASMIE_L(gmxm_zero_c)

    ASMIE_A64_ADR x4, ASMIE_L(v5_mxfp4_e2m1_x2)
    ldr     q30, [x4]
    movi    v31.16b, #0x0f

    mov     x0, #0                          /* i0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gmxm_i_loop):
    sub     x1, x22, x0
    cmp     x1, #8
    mov     x4, #8
    csel    x1, x4, x1, hs                  /* mr = min(8, M - i0) */

    /* Build clamped a_ptrs[0..7] at [sp + 0..63] */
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
    add     x12, x11, x27
    csel    x12, x12, x4, hi
    stp     x9, x10, [sp, #32]
    stp     x11, x12, [sp, #48]

    mov     x2, #0                          /* j0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gmxm_j_loop):
    sub     x3, x23, x2
    cmp     x3, #8
    mov     x4, #8
    csel    x3, x4, x3, hs                  /* nr = min(8, N - j0) */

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
    add     x12, x11, x28
    csel    x12, x12, x4, hi
    stp     x9, x10, [sp, #96]
    stp     x11, x12, [sp, #112]

    /* Zero all 16 FP32 accumulators v8..v23 */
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

    mov     x8,  x24                        /* rem nb */
    mov     x13, #0                         /* a_off */
    mov     x14, #0                         /* b_off */

ASMIE_ALIGN_LOOP
ASMIE_L(gmxm_k_loop):
    /* Unpack 8 MXFP4 B rows ONCE into chunk-major [sp + 128..383] */
    V5_I8MM_PACK_MX_BPAIR 64,  72,  0, 704, gmxm_e0, gmxm_e1
    V5_I8MM_PACK_MX_BPAIR 80,  88,  1, 720, gmxm_e2, gmxm_e3
    V5_I8MM_PACK_MX_BPAIR 96,  104, 2, 736, gmxm_e4, gmxm_e5
    V5_I8MM_PACK_MX_BPAIR 112, 120, 3, 752, gmxm_e6, gmxm_e7

    /* Run active A-pairs (dynamic skip -> zero M=1..7 speculative cliff!) */
    V5_I8MM_RUN_APAIR 0,  8,  v8,  v9,  v10, v11
    cmp     x1, #2
    b.ls    ASMIE_L(gmxm_k_next)
    V5_I8MM_RUN_APAIR 16, 24, v12, v13, v14, v15
    cmp     x1, #4
    b.ls    ASMIE_L(gmxm_k_next)
    V5_I8MM_RUN_APAIR 32, 40, v16, v17, v18, v19
    cmp     x1, #6
    b.ls    ASMIE_L(gmxm_k_next)
    V5_I8MM_RUN_APAIR 48, 56, v20, v21, v22, v23

ASMIE_L(gmxm_k_next):
    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_0
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_MXFP4
    subs    x8, x8, #1
    b.ne    ASMIE_L(gmxm_k_loop)

    /* Untwist 8x8 tile into [sp + 384..639] and store mr x nr into C */
    V5_I8MM_UNTWIST_PAIR v8,  v9,  v10, v11, 384
    V5_I8MM_UNTWIST_PAIR v12, v13, v14, v15, 448
    V5_I8MM_UNTWIST_PAIR v16, v17, v18, v19, 512
    V5_I8MM_UNTWIST_PAIR v20, v21, v22, v23, 576

    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    add     x5, sp, #384
    mov     x6, x1
    cmp     x3, #8
    b.ne    ASMIE_L(gmxm_st_edge)

    tst     w25, #1
    b.ne    ASMIE_L(gmxm_st8_acc)
ASMIE_L(gmxm_st8):
    ldp     q0, q1, [x5], #32
    stp     q0, q1, [x4]
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gmxm_st8)
    b       ASMIE_L(gmxm_j_next)

ASMIE_L(gmxm_st8_acc):
    ldp     q0, q1, [x5], #32
    ldp     q2, q3, [x4]
    fadd    v0.4s, v0.4s, v2.4s
    fadd    v1.4s, v1.4s, v3.4s
    stp     q0, q1, [x4]
    add     x4, x4, x26
    subs    x6, x6, #1
    b.ne    ASMIE_L(gmxm_st8_acc)
    b       ASMIE_L(gmxm_j_next)

ASMIE_L(gmxm_st_edge):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gmxm_st_ca)
ASMIE_L(gmxm_st_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gmxm_st_c)
    b       ASMIE_L(gmxm_st_rn)
ASMIE_L(gmxm_st_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gmxm_st_ca)
ASMIE_L(gmxm_st_rn):
    add     x4, x4, x26
    add     x5, x5, #32
    subs    x6, x6, #1
    b.ne    ASMIE_L(gmxm_st_edge)

ASMIE_L(gmxm_j_next):
    add     x2, x2, #8
    cmp     x2, x23
    b.lo    ASMIE_L(gmxm_j_loop)

    add     x0, x0, #8
    cmp     x0, x22
    b.lo    ASMIE_L(gmxm_i_loop)
    b       ASMIE_L(gmxm_done)

ASMIE_L(gmxm_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gmxm_done)
    mov     x0, #0
ASMIE_L(gmxm_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gmxm_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gmxm_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gmxm_zc_r)

ASMIE_L(gmxm_done):
    add     sp, sp, #768
    ASMIE_A64_EPILOGUE 5, 4, 0, 0
ASMIE_L(gmxm_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_mxfp4_q8_0_a64_i8mm

/* ----------------------------------------------------------------------------
 * 32. KleidiAI-Grade 4x4 I8MM Q4_K x Q8_K Prefill GEMM (smmla 32 MACs/insn!)
 *     void asmie_gemm_tiled_q4_k_q8_k_a64_i8mm(float *c, const void *a_q8k,
 *                                              const void *b_q4k,
 *                                              const asmie_gemm_params_t *p)
 *     16 smmla instructions per 32-elem sub-block compute ALL 4x4=16 dots!
 *     Branchless 4-instruction SWAR 6-bit Q4_K scale/min unpack!
 *     Zero M=1..3 tail cliff (skips A-pair 1 when mr <= 2).
 *
 *     Stack layout (256 B):
 *       [sp +   0 .. + 31] : a_ptrs[4]
 *       [sp +  32 .. + 63] : b_ptrs[4]
 *       [sp +  64 .. + 95] : sc[4][8] (8B per col)
 *       [sp +  96 .. +127] : mn[4][8] (8B per col)
 *       [sp + 128 .. +191] : summ[4] (4 x 16B: a0b0, a0b1, a1b0, a1b1) / C_stage
 *       [sp + 192 .. +255] : db[2], dmb[2] (4 x 16B)
 * ---------------------------------------------------------------------------- */
/* Branchless SWAR unpack of Q4_K scales[12] at [b_ptr + 4] -> sc[8], mn[8] */
.macro V5_Q4K_SWAR_UNPACK b_ptr, sc_off, mn_off
    ldr     w4, [\b_ptr, #(ASMIE_OFF_Q4_K_SCALES + 0)]
    ldr     w5, [\b_ptr, #(ASMIE_OFF_Q4_K_SCALES + 4)]
    ldr     w6, [\b_ptr, #(ASMIE_OFF_Q4_K_SCALES + 8)]
    and     w7,  w4, #0x3F3F3F3F            /* sc[0..3] */
    and     w9,  w5, #0x3F3F3F3F            /* mn[0..3] */
    and     w10, w6, #0x0F0F0F0F
    lsr     w4,  w4, #2
    and     w4,  w4, #0x30303030
    orr     w4,  w10, w4                    /* sc[4..7] */
    lsr     w6,  w6, #4
    and     w6,  w6, #0x0F0F0F0F
    lsr     w5,  w5, #2
    and     w5,  w5, #0x30303030
    orr     w5,  w6,  w5                    /* mn[4..7] */
    orr     x7,  x7,  x4, lsl #32           /* sc[0..7] */
    orr     x9,  x9,  x5, lsl #32           /* mn[0..7] */
    str     x7,  [sp, #\sc_off]
    str     x9,  [sp, #\mn_off]
.endm

/* Run 2x2 smmla across 4 chunks of 8 bytes (v16..v19=A0, v20..v23=A1,
 * v24..v27=B_pair) -> add scaled dots into acc0 (A0) and acc1 (A1) */
.macro V5_Q4K_SMMLA_BPAIR acc0, acc1, sc_c0_off, sc_c1_off
    movi    v4.4s, #0
    smmla   v4.4s, v16.16b, v24.16b
    smmla   v4.4s, v17.16b, v25.16b
    smmla   v4.4s, v18.16b, v26.16b
    smmla   v4.4s, v19.16b, v27.16b

    add     x9,  sp, #\sc_c0_off
    add     x10, sp, #\sc_c1_off
    ldrb    w11, [x9,  x15]
    ldrb    w12, [x10, x15]
    ins     v28.s[0], w11
    ins     v28.s[1], w12
    ins     v28.s[2], w11
    ins     v28.s[3], w12
    mla     \acc0\().4s, v4.4s, v28.4s

    cmp     x1, #2
    b.ls    99f
    movi    v5.4s, #0
    smmla   v5.4s, v20.16b, v24.16b
    smmla   v5.4s, v21.16b, v25.16b
    smmla   v5.4s, v22.16b, v26.16b
    smmla   v5.4s, v23.16b, v27.16b
    mla     \acc1\().4s, v5.4s, v28.4s
99:
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_k_q8_k_a64_i8mm
    cbz     x0, ASMIE_L(gq4km_null)
    cbz     x3, ASMIE_L(gq4km_null)
    ASMIE_A64_PROLOGUE 5, 4, 0, 0
    sub     sp, sp, #256

    mov     x19, x0                         /* C */
    mov     x20, x1                         /* A (Q8_K) */
    mov     x21, x2                         /* B (Q4_K) */
    ldr     w22, [x3, #ASMIE_OFF_GEMM_M]
    ldr     w23, [x3, #ASMIE_OFF_GEMM_N]
    ldr     w24, [x3, #ASMIE_OFF_GEMM_K]
    lsr     x24, x24, #8                    /* nb = K / 256 */
    ldr     w25, [x3, #ASMIE_OFF_GEMM_FLAGS]
    ldr     x26, [x3, #ASMIE_OFF_GEMM_LDC]
    ldr     x27, [x3, #ASMIE_OFF_GEMM_LDA]
    ldr     x28, [x3, #ASMIE_OFF_GEMM_LDB]

    cbz     x22, ASMIE_L(gq4km_done)
    cbz     x23, ASMIE_L(gq4km_done)

    cbnz    x26, ASMIE_L(gq4km_ldc_ok)
    lsl     x26, x23, #2
ASMIE_L(gq4km_ldc_ok):
    cbnz    x27, ASMIE_L(gq4km_lda_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q8_K
    mul     x27, x24, x4
ASMIE_L(gq4km_lda_ok):
    cbnz    x28, ASMIE_L(gq4km_ldb_ok)
    mov     x4, #ASMIE_SIZEOF_BLOCK_Q4_K
    mul     x28, x24, x4
ASMIE_L(gq4km_ldb_ok):

    cbz     x24, ASMIE_L(gq4km_zero_c)
    cbz     x20, ASMIE_L(gq4km_zero_c)
    cbz     x21, ASMIE_L(gq4km_zero_c)

    movi    v31.16b, #0x0f

    mov     x0, #0                          /* i0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq4km_i_loop):
    sub     x1, x22, x0
    cmp     x1, #4
    mov     x4, #4
    csel    x1, x4, x1, hs                  /* mr = min(4, M - i0) */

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

    mov     x2, #0                          /* j0 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq4km_j_loop):
    sub     x3, x23, x2
    cmp     x3, #4
    mov     x4, #4
    csel    x3, x4, x3, hs                  /* nr = min(4, N - j0) */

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

    movi    v8.4s,  #0                      /* C[a0, b0] */
    movi    v9.4s,  #0                      /* C[a0, b1] */
    movi    v10.4s, #0                      /* C[a1, b0] */
    movi    v11.4s, #0                      /* C[a1, b1] */

    mov     x8,  x24                        /* rem nb */
    mov     x13, #0                         /* a_off */
    mov     x14, #0                         /* b_off */

ASMIE_ALIGN_LOOP
ASMIE_L(gq4km_k_loop):
    /* 1. Unpack Q4_K scales & mins + d/dmin for all 4 B cols (branchless!) */
    ldr     x11, [sp, #32]
    ldr     x12, [sp, #40]
    add     x11, x11, x14
    add     x12, x12, x14
    V5_Q4K_SWAR_UNPACK x11, 64, 96
    V5_Q4K_SWAR_UNPACK x12, 72, 104
    ldr     h0, [x11, #ASMIE_OFF_Q4_K_D]
    ldr     h1, [x12, #ASMIE_OFF_Q4_K_D]
    ldr     h2, [x11, #ASMIE_OFF_Q4_K_DMIN]
    ldr     h3, [x12, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s0, h0
    fcvt    s1, h1
    fcvt    s2, h2
    fcvt    s3, h3
    ins     v0.s[1], v1.s[0]
    ins     v0.s[2], v0.s[0]
    ins     v0.s[3], v1.s[0]
    ins     v2.s[1], v3.s[0]
    ins     v2.s[2], v2.s[0]
    ins     v2.s[3], v3.s[0]
    str     q0, [sp, #192]                  /* db_b0 */
    str     q2, [sp, #224]                  /* dmb_b0 */

    ldr     x11, [sp, #48]
    ldr     x12, [sp, #56]
    add     x11, x11, x14
    add     x12, x12, x14
    V5_Q4K_SWAR_UNPACK x11, 80, 112
    V5_Q4K_SWAR_UNPACK x12, 88, 120
    ldr     h0, [x11, #ASMIE_OFF_Q4_K_D]
    ldr     h1, [x12, #ASMIE_OFF_Q4_K_D]
    ldr     h2, [x11, #ASMIE_OFF_Q4_K_DMIN]
    ldr     h3, [x12, #ASMIE_OFF_Q4_K_DMIN]
    fcvt    s0, h0
    fcvt    s1, h1
    fcvt    s2, h2
    fcvt    s3, h3
    ins     v0.s[1], v1.s[0]
    ins     v0.s[2], v0.s[0]
    ins     v0.s[3], v1.s[0]
    ins     v2.s[1], v3.s[0]
    ins     v2.s[2], v2.s[0]
    ins     v2.s[3], v3.s[0]
    str     q0, [sp, #208]                  /* db_b1 */
    str     q2, [sp, #240]                  /* dmb_b1 */

    /* 2. Compute sum_min[a][b] from Q8_K.bsums and mn[4][8] at [sp + 96] */
    add     x16, sp, #96
    /* A-row 0 */
    ldr     x4, [sp, #0]
    add     x4, x4, x13
    add     x5, x4, #ASMIE_OFF_Q8_K_BSUMS
    ldp     q26, q27, [x5]
    saddlp  v26.4s, v26.8h
    saddlp  v27.4s, v27.8h
    V5_Q4K_ROW_SUMMIN x16, 0,  w9
    V5_Q4K_ROW_SUMMIN x16, 8,  w10
    V5_Q4K_ROW_SUMMIN x16, 16, w11
    V5_Q4K_ROW_SUMMIN x16, 24, w12
    ins     v29.s[0], w9
    ins     v29.s[1], w10
    ins     v30.s[0], w11
    ins     v30.s[1], w12
    /* A-row 1 */
    ldr     x4, [sp, #8]
    add     x4, x4, x13
    add     x5, x4, #ASMIE_OFF_Q8_K_BSUMS
    ldp     q26, q27, [x5]
    saddlp  v26.4s, v26.8h
    saddlp  v27.4s, v27.8h
    V5_Q4K_ROW_SUMMIN x16, 0,  w9
    V5_Q4K_ROW_SUMMIN x16, 8,  w10
    V5_Q4K_ROW_SUMMIN x16, 16, w11
    V5_Q4K_ROW_SUMMIN x16, 24, w12
    ins     v29.s[2], w9
    ins     v29.s[3], w10
    ins     v30.s[2], w11
    ins     v30.s[3], w12
    stp     q29, q30, [sp, #128]            /* summ[a0,b0], summ[a0,b1] */

    cmp     x1, #2
    b.ls    ASMIE_L(gq4km_sm_done)
    /* A-row 2 */
    ldr     x4, [sp, #16]
    add     x4, x4, x13
    add     x5, x4, #ASMIE_OFF_Q8_K_BSUMS
    ldp     q26, q27, [x5]
    saddlp  v26.4s, v26.8h
    saddlp  v27.4s, v27.8h
    V5_Q4K_ROW_SUMMIN x16, 0,  w9
    V5_Q4K_ROW_SUMMIN x16, 8,  w10
    V5_Q4K_ROW_SUMMIN x16, 16, w11
    V5_Q4K_ROW_SUMMIN x16, 24, w12
    ins     v29.s[0], w9
    ins     v29.s[1], w10
    ins     v30.s[0], w11
    ins     v30.s[1], w12
    /* A-row 3 */
    ldr     x4, [sp, #24]
    add     x4, x4, x13
    add     x5, x4, #ASMIE_OFF_Q8_K_BSUMS
    ldp     q26, q27, [x5]
    saddlp  v26.4s, v26.8h
    saddlp  v27.4s, v27.8h
    V5_Q4K_ROW_SUMMIN x16, 0,  w9
    V5_Q4K_ROW_SUMMIN x16, 8,  w10
    V5_Q4K_ROW_SUMMIN x16, 16, w11
    V5_Q4K_ROW_SUMMIN x16, 24, w12
    ins     v29.s[2], w9
    ins     v29.s[3], w10
    ins     v30.s[2], w11
    ins     v30.s[3], w12
    stp     q29, q30, [sp, #160]            /* summ[a1,b0], summ[a1,b1] */

ASMIE_L(gq4km_sm_done):
    /* 3. Main 4-chunk (8 sub-block) smmla loop */
    movi    v12.4s, #0                      /* sumi[a0, b0] */
    movi    v13.4s, #0                      /* sumi[a0, b1] */
    movi    v14.4s, #0                      /* sumi[a1, b0] */
    movi    v15.4s, #0                      /* sumi[a1, b1] */

    mov     x15, #0                         /* sb = 0, 2, 4, 6 */
ASMIE_ALIGN_LOOP
ASMIE_L(gq4km_chunk):
    /* a_qs_off = ASMIE_OFF_Q8_K_QS + sb*32; b_qs_off = ASMIE_OFF_Q4_K_QS + (sb/2)*32 */
    lsl     x16, x15, #5
    add     x16, x16, #ASMIE_OFF_Q8_K_QS
    add     x16, x16, x13                   /* total A byte offset for sb_lo */
    lsl     x17, x15, #4
    add     x17, x17, #ASMIE_OFF_Q4_K_QS
    add     x17, x17, x14                   /* total B byte offset for chunk */

    /* ---- Low nibbles (sb = even) ---- */
    ldp     x4, x5, [sp, #0]
    add     x4, x4, x16
    add     x5, x5, x16
    ldp     q0, q1, [x4]
    ldp     q2, q3, [x5]
    trn1    v16.2d, v0.2d, v2.2d
    trn2    v17.2d, v0.2d, v2.2d
    trn1    v18.2d, v1.2d, v3.2d
    trn2    v19.2d, v1.2d, v3.2d
    cmp     x1, #2
    b.ls    ASMIE_L(gq4km_lo_b)
    ldp     x6, x7, [sp, #16]
    add     x6, x6, x16
    add     x7, x7, x16
    ldp     q0, q1, [x6]
    ldp     q2, q3, [x7]
    trn1    v20.2d, v0.2d, v2.2d
    trn2    v21.2d, v0.2d, v2.2d
    trn1    v22.2d, v1.2d, v3.2d
    trn2    v23.2d, v1.2d, v3.2d

ASMIE_L(gq4km_lo_b):
    /* B-pair 0 lo */
    ldp     x4, x5, [sp, #32]
    add     x4, x4, x17
    add     x5, x5, x17
    ldp     q0, q1, [x4]
    ldp     q2, q3, [x5]
    and     v0.16b, v0.16b, v31.16b
    and     v1.16b, v1.16b, v31.16b
    and     v2.16b, v2.16b, v31.16b
    and     v3.16b, v3.16b, v31.16b
    trn1    v24.2d, v0.2d, v2.2d
    trn2    v25.2d, v0.2d, v2.2d
    trn1    v26.2d, v1.2d, v3.2d
    trn2    v27.2d, v1.2d, v3.2d
    V5_Q4K_SMMLA_BPAIR v12, v14, 64, 72

    /* B-pair 1 lo */
    ldp     x4, x5, [sp, #48]
    add     x4, x4, x17
    add     x5, x5, x17
    ldp     q0, q1, [x4]
    ldp     q2, q3, [x5]
    and     v0.16b, v0.16b, v31.16b
    and     v1.16b, v1.16b, v31.16b
    and     v2.16b, v2.16b, v31.16b
    and     v3.16b, v3.16b, v31.16b
    trn1    v24.2d, v0.2d, v2.2d
    trn2    v25.2d, v0.2d, v2.2d
    trn1    v26.2d, v1.2d, v3.2d
    trn2    v27.2d, v1.2d, v3.2d
    V5_Q4K_SMMLA_BPAIR v13, v15, 80, 88

    /* ---- High nibbles (sb = odd) ---- */
    add     x15, x15, #1
    add     x16, x16, #32
    ldp     x4, x5, [sp, #0]
    add     x4, x4, x16
    add     x5, x5, x16
    ldp     q0, q1, [x4]
    ldp     q2, q3, [x5]
    trn1    v16.2d, v0.2d, v2.2d
    trn2    v17.2d, v0.2d, v2.2d
    trn1    v18.2d, v1.2d, v3.2d
    trn2    v19.2d, v1.2d, v3.2d
    cmp     x1, #2
    b.ls    ASMIE_L(gq4km_hi_b)
    ldp     x6, x7, [sp, #16]
    add     x6, x6, x16
    add     x7, x7, x16
    ldp     q0, q1, [x6]
    ldp     q2, q3, [x7]
    trn1    v20.2d, v0.2d, v2.2d
    trn2    v21.2d, v0.2d, v2.2d
    trn1    v22.2d, v1.2d, v3.2d
    trn2    v23.2d, v1.2d, v3.2d

ASMIE_L(gq4km_hi_b):
    /* B-pair 0 hi */
    ldp     x4, x5, [sp, #32]
    add     x4, x4, x17
    add     x5, x5, x17
    ldp     q0, q1, [x4]
    ldp     q2, q3, [x5]
    ushr    v0.16b, v0.16b, #4
    ushr    v1.16b, v1.16b, #4
    ushr    v2.16b, v2.16b, #4
    ushr    v3.16b, v3.16b, #4
    trn1    v24.2d, v0.2d, v2.2d
    trn2    v25.2d, v0.2d, v2.2d
    trn1    v26.2d, v1.2d, v3.2d
    trn2    v27.2d, v1.2d, v3.2d
    V5_Q4K_SMMLA_BPAIR v12, v14, 64, 72

    /* B-pair 1 hi */
    ldp     x4, x5, [sp, #48]
    add     x4, x4, x17
    add     x5, x5, x17
    ldp     q0, q1, [x4]
    ldp     q2, q3, [x5]
    ushr    v0.16b, v0.16b, #4
    ushr    v1.16b, v1.16b, #4
    ushr    v2.16b, v2.16b, #4
    ushr    v3.16b, v3.16b, #4
    trn1    v24.2d, v0.2d, v2.2d
    trn2    v25.2d, v0.2d, v2.2d
    trn1    v26.2d, v1.2d, v3.2d
    trn2    v27.2d, v1.2d, v3.2d
    V5_Q4K_SMMLA_BPAIR v13, v15, 80, 88

    add     x15, x15, #1
    cmp     x15, #8
    b.lo    ASMIE_L(gq4km_chunk)

    /* 4. Finalize K-block: C += da * (db * sumi - dmb * summ) */
    ldp     x4, x5, [sp, #0]
    add     x4, x4, x13
    add     x5, x5, x13
    ldr     s0, [x4, #ASMIE_OFF_Q8_K_D]
    ldr     s1, [x5, #ASMIE_OFF_Q8_K_D]
    ins     v0.s[1], v0.s[0]
    ins     v0.s[2], v1.s[0]
    ins     v0.s[3], v1.s[0]                /* da_a0 */

    ldp     q24, q25, [sp, #192]            /* db_b0, db_b1 */
    ldp     q26, q27, [sp, #224]            /* dmb_b0, dmb_b1 */
    ldp     q28, q29, [sp, #128]            /* summ[a0,b0], summ[a0,b1] */
    scvtf   v12.4s, v12.4s
    scvtf   v13.4s, v13.4s
    scvtf   v28.4s, v28.4s
    scvtf   v29.4s, v29.4s
    fmul    v12.4s, v12.4s, v24.4s
    fmls    v12.4s, v28.4s, v26.4s
    fmla    v8.4s,  v12.4s, v0.4s
    fmul    v13.4s, v13.4s, v25.4s
    fmls    v13.4s, v29.4s, v27.4s
    fmla    v9.4s,  v13.4s, v0.4s

    cmp     x1, #2
    b.ls    ASMIE_L(gq4km_k_next)
    ldp     x6, x7, [sp, #16]
    add     x6, x6, x13
    add     x7, x7, x13
    ldr     s0, [x6, #ASMIE_OFF_Q8_K_D]
    ldr     s1, [x7, #ASMIE_OFF_Q8_K_D]
    ins     v0.s[1], v0.s[0]
    ins     v0.s[2], v1.s[0]
    ins     v0.s[3], v1.s[0]                /* da_a1 */
    ldp     q28, q29, [sp, #160]            /* summ[a1,b0], summ[a1,b1] */
    scvtf   v14.4s, v14.4s
    scvtf   v15.4s, v15.4s
    scvtf   v28.4s, v28.4s
    scvtf   v29.4s, v29.4s
    fmul    v14.4s, v14.4s, v24.4s
    fmls    v14.4s, v28.4s, v26.4s
    fmla    v10.4s, v14.4s, v0.4s
    fmul    v15.4s, v15.4s, v25.4s
    fmls    v15.4s, v29.4s, v27.4s
    fmla    v11.4s, v15.4s, v0.4s

ASMIE_L(gq4km_k_next):
    add     x13, x13, #ASMIE_SIZEOF_BLOCK_Q8_K
    add     x14, x14, #ASMIE_SIZEOF_BLOCK_Q4_K
    subs    x8, x8, #1
    b.ne    ASMIE_L(gq4km_k_loop)

    /* Untwist 4x4 tile into [sp + 128..191] and store mr x nr into C */
    trn1    v0.2d, v8.2d,  v9.2d
    trn2    v1.2d, v8.2d,  v9.2d
    trn1    v2.2d, v10.2d, v11.2d
    trn2    v3.2d, v10.2d, v11.2d
    stp     q0, q1, [sp, #128]
    stp     q2, q3, [sp, #160]

    madd    x4, x0, x26, x19
    add     x4, x4, x2, lsl #2
    add     x5, sp, #128
    mov     x6, x1
ASMIE_L(gq4km_st_r):
    mov     x7, x4
    mov     x9, x5
    mov     x10, x3
    tst     w25, #1
    b.ne    ASMIE_L(gq4km_st_ca)
ASMIE_L(gq4km_st_c):
    ldr     w11, [x9], #4
    str     w11, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq4km_st_c)
    b       ASMIE_L(gq4km_st_rn)
ASMIE_L(gq4km_st_ca):
    ldr     s0, [x9], #4
    ldr     s1, [x7]
    fadd    s0, s0, s1
    str     s0, [x7], #4
    subs    x10, x10, #1
    b.ne    ASMIE_L(gq4km_st_ca)
ASMIE_L(gq4km_st_rn):
    add     x4, x4, x26
    add     x5, x5, #16
    subs    x6, x6, #1
    b.ne    ASMIE_L(gq4km_st_r)

    add     x2, x2, #4
    cmp     x2, x23
    b.lo    ASMIE_L(gq4km_j_loop)

    add     x0, x0, #4
    cmp     x0, x22
    b.lo    ASMIE_L(gq4km_i_loop)
    b       ASMIE_L(gq4km_done)

ASMIE_L(gq4km_zero_c):
    tst     w25, #1
    b.ne    ASMIE_L(gq4km_done)
    mov     x0, #0
ASMIE_L(gq4km_zc_r):
    madd    x4, x0, x26, x19
    mov     x5, x23
ASMIE_L(gq4km_zc_c):
    str     wzr, [x4], #4
    subs    x5, x5, #1
    b.ne    ASMIE_L(gq4km_zc_c)
    add     x0, x0, #1
    cmp     x0, x22
    b.lo    ASMIE_L(gq4km_zc_r)

ASMIE_L(gq4km_done):
    add     sp, sp, #256
    ASMIE_A64_EPILOGUE 5, 4, 0, 0
ASMIE_L(gq4km_null):
    ret
ASMIE_FUNC_END asmie_gemm_tiled_q4_k_q8_k_a64_i8mm

#endif /* __aarch64__ || _M_ARM64 */

ASMIE_FILE_FOOTER
