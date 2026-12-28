/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_avx2_lut.S
 *
 * Novel T-MAC / BitNet b1.58 (TQ1_58) Register-LUT Assembly Engine for x86-64
 * AVX2 + FMA + F16C (ZERO multipliers in the inner matmul loop!):
 *
 *   - asmie_lut_build_tq1_58_avx2          : AVX2 7-bit [-63,+63] pair-LUT builder
 *   - asmie_vec_dot_tq1_58_lut_avx2        : Row-major 34B block dot product
 *   - asmie_gemv_tq1_58_lut_avx2           : 16x128 tile 14-insn vpshufb GEMV
 *   - asmie_fused_gate_up_swiglu_tq1_58_avx2 : Lockstep 16-row fused Gate+Up SwiGLU
 *
 * Mathematical zero-overflow invariants:
 *   - Activations quantized to q[i] in [-63, +63] -> |q_a +/- q_b| <= 126 <= 127 (i8)
 *   - 64 pairs summed per 128-elem block -> |sum| <= 8064 < 32767 (i16)
 *   - vpmaddubsw(ones_u8, signed_lut_pairs) places unsigned 0x01 in src1!
 *
 * Strict SysV AMD64 & Microsoft Win64 ABI compliance; vzeroupper on all exits.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* ----------------------------------------------------------------------------
 * Helper Macro: Inline 8-lane Cody-Waite Degree-6 SwiGLU on ymm_g, ymm_u -> ymm_g
 *   Computes: ymm_g = (ymm_g * ymm_u) / (1.0f + expf(-ymm_g))
 *   Clobbers: ymm10, ymm11, ymm12, ymm13, ymm14, ymm15
 * ---------------------------------------------------------------------------- */
.macro ASMIE_AVX2_SWIGLU_YMM ymm_g, ymm_u
    vxorps      ymm10, \ymm_g, ymmword ptr [rip + ASMIE_L(lut_signbit)] /* -g */
    vmaxps      ymm10, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_lo)]
    vminps      ymm10, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_hi)]
    vmovaps     ymm11, ymmword ptr [rip + ASMIE_L(lut_exp_magic)]
    vfmadd231ps ymm11, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_log2e)]
    vsubps      ymm12, ymm11, ymmword ptr [rip + ASMIE_L(lut_exp_magic)]
    vpaddd      ymm11, ymm11, ymmword ptr [rip + ASMIE_L(lut_exp_bias127)]
    vpslld      ymm11, ymm11, 23                                        /* 2^k */
    vfnmadd231ps ymm10, ymm12, ymmword ptr [rip + ASMIE_L(lut_exp_ln2_hi)]
    vfnmadd231ps ymm10, ymm12, ymmword ptr [rip + ASMIE_L(lut_exp_ln2_lo)]
    vmovaps     ymm13, ymmword ptr [rip + ASMIE_L(lut_exp_c6)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_c5)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_c4)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_c3)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_c2)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_one)]
    vfmadd213ps ymm13, ymm10, ymmword ptr [rip + ASMIE_L(lut_exp_one)]
    vmulps      ymm13, ymm13, ymm11                                     /* exp(-g) */
    vaddps      ymm13, ymm13, ymmword ptr [rip + ASMIE_L(lut_exp_one)]  /* 1+exp(-g) */
    vmulps      \ymm_g, \ymm_g, \ymm_u
    vdivps      \ymm_g, \ymm_g, ymm13
.endm

/* ============================================================================
 * 1. void asmie_lut_build_tq1_58_avx2(void *lut_out, const float *x, size_t k)
 *    Builds k/128 `asmie_lut_block_tq1_58_t` (1056B) blocks using AVX2 vpsignb.
 *    ARG1=rdi(lut_out), ARG2=rsi(x), ARG3=rdx(k)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_lut_build_tq1_58_avx2
    /* Local stack (32B): holds 32 quantized int8s for current 32-elem chunk */
    ASMIE_X64_PROLOGUE 3, 0, 10, 1, 32      /* xmm0..xmm15 */

    shr         rdx, 7                      /* nb = k / 128 */
    test        rdx, rdx
    jz          ASMIE_L(lut_bld_done)

    vmovdqa     ymm8,  ymmword ptr [rip + ASMIE_L(lut_abs_mask)]
    vmovaps     ymm9,  ymmword ptr [rip + ASMIE_L(lut_f63)]
    vmovdqa     ymm10, ymmword ptr [rip + ASMIE_L(lut_sign_a)]
    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(lut_sign_b)]
    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(lut_shuf_a)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(lut_shuf_b)]
    vmovaps     ymm14, ymmword ptr [rip + ASMIE_L(lut_neg_f63)]

ASMIE_ALIGN_LOOP
ASMIE_L(lut_bld_blk):
    /* ---- Pass 1: absmax & sum_x across 128 floats (4 iterations of 32) ---- */
    vxorps      ymm0, ymm0, ymm0            /* absmax acc 0 */
    vxorps      ymm1, ymm1, ymm1            /* absmax acc 1 */
    vxorps      ymm2, ymm2, ymm2            /* sum acc 0 */
    vxorps      ymm3, ymm3, ymm3            /* sum acc 1 */
    xor         rax, rax                    /* byte offset 0..512 step 128 */

ASMIE_ALIGN_LOOP
ASMIE_L(lut_bld_p1):
    vmovups     ymm4, ymmword ptr [rsi + rax +  0]
    vmovups     ymm5, ymmword ptr [rsi + rax + 32]
    vmovups     ymm6, ymmword ptr [rsi + rax + 64]
    vmovups     ymm7, ymmword ptr [rsi + rax + 96]

    vaddps      ymm2, ymm2, ymm4
    vaddps      ymm3, ymm3, ymm5
    vaddps      ymm2, ymm2, ymm6
    vaddps      ymm3, ymm3, ymm7

    vandps      ymm4, ymm4, ymm8
    vandps      ymm5, ymm5, ymm8
    vandps      ymm6, ymm6, ymm8
    vandps      ymm7, ymm7, ymm8
    vmaxps      ymm0, ymm0, ymm4
    vmaxps      ymm1, ymm1, ymm5
    vmaxps      ymm0, ymm0, ymm6
    vmaxps      ymm1, ymm1, ymm7

    add         rax, 128
    cmp         rax, 512
    jb          ASMIE_L(lut_bld_p1)

    /* Reduce absmax -> xmm0[0] */
    vmaxps      ymm0, ymm0, ymm1
    vextractf128 xmm4, ymm0, 1
    vmaxps      xmm0, xmm0, xmm4
    vshufps     xmm4, xmm0, xmm0, 0x4E
    vmaxps      xmm0, xmm0, xmm4
    vshufps     xmm4, xmm0, xmm0, 0xB1
    vmaxps      xmm0, xmm0, xmm4            /* xmm0[0] = absmax */

    /* Reduce sum_x -> xmm2[0] */
    vaddps      ymm2, ymm2, ymm3
    vextractf128 xmm4, ymm2, 1
    vaddps      xmm2, xmm2, xmm4
    vhaddps     xmm2, xmm2, xmm2
    vhaddps     xmm2, xmm2, xmm2            /* xmm2[0] = sum_x */

    /* Store d = absmax / 63.0f, sum_x, and zero pad[24] */
    vdivss      xmm4, xmm0, xmm9            /* d = absmax / 63.0f */
    vmovss      dword ptr [rdi + ASMIE_OFF_TQ1_58_LUT_D], xmm4
    vmovss      dword ptr [rdi + ASMIE_OFF_TQ1_58_LUT_SUM_X], xmm2
    vxorps      xmm5, xmm5, xmm5
    vmovups     xmmword ptr [rdi + 1032], xmm5
    vmovq       qword ptr [rdi + 1048], xmm5

    /* Compute inv_d = (absmax > 0) ? (63.0f / absmax) : 0.0f -> ymm15 */
    vxorps      xmm15, xmm15, xmm15
    vucomiss    xmm0, xmm15
    jbe         ASMIE_L(lut_bld_zero_id)
    vdivss      xmm15, xmm9, xmm0
ASMIE_L(lut_bld_zero_id):
    vbroadcastss ymm15, xmm15

    /* ---- Pass 2: 4 chunks of 32 floats -> 16 pairs (256B LUT) per chunk ---- */
    xor         r8, r8                      /* x byte offset: 0, 128, 256, 384 */
    mov         r9, rdi                     /* dst LUT write pointer */

ASMIE_ALIGN_LOOP
ASMIE_L(lut_bld_chunk):
    /* Quantize 32 floats -> 32 int8s in [-63, +63] with AVX2 lane-order fix */
    vmulps      ymm0, ymm15, ymmword ptr [rsi + r8 +  0]
    vmulps      ymm1, ymm15, ymmword ptr [rsi + r8 + 32]
    vmulps      ymm2, ymm15, ymmword ptr [rsi + r8 + 64]
    vmulps      ymm3, ymm15, ymmword ptr [rsi + r8 + 96]

    vmaxps      ymm0, ymm0, ymm14
    vminps      ymm0, ymm0, ymm9
    vmaxps      ymm1, ymm1, ymm14
    vminps      ymm1, ymm1, ymm9
    vmaxps      ymm2, ymm2, ymm14
    vminps      ymm2, ymm2, ymm9
    vmaxps      ymm3, ymm3, ymm14
    vminps      ymm3, ymm3, ymm9

    vcvtps2dq   ymm0, ymm0
    vcvtps2dq   ymm1, ymm1
    vcvtps2dq   ymm2, ymm2
    vcvtps2dq   ymm3, ymm3

    vpackssdw   ymm0, ymm0, ymm1
    vpermq      ymm0, ymm0, 0xD8
    vpackssdw   ymm2, ymm2, ymm3
    vpermq      ymm2, ymm2, 0xD8
    vpacksswb   ymm0, ymm0, ymm2
    vpermq      ymm0, ymm0, 0xD8
    vmovdqu     ymmword ptr [rsp], ymm0     /* 32 contiguous int8s: [a0,b0,...,a15,b15] */

    /* Build 16 pair LUTs (2 pairs = 32B per iteration, 8 iterations) */
    xor         r10, r10                    /* byte offset into [rsp]: 0..32 step 4 */

ASMIE_ALIGN_LOOP
ASMIE_L(lut_bld_pair2):
    vpbroadcastd ymm1, dword ptr [rsp + r10] /* each 4B lane = [a0, b0, a1, b1] */
    vpshufb     ymm2, ymm1, ymm12           /* lo128 = 16*a0, hi128 = 16*a1 */
    vpshufb     ymm3, ymm1, ymm13           /* lo128 = 16*b0, hi128 = 16*b1 */
    vpsignb     ymm2, ymm2, ymm10           /* [-a,-a,-a, 0,0,0, +a,+a,+a, 0..] */
    vpsignb     ymm3, ymm3, ymm11           /* [-b, 0,+b,-b,0,+b,-b, 0,+b, 0..] */
    vpaddb      ymm2, ymm2, ymm3            /* exact 16B LUTs for pair 2i and 2i+1! */
    vmovdqu     ymmword ptr [r9], ymm2

    add         r9,  32
    add         r10, 4
    cmp         r10, 32
    jb          ASMIE_L(lut_bld_pair2)

    add         r8, 128
    cmp         r8, 512
    jb          ASMIE_L(lut_bld_chunk)

    add         rsi, 512                    /* 128 floats */
    add         rdi, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rdx
    jnz         ASMIE_L(lut_bld_blk)

ASMIE_L(lut_bld_done):
    ASMIE_X64_EPILOGUE 0, 10, 1, 32
ASMIE_FUNC_END asmie_lut_build_tq1_58_avx2

/* ============================================================================
 * 2. void asmie_vec_dot_tq1_58_lut_avx2(float *out, const void *w_row, const void *lut, size_t n)
 *    High-IPC 8-byte unrolled 4-accumulator LUT dot product (saturates both
 *    L1d load ports at 2 lookups/cycle, zero vpgatherdd latency stall!):
 *      - Loads 8 packed weight bytes into a 64-bit GPR once per 16 LUT lookups
 *      - Accumulates into 4 independent int32 chains to hide add dependency
 *      - Bit-exact integer parity with portable C!
 * ============================================================================ */
.macro _ASMIE_TQ_VDOT_PAIR lo_off, hi_off, acc_lo, acc_hi
    mov         r9, r8
    and         r9d, 0x0F
    movsx       r9d, byte ptr [r10 + r9 + \lo_off]
    add         \acc_lo, r9d
    shr         r8, 4
    mov         r9, r8
    and         r9d, 0x0F
    movsx       r9d, byte ptr [r11 + r9 + \hi_off]
    add         \acc_hi, r9d
    shr         r8, 4
.endm

ASMIE_FUNC_HIDDEN asmie_vec_dot_tq1_58_lut_avx2
    ASMIE_X64_PROLOGUE 4, 3, 0, 1, 0        /* rbx, rbp, r12; xmm0..xmm5 */

    vxorps      xmm0, xmm0, xmm0
    shr         rcx, 7                      /* nb = n / 128 */
    test        rcx, rcx
    jz          ASMIE_L(vdot_tq_done)

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_tq_blk):
    xor         eax, eax
    xor         ebx, ebx
    xor         ebp, ebp
    xor         r12d, r12d
    mov         r10, rdx                    /* lut[0..31] */
    lea         r11, [rdx + 512]            /* lut[32..63] */

    /* Chunk 0: bytes 0..7 -> lut[0..7] & lut[32..39] */
    mov         r8, qword ptr [rsi + ASMIE_OFF_TQ1_58_QS + 0]
    _ASMIE_TQ_VDOT_PAIR   0,   0, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  16,  16, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  32,  32, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  48,  48, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  64,  64, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  80,  80, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  96,  96, eax, ebx
    _ASMIE_TQ_VDOT_PAIR 112, 112, ebp, r12d

    /* Chunk 1: bytes 8..15 -> lut[8..15] & lut[40..47] */
    add         r10, 128
    add         r11, 128
    mov         r8, qword ptr [rsi + ASMIE_OFF_TQ1_58_QS + 8]
    _ASMIE_TQ_VDOT_PAIR   0,   0, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  16,  16, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  32,  32, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  48,  48, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  64,  64, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  80,  80, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  96,  96, eax, ebx
    _ASMIE_TQ_VDOT_PAIR 112, 112, ebp, r12d

    /* Chunk 2: bytes 16..23 -> lut[16..23] & lut[48..55] */
    add         r10, 128
    add         r11, 128
    mov         r8, qword ptr [rsi + ASMIE_OFF_TQ1_58_QS + 16]
    _ASMIE_TQ_VDOT_PAIR   0,   0, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  16,  16, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  32,  32, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  48,  48, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  64,  64, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  80,  80, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  96,  96, eax, ebx
    _ASMIE_TQ_VDOT_PAIR 112, 112, ebp, r12d

    /* Chunk 3: bytes 24..31 -> lut[24..31] & lut[56..63] */
    add         r10, 128
    add         r11, 128
    mov         r8, qword ptr [rsi + ASMIE_OFF_TQ1_58_QS + 24]
    _ASMIE_TQ_VDOT_PAIR   0,   0, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  16,  16, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  32,  32, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  48,  48, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  64,  64, eax, ebx
    _ASMIE_TQ_VDOT_PAIR  80,  80, ebp, r12d
    _ASMIE_TQ_VDOT_PAIR  96,  96, eax, ebx
    _ASMIE_TQ_VDOT_PAIR 112, 112, ebp, r12d

    add         eax, ebx
    add         ebp, r12d
    add         eax, ebp
    vcvtsi2ss   xmm2, xmm2, eax

    movzx       r9d, word ptr [rsi + ASMIE_OFF_TQ1_58_D]
    vmovd       xmm1, r9d
    vcvtph2ps   xmm1, xmm1
    vmulss      xmm1, xmm1, dword ptr [rdx + ASMIE_OFF_TQ1_58_LUT_D]
    vfmadd231ss xmm0, xmm2, xmm1

    add         rsi, ASMIE_SIZEOF_BLOCK_TQ1_58
    add         rdx, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rcx
    jnz         ASMIE_L(vdot_tq_blk)

ASMIE_L(vdot_tq_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 3, 0, 1, 0
ASMIE_FUNC_END asmie_vec_dot_tq1_58_lut_avx2

/* ============================================================================
 * 3. void asmie_gemv_tq1_58_lut_avx2(float *y, const void *w_tiles, const void *lut,
 *                                    size_t m, size_t k)
 *    Flagship 64-row (4-strip lockstep) T-MAC register-LUT GEMV:
 *      - Loads each 64B LUT chunk ONCE across 4 x 16-row strips (4x LUT reuse!)
 *      - Keeps all 8 x i16 accumulators (64 rows) in ymm0..ymm7 with ZERO spills
 *        in the 16-group inner loop; accumulates FP32 tile totals on 32B-aligned
 *        L1d-hot stack once per 8,192 MACs (16,384 FLOPs)!
 *      - Clean 1-strip (16-row) and partial (<16-row) tails with zero OOB stores.
 * ============================================================================ */
.macro _ASMIE_TQ_STRIP_BODY w_reg, acc_lo, acc_hi
    vmovdqu     ymm12, ymmword ptr [\w_reg + ASMIE_OFF_TQ1_58_TILE_QS + r10]
    vpand       ymm13, ymm12, ymm8
    vpsrlw      ymm14, ymm12, 4
    vpand       ymm14, ymm14, ymm8
    vpshufb     ymm13, ymm10, ymm13
    vpshufb     ymm14, ymm11, ymm14
    vpunpcklbw  ymm12, ymm13, ymm14
    vpunpckhbw  ymm15, ymm13, ymm14
    vpmaddubsw  ymm12, ymm9,  ymm12
    vpmaddubsw  ymm15, ymm9,  ymm15
    vpaddw      \acc_lo, \acc_lo, ymm12
    vpaddw      \acc_hi, \acc_hi, ymm15
.endm

.macro _ASMIE_TQ_COLLAPSE_TO_STK w_reg, lo_y, lo_x, hi_y, hi_x, stk_off
    vextracti128 xmm12, \lo_y, 1
    vpaddw      xmm12, \lo_x, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [\w_reg + ASMIE_OFF_TQ1_58_TILE_D +  0]
    vmulps      ymm13, ymm13, ymm10
    vmovups     ymm14, ymmword ptr [rsp + (\stk_off) +  0]
    vfmadd231ps ymm14, ymm12, ymm13
    vmovups     ymmword ptr [rsp + (\stk_off) +  0], ymm14

    vextracti128 xmm12, \hi_y, 1
    vpaddw      xmm12, \hi_x, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [\w_reg + ASMIE_OFF_TQ1_58_TILE_D + 16]
    vmulps      ymm13, ymm13, ymm10
    vmovups     ymm14, ymmword ptr [rsp + (\stk_off) + 32]
    vfmadd231ps ymm14, ymm12, ymm13
    vmovups     ymmword ptr [rsp + (\stk_off) + 32], ymm14
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_tq1_58_lut_avx2
    /* Local 256B buffer (16B aligned):
     *   [rsp +   0..255] : 64 FP32 accumulators (4 strips x 16 rows) in 4-strip loop,
     *                      also reused as 64B tail scratch buffer for partial <16 rows.
     */
    ASMIE_X64_PROLOGUE 5, 4, 10, 1, 256     /* rbx,rbp,r12,r13; xmm6..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_tq_done)

    mov         r9, r8
    shr         r9, 7                       /* r9 = nb = k / 128 */
    test        r9, r9
    jnz         ASMIE_L(gv_tq_nb_nz)

    /* k < 128: zero y[0..m-1] cleanly */
    xor         rax, rax
ASMIE_L(gv_tq_zero_lp):
    mov         dword ptr [rdi + rax*4], 0
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(gv_tq_zero_lp)
    jmp         ASMIE_L(gv_tq_done)

ASMIE_L(gv_tq_nb_nz):
    mov         rbp, rdx                    /* rbp = lut_base */
    imul        r8,  r9, ASMIE_SIZEOF_TILE_TQ1_58 /* r8 = strip_bytes = nb * 544 */

    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(lut_mask_0f)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(lut_ones_u8)]

    cmp         rcx, 64
    jb          ASMIE_L(gv_tq_s1_chk)

    /* ======== 4-STRIP (64-ROW) LOCKSTEP MAIN LOOP (4x LUT REUSE!) ======== */
ASMIE_ALIGN_LOOP
ASMIE_L(gv_tq_s4_strip):
    lea         rdx, [rsi + r8]             /* strip 1 */
    lea         r12, [rdx + r8]             /* strip 2 */
    lea         r13, [r12 + r8]             /* strip 3 */

    vxorps      ymm0, ymm0, ymm0
    vmovups     ymmword ptr [rsp +   0], ymm0
    vmovups     ymmword ptr [rsp +  32], ymm0
    vmovups     ymmword ptr [rsp +  64], ymm0
    vmovups     ymmword ptr [rsp +  96], ymm0
    vmovups     ymmword ptr [rsp + 128], ymm0
    vmovups     ymmword ptr [rsp + 160], ymm0
    vmovups     ymmword ptr [rsp + 192], ymm0
    vmovups     ymmword ptr [rsp + 224], ymm0

    mov         rax, rbp                    /* lut_cur */
    mov         rbx, r9                     /* b_rem = nb */

ASMIE_ALIGN_LOOP
ASMIE_L(gv_tq_s4_kblk):
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [r12 + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [r12 + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [r13 + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [r13 + ASMIE_SIZEOF_TILE_TQ1_58 + 256]

    vpxor       ymm0, ymm0, ymm0            /* strip 0 i16 rows 0..7 */
    vpxor       ymm1, ymm1, ymm1            /* strip 0 i16 rows 8..15 */
    vpxor       ymm2, ymm2, ymm2            /* strip 1 i16 rows 0..7 */
    vpxor       ymm3, ymm3, ymm3            /* strip 1 i16 rows 8..15 */
    vpxor       ymm4, ymm4, ymm4            /* strip 2 i16 rows 0..7 */
    vpxor       ymm5, ymm5, ymm5            /* strip 2 i16 rows 8..15 */
    vpxor       ymm6, ymm6, ymm6            /* strip 3 i16 rows 0..7 */
    vpxor       ymm7, ymm7, ymm7            /* strip 3 i16 rows 8..15 */

    xor         r10d, r10d                  /* g_w_off: 0..512 step 32 */
    xor         r11d, r11d                  /* g_l_off: 0..1024 step 64 */

ASMIE_ALIGN_LOOP
ASMIE_L(gv_tq_s4_g16):
    /* Load 64B LUT ONCE and reuse across ALL 4 strips (64 output rows)! */
    vmovdqu     ymm10, ymmword ptr [rax + r11 +  0]
    vmovdqu     ymm11, ymmword ptr [rax + r11 + 32]

    _ASMIE_TQ_STRIP_BODY rsi, ymm0, ymm1
    _ASMIE_TQ_STRIP_BODY rdx, ymm2, ymm3
    _ASMIE_TQ_STRIP_BODY r12, ymm4, ymm5
    _ASMIE_TQ_STRIP_BODY r13, ymm6, ymm7

    add         r10, 32
    add         r11, 64
    cmp         r10, 512
    jb          ASMIE_L(gv_tq_s4_g16)

    /* Collapse 4 strips' exact i16 sums -> FP32 accumulators on L1d-hot stack */
    vbroadcastss ymm10, dword ptr [rax + ASMIE_OFF_TQ1_58_LUT_D]
    _ASMIE_TQ_COLLAPSE_TO_STK rsi, ymm0, xmm0, ymm1, xmm1,   0
    _ASMIE_TQ_COLLAPSE_TO_STK rdx, ymm2, xmm2, ymm3, xmm3,  64
    _ASMIE_TQ_COLLAPSE_TO_STK r12, ymm4, xmm4, ymm5, xmm5, 128
    _ASMIE_TQ_COLLAPSE_TO_STK r13, ymm6, xmm6, ymm7, xmm7, 192

    add         rsi, ASMIE_SIZEOF_TILE_TQ1_58
    add         rdx, ASMIE_SIZEOF_TILE_TQ1_58
    add         r12, ASMIE_SIZEOF_TILE_TQ1_58
    add         r13, ASMIE_SIZEOF_TILE_TQ1_58
    add         rax, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rbx
    jnz         ASMIE_L(gv_tq_s4_kblk)

    /* Write out 64 FP32 outputs */
    vmovups     ymm0, ymmword ptr [rsp +   0]
    vmovups     ymm1, ymmword ptr [rsp +  32]
    vmovups     ymm2, ymmword ptr [rsp +  64]
    vmovups     ymm3, ymmword ptr [rsp +  96]
    vmovups     ymm4, ymmword ptr [rsp + 128]
    vmovups     ymm5, ymmword ptr [rsp + 160]
    vmovups     ymm6, ymmword ptr [rsp + 192]
    vmovups     ymm7, ymmword ptr [rsp + 224]
    vmovups     ymmword ptr [rdi +   0], ymm0
    vmovups     ymmword ptr [rdi +  32], ymm1
    vmovups     ymmword ptr [rdi +  64], ymm2
    vmovups     ymmword ptr [rdi +  96], ymm3
    vmovups     ymmword ptr [rdi + 128], ymm4
    vmovups     ymmword ptr [rdi + 160], ymm5
    vmovups     ymmword ptr [rdi + 192], ymm6
    vmovups     ymmword ptr [rdi + 224], ymm7

    add         rdi, 256
    mov         rsi, r13                    /* r13 already advanced to strip 4 start! */
    sub         rcx, 64
    cmp         rcx, 64
    jae         ASMIE_L(gv_tq_s4_strip)

    /* ======== 1-STRIP TAIL (1..63 ROWS) ======== */
ASMIE_L(gv_tq_s1_chk):
    test        rcx, rcx
    jz          ASMIE_L(gv_tq_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_tq_s1_strip):
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1

    mov         rax, rbp                    /* lut_cur */
    mov         rbx, r9                     /* b_rem = nb */

ASMIE_ALIGN_LOOP
ASMIE_L(gv_tq_s1_kblk):
    vpxor       ymm2, ymm2, ymm2
    vpxor       ymm3, ymm3, ymm3
    xor         r10d, r10d
    xor         r11d, r11d

ASMIE_ALIGN_LOOP
ASMIE_L(gv_tq_s1_g16):
    vmovdqu     ymm10, ymmword ptr [rax + r11 +  0]
    vmovdqu     ymm11, ymmword ptr [rax + r11 + 32]
    _ASMIE_TQ_STRIP_BODY rsi, ymm2, ymm3

    add         r10, 32
    add         r11, 64
    cmp         r10, 512
    jb          ASMIE_L(gv_tq_s1_g16)

    vbroadcastss ymm13, dword ptr [rax + ASMIE_OFF_TQ1_58_LUT_D]

    vextracti128 xmm11, ymm2, 1
    vpaddw      xmm11, xmm2, xmm11
    vpmovsxwd   ymm11, xmm11
    vcvtdq2ps   ymm11, ymm11
    vcvtph2ps   ymm12, xmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D +  0]
    vmulps      ymm12, ymm12, ymm13
    vfmadd231ps ymm0,  ymm11, ymm12

    vextracti128 xmm11, ymm3, 1
    vpaddw      xmm11, xmm3, xmm11
    vpmovsxwd   ymm11, xmm11
    vcvtdq2ps   ymm11, ymm11
    vcvtph2ps   ymm12, xmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D + 16]
    vmulps      ymm12, ymm12, ymm13
    vfmadd231ps ymm1,  ymm11, ymm12

    add         rsi, ASMIE_SIZEOF_TILE_TQ1_58
    add         rax, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rbx
    jnz         ASMIE_L(gv_tq_s1_kblk)

    cmp         rcx, 16
    jb          ASMIE_L(gv_tq_tail_store)

    vmovups     ymmword ptr [rdi +  0], ymm0
    vmovups     ymmword ptr [rdi + 32], ymm1
    add         rdi, 64
    sub         rcx, 16
    jnz         ASMIE_L(gv_tq_s1_strip)
    jmp         ASMIE_L(gv_tq_done)

ASMIE_L(gv_tq_tail_store):
    vmovups     ymmword ptr [rsp +  0], ymm0
    vmovups     ymmword ptr [rsp + 32], ymm1
    xor         rax, rax
ASMIE_L(gv_tq_tail_cp):
    mov         edx, dword ptr [rsp + rax*4]
    mov         dword ptr [rdi + rax*4], edx
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(gv_tq_tail_cp)

ASMIE_L(gv_tq_done):
    ASMIE_X64_EPILOGUE 4, 10, 1, 256
ASMIE_FUNC_END asmie_gemv_tq1_58_lut_avx2

/* ============================================================================
 * 4. void asmie_fused_gate_up_swiglu_tq1_58_avx2(float *out,
 *         const void *w_gate_tiles, const void *w_up_tiles,
 *         const void *lut, size_t m, size_t k)
 *    4-strip (32-row gate + 32-row up) lockstep T-MAC fusion:
 *      - Loads each 64B LUT chunk ONCE across ALL 4 strips (4x LUT reuse!)
 *      - Zero spills in inner loop (ymm0..ymm7 = 4 strips' i16 accs)
 *      - Inline AVX2 8-wide degree-6 Cody-Waite SwiGLU on 32 outputs!
 *    ARG1=rdi(out), ARG2=rsi(w_gate), ARG3=rdx(w_up), ARG4=rcx(lut),
 *    ARG5=r8(m), ARG6=r9(k)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_tq1_58_avx2
    /* Local 256B stack frame (16B aligned):
     *   [rsp +   0.. 63] : gate strip 0 (rows  0..15)
     *   [rsp +  64..127] : up   strip 0 (rows  0..15)
     *   [rsp + 128..191] : gate strip 1 (rows 16..31)
     *   [rsp + 192..255] : up   strip 1 (rows 16..31)
     */
    ASMIE_X64_PROLOGUE 6, 6, 10, 1, 256     /* rbx,rbp,r12..r15; xmm6..xmm15 */

    test        r8, r8
    jz          ASMIE_L(fgus_tq_done)

    mov         r14, r9
    shr         r14, 7                      /* r14 = nb = k / 128 */
    imul        r15, r14, ASMIE_SIZEOF_TILE_TQ1_58 /* r15 = strip_bytes */
    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(lut_mask_0f)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(lut_ones_u8)]

    cmp         r8, 32
    jb          ASMIE_L(fgus_tq_s1_chk)

    /* ======== 32-ROW (4-STRIP: 2 GATE + 2 UP) LOCKSTEP MAIN LOOP ======== */
ASMIE_ALIGN_LOOP
ASMIE_L(fgus_tq_s2_strip):
    lea         r12, [rsi + r15]            /* gate strip 1 */
    lea         r13, [rdx + r15]            /* up   strip 1 */

    vxorps      ymm0, ymm0, ymm0
    vmovups     ymmword ptr [rsp +   0], ymm0
    vmovups     ymmword ptr [rsp +  32], ymm0
    vmovups     ymmword ptr [rsp +  64], ymm0
    vmovups     ymmword ptr [rsp +  96], ymm0
    vmovups     ymmword ptr [rsp + 128], ymm0
    vmovups     ymmword ptr [rsp + 160], ymm0
    vmovups     ymmword ptr [rsp + 192], ymm0
    vmovups     ymmword ptr [rsp + 224], ymm0

    mov         rax, rcx                    /* lut_cur */
    mov         rbx, r14                    /* b_rem = nb */
    test        rbx, rbx
    jz          ASMIE_L(fgus_tq_s2_act)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_tq_s2_kblk):
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [r12 + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [r12 + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [r13 + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [r13 + ASMIE_SIZEOF_TILE_TQ1_58 + 256]

    vpxor       ymm0, ymm0, ymm0            /* gate0 i16 */
    vpxor       ymm1, ymm1, ymm1
    vpxor       ymm2, ymm2, ymm2            /* up0   i16 */
    vpxor       ymm3, ymm3, ymm3
    vpxor       ymm4, ymm4, ymm4            /* gate1 i16 */
    vpxor       ymm5, ymm5, ymm5
    vpxor       ymm6, ymm6, ymm6            /* up1   i16 */
    vpxor       ymm7, ymm7, ymm7

    xor         r10d, r10d
    xor         r11d, r11d

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_tq_s2_g16):
    vmovdqu     ymm10, ymmword ptr [rax + r11 +  0]
    vmovdqu     ymm11, ymmword ptr [rax + r11 + 32]

    _ASMIE_TQ_STRIP_BODY rsi, ymm0, ymm1
    _ASMIE_TQ_STRIP_BODY rdx, ymm2, ymm3
    _ASMIE_TQ_STRIP_BODY r12, ymm4, ymm5
    _ASMIE_TQ_STRIP_BODY r13, ymm6, ymm7

    add         r10, 32
    add         r11, 64
    cmp         r10, 512
    jb          ASMIE_L(fgus_tq_s2_g16)

    vbroadcastss ymm10, dword ptr [rax + ASMIE_OFF_TQ1_58_LUT_D]
    _ASMIE_TQ_COLLAPSE_TO_STK rsi, ymm0, xmm0, ymm1, xmm1,   0
    _ASMIE_TQ_COLLAPSE_TO_STK rdx, ymm2, xmm2, ymm3, xmm3,  64
    _ASMIE_TQ_COLLAPSE_TO_STK r12, ymm4, xmm4, ymm5, xmm5, 128
    _ASMIE_TQ_COLLAPSE_TO_STK r13, ymm6, xmm6, ymm7, xmm7, 192

    add         rsi, ASMIE_SIZEOF_TILE_TQ1_58
    add         rdx, ASMIE_SIZEOF_TILE_TQ1_58
    add         r12, ASMIE_SIZEOF_TILE_TQ1_58
    add         r13, ASMIE_SIZEOF_TILE_TQ1_58
    add         rax, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rbx
    jnz         ASMIE_L(fgus_tq_s2_kblk)

ASMIE_L(fgus_tq_s2_act):
    vmovups     ymm0, ymmword ptr [rsp +   0]
    vmovups     ymm1, ymmword ptr [rsp +  32]
    vmovups     ymm2, ymmword ptr [rsp +  64]
    vmovups     ymm3, ymmword ptr [rsp +  96]
    ASMIE_AVX2_SWIGLU_YMM ymm0, ymm2
    ASMIE_AVX2_SWIGLU_YMM ymm1, ymm3
    vmovups     ymmword ptr [rdi +   0], ymm0
    vmovups     ymmword ptr [rdi +  32], ymm1

    vmovups     ymm0, ymmword ptr [rsp + 128]
    vmovups     ymm1, ymmword ptr [rsp + 160]
    vmovups     ymm2, ymmword ptr [rsp + 192]
    vmovups     ymm3, ymmword ptr [rsp + 224]
    ASMIE_AVX2_SWIGLU_YMM ymm0, ymm2
    ASMIE_AVX2_SWIGLU_YMM ymm1, ymm3
    vmovups     ymmword ptr [rdi +  64], ymm0
    vmovups     ymmword ptr [rdi +  96], ymm1

    add         rdi, 128
    mov         rsi, r12                    /* gate strip 2 start! */
    mov         rdx, r13                    /* up   strip 2 start! */
    sub         r8, 32
    cmp         r8, 32
    jae         ASMIE_L(fgus_tq_s2_strip)

    /* ======== 16-ROW / PARTIAL TAIL (1..31 ROWS) ======== */
ASMIE_L(fgus_tq_s1_chk):
    test        r8, r8
    jz          ASMIE_L(fgus_tq_done)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_tq_strip):
    vxorps      ymm0, ymm0, ymm0            /* gate FP32 rows 0..7 */
    vxorps      ymm1, ymm1, ymm1            /* gate FP32 rows 8..15 */
    vxorps      ymm2, ymm2, ymm2            /* up   FP32 rows 0..7 */
    vxorps      ymm3, ymm3, ymm3            /* up   FP32 rows 8..15 */

    mov         rax, rcx                    /* r_lut = lut_base */
    mov         rbx, r14                    /* b_rem = nb */
    test        rbx, rbx
    jz          ASMIE_L(fgus_tq_act)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_tq_kblk):
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58 + 256]

    vpxor       ymm4, ymm4, ymm4            /* gate i16 rows 0..7 */
    vpxor       ymm5, ymm5, ymm5            /* gate i16 rows 8..15 */
    vpxor       ymm6, ymm6, ymm6            /* up   i16 rows 0..7 */
    vpxor       ymm7, ymm7, ymm7            /* up   i16 rows 8..15 */

    xor         r10d, r10d                  /* g_w_off: 0..512 step 32 */
    xor         r11d, r11d                  /* g_l_off: 0..1024 step 64 */

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_tq_g16):
    vmovdqu     ymm10, ymmword ptr [rax + r11 +  0]
    vmovdqu     ymm11, ymmword ptr [rax + r11 + 32]
    _ASMIE_TQ_STRIP_BODY rsi, ymm4, ymm5
    _ASMIE_TQ_STRIP_BODY rdx, ymm6, ymm7

    add         r10, 32
    add         r11, 64
    cmp         r10, 512
    jb          ASMIE_L(fgus_tq_g16)

    /* Collapse & FMA for both gate (ymm0,1) and up (ymm2,3) */
    vbroadcastss ymm10, dword ptr [rax + ASMIE_OFF_TQ1_58_LUT_D]

    vextracti128 xmm12, ymm4, 1
    vpaddw      xmm12, xmm4, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D +  0]
    vmulps      ymm13, ymm13, ymm10
    vfmadd231ps ymm0,  ymm12, ymm13

    vextracti128 xmm12, ymm5, 1
    vpaddw      xmm12, xmm5, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D + 16]
    vmulps      ymm13, ymm13, ymm10
    vfmadd231ps ymm1,  ymm12, ymm13

    vextracti128 xmm12, ymm6, 1
    vpaddw      xmm12, xmm6, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [rdx + ASMIE_OFF_TQ1_58_TILE_D +  0]
    vmulps      ymm13, ymm13, ymm10
    vfmadd231ps ymm2,  ymm12, ymm13

    vextracti128 xmm12, ymm7, 1
    vpaddw      xmm12, xmm7, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vcvtph2ps   ymm13, xmmword ptr [rdx + ASMIE_OFF_TQ1_58_TILE_D + 16]
    vmulps      ymm13, ymm13, ymm10
    vfmadd231ps ymm3,  ymm12, ymm13

    add         rsi, ASMIE_SIZEOF_TILE_TQ1_58
    add         rdx, ASMIE_SIZEOF_TILE_TQ1_58
    add         rax, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rbx
    jnz         ASMIE_L(fgus_tq_kblk)

ASMIE_L(fgus_tq_act):
    /* Inline 8-wide SwiGLU on rows 0..7 (ymm0, ymm2) and rows 8..15 (ymm1, ymm3) */
    ASMIE_AVX2_SWIGLU_YMM ymm0, ymm2
    ASMIE_AVX2_SWIGLU_YMM ymm1, ymm3

    cmp         r8, 16
    jb          ASMIE_L(fgus_tq_tail_store)

    vmovups     ymmword ptr [rdi +  0], ymm0
    vmovups     ymmword ptr [rdi + 32], ymm1
    add         rdi, 64
    sub         r8, 16
    jnz         ASMIE_L(fgus_tq_strip)
    jmp         ASMIE_L(fgus_tq_done)

ASMIE_L(fgus_tq_tail_store):
    vmovups     ymmword ptr [rsp +  0], ymm0
    vmovups     ymmword ptr [rsp + 32], ymm1
    xor         rax, rax
ASMIE_L(fgus_tq_tail_cp):
    mov         ebp, dword ptr [rsp + rax*4]
    mov         dword ptr [rdi + rax*4], ebp
    inc         rax
    cmp         rax, r8
    jb          ASMIE_L(fgus_tq_tail_cp)

ASMIE_L(fgus_tq_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 256
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_tq1_58_avx2

/* ----------------------------------------------------------------------------
 * Read-only 32-byte aligned constants
 * ---------------------------------------------------------------------------- */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_32
ASMIE_L(lut_mask_0f):
    .fill 32, 1, 0x0F
ASMIE_L(lut_gath_off):
    .long 0, 16, 32, 48, 64, 80, 96, 112
ASMIE_L(lut_mask_0f_d):
    .long 15, 15, 15, 15, 15, 15, 15, 15
ASMIE_L(lut_ones_u8):
    .fill 32, 1, 0x01
ASMIE_L(lut_abs_mask):
    .fill 8, 4, 0x7FFFFFFF
ASMIE_L(lut_f63):
    .fill 8, 4, 0x427C0000                  /* +63.0f */
ASMIE_L(lut_neg_f63):
    .fill 8, 4, 0xC27C0000                  /* -63.0f */
ASMIE_L(lut_sign_a):
    .byte -1, -1, -1,  0,  0,  0,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0
    .byte -1, -1, -1,  0,  0,  0,  1,  1,  1,  0,  0,  0,  0,  0,  0,  0
ASMIE_L(lut_sign_b):
    .byte -1,  0,  1, -1,  0,  1, -1,  0,  1,  0,  0,  0,  0,  0,  0,  0
    .byte -1,  0,  1, -1,  0,  1, -1,  0,  1,  0,  0,  0,  0,  0,  0,  0
ASMIE_L(lut_shuf_a):
    .fill 16, 1, 0
    .fill 16, 1, 2
ASMIE_L(lut_shuf_b):
    .fill 16, 1, 1
    .fill 16, 1, 3

ASMIE_L(lut_signbit):
    .fill 8, 4, 0x80000000
ASMIE_L(lut_exp_lo):
    .fill 8, 4, ASMIE_EXPF_LO_HEX
ASMIE_L(lut_exp_hi):
    .fill 8, 4, ASMIE_EXPF_HI_HEX
ASMIE_L(lut_exp_log2e):
    .fill 8, 4, ASMIE_EXPF_LOG2E_HEX
ASMIE_L(lut_exp_magic):
    .fill 8, 4, ASMIE_EXPF_MAGIC_HEX
ASMIE_L(lut_exp_ln2_hi):
    .fill 8, 4, ASMIE_EXPF_LN2_HI_HEX
ASMIE_L(lut_exp_ln2_lo):
    .fill 8, 4, ASMIE_EXPF_LN2_LO_HEX
ASMIE_L(lut_exp_c6):
    .fill 8, 4, ASMIE_EXPF_C6_HEX
ASMIE_L(lut_exp_c5):
    .fill 8, 4, ASMIE_EXPF_C5_HEX
ASMIE_L(lut_exp_c4):
    .fill 8, 4, ASMIE_EXPF_C4_HEX
ASMIE_L(lut_exp_c3):
    .fill 8, 4, ASMIE_EXPF_C3_HEX
ASMIE_L(lut_exp_c2):
    .fill 8, 4, ASMIE_EXPF_C2_HEX
ASMIE_L(lut_exp_one):
    .fill 8, 4, ASMIE_EXPF_ONE_HEX
ASMIE_L(lut_exp_bias127):
    .fill 8, 4, ASMIE_EXPF_BIAS_INT

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
