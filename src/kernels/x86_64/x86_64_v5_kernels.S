/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_v5_kernels.S
 *
 * Production x86-64 AVX2 + FMA + F16C v0.5.0 extended microkernels:
 *   1.  asmie_gemv_q4_0_r4_q8_0_avx2       (72B  4x32 repacked Q4_0 GEMV)
 *   2.  asmie_gemv_q4_0_r8_q8_0_avx2       (144B 8x32 repacked Q4_0 GEMV)
 *   3.  asmie_gemv_q8_0_r8_q8_0_avx2       (272B 8x32 repacked Q8_0 GEMV)
 *   4.  asmie_gemv_q4_k_r4_q8_k_avx2       (608B 4x256 pre-unpacked Q4_K GEMV)
 *   5.  asmie_gemv_q4_k_r8_q8_k_avx2       (1216B 8x256 pre-unpacked Q4_K GEMV)
 *   6.  asmie_gemv_mxfp4_q8_0_avx2         (zero-vpsignb +12 bias vpmaddubsw)
 *   7.  asmie_fused_gate_up_swiglu_q4_k_avx2 (4-row sequential L1d + SwiGLU)
 *   8.  asmie_rmsnorm_quant_q8_k_avx2      (fused RMSNorm + Q8_K + bsums[16])
 *   9.  asmie_add_rmsnorm_quant_q8_0_avx2  (fused Add + RMSNorm + Q8_0)
 *   10. asmie_add_rmsnorm_quant_q8_k_avx2  (fused Add + RMSNorm + Q8_K)
 *   11. asmie_flash_attn_q8_0_head_f32_avx2 (B_c=32 online FA-2 for Q8_0 KV)
 *   12. asmie_flash_attn_q4_0_head_f32_avx2 (B_c=32 online FA-2 for Q4_0 KV)
 *   13. asmie_turboquant_dot_3bit_simd_avx2 (vpermps 8-centroid LUT, ASan-safe)
 *   14. asmie_turboquant_dot_qjl_1bit_avx2 (32-float/iter sign-XOR QJL dot)
 *   15. asmie_apply_token_mask_f32_avx2    (64-bit fast-skip/fill bitset mask)
 *   16. asmie_argmax_f32_avx2              (NaN-safe 32-float/iter greedy argmax)
 *   17. asmie_gemm_tiled_q4_k_q8_k_avx2    (M=1..N tiled Q4_K x Q8_K GEMM)
 *   18. asmie_gemm_tiled_q6_k_q8_k_avx2    (M=1..N tiled Q6_K x Q8_K GEMM)
 *   19. asmie_gemm_tiled_mxfp4_q8_0_avx2   (M=1..N integer MXFP4 x Q8_0 GEMM)
 *   20. asmie_gemm_tiled_tq1_58_lut_avx2   (M=1..N tiled TQ1_58 LUT GEMM)
 *
 * Strict SysV AMD64 & Microsoft Win64 ABI compliance, CET endbr64, Apple
 * Mach-O symbol prefixing, zero TEXTREL, and vzeroupper on all exits.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* ============================================================================
 * Helper Macros: Cody-Waite Degree-6 expf(x) (<= 2 ULP) & 4-wide SwiGLU
 * ============================================================================ */
.macro V5_EXPF_YMM out_reg, x_reg, t0_reg, t1_reg
    vmaxps       \x_reg,   \x_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_lo)]
    vminps       \x_reg,   \x_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_hi)]
    vmovaps      \t0_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_magic)]
    vfmadd231ps  \t0_reg,  \x_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_log2e)]
    vsubps       \t1_reg,  \t0_reg, ymmword ptr [rip + ASMIE_L(v5_exp_magic)]
    vpaddd       \t0_reg,  \t0_reg, ymmword ptr [rip + ASMIE_L(v5_exp_bias127)]
    vpslld       \t0_reg,  \t0_reg, 23
    vfnmadd231ps \x_reg,   \t1_reg, ymmword ptr [rip + ASMIE_L(v5_exp_ln2_hi)]
    vfnmadd231ps \x_reg,   \t1_reg, ymmword ptr [rip + ASMIE_L(v5_exp_ln2_lo)]
    vmovaps      \out_reg, ymmword ptr [rip + ASMIE_L(v5_exp_c6)]
    vfmadd213ps  \out_reg, \x_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_c5)]
    vfmadd213ps  \out_reg, \x_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_c4)]
    vfmadd213ps  \out_reg, \x_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_c3)]
    vfmadd213ps  \out_reg, \x_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_c2)]
    vfmadd213ps  \out_reg, \x_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_one)]
    vfmadd213ps  \out_reg, \x_reg,  ymmword ptr [rip + ASMIE_L(v5_exp_one)]
    vmulps       \out_reg, \out_reg, \t0_reg
.endm

.macro V5_EXPF_XMM out_reg, x_reg, t0_reg, t1_reg
    vmaxps       \x_reg,   \x_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_lo)]
    vminps       \x_reg,   \x_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_hi)]
    vmovaps      \t0_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_magic)]
    vfmadd231ps  \t0_reg,  \x_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_log2e)]
    vsubps       \t1_reg,  \t0_reg, xmmword ptr [rip + ASMIE_L(v5_exp_magic)]
    vpaddd       \t0_reg,  \t0_reg, xmmword ptr [rip + ASMIE_L(v5_exp_bias127)]
    vpslld       \t0_reg,  \t0_reg, 23
    vfnmadd231ps \x_reg,   \t1_reg, xmmword ptr [rip + ASMIE_L(v5_exp_ln2_hi)]
    vfnmadd231ps \x_reg,   \t1_reg, xmmword ptr [rip + ASMIE_L(v5_exp_ln2_lo)]
    vmovaps      \out_reg, xmmword ptr [rip + ASMIE_L(v5_exp_c6)]
    vfmadd213ps  \out_reg, \x_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_c5)]
    vfmadd213ps  \out_reg, \x_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_c4)]
    vfmadd213ps  \out_reg, \x_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_c3)]
    vfmadd213ps  \out_reg, \x_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_c2)]
    vfmadd213ps  \out_reg, \x_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_one)]
    vfmadd213ps  \out_reg, \x_reg,  xmmword ptr [rip + ASMIE_L(v5_exp_one)]
    vmulps       \out_reg, \out_reg, \t0_reg
.endm

.macro V5_HSUM_I32_4 dst_xmm, y0, x0, y1, y2, y3, t_xmm
    vphaddd     \y0, \y0, \y1
    vphaddd     \y2, \y2, \y3
    vphaddd     \y0, \y0, \y2
    vextracti128 \t_xmm, \y0, 1
    vpaddd      \dst_xmm, \x0, \t_xmm
.endm

.macro V5_HSUM_I32_1 dst_xmm, y0, x0, t_xmm
    vextracti128 \t_xmm, \y0, 1
    vpaddd      \dst_xmm, \x0, \t_xmm
    vphaddd     \dst_xmm, \dst_xmm, \dst_xmm
    vphaddd     \dst_xmm, \dst_xmm, \dst_xmm
.endm

/* Helper: unpack 16B Q4_0 qs -> 32 u8 nibbles in dst_ymm (lo in 0..15, hi in 16..31)
 * Uses tmp_xmm; mask_reg holds 32x 0x0F. */
.macro V5_UNPACK_Q4_0 dst_ymm, dst_xmm, tmp_xmm, mem_expr, mask_xmm
    vmovdqu     \dst_xmm, xmmword ptr \mem_expr
    vpsrlw      \tmp_xmm, \dst_xmm, 4
    vpand       \dst_xmm, \dst_xmm, \mask_xmm
    vpand       \tmp_xmm, \tmp_xmm, \mask_xmm
    vinserti128 \dst_ymm, \dst_ymm, \tmp_xmm, 1
.endm

/* Helper: store `rem` (1..7) floats from ymm0 to [rdi] safely without OOB writes */
.macro V5_STORE_YMM0_PARTIAL rem_reg, lbl_prefix
    cmp         \rem_reg, 4
    jb          ASMIE_L(\lbl_prefix\()_lt4)
    vmovups     xmmword ptr [rdi], xmm0
    add         rdi, 16
    sub         \rem_reg, 4
    test        \rem_reg, \rem_reg
    jz          ASMIE_L(\lbl_prefix\()_done)
    vextractf128 xmm0, ymm0, 1
ASMIE_L(\lbl_prefix\()_lt4):
    vmovss      dword ptr [rdi], xmm0
    dec         \rem_reg
    jz          ASMIE_L(\lbl_prefix\()_done)
    vpshufd     xmm0, xmm0, 0x39
    vmovss      dword ptr [rdi + 4], xmm0
    dec         \rem_reg
    jz          ASMIE_L(\lbl_prefix\()_done)
    vpshufd     xmm0, xmm0, 0x39
    vmovss      dword ptr [rdi + 8], xmm0
ASMIE_L(\lbl_prefix\()_done):
.endm

/* Internal probe symbol (preserved from Wave-0) */
ASMIE_FUNC_HIDDEN asmie_x86_64_v5_stub_nop
    ASMIE_X64_PROLOGUE 1, 0, 0, 0, 0
    xor         eax, eax
    ASMIE_X64_EPILOGUE 0, 0, 0, 0
ASMIE_FUNC_END asmie_x86_64_v5_stub_nop

/* ============================================================================
 * 1. void asmie_gemv_q4_0_r4_q8_0_avx2(float *y, const void *w_r4,
 *                                      const void *x_q8, size_t m, size_t k)
 *    Canonical 72B/4x32 tile: +0 d[4] (8B), +8 qs[4][16] (64B).
 *    Zero-vpsignb unsigned vpmaddubsw with once-per-block 8*sum(x_q8) bias!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_r4_q8_0_avx2
    ASMIE_X64_PROLOGUE 5, 1, 10, 1, 0       /* rbx; xmm0..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_q4r4_done)
    mov         r9, r8
    shr         r9, 5                       /* nblk = k / 32 */
    test        r9, r9
    jz          ASMIE_L(gv_q4r4_done)

    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(v5_ones_i16)]
    vmovdqa     ymm14, ymmword ptr [rip + ASMIE_L(v5_eight_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4r4_grp):
    vxorps      xmm0, xmm0, xmm0            /* 4 row FP32 accumulators */
    mov         r10, rdx                    /* x_q8 ptr */
    mov         rax, r9                     /* blk counter */

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4r4_blk):
    vmovdqu     ymm1, ymmword ptr [r10 + ASMIE_OFF_Q8_0_QS]
    /* Compute 8 * sum(x_q8) ONCE across all 4 rows */
    vpmaddubsw  ymm2, ymm14, ymm1
    vpmaddwd    ymm2, ymm2, ymm13
    vextracti128 xmm3, ymm2, 1
    vpaddd      xmm2, xmm2, xmm3
    vphaddd     xmm2, xmm2, xmm2
    vphaddd     xmm2, xmm2, xmm2
    vpshufd     xmm15, xmm2, 0x00           /* [8*sx, 8*sx, 8*sx, 8*sx] */

    /* Row 0..3 nibbles -> unsigned vpmaddubsw -> i32 */
    V5_UNPACK_Q4_0 ymm4, xmm4, xmm8, [rsi +  8], xmm12
    vpmaddubsw  ymm4, ymm4, ymm1
    vpmaddwd    ymm4, ymm4, ymm13

    V5_UNPACK_Q4_0 ymm5, xmm5, xmm8, [rsi + 24], xmm12
    vpmaddubsw  ymm5, ymm5, ymm1
    vpmaddwd    ymm5, ymm5, ymm13

    V5_UNPACK_Q4_0 ymm6, xmm6, xmm8, [rsi + 40], xmm12
    vpmaddubsw  ymm6, ymm6, ymm1
    vpmaddwd    ymm6, ymm6, ymm13

    V5_UNPACK_Q4_0 ymm7, xmm7, xmm8, [rsi + 56], xmm12
    vpmaddubsw  ymm7, ymm7, ymm1
    vpmaddwd    ymm7, ymm7, ymm13

    /* 4-row horizontal int32 reduction */
    vphaddd     ymm4, ymm4, ymm5
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm4, xmm4, xmm5
    vpsubd      xmm4, xmm4, xmm15           /* exact sum((nib-8)*x) */
    vcvtdq2ps   xmm4, xmm4

    /* 1-insn 4x FP16 weight scale unpack * broadcast dx */
    vmovq       xmm9, qword ptr [rsi + 0]
    vcvtph2ps   xmm9, xmm9
    movzx       ebx, word ptr [r10 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm10, ebx
    vcvtph2ps   xmm10, xmm10
    vpshufd     xmm10, xmm10, 0x00
    vmulps      xmm9, xmm9, xmm10
    vfmadd231ps xmm0, xmm4, xmm9

    add         rsi, 72
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rax
    jnz         ASMIE_L(gv_q4r4_blk)

    cmp         rcx, 4
    jb          ASMIE_L(gv_q4r4_tail)
    vmovups     xmmword ptr [rdi], xmm0
    add         rdi, 16
    sub         rcx, 4
    jnz         ASMIE_L(gv_q4r4_grp)
    jmp         ASMIE_L(gv_q4r4_done)

ASMIE_L(gv_q4r4_tail):
    vmovss      dword ptr [rdi], xmm0
    dec         rcx
    jz          ASMIE_L(gv_q4r4_done)
    vpshufd     xmm0, xmm0, 0x39
    vmovss      dword ptr [rdi + 4], xmm0
    dec         rcx
    jz          ASMIE_L(gv_q4r4_done)
    vpshufd     xmm0, xmm0, 0x39
    vmovss      dword ptr [rdi + 8], xmm0

ASMIE_L(gv_q4r4_done):
    ASMIE_X64_EPILOGUE 1, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_0_r4_q8_0_avx2

/* ============================================================================
 * 2. void asmie_gemv_q4_0_r8_q8_0_avx2(float *y, const void *w_r8,
 *                                      const void *x_q8, size_t m, size_t k)
 *    Canonical 144B/8x32 tile: +0 d[8] (16B = 1 vcvtph2ps ymm), +16 qs[8][16].
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_r8_q8_0_avx2
    ASMIE_X64_PROLOGUE 5, 1, 10, 1, 0       /* rbx; xmm0..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_q4r8_done)
    mov         r9, r8
    shr         r9, 5                       /* nblk = k / 32 */
    test        r9, r9
    jz          ASMIE_L(gv_q4r8_done)

    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(v5_ones_i16)]
    vmovdqa     ymm14, ymmword ptr [rip + ASMIE_L(v5_eight_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4r8_grp):
    vxorps      ymm0, ymm0, ymm0            /* 8 row FP32 accumulators */
    mov         r10, rdx
    mov         rax, r9

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4r8_blk):
    vmovdqu     ymm1, ymmword ptr [r10 + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm2, ymm14, ymm1
    vpmaddwd    ymm2, ymm2, ymm13
    vextracti128 xmm3, ymm2, 1
    vpaddd      xmm2, xmm2, xmm3
    vphaddd     xmm2, xmm2, xmm2
    vphaddd     xmm2, xmm2, xmm2
    vpbroadcastd ymm15, xmm2                /* 8x (8*sum(x_q8)) */

    /* Rows 0..3 */
    V5_UNPACK_Q4_0 ymm4, xmm4, xmm8, [rsi +  16], xmm12
    vpmaddubsw  ymm4, ymm4, ymm1
    vpmaddwd    ymm4, ymm4, ymm13

    V5_UNPACK_Q4_0 ymm5, xmm5, xmm8, [rsi +  32], xmm12
    vpmaddubsw  ymm5, ymm5, ymm1
    vpmaddwd    ymm5, ymm5, ymm13

    V5_UNPACK_Q4_0 ymm6, xmm6, xmm8, [rsi +  48], xmm12
    vpmaddubsw  ymm6, ymm6, ymm1
    vpmaddwd    ymm6, ymm6, ymm13

    V5_UNPACK_Q4_0 ymm7, xmm7, xmm8, [rsi +  64], xmm12
    vpmaddubsw  ymm7, ymm7, ymm1
    vpmaddwd    ymm7, ymm7, ymm13

    vphaddd     ymm4, ymm4, ymm5
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm11, xmm4, xmm5           /* rows 0..3 i32 */

    /* Rows 4..7 */
    V5_UNPACK_Q4_0 ymm4, xmm4, xmm8, [rsi +  80], xmm12
    vpmaddubsw  ymm4, ymm4, ymm1
    vpmaddwd    ymm4, ymm4, ymm13

    V5_UNPACK_Q4_0 ymm5, xmm5, xmm8, [rsi +  96], xmm12
    vpmaddubsw  ymm5, ymm5, ymm1
    vpmaddwd    ymm5, ymm5, ymm13

    V5_UNPACK_Q4_0 ymm6, xmm6, xmm8, [rsi + 112], xmm12
    vpmaddubsw  ymm6, ymm6, ymm1
    vpmaddwd    ymm6, ymm6, ymm13

    V5_UNPACK_Q4_0 ymm7, xmm7, xmm8, [rsi + 128], xmm12
    vpmaddubsw  ymm7, ymm7, ymm1
    vpmaddwd    ymm7, ymm7, ymm13

    vphaddd     ymm4, ymm4, ymm5
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm4, xmm4, xmm5            /* rows 4..7 i32 */

    vinserti128 ymm11, ymm11, xmm4, 1
    vpsubd      ymm11, ymm11, ymm15
    vcvtdq2ps   ymm11, ymm11

    /* 1-insn 8x FP16 scale unpack! */
    vcvtph2ps   ymm9, xmmword ptr [rsi + 0]
    movzx       ebx, word ptr [r10 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm10, ebx
    vcvtph2ps   xmm10, xmm10
    vbroadcastss ymm10, xmm10
    vmulps      ymm9, ymm9, ymm10
    vfmadd231ps ymm0, ymm11, ymm9

    add         rsi, 144
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rax
    jnz         ASMIE_L(gv_q4r8_blk)

    cmp         rcx, 8
    jb          ASMIE_L(gv_q4r8_tail)
    vmovups     ymmword ptr [rdi], ymm0
    add         rdi, 32
    sub         rcx, 8
    jnz         ASMIE_L(gv_q4r8_grp)
    jmp         ASMIE_L(gv_q4r8_done)

ASMIE_L(gv_q4r8_tail):
    V5_STORE_YMM0_PARTIAL rcx, gv_q4r8_p

ASMIE_L(gv_q4r8_done):
    ASMIE_X64_EPILOGUE 1, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_0_r8_q8_0_avx2

/* ============================================================================
 * 3. void asmie_gemv_q8_0_r8_q8_0_avx2(float *y, const void *w_r8,
 *                                      const void *x_q8, size_t m, size_t k)
 *    Canonical 272B/8x32 tile: +0 d[8] (16B), +16 qs[8][32] (256B).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_r8_q8_0_avx2
    ASMIE_X64_PROLOGUE 5, 1, 10, 1, 0       /* rbx; xmm0..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_q8r8_done)
    mov         r9, r8
    shr         r9, 5                       /* nblk = k / 32 */
    test        r9, r9
    jz          ASMIE_L(gv_q8r8_done)

    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(v5_ones_i16)]

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q8r8_grp):
    vxorps      ymm0, ymm0, ymm0
    mov         r10, rdx
    mov         rax, r9

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q8r8_blk):
    vmovdqu     ymm1, ymmword ptr [r10 + ASMIE_OFF_Q8_0_QS]
    vpabsb      ymm2, ymm1                  /* |x_q8| computed ONCE across 8 rows */

    vmovdqu     ymm4, ymmword ptr [rsi +  16]
    vpsignb     ymm4, ymm4, ymm1
    vpmaddubsw  ymm4, ymm2, ymm4
    vpmaddwd    ymm4, ymm4, ymm13

    vmovdqu     ymm5, ymmword ptr [rsi +  48]
    vpsignb     ymm5, ymm5, ymm1
    vpmaddubsw  ymm5, ymm2, ymm5
    vpmaddwd    ymm5, ymm5, ymm13

    vmovdqu     ymm6, ymmword ptr [rsi +  80]
    vpsignb     ymm6, ymm6, ymm1
    vpmaddubsw  ymm6, ymm2, ymm6
    vpmaddwd    ymm6, ymm6, ymm13

    vmovdqu     ymm7, ymmword ptr [rsi + 112]
    vpsignb     ymm7, ymm7, ymm1
    vpmaddubsw  ymm7, ymm2, ymm7
    vpmaddwd    ymm7, ymm7, ymm13

    vphaddd     ymm4, ymm4, ymm5
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm11, xmm4, xmm5           /* rows 0..3 i32 */

    vmovdqu     ymm4, ymmword ptr [rsi + 144]
    vpsignb     ymm4, ymm4, ymm1
    vpmaddubsw  ymm4, ymm2, ymm4
    vpmaddwd    ymm4, ymm4, ymm13

    vmovdqu     ymm5, ymmword ptr [rsi + 176]
    vpsignb     ymm5, ymm5, ymm1
    vpmaddubsw  ymm5, ymm2, ymm5
    vpmaddwd    ymm5, ymm5, ymm13

    vmovdqu     ymm6, ymmword ptr [rsi + 208]
    vpsignb     ymm6, ymm6, ymm1
    vpmaddubsw  ymm6, ymm2, ymm6
    vpmaddwd    ymm6, ymm6, ymm13

    vmovdqu     ymm7, ymmword ptr [rsi + 240]
    vpsignb     ymm7, ymm7, ymm1
    vpmaddubsw  ymm7, ymm2, ymm7
    vpmaddwd    ymm7, ymm7, ymm13

    vphaddd     ymm4, ymm4, ymm5
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm4, xmm4, xmm5            /* rows 4..7 i32 */

    vinserti128 ymm11, ymm11, xmm4, 1
    vcvtdq2ps   ymm11, ymm11

    vcvtph2ps   ymm9, xmmword ptr [rsi + 0]
    movzx       ebx, word ptr [r10 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm10, ebx
    vcvtph2ps   xmm10, xmm10
    vbroadcastss ymm10, xmm10
    vmulps      ymm9, ymm9, ymm10
    vfmadd231ps ymm0, ymm11, ymm9

    add         rsi, 272
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rax
    jnz         ASMIE_L(gv_q8r8_blk)

    cmp         rcx, 8
    jb          ASMIE_L(gv_q8r8_tail)
    vmovups     ymmword ptr [rdi], ymm0
    add         rdi, 32
    sub         rcx, 8
    jnz         ASMIE_L(gv_q8r8_grp)
    jmp         ASMIE_L(gv_q8r8_done)

ASMIE_L(gv_q8r8_tail):
    V5_STORE_YMM0_PARTIAL rcx, gv_q8r8_p

ASMIE_L(gv_q8r8_done):
    ASMIE_X64_EPILOGUE 1, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_q8_0_r8_q8_0_avx2

/* ============================================================================
 * 4. void asmie_gemv_q4_k_r4_q8_k_avx2(float *y, const void *w_r4,
 *                                      const void *x_q8k, size_t m, size_t k)
 *    Canonical 608B/4x256 tile: +0 d[4], +8 dmin[4], +16 sc[4][8],
 *    +48 m[4][8], +80 qs[4][128], +592 pad[16].
 *    Zero-vpmulld chunk-outer loop: loads x_q8k[c] ONCE across all 4 rows,
 *    scales in-flight via vpmaddwd(pair_i16, broadcast_i16(sc)) -> only 6
 *    vphaddd total per 4x256 weights (8x fewer Port-5 uops)!
 * ============================================================================ */
.macro V5_Q4KR4_ROW_CH row_idx, acc_y, qs_off, sc_off
    vmovdqu     ymm4, ymmword ptr [rsi + (\qs_off)]
    vpand       ymm5, ymm4, ymm12
    vpsrlw      ymm6, ymm4, 4
    vpand       ymm6, ymm6, ymm12
    movzx       eax, byte ptr [rsi + (\sc_off) + 0]
    vmovd       xmm7, eax
    vpbroadcastw ymm7, xmm7
    vpmaddubsw  ymm5, ymm5, ymm8
    vpmaddwd    ymm5, ymm5, ymm7
    vpaddd      \acc_y, \acc_y, ymm5
    movzx       eax, byte ptr [rsi + (\sc_off) + 1]
    vmovd       xmm7, eax
    vpbroadcastw ymm7, xmm7
    vpmaddubsw  ymm6, ymm6, ymm9
    vpmaddwd    ymm6, ymm6, ymm7
    vpaddd      \acc_y, \acc_y, ymm6
.endm

.macro V5_Q4K_MIN_ROW m_mem, bsums_y, dst_y
    vmovq       xmm4, qword ptr \m_mem
    vpmovzxbw   xmm4, xmm4
    vpunpcklwd  xmm5, xmm4, xmm4
    vpunpckhwd  xmm4, xmm4, xmm4
    vinserti128 ymm4, ymm5, xmm4, 1
    vpmaddwd    \dst_y, ymm4, \bsums_y
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_r4_q8_k_avx2
    ASMIE_X64_PROLOGUE 5, 2, 10, 1, 0       /* rbx, rbp; xmm0..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_q4kr4_done)
    mov         r9, r8
    shr         r9, 8                       /* nblk = k / 256 */
    test        r9, r9
    jz          ASMIE_L(gv_q4kr4_done)

    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(v5_mask_0f)]

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4kr4_grp):
    vxorps      xmm14, xmm14, xmm14         /* 4 row FP32 accumulators */
    mov         r10, rdx                    /* x_q8k */
    mov         rbp, r9                     /* blk counter */

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4kr4_blk):
    prefetcht0  [rsi + 608]
    prefetcht0  [rsi + 736]
    prefetcht0  [rsi + 864]
    prefetcht0  [rsi + 992]
    prefetcht0  [rsi + 1120]

    vpxor       ymm0, ymm0, ymm0
    vpxor       ymm1, ymm1, ymm1
    vpxor       ymm2, ymm2, ymm2
    vpxor       ymm3, ymm3, ymm3

    .irp ch, 0, 1, 2, 3
        vmovdqu ymm8, ymmword ptr [r10 + ASMIE_OFF_Q8_K_QS + (\ch)*64 +  0]
        vmovdqu ymm9, ymmword ptr [r10 + ASMIE_OFF_Q8_K_QS + (\ch)*64 + 32]
        V5_Q4KR4_ROW_CH 0, ymm0,  80 + (\ch)*32, 16 + (\ch)*2
        V5_Q4KR4_ROW_CH 1, ymm1, 208 + (\ch)*32, 24 + (\ch)*2
        V5_Q4KR4_ROW_CH 2, ymm2, 336 + (\ch)*32, 32 + (\ch)*2
        V5_Q4KR4_ROW_CH 3, ymm3, 464 + (\ch)*32, 40 + (\ch)*2
    .endr

    V5_HSUM_I32_4 xmm10, ymm0, xmm0, ymm1, ymm2, ymm3, xmm4
    vcvtdq2ps   xmm10, xmm10                /* sumi[0..3] */

    vmovdqu     ymm8, ymmword ptr [r10 + ASMIE_OFF_Q8_K_BSUMS]
    V5_Q4K_MIN_ROW [rsi + 48], ymm8, ymm0
    V5_Q4K_MIN_ROW [rsi + 56], ymm8, ymm1
    V5_Q4K_MIN_ROW [rsi + 64], ymm8, ymm2
    V5_Q4K_MIN_ROW [rsi + 72], ymm8, ymm3
    V5_HSUM_I32_4 xmm11, ymm0, xmm0, ymm1, ymm2, ymm3, xmm4
    vcvtdq2ps   xmm11, xmm11                /* sum_min[0..3] */

    vmovq       xmm4, qword ptr [rsi + 0]
    vcvtph2ps   xmm4, xmm4                  /* d[0..3] */
    vmovq       xmm5, qword ptr [rsi + 8]
    vcvtph2ps   xmm5, xmm5                  /* dmin[0..3] */
    vbroadcastss xmm6, dword ptr [r10 + ASMIE_OFF_Q8_K_D]

    vmulps      xmm4, xmm4, xmm10
    vfnmadd231ps xmm4, xmm5, xmm11
    vfmadd231ps xmm14, xmm4, xmm6

    add         rsi, 608
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         rbp
    jnz         ASMIE_L(gv_q4kr4_blk)

    cmp         rcx, 4
    jb          ASMIE_L(gv_q4kr4_tail)
    vmovups     xmmword ptr [rdi], xmm14
    add         rdi, 16
    sub         rcx, 4
    jnz         ASMIE_L(gv_q4kr4_grp)
    jmp         ASMIE_L(gv_q4kr4_done)

ASMIE_L(gv_q4kr4_tail):
    vmovss      dword ptr [rdi], xmm14
    dec         rcx
    jz          ASMIE_L(gv_q4kr4_done)
    vpshufd     xmm14, xmm14, 0x39
    vmovss      dword ptr [rdi + 4], xmm14
    dec         rcx
    jz          ASMIE_L(gv_q4kr4_done)
    vpshufd     xmm14, xmm14, 0x39
    vmovss      dword ptr [rdi + 8], xmm14

ASMIE_L(gv_q4kr4_done):
    ASMIE_X64_EPILOGUE 2, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_k_r4_q8_k_avx2

/* ============================================================================
 * 5. void asmie_gemv_q4_k_r8_q8_k_avx2(float *y, const void *w_r8,
 *                                      const void *x_q8k, size_t m, size_t k)
 *    Canonical 1216B/8x256 tile: +0 d[8], +16 dmin[8], +32 sc[8][8],
 *    +96 m[8][8], +160 qs[8][128], +1184 pad[32].
 *    Zero-vpmulld chunk-outer loop reusing x_q8k across all 8 rows!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_r8_q8_k_avx2
    ASMIE_X64_PROLOGUE 5, 2, 10, 1, 0       /* rbx, rbp; xmm0..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_q4kr8_done)
    mov         r9, r8
    shr         r9, 8                       /* nblk = k / 256 */
    test        r9, r9
    jz          ASMIE_L(gv_q4kr8_done)

    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(v5_mask_0f)]

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4kr8_grp):
    vxorps      ymm14, ymm14, ymm14         /* 8 row FP32 accumulators */
    mov         r10, rdx
    mov         rbp, r9

ASMIE_ALIGN_LOOP
ASMIE_L(gv_q4kr8_blk):
    prefetcht0  [rsi + 1216]
    prefetcht0  [rsi + 1472]
    prefetcht0  [rsi + 1728]
    prefetcht0  [rsi + 1984]

    /* Half 0: rows 0..3 -> xmm10 (sumi), xmm11 (sum_min) */
    vpxor       ymm0, ymm0, ymm0
    vpxor       ymm1, ymm1, ymm1
    vpxor       ymm2, ymm2, ymm2
    vpxor       ymm3, ymm3, ymm3
    .irp ch, 0, 1, 2, 3
        vmovdqu ymm8, ymmword ptr [r10 + ASMIE_OFF_Q8_K_QS + (\ch)*64 +  0]
        vmovdqu ymm9, ymmword ptr [r10 + ASMIE_OFF_Q8_K_QS + (\ch)*64 + 32]
        V5_Q4KR4_ROW_CH 0, ymm0, 160 + (\ch)*32, 32 + (\ch)*2
        V5_Q4KR4_ROW_CH 1, ymm1, 288 + (\ch)*32, 40 + (\ch)*2
        V5_Q4KR4_ROW_CH 2, ymm2, 416 + (\ch)*32, 48 + (\ch)*2
        V5_Q4KR4_ROW_CH 3, ymm3, 544 + (\ch)*32, 56 + (\ch)*2
    .endr
    V5_HSUM_I32_4 xmm10, ymm0, xmm0, ymm1, ymm2, ymm3, xmm4

    /* Half 1: rows 4..7 -> xmm13 (sumi) */
    vpxor       ymm0, ymm0, ymm0
    vpxor       ymm1, ymm1, ymm1
    vpxor       ymm2, ymm2, ymm2
    vpxor       ymm3, ymm3, ymm3
    .irp ch, 0, 1, 2, 3
        vmovdqu ymm8, ymmword ptr [r10 + ASMIE_OFF_Q8_K_QS + (\ch)*64 +  0]
        vmovdqu ymm9, ymmword ptr [r10 + ASMIE_OFF_Q8_K_QS + (\ch)*64 + 32]
        V5_Q4KR4_ROW_CH 0, ymm0,  672 + (\ch)*32, 64 + (\ch)*2
        V5_Q4KR4_ROW_CH 1, ymm1,  800 + (\ch)*32, 72 + (\ch)*2
        V5_Q4KR4_ROW_CH 2, ymm2,  928 + (\ch)*32, 80 + (\ch)*2
        V5_Q4KR4_ROW_CH 3, ymm3, 1056 + (\ch)*32, 88 + (\ch)*2
    .endr
    V5_HSUM_I32_4 xmm13, ymm0, xmm0, ymm1, ymm2, ymm3, xmm4
    vinserti128 ymm10, ymm10, xmm13, 1
    vcvtdq2ps   ymm10, ymm10                /* sumi[0..7] */

    vmovdqu     ymm8, ymmword ptr [r10 + ASMIE_OFF_Q8_K_BSUMS]
    V5_Q4K_MIN_ROW [rsi +  96], ymm8, ymm0
    V5_Q4K_MIN_ROW [rsi + 104], ymm8, ymm1
    V5_Q4K_MIN_ROW [rsi + 112], ymm8, ymm2
    V5_Q4K_MIN_ROW [rsi + 120], ymm8, ymm3
    V5_HSUM_I32_4 xmm11, ymm0, xmm0, ymm1, ymm2, ymm3, xmm4
    V5_Q4K_MIN_ROW [rsi + 128], ymm8, ymm0
    V5_Q4K_MIN_ROW [rsi + 136], ymm8, ymm1
    V5_Q4K_MIN_ROW [rsi + 144], ymm8, ymm2
    V5_Q4K_MIN_ROW [rsi + 152], ymm8, ymm3
    V5_HSUM_I32_4 xmm13, ymm0, xmm0, ymm1, ymm2, ymm3, xmm4
    vinserti128 ymm11, ymm11, xmm13, 1
    vcvtdq2ps   ymm11, ymm11                /* sum_min[0..7] */

    vcvtph2ps   ymm4, xmmword ptr [rsi +  0]
    vcvtph2ps   ymm5, xmmword ptr [rsi + 16]
    vbroadcastss ymm6, dword ptr [r10 + ASMIE_OFF_Q8_K_D]

    vmulps      ymm4, ymm4, ymm10
    vfnmadd231ps ymm4, ymm5, ymm11
    vfmadd231ps ymm14, ymm4, ymm6

    add         rsi, 1216
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         rbp
    jnz         ASMIE_L(gv_q4kr8_blk)

    cmp         rcx, 8
    jb          ASMIE_L(gv_q4kr8_tail)
    vmovups     ymmword ptr [rdi], ymm14
    add         rdi, 32
    sub         rcx, 8
    jnz         ASMIE_L(gv_q4kr8_grp)
    jmp         ASMIE_L(gv_q4kr8_done)

ASMIE_L(gv_q4kr8_tail):
    vmovaps     ymm0, ymm14
    V5_STORE_YMM0_PARTIAL rcx, gv_q4kr8_p

ASMIE_L(gv_q4kr8_done):
    ASMIE_X64_EPILOGUE 2, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_k_r8_q8_k_avx2

/* ============================================================================
 * 6. void asmie_gemv_mxfp4_q8_0_avx2(float *y, const void *w_mxfp4,
 *                                    const void *x_q8, size_t m, size_t k)
 *    4-row prefetched integer vpmaddubsw MXFP4 x Q8_0 GEMV:
 *      - Uses 1-insn vpmaddubsw(12_u8, x) + vpsubw (eliminates 6 bias uops!)
 *      - Software prefetches all 4 weight rows 256B ahead for full DRAM BW!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_mxfp4_q8_0_avx2
    ASMIE_X64_PROLOGUE 5, 5, 10, 1, 0       /* rbx, rbp, r12, r13, r14; xmm0..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_mx_done)
    mov         r9, r8
    shr         r9, 5                       /* nblk = k / 32 */
    test        r9, r9
    jz          ASMIE_L(gv_mx_done)

    /* row_bytes = nblk * 17 */
    mov         r12, r9
    shl         r12, 4
    add         r12, r9

    lea         r14, [rip + ASMIE_L(v5_e8m0_half_lut)]
    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(v5_mxfp4_u8_p12)]
    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(v5_ones_i16)]
    vmovdqa     ymm14, ymmword ptr [rip + ASMIE_L(v5_twelve_u8)]

    cmp         rcx, 4
    jb          ASMIE_L(gv_mx_r1_chk)

.macro V5_MX_R4_ONE_BLK off_w, off_x
    /* ZERO vphaddd / vextracti128 / vinsertps per block! Accumulate directly into
     * 4 YMM FP32 row accumulators (ymm0..ymm3) + load-broadcast E8M0 scale (0 Port-5 uops!). */
    vmovdqu     ymm4, ymmword ptr [rbp + ASMIE_OFF_Q8_0_QS + (\off_x)]
    vpmaddubsw  ymm5, ymm14, ymm4           /* 12 * pair_sum(x) ONCE across 4 rows */
    movzx       eax, word ptr [rbp + ASMIE_OFF_Q8_0_D + (\off_x)]
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vbroadcastss ymm15, xmm15               /* x.d broadcast */

    V5_UNPACK_Q4_0 ymm6, xmm6, xmm8, [rsi + 1 + (\off_w)], xmm12
    vpshufb     ymm6, ymm11, ymm6
    vpmaddubsw  ymm6, ymm6, ymm4
    vpsubw      ymm6, ymm6, ymm5
    vpmaddwd    ymm6, ymm6, ymm13
    vcvtdq2ps   ymm6, ymm6
    movzx       eax, byte ptr [rsi + (\off_w)]
    vbroadcastss ymm9, dword ptr [r14 + rax*4]
    vmulps      ymm9, ymm9, ymm15
    vfmadd231ps ymm0, ymm6, ymm9

    V5_UNPACK_Q4_0 ymm7, xmm7, xmm8, [r10 + 1 + (\off_w)], xmm12
    vpshufb     ymm7, ymm11, ymm7
    vpmaddubsw  ymm7, ymm7, ymm4
    vpsubw      ymm7, ymm7, ymm5
    vpmaddwd    ymm7, ymm7, ymm13
    vcvtdq2ps   ymm7, ymm7
    movzx       eax, byte ptr [r10 + (\off_w)]
    vbroadcastss ymm10, dword ptr [r14 + rax*4]
    vmulps      ymm10, ymm10, ymm15
    vfmadd231ps ymm1, ymm7, ymm10

    V5_UNPACK_Q4_0 ymm6, xmm6, xmm8, [r11 + 1 + (\off_w)], xmm12
    vpshufb     ymm6, ymm11, ymm6
    vpmaddubsw  ymm6, ymm6, ymm4
    vpsubw      ymm6, ymm6, ymm5
    vpmaddwd    ymm6, ymm6, ymm13
    vcvtdq2ps   ymm6, ymm6
    movzx       eax, byte ptr [r11 + (\off_w)]
    vbroadcastss ymm9, dword ptr [r14 + rax*4]
    vmulps      ymm9, ymm9, ymm15
    vfmadd231ps ymm2, ymm6, ymm9

    V5_UNPACK_Q4_0 ymm7, xmm7, xmm8, [r13 + 1 + (\off_w)], xmm12
    vpshufb     ymm7, ymm11, ymm7
    vpmaddubsw  ymm7, ymm7, ymm4
    vpsubw      ymm7, ymm7, ymm5
    vpmaddwd    ymm7, ymm7, ymm13
    vcvtdq2ps   ymm7, ymm7
    movzx       eax, byte ptr [r13 + (\off_w)]
    vbroadcastss ymm10, dword ptr [r14 + rax*4]
    vmulps      ymm10, ymm10, ymm15
    vfmadd231ps ymm3, ymm7, ymm10
.endm

ASMIE_ALIGN_LOOP
ASMIE_L(gv_mx_r4):
    lea         r10, [rsi + r12]            /* row 1 */
    lea         r11, [r10 + r12]            /* row 2 */
    lea         r13, [r11 + r12]            /* row 3 */
    mov         rbp, rdx                    /* x_q8 ptr */
    mov         rbx, r9                     /* blk counter */
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    cmp         rbx, 4
    jb          ASMIE_L(gv_mx_r4_b1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_mx_r4_b4):
    /* Exactly 1 prefetch per 68B (~1 cache line!) per row: zero redundant LFB pressure */
    prefetcht0  [rsi + 340]
    prefetcht0  [r10 + 340]
    prefetcht0  [r11 + 340]
    prefetcht0  [r13 + 340]
    V5_MX_R4_ONE_BLK  0,   0
    V5_MX_R4_ONE_BLK 17,  34
    V5_MX_R4_ONE_BLK 34,  68
    V5_MX_R4_ONE_BLK 51, 102
    add         rsi, 68
    add         r10, 68
    add         r11, 68
    add         r13, 68
    add         rbp, 136
    sub         rbx, 4
    cmp         rbx, 4
    jae         ASMIE_L(gv_mx_r4_b4)

ASMIE_L(gv_mx_r4_b1_chk):
    test        rbx, rbx
    jz          ASMIE_L(gv_mx_r4_store)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_mx_r4_blk):
    V5_MX_R4_ONE_BLK 0, 0
    add         rsi, 17
    add         r10, 17
    add         r11, 17
    add         r13, 17
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gv_mx_r4_blk)

ASMIE_L(gv_mx_r4_store):
    /* Single horizontal reduction across all k/32 blocks! */
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovups     xmmword ptr [rdi], xmm0
    add         rdi, 16
    mov         rsi, r13
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(gv_mx_r4)

ASMIE_L(gv_mx_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(gv_mx_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_mx_r1):
    mov         rbp, rdx
    mov         rbx, r9
    vxorps      xmm0, xmm0, xmm0

ASMIE_ALIGN_LOOP
ASMIE_L(gv_mx_r1_blk):
    vmovdqu     ymm1, ymmword ptr [rbp + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm2, ymm14, ymm1
    vpmaddwd    ymm2, ymm2, ymm13

    V5_UNPACK_Q4_0 ymm4, xmm4, xmm8, [rsi + 1], xmm12
    vpshufb     ymm4, ymm11, ymm4
    vpmaddubsw  ymm4, ymm4, ymm1
    vpmaddwd    ymm4, ymm4, ymm13
    vpsubd      ymm4, ymm4, ymm2
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm4, xmm4, xmm5
    vphaddd     xmm4, xmm4, xmm4
    vphaddd     xmm4, xmm4, xmm4
    vcvtdq2ps   xmm4, xmm4

    movzx       eax, byte ptr [rsi]
    vmovss      xmm9, dword ptr [r14 + rax*4]
    movzx       eax, word ptr [rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm10, eax
    vcvtph2ps   xmm10, xmm10
    vmulss      xmm9, xmm9, xmm10
    vfmadd231ss xmm0, xmm4, xmm9

    add         rsi, 17
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gv_mx_r1_blk)

    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    dec         rcx
    jnz         ASMIE_L(gv_mx_r1)

ASMIE_L(gv_mx_done):
    ASMIE_X64_EPILOGUE 5, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_mxfp4_q8_0_avx2

/* ============================================================================
 * Helper Macro for Standard Packed Q4_K (144B) x Q8_K (292B) Single Row Dot:
 *   Inputs:
 *     w_reg : pointer to 144B asmie_block_q4_k_t
 *     x_reg : pointer to 292B asmie_block_q8_k_t
 *     ymm11 : xsum[0..7] (8x i32 from vpmaddwd(bsums, 1))
 *     ymm12 : mask_0f (32x 0x0F)
 *     ymm13 : ones_i16 (16x 1)
 *   Outputs:
 *     xmm2  : scalar float contribution for this superblock
 *   Clobbers: eax, ebx, r14d, r15d, ymm3..ymm10
 * ============================================================================ */
.macro V5_Q4K_STD_BLK_DOT w_reg, x_reg
    /* Unpack 12B scales -> 8B sc[0..7] and 8B m[0..7] purely in GPR/XMM!
     *   sc[0..3] = scales[0..3] & 63,   m[0..3] = scales[4..7] & 63
     *   sc[4..7] = (scales[8..11] & 0xF) | ((scales[0..3] >> 6) << 4)
     *   m[4..7]  = (scales[8..11] >> 4)  | ((scales[4..7] >> 6) << 4) */
    mov         eax, dword ptr [\w_reg + ASMIE_OFF_Q4_K_SCALES + 0] /* s0..s3 */
    mov         ebx, dword ptr [\w_reg + ASMIE_OFF_Q4_K_SCALES + 4] /* s4..s7 */
    mov         r14d, dword ptr [\w_reg + ASMIE_OFF_Q4_K_SCALES + 8] /* s8..s11 */

    mov         r15d, eax
    and         r15d, 0x3F3F3F3F            /* sc[0..3] */
    vmovd       xmm9, r15d

    mov         r15d, eax
    shr         r15d, 2
    and         r15d, 0x30303030            /* (s0..3 >> 6) << 4 */
    mov         eax, r14d
    and         eax, 0x0F0F0F0F             /* s8..11 & 0x0F */
    or          eax, r15d                   /* sc[4..7] */
    vpinsrd     xmm9, xmm9, eax, 1          /* xmm9[0..7] = sc[0..7] */

    mov         r15d, ebx
    and         r15d, 0x3F3F3F3F            /* m[0..3] */
    vmovd       xmm10, r15d

    shr         ebx, 2
    and         ebx, 0x30303030             /* (s4..7 >> 6) << 4 */
    shr         r14d, 4
    and         r14d, 0x0F0F0F0F            /* s8..11 >> 4 */
    or          ebx, r14d                   /* m[4..7] */
    vpinsrd     xmm10, xmm10, ebx, 1        /* xmm10[0..7] = m[0..7] */

    /* Chunk 0 */
    vmovdqu     ymm3, ymmword ptr [\w_reg + ASMIE_OFF_Q4_K_QS +  0]
    vpand       ymm4, ymm3, ymm12
    vpsrlw      ymm5, ymm3, 4
    vpand       ymm5, ymm5, ymm12
    vpmaddubsw  ymm4, ymm4, ymmword ptr [\x_reg + ASMIE_OFF_Q8_K_QS +   0]
    vpmaddwd    ymm4, ymm4, ymm13
    vpmaddubsw  ymm5, ymm5, ymmword ptr [\x_reg + ASMIE_OFF_Q8_K_QS +  32]
    vpmaddwd    ymm5, ymm5, ymm13
    vphaddd     ymm4, ymm4, ymm5

    /* Chunk 1 */
    vmovdqu     ymm3, ymmword ptr [\w_reg + ASMIE_OFF_Q4_K_QS + 32]
    vpand       ymm6, ymm3, ymm12
    vpsrlw      ymm7, ymm3, 4
    vpand       ymm7, ymm7, ymm12
    vpmaddubsw  ymm6, ymm6, ymmword ptr [\x_reg + ASMIE_OFF_Q8_K_QS +  64]
    vpmaddwd    ymm6, ymm6, ymm13
    vpmaddubsw  ymm7, ymm7, ymmword ptr [\x_reg + ASMIE_OFF_Q8_K_QS +  96]
    vpmaddwd    ymm7, ymm7, ymm13
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm8, xmm4, xmm5            /* [isum0..3] */

    /* Chunk 2 */
    vmovdqu     ymm3, ymmword ptr [\w_reg + ASMIE_OFF_Q4_K_QS + 64]
    vpand       ymm4, ymm3, ymm12
    vpsrlw      ymm5, ymm3, 4
    vpand       ymm5, ymm5, ymm12
    vpmaddubsw  ymm4, ymm4, ymmword ptr [\x_reg + ASMIE_OFF_Q8_K_QS + 128]
    vpmaddwd    ymm4, ymm4, ymm13
    vpmaddubsw  ymm5, ymm5, ymmword ptr [\x_reg + ASMIE_OFF_Q8_K_QS + 160]
    vpmaddwd    ymm5, ymm5, ymm13
    vphaddd     ymm4, ymm4, ymm5

    /* Chunk 3 */
    vmovdqu     ymm3, ymmword ptr [\w_reg + ASMIE_OFF_Q4_K_QS + 96]
    vpand       ymm6, ymm3, ymm12
    vpsrlw      ymm7, ymm3, 4
    vpand       ymm7, ymm7, ymm12
    vpmaddubsw  ymm6, ymm6, ymmword ptr [\x_reg + ASMIE_OFF_Q8_K_QS + 192]
    vpmaddwd    ymm6, ymm6, ymm13
    vpmaddubsw  ymm7, ymm7, ymmword ptr [\x_reg + ASMIE_OFF_Q8_K_QS + 224]
    vpmaddwd    ymm7, ymm7, ymm13
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm4, xmm4, xmm5            /* [isum4..7] */

    vinserti128 ymm8, ymm8, xmm4, 1
    vpmovzxbd   ymm9, xmm9
    vpmulld     ymm8, ymm8, ymm9
    vextracti128 xmm4, ymm8, 1
    vpaddd      xmm8, xmm8, xmm4
    vphaddd     xmm8, xmm8, xmm8
    vphaddd     xmm8, xmm8, xmm8
    vcvtdq2ps   xmm8, xmm8                  /* sumi (f32) */

    vpmovzxbd   ymm10, xmm10
    vpmulld     ymm10, ymm10, ymm11
    vextracti128 xmm4, ymm10, 1
    vpaddd      xmm10, xmm10, xmm4
    vphaddd     xmm10, xmm10, xmm10
    vphaddd     xmm10, xmm10, xmm10
    vcvtdq2ps   xmm10, xmm10                /* sum_min (f32) */

    mov         eax, dword ptr [\w_reg + ASMIE_OFF_Q4_K_D] /* [d, dmin] */
    vmovd       xmm4, eax
    vcvtph2ps   xmm4, xmm4                  /* lane0=d, lane1=dmin */
    vpshufd     xmm5, xmm4, 0x55            /* dmin */
    vmulss      xmm2, xmm4, xmm8
    vfnmadd231ss xmm2, xmm5, xmm10
    vmulss      xmm2, xmm2, dword ptr [\x_reg + ASMIE_OFF_Q8_K_D]
.endm

/* ============================================================================
 * 7. void asmie_fused_gate_up_swiglu_q4_k_avx2(float *out, const void *w_gate,
 *                                              const void *w_up, const void *x_q8k,
 *                                              size_t m, size_t k)
 *    4-row sequential gate-then-up in L1d + single 4-wide Cody-Waite SwiGLU!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_q4_k_avx2
    ASMIE_X64_PROLOGUE 6, 6, 10, 1, 0       /* rbx, rbp, r12..r15; xmm0..xmm15 */

    test        r8, r8
    jz          ASMIE_L(fgus_q4k_done)
    mov         r12, r9
    shr         r12, 8                      /* nblk = k / 256 */
    test        r12, r12
    jz          ASMIE_L(fgus_q4k_done)

    /* row_bytes = nblk * 144 */
    imul        r13, r12, ASMIE_SIZEOF_BLOCK_Q4_K
    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(v5_ones_i16)]

    cmp         r8, 4
    jb          ASMIE_L(fgus_q4k_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q4k_r4):
    /* Compute 4 gate rows into xmm0 */
    vxorps      xmm0, xmm0, xmm0
    xor         rbp, rbp                    /* r = 0..3 */
ASMIE_L(fgus_q4k_g4):
    vxorps      xmm1, xmm1, xmm1
    mov         r10, rcx                    /* x_q8k */
    mov         r11, rsi                    /* gate row */
    mov         r9,  r12                    /* blk counter */
ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q4k_g4_b):
    vmovdqu     ymm11, ymmword ptr [r10 + ASMIE_OFF_Q8_K_BSUMS]
    vpmaddwd    ymm11, ymm11, ymm13
    V5_Q4K_STD_BLK_DOT r11, r10
    vaddss      xmm1, xmm1, xmm2
    add         r11, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         r9
    jnz         ASMIE_L(fgus_q4k_g4_b)

    /* Rotate xmm0 and insert lane 3 -> after 4 rotates xmm0 = [g0, g1, g2, g3] */
    vpshufd     xmm0, xmm0, 0x39            /* [old1, old2, old3, old0] */
    vinsertps   xmm0, xmm0, xmm1, 0x30      /* insert into lane 3 */
    add         rsi, r13
    inc         rbp
    cmp         rbp, 4
    jb          ASMIE_L(fgus_q4k_g4)

    /* Compute 4 up rows into xmm14 */
    vxorps      xmm14, xmm14, xmm14
    xor         rbp, rbp
ASMIE_L(fgus_q4k_u4):
    vxorps      xmm1, xmm1, xmm1
    mov         r10, rcx
    mov         r11, rdx                    /* up row */
    mov         r9,  r12
ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q4k_u4_b):
    vmovdqu     ymm11, ymmword ptr [r10 + ASMIE_OFF_Q8_K_BSUMS]
    vpmaddwd    ymm11, ymm11, ymm13
    V5_Q4K_STD_BLK_DOT r11, r10
    vaddss      xmm1, xmm1, xmm2
    add         r11, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         r9
    jnz         ASMIE_L(fgus_q4k_u4_b)

    vpshufd     xmm14, xmm14, 0x39
    vinsertps   xmm14, xmm14, xmm1, 0x30
    add         rdx, r13
    inc         rbp
    cmp         rbp, 4
    jb          ASMIE_L(fgus_q4k_u4)

    /* 4-wide SwiGLU: out = (g / (1 + exp(-g))) * u */
    vxorps      xmm3, xmm0, xmmword ptr [rip + ASMIE_L(v5_signbit)] /* -g */
    V5_EXPF_XMM xmm4, xmm3, xmm5, xmm6
    vaddps      xmm4, xmm4, xmmword ptr [rip + ASMIE_L(v5_exp_one)]
    vmulps      xmm0, xmm0, xmm14
    vdivps      xmm0, xmm0, xmm4
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    sub         r8, 4
    cmp         r8, 4
    jae         ASMIE_L(fgus_q4k_r4)

ASMIE_L(fgus_q4k_r1_chk):
    test        r8, r8
    jz          ASMIE_L(fgus_q4k_done)

ASMIE_ALIGN_LOOP
ASMIE_L(fgus_q4k_r1):
    vxorps      xmm0, xmm0, xmm0
    mov         r10, rcx
    mov         r11, rsi
    mov         r9,  r12
ASMIE_L(fgus_q4k_r1_gb):
    vmovdqu     ymm11, ymmword ptr [r10 + ASMIE_OFF_Q8_K_BSUMS]
    vpmaddwd    ymm11, ymm11, ymm13
    V5_Q4K_STD_BLK_DOT r11, r10
    vaddss      xmm0, xmm0, xmm2
    add         r11, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         r9
    jnz         ASMIE_L(fgus_q4k_r1_gb)

    vxorps      xmm14, xmm14, xmm14
    mov         r10, rcx
    mov         r11, rdx
    mov         r9,  r12
ASMIE_L(fgus_q4k_r1_ub):
    vmovdqu     ymm11, ymmword ptr [r10 + ASMIE_OFF_Q8_K_BSUMS]
    vpmaddwd    ymm11, ymm11, ymm13
    V5_Q4K_STD_BLK_DOT r11, r10
    vaddss      xmm14, xmm14, xmm2
    add         r11, ASMIE_SIZEOF_BLOCK_Q4_K
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         r9
    jnz         ASMIE_L(fgus_q4k_r1_ub)

    vxorps      xmm3, xmm0, xmmword ptr [rip + ASMIE_L(v5_signbit)]
    V5_EXPF_XMM xmm4, xmm3, xmm5, xmm6
    vaddss      xmm4, xmm4, dword ptr [rip + ASMIE_L(v5_exp_one)]
    vmulss      xmm0, xmm0, xmm14
    vdivss      xmm0, xmm0, xmm4
    vmovss      dword ptr [rdi], xmm0

    add         rdi, 4
    add         rsi, r13
    add         rdx, r13
    dec         r8
    jnz         ASMIE_L(fgus_q4k_r1)

ASMIE_L(fgus_q4k_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 0
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_q4_k_avx2

/* ============================================================================
 * 8. void asmie_rmsnorm_quant_q8_k_avx2(void *out_q8k, const float *x,
 *                                       const float *w, size_t n, float eps)
 *    Fused RMSNorm + Q8_K quantization (d, qs[256], bsums[16]), w==NULL & tail safe!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_quant_q8_k_avx2
    /* 1024B local stack buffer for 256 normalized floats (L1d hot, <= 4KB safe) */
    ASMIE_X64_PROLOGUE_4P_1F 3, 6, 1, 1024  /* rbx, rbp, r12; xmm0..xmm11 */

    test        rcx, rcx
    jz          ASMIE_L(rnq8k_done)
    test        rdi, rdi
    jz          ASMIE_L(rnq8k_done)
    test        rsi, rsi
    jz          ASMIE_L(rnq8k_done)

    /* Pass 1: exact sum of squares ss */
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    xor         rax, rax
    mov         r8, rcx
    and         r8, -32
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(rnq8k_ss8_chk)
ASMIE_ALIGN_LOOP
ASMIE_L(rnq8k_ss32):
    vmovups     ymm5, ymmword ptr [rsi + rax +  0]
    vmovups     ymm6, ymmword ptr [rsi + rax + 32]
    vmovups     ymm7, ymmword ptr [rsi + rax + 64]
    vmovups     ymm8, ymmword ptr [rsi + rax + 96]
    vfmadd231ps ymm1, ymm5, ymm5
    vfmadd231ps ymm2, ymm6, ymm6
    vfmadd231ps ymm3, ymm7, ymm7
    vfmadd231ps ymm4, ymm8, ymm8
    add         rax, 128
    cmp         rax, r8
    jb          ASMIE_L(rnq8k_ss32)
    vaddps      ymm1, ymm1, ymm2
    vaddps      ymm3, ymm3, ymm4
    vaddps      ymm1, ymm1, ymm3

ASMIE_L(rnq8k_ss8_chk):
    mov         r8, rcx
    and         r8, -8
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(rnq8k_ss_hsum)
ASMIE_L(rnq8k_ss8):
    vmovups     ymm5, ymmword ptr [rsi + rax]
    vfmadd231ps ymm1, ymm5, ymm5
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(rnq8k_ss8)

ASMIE_L(rnq8k_ss_hsum):
    vextractf128 xmm2, ymm1, 1
    vaddps      xmm1, xmm1, xmm2
    vhaddps     xmm1, xmm1, xmm1
    vhaddps     xmm1, xmm1, xmm1
    mov         r8, rcx
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(rnq8k_inv_rms)
ASMIE_L(rnq8k_ss_tail):
    vmovss      xmm5, dword ptr [rsi + rax]
    vfmadd231ss xmm1, xmm5, xmm5
    add         rax, 4
    cmp         rax, r8
    jb          ASMIE_L(rnq8k_ss_tail)

ASMIE_L(rnq8k_inv_rms):
    /* inv_rms = 1.0f / sqrtf(ss / (float)n + eps) */
    vcvtsi2ss   xmm2, xmm2, rcx
    vdivss      xmm1, xmm1, xmm2
    vaddss      xmm1, xmm1, xmm0            /* ss/n + eps */
    vsqrtss     xmm1, xmm1, xmm1
    vmovss      xmm2, dword ptr [rip + ASMIE_L(v5_exp_one)]
    vdivss      xmm0, xmm2, xmm1            /* xmm0 = inv_rms */
    vbroadcastss ymm10, xmm0                /* ymm10 = inv_rms */
    vmovaps     ymm11, ymmword ptr [rip + ASMIE_L(v5_abs_mask)]

    /* Pass 2: 256-float superblocks */
    xor         r9, r9                      /* base elem index */

ASMIE_ALIGN_LOOP
ASMIE_L(rnq8k_blk):
    mov         r10, rcx
    sub         r10, r9                     /* rem = n - base */
    vxorps      ymm1, ymm1, ymm1            /* amax vector */
    cmp         r10, 256
    jb          ASMIE_L(rnq8k_blk_partial)

    /* Full 256-float superblock -> stack [rsp + 0..1023] */
    xor         rax, rax                    /* byte offset 0..1024 */
    test        rdx, rdx
    jz          ASMIE_L(rnq8k_norm_now)

ASMIE_ALIGN_LOOP
ASMIE_L(rnq8k_norm_w):
    vmovups     ymm2, ymmword ptr [rsi + rax +  0]
    vmovups     ymm3, ymmword ptr [rsi + rax + 32]
    vmulps      ymm2, ymm2, ymm10
    vmulps      ymm3, ymm3, ymm10
    vmulps      ymm2, ymm2, ymmword ptr [rdx + rax +  0]
    vmulps      ymm3, ymm3, ymmword ptr [rdx + rax + 32]
    vmovups     ymmword ptr [rsp + rax +  0], ymm2
    vmovups     ymmword ptr [rsp + rax + 32], ymm3
    vandps      ymm2, ymm2, ymm11
    vandps      ymm3, ymm3, ymm11
    vmaxps      ymm1, ymm1, ymm2
    vmaxps      ymm1, ymm1, ymm3
    add         rax, 64
    cmp         rax, 1024
    jb          ASMIE_L(rnq8k_norm_w)
    add         rsi, 1024
    add         rdx, 1024
    jmp         ASMIE_L(rnq8k_quant)

ASMIE_ALIGN_LOOP
ASMIE_L(rnq8k_norm_now):
    vmovups     ymm2, ymmword ptr [rsi + rax +  0]
    vmovups     ymm3, ymmword ptr [rsi + rax + 32]
    vmulps      ymm2, ymm2, ymm10
    vmulps      ymm3, ymm3, ymm10
    vmovups     ymmword ptr [rsp + rax +  0], ymm2
    vmovups     ymmword ptr [rsp + rax + 32], ymm3
    vandps      ymm2, ymm2, ymm11
    vandps      ymm3, ymm3, ymm11
    vmaxps      ymm1, ymm1, ymm2
    vmaxps      ymm1, ymm1, ymm3
    add         rax, 64
    cmp         rax, 1024
    jb          ASMIE_L(rnq8k_norm_now)
    add         rsi, 1024
    jmp         ASMIE_L(rnq8k_quant)

ASMIE_L(rnq8k_blk_partial):
    /* Zero stack buffer then normalize `r10` (< 256) elements */
    vxorps      ymm2, ymm2, ymm2
    xor         rax, rax
ASMIE_L(rnq8k_zloop):
    vmovups     ymmword ptr [rsp + rax +  0], ymm2
    vmovups     ymmword ptr [rsp + rax + 32], ymm2
    add         rax, 64
    cmp         rax, 1024
    jb          ASMIE_L(rnq8k_zloop)

    xor         rax, rax
ASMIE_L(rnq8k_ploop):
    vmovss      xmm2, dword ptr [rsi + rax*4]
    vmulss      xmm2, xmm2, xmm10
    test        rdx, rdx
    jz          ASMIE_L(rnq8k_pnow)
    vmulss      xmm2, xmm2, dword ptr [rdx + rax*4]
ASMIE_L(rnq8k_pnow):
    vmovss      dword ptr [rsp + rax*4], xmm2
    vandps      xmm2, xmm2, xmm11
    vmaxss      xmm1, xmm1, xmm2
    inc         rax
    cmp         rax, r10
    jb          ASMIE_L(rnq8k_ploop)

ASMIE_L(rnq8k_quant):
    /* Horizontal max of ymm1 -> xmm1 = amax */
    vextractf128 xmm2, ymm1, 1
    vmaxps      xmm1, xmm1, xmm2
    vshufps     xmm2, xmm1, xmm1, 0x0E
    vmaxps      xmm1, xmm1, xmm2
    vshufps     xmm2, xmm1, xmm1, 0x01
    vmaxss      xmm1, xmm1, xmm2

    /* d = amax * (1/127), store at [rdi + 0] */
    vmovss      xmm2, dword ptr [rip + ASMIE_L(v5_inv127)]
    vmulss      xmm3, xmm1, xmm2
    vmovss      dword ptr [rdi + ASMIE_OFF_Q8_K_D], xmm3

    /* id = (amax > 0 && finite) ? 127.0f / amax : 0.0f */
    vxorps      xmm4, xmm4, xmm4
    vmovd       eax, xmm1
    and         eax, 0x7F800000
    cmp         eax, 0x7F800000
    je          ASMIE_L(rnq8k_id_ok)
    vucomiss    xmm1, xmm4
    jbe         ASMIE_L(rnq8k_id_ok)
    vmovss      xmm4, dword ptr [rip + ASMIE_L(v5_f127)]
    vdivss      xmm4, xmm4, xmm1
ASMIE_L(rnq8k_id_ok):
    vbroadcastss ymm4, xmm4                 /* ymm4 = id */
    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(v5_i16_127)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(v5_i16_n127)]

    /* Quantize 16 sub-blocks of 16 floats -> qs[256] + bsums[16] */
    xor         rbx, rbx                    /* sb = 0..15 */
ASMIE_ALIGN_LOOP
ASMIE_L(rnq8k_sb):
    mov         rax, rbx
    shl         rax, 6                      /* sb * 64B (16 floats) */
    vmulps      ymm2, ymm4, ymmword ptr [rsp + rax +  0]
    vmulps      ymm3, ymm4, ymmword ptr [rsp + rax + 32]
    vcvtps2dq   ymm2, ymm2
    vcvtps2dq   ymm3, ymm3
    vpackssdw   ymm2, ymm2, ymm3
    vpermq      ymm2, ymm2, 0xD8            /* 16 ordered int16 */
    vpmaxsw     ymm2, ymm2, ymm9            /* clamp >= -127 */
    vpminsw     ymm2, ymm2, ymm8            /* clamp <= +127 */

    /* Exact int16 bsum of these 16 values */
    vextracti128 xmm5, ymm2, 1
    vpaddw      xmm6, xmm2, xmm5            /* 8x i16 */
    vphaddw     xmm6, xmm6, xmm6            /* 4x i16 */
    vphaddw     xmm6, xmm6, xmm6            /* 2x i16 */
    vphaddw     xmm6, xmm6, xmm6            /* lane 0 = exact bsum! */
    vpextrw     eax, xmm6, 0
    mov         word ptr [rdi + ASMIE_OFF_Q8_K_BSUMS + rbx*2], ax

    /* Pack 16 int16 -> 16 int8 */
    vpacksswb   xmm2, xmm2, xmm5
    mov         rbp, rbx
    shl         rbp, 4                      /* sb * 16B */
    vmovdqu     xmmword ptr [rdi + ASMIE_OFF_Q8_K_QS + rbp], xmm2

    inc         rbx
    cmp         rbx, 16
    jb          ASMIE_L(rnq8k_sb)

    add         rdi, ASMIE_SIZEOF_BLOCK_Q8_K
    add         r9, 256
    cmp         r9, rcx
    jb          ASMIE_L(rnq8k_blk)

ASMIE_L(rnq8k_done):
    ASMIE_X64_EPILOGUE 3, 6, 1, 1024
ASMIE_FUNC_END asmie_rmsnorm_quant_q8_k_avx2

/* ============================================================================
 * 9. void asmie_add_rmsnorm_quant_q8_0_avx2(float *x_inout, const float *res,
 *                                           void *out_q8, const float *w,
 *                                           size_t n, float eps)
 *    Fused residual add (x += res) + RMSNorm + Q8_0 quant (res==NULL, w==NULL,
 *    and n%32 tail safe!).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_add_rmsnorm_quant_q8_0_avx2
    ASMIE_X64_PROLOGUE_5P_1F 2, 6, 1, 128   /* rbx, rbp; xmm0..xmm11; 128B stack for 32 floats */

    test        r8, r8
    jz          ASMIE_L(arnq80_done)
    test        rdi, rdi
    jz          ASMIE_L(arnq80_done)
    test        rdx, rdx
    jz          ASMIE_L(arnq80_done)

    /* Pass 1: fused x_inout += res (if res != NULL) + sum of squares ss */
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    xor         rax, rax
    mov         r9, r8
    and         r9, -32
    shl         r9, 2

    test        rsi, rsi
    jz          ASMIE_L(arnq80_nores_32_chk)

    test        r9, r9
    jz          ASMIE_L(arnq80_res_8_chk)
ASMIE_ALIGN_LOOP
ASMIE_L(arnq80_res_32):
    vmovups     ymm5, ymmword ptr [rdi + rax +  0]
    vmovups     ymm6, ymmword ptr [rdi + rax + 32]
    vmovups     ymm7, ymmword ptr [rdi + rax + 64]
    vmovups     ymm8, ymmword ptr [rdi + rax + 96]
    vaddps      ymm5, ymm5, ymmword ptr [rsi + rax +  0]
    vaddps      ymm6, ymm6, ymmword ptr [rsi + rax + 32]
    vaddps      ymm7, ymm7, ymmword ptr [rsi + rax + 64]
    vaddps      ymm8, ymm8, ymmword ptr [rsi + rax + 96]
    vmovups     ymmword ptr [rdi + rax +  0], ymm5
    vmovups     ymmword ptr [rdi + rax + 32], ymm6
    vmovups     ymmword ptr [rdi + rax + 64], ymm7
    vmovups     ymmword ptr [rdi + rax + 96], ymm8
    vfmadd231ps ymm1, ymm5, ymm5
    vfmadd231ps ymm2, ymm6, ymm6
    vfmadd231ps ymm3, ymm7, ymm7
    vfmadd231ps ymm4, ymm8, ymm8
    add         rax, 128
    cmp         rax, r9
    jb          ASMIE_L(arnq80_res_32)
    vaddps      ymm1, ymm1, ymm2
    vaddps      ymm3, ymm3, ymm4
    vaddps      ymm1, ymm1, ymm3

ASMIE_L(arnq80_res_8_chk):
    mov         r9, r8
    and         r9, -8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(arnq80_res_hsum)
ASMIE_L(arnq80_res_8):
    vmovups     ymm5, ymmword ptr [rdi + rax]
    vaddps      ymm5, ymm5, ymmword ptr [rsi + rax]
    vmovups     ymmword ptr [rdi + rax], ymm5
    vfmadd231ps ymm1, ymm5, ymm5
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(arnq80_res_8)

ASMIE_L(arnq80_res_hsum):
    vextractf128 xmm2, ymm1, 1
    vaddps      xmm1, xmm1, xmm2
    vhaddps     xmm1, xmm1, xmm1
    vhaddps     xmm1, xmm1, xmm1
    mov         r9, r8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(arnq80_inv_rms)
ASMIE_L(arnq80_res_tail):
    vmovss      xmm5, dword ptr [rdi + rax]
    vaddss      xmm5, xmm5, dword ptr [rsi + rax]
    vmovss      dword ptr [rdi + rax], xmm5
    vfmadd231ss xmm1, xmm5, xmm5
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(arnq80_res_tail)
    jmp         ASMIE_L(arnq80_inv_rms)

ASMIE_L(arnq80_nores_32_chk):
    test        r9, r9
    jz          ASMIE_L(arnq80_nores_8_chk)
ASMIE_ALIGN_LOOP
ASMIE_L(arnq80_nores_32):
    vmovups     ymm5, ymmword ptr [rdi + rax +  0]
    vmovups     ymm6, ymmword ptr [rdi + rax + 32]
    vmovups     ymm7, ymmword ptr [rdi + rax + 64]
    vmovups     ymm8, ymmword ptr [rdi + rax + 96]
    vfmadd231ps ymm1, ymm5, ymm5
    vfmadd231ps ymm2, ymm6, ymm6
    vfmadd231ps ymm3, ymm7, ymm7
    vfmadd231ps ymm4, ymm8, ymm8
    add         rax, 128
    cmp         rax, r9
    jb          ASMIE_L(arnq80_nores_32)
    vaddps      ymm1, ymm1, ymm2
    vaddps      ymm3, ymm3, ymm4
    vaddps      ymm1, ymm1, ymm3

ASMIE_L(arnq80_nores_8_chk):
    mov         r9, r8
    and         r9, -8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(arnq80_nores_hsum)
ASMIE_L(arnq80_nores_8):
    vmovups     ymm5, ymmword ptr [rdi + rax]
    vfmadd231ps ymm1, ymm5, ymm5
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(arnq80_nores_8)

ASMIE_L(arnq80_nores_hsum):
    vextractf128 xmm2, ymm1, 1
    vaddps      xmm1, xmm1, xmm2
    vhaddps     xmm1, xmm1, xmm1
    vhaddps     xmm1, xmm1, xmm1
    mov         r9, r8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(arnq80_inv_rms)
ASMIE_L(arnq80_nores_tail):
    vmovss      xmm5, dword ptr [rdi + rax]
    vfmadd231ss xmm1, xmm5, xmm5
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(arnq80_nores_tail)

ASMIE_L(arnq80_inv_rms):
    vcvtsi2ss   xmm2, xmm2, r8
    vdivss      xmm1, xmm1, xmm2
    vaddss      xmm1, xmm1, xmm0
    vsqrtss     xmm1, xmm1, xmm1
    vmovss      xmm2, dword ptr [rip + ASMIE_L(v5_exp_one)]
    vdivss      xmm0, xmm2, xmm1
    vbroadcastss ymm10, xmm0                /* inv_rms */
    vmovaps     ymm11, ymmword ptr [rip + ASMIE_L(v5_abs_mask)]

    /* Pass 2: 32-float Q8_0 blocks (rdi=x, rdx=out_q8, rcx=w, r8=n) */
    xor         r9, r9                      /* elem index */

ASMIE_ALIGN_LOOP
ASMIE_L(arnq80_blk):
    mov         r10, r8
    sub         r10, r9
    cmp         r10, 32
    jb          ASMIE_L(arnq80_blk_partial)

    vmulps      ymm2, ymm10, ymmword ptr [rdi +  0]
    vmulps      ymm3, ymm10, ymmword ptr [rdi + 32]
    vmulps      ymm4, ymm10, ymmword ptr [rdi + 64]
    vmulps      ymm5, ymm10, ymmword ptr [rdi + 96]
    test        rcx, rcx
    jz          ASMIE_L(arnq80_b_now)
    vmulps      ymm2, ymm2, ymmword ptr [rcx +  0]
    vmulps      ymm3, ymm3, ymmword ptr [rcx + 32]
    vmulps      ymm4, ymm4, ymmword ptr [rcx + 64]
    vmulps      ymm5, ymm5, ymmword ptr [rcx + 96]
    add         rcx, 128
ASMIE_L(arnq80_b_now):
    add         rdi, 128
    jmp         ASMIE_L(arnq80_b_quant)

ASMIE_L(arnq80_blk_partial):
    vxorps      ymm2, ymm2, ymm2
    vmovups     ymmword ptr [rsp +  0], ymm2
    vmovups     ymmword ptr [rsp + 32], ymm2
    vmovups     ymmword ptr [rsp + 64], ymm2
    vmovups     ymmword ptr [rsp + 96], ymm2
    xor         rax, rax
ASMIE_L(arnq80_ploop):
    vmovss      xmm2, dword ptr [rdi + rax*4]
    vmulss      xmm2, xmm2, xmm10
    test        rcx, rcx
    jz          ASMIE_L(arnq80_pnow)
    vmulss      xmm2, xmm2, dword ptr [rcx + rax*4]
ASMIE_L(arnq80_pnow):
    vmovss      dword ptr [rsp + rax*4], xmm2
    inc         rax
    cmp         rax, r10
    jb          ASMIE_L(arnq80_ploop)
    vmovups     ymm2, ymmword ptr [rsp +  0]
    vmovups     ymm3, ymmword ptr [rsp + 32]
    vmovups     ymm4, ymmword ptr [rsp + 64]
    vmovups     ymm5, ymmword ptr [rsp + 96]

ASMIE_L(arnq80_b_quant):
    vandps      ymm6, ymm2, ymm11
    vandps      ymm7, ymm3, ymm11
    vmaxps      ymm6, ymm6, ymm7
    vandps      ymm8, ymm4, ymm11
    vandps      ymm9, ymm5, ymm11
    vmaxps      ymm8, ymm8, ymm9
    vmaxps      ymm6, ymm6, ymm8
    vextractf128 xmm7, ymm6, 1
    vmaxps      xmm6, xmm6, xmm7
    vshufps     xmm7, xmm6, xmm6, 0x0E
    vmaxps      xmm6, xmm6, xmm7
    vshufps     xmm7, xmm6, xmm6, 0x01
    vmaxss      xmm6, xmm6, xmm7            /* amax */

    /* d = f32_to_f16(amax / 127.0f) */
    vmulss      xmm7, xmm6, dword ptr [rip + ASMIE_L(v5_inv127)]
    vcvtps2ph   xmm7, xmm7, 0
    vmovd       eax, xmm7
    mov         word ptr [rdx + ASMIE_OFF_Q8_0_D], ax

    /* id */
    vxorps      xmm8, xmm8, xmm8
    vmovd       eax, xmm6
    and         eax, 0x7F800000
    cmp         eax, 0x7F800000
    je          ASMIE_L(arnq80_id_ok)
    vucomiss    xmm6, xmm8
    jbe         ASMIE_L(arnq80_id_ok)
    vmovss      xmm8, dword ptr [rip + ASMIE_L(v5_f127)]
    vdivss      xmm8, xmm8, xmm6
ASMIE_L(arnq80_id_ok):
    vbroadcastss ymm8, xmm8

    vmulps      ymm2, ymm2, ymm8
    vmulps      ymm3, ymm3, ymm8
    vmulps      ymm4, ymm4, ymm8
    vmulps      ymm5, ymm5, ymm8
    vcvtps2dq   ymm2, ymm2
    vcvtps2dq   ymm3, ymm3
    vcvtps2dq   ymm4, ymm4
    vcvtps2dq   ymm5, ymm5
    vpackssdw   ymm2, ymm2, ymm3
    vpermq      ymm2, ymm2, 0xD8
    vpackssdw   ymm4, ymm4, ymm5
    vpermq      ymm4, ymm4, 0xD8
    vmovdqa     ymm6, ymmword ptr [rip + ASMIE_L(v5_i16_127)]
    vmovdqa     ymm7, ymmword ptr [rip + ASMIE_L(v5_i16_n127)]
    vpmaxsw     ymm2, ymm2, ymm7
    vpminsw     ymm2, ymm2, ymm6
    vpmaxsw     ymm4, ymm4, ymm7
    vpminsw     ymm4, ymm4, ymm6
    vpacksswb   ymm2, ymm2, ymm4
    vpermq      ymm2, ymm2, 0xD8
    vmovdqu     ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS], ymm2

    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    add         r9, 32
    cmp         r9, r8
    jb          ASMIE_L(arnq80_blk)

ASMIE_L(arnq80_done):
    ASMIE_X64_EPILOGUE 2, 6, 1, 128
ASMIE_FUNC_END asmie_add_rmsnorm_quant_q8_0_avx2

/* ============================================================================
 * 10. void asmie_add_rmsnorm_quant_q8_k_avx2(float *x_inout, const float *res,
 *                                            void *out_q8k, const float *w,
 *                                            size_t n, float eps)
 *     Fused residual add (x += res) + RMSNorm + Q8_K quant + bsums[16].
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_add_rmsnorm_quant_q8_k_avx2
    ASMIE_X64_PROLOGUE_5P_1F 3, 6, 1, 1024  /* rbx, rbp, r12; xmm0..xmm11 */

    test        r8, r8
    jz          ASMIE_L(arnq8k_done)
    test        rdi, rdi
    jz          ASMIE_L(arnq8k_done)
    test        rdx, rdx
    jz          ASMIE_L(arnq8k_done)

    /* Pass 1: fused x_inout += res + ss */
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    xor         rax, rax
    mov         r9, r8
    and         r9, -32
    shl         r9, 2

    test        rsi, rsi
    jz          ASMIE_L(arnq8k_nr32_chk)

    test        r9, r9
    jz          ASMIE_L(arnq8k_r8_chk)
ASMIE_ALIGN_LOOP
ASMIE_L(arnq8k_r32):
    vmovups     ymm5, ymmword ptr [rdi + rax +  0]
    vmovups     ymm6, ymmword ptr [rdi + rax + 32]
    vmovups     ymm7, ymmword ptr [rdi + rax + 64]
    vmovups     ymm8, ymmword ptr [rdi + rax + 96]
    vaddps      ymm5, ymm5, ymmword ptr [rsi + rax +  0]
    vaddps      ymm6, ymm6, ymmword ptr [rsi + rax + 32]
    vaddps      ymm7, ymm7, ymmword ptr [rsi + rax + 64]
    vaddps      ymm8, ymm8, ymmword ptr [rsi + rax + 96]
    vmovups     ymmword ptr [rdi + rax +  0], ymm5
    vmovups     ymmword ptr [rdi + rax + 32], ymm6
    vmovups     ymmword ptr [rdi + rax + 64], ymm7
    vmovups     ymmword ptr [rdi + rax + 96], ymm8
    vfmadd231ps ymm1, ymm5, ymm5
    vfmadd231ps ymm2, ymm6, ymm6
    vfmadd231ps ymm3, ymm7, ymm7
    vfmadd231ps ymm4, ymm8, ymm8
    add         rax, 128
    cmp         rax, r9
    jb          ASMIE_L(arnq8k_r32)
    vaddps      ymm1, ymm1, ymm2
    vaddps      ymm3, ymm3, ymm4
    vaddps      ymm1, ymm1, ymm3

ASMIE_L(arnq8k_r8_chk):
    mov         r9, r8
    and         r9, -8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(arnq8k_rhsum)
ASMIE_L(arnq8k_r8):
    vmovups     ymm5, ymmword ptr [rdi + rax]
    vaddps      ymm5, ymm5, ymmword ptr [rsi + rax]
    vmovups     ymmword ptr [rdi + rax], ymm5
    vfmadd231ps ymm1, ymm5, ymm5
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(arnq8k_r8)

ASMIE_L(arnq8k_rhsum):
    vextractf128 xmm2, ymm1, 1
    vaddps      xmm1, xmm1, xmm2
    vhaddps     xmm1, xmm1, xmm1
    vhaddps     xmm1, xmm1, xmm1
    mov         r9, r8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(arnq8k_inv_rms)
ASMIE_L(arnq8k_rtail):
    vmovss      xmm5, dword ptr [rdi + rax]
    vaddss      xmm5, xmm5, dword ptr [rsi + rax]
    vmovss      dword ptr [rdi + rax], xmm5
    vfmadd231ss xmm1, xmm5, xmm5
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(arnq8k_rtail)
    jmp         ASMIE_L(arnq8k_inv_rms)

ASMIE_L(arnq8k_nr32_chk):
    test        r9, r9
    jz          ASMIE_L(arnq8k_nr8_chk)
ASMIE_ALIGN_LOOP
ASMIE_L(arnq8k_nr32):
    vmovups     ymm5, ymmword ptr [rdi + rax +  0]
    vmovups     ymm6, ymmword ptr [rdi + rax + 32]
    vmovups     ymm7, ymmword ptr [rdi + rax + 64]
    vmovups     ymm8, ymmword ptr [rdi + rax + 96]
    vfmadd231ps ymm1, ymm5, ymm5
    vfmadd231ps ymm2, ymm6, ymm6
    vfmadd231ps ymm3, ymm7, ymm7
    vfmadd231ps ymm4, ymm8, ymm8
    add         rax, 128
    cmp         rax, r9
    jb          ASMIE_L(arnq8k_nr32)
    vaddps      ymm1, ymm1, ymm2
    vaddps      ymm3, ymm3, ymm4
    vaddps      ymm1, ymm1, ymm3

ASMIE_L(arnq8k_nr8_chk):
    mov         r9, r8
    and         r9, -8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(arnq8k_nrhsum)
ASMIE_L(arnq8k_nr8):
    vmovups     ymm5, ymmword ptr [rdi + rax]
    vfmadd231ps ymm1, ymm5, ymm5
    add         rax, 32
    cmp         rax, r9
    jb          ASMIE_L(arnq8k_nr8)

ASMIE_L(arnq8k_nrhsum):
    vextractf128 xmm2, ymm1, 1
    vaddps      xmm1, xmm1, xmm2
    vhaddps     xmm1, xmm1, xmm1
    vhaddps     xmm1, xmm1, xmm1
    mov         r9, r8
    shl         r9, 2
    cmp         rax, r9
    jae         ASMIE_L(arnq8k_inv_rms)
ASMIE_L(arnq8k_nrtail):
    vmovss      xmm5, dword ptr [rdi + rax]
    vfmadd231ss xmm1, xmm5, xmm5
    add         rax, 4
    cmp         rax, r9
    jb          ASMIE_L(arnq8k_nrtail)

ASMIE_L(arnq8k_inv_rms):
    vcvtsi2ss   xmm2, xmm2, r8
    vdivss      xmm1, xmm1, xmm2
    vaddss      xmm1, xmm1, xmm0
    vsqrtss     xmm1, xmm1, xmm1
    vmovss      xmm2, dword ptr [rip + ASMIE_L(v5_exp_one)]
    vdivss      xmm0, xmm2, xmm1
    vbroadcastss ymm10, xmm0
    vmovaps     ymm11, ymmword ptr [rip + ASMIE_L(v5_abs_mask)]

    /* Pass 2: 256-float superblocks (rdi=x, rdx=out_q8k, rcx=w, r8=n) */
    xor         r9, r9

ASMIE_ALIGN_LOOP
ASMIE_L(arnq8k_blk):
    mov         r10, r8
    sub         r10, r9
    vxorps      ymm1, ymm1, ymm1
    cmp         r10, 256
    jb          ASMIE_L(arnq8k_partial)

    xor         rax, rax
    test        rcx, rcx
    jz          ASMIE_L(arnq8k_now)
ASMIE_ALIGN_LOOP
ASMIE_L(arnq8k_w):
    vmovups     ymm2, ymmword ptr [rdi + rax +  0]
    vmovups     ymm3, ymmword ptr [rdi + rax + 32]
    vmulps      ymm2, ymm2, ymm10
    vmulps      ymm3, ymm3, ymm10
    vmulps      ymm2, ymm2, ymmword ptr [rcx + rax +  0]
    vmulps      ymm3, ymm3, ymmword ptr [rcx + rax + 32]
    vmovups     ymmword ptr [rsp + rax +  0], ymm2
    vmovups     ymmword ptr [rsp + rax + 32], ymm3
    vandps      ymm2, ymm2, ymm11
    vandps      ymm3, ymm3, ymm11
    vmaxps      ymm1, ymm1, ymm2
    vmaxps      ymm1, ymm1, ymm3
    add         rax, 64
    cmp         rax, 1024
    jb          ASMIE_L(arnq8k_w)
    add         rdi, 1024
    add         rcx, 1024
    jmp         ASMIE_L(arnq8k_quant)

ASMIE_ALIGN_LOOP
ASMIE_L(arnq8k_now):
    vmovups     ymm2, ymmword ptr [rdi + rax +  0]
    vmovups     ymm3, ymmword ptr [rdi + rax + 32]
    vmulps      ymm2, ymm2, ymm10
    vmulps      ymm3, ymm3, ymm10
    vmovups     ymmword ptr [rsp + rax +  0], ymm2
    vmovups     ymmword ptr [rsp + rax + 32], ymm3
    vandps      ymm2, ymm2, ymm11
    vandps      ymm3, ymm3, ymm11
    vmaxps      ymm1, ymm1, ymm2
    vmaxps      ymm1, ymm1, ymm3
    add         rax, 64
    cmp         rax, 1024
    jb          ASMIE_L(arnq8k_now)
    add         rdi, 1024
    jmp         ASMIE_L(arnq8k_quant)

ASMIE_L(arnq8k_partial):
    vxorps      ymm2, ymm2, ymm2
    xor         rax, rax
ASMIE_L(arnq8k_zloop):
    vmovups     ymmword ptr [rsp + rax +  0], ymm2
    vmovups     ymmword ptr [rsp + rax + 32], ymm2
    add         rax, 64
    cmp         rax, 1024
    jb          ASMIE_L(arnq8k_zloop)
    xor         rax, rax
ASMIE_L(arnq8k_ploop):
    vmovss      xmm2, dword ptr [rdi + rax*4]
    vmulss      xmm2, xmm2, xmm10
    test        rcx, rcx
    jz          ASMIE_L(arnq8k_pnow)
    vmulss      xmm2, xmm2, dword ptr [rcx + rax*4]
ASMIE_L(arnq8k_pnow):
    vmovss      dword ptr [rsp + rax*4], xmm2
    vandps      xmm2, xmm2, xmm11
    vmaxss      xmm1, xmm1, xmm2
    inc         rax
    cmp         rax, r10
    jb          ASMIE_L(arnq8k_ploop)

ASMIE_L(arnq8k_quant):
    vextractf128 xmm2, ymm1, 1
    vmaxps      xmm1, xmm1, xmm2
    vshufps     xmm2, xmm1, xmm1, 0x0E
    vmaxps      xmm1, xmm1, xmm2
    vshufps     xmm2, xmm1, xmm1, 0x01
    vmaxss      xmm1, xmm1, xmm2

    vmulss      xmm3, xmm1, dword ptr [rip + ASMIE_L(v5_inv127)]
    vmovss      dword ptr [rdx + ASMIE_OFF_Q8_K_D], xmm3

    vxorps      xmm4, xmm4, xmm4
    vmovd       eax, xmm1
    and         eax, 0x7F800000
    cmp         eax, 0x7F800000
    je          ASMIE_L(arnq8k_id_ok)
    vucomiss    xmm1, xmm4
    jbe         ASMIE_L(arnq8k_id_ok)
    vmovss      xmm4, dword ptr [rip + ASMIE_L(v5_f127)]
    vdivss      xmm4, xmm4, xmm1
ASMIE_L(arnq8k_id_ok):
    vbroadcastss ymm4, xmm4
    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(v5_i16_127)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(v5_i16_n127)]

    xor         rbx, rbx
ASMIE_ALIGN_LOOP
ASMIE_L(arnq8k_sb):
    mov         rax, rbx
    shl         rax, 6
    vmulps      ymm2, ymm4, ymmword ptr [rsp + rax +  0]
    vmulps      ymm3, ymm4, ymmword ptr [rsp + rax + 32]
    vcvtps2dq   ymm2, ymm2
    vcvtps2dq   ymm3, ymm3
    vpackssdw   ymm2, ymm2, ymm3
    vpermq      ymm2, ymm2, 0xD8
    vpmaxsw     ymm2, ymm2, ymm9
    vpminsw     ymm2, ymm2, ymm8

    vextracti128 xmm5, ymm2, 1
    vpaddw      xmm6, xmm2, xmm5
    vphaddw     xmm6, xmm6, xmm6
    vphaddw     xmm6, xmm6, xmm6
    vphaddw     xmm6, xmm6, xmm6
    vpextrw     eax, xmm6, 0
    mov         word ptr [rdx + ASMIE_OFF_Q8_K_BSUMS + rbx*2], ax

    vpacksswb   xmm2, xmm2, xmm5
    mov         rbp, rbx
    shl         rbp, 4
    vmovdqu     xmmword ptr [rdx + ASMIE_OFF_Q8_K_QS + rbp], xmm2

    inc         rbx
    cmp         rbx, 16
    jb          ASMIE_L(arnq8k_sb)

    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_K
    add         r9, 256
    cmp         r9, r8
    jb          ASMIE_L(arnq8k_blk)

ASMIE_L(arnq8k_done):
    ASMIE_X64_EPILOGUE 3, 6, 1, 1024
ASMIE_FUNC_END asmie_add_rmsnorm_quant_q8_k_avx2

/* ============================================================================
 * 11. void asmie_flash_attn_q8_0_head_f32_avx2(float *out, const float *q,
 *                                              const asmie_attn_params_t *p)
 *     Online-tiled B_c=32 FlashAttention-2 for Q8_0 KV cache:
 *       - Exact FP32 q x Q8_0 K (4 tokens simultaneously, shared q loads)
 *       - Supports StreamingLLM sink-ring, Gemma-2 softcap, MLA v_head_dim
 *       - Register-resident 64-float V-accumulation strips (ymm0..ymm7)
 *       - Precondition: head_dim % 32 == 0, v_head_dim % 32 == 0, out != q
 *
 *     Stack frame (512 bytes, 16B aligned):
 *       [rsp +   0 .. 127]: float scores[32] / probs[32]
 *       [rsp + 128 .. 383]: uint64_t phys_slots[32]
 *       [rsp + 384]: float m_running
 *       [rsp + 388]: float l_running
 *       [rsp + 392]: float alpha
 *       [rsp + 396]: uint32_t tile_len
 *       [rsp + 400]: uint64_t t_base
 *       [rsp + 408]: uint64_t kv_len
 *       [rsp + 416]: uint64_t nblk_k (head_dim / 32)
 *       [rsp + 424]: uint64_t nblk_v (v_head_dim / 32)
 *       [rsp + 432]: uint64_t kv_stride
 *       [rsp + 440]: uint64_t v_head_dim
 *       [rsp + 448]: uint64_t sink_len
 *       [rsp + 456]: uint64_t ring_start
 *       [rsp + 464]: uint64_t ring_cap
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_flash_attn_q8_0_head_f32_avx2
    ASMIE_X64_PROLOGUE 3, 6, 10, 1, 512     /* rbx, rbp, r12..r15; xmm0..xmm15 */

    mov         r13, rdx                    /* r13 = p */
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_KV_LEN]
    test        eax, eax
    jz          ASMIE_L(faq8_zero_out)
    mov         qword ptr [rsp + 408], rax  /* kv_len */

    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_HEAD_DIM]
    shr         eax, 5
    test        eax, eax
    jz          ASMIE_L(faq8_zero_out)
    mov         qword ptr [rsp + 416], rax  /* nblk_k */

    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_V_HEAD_DIM]
    test        eax, eax
    jnz         ASMIE_L(faq8_vd_ok)
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_HEAD_DIM]
ASMIE_L(faq8_vd_ok):
    mov         qword ptr [rsp + 440], rax  /* v_head_dim */
    shr         eax, 5
    mov         qword ptr [rsp + 424], rax  /* nblk_v */

    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_KV_STRIDE_BYTES]
    mov         qword ptr [rsp + 432], rax  /* kv_stride */
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_SINK_LEN]
    mov         qword ptr [rsp + 448], rax
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_RING_START]
    mov         qword ptr [rsp + 456], rax
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_RING_CAP]
    mov         qword ptr [rsp + 464], rax

    /* Zero out[0 .. v_head_dim-1] */
    vxorps      ymm0, ymm0, ymm0
    xor         rax, rax
    mov         rcx, qword ptr [rsp + 440]
    shl         rcx, 2
ASMIE_L(faq8_zinit):
    vmovups     ymmword ptr [rdi + rax], ymm0
    add         rax, 32
    cmp         rax, rcx
    jb          ASMIE_L(faq8_zinit)

    mov         eax, 0xFF7FFFFF             /* -FLT_MAX */
    mov         dword ptr [rsp + 384], eax  /* m_running */
    mov         dword ptr [rsp + 388], 0    /* l_running = 0.0f */
    mov         qword ptr [rsp + 400], 0    /* t_base = 0 */

    /* ======== Tile Loop: t_base = 0, 32, 64, ... ======== */
ASMIE_ALIGN_LOOP
ASMIE_L(faq8_tile):
    mov         rax, qword ptr [rsp + 408]  /* kv_len */
    mov         rbx, qword ptr [rsp + 400]  /* t_base */
    sub         rax, rbx
    cmp         rax, 32
    jbe         ASMIE_L(faq8_tlen_ok)
    mov         eax, 32
ASMIE_L(faq8_tlen_ok):
    mov         dword ptr [rsp + 396], eax  /* tile_len */
    mov         rcx, rax                    /* rcx = tile_len */

    /* Build physical slot table [rsp + 128 + j*8] */
    mov         r8, qword ptr [rsp + 464]   /* ring_cap */
    xor         rdx, rdx
    test        r8, r8
    jnz         ASMIE_L(faq8_slot_ring)
ASMIE_L(faq8_slot_lin):
    lea         rax, [rbx + rdx]
    mov         qword ptr [rsp + 128 + rdx*8], rax
    inc         rdx
    cmp         rdx, rcx
    jb          ASMIE_L(faq8_slot_lin)
    jmp         ASMIE_L(faq8_k_start)

ASMIE_L(faq8_slot_ring):
    mov         r9,  qword ptr [rsp + 448]  /* sink_len */
    mov         r10, qword ptr [rsp + 456]  /* ring_start */
ASMIE_L(faq8_slot_rloop):
    lea         rax, [rbx + rdx]
    cmp         rax, r9
    jb          ASMIE_L(faq8_slot_rst)
    sub         rax, r9
    add         rax, r10
    cmp         rax, r8
    jb          ASMIE_L(faq8_slot_rmod)
    sub         rax, r8
ASMIE_L(faq8_slot_rmod):
    add         rax, r9
ASMIE_L(faq8_slot_rst):
    mov         qword ptr [rsp + 128 + rdx*8], rax
    inc         rdx
    cmp         rdx, rcx
    jb          ASMIE_L(faq8_slot_rloop)

    /* ======== Phase 1: K-Score Loop (4 tokens at once, exact FP32 q x Q8_0 K) ======== */
ASMIE_L(faq8_k_start):
    mov         r8, qword ptr [r13 + ASMIE_OFF_ATTN_K_CACHE]
    mov         r9, qword ptr [rsp + 432]   /* kv_stride */
    xor         rbx, rbx                    /* j = 0 */

    cmp         rcx, 4
    jb          ASMIE_L(faq8_k1_chk)

    cmp         qword ptr [rsp + 464], 0    /* linear KV? avoid 4x imul per group! */
    jnz         ASMIE_L(faq8_k4)
    mov         rax, qword ptr [rsp + 400]  /* t_base */
    imul        rax, r9
    add         rax, r8                     /* k_ptr for t_base */
    mov         qword ptr [rsp + 472], rax  /* linear k_cur */

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_k4):
    cmp         qword ptr [rsp + 464], 0
    jnz         ASMIE_L(faq8_k4_ring_ptrs)
    mov         r10, qword ptr [rsp + 472]
    lea         r11, [r10 + r9]
    lea         r14, [r11 + r9]
    lea         r15, [r14 + r9]
    lea         rax, [r15 + r9]
    mov         qword ptr [rsp + 472], rax
    prefetcht0  [r15 + r9*4]
    prefetcht0  [r15 + r9*4 + 64]
    jmp         ASMIE_L(faq8_k4_body)
ASMIE_L(faq8_k4_ring_ptrs):
    mov         r10, qword ptr [rsp + 128 + rbx*8 +  0]
    imul        r10, r9
    add         r10, r8
    mov         r11, qword ptr [rsp + 128 + rbx*8 +  8]
    imul        r11, r9
    add         r11, r8
    mov         r14, qword ptr [rsp + 128 + rbx*8 + 16]
    imul        r14, r9
    add         r14, r8
    mov         r15, qword ptr [rsp + 128 + rbx*8 + 24]
    imul        r15, r9
    add         r15, r8
ASMIE_L(faq8_k4_body):
    vxorps      ymm12, ymm12, ymm12         /* running 8-wide acc tok 0 */
    vxorps      ymm13, ymm13, ymm13         /* running 8-wide acc tok 1 */
    vxorps      ymm14, ymm14, ymm14         /* running 8-wide acc tok 2 */
    vxorps      ymm15, ymm15, ymm15         /* running 8-wide acc tok 3 */
    mov         rbp, rsi                    /* q ptr */
    mov         r12, qword ptr [rsp + 416]  /* nblk_k */

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_k4_blk):
    /* Sub-vec 0..7 */
    vmovups     ymm8, ymmword ptr [rbp +  0]
    vpmovsxbd   ymm0, qword ptr [r10 + 2]
    vpmovsxbd   ymm1, qword ptr [r11 + 2]
    vpmovsxbd   ymm2, qword ptr [r14 + 2]
    vpmovsxbd   ymm3, qword ptr [r15 + 2]
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm1, ymm1
    vcvtdq2ps   ymm2, ymm2
    vcvtdq2ps   ymm3, ymm3
    vmulps      ymm0, ymm0, ymm8
    vmulps      ymm1, ymm1, ymm8
    vmulps      ymm2, ymm2, ymm8
    vmulps      ymm3, ymm3, ymm8

    /* Sub-vec 8..15 */
    vmovups     ymm9, ymmword ptr [rbp + 32]
    vpmovsxbd   ymm4, qword ptr [r10 + 10]
    vpmovsxbd   ymm5, qword ptr [r11 + 10]
    vpmovsxbd   ymm6, qword ptr [r14 + 10]
    vpmovsxbd   ymm7, qword ptr [r15 + 10]
    vcvtdq2ps   ymm4, ymm4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vcvtdq2ps   ymm7, ymm7
    vfmadd231ps ymm0, ymm4, ymm9
    vfmadd231ps ymm1, ymm5, ymm9
    vfmadd231ps ymm2, ymm6, ymm9
    vfmadd231ps ymm3, ymm7, ymm9

    /* Sub-vec 16..23 */
    vmovups     ymm10, ymmword ptr [rbp + 64]
    vpmovsxbd   ymm4, qword ptr [r10 + 18]
    vpmovsxbd   ymm5, qword ptr [r11 + 18]
    vpmovsxbd   ymm6, qword ptr [r14 + 18]
    vpmovsxbd   ymm7, qword ptr [r15 + 18]
    vcvtdq2ps   ymm4, ymm4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vcvtdq2ps   ymm7, ymm7
    vfmadd231ps ymm0, ymm4, ymm10
    vfmadd231ps ymm1, ymm5, ymm10
    vfmadd231ps ymm2, ymm6, ymm10
    vfmadd231ps ymm3, ymm7, ymm10

    /* Sub-vec 24..31 */
    vmovups     ymm11, ymmword ptr [rbp + 96]
    vpmovsxbd   ymm4, qword ptr [r10 + 26]
    vpmovsxbd   ymm5, qword ptr [r11 + 26]
    vpmovsxbd   ymm6, qword ptr [r14 + 26]
    vpmovsxbd   ymm7, qword ptr [r15 + 26]
    vcvtdq2ps   ymm4, ymm4
    vcvtdq2ps   ymm5, ymm5
    vcvtdq2ps   ymm6, ymm6
    vcvtdq2ps   ymm7, ymm7
    vfmadd231ps ymm0, ymm4, ymm11
    vfmadd231ps ymm1, ymm5, ymm11
    vfmadd231ps ymm2, ymm6, ymm11
    vfmadd231ps ymm3, ymm7, ymm11

    /* Scale 8-wide vectors directly into ymm12..ymm15 -> ZERO per-block vhaddps! */
    movzx       eax, word ptr [r10]
    vmovd       xmm4, eax
    vcvtph2ps   xmm4, xmm4
    vbroadcastss ymm4, xmm4
    vfmadd231ps ymm12, ymm0, ymm4

    movzx       eax, word ptr [r11]
    vmovd       xmm5, eax
    vcvtph2ps   xmm5, xmm5
    vbroadcastss ymm5, xmm5
    vfmadd231ps ymm13, ymm1, ymm5

    movzx       eax, word ptr [r14]
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm14, ymm2, ymm6

    movzx       eax, word ptr [r15]
    vmovd       xmm7, eax
    vcvtph2ps   xmm7, xmm7
    vbroadcastss ymm7, xmm7
    vfmadd231ps ymm15, ymm3, ymm7

    add         r10, ASMIE_SIZEOF_BLOCK_Q8_0
    add         r11, ASMIE_SIZEOF_BLOCK_Q8_0
    add         r14, ASMIE_SIZEOF_BLOCK_Q8_0
    add         r15, ASMIE_SIZEOF_BLOCK_Q8_0
    add         rbp, 128
    dec         r12
    jnz         ASMIE_L(faq8_k4_blk)

    /* Single final horizontal reduction across all nblk_k blocks! */
    vhaddps     ymm12, ymm12, ymm13
    vhaddps     ymm14, ymm14, ymm15
    vhaddps     ymm12, ymm12, ymm14
    vextractf128 xmm1, ymm12, 1
    vaddps      xmm12, xmm12, xmm1

    vbroadcastss xmm7, dword ptr [r13 + ASMIE_OFF_ATTN_SCALE]
    vmulps      xmm12, xmm12, xmm7
    vmovups     xmmword ptr [rsp + rbx*4], xmm12
    add         rbx, 4
    lea         rax, [rbx + 4]
    cmp         rax, rcx
    jbe         ASMIE_L(faq8_k4)

ASMIE_L(faq8_k1_chk):
    cmp         rbx, rcx
    jae         ASMIE_L(faq8_softmax)

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_k1):
    mov         r10, qword ptr [rsp + 128 + rbx*8]
    imul        r10, r9
    add         r10, r8
    vxorps      xmm12, xmm12, xmm12
    mov         rbp, rsi
    mov         r12, qword ptr [rsp + 416]
ASMIE_L(faq8_k1_blk):
    vpmovsxbd   ymm0, qword ptr [r10 +  2]
    vpmovsxbd   ymm1, qword ptr [r10 + 10]
    vpmovsxbd   ymm2, qword ptr [r10 + 18]
    vpmovsxbd   ymm3, qword ptr [r10 + 26]
    vcvtdq2ps   ymm0, ymm0
    vcvtdq2ps   ymm1, ymm1
    vcvtdq2ps   ymm2, ymm2
    vcvtdq2ps   ymm3, ymm3
    vmulps      ymm0, ymm0, ymmword ptr [rbp +  0]
    vfmadd231ps ymm0, ymm1, ymmword ptr [rbp + 32]
    vfmadd231ps ymm0, ymm2, ymmword ptr [rbp + 64]
    vfmadd231ps ymm0, ymm3, ymmword ptr [rbp + 96]
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    movzx       eax, word ptr [r10]
    vmovd       xmm4, eax
    vcvtph2ps   xmm4, xmm4
    vfmadd231ss xmm12, xmm0, xmm4
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_0
    add         rbp, 128
    dec         r12
    jnz         ASMIE_L(faq8_k1_blk)
    vmulss      xmm12, xmm12, dword ptr [r13 + ASMIE_OFF_ATTN_SCALE]
    vmovss      dword ptr [rsp + rbx*4], xmm12
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(faq8_k1)

    /* ======== Phase 2: Optional Gemma-2 Softcap + Online Softmax ======== */
ASMIE_L(faq8_softmax):
    vmovss      xmm0, dword ptr [r13 + ASMIE_OFF_ATTN_SOFTCAP]
    vxorps      xmm1, xmm1, xmm1
    vucomiss    xmm0, xmm1
    jbe         ASMIE_L(faq8_sm_max)

    /* softcap * tanh(s / softcap) = softcap * (1 - 2/(exp(2*x) + 1)) */
    vmovss      xmm1, dword ptr [rip + ASMIE_L(v5_exp_one)]
    vdivss      xmm1, xmm1, xmm0
    vbroadcastss ymm10, xmm0                /* softcap */
    vbroadcastss ymm11, xmm1                /* 1/softcap */
    vmovaps     ymm12, ymmword ptr [rip + ASMIE_L(v5_two)]
    vmovaps     ymm13, ymmword ptr [rip + ASMIE_L(v5_exp_one)]
    xor         rax, rax
ASMIE_L(faq8_sc_loop):
    vmovups     ymm2, ymmword ptr [rsp + rax*4]
    vmulps      ymm2, ymm2, ymm11
    vmulps      ymm2, ymm2, ymm12           /* 2x */
    V5_EXPF_YMM ymm3, ymm2, ymm4, ymm5
    vaddps      ymm3, ymm3, ymm13           /* exp(2x) + 1 */
    vdivps      ymm4, ymm12, ymm3           /* 2 / (exp(2x) + 1) */
    vsubps      ymm4, ymm13, ymm4           /* tanh(x) */
    vmulps      ymm4, ymm4, ymm10
    vmovups     ymmword ptr [rsp + rax*4], ymm4
    add         rax, 8
    cmp         rax, rcx
    jb          ASMIE_L(faq8_sc_loop)

ASMIE_L(faq8_sm_max):
    /* Find max score m_tile over [0..tile_len-1] */
    vmovss      xmm0, dword ptr [rsp + 0]
    mov         rax, 1
    cmp         rax, rcx
    jae         ASMIE_L(faq8_sm_update)
ASMIE_L(faq8_sm_mloop):
    vmaxss      xmm0, xmm0, dword ptr [rsp + rax*4]
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(faq8_sm_mloop)

ASMIE_L(faq8_sm_update):
    vmovss      xmm1, dword ptr [rsp + 384] /* m_old */
    vmaxss      xmm2, xmm1, xmm0            /* m_new */
    vmovss      dword ptr [rsp + 384], xmm2

    /* alpha = exp(m_old - m_new) */
    vsubss      xmm3, xmm1, xmm2
    V5_EXPF_XMM xmm4, xmm3, xmm5, xmm6
    vmovss      dword ptr [rsp + 392], xmm4 /* alpha */

    /* p[j] = exp(s[j] - m_new) and tile sum */
    vbroadcastss ymm10, xmm2                /* m_new */
    vxorps      ymm11, ymm11, ymm11         /* p_sum */
    xor         rax, rax
    mov         rdx, rcx
    and         rdx, -8
    test        rdx, rdx
    jz          ASMIE_L(faq8_sm_et_chk)
ASMIE_L(faq8_sm_e8):
    vmovups     ymm2, ymmword ptr [rsp + rax*4]
    vsubps      ymm2, ymm2, ymm10
    V5_EXPF_YMM ymm3, ymm2, ymm5, ymm6
    vmovups     ymmword ptr [rsp + rax*4], ymm3
    vaddps      ymm11, ymm11, ymm3
    add         rax, 8
    cmp         rax, rdx
    jb          ASMIE_L(faq8_sm_e8)
ASMIE_L(faq8_sm_et_chk):
    vextractf128 xmm5, ymm11, 1
    vaddps      xmm11, xmm11, xmm5
    vhaddps     xmm11, xmm11, xmm11
    vhaddps     xmm11, xmm11, xmm11
    cmp         rax, rcx
    jae         ASMIE_L(faq8_sm_ldone)
ASMIE_L(faq8_sm_e1):
    vmovss      xmm2, dword ptr [rsp + rax*4]
    vsubss      xmm2, xmm2, xmm10
    V5_EXPF_XMM xmm3, xmm2, xmm5, xmm6
    vmovss      dword ptr [rsp + rax*4], xmm3
    vaddss      xmm11, xmm11, xmm3
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(faq8_sm_e1)

ASMIE_L(faq8_sm_ldone):
    /* l_new = alpha * l_old + p_sum */
    vmovss      xmm4, dword ptr [rsp + 392] /* alpha */
    vmovss      xmm5, dword ptr [rsp + 388] /* l_old */
    vfmadd213ss xmm4, xmm5, xmm11
    vmovss      dword ptr [rsp + 388], xmm4

    /* ======== Phase 3: V-Accumulation (64-float register-resident strips!) ======== */
    mov         r8,  qword ptr [r13 + ASMIE_OFF_ATTN_V_CACHE]
    mov         r9,  qword ptr [rsp + 432]  /* kv_stride */
    mov         r12, qword ptr [rsp + 424]  /* nblk_v */
    vbroadcastss ymm15, dword ptr [rsp + 392] /* alpha */
    xor         rbp, rbp                    /* vb = block index (0, 2, 4, ...) */

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_v_strip64):
    lea         rax, [rbp + 2]
    cmp         rax, r12
    ja          ASMIE_L(faq8_v_strip32)

    /* Load & rescale 64 output floats into ymm0..ymm7 */
    mov         rdx, rbp
    shl         rdx, 7                      /* vb * 128B (32 floats) */
    vmulps      ymm0, ymm15, ymmword ptr [rdi + rdx +   0]
    vmulps      ymm1, ymm15, ymmword ptr [rdi + rdx +  32]
    vmulps      ymm2, ymm15, ymmword ptr [rdi + rdx +  64]
    vmulps      ymm3, ymm15, ymmword ptr [rdi + rdx +  96]
    vmulps      ymm4, ymm15, ymmword ptr [rdi + rdx + 128]
    vmulps      ymm5, ymm15, ymmword ptr [rdi + rdx + 160]
    vmulps      ymm6, ymm15, ymmword ptr [rdi + rdx + 192]
    vmulps      ymm7, ymm15, ymmword ptr [rdi + rdx + 224]

    /* Byte offset into V row for block vb: vb * 34 */
    imul        r14, rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    add         r14, r8                     /* v_base + vb*34 */
    xor         rbx, rbx                    /* j = 0..tile_len-1 */
    cmp         qword ptr [rsp + 464], 0    /* linear KV fast-path? */
    jnz         ASMIE_L(faq8_v64_tok)
    mov         r10, qword ptr [rsp + 400]  /* t_base */
    imul        r10, r9
    add         r10, r14                    /* &V[t_base][vb] */

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_v64_lin):
    prefetcht0  [r10 + r9*4]
    prefetcht0  [r10 + r9*4 + 64]
    vbroadcastss xmm14, dword ptr [rsp + rbx*4]
    movzx       eax, word ptr [r10]
    vmovd       xmm12, eax
    movzx       eax, word ptr [r10 + 34]
    vpinsrw     xmm12, xmm12, eax, 1
    vcvtph2ps   xmm12, xmm12                /* [d0, d1, 0, 0] in ONE op! */
    vmulps      xmm12, xmm12, xmm14         /* [w0, w1, 0, 0] */
    vpshufd     xmm13, xmm12, 0x55
    vbroadcastss ymm12, xmm12               /* w0 */
    vbroadcastss ymm13, xmm13               /* w1 */

    vpmovsxbd   ymm8,  qword ptr [r10 +  2]
    vpmovsxbd   ymm9,  qword ptr [r10 + 10]
    vpmovsxbd   ymm10, qword ptr [r10 + 18]
    vpmovsxbd   ymm11, qword ptr [r10 + 26]
    vcvtdq2ps   ymm8,  ymm8
    vcvtdq2ps   ymm9,  ymm9
    vcvtdq2ps   ymm10, ymm10
    vcvtdq2ps   ymm11, ymm11
    vfmadd231ps ymm0, ymm8,  ymm12
    vfmadd231ps ymm1, ymm9,  ymm12
    vfmadd231ps ymm2, ymm10, ymm12
    vfmadd231ps ymm3, ymm11, ymm12

    vpmovsxbd   ymm8,  qword ptr [r10 + 36]
    vpmovsxbd   ymm9,  qword ptr [r10 + 44]
    vpmovsxbd   ymm10, qword ptr [r10 + 52]
    vpmovsxbd   ymm11, qword ptr [r10 + 60]
    vcvtdq2ps   ymm8,  ymm8
    vcvtdq2ps   ymm9,  ymm9
    vcvtdq2ps   ymm10, ymm10
    vcvtdq2ps   ymm11, ymm11
    vfmadd231ps ymm4, ymm8,  ymm13
    vfmadd231ps ymm5, ymm9,  ymm13
    vfmadd231ps ymm6, ymm10, ymm13
    vfmadd231ps ymm7, ymm11, ymm13

    add         r10, r9
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(faq8_v64_lin)
    jmp         ASMIE_L(faq8_v64_store)

ASMIE_ALIGN_LOOP
ASMIE_L(faq8_v64_tok):
    mov         r10, qword ptr [rsp + 128 + rbx*8]
    imul        r10, r9
    add         r10, r14                    /* &V[slot][vb] */

    vbroadcastss xmm14, dword ptr [rsp + rbx*4]
    movzx       eax, word ptr [r10]
    vmovd       xmm12, eax
    movzx       eax, word ptr [r10 + 34]
    vpinsrw     xmm12, xmm12, eax, 1
    vcvtph2ps   xmm12, xmm12
    vmulps      xmm12, xmm12, xmm14
    vpshufd     xmm13, xmm12, 0x55
    vbroadcastss ymm12, xmm12
    vbroadcastss ymm13, xmm13

    vpmovsxbd   ymm8,  qword ptr [r10 +  2]
    vpmovsxbd   ymm9,  qword ptr [r10 + 10]
    vpmovsxbd   ymm10, qword ptr [r10 + 18]
    vpmovsxbd   ymm11, qword ptr [r10 + 26]
    vcvtdq2ps   ymm8,  ymm8
    vcvtdq2ps   ymm9,  ymm9
    vcvtdq2ps   ymm10, ymm10
    vcvtdq2ps   ymm11, ymm11
    vfmadd231ps ymm0, ymm8,  ymm12
    vfmadd231ps ymm1, ymm9,  ymm12
    vfmadd231ps ymm2, ymm10, ymm12
    vfmadd231ps ymm3, ymm11, ymm12

    vpmovsxbd   ymm8,  qword ptr [r10 + 36]
    vpmovsxbd   ymm9,  qword ptr [r10 + 44]
    vpmovsxbd   ymm10, qword ptr [r10 + 52]
    vpmovsxbd   ymm11, qword ptr [r10 + 60]
    vcvtdq2ps   ymm8,  ymm8
    vcvtdq2ps   ymm9,  ymm9
    vcvtdq2ps   ymm10, ymm10
    vcvtdq2ps   ymm11, ymm11
    vfmadd231ps ymm4, ymm8,  ymm13
    vfmadd231ps ymm5, ymm9,  ymm13
    vfmadd231ps ymm6, ymm10, ymm13
    vfmadd231ps ymm7, ymm11, ymm13

    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(faq8_v64_tok)

ASMIE_L(faq8_v64_store):

    vmovups     ymmword ptr [rdi + rdx +   0], ymm0
    vmovups     ymmword ptr [rdi + rdx +  32], ymm1
    vmovups     ymmword ptr [rdi + rdx +  64], ymm2
    vmovups     ymmword ptr [rdi + rdx +  96], ymm3
    vmovups     ymmword ptr [rdi + rdx + 128], ymm4
    vmovups     ymmword ptr [rdi + rdx + 160], ymm5
    vmovups     ymmword ptr [rdi + rdx + 192], ymm6
    vmovups     ymmword ptr [rdi + rdx + 224], ymm7

    add         rbp, 2
    jmp         ASMIE_L(faq8_v_strip64)

ASMIE_L(faq8_v_strip32):
    cmp         rbp, r12
    jae         ASMIE_L(faq8_tile_next)

    mov         rdx, rbp
    shl         rdx, 7
    vmulps      ymm0, ymm15, ymmword ptr [rdi + rdx +  0]
    vmulps      ymm1, ymm15, ymmword ptr [rdi + rdx + 32]
    vmulps      ymm2, ymm15, ymmword ptr [rdi + rdx + 64]
    vmulps      ymm3, ymm15, ymmword ptr [rdi + rdx + 96]

    imul        r14, rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    add         r14, r8
    xor         rbx, rbx
ASMIE_L(faq8_v32_tok):
    mov         r10, qword ptr [rsp + 128 + rbx*8]
    imul        r10, r9
    add         r10, r14
    movzx       eax, word ptr [r10]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulss      xmm12, xmm12, dword ptr [rsp + rbx*4]
    vbroadcastss ymm12, xmm12

    vpmovsxbd   ymm8,  qword ptr [r10 +  2]
    vpmovsxbd   ymm9,  qword ptr [r10 + 10]
    vpmovsxbd   ymm10, qword ptr [r10 + 18]
    vpmovsxbd   ymm11, qword ptr [r10 + 26]
    vcvtdq2ps   ymm8,  ymm8
    vcvtdq2ps   ymm9,  ymm9
    vcvtdq2ps   ymm10, ymm10
    vcvtdq2ps   ymm11, ymm11
    vfmadd231ps ymm0, ymm8,  ymm12
    vfmadd231ps ymm1, ymm9,  ymm12
    vfmadd231ps ymm2, ymm10, ymm12
    vfmadd231ps ymm3, ymm11, ymm12

    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(faq8_v32_tok)

    vmovups     ymmword ptr [rdi + rdx +  0], ymm0
    vmovups     ymmword ptr [rdi + rdx + 32], ymm1
    vmovups     ymmword ptr [rdi + rdx + 64], ymm2
    vmovups     ymmword ptr [rdi + rdx + 96], ymm3

ASMIE_L(faq8_tile_next):
    mov         rax, qword ptr [rsp + 400]
    add         rax, 32
    mov         qword ptr [rsp + 400], rax
    cmp         rax, qword ptr [rsp + 408]
    jb          ASMIE_L(faq8_tile)

    /* Final normalization out[d] *= 1.0f / l_running */
    vmovss      xmm0, dword ptr [rsp + 388]
    vxorps      xmm1, xmm1, xmm1
    vucomiss    xmm0, xmm1
    jbe         ASMIE_L(faq8_done)
    vmovss      xmm1, dword ptr [rip + ASMIE_L(v5_exp_one)]
    vdivss      xmm0, xmm1, xmm0
    vbroadcastss ymm0, xmm0
    xor         rax, rax
    mov         rcx, qword ptr [rsp + 440]
    shl         rcx, 2
ASMIE_L(faq8_norm):
    vmulps      ymm1, ymm0, ymmword ptr [rdi + rax]
    vmovups     ymmword ptr [rdi + rax], ymm1
    add         rax, 32
    cmp         rax, rcx
    jb          ASMIE_L(faq8_norm)
    jmp         ASMIE_L(faq8_done)

ASMIE_L(faq8_zero_out):
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_V_HEAD_DIM]
    test        eax, eax
    jnz         ASMIE_L(faq8_zo2)
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_HEAD_DIM]
ASMIE_L(faq8_zo2):
    test        eax, eax
    jz          ASMIE_L(faq8_done)
    shl         rax, 2
    xor         rcx, rcx
    vxorps      xmm0, xmm0, xmm0
ASMIE_L(faq8_zol):
    vmovss      dword ptr [rdi + rcx], xmm0
    add         rcx, 4
    cmp         rcx, rax
    jb          ASMIE_L(faq8_zol)

ASMIE_L(faq8_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 512
ASMIE_FUNC_END asmie_flash_attn_q8_0_head_f32_avx2

/* ============================================================================
 * 12. void asmie_flash_attn_q4_0_head_f32_avx2(float *out, const float *q,
 *                                              const asmie_attn_params_t *p)
 *     Online-tiled B_c=32 FlashAttention-2 for Q4_0 KV cache:
 *       - Exact FP32 q x Q4_0 K (4 tokens simultaneously, split-half -8 unpack)
 *       - Register-resident 64-float V-accumulation strips (ymm0..ymm7)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_flash_attn_q4_0_head_f32_avx2
    ASMIE_X64_PROLOGUE 3, 6, 10, 1, 512     /* rbx, rbp, r12..r15; xmm0..xmm15 */

    mov         r13, rdx
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_KV_LEN]
    test        eax, eax
    jz          ASMIE_L(faq4_zero_out)
    mov         qword ptr [rsp + 408], rax  /* kv_len */

    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_HEAD_DIM]
    shr         eax, 5
    test        eax, eax
    jz          ASMIE_L(faq4_zero_out)
    mov         qword ptr [rsp + 416], rax  /* nblk_k */

    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_V_HEAD_DIM]
    test        eax, eax
    jnz         ASMIE_L(faq4_vd_ok)
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_HEAD_DIM]
ASMIE_L(faq4_vd_ok):
    mov         qword ptr [rsp + 440], rax  /* v_head_dim */
    shr         eax, 5
    mov         qword ptr [rsp + 424], rax  /* nblk_v */

    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_KV_STRIDE_BYTES]
    mov         qword ptr [rsp + 432], rax
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_SINK_LEN]
    mov         qword ptr [rsp + 448], rax
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_RING_START]
    mov         qword ptr [rsp + 456], rax
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_RING_CAP]
    mov         qword ptr [rsp + 464], rax

    vxorps      ymm0, ymm0, ymm0
    xor         rax, rax
    mov         rcx, qword ptr [rsp + 440]
    shl         rcx, 2
ASMIE_L(faq4_zinit):
    vmovups     ymmword ptr [rdi + rax], ymm0
    add         rax, 32
    cmp         rax, rcx
    jb          ASMIE_L(faq4_zinit)

    mov         eax, 0xFF7FFFFF
    mov         dword ptr [rsp + 384], eax
    mov         dword ptr [rsp + 388], 0
    mov         qword ptr [rsp + 400], 0

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_tile):
    mov         rax, qword ptr [rsp + 408]
    mov         rbx, qword ptr [rsp + 400]
    sub         rax, rbx
    cmp         rax, 32
    jbe         ASMIE_L(faq4_tlen_ok)
    mov         eax, 32
ASMIE_L(faq4_tlen_ok):
    mov         dword ptr [rsp + 396], eax
    mov         rcx, rax

    mov         r8, qword ptr [rsp + 464]
    xor         rdx, rdx
    test        r8, r8
    jnz         ASMIE_L(faq4_slot_ring)
ASMIE_L(faq4_slot_lin):
    lea         rax, [rbx + rdx]
    mov         qword ptr [rsp + 128 + rdx*8], rax
    inc         rdx
    cmp         rdx, rcx
    jb          ASMIE_L(faq4_slot_lin)
    jmp         ASMIE_L(faq4_k_start)

ASMIE_L(faq4_slot_ring):
    mov         r9,  qword ptr [rsp + 448]
    mov         r10, qword ptr [rsp + 456]
ASMIE_L(faq4_slot_rloop):
    lea         rax, [rbx + rdx]
    cmp         rax, r9
    jb          ASMIE_L(faq4_slot_rst)
    sub         rax, r9
    add         rax, r10
    cmp         rax, r8
    jb          ASMIE_L(faq4_slot_rmod)
    sub         rax, r8
ASMIE_L(faq4_slot_rmod):
    add         rax, r9
ASMIE_L(faq4_slot_rst):
    mov         qword ptr [rsp + 128 + rdx*8], rax
    inc         rdx
    cmp         rdx, rcx
    jb          ASMIE_L(faq4_slot_rloop)

    /* ======== Phase 1: Exact FP32 q x Q4_0 K (4 tokens simultaneously) ======== */
ASMIE_L(faq4_k_start):
    mov         r8, qword ptr [r13 + ASMIE_OFF_ATTN_K_CACHE]
    mov         r9, qword ptr [rsp + 432]
    vmovdqa     xmm14, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vmovdqa     xmm15, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    xor         rbx, rbx

    cmp         rcx, 4
    jb          ASMIE_L(faq4_k1_chk)

    cmp         qword ptr [rsp + 464], 0
    jnz         ASMIE_L(faq4_k4)
    mov         rax, qword ptr [rsp + 400]
    imul        rax, r9
    add         rax, r8
    mov         qword ptr [rsp + 472], rax

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_k4):
    cmp         qword ptr [rsp + 464], 0
    jnz         ASMIE_L(faq4_k4_ring_ptrs)
    mov         r10, qword ptr [rsp + 472]
    lea         r11, [r10 + r9]
    lea         r14, [r11 + r9]
    lea         r15, [r14 + r9]
    lea         rax, [r15 + r9]
    mov         qword ptr [rsp + 472], rax
    prefetcht0  [r15 + r9*4]
    prefetcht0  [r15 + r9*4 + 64]
    jmp         ASMIE_L(faq4_k4_body)
ASMIE_L(faq4_k4_ring_ptrs):
    mov         r10, qword ptr [rsp + 128 + rbx*8 +  0]
    imul        r10, r9
    add         r10, r8
    mov         r11, qword ptr [rsp + 128 + rbx*8 +  8]
    imul        r11, r9
    add         r11, r8
    mov         r14, qword ptr [rsp + 128 + rbx*8 + 16]
    imul        r14, r9
    add         r14, r8
    mov         r15, qword ptr [rsp + 128 + rbx*8 + 24]
    imul        r15, r9
    add         r15, r8
ASMIE_L(faq4_k4_body):
    vxorps      ymm12, ymm12, ymm12         /* running 8-wide acc tok 0 */
    vxorps      ymm13, ymm13, ymm13         /* running 8-wide acc tok 1 */
    vxorps      ymm14, ymm14, ymm14         /* running 8-wide acc tok 2 */
    vxorps      ymm15, ymm15, ymm15         /* running 8-wide acc tok 3 */
    mov         rbp, rsi                    /* q ptr */
    mov         r12, qword ptr [rsp + 416]  /* nblk_k */

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_k4_blk):
    vmovups     ymm8,  ymmword ptr [rbp +  0]
    vmovups     ymm9,  ymmword ptr [rbp + 32]
    vmovups     ymm10, ymmword ptr [rbp + 64]
    vmovups     ymm11, ymmword ptr [rbp + 96]

    /* Token 0 -> ymm0 */
    vmovdqu     xmm4, xmmword ptr [r10 + 2]
    vpsrlw      xmm5, xmm4, 4
    vpand       xmm4, xmm4, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vpand       xmm5, xmm5, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vpsubb      xmm4, xmm4, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    vpsubb      xmm5, xmm5, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    vpmovsxbd   ymm0, xmm4
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymm8
    vpsrldq     xmm4, xmm4, 8
    vpmovsxbd   ymm6, xmm4
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm0, ymm6, ymm9
    vpmovsxbd   ymm6, xmm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm0, ymm6, ymm10
    vpsrldq     xmm5, xmm5, 8
    vpmovsxbd   ymm6, xmm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm0, ymm6, ymm11
    movzx       eax, word ptr [r10]
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm12, ymm0, ymm6

    /* Token 1 -> ymm1 */
    vmovdqu     xmm4, xmmword ptr [r11 + 2]
    vpsrlw      xmm5, xmm4, 4
    vpand       xmm4, xmm4, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vpand       xmm5, xmm5, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vpsubb      xmm4, xmm4, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    vpsubb      xmm5, xmm5, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    vpmovsxbd   ymm1, xmm4
    vcvtdq2ps   ymm1, ymm1
    vmulps      ymm1, ymm1, ymm8
    vpsrldq     xmm4, xmm4, 8
    vpmovsxbd   ymm6, xmm4
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm1, ymm6, ymm9
    vpmovsxbd   ymm6, xmm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm1, ymm6, ymm10
    vpsrldq     xmm5, xmm5, 8
    vpmovsxbd   ymm6, xmm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm1, ymm6, ymm11
    movzx       eax, word ptr [r11]
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm13, ymm1, ymm6

    /* Token 2 -> ymm2 */
    vmovdqu     xmm4, xmmword ptr [r14 + 2]
    vpsrlw      xmm5, xmm4, 4
    vpand       xmm4, xmm4, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vpand       xmm5, xmm5, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vpsubb      xmm4, xmm4, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    vpsubb      xmm5, xmm5, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    vpmovsxbd   ymm2, xmm4
    vcvtdq2ps   ymm2, ymm2
    vmulps      ymm2, ymm2, ymm8
    vpsrldq     xmm4, xmm4, 8
    vpmovsxbd   ymm6, xmm4
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm2, ymm6, ymm9
    vpmovsxbd   ymm6, xmm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm2, ymm6, ymm10
    vpsrldq     xmm5, xmm5, 8
    vpmovsxbd   ymm6, xmm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm2, ymm6, ymm11
    movzx       eax, word ptr [r14]
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm14, ymm2, ymm6

    /* Token 3 -> ymm3 */
    vmovdqu     xmm4, xmmword ptr [r15 + 2]
    vpsrlw      xmm5, xmm4, 4
    vpand       xmm4, xmm4, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vpand       xmm5, xmm5, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vpsubb      xmm4, xmm4, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    vpsubb      xmm5, xmm5, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    vpmovsxbd   ymm3, xmm4
    vcvtdq2ps   ymm3, ymm3
    vmulps      ymm3, ymm3, ymm8
    vpsrldq     xmm4, xmm4, 8
    vpmovsxbd   ymm6, xmm4
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm3, ymm6, ymm9
    vpmovsxbd   ymm6, xmm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm3, ymm6, ymm10
    vpsrldq     xmm5, xmm5, 8
    vpmovsxbd   ymm6, xmm5
    vcvtdq2ps   ymm6, ymm6
    vfmadd231ps ymm3, ymm6, ymm11
    movzx       eax, word ptr [r15]
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm15, ymm3, ymm6

    add         r10, ASMIE_SIZEOF_BLOCK_Q4_0
    add         r11, ASMIE_SIZEOF_BLOCK_Q4_0
    add         r14, ASMIE_SIZEOF_BLOCK_Q4_0
    add         r15, ASMIE_SIZEOF_BLOCK_Q4_0
    add         rbp, 128
    dec         r12
    jnz         ASMIE_L(faq4_k4_blk)

    vhaddps     ymm12, ymm12, ymm13
    vhaddps     ymm14, ymm14, ymm15
    vhaddps     ymm12, ymm12, ymm14
    vextractf128 xmm1, ymm12, 1
    vaddps      xmm12, xmm12, xmm1

    vbroadcastss xmm7, dword ptr [r13 + ASMIE_OFF_ATTN_SCALE]
    vmulps      xmm12, xmm12, xmm7
    vmovups     xmmword ptr [rsp + rbx*4], xmm12
    add         rbx, 4
    lea         rax, [rbx + 4]
    cmp         rax, rcx
    jbe         ASMIE_L(faq4_k4)
    vmovdqa     xmm14, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vmovdqa     xmm15, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]

ASMIE_L(faq4_k1_chk):
    cmp         rbx, rcx
    jae         ASMIE_L(faq4_softmax)

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_k1):
    mov         r10, qword ptr [rsp + 128 + rbx*8]
    imul        r10, r9
    add         r10, r8
    vxorps      xmm12, xmm12, xmm12
    mov         rbp, rsi
    mov         r12, qword ptr [rsp + 416]
ASMIE_L(faq4_k1_blk):
    vmovdqu     xmm4, xmmword ptr [r10 + 2]
    vpsrlw      xmm5, xmm4, 4
    vpand       xmm4, xmm4, xmm14
    vpand       xmm5, xmm5, xmm14
    vpsubb      xmm4, xmm4, xmm15
    vpsubb      xmm5, xmm5, xmm15
    vpmovsxbd   ymm0, xmm4
    vcvtdq2ps   ymm0, ymm0
    vmulps      ymm0, ymm0, ymmword ptr [rbp +  0]
    vpsrldq     xmm4, xmm4, 8
    vpmovsxbd   ymm1, xmm4
    vcvtdq2ps   ymm1, ymm1
    vfmadd231ps ymm0, ymm1, ymmword ptr [rbp + 32]
    vpmovsxbd   ymm2, xmm5
    vcvtdq2ps   ymm2, ymm2
    vfmadd231ps ymm0, ymm2, ymmword ptr [rbp + 64]
    vpsrldq     xmm5, xmm5, 8
    vpmovsxbd   ymm3, xmm5
    vcvtdq2ps   ymm3, ymm3
    vfmadd231ps ymm0, ymm3, ymmword ptr [rbp + 96]

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    movzx       eax, word ptr [r10]
    vmovd       xmm4, eax
    vcvtph2ps   xmm4, xmm4
    vfmadd231ss xmm12, xmm0, xmm4
    add         r10, ASMIE_SIZEOF_BLOCK_Q4_0
    add         rbp, 128
    dec         r12
    jnz         ASMIE_L(faq4_k1_blk)
    vmulss      xmm12, xmm12, dword ptr [r13 + ASMIE_OFF_ATTN_SCALE]
    vmovss      dword ptr [rsp + rbx*4], xmm12
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(faq4_k1)

    /* ======== Phase 2: Optional Softcap + Online Softmax ======== */
ASMIE_L(faq4_softmax):
    vmovss      xmm0, dword ptr [r13 + ASMIE_OFF_ATTN_SOFTCAP]
    vxorps      xmm1, xmm1, xmm1
    vucomiss    xmm0, xmm1
    jbe         ASMIE_L(faq4_sm_max)

    vmovss      xmm1, dword ptr [rip + ASMIE_L(v5_exp_one)]
    vdivss      xmm1, xmm1, xmm0
    vbroadcastss ymm10, xmm0
    vbroadcastss ymm11, xmm1
    vmovaps     ymm12, ymmword ptr [rip + ASMIE_L(v5_two)]
    vmovaps     ymm13, ymmword ptr [rip + ASMIE_L(v5_exp_one)]
    xor         rax, rax
ASMIE_L(faq4_sc_loop):
    vmovups     ymm2, ymmword ptr [rsp + rax*4]
    vmulps      ymm2, ymm2, ymm11
    vmulps      ymm2, ymm2, ymm12
    V5_EXPF_YMM ymm3, ymm2, ymm4, ymm5
    vaddps      ymm3, ymm3, ymm13
    vdivps      ymm4, ymm12, ymm3
    vsubps      ymm4, ymm13, ymm4
    vmulps      ymm4, ymm4, ymm10
    vmovups     ymmword ptr [rsp + rax*4], ymm4
    add         rax, 8
    cmp         rax, rcx
    jb          ASMIE_L(faq4_sc_loop)

ASMIE_L(faq4_sm_max):
    vmovss      xmm0, dword ptr [rsp + 0]
    mov         rax, 1
    cmp         rax, rcx
    jae         ASMIE_L(faq4_sm_update)
ASMIE_L(faq4_sm_mloop):
    vmaxss      xmm0, xmm0, dword ptr [rsp + rax*4]
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(faq4_sm_mloop)

ASMIE_L(faq4_sm_update):
    vmovss      xmm1, dword ptr [rsp + 384]
    vmaxss      xmm2, xmm1, xmm0
    vmovss      dword ptr [rsp + 384], xmm2

    vsubss      xmm3, xmm1, xmm2
    V5_EXPF_XMM xmm4, xmm3, xmm5, xmm6
    vmovss      dword ptr [rsp + 392], xmm4

    vbroadcastss ymm10, xmm2
    vxorps      ymm11, ymm11, ymm11
    xor         rax, rax
    mov         rdx, rcx
    and         rdx, -8
    test        rdx, rdx
    jz          ASMIE_L(faq4_sm_et_chk)
ASMIE_L(faq4_sm_e8):
    vmovups     ymm2, ymmword ptr [rsp + rax*4]
    vsubps      ymm2, ymm2, ymm10
    V5_EXPF_YMM ymm3, ymm2, ymm5, ymm6
    vmovups     ymmword ptr [rsp + rax*4], ymm3
    vaddps      ymm11, ymm11, ymm3
    add         rax, 8
    cmp         rax, rdx
    jb          ASMIE_L(faq4_sm_e8)
ASMIE_L(faq4_sm_et_chk):
    vextractf128 xmm5, ymm11, 1
    vaddps      xmm11, xmm11, xmm5
    vhaddps     xmm11, xmm11, xmm11
    vhaddps     xmm11, xmm11, xmm11
    cmp         rax, rcx
    jae         ASMIE_L(faq4_sm_ldone)
ASMIE_L(faq4_sm_e1):
    vmovss      xmm2, dword ptr [rsp + rax*4]
    vsubss      xmm2, xmm2, xmm10
    V5_EXPF_XMM xmm3, xmm2, xmm5, xmm6
    vmovss      dword ptr [rsp + rax*4], xmm3
    vaddss      xmm11, xmm11, xmm3
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(faq4_sm_e1)

ASMIE_L(faq4_sm_ldone):
    vmovss      xmm4, dword ptr [rsp + 392]
    vmovss      xmm5, dword ptr [rsp + 388]
    vfmadd213ss xmm4, xmm5, xmm11
    vmovss      dword ptr [rsp + 388], xmm4

    /* ======== Phase 3: V-Accumulation (64-float register-resident strips!) ======== */
    mov         r8,  qword ptr [r13 + ASMIE_OFF_ATTN_V_CACHE]
    mov         r9,  qword ptr [rsp + 432]
    mov         r12, qword ptr [rsp + 424]
    vmovdqa     xmm14, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vmovdqa     xmm15, xmmword ptr [rip + ASMIE_L(v5_eight_u8)]
    xor         rbp, rbp

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_v_strip64):
    lea         rax, [rbp + 2]
    cmp         rax, r12
    ja          ASMIE_L(faq4_v_strip32)

    vbroadcastss ymm13, dword ptr [rsp + 392] /* alpha */
    mov         rdx, rbp
    shl         rdx, 7
    vmulps      ymm0, ymm13, ymmword ptr [rdi + rdx +   0]
    vmulps      ymm1, ymm13, ymmword ptr [rdi + rdx +  32]
    vmulps      ymm2, ymm13, ymmword ptr [rdi + rdx +  64]
    vmulps      ymm3, ymm13, ymmword ptr [rdi + rdx +  96]
    vmulps      ymm4, ymm13, ymmword ptr [rdi + rdx + 128]
    vmulps      ymm5, ymm13, ymmword ptr [rdi + rdx + 160]
    vmulps      ymm6, ymm13, ymmword ptr [rdi + rdx + 192]
    vmulps      ymm7, ymm13, ymmword ptr [rdi + rdx + 224]

    imul        r14, rbp, ASMIE_SIZEOF_BLOCK_Q4_0
    add         r14, r8
    xor         rbx, rbx
    cmp         qword ptr [rsp + 464], 0
    jnz         ASMIE_L(faq4_v64_tok)
    mov         r10, qword ptr [rsp + 400]
    imul        r10, r9
    add         r10, r14

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_v64_lin):
    prefetcht0  [r10 + r9*4]
    vbroadcastss xmm13, dword ptr [rsp + rbx*4]
    movzx       eax, word ptr [r10]
    vmovd       xmm12, eax
    movzx       eax, word ptr [r10 + 18]
    vpinsrw     xmm12, xmm12, eax, 1
    vcvtph2ps   xmm12, xmm12
    vmulps      xmm12, xmm12, xmm13
    vpshufd     xmm13, xmm12, 0x55
    vbroadcastss ymm12, xmm12
    vbroadcastss ymm13, xmm13

    vmovdqu     xmm8, xmmword ptr [r10 + 2]
    vpsrlw      xmm9, xmm8, 4
    vpand       xmm8, xmm8, xmm14
    vpand       xmm9, xmm9, xmm14
    vpsubb      xmm8, xmm8, xmm15
    vpsubb      xmm9, xmm9, xmm15
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm0, ymm10, ymm12
    vpsrldq     xmm8, xmm8, 8
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm1, ymm10, ymm12
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm2, ymm10, ymm12
    vpsrldq     xmm9, xmm9, 8
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm3, ymm10, ymm12

    vmovdqu     xmm8, xmmword ptr [r10 + 20]
    vpsrlw      xmm9, xmm8, 4
    vpand       xmm8, xmm8, xmm14
    vpand       xmm9, xmm9, xmm14
    vpsubb      xmm8, xmm8, xmm15
    vpsubb      xmm9, xmm9, xmm15
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm4, ymm10, ymm13
    vpsrldq     xmm8, xmm8, 8
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm5, ymm10, ymm13
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm6, ymm10, ymm13
    vpsrldq     xmm9, xmm9, 8
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm7, ymm10, ymm13

    add         r10, r9
    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(faq4_v64_lin)
    jmp         ASMIE_L(faq4_v64_store)

ASMIE_ALIGN_LOOP
ASMIE_L(faq4_v64_tok):
    mov         r10, qword ptr [rsp + 128 + rbx*8]
    imul        r10, r9
    add         r10, r14

    vbroadcastss xmm13, dword ptr [rsp + rbx*4]
    movzx       eax, word ptr [r10]
    vmovd       xmm12, eax
    movzx       eax, word ptr [r10 + 18]
    vpinsrw     xmm12, xmm12, eax, 1
    vcvtph2ps   xmm12, xmm12
    vmulps      xmm12, xmm12, xmm13
    vpshufd     xmm13, xmm12, 0x55
    vbroadcastss ymm12, xmm12
    vbroadcastss ymm13, xmm13

    vmovdqu     xmm8, xmmword ptr [r10 + 2]
    vpsrlw      xmm9, xmm8, 4
    vpand       xmm8, xmm8, xmm14
    vpand       xmm9, xmm9, xmm14
    vpsubb      xmm8, xmm8, xmm15
    vpsubb      xmm9, xmm9, xmm15
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm0, ymm10, ymm12
    vpsrldq     xmm8, xmm8, 8
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm1, ymm10, ymm12
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm2, ymm10, ymm12
    vpsrldq     xmm9, xmm9, 8
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm3, ymm10, ymm12

    vmovdqu     xmm8, xmmword ptr [r10 + 20]
    vpsrlw      xmm9, xmm8, 4
    vpand       xmm8, xmm8, xmm14
    vpand       xmm9, xmm9, xmm14
    vpsubb      xmm8, xmm8, xmm15
    vpsubb      xmm9, xmm9, xmm15
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm4, ymm10, ymm13
    vpsrldq     xmm8, xmm8, 8
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm5, ymm10, ymm13
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm6, ymm10, ymm13
    vpsrldq     xmm9, xmm9, 8
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm7, ymm10, ymm13

    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(faq4_v64_tok)

ASMIE_L(faq4_v64_store):

    vmovups     ymmword ptr [rdi + rdx +   0], ymm0
    vmovups     ymmword ptr [rdi + rdx +  32], ymm1
    vmovups     ymmword ptr [rdi + rdx +  64], ymm2
    vmovups     ymmword ptr [rdi + rdx +  96], ymm3
    vmovups     ymmword ptr [rdi + rdx + 128], ymm4
    vmovups     ymmword ptr [rdi + rdx + 160], ymm5
    vmovups     ymmword ptr [rdi + rdx + 192], ymm6
    vmovups     ymmword ptr [rdi + rdx + 224], ymm7

    add         rbp, 2
    jmp         ASMIE_L(faq4_v_strip64)

ASMIE_L(faq4_v_strip32):
    cmp         rbp, r12
    jae         ASMIE_L(faq4_tile_next)

    vbroadcastss ymm13, dword ptr [rsp + 392]
    mov         rdx, rbp
    shl         rdx, 7
    vmulps      ymm0, ymm13, ymmword ptr [rdi + rdx +  0]
    vmulps      ymm1, ymm13, ymmword ptr [rdi + rdx + 32]
    vmulps      ymm2, ymm13, ymmword ptr [rdi + rdx + 64]
    vmulps      ymm3, ymm13, ymmword ptr [rdi + rdx + 96]

    imul        r14, rbp, ASMIE_SIZEOF_BLOCK_Q4_0
    add         r14, r8
    xor         rbx, rbx
ASMIE_L(faq4_v32_tok):
    mov         r10, qword ptr [rsp + 128 + rbx*8]
    imul        r10, r9
    add         r10, r14
    movzx       eax, word ptr [r10]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vmulss      xmm12, xmm12, dword ptr [rsp + rbx*4]
    vbroadcastss ymm12, xmm12

    vmovdqu     xmm8, xmmword ptr [r10 + 2]
    vpsrlw      xmm9, xmm8, 4
    vpand       xmm8, xmm8, xmm14
    vpand       xmm9, xmm9, xmm14
    vpsubb      xmm8, xmm8, xmm15
    vpsubb      xmm9, xmm9, xmm15
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm0, ymm10, ymm12
    vpsrldq     xmm8, xmm8, 8
    vpmovsxbd   ymm10, xmm8
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm1, ymm10, ymm12
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm2, ymm10, ymm12
    vpsrldq     xmm9, xmm9, 8
    vpmovsxbd   ymm10, xmm9
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm3, ymm10, ymm12

    inc         rbx
    cmp         rbx, rcx
    jb          ASMIE_L(faq4_v32_tok)

    vmovups     ymmword ptr [rdi + rdx +  0], ymm0
    vmovups     ymmword ptr [rdi + rdx + 32], ymm1
    vmovups     ymmword ptr [rdi + rdx + 64], ymm2
    vmovups     ymmword ptr [rdi + rdx + 96], ymm3

ASMIE_L(faq4_tile_next):
    mov         rax, qword ptr [rsp + 400]
    add         rax, 32
    mov         qword ptr [rsp + 400], rax
    cmp         rax, qword ptr [rsp + 408]
    jb          ASMIE_L(faq4_tile)

    vmovss      xmm0, dword ptr [rsp + 388]
    vxorps      xmm1, xmm1, xmm1
    vucomiss    xmm0, xmm1
    jbe         ASMIE_L(faq4_done)
    vmovss      xmm1, dword ptr [rip + ASMIE_L(v5_exp_one)]
    vdivss      xmm0, xmm1, xmm0
    vbroadcastss ymm0, xmm0
    xor         rax, rax
    mov         rcx, qword ptr [rsp + 440]
    shl         rcx, 2
ASMIE_L(faq4_norm):
    vmulps      ymm1, ymm0, ymmword ptr [rdi + rax]
    vmovups     ymmword ptr [rdi + rax], ymm1
    add         rax, 32
    cmp         rax, rcx
    jb          ASMIE_L(faq4_norm)
    jmp         ASMIE_L(faq4_done)

ASMIE_L(faq4_zero_out):
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_V_HEAD_DIM]
    test        eax, eax
    jnz         ASMIE_L(faq4_zo2)
    mov         eax, dword ptr [r13 + ASMIE_OFF_ATTN_HEAD_DIM]
ASMIE_L(faq4_zo2):
    test        eax, eax
    jz          ASMIE_L(faq4_done)
    shl         rax, 2
    xor         rcx, rcx
    vxorps      xmm0, xmm0, xmm0
ASMIE_L(faq4_zol):
    vmovss      dword ptr [rdi + rcx], xmm0
    add         rcx, 4
    cmp         rcx, rax
    jb          ASMIE_L(faq4_zol)

ASMIE_L(faq4_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 512
ASMIE_FUNC_END asmie_flash_attn_q4_0_head_f32_avx2

/* ============================================================================
 * 13. void asmie_turboquant_dot_3bit_simd_avx2(float *out, const float *q_rot,
 *                                              const uint8_t *k_packed, uint32_t d)
 *     1-insn vpermps 8-centroid Lloyd-Max lookup + vpsrlvd shift, 4x unrolled
 *     (32 coords/iter) with strictly ASan-safe final 3-byte loads!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_turboquant_dot_3bit_simd_avx2
    ASMIE_X64_PROLOGUE 4, 1, 5, 1, 0        /* rbx; xmm0..xmm10 */

    test        rdi, rdi
    jz          ASMIE_L(tq3_exit)
    mov         ecx, ecx                    /* zero-extend uint32_t d */
    test        ecx, ecx
    jz          ASMIE_L(tq3_ret0)
    test        rsi, rsi
    jz          ASMIE_L(tq3_ret0)
    test        rdx, rdx
    jz          ASMIE_L(tq3_ret0)

    movzx       eax, word ptr [rdx]         /* norm_f16 */
    vmovd       xmm10, eax
    vcvtph2ps   xmm10, xmm10                /* norm_eff */
    vmovd       eax, xmm10
    mov         r8d, eax
    and         r8d, 0x7F800000
    cmp         r8d, 0x7F800000             /* Inf or NaN -> 0 */
    je          ASMIE_L(tq3_ret0)
    vxorps      xmm0, xmm0, xmm0
    vucomiss    xmm10, xmm0
    jbe         ASMIE_L(tq3_ret0)           /* <= 0 -> 0 */

    /* sigma = norm_eff / sqrtf((float)d) */
    vcvtsi2ss   xmm1, xmm1, rcx
    vsqrtss     xmm1, xmm1, xmm1
    vdivss      xmm10, xmm10, xmm1          /* xmm10 = sigma */

    vmovaps     ymm8, ymmword ptr [rip + ASMIE_L(v5_tq3_centroids)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(v5_tq3_shifts)]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    lea         r10, [rdx + 2]              /* bits = k_packed + 2 */
    xor         r8, r8                      /* i = 0 */

    /* Fast 32-element unroll while i + 40 <= d (guarantees all 4x 32-bit loads are strictly in-bounds!) */
    mov         r9, rcx
    cmp         r9, 40
    jb          ASMIE_L(tq3_8_chk)
    sub         r9, 40

ASMIE_ALIGN_LOOP
ASMIE_L(tq3_32):
    vpbroadcastd ymm4, dword ptr [r10 + 0]
    vpbroadcastd ymm5, dword ptr [r10 + 3]
    vpbroadcastd ymm6, dword ptr [r10 + 6]
    vpbroadcastd ymm7, dword ptr [r10 + 9]
    vpsrlvd     ymm4, ymm4, ymm9
    vpsrlvd     ymm5, ymm5, ymm9
    vpsrlvd     ymm6, ymm6, ymm9
    vpsrlvd     ymm7, ymm7, ymm9
    vpermps     ymm4, ymm4, ymm8
    vpermps     ymm5, ymm5, ymm8
    vpermps     ymm6, ymm6, ymm8
    vpermps     ymm7, ymm7, ymm8
    vfmadd231ps ymm0, ymm4, ymmword ptr [rsi + r8*4 +  0]
    vfmadd231ps ymm1, ymm5, ymmword ptr [rsi + r8*4 + 32]
    vfmadd231ps ymm2, ymm6, ymmword ptr [rsi + r8*4 + 64]
    vfmadd231ps ymm3, ymm7, ymmword ptr [rsi + r8*4 + 96]
    add         r10, 12
    add         r8, 32
    cmp         r8, r9
    jbe         ASMIE_L(tq3_32)

    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2

ASMIE_L(tq3_8_chk):
    /* Safe 8-element groups using exact 3-byte loads (never reads past end!) */
    lea         rax, [r8 + 8]
    cmp         rax, rcx
    ja          ASMIE_L(tq3_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(tq3_8):
    movzx       eax, word ptr [r10 + 0]
    movzx       ebx, byte ptr [r10 + 2]
    shl         ebx, 16
    or          eax, ebx
    vmovd       xmm4, eax
    vpbroadcastd ymm4, xmm4
    vpsrlvd     ymm4, ymm4, ymm9
    vpermps     ymm4, ymm4, ymm8
    vfmadd231ps ymm0, ymm4, ymmword ptr [rsi + r8*4]
    add         r10, 3
    add         r8, 8
    lea         rax, [r8 + 8]
    cmp         rax, rcx
    jbe         ASMIE_L(tq3_8)

ASMIE_L(tq3_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    /* Scalar bit-exact tail for d % 8 != 0 */
    cmp         r8, rcx
    jae         ASMIE_L(tq3_scale)
    lea         r10, [rdx + 2]
    lea         r11, [rip + ASMIE_L(v5_tq3_centroids)]
ASMIE_L(tq3_tail):
    lea         rax, [r8 + r8*2]            /* bit_pos = i * 3 */
    mov         rbx, rax
    shr         rbx, 3                      /* byte_idx */
    and         eax, 7                      /* bit_off */
    movzx       r9d, byte ptr [r10 + rbx]
    push        rcx
    mov         ecx, eax
    shr         r9d, cl
    cmp         eax, 5
    jbe         ASMIE_L(tq3_t_nohi)
    mov         ecx, 8
    sub         ecx, eax
    movzx       eax, byte ptr [r10 + rbx + 1]
    shl         eax, cl
    or          r9d, eax
ASMIE_L(tq3_t_nohi):
    pop         rcx
    and         r9d, 7
    vmovss      xmm4, dword ptr [rsi + r8*4]
    vfmadd231ss xmm0, xmm4, dword ptr [r11 + r9*4]
    inc         r8
    cmp         r8, rcx
    jb          ASMIE_L(tq3_tail)

ASMIE_L(tq3_scale):
    vmulss      xmm0, xmm0, xmm10
    vmovss      dword ptr [rdi], xmm0
    jmp         ASMIE_L(tq3_exit)

ASMIE_L(tq3_ret0):
    vxorps      xmm0, xmm0, xmm0
    vmovss      dword ptr [rdi], xmm0

ASMIE_L(tq3_exit):
    ASMIE_X64_EPILOGUE 1, 5, 1, 0
ASMIE_FUNC_END asmie_turboquant_dot_3bit_simd_avx2

/* ============================================================================
 * 14. void asmie_turboquant_dot_qjl_1bit_avx2(float *out, const float *q_s,
 *                                             const uint8_t *z_bits, uint32_t d)
 *     Exact LSB-first 1-bit QJL sign projection (b==1 -> +q_s[i], b==0 -> -q_s[i]).
 *     Returns raw unscaled sum in *out. 32 floats/iter branchless sign-XOR!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_turboquant_dot_qjl_1bit_avx2
    ASMIE_X64_PROLOGUE 4, 0, 5, 1, 0        /* xmm0..xmm10 */

    test        rdi, rdi
    jz          ASMIE_L(qjl_exit)
    mov         ecx, ecx
    test        ecx, ecx
    jz          ASMIE_L(qjl_ret0)
    test        rsi, rsi
    jz          ASMIE_L(qjl_ret0)
    test        rdx, rdx
    jz          ASMIE_L(qjl_ret0)

    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(v5_bit_0_7)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(v5_signbit)]
    vpxor       ymm10, ymm10, ymm10

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         r8, r8                      /* i = 0 */
    mov         r9, rcx
    and         r9, -32
    test        r9, r9
    jz          ASMIE_L(qjl_8_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(qjl_32):
    mov         r10, r8
    shr         r10, 3

    movzx       eax, byte ptr [rdx + r10 + 0]
    vmovd       xmm4, eax
    vpbroadcastd ymm4, xmm4
    vpand       ymm4, ymm4, ymm8
    vpcmpeqd    ymm4, ymm4, ymm10           /* 0xFFFFFFFF where bit==0 (negate!) */
    vpand       ymm4, ymm4, ymm9
    vxorps      ymm4, ymm4, ymmword ptr [rsi + r8*4 +  0]
    vaddps      ymm0, ymm0, ymm4

    movzx       eax, byte ptr [rdx + r10 + 1]
    vmovd       xmm5, eax
    vpbroadcastd ymm5, xmm5
    vpand       ymm5, ymm5, ymm8
    vpcmpeqd    ymm5, ymm5, ymm10
    vpand       ymm5, ymm5, ymm9
    vxorps      ymm5, ymm5, ymmword ptr [rsi + r8*4 + 32]
    vaddps      ymm1, ymm1, ymm5

    movzx       eax, byte ptr [rdx + r10 + 2]
    vmovd       xmm6, eax
    vpbroadcastd ymm6, xmm6
    vpand       ymm6, ymm6, ymm8
    vpcmpeqd    ymm6, ymm6, ymm10
    vpand       ymm6, ymm6, ymm9
    vxorps      ymm6, ymm6, ymmword ptr [rsi + r8*4 + 64]
    vaddps      ymm2, ymm2, ymm6

    movzx       eax, byte ptr [rdx + r10 + 3]
    vmovd       xmm7, eax
    vpbroadcastd ymm7, xmm7
    vpand       ymm7, ymm7, ymm8
    vpcmpeqd    ymm7, ymm7, ymm10
    vpand       ymm7, ymm7, ymm9
    vxorps      ymm7, ymm7, ymmword ptr [rsi + r8*4 + 96]
    vaddps      ymm3, ymm3, ymm7

    add         r8, 32
    cmp         r8, r9
    jb          ASMIE_L(qjl_32)

    vaddps      ymm0, ymm0, ymm1
    vaddps      ymm2, ymm2, ymm3
    vaddps      ymm0, ymm0, ymm2

ASMIE_L(qjl_8_chk):
    mov         r9, rcx
    and         r9, -8
    cmp         r8, r9
    jae         ASMIE_L(qjl_hsum)
ASMIE_L(qjl_8):
    mov         r10, r8
    shr         r10, 3
    movzx       eax, byte ptr [rdx + r10]
    vmovd       xmm4, eax
    vpbroadcastd ymm4, xmm4
    vpand       ymm4, ymm4, ymm8
    vpcmpeqd    ymm4, ymm4, ymm10
    vpand       ymm4, ymm4, ymm9
    vxorps      ymm4, ymm4, ymmword ptr [rsi + r8*4]
    vaddps      ymm0, ymm0, ymm4
    add         r8, 8
    cmp         r8, r9
    jb          ASMIE_L(qjl_8)

ASMIE_L(qjl_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    cmp         r8, rcx
    jae         ASMIE_L(qjl_store)
ASMIE_L(qjl_tail):
    mov         r10, r8
    shr         r10, 3
    movzx       eax, byte ptr [rdx + r10]
    mov         r11d, r8d
    and         r11d, 7
    bt          eax, r11d
    vmovss      xmm4, dword ptr [rsi + r8*4]
    jc          ASMIE_L(qjl_t_add)
    vxorps      xmm4, xmm4, xmm9
ASMIE_L(qjl_t_add):
    vaddss      xmm0, xmm0, xmm4
    inc         r8
    cmp         r8, rcx
    jb          ASMIE_L(qjl_tail)

ASMIE_L(qjl_store):
    vmovss      dword ptr [rdi], xmm0
    jmp         ASMIE_L(qjl_exit)

ASMIE_L(qjl_ret0):
    vxorps      xmm0, xmm0, xmm0
    vmovss      dword ptr [rdi], xmm0

ASMIE_L(qjl_exit):
    ASMIE_X64_EPILOGUE 0, 5, 1, 0
ASMIE_FUNC_END asmie_turboquant_dot_qjl_1bit_avx2

/* ============================================================================
 * 15. void asmie_apply_token_mask_f32_avx2(float *logits, const uint64_t *bitset,
 *                                          uint32_t vocab_size)
 *     64-bit word fast-skip (all-1s -> 0 writes!), fast-fill (all-0s -> 8x -inf),
 *     and branchless vpsllvd sign-bit -> vblendvps (2 insns per 8 floats!) for
 *     mixed words. < 10 us on 151K vocab!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_apply_token_mask_f32_avx2
    ASMIE_X64_PROLOGUE 3, 0, 6, 1, 0        /* xmm0..xmm11 */

    test        rdi, rdi
    jz          ASMIE_L(atm_done)
    test        rsi, rsi
    jz          ASMIE_L(atm_done)
    mov         edx, edx
    test        edx, edx
    jz          ASMIE_L(atm_done)

    vmovaps     ymm7,  ymmword ptr [rip + ASMIE_L(v5_neg_inf)]
    vmovdqa     ymm8,  ymmword ptr [rip + ASMIE_L(v5_mask_sh0)]
    vmovdqa     ymm9,  ymmword ptr [rip + ASMIE_L(v5_mask_sh1)]
    vmovdqa     ymm10, ymmword ptr [rip + ASMIE_L(v5_mask_sh2)]
    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(v5_mask_sh3)]

    mov         rcx, rdx
    shr         rcx, 6                      /* full 64-token words */
    xor         r8, r8
    test        rcx, rcx
    jz          ASMIE_L(atm_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(atm_w64):
    mov         rax, qword ptr [rsi + r8*8]
    cmp         rax, -1
    je          ASMIE_L(atm_next_w)         /* All 64 allowed -> zero writes! */
    test        rax, rax
    jnz         ASMIE_L(atm_mixed)          /* Mixed 64-bit word -> branchless blend */
    /* Fall-through fast-fill for all-0 words (80-99% of JSON/regex grammar masks!) */
    vmovups     ymmword ptr [rdi +   0], ymm7
    vmovups     ymmword ptr [rdi +  32], ymm7
    vmovups     ymmword ptr [rdi +  64], ymm7
    vmovups     ymmword ptr [rdi +  96], ymm7
    vmovups     ymmword ptr [rdi + 128], ymm7
    vmovups     ymmword ptr [rdi + 160], ymm7
    vmovups     ymmword ptr [rdi + 192], ymm7
    vmovups     ymmword ptr [rdi + 224], ymm7
    add         rdi, 256
    inc         r8
    cmp         r8, rcx
    jb          ASMIE_L(atm_w64)
    jmp         ASMIE_L(atm_tail_chk)

ASMIE_L(atm_mixed):
    /* Mixed 64-bit word: branchless vpsllvd sign-bit -> vblendvps (zero inner loop!) */
    vpbroadcastd ymm0, dword ptr [rsi + r8*8 + 0]
    vpsllvd     ymm1, ymm0, ymm8            /* bits  0.. 7 -> bit 31 */
    vpsllvd     ymm2, ymm0, ymm9            /* bits  8..15 -> bit 31 */
    vpsllvd     ymm3, ymm0, ymm10           /* bits 16..23 -> bit 31 */
    vpsllvd     ymm4, ymm0, ymm11           /* bits 24..31 -> bit 31 */
    vblendvps   ymm1, ymm7, ymmword ptr [rdi +   0], ymm1
    vblendvps   ymm2, ymm7, ymmword ptr [rdi +  32], ymm2
    vblendvps   ymm3, ymm7, ymmword ptr [rdi +  64], ymm3
    vblendvps   ymm4, ymm7, ymmword ptr [rdi +  96], ymm4
    vmovups     ymmword ptr [rdi +   0], ymm1
    vmovups     ymmword ptr [rdi +  32], ymm2
    vmovups     ymmword ptr [rdi +  64], ymm3
    vmovups     ymmword ptr [rdi +  96], ymm4

    vpbroadcastd ymm0, dword ptr [rsi + r8*8 + 4]
    vpsllvd     ymm1, ymm0, ymm8            /* bits 32..39 -> bit 31 */
    vpsllvd     ymm2, ymm0, ymm9            /* bits 40..47 -> bit 31 */
    vpsllvd     ymm3, ymm0, ymm10           /* bits 48..55 -> bit 31 */
    vpsllvd     ymm4, ymm0, ymm11           /* bits 56..63 -> bit 31 */
    vblendvps   ymm1, ymm7, ymmword ptr [rdi + 128], ymm1
    vblendvps   ymm2, ymm7, ymmword ptr [rdi + 160], ymm2
    vblendvps   ymm3, ymm7, ymmword ptr [rdi + 192], ymm3
    vblendvps   ymm4, ymm7, ymmword ptr [rdi + 224], ymm4
    vmovups     ymmword ptr [rdi + 128], ymm1
    vmovups     ymmword ptr [rdi + 160], ymm2
    vmovups     ymmword ptr [rdi + 192], ymm3
    vmovups     ymmword ptr [rdi + 224], ymm4

ASMIE_L(atm_next_w):
    add         rdi, 256
    inc         r8
    cmp         r8, rcx
    jb          ASMIE_L(atm_w64)

ASMIE_L(atm_tail_chk):
    and         edx, 63
    jz          ASMIE_L(atm_done)
    mov         rax, qword ptr [rsi + r8*8]
    xor         r9d, r9d
ASMIE_L(atm_tail):
    bt          rax, r9
    jc          ASMIE_L(atm_t_keep)
    vmovss      dword ptr [rdi + r9*4], xmm7
ASMIE_L(atm_t_keep):
    inc         r9
    cmp         r9d, edx
    jb          ASMIE_L(atm_tail)

ASMIE_L(atm_done):
    ASMIE_X64_EPILOGUE 0, 6, 1, 0
ASMIE_FUNC_END asmie_apply_token_mask_f32_avx2

/* ============================================================================
 * 16. int32_t asmie_argmax_f32_avx2(const float *x, uint32_t n)
 *     NaN-safe, lowest-index tie-break greedy argmax matching asmie_sampler_greedy
 *     bit-for-bit! 32 floats/iter via quiet ordered vcmpps(0x11 LT_OQ) skip!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_argmax_f32_avx2
    ASMIE_X64_PROLOGUE 2, 0, 0, 1, 0        /* xmm0..xmm5 only -> 0 Win64 saves! */

    xor         eax, eax                    /* default return 0 */
    test        rdi, rdi
    jz          ASMIE_L(amx_done)
    mov         esi, esi                    /* zero-extend uint32_t n */
    test        esi, esi
    jz          ASMIE_L(amx_done)

    /* Step 1: find first non-NaN element */
    xor         rcx, rcx
ASMIE_L(amx_find_valid):
    vmovss      xmm0, dword ptr [rdi + rcx*4]
    vucomiss    xmm0, xmm0
    jnp         ASMIE_L(amx_have_first)
    inc         rcx
    cmp         rcx, rsi
    jb          ASMIE_L(amx_find_valid)
    xor         eax, eax                    /* all NaN -> return 0 */
    jmp         ASMIE_L(amx_done)

ASMIE_L(amx_have_first):
    mov         eax, ecx                    /* best_idx = first valid */
    inc         rcx                         /* scan starts at first_valid + 1 */
    vbroadcastss ymm0, xmm0                 /* ymm0 = [best_val x 8] */

    /* Step 2: 32-float/iter AVX2 scan with cold update branch (taken O(ln N) times!) */
    lea         r8, [rcx + 32]
    cmp         r8, rsi
    ja          ASMIE_L(amx_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(amx_32):
    vcmpps      ymm1, ymm0, ymmword ptr [rdi + rcx*4 +  0], 0x11 /* LT_OQ */
    vcmpps      ymm2, ymm0, ymmword ptr [rdi + rcx*4 + 32], 0x11
    vcmpps      ymm3, ymm0, ymmword ptr [rdi + rcx*4 + 64], 0x11
    vcmpps      ymm4, ymm0, ymmword ptr [rdi + rcx*4 + 96], 0x11
    vorps       ymm1, ymm1, ymm2
    vorps       ymm3, ymm3, ymm4
    vorps       ymm1, ymm1, ymm3
    vmovmskps   edx, ymm1
    test        edx, edx
    jnz         ASMIE_L(amx_update_32)
    add         rcx, 32
    lea         r8, [rcx + 32]
    cmp         r8, rsi
    jbe         ASMIE_L(amx_32)
    jmp         ASMIE_L(amx_tail_chk)

ASMIE_L(amx_update_32):
    /* Scan all 32 floats in exact ascending index order for lowest-index tie-break */
    lea         r9, [rcx + 32]
ASMIE_L(amx_u32_loop):
    vmovss      xmm5, dword ptr [rdi + rcx*4]
    vucomiss    xmm5, xmm0
    jbe         ASMIE_L(amx_u32_next)       /* NaN sets PF=ZF=CF=1 -> jbe skips NaN! */
    vmovss      xmm0, xmm0, xmm5
    mov         eax, ecx
ASMIE_L(amx_u32_next):
    inc         rcx
    cmp         rcx, r9
    jb          ASMIE_L(amx_u32_loop)
    vbroadcastss ymm0, xmm0
    lea         r8, [rcx + 32]
    cmp         r8, rsi
    jbe         ASMIE_L(amx_32)

ASMIE_L(amx_tail_chk):
    cmp         rcx, rsi
    jae         ASMIE_L(amx_done)
ASMIE_L(amx_tail):
    vmovss      xmm5, dword ptr [rdi + rcx*4]
    vucomiss    xmm5, xmm0
    jbe         ASMIE_L(amx_t_next)
    vmovss      xmm0, xmm0, xmm5
    mov         eax, ecx
ASMIE_L(amx_t_next):
    inc         rcx
    cmp         rcx, rsi
    jb          ASMIE_L(amx_tail)

ASMIE_L(amx_done):
    ASMIE_X64_EPILOGUE 0, 0, 1, 0
ASMIE_FUNC_END asmie_argmax_f32_avx2

/* ============================================================================
 * Shared Helpers for Tiled Quantized GEMMs (#17..#20):
 *   - Store (or accumulate if flags & ASMIE_GEMM_FLAG_ACCUM) mr floats
 *     from ymm15 into C[m0 + t][ni] via c_ptrs[0..mr-1] at [rsp + 64].
 * ============================================================================ */
.macro V5_STORE_MR_COL mr, ni_reg, flags_mem, lbl
    /* Store ymm15[0..mr-1] to C[t][ni] using [rsp + 64 + t*8] */
    vmovups     ymmword ptr [rsp + 128], ymm15
    test        dword ptr \flags_mem, 1
    jnz         ASMIE_L(\lbl\()_acc)
    .if \mr >= 1
        mov     rax, qword ptr [rsp +  64]
        vmovss  xmm0, dword ptr [rsp + 128]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 2
        mov     rax, qword ptr [rsp +  72]
        vmovss  xmm0, dword ptr [rsp + 132]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 3
        mov     rax, qword ptr [rsp +  80]
        vmovss  xmm0, dword ptr [rsp + 136]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 4
        mov     rax, qword ptr [rsp +  88]
        vmovss  xmm0, dword ptr [rsp + 140]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 5
        mov     rax, qword ptr [rsp +  96]
        vmovss  xmm0, dword ptr [rsp + 144]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 6
        mov     rax, qword ptr [rsp + 104]
        vmovss  xmm0, dword ptr [rsp + 148]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 7
        mov     rax, qword ptr [rsp + 112]
        vmovss  xmm0, dword ptr [rsp + 152]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 8
        mov     rax, qword ptr [rsp + 120]
        vmovss  xmm0, dword ptr [rsp + 156]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    jmp         ASMIE_L(\lbl\()_sdone)
ASMIE_L(\lbl\()_acc):
    .if \mr >= 1
        mov     rax, qword ptr [rsp +  64]
        vmovss  xmm0, dword ptr [rax + \ni_reg*4]
        vaddss  xmm0, xmm0, dword ptr [rsp + 128]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 2
        mov     rax, qword ptr [rsp +  72]
        vmovss  xmm0, dword ptr [rax + \ni_reg*4]
        vaddss  xmm0, xmm0, dword ptr [rsp + 132]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 3
        mov     rax, qword ptr [rsp +  80]
        vmovss  xmm0, dword ptr [rax + \ni_reg*4]
        vaddss  xmm0, xmm0, dword ptr [rsp + 136]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 4
        mov     rax, qword ptr [rsp +  88]
        vmovss  xmm0, dword ptr [rax + \ni_reg*4]
        vaddss  xmm0, xmm0, dword ptr [rsp + 140]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 5
        mov     rax, qword ptr [rsp +  96]
        vmovss  xmm0, dword ptr [rax + \ni_reg*4]
        vaddss  xmm0, xmm0, dword ptr [rsp + 144]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 6
        mov     rax, qword ptr [rsp + 104]
        vmovss  xmm0, dword ptr [rax + \ni_reg*4]
        vaddss  xmm0, xmm0, dword ptr [rsp + 148]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 7
        mov     rax, qword ptr [rsp + 112]
        vmovss  xmm0, dword ptr [rax + \ni_reg*4]
        vaddss  xmm0, xmm0, dword ptr [rsp + 152]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
    .if \mr >= 8
        mov     rax, qword ptr [rsp + 120]
        vmovss  xmm0, dword ptr [rax + \ni_reg*4]
        vaddss  xmm0, xmm0, dword ptr [rsp + 156]
        vmovss  dword ptr [rax + \ni_reg*4], xmm0
    .endif
ASMIE_L(\lbl\()_sdone):
.endm

/* ============================================================================
 * 17. void asmie_gemm_tiled_q4_k_q8_k_avx2(float *c, const void *a_q8k,
 *                                          const void *b_q4k,
 *                                          const asmie_gemm_params_t *p)
 *     Register-tiled Q4_K x Q8_K prefill GEMM with zero M<8 cliff (mr=8,5,4,2,1):
 *       - Unpacks B.scales[12] & B.qs[128] ONCE across mr tokens!
 *       - Uses vpmaddwd(pair_i16, broadcast_i16(sc)) -> zero vpmulld!
 *       - Computes sum_min via 1-insn vpmaddwd(m_dup16, a.bsums[16])!
 * ============================================================================ */
.macro V5_Q4K_CHUNK_TOKENS mr, x_off
    .if \mr >= 1
        mov         r10, qword ptr [rsp +  0]
        vpmaddubsw  ymm12, ymm8,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) +  0]
        vpmaddwd    ymm12, ymm12, ymm10
        vpaddd      ymm0,  ymm0,  ymm12
        vpmaddubsw  ymm13, ymm9,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) + 32]
        vpmaddwd    ymm13, ymm13, ymm11
        vpaddd      ymm0,  ymm0,  ymm13
    .endif
    .if \mr >= 2
        mov         r10, qword ptr [rsp +  8]
        vpmaddubsw  ymm12, ymm8,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) +  0]
        vpmaddwd    ymm12, ymm12, ymm10
        vpaddd      ymm1,  ymm1,  ymm12
        vpmaddubsw  ymm13, ymm9,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) + 32]
        vpmaddwd    ymm13, ymm13, ymm11
        vpaddd      ymm1,  ymm1,  ymm13
    .endif
    .if \mr >= 3
        mov         r10, qword ptr [rsp + 16]
        vpmaddubsw  ymm12, ymm8,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) +  0]
        vpmaddwd    ymm12, ymm12, ymm10
        vpaddd      ymm2,  ymm2,  ymm12
        vpmaddubsw  ymm13, ymm9,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) + 32]
        vpmaddwd    ymm13, ymm13, ymm11
        vpaddd      ymm2,  ymm2,  ymm13
    .endif
    .if \mr >= 4
        mov         r10, qword ptr [rsp + 24]
        vpmaddubsw  ymm12, ymm8,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) +  0]
        vpmaddwd    ymm12, ymm12, ymm10
        vpaddd      ymm3,  ymm3,  ymm12
        vpmaddubsw  ymm13, ymm9,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) + 32]
        vpmaddwd    ymm13, ymm13, ymm11
        vpaddd      ymm3,  ymm3,  ymm13
    .endif
    .if \mr >= 5
        mov         r10, qword ptr [rsp + 32]
        vpmaddubsw  ymm12, ymm8,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) +  0]
        vpmaddwd    ymm12, ymm12, ymm10
        vpaddd      ymm4,  ymm4,  ymm12
        vpmaddubsw  ymm13, ymm9,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) + 32]
        vpmaddwd    ymm13, ymm13, ymm11
        vpaddd      ymm4,  ymm4,  ymm13
    .endif
    .if \mr >= 6
        mov         r10, qword ptr [rsp + 40]
        vpmaddubsw  ymm12, ymm8,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) +  0]
        vpmaddwd    ymm12, ymm12, ymm10
        vpaddd      ymm5,  ymm5,  ymm12
        vpmaddubsw  ymm13, ymm9,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) + 32]
        vpmaddwd    ymm13, ymm13, ymm11
        vpaddd      ymm5,  ymm5,  ymm13
    .endif
    .if \mr >= 7
        mov         r10, qword ptr [rsp + 48]
        vpmaddubsw  ymm12, ymm8,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) +  0]
        vpmaddwd    ymm12, ymm12, ymm10
        vpaddd      ymm6,  ymm6,  ymm12
        vpmaddubsw  ymm13, ymm9,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) + 32]
        vpmaddwd    ymm13, ymm13, ymm11
        vpaddd      ymm6,  ymm6,  ymm13
    .endif
    .if \mr >= 8
        mov         r10, qword ptr [rsp + 56]
        vpmaddubsw  ymm12, ymm8,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) +  0]
        vpmaddwd    ymm12, ymm12, ymm10
        vpaddd      ymm7,  ymm7,  ymm12
        vpmaddubsw  ymm13, ymm9,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off) + 32]
        vpmaddwd    ymm13, ymm13, ymm11
        vpaddd      ymm7,  ymm7,  ymm13
    .endif
.endm

.macro V5_Q4K_GEMM_PANEL mr, lbl
    /* Fill a_ptrs[0..mr-1] at [rsp+0] and c_ptrs[0..mr-1] at [rsp+64] */
    mov         rax, qword ptr [rsp + 224]  /* a_cur */
    mov         rbx, qword ptr [rsp + 232]  /* c_cur */
    mov         r10, qword ptr [rsp + 184]  /* lda */
    mov         r11, qword ptr [rsp + 200]  /* ldc */
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov     qword ptr [rsp + (\idx)*8],      rax
        mov     qword ptr [rsp + 64 + (\idx)*8], rbx
        add     rax, r10
        add     rbx, r11
      .endif
    .endr
    mov         qword ptr [rsp + 224], rax
    mov         qword ptr [rsp + 232], rbx

    xor         r14, r14                    /* ni = 0 */
    mov         r15, qword ptr [rsp + 168]  /* n_total */
    mov         r12, qword ptr [rsp + 216]  /* b_row = b_base */

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_ncol):
    vxorps      ymm15, ymm15, ymm15         /* acc_f32[0..mr-1] */
    mov         r11, r12                    /* b_blk = b_row */
    xor         rbp, rbp                    /* a_off = 0 */
    mov         r13, qword ptr [rsp + 176]  /* blk counter = nblk */

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_kblk):
    /* Unpack 12B scales -> [rsp+240]: sc[0..7], [rsp+248]: m[0..7] ONCE! */
    mov         eax, dword ptr [r11 + ASMIE_OFF_Q4_K_SCALES + 0]
    mov         ebx, dword ptr [r11 + ASMIE_OFF_Q4_K_SCALES + 4]
    mov         ecx, dword ptr [r11 + ASMIE_OFF_Q4_K_SCALES + 8]
    mov         edx, eax
    and         edx, 0x3F3F3F3F
    mov         dword ptr [rsp + 240], edx
    shr         eax, 2
    and         eax, 0x30303030
    mov         edx, ecx
    and         edx, 0x0F0F0F0F
    or          eax, edx
    mov         dword ptr [rsp + 244], eax

    mov         edx, ebx
    and         edx, 0x3F3F3F3F
    mov         dword ptr [rsp + 248], edx
    shr         ebx, 2
    and         ebx, 0x30303030
    shr         ecx, 4
    and         ecx, 0x0F0F0F0F
    or          ebx, ecx
    mov         dword ptr [rsp + 252], ebx

    /* Zero per-token int32 sumi accumulators */
    vpxor       ymm0, ymm0, ymm0
    .if \mr >= 2
        vpxor   ymm1, ymm1, ymm1
    .endif
    .if \mr >= 3
        vpxor   ymm2, ymm2, ymm2
    .endif
    .if \mr >= 4
        vpxor   ymm3, ymm3, ymm3
    .endif
    .if \mr >= 5
        vpxor   ymm4, ymm4, ymm4
    .endif
    .if \mr >= 6
        vpxor   ymm5, ymm5, ymm5
    .endif
    .if \mr >= 7
        vpxor   ymm6, ymm6, ymm6
    .endif
    .if \mr >= 8
        vpxor   ymm7, ymm7, ymm7
    .endif

    /* Process 4 chunks of 64 weights (unpack B ONCE across all mr tokens!) */
    .irp ch, 0, 1, 2, 3
        vmovdqu     ymm12, ymmword ptr [r11 + ASMIE_OFF_Q4_K_QS + (\ch)*32]
        vpand       ymm8,  ymm12, ymm14
        vpsrlw      ymm9,  ymm12, 4
        vpand       ymm9,  ymm9,  ymm14
        movzx       eax, byte ptr [rsp + 240 + (\ch)*2 + 0]
        vmovd       xmm10, eax
        vpbroadcastw ymm10, xmm10
        movzx       eax, byte ptr [rsp + 240 + (\ch)*2 + 1]
        vmovd       xmm11, eax
        vpbroadcastw ymm11, xmm11
        V5_Q4K_CHUNK_TOKENS \mr, (\ch)*64
    .endr

    /* Collapse sumi[0..mr-1] -> ymm8 (f32) */
    .if \mr == 8
        V5_HSUM_I32_4 xmm8, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        V5_HSUM_I32_4 xmm9, ymm4, xmm4, ymm5, ymm6, ymm7, xmm12
        vinserti128 ymm8, ymm8, xmm9, 1
        vcvtdq2ps   ymm8, ymm8
    .elseif \mr == 5
        V5_HSUM_I32_4 xmm8, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        V5_HSUM_I32_1 xmm9, ymm4, xmm4, xmm12
        vinserti128 ymm8, ymm8, xmm9, 1
        vcvtdq2ps   ymm8, ymm8
    .elseif \mr == 4
        V5_HSUM_I32_4 xmm8, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        vcvtdq2ps   xmm8, xmm8
    .elseif \mr == 2
        V5_HSUM_I32_1 xmm8, ymm0, xmm0, xmm12
        V5_HSUM_I32_1 xmm9, ymm1, xmm1, xmm12
        vpunpckldq  xmm8, xmm8, xmm9
        vcvtdq2ps   xmm8, xmm8
    .else
        V5_HSUM_I32_1 xmm8, ymm0, xmm0, xmm12
        vcvtdq2ps   xmm8, xmm8
    .endif

    /* Build m_dup16 [m0,m0,m1,m1,...,m7,m7] in ymm10 ONCE -> 1-insn vpmaddwd per token! */
    vmovq       xmm10, qword ptr [rsp + 248]
    vpmovzxbw   xmm10, xmm10
    vpunpcklwd  xmm11, xmm10, xmm10
    vpunpckhwd  xmm10, xmm10, xmm10
    vinserti128 ymm10, ymm11, xmm10, 1

    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov     r10, qword ptr [rsp + (\idx)*8]
        vpmaddwd ymm\idx, ymm10, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_BSUMS]
      .endif
    .endr

    /* Collapse sum_min[0..mr-1] -> ymm9 (f32) */
    .if \mr == 8
        V5_HSUM_I32_4 xmm9,  ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        V5_HSUM_I32_4 xmm12, ymm4, xmm4, ymm5, ymm6, ymm7, xmm13
        vinserti128 ymm9, ymm9, xmm12, 1
        vcvtdq2ps   ymm9, ymm9
    .elseif \mr == 5
        V5_HSUM_I32_4 xmm9,  ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        V5_HSUM_I32_1 xmm12, ymm4, xmm4, xmm13
        vinserti128 ymm9, ymm9, xmm12, 1
        vcvtdq2ps   ymm9, ymm9
    .elseif \mr == 4
        V5_HSUM_I32_4 xmm9, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        vcvtdq2ps   xmm9, xmm9
    .elseif \mr == 2
        V5_HSUM_I32_1 xmm9,  ymm0, xmm0, xmm12
        V5_HSUM_I32_1 xmm12, ymm1, xmm1, xmm13
        vpunpckldq  xmm9, xmm9, xmm12
        vcvtdq2ps   xmm9, xmm9
    .else
        V5_HSUM_I32_1 xmm9, ymm0, xmm0, xmm12
        vcvtdq2ps   xmm9, xmm9
    .endif

    /* Broadcast B.d -> ymm10, B.dmin -> ymm11 */
    mov         eax, dword ptr [r11 + ASMIE_OFF_Q4_K_D]
    vmovd       xmm10, eax
    vcvtph2ps   xmm10, xmm10
    vpshufd     xmm11, xmm10, 0x55
    vbroadcastss ymm10, xmm10
    vbroadcastss ymm11, xmm11

    /* Gather a_t.d (float) into ymm12 */
    .if \mr >= 1
        mov     r10, qword ptr [rsp +  0]
        vmovss  xmm12, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D]
    .endif
    .if \mr >= 2
        mov     r10, qword ptr [rsp +  8]
        vinsertps xmm12, xmm12, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x10
    .endif
    .if \mr >= 3
        mov     r10, qword ptr [rsp + 16]
        vinsertps xmm12, xmm12, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x20
    .endif
    .if \mr >= 4
        mov     r10, qword ptr [rsp + 24]
        vinsertps xmm12, xmm12, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x30
    .endif
    .if \mr >= 5
        mov     r10, qword ptr [rsp + 32]
        vmovss  xmm13, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D]
    .endif
    .if \mr >= 6
        mov     r10, qword ptr [rsp + 40]
        vinsertps xmm13, xmm13, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x10
    .endif
    .if \mr >= 7
        mov     r10, qword ptr [rsp + 48]
        vinsertps xmm13, xmm13, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x20
    .endif
    .if \mr >= 8
        mov     r10, qword ptr [rsp + 56]
        vinsertps xmm13, xmm13, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x30
    .endif
    .if \mr >= 5
        vinsertf128 ymm12, ymm12, xmm13, 1
    .endif

    /* acc += dx * (d * sumi - dmin * sum_min) */
    .if \mr >= 5
        vmulps      ymm8, ymm8, ymm10
        vfnmadd231ps ymm8, ymm9, ymm11
        vfmadd231ps ymm15, ymm8, ymm12
    .else
        vmulps      xmm8, xmm8, xmm10
        vfnmadd231ps xmm8, xmm9, xmm11
        vfmadd231ps xmm15, xmm8, xmm12
    .endif

    add         r11, ASMIE_SIZEOF_BLOCK_Q4_K
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         r13
    jnz         ASMIE_L(\lbl\()_kblk)

    V5_STORE_MR_COL \mr, r14, [rsp + 208], \lbl\()_st
    add         r12, qword ptr [rsp + 192]  /* b_row += ldb_bytes */
    inc         r14
    cmp         r14, r15
    jb          ASMIE_L(\lbl\()_ncol)
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_k_q8_k_avx2
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 288     /* rbx, rbp, r12..r15; xmm0..xmm15 */

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    test        eax, eax
    jz          ASMIE_L(gq4k_done)
    mov         qword ptr [rsp + 160], rax  /* m_rem */
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    test        eax, eax
    jz          ASMIE_L(gq4k_done)
    mov         qword ptr [rsp + 168], rax  /* n_total */
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    shr         eax, 8
    test        eax, eax
    jz          ASMIE_L(gq4k_done)
    mov         qword ptr [rsp + 176], rax  /* nblk */

    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDA]
    mov         qword ptr [rsp + 184], rax
    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDB]
    mov         qword ptr [rsp + 192], rax
    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDC]
    mov         qword ptr [rsp + 200], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS]
    mov         dword ptr [rsp + 208], eax

    mov         qword ptr [rsp + 216], rdx  /* b_base */
    mov         qword ptr [rsp + 224], rsi  /* a_cur */
    mov         qword ptr [rsp + 232], rdi  /* c_cur */
    vmovdqa     ymm14, ymmword ptr [rip + ASMIE_L(v5_mask_0f)]

ASMIE_L(gq4k_m8_chk):
    cmp         qword ptr [rsp + 160], 8
    jb          ASMIE_L(gq4k_m5_chk)
    V5_Q4K_GEMM_PANEL 8, gq4k_p8
    sub         qword ptr [rsp + 160], 8
    jmp         ASMIE_L(gq4k_m8_chk)

ASMIE_L(gq4k_m5_chk):
    cmp         qword ptr [rsp + 160], 5
    jb          ASMIE_L(gq4k_m4_chk)
    V5_Q4K_GEMM_PANEL 5, gq4k_p5
    sub         qword ptr [rsp + 160], 5

ASMIE_L(gq4k_m4_chk):
    cmp         qword ptr [rsp + 160], 4
    jb          ASMIE_L(gq4k_m2_chk)
    V5_Q4K_GEMM_PANEL 4, gq4k_p4
    sub         qword ptr [rsp + 160], 4

ASMIE_L(gq4k_m2_chk):
    cmp         qword ptr [rsp + 160], 2
    jb          ASMIE_L(gq4k_m1_chk)
    V5_Q4K_GEMM_PANEL 2, gq4k_p2
    sub         qword ptr [rsp + 160], 2

ASMIE_L(gq4k_m1_chk):
    cmp         qword ptr [rsp + 160], 1
    jb          ASMIE_L(gq4k_done)
    V5_Q4K_GEMM_PANEL 1, gq4k_p1

ASMIE_L(gq4k_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 288
ASMIE_FUNC_END asmie_gemm_tiled_q4_k_q8_k_avx2

/* ============================================================================
 * 18. void asmie_gemm_tiled_q6_k_q8_k_avx2(float *c, const void *a_q8k,
 *                                          const void *b_q6k,
 *                                          const asmie_gemm_params_t *p)
 *     Register-tiled Q6_K x Q8_K prefill GEMM (mr=8,5,4,2,1):
 *       - Unpacks unsigned q_u6 in [0..63] ONCE across all mr tokens!
 *       - Multiplies by signed int8 scales via vpmaddwd(pair, sc_i16)!
 *       - Subtracts 32 * sum(sc[sb] * a.bsums[sb]) via 1-insn vpmaddwd + vpslld 5!
 * ============================================================================ */
.macro V5_Q6K_GROUP_TOKENS mr, x_off
    /* ymm8 = q_u6[0..31], ymm10 = [8x sc_lo | 8x sc_hi] (16x i16) */
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov         r10, qword ptr [rsp + (\idx)*8]
        vpmaddubsw  ymm12, ymm8,  ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_QS + (\x_off)]
        vpmaddwd    ymm12, ymm12, ymm10
        vpaddd      ymm\idx, ymm\idx, ymm12
      .endif
    .endr
.endm

.macro V5_Q6K_LOAD_SC_PAIR sc_byte_off
    vpbroadcastw xmm10, word ptr [rsp + 240 + (\sc_byte_off) + 0]
    vpbroadcastw xmm11, word ptr [rsp + 240 + (\sc_byte_off) + 2]
    vinserti128 ymm10, ymm10, xmm11, 1
.endm

.macro V5_Q6K_HALF mr, ql_off, qh_off, x_base, sc_base
    /* Load ql0, ql1, qh for this 128-weight half */
    vmovdqu     ymm9,  ymmword ptr [r11 + ASMIE_OFF_Q6_K_QL + (\ql_off) +  0]
    vmovdqu     ymm13, ymmword ptr [r11 + ASMIE_OFF_Q6_K_QH + (\qh_off)]

    /* q1 = (ql0 & 0x0F) | ((qh & 0x03) << 4) */
    vpand       ymm8,  ymm9,  ymm14
    vpand       ymm11, ymm13, ymmword ptr [rip + ASMIE_L(v5_mask_03)]
    vpsllw      ymm11, ymm11, 4
    vpor        ymm8,  ymm8,  ymm11
    V5_Q6K_LOAD_SC_PAIR (\sc_base) + 0
    V5_Q6K_GROUP_TOKENS \mr, (\x_base) + 0

    /* q3 = (ql0 >> 4) | (qh & 0x30) */
    vpsrlw      ymm8,  ymm9,  4
    vpand       ymm8,  ymm8,  ymm14
    vpand       ymm11, ymm13, ymmword ptr [rip + ASMIE_L(v5_mask_30)]
    vpor        ymm8,  ymm8,  ymm11
    V5_Q6K_LOAD_SC_PAIR (\sc_base) + 8
    V5_Q6K_GROUP_TOKENS \mr, (\x_base) + 64

    /* Load ql1 */
    vmovdqu     ymm9,  ymmword ptr [r11 + ASMIE_OFF_Q6_K_QL + (\ql_off) + 32]

    /* q2 = (ql1 & 0x0F) | ((qh & 0x0C) << 2) */
    vpand       ymm8,  ymm9,  ymm14
    vpand       ymm11, ymm13, ymmword ptr [rip + ASMIE_L(v5_mask_0c)]
    vpsllw      ymm11, ymm11, 2
    vpor        ymm8,  ymm8,  ymm11
    V5_Q6K_LOAD_SC_PAIR (\sc_base) + 4
    V5_Q6K_GROUP_TOKENS \mr, (\x_base) + 32

    /* q4 = (ql1 >> 4) | ((qh >> 2) & 0x30) */
    vpsrlw      ymm8,  ymm9,  4
    vpand       ymm8,  ymm8,  ymm14
    vpsrlw      ymm11, ymm13, 2
    vpand       ymm11, ymm11, ymmword ptr [rip + ASMIE_L(v5_mask_30)]
    vpor        ymm8,  ymm8,  ymm11
    V5_Q6K_LOAD_SC_PAIR (\sc_base) + 12
    V5_Q6K_GROUP_TOKENS \mr, (\x_base) + 96
.endm

.macro V5_Q6K_GEMM_PANEL mr, lbl
    mov         rax, qword ptr [rsp + 224]
    mov         rbx, qword ptr [rsp + 232]
    mov         r10, qword ptr [rsp + 184]
    mov         r11, qword ptr [rsp + 200]
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov     qword ptr [rsp + (\idx)*8],      rax
        mov     qword ptr [rsp + 64 + (\idx)*8], rbx
        add     rax, r10
        add     rbx, r11
      .endif
    .endr
    mov         qword ptr [rsp + 224], rax
    mov         qword ptr [rsp + 232], rbx

    xor         r14, r14
    mov         r15, qword ptr [rsp + 168]
    mov         r12, qword ptr [rsp + 216]

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_ncol):
    vxorps      ymm15, ymm15, ymm15
    mov         r11, r12
    xor         rbp, rbp
    mov         r13, qword ptr [rsp + 176]

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_kblk):
    /* Expand 16 signed int8 scales -> 16x int16 at [rsp+240..271] ONCE! */
    vpmovsxbw   ymm10, xmmword ptr [r11 + ASMIE_OFF_Q6_K_SCALES]
    vmovdqu     ymmword ptr [rsp + 240], ymm10

    vpxor       ymm0, ymm0, ymm0
    .if \mr >= 2
        vpxor   ymm1, ymm1, ymm1
    .endif
    .if \mr >= 3
        vpxor   ymm2, ymm2, ymm2
    .endif
    .if \mr >= 4
        vpxor   ymm3, ymm3, ymm3
    .endif
    .if \mr >= 5
        vpxor   ymm4, ymm4, ymm4
    .endif
    .if \mr >= 6
        vpxor   ymm5, ymm5, ymm5
    .endif
    .if \mr >= 7
        vpxor   ymm6, ymm6, ymm6
    .endif
    .if \mr >= 8
        vpxor   ymm7, ymm7, ymm7
    .endif

    V5_Q6K_HALF \mr,  0,  0,   0,  0
    V5_Q6K_HALF \mr, 64, 32, 128, 16

    /* Subtract 32 * sum(sc[sb] * a.bsums[sb]) for each token! */
    vmovdqu     ymm10, ymmword ptr [rsp + 240]
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov     r10, qword ptr [rsp + (\idx)*8]
        vpmaddwd ymm12, ymm10, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_K_BSUMS]
        vpslld  ymm12, ymm12, 5
        vpsubd  ymm\idx, ymm\idx, ymm12
      .endif
    .endr

    /* Collapse sumi[0..mr-1] -> ymm8 (f32) */
    .if \mr == 8
        V5_HSUM_I32_4 xmm8, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        V5_HSUM_I32_4 xmm9, ymm4, xmm4, ymm5, ymm6, ymm7, xmm12
        vinserti128 ymm8, ymm8, xmm9, 1
        vcvtdq2ps   ymm8, ymm8
    .elseif \mr == 5
        V5_HSUM_I32_4 xmm8, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        V5_HSUM_I32_1 xmm9, ymm4, xmm4, xmm12
        vinserti128 ymm8, ymm8, xmm9, 1
        vcvtdq2ps   ymm8, ymm8
    .elseif \mr == 4
        V5_HSUM_I32_4 xmm8, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        vcvtdq2ps   xmm8, xmm8
    .elseif \mr == 2
        V5_HSUM_I32_1 xmm8, ymm0, xmm0, xmm12
        V5_HSUM_I32_1 xmm9, ymm1, xmm1, xmm12
        vpunpckldq  xmm8, xmm8, xmm9
        vcvtdq2ps   xmm8, xmm8
    .else
        V5_HSUM_I32_1 xmm8, ymm0, xmm0, xmm12
        vcvtdq2ps   xmm8, xmm8
    .endif

    movzx       eax, word ptr [r11 + ASMIE_OFF_Q6_K_D]
    vmovd       xmm10, eax
    vcvtph2ps   xmm10, xmm10
    vbroadcastss ymm10, xmm10

    /* Gather a_t.d */
    .if \mr >= 1
        mov     r10, qword ptr [rsp +  0]
        vmovss  xmm12, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D]
    .endif
    .if \mr >= 2
        mov     r10, qword ptr [rsp +  8]
        vinsertps xmm12, xmm12, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x10
    .endif
    .if \mr >= 3
        mov     r10, qword ptr [rsp + 16]
        vinsertps xmm12, xmm12, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x20
    .endif
    .if \mr >= 4
        mov     r10, qword ptr [rsp + 24]
        vinsertps xmm12, xmm12, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x30
    .endif
    .if \mr >= 5
        mov     r10, qword ptr [rsp + 32]
        vmovss  xmm13, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D]
    .endif
    .if \mr >= 6
        mov     r10, qword ptr [rsp + 40]
        vinsertps xmm13, xmm13, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x10
    .endif
    .if \mr >= 7
        mov     r10, qword ptr [rsp + 48]
        vinsertps xmm13, xmm13, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x20
    .endif
    .if \mr >= 8
        mov     r10, qword ptr [rsp + 56]
        vinsertps xmm13, xmm13, dword ptr [r10 + rbp + ASMIE_OFF_Q8_K_D], 0x30
    .endif
    .if \mr >= 5
        vinsertf128 ymm12, ymm12, xmm13, 1
        vmulps      ymm12, ymm12, ymm10
        vfmadd231ps ymm15, ymm8,  ymm12
    .else
        vmulps      xmm12, xmm12, xmm10
        vfmadd231ps xmm15, xmm8,  xmm12
    .endif

    add         r11, ASMIE_SIZEOF_BLOCK_Q6_K
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         r13
    jnz         ASMIE_L(\lbl\()_kblk)

    V5_STORE_MR_COL \mr, r14, [rsp + 208], \lbl\()_st
    add         r12, qword ptr [rsp + 192]
    inc         r14
    cmp         r14, r15
    jb          ASMIE_L(\lbl\()_ncol)
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q6_k_q8_k_avx2
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 288     /* rbx, rbp, r12..r15; xmm0..xmm15 */

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    test        eax, eax
    jz          ASMIE_L(gq6k_done)
    mov         qword ptr [rsp + 160], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    test        eax, eax
    jz          ASMIE_L(gq6k_done)
    mov         qword ptr [rsp + 168], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    shr         eax, 8
    test        eax, eax
    jz          ASMIE_L(gq6k_done)
    mov         qword ptr [rsp + 176], rax

    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDA]
    mov         qword ptr [rsp + 184], rax
    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDB]
    mov         qword ptr [rsp + 192], rax
    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDC]
    mov         qword ptr [rsp + 200], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS]
    mov         dword ptr [rsp + 208], eax

    mov         qword ptr [rsp + 216], rdx
    mov         qword ptr [rsp + 224], rsi
    mov         qword ptr [rsp + 232], rdi
    vmovdqa     ymm14, ymmword ptr [rip + ASMIE_L(v5_mask_0f)]

ASMIE_L(gq6k_m8_chk):
    cmp         qword ptr [rsp + 160], 8
    jb          ASMIE_L(gq6k_m5_chk)
    V5_Q6K_GEMM_PANEL 8, gq6k_p8
    sub         qword ptr [rsp + 160], 8
    jmp         ASMIE_L(gq6k_m8_chk)

ASMIE_L(gq6k_m5_chk):
    cmp         qword ptr [rsp + 160], 5
    jb          ASMIE_L(gq6k_m4_chk)
    V5_Q6K_GEMM_PANEL 5, gq6k_p5
    sub         qword ptr [rsp + 160], 5

ASMIE_L(gq6k_m4_chk):
    cmp         qword ptr [rsp + 160], 4
    jb          ASMIE_L(gq6k_m2_chk)
    V5_Q6K_GEMM_PANEL 4, gq6k_p4
    sub         qword ptr [rsp + 160], 4

ASMIE_L(gq6k_m2_chk):
    cmp         qword ptr [rsp + 160], 2
    jb          ASMIE_L(gq6k_m1_chk)
    V5_Q6K_GEMM_PANEL 2, gq6k_p2
    sub         qword ptr [rsp + 160], 2

ASMIE_L(gq6k_m1_chk):
    cmp         qword ptr [rsp + 160], 1
    jb          ASMIE_L(gq6k_done)
    V5_Q6K_GEMM_PANEL 1, gq6k_p1

ASMIE_L(gq6k_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 288
ASMIE_FUNC_END asmie_gemm_tiled_q6_k_q8_k_avx2

/* ============================================================================
 * 19. void asmie_gemm_tiled_mxfp4_q8_0_avx2(float *c, const void *a_q8,
 *                                           const void *b_mxfp4,
 *                                           const asmie_gemm_params_t *p)
 *     Register-tiled integer MXFP4 x Q8_0 prefill GEMM (mr=8,5,4,2,1):
 *       - Unpacks B E2M1 nibbles -> u8(2*E2M1 + 12) ONCE across all mr tokens!
 *       - Zero-saturation vpsubw(vpmaddubsw(w+12, x), vpmaddubsw(12, x))!
 * ============================================================================ */
.macro V5_MXFP4_GEMM_PANEL mr, lbl
    mov         rax, qword ptr [rsp + 224]
    mov         rbx, qword ptr [rsp + 232]
    mov         r10, qword ptr [rsp + 184]
    mov         r11, qword ptr [rsp + 200]
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov     qword ptr [rsp + (\idx)*8],      rax
        mov     qword ptr [rsp + 64 + (\idx)*8], rbx
        add     rax, r10
        add     rbx, r11
      .endif
    .endr
    mov         qword ptr [rsp + 224], rax
    mov         qword ptr [rsp + 232], rbx

    xor         r14, r14
    mov         r15, qword ptr [rsp + 168]
    mov         r12, qword ptr [rsp + 216]

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_ncol):
    vxorps      ymm15, ymm15, ymm15
    mov         r11, r12
    xor         rbp, rbp
    mov         r13, qword ptr [rsp + 176]

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_kblk):
    /* Unpack B MXFP4 nibbles -> u8(2*E2M1 + 12) in ymm8 ONCE! */
    vmovdqu     xmm8, xmmword ptr [r11 + 1]
    vpsrlw      xmm9, xmm8, 4
    vpand       xmm8, xmm8, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vpand       xmm9, xmm9, xmmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vinserti128 ymm8, ymm8, xmm9, 1
    vpshufb     ymm8, ymm11, ymm8           /* ymm11 = v5_mxfp4_u8_p12 */

    /* Dot against mr tokens using vpsubw(vpmaddubsw(w+12,x), vpmaddubsw(12,x)) */
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov         r10, qword ptr [rsp + (\idx)*8]
        vmovdqu     ymm10, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
        vpmaddubsw  ymm\idx, ymm8,  ymm10
        vpmaddubsw  ymm12,   ymm14, ymm10   /* ymm14 = v5_twelve_u8 */
        vpsubw      ymm\idx, ymm\idx, ymm12
        vpmaddwd    ymm\idx, ymm\idx, ymm13 /* ymm13 = v5_ones_i16 */
      .endif
    .endr

    /* Collapse int32 dots -> ymm8 (f32) */
    .if \mr == 8
        V5_HSUM_I32_4 xmm8, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        V5_HSUM_I32_4 xmm9, ymm4, xmm4, ymm5, ymm6, ymm7, xmm12
        vinserti128 ymm8, ymm8, xmm9, 1
        vcvtdq2ps   ymm8, ymm8
    .elseif \mr == 5
        V5_HSUM_I32_4 xmm8, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        V5_HSUM_I32_1 xmm9, ymm4, xmm4, xmm12
        vinserti128 ymm8, ymm8, xmm9, 1
        vcvtdq2ps   ymm8, ymm8
    .elseif \mr == 4
        V5_HSUM_I32_4 xmm8, ymm0, xmm0, ymm1, ymm2, ymm3, xmm12
        vcvtdq2ps   xmm8, xmm8
    .elseif \mr == 2
        V5_HSUM_I32_1 xmm8, ymm0, xmm0, xmm12
        V5_HSUM_I32_1 xmm9, ymm1, xmm1, xmm12
        vpunpckldq  xmm8, xmm8, xmm9
        vcvtdq2ps   xmm8, xmm8
    .else
        V5_HSUM_I32_1 xmm8, ymm0, xmm0, xmm12
        vcvtdq2ps   xmm8, xmm8
    .endif

    /* Gather mr FP16 activation scales -> 1 vcvtph2ps! */
    .if \mr >= 1
        mov     r10, qword ptr [rsp +  0]
        movzx   eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vmovd   xmm10, eax
    .endif
    .if \mr >= 2
        mov     r10, qword ptr [rsp +  8]
        movzx   eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vpinsrw xmm10, xmm10, eax, 1
    .endif
    .if \mr >= 3
        mov     r10, qword ptr [rsp + 16]
        movzx   eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vpinsrw xmm10, xmm10, eax, 2
    .endif
    .if \mr >= 4
        mov     r10, qword ptr [rsp + 24]
        movzx   eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vpinsrw xmm10, xmm10, eax, 3
    .endif
    .if \mr >= 5
        mov     r10, qword ptr [rsp + 32]
        movzx   eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vpinsrw xmm10, xmm10, eax, 4
    .endif
    .if \mr >= 6
        mov     r10, qword ptr [rsp + 40]
        movzx   eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vpinsrw xmm10, xmm10, eax, 5
    .endif
    .if \mr >= 7
        mov     r10, qword ptr [rsp + 48]
        movzx   eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vpinsrw xmm10, xmm10, eax, 6
    .endif
    .if \mr >= 8
        mov     r10, qword ptr [rsp + 56]
        movzx   eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vpinsrw xmm10, xmm10, eax, 7
    .endif

    mov         rbx, qword ptr [rsp + 240]  /* v5_e8m0_half_lut */
    movzx       eax, byte ptr [r11]
    .if \mr >= 5
        vcvtph2ps    ymm10, xmm10
        vbroadcastss ymm9,  dword ptr [rbx + rax*4]
        vmulps       ymm10, ymm10, ymm9
        vfmadd231ps  ymm15, ymm8,  ymm10
    .else
        vcvtph2ps    xmm10, xmm10
        vbroadcastss xmm9,  dword ptr [rbx + rax*4]
        vmulps       xmm10, xmm10, xmm9
        vfmadd231ps  xmm15, xmm8,  xmm10
    .endif

    add         r11, 17
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(\lbl\()_kblk)

    V5_STORE_MR_COL \mr, r14, [rsp + 208], \lbl\()_st
    add         r12, qword ptr [rsp + 192]
    inc         r14
    cmp         r14, r15
    jb          ASMIE_L(\lbl\()_ncol)
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_mxfp4_q8_0_avx2
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 256     /* rbx, rbp, r12..r15; xmm0..xmm15 */

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    test        eax, eax
    jz          ASMIE_L(gmx_done)
    mov         qword ptr [rsp + 160], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    test        eax, eax
    jz          ASMIE_L(gmx_done)
    mov         qword ptr [rsp + 168], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    shr         eax, 5
    test        eax, eax
    jz          ASMIE_L(gmx_done)
    mov         qword ptr [rsp + 176], rax

    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDA]
    mov         qword ptr [rsp + 184], rax
    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDB]
    mov         qword ptr [rsp + 192], rax
    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDC]
    mov         qword ptr [rsp + 200], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS]
    mov         dword ptr [rsp + 208], eax

    mov         qword ptr [rsp + 216], rdx
    mov         qword ptr [rsp + 224], rsi
    mov         qword ptr [rsp + 232], rdi
    lea         rax, [rip + ASMIE_L(v5_e8m0_half_lut)]
    mov         qword ptr [rsp + 240], rax

    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(v5_mxfp4_u8_p12)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(v5_ones_i16)]
    vmovdqa     ymm14, ymmword ptr [rip + ASMIE_L(v5_twelve_u8)]

ASMIE_L(gmx_m8_chk):
    cmp         qword ptr [rsp + 160], 8
    jb          ASMIE_L(gmx_m5_chk)
    V5_MXFP4_GEMM_PANEL 8, gmx_p8
    sub         qword ptr [rsp + 160], 8
    jmp         ASMIE_L(gmx_m8_chk)

ASMIE_L(gmx_m5_chk):
    cmp         qword ptr [rsp + 160], 5
    jb          ASMIE_L(gmx_m4_chk)
    V5_MXFP4_GEMM_PANEL 5, gmx_p5
    sub         qword ptr [rsp + 160], 5

ASMIE_L(gmx_m4_chk):
    cmp         qword ptr [rsp + 160], 4
    jb          ASMIE_L(gmx_m2_chk)
    V5_MXFP4_GEMM_PANEL 4, gmx_p4
    sub         qword ptr [rsp + 160], 4

ASMIE_L(gmx_m2_chk):
    cmp         qword ptr [rsp + 160], 2
    jb          ASMIE_L(gmx_m1_chk)
    V5_MXFP4_GEMM_PANEL 2, gmx_p2
    sub         qword ptr [rsp + 160], 2

ASMIE_L(gmx_m1_chk):
    cmp         qword ptr [rsp + 160], 1
    jb          ASMIE_L(gmx_done)
    V5_MXFP4_GEMM_PANEL 1, gmx_p1

ASMIE_L(gmx_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 256
ASMIE_FUNC_END asmie_gemm_tiled_mxfp4_q8_0_avx2

/* ============================================================================
 * 20. void asmie_gemm_tiled_tq1_58_lut_avx2(float *c, const void *a_lut,
 *                                           const void *b_tiles,
 *                                           const asmie_gemm_params_t *p)
 *     4-token x 16-row strip T-MAC LUT prefill GEMM (with mr=2, mr=1 tails):
 *       - Loads & splits 32B b_tile.qs[g] ONCE across 4 tokens (4x weight reuse!)
 *       - Keeps all 8x i16 accumulators (4 tokens x 16 rows) in ymm0..ymm7!
 *       - Handles arbitrary N (partial <16-row final strip) & ASMIE_GEMM_FLAG_ACCUM.
 *
 *     Stack layout (384B):
 *       [rsp +   0..255]: float acc[4][16] (FP32 tile accumulators for up to 4 tokens)
 *       [rsp + 256..287]: a_ptrs[4]
 *       [rsp + 288..319]: c_ptrs[4]
 *       [rsp + 320]: m_rem
 *       [rsp + 328]: n_total
 *       [rsp + 336]: nblk (k / 128)
 *       [rsp + 344]: lda_bytes
 *       [rsp + 352]: ldb_bytes
 *       [rsp + 360]: ldc_bytes
 *       [rsp + 368]: flags
 *       [rsp + 376]: b_base
 * ============================================================================ */
.macro V5_TQ_LUT_TOK a_ptr_mem, acc_lo, acc_hi
    mov         rax, qword ptr \a_ptr_mem
    add         rax, rbp                    /* a_blk = a_row + blk*1056 */
    vmovdqu     ymm12, ymmword ptr [rax + r11 +  0]
    vmovdqu     ymm13, ymmword ptr [rax + r11 + 32]
    vpshufb     ymm12, ymm12, ymm10
    vpshufb     ymm13, ymm13, ymm11
    vpunpcklbw  ymm14, ymm12, ymm13
    vpunpckhbw  ymm15, ymm12, ymm13
    vpmaddubsw  ymm14, ymm9,  ymm14
    vpmaddubsw  ymm15, ymm9,  ymm15
    vpaddw      \acc_lo, \acc_lo, ymm14
    vpaddw      \acc_hi, \acc_hi, ymm15
.endm

.macro V5_TQ_COLLAPSE_TOK a_ptr_mem, lo_y, lo_x, hi_y, hi_x, stk_off
    mov         rax, qword ptr \a_ptr_mem
    vbroadcastss ymm14, dword ptr [rax + rbp + ASMIE_OFF_TQ1_58_LUT_D]
    vextracti128 xmm12, \lo_y, 1
    vpaddw      xmm12, \lo_x, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vmulps      ymm13, ymm10, ymm14         /* ymm10 = tile.d[0..7] */
    vmovups     ymm15, ymmword ptr [rsp + (\stk_off) +  0]
    vfmadd231ps ymm15, ymm12, ymm13
    vmovups     ymmword ptr [rsp + (\stk_off) +  0], ymm15

    vextracti128 xmm12, \hi_y, 1
    vpaddw      xmm12, \hi_x, xmm12
    vpmovsxwd   ymm12, xmm12
    vcvtdq2ps   ymm12, ymm12
    vmulps      ymm13, ymm11, ymm14         /* ymm11 = tile.d[8..15] */
    vmovups     ymm15, ymmword ptr [rsp + (\stk_off) + 32]
    vfmadd231ps ymm15, ymm12, ymm13
    vmovups     ymmword ptr [rsp + (\stk_off) + 32], ymm15
.endm

.macro V5_TQ_STORE_STRIP mr, lbl
    /* r14 = n0, rbx = nr (1..16) */
    test        dword ptr [rsp + 368], 1
    jnz         ASMIE_L(\lbl\()_acc)
    cmp         rbx, 16
    jb          ASMIE_L(\lbl\()_st_part)
    .irp idx, 0, 1, 2, 3
      .if \idx < \mr
        mov     rax, qword ptr [rsp + 288 + (\idx)*8]
        vmovups ymm0, ymmword ptr [rsp + (\idx)*64 +  0]
        vmovups ymm1, ymmword ptr [rsp + (\idx)*64 + 32]
        vmovups ymmword ptr [rax + r14*4 +  0], ymm0
        vmovups ymmword ptr [rax + r14*4 + 32], ymm1
      .endif
    .endr
    jmp         ASMIE_L(\lbl\()_sdone)
ASMIE_L(\lbl\()_st_part):
    .irp idx, 0, 1, 2, 3
      .if \idx < \mr
        mov     rax, qword ptr [rsp + 288 + (\idx)*8]
        lea     rax, [rax + r14*4]
        xor     rdx, rdx
ASMIE_L(\lbl\()_sp_\idx):
        vmovss  xmm0, dword ptr [rsp + (\idx)*64 + rdx*4]
        vmovss  dword ptr [rax + rdx*4], xmm0
        inc     rdx
        cmp     rdx, rbx
        jb      ASMIE_L(\lbl\()_sp_\idx)
      .endif
    .endr
    jmp         ASMIE_L(\lbl\()_sdone)
ASMIE_L(\lbl\()_acc):
    cmp         rbx, 16
    jb          ASMIE_L(\lbl\()_ac_part)
    .irp idx, 0, 1, 2, 3
      .if \idx < \mr
        mov     rax, qword ptr [rsp + 288 + (\idx)*8]
        vmovups ymm0, ymmword ptr [rax + r14*4 +  0]
        vmovups ymm1, ymmword ptr [rax + r14*4 + 32]
        vaddps  ymm0, ymm0, ymmword ptr [rsp + (\idx)*64 +  0]
        vaddps  ymm1, ymm1, ymmword ptr [rsp + (\idx)*64 + 32]
        vmovups ymmword ptr [rax + r14*4 +  0], ymm0
        vmovups ymmword ptr [rax + r14*4 + 32], ymm1
      .endif
    .endr
    jmp         ASMIE_L(\lbl\()_sdone)
ASMIE_L(\lbl\()_ac_part):
    .irp idx, 0, 1, 2, 3
      .if \idx < \mr
        mov     rax, qword ptr [rsp + 288 + (\idx)*8]
        lea     rax, [rax + r14*4]
        xor     rdx, rdx
ASMIE_L(\lbl\()_ap_\idx):
        vmovss  xmm0, dword ptr [rax + rdx*4]
        vaddss  xmm0, xmm0, dword ptr [rsp + (\idx)*64 + rdx*4]
        vmovss  dword ptr [rax + rdx*4], xmm0
        inc     rdx
        cmp     rdx, rbx
        jb      ASMIE_L(\lbl\()_ap_\idx)
      .endif
    .endr
ASMIE_L(\lbl\()_sdone):
.endm

.macro V5_TQ_GEMM_PANEL mr, lbl
    /* Fill a_ptrs[0..mr-1] at [rsp+256] and c_ptrs[0..mr-1] at [rsp+288]; advance rsi/rdi */
    mov         r10, qword ptr [rsp + 344]  /* lda */
    mov         r11, qword ptr [rsp + 360]  /* ldc */
    .irp idx, 0, 1, 2, 3
      .if \idx < \mr
        mov     qword ptr [rsp + 256 + (\idx)*8], rsi
        mov     qword ptr [rsp + 288 + (\idx)*8], rdi
        add     rsi, r10
        add     rdi, r11
      .endif
    .endr

    xor         r14, r14                    /* n0 = 0, 16, 32, ... */
    mov         r15, qword ptr [rsp + 328]  /* n_total */
    mov         r12, qword ptr [rsp + 376]  /* b_strip = b_base */

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_strip):
    vxorps      ymm0, ymm0, ymm0
    .irp idx, 0, 1, 2, 3
      .if \idx < \mr
        vmovups ymmword ptr [rsp + (\idx)*64 +  0], ymm0
        vmovups ymmword ptr [rsp + (\idx)*64 + 32], ymm0
      .endif
    .endr

    mov         r8,  r12                    /* b_blk = b_strip */
    xor         rbp, rbp                    /* a_off = 0 */
    mov         r13, qword ptr [rsp + 336]  /* blk counter = nblk */

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_kblk):
    vpxor       ymm0, ymm0, ymm0
    vpxor       ymm1, ymm1, ymm1
    .if \mr >= 2
        vpxor   ymm2, ymm2, ymm2
        vpxor   ymm3, ymm3, ymm3
    .endif
    .if \mr >= 4
        vpxor   ymm4, ymm4, ymm4
        vpxor   ymm5, ymm5, ymm5
        vpxor   ymm6, ymm6, ymm6
        vpxor   ymm7, ymm7, ymm7
    .endif

    xor         r10d, r10d                  /* g_w_off: 0..512 step 32 */
    xor         r11d, r11d                  /* g_l_off: 0..1024 step 64 */

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_g16):
    /* Load & split 32B b_tile.qs[g] ONCE across all mr tokens! */
    vmovdqu     ymm12, ymmword ptr [r8 + ASMIE_OFF_TQ1_58_TILE_QS + r10]
    vpand       ymm10, ymm12, ymm8          /* ymm8 = mask_0f */
    vpsrlw      ymm11, ymm12, 4
    vpand       ymm11, ymm11, ymm8

    V5_TQ_LUT_TOK [rsp + 256], ymm0, ymm1
    .if \mr >= 2
        V5_TQ_LUT_TOK [rsp + 264], ymm2, ymm3
    .endif
    .if \mr >= 4
        V5_TQ_LUT_TOK [rsp + 272], ymm4, ymm5
        V5_TQ_LUT_TOK [rsp + 280], ymm6, ymm7
    .endif

    add         r10d, 32
    add         r11d, 64
    cmp         r10d, 512
    jb          ASMIE_L(\lbl\()_g16)

    /* Collapse all mr tokens x 16 rows into FP32 stack accumulators */
    vcvtph2ps   ymm10, xmmword ptr [r8 + ASMIE_OFF_TQ1_58_TILE_D +  0]
    vcvtph2ps   ymm11, xmmword ptr [r8 + ASMIE_OFF_TQ1_58_TILE_D + 16]
    V5_TQ_COLLAPSE_TOK [rsp + 256], ymm0, xmm0, ymm1, xmm1,   0
    .if \mr >= 2
        V5_TQ_COLLAPSE_TOK [rsp + 264], ymm2, xmm2, ymm3, xmm3,  64
    .endif
    .if \mr >= 4
        V5_TQ_COLLAPSE_TOK [rsp + 272], ymm4, xmm4, ymm5, xmm5, 128
        V5_TQ_COLLAPSE_TOK [rsp + 280], ymm6, xmm6, ymm7, xmm7, 192
    .endif

    add         r8,  ASMIE_SIZEOF_TILE_TQ1_58
    add         rbp, ASMIE_SIZEOF_LUT_TQ1_58
    dec         r13
    jnz         ASMIE_L(\lbl\()_kblk)

    mov         rbx, r15
    sub         rbx, r14
    cmp         rbx, 16
    jbe         ASMIE_L(\lbl\()_nr_ok)
    mov         ebx, 16
ASMIE_L(\lbl\()_nr_ok):
    V5_TQ_STORE_STRIP \mr, \lbl\()_st

    add         r12, qword ptr [rsp + 352]  /* b_strip += ldb_bytes */
    add         r14, 16
    cmp         r14, r15
    jb          ASMIE_L(\lbl\()_strip)
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_tq1_58_lut_avx2
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 384     /* rbx, rbp, r12..r15; xmm0..xmm15 */

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    test        eax, eax
    jz          ASMIE_L(gtq_done)
    mov         qword ptr [rsp + 320], rax  /* m_rem */
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    test        eax, eax
    jz          ASMIE_L(gtq_done)
    mov         qword ptr [rsp + 328], rax  /* n_total */
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    shr         eax, 7
    test        eax, eax
    jz          ASMIE_L(gtq_done)
    mov         qword ptr [rsp + 336], rax  /* nblk = k / 128 */

    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDA]
    mov         qword ptr [rsp + 344], rax
    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDB]
    mov         qword ptr [rsp + 352], rax
    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDC]
    mov         qword ptr [rsp + 360], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS]
    mov         dword ptr [rsp + 368], eax
    mov         qword ptr [rsp + 376], rdx  /* b_base */

    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(v5_mask_0f)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(v5_ones_u8)]

ASMIE_L(gtq_m4_chk):
    cmp         qword ptr [rsp + 320], 4
    jb          ASMIE_L(gtq_m2_chk)
    V5_TQ_GEMM_PANEL 4, gtq_p4
    sub         qword ptr [rsp + 320], 4
    jmp         ASMIE_L(gtq_m4_chk)

ASMIE_L(gtq_m2_chk):
    cmp         qword ptr [rsp + 320], 2
    jb          ASMIE_L(gtq_m1_chk)
    V5_TQ_GEMM_PANEL 2, gtq_p2
    sub         qword ptr [rsp + 320], 2

ASMIE_L(gtq_m1_chk):
    cmp         qword ptr [rsp + 320], 1
    jb          ASMIE_L(gtq_done)
    V5_TQ_GEMM_PANEL 1, gtq_p1

ASMIE_L(gtq_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 384
ASMIE_FUNC_END asmie_gemm_tiled_tq1_58_lut_avx2

/* ============================================================================
 * Read-Only 32-Byte Aligned Constants & E8M0 Half-Scale LUT
 * ============================================================================ */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_32

ASMIE_L(v5_mask_0f):
    .fill 32, 1, 0x0F
ASMIE_L(v5_mask_03):
    .fill 32, 1, 0x03
ASMIE_L(v5_mask_0c):
    .fill 32, 1, 0x0C
ASMIE_L(v5_mask_30):
    .fill 32, 1, 0x30
ASMIE_L(v5_ones_u8):
    .fill 32, 1, 0x01
ASMIE_L(v5_ones_i16):
    .fill 16, 2, 1
ASMIE_L(v5_eight_u8):
    .fill 32, 1, 8
ASMIE_L(v5_twelve_u8):
    .fill 32, 1, 12
ASMIE_L(v5_mxfp4_u8_p12):
    /* 2 * E2M1 + 12 in [0..24], repeated for both 128-bit lanes */
    .byte 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0
    .byte 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0
ASMIE_L(v5_abs_mask):
    .fill 8, 4, 0x7FFFFFFF
ASMIE_L(v5_signbit):
    .fill 8, 4, 0x80000000
ASMIE_L(v5_neg_inf):
    .fill 8, 4, 0xFF800000
ASMIE_L(v5_two):
    .fill 8, 4, 0x40000000
ASMIE_L(v5_f127):
    .fill 8, 4, 0x42FE0000
ASMIE_L(v5_inv127):
    .fill 8, 4, 0x3C010204                  /* 1.0f / 127.0f = 0.0078740157f */
ASMIE_L(v5_i16_127):
    .fill 16, 2, 127
ASMIE_L(v5_i16_n127):
    .fill 16, 2, -127
ASMIE_L(v5_bit_0_7):
    .long 1, 2, 4, 8, 16, 32, 64, 128
ASMIE_L(v5_mask_sh0):
    .long 31, 30, 29, 28, 27, 26, 25, 24
ASMIE_L(v5_mask_sh1):
    .long 23, 22, 21, 20, 19, 18, 17, 16
ASMIE_L(v5_mask_sh2):
    .long 15, 14, 13, 12, 11, 10,  9,  8
ASMIE_L(v5_mask_sh3):
    .long  7,  6,  5,  4,  3,  2,  1,  0
ASMIE_L(v5_tq3_shifts):
    .long 0, 3, 6, 9, 12, 15, 18, 21
ASMIE_L(v5_tq3_centroids):
    /* Exact IEEE-754 bits for {-2.1520, -1.3440, -0.7560, -0.2451, +0.2451, +0.7560, +1.3440, +2.1520} */
    .long 0xC009BA5E, 0xBFAC0831, 0xBF418937, 0xBE7AFB7F
    .long 0x3E7AFB7F, 0x3F418937, 0x3FAC0831, 0x4009BA5E

ASMIE_L(v5_exp_lo):
    .fill 8, 4, ASMIE_EXPF_LO_HEX
ASMIE_L(v5_exp_hi):
    .fill 8, 4, ASMIE_EXPF_HI_HEX
ASMIE_L(v5_exp_log2e):
    .fill 8, 4, ASMIE_EXPF_LOG2E_HEX
ASMIE_L(v5_exp_magic):
    .fill 8, 4, ASMIE_EXPF_MAGIC_HEX
ASMIE_L(v5_exp_ln2_hi):
    .fill 8, 4, ASMIE_EXPF_LN2_HI_HEX
ASMIE_L(v5_exp_ln2_lo):
    .fill 8, 4, ASMIE_EXPF_LN2_LO_HEX
ASMIE_L(v5_exp_c6):
    .fill 8, 4, ASMIE_EXPF_C6_HEX
ASMIE_L(v5_exp_c5):
    .fill 8, 4, ASMIE_EXPF_C5_HEX
ASMIE_L(v5_exp_c4):
    .fill 8, 4, ASMIE_EXPF_C4_HEX
ASMIE_L(v5_exp_c3):
    .fill 8, 4, ASMIE_EXPF_C3_HEX
ASMIE_L(v5_exp_c2):
    .fill 8, 4, ASMIE_EXPF_C2_HEX
ASMIE_L(v5_exp_one):
    .fill 8, 4, ASMIE_EXPF_ONE_HEX
ASMIE_L(v5_exp_bias127):
    .fill 8, 4, ASMIE_EXPF_BIAS_INT

/* Exact 0.5f * asmie_e8m0_to_f32(e) for e in 0..255:
 *   e=0: 2^-128 (0x00200000), e=1: 2^-127 (0x00400000),
 *   e=2..254: (e-1) << 23,    e=255: qNaN (0x7FC00000). */
ASMIE_ALIGN_32
ASMIE_L(v5_e8m0_half_lut):
    .long 0x00200000, 0x00400000, 0x00800000, 0x01000000, 0x01800000, 0x02000000, 0x02800000, 0x03000000
    .long 0x03800000, 0x04000000, 0x04800000, 0x05000000, 0x05800000, 0x06000000, 0x06800000, 0x07000000
    .long 0x07800000, 0x08000000, 0x08800000, 0x09000000, 0x09800000, 0x0A000000, 0x0A800000, 0x0B000000
    .long 0x0B800000, 0x0C000000, 0x0C800000, 0x0D000000, 0x0D800000, 0x0E000000, 0x0E800000, 0x0F000000
    .long 0x0F800000, 0x10000000, 0x10800000, 0x11000000, 0x11800000, 0x12000000, 0x12800000, 0x13000000
    .long 0x13800000, 0x14000000, 0x14800000, 0x15000000, 0x15800000, 0x16000000, 0x16800000, 0x17000000
    .long 0x17800000, 0x18000000, 0x18800000, 0x19000000, 0x19800000, 0x1A000000, 0x1A800000, 0x1B000000
    .long 0x1B800000, 0x1C000000, 0x1C800000, 0x1D000000, 0x1D800000, 0x1E000000, 0x1E800000, 0x1F000000
    .long 0x1F800000, 0x20000000, 0x20800000, 0x21000000, 0x21800000, 0x22000000, 0x22800000, 0x23000000
    .long 0x23800000, 0x24000000, 0x24800000, 0x25000000, 0x25800000, 0x26000000, 0x26800000, 0x27000000
    .long 0x27800000, 0x28000000, 0x28800000, 0x29000000, 0x29800000, 0x2A000000, 0x2A800000, 0x2B000000
    .long 0x2B800000, 0x2C000000, 0x2C800000, 0x2D000000, 0x2D800000, 0x2E000000, 0x2E800000, 0x2F000000
    .long 0x2F800000, 0x30000000, 0x30800000, 0x31000000, 0x31800000, 0x32000000, 0x32800000, 0x33000000
    .long 0x33800000, 0x34000000, 0x34800000, 0x35000000, 0x35800000, 0x36000000, 0x36800000, 0x37000000
    .long 0x37800000, 0x38000000, 0x38800000, 0x39000000, 0x39800000, 0x3A000000, 0x3A800000, 0x3B000000
    .long 0x3B800000, 0x3C000000, 0x3C800000, 0x3D000000, 0x3D800000, 0x3E000000, 0x3E800000, 0x3F000000
    .long 0x3F800000, 0x40000000, 0x40800000, 0x41000000, 0x41800000, 0x42000000, 0x42800000, 0x43000000
    .long 0x43800000, 0x44000000, 0x44800000, 0x45000000, 0x45800000, 0x46000000, 0x46800000, 0x47000000
    .long 0x47800000, 0x48000000, 0x48800000, 0x49000000, 0x49800000, 0x4A000000, 0x4A800000, 0x4B000000
    .long 0x4B800000, 0x4C000000, 0x4C800000, 0x4D000000, 0x4D800000, 0x4E000000, 0x4E800000, 0x4F000000
    .long 0x4F800000, 0x50000000, 0x50800000, 0x51000000, 0x51800000, 0x52000000, 0x52800000, 0x53000000
    .long 0x53800000, 0x54000000, 0x54800000, 0x55000000, 0x55800000, 0x56000000, 0x56800000, 0x57000000
    .long 0x57800000, 0x58000000, 0x58800000, 0x59000000, 0x59800000, 0x5A000000, 0x5A800000, 0x5B000000
    .long 0x5B800000, 0x5C000000, 0x5C800000, 0x5D000000, 0x5D800000, 0x5E000000, 0x5E800000, 0x5F000000
    .long 0x5F800000, 0x60000000, 0x60800000, 0x61000000, 0x61800000, 0x62000000, 0x62800000, 0x63000000
    .long 0x63800000, 0x64000000, 0x64800000, 0x65000000, 0x65800000, 0x66000000, 0x66800000, 0x67000000
    .long 0x67800000, 0x68000000, 0x68800000, 0x69000000, 0x69800000, 0x6A000000, 0x6A800000, 0x6B000000
    .long 0x6B800000, 0x6C000000, 0x6C800000, 0x6D000000, 0x6D800000, 0x6E000000, 0x6E800000, 0x6F000000
    .long 0x6F800000, 0x70000000, 0x70800000, 0x71000000, 0x71800000, 0x72000000, 0x72800000, 0x73000000
    .long 0x73800000, 0x74000000, 0x74800000, 0x75000000, 0x75800000, 0x76000000, 0x76800000, 0x77000000
    .long 0x77800000, 0x78000000, 0x78800000, 0x79000000, 0x79800000, 0x7A000000, 0x7A800000, 0x7B000000
    .long 0x7B800000, 0x7C000000, 0x7C800000, 0x7D000000, 0x7D800000, 0x7E000000, 0x7E800000, 0x7FC00000

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
