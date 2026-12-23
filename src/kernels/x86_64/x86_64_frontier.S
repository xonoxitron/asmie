/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_frontier.S
 *
 * 2026 Frontier x86-64 AVX2 + FMA Microkernels (v0.4.0):
 *   1. asmie_fwht_f32_avx2           : Unscaled in-place Fast Walsh-Hadamard
 *                                      Transform (fused h=1,2,4 in-register +
 *                                      2x-unrolled 8-wide h>=8 stages, n>=8).
 *   2. asmie_vec_dot_mxfp4_f32_avx2  : OCP MX v1.0 MXFP4 (E8M0 + E2M1) dot
 *                                      using 1-cycle vpshufb int8 E2M1*2 LUT
 *                                      and branchless 256-entry E8M0*0.5 LUT!
 *   3. asmie_gemv_mxfp4_f32_avx2     : 4-row prefetched AVX2+FMA MXFP4 GEMV
 *                                      loading x ONCE per 4 weight rows!
 *   4. asmie_deltanet_step_f32_avx2  : Register-tiled 32-col Gated DeltaNet
 *                                      linear-attention step (0 malloc, 0
 *                                      pred[] scratch, 1 write/elem on S!).
 *
 * Strict SysV AMD64 & Microsoft Win64 ABI compliance, ELF CET (endbr64 +
 * IBT/SHSTK property note via asm_macros.inc), Mach-O clean, zero TEXTREL,
 * zero mutable data/bss, vzeroupper on all exits.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* ============================================================================
 * 1. void asmie_fwht_f32_avx2(float *x, uint32_t n)
 *    UNSCALED in-place Walsh-Hadamard butterflies for power-of-2 n >= 8:
 *      - Pass 0: Fused in-register stages h=1, h=2, h=4 (3 stages in 1 pass!)
 *      - Pass k: Vectorized 8-wide AVX2 butterflies for h = 8, 16, ..., n/2
 *    Caller applies symmetric Rademacher sign flips D and 1/sqrt(n) scaling.
 *    ARG1=rdi(x), ARG2D=esi(n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_fwht_f32_avx2
    ASMIE_X64_PROLOGUE 2, 0, 0, 1, 0        /* xmm0..xmm5 only; 0 GPRs */

    test        rdi, rdi
    jz          ASMIE_L(fwht_done)
    mov         esi, esi                    /* zero-extend uint32_t n */
    cmp         rsi, 8
    jb          ASMIE_L(fwht_done)

    mov         r8, rsi
    shl         r8, 2                       /* r8 = n_bytes = n * 4 */

    /* ---- Fused Pass 0: stages h=1, h=2, h=4 in registers (8 floats/iter) ---- */
    xor         rax, rax

ASMIE_ALIGN_LOOP
ASMIE_L(fwht_s124):
    vmovups     ymm0, ymmword ptr [rdi + rax]

    /* Stage h=1: (x0+x1, x0-x1, x2+x3, x2-x3 | x4+x5, x4-x5, x6+x7, x6-x7) */
    vmovsldup   ymm1, ymm0
    vmovshdup   ymm2, ymm0
    vaddsubps   ymm0, ymm1, ymm2            /* [x0-x1, x0+x1, x2-x3, x2+x3 | ...] */
    vpermilps   ymm0, ymm0, 0xB1            /* swap adjacent pairs -> [+, -, +, -] */

    /* Stage h=2: (a0+a2, a1+a3, a0-a2, a1-a3 | a4+a6, a5+a7, a4-a6, a5-a7) */
    vpermilps   ymm1, ymm0, 0x4E            /* [a2, a3, a0, a1 | a6, a7, a4, a5] */
    vaddps      ymm2, ymm0, ymm1
    vsubps      ymm3, ymm1, ymm0            /* hi half of each 128b lane = a0-a2, a1-a3 */
    vblendps    ymm0, ymm2, ymm3, 0xCC

    /* Stage h=4: (b0..b3 + b4..b7 | b0..b3 - b4..b7) */
    vperm2f128  ymm1, ymm0, ymm0, 0x01      /* [b4..b7 | b0..b3] */
    vaddps      ymm2, ymm0, ymm1
    vsubps      ymm3, ymm1, ymm0            /* hi128 = b0..b3 - b4..b7 */
    vblendps    ymm0, ymm2, ymm3, 0xF0

    vmovups     ymmword ptr [rdi + rax], ymm0
    add         rax, 32
    cmp         rax, r8
    jb          ASMIE_L(fwht_s124)

    /* ---- Outer Loop: stages h = 8, 16, 32, ... (h_bytes = 32, 64, ... < n_bytes) ---- */
    mov         r9, 32                      /* r9 = h_bytes */
    cmp         r9, r8
    jae         ASMIE_L(fwht_done)

ASMIE_ALIGN_LOOP
ASMIE_L(fwht_stage):
    lea         r10, [r9 + r9]              /* r10 = step = 2 * h_bytes */
    xor         rcx, rcx                    /* rcx = i_bytes = 0 .. n_bytes step 2*h_bytes */

    cmp         r9, 64
    jae         ASMIE_L(fwht_blk_64)

    /* Fast path for h = 8 floats (h_bytes == 32): single 32B butterfly per block */
ASMIE_ALIGN_LOOP
ASMIE_L(fwht_h8_lp):
    lea         rdx, [rdi + rcx]
    vmovups     ymm0, ymmword ptr [rdx]
    vmovups     ymm1, ymmword ptr [rdx + 32]
    vaddps      ymm2, ymm0, ymm1
    vsubps      ymm3, ymm0, ymm1
    vmovups     ymmword ptr [rdx],      ymm2
    vmovups     ymmword ptr [rdx + 32], ymm3
    add         rcx, 64
    cmp         rcx, r8
    jb          ASMIE_L(fwht_h8_lp)
    jmp         ASMIE_L(fwht_stage_next)

    /* General path for h >= 16 floats (h_bytes >= 64): 2x-unrolled 16 floats/iter! */
ASMIE_ALIGN_LOOP
ASMIE_L(fwht_blk_64):
    lea         rdx, [rdi + rcx]            /* &x[i] */
    lea         r11, [rdx + r9]             /* &x[i + h] */
    xor         rax, rax                    /* j_bytes = 0 .. h_bytes step 64 */

ASMIE_ALIGN_LOOP
ASMIE_L(fwht_j64):
    vmovups     ymm0, ymmword ptr [rdx + rax +  0]
    vmovups     ymm1, ymmword ptr [r11 + rax +  0]
    vmovups     ymm4, ymmword ptr [rdx + rax + 32]
    vmovups     ymm5, ymmword ptr [r11 + rax + 32]
    vaddps      ymm2, ymm0, ymm1
    vsubps      ymm3, ymm0, ymm1
    vmovups     ymmword ptr [rdx + rax +  0], ymm2
    vmovups     ymmword ptr [r11 + rax +  0], ymm3
    vaddps      ymm2, ymm4, ymm5
    vsubps      ymm3, ymm4, ymm5
    vmovups     ymmword ptr [rdx + rax + 32], ymm2
    vmovups     ymmword ptr [r11 + rax + 32], ymm3
    add         rax, 64
    cmp         rax, r9
    jb          ASMIE_L(fwht_j64)

    add         rcx, r10
    cmp         rcx, r8
    jb          ASMIE_L(fwht_blk_64)

ASMIE_L(fwht_stage_next):
    shl         r9, 1
    cmp         r9, r8
    jb          ASMIE_L(fwht_stage)

ASMIE_L(fwht_done):
    ASMIE_X64_EPILOGUE 0, 0, 1, 0
ASMIE_FUNC_END asmie_fwht_f32_avx2

/* ============================================================================
 * 2. float asmie_vec_dot_mxfp4_f32_avx2(const void *w_mxfp4, const float *x, size_t k)
 *    OCP MX v1.0 MXFP4 (17B/32-elem GGUF split-half blocks) x FP32 dot product:
 *      - Decodes all 32 FP4 E2M1 weights to exact int8 (2*w) in ONE vpshufb!
 *      - Branchless 256-entry LUT maps uint8_t E8M0 -> 0.5f * 2^(e - 127)
 *        (exact on e=0 subnormal 2^-128 and e=255 NaN)!
 *      - Handles arbitrary k (including k == 0 and k % 32 != 0).
 *    ARG1=rdi(w_mxfp4), ARG2=rsi(x), ARG3=rdx(k); returns float in xmm0.
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_mxfp4_f32_avx2
    ASMIE_X64_PROLOGUE 3, 0, 4, 1, 0        /* xmm0..xmm9 */

    vxorps      ymm0, ymm0, ymm0
    test        rdx, rdx
    jz          ASMIE_L(vdot_mx_done)

    lea         r10, [rip + ASMIE_L(fr_e8m0_half_lut)]
    mov         r8, rdx
    shr         r8, 5                       /* nb_full = k / 32 */
    mov         r9, rdx
    and         r9, 31                      /* rem = k % 32 */
    test        r8, r8
    jz          ASMIE_L(vdot_mx_tail_chk)

    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(fr_e2m1_x2_lut)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(fr_mask_0f)]

ASMIE_ALIGN_LOOP
ASMIE_L(vdot_mx_blk):
    vmovdqu     xmm4, xmmword ptr [rdi + ASMIE_OFF_MXFP4_QS]
    vpand       xmm5, xmm4, xmm9            /* 16 lo nibbles */
    vpsrlw      xmm4, xmm4, 4
    vpand       xmm4, xmm4, xmm9            /* 16 hi nibbles */
    vpshufb     xmm5, xmm8, xmm5            /* 16 x exact int8 (2 * e2m1) lo */
    vpshufb     xmm4, xmm8, xmm4            /* 16 x exact int8 (2 * e2m1) hi */

    vpmovsxbd   ymm1, xmm5
    vpsrldq     xmm5, xmm5, 8
    vpmovsxbd   ymm2, xmm5
    vpmovsxbd   ymm3, xmm4
    vpsrldq     xmm4, xmm4, 8
    vpmovsxbd   ymm5, xmm4

    vcvtdq2ps   ymm1, ymm1
    vcvtdq2ps   ymm2, ymm2
    vcvtdq2ps   ymm3, ymm3
    vcvtdq2ps   ymm5, ymm5

    vmulps      ymm1, ymm1, ymmword ptr [rsi +  0]
    vmulps      ymm2, ymm2, ymmword ptr [rsi + 32]
    vfmadd231ps ymm1, ymm3, ymmword ptr [rsi + 64]
    vfmadd231ps ymm2, ymm5, ymmword ptr [rsi + 96]
    vaddps      ymm1, ymm1, ymm2

    movzx       eax, byte ptr [rdi + ASMIE_OFF_MXFP4_E]
    vbroadcastss ymm6, dword ptr [r10 + rax*4]
    vfmadd231ps ymm0, ymm1, ymm6

    add         rdi, ASMIE_SIZEOF_BLOCK_MXFP4
    add         rsi, 128
    dec         r8
    jnz         ASMIE_L(vdot_mx_blk)

    /* Horizontal sum ymm0 -> xmm0[0] */
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(vdot_mx_tail_chk):
    test        r9, r9
    jz          ASMIE_L(vdot_mx_done)

    /* Scalar partial tail block for k % 32 != 0 (zero OOB reads on x!) */
    movzx       eax, byte ptr [rdi + ASMIE_OFF_MXFP4_E]
    vmovss      xmm6, dword ptr [r10 + rax*4]
    lea         r11, [rip + ASMIE_L(fr_e2m1_x2_lut)]
    vxorps      xmm1, xmm1, xmm1

    mov         r8, r9
    cmp         r8, 16
    jbe         ASMIE_L(vdot_mx_tlo_init)
    mov         r8, 16
ASMIE_L(vdot_mx_tlo_init):
    xor         rcx, rcx
ASMIE_L(vdot_mx_tlo):
    movzx       eax, byte ptr [rdi + ASMIE_OFF_MXFP4_QS + rcx]
    and         eax, 0x0F
    movsx       eax, byte ptr [r11 + rax]
    vcvtsi2ss   xmm2, xmm2, eax
    vfmadd231ss xmm1, xmm2, dword ptr [rsi + rcx*4]
    inc         rcx
    cmp         rcx, r8
    jb          ASMIE_L(vdot_mx_tlo)

    cmp         r9, 16
    jbe         ASMIE_L(vdot_mx_tscale)
    sub         r9, 16
    xor         rcx, rcx
ASMIE_L(vdot_mx_thi):
    movzx       eax, byte ptr [rdi + ASMIE_OFF_MXFP4_QS + rcx]
    shr         eax, 4
    movsx       eax, byte ptr [r11 + rax]
    vcvtsi2ss   xmm2, xmm2, eax
    vfmadd231ss xmm1, xmm2, dword ptr [rsi + rcx*4 + 64]
    inc         rcx
    cmp         rcx, r9
    jb          ASMIE_L(vdot_mx_thi)

ASMIE_L(vdot_mx_tscale):
    vfmadd231ss xmm0, xmm1, xmm6

ASMIE_L(vdot_mx_done):
    ASMIE_X64_EPILOGUE 0, 4, 1, 0
ASMIE_FUNC_END asmie_vec_dot_mxfp4_f32_avx2

/* ============================================================================
 * 3. void asmie_gemv_mxfp4_f32_avx2(float *y, const void *w_mxfp4,
 *                                   const float *x, size_t m, size_t k)
 *    4-row unrolled prefetched AVX2+FMA OCP MXFP4 GEMV:
 *      - Loads x[0..31] (ymm4..ymm7) ONCE per block across all 4 weight rows!
 *      - 1-cycle vpshufb int8 E2M1*2 decode + branchless E8M0*0.5 LUT!
 *      - Handles arbitrary m, k (row_bytes = ((k + 31) / 32) * 17).
 *    ARG1=rdi(y), ARG2=rsi(w_mxfp4), ARG3=rdx(x), ARG4=rcx(m), ARG5=r8(k)
 * ============================================================================ */
.macro _ASMIE_MXFP4_ROW row_reg, acc_ymm
    /* 2x 128-bit vpshufb eliminates vinserti128 + vextracti128 (-2 Port-5 uops, -3 cyc lat!) */
    vmovdqu     xmm10, xmmword ptr [\row_reg + rbp + ASMIE_OFF_MXFP4_QS]
    vpand       xmm11, xmm10, xmm9
    vpsrlw      xmm10, xmm10, 4
    vpand       xmm10, xmm10, xmm9
    vpshufb     xmm11, xmm8,  xmm11         /* 16 lo exact int8 (2 * e2m1) */
    vpshufb     xmm10, xmm8,  xmm10         /* 16 hi exact int8 (2 * e2m1) */

    vpmovsxbd   ymm12, xmm11
    vpsrldq     xmm11, xmm11, 8
    vpmovsxbd   ymm13, xmm11
    vpmovsxbd   ymm14, xmm10
    vpsrldq     xmm10, xmm10, 8
    vpmovsxbd   ymm15, xmm10

    vcvtdq2ps   ymm12, ymm12
    vcvtdq2ps   ymm13, ymm13
    vcvtdq2ps   ymm14, ymm14
    vcvtdq2ps   ymm15, ymm15

    vmulps      ymm12, ymm12, ymm4
    vmulps      ymm13, ymm13, ymm5
    vfmadd231ps ymm12, ymm14, ymm6
    vfmadd231ps ymm13, ymm15, ymm7
    vaddps      ymm12, ymm12, ymm13

    movzx       eax, byte ptr [\row_reg + rbp + ASMIE_OFF_MXFP4_E]
    vbroadcastss ymm13, dword ptr [r15 + rax*4]
    vfmadd231ps \acc_ymm, ymm12, ymm13
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_mxfp4_f32_avx2
    /* Local 16B: [rsp+0] = rem (k & 31), [rsp+8] = x_tail_ptr */
    ASMIE_X64_PROLOGUE 5, 6, 10, 1, 16      /* rbx,rbp,r12..r15; xmm6..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(gv_mx_done)

    mov         r12, r8
    shr         r12, 5                      /* r12 = nb_full = k / 32 */
    mov         rax, r8
    and         rax, 31
    mov         [rsp + 0], rax              /* rem = k % 32 */

    lea         rax, [r8 + 31]
    shr         rax, 5                      /* nb_total = (k + 31) / 32 */
    imul        r9, rax, ASMIE_SIZEOF_BLOCK_MXFP4 /* r9 = row_bytes */

    mov         rax, r12
    shl         rax, 7                      /* nb_full * 128 bytes */
    add         rax, rdx
    mov         [rsp + 8], rax              /* x_tail_ptr = x + nb_full * 32 */

    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(fr_e2m1_x2_lut)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(fr_mask_0f)]
    lea         r15, [rip + ASMIE_L(fr_e8m0_half_lut)]

    cmp         rcx, 4
    jb          ASMIE_L(gv_mx_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_mx_r4):
    mov         r10, rsi
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]
    lea         r14, [rbx + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rbp, rbp                    /* w byte offset (step 17) */
    mov         r13, rdx                    /* x_cur (step 128) */
    mov         r8,  r12                    /* b_rem = nb_full */
    test        r8,  r8
    jz          ASMIE_L(gv_mx_r4_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_mx_r4_blk):
    prefetcht0  [r10 + rbp + 544]
    prefetcht0  [r11 + rbp + 544]
    prefetcht0  [rbx + rbp + 544]
    prefetcht0  [r14 + rbp + 544]

    /* Load x[0..31] ONCE for all 4 weight rows! */
    vmovups     ymm4, ymmword ptr [r13 +  0]
    vmovups     ymm5, ymmword ptr [r13 + 32]
    vmovups     ymm6, ymmword ptr [r13 + 64]
    vmovups     ymm7, ymmword ptr [r13 + 96]

    _ASMIE_MXFP4_ROW r10, ymm0
    _ASMIE_MXFP4_ROW r11, ymm1
    _ASMIE_MXFP4_ROW rbx, ymm2
    _ASMIE_MXFP4_ROW r14, ymm3

    add         rbp, ASMIE_SIZEOF_BLOCK_MXFP4
    add         r13, 128
    dec         r8
    jnz         ASMIE_L(gv_mx_r4_blk)

ASMIE_L(gv_mx_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1            /* xmm0 = [y0, y1, y2, y3] */

    cmp         qword ptr [rsp + 0], 0
    jz          ASMIE_L(gv_mx_r4_st)

    /* Rare non-multiple-of-32 k tail for 4 rows (zero OOB reads on x!) */
    vmovups     xmmword ptr [rdi], xmm0
    mov         r8, [rsp + 0]               /* rem (1..31) */
    mov         r13, [rsp + 8]              /* x_tail */
    lea         rax, [r10 + rbp]
    call        ASMIE_L(gv_mx_tail_helper)
    vaddss      xmm0, xmm0, dword ptr [rdi +  0]
    vmovss      dword ptr [rdi +  0], xmm0
    lea         rax, [r11 + rbp]
    call        ASMIE_L(gv_mx_tail_helper)
    vaddss      xmm0, xmm0, dword ptr [rdi +  4]
    vmovss      dword ptr [rdi +  4], xmm0
    lea         rax, [rbx + rbp]
    call        ASMIE_L(gv_mx_tail_helper)
    vaddss      xmm0, xmm0, dword ptr [rdi +  8]
    vmovss      dword ptr [rdi +  8], xmm0
    lea         rax, [r14 + rbp]
    call        ASMIE_L(gv_mx_tail_helper)
    vaddss      xmm0, xmm0, dword ptr [rdi + 12]
    vmovss      dword ptr [rdi + 12], xmm0
    jmp         ASMIE_L(gv_mx_r4_next)

ASMIE_L(gv_mx_r4_st):
    vmovups     xmmword ptr [rdi], xmm0

ASMIE_L(gv_mx_r4_next):
    add         rdi, 16
    lea         rsi, [r14 + r9]
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(gv_mx_r4)

ASMIE_L(gv_mx_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(gv_mx_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_mx_r1):
    vxorps      ymm0, ymm0, ymm0
    xor         rbp, rbp
    mov         r13, rdx
    mov         r8,  r12
    test        r8,  r8
    jz          ASMIE_L(gv_mx_r1_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(gv_mx_r1_blk):
    vmovups     ymm4, ymmword ptr [r13 +  0]
    vmovups     ymm5, ymmword ptr [r13 + 32]
    vmovups     ymm6, ymmword ptr [r13 + 64]
    vmovups     ymm7, ymmword ptr [r13 + 96]
    _ASMIE_MXFP4_ROW rsi, ymm0
    add         rbp, ASMIE_SIZEOF_BLOCK_MXFP4
    add         r13, 128
    dec         r8
    jnz         ASMIE_L(gv_mx_r1_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(gv_mx_r1_tail):
    cmp         qword ptr [rsp + 0], 0
    jz          ASMIE_L(gv_mx_r1_st)
    vmovss      xmm4, xmm0, xmm0
    mov         r8,  [rsp + 0]
    mov         r13, [rsp + 8]
    lea         rax, [rsi + rbp]
    call        ASMIE_L(gv_mx_tail_helper)
    vaddss      xmm0, xmm0, xmm4

ASMIE_L(gv_mx_r1_st):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(gv_mx_r1)

ASMIE_L(gv_mx_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 16
ASMIE_FUNC_END asmie_gemv_mxfp4_f32_avx2

/* Internal leaf helper for rare MXFP4 k % 32 != 0 tail block:
 *   In : rax = block ptr, r13 = x_tail ptr, r8 = rem (1..31), r15 = &fr_e8m0_half_lut
 *   Out: xmm0 = partial block dot product (preserves rdi,rsi,rdx,rcx,rbx,rbp,r8..r15,xmm4,ymm8,ymm9!)
 *   Clobbers: rax, xmm0..xmm3 */
ASMIE_ALIGN_CODE
ASMIE_L(gv_mx_tail_helper):
    push        rcx
    push        rdx
    push        r9
    push        r10
    movzx       edx, byte ptr [rax + ASMIE_OFF_MXFP4_E]
    vmovss      xmm3, dword ptr [r15 + rdx*4]
    lea         r9, [rip + ASMIE_L(fr_e2m1_x2_lut)]
    vxorps      xmm0, xmm0, xmm0

    xor         rcx, rcx
ASMIE_L(gv_mx_th_lo):
    movzx       edx, byte ptr [rax + ASMIE_OFF_MXFP4_QS + rcx]
    and         edx, 0x0F
    movsx       edx, byte ptr [r9 + rdx]
    vcvtsi2ss   xmm1, xmm1, edx
    vfmadd231ss xmm0, xmm1, dword ptr [r13 + rcx*4]
    inc         rcx
    cmp         rcx, r8
    jae         ASMIE_L(gv_mx_th_scale)
    cmp         rcx, 16
    jb          ASMIE_L(gv_mx_th_lo)

    xor         rcx, rcx
    lea         r10, [r8 - 16]
ASMIE_L(gv_mx_th_hi):
    movzx       edx, byte ptr [rax + ASMIE_OFF_MXFP4_QS + rcx]
    shr         edx, 4
    movsx       edx, byte ptr [r9 + rdx]
    vcvtsi2ss   xmm1, xmm1, edx
    vfmadd231ss xmm0, xmm1, dword ptr [r13 + rcx*4 + 64]
    inc         rcx
    cmp         rcx, r10
    jb          ASMIE_L(gv_mx_th_hi)

ASMIE_L(gv_mx_th_scale):
    vmulss      xmm0, xmm0, xmm3
    pop         r10
    pop         r9
    pop         rdx
    pop         rcx
    ret

/* ============================================================================
 * 4. void asmie_deltanet_step_f32_avx2(float *out, float *state,
 *         const float *q, const float *k, const float *v,
 *         float alpha, float beta, uint32_t d_k, uint32_t d_v)
 *    Register-tiled 32-column AVX2+FMA Gated DeltaNet recurrent step:
 *      1. Pass A (read-only on S): pred[j] = sum_i (alpha * k[i]) * S[i, j]
 *      2. b_err[j] = beta * (v[j] - pred[j])
 *      3. Pass B (1 write/elem on S + fused output):
 *           S[i, j] = alpha * S[i, j] + k[i] * b_err[j]
 *           out[j]  = sum_i q[i] * S[i, j]
 *    Zero malloc, zero pred[] scratch buffer, works for arbitrary d_k, d_v!
 *    Custom unified 9-argument SysV AMD64 + Microsoft Win64 ABI prologue.
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_deltanet_step_f32_avx2
#if ASMIE_ABI_WIN64
    /* Win64 entry: rsp%16 == 8.
     *   rcx=out, rdx=state, r8=q, r9=k
     *   [rsp_entry+40]=v, [+48]=alpha, [+56]=beta, [+64]=d_k, [+72]=d_v
     * Push 8 GPRs (64B) + sub rsp, 168 (160B XMM6..15 + 8B align pad -> rsp%16==0!)
     * Total rsp shift = 64 + 168 = 232 (0xE8):
     *   v=[rsp+272], alpha=[rsp+280], beta=[rsp+288], d_k=[rsp+296], d_v=[rsp+304]. */
    push        rdi
    push        rsi
    push        rbx
    push        rbp
    push        r12
    push        r13
    push        r14
    push        r15
    sub         rsp, 168
    vmovaps     xmmword ptr [rsp +   0], xmm6
    vmovaps     xmmword ptr [rsp +  16], xmm7
    vmovaps     xmmword ptr [rsp +  32], xmm8
    vmovaps     xmmword ptr [rsp +  48], xmm9
    vmovaps     xmmword ptr [rsp +  64], xmm10
    vmovaps     xmmword ptr [rsp +  80], xmm11
    vmovaps     xmmword ptr [rsp +  96], xmm12
    vmovaps     xmmword ptr [rsp + 112], xmm13
    vmovaps     xmmword ptr [rsp + 128], xmm14
    vmovaps     xmmword ptr [rsp + 144], xmm15

    mov         rdi,  rcx                       /* out */
    mov         rsi,  rdx                       /* state */
    mov         r13,  r8                        /* q */
    mov         r14,  r9                        /* k */
    mov         r15,  qword ptr [rsp + 272]     /* v */
    vbroadcastss ymm14, dword ptr [rsp + 280]   /* alpha */
    vbroadcastss ymm15, dword ptr [rsp + 288]   /* beta */
    mov         r12d, dword ptr [rsp + 296]     /* d_k (zero-ext to r12) */
    mov         r11d, dword ptr [rsp + 304]     /* d_v (zero-ext to r11) */
#else
    /* SysV AMD64 entry: rsp%16 == 8.
     *   rdi=out, rsi=state, rdx=q, rcx=k, r8=v, r9d=d_k, [rsp_entry+8]=d_v,
     *   xmm0=alpha, xmm1=beta
     * Push 6 GPRs (48B) -> [rsp + 56] = d_v! (Zero sub rsp needed, no calls!) */
    push        rbx
    push        rbp
    push        r12
    push        r13
    push        r14
    push        r15

    mov         r13,  rdx                       /* q */
    mov         r14,  rcx                       /* k */
    mov         r15,  r8                        /* v */
    mov         r12d, r9d                       /* d_k (zero-ext to r12) */
    mov         r11d, dword ptr [rsp + 56]      /* d_v (zero-ext to r11) */
    vbroadcastss ymm14, xmm0                    /* alpha */
    vbroadcastss ymm15, xmm1                    /* beta */
#endif

    test        r12, r12
    jz          ASMIE_L(dn_done)
    test        r11, r11
    jz          ASMIE_L(dn_done)

    shl         r11, 2                          /* r11 = dv_bytes = d_v * 4 (state row stride) */
    xor         rbx, rbx                        /* rbx = j_bytes = 0 .. dv_bytes */

    /* ---- Main 32-column tile loop (128B/tile, 100% L1d-hot between Pass A & Pass B!) ---- */
    mov         r10, r11
    and         r10, -128                       /* dv32_bytes = (d_v & ~31) * 4 */
    test        r10, r10
    jz          ASMIE_L(dn_c8_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c32_tile):
    /* Pass A (read-only on S, 2x i-unrolled 8-acc FMA filling 100% of Skylake pipeline!):
     *   pred[0..31] = sum_i (alpha * k[i]) * S_old[i, j0..j0+31] */
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    lea         rax, [rsi + rbx]                /* &state[0, j0] */
    xor         rbp, rbp                        /* i = 0 .. d_k - 1 */
    mov         r9,  r12
    and         r9,  -2                         /* dk2 = d_k & ~1 */
    test        r9,  r9
    jz          ASMIE_L(dn_c32_pa1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c32_pa2):
    vmovss      xmm12, dword ptr [r14 + rbp*4]      /* k[i] */
    vmulss      xmm12, xmm12, xmm14                 /* alpha * k[i] */
    vbroadcastss ymm12, xmm12
    vmovss      xmm13, dword ptr [r14 + rbp*4 + 4]  /* k[i+1] */
    vmulss      xmm13, xmm13, xmm14                 /* alpha * k[i+1] */
    vbroadcastss ymm13, xmm13
    lea         r8, [rax + r11]
    vfmadd231ps ymm0, ymm12, ymmword ptr [rax +  0]
    vfmadd231ps ymm1, ymm12, ymmword ptr [rax + 32]
    vfmadd231ps ymm2, ymm12, ymmword ptr [rax + 64]
    vfmadd231ps ymm3, ymm12, ymmword ptr [rax + 96]
    vfmadd231ps ymm4, ymm13, ymmword ptr [r8  +  0]
    vfmadd231ps ymm5, ymm13, ymmword ptr [r8  + 32]
    vfmadd231ps ymm6, ymm13, ymmword ptr [r8  + 64]
    vfmadd231ps ymm7, ymm13, ymmword ptr [r8  + 96]
    lea         rax, [r8 + r11]
    add         rbp, 2
    cmp         rbp, r9
    jb          ASMIE_L(dn_c32_pa2)

    vaddps      ymm0, ymm0, ymm4
    vaddps      ymm1, ymm1, ymm5
    vaddps      ymm2, ymm2, ymm6
    vaddps      ymm3, ymm3, ymm7

ASMIE_L(dn_c32_pa1_chk):
    cmp         rbp, r12
    jae         ASMIE_L(dn_c32_pa_done)
    vmovss      xmm12, dword ptr [r14 + rbp*4]
    vmulss      xmm12, xmm12, xmm14
    vbroadcastss ymm12, xmm12
    vfmadd231ps ymm0, ymm12, ymmword ptr [rax +  0]
    vfmadd231ps ymm1, ymm12, ymmword ptr [rax + 32]
    vfmadd231ps ymm2, ymm12, ymmword ptr [rax + 64]
    vfmadd231ps ymm3, ymm12, ymmword ptr [rax + 96]

ASMIE_L(dn_c32_pa_done):

    /* b_err[0..31] = beta * (v[j0..j0+31] - pred[0..31]) in ymm8..ymm11 */
    vmovups     ymm8,  ymmword ptr [r15 + rbx +  0]
    vmovups     ymm9,  ymmword ptr [r15 + rbx + 32]
    vmovups     ymm10, ymmword ptr [r15 + rbx + 64]
    vmovups     ymm11, ymmword ptr [r15 + rbx + 96]
    vsubps      ymm8,  ymm8,  ymm0
    vsubps      ymm9,  ymm9,  ymm1
    vsubps      ymm10, ymm10, ymm2
    vsubps      ymm11, ymm11, ymm3
    vmulps      ymm8,  ymm8,  ymm15
    vmulps      ymm9,  ymm9,  ymm15
    vmulps      ymm10, ymm10, ymm15
    vmulps      ymm11, ymm11, ymm15

    /* Pass B (1 write/elem on S + fused y = S_new^T q in ymm4..ymm7) */
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    lea         rax, [rsi + rbx]
    xor         rbp, rbp

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c32_pb):
    vbroadcastss ymm12, dword ptr [r14 + rbp*4] /* k[i] */
    vbroadcastss ymm13, dword ptr [r13 + rbp*4] /* q[i] */
    vmulps      ymm0, ymm14, ymmword ptr [rax +  0]
    vmulps      ymm1, ymm14, ymmword ptr [rax + 32]
    vmulps      ymm2, ymm14, ymmword ptr [rax + 64]
    vmulps      ymm3, ymm14, ymmword ptr [rax + 96]
    vfmadd231ps ymm0, ymm12, ymm8
    vfmadd231ps ymm1, ymm12, ymm9
    vfmadd231ps ymm2, ymm12, ymm10
    vfmadd231ps ymm3, ymm12, ymm11
    vmovups     ymmword ptr [rax +  0], ymm0
    vmovups     ymmword ptr [rax + 32], ymm1
    vmovups     ymmword ptr [rax + 64], ymm2
    vmovups     ymmword ptr [rax + 96], ymm3
    vfmadd231ps ymm4, ymm13, ymm0
    vfmadd231ps ymm5, ymm13, ymm1
    vfmadd231ps ymm6, ymm13, ymm2
    vfmadd231ps ymm7, ymm13, ymm3
    add         rax, r11
    inc         rbp
    cmp         rbp, r12
    jb          ASMIE_L(dn_c32_pb)

    vmovups     ymmword ptr [rdi + rbx +  0], ymm4
    vmovups     ymmword ptr [rdi + rbx + 32], ymm5
    vmovups     ymmword ptr [rdi + rbx + 64], ymm6
    vmovups     ymmword ptr [rdi + rbx + 96], ymm7

    add         rbx, 128
    cmp         rbx, r10
    jb          ASMIE_L(dn_c32_tile)

    /* ---- 8-column tail loop ---- */
ASMIE_L(dn_c8_chk):
    mov         r10, r11
    and         r10, -32                        /* dv8_bytes = (d_v & ~7) * 4 */
    cmp         rbx, r10
    jae         ASMIE_L(dn_c1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c8_tile):
    vxorps      ymm0, ymm0, ymm0
    lea         rax, [rsi + rbx]
    xor         rbp, rbp
ASMIE_ALIGN_LOOP
ASMIE_L(dn_c8_pa):
    vmovss      xmm12, dword ptr [r14 + rbp*4]
    vmulss      xmm12, xmm12, xmm14
    vbroadcastss ymm12, xmm12
    vfmadd231ps ymm0, ymm12, ymmword ptr [rax]
    add         rax, r11
    inc         rbp
    cmp         rbp, r12
    jb          ASMIE_L(dn_c8_pa)

    vmovups     ymm8, ymmword ptr [r15 + rbx]
    vsubps      ymm8, ymm8, ymm0
    vmulps      ymm8, ymm8, ymm15

    vxorps      ymm4, ymm4, ymm4
    lea         rax, [rsi + rbx]
    xor         rbp, rbp
ASMIE_ALIGN_LOOP
ASMIE_L(dn_c8_pb):
    vbroadcastss ymm12, dword ptr [r14 + rbp*4]
    vbroadcastss ymm13, dword ptr [r13 + rbp*4]
    vmulps      ymm0, ymm14, ymmword ptr [rax]
    vfmadd231ps ymm0, ymm12, ymm8
    vmovups     ymmword ptr [rax], ymm0
    vfmadd231ps ymm4, ymm13, ymm0
    add         rax, r11
    inc         rbp
    cmp         rbp, r12
    jb          ASMIE_L(dn_c8_pb)

    vmovups     ymmword ptr [rdi + rbx], ymm4
    add         rbx, 32
    cmp         rbx, r10
    jb          ASMIE_L(dn_c8_tile)

    /* ---- 1-column scalar tail loop ---- */
ASMIE_L(dn_c1_chk):
    cmp         rbx, r11
    jae         ASMIE_L(dn_done)

ASMIE_ALIGN_LOOP
ASMIE_L(dn_c1_tile):
    vxorps      xmm0, xmm0, xmm0
    lea         rax, [rsi + rbx]
    xor         rbp, rbp
ASMIE_L(dn_c1_pa):
    vmovss      xmm12, dword ptr [r14 + rbp*4]
    vmulss      xmm12, xmm12, xmm14
    vfmadd231ss xmm0, xmm12, dword ptr [rax]
    add         rax, r11
    inc         rbp
    cmp         rbp, r12
    jb          ASMIE_L(dn_c1_pa)

    vmovss      xmm8, dword ptr [r15 + rbx]
    vsubss      xmm8, xmm8, xmm0
    vmulss      xmm8, xmm8, xmm15

    vxorps      xmm4, xmm4, xmm4
    lea         rax, [rsi + rbx]
    xor         rbp, rbp
ASMIE_L(dn_c1_pb):
    vmovss      xmm12, dword ptr [r14 + rbp*4]
    vmovss      xmm13, dword ptr [r13 + rbp*4]
    vmulss      xmm0, xmm14, dword ptr [rax]
    vfmadd231ss xmm0, xmm12, xmm8
    vmovss      dword ptr [rax], xmm0
    vfmadd231ss xmm4, xmm13, xmm0
    add         rax, r11
    inc         rbp
    cmp         rbp, r12
    jb          ASMIE_L(dn_c1_pb)

    vmovss      dword ptr [rdi + rbx], xmm4
    add         rbx, 4
    cmp         rbx, r11
    jb          ASMIE_L(dn_c1_tile)

ASMIE_L(dn_done):
#if ASMIE_ABI_WIN64
    vmovaps     xmm6,  xmmword ptr [rsp +   0]
    vmovaps     xmm7,  xmmword ptr [rsp +  16]
    vmovaps     xmm8,  xmmword ptr [rsp +  32]
    vmovaps     xmm9,  xmmword ptr [rsp +  48]
    vmovaps     xmm10, xmmword ptr [rsp +  64]
    vmovaps     xmm11, xmmword ptr [rsp +  80]
    vmovaps     xmm12, xmmword ptr [rsp +  96]
    vmovaps     xmm13, xmmword ptr [rsp + 112]
    vmovaps     xmm14, xmmword ptr [rsp + 128]
    vmovaps     xmm15, xmmword ptr [rsp + 144]
    add         rsp, 168
    vzeroupper
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rbp
    pop         rbx
    pop         rsi
    pop         rdi
    ret
#else
    vzeroupper
    pop         r15
    pop         r14
    pop         r13
    pop         r12
    pop         rbp
    pop         rbx
    ret
#endif
ASMIE_FUNC_END asmie_deltanet_step_f32_avx2

/* ----------------------------------------------------------------------------
 * Read-only 32-byte aligned constants
 * ---------------------------------------------------------------------------- */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_32
/* OCP MX v1.0 FP4 E2M1 x 2 exact int8 LUT (duplicated in both 128-bit lanes) */
ASMIE_L(fr_e2m1_x2_lut):
    .byte  0,  1,  2,  3,  4,  6,  8, 12,  0, -1, -2, -3, -4, -6, -8, -12
    .byte  0,  1,  2,  3,  4,  6,  8, 12,  0, -1, -2, -3, -4, -6, -8, -12
ASMIE_L(fr_mask_0f):
    .fill 32, 1, 0x0F

/* Branchless 256-entry OCP E8M0 * 0.5f LUT:
 *   e == 0   -> 0x00200000 (2^-128 = 0.5 * 2^-127)
 *   e == 1   -> 0x00400000 (2^-127 = 0.5 * 2^-126)
 *   2..254   -> (e - 1) << 23 (0.5 * 2^(e - 127))
 *   e == 255 -> 0x7FC00000 (OCP MX v1.0 NaN) */
ASMIE_ALIGN_32
ASMIE_L(fr_e8m0_half_lut):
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
