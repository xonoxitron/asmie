/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_avx512.S
 *
 * Runtime-dispatched x86-64 AVX-512F + AVX-512BW + AVX-512VL + AVX-512 VNNI
 * microkernels (assembled into the universal single binary; ONLY dispatched
 * when CPUID + XGETBV confirm full OS ZMM/opmask support!):
 *
 *   - asmie_vec_dot_f32_avx512                : 64 floats/iter + masked k1 tail
 *   - asmie_gemv_f32_avx512                   : 4-row ZMM + software prefetch + k1 tail
 *   - asmie_vec_dot_q8_0_q8_0_avx512_vnni     : EVEX vpdpbusd integer dot
 *   - asmie_vec_dot_q4_0_q8_0_avx512_vnni     : Zero-vpsignb EVEX vpdpbusd!
 *   - asmie_gemv_q8_0_q8_0_avx512_vnni        : 4-row prefetched EVEX vpdpbusd GEMV
 *   - asmie_gemv_q4_0_q8_0_avx512_vnni        : 4-row zero-vpsignb EVEX vpdpbusd GEMV
 *   - asmie_rmsnorm_f32_avx512                : 64 floats/iter + masked k1 tail, weight==NULL & IEEE-754 safe
 *   - asmie_gemv_tq1_58_lut_avx512            : 512-bit ZMM vpshufb T-MAC (256 MACs/iter!)
 *   - asmie_fused_gate_up_swiglu_tq1_58_avx512: Lockstep 16-row ZMM T-MAC + 16-wide Cody-Waite SiLU
 *   - asmie_vec_add_f32_avx512                : 64 floats/iter + masked k1 tail
 *
 * Strict SysV AMD64 & Microsoft Win64 ABI compliance; vzeroupper on all exits.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* ============================================================================
 * 1. void asmie_vec_dot_f32_avx512(float *out, const float *w, const float *x, size_t n)
 *    64 floats/iter (zmm0..zmm3) + 16-float loop + single masked k1 tail!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_f32_avx512
    ASMIE_X64_PROLOGUE 4, 0, 2, 1, 0        /* xmm6..xmm7 saved on Win64 */

    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    vpxord      zmm2, zmm2, zmm2
    vpxord      zmm3, zmm3, zmm3

    xor         rax, rax
    mov         r8, rcx
    and         r8, -64
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(a512_vdot_rem16)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_vdot_64):
    vmovups     zmm4, zmmword ptr [rsi + rax +   0]
    vmovups     zmm5, zmmword ptr [rsi + rax +  64]
    vmovups     zmm6, zmmword ptr [rsi + rax + 128]
    vmovups     zmm7, zmmword ptr [rsi + rax + 192]
    vfmadd231ps zmm0, zmm4, zmmword ptr [rdx + rax +   0]
    vfmadd231ps zmm1, zmm5, zmmword ptr [rdx + rax +  64]
    vfmadd231ps zmm2, zmm6, zmmword ptr [rdx + rax + 128]
    vfmadd231ps zmm3, zmm7, zmmword ptr [rdx + rax + 192]
    add         rax, 256
    cmp         rax, r8
    jb          ASMIE_L(a512_vdot_64)

    vaddps      zmm0, zmm0, zmm1
    vaddps      zmm2, zmm2, zmm3
    vaddps      zmm0, zmm0, zmm2

ASMIE_L(a512_vdot_rem16):
    mov         r8, rcx
    and         r8, -16
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(a512_vdot_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_vdot_16):
    vmovups     zmm4, zmmword ptr [rsi + rax]
    vfmadd231ps zmm0, zmm4, zmmword ptr [rdx + rax]
    add         rax, 64
    cmp         rax, r8
    jb          ASMIE_L(a512_vdot_16)

ASMIE_L(a512_vdot_tail):
    and         ecx, 15
    jz          ASMIE_L(a512_vdot_hsum)
    mov         r9d, 1
    shl         r9d, cl
    dec         r9d
    kmovw       k1, r9d
    vmovups     zmm4 {k1}{z}, zmmword ptr [rsi + rax]
    vmovups     zmm5 {k1}{z}, zmmword ptr [rdx + rax]
    vfmadd231ps zmm0, zmm4, zmm5

ASMIE_L(a512_vdot_hsum):
    vextractf64x4 ymm1, zmm0, 1
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vmovss      dword ptr [rdi], xmm0

    ASMIE_X64_EPILOGUE 0, 2, 1, 0
ASMIE_FUNC_END asmie_vec_dot_f32_avx512

/* ============================================================================
 * 2. void asmie_gemv_f32_avx512(float *y, const float *w, const float *x, size_t m, size_t k)
 *    4-row unrolled AVX-512F GEMV (32 floats/iter + masked k1 tail).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_f32_avx512
    ASMIE_X64_PROLOGUE 5, 3, 4, 1, 0        /* rbx, rbp, r12; xmm6..xmm9 */

    test        rcx, rcx
    jz          ASMIE_L(a512_gv_done)

    mov         r9, r8
    shl         r9, 2                       /* row_bytes = k * 4 */
    mov         r12, r8
    and         r12, -16
    shl         r12, 2                      /* k16_bytes */

    /* Precompute opmask k1 for (k & 15) tail (no mid-function stack mutation!) */
    mov         eax, r8d
    and         eax, 15
    mov         ebp, 1
    mov         r10, rcx
    mov         ecx, eax
    shl         ebp, cl
    mov         rcx, r10
    dec         ebp
    kmovw       k1, ebp                     /* k1 = (1 << (k & 15)) - 1 */

    cmp         rcx, 4
    jb          ASMIE_L(a512_gv_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gv_r4):
    lea         r10, [rsi + r9]
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]

    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    vpxord      zmm2, zmm2, zmm2
    vpxord      zmm3, zmm3, zmm3

    xor         rax, rax
    test        r12, r12
    jz          ASMIE_L(a512_gv_r4_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gv_r4_k16):
    vmovups     zmm8, zmmword ptr [rdx + rax]
    prefetcht0  [rsi + rax + 256]
    prefetcht0  [r10 + rax + 256]
    vfmadd231ps zmm0, zmm8, zmmword ptr [rsi + rax]
    vfmadd231ps zmm1, zmm8, zmmword ptr [r10 + rax]
    prefetcht0  [r11 + rax + 256]
    prefetcht0  [rbx + rax + 256]
    vfmadd231ps zmm2, zmm8, zmmword ptr [r11 + rax]
    vfmadd231ps zmm3, zmm8, zmmword ptr [rbx + rax]
    add         rax, 64
    cmp         rax, r12
    jb          ASMIE_L(a512_gv_r4_k16)

ASMIE_L(a512_gv_r4_tail):
    test        ebp, ebp
    jz          ASMIE_L(a512_gv_r4_hsum)
    vmovups     zmm8 {k1}{z}, zmmword ptr [rdx + rax]
    vmovups     zmm4 {k1}{z}, zmmword ptr [rsi + rax]
    vfmadd231ps zmm0, zmm8, zmm4
    vmovups     zmm5 {k1}{z}, zmmword ptr [r10 + rax]
    vfmadd231ps zmm1, zmm8, zmm5
    vmovups     zmm6 {k1}{z}, zmmword ptr [r11 + rax]
    vfmadd231ps zmm2, zmm8, zmm6
    vmovups     zmm7 {k1}{z}, zmmword ptr [rbx + rax]
    vfmadd231ps zmm3, zmm8, zmm7

ASMIE_L(a512_gv_r4_hsum):
    vextractf64x4 ymm4, zmm0, 1
    vaddps      ymm0, ymm0, ymm4
    vextractf64x4 ymm5, zmm1, 1
    vaddps      ymm1, ymm1, ymm5
    vextractf64x4 ymm6, zmm2, 1
    vaddps      ymm2, ymm2, ymm6
    vextractf64x4 ymm7, zmm3, 1
    vaddps      ymm3, ymm3, ymm7

    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    lea         rsi, [rbx + r9]
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(a512_gv_r4)

ASMIE_L(a512_gv_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(a512_gv_done)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gv_r1):
    vpxord      zmm0, zmm0, zmm0
    xor         rax, rax
    test        r12, r12
    jz          ASMIE_L(a512_gv_r1_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gv_r1_k16):
    vmovups     zmm8, zmmword ptr [rdx + rax]
    vfmadd231ps zmm0, zmm8, zmmword ptr [rsi + rax]
    add         rax, 64
    cmp         rax, r12
    jb          ASMIE_L(a512_gv_r1_k16)

ASMIE_L(a512_gv_r1_tail):
    test        ebp, ebp
    jz          ASMIE_L(a512_gv_r1_hsum)
    vmovups     zmm8 {k1}{z}, zmmword ptr [rdx + rax]
    vmovups     zmm4 {k1}{z}, zmmword ptr [rsi + rax]
    vfmadd231ps zmm0, zmm8, zmm4

ASMIE_L(a512_gv_r1_hsum):
    vextractf64x4 ymm1, zmm0, 1
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vmovss      dword ptr [rdi], xmm0

    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(a512_gv_r1)

ASMIE_L(a512_gv_done):
    ASMIE_X64_EPILOGUE 3, 4, 1, 0
ASMIE_FUNC_END asmie_gemv_f32_avx512

/* ============================================================================
 * 3. void asmie_vec_dot_q8_0_q8_0_avx512_vnni(float *out, const void *w,
 *                                             const void *x, size_t n)
 *    Uses AVX-512 VNNI `vpdpbusd` (replaces vpmaddubsw + vpmaddwd in 1 op!).
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 4, 0, 2, 1, 0        /* xmm6..xmm7 */

    vxorps      ymm0, ymm0, ymm0
    shr         rcx, 5                      /* nb = n / 32 */
    test        rcx, rcx
    jz          ASMIE_L(vnni_q8_done)

ASMIE_ALIGN_LOOP
ASMIE_L(vnni_q8_blk):
    vmovdqu     ymm1, ymmword ptr [rsi + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm2, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm3, ymm1, ymm1            /* |w| as u8 */
    vpsignb     ymm2, ymm2, ymm1            /* sign(w) * x as s8 */
    vpxord      ymm4, ymm4, ymm4
    vpdpbusd    ymm4, ymm3, ymm2            /* 8 x s32 exact dot in 1 op! */
    vcvtdq2ps   ymm4, ymm4

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm5, eax
    vmovd       xmm6, r8d
    vcvtph2ps   xmm5, xmm5
    vcvtph2ps   xmm6, xmm6
    vmulss      xmm5, xmm5, xmm6
    vbroadcastss ymm5, xmm5
    vfmadd231ps ymm0, ymm4, ymm5

    add         rsi, ASMIE_SIZEOF_BLOCK_Q8_0
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rcx
    jnz         ASMIE_L(vnni_q8_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(vnni_q8_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 2, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q8_0_q8_0_avx512_vnni

/* ============================================================================
 * 4. void asmie_vec_dot_q4_0_q8_0_avx512_vnni(float *out, const void *w,
 *                                             const void *x, size_t n)
 *    Zero-vpsignb AVX-512 VNNI `vpdpbusd`: u8(q4) * s8(x) - 8*sum(x)!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 4, 0, 3, 1, 0        /* xmm6..xmm8 */

    vxorps      ymm0, ymm0, ymm0
    shr         rcx, 5
    test        rcx, rcx
    jz          ASMIE_L(vnni_q4_done)

    vmovdqa     ymm1, ymmword ptr [rip + ASMIE_L(a512_mask_0f)]
    vmovdqa     ymm2, ymmword ptr [rip + ASMIE_L(a512_eight_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(vnni_q4_blk):
    vmovdqu     ymm3, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vmovdqu     xmm4, xmmword ptr [rsi + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm5, xmm4, 4
    vinserti128 ymm4, ymm4, xmm5, 1
    vpand       ymm4, ymm4, ymm1            /* 32 x u8 nibbles in [0..15] */

    vpxord      ymm5, ymm5, ymm5
    vpdpbusd    ymm5, ymm4, ymm3            /* 8 x s32 sum(q*x) in 1 op! */
    vpxord      ymm6, ymm6, ymm6
    vpdpbusd    ymm6, ymm2, ymm3            /* 8 x s32 8*sum(x) in 1 op! */
    vpsubd      ymm5, ymm5, ymm6            /* exact sum((q-8)*x) */
    vcvtdq2ps   ymm5, ymm5

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q4_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm7, eax
    vmovd       xmm8, r8d
    vcvtph2ps   xmm7, xmm7
    vcvtph2ps   xmm8, xmm8
    vmulss      xmm7, xmm7, xmm8
    vbroadcastss ymm7, xmm7
    vfmadd231ps ymm0, ymm5, ymm7

    add         rsi, ASMIE_SIZEOF_BLOCK_Q4_0
    add         rdx, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rcx
    jnz         ASMIE_L(vnni_q4_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(vnni_q4_done):
    vmovss      dword ptr [rdi], xmm0
    ASMIE_X64_EPILOGUE 0, 3, 1, 0
ASMIE_FUNC_END asmie_vec_dot_q4_0_q8_0_avx512_vnni

/* ============================================================================
 * 5. void asmie_gemv_tq1_58_lut_avx512(float *y, const void *w_tiles,
 *                                      const void *lut, size_t m, size_t k)
 *    512-bit AVX-512BW ZMM T-MAC Register-LUT GEMV:
 *      Processes 2 pair-groups (64 bytes of weights = 256 ternary MACs!)
 *      per iteration using 64-byte ZMM `vpshufb` + `vpmaddubsw` + `vpaddw`!
 *      Only 8 iterations per 16x128 tile (2,048 ternary MACs/tile)!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_tq1_58_lut_avx512
    ASMIE_X64_PROLOGUE 5, 2, 8, 1, 64       /* rbx, rbp; xmm6..xmm13; 64B tail buf */

    test        rcx, rcx
    jz          ASMIE_L(a512_tq_done)

    mov         r9, r8
    shr         r9, 7                       /* nb = k / 128 */
    vmovdqa64   zmm4, zmmword ptr [rip + ASMIE_L(a512_mask_0f)]
    vmovdqa64   zmm5, zmmword ptr [rip + ASMIE_L(a512_ones_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(a512_tq_strip):
    vpxord      zmm0, zmm0, zmm0            /* 16 x FP32 accumulators (rows 0..15)! */

    mov         r8,  rdx                    /* r_lut = lut_base */
    mov         rbx, r9                     /* b_rem = nb */
    test        rbx, rbx
    jz          ASMIE_L(a512_tq_store)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_tq_kblk):
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58 + 256]

    vpxord      zmm2, zmm2, zmm2            /* rows 0..7  i16 across 4x128b lanes */
    vpxord      zmm3, zmm3, zmm3            /* rows 8..15 i16 across 4x128b lanes */
    xor         r10d, r10d                  /* w_off: 0..512 step 64 (8 iters!) */
    xor         r11d, r11d                  /* l_off: 0..1024 step 128 */

ASMIE_ALIGN_LOOP
ASMIE_L(a512_tq_g8):
    /* Load 2 groups (64B):
     *   lane0=grp 2g (4p,4p+2), lane1=grp 2g (4p+1,4p+3),
     *   lane2=grp 2g+1 (4p+4,4p+6), lane3=grp 2g+1 (4p+5,4p+7) */
    vmovdqu64   zmm6, zmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_QS + r10]
    vpandd      zmm7, zmm6, zmm4            /* lo nibbles: pairs 0,1, 4,5 */
    vpsrlw      zmm8, zmm6, 4
    vpandd      zmm8, zmm8, zmm4            /* hi nibbles: pairs 2,3, 6,7 */

    /* Load 128B of LUTs (8 x 16B) and arrange into two ZMMs matching lo/hi lanes!
     *   lut_lo: [lut[0], lut[1] | lut[4], lut[5]]
     *   lut_hi: [lut[2], lut[3] | lut[6], lut[7]] */
    vmovdqu64   ymm9,  ymmword ptr [r8 + r11 +  0]   /* lut[0], lut[1] */
    vinserti64x4 zmm9, zmm9, ymmword ptr [r8 + r11 + 64], 1 /* + lut[4], lut[5] */
    vmovdqu64   ymm10, ymmword ptr [r8 + r11 + 32]   /* lut[2], lut[3] */
    vinserti64x4 zmm10, zmm10, ymmword ptr [r8 + r11 + 96], 1 /* + lut[6], lut[7] */

    /* 64 signed int8 lookups per ZMM = 256 ternary MACs in 2 vpshufb instructions! */
    vpshufb     zmm9,  zmm9,  zmm7
    vpshufb     zmm10, zmm10, zmm8
    vpunpcklbw  zmm11, zmm9,  zmm10         /* rows 0..7 pairs */
    vpunpckhbw  zmm12, zmm9,  zmm10         /* rows 8..15 pairs */
    vpmaddubsw  zmm11, zmm5,  zmm11         /* src1=u8(1), src2=s8 -> exact s16! */
    vpmaddubsw  zmm12, zmm5,  zmm12
    vpaddw      zmm2,  zmm2,  zmm11
    vpaddw      zmm3,  zmm3,  zmm12

    add         r10, 64
    add         r11, 128
    cmp         r10, 512
    jb          ASMIE_L(a512_tq_g8)

    /* Collapse 4 x 128b lanes of zmm2 (rows 0..7) and zmm3 (rows 8..15) -> 16 x i16 */
    vextracti64x4 ymm11, zmm2, 1
    vpaddw      ymm2, ymm2, ymm11
    vextracti128 xmm11, ymm2, 1
    vpaddw      xmm2, xmm2, xmm11           /* 8 x s16 exact (rows 0..7) */

    vextracti64x4 ymm12, zmm3, 1
    vpaddw      ymm3, ymm3, ymm12
    vextracti128 xmm12, ymm3, 1
    vpaddw      xmm3, xmm3, xmm12           /* 8 x s16 exact (rows 8..15) */

    /* Combine 16 x s16 into ymm2 -> vpmovsxwd zmm2 -> vcvtdq2ps zmm2 (all 16 rows!) */
    vinserti128 ymm2, ymm2, xmm3, 1
    vpmovsxwd   zmm2, ymm2                  /* 16 x s32 */
    vcvtdq2ps   zmm2, zmm2                  /* 16 x f32 */
    vcvtph2ps   zmm11, ymmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D] /* 16 x FP16 -> 16 x FP32! */
    vbroadcastss zmm12, dword ptr [r8 + ASMIE_OFF_TQ1_58_LUT_D]
    vmulps      zmm11, zmm11, zmm12
    vfmadd231ps zmm0,  zmm2,  zmm11

    add         rsi, ASMIE_SIZEOF_TILE_TQ1_58
    add         r8,  ASMIE_SIZEOF_LUT_TQ1_58
    dec         rbx
    jnz         ASMIE_L(a512_tq_kblk)

ASMIE_L(a512_tq_store):
    cmp         rcx, 16
    jb          ASMIE_L(a512_tq_tail)

    vmovups     zmmword ptr [rdi], zmm0     /* single 64B store for 16 rows! */
    add         rdi, 64
    sub         rcx, 16
    jnz         ASMIE_L(a512_tq_strip)
    jmp         ASMIE_L(a512_tq_done)

ASMIE_L(a512_tq_tail):
    vmovups     zmmword ptr [rsp], zmm0
    xor         rax, rax
ASMIE_L(a512_tq_tail_cp):
    mov         ebp, dword ptr [rsp + rax*4]
    mov         dword ptr [rdi + rax*4], ebp
    inc         rax
    cmp         rax, rcx
    jb          ASMIE_L(a512_tq_tail_cp)

ASMIE_L(a512_tq_done):
    ASMIE_X64_EPILOGUE 2, 8, 1, 64
ASMIE_FUNC_END asmie_gemv_tq1_58_lut_avx512

/* ============================================================================
 * 6. void asmie_vec_add_f32_avx512(float *dst, const float *a, const float *b, size_t n)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_add_f32_avx512
    ASMIE_X64_PROLOGUE 4, 0, 0, 1, 0

    xor         rax, rax
    mov         r8, rcx
    and         r8, -64
    shl         r8, 2
    test        r8, r8
    jz          ASMIE_L(a512_add_rem16)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_add_64):
    vmovups     zmm0, zmmword ptr [rsi + rax +   0]
    vmovups     zmm1, zmmword ptr [rsi + rax +  64]
    vmovups     zmm2, zmmword ptr [rsi + rax + 128]
    vmovups     zmm3, zmmword ptr [rsi + rax + 192]
    vaddps      zmm0, zmm0, zmmword ptr [rdx + rax +   0]
    vaddps      zmm1, zmm1, zmmword ptr [rdx + rax +  64]
    vaddps      zmm2, zmm2, zmmword ptr [rdx + rax + 128]
    vaddps      zmm3, zmm3, zmmword ptr [rdx + rax + 192]
    vmovups     zmmword ptr [rdi + rax +   0], zmm0
    vmovups     zmmword ptr [rdi + rax +  64], zmm1
    vmovups     zmmword ptr [rdi + rax + 128], zmm2
    vmovups     zmmword ptr [rdi + rax + 192], zmm3
    add         rax, 256
    cmp         rax, r8
    jb          ASMIE_L(a512_add_64)

ASMIE_L(a512_add_rem16):
    mov         r8, rcx
    and         r8, -16
    shl         r8, 2
    cmp         rax, r8
    jae         ASMIE_L(a512_add_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_add_16):
    vmovups     zmm0, zmmword ptr [rsi + rax]
    vaddps      zmm0, zmm0, zmmword ptr [rdx + rax]
    vmovups     zmmword ptr [rdi + rax], zmm0
    add         rax, 64
    cmp         rax, r8
    jb          ASMIE_L(a512_add_16)

ASMIE_L(a512_add_tail):
    and         ecx, 15
    jz          ASMIE_L(a512_add_done)
    mov         r9d, 1
    shl         r9d, cl
    dec         r9d
    kmovw       k1, r9d
    vmovups     zmm0 {k1}{z}, zmmword ptr [rsi + rax]
    vaddps      zmm0 {k1}{z}, zmm0, zmmword ptr [rdx + rax]
    vmovups     zmmword ptr [rdi + rax] {k1}, zmm0

ASMIE_L(a512_add_done):
    ASMIE_X64_EPILOGUE 0, 0, 1, 0
ASMIE_FUNC_END asmie_vec_add_f32_avx512

/* ============================================================================
 * 7. void asmie_gemv_q8_0_q8_0_avx512_vnni(float *y, const void *w,
 *                                          const void *x, size_t m, size_t k)
 *    4-row unrolled AVX-512 VNNI `vpdpbusd` Q8_0 x Q8_0 GEMV:
 *      - |w| u8 (exact even on w == -128!) x sign(w)*x s8 via 1-op vpdpbusd
 *      - Single x load + batched 4-row FP16 scale decode per block!
 *    ARG1=rdi(y), ARG2=rsi(w), ARG3=rdx(x), ARG4=rcx(m), ARG5=r8(k)
 * ============================================================================ */
.macro _ASMIE_A512_GVQ8_ROW row_reg, sc_off, acc_ymm
    vmovdqu     ymm8,  ymmword ptr [\row_reg + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm9,  ymm8,  ymm8          /* |w| as u8 in [0..128] (exact on -128!) */
    vpsignb     ymm10, ymm5,  ymm8          /* sign(w) * x as s8 in [-127..127] */
    vpxord      ymm11, ymm11, ymm11
    vpdpbusd    ymm11, ymm9,  ymm10         /* 8 x s32 exact dot in 1 op! */
    vcvtdq2ps   ymm11, ymm11
    vbroadcastss ymm12, dword ptr [rsp + (\sc_off)]
    vfmadd231ps \acc_ymm, ymm11, ymm12
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 5, 6, 7, 1, 16       /* rbx,rbp,r12..r15; xmm6..xmm12; 16B scales */

    test        rcx, rcx
    jz          ASMIE_L(a512_gvq8_done)

    mov         r12, r8
    shr         r12, 5                      /* nb = k / 32 */
    imul        r9,  r12, ASMIE_SIZEOF_BLOCK_Q8_0 /* row_bytes = nb * 34 */

    cmp         rcx, 4
    jb          ASMIE_L(a512_gvq8_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq8_r4):
    mov         r10, rsi
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]
    lea         r14, [rbx + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rbp, rbp
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(a512_gvq8_r4_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq8_r4_blk):
    prefetcht0  [r10 + rbp + 544]
    prefetcht0  [r11 + rbp + 544]
    prefetcht0  [rbx + rbp + 544]
    prefetcht0  [r14 + rbp + 544]

    /* Load x block ONCE and batch all 4 rows' FP16 scales in ONE vcvtph2ps */
    vmovdqu     ymm5, ymmword ptr [rdx + rbp + ASMIE_OFF_Q8_0_QS]
    movzx       eax,  word ptr [rdx + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6
    vshufps     xmm6, xmm6, xmm6, 0x00

    movzx       eax,  word ptr [r14 + rbp + ASMIE_OFF_Q8_0_D]
    shl         rax,  16
    movzx       r8d,  word ptr [rbx + rbp + ASMIE_OFF_Q8_0_D]
    or          rax,  r8
    shl         rax,  16
    movzx       r8d,  word ptr [r11 + rbp + ASMIE_OFF_Q8_0_D]
    or          rax,  r8
    shl         rax,  16
    movzx       r8d,  word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
    or          rax,  r8
    vmovq       xmm7, rax
    vcvtph2ps   xmm7, xmm7
    vmulps      xmm7, xmm7, xmm6
    vmovaps     xmmword ptr [rsp], xmm7

    _ASMIE_A512_GVQ8_ROW r10,  0, ymm0
    _ASMIE_A512_GVQ8_ROW r11,  4, ymm1
    _ASMIE_A512_GVQ8_ROW rbx,  8, ymm2
    _ASMIE_A512_GVQ8_ROW r14, 12, ymm3

    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(a512_gvq8_r4_blk)

ASMIE_L(a512_gvq8_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    lea         rsi, [r14 + r9]
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(a512_gvq8_r4)

ASMIE_L(a512_gvq8_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(a512_gvq8_done)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq8_r1):
    vxorps      ymm0, ymm0, ymm0
    xor         rbp, rbp
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(a512_gvq8_r1_store)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq8_r1_blk):
    vmovdqu     ymm8,  ymmword ptr [rsi + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm5,  ymmword ptr [rdx + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm9,  ymm8,  ymm8
    vpsignb     ymm10, ymm5,  ymm8
    vpxord      ymm11, ymm11, ymm11
    vpdpbusd    ymm11, ymm9,  ymm10
    vcvtdq2ps   ymm11, ymm11

    movzx       eax,  word ptr [rsi + rbp + ASMIE_OFF_Q8_0_D]
    movzx       r8d,  word ptr [rdx + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6, eax
    vmovd       xmm7, r8d
    vcvtph2ps   xmm6, xmm6
    vcvtph2ps   xmm7, xmm7
    vmulss      xmm6, xmm6, xmm7
    vbroadcastss ymm6, xmm6
    vfmadd231ps ymm0, ymm11, ymm6

    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(a512_gvq8_r1_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(a512_gvq8_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(a512_gvq8_r1)

ASMIE_L(a512_gvq8_done):
    ASMIE_X64_EPILOGUE 6, 7, 1, 16
ASMIE_FUNC_END asmie_gemv_q8_0_q8_0_avx512_vnni

/* ============================================================================
 * 8. void asmie_gemv_q4_0_q8_0_avx512_vnni(float *y, const void *w,
 *                                          const void *x, size_t m, size_t k)
 *    4-row unrolled Zero-vpsignb AVX-512 VNNI `vpdpbusd` Q4_0 x Q8_0 GEMV:
 *      - Computes xbias = vpdpbusd(0, 8_u8, x) ONCE per block across all 4 rows!
 *      - Direct u8(q4) * s8(x) via vpdpbusd minus xbias, batched 4-row FP16 scales!
 *    ARG1=rdi(y), ARG2=rsi(w), ARG3=rdx(x), ARG4=rcx(m), ARG5=r8(k)
 * ============================================================================ */
.macro _ASMIE_A512_GVQ4_ROW row_reg, sc_off, acc_ymm
    vmovdqu     xmm8,  xmmword ptr [\row_reg + rbp + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm9,  xmm8,  4
    vinserti128 ymm8,  ymm8,  xmm9, 1
    vpand       ymm8,  ymm8,  ymm13         /* 32 x u8 nibbles in [0..15] */
    vpxord      ymm10, ymm10, ymm10
    vpdpbusd    ymm10, ymm8,  ymm5          /* 8 x s32 sum(q*x) in 1 op! */
    vpsubd      ymm10, ymm10, ymm6          /* exact sum((q - 8)*x) */
    vcvtdq2ps   ymm10, ymm10
    vbroadcastss ymm11, dword ptr [rsp + (\sc_off)]
    vfmadd231ps \acc_ymm, ymm10, ymm11
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 5, 6, 9, 1, 16       /* rbx,rbp,r12..r15; xmm6..xmm14; 16B scales */

    test        rcx, rcx
    jz          ASMIE_L(a512_gvq4_done)

    mov         r12, r8
    shr         r12, 5                      /* nb = k / 32 */
    imul        r9,  r12, ASMIE_SIZEOF_BLOCK_Q4_0 /* row_bytes = nb * 18 */

    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(a512_mask_0f)]
    vmovdqa     ymm14, ymmword ptr [rip + ASMIE_L(a512_eight_u8)]

    cmp         rcx, 4
    jb          ASMIE_L(a512_gvq4_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq4_r4):
    mov         r10, rsi
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]
    lea         r14, [rbx + r9]

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3

    xor         rbp, rbp                    /* w byte offset (step 18) */
    xor         r15, r15                    /* x byte offset (step 34) */
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(a512_gvq4_r4_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq4_r4_blk):
    prefetcht0  [r10 + rbp + 576]
    prefetcht0  [r11 + rbp + 576]
    prefetcht0  [rbx + rbp + 576]
    prefetcht0  [r14 + rbp + 576]

    /* Load x ONCE, precompute xbias = 8*sum(x) ONCE, batch 4 FP16 scales! */
    vmovdqu     ymm5, ymmword ptr [rdx + r15 + ASMIE_OFF_Q8_0_QS]
    vpxord      ymm6, ymm6, ymm6
    vpdpbusd    ymm6, ymm14, ymm5           /* 8 x s32 (8*sum(x)) shared by 4 rows! */

    movzx       eax,  word ptr [rdx + r15 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm7, eax
    vcvtph2ps   xmm7, xmm7
    vshufps     xmm7, xmm7, xmm7, 0x00

    movzx       eax,  word ptr [r14 + rbp + ASMIE_OFF_Q4_0_D]
    shl         rax,  16
    movzx       r8d,  word ptr [rbx + rbp + ASMIE_OFF_Q4_0_D]
    or          rax,  r8
    shl         rax,  16
    movzx       r8d,  word ptr [r11 + rbp + ASMIE_OFF_Q4_0_D]
    or          rax,  r8
    shl         rax,  16
    movzx       r8d,  word ptr [r10 + rbp + ASMIE_OFF_Q4_0_D]
    or          rax,  r8
    vmovq       xmm8, rax
    vcvtph2ps   xmm8, xmm8
    vmulps      xmm8, xmm8, xmm7
    vmovaps     xmmword ptr [rsp], xmm8

    _ASMIE_A512_GVQ4_ROW r10,  0, ymm0
    _ASMIE_A512_GVQ4_ROW r11,  4, ymm1
    _ASMIE_A512_GVQ4_ROW rbx,  8, ymm2
    _ASMIE_A512_GVQ4_ROW r14, 12, ymm3

    add         rbp, ASMIE_SIZEOF_BLOCK_Q4_0
    add         r15, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(a512_gvq4_r4_blk)

ASMIE_L(a512_gvq4_r4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vmovups     xmmword ptr [rdi], xmm0

    add         rdi, 16
    lea         rsi, [r14 + r9]
    sub         rcx, 4
    cmp         rcx, 4
    jae         ASMIE_L(a512_gvq4_r4)

ASMIE_L(a512_gvq4_r1_chk):
    test        rcx, rcx
    jz          ASMIE_L(a512_gvq4_done)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq4_r1):
    vxorps      ymm0, ymm0, ymm0
    xor         rbp, rbp
    xor         r15, r15
    mov         r13, r12
    test        r13, r13
    jz          ASMIE_L(a512_gvq4_r1_store)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq4_r1_blk):
    vmovdqu     ymm5,  ymmword ptr [rdx + r15 + ASMIE_OFF_Q8_0_QS]
    vmovdqu     xmm8,  xmmword ptr [rsi + rbp + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm9,  xmm8,  4
    vinserti128 ymm8,  ymm8,  xmm9, 1
    vpand       ymm8,  ymm8,  ymm13

    vpxord      ymm10, ymm10, ymm10
    vpdpbusd    ymm10, ymm8,  ymm5
    vpxord      ymm6,  ymm6,  ymm6
    vpdpbusd    ymm6,  ymm14, ymm5
    vpsubd      ymm10, ymm10, ymm6
    vcvtdq2ps   ymm10, ymm10

    movzx       eax,  word ptr [rsi + rbp + ASMIE_OFF_Q4_0_D]
    movzx       r8d,  word ptr [rdx + r15 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm7, eax
    vmovd       xmm9, r8d
    vcvtph2ps   xmm7, xmm7
    vcvtph2ps   xmm9, xmm9
    vmulss      xmm7, xmm7, xmm9
    vbroadcastss ymm7, xmm7
    vfmadd231ps ymm0, ymm10, ymm7

    add         rbp, ASMIE_SIZEOF_BLOCK_Q4_0
    add         r15, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         r13
    jnz         ASMIE_L(a512_gvq4_r1_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

ASMIE_L(a512_gvq4_r1_store):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         rsi, r9
    dec         rcx
    jnz         ASMIE_L(a512_gvq4_r1)

ASMIE_L(a512_gvq4_done):
    ASMIE_X64_EPILOGUE 6, 9, 1, 16
ASMIE_FUNC_END asmie_gemv_q4_0_q8_0_avx512_vnni

/* ============================================================================
 * 9. void asmie_rmsnorm_f32_avx512(float *out, const float *x, const float *w,
 *                                  size_t n, float eps)
 *    64 floats/iter AVX-512F RMSNorm with masked k1 tail, in-place safe,
 *    weight == NULL unit-weight path, and exact IEEE-754 inv_rms (safe on
 *    x==0 && eps==0, +Inf, subnormals, and NaN!).
 *    4P + 1F: ARG1=rdi(out), ARG2=rsi(x), ARG3=rdx(w), ARG4=rcx(n), xmm0=eps.
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_rmsnorm_f32_avx512
    ASMIE_X64_PROLOGUE_4P_1F 0, 3, 1, 0     /* xmm6..xmm8 saved on Win64 */

    test        rcx, rcx
    jz          ASMIE_L(a512_rms_done)

    vmovss      xmm8, xmm0, xmm0            /* save eps */

    /* Precompute opmask k1 for (n & 15) tail into r10d / k1 (0 if n%16 == 0) */
    mov         r11, rcx
    mov         ecx, r11d
    and         ecx, 15
    mov         r10d, 1
    shl         r10d, cl
    dec         r10d
    mov         rcx, r11
    kmovw       k1, r10d

    /* Pass 1: sum of squares (64 floats/iter + 16 floats/iter + masked k1 tail) */
    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    vpxord      zmm2, zmm2, zmm2
    vpxord      zmm3, zmm3, zmm3

    xor         rax, rax
    mov         r8, rcx
    and         r8, -64
    shl         r8, 2                       /* (n & ~63) * 4 */
    test        r8, r8
    jz          ASMIE_L(a512_rms_p1_rem16)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_rms_p1_64):
    vmovups     zmm4, zmmword ptr [rsi + rax +   0]
    vmovups     zmm5, zmmword ptr [rsi + rax +  64]
    vmovups     zmm6, zmmword ptr [rsi + rax + 128]
    vmovups     zmm7, zmmword ptr [rsi + rax + 192]
    vfmadd231ps zmm0, zmm4, zmm4
    vfmadd231ps zmm1, zmm5, zmm5
    vfmadd231ps zmm2, zmm6, zmm6
    vfmadd231ps zmm3, zmm7, zmm7
    add         rax, 256
    cmp         rax, r8
    jb          ASMIE_L(a512_rms_p1_64)

    vaddps      zmm0, zmm0, zmm1
    vaddps      zmm2, zmm2, zmm3
    vaddps      zmm0, zmm0, zmm2

ASMIE_L(a512_rms_p1_rem16):
    mov         r9, rcx
    and         r9, -16
    shl         r9, 2                       /* (n & ~15) * 4 */
    cmp         rax, r9
    jae         ASMIE_L(a512_rms_p1_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_rms_p1_16):
    vmovups     zmm4, zmmword ptr [rsi + rax]
    vfmadd231ps zmm0, zmm4, zmm4
    add         rax, 64
    cmp         rax, r9
    jb          ASMIE_L(a512_rms_p1_16)

ASMIE_L(a512_rms_p1_tail):
    test        r10d, r10d
    jz          ASMIE_L(a512_rms_p1_hsum)
    vmovups     zmm4 {k1}{z}, zmmword ptr [rsi + rax]
    vfmadd231ps zmm0, zmm4, zmm4

ASMIE_L(a512_rms_p1_hsum):
    vextractf64x4 ymm1, zmm0, 1
    vaddps      ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0

    /* Exact IEEE-754 inv_rms = (mean_sq > 0) ? (1.0f / sqrtf(mean_sq)) : 0.0f */
    vcvtsi2ss   xmm1, xmm1, rcx
    vdivss      xmm0, xmm0, xmm1
    vaddss      xmm0, xmm0, xmm8            /* mean_sq */
    vxorps      xmm2, xmm2, xmm2
    vucomiss    xmm0, xmm2
    jp          ASMIE_L(a512_rms_sqrt)      /* preserve NaN */
    jbe         ASMIE_L(a512_rms_zero_inv)  /* <= 0.0f -> 0.0f */
ASMIE_L(a512_rms_sqrt):
    vsqrtss     xmm0, xmm0, xmm0
    vmovss      xmm1, dword ptr [rip + ASMIE_L(a512_exp_one)]
    vdivss      xmm1, xmm1, xmm0
    jmp         ASMIE_L(a512_rms_bcast)
ASMIE_L(a512_rms_zero_inv):
    vxorps      xmm1, xmm1, xmm1
ASMIE_L(a512_rms_bcast):
    vbroadcastss zmm1, xmm1                 /* zmm1 = inv_rms */

    /* Pass 2: out[i] = x[i] * inv_rms * (w ? w[i] : 1.0f) */
    xor         rax, rax
    test        rdx, rdx
    jz          ASMIE_L(a512_rms_p2_nw_start)

    test        r8, r8
    jz          ASMIE_L(a512_rms_p2_rem16)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_rms_p2_64):
    vmulps      zmm4, zmm1, zmmword ptr [rsi + rax +   0]
    vmulps      zmm5, zmm1, zmmword ptr [rsi + rax +  64]
    vmulps      zmm6, zmm1, zmmword ptr [rsi + rax + 128]
    vmulps      zmm7, zmm1, zmmword ptr [rsi + rax + 192]
    vmulps      zmm4, zmm4, zmmword ptr [rdx + rax +   0]
    vmulps      zmm5, zmm5, zmmword ptr [rdx + rax +  64]
    vmulps      zmm6, zmm6, zmmword ptr [rdx + rax + 128]
    vmulps      zmm7, zmm7, zmmword ptr [rdx + rax + 192]
    vmovups     zmmword ptr [rdi + rax +   0], zmm4
    vmovups     zmmword ptr [rdi + rax +  64], zmm5
    vmovups     zmmword ptr [rdi + rax + 128], zmm6
    vmovups     zmmword ptr [rdi + rax + 192], zmm7
    add         rax, 256
    cmp         rax, r8
    jb          ASMIE_L(a512_rms_p2_64)

ASMIE_L(a512_rms_p2_rem16):
    cmp         rax, r9
    jae         ASMIE_L(a512_rms_p2_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_rms_p2_16):
    vmulps      zmm4, zmm1, zmmword ptr [rsi + rax]
    vmulps      zmm4, zmm4, zmmword ptr [rdx + rax]
    vmovups     zmmword ptr [rdi + rax], zmm4
    add         rax, 64
    cmp         rax, r9
    jb          ASMIE_L(a512_rms_p2_16)

ASMIE_L(a512_rms_p2_tail):
    test        r10d, r10d
    jz          ASMIE_L(a512_rms_done)
    vmovups     zmm4 {k1}{z}, zmmword ptr [rsi + rax]
    vmulps      zmm4, zmm4, zmm1
    vmovups     zmm5 {k1}{z}, zmmword ptr [rdx + rax]
    vmulps      zmm4, zmm4, zmm5
    vmovups     zmmword ptr [rdi + rax] {k1}, zmm4
    jmp         ASMIE_L(a512_rms_done)

    /* Unit-weight path when weight == NULL */
ASMIE_L(a512_rms_p2_nw_start):
    test        r8, r8
    jz          ASMIE_L(a512_rms_p2_nw_rem16)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_rms_p2_nw_64):
    vmulps      zmm4, zmm1, zmmword ptr [rsi + rax +   0]
    vmulps      zmm5, zmm1, zmmword ptr [rsi + rax +  64]
    vmulps      zmm6, zmm1, zmmword ptr [rsi + rax + 128]
    vmulps      zmm7, zmm1, zmmword ptr [rsi + rax + 192]
    vmovups     zmmword ptr [rdi + rax +   0], zmm4
    vmovups     zmmword ptr [rdi + rax +  64], zmm5
    vmovups     zmmword ptr [rdi + rax + 128], zmm6
    vmovups     zmmword ptr [rdi + rax + 192], zmm7
    add         rax, 256
    cmp         rax, r8
    jb          ASMIE_L(a512_rms_p2_nw_64)

ASMIE_L(a512_rms_p2_nw_rem16):
    cmp         rax, r9
    jae         ASMIE_L(a512_rms_p2_nw_tail)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_rms_p2_nw_16):
    vmulps      zmm4, zmm1, zmmword ptr [rsi + rax]
    vmovups     zmmword ptr [rdi + rax], zmm4
    add         rax, 64
    cmp         rax, r9
    jb          ASMIE_L(a512_rms_p2_nw_16)

ASMIE_L(a512_rms_p2_nw_tail):
    test        r10d, r10d
    jz          ASMIE_L(a512_rms_done)
    vmovups     zmm4 {k1}{z}, zmmword ptr [rsi + rax]
    vmulps      zmm4, zmm4, zmm1
    vmovups     zmmword ptr [rdi + rax] {k1}, zmm4

ASMIE_L(a512_rms_done):
    ASMIE_X64_EPILOGUE 0, 3, 1, 0
ASMIE_FUNC_END asmie_rmsnorm_f32_avx512

/* ============================================================================
 * 10. void asmie_fused_gate_up_swiglu_tq1_58_avx512(float *out,
 *         const void *w_gate_tiles, const void *w_up_tiles,
 *         const void *lut, size_t m, size_t k)
 *     512-bit AVX-512BW+VL lockstep 16-row T-MAC Register-LUT fusion:
 *       - Loads 128B of LUT ONCE and reuses for BOTH Gate & Up (512 MACs/iter!)
 *       - Zero register spills (exact 16-ZMM allocation zmm0..zmm15!)
 *       - Inline 16-wide AVX-512F Cody-Waite degree-6 SwiGLU + masked k1 tail!
 *     ARG1=rdi(out), ARG2=rsi(w_gate), ARG3=rdx(w_up), ARG4=rcx(lut),
 *     ARG5=r8(m), ARG6=r9(k)
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_fused_gate_up_swiglu_tq1_58_avx512
    ASMIE_X64_PROLOGUE 6, 2, 10, 1, 0       /* rbx, rbp; xmm6..xmm15 */

    test        r8, r8
    jz          ASMIE_L(a512_fgus_tq_done)

    mov         rbp, r9
    shr         rbp, 7                      /* nb = k / 128 */
    vmovdqa64   zmm6, zmmword ptr [rip + ASMIE_L(a512_mask_0f)]
    vmovdqa64   zmm7, zmmword ptr [rip + ASMIE_L(a512_ones_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(a512_fgus_tq_strip):
    vpxord      zmm0, zmm0, zmm0            /* 16 x FP32 gate acc (rows 0..15) */
    vpxord      zmm1, zmm1, zmm1            /* 16 x FP32 up   acc (rows 0..15) */

    mov         rax, rcx                    /* r_lut = lut_base */
    mov         rbx, rbp                    /* b_rem = nb */
    test        rbx, rbx
    jz          ASMIE_L(a512_fgus_tq_act)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_fgus_tq_kblk):
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rsi + ASMIE_SIZEOF_TILE_TQ1_58 + 256]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58]
    prefetcht0  [rdx + ASMIE_SIZEOF_TILE_TQ1_58 + 256]

    vpxord      zmm2, zmm2, zmm2            /* gate i16 rows 0..7  */
    vpxord      zmm3, zmm3, zmm3            /* gate i16 rows 8..15 */
    vpxord      zmm4, zmm4, zmm4            /* up   i16 rows 0..7  */
    vpxord      zmm5, zmm5, zmm5            /* up   i16 rows 8..15 */
    xor         r10d, r10d                  /* w_off: 0..512 step 64 */
    xor         r11d, r11d                  /* l_off: 0..1024 step 128 */

ASMIE_ALIGN_LOOP
ASMIE_L(a512_fgus_tq_g8):
    /* Load 128B of LUT ONCE and reuse across BOTH Gate and Up tiles! */
    vmovdqu64   ymm8,  ymmword ptr [rax + r11 +  0]
    vinserti64x4 zmm8, zmm8, ymmword ptr [rax + r11 + 64], 1
    vmovdqu64   ymm9,  ymmword ptr [rax + r11 + 32]
    vinserti64x4 zmm9, zmm9, ymmword ptr [rax + r11 + 96], 1

    /* Gate tile: 256 ternary MACs */
    vmovdqu64   zmm10, zmmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_QS + r10]
    vpandd      zmm11, zmm10, zmm6
    vpsrlw      zmm12, zmm10, 4
    vpandd      zmm12, zmm12, zmm6
    vpshufb     zmm13, zmm8,  zmm11
    vpshufb     zmm14, zmm9,  zmm12
    vpunpcklbw  zmm10, zmm13, zmm14
    vpunpckhbw  zmm15, zmm13, zmm14
    vpmaddubsw  zmm10, zmm7,  zmm10
    vpmaddubsw  zmm15, zmm7,  zmm15
    vpaddw      zmm2,  zmm2,  zmm10
    vpaddw      zmm3,  zmm3,  zmm15

    /* Up tile: 256 ternary MACs reusing zmm8 & zmm9! */
    vmovdqu64   zmm10, zmmword ptr [rdx + ASMIE_OFF_TQ1_58_TILE_QS + r10]
    vpandd      zmm11, zmm10, zmm6
    vpsrlw      zmm12, zmm10, 4
    vpandd      zmm12, zmm12, zmm6
    vpshufb     zmm13, zmm8,  zmm11
    vpshufb     zmm14, zmm9,  zmm12
    vpunpcklbw  zmm10, zmm13, zmm14
    vpunpckhbw  zmm15, zmm13, zmm14
    vpmaddubsw  zmm10, zmm7,  zmm10
    vpmaddubsw  zmm15, zmm7,  zmm15
    vpaddw      zmm4,  zmm4,  zmm10
    vpaddw      zmm5,  zmm5,  zmm15

    add         r10, 64
    add         r11, 128
    cmp         r10, 512
    jb          ASMIE_L(a512_fgus_tq_g8)

    /* Collapse 4x128b lanes -> 16 x i16 -> 16 x FP32 FMA for Gate & Up */
    vbroadcastss zmm12, dword ptr [rax + ASMIE_OFF_TQ1_58_LUT_D]

    vextracti64x4 ymm10, zmm2, 1
    vpaddw      ymm2, ymm2, ymm10
    vextracti128 xmm10, ymm2, 1
    vpaddw      xmm2, xmm2, xmm10
    vextracti64x4 ymm11, zmm3, 1
    vpaddw      ymm3, ymm3, ymm11
    vextracti128 xmm11, ymm3, 1
    vpaddw      xmm3, xmm3, xmm11
    vinserti128 ymm2, ymm2, xmm3, 1
    vpmovsxwd   zmm2, ymm2
    vcvtdq2ps   zmm2, zmm2
    vcvtph2ps   zmm11, ymmword ptr [rsi + ASMIE_OFF_TQ1_58_TILE_D]
    vmulps      zmm11, zmm11, zmm12
    vfmadd231ps zmm0,  zmm2,  zmm11

    vextracti64x4 ymm10, zmm4, 1
    vpaddw      ymm4, ymm4, ymm10
    vextracti128 xmm10, ymm4, 1
    vpaddw      xmm4, xmm4, xmm10
    vextracti64x4 ymm11, zmm5, 1
    vpaddw      ymm5, ymm5, ymm11
    vextracti128 xmm11, ymm5, 1
    vpaddw      xmm5, xmm5, xmm11
    vinserti128 ymm4, ymm4, xmm5, 1
    vpmovsxwd   zmm4, ymm4
    vcvtdq2ps   zmm4, zmm4
    vcvtph2ps   zmm11, ymmword ptr [rdx + ASMIE_OFF_TQ1_58_TILE_D]
    vmulps      zmm11, zmm11, zmm12
    vfmadd231ps zmm1,  zmm4,  zmm11

    add         rsi, ASMIE_SIZEOF_TILE_TQ1_58
    add         rdx, ASMIE_SIZEOF_TILE_TQ1_58
    add         rax, ASMIE_SIZEOF_LUT_TQ1_58
    dec         rbx
    jnz         ASMIE_L(a512_fgus_tq_kblk)

ASMIE_L(a512_fgus_tq_act):
    /* 16-wide AVX-512F Cody-Waite Degree-6 SwiGLU: (zmm0 * zmm1) / (1 + exp(-zmm0))
     * Uses vpxord (pure AVX-512F, zero AVX-512DQ dependency!) */
    vpxord      zmm10, zmm0,  zmmword ptr [rip + ASMIE_L(a512_signbit)]
    vmaxps      zmm10, zmm10, zmmword ptr [rip + ASMIE_L(a512_exp_lo)]
    vminps      zmm10, zmm10, zmmword ptr [rip + ASMIE_L(a512_exp_hi)]
    vmovaps     zmm11, zmmword ptr [rip + ASMIE_L(a512_exp_magic)]
    vfmadd231ps zmm11, zmm10, zmmword ptr [rip + ASMIE_L(a512_exp_log2e)]
    vsubps      zmm12, zmm11, zmmword ptr [rip + ASMIE_L(a512_exp_magic)]
    vpaddd      zmm11, zmm11, zmmword ptr [rip + ASMIE_L(a512_exp_bias127)]
    vpslld      zmm11, zmm11, 23
    vfnmadd231ps zmm10, zmm12, zmmword ptr [rip + ASMIE_L(a512_exp_ln2_hi)]
    vfnmadd231ps zmm10, zmm12, zmmword ptr [rip + ASMIE_L(a512_exp_ln2_lo)]
    vmovaps     zmm13, zmmword ptr [rip + ASMIE_L(a512_exp_c6)]
    vfmadd213ps zmm13, zmm10, zmmword ptr [rip + ASMIE_L(a512_exp_c5)]
    vfmadd213ps zmm13, zmm10, zmmword ptr [rip + ASMIE_L(a512_exp_c4)]
    vfmadd213ps zmm13, zmm10, zmmword ptr [rip + ASMIE_L(a512_exp_c3)]
    vfmadd213ps zmm13, zmm10, zmmword ptr [rip + ASMIE_L(a512_exp_c2)]
    vfmadd213ps zmm13, zmm10, zmmword ptr [rip + ASMIE_L(a512_exp_one)]
    vfmadd213ps zmm13, zmm10, zmmword ptr [rip + ASMIE_L(a512_exp_one)]
    vmulps      zmm13, zmm13, zmm11
    vaddps      zmm13, zmm13, zmmword ptr [rip + ASMIE_L(a512_exp_one)]
    vmulps      zmm0,  zmm0,  zmm1
    vdivps      zmm0,  zmm0,  zmm13

    cmp         r8, 16
    jb          ASMIE_L(a512_fgus_tq_tail)

    vmovups     zmmword ptr [rdi], zmm0
    add         rdi, 64
    sub         r8, 16
    jnz         ASMIE_L(a512_fgus_tq_strip)
    jmp         ASMIE_L(a512_fgus_tq_done)

ASMIE_L(a512_fgus_tq_tail):
    mov         ecx, r8d
    mov         eax, 1
    shl         eax, cl
    dec         eax
    kmovw       k1, eax
    vmovups     zmmword ptr [rdi] {k1}, zmm0

ASMIE_L(a512_fgus_tq_done):
    ASMIE_X64_EPILOGUE 2, 10, 1, 0
ASMIE_FUNC_END asmie_fused_gate_up_swiglu_tq1_58_avx512

/* ----------------------------------------------------------------------------
 * Read-only 64-byte aligned constants
 * ---------------------------------------------------------------------------- */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_64
ASMIE_L(a512_mask_0f):
    .fill 64, 1, 0x0F
ASMIE_L(a512_ones_u8):
    .fill 64, 1, 0x01
ASMIE_L(a512_eight_u8):
    .fill 64, 1, 0x08
ASMIE_L(a512_signbit):
    .fill 16, 4, 0x80000000
ASMIE_L(a512_exp_lo):
    .fill 16, 4, ASMIE_EXPF_LO_HEX
ASMIE_L(a512_exp_hi):
    .fill 16, 4, ASMIE_EXPF_HI_HEX
ASMIE_L(a512_exp_log2e):
    .fill 16, 4, ASMIE_EXPF_LOG2E_HEX
ASMIE_L(a512_exp_magic):
    .fill 16, 4, ASMIE_EXPF_MAGIC_HEX
ASMIE_L(a512_exp_ln2_hi):
    .fill 16, 4, ASMIE_EXPF_LN2_HI_HEX
ASMIE_L(a512_exp_ln2_lo):
    .fill 16, 4, ASMIE_EXPF_LN2_LO_HEX
ASMIE_L(a512_exp_c6):
    .fill 16, 4, ASMIE_EXPF_C6_HEX
ASMIE_L(a512_exp_c5):
    .fill 16, 4, ASMIE_EXPF_C5_HEX
ASMIE_L(a512_exp_c4):
    .fill 16, 4, ASMIE_EXPF_C4_HEX
ASMIE_L(a512_exp_c3):
    .fill 16, 4, ASMIE_EXPF_C3_HEX
ASMIE_L(a512_exp_c2):
    .fill 16, 4, ASMIE_EXPF_C2_HEX
ASMIE_L(a512_exp_one):
    .fill 16, 4, ASMIE_EXPF_ONE_HEX
ASMIE_L(a512_exp_bias127):
    .fill 16, 4, ASMIE_EXPF_BIAS_INT

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
