/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_avx512.S
 *
 * Runtime-dispatched x86-64 AVX-512F + AVX-512BW + AVX-512VL + AVX-512 VNNI
 * microkernels (assembled into the universal single binary; ONLY dispatched
 * when CPUID + XGETBV confirm full OS ZMM/opmask support!):
 *
 *   - asmie_vec_dot_f32_avx512             : 64 floats/iter + masked k1 tail
 *   - asmie_gemv_f32_avx512                : 4-row ZMM + software prefetch + k1 tail
 *   - asmie_vec_dot_q8_0_q8_0_avx512_vnni  : EVEX vpdpbusd integer dot
 *   - asmie_vec_dot_q4_0_q8_0_avx512_vnni  : Zero-vpsignb EVEX vpdpbusd!
 *   - asmie_gemv_tq1_58_lut_avx512         : 512-bit ZMM vpshufb T-MAC (256 MACs/iter!)
 *   - asmie_vec_add_f32_avx512             : 64 floats/iter + masked k1 tail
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

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
