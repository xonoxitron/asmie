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
 *    True 512-bit ZMM AVX-512 VNNI `vpdpbusd`:
 *      - Processes 2 blocks (64 MACs!) per ZMM vpdpbusd instruction!
 *      - AVX-512BW sign-flip: vpabsb + vpcmpb k1 (w < 0) + vpsubb {k1}!
 *      - Clean 1-block odd tail via YMM vpdpbusd.
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q8_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 4, 0, 2, 1, 0        /* xmm6..xmm7; zmm16..zmm23 volatile */

    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm16, zmm16, zmm16         /* zero vector for vpcmpb/vpsubb */
    shr         rcx, 5                      /* nb = n / 32 */
    test        rcx, rcx
    jz          ASMIE_L(vnni_q8_done)

    cmp         rcx, 2
    jb          ASMIE_L(vnni_q8_b1)

ASMIE_ALIGN_LOOP
ASMIE_L(vnni_q8_b2):
    /* Load 2 consecutive Q8_0 blocks (64 weights + 64 activations) into ZMM! */
    vmovdqu     ymm1, ymmword ptr [rsi + ASMIE_OFF_Q8_0_QS]
    vinserti64x4 zmm1, zmm1, ymmword ptr [rsi + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS], 1
    vmovdqu     ymm2, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vinserti64x4 zmm2, zmm2, ymmword ptr [rdx + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS], 1

    vpabsb      zmm3, zmm1                  /* 64 x |w| u8 in [0..128] */
    vpcmpb      k1, zmm1, zmm16, 1          /* k1 = (w < 0) */
    vpsubb      zmm2 {k1}, zmm16, zmm2      /* sign(w) * x in [-127..127] */
    vpxord      zmm4, zmm4, zmm4
    vpdpbusd    zmm4, zmm3, zmm2            /* 16 x s32 (64 MACs in 1 ZMM op!) */
    vcvtdq2ps   zmm4, zmm4

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rsi + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         r8d, 16
    or          eax, r8d
    vmovd       xmm5, eax
    vcvtph2ps   xmm5, xmm5                  /* [dw0, dw1, 0, 0] */

    movzx       eax, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         r8d, 16
    or          eax, r8d
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6                  /* [dx0, dx1, 0, 0] */
    vmulps      xmm5, xmm5, xmm6            /* [s0, s1, 0, 0] */

    vpshufd     xmm6, xmm5, 0x55            /* s1 */
    vbroadcastss ymm5, xmm5                 /* 8x s0 */
    vbroadcastss ymm6, xmm6                 /* 8x s1 */
    vinsertf64x4 zmm5, zmm5, ymm6, 1        /* [8x s0 | 8x s1] */
    vfmadd231ps zmm0, zmm4, zmm5

    add         rsi, 2 * ASMIE_SIZEOF_BLOCK_Q8_0
    add         rdx, 2 * ASMIE_SIZEOF_BLOCK_Q8_0
    sub         rcx, 2
    cmp         rcx, 2
    jae         ASMIE_L(vnni_q8_b2)

    test        rcx, rcx
    jz          ASMIE_L(vnni_q8_hsum)

ASMIE_L(vnni_q8_b1):
    vmovdqu     ymm1, ymmword ptr [rsi + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm2, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vpabsb      ymm3, ymm1
    vpcmpb      k1, ymm1, ymm16, 1
    vpsubb      ymm2 {k1}, ymm16, ymm2
    vpxord      ymm4, ymm4, ymm4
    vpdpbusd    ymm4, ymm3, ymm2
    vcvtdq2ps   ymm4, ymm4

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm5, eax
    vmovd       xmm6, r8d
    vcvtph2ps   xmm5, xmm5
    vcvtph2ps   xmm6, xmm6
    vmulss      xmm5, xmm5, xmm6
    vbroadcastss ymm5, xmm5
    vextractf64x4 ymm1, zmm0, 1
    vaddps      ymm0, ymm0, ymm1
    vfmadd231ps ymm0, ymm4, ymm5
    jmp         ASMIE_L(vnni_q8_hsum_ymm)

ASMIE_L(vnni_q8_hsum):
    vextractf64x4 ymm1, zmm0, 1
    vaddps      ymm0, ymm0, ymm1
ASMIE_L(vnni_q8_hsum_ymm):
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
 *    True 512-bit ZMM Zero-vpsignb AVX-512 VNNI `vpdpbusd`:
 *      Processes 2 blocks (64 weights!) per ZMM vpdpbusd instruction!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_vec_dot_q4_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 4, 0, 3, 1, 0        /* xmm6..xmm8 */

    vpxord      zmm0, zmm0, zmm0
    shr         rcx, 5
    test        rcx, rcx
    jz          ASMIE_L(vnni_q4_done)

    vmovdqa64   zmm1, zmmword ptr [rip + ASMIE_L(a512_mask_0f)]
    vmovdqa64   zmm2, zmmword ptr [rip + ASMIE_L(a512_eight_u8)]

    cmp         rcx, 2
    jb          ASMIE_L(vnni_q4_b1)

ASMIE_ALIGN_LOOP
ASMIE_L(vnni_q4_b2):
    vmovdqu     ymm3, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vinserti64x4 zmm3, zmm3, ymmword ptr [rdx + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS], 1

    /* Unpack block 0 -> ymm4, block 1 -> ymm5 -> combine into zmm4 (64 u8 nibbles!) */
    vmovdqu     xmm4, xmmword ptr [rsi + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm5, xmm4, 4
    vinserti128 ymm4, ymm4, xmm5, 1
    vmovdqu     xmm5, xmmword ptr [rsi + ASMIE_SIZEOF_BLOCK_Q4_0 + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm6, xmm5, 4
    vinserti128 ymm5, ymm5, xmm6, 1
    vinserti64x4 zmm4, zmm4, ymm5, 1
    vpandd      zmm4, zmm4, zmm1

    vpxord      zmm5, zmm5, zmm5
    vpdpbusd    zmm5, zmm4, zmm3            /* 64 MACs in 1 ZMM op! */
    vpxord      zmm6, zmm6, zmm6
    vpdpbusd    zmm6, zmm2, zmm3            /* 8*sum(x) in 1 ZMM op! */
    vpsubd      zmm5, zmm5, zmm6
    vcvtdq2ps   zmm5, zmm5

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q4_0_D]
    movzx       r8d, word ptr [rsi + ASMIE_SIZEOF_BLOCK_Q4_0 + ASMIE_OFF_Q4_0_D]
    shl         r8d, 16
    or          eax, r8d
    vmovd       xmm7, eax
    vcvtph2ps   xmm7, xmm7

    movzx       eax, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         r8d, 16
    or          eax, r8d
    vmovd       xmm8, eax
    vcvtph2ps   xmm8, xmm8
    vmulps      xmm7, xmm7, xmm8

    vpshufd     xmm8, xmm7, 0x55
    vbroadcastss ymm7, xmm7
    vbroadcastss ymm8, xmm8
    vinsertf64x4 zmm7, zmm7, ymm8, 1
    vfmadd231ps zmm0, zmm5, zmm7

    add         rsi, 2 * ASMIE_SIZEOF_BLOCK_Q4_0
    add         rdx, 2 * ASMIE_SIZEOF_BLOCK_Q8_0
    sub         rcx, 2
    cmp         rcx, 2
    jae         ASMIE_L(vnni_q4_b2)

    test        rcx, rcx
    jz          ASMIE_L(vnni_q4_hsum)

ASMIE_L(vnni_q4_b1):
    vmovdqu     ymm3, ymmword ptr [rdx + ASMIE_OFF_Q8_0_QS]
    vmovdqu     xmm4, xmmword ptr [rsi + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm5, xmm4, 4
    vinserti128 ymm4, ymm4, xmm5, 1
    vpand       ymm4, ymm4, ymm1

    vpxord      ymm5, ymm5, ymm5
    vpdpbusd    ymm5, ymm4, ymm3
    vpxord      ymm6, ymm6, ymm6
    vpdpbusd    ymm6, ymm2, ymm3
    vpsubd      ymm5, ymm5, ymm6
    vcvtdq2ps   ymm5, ymm5

    movzx       eax, word ptr [rsi + ASMIE_OFF_Q4_0_D]
    movzx       r8d, word ptr [rdx + ASMIE_OFF_Q8_0_D]
    vmovd       xmm7, eax
    vmovd       xmm8, r8d
    vcvtph2ps   xmm7, xmm7
    vcvtph2ps   xmm8, xmm8
    vmulss      xmm7, xmm7, xmm8
    vbroadcastss ymm7, xmm7
    vextractf64x4 ymm4, zmm0, 1
    vaddps      ymm0, ymm0, ymm4
    vfmadd231ps ymm0, ymm5, ymm7
    jmp         ASMIE_L(vnni_q4_hsum_ymm)

ASMIE_L(vnni_q4_hsum):
    vextractf64x4 ymm4, zmm0, 1
    vaddps      ymm0, ymm0, ymm4
ASMIE_L(vnni_q4_hsum_ymm):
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
 *    4-row True 512-bit ZMM AVX-512 VNNI `vpdpbusd` Q8_0 x Q8_0 GEMV:
 *      - Processes 2 blocks (64 weights x 4 rows = 256 MACs!) per iter in ZMM!
 *      - Computes |x| once in ZMM; uses AVX-512BW vpcmpb + vpsubb {k1}!
 *      - Clean 1-block odd tail via YMM.
 * ============================================================================ */
.macro _ASMIE_A512_GVQ8_ZMM_ROW row_reg, acc_zmm
    vmovdqu8    ymm17, ymmword ptr [\row_reg + rbp + ASMIE_OFF_Q8_0_QS]
    vinserti64x4 zmm17, zmm17, ymmword ptr [\row_reg + rbp + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS], 1
    vpabsb      zmm18, zmm17                /* |w| u8 in [0..128], exact for w=-128! */
    vpcmpb      k1, zmm17, zmm16, 1         /* k1 = (w < 0) */
    vmovdqa64   zmm19, zmm5                 /* x in [-127..127] */
    vpsubb      zmm19 {k1}, zmm16, zmm19    /* sign(w) * x (exact, zero overflow!) */
    vpxord      zmm23, zmm23, zmm23
    vpdpbusd    zmm23, zmm18, zmm19         /* 64 MACs in 1 ZMM op! */
    vcvtdq2ps   zmm23, zmm23

    movzx       eax, word ptr [\row_reg + rbp + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [\row_reg + rbp + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         r8d, 16
    or          eax, r8d
    vmovd       xmm20, eax
    vcvtph2ps   xmm20, xmm20
    vmulps      xmm20, xmm20, xmm21         /* xmm21 = [dx0, dx1, 0, 0] */
    vpshufd     xmm22, xmm20, 0x55
    vbroadcastss ymm20, xmm20
    vbroadcastss ymm22, xmm22
    vinsertf64x4 zmm20, zmm20, ymm22, 1
    vfmadd231ps \acc_zmm, zmm23, zmm20
.endm

.macro _ASMIE_A512_GVQ8_ROW row_reg, sc_off, acc_ymm
    vmovdqu     ymm8,  ymmword ptr [\row_reg + rbp + ASMIE_OFF_Q8_0_QS]
    vpabsb      ymm9,  ymm8
    vpcmpb      k2, ymm8, ymm16, 1
    vmovdqa     ymm10, ymm5
    vpsubb      ymm10 {k2}, ymm16, ymm10
    vpxord      ymm11, ymm11, ymm11
    vpdpbusd    ymm11, ymm9,  ymm10
    vcvtdq2ps   ymm11, ymm11
    vbroadcastss ymm12, dword ptr [rsp + (\sc_off)]
    vfmadd231ps \acc_ymm, ymm11, ymm12
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 5, 6, 7, 1, 16       /* rbx,rbp,r12..r15; xmm6..xmm12; zmm16..22 volatile */

    test        rcx, rcx
    jz          ASMIE_L(a512_gvq8_done)

    vpxord      zmm16, zmm16, zmm16         /* zero vector */
    mov         r12, r8
    shr         r12, 5                      /* nb = k / 32 */
    imul        r9,  r12, ASMIE_SIZEOF_BLOCK_Q8_0

    cmp         rcx, 4
    jb          ASMIE_L(a512_gvq8_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq8_r4):
    mov         r10, rsi
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]
    lea         r14, [rbx + r9]

    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    vpxord      zmm2, zmm2, zmm2
    vpxord      zmm3, zmm3, zmm3

    xor         rbp, rbp
    mov         r13, r12
    cmp         r13, 2
    jb          ASMIE_L(a512_gvq8_r4_b1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq8_r4_b2):
    prefetcht0  [r10 + rbp + 544]
    prefetcht0  [r11 + rbp + 544]
    prefetcht0  [rbx + rbp + 544]
    prefetcht0  [r14 + rbp + 544]

    /* Load 2 x blocks (64 bytes) ONCE into zmm5, [dx0,dx1] in xmm21! */
    vmovdqu     ymm5, ymmword ptr [rdx + rbp + ASMIE_OFF_Q8_0_QS]
    vinserti64x4 zmm5, zmm5, ymmword ptr [rdx + rbp + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS], 1

    movzx       eax, word ptr [rdx + rbp + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rdx + rbp + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         r8d, 16
    or          eax, r8d
    vmovd       xmm21, eax
    vcvtph2ps   xmm21, xmm21

    _ASMIE_A512_GVQ8_ZMM_ROW r10, zmm0
    _ASMIE_A512_GVQ8_ZMM_ROW r11, zmm1
    _ASMIE_A512_GVQ8_ZMM_ROW rbx, zmm2
    _ASMIE_A512_GVQ8_ZMM_ROW r14, zmm3

    add         rbp, 2 * ASMIE_SIZEOF_BLOCK_Q8_0
    sub         r13, 2
    cmp         r13, 2
    jae         ASMIE_L(a512_gvq8_r4_b2)

ASMIE_L(a512_gvq8_r4_b1_chk):
    vextractf64x4 ymm4, zmm0, 1
    vaddps      ymm0, ymm0, ymm4
    vextractf64x4 ymm4, zmm1, 1
    vaddps      ymm1, ymm1, ymm4
    vextractf64x4 ymm4, zmm2, 1
    vaddps      ymm2, ymm2, ymm4
    vextractf64x4 ymm4, zmm3, 1
    vaddps      ymm3, ymm3, ymm4

    test        r13, r13
    jz          ASMIE_L(a512_gvq8_r4_hsum)

    /* Odd trailing block */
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
    vpabsb      ymm9,  ymm8
    vpcmpb      k2, ymm8, ymm16, 1
    vpsubb      ymm5 {k2}, ymm16, ymm5
    vpxord      ymm11, ymm11, ymm11
    vpdpbusd    ymm11, ymm9,  ymm5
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
 *    4-row True 512-bit ZMM Zero-vpsignb AVX-512 VNNI `vpdpbusd` Q4_0 GEMV:
 *      - Processes 2 blocks (64 weights x 4 rows = 256 MACs!) per iter in ZMM!
 *      - Clean 1-block odd tail via YMM.
 * ============================================================================ */
.macro _ASMIE_A512_GVQ4_ZMM_ROW row_reg, acc_zmm
    vmovdqu8    xmm17, xmmword ptr [\row_reg + rbp + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm18, xmm17, 4
    vinserti32x4 ymm17, ymm17, xmm18, 1
    vmovdqu8    xmm18, xmmword ptr [\row_reg + rbp + ASMIE_SIZEOF_BLOCK_Q4_0 + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm20, xmm18, 4
    vinserti32x4 ymm18, ymm18, xmm20, 1
    vinserti64x4 zmm17, zmm17, ymm18, 1
    vpandd      zmm17, zmm17, zmm13         /* 64 u8 nibbles in [0..15] */

    vpxord      zmm18, zmm18, zmm18
    vpdpbusd    zmm18, zmm17, zmm5          /* 64 MACs in 1 ZMM op! */
    vpsubd      zmm18, zmm18, zmm6          /* subtract 8*sum(x) */
    vcvtdq2ps   zmm18, zmm18

    movzx       eax, word ptr [\row_reg + rbp + ASMIE_OFF_Q4_0_D]
    movzx       r8d, word ptr [\row_reg + rbp + ASMIE_SIZEOF_BLOCK_Q4_0 + ASMIE_OFF_Q4_0_D]
    shl         r8d, 16
    or          eax, r8d
    vmovd       xmm20, eax
    vcvtph2ps   xmm20, xmm20
    vmulps      xmm20, xmm20, xmm21         /* xmm21 = [dx0, dx1, 0, 0] */
    vpshufd     xmm22, xmm20, 0x55
    vbroadcastss ymm20, xmm20
    vbroadcastss ymm22, xmm22
    vinsertf64x4 zmm20, zmm20, ymm22, 1
    vfmadd231ps \acc_zmm, zmm18, zmm20
.endm

.macro _ASMIE_A512_GVQ4_ROW row_reg, sc_off, acc_ymm
    vmovdqu     xmm8,  xmmword ptr [\row_reg + rbp + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm9,  xmm8,  4
    vinserti128 ymm8,  ymm8,  xmm9, 1
    vpand       ymm8,  ymm8,  ymm13
    vpxord      ymm10, ymm10, ymm10
    vpdpbusd    ymm10, ymm8,  ymm5
    vpsubd      ymm10, ymm10, ymm6
    vcvtdq2ps   ymm10, ymm10
    vbroadcastss ymm11, dword ptr [rsp + (\sc_off)]
    vfmadd231ps \acc_ymm, ymm10, ymm11
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 5, 6, 9, 1, 16       /* rbx,rbp,r12..r15; xmm6..xmm14 */

    test        rcx, rcx
    jz          ASMIE_L(a512_gvq4_done)

    mov         r12, r8
    shr         r12, 5
    imul        r9,  r12, ASMIE_SIZEOF_BLOCK_Q4_0

    vmovdqa64   zmm13, zmmword ptr [rip + ASMIE_L(a512_mask_0f)]
    vmovdqa64   zmm14, zmmword ptr [rip + ASMIE_L(a512_eight_u8)]

    cmp         rcx, 4
    jb          ASMIE_L(a512_gvq4_r1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq4_r4):
    mov         r10, rsi
    lea         r11, [r10 + r9]
    lea         rbx, [r11 + r9]
    lea         r14, [rbx + r9]

    vpxord      zmm0, zmm0, zmm0
    vpxord      zmm1, zmm1, zmm1
    vpxord      zmm2, zmm2, zmm2
    vpxord      zmm3, zmm3, zmm3

    xor         rbp, rbp
    xor         r15, r15
    mov         r13, r12
    cmp         r13, 2
    jb          ASMIE_L(a512_gvq4_r4_b1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(a512_gvq4_r4_b2):
    prefetcht0  [r10 + rbp + 576]
    prefetcht0  [r11 + rbp + 576]
    prefetcht0  [rbx + rbp + 576]
    prefetcht0  [r14 + rbp + 576]

    /* Load 2 x blocks (64B) ONCE, precompute 64B xbias ONCE in ZMM! */
    vmovdqu     ymm5, ymmword ptr [rdx + r15 + ASMIE_OFF_Q8_0_QS]
    vinserti64x4 zmm5, zmm5, ymmword ptr [rdx + r15 + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS], 1
    vpxord      zmm6, zmm6, zmm6
    vpdpbusd    zmm6, zmm14, zmm5

    movzx       eax, word ptr [rdx + r15 + ASMIE_OFF_Q8_0_D]
    movzx       r8d, word ptr [rdx + r15 + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         r8d, 16
    or          eax, r8d
    vmovd       xmm21, eax
    vcvtph2ps   xmm21, xmm21

    _ASMIE_A512_GVQ4_ZMM_ROW r10, zmm0
    _ASMIE_A512_GVQ4_ZMM_ROW r11, zmm1
    _ASMIE_A512_GVQ4_ZMM_ROW rbx, zmm2
    _ASMIE_A512_GVQ4_ZMM_ROW r14, zmm3

    add         rbp, 2 * ASMIE_SIZEOF_BLOCK_Q4_0
    add         r15, 2 * ASMIE_SIZEOF_BLOCK_Q8_0
    sub         r13, 2
    cmp         r13, 2
    jae         ASMIE_L(a512_gvq4_r4_b2)

ASMIE_L(a512_gvq4_r4_b1_chk):
    vextractf64x4 ymm4, zmm0, 1
    vaddps      ymm0, ymm0, ymm4
    vextractf64x4 ymm4, zmm1, 1
    vaddps      ymm1, ymm1, ymm4
    vextractf64x4 ymm4, zmm2, 1
    vaddps      ymm2, ymm2, ymm4
    vextractf64x4 ymm4, zmm3, 1
    vaddps      ymm3, ymm3, ymm4

    test        r13, r13
    jz          ASMIE_L(a512_gvq4_r4_hsum)

    vmovdqu     ymm5, ymmword ptr [rdx + r15 + ASMIE_OFF_Q8_0_QS]
    vpxord      ymm6, ymm6, ymm6
    vpdpbusd    ymm6, ymm14, ymm5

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

/* ============================================================================
 * 11. void asmie_gemm_tiled_f32_avx512(float *c, const void *a, const void *b,
 *                                      const asmie_gemm_params_t *p)
 *     Flagship 14x32 AVX-512F Register-Blocked GEMM:
 *       - Uses zmm0..zmm27 (28 ZMM = 448 FP32 accumulators in registers!)
 *       - L1d B_pack[KC=24][32] = 3072B (< 4KB Win64 guard page safe!)
 *       - Masked k1/k2 epilogue handles ANY N cleanly with zero scalar tail!
 *       - Supports mr=14, 7, 4, 1 (zero M<14 cliff!) and ASMIE_GEMM_FLAG_ACCUM.
 *
 *     Stack layout (3328 bytes, 16B aligned):
 *       [rsp +    0..3071]: float b_pack[24][32] (128B per k-step)
 *       [rsp + 3072..3183]: a_ptrs[14] (112B)
 *       [rsp + 3184..3295]: c_ptrs[14] (112B)
 *       [rsp + 3296]: uint32_t m_rem | [3300]: n_total | [3304]: k_total | [3308]: flags
 *       [rsp + 3312]: uint64_t lda | [3320]: ldb (ldc in r15, b_base in r14)
 * ============================================================================ */
.macro A512_GF32_ZERO_PAIR r_idx, mr, za, zb
    .if \r_idx < \mr
        vpxord  \za, \za, \za
        vpxord  \zb, \zb, \zb
    .endif
.endm

.macro A512_GF32_FMA_PAIR r_idx, mr, za, zb
    .if \r_idx < \mr
        mov          r10, qword ptr [rsp + 3072 + (\r_idx)*8]
        vbroadcastss zmm30, dword ptr [r10 + r9*4]
        vfmadd231ps  \za, zmm30, zmm28
        vfmadd231ps  \zb, zmm30, zmm29
    .endif
.endm

.macro A512_GF32_STORE_PAIR r_idx, mr, za, zb
    .if \r_idx < \mr
        mov     r10, qword ptr [rsp + 3184 + (\r_idx)*8]
        vmovups zmmword ptr [r10 + r12*4 +  0] {k1}, \za
        vmovups zmmword ptr [r10 + r12*4 + 64] {k2}, \zb
    .endif
.endm

.macro A512_GF32_ACC_PAIR r_idx, mr, za, zb
    .if \r_idx < \mr
        mov     r10, qword ptr [rsp + 3184 + (\r_idx)*8]
        vaddps  \za {k1}, \za, zmmword ptr [r10 + r12*4 +  0]
        vaddps  \zb {k2}, \zb, zmmword ptr [r10 + r12*4 + 64]
        vmovups zmmword ptr [r10 + r12*4 +  0] {k1}, \za
        vmovups zmmword ptr [r10 + r12*4 + 64] {k2}, \zb
    .endif
.endm

.macro A512_GF32_PANEL mr, lbl
    /* Fill a_ptrs[0..mr-1] and c_ptrs[0..mr-1]; advance rsi (a_cur) and rdi (c_cur) */
    mov         r10, qword ptr [rsp + 3312] /* lda */
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13
      .if \idx < \mr
        mov     qword ptr [rsp + 3072 + (\idx)*8], rsi
        mov     qword ptr [rsp + 3184 + (\idx)*8], rdi
        add     rsi, r10
        add     rdi, r15                    /* ldc */
      .endif
    .endr

    xor         r12, r12                    /* n0 = 0, 32, 64, ... */
ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_nloop):
    mov         r13d, dword ptr [rsp + 3300]
    sub         r13, r12                    /* nr = min(32, n - n0) */
    cmp         r13, 32
    jbe         ASMIE_L(\lbl\()_nr_ok)
    mov         r13d, 32
ASMIE_L(\lbl\()_nr_ok):
    /* Build opmasks k1 (cols 0..15) and k2 (cols 16..31) */
    mov         eax, 0xFFFF
    cmp         r13, 16
    jae         ASMIE_L(\lbl\()_k1_full)
    mov         ecx, r13d
    mov         eax, 1
    shl         eax, cl
    dec         eax
ASMIE_L(\lbl\()_k1_full):
    kmovw       k1, eax
    xor         eax, eax
    cmp         r13, 16
    jbe         ASMIE_L(\lbl\()_k2_set)
    lea         ecx, [r13d - 16]
    cmp         ecx, 16
    jb          ASMIE_L(\lbl\()_k2_part)
    mov         eax, 0xFFFF
    jmp         ASMIE_L(\lbl\()_k2_set)
ASMIE_L(\lbl\()_k2_part):
    mov         eax, 1
    shl         eax, cl
    dec         eax
ASMIE_L(\lbl\()_k2_set):
    kmovw       k2, eax

    /* Zero 2*mr ZMM accumulators (zmm0 .. zmm(2*mr-1)) */
    A512_GF32_ZERO_PAIR  0, \mr, zmm0,  zmm1
    A512_GF32_ZERO_PAIR  1, \mr, zmm2,  zmm3
    A512_GF32_ZERO_PAIR  2, \mr, zmm4,  zmm5
    A512_GF32_ZERO_PAIR  3, \mr, zmm6,  zmm7
    A512_GF32_ZERO_PAIR  4, \mr, zmm8,  zmm9
    A512_GF32_ZERO_PAIR  5, \mr, zmm10, zmm11
    A512_GF32_ZERO_PAIR  6, \mr, zmm12, zmm13
    A512_GF32_ZERO_PAIR  7, \mr, zmm14, zmm15
    A512_GF32_ZERO_PAIR  8, \mr, zmm16, zmm17
    A512_GF32_ZERO_PAIR  9, \mr, zmm18, zmm19
    A512_GF32_ZERO_PAIR 10, \mr, zmm20, zmm21
    A512_GF32_ZERO_PAIR 11, \mr, zmm22, zmm23
    A512_GF32_ZERO_PAIR 12, \mr, zmm24, zmm25
    A512_GF32_ZERO_PAIR 13, \mr, zmm26, zmm27

    xor         rbp, rbp                    /* k0 = 0, 24, 48, ... */
    cmp         dword ptr [rsp + 3304], 0
    je          ASMIE_L(\lbl\()_kdone)
ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_kblk):
    mov         ebx, dword ptr [rsp + 3304]
    sub         rbx, rbp                    /* kc = min(24, k - k0) */
    cmp         rbx, 24
    jbe         ASMIE_L(\lbl\()_kc_ok)
    mov         ebx, 24
ASMIE_L(\lbl\()_kc_ok):

    /* Transpose B[n0..n0+nr-1][k0..k0+kc-1] -> b_pack[0..kc-1][0..31] on stack */
    mov         r10, r12
    imul        r10, qword ptr [rsp + 3320] /* n0 * ldb */
    add         r10, r14                    /* b_base + n0*ldb */
    lea         r10, [r10 + rbp*4]          /* &B[n0][k0] */
    xor         r8, r8                      /* j = 0..nr-1 */
ASMIE_L(\lbl\()_pack_j):
    xor         r9, r9                      /* kk = 0..kc-1 */
    lea         r11, [rsp + r8*4]
ASMIE_L(\lbl\()_pack_k):
    mov         eax, dword ptr [r10 + r9*4]
    mov         dword ptr [r11], eax
    add         r11, 128
    inc         r9
    cmp         r9, rbx
    jb          ASMIE_L(\lbl\()_pack_k)
    add         r10, qword ptr [rsp + 3320]
    inc         r8
    cmp         r8, r13
    jb          ASMIE_L(\lbl\()_pack_j)

    /* Core 14x32 (or mr x 32) FMA micro-kernel over kc steps! */
    lea         r8, [rsp + 0]               /* b_pack ptr */
    mov         r9, rbp                     /* k_idx = k0 */
    lea         r11, [rbp + rbx]            /* k_end = k0 + kc */
ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_fma):
    vmovups     zmm28 {k1}{z}, zmmword ptr [r8 +  0]
    vmovups     zmm29 {k2}{z}, zmmword ptr [r8 + 64]
    A512_GF32_FMA_PAIR  0, \mr, zmm0,  zmm1
    A512_GF32_FMA_PAIR  1, \mr, zmm2,  zmm3
    A512_GF32_FMA_PAIR  2, \mr, zmm4,  zmm5
    A512_GF32_FMA_PAIR  3, \mr, zmm6,  zmm7
    A512_GF32_FMA_PAIR  4, \mr, zmm8,  zmm9
    A512_GF32_FMA_PAIR  5, \mr, zmm10, zmm11
    A512_GF32_FMA_PAIR  6, \mr, zmm12, zmm13
    A512_GF32_FMA_PAIR  7, \mr, zmm14, zmm15
    A512_GF32_FMA_PAIR  8, \mr, zmm16, zmm17
    A512_GF32_FMA_PAIR  9, \mr, zmm18, zmm19
    A512_GF32_FMA_PAIR 10, \mr, zmm20, zmm21
    A512_GF32_FMA_PAIR 11, \mr, zmm22, zmm23
    A512_GF32_FMA_PAIR 12, \mr, zmm24, zmm25
    A512_GF32_FMA_PAIR 13, \mr, zmm26, zmm27
    add         r8, 128
    inc         r9
    cmp         r9, r11
    jb          ASMIE_L(\lbl\()_fma)

    add         rbp, 24
    mov         eax, dword ptr [rsp + 3304]
    cmp         rbp, rax
    jb          ASMIE_L(\lbl\()_kblk)

ASMIE_L(\lbl\()_kdone):
    /* Store or accumulate mr x nr tile via masked k1/k2 ZMM stores! */
    test        dword ptr [rsp + 3308], 1
    jnz         ASMIE_L(\lbl\()_acc)
    A512_GF32_STORE_PAIR  0, \mr, zmm0,  zmm1
    A512_GF32_STORE_PAIR  1, \mr, zmm2,  zmm3
    A512_GF32_STORE_PAIR  2, \mr, zmm4,  zmm5
    A512_GF32_STORE_PAIR  3, \mr, zmm6,  zmm7
    A512_GF32_STORE_PAIR  4, \mr, zmm8,  zmm9
    A512_GF32_STORE_PAIR  5, \mr, zmm10, zmm11
    A512_GF32_STORE_PAIR  6, \mr, zmm12, zmm13
    A512_GF32_STORE_PAIR  7, \mr, zmm14, zmm15
    A512_GF32_STORE_PAIR  8, \mr, zmm16, zmm17
    A512_GF32_STORE_PAIR  9, \mr, zmm18, zmm19
    A512_GF32_STORE_PAIR 10, \mr, zmm20, zmm21
    A512_GF32_STORE_PAIR 11, \mr, zmm22, zmm23
    A512_GF32_STORE_PAIR 12, \mr, zmm24, zmm25
    A512_GF32_STORE_PAIR 13, \mr, zmm26, zmm27
    jmp         ASMIE_L(\lbl\()_nnext)
ASMIE_L(\lbl\()_acc):
    A512_GF32_ACC_PAIR  0, \mr, zmm0,  zmm1
    A512_GF32_ACC_PAIR  1, \mr, zmm2,  zmm3
    A512_GF32_ACC_PAIR  2, \mr, zmm4,  zmm5
    A512_GF32_ACC_PAIR  3, \mr, zmm6,  zmm7
    A512_GF32_ACC_PAIR  4, \mr, zmm8,  zmm9
    A512_GF32_ACC_PAIR  5, \mr, zmm10, zmm11
    A512_GF32_ACC_PAIR  6, \mr, zmm12, zmm13
    A512_GF32_ACC_PAIR  7, \mr, zmm14, zmm15
    A512_GF32_ACC_PAIR  8, \mr, zmm16, zmm17
    A512_GF32_ACC_PAIR  9, \mr, zmm18, zmm19
    A512_GF32_ACC_PAIR 10, \mr, zmm20, zmm21
    A512_GF32_ACC_PAIR 11, \mr, zmm22, zmm23
    A512_GF32_ACC_PAIR 12, \mr, zmm24, zmm25
    A512_GF32_ACC_PAIR 13, \mr, zmm26, zmm27
ASMIE_L(\lbl\()_nnext):
    add         r12, 32
    mov         eax, dword ptr [rsp + 3300]
    cmp         r12, rax
    jb          ASMIE_L(\lbl\()_nloop)
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_f32_avx512
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 3328    /* rbx, rbp, r12..r15; xmm6..xmm15; 3328B < 4KB! */

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    test        eax, eax
    jz          ASMIE_L(a512_gf32_done)
    mov         dword ptr [rsp + 3296], eax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    test        eax, eax
    jz          ASMIE_L(a512_gf32_done)
    mov         dword ptr [rsp + 3300], eax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    mov         dword ptr [rsp + 3304], eax
    mov         r8d, dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS]
    mov         dword ptr [rsp + 3308], r8d
    test        eax, eax
    jnz         ASMIE_L(a512_gf32_k_ok)
    test        r8d, 1
    jnz         ASMIE_L(a512_gf32_done)     /* k == 0 && ACCUM -> no-op */
ASMIE_L(a512_gf32_k_ok):

    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDA]
    mov         qword ptr [rsp + 3312], rax
    mov         rax, qword ptr [rcx + ASMIE_OFF_GEMM_LDB]
    mov         qword ptr [rsp + 3320], rax
    mov         r15, qword ptr [rcx + ASMIE_OFF_GEMM_LDC]
    mov         r14, rdx                    /* b_base */

ASMIE_L(a512_gf32_m14):
    cmp         dword ptr [rsp + 3296], 14
    jb          ASMIE_L(a512_gf32_m7)
    A512_GF32_PANEL 14, a512_f32_p14
    sub         dword ptr [rsp + 3296], 14
    jmp         ASMIE_L(a512_gf32_m14)

ASMIE_L(a512_gf32_m7):
    cmp         dword ptr [rsp + 3296], 7
    jb          ASMIE_L(a512_gf32_m4)
    A512_GF32_PANEL 7, a512_f32_p7
    sub         dword ptr [rsp + 3296], 7

ASMIE_L(a512_gf32_m4):
    cmp         dword ptr [rsp + 3296], 4
    jb          ASMIE_L(a512_gf32_m1)
    A512_GF32_PANEL 4, a512_f32_p4
    sub         dword ptr [rsp + 3296], 4

ASMIE_L(a512_gf32_m1):
    cmp         dword ptr [rsp + 3296], 1
    jb          ASMIE_L(a512_gf32_done)
    A512_GF32_PANEL 1, a512_f32_p1
    dec         dword ptr [rsp + 3296]
    jmp         ASMIE_L(a512_gf32_m1)

ASMIE_L(a512_gf32_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 3328
ASMIE_FUNC_END asmie_gemm_tiled_f32_avx512

/* ============================================================================
 * 12. void asmie_gemm_tiled_q8_0_q8_0_avx512_vnni(float *c, const void *a_q8,
 *                                                 const void *b_q8,
 *                                                 const asmie_gemm_params_t *p)
 *     True 512-bit ZMM VNNI Q8_0 x Q8_0 Prefill GEMM (mr=8, 4, 2, 1):
 *       - Unpacks 2 B blocks (64 weights) ONCE across mr tokens in ZMM!
 *       - 64 MACs per ZMM vpdpbusd instruction + clean 1-block odd tail!
 * ============================================================================ */
.macro A512_GQ8_STORE mr, ni_reg, lbl
    /* Collapse zmm0..zmm(mr-1) -> scalar floats via ymm8/xmm8 & store/accum C[t][ni] */
    test        dword ptr [rsp + 208], 1
    jnz         ASMIE_L(\lbl\()_acc)
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        vextractf64x4 ymm8, zmm\idx, 1
        vaddps        ymm8, ymm\idx, ymm8
        vextractf128  xmm9, ymm8, 1
        vaddps        xmm8, xmm8, xmm9
        vhaddps       xmm8, xmm8, xmm8
        vhaddps       xmm8, xmm8, xmm8
        mov           rax, qword ptr [rsp + 64 + (\idx)*8]
        vmovss        dword ptr [rax + \ni_reg*4], xmm8
      .endif
    .endr
    jmp         ASMIE_L(\lbl\()_sdone)
ASMIE_L(\lbl\()_acc):
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        vextractf64x4 ymm8, zmm\idx, 1
        vaddps        ymm8, ymm\idx, ymm8
        vextractf128  xmm9, ymm8, 1
        vaddps        xmm8, xmm8, xmm9
        vhaddps       xmm8, xmm8, xmm8
        vhaddps       xmm8, xmm8, xmm8
        mov           rax, qword ptr [rsp + 64 + (\idx)*8]
        vaddss        xmm8, xmm8, dword ptr [rax + \ni_reg*4]
        vmovss        dword ptr [rax + \ni_reg*4], xmm8
      .endif
    .endr
ASMIE_L(\lbl\()_sdone):
.endm

.macro A512_GQ8_PANEL mr, lbl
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
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        vpxord  zmm\idx, zmm\idx, zmm\idx
      .endif
    .endr
    mov         r11, r12
    xor         rbp, rbp
    mov         r13, qword ptr [rsp + 176]
    cmp         r13, 2
    jb          ASMIE_L(\lbl\()_b1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_b2):
    /* Load 2 B blocks (64B) ONCE -> |B| in zmm19, sign(B) in k1, [db0,db1] in xmm21 */
    vmovdqu8    ymm17, ymmword ptr [r11 + ASMIE_OFF_Q8_0_QS]
    vinserti64x4 zmm17, zmm17, ymmword ptr [r11 + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS], 1
    vpabsb      zmm19, zmm17
    vpcmpb      k1, zmm17, zmm16, 1

    movzx       eax, word ptr [r11 + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r11 + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    vmovd       xmm21, eax
    vcvtph2ps   xmm21, xmm21

    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov         r10, qword ptr [rsp + (\idx)*8]
        vmovdqu8    ymm18, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
        vinserti64x4 zmm18, zmm18, ymmword ptr [r10 + rbp + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS], 1
        vpsubb      zmm18 {k1}, zmm16, zmm18
        vpxord      zmm20, zmm20, zmm20
        vpdpbusd    zmm20, zmm19, zmm18
        vcvtdq2ps   zmm20, zmm20

        movzx       eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        movzx       edx, word ptr [r10 + rbp + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
        shl         edx, 16
        or          eax, edx
        vmovd       xmm22, eax
        vcvtph2ps   xmm22, xmm22
        vmulps      xmm22, xmm22, xmm21
        vpshufd     xmm23, xmm22, 0x55
        vbroadcastss ymm22, xmm22
        vbroadcastss ymm23, xmm23
        vinsertf64x4 zmm22, zmm22, ymm23, 1
        vfmadd231ps zmm\idx, zmm20, zmm22
      .endif
    .endr

    add         r11, 2 * ASMIE_SIZEOF_BLOCK_Q8_0
    add         rbp, 2 * ASMIE_SIZEOF_BLOCK_Q8_0
    sub         r13, 2
    cmp         r13, 2
    jae         ASMIE_L(\lbl\()_b2)

ASMIE_L(\lbl\()_b1_chk):
    test        r13, r13
    jz          ASMIE_L(\lbl\()_store)

    vmovdqu8    ymm17, ymmword ptr [r11 + ASMIE_OFF_Q8_0_QS]
    vpabsb      ymm19, ymm17
    vpcmpb      k1, ymm17, ymm16, 1
    movzx       eax, word ptr [r11 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm21, eax
    vcvtph2ps   xmm21, xmm21

    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov         r10, qword ptr [rsp + (\idx)*8]
        vmovdqu8    ymm18, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
        vpsubb      ymm18 {k1}, ymm16, ymm18
        vpxord      ymm20, ymm20, ymm20
        vpdpbusd    ymm20, ymm19, ymm18
        vcvtdq2ps   ymm20, ymm20
        movzx       eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vmovd       xmm22, eax
        vcvtph2ps   xmm22, xmm22
        vmulss      xmm22, xmm22, xmm21
        vbroadcastss ymm22, xmm22
        vextractf64x4 ymm23, zmm\idx, 1
        vaddps      ymm\idx, ymm\idx, ymm23
        vfmadd231ps ymm\idx, ymm20, ymm22
      .endif
    .endr

ASMIE_L(\lbl\()_store):
    A512_GQ8_STORE \mr, r14, \lbl\()_st
    add         r12, qword ptr [rsp + 192]
    inc         r14
    cmp         r14, r15
    jb          ASMIE_L(\lbl\()_ncol)
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q8_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 256     /* rbx, rbp, r12..r15; xmm6..xmm15 */

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    test        eax, eax
    jz          ASMIE_L(a512_gq8_done)
    mov         qword ptr [rsp + 160], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    test        eax, eax
    jz          ASMIE_L(a512_gq8_done)
    mov         qword ptr [rsp + 168], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    shr         eax, 5
    mov         qword ptr [rsp + 176], rax
    test        eax, eax
    jnz         ASMIE_L(a512_gq8_k_ok)
    test        dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS], 1
    jnz         ASMIE_L(a512_gq8_done)      /* k == 0 && ACCUM -> no-op */
ASMIE_L(a512_gq8_k_ok):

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
    vpxord      zmm16, zmm16, zmm16

ASMIE_L(a512_gq8_m8):
    cmp         qword ptr [rsp + 160], 8
    jb          ASMIE_L(a512_gq8_m4)
    A512_GQ8_PANEL 8, a512_q8_p8
    sub         qword ptr [rsp + 160], 8
    jmp         ASMIE_L(a512_gq8_m8)

ASMIE_L(a512_gq8_m4):
    cmp         qword ptr [rsp + 160], 4
    jb          ASMIE_L(a512_gq8_m2)
    A512_GQ8_PANEL 4, a512_q8_p4
    sub         qword ptr [rsp + 160], 4

ASMIE_L(a512_gq8_m2):
    cmp         qword ptr [rsp + 160], 2
    jb          ASMIE_L(a512_gq8_m1)
    A512_GQ8_PANEL 2, a512_q8_p2
    sub         qword ptr [rsp + 160], 2

ASMIE_L(a512_gq8_m1):
    cmp         qword ptr [rsp + 160], 1
    jb          ASMIE_L(a512_gq8_done)
    A512_GQ8_PANEL 1, a512_q8_p1

ASMIE_L(a512_gq8_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 256
ASMIE_FUNC_END asmie_gemm_tiled_q8_0_q8_0_avx512_vnni

/* ============================================================================
 * 13. void asmie_gemm_tiled_q4_0_q8_0_avx512_vnni(float *c, const void *a_q8,
 *                                                 const void *b_q4,
 *                                                 const asmie_gemm_params_t *p)
 *     True 512-bit ZMM Zero-vpsignb VNNI Q4_0 x Q8_0 Prefill GEMM (mr=8,4,2,1)!
 * ============================================================================ */
.macro A512_GQ4_PANEL mr, lbl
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
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        vpxord  zmm\idx, zmm\idx, zmm\idx
      .endif
    .endr
    mov         r11, r12
    xor         rbp, rbp
    mov         r13, qword ptr [rsp + 176]
    cmp         r13, 2
    jb          ASMIE_L(\lbl\()_b1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(\lbl\()_b2):
    /* Unpack 2 B Q4_0 blocks (64 nibbles) ONCE into zmm19! */
    vmovdqu8    xmm17, xmmword ptr [r11 + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm18, xmm17, 4
    vinserti32x4 ymm17, ymm17, xmm18, 1
    vmovdqu8    xmm18, xmmword ptr [r11 + ASMIE_SIZEOF_BLOCK_Q4_0 + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm20, xmm18, 4
    vinserti32x4 ymm18, ymm18, xmm20, 1
    vinserti64x4 zmm19, zmm17, ymm18, 1
    vpandd      zmm19, zmm19, zmm14         /* zmm14 = mask_0f */

    movzx       eax, word ptr [r11 + ASMIE_OFF_Q4_0_D]
    movzx       edx, word ptr [r11 + ASMIE_SIZEOF_BLOCK_Q4_0 + ASMIE_OFF_Q4_0_D]
    shl         edx, 16
    or          eax, edx
    vmovd       xmm21, eax
    vcvtph2ps   xmm21, xmm21

    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov         r10, qword ptr [rsp + (\idx)*8]
        vmovdqu8    ymm18, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
        vinserti64x4 zmm18, zmm18, ymmword ptr [r10 + rbp + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_QS], 1
        vpxord      zmm20, zmm20, zmm20
        vpdpbusd    zmm20, zmm19, zmm18
        vpxord      zmm24, zmm24, zmm24
        vpdpbusd    zmm24, zmm15, zmm18     /* zmm15 = eight_u8 */
        vpsubd      zmm20, zmm20, zmm24
        vcvtdq2ps   zmm20, zmm20

        movzx       eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        movzx       edx, word ptr [r10 + rbp + ASMIE_SIZEOF_BLOCK_Q8_0 + ASMIE_OFF_Q8_0_D]
        shl         edx, 16
        or          eax, edx
        vmovd       xmm22, eax
        vcvtph2ps   xmm22, xmm22
        vmulps      xmm22, xmm22, xmm21
        vpshufd     xmm23, xmm22, 0x55
        vbroadcastss ymm22, xmm22
        vbroadcastss ymm23, xmm23
        vinsertf64x4 zmm22, zmm22, ymm23, 1
        vfmadd231ps zmm\idx, zmm20, zmm22
      .endif
    .endr

    add         r11, 2 * ASMIE_SIZEOF_BLOCK_Q4_0
    add         rbp, 2 * ASMIE_SIZEOF_BLOCK_Q8_0
    sub         r13, 2
    cmp         r13, 2
    jae         ASMIE_L(\lbl\()_b2)

ASMIE_L(\lbl\()_b1_chk):
    test        r13, r13
    jz          ASMIE_L(\lbl\()_store)

    vmovdqu8    xmm17, xmmword ptr [r11 + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm18, xmm17, 4
    vinserti32x4 ymm19, ymm17, xmm18, 1
    vpandd      ymm19, ymm19, ymm14
    movzx       eax, word ptr [r11 + ASMIE_OFF_Q4_0_D]
    vmovd       xmm21, eax
    vcvtph2ps   xmm21, xmm21

    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
      .if \idx < \mr
        mov         r10, qword ptr [rsp + (\idx)*8]
        vmovdqu8    ymm18, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
        vpxord      ymm20, ymm20, ymm20
        vpdpbusd    ymm20, ymm19, ymm18
        vpxord      ymm24, ymm24, ymm24
        vpdpbusd    ymm24, ymm15, ymm18
        vpsubd      ymm20, ymm20, ymm24
        vcvtdq2ps   ymm20, ymm20
        movzx       eax, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
        vmovd       xmm22, eax
        vcvtph2ps   xmm22, xmm22
        vmulss      xmm22, xmm22, xmm21
        vbroadcastss ymm22, xmm22
        vextractf64x4 ymm23, zmm\idx, 1
        vaddps      ymm\idx, ymm\idx, ymm23
        vfmadd231ps ymm\idx, ymm20, ymm22
      .endif
    .endr

ASMIE_L(\lbl\()_store):
    A512_GQ8_STORE \mr, r14, \lbl\()_st
    add         r12, qword ptr [rsp + 192]
    inc         r14
    cmp         r14, r15
    jb          ASMIE_L(\lbl\()_ncol)
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_0_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 256     /* rbx, rbp, r12..r15; xmm6..xmm15 */

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    test        eax, eax
    jz          ASMIE_L(a512_gq4_done)
    mov         qword ptr [rsp + 160], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    test        eax, eax
    jz          ASMIE_L(a512_gq4_done)
    mov         qword ptr [rsp + 168], rax
    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    shr         eax, 5
    mov         qword ptr [rsp + 176], rax
    test        eax, eax
    jnz         ASMIE_L(a512_gq4_k_ok)
    test        dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS], 1
    jnz         ASMIE_L(a512_gq4_done)      /* k == 0 && ACCUM -> no-op */
ASMIE_L(a512_gq4_k_ok):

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

    vmovdqa64   zmm14, zmmword ptr [rip + ASMIE_L(a512_mask_0f)]
    vmovdqa64   zmm15, zmmword ptr [rip + ASMIE_L(a512_eight_u8)]

ASMIE_L(a512_gq4_m8):
    cmp         qword ptr [rsp + 160], 8
    jb          ASMIE_L(a512_gq4_m4)
    A512_GQ4_PANEL 8, a512_q4_p8
    sub         qword ptr [rsp + 160], 8
    jmp         ASMIE_L(a512_gq4_m8)

ASMIE_L(a512_gq4_m4):
    cmp         qword ptr [rsp + 160], 4
    jb          ASMIE_L(a512_gq4_m2)
    A512_GQ4_PANEL 4, a512_q4_p4
    sub         qword ptr [rsp + 160], 4

ASMIE_L(a512_gq4_m2):
    cmp         qword ptr [rsp + 160], 2
    jb          ASMIE_L(a512_gq4_m1)
    A512_GQ4_PANEL 2, a512_q4_p2
    sub         qword ptr [rsp + 160], 2

ASMIE_L(a512_gq4_m1):
    cmp         qword ptr [rsp + 160], 1
    jb          ASMIE_L(a512_gq4_done)
    A512_GQ4_PANEL 1, a512_q4_p1

ASMIE_L(a512_gq4_done):
    ASMIE_X64_EPILOGUE 6, 10, 1, 256
ASMIE_FUNC_END asmie_gemm_tiled_q4_0_q8_0_avx512_vnni

/* ============================================================================
 * 14. void asmie_gemv_q4_0_r8_q8_0_avx512_vnni(float *y, const void *w_r8,
 *                                              const void *x_q8, size_t m, size_t k)
 *     Canonical 144B/8x32 repacked Q4_0_R8 GEMV using ZMM VNNI vpdpbusd:
 *       Processes 2 rows per ZMM vpdpbusd (64 MACs/op, only 4 vpdpbusd for 8 rows!)
 * ============================================================================ */
.macro A512_Q4R8_PAIR off_b, dst_zmm
    vmovdqu     xmm4, xmmword ptr [rsi + (\off_b) +  0]
    vpsrlw      xmm5, xmm4, 4
    vinserti128 ymm4, ymm4, xmm5, 1
    vmovdqu     xmm5, xmmword ptr [rsi + (\off_b) + 16]
    vpsrlw      xmm6, xmm5, 4
    vinserti128 ymm5, ymm5, xmm6, 1
    vinserti64x4 zmm4, zmm4, ymm5, 1
    vpandd      zmm4, zmm4, zmm12
    vpxord      \dst_zmm, \dst_zmm, \dst_zmm
    vpdpbusd    \dst_zmm, zmm4, zmm1
    vpsubd      \dst_zmm, \dst_zmm, zmm2
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_0_r8_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 5, 1, 10, 1, 0       /* rbx; xmm6..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(a512_q4r8_done)
    mov         r9, r8
    shr         r9, 5
    test        r9, r9
    jz          ASMIE_L(a512_q4r8_done)

    vmovdqa64   zmm12, zmmword ptr [rip + ASMIE_L(a512_mask_0f)]
    vmovdqa64   zmm13, zmmword ptr [rip + ASMIE_L(a512_eight_u8)]

ASMIE_ALIGN_LOOP
ASMIE_L(a512_q4r8_grp):
    vxorps      ymm0, ymm0, ymm0
    mov         r10, rdx
    mov         rax, r9

ASMIE_ALIGN_LOOP
ASMIE_L(a512_q4r8_blk):
    prefetcht0  [rsi + 288]
    /* Broadcast 32B x_q8 into both 256b halves of zmm1 -> 2 rows per ZMM vpdpbusd! */
    vmovdqu     ymm1, ymmword ptr [r10 + ASMIE_OFF_Q8_0_QS]
    vinserti64x4 zmm1, zmm1, ymm1, 1
    vpxord      zmm2, zmm2, zmm2
    vpdpbusd    zmm2, zmm13, zmm1           /* [8*sx | 8*sx] */

    A512_Q4R8_PAIR  16, zmm16
    A512_Q4R8_PAIR  48, zmm17
    A512_Q4R8_PAIR  80, zmm18
    A512_Q4R8_PAIR 112, zmm19

    /* Collapse 4 pairs (8 rows) -> ymm10 (8x i32) */
    vextracti64x4 ymm4, zmm16, 0
    vextracti64x4 ymm5, zmm16, 1
    vextracti64x4 ymm6, zmm17, 0
    vextracti64x4 ymm7, zmm17, 1
    vphaddd     ymm4, ymm4, ymm5
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm10, xmm4, xmm5           /* rows 0..3 */

    vextracti64x4 ymm4, zmm18, 0
    vextracti64x4 ymm5, zmm18, 1
    vextracti64x4 ymm6, zmm19, 0
    vextracti64x4 ymm7, zmm19, 1
    vphaddd     ymm4, ymm4, ymm5
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm11, xmm4, xmm5           /* rows 4..7 */

    vinserti128 ymm10, ymm10, xmm11, 1
    vcvtdq2ps   ymm10, ymm10

    vcvtph2ps   ymm8, xmmword ptr [rsi + 0]
    movzx       ebx, word ptr [r10 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9, ebx
    vcvtph2ps   xmm9, xmm9
    vbroadcastss ymm9, xmm9
    vmulps      ymm8, ymm8, ymm9
    vfmadd231ps ymm0, ymm10, ymm8

    add         rsi, 144
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rax
    jnz         ASMIE_L(a512_q4r8_blk)

    cmp         rcx, 8
    jb          ASMIE_L(a512_q4r8_tail)
    vmovups     ymmword ptr [rdi], ymm0
    add         rdi, 32
    sub         rcx, 8
    jnz         ASMIE_L(a512_q4r8_grp)
    jmp         ASMIE_L(a512_q4r8_done)

ASMIE_L(a512_q4r8_tail):
    mov         eax, 1
    shl         eax, cl
    dec         eax
    kmovw       k1, eax
    vmovups     ymmword ptr [rdi] {k1}, ymm0

ASMIE_L(a512_q4r8_done):
    ASMIE_X64_EPILOGUE 1, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_0_r8_q8_0_avx512_vnni

/* ============================================================================
 * 15. void asmie_gemv_q8_0_r8_q8_0_avx512_vnni(float *y, const void *w_r8,
 *                                              const void *x_q8, size_t m, size_t k)
 *     Canonical 272B/8x32 repacked Q8_0_R8 GEMV using ZMM VNNI vpdpbusd:
 *       Loads 2 consecutive rows (64B) per ZMM load -> 4 ZMM vpdpbusd for 8 rows!
 * ============================================================================ */
ASMIE_FUNC_HIDDEN asmie_gemv_q8_0_r8_q8_0_avx512_vnni
    ASMIE_X64_PROLOGUE 5, 1, 10, 1, 0       /* rbx; xmm6..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(a512_q8r8_done)
    mov         r9, r8
    shr         r9, 5
    test        r9, r9
    jz          ASMIE_L(a512_q8r8_done)

    vpxord      zmm15, zmm15, zmm15         /* zero vector */

ASMIE_ALIGN_LOOP
ASMIE_L(a512_q8r8_grp):
    vxorps      ymm0, ymm0, ymm0
    mov         r10, rdx
    mov         rax, r9

ASMIE_ALIGN_LOOP
ASMIE_L(a512_q8r8_blk):
    prefetcht0  [rsi + 544]
    vmovdqu     ymm1, ymmword ptr [r10 + ASMIE_OFF_Q8_0_QS]
    vinserti64x4 zmm1, zmm1, ymm1, 1        /* x in [-127..127] duplicated in both 256b lanes */

    vmovdqu64   zmm4, zmmword ptr [rsi +  16]
    vpabsb      zmm2, zmm4                  /* |w| u8 in [0..128], exact for w=-128! */
    vpcmpb      k1, zmm4, zmm15, 1
    vmovdqa64   zmm3, zmm1
    vpsubb      zmm3 {k1}, zmm15, zmm3
    vpxord      zmm16, zmm16, zmm16
    vpdpbusd    zmm16, zmm2, zmm3

    vmovdqu64   zmm4, zmmword ptr [rsi +  80]
    vpabsb      zmm2, zmm4
    vpcmpb      k1, zmm4, zmm15, 1
    vmovdqa64   zmm3, zmm1
    vpsubb      zmm3 {k1}, zmm15, zmm3
    vpxord      zmm17, zmm17, zmm17
    vpdpbusd    zmm17, zmm2, zmm3

    vmovdqu64   zmm4, zmmword ptr [rsi + 144]
    vpabsb      zmm2, zmm4
    vpcmpb      k1, zmm4, zmm15, 1
    vmovdqa64   zmm3, zmm1
    vpsubb      zmm3 {k1}, zmm15, zmm3
    vpxord      zmm18, zmm18, zmm18
    vpdpbusd    zmm18, zmm2, zmm3

    vmovdqu64   zmm4, zmmword ptr [rsi + 208]
    vpabsb      zmm2, zmm4
    vpcmpb      k1, zmm4, zmm15, 1
    vmovdqa64   zmm3, zmm1
    vpsubb      zmm3 {k1}, zmm15, zmm3
    vpxord      zmm19, zmm19, zmm19
    vpdpbusd    zmm19, zmm2, zmm3

    vextracti64x4 ymm4, zmm16, 0
    vextracti64x4 ymm5, zmm16, 1
    vextracti64x4 ymm6, zmm17, 0
    vextracti64x4 ymm7, zmm17, 1
    vphaddd     ymm4, ymm4, ymm5
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm10, xmm4, xmm5

    vextracti64x4 ymm4, zmm18, 0
    vextracti64x4 ymm5, zmm18, 1
    vextracti64x4 ymm6, zmm19, 0
    vextracti64x4 ymm7, zmm19, 1
    vphaddd     ymm4, ymm4, ymm5
    vphaddd     ymm6, ymm6, ymm7
    vphaddd     ymm4, ymm4, ymm6
    vextracti128 xmm5, ymm4, 1
    vpaddd      xmm11, xmm4, xmm5

    vinserti128 ymm10, ymm10, xmm11, 1
    vcvtdq2ps   ymm10, ymm10

    vcvtph2ps   ymm8, xmmword ptr [rsi + 0]
    movzx       ebx, word ptr [r10 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9, ebx
    vcvtph2ps   xmm9, xmm9
    vbroadcastss ymm9, xmm9
    vmulps      ymm8, ymm8, ymm9
    vfmadd231ps ymm0, ymm10, ymm8

    add         rsi, 272
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rax
    jnz         ASMIE_L(a512_q8r8_blk)

    cmp         rcx, 8
    jb          ASMIE_L(a512_q8r8_tail)
    vmovups     ymmword ptr [rdi], ymm0
    add         rdi, 32
    sub         rcx, 8
    jnz         ASMIE_L(a512_q8r8_grp)
    jmp         ASMIE_L(a512_q8r8_done)

ASMIE_L(a512_q8r8_tail):
    mov         eax, 1
    shl         eax, cl
    dec         eax
    kmovw       k1, eax
    vmovups     ymmword ptr [rdi] {k1}, ymm0

ASMIE_L(a512_q8r8_done):
    ASMIE_X64_EPILOGUE 1, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_q8_0_r8_q8_0_avx512_vnni

/* ============================================================================
 * 16. void asmie_gemv_q4_k_r8_q8_k_avx512_vnni(float *y, const void *w_r8,
 *                                              const void *x_q8k, size_t m, size_t k)
 *     Canonical 1216B/8x256 pre-unpacked Q4_K_R8 GEMV using ZMM vpdpbusd:
 *       Processes 64 weights (lo+hi sub-blocks) in ONE 512-bit ZMM vpdpbusd!
 * ============================================================================ */
.macro A512_Q4KR8_CH qs_off, sc_off, x_zmm
    vmovdqu      ymm4, ymmword ptr [rsi + (\qs_off)]
    vpsrlw       ymm5, ymm4, 4
    vinserti64x4 zmm4, zmm4, ymm5, 1
    vpandd       zmm4, zmm4, zmm12
    vpxord       zmm6, zmm6, zmm6
    vpdpbusd     zmm6, zmm4, \x_zmm
    movzx        eax, byte ptr [rsi + (\sc_off) + 0]
    vpbroadcastd ymm7, eax
    movzx        ebx, byte ptr [rsi + (\sc_off) + 1]
    vpbroadcastd ymm8, ebx
    vinserti64x4 zmm7, zmm7, ymm8, 1
    vpmulld      zmm6, zmm6, zmm7
    vpaddd       zmm16, zmm16, zmm6
.endm

ASMIE_FUNC_HIDDEN asmie_gemv_q4_k_r8_q8_k_avx512_vnni
    ASMIE_X64_PROLOGUE 5, 2, 10, 1, 0       /* rbx, rbp; xmm6..xmm15 */

    test        rcx, rcx
    jz          ASMIE_L(a512_q4kr8_done)
    mov         r9, r8
    shr         r9, 8
    test        r9, r9
    jz          ASMIE_L(a512_q4kr8_done)

    vmovdqa64   zmm12, zmmword ptr [rip + ASMIE_L(a512_mask_0f)]

ASMIE_ALIGN_LOOP
ASMIE_L(a512_q4kr8_grp):
    vxorps      ymm0, ymm0, ymm0
    mov         r10, rdx
    mov         rbp, r9

ASMIE_ALIGN_LOOP
ASMIE_L(a512_q4kr8_blk):
    prefetcht0  [rsi + 1216]
    prefetcht0  [rsi + 1472]

    /* Load all 4 x_q8k 64B chunks into zmm20..zmm23 ONCE across all 8 rows! */
    vmovdqu64   zmm20, zmmword ptr [r10 + ASMIE_OFF_Q8_K_QS +   0]
    vmovdqu64   zmm21, zmmword ptr [r10 + ASMIE_OFF_Q8_K_QS +  64]
    vmovdqu64   zmm22, zmmword ptr [r10 + ASMIE_OFF_Q8_K_QS + 128]
    vmovdqu64   zmm23, zmmword ptr [r10 + ASMIE_OFF_Q8_K_QS + 192]
    vmovdqu8    ymm24, ymmword ptr [r10 + ASMIE_OFF_Q8_K_BSUMS]

    /* Evaluate 8 rows (each row: 4 ZMM vpdpbusd = 256 weights!) */
    .irp row, 0, 1, 2, 3, 4, 5, 6, 7
        vpxord  zmm16, zmm16, zmm16
        A512_Q4KR8_CH 160 + (\row)*128 +  0, 32 + (\row)*8 + 0, zmm20
        A512_Q4KR8_CH 160 + (\row)*128 + 32, 32 + (\row)*8 + 2, zmm21
        A512_Q4KR8_CH 160 + (\row)*128 + 64, 32 + (\row)*8 + 4, zmm22
        A512_Q4KR8_CH 160 + (\row)*128 + 96, 32 + (\row)*8 + 6, zmm23
        /* Horizontal sum of zmm16 -> eax = sumi[row] */
        vextracti64x4 ymm4, zmm16, 1
        vpaddd       ymm4, ymm4, ymm16
        vextracti128 xmm5, ymm4, 1
        vpaddd       xmm4, xmm4, xmm5
        vphaddd      xmm4, xmm4, xmm4
        vphaddd      xmm4, xmm4, xmm4
        vmovd        eax, xmm4

        /* sum_min[row] via vpmaddwd(m_dup16, bsums) */
        vmovq        xmm4, qword ptr [rsi + 96 + (\row)*8]
        vpmovzxbw    xmm4, xmm4
        vpunpcklwd   xmm5, xmm4, xmm4
        vpunpckhwd   xmm4, xmm4, xmm4
        vinserti128  ymm4, ymm5, xmm4, 1
        vpmaddwd     ymm4, ymm4, ymm24
        vextracti128 xmm5, ymm4, 1
        vpaddd       xmm4, xmm4, xmm5
        vphaddd      xmm4, xmm4, xmm4
        vphaddd      xmm4, xmm4, xmm4
        vmovd        ebx, xmm4

        .if \row == 0
            vmovd   xmm14, eax
            vmovd   xmm15, ebx
        .elseif \row < 4
            vpinsrd xmm14, xmm14, eax, \row
            vpinsrd xmm15, xmm15, ebx, \row
        .elseif \row == 4
            vmovd   xmm10, eax
            vmovd   xmm11, ebx
        .else
            vpinsrd xmm10, xmm10, eax, (\row - 4)
            vpinsrd xmm11, xmm11, ebx, (\row - 4)
        .endif
    .endr

    vinserti128 ymm14, ymm14, xmm10, 1
    vinserti128 ymm15, ymm15, xmm11, 1
    vcvtdq2ps   ymm14, ymm14
    vcvtdq2ps   ymm15, ymm15

    vcvtph2ps   ymm4, xmmword ptr [rsi +  0]
    vcvtph2ps   ymm5, xmmword ptr [rsi + 16]
    vbroadcastss ymm6, dword ptr [r10 + ASMIE_OFF_Q8_K_D]
    vmulps      ymm4, ymm4, ymm14
    vfnmadd231ps ymm4, ymm5, ymm15
    vfmadd231ps ymm0, ymm4, ymm6

    add         rsi, 1216
    add         r10, ASMIE_SIZEOF_BLOCK_Q8_K
    dec         rbp
    jnz         ASMIE_L(a512_q4kr8_blk)

    cmp         rcx, 8
    jb          ASMIE_L(a512_q4kr8_tail)
    vmovups     ymmword ptr [rdi], ymm0
    add         rdi, 32
    sub         rcx, 8
    jnz         ASMIE_L(a512_q4kr8_grp)
    jmp         ASMIE_L(a512_q4kr8_done)

ASMIE_L(a512_q4kr8_tail):
    mov         eax, 1
    shl         eax, cl
    dec         eax
    kmovw       k1, eax
    vmovups     ymmword ptr [rdi] {k1}, ymm0

ASMIE_L(a512_q4kr8_done):
    ASMIE_X64_EPILOGUE 2, 10, 1, 0
ASMIE_FUNC_END asmie_gemv_q4_k_r8_q8_k_avx512_vnni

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
