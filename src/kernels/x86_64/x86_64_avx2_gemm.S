/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_avx2_gemm.S
 *
 * Ultra-High-Throughput Prefill Multi-Token Register-Blocked AVX2+FMA+F16C GEMM:
 *   C[M, N] = (flags & ASMIE_GEMM_FLAG_ACCUM ? C : 0) + A[M, K] * B[N, K]^T
 *
 *   1. asmie_gemm_tiled_f32_avx2:
 *        - Full A+B panel packing (MC=66, KC=128) eliminating 4K-aliasing and
 *          8-way L1d Set-0 conflict thrashing on power-of-2 K strides (e.g. 4096B)!
 *        - Split-half AVX2 8x8 transpose for B_panel (0 L1d conflict misses!)
 *        - 4x K-unrolled 6x16 FMA microkernel (12 YMM accs, 48 FMAs/iter,
 *          1-pointer sequential A_pack + 64B-aligned B_panel, simple [reg+disp] AGUs!)
 *   2. asmie_gemm_tiled_q8_0_q8_0_avx2:
 *        - L1d-resident pre-packed 4-token A_pack (KC_BLK=64 = 2048 elems, 10 KB)
 *          amortizing A loads & FP16 d_a decode across ALL N columns!
 *        - 4 tokens x 3 weight rows (12 YMM accs, zero spills) with batched
 *          3-row FP16 scale decode & separate store-buffer slots (0 aliasing!)
 *   3. asmie_gemm_tiled_q4_0_q8_0_avx2:
 *        - Zero-vpsignb L1d-resident pre-packed 4-token A_pack (18 KB) with
 *          precomputed xbias = 8*sum(a) & FP32 d_a ONCE across ALL N columns!
 *        - 4 tokens x 3 weight rows (12 YMM accs) unpacking each Q4_0 block ONCE
 *          across 4 tokens with batched 3-row FP16 scale decode!
 *
 * Handles arbitrary M, N, K tails, arbitrary lda/ldb/ldc byte strides, and
 * ASMIE_GEMM_FLAG_ACCUM safely with zero OOB accesses (100% ASan & Win64 clean).
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* ---- Reusable 64-byte-aligned stack allocation with Win64 4KB page probing ---- */
.macro _ASMIE_ALLOC_ALIGNED64 frame_bytes, save_off, lbl
    mov         r15, rsp
#if ASMIE_ABI_WIN64
    mov         r14, (\frame_bytes)
ASMIE_L(\lbl\()_probe):
    cmp         r14, 4096
    jbe         ASMIE_L(\lbl\()_probe_end)
    sub         rsp, 4096
    test        dword ptr [rsp], eax
    sub         r14, 4096
    jmp         ASMIE_L(\lbl\()_probe)
ASMIE_L(\lbl\()_probe_end):
    sub         rsp, r14
    test        dword ptr [rsp], eax
#else
    sub         rsp, (\frame_bytes)
#endif
    and         rsp, -64
    mov         [rsp + (\save_off)], r15
.endm

/* ============================================================================
 * 1. void asmie_gemm_tiled_f32_avx2(float *c, const void *a, const void *b,
 *                                   const asmie_gemm_params_t *p)
 *    Stack layout (64B-aligned):
 *      [rsp +     0 ..  8191] : B_panel (128 x 16 floats = 8,192 B, L1d hot!)
 *      [rsp +  8256 .. 42047] : A_panel (11 strips x 6 x 128 x 4 = 33,792 B, +64B anti-alias!)
 *      [rsp + 42048 .. 42239] : Locals (192 B)
 *      [rsp + 42240 .. 42623] : 6x16 tail scratch buffer (384 B, only used on mr<6||nr<16)
 * ============================================================================ */
#define GF32_KC          256
#define GF32_MC          66                 /* 11 x 6 strips */
#define GF32_APACK_OFF   16448              /* +64B offset past 16384B B_panel */
#define GF32_LOC_OFF     84032
#define GF32_TAIL_OFF    84224
#define GF32_FRAME_SZ    84672              /* 84224 + 384 + 64 align pad */

/* 1 K-step of packed 6x16 FMA microkernel (12 FMAs = 192 FLOPs, simple [reg+disp] AGUs!) */
.macro _ASMIE_MK6X16_PACKED a_off, b_off
    vmovaps      ymm12, ymmword ptr [rbx + (\b_off) +  0]
    vmovaps      ymm13, ymmword ptr [rbx + (\b_off) + 32]

    vbroadcastss ymm14, dword ptr [rsi + (\a_off) +  0]
    vbroadcastss ymm15, dword ptr [rsi + (\a_off) +  4]
    vfmadd231ps  ymm0,  ymm14, ymm12
    vfmadd231ps  ymm1,  ymm14, ymm13
    vbroadcastss ymm14, dword ptr [rsi + (\a_off) +  8]
    vfmadd231ps  ymm2,  ymm15, ymm12
    vfmadd231ps  ymm3,  ymm15, ymm13
    vbroadcastss ymm15, dword ptr [rsi + (\a_off) + 12]
    vfmadd231ps  ymm4,  ymm14, ymm12
    vfmadd231ps  ymm5,  ymm14, ymm13
    vbroadcastss ymm14, dword ptr [rsi + (\a_off) + 16]
    vfmadd231ps  ymm6,  ymm15, ymm12
    vfmadd231ps  ymm7,  ymm15, ymm13
    vbroadcastss ymm15, dword ptr [rsi + (\a_off) + 20]
    vfmadd231ps  ymm8,  ymm14, ymm12
    vfmadd231ps  ymm9,  ymm14, ymm13
    vfmadd231ps  ymm10, ymm15, ymm12
    vfmadd231ps  ymm11, ymm15, ymm13
.endm

/* AVX2 8x8 in-register transpose of 8 rows x 8 floats of B -> B_panel (stride 64B/k) */
.macro _ASMIE_TRANSPOSE_8X8_TO_BP r_b, r_dst
    mov         rax, \r_b
    vmovups     ymm0, ymmword ptr [rax]
    add         rax, r11
    vmovups     ymm1, ymmword ptr [rax]
    add         rax, r11
    vmovups     ymm2, ymmword ptr [rax]
    add         rax, r11
    vmovups     ymm3, ymmword ptr [rax]
    add         rax, r11
    vmovups     ymm4, ymmword ptr [rax]
    add         rax, r11
    vmovups     ymm5, ymmword ptr [rax]
    add         rax, r11
    vmovups     ymm6, ymmword ptr [rax]
    add         rax, r11
    vmovups     ymm7, ymmword ptr [rax]

    vunpcklps   ymm8,  ymm0, ymm1
    vunpckhps   ymm9,  ymm0, ymm1
    vunpcklps   ymm10, ymm2, ymm3
    vunpckhps   ymm11, ymm2, ymm3
    vunpcklps   ymm12, ymm4, ymm5
    vunpckhps   ymm13, ymm4, ymm5
    vunpcklps   ymm14, ymm6, ymm7
    vunpckhps   ymm15, ymm6, ymm7

    vshufps     ymm0, ymm8,  ymm10, 0x44
    vshufps     ymm1, ymm8,  ymm10, 0xEE
    vshufps     ymm2, ymm9,  ymm11, 0x44
    vshufps     ymm3, ymm9,  ymm11, 0xEE
    vshufps     ymm4, ymm12, ymm14, 0x44
    vshufps     ymm5, ymm12, ymm14, 0xEE
    vshufps     ymm6, ymm13, ymm15, 0x44
    vshufps     ymm7, ymm13, ymm15, 0xEE

    vperm2f128  ymm8,  ymm0, ymm4, 0x20
    vperm2f128  ymm9,  ymm1, ymm5, 0x20
    vperm2f128  ymm10, ymm2, ymm6, 0x20
    vperm2f128  ymm11, ymm3, ymm7, 0x20
    vperm2f128  ymm12, ymm0, ymm4, 0x31
    vperm2f128  ymm13, ymm1, ymm5, 0x31
    vperm2f128  ymm14, ymm2, ymm6, 0x31
    vperm2f128  ymm15, ymm3, ymm7, 0x31

    vmovaps     ymmword ptr [\r_dst +   0], ymm8
    vmovaps     ymmword ptr [\r_dst +  64], ymm9
    vmovaps     ymmword ptr [\r_dst + 128], ymm10
    vmovaps     ymmword ptr [\r_dst + 192], ymm11
    vmovaps     ymmword ptr [\r_dst + 256], ymm12
    vmovaps     ymmword ptr [\r_dst + 320], ymm13
    vmovaps     ymmword ptr [\r_dst + 384], ymm14
    vmovaps     ymmword ptr [\r_dst + 448], ymm15
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_f32_avx2
    /* Local variables at [rsp + GF32_LOC_OFF + off]:
     *   +  0 : C_base      +  8 : A_base      + 16 : B_base
     *   + 24 : M           + 32 : N           + 40 : K
     *   + 48 : flags       + 56 : ldc         + 64 : lda
     *   + 72 : ldb         + 80 : k0          + 88 : kc
     *   + 96 : ib          +104 : mc          +112 : j0
     *   +120 : nr          +128 : i_s         +136 : a_strip_ptr
     *   +144 : saved_rsp   +152 : strip_stride (kc * 24)
     */
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 0

    _ASMIE_ALLOC_ALIGNED64 GF32_FRAME_SZ, (GF32_LOC_OFF + 144), gf32

    mov         [rsp + GF32_LOC_OFF +  0], rdi
    mov         [rsp + GF32_LOC_OFF +  8], rsi
    mov         [rsp + GF32_LOC_OFF + 16], rdx

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    mov         [rsp + GF32_LOC_OFF + 24], rax
    mov         r8d, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    mov         [rsp + GF32_LOC_OFF + 32], r8
    mov         r9d, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    mov         [rsp + GF32_LOC_OFF + 40], r9
    mov         r10d, dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS]
    mov         [rsp + GF32_LOC_OFF + 48], r10

    mov         r11, qword ptr [rcx + ASMIE_OFF_GEMM_LDC]
    mov         [rsp + GF32_LOC_OFF + 56], r11
    mov         r11, qword ptr [rcx + ASMIE_OFF_GEMM_LDA]
    mov         [rsp + GF32_LOC_OFF + 64], r11
    mov         r11, qword ptr [rcx + ASMIE_OFF_GEMM_LDB]
    mov         [rsp + GF32_LOC_OFF + 72], r11

    test        rax, rax
    jz          ASMIE_L(gf32_done)
    test        r8, r8
    jz          ASMIE_L(gf32_done)

    /* Handle K == 0 cleanly */
    test        r9, r9
    jnz         ASMIE_L(gf32_k_nonzero)
    test        r10d, 1
    jnz         ASMIE_L(gf32_done)
    mov         r12, [rsp + GF32_LOC_OFF +  0]
    mov         r13, [rsp + GF32_LOC_OFF + 56]
    mov         r14, rax
ASMIE_L(gf32_zero_row):
    xor         rbx, rbx
ASMIE_L(gf32_zero_col):
    mov         dword ptr [r12 + rbx*4], 0
    inc         rbx
    cmp         rbx, r8
    jb          ASMIE_L(gf32_zero_col)
    add         r12, r13
    dec         r14
    jnz         ASMIE_L(gf32_zero_row)
    jmp         ASMIE_L(gf32_done)

ASMIE_L(gf32_k_nonzero):
    /* Fast direct register-blocked dispatch for M <= 7 (zero B-transpose, zero M<8 cliff!) */
    cmp         rax, 7
    jbe         ASMIE_L(gf32_small_m)

    /* ======== Outer Loop: k0 = 0, 256, 512, ... < K ======== */
    mov         qword ptr [rsp + GF32_LOC_OFF + 80], 0

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_loop_k):
    mov         r9,  [rsp + GF32_LOC_OFF + 80] /* k0 */
    mov         rax, [rsp + GF32_LOC_OFF + 40] /* K */
    sub         rax, r9
    cmp         rax, GF32_KC
    jbe         ASMIE_L(gf32_kc_set)
    mov         rax, GF32_KC
ASMIE_L(gf32_kc_set):
    mov         [rsp + GF32_LOC_OFF + 88], rax /* kc */
    lea         rdx, [rax + rax*2]
    shl         rdx, 3                         /* strip_stride = kc * 24 */
    mov         [rsp + GF32_LOC_OFF + 152], rdx

    /* ======== Middle Loop: ib = 0, 66, 132, ... < M ======== */
    mov         qword ptr [rsp + GF32_LOC_OFF + 96], 0

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_loop_ib):
    mov         r8,  [rsp + GF32_LOC_OFF + 96] /* ib */
    mov         rax, [rsp + GF32_LOC_OFF + 24] /* M */
    sub         rax, r8
    cmp         rax, GF32_MC
    jbe         ASMIE_L(gf32_mc_set)
    mov         rax, GF32_MC
ASMIE_L(gf32_mc_set):
    mov         [rsp + GF32_LOC_OFF + 104], rax /* mc = min(66, M - ib) */

    /* ---- Pack A[ib..ib+mc-1, k0..k0+kc-1] ONCE into contiguous 6xkc strips! ---- */
    mov         r11, [rsp + GF32_LOC_OFF + 64]  /* lda */
    mov         r10, r8
    imul        r10, r11
    add         r10, [rsp + GF32_LOC_OFF + 8]   /* &A[ib, 0] */
    mov         r9,  [rsp + GF32_LOC_OFF + 80]  /* k0 */
    lea         r10, [r10 + r9*4]               /* &A[ib, k0] */
    lea         rbx, [rsp + GF32_APACK_OFF]     /* dst A_panel */
    mov         r12, rax                        /* m_rem = mc */
    mov         r13, [rsp + GF32_LOC_OFF + 88]  /* kc */

    cmp         r12, 6
    jb          ASMIE_L(gf32_packa_tail_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_packa_6):
    mov         rdi, r10
    lea         rsi, [rdi + r11]
    lea         rdx, [rsi + r11]
    lea         rcx, [rdx + r11]
    lea         r8,  [rcx + r11]
    lea         r9,  [r8  + r11]
    lea         r10, [r9  + r11]                /* next 6-row A src */

    xor         rbp, rbp
ASMIE_ALIGN_LOOP
ASMIE_L(gf32_packa_6_k):
    mov         eax,  dword ptr [rdi + rbp*4]
    mov         r14d, dword ptr [rsi + rbp*4]
    mov         r15d, dword ptr [rdx + rbp*4]
    mov         dword ptr [rbx +  0], eax
    mov         dword ptr [rbx +  4], r14d
    mov         dword ptr [rbx +  8], r15d
    mov         eax,  dword ptr [rcx + rbp*4]
    mov         r14d, dword ptr [r8  + rbp*4]
    mov         r15d, dword ptr [r9  + rbp*4]
    mov         dword ptr [rbx + 12], eax
    mov         dword ptr [rbx + 16], r14d
    mov         dword ptr [rbx + 20], r15d
    add         rbx, 24
    inc         rbp
    cmp         rbp, r13
    jb          ASMIE_L(gf32_packa_6_k)

    sub         r12, 6
    cmp         r12, 6
    jae         ASMIE_L(gf32_packa_6)

ASMIE_L(gf32_packa_tail_chk):
    test        r12, r12
    jz          ASMIE_L(gf32_packa_done)

    /* Pack remaining 1..5 rows into a zero-padded 6xkc strip (safe: never reads OOB!) */
    xor         rbp, rbp
ASMIE_L(gf32_packa_t_k):
    mov         qword ptr [rbx +  0], 0
    mov         qword ptr [rbx +  8], 0
    mov         qword ptr [rbx + 16], 0
    mov         rax, r10
    xor         rcx, rcx
ASMIE_L(gf32_packa_t_r):
    mov         edx, dword ptr [rax + rbp*4]
    mov         dword ptr [rbx + rcx*4], edx
    add         rax, r11
    inc         rcx
    cmp         rcx, r12
    jb          ASMIE_L(gf32_packa_t_r)
    add         rbx, 24
    inc         rbp
    cmp         rbp, r13
    jb          ASMIE_L(gf32_packa_t_k)

ASMIE_L(gf32_packa_done):
    /* ======== Inner Loop: j0 = 0, 16, 32, ... < N ======== */
    mov         qword ptr [rsp + GF32_LOC_OFF + 112], 0

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_loop_j):
    mov         r8,  [rsp + GF32_LOC_OFF + 112] /* j0 */
    mov         rax, [rsp + GF32_LOC_OFF + 32]  /* N */
    sub         rax, r8
    cmp         rax, 16
    jbe         ASMIE_L(gf32_nr_set)
    mov         rax, 16
ASMIE_L(gf32_nr_set):
    mov         [rsp + GF32_LOC_OFF + 120], rax /* nr = min(16, N - j0) */

    /* ---- Split-Half AVX2 8x8 Transpose Pack of B[j0..j0+nr-1, k0..k0+kc-1] ----
     *   Packing rows 0..7 completely FIRST, then rows 8..15 SECOND eliminates
     *   8-way L1d Set-0 conflict thrashing when ldb_bytes is a multiple of 4096! */
    mov         r11, [rsp + GF32_LOC_OFF + 72]  /* ldb */
    mov         r10, r8
    imul        r10, r11
    add         r10, [rsp + GF32_LOC_OFF + 16]  /* &B[j0, 0] */
    mov         r9,  [rsp + GF32_LOC_OFF + 80]  /* k0 */
    lea         r10, [r10 + r9*4]               /* &B[j0, k0] */
    mov         r12, [rsp + GF32_LOC_OFF + 120] /* nr */
    mov         r13, [rsp + GF32_LOC_OFF + 88]  /* kc */

    cmp         r12, 16
    jne         ASMIE_L(gf32_packb_scalar)

    mov         r15, r13
    and         r15, -8                         /* kc8 = kc & ~7 */
    test        r15, r15
    jz          ASMIE_L(gf32_packb_f16_rem_init)

    /* Pass 1: rows 0..7 across all kc8 -> B_panel[kk][0..7] (ZERO Set-0 thrash!) */
    xor         rbp, rbp
    mov         rbx, rsp
ASMIE_ALIGN_LOOP
ASMIE_L(gf32_packb_lo8):
    lea         rdi, [r10 + rbp*4]
    _ASMIE_TRANSPOSE_8X8_TO_BP rdi, rbx
    add         rbx, 512
    add         rbp, 8
    cmp         rbp, r15
    jb          ASMIE_L(gf32_packb_lo8)

    /* Pass 2: rows 8..15 across all kc8 -> B_panel[kk][8..15] */
    lea         rcx, [r10 + r11*8]
    xor         rbp, rbp
    lea         rbx, [rsp + 32]
ASMIE_ALIGN_LOOP
ASMIE_L(gf32_packb_hi8):
    lea         rsi, [rcx + rbp*4]
    _ASMIE_TRANSPOSE_8X8_TO_BP rsi, rbx
    add         rbx, 512
    add         rbp, 8
    cmp         rbp, r15
    jb          ASMIE_L(gf32_packb_hi8)

    lea         rbx, [rsp]
    mov         rax, r15
    shl         rax, 6                          /* kc8 * 64 */
    add         rbx, rax
    mov         rbp, r15
    jmp         ASMIE_L(gf32_packb_f16_rem)

ASMIE_L(gf32_packb_f16_rem_init):
    mov         rbx, rsp
    xor         rbp, rbp

ASMIE_L(gf32_packb_f16_rem):
    cmp         rbp, r13
    jae         ASMIE_L(gf32_packb_done)
ASMIE_L(gf32_packb_f16_k1):
    lea         rdx, [r10 + rbp*4]
    xor         rsi, rsi
ASMIE_L(gf32_packb_f16_r16):
    mov         edi, dword ptr [rdx]
    mov         dword ptr [rbx + rsi*4], edi
    add         rdx, r11
    inc         rsi
    cmp         rsi, 16
    jb          ASMIE_L(gf32_packb_f16_r16)
    add         rbx, 64
    inc         rbp
    cmp         rbp, r13
    jb          ASMIE_L(gf32_packb_f16_k1)
    jmp         ASMIE_L(gf32_packb_done)

    /* Scalar pack for partial N tail (nr < 16) with zero padding for cols nr..15 */
ASMIE_L(gf32_packb_scalar):
    xor         rbx, rbx
ASMIE_ALIGN_LOOP
ASMIE_L(gf32_packb_row):
    xor         rbp, rbp
    lea         r14, [rsp + rbx*4]
ASMIE_L(gf32_packb_k1):
    mov         eax, dword ptr [r10 + rbp*4]
    mov         dword ptr [r14], eax
    add         r14, 64
    inc         rbp
    cmp         rbp, r13
    jb          ASMIE_L(gf32_packb_k1)
    add         r10, r11
    inc         rbx
    cmp         rbx, r12
    jb          ASMIE_L(gf32_packb_row)

ASMIE_L(gf32_packb_pad_col):
    xor         rbp, rbp
    lea         r14, [rsp + rbx*4]
ASMIE_L(gf32_packb_pad_k):
    mov         dword ptr [r14], 0
    add         r14, 64
    inc         rbp
    cmp         rbp, r13
    jb          ASMIE_L(gf32_packb_pad_k)
    inc         rbx
    cmp         rbx, 16
    jb          ASMIE_L(gf32_packb_pad_col)

ASMIE_L(gf32_packb_done):
    /* ======== Innermost Strip Loop: i_s = 0, 6, 12, ... < mc ======== */
    mov         qword ptr [rsp + GF32_LOC_OFF + 128], 0
    lea         rax, [rsp + GF32_APACK_OFF]
    mov         [rsp + GF32_LOC_OFF + 136], rax /* a_strip_ptr */

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_loop_is):
    vxorps      ymm0,  ymm0,  ymm0
    vxorps      ymm1,  ymm1,  ymm1
    vxorps      ymm2,  ymm2,  ymm2
    vxorps      ymm3,  ymm3,  ymm3
    vxorps      ymm4,  ymm4,  ymm4
    vxorps      ymm5,  ymm5,  ymm5
    vxorps      ymm6,  ymm6,  ymm6
    vxorps      ymm7,  ymm7,  ymm7
    vxorps      ymm8,  ymm8,  ymm8
    vxorps      ymm9,  ymm9,  ymm9
    vxorps      ymm10, ymm10, ymm10
    vxorps      ymm11, ymm11, ymm11

    mov         rsi, [rsp + GF32_LOC_OFF + 136] /* contiguous 6xkc A_strip! */
    mov         rbx, rsp                        /* 64B-aligned 16xkc B_panel! */
    mov         r12, [rsp + GF32_LOC_OFF + 88]  /* kc */
    mov         r13, r12
    shr         r13, 2                          /* kc / 4 */
    test        r13, r13
    jz          ASMIE_L(gf32_mk_k1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_mk_k4):
    prefetcht0  [rbx + 384]
    prefetcht0  [rsi + 192]
    _ASMIE_MK6X16_PACKED  0,   0
    _ASMIE_MK6X16_PACKED 24,  64
    _ASMIE_MK6X16_PACKED 48, 128
    _ASMIE_MK6X16_PACKED 72, 192
    add         rsi, 96
    add         rbx, 256
    dec         r13
    jnz         ASMIE_L(gf32_mk_k4)

ASMIE_L(gf32_mk_k1_chk):
    and         r12, 3
    jz          ASMIE_L(gf32_mk_epil)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_mk_k1):
    _ASMIE_MK6X16_PACKED 0, 0
    add         rsi, 24
    add         rbx, 64
    dec         r12
    jnz         ASMIE_L(gf32_mk_k1)

ASMIE_L(gf32_mk_epil):
    /* Compute mr = min(6, mc - i_s) and C row 0 ptr = &C[ib + i_s, j0] */
    mov         r8,  [rsp + GF32_LOC_OFF + 128] /* i_s */
    mov         r12, [rsp + GF32_LOC_OFF + 104] /* mc */
    sub         r12, r8                         /* mr_avail */
    cmp         r12, 6
    jbe         ASMIE_L(gf32_mr_set)
    mov         r12, 6
ASMIE_L(gf32_mr_set):
    mov         r13, [rsp + GF32_LOC_OFF + 56]  /* ldc */
    mov         rax, [rsp + GF32_LOC_OFF + 96]  /* ib */
    add         rax, r8                         /* row = ib + i_s */
    imul        rax, r13
    add         rax, [rsp + GF32_LOC_OFF + 0]
    mov         r14, [rsp + GF32_LOC_OFF + 112] /* j0 */
    lea         rdi, [rax + r14*4]              /* &C[row, j0] */

    /* accum = (k0 != 0) || (flags & 1) */
    mov         rax, [rsp + GF32_LOC_OFF + 80]
    mov         rbx, [rsp + GF32_LOC_OFF + 48]
    and         rbx, 1
    or          rax, rbx

    cmp         r12, 6
    jne         ASMIE_L(gf32_epil_tail)
    cmp         qword ptr [rsp + GF32_LOC_OFF + 120], 16
    jne         ASMIE_L(gf32_epil_tail)

    /* Fast path: full 6x16 store/accum */
    lea         rsi, [rdi + r13]
    lea         rdx, [rsi + r13]
    lea         rcx, [rdx + r13]
    lea         r9,  [rcx + r13]
    lea         r10, [r9  + r13]

    test        rax, rax
    jz          ASMIE_L(gf32_epil_ovw)

    vaddps      ymm0,  ymm0,  ymmword ptr [rdi +  0]
    vaddps      ymm1,  ymm1,  ymmword ptr [rdi + 32]
    vaddps      ymm2,  ymm2,  ymmword ptr [rsi +  0]
    vaddps      ymm3,  ymm3,  ymmword ptr [rsi + 32]
    vaddps      ymm4,  ymm4,  ymmword ptr [rdx +  0]
    vaddps      ymm5,  ymm5,  ymmword ptr [rdx + 32]
    vaddps      ymm6,  ymm6,  ymmword ptr [rcx +  0]
    vaddps      ymm7,  ymm7,  ymmword ptr [rcx + 32]
    vaddps      ymm8,  ymm8,  ymmword ptr [r9  +  0]
    vaddps      ymm9,  ymm9,  ymmword ptr [r9  + 32]
    vaddps      ymm10, ymm10, ymmword ptr [r10 +  0]
    vaddps      ymm11, ymm11, ymmword ptr [r10 + 32]

ASMIE_L(gf32_epil_ovw):
    vmovups     ymmword ptr [rdi +  0], ymm0
    vmovups     ymmword ptr [rdi + 32], ymm1
    vmovups     ymmword ptr [rsi +  0], ymm2
    vmovups     ymmword ptr [rsi + 32], ymm3
    vmovups     ymmword ptr [rdx +  0], ymm4
    vmovups     ymmword ptr [rdx + 32], ymm5
    vmovups     ymmword ptr [rcx +  0], ymm6
    vmovups     ymmword ptr [rcx + 32], ymm7
    vmovups     ymmword ptr [r9  +  0], ymm8
    vmovups     ymmword ptr [r9  + 32], ymm9
    vmovups     ymmword ptr [r10 +  0], ymm10
    vmovups     ymmword ptr [r10 + 32], ymm11
    jmp         ASMIE_L(gf32_next_is)

    /* Clean exact tail epilogue for mr < 6 or nr < 16 (zero OOB reads/writes!) */
ASMIE_L(gf32_epil_tail):
    lea         rbp, [rsp + GF32_TAIL_OFF]
    vmovaps     ymmword ptr [rbp +   0], ymm0
    vmovaps     ymmword ptr [rbp +  32], ymm1
    vmovaps     ymmword ptr [rbp +  64], ymm2
    vmovaps     ymmword ptr [rbp +  96], ymm3
    vmovaps     ymmword ptr [rbp + 128], ymm4
    vmovaps     ymmword ptr [rbp + 160], ymm5
    vmovaps     ymmword ptr [rbp + 192], ymm6
    vmovaps     ymmword ptr [rbp + 224], ymm7
    vmovaps     ymmword ptr [rbp + 256], ymm8
    vmovaps     ymmword ptr [rbp + 288], ymm9
    vmovaps     ymmword ptr [rbp + 320], ymm10
    vmovaps     ymmword ptr [rbp + 352], ymm11

    mov         r14, [rsp + GF32_LOC_OFF + 120] /* nr (1..16) */
    cmp         r14, 16
    jne         ASMIE_L(gf32_epil_nmask)

    /* Fast mr < 6, nr == 16 path: plain vmovups (avoids slow Skylake vmaskmovps!) */
    test        rax, rax
    jz          ASMIE_L(gf32_tail16_ovw)
ASMIE_L(gf32_tail16_acc):
    vmovaps     ymm0, ymmword ptr [rbp +  0]
    vmovaps     ymm1, ymmword ptr [rbp + 32]
    vaddps      ymm0, ymm0, ymmword ptr [rdi +  0]
    vaddps      ymm1, ymm1, ymmword ptr [rdi + 32]
    vmovups     ymmword ptr [rdi +  0], ymm0
    vmovups     ymmword ptr [rdi + 32], ymm1
    add         rbp, 64
    add         rdi, r13
    dec         r12
    jnz         ASMIE_L(gf32_tail16_acc)
    jmp         ASMIE_L(gf32_next_is)

ASMIE_L(gf32_tail16_ovw):
    vmovaps     ymm0, ymmword ptr [rbp +  0]
    vmovaps     ymm1, ymmword ptr [rbp + 32]
    vmovups     ymmword ptr [rdi +  0], ymm0
    vmovups     ymmword ptr [rdi + 32], ymm1
    add         rbp, 64
    add         rdi, r13
    dec         r12
    jnz         ASMIE_L(gf32_tail16_ovw)
    jmp         ASMIE_L(gf32_next_is)

ASMIE_L(gf32_epil_nmask):
    lea         r15, [rip + ASMIE_L(gf32_nmask_tbl)]
    mov         rcx, 16
    sub         rcx, r14
    vmovdqu     ymm14, ymmword ptr [r15 + rcx*4 +  0]
    vmovdqu     ymm15, ymmword ptr [r15 + rcx*4 + 32]

    test        rax, rax
    jz          ASMIE_L(gf32_tail_ovw_lp)

ASMIE_L(gf32_tail_acc_lp):
    vmovaps     ymm0, ymmword ptr [rbp +  0]
    vmovaps     ymm1, ymmword ptr [rbp + 32]
    vmaskmovps  ymm2, ymm14, ymmword ptr [rdi +  0]
    vaddps      ymm0, ymm0, ymm2
    vmaskmovps  ymmword ptr [rdi +  0], ymm14, ymm0
    cmp         r14, 8
    jbe         ASMIE_L(gf32_tail_acc_nx)
    vmaskmovps  ymm3, ymm15, ymmword ptr [rdi + 32]
    vaddps      ymm1, ymm1, ymm3
    vmaskmovps  ymmword ptr [rdi + 32], ymm15, ymm1
ASMIE_L(gf32_tail_acc_nx):
    add         rbp, 64
    add         rdi, r13
    dec         r12
    jnz         ASMIE_L(gf32_tail_acc_lp)
    jmp         ASMIE_L(gf32_next_is)

ASMIE_L(gf32_tail_ovw_lp):
    vmovaps     ymm0, ymmword ptr [rbp +  0]
    vmovaps     ymm1, ymmword ptr [rbp + 32]
    vmaskmovps  ymmword ptr [rdi +  0], ymm14, ymm0
    cmp         r14, 8
    jbe         ASMIE_L(gf32_tail_ovw_nx)
    vmaskmovps  ymmword ptr [rdi + 32], ymm15, ymm1
ASMIE_L(gf32_tail_ovw_nx):
    add         rbp, 64
    add         rdi, r13
    dec         r12
    jnz         ASMIE_L(gf32_tail_ovw_lp)

ASMIE_L(gf32_next_is):
    mov         rax, [rsp + GF32_LOC_OFF + 152] /* strip_stride */
    add         qword ptr [rsp + GF32_LOC_OFF + 136], rax
    add         qword ptr [rsp + GF32_LOC_OFF + 128], 6
    mov         rax, [rsp + GF32_LOC_OFF + 128]
    cmp         rax, [rsp + GF32_LOC_OFF + 104]
    jb          ASMIE_L(gf32_loop_is)

    /* Next j0 (+= 16) */
    add         qword ptr [rsp + GF32_LOC_OFF + 112], 16
    mov         rax, [rsp + GF32_LOC_OFF + 112]
    cmp         rax, [rsp + GF32_LOC_OFF + 32]
    jb          ASMIE_L(gf32_loop_j)

    /* Next ib (+= 66) */
    add         qword ptr [rsp + GF32_LOC_OFF + 96], GF32_MC
    mov         rax, [rsp + GF32_LOC_OFF + 96]
    cmp         rax, [rsp + GF32_LOC_OFF + 24]
    jb          ASMIE_L(gf32_loop_ib)

    /* Next k0 (+= 256) */
    add         qword ptr [rsp + GF32_LOC_OFF + 80], GF32_KC
    mov         rax, [rsp + GF32_LOC_OFF + 80]
    cmp         rax, [rsp + GF32_LOC_OFF + 40]
    jb          ASMIE_L(gf32_loop_k)
    jmp         ASMIE_L(gf32_done)

    /* ========================================================================
     * Direct Register-Blocked Small-M Path (M = 1..7, KC_DIR = 512):
     *   Zero B-transpose packing, zero vmaskmovps! Keeps A[mr, 512] in L1d.
     *   Dispatches 5x2 (M=5,7), 4x3 (M=4,6), 2x4 (M=2,3,6,7), 1x4 (M=1,3).
     * ======================================================================== */
ASMIE_ALIGN_CODE
ASMIE_L(gf32_small_m):
    mov         qword ptr [rsp + GF32_LOC_OFF + 80], 0 /* k0 = 0 */

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_sm_kloop):
    mov         r9,  [rsp + GF32_LOC_OFF + 80] /* k0 */
    mov         rax, [rsp + GF32_LOC_OFF + 40] /* K */
    sub         rax, r9
    cmp         rax, 512
    jbe         ASMIE_L(gf32_sm_kc_ok)
    mov         rax, 512
ASMIE_L(gf32_sm_kc_ok):
    mov         [rsp + GF32_LOC_OFF + 88], rax /* kc */

    mov         rax, [rsp + GF32_LOC_OFF + 24] /* m_rem = M */
    mov         [rsp + GF32_LOC_OFF + 96], rax
    mov         rax, [rsp + GF32_LOC_OFF + 8]  /* a_cur = &A[0, k0] */
    lea         rax, [rax + r9*4]
    mov         [rsp + GF32_LOC_OFF + 104], rax
    mov         rax, [rsp + GF32_LOC_OFF + 0]  /* c_cur = &C[0, 0] */
    mov         [rsp + GF32_LOC_OFF + 112], rax
    mov         rax, [rsp + GF32_LOC_OFF + 16] /* b_kbase = &B[0, k0] */
    lea         rax, [rax + r9*4]
    mov         [rsp + GF32_LOC_OFF + 120], rax

ASMIE_L(gf32_sm_dispatch):
    mov         rax, [rsp + GF32_LOC_OFF + 96] /* m_rem */
    test        rax, rax
    jz          ASMIE_L(gf32_sm_next_k)
    cmp         rax, 5
    je          ASMIE_L(gf32_sm_5x2)
    cmp         rax, 7
    je          ASMIE_L(gf32_sm_5x2)
    cmp         rax, 4
    jae         ASMIE_L(gf32_sm_4x3)
    cmp         rax, 2
    jae         ASMIE_L(gf32_sm_2x4)
    jmp         ASMIE_L(gf32_sm_1x4)

    /* -------- 5 x 2 direct dot micro-tile (10 YMM accs, 100% M=5 spec verify!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gf32_sm_5x2):
    mov         r8,  [rsp + GF32_LOC_OFF + 104] /* a0 */
    mov         rax, [rsp + GF32_LOC_OFF + 64]  /* lda */
    lea         r9,  [r8  + rax]                /* a1 */
    lea         r10, [r9  + rax]                /* a2 */
    lea         r11, [r10 + rax]                /* a3 */
    lea         r12, [r11 + rax]                /* a4 */

    mov         r13, [rsp + GF32_LOC_OFF + 120] /* b_cur */
    mov         rdi, [rsp + GF32_LOC_OFF + 112] /* c_cur */
    mov         rsi, [rsp + GF32_LOC_OFF + 32]  /* n_rem */
    mov         rdx, [rsp + GF32_LOC_OFF + 72]  /* ldb */
    mov         r15, [rsp + GF32_LOC_OFF + 88]  /* kc */
    mov         rbx, r15
    and         rbx, -8
    shl         rbx, 2                          /* kc8_bytes */
    shl         r15, 2                          /* kc_bytes */

    cmp         rsi, 2
    jb          ASMIE_L(gf32_sm_5x1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_sm_5x2_n):
    lea         r14, [r13 + rdx]                /* b1 */
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7
    vxorps      ymm8, ymm8, ymm8
    vxorps      ymm9, ymm9, ymm9

    xor         rax, rax
    test        rbx, rbx
    jz          ASMIE_L(gf32_sm_5x2_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_sm_5x2_k8):
    vmovups     ymm10, ymmword ptr [r13 + rax]
    vmovups     ymm11, ymmword ptr [r14 + rax]
    vmovups     ymm12, ymmword ptr [r8  + rax]
    vmovups     ymm13, ymmword ptr [r9  + rax]
    vfmadd231ps ymm0,  ymm12, ymm10
    vfmadd231ps ymm5,  ymm12, ymm11
    vmovups     ymm14, ymmword ptr [r10 + rax]
    vfmadd231ps ymm1,  ymm13, ymm10
    vfmadd231ps ymm6,  ymm13, ymm11
    vmovups     ymm15, ymmword ptr [r11 + rax]
    vfmadd231ps ymm2,  ymm14, ymm10
    vfmadd231ps ymm7,  ymm14, ymm11
    vmovups     ymm12, ymmword ptr [r12 + rax]
    vfmadd231ps ymm3,  ymm15, ymm10
    vfmadd231ps ymm8,  ymm15, ymm11
    vfmadd231ps ymm4,  ymm12, ymm10
    vfmadd231ps ymm9,  ymm12, ymm11
    add         rax, 32
    cmp         rax, rbx
    jb          ASMIE_L(gf32_sm_5x2_k8)

ASMIE_L(gf32_sm_5x2_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1                /* col0 rows 0..3 */

    vextractf128 xmm1, ymm4, 1
    vaddps      xmm4, xmm4, xmm1
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4                /* col0 row 4 */

    vhaddps     ymm5, ymm5, ymm6
    vhaddps     ymm7, ymm7, ymm8
    vhaddps     ymm5, ymm5, ymm7
    vextractf128 xmm6, ymm5, 1
    vaddps      xmm5, xmm5, xmm6                /* col1 rows 0..3 */

    vextractf128 xmm6, ymm9, 1
    vaddps      xmm9, xmm9, xmm6
    vhaddps     xmm9, xmm9, xmm9
    vhaddps     xmm9, xmm9, xmm9                /* col1 row 4 */

    cmp         rax, r15
    jae         ASMIE_L(gf32_sm_5x2_st)
ASMIE_L(gf32_sm_5x2_kt):
    vbroadcastss xmm10, dword ptr [r13 + rax]
    vbroadcastss xmm11, dword ptr [r14 + rax]
    vmovss      xmm12, dword ptr [r8  + rax]
    vinsertps   xmm12, xmm12, dword ptr [r9  + rax], 0x10
    vinsertps   xmm12, xmm12, dword ptr [r10 + rax], 0x20
    vinsertps   xmm12, xmm12, dword ptr [r11 + rax], 0x30
    vfmadd231ps xmm0, xmm12, xmm10
    vfmadd231ps xmm5, xmm12, xmm11
    vmovss      xmm13, dword ptr [r12 + rax]
    vfmadd231ss xmm4, xmm13, xmm10
    vfmadd231ss xmm9, xmm13, xmm11
    add         rax, 4
    cmp         rax, r15
    jb          ASMIE_L(gf32_sm_5x2_kt)

ASMIE_L(gf32_sm_5x2_st):
    /* Interleave [col0, col1] per row: vpunpckldq/hdq -> 2-float stores! */
    vunpcklps   xmm10, xmm0, xmm5               /* [r0c0, r0c1, r1c0, r1c1] */
    vunpckhps   xmm11, xmm0, xmm5               /* [r2c0, r2c1, r3c0, r3c1] */
    vunpcklps   xmm12, xmm4, xmm9               /* [r4c0, r4c1, ...] */

    mov         rcx, [rsp + GF32_LOC_OFF + 56]  /* ldc */
    mov         rbp, rdi
    mov         rax, [rsp + GF32_LOC_OFF + 48]
    and         rax, 1
    or          rax, [rsp + GF32_LOC_OFF + 80]
    jnz         ASMIE_L(gf32_sm_5x2_acc)

    vmovlps     qword ptr [rbp], xmm10
    add         rbp, rcx
    vmovhps     qword ptr [rbp], xmm10
    add         rbp, rcx
    vmovlps     qword ptr [rbp], xmm11
    add         rbp, rcx
    vmovhps     qword ptr [rbp], xmm11
    add         rbp, rcx
    vmovlps     qword ptr [rbp], xmm12
    jmp         ASMIE_L(gf32_sm_5x2_nx)

ASMIE_L(gf32_sm_5x2_acc):
    vmovsd      xmm13, qword ptr [rbp]
    vaddps      xmm13, xmm13, xmm10
    vmovlps     qword ptr [rbp], xmm13
    add         rbp, rcx
    vmovhlps    xmm14, xmm10, xmm10
    vmovsd      xmm13, qword ptr [rbp]
    vaddps      xmm13, xmm13, xmm14
    vmovlps     qword ptr [rbp], xmm13
    add         rbp, rcx
    vmovsd      xmm13, qword ptr [rbp]
    vaddps      xmm13, xmm13, xmm11
    vmovlps     qword ptr [rbp], xmm13
    add         rbp, rcx
    vmovhlps    xmm14, xmm11, xmm11
    vmovsd      xmm13, qword ptr [rbp]
    vaddps      xmm13, xmm13, xmm14
    vmovlps     qword ptr [rbp], xmm13
    add         rbp, rcx
    vmovsd      xmm13, qword ptr [rbp]
    vaddps      xmm13, xmm13, xmm12
    vmovlps     qword ptr [rbp], xmm13

ASMIE_L(gf32_sm_5x2_nx):
    add         rdi, 8
    lea         r13, [r14 + rdx]
    sub         rsi, 2
    cmp         rsi, 2
    jae         ASMIE_L(gf32_sm_5x2_n)

ASMIE_L(gf32_sm_5x1_chk):
    test        rsi, rsi
    jz          ASMIE_L(gf32_sm_5_done)

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    xor         rax, rax
    test        rbx, rbx
    jz          ASMIE_L(gf32_sm_5x1_hsum)
ASMIE_L(gf32_sm_5x1_k8):
    vmovups     ymm10, ymmword ptr [r13 + rax]
    vfmadd231ps ymm0, ymm10, ymmword ptr [r8  + rax]
    vfmadd231ps ymm1, ymm10, ymmword ptr [r9  + rax]
    vfmadd231ps ymm2, ymm10, ymmword ptr [r10 + rax]
    vfmadd231ps ymm3, ymm10, ymmword ptr [r11 + rax]
    vfmadd231ps ymm4, ymm10, ymmword ptr [r12 + rax]
    add         rax, 32
    cmp         rax, rbx
    jb          ASMIE_L(gf32_sm_5x1_k8)
ASMIE_L(gf32_sm_5x1_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vextractf128 xmm1, ymm4, 1
    vaddps      xmm4, xmm4, xmm1
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    cmp         rax, r15
    jae         ASMIE_L(gf32_sm_5x1_st)
ASMIE_L(gf32_sm_5x1_kt):
    vbroadcastss xmm10, dword ptr [r13 + rax]
    vmovss      xmm12, dword ptr [r8  + rax]
    vinsertps   xmm12, xmm12, dword ptr [r9  + rax], 0x10
    vinsertps   xmm12, xmm12, dword ptr [r10 + rax], 0x20
    vinsertps   xmm12, xmm12, dword ptr [r11 + rax], 0x30
    vfmadd231ps xmm0, xmm12, xmm10
    vmovss      xmm13, dword ptr [r12 + rax]
    vfmadd231ss xmm4, xmm13, xmm10
    add         rax, 4
    cmp         rax, r15
    jb          ASMIE_L(gf32_sm_5x1_kt)
ASMIE_L(gf32_sm_5x1_st):
    mov         rcx, [rsp + GF32_LOC_OFF + 56]
    mov         rbp, rdi
    mov         rax, [rsp + GF32_LOC_OFF + 48]
    and         rax, 1
    or          rax, [rsp + GF32_LOC_OFF + 80]
    jz          ASMIE_L(gf32_sm_5x1_ovw)
    vaddss      xmm1, xmm0, dword ptr [rbp]
    vmovss      dword ptr [rbp], xmm1
    add         rbp, rcx
    vshufps     xmm1, xmm0, xmm0, 0x55
    vaddss      xmm1, xmm1, dword ptr [rbp]
    vmovss      dword ptr [rbp], xmm1
    add         rbp, rcx
    vshufps     xmm1, xmm0, xmm0, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rbp]
    vmovss      dword ptr [rbp], xmm1
    add         rbp, rcx
    vshufps     xmm1, xmm0, xmm0, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rbp]
    vmovss      dword ptr [rbp], xmm1
    add         rbp, rcx
    vaddss      xmm4, xmm4, dword ptr [rbp]
    vmovss      dword ptr [rbp], xmm4
    jmp         ASMIE_L(gf32_sm_5_done)
ASMIE_L(gf32_sm_5x1_ovw):
    vmovss      dword ptr [rbp], xmm0
    add         rbp, rcx
    vextractps  dword ptr [rbp], xmm0, 1
    add         rbp, rcx
    vextractps  dword ptr [rbp], xmm0, 2
    add         rbp, rcx
    vextractps  dword ptr [rbp], xmm0, 3
    add         rbp, rcx
    vmovss      dword ptr [rbp], xmm4

ASMIE_L(gf32_sm_5_done):
    mov         rax, [rsp + GF32_LOC_OFF + 64]
    lea         rax, [rax + rax*4]
    add         qword ptr [rsp + GF32_LOC_OFF + 104], rax
    mov         rax, [rsp + GF32_LOC_OFF + 56]
    lea         rax, [rax + rax*4]
    add         qword ptr [rsp + GF32_LOC_OFF + 112], rax
    sub         qword ptr [rsp + GF32_LOC_OFF + 96], 5
    jmp         ASMIE_L(gf32_sm_dispatch)

    /* -------- 4 x 3 direct dot micro-tile (12 YMM accs!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gf32_sm_4x3):
    mov         r8,  [rsp + GF32_LOC_OFF + 104] /* a0 */
    mov         rax, [rsp + GF32_LOC_OFF + 64]  /* lda */
    lea         r9,  [r8  + rax]                /* a1 */
    lea         r10, [r9  + rax]                /* a2 */
    lea         r11, [r10 + rax]                /* a3 */

    mov         r12, [rsp + GF32_LOC_OFF + 120] /* b0 */
    mov         rdi, [rsp + GF32_LOC_OFF + 112] /* c_cur */
    mov         rsi, [rsp + GF32_LOC_OFF + 32]  /* n_rem */
    mov         rdx, [rsp + GF32_LOC_OFF + 72]  /* ldb */
    mov         r15, [rsp + GF32_LOC_OFF + 88]  /* kc */
    mov         rbx, r15
    and         rbx, -8
    shl         rbx, 2                          /* kc8_bytes */
    shl         r15, 2                          /* kc_bytes */

    cmp         rsi, 3
    jb          ASMIE_L(gf32_sm_4x1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_sm_4x3_n):
    lea         r13, [r12 + rdx]                /* b1 */
    lea         r14, [r13 + rdx]                /* b2 */
    vxorps      ymm0,  ymm0,  ymm0
    vxorps      ymm1,  ymm1,  ymm1
    vxorps      ymm2,  ymm2,  ymm2
    vxorps      ymm3,  ymm3,  ymm3
    vxorps      ymm4,  ymm4,  ymm4
    vxorps      ymm5,  ymm5,  ymm5
    vxorps      ymm6,  ymm6,  ymm6
    vxorps      ymm7,  ymm7,  ymm7
    vxorps      ymm8,  ymm8,  ymm8
    vxorps      ymm9,  ymm9,  ymm9
    vxorps      ymm10, ymm10, ymm10
    vxorps      ymm11, ymm11, ymm11

    xor         rax, rax
    test        rbx, rbx
    jz          ASMIE_L(gf32_sm_4x3_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_sm_4x3_k8):
    vmovups     ymm12, ymmword ptr [r12 + rax]
    vmovups     ymm13, ymmword ptr [r13 + rax]
    vmovups     ymm14, ymmword ptr [r14 + rax]
    vmovups     ymm15, ymmword ptr [r8  + rax]
    vfmadd231ps ymm0,  ymm15, ymm12
    vfmadd231ps ymm4,  ymm15, ymm13
    vfmadd231ps ymm8,  ymm15, ymm14
    vmovups     ymm15, ymmword ptr [r9  + rax]
    vfmadd231ps ymm1,  ymm15, ymm12
    vfmadd231ps ymm5,  ymm15, ymm13
    vfmadd231ps ymm9,  ymm15, ymm14
    vmovups     ymm15, ymmword ptr [r10 + rax]
    vfmadd231ps ymm2,  ymm15, ymm12
    vfmadd231ps ymm6,  ymm15, ymm13
    vfmadd231ps ymm10, ymm15, ymm14
    vmovups     ymm15, ymmword ptr [r11 + rax]
    vfmadd231ps ymm3,  ymm15, ymm12
    vfmadd231ps ymm7,  ymm15, ymm13
    vfmadd231ps ymm11, ymm15, ymm14
    add         rax, 32
    cmp         rax, rbx
    jb          ASMIE_L(gf32_sm_4x3_k8)

ASMIE_L(gf32_sm_4x3_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1                /* col0: rows 0..3 */

    vhaddps     ymm4, ymm4, ymm5
    vhaddps     ymm6, ymm6, ymm7
    vhaddps     ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5                /* col1: rows 0..3 */

    vhaddps     ymm8, ymm8, ymm9
    vhaddps     ymm10, ymm10, ymm11
    vhaddps     ymm8, ymm8, ymm10
    vextractf128 xmm9, ymm8, 1
    vaddps      xmm8, xmm8, xmm9                /* col2: rows 0..3 */

    cmp         rax, r15
    jae         ASMIE_L(gf32_sm_4x3_st)
ASMIE_L(gf32_sm_4x3_kt):
    vbroadcastss xmm12, dword ptr [r12 + rax]
    vbroadcastss xmm13, dword ptr [r13 + rax]
    vbroadcastss xmm14, dword ptr [r14 + rax]
    vmovss      xmm15, dword ptr [r8  + rax]
    vinsertps   xmm15, xmm15, dword ptr [r9  + rax], 0x10
    vinsertps   xmm15, xmm15, dword ptr [r10 + rax], 0x20
    vinsertps   xmm15, xmm15, dword ptr [r11 + rax], 0x30
    vfmadd231ps xmm0, xmm15, xmm12
    vfmadd231ps xmm4, xmm15, xmm13
    vfmadd231ps xmm8, xmm15, xmm14
    add         rax, 4
    cmp         rax, r15
    jb          ASMIE_L(gf32_sm_4x3_kt)

ASMIE_L(gf32_sm_4x3_st):
    /* Transpose 4x3: xmm0(c0), xmm4(c1), xmm8(c2) -> per-row stores */
    vunpcklps   xmm12, xmm0, xmm4               /* [r0c0, r0c1, r1c0, r1c1] */
    vunpckhps   xmm13, xmm0, xmm4               /* [r2c0, r2c1, r3c0, r3c1] */
    mov         rcx, [rsp + GF32_LOC_OFF + 56]
    mov         rbp, rdi
    mov         rax, [rsp + GF32_LOC_OFF + 48]
    and         rax, 1
    or          rax, [rsp + GF32_LOC_OFF + 80]
    jnz         ASMIE_L(gf32_sm_4x3_acc)

    vmovlps     qword ptr [rbp + 0], xmm12
    vmovss      dword ptr [rbp + 8], xmm8
    add         rbp, rcx
    vmovhps     qword ptr [rbp + 0], xmm12
    vextractps  dword ptr [rbp + 8], xmm8, 1
    add         rbp, rcx
    vmovlps     qword ptr [rbp + 0], xmm13
    vextractps  dword ptr [rbp + 8], xmm8, 2
    add         rbp, rcx
    vmovhps     qword ptr [rbp + 0], xmm13
    vextractps  dword ptr [rbp + 8], xmm8, 3
    jmp         ASMIE_L(gf32_sm_4x3_nx)

ASMIE_L(gf32_sm_4x3_acc):
    vmovsd      xmm14, qword ptr [rbp + 0]
    vaddps      xmm14, xmm14, xmm12
    vmovlps     qword ptr [rbp + 0], xmm14
    vaddss      xmm15, xmm8, dword ptr [rbp + 8]
    vmovss      dword ptr [rbp + 8], xmm15
    add         rbp, rcx

    vmovhlps    xmm1,  xmm12, xmm12
    vmovsd      xmm14, qword ptr [rbp + 0]
    vaddps      xmm14, xmm14, xmm1
    vmovlps     qword ptr [rbp + 0], xmm14
    vshufps     xmm15, xmm8, xmm8, 0x55
    vaddss      xmm15, xmm15, dword ptr [rbp + 8]
    vmovss      dword ptr [rbp + 8], xmm15
    add         rbp, rcx

    vmovsd      xmm14, qword ptr [rbp + 0]
    vaddps      xmm14, xmm14, xmm13
    vmovlps     qword ptr [rbp + 0], xmm14
    vshufps     xmm15, xmm8, xmm8, 0xAA
    vaddss      xmm15, xmm15, dword ptr [rbp + 8]
    vmovss      dword ptr [rbp + 8], xmm15
    add         rbp, rcx

    vmovhlps    xmm1,  xmm13, xmm13
    vmovsd      xmm14, qword ptr [rbp + 0]
    vaddps      xmm14, xmm14, xmm1
    vmovlps     qword ptr [rbp + 0], xmm14
    vshufps     xmm15, xmm8, xmm8, 0xFF
    vaddss      xmm15, xmm15, dword ptr [rbp + 8]
    vmovss      dword ptr [rbp + 8], xmm15

ASMIE_L(gf32_sm_4x3_nx):
    add         rdi, 12
    lea         r12, [r14 + rdx]
    sub         rsi, 3
    cmp         rsi, 3
    jae         ASMIE_L(gf32_sm_4x3_n)

ASMIE_L(gf32_sm_4x1_chk):
    test        rsi, rsi
    jz          ASMIE_L(gf32_sm_4_done)
ASMIE_L(gf32_sm_4x1_n):
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    xor         rax, rax
    test        rbx, rbx
    jz          ASMIE_L(gf32_sm_4x1_hsum)
ASMIE_L(gf32_sm_4x1_k8):
    vmovups     ymm12, ymmword ptr [r12 + rax]
    vfmadd231ps ymm0, ymm12, ymmword ptr [r8  + rax]
    vfmadd231ps ymm1, ymm12, ymmword ptr [r9  + rax]
    vfmadd231ps ymm2, ymm12, ymmword ptr [r10 + rax]
    vfmadd231ps ymm3, ymm12, ymmword ptr [r11 + rax]
    add         rax, 32
    cmp         rax, rbx
    jb          ASMIE_L(gf32_sm_4x1_k8)
ASMIE_L(gf32_sm_4x1_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    cmp         rax, r15
    jae         ASMIE_L(gf32_sm_4x1_st)
ASMIE_L(gf32_sm_4x1_kt):
    vbroadcastss xmm12, dword ptr [r12 + rax]
    vmovss      xmm15, dword ptr [r8  + rax]
    vinsertps   xmm15, xmm15, dword ptr [r9  + rax], 0x10
    vinsertps   xmm15, xmm15, dword ptr [r10 + rax], 0x20
    vinsertps   xmm15, xmm15, dword ptr [r11 + rax], 0x30
    vfmadd231ps xmm0, xmm15, xmm12
    add         rax, 4
    cmp         rax, r15
    jb          ASMIE_L(gf32_sm_4x1_kt)
ASMIE_L(gf32_sm_4x1_st):
    mov         rcx, [rsp + GF32_LOC_OFF + 56]
    mov         rbp, rdi
    mov         rax, [rsp + GF32_LOC_OFF + 48]
    and         rax, 1
    or          rax, [rsp + GF32_LOC_OFF + 80]
    jz          ASMIE_L(gf32_sm_4x1_ovw)
    vaddss      xmm1, xmm0, dword ptr [rbp]
    vmovss      dword ptr [rbp], xmm1
    add         rbp, rcx
    vshufps     xmm1, xmm0, xmm0, 0x55
    vaddss      xmm1, xmm1, dword ptr [rbp]
    vmovss      dword ptr [rbp], xmm1
    add         rbp, rcx
    vshufps     xmm1, xmm0, xmm0, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rbp]
    vmovss      dword ptr [rbp], xmm1
    add         rbp, rcx
    vshufps     xmm1, xmm0, xmm0, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rbp]
    vmovss      dword ptr [rbp], xmm1
    jmp         ASMIE_L(gf32_sm_4x1_nx)
ASMIE_L(gf32_sm_4x1_ovw):
    vmovss      dword ptr [rbp], xmm0
    add         rbp, rcx
    vextractps  dword ptr [rbp], xmm0, 1
    add         rbp, rcx
    vextractps  dword ptr [rbp], xmm0, 2
    add         rbp, rcx
    vextractps  dword ptr [rbp], xmm0, 3
ASMIE_L(gf32_sm_4x1_nx):
    add         rdi, 4
    add         r12, rdx
    dec         rsi
    jnz         ASMIE_L(gf32_sm_4x1_n)

ASMIE_L(gf32_sm_4_done):
    mov         rax, [rsp + GF32_LOC_OFF + 64]
    shl         rax, 2
    add         qword ptr [rsp + GF32_LOC_OFF + 104], rax
    mov         rax, [rsp + GF32_LOC_OFF + 56]
    shl         rax, 2
    add         qword ptr [rsp + GF32_LOC_OFF + 112], rax
    sub         qword ptr [rsp + GF32_LOC_OFF + 96], 4
    jmp         ASMIE_L(gf32_sm_dispatch)

    /* -------- 2 x 4 direct dot micro-tile (8 YMM accs!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gf32_sm_2x4):
    mov         r8,  [rsp + GF32_LOC_OFF + 104] /* a0 */
    mov         r9,  r8
    add         r9,  [rsp + GF32_LOC_OFF + 64]  /* a1 */
    mov         r10, [rsp + GF32_LOC_OFF + 120] /* b0 */
    mov         rdi, [rsp + GF32_LOC_OFF + 112] /* c0 */
    mov         rcx, [rsp + GF32_LOC_OFF + 56]  /* ldc */
    lea         rbp, [rdi + rcx]                /* c1 */
    mov         rsi, [rsp + GF32_LOC_OFF + 32]  /* n_rem */
    mov         rdx, [rsp + GF32_LOC_OFF + 72]  /* ldb */
    mov         r15, [rsp + GF32_LOC_OFF + 88]  /* kc */
    mov         rbx, r15
    and         rbx, -8
    shl         rbx, 2
    shl         r15, 2

    cmp         rsi, 4
    jb          ASMIE_L(gf32_sm_2x1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_sm_2x4_n):
    lea         r11, [r10 + rdx]
    lea         r12, [r11 + rdx]
    lea         r13, [r12 + rdx]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    xor         rax, rax
    test        rbx, rbx
    jz          ASMIE_L(gf32_sm_2x4_hsum)
ASMIE_ALIGN_LOOP
ASMIE_L(gf32_sm_2x4_k8):
    vmovups     ymm8,  ymmword ptr [r8  + rax]
    vmovups     ymm9,  ymmword ptr [r9  + rax]
    vmovups     ymm10, ymmword ptr [r10 + rax]
    vmovups     ymm11, ymmword ptr [r11 + rax]
    vmovups     ymm12, ymmword ptr [r12 + rax]
    vmovups     ymm13, ymmword ptr [r13 + rax]
    vfmadd231ps ymm0, ymm8, ymm10
    vfmadd231ps ymm1, ymm8, ymm11
    vfmadd231ps ymm2, ymm8, ymm12
    vfmadd231ps ymm3, ymm8, ymm13
    vfmadd231ps ymm4, ymm9, ymm10
    vfmadd231ps ymm5, ymm9, ymm11
    vfmadd231ps ymm6, ymm9, ymm12
    vfmadd231ps ymm7, ymm9, ymm13
    add         rax, 32
    cmp         rax, rbx
    jb          ASMIE_L(gf32_sm_2x4_k8)

ASMIE_L(gf32_sm_2x4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1                /* row0: cols 0..3 */

    vhaddps     ymm4, ymm4, ymm5
    vhaddps     ymm6, ymm6, ymm7
    vhaddps     ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5                /* row1: cols 0..3 */

    cmp         rax, r15
    jae         ASMIE_L(gf32_sm_2x4_st)
ASMIE_L(gf32_sm_2x4_kt):
    vbroadcastss xmm8, dword ptr [r8 + rax]
    vbroadcastss xmm9, dword ptr [r9 + rax]
    vmovss      xmm10, dword ptr [r10 + rax]
    vinsertps   xmm10, xmm10, dword ptr [r11 + rax], 0x10
    vinsertps   xmm10, xmm10, dword ptr [r12 + rax], 0x20
    vinsertps   xmm10, xmm10, dword ptr [r13 + rax], 0x30
    vfmadd231ps xmm0, xmm8, xmm10
    vfmadd231ps xmm4, xmm9, xmm10
    add         rax, 4
    cmp         rax, r15
    jb          ASMIE_L(gf32_sm_2x4_kt)

ASMIE_L(gf32_sm_2x4_st):
    mov         rax, [rsp + GF32_LOC_OFF + 48]
    and         rax, 1
    or          rax, [rsp + GF32_LOC_OFF + 80]
    jz          ASMIE_L(gf32_sm_2x4_ovw)
    vaddps      xmm0, xmm0, xmmword ptr [rdi]
    vaddps      xmm4, xmm4, xmmword ptr [rbp]
ASMIE_L(gf32_sm_2x4_ovw):
    vmovups     xmmword ptr [rdi], xmm0
    vmovups     xmmword ptr [rbp], xmm4
    add         rdi, 16
    add         rbp, 16
    lea         r10, [r13 + rdx]
    sub         rsi, 4
    cmp         rsi, 4
    jae         ASMIE_L(gf32_sm_2x4_n)

ASMIE_L(gf32_sm_2x1_chk):
    test        rsi, rsi
    jz          ASMIE_L(gf32_sm_2_done)
ASMIE_L(gf32_sm_2x1_n):
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    xor         rax, rax
    test        rbx, rbx
    jz          ASMIE_L(gf32_sm_2x1_hsum)
ASMIE_L(gf32_sm_2x1_k8):
    vmovups     ymm10, ymmword ptr [r10 + rax]
    vfmadd231ps ymm0, ymm10, ymmword ptr [r8 + rax]
    vfmadd231ps ymm1, ymm10, ymmword ptr [r9 + rax]
    add         rax, 32
    cmp         rax, rbx
    jb          ASMIE_L(gf32_sm_2x1_k8)
ASMIE_L(gf32_sm_2x1_hsum):
    vextractf128 xmm2, ymm0, 1
    vaddps      xmm0, xmm0, xmm2
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vextractf128 xmm2, ymm1, 1
    vaddps      xmm1, xmm1, xmm2
    vhaddps     xmm1, xmm1, xmm1
    vhaddps     xmm1, xmm1, xmm1
    cmp         rax, r15
    jae         ASMIE_L(gf32_sm_2x1_st)
ASMIE_L(gf32_sm_2x1_kt):
    vmovss      xmm10, dword ptr [r10 + rax]
    vfmadd231ss xmm0, xmm10, dword ptr [r8 + rax]
    vfmadd231ss xmm1, xmm10, dword ptr [r9 + rax]
    add         rax, 4
    cmp         rax, r15
    jb          ASMIE_L(gf32_sm_2x1_kt)
ASMIE_L(gf32_sm_2x1_st):
    mov         rax, [rsp + GF32_LOC_OFF + 48]
    and         rax, 1
    or          rax, [rsp + GF32_LOC_OFF + 80]
    jz          ASMIE_L(gf32_sm_2x1_ovw)
    vaddss      xmm0, xmm0, dword ptr [rdi]
    vaddss      xmm1, xmm1, dword ptr [rbp]
ASMIE_L(gf32_sm_2x1_ovw):
    vmovss      dword ptr [rdi], xmm0
    vmovss      dword ptr [rbp], xmm1
    add         rdi, 4
    add         rbp, 4
    add         r10, rdx
    dec         rsi
    jnz         ASMIE_L(gf32_sm_2x1_n)

ASMIE_L(gf32_sm_2_done):
    mov         rax, [rsp + GF32_LOC_OFF + 64]
    shl         rax, 1
    add         qword ptr [rsp + GF32_LOC_OFF + 104], rax
    mov         rax, [rsp + GF32_LOC_OFF + 56]
    shl         rax, 1
    add         qword ptr [rsp + GF32_LOC_OFF + 112], rax
    sub         qword ptr [rsp + GF32_LOC_OFF + 96], 2
    jmp         ASMIE_L(gf32_sm_dispatch)

    /* -------- 1 x 4 direct dot micro-tile (2x K-unrolled!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gf32_sm_1x4):
    mov         r8,  [rsp + GF32_LOC_OFF + 104] /* a0 */
    mov         r10, [rsp + GF32_LOC_OFF + 120] /* b0 */
    mov         rdi, [rsp + GF32_LOC_OFF + 112] /* c0 */
    mov         rsi, [rsp + GF32_LOC_OFF + 32]  /* n_rem */
    mov         rdx, [rsp + GF32_LOC_OFF + 72]  /* ldb */
    mov         r15, [rsp + GF32_LOC_OFF + 88]  /* kc */
    mov         rbx, r15
    and         rbx, -16
    shl         rbx, 2
    mov         r14, r15
    and         r14, -8
    shl         r14, 2
    shl         r15, 2

    cmp         rsi, 4
    jb          ASMIE_L(gf32_sm_1x1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gf32_sm_1x4_n):
    lea         r11, [r10 + rdx]
    lea         r12, [r11 + rdx]
    lea         r13, [r12 + rdx]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    xor         rax, rax
    test        rbx, rbx
    jz          ASMIE_L(gf32_sm_1x4_r8)
ASMIE_ALIGN_LOOP
ASMIE_L(gf32_sm_1x4_k16):
    vmovups     ymm8, ymmword ptr [r8 + rax +  0]
    vmovups     ymm9, ymmword ptr [r8 + rax + 32]
    vfmadd231ps ymm0, ymm8, ymmword ptr [r10 + rax +  0]
    vfmadd231ps ymm4, ymm9, ymmword ptr [r10 + rax + 32]
    vfmadd231ps ymm1, ymm8, ymmword ptr [r11 + rax +  0]
    vfmadd231ps ymm5, ymm9, ymmword ptr [r11 + rax + 32]
    vfmadd231ps ymm2, ymm8, ymmword ptr [r12 + rax +  0]
    vfmadd231ps ymm6, ymm9, ymmword ptr [r12 + rax + 32]
    vfmadd231ps ymm3, ymm8, ymmword ptr [r13 + rax +  0]
    vfmadd231ps ymm7, ymm9, ymmword ptr [r13 + rax + 32]
    add         rax, 64
    cmp         rax, rbx
    jb          ASMIE_L(gf32_sm_1x4_k16)
    vaddps      ymm0, ymm0, ymm4
    vaddps      ymm1, ymm1, ymm5
    vaddps      ymm2, ymm2, ymm6
    vaddps      ymm3, ymm3, ymm7

ASMIE_L(gf32_sm_1x4_r8):
    cmp         rax, r14
    jae         ASMIE_L(gf32_sm_1x4_hsum)
    vmovups     ymm8, ymmword ptr [r8 + rax]
    vfmadd231ps ymm0, ymm8, ymmword ptr [r10 + rax]
    vfmadd231ps ymm1, ymm8, ymmword ptr [r11 + rax]
    vfmadd231ps ymm2, ymm8, ymmword ptr [r12 + rax]
    vfmadd231ps ymm3, ymm8, ymmword ptr [r13 + rax]
    add         rax, 32

ASMIE_L(gf32_sm_1x4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    cmp         rax, r15
    jae         ASMIE_L(gf32_sm_1x4_st)
ASMIE_L(gf32_sm_1x4_kt):
    vbroadcastss xmm8, dword ptr [r8 + rax]
    vmovss      xmm4, dword ptr [r10 + rax]
    vinsertps   xmm4, xmm4, dword ptr [r11 + rax], 0x10
    vinsertps   xmm4, xmm4, dword ptr [r12 + rax], 0x20
    vinsertps   xmm4, xmm4, dword ptr [r13 + rax], 0x30
    vfmadd231ps xmm0, xmm4, xmm8
    add         rax, 4
    cmp         rax, r15
    jb          ASMIE_L(gf32_sm_1x4_kt)
ASMIE_L(gf32_sm_1x4_st):
    mov         rax, [rsp + GF32_LOC_OFF + 48]
    and         rax, 1
    or          rax, [rsp + GF32_LOC_OFF + 80]
    jz          ASMIE_L(gf32_sm_1x4_ovw)
    vaddps      xmm0, xmm0, xmmword ptr [rdi]
ASMIE_L(gf32_sm_1x4_ovw):
    vmovups     xmmword ptr [rdi], xmm0
    add         rdi, 16
    lea         r10, [r13 + rdx]
    sub         rsi, 4
    cmp         rsi, 4
    jae         ASMIE_L(gf32_sm_1x4_n)

ASMIE_L(gf32_sm_1x1_chk):
    test        rsi, rsi
    jz          ASMIE_L(gf32_sm_1_done)
ASMIE_L(gf32_sm_1x1_n):
    vxorps      ymm0, ymm0, ymm0
    xor         rax, rax
    cmp         rax, r14
    jae         ASMIE_L(gf32_sm_1x1_hsum)
ASMIE_L(gf32_sm_1x1_k8):
    vmovups     ymm8, ymmword ptr [r8 + rax]
    vfmadd231ps ymm0, ymm8, ymmword ptr [r10 + rax]
    add         rax, 32
    cmp         rax, r14
    jb          ASMIE_L(gf32_sm_1x1_k8)
ASMIE_L(gf32_sm_1x1_hsum):
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    cmp         rax, r15
    jae         ASMIE_L(gf32_sm_1x1_st)
ASMIE_L(gf32_sm_1x1_kt):
    vmovss      xmm8, dword ptr [r8 + rax]
    vfmadd231ss xmm0, xmm8, dword ptr [r10 + rax]
    add         rax, 4
    cmp         rax, r15
    jb          ASMIE_L(gf32_sm_1x1_kt)
ASMIE_L(gf32_sm_1x1_st):
    mov         rax, [rsp + GF32_LOC_OFF + 48]
    and         rax, 1
    or          rax, [rsp + GF32_LOC_OFF + 80]
    jz          ASMIE_L(gf32_sm_1x1_ovw)
    vaddss      xmm0, xmm0, dword ptr [rdi]
ASMIE_L(gf32_sm_1x1_ovw):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         r10, rdx
    dec         rsi
    jnz         ASMIE_L(gf32_sm_1x1_n)

ASMIE_L(gf32_sm_1_done):
    mov         rax, [rsp + GF32_LOC_OFF + 64]
    add         qword ptr [rsp + GF32_LOC_OFF + 104], rax
    mov         rax, [rsp + GF32_LOC_OFF + 56]
    add         qword ptr [rsp + GF32_LOC_OFF + 112], rax
    dec         qword ptr [rsp + GF32_LOC_OFF + 96]
    jmp         ASMIE_L(gf32_sm_dispatch)

ASMIE_L(gf32_sm_next_k):
    add         qword ptr [rsp + GF32_LOC_OFF + 80], 512
    mov         rax, [rsp + GF32_LOC_OFF + 80]
    cmp         rax, [rsp + GF32_LOC_OFF + 40]
    jb          ASMIE_L(gf32_sm_kloop)

ASMIE_L(gf32_done):
    mov         rsp, [rsp + GF32_LOC_OFF + 144]
    ASMIE_X64_EPILOGUE 6, 10, 1, 0
ASMIE_FUNC_END asmie_gemm_tiled_f32_avx2


/* ============================================================================
 * 2. void asmie_gemm_tiled_q8_0_q8_0_avx2(float *c, const void *a_q8,
 *                                         const void *b_q8,
 *                                         const asmie_gemm_params_t *p)
 *    L1d-resident pre-packed 8-token A_pack (KC_BLK=64 = 18 KB) + 8x1 register
 *    tiling (ymm0..7 = 8 token accs, ymm8 = gm_ones_i16 IN REGISTER, 1 weight
 *    load + 1 abs(b) + 1 FP16 d_b decode amortized across ALL 8 tokens!).
 * ============================================================================ */
#define GQ8_KC_BLK       64                 /* 64 blocks = 2048 elems */
#define GQ8_APACK_STRIDE 288                /* 256B qs (8x32B) + 32B d_a[0..7] */
#define GQ8_SC_OFF       18432              /* 64 * 288 = 18,432B; 32B scale slot */
#define GQ8_LOC_OFF      18496
#define GQ8_FRAME_SZ     18752              /* 18496 + 192 + 64 align pad */

.macro _ASMIE_GQ8_TOK tok_idx, acc_ymm
    vmovdqa      ymm15, ymmword ptr [r12 + (\tok_idx) * 32]
    vpsignb      ymm15, ymm15, ymm14
    vpmaddubsw   ymm15, ymm13, ymm15
    vpmaddwd     ymm15, ymm15, ymm8
    vcvtdq2ps    ymm15, ymm15
    vbroadcastss ymm12, dword ptr [rsp + GQ8_SC_OFF + (\tok_idx) * 4]
    vfmadd231ps  \acc_ymm, ymm15, ymm12
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q8_0_q8_0_avx2
    /* Local vars at [rsp + GQ8_LOC_OFF + off]:
     *   +  0 : c_base    +  8 : a_base    + 16 : b_base
     *   + 24 : M         + 32 : N         + 40 : nb (K/32)
     *   + 48 : flags     + 56 : ldc       + 64 : lda
     *   + 72 : ldb       + 80 : i_rem     + 88 : j_rem
     *   + 96 : b_cur     +104 : c_col_off +112 : a_row0
     *   +120 : c_row0    +128 : k_blk0    +136 : kb
     *   +144 : k_boff    +152 : saved_rsp
     */
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 0

    _ASMIE_ALLOC_ALIGNED64 GQ8_FRAME_SZ, (GQ8_LOC_OFF + 152), gq8

    mov         [rsp + GQ8_LOC_OFF +  0], rdi
    mov         [rsp + GQ8_LOC_OFF +  8], rsi
    mov         [rsp + GQ8_LOC_OFF + 16], rdx

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    mov         [rsp + GQ8_LOC_OFF + 24], rax
    mov         r8d, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    mov         [rsp + GQ8_LOC_OFF + 32], r8
    mov         r9d, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    shr         r9, 5
    mov         [rsp + GQ8_LOC_OFF + 40], r9
    mov         r10d, dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS]
    mov         [rsp + GQ8_LOC_OFF + 48], r10
    mov         r11, qword ptr [rcx + ASMIE_OFF_GEMM_LDC]
    mov         [rsp + GQ8_LOC_OFF + 56], r11
    mov         r11, qword ptr [rcx + ASMIE_OFF_GEMM_LDA]
    mov         [rsp + GQ8_LOC_OFF + 64], r11
    mov         r11, qword ptr [rcx + ASMIE_OFF_GEMM_LDB]
    mov         [rsp + GQ8_LOC_OFF + 72], r11

    test        rax, rax
    jz          ASMIE_L(gq8_done)
    test        r8, r8
    jz          ASMIE_L(gq8_done)

    mov         [rsp + GQ8_LOC_OFF + 80], rax  /* i_rem */
    mov         [rsp + GQ8_LOC_OFF + 112], rsi /* a_row0 */
    mov         [rsp + GQ8_LOC_OFF + 120], rdi /* c_row0 */

    cmp         rax, 8
    jb          ASMIE_L(gq8_m1_chk)

    /* ======== 8-TOKEN L1-PACKED x 1-WEIGHT MAIN LOOP (ZERO N-TAIL!) ======== */
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m8):
    mov         qword ptr [rsp + GQ8_LOC_OFF + 128], 0 /* k_blk0 = 0 */

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m8_kblk):
    mov         rcx, [rsp + GQ8_LOC_OFF + 128] /* k_blk0 */
    mov         rax, [rsp + GQ8_LOC_OFF + 40]  /* nb */
    sub         rax, rcx
    cmp         rax, GQ8_KC_BLK
    jbe         ASMIE_L(gq8_kb_set)
    mov         rax, GQ8_KC_BLK
ASMIE_L(gq8_kb_set):
    mov         [rsp + GQ8_LOC_OFF + 136], rax /* kb */
    imul        rdx, rcx, ASMIE_SIZEOF_BLOCK_Q8_0
    mov         [rsp + GQ8_LOC_OFF + 144], rdx /* k_boff = k_blk0 * 34 */

    /* ---- Pre-pack 8 tokens' Q8_0 blocks ONCE for ALL N columns! ---- */
    mov         r8,  [rsp + GQ8_LOC_OFF + 112] /* a0 */
    add         r8,  rdx
    mov         r11, [rsp + GQ8_LOC_OFF + 64]  /* lda */
    lea         r9,  [r8  + r11]               /* a1 */
    lea         r10, [r9  + r11]               /* a2 */
    lea         r12, [r10 + r11]               /* a3 */
    lea         r13, [r12 + r11]               /* a4 */
    lea         r14, [r13 + r11]               /* a5 */
    lea         r15, [r14 + r11]               /* a6 */
    lea         rsi, [r15 + r11]               /* a7 */

    mov         rbx, rax                       /* kb */
    mov         rdi, rsp                       /* A_pack dst */
    xor         rbp, rbp
    test        rbx, rbx
    jz          ASMIE_L(gq8_pack_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_pack_lp):
    vmovdqu     ymm0, ymmword ptr [r8  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm1, ymmword ptr [r9  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm2, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm3, ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm4, ymmword ptr [r13 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm5, ymmword ptr [r14 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm6, ymmword ptr [r15 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm7, ymmword ptr [rsi + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +   0], ymm0
    vmovdqa     ymmword ptr [rdi +  32], ymm1
    vmovdqa     ymmword ptr [rdi +  64], ymm2
    vmovdqa     ymmword ptr [rdi +  96], ymm3
    vmovdqa     ymmword ptr [rdi + 128], ymm4
    vmovdqa     ymmword ptr [rdi + 160], ymm5
    vmovdqa     ymmword ptr [rdi + 192], ymm6
    vmovdqa     ymmword ptr [rdi + 224], ymm7

    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r9  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          ecx, edx
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm8, rax

    movzx       eax, word ptr [r13 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r14 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r15 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [rsi + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          ecx, edx
    shl         rcx, 32
    or          rax, rcx
    vpinsrq     xmm8, xmm8, rax, 1
    vcvtph2ps   ymm8, xmm8
    vmovaps     ymmword ptr [rdi + 256], ymm8

    add         rdi, GQ8_APACK_STRIDE
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_pack_lp)

ASMIE_L(gq8_pack_done):
    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    mov         r8,  [rsp + GQ8_LOC_OFF + 16]  /* b_base */
    add         r8,  [rsp + GQ8_LOC_OFF + 144] /* + k_boff */
    mov         r10, [rsp + GQ8_LOC_OFF + 32]  /* j_rem = N */
    mov         r11, [rsp + GQ8_LOC_OFF + 72]  /* ldb */
    mov         rdi, [rsp + GQ8_LOC_OFF + 120] /* c_cur = c_row0 */
    mov         rdx, [rsp + GQ8_LOC_OFF + 56]  /* ldc */

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m8_n1):
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    mov         r12, rsp                       /* A_pack ptr (step 288) */
    xor         rbp, rbp                       /* B block byte offset (step 34) */
    mov         rbx, [rsp + GQ8_LOC_OFF + 136] /* kb */
    test        rbx, rbx
    jz          ASMIE_L(gq8_m8_n1_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m8_n1_blk):
    prefetcht0  [r8 + rbp + 544]

    movzx       eax, word ptr [r8 + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vbroadcastss ymm12, xmm12
    vmulps      ymm12, ymm12, ymmword ptr [r12 + 256]
    vmovaps     ymmword ptr [rsp + GQ8_SC_OFF], ymm12

    vmovdqu     ymm14, ymmword ptr [r8 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm13, ymm14, ymm14            /* abs(b) ONCE for ALL 8 tokens! */

    _ASMIE_GQ8_TOK 0, ymm0
    _ASMIE_GQ8_TOK 1, ymm1
    _ASMIE_GQ8_TOK 2, ymm2
    _ASMIE_GQ8_TOK 3, ymm3
    _ASMIE_GQ8_TOK 4, ymm4
    _ASMIE_GQ8_TOK 5, ymm5
    _ASMIE_GQ8_TOK 6, ymm6
    _ASMIE_GQ8_TOK 7, ymm7

    add         r12, GQ8_APACK_STRIDE
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m8_n1_blk)

ASMIE_L(gq8_m8_n1_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    vhaddps     ymm4, ymm4, ymm5
    vhaddps     ymm6, ymm6, ymm7
    vhaddps     ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5

    mov         rsi, rdi
    mov         rax, [rsp + GQ8_LOC_OFF + 128] /* k_blk0 */
    mov         rcx, [rsp + GQ8_LOC_OFF + 48]  /* flags */
    and         rcx, 1
    or          rax, rcx
    jz          ASMIE_L(gq8_m8_n1_ovw)

    vaddss      xmm1, xmm0, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0x55
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vaddss      xmm1, xmm4, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm4, xmm4, 0x55
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm4, xmm4, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm4, xmm4, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    jmp         ASMIE_L(gq8_m8_n1_next)

ASMIE_L(gq8_m8_n1_ovw):
    vmovss      dword ptr [rsi], xmm0
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 1
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 2
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 3
    add         rsi, rdx
    vmovss      dword ptr [rsi], xmm4
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm4, 1
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm4, 2
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm4, 3

ASMIE_L(gq8_m8_n1_next):
    add         rdi, 4
    add         r8,  r11
    dec         r10
    jnz         ASMIE_L(gq8_m8_n1)

    add         qword ptr [rsp + GQ8_LOC_OFF + 128], GQ8_KC_BLK
    mov         rax, [rsp + GQ8_LOC_OFF + 128]
    cmp         rax, [rsp + GQ8_LOC_OFF + 40]
    jb          ASMIE_L(gq8_m8_kblk)

    mov         rax, [rsp + GQ8_LOC_OFF + 64]
    shl         rax, 3
    add         qword ptr [rsp + GQ8_LOC_OFF + 112], rax
    mov         rax, [rsp + GQ8_LOC_OFF + 56]
    shl         rax, 3
    add         qword ptr [rsp + GQ8_LOC_OFF + 120], rax
    sub         qword ptr [rsp + GQ8_LOC_OFF + 80], 8
    cmp         qword ptr [rsp + GQ8_LOC_OFF + 80], 8
    jae         ASMIE_L(gq8_m8)

    /* ======== REMAINING 1..7 TOKEN ROWS (L1-Packed 5x2 / 4x2 / 2x4 / 1x4 -- ZERO M<8 CLIFF!) ======== */
.macro _ASMIE_GQ8_TOK_S tok_idx, sc_base, acc_ymm
    vmovdqa      ymm13, ymmword ptr [r12 + (\tok_idx) * 32]
    vpsignb      ymm13, ymm13, ymm11
    vpmaddubsw   ymm13, ymm12, ymm13
    vpmaddwd     ymm13, ymm13, ymm10
    vcvtdq2ps    ymm13, ymm13
    vbroadcastss ymm14, dword ptr [rsp + (\sc_base) + (\tok_idx) * 4]
    vfmadd231ps  \acc_ymm, ymm13, ymm14
.endm

ASMIE_L(gq8_m1_chk):
    mov         rax, [rsp + GQ8_LOC_OFF + 80]
    test        rax, rax
    jz          ASMIE_L(gq8_done)
    cmp         rax, 5
    je          ASMIE_L(gq8_m5)
    cmp         rax, 7
    je          ASMIE_L(gq8_m5)
    cmp         rax, 4
    jae         ASMIE_L(gq8_m4)
    cmp         rax, 2
    jae         ASMIE_L(gq8_m2)
    jmp         ASMIE_L(gq8_m1x4)

    /* -------- Q8_0 5-TOKEN L1-PACKED x 2-WEIGHT (10 YMM accs, zero M=5 cliff!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gq8_m5):
    mov         qword ptr [rsp + GQ8_LOC_OFF + 128], 0
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m5_kblk):
    mov         rcx, [rsp + GQ8_LOC_OFF + 128]
    mov         rax, [rsp + GQ8_LOC_OFF + 40]
    sub         rax, rcx
    cmp         rax, GQ8_KC_BLK
    jbe         ASMIE_L(gq8_m5_kb_ok)
    mov         rax, GQ8_KC_BLK
ASMIE_L(gq8_m5_kb_ok):
    mov         [rsp + GQ8_LOC_OFF + 136], rax
    imul        rdx, rcx, ASMIE_SIZEOF_BLOCK_Q8_0
    mov         [rsp + GQ8_LOC_OFF + 144], rdx

    /* Pack 5 tokens into A_pack (stride 192B: 5x32B qs + 32B d_a) */
    mov         r8,  [rsp + GQ8_LOC_OFF + 112]
    add         r8,  rdx
    mov         r11, [rsp + GQ8_LOC_OFF + 64]
    lea         r9,  [r8  + r11]
    lea         r10, [r9  + r11]
    lea         r12, [r10 + r11]
    lea         r13, [r12 + r11]
    mov         rbx, rax
    mov         rdi, rsp
    xor         rbp, rbp
    test        rbx, rbx
    jz          ASMIE_L(gq8_m5_pack_done)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m5_pack_lp):
    vmovdqu     ymm0, ymmword ptr [r8  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm1, ymmword ptr [r9  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm2, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm3, ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm4, ymmword ptr [r13 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +   0], ymm0
    vmovdqa     ymmword ptr [rdi +  32], ymm1
    vmovdqa     ymmword ptr [rdi +  64], ymm2
    vmovdqa     ymmword ptr [rdi +  96], ymm3
    vmovdqa     ymmword ptr [rdi + 128], ymm4

    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r9  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          ecx, edx
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm8, rax
    movzx       eax, word ptr [r13 + rbp + ASMIE_OFF_Q8_0_D]
    vpinsrq     xmm8, xmm8, rax, 1
    vcvtph2ps   ymm8, xmm8
    vmovaps     ymmword ptr [rdi + 160], ymm8

    add         rdi, 192
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m5_pack_lp)

ASMIE_L(gq8_m5_pack_done):
    vmovdqa     ymm10, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    mov         r8,  [rsp + GQ8_LOC_OFF + 16]
    add         r8,  [rsp + GQ8_LOC_OFF + 144]
    mov         r10, [rsp + GQ8_LOC_OFF + 32]
    mov         r11, [rsp + GQ8_LOC_OFF + 72]
    mov         rdi, [rsp + GQ8_LOC_OFF + 120]
    mov         rdx, [rsp + GQ8_LOC_OFF + 56]

    cmp         r10, 2
    jb          ASMIE_L(gq8_m5_n1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m5_n2):
    lea         r9, [r8 + r11]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7
    vxorps      ymm8, ymm8, ymm8
    vxorps      ymm9, ymm9, ymm9

    mov         r12, rsp
    xor         rbp, rbp
    mov         rbx, [rsp + GQ8_LOC_OFF + 136]
    test        rbx, rbx
    jz          ASMIE_L(gq8_m5_n2_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m5_n2_blk):
    prefetcht0  [r8 + rbp + 544]
    prefetcht0  [r9 + rbp + 544]

    movzx       eax, word ptr [r8 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r9 + rbp + ASMIE_OFF_Q8_0_D]
    shl         ecx, 16
    or          eax, ecx
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vmovaps     ymm13, ymmword ptr [r12 + 160]
    vbroadcastss ymm14, xmm15
    vmulps      ymm14, ymm14, ymm13
    vmovaps     ymmword ptr [rsp + GQ8_SC_OFF +  0], ymm14
    vshufps     xmm15, xmm15, xmm15, 0x55
    vbroadcastss ymm14, xmm15
    vmulps      ymm14, ymm14, ymm13
    vmovaps     ymmword ptr [rsp + GQ8_SC_OFF + 32], ymm14

    vmovdqu     ymm11, ymmword ptr [r8 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    _ASMIE_GQ8_TOK_S 0, (GQ8_SC_OFF + 0), ymm0
    _ASMIE_GQ8_TOK_S 1, (GQ8_SC_OFF + 0), ymm1
    _ASMIE_GQ8_TOK_S 2, (GQ8_SC_OFF + 0), ymm2
    _ASMIE_GQ8_TOK_S 3, (GQ8_SC_OFF + 0), ymm3
    _ASMIE_GQ8_TOK_S 4, (GQ8_SC_OFF + 0), ymm4

    vmovdqu     ymm11, ymmword ptr [r9 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    _ASMIE_GQ8_TOK_S 0, (GQ8_SC_OFF + 32), ymm5
    _ASMIE_GQ8_TOK_S 1, (GQ8_SC_OFF + 32), ymm6
    _ASMIE_GQ8_TOK_S 2, (GQ8_SC_OFF + 32), ymm7
    _ASMIE_GQ8_TOK_S 3, (GQ8_SC_OFF + 32), ymm8
    _ASMIE_GQ8_TOK_S 4, (GQ8_SC_OFF + 32), ymm9

    add         r12, 192
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m5_n2_blk)

ASMIE_L(gq8_m5_n2_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vextractf128 xmm1, ymm4, 1
    vaddps      xmm4, xmm4, xmm1
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4

    vhaddps     ymm5, ymm5, ymm6
    vhaddps     ymm7, ymm7, ymm8
    vhaddps     ymm5, ymm5, ymm7
    vextractf128 xmm6, ymm5, 1
    vaddps      xmm5, xmm5, xmm6
    vextractf128 xmm6, ymm9, 1
    vaddps      xmm9, xmm9, xmm6
    vhaddps     xmm9, xmm9, xmm9
    vhaddps     xmm9, xmm9, xmm9

    vunpcklps   xmm11, xmm0, xmm5
    vunpckhps   xmm12, xmm0, xmm5
    vunpcklps   xmm13, xmm4, xmm9

    mov         rsi, rdi
    mov         rax, [rsp + GQ8_LOC_OFF + 128]
    mov         rcx, [rsp + GQ8_LOC_OFF + 48]
    and         rcx, 1
    or          rax, rcx
    jnz         ASMIE_L(gq8_m5_n2_acc)

    vmovlps     qword ptr [rsi], xmm11
    add         rsi, rdx
    vmovhps     qword ptr [rsi], xmm11
    add         rsi, rdx
    vmovlps     qword ptr [rsi], xmm12
    add         rsi, rdx
    vmovhps     qword ptr [rsi], xmm12
    add         rsi, rdx
    vmovlps     qword ptr [rsi], xmm13
    jmp         ASMIE_L(gq8_m5_n2_nx)

ASMIE_L(gq8_m5_n2_acc):
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm11
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovhlps    xmm15, xmm11, xmm11
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm15
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm12
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovhlps    xmm15, xmm12, xmm12
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm15
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm13
    vmovlps     qword ptr [rsi], xmm14

ASMIE_L(gq8_m5_n2_nx):
    add         rdi, 8
    lea         r8,  [r9 + r11]
    sub         r10, 2
    cmp         r10, 2
    jae         ASMIE_L(gq8_m5_n2)

ASMIE_L(gq8_m5_n1_chk):
    test        r10, r10
    jz          ASMIE_L(gq8_m5_knext)

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    mov         r12, rsp
    xor         rbp, rbp
    mov         rbx, [rsp + GQ8_LOC_OFF + 136]
    test        rbx, rbx
    jz          ASMIE_L(gq8_m5_n1_hsum)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m5_n1_blk):
    movzx       eax, word ptr [r8 + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vbroadcastss ymm14, xmm15
    vmulps      ymm14, ymm14, ymmword ptr [r12 + 160]
    vmovaps     ymmword ptr [rsp + GQ8_SC_OFF], ymm14
    vmovdqu     ymm11, ymmword ptr [r8 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    _ASMIE_GQ8_TOK_S 0, GQ8_SC_OFF, ymm0
    _ASMIE_GQ8_TOK_S 1, GQ8_SC_OFF, ymm1
    _ASMIE_GQ8_TOK_S 2, GQ8_SC_OFF, ymm2
    _ASMIE_GQ8_TOK_S 3, GQ8_SC_OFF, ymm3
    _ASMIE_GQ8_TOK_S 4, GQ8_SC_OFF, ymm4
    add         r12, 192
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m5_n1_blk)
ASMIE_L(gq8_m5_n1_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vextractf128 xmm1, ymm4, 1
    vaddps      xmm4, xmm4, xmm1
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    mov         rsi, rdi
    mov         rax, [rsp + GQ8_LOC_OFF + 128]
    mov         rcx, [rsp + GQ8_LOC_OFF + 48]
    and         rcx, 1
    or          rax, rcx
    jz          ASMIE_L(gq8_m5_n1_ovw)
    vaddss      xmm1, xmm0, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0x55
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vaddss      xmm4, xmm4, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm4
    jmp         ASMIE_L(gq8_m5_knext)
ASMIE_L(gq8_m5_n1_ovw):
    vmovss      dword ptr [rsi], xmm0
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 1
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 2
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 3
    add         rsi, rdx
    vmovss      dword ptr [rsi], xmm4

ASMIE_L(gq8_m5_knext):
    add         qword ptr [rsp + GQ8_LOC_OFF + 128], GQ8_KC_BLK
    mov         rax, [rsp + GQ8_LOC_OFF + 128]
    cmp         rax, [rsp + GQ8_LOC_OFF + 40]
    jb          ASMIE_L(gq8_m5_kblk)

    mov         rax, [rsp + GQ8_LOC_OFF + 64]
    lea         rax, [rax + rax*4]
    add         qword ptr [rsp + GQ8_LOC_OFF + 112], rax
    mov         rax, [rsp + GQ8_LOC_OFF + 56]
    lea         rax, [rax + rax*4]
    add         qword ptr [rsp + GQ8_LOC_OFF + 120], rax
    sub         qword ptr [rsp + GQ8_LOC_OFF + 80], 5
    jmp         ASMIE_L(gq8_m1_chk)

    /* -------- Q8_0 4-TOKEN L1-PACKED x 2-WEIGHT (8 YMM accs!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gq8_m4):
    mov         qword ptr [rsp + GQ8_LOC_OFF + 128], 0
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m4_kblk):
    mov         rcx, [rsp + GQ8_LOC_OFF + 128]
    mov         rax, [rsp + GQ8_LOC_OFF + 40]
    sub         rax, rcx
    cmp         rax, GQ8_KC_BLK
    jbe         ASMIE_L(gq8_m4_kb_ok)
    mov         rax, GQ8_KC_BLK
ASMIE_L(gq8_m4_kb_ok):
    mov         [rsp + GQ8_LOC_OFF + 136], rax
    imul        rdx, rcx, ASMIE_SIZEOF_BLOCK_Q8_0
    mov         [rsp + GQ8_LOC_OFF + 144], rdx

    /* Pack 4 tokens into A_pack (stride 160B: 4x32B qs + 16B d_a + 16B pad) */
    mov         r8,  [rsp + GQ8_LOC_OFF + 112]
    add         r8,  rdx
    mov         r11, [rsp + GQ8_LOC_OFF + 64]
    lea         r9,  [r8  + r11]
    lea         r10, [r9  + r11]
    lea         r12, [r10 + r11]
    mov         rbx, rax
    mov         rdi, rsp
    xor         rbp, rbp
    test        rbx, rbx
    jz          ASMIE_L(gq8_m4_pack_done)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m4_pack_lp):
    vmovdqu     ymm0, ymmword ptr [r8  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm1, ymmword ptr [r9  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm2, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm3, ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  0], ymm0
    vmovdqa     ymmword ptr [rdi + 32], ymm1
    vmovdqa     ymmword ptr [rdi + 64], ymm2
    vmovdqa     ymmword ptr [rdi + 96], ymm3

    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r9  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          ecx, edx
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm8, rax
    vcvtph2ps   xmm8, xmm8
    vmovaps     xmmword ptr [rdi + 128], xmm8

    add         rdi, 160
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m4_pack_lp)

ASMIE_L(gq8_m4_pack_done):
    vmovdqa     ymm10, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    mov         r8,  [rsp + GQ8_LOC_OFF + 16]
    add         r8,  [rsp + GQ8_LOC_OFF + 144]
    mov         r10, [rsp + GQ8_LOC_OFF + 32]
    mov         r11, [rsp + GQ8_LOC_OFF + 72]
    mov         rdi, [rsp + GQ8_LOC_OFF + 120]
    mov         rdx, [rsp + GQ8_LOC_OFF + 56]

    cmp         r10, 2
    jb          ASMIE_L(gq8_m4_n1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m4_n2):
    lea         r9, [r8 + r11]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    mov         r12, rsp
    xor         rbp, rbp
    mov         rbx, [rsp + GQ8_LOC_OFF + 136]
    test        rbx, rbx
    jz          ASMIE_L(gq8_m4_n2_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m4_n2_blk):
    prefetcht0  [r8 + rbp + 544]
    prefetcht0  [r9 + rbp + 544]

    movzx       eax, word ptr [r8 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r9 + rbp + ASMIE_OFF_Q8_0_D]
    shl         ecx, 16
    or          eax, ecx
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vmovaps     xmm13, xmmword ptr [r12 + 128]
    vshufps     xmm14, xmm15, xmm15, 0x00
    vmulps      xmm14, xmm14, xmm13
    vmovaps     xmmword ptr [rsp + GQ8_SC_OFF +  0], xmm14
    vshufps     xmm14, xmm15, xmm15, 0x55
    vmulps      xmm14, xmm14, xmm13
    vmovaps     xmmword ptr [rsp + GQ8_SC_OFF + 16], xmm14

    vmovdqu     ymm11, ymmword ptr [r8 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    _ASMIE_GQ8_TOK_S 0, (GQ8_SC_OFF + 0), ymm0
    _ASMIE_GQ8_TOK_S 1, (GQ8_SC_OFF + 0), ymm1
    _ASMIE_GQ8_TOK_S 2, (GQ8_SC_OFF + 0), ymm2
    _ASMIE_GQ8_TOK_S 3, (GQ8_SC_OFF + 0), ymm3

    vmovdqu     ymm11, ymmword ptr [r9 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    _ASMIE_GQ8_TOK_S 0, (GQ8_SC_OFF + 16), ymm4
    _ASMIE_GQ8_TOK_S 1, (GQ8_SC_OFF + 16), ymm5
    _ASMIE_GQ8_TOK_S 2, (GQ8_SC_OFF + 16), ymm6
    _ASMIE_GQ8_TOK_S 3, (GQ8_SC_OFF + 16), ymm7

    add         r12, 160
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m4_n2_blk)

ASMIE_L(gq8_m4_n2_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    vhaddps     ymm4, ymm4, ymm5
    vhaddps     ymm6, ymm6, ymm7
    vhaddps     ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5

    vunpcklps   xmm11, xmm0, xmm4
    vunpckhps   xmm12, xmm0, xmm4

    mov         rsi, rdi
    mov         rax, [rsp + GQ8_LOC_OFF + 128]
    mov         rcx, [rsp + GQ8_LOC_OFF + 48]
    and         rcx, 1
    or          rax, rcx
    jnz         ASMIE_L(gq8_m4_n2_acc)
    vmovlps     qword ptr [rsi], xmm11
    add         rsi, rdx
    vmovhps     qword ptr [rsi], xmm11
    add         rsi, rdx
    vmovlps     qword ptr [rsi], xmm12
    add         rsi, rdx
    vmovhps     qword ptr [rsi], xmm12
    jmp         ASMIE_L(gq8_m4_n2_nx)
ASMIE_L(gq8_m4_n2_acc):
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm11
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovhlps    xmm15, xmm11, xmm11
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm15
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm12
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovhlps    xmm15, xmm12, xmm12
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm15
    vmovlps     qword ptr [rsi], xmm14
ASMIE_L(gq8_m4_n2_nx):
    add         rdi, 8
    lea         r8,  [r9 + r11]
    sub         r10, 2
    cmp         r10, 2
    jae         ASMIE_L(gq8_m4_n2)

ASMIE_L(gq8_m4_n1_chk):
    test        r10, r10
    jz          ASMIE_L(gq8_m4_knext)
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    mov         r12, rsp
    xor         rbp, rbp
    mov         rbx, [rsp + GQ8_LOC_OFF + 136]
    test        rbx, rbx
    jz          ASMIE_L(gq8_m4_n1_hsum)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m4_n1_blk):
    movzx       eax, word ptr [r8 + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vshufps     xmm15, xmm15, xmm15, 0x00
    vmulps      xmm15, xmm15, xmmword ptr [r12 + 128]
    vmovaps     xmmword ptr [rsp + GQ8_SC_OFF], xmm15
    vmovdqu     ymm11, ymmword ptr [r8 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    _ASMIE_GQ8_TOK_S 0, GQ8_SC_OFF, ymm0
    _ASMIE_GQ8_TOK_S 1, GQ8_SC_OFF, ymm1
    _ASMIE_GQ8_TOK_S 2, GQ8_SC_OFF, ymm2
    _ASMIE_GQ8_TOK_S 3, GQ8_SC_OFF, ymm3
    add         r12, 160
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m4_n1_blk)
ASMIE_L(gq8_m4_n1_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    mov         rsi, rdi
    mov         rax, [rsp + GQ8_LOC_OFF + 128]
    mov         rcx, [rsp + GQ8_LOC_OFF + 48]
    and         rcx, 1
    or          rax, rcx
    jz          ASMIE_L(gq8_m4_n1_ovw)
    vaddss      xmm1, xmm0, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0x55
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    jmp         ASMIE_L(gq8_m4_knext)
ASMIE_L(gq8_m4_n1_ovw):
    vmovss      dword ptr [rsi], xmm0
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 1
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 2
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 3

ASMIE_L(gq8_m4_knext):
    add         qword ptr [rsp + GQ8_LOC_OFF + 128], GQ8_KC_BLK
    mov         rax, [rsp + GQ8_LOC_OFF + 128]
    cmp         rax, [rsp + GQ8_LOC_OFF + 40]
    jb          ASMIE_L(gq8_m4_kblk)

    mov         rax, [rsp + GQ8_LOC_OFF + 64]
    shl         rax, 2
    add         qword ptr [rsp + GQ8_LOC_OFF + 112], rax
    mov         rax, [rsp + GQ8_LOC_OFF + 56]
    shl         rax, 2
    add         qword ptr [rsp + GQ8_LOC_OFF + 120], rax
    sub         qword ptr [rsp + GQ8_LOC_OFF + 80], 4
    jmp         ASMIE_L(gq8_m1_chk)

    /* -------- Q8_0 2-TOKEN x 4-WEIGHT (8 YMM accs, A in regs across 4 cols!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gq8_m2):
    vmovdqa     ymm10, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    mov         r12, [rsp + GQ8_LOC_OFF + 112] /* a0 */
    mov         r13, r12
    add         r13, [rsp + GQ8_LOC_OFF + 64]  /* a1 */
    mov         rdi, [rsp + GQ8_LOC_OFF + 120] /* c0 */
    mov         rsi, rdi
    add         rsi, [rsp + GQ8_LOC_OFF + 56]  /* c1 */
    mov         r8,  [rsp + GQ8_LOC_OFF + 16]  /* b0 */
    mov         r9,  [rsp + GQ8_LOC_OFF + 32]  /* n_rem */
    mov         r11, [rsp + GQ8_LOC_OFF + 72]  /* ldb */

    cmp         r9, 4
    jb          ASMIE_L(gq8_m2_n1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m2_n4):
    lea         r14, [r8  + r11]
    lea         r15, [r14 + r11]
    lea         rdx, [r15 + r11]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    xor         rbp, rbp
    mov         rbx, [rsp + GQ8_LOC_OFF + 40]
    test        rbx, rbx
    jz          ASMIE_L(gq8_m2_n4_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m2_n4_blk):
    prefetcht0  [r8  + rbp + 544]
    prefetcht0  [r14 + rbp + 544]
    prefetcht0  [r15 + rbp + 544]
    prefetcht0  [rdx + rbp + 544]

    /* Load both A tokens ONCE in ymm8, ymm9 and batch 4 B scales! */
    vmovdqu     ymm8, ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm9, ymmword ptr [r13 + rbp + ASMIE_OFF_Q8_0_QS]
    movzx       eax, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r13 + rbp + ASMIE_OFF_Q8_0_D]
    shl         ecx, 16
    or          eax, ecx
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15

    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r14 + rbp + ASMIE_OFF_Q8_0_D]
    shl         ecx, 16
    or          eax, ecx
    movzx       ecx, word ptr [rdx + rbp + ASMIE_OFF_Q8_0_D]
    shl         ecx, 16
    movzx       r10d, word ptr [r15 + rbp + ASMIE_OFF_Q8_0_D]
    or          ecx, r10d
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm14, rax
    vcvtph2ps   xmm14, xmm14

    vshufps     xmm11, xmm15, xmm15, 0x00
    vmulps      xmm11, xmm11, xmm14
    vmovaps     xmmword ptr [rsp + GQ8_SC_OFF +  0], xmm11
    vshufps     xmm11, xmm15, xmm15, 0x55
    vmulps      xmm11, xmm11, xmm14
    vmovaps     xmmword ptr [rsp + GQ8_SC_OFF + 16], xmm11

    /* Col 0 */
    vmovdqu     ymm11, ymmword ptr [r8 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    vpsignb     ymm13, ymm8,  ymm11
    vpsignb     ymm14, ymm9,  ymm11
    vpmaddubsw  ymm13, ymm12, ymm13
    vpmaddubsw  ymm14, ymm12, ymm14
    vpmaddwd    ymm13, ymm13, ymm10
    vpmaddwd    ymm14, ymm14, ymm10
    vcvtdq2ps   ymm13, ymm13
    vcvtdq2ps   ymm14, ymm14
    vbroadcastss ymm15, dword ptr [rsp + GQ8_SC_OFF +  0]
    vfmadd231ps ymm0, ymm13, ymm15
    vbroadcastss ymm15, dword ptr [rsp + GQ8_SC_OFF + 16]
    vfmadd231ps ymm4, ymm14, ymm15

    /* Col 1 */
    vmovdqu     ymm11, ymmword ptr [r14 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    vpsignb     ymm13, ymm8,  ymm11
    vpsignb     ymm14, ymm9,  ymm11
    vpmaddubsw  ymm13, ymm12, ymm13
    vpmaddubsw  ymm14, ymm12, ymm14
    vpmaddwd    ymm13, ymm13, ymm10
    vpmaddwd    ymm14, ymm14, ymm10
    vcvtdq2ps   ymm13, ymm13
    vcvtdq2ps   ymm14, ymm14
    vbroadcastss ymm15, dword ptr [rsp + GQ8_SC_OFF +  4]
    vfmadd231ps ymm1, ymm13, ymm15
    vbroadcastss ymm15, dword ptr [rsp + GQ8_SC_OFF + 20]
    vfmadd231ps ymm5, ymm14, ymm15

    /* Col 2 */
    vmovdqu     ymm11, ymmword ptr [r15 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    vpsignb     ymm13, ymm8,  ymm11
    vpsignb     ymm14, ymm9,  ymm11
    vpmaddubsw  ymm13, ymm12, ymm13
    vpmaddubsw  ymm14, ymm12, ymm14
    vpmaddwd    ymm13, ymm13, ymm10
    vpmaddwd    ymm14, ymm14, ymm10
    vcvtdq2ps   ymm13, ymm13
    vcvtdq2ps   ymm14, ymm14
    vbroadcastss ymm15, dword ptr [rsp + GQ8_SC_OFF +  8]
    vfmadd231ps ymm2, ymm13, ymm15
    vbroadcastss ymm15, dword ptr [rsp + GQ8_SC_OFF + 24]
    vfmadd231ps ymm6, ymm14, ymm15

    /* Col 3 */
    vmovdqu     ymm11, ymmword ptr [rdx + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    vpsignb     ymm13, ymm8,  ymm11
    vpsignb     ymm14, ymm9,  ymm11
    vpmaddubsw  ymm13, ymm12, ymm13
    vpmaddubsw  ymm14, ymm12, ymm14
    vpmaddwd    ymm13, ymm13, ymm10
    vpmaddwd    ymm14, ymm14, ymm10
    vcvtdq2ps   ymm13, ymm13
    vcvtdq2ps   ymm14, ymm14
    vbroadcastss ymm15, dword ptr [rsp + GQ8_SC_OFF + 12]
    vfmadd231ps ymm3, ymm13, ymm15
    vbroadcastss ymm15, dword ptr [rsp + GQ8_SC_OFF + 28]
    vfmadd231ps ymm7, ymm14, ymm15

    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m2_n4_blk)

ASMIE_L(gq8_m2_n4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    vhaddps     ymm4, ymm4, ymm5
    vhaddps     ymm6, ymm6, ymm7
    vhaddps     ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5

    test        dword ptr [rsp + GQ8_LOC_OFF + 48], 1
    jz          ASMIE_L(gq8_m2_n4_ovw)
    vaddps      xmm0, xmm0, xmmword ptr [rdi]
    vaddps      xmm4, xmm4, xmmword ptr [rsi]
ASMIE_L(gq8_m2_n4_ovw):
    vmovups     xmmword ptr [rdi], xmm0
    vmovups     xmmword ptr [rsi], xmm4
    add         rdi, 16
    add         rsi, 16
    lea         r8,  [rdx + r11]
    sub         r9,  4
    cmp         r9,  4
    jae         ASMIE_L(gq8_m2_n4)

ASMIE_L(gq8_m2_n1_chk):
    test        r9, r9
    jz          ASMIE_L(gq8_m2_done)
ASMIE_L(gq8_m2_n1):
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm4, ymm4, ymm4
    xor         rbp, rbp
    mov         rbx, [rsp + GQ8_LOC_OFF + 40]
    test        rbx, rbx
    jz          ASMIE_L(gq8_m2_n1_st)
ASMIE_L(gq8_m2_n1_blk):
    vmovdqu     ymm11, ymmword ptr [r8  + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm12, ymm11, ymm11
    vmovdqu     ymm8,  ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm9,  ymmword ptr [r13 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm8,  ymm8,  ymm11
    vpsignb     ymm9,  ymm9,  ymm11
    vpmaddubsw  ymm8,  ymm12, ymm8
    vpmaddubsw  ymm9,  ymm12, ymm9
    vpmaddwd    ymm8,  ymm8,  ymm10
    vpmaddwd    ymm9,  ymm9,  ymm10
    vcvtdq2ps   ymm8,  ymm8
    vcvtdq2ps   ymm9,  ymm9
    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm13, eax
    vcvtph2ps   xmm13, xmm13
    movzx       eax, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r13 + rbp + ASMIE_OFF_Q8_0_D]
    shl         ecx, 16
    or          eax, ecx
    vmovd       xmm14, eax
    vcvtph2ps   xmm14, xmm14
    vshufps     xmm13, xmm13, xmm13, 0x00
    vmulps      xmm14, xmm14, xmm13
    vbroadcastss ymm13, xmm14
    vfmadd231ps ymm0, ymm8, ymm13
    vshufps     xmm14, xmm14, xmm14, 0x55
    vbroadcastss ymm13, xmm14
    vfmadd231ps ymm4, ymm9, ymm13
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m2_n1_blk)
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vextractf128 xmm1, ymm4, 1
    vaddps      xmm4, xmm4, xmm1
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
ASMIE_L(gq8_m2_n1_st):
    test        dword ptr [rsp + GQ8_LOC_OFF + 48], 1
    jz          ASMIE_L(gq8_m2_n1_ovw)
    vaddss      xmm0, xmm0, dword ptr [rdi]
    vaddss      xmm4, xmm4, dword ptr [rsi]
ASMIE_L(gq8_m2_n1_ovw):
    vmovss      dword ptr [rdi], xmm0
    vmovss      dword ptr [rsi], xmm4
    add         rdi, 4
    add         rsi, 4
    add         r8,  r11
    dec         r9
    jnz         ASMIE_L(gq8_m2_n1)

ASMIE_L(gq8_m2_done):
    mov         rax, [rsp + GQ8_LOC_OFF + 64]
    shl         rax, 1
    add         qword ptr [rsp + GQ8_LOC_OFF + 112], rax
    mov         rax, [rsp + GQ8_LOC_OFF + 56]
    shl         rax, 1
    add         qword ptr [rsp + GQ8_LOC_OFF + 120], rax
    sub         qword ptr [rsp + GQ8_LOC_OFF + 80], 2
    jmp         ASMIE_L(gq8_m1_chk)

    /* -------- Q8_0 1-TOKEN x 4-WEIGHT (4x faster than old 1x1!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gq8_m1x4):
    vmovdqa     ymm15, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    mov         r12, [rsp + GQ8_LOC_OFF + 112]
    mov         rdi, [rsp + GQ8_LOC_OFF + 120]
    mov         r8,  [rsp + GQ8_LOC_OFF + 16]
    mov         r9,  [rsp + GQ8_LOC_OFF + 32]
    mov         r11, [rsp + GQ8_LOC_OFF + 72]

    cmp         r9, 4
    jb          ASMIE_L(gq8_m1_n1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m1_n4):
    lea         r13, [r8  + r11]
    lea         r14, [r13 + r11]
    lea         rdx, [r14 + r11]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    xor         rbp, rbp
    mov         rbx, [rsp + GQ8_LOC_OFF + 40]
    test        rbx, rbx
    jz          ASMIE_L(gq8_m1_n4_hsum)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m1_n4_blk):
    prefetcht0  [r8  + rbp + 544]
    prefetcht0  [r13 + rbp + 544]
    prefetcht0  [r14 + rbp + 544]
    prefetcht0  [rdx + rbp + 544]

    vmovdqu     ymm5, ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    movzx       eax,  word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6
    vshufps     xmm6, xmm6, xmm6, 0x00

    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r13 + rbp + ASMIE_OFF_Q8_0_D]
    shl         ecx, 16
    or          eax, ecx
    movzx       ecx, word ptr [rdx + rbp + ASMIE_OFF_Q8_0_D]
    shl         ecx, 16
    movzx       r10d, word ptr [r14 + rbp + ASMIE_OFF_Q8_0_D]
    or          ecx, r10d
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm7, rax
    vcvtph2ps   xmm7, xmm7
    vmulps      xmm7, xmm7, xmm6

    vmovdqu     ymm8,  ymmword ptr [r8  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm10, ymmword ptr [r13 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm9,  ymm8,  ymm8
    vpsignb     ymm11, ymm5,  ymm8
    vpsignb     ymm12, ymm10, ymm10
    vpsignb     ymm13, ymm5,  ymm10
    vpmaddubsw  ymm9,  ymm9,  ymm11
    vpmaddubsw  ymm12, ymm12, ymm13
    vpmaddwd    ymm9,  ymm9,  ymm15
    vpmaddwd    ymm12, ymm12, ymm15
    vcvtdq2ps   ymm9,  ymm9
    vcvtdq2ps   ymm12, ymm12
    vbroadcastss ymm14, xmm7
    vfmadd231ps ymm0, ymm9, ymm14
    vshufps     xmm14, xmm7, xmm7, 0x55
    vbroadcastss ymm14, xmm14
    vfmadd231ps ymm1, ymm12, ymm14

    vmovdqu     ymm8,  ymmword ptr [r14 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm10, ymmword ptr [rdx + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm9,  ymm8,  ymm8
    vpsignb     ymm11, ymm5,  ymm8
    vpsignb     ymm12, ymm10, ymm10
    vpsignb     ymm13, ymm5,  ymm10
    vpmaddubsw  ymm9,  ymm9,  ymm11
    vpmaddubsw  ymm12, ymm12, ymm13
    vpmaddwd    ymm9,  ymm9,  ymm15
    vpmaddwd    ymm12, ymm12, ymm15
    vcvtdq2ps   ymm9,  ymm9
    vcvtdq2ps   ymm12, ymm12
    vshufps     xmm14, xmm7, xmm7, 0xAA
    vbroadcastss ymm14, xmm14
    vfmadd231ps ymm2, ymm9, ymm14
    vshufps     xmm14, xmm7, xmm7, 0xFF
    vbroadcastss ymm14, xmm14
    vfmadd231ps ymm3, ymm12, ymm14

    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m1_n4_blk)

ASMIE_L(gq8_m1_n4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    test        dword ptr [rsp + GQ8_LOC_OFF + 48], 1
    jz          ASMIE_L(gq8_m1_n4_ovw)
    vaddps      xmm0, xmm0, xmmword ptr [rdi]
ASMIE_L(gq8_m1_n4_ovw):
    vmovups     xmmword ptr [rdi], xmm0
    add         rdi, 16
    lea         r8,  [rdx + r11]
    sub         r9,  4
    cmp         r9,  4
    jae         ASMIE_L(gq8_m1_n4)

ASMIE_L(gq8_m1_n1_chk):
    test        r9, r9
    jz          ASMIE_L(gq8_done)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m1_n1):
    vxorps      ymm0, ymm0, ymm0
    xor         rbp, rbp
    mov         rbx, [rsp + GQ8_LOC_OFF + 40]
    test        rbx, rbx
    jz          ASMIE_L(gq8_m1_n1_st)
ASMIE_ALIGN_LOOP
ASMIE_L(gq8_m1_n1_blk):
    vmovdqu     ymm12, ymmword ptr [r8  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm8,  ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm14, ymm12, ymm12
    vpsignb     ymm8,  ymm8,  ymm12
    vpmaddubsw  ymm8,  ymm14, ymm8
    vpmaddwd    ymm8,  ymm8,  ymm15
    vcvtdq2ps   ymm8,  ymm8
    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm10, eax
    vmovd       xmm11, edx
    vcvtph2ps   xmm10, xmm10
    vcvtph2ps   xmm11, xmm11
    vmulss      xmm10, xmm10, xmm11
    vbroadcastss ymm10, xmm10
    vfmadd231ps ymm0, ymm8, ymm10
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq8_m1_n1_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
ASMIE_L(gq8_m1_n1_st):
    test        dword ptr [rsp + GQ8_LOC_OFF + 48], 1
    jz          ASMIE_L(gq8_m1_n1_wr)
    vaddss      xmm0, xmm0, dword ptr [rdi]
ASMIE_L(gq8_m1_n1_wr):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         r8,  r11
    dec         r9
    jnz         ASMIE_L(gq8_m1_n1)

ASMIE_L(gq8_done):
    mov         rsp, [rsp + GQ8_LOC_OFF + 152]
    ASMIE_X64_EPILOGUE 6, 10, 1, 0
ASMIE_FUNC_END asmie_gemm_tiled_q8_0_q8_0_avx2


/* ============================================================================
 * 3. void asmie_gemm_tiled_q4_0_q8_0_avx2(float *c, const void *a_q8,
 *                                         const void *b_q4,
 *                                         const asmie_gemm_params_t *p)
 *    Zero-vpsignb L1d-resident pre-packed 8-token A_pack (KC_BLK=32 = 17 KB)
 *    + 8x1 register tiling (ymm0..7 = 8 token accs, ymm8 = gm_ones_i16 IN REG,
 *    ymm9 = gm_mask_0f IN REG, 1 Q4_0 unpack + 1 d_b decode per 8 tokens!).
 * ============================================================================ */
#define GQ4_KC_BLK       32                 /* 32 blocks = 1024 elems */
#define GQ4_APACK_STRIDE 544                /* 256B qs + 256B xbias + 32B d_a[0..7] */
#define GQ4_SC_OFF       17408              /* 32 * 544 = 17,408B; 32B scale slot */
#define GQ4_LOC_OFF      17472
#define GQ4_FRAME_SZ     17728              /* 17472 + 192 + 64 align pad */

.macro _ASMIE_GQ4_TOK tok_idx, acc_ymm
    vpmaddubsw   ymm15, ymm14, ymmword ptr [r12 + (\tok_idx) * 32]
    vpmaddwd     ymm15, ymm15, ymm8
    vpsubd       ymm15, ymm15, ymmword ptr [r12 + 256 + (\tok_idx) * 32]
    vcvtdq2ps    ymm15, ymm15
    vbroadcastss ymm13, dword ptr [rsp + GQ4_SC_OFF + (\tok_idx) * 4]
    vfmadd231ps  \acc_ymm, ymm15, ymm13
.endm

ASMIE_FUNC_HIDDEN asmie_gemm_tiled_q4_0_q8_0_avx2
    /* Local vars at [rsp + GQ4_LOC_OFF + off]:
     *   +  0 : c_base    +  8 : a_base    + 16 : b_base
     *   + 24 : M         + 32 : N         + 40 : nb (K/32)
     *   + 48 : flags     + 56 : ldc       + 64 : lda
     *   + 72 : ldb       + 80 : i_rem     + 88 : j_rem
     *   + 96 : b_cur     +104 : c_col_off +112 : a_row0
     *   +120 : c_row0    +128 : k_blk0    +136 : kb
     *   +144 : k_b_boff  +152 : saved_rsp
     */
    ASMIE_X64_PROLOGUE 4, 6, 10, 1, 0

    _ASMIE_ALLOC_ALIGNED64 GQ4_FRAME_SZ, (GQ4_LOC_OFF + 152), gq4

    mov         [rsp + GQ4_LOC_OFF +  0], rdi
    mov         [rsp + GQ4_LOC_OFF +  8], rsi
    mov         [rsp + GQ4_LOC_OFF + 16], rdx

    mov         eax, dword ptr [rcx + ASMIE_OFF_GEMM_M]
    mov         [rsp + GQ4_LOC_OFF + 24], rax
    mov         r8d, dword ptr [rcx + ASMIE_OFF_GEMM_N]
    mov         [rsp + GQ4_LOC_OFF + 32], r8
    mov         r9d, dword ptr [rcx + ASMIE_OFF_GEMM_K]
    shr         r9, 5
    mov         [rsp + GQ4_LOC_OFF + 40], r9
    mov         r10d, dword ptr [rcx + ASMIE_OFF_GEMM_FLAGS]
    mov         [rsp + GQ4_LOC_OFF + 48], r10
    mov         r11, qword ptr [rcx + ASMIE_OFF_GEMM_LDC]
    mov         [rsp + GQ4_LOC_OFF + 56], r11
    mov         r11, qword ptr [rcx + ASMIE_OFF_GEMM_LDA]
    mov         [rsp + GQ4_LOC_OFF + 64], r11
    mov         r11, qword ptr [rcx + ASMIE_OFF_GEMM_LDB]
    mov         [rsp + GQ4_LOC_OFF + 72], r11

    test        rax, rax
    jz          ASMIE_L(gq4_done)
    test        r8, r8
    jz          ASMIE_L(gq4_done)

    mov         [rsp + GQ4_LOC_OFF + 80], rax
    mov         [rsp + GQ4_LOC_OFF + 112], rsi
    mov         [rsp + GQ4_LOC_OFF + 120], rdi

    cmp         rax, 8
    jb          ASMIE_L(gq4_m1_chk)

    /* ======== 8-TOKEN L1-PACKED ZERO-VPSIGNB x 1-WEIGHT MAIN LOOP ======== */
ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m8):
    mov         qword ptr [rsp + GQ4_LOC_OFF + 128], 0 /* k_blk0 = 0 */

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m8_kblk):
    mov         rcx, [rsp + GQ4_LOC_OFF + 128] /* k_blk0 */
    mov         rax, [rsp + GQ4_LOC_OFF + 40]  /* nb */
    sub         rax, rcx
    cmp         rax, GQ4_KC_BLK
    jbe         ASMIE_L(gq4_kb_set)
    mov         rax, GQ4_KC_BLK
ASMIE_L(gq4_kb_set):
    mov         [rsp + GQ4_LOC_OFF + 136], rax /* kb */
    imul        rdx, rcx, ASMIE_SIZEOF_BLOCK_Q8_0
    imul        r8,  rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    mov         [rsp + GQ4_LOC_OFF + 144], r8  /* k_b_boff = k_blk0 * 18 */

    /* ---- Pre-pack 8 tokens' Q8_0 qs + xbias + FP32 d_a ONCE for ALL N cols! ---- */
    mov         r8,  [rsp + GQ4_LOC_OFF + 112]
    add         r8,  rdx
    mov         r11, [rsp + GQ4_LOC_OFF + 64]  /* lda */
    lea         r9,  [r8  + r11]
    lea         r10, [r9  + r11]
    lea         r12, [r10 + r11]
    lea         r13, [r12 + r11]
    lea         r14, [r13 + r11]
    lea         r15, [r14 + r11]
    lea         rsi, [r15 + r11]

    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(gm_eight_u8)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]

    mov         rbx, rax                       /* kb */
    mov         rdi, rsp                       /* A_pack dst */
    xor         rbp, rbp
    test        rbx, rbx
    jz          ASMIE_L(gq4_pack_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_pack_lp):
    vmovdqu     ymm0, ymmword ptr [r8  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +   0], ymm0
    vpmaddubsw  ymm4, ymm12, ymm0
    vpmaddwd    ymm4, ymm4,  ymm13
    vmovdqa     ymmword ptr [rdi + 256], ymm4

    vmovdqu     ymm1, ymmword ptr [r9  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  32], ymm1
    vpmaddubsw  ymm5, ymm12, ymm1
    vpmaddwd    ymm5, ymm5,  ymm13
    vmovdqa     ymmword ptr [rdi + 288], ymm5

    vmovdqu     ymm2, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  64], ymm2
    vpmaddubsw  ymm6, ymm12, ymm2
    vpmaddwd    ymm6, ymm6,  ymm13
    vmovdqa     ymmword ptr [rdi + 320], ymm6

    vmovdqu     ymm3, ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  96], ymm3
    vpmaddubsw  ymm7, ymm12, ymm3
    vpmaddwd    ymm7, ymm7,  ymm13
    vmovdqa     ymmword ptr [rdi + 352], ymm7

    vmovdqu     ymm0, ymmword ptr [r13 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi + 128], ymm0
    vpmaddubsw  ymm4, ymm12, ymm0
    vpmaddwd    ymm4, ymm4,  ymm13
    vmovdqa     ymmword ptr [rdi + 384], ymm4

    vmovdqu     ymm1, ymmword ptr [r14 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi + 160], ymm1
    vpmaddubsw  ymm5, ymm12, ymm1
    vpmaddwd    ymm5, ymm5,  ymm13
    vmovdqa     ymmword ptr [rdi + 416], ymm5

    vmovdqu     ymm2, ymmword ptr [r15 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi + 192], ymm2
    vpmaddubsw  ymm6, ymm12, ymm2
    vpmaddwd    ymm6, ymm6,  ymm13
    vmovdqa     ymmword ptr [rdi + 448], ymm6

    vmovdqu     ymm3, ymmword ptr [rsi + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi + 224], ymm3
    vpmaddubsw  ymm7, ymm12, ymm3
    vpmaddwd    ymm7, ymm7,  ymm13
    vmovdqa     ymmword ptr [rdi + 480], ymm7

    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r9  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          ecx, edx
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm8, rax

    movzx       eax, word ptr [r13 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r14 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r15 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [rsi + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          ecx, edx
    shl         rcx, 32
    or          rax, rcx
    vpinsrq     xmm8, xmm8, rax, 1
    vcvtph2ps   ymm8, xmm8
    vmovaps     ymmword ptr [rdi + 512], ymm8

    add         rdi, GQ4_APACK_STRIDE
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq4_pack_lp)

ASMIE_L(gq4_pack_done):
    vmovdqa     ymm8, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    vmovdqa     ymm9, ymmword ptr [rip + ASMIE_L(gm_mask_0f)]
    mov         r8,  [rsp + GQ4_LOC_OFF + 16]  /* b_base */
    add         r8,  [rsp + GQ4_LOC_OFF + 144] /* + k_b_boff */
    mov         r10, [rsp + GQ4_LOC_OFF + 32]  /* j_rem = N */
    mov         r11, [rsp + GQ4_LOC_OFF + 72]  /* ldb */
    mov         rdi, [rsp + GQ4_LOC_OFF + 120] /* c_cur = c_row0 */
    mov         rdx, [rsp + GQ4_LOC_OFF + 56]  /* ldc */

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m8_n1):
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    mov         r12, rsp                       /* A_pack ptr (step 544) */
    xor         rcx, rcx                       /* B offset (step 18) */
    mov         rbx, [rsp + GQ4_LOC_OFF + 136] /* kb */
    test        rbx, rbx
    jz          ASMIE_L(gq4_m8_n1_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m8_n1_blk):
    prefetcht0  [r8 + rcx + 576]

    movzx       eax, word ptr [r8 + rcx + ASMIE_OFF_Q4_0_D]
    vmovd       xmm12, eax
    vcvtph2ps   xmm12, xmm12
    vbroadcastss ymm12, xmm12
    vmulps      ymm12, ymm12, ymmword ptr [r12 + 512]
    vmovaps     ymmword ptr [rsp + GQ4_SC_OFF], ymm12

    /* Unpack 1 Q4_0 block ONCE across ALL 8 tokens! */
    vmovdqu     xmm14, xmmword ptr [r8 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm15, xmm14, 4
    vinserti128 ymm14, ymm14, xmm15, 1
    vpand       ymm14, ymm14, ymm9

    _ASMIE_GQ4_TOK 0, ymm0
    _ASMIE_GQ4_TOK 1, ymm1
    _ASMIE_GQ4_TOK 2, ymm2
    _ASMIE_GQ4_TOK 3, ymm3
    _ASMIE_GQ4_TOK 4, ymm4
    _ASMIE_GQ4_TOK 5, ymm5
    _ASMIE_GQ4_TOK 6, ymm6
    _ASMIE_GQ4_TOK 7, ymm7

    add         r12, GQ4_APACK_STRIDE
    add         rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    dec         rbx
    jnz         ASMIE_L(gq4_m8_n1_blk)

ASMIE_L(gq4_m8_n1_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    vhaddps     ymm4, ymm4, ymm5
    vhaddps     ymm6, ymm6, ymm7
    vhaddps     ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5

    mov         rsi, rdi
    mov         rax, [rsp + GQ4_LOC_OFF + 128]
    mov         rcx, [rsp + GQ4_LOC_OFF + 48]
    and         rcx, 1
    or          rax, rcx
    jz          ASMIE_L(gq4_m8_n1_ovw)

    vaddss      xmm1, xmm0, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0x55
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vaddss      xmm1, xmm4, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm4, xmm4, 0x55
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm4, xmm4, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm4, xmm4, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    jmp         ASMIE_L(gq4_m8_n1_next)

ASMIE_L(gq4_m8_n1_ovw):
    vmovss      dword ptr [rsi], xmm0
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 1
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 2
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 3
    add         rsi, rdx
    vmovss      dword ptr [rsi], xmm4
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm4, 1
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm4, 2
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm4, 3

ASMIE_L(gq4_m8_n1_next):
    add         rdi, 4
    add         r8,  r11
    dec         r10
    jnz         ASMIE_L(gq4_m8_n1)

    add         qword ptr [rsp + GQ4_LOC_OFF + 128], GQ4_KC_BLK
    mov         rax, [rsp + GQ4_LOC_OFF + 128]
    cmp         rax, [rsp + GQ4_LOC_OFF + 40]
    jb          ASMIE_L(gq4_m8_kblk)

    mov         rax, [rsp + GQ4_LOC_OFF + 64]
    shl         rax, 3
    add         qword ptr [rsp + GQ4_LOC_OFF + 112], rax
    mov         rax, [rsp + GQ4_LOC_OFF + 56]
    shl         rax, 3
    add         qword ptr [rsp + GQ4_LOC_OFF + 120], rax
    sub         qword ptr [rsp + GQ4_LOC_OFF + 80], 8
    cmp         qword ptr [rsp + GQ4_LOC_OFF + 80], 8
    jae         ASMIE_L(gq4_m8)

    /* ======== REMAINING 1..7 TOKEN ROWS (L1-Packed 5x2 / 4x2 / 2x4 / 1x4 -- ZERO M<8 CLIFF!) ======== */
.macro _ASMIE_GQ4_TOK_S tok_idx, xbias_base, sc_base, acc_ymm
    vpmaddubsw   ymm14, ymm12, ymmword ptr [r12 + (\tok_idx) * 32]
    vpmaddwd     ymm14, ymm14, ymm10
    vpsubd       ymm14, ymm14, ymmword ptr [r12 + (\xbias_base) + (\tok_idx) * 32]
    vcvtdq2ps    ymm14, ymm14
    vbroadcastss ymm13, dword ptr [rsp + (\sc_base) + (\tok_idx) * 4]
    vfmadd231ps  \acc_ymm, ymm14, ymm13
.endm

ASMIE_L(gq4_m1_chk):
    mov         rax, [rsp + GQ4_LOC_OFF + 80]
    test        rax, rax
    jz          ASMIE_L(gq4_done)
    cmp         rax, 5
    je          ASMIE_L(gq4_m5)
    cmp         rax, 7
    je          ASMIE_L(gq4_m5)
    cmp         rax, 4
    jae         ASMIE_L(gq4_m4)
    cmp         rax, 2
    jae         ASMIE_L(gq4_m2)
    jmp         ASMIE_L(gq4_m1x4)

    /* -------- Q4_0 5-TOKEN L1-PACKED x 2-WEIGHT (10 YMM accs, zero M=5 cliff!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gq4_m5):
    mov         qword ptr [rsp + GQ4_LOC_OFF + 128], 0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m5_kblk):
    mov         rcx, [rsp + GQ4_LOC_OFF + 128]
    mov         rax, [rsp + GQ4_LOC_OFF + 40]
    sub         rax, rcx
    cmp         rax, 48
    jbe         ASMIE_L(gq4_m5_kb_ok)
    mov         rax, 48
ASMIE_L(gq4_m5_kb_ok):
    mov         [rsp + GQ4_LOC_OFF + 136], rax
    imul        rdx, rcx, ASMIE_SIZEOF_BLOCK_Q8_0
    imul        r8,  rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    mov         [rsp + GQ4_LOC_OFF + 144], r8

    /* Pack 5 tokens into A_pack (stride 352B: 160B qs + 160B xbias + 32B d_a) */
    mov         r8,  [rsp + GQ4_LOC_OFF + 112]
    add         r8,  rdx
    mov         r11, [rsp + GQ4_LOC_OFF + 64]
    lea         r9,  [r8  + r11]
    lea         r10, [r9  + r11]
    lea         r12, [r10 + r11]
    lea         r13, [r12 + r11]

    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(gm_eight_u8)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]

    mov         rbx, rax
    mov         rdi, rsp
    xor         rbp, rbp
    test        rbx, rbx
    jz          ASMIE_L(gq4_m5_pack_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m5_pack_lp):
    vmovdqu     ymm0, ymmword ptr [r8  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +   0], ymm0
    vpmaddubsw  ymm5, ymm12, ymm0
    vpmaddwd    ymm5, ymm5,  ymm13
    vmovdqa     ymmword ptr [rdi + 160], ymm5

    vmovdqu     ymm1, ymmword ptr [r9  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  32], ymm1
    vpmaddubsw  ymm6, ymm12, ymm1
    vpmaddwd    ymm6, ymm6,  ymm13
    vmovdqa     ymmword ptr [rdi + 192], ymm6

    vmovdqu     ymm2, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  64], ymm2
    vpmaddubsw  ymm7, ymm12, ymm2
    vpmaddwd    ymm7, ymm7,  ymm13
    vmovdqa     ymmword ptr [rdi + 224], ymm7

    vmovdqu     ymm3, ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  96], ymm3
    vpmaddubsw  ymm5, ymm12, ymm3
    vpmaddwd    ymm5, ymm5,  ymm13
    vmovdqa     ymmword ptr [rdi + 256], ymm5

    vmovdqu     ymm4, ymmword ptr [r13 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi + 128], ymm4
    vpmaddubsw  ymm6, ymm12, ymm4
    vpmaddwd    ymm6, ymm6,  ymm13
    vmovdqa     ymmword ptr [rdi + 288], ymm6

    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r9  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          ecx, edx
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm8, rax
    movzx       eax, word ptr [r13 + rbp + ASMIE_OFF_Q8_0_D]
    vpinsrq     xmm8, xmm8, rax, 1
    vcvtph2ps   ymm8, xmm8
    vmovaps     ymmword ptr [rdi + 320], ymm8

    add         rdi, 352
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq4_m5_pack_lp)

ASMIE_L(gq4_m5_pack_done):
    vmovdqa     ymm10, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(gm_mask_0f)]
    mov         r8,  [rsp + GQ4_LOC_OFF + 16]
    add         r8,  [rsp + GQ4_LOC_OFF + 144]
    mov         r10, [rsp + GQ4_LOC_OFF + 32]
    mov         r11, [rsp + GQ4_LOC_OFF + 72]
    mov         rdi, [rsp + GQ4_LOC_OFF + 120]
    mov         rdx, [rsp + GQ4_LOC_OFF + 56]

    cmp         r10, 2
    jb          ASMIE_L(gq4_m5_n1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m5_n2):
    lea         r9, [r8 + r11]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7
    vxorps      ymm8, ymm8, ymm8
    vxorps      ymm9, ymm9, ymm9

    mov         r12, rsp
    xor         rcx, rcx
    mov         rbx, [rsp + GQ4_LOC_OFF + 136]
    test        rbx, rbx
    jz          ASMIE_L(gq4_m5_n2_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m5_n2_blk):
    prefetcht0  [r8 + rcx + 576]
    prefetcht0  [r9 + rcx + 576]

    movzx       eax, word ptr [r8 + rcx + ASMIE_OFF_Q4_0_D]
    movzx       ebp, word ptr [r9 + rcx + ASMIE_OFF_Q4_0_D]
    shl         ebp, 16
    or          eax, ebp
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vmovaps     ymm13, ymmword ptr [r12 + 320]
    vbroadcastss ymm14, xmm15
    vmulps      ymm14, ymm14, ymm13
    vmovaps     ymmword ptr [rsp + GQ4_SC_OFF +  0], ymm14
    vshufps     xmm15, xmm15, xmm15, 0x55
    vbroadcastss ymm14, xmm15
    vmulps      ymm14, ymm14, ymm13
    vmovaps     ymmword ptr [rsp + GQ4_SC_OFF + 32], ymm14

    /* Weight col 0 unpacked ONCE for all 5 tokens */
    vmovdqu     xmm12, xmmword ptr [r8 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    _ASMIE_GQ4_TOK_S 0, 160, (GQ4_SC_OFF + 0), ymm0
    _ASMIE_GQ4_TOK_S 1, 160, (GQ4_SC_OFF + 0), ymm1
    _ASMIE_GQ4_TOK_S 2, 160, (GQ4_SC_OFF + 0), ymm2
    _ASMIE_GQ4_TOK_S 3, 160, (GQ4_SC_OFF + 0), ymm3
    _ASMIE_GQ4_TOK_S 4, 160, (GQ4_SC_OFF + 0), ymm4

    /* Weight col 1 unpacked ONCE for all 5 tokens */
    vmovdqu     xmm12, xmmword ptr [r9 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    _ASMIE_GQ4_TOK_S 0, 160, (GQ4_SC_OFF + 32), ymm5
    _ASMIE_GQ4_TOK_S 1, 160, (GQ4_SC_OFF + 32), ymm6
    _ASMIE_GQ4_TOK_S 2, 160, (GQ4_SC_OFF + 32), ymm7
    _ASMIE_GQ4_TOK_S 3, 160, (GQ4_SC_OFF + 32), ymm8
    _ASMIE_GQ4_TOK_S 4, 160, (GQ4_SC_OFF + 32), ymm9

    add         r12, 352
    add         rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    dec         rbx
    jnz         ASMIE_L(gq4_m5_n2_blk)

ASMIE_L(gq4_m5_n2_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vextractf128 xmm1, ymm4, 1
    vaddps      xmm4, xmm4, xmm1
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4

    vhaddps     ymm5, ymm5, ymm6
    vhaddps     ymm7, ymm7, ymm8
    vhaddps     ymm5, ymm5, ymm7
    vextractf128 xmm6, ymm5, 1
    vaddps      xmm5, xmm5, xmm6
    vextractf128 xmm6, ymm9, 1
    vaddps      xmm9, xmm9, xmm6
    vhaddps     xmm9, xmm9, xmm9
    vhaddps     xmm9, xmm9, xmm9

    vunpcklps   xmm12, xmm0, xmm5
    vunpckhps   xmm13, xmm0, xmm5
    vunpcklps   xmm14, xmm4, xmm9

    mov         rsi, rdi
    mov         rax, [rsp + GQ4_LOC_OFF + 128]
    mov         rcx, [rsp + GQ4_LOC_OFF + 48]
    and         rcx, 1
    or          rax, rcx
    jnz         ASMIE_L(gq4_m5_n2_acc)

    vmovlps     qword ptr [rsi], xmm12
    add         rsi, rdx
    vmovhps     qword ptr [rsi], xmm12
    add         rsi, rdx
    vmovlps     qword ptr [rsi], xmm13
    add         rsi, rdx
    vmovhps     qword ptr [rsi], xmm13
    add         rsi, rdx
    vmovlps     qword ptr [rsi], xmm14
    jmp         ASMIE_L(gq4_m5_n2_nx)

ASMIE_L(gq4_m5_n2_acc):
    vmovsd      xmm15, qword ptr [rsi]
    vaddps      xmm15, xmm15, xmm12
    vmovlps     qword ptr [rsi], xmm15
    add         rsi, rdx
    vmovhlps    xmm0,  xmm12, xmm12
    vmovsd      xmm15, qword ptr [rsi]
    vaddps      xmm15, xmm15, xmm0
    vmovlps     qword ptr [rsi], xmm15
    add         rsi, rdx
    vmovsd      xmm15, qword ptr [rsi]
    vaddps      xmm15, xmm15, xmm13
    vmovlps     qword ptr [rsi], xmm15
    add         rsi, rdx
    vmovhlps    xmm0,  xmm13, xmm13
    vmovsd      xmm15, qword ptr [rsi]
    vaddps      xmm15, xmm15, xmm0
    vmovlps     qword ptr [rsi], xmm15
    add         rsi, rdx
    vmovsd      xmm15, qword ptr [rsi]
    vaddps      xmm15, xmm15, xmm14
    vmovlps     qword ptr [rsi], xmm15

ASMIE_L(gq4_m5_n2_nx):
    add         rdi, 8
    lea         r8,  [r9 + r11]
    sub         r10, 2
    cmp         r10, 2
    jae         ASMIE_L(gq4_m5_n2)

ASMIE_L(gq4_m5_n1_chk):
    test        r10, r10
    jz          ASMIE_L(gq4_m5_knext)

    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    mov         r12, rsp
    xor         rcx, rcx
    mov         rbx, [rsp + GQ4_LOC_OFF + 136]
    test        rbx, rbx
    jz          ASMIE_L(gq4_m5_n1_hsum)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m5_n1_blk):
    movzx       eax, word ptr [r8 + rcx + ASMIE_OFF_Q4_0_D]
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vbroadcastss ymm14, xmm15
    vmulps      ymm14, ymm14, ymmword ptr [r12 + 320]
    vmovaps     ymmword ptr [rsp + GQ4_SC_OFF], ymm14
    vmovdqu     xmm12, xmmword ptr [r8 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    _ASMIE_GQ4_TOK_S 0, 160, GQ4_SC_OFF, ymm0
    _ASMIE_GQ4_TOK_S 1, 160, GQ4_SC_OFF, ymm1
    _ASMIE_GQ4_TOK_S 2, 160, GQ4_SC_OFF, ymm2
    _ASMIE_GQ4_TOK_S 3, 160, GQ4_SC_OFF, ymm3
    _ASMIE_GQ4_TOK_S 4, 160, GQ4_SC_OFF, ymm4
    add         r12, 352
    add         rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    dec         rbx
    jnz         ASMIE_L(gq4_m5_n1_blk)
ASMIE_L(gq4_m5_n1_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vextractf128 xmm1, ymm4, 1
    vaddps      xmm4, xmm4, xmm1
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
    mov         rsi, rdi
    mov         rax, [rsp + GQ4_LOC_OFF + 128]
    mov         rcx, [rsp + GQ4_LOC_OFF + 48]
    and         rcx, 1
    or          rax, rcx
    jz          ASMIE_L(gq4_m5_n1_ovw)
    vaddss      xmm1, xmm0, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0x55
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vaddss      xmm4, xmm4, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm4
    jmp         ASMIE_L(gq4_m5_knext)
ASMIE_L(gq4_m5_n1_ovw):
    vmovss      dword ptr [rsi], xmm0
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 1
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 2
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 3
    add         rsi, rdx
    vmovss      dword ptr [rsi], xmm4

ASMIE_L(gq4_m5_knext):
    add         qword ptr [rsp + GQ4_LOC_OFF + 128], 48
    mov         rax, [rsp + GQ4_LOC_OFF + 128]
    cmp         rax, [rsp + GQ4_LOC_OFF + 40]
    jb          ASMIE_L(gq4_m5_kblk)

    mov         rax, [rsp + GQ4_LOC_OFF + 64]
    lea         rax, [rax + rax*4]
    add         qword ptr [rsp + GQ4_LOC_OFF + 112], rax
    mov         rax, [rsp + GQ4_LOC_OFF + 56]
    lea         rax, [rax + rax*4]
    add         qword ptr [rsp + GQ4_LOC_OFF + 120], rax
    sub         qword ptr [rsp + GQ4_LOC_OFF + 80], 5
    jmp         ASMIE_L(gq4_m1_chk)

    /* -------- Q4_0 4-TOKEN L1-PACKED x 2-WEIGHT (8 YMM accs!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gq4_m4):
    mov         qword ptr [rsp + GQ4_LOC_OFF + 128], 0
ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m4_kblk):
    mov         rcx, [rsp + GQ4_LOC_OFF + 128]
    mov         rax, [rsp + GQ4_LOC_OFF + 40]
    sub         rax, rcx
    cmp         rax, 60
    jbe         ASMIE_L(gq4_m4_kb_ok)
    mov         rax, 60
ASMIE_L(gq4_m4_kb_ok):
    mov         [rsp + GQ4_LOC_OFF + 136], rax
    imul        rdx, rcx, ASMIE_SIZEOF_BLOCK_Q8_0
    imul        r8,  rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    mov         [rsp + GQ4_LOC_OFF + 144], r8

    /* Pack 4 tokens into A_pack (stride 288B: 128B qs + 128B xbias + 16B d_a + 16B pad) */
    mov         r8,  [rsp + GQ4_LOC_OFF + 112]
    add         r8,  rdx
    mov         r11, [rsp + GQ4_LOC_OFF + 64]
    lea         r9,  [r8  + r11]
    lea         r10, [r9  + r11]
    lea         r12, [r10 + r11]

    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(gm_eight_u8)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]

    mov         rbx, rax
    mov         rdi, rsp
    xor         rbp, rbp
    test        rbx, rbx
    jz          ASMIE_L(gq4_m4_pack_done)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m4_pack_lp):
    vmovdqu     ymm0, ymmword ptr [r8  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +   0], ymm0
    vpmaddubsw  ymm4, ymm12, ymm0
    vpmaddwd    ymm4, ymm4,  ymm13
    vmovdqa     ymmword ptr [rdi + 128], ymm4

    vmovdqu     ymm1, ymmword ptr [r9  + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  32], ymm1
    vpmaddubsw  ymm5, ymm12, ymm1
    vpmaddwd    ymm5, ymm5,  ymm13
    vmovdqa     ymmword ptr [rdi + 160], ymm5

    vmovdqu     ymm2, ymmword ptr [r10 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  64], ymm2
    vpmaddubsw  ymm6, ymm12, ymm2
    vpmaddwd    ymm6, ymm6,  ymm13
    vmovdqa     ymmword ptr [rdi + 192], ymm6

    vmovdqu     ymm3, ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqa     ymmword ptr [rdi +  96], ymm3
    vpmaddubsw  ymm7, ymm12, ymm3
    vpmaddwd    ymm7, ymm7,  ymm13
    vmovdqa     ymmword ptr [rdi + 224], ymm7

    movzx       eax, word ptr [r8  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx, word ptr [r9  + rbp + ASMIE_OFF_Q8_0_D]
    movzx       ecx, word ptr [r10 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          eax, edx
    movzx       edx, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx, 16
    or          ecx, edx
    shl         rcx, 32
    or          rax, rcx
    vmovq       xmm8, rax
    vcvtph2ps   xmm8, xmm8
    vmovaps     xmmword ptr [rdi + 256], xmm8

    add         rdi, 288
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    dec         rbx
    jnz         ASMIE_L(gq4_m4_pack_lp)

ASMIE_L(gq4_m4_pack_done):
    vmovdqa     ymm10, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(gm_mask_0f)]
    mov         r8,  [rsp + GQ4_LOC_OFF + 16]
    add         r8,  [rsp + GQ4_LOC_OFF + 144]
    mov         r10, [rsp + GQ4_LOC_OFF + 32]
    mov         r11, [rsp + GQ4_LOC_OFF + 72]
    mov         rdi, [rsp + GQ4_LOC_OFF + 120]
    mov         rdx, [rsp + GQ4_LOC_OFF + 56]

    cmp         r10, 2
    jb          ASMIE_L(gq4_m4_n1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m4_n2):
    lea         r9, [r8 + r11]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    mov         r12, rsp
    xor         rcx, rcx
    mov         rbx, [rsp + GQ4_LOC_OFF + 136]
    test        rbx, rbx
    jz          ASMIE_L(gq4_m4_n2_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m4_n2_blk):
    prefetcht0  [r8 + rcx + 576]
    prefetcht0  [r9 + rcx + 576]

    movzx       eax, word ptr [r8 + rcx + ASMIE_OFF_Q4_0_D]
    movzx       ebp, word ptr [r9 + rcx + ASMIE_OFF_Q4_0_D]
    shl         ebp, 16
    or          eax, ebp
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vmovaps     xmm13, xmmword ptr [r12 + 256]
    vshufps     xmm14, xmm15, xmm15, 0x00
    vmulps      xmm14, xmm14, xmm13
    vmovaps     xmmword ptr [rsp + GQ4_SC_OFF +  0], xmm14
    vshufps     xmm14, xmm15, xmm15, 0x55
    vmulps      xmm14, xmm14, xmm13
    vmovaps     xmmword ptr [rsp + GQ4_SC_OFF + 16], xmm14

    vmovdqu     xmm12, xmmword ptr [r8 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    _ASMIE_GQ4_TOK_S 0, 128, (GQ4_SC_OFF + 0), ymm0
    _ASMIE_GQ4_TOK_S 1, 128, (GQ4_SC_OFF + 0), ymm1
    _ASMIE_GQ4_TOK_S 2, 128, (GQ4_SC_OFF + 0), ymm2
    _ASMIE_GQ4_TOK_S 3, 128, (GQ4_SC_OFF + 0), ymm3

    vmovdqu     xmm12, xmmword ptr [r9 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    _ASMIE_GQ4_TOK_S 0, 128, (GQ4_SC_OFF + 16), ymm4
    _ASMIE_GQ4_TOK_S 1, 128, (GQ4_SC_OFF + 16), ymm5
    _ASMIE_GQ4_TOK_S 2, 128, (GQ4_SC_OFF + 16), ymm6
    _ASMIE_GQ4_TOK_S 3, 128, (GQ4_SC_OFF + 16), ymm7

    add         r12, 288
    add         rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    dec         rbx
    jnz         ASMIE_L(gq4_m4_n2_blk)

ASMIE_L(gq4_m4_n2_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    vhaddps     ymm4, ymm4, ymm5
    vhaddps     ymm6, ymm6, ymm7
    vhaddps     ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5

    vunpcklps   xmm12, xmm0, xmm4
    vunpckhps   xmm13, xmm0, xmm4

    mov         rsi, rdi
    mov         rax, [rsp + GQ4_LOC_OFF + 128]
    mov         rcx, [rsp + GQ4_LOC_OFF + 48]
    and         rcx, 1
    or          rax, rcx
    jnz         ASMIE_L(gq4_m4_n2_acc)
    vmovlps     qword ptr [rsi], xmm12
    add         rsi, rdx
    vmovhps     qword ptr [rsi], xmm12
    add         rsi, rdx
    vmovlps     qword ptr [rsi], xmm13
    add         rsi, rdx
    vmovhps     qword ptr [rsi], xmm13
    jmp         ASMIE_L(gq4_m4_n2_nx)
ASMIE_L(gq4_m4_n2_acc):
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm12
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovhlps    xmm15, xmm12, xmm12
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm15
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm13
    vmovlps     qword ptr [rsi], xmm14
    add         rsi, rdx
    vmovhlps    xmm15, xmm13, xmm13
    vmovsd      xmm14, qword ptr [rsi]
    vaddps      xmm14, xmm14, xmm15
    vmovlps     qword ptr [rsi], xmm14
ASMIE_L(gq4_m4_n2_nx):
    add         rdi, 8
    lea         r8,  [r9 + r11]
    sub         r10, 2
    cmp         r10, 2
    jae         ASMIE_L(gq4_m4_n2)

ASMIE_L(gq4_m4_n1_chk):
    test        r10, r10
    jz          ASMIE_L(gq4_m4_knext)
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    mov         r12, rsp
    xor         rcx, rcx
    mov         rbx, [rsp + GQ4_LOC_OFF + 136]
    test        rbx, rbx
    jz          ASMIE_L(gq4_m4_n1_hsum)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m4_n1_blk):
    movzx       eax, word ptr [r8 + rcx + ASMIE_OFF_Q4_0_D]
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15
    vshufps     xmm15, xmm15, xmm15, 0x00
    vmulps      xmm15, xmm15, xmmword ptr [r12 + 256]
    vmovaps     xmmword ptr [rsp + GQ4_SC_OFF], xmm15
    vmovdqu     xmm12, xmmword ptr [r8 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    _ASMIE_GQ4_TOK_S 0, 128, GQ4_SC_OFF, ymm0
    _ASMIE_GQ4_TOK_S 1, 128, GQ4_SC_OFF, ymm1
    _ASMIE_GQ4_TOK_S 2, 128, GQ4_SC_OFF, ymm2
    _ASMIE_GQ4_TOK_S 3, 128, GQ4_SC_OFF, ymm3
    add         r12, 288
    add         rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    dec         rbx
    jnz         ASMIE_L(gq4_m4_n1_blk)
ASMIE_L(gq4_m4_n1_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    mov         rsi, rdi
    mov         rax, [rsp + GQ4_LOC_OFF + 128]
    mov         rcx, [rsp + GQ4_LOC_OFF + 48]
    and         rcx, 1
    or          rax, rcx
    jz          ASMIE_L(gq4_m4_n1_ovw)
    vaddss      xmm1, xmm0, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0x55
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xAA
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    add         rsi, rdx
    vshufps     xmm1, xmm0, xmm0, 0xFF
    vaddss      xmm1, xmm1, dword ptr [rsi]
    vmovss      dword ptr [rsi], xmm1
    jmp         ASMIE_L(gq4_m4_knext)
ASMIE_L(gq4_m4_n1_ovw):
    vmovss      dword ptr [rsi], xmm0
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 1
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 2
    add         rsi, rdx
    vextractps  dword ptr [rsi], xmm0, 3

ASMIE_L(gq4_m4_knext):
    add         qword ptr [rsp + GQ4_LOC_OFF + 128], 60
    mov         rax, [rsp + GQ4_LOC_OFF + 128]
    cmp         rax, [rsp + GQ4_LOC_OFF + 40]
    jb          ASMIE_L(gq4_m4_kblk)

    mov         rax, [rsp + GQ4_LOC_OFF + 64]
    shl         rax, 2
    add         qword ptr [rsp + GQ4_LOC_OFF + 112], rax
    mov         rax, [rsp + GQ4_LOC_OFF + 56]
    shl         rax, 2
    add         qword ptr [rsp + GQ4_LOC_OFF + 120], rax
    sub         qword ptr [rsp + GQ4_LOC_OFF + 80], 4
    jmp         ASMIE_L(gq4_m1_chk)

    /* -------- Q4_0 2-TOKEN x 4-WEIGHT (8 YMM accs!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gq4_m2):
    vmovdqa     ymm10, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(gm_mask_0f)]
    mov         r12, [rsp + GQ4_LOC_OFF + 112] /* a0 */
    mov         r13, r12
    add         r13, [rsp + GQ4_LOC_OFF + 64]  /* a1 */
    mov         rdi, [rsp + GQ4_LOC_OFF + 120] /* c0 */
    mov         rsi, rdi
    add         rsi, [rsp + GQ4_LOC_OFF + 56]  /* c1 */
    mov         r8,  [rsp + GQ4_LOC_OFF + 16]  /* b0 */
    mov         r9,  [rsp + GQ4_LOC_OFF + 32]  /* n_rem */
    mov         r11, [rsp + GQ4_LOC_OFF + 72]  /* ldb */

    cmp         r9, 4
    jb          ASMIE_L(gq4_m2_n1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m2_n4):
    lea         r14, [r8  + r11]
    lea         r15, [r14 + r11]
    lea         rdx, [r15 + r11]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    vxorps      ymm4, ymm4, ymm4
    vxorps      ymm5, ymm5, ymm5
    vxorps      ymm6, ymm6, ymm6
    vxorps      ymm7, ymm7, ymm7

    xor         rbp, rbp                       /* x_off (step 34) */
    xor         rcx, rcx                       /* w_off (step 18) */
    mov         rbx, [rsp + GQ4_LOC_OFF + 40]
    test        rbx, rbx
    jz          ASMIE_L(gq4_m2_n4_hsum)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m2_n4_blk):
    prefetcht0  [r8  + rcx + 576]
    prefetcht0  [r14 + rcx + 576]
    prefetcht0  [r15 + rcx + 576]
    prefetcht0  [rdx + rcx + 576]

    /* Load both A tokens ONCE, precompute xbias0/1 -> [rsp+0/32], batch 4 B scales! */
    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(gm_eight_u8)]
    vmovdqu     ymm8,  ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm9,  ymmword ptr [r13 + rbp + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm13, ymm12, ymm8
    vpmaddwd    ymm13, ymm13, ymm10
    vmovdqa     ymmword ptr [rsp +  0], ymm13
    vpmaddubsw  ymm14, ymm12, ymm9
    vpmaddwd    ymm14, ymm14, ymm10
    vmovdqa     ymmword ptr [rsp + 32], ymm14

    movzx       eax, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       r10d, word ptr [r13 + rbp + ASMIE_OFF_Q8_0_D]
    shl         r10d, 16
    or          eax, r10d
    vmovd       xmm15, eax
    vcvtph2ps   xmm15, xmm15

    movzx       eax, word ptr [r8  + rcx + ASMIE_OFF_Q4_0_D]
    movzx       r10d, word ptr [r14 + rcx + ASMIE_OFF_Q4_0_D]
    shl         r10d, 16
    or          eax, r10d
    vmovd       xmm14, eax
    movzx       eax, word ptr [r15 + rcx + ASMIE_OFF_Q4_0_D]
    movzx       r10d, word ptr [rdx + rcx + ASMIE_OFF_Q4_0_D]
    shl         r10d, 16
    or          eax, r10d
    vpinsrd     xmm14, xmm14, eax, 1
    vcvtph2ps   xmm14, xmm14

    vshufps     xmm12, xmm15, xmm15, 0x00
    vmulps      xmm12, xmm12, xmm14
    vmovaps     xmmword ptr [rsp + GQ4_SC_OFF +  0], xmm12
    vshufps     xmm12, xmm15, xmm15, 0x55
    vmulps      xmm12, xmm12, xmm14
    vmovaps     xmmword ptr [rsp + GQ4_SC_OFF + 16], xmm12

    /* Col 0 */
    vmovdqu     xmm12, xmmword ptr [r8 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    vpmaddubsw  ymm13, ymm12, ymm8
    vpmaddubsw  ymm14, ymm12, ymm9
    vpmaddwd    ymm13, ymm13, ymm10
    vpmaddwd    ymm14, ymm14, ymm10
    vpsubd      ymm13, ymm13, ymmword ptr [rsp +  0]
    vpsubd      ymm14, ymm14, ymmword ptr [rsp + 32]
    vcvtdq2ps   ymm13, ymm13
    vcvtdq2ps   ymm14, ymm14
    vbroadcastss ymm15, dword ptr [rsp + GQ4_SC_OFF +  0]
    vfmadd231ps ymm0, ymm13, ymm15
    vbroadcastss ymm15, dword ptr [rsp + GQ4_SC_OFF + 16]
    vfmadd231ps ymm4, ymm14, ymm15

    /* Col 1 */
    vmovdqu     xmm12, xmmword ptr [r14 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    vpmaddubsw  ymm13, ymm12, ymm8
    vpmaddubsw  ymm14, ymm12, ymm9
    vpmaddwd    ymm13, ymm13, ymm10
    vpmaddwd    ymm14, ymm14, ymm10
    vpsubd      ymm13, ymm13, ymmword ptr [rsp +  0]
    vpsubd      ymm14, ymm14, ymmword ptr [rsp + 32]
    vcvtdq2ps   ymm13, ymm13
    vcvtdq2ps   ymm14, ymm14
    vbroadcastss ymm15, dword ptr [rsp + GQ4_SC_OFF +  4]
    vfmadd231ps ymm1, ymm13, ymm15
    vbroadcastss ymm15, dword ptr [rsp + GQ4_SC_OFF + 20]
    vfmadd231ps ymm5, ymm14, ymm15

    /* Col 2 */
    vmovdqu     xmm12, xmmword ptr [r15 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    vpmaddubsw  ymm13, ymm12, ymm8
    vpmaddubsw  ymm14, ymm12, ymm9
    vpmaddwd    ymm13, ymm13, ymm10
    vpmaddwd    ymm14, ymm14, ymm10
    vpsubd      ymm13, ymm13, ymmword ptr [rsp +  0]
    vpsubd      ymm14, ymm14, ymmword ptr [rsp + 32]
    vcvtdq2ps   ymm13, ymm13
    vcvtdq2ps   ymm14, ymm14
    vbroadcastss ymm15, dword ptr [rsp + GQ4_SC_OFF +  8]
    vfmadd231ps ymm2, ymm13, ymm15
    vbroadcastss ymm15, dword ptr [rsp + GQ4_SC_OFF + 24]
    vfmadd231ps ymm6, ymm14, ymm15

    /* Col 3 */
    vmovdqu     xmm12, xmmword ptr [rdx + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm13, xmm12, 4
    vinserti128 ymm12, ymm12, xmm13, 1
    vpand       ymm12, ymm12, ymm11
    vpmaddubsw  ymm13, ymm12, ymm8
    vpmaddubsw  ymm14, ymm12, ymm9
    vpmaddwd    ymm13, ymm13, ymm10
    vpmaddwd    ymm14, ymm14, ymm10
    vpsubd      ymm13, ymm13, ymmword ptr [rsp +  0]
    vpsubd      ymm14, ymm14, ymmword ptr [rsp + 32]
    vcvtdq2ps   ymm13, ymm13
    vcvtdq2ps   ymm14, ymm14
    vbroadcastss ymm15, dword ptr [rsp + GQ4_SC_OFF + 12]
    vfmadd231ps ymm3, ymm13, ymm15
    vbroadcastss ymm15, dword ptr [rsp + GQ4_SC_OFF + 28]
    vfmadd231ps ymm7, ymm14, ymm15

    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    add         rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    dec         rbx
    jnz         ASMIE_L(gq4_m2_n4_blk)

ASMIE_L(gq4_m2_n4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1

    vhaddps     ymm4, ymm4, ymm5
    vhaddps     ymm6, ymm6, ymm7
    vhaddps     ymm4, ymm4, ymm6
    vextractf128 xmm5, ymm4, 1
    vaddps      xmm4, xmm4, xmm5

    test        dword ptr [rsp + GQ4_LOC_OFF + 48], 1
    jz          ASMIE_L(gq4_m2_n4_ovw)
    vaddps      xmm0, xmm0, xmmword ptr [rdi]
    vaddps      xmm4, xmm4, xmmword ptr [rsi]
ASMIE_L(gq4_m2_n4_ovw):
    vmovups     xmmword ptr [rdi], xmm0
    vmovups     xmmword ptr [rsi], xmm4
    add         rdi, 16
    add         rsi, 16
    lea         r8,  [rdx + r11]
    sub         r9,  4
    cmp         r9,  4
    jae         ASMIE_L(gq4_m2_n4)

ASMIE_L(gq4_m2_n1_chk):
    test        r9, r9
    jz          ASMIE_L(gq4_m2_done)
ASMIE_L(gq4_m2_n1):
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm4, ymm4, ymm4
    xor         rbp, rbp
    xor         rcx, rcx
    mov         rbx, [rsp + GQ4_LOC_OFF + 40]
    test        rbx, rbx
    jz          ASMIE_L(gq4_m2_n1_st)
ASMIE_L(gq4_m2_n1_blk):
    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(gm_eight_u8)]
    vmovdqu     ymm8,  ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vmovdqu     ymm9,  ymmword ptr [r13 + rbp + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm13, ymm12, ymm8
    vpmaddwd    ymm13, ymm13, ymm10
    vpmaddubsw  ymm14, ymm12, ymm9
    vpmaddwd    ymm14, ymm14, ymm10
    vmovdqu     xmm12, xmmword ptr [r8 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm15, xmm12, 4
    vinserti128 ymm12, ymm12, xmm15, 1
    vpand       ymm12, ymm12, ymm11
    vpmaddubsw  ymm8,  ymm12, ymm8
    vpmaddubsw  ymm9,  ymm12, ymm9
    vpmaddwd    ymm8,  ymm8,  ymm10
    vpmaddwd    ymm9,  ymm9,  ymm10
    vpsubd      ymm8,  ymm8,  ymm13
    vpsubd      ymm9,  ymm9,  ymm14
    vcvtdq2ps   ymm8,  ymm8
    vcvtdq2ps   ymm9,  ymm9
    movzx       eax,  word ptr [r8  + rcx + ASMIE_OFF_Q4_0_D]
    vmovd       xmm13, eax
    vcvtph2ps   xmm13, xmm13
    vshufps     xmm13, xmm13, xmm13, 0x00
    movzx       eax,  word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    movzx       edx,  word ptr [r13 + rbp + ASMIE_OFF_Q8_0_D]
    shl         edx,  16
    or          eax,  edx
    vmovd       xmm14, eax
    vcvtph2ps   xmm14, xmm14
    vmulps      xmm14, xmm14, xmm13
    vbroadcastss ymm13, xmm14
    vfmadd231ps ymm0, ymm8, ymm13
    vshufps     xmm14, xmm14, xmm14, 0x55
    vbroadcastss ymm13, xmm14
    vfmadd231ps ymm4, ymm9, ymm13
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    add         rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    dec         rbx
    jnz         ASMIE_L(gq4_m2_n1_blk)
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
    vextractf128 xmm1, ymm4, 1
    vaddps      xmm4, xmm4, xmm1
    vhaddps     xmm4, xmm4, xmm4
    vhaddps     xmm4, xmm4, xmm4
ASMIE_L(gq4_m2_n1_st):
    test        dword ptr [rsp + GQ4_LOC_OFF + 48], 1
    jz          ASMIE_L(gq4_m2_n1_ovw)
    vaddss      xmm0, xmm0, dword ptr [rdi]
    vaddss      xmm4, xmm4, dword ptr [rsi]
ASMIE_L(gq4_m2_n1_ovw):
    vmovss      dword ptr [rdi], xmm0
    vmovss      dword ptr [rsi], xmm4
    add         rdi, 4
    add         rsi, 4
    add         r8,  r11
    dec         r9
    jnz         ASMIE_L(gq4_m2_n1)

ASMIE_L(gq4_m2_done):
    mov         rax, [rsp + GQ4_LOC_OFF + 64]
    shl         rax, 1
    add         qword ptr [rsp + GQ4_LOC_OFF + 112], rax
    mov         rax, [rsp + GQ4_LOC_OFF + 56]
    shl         rax, 1
    add         qword ptr [rsp + GQ4_LOC_OFF + 120], rax
    sub         qword ptr [rsp + GQ4_LOC_OFF + 80], 2
    jmp         ASMIE_L(gq4_m1_chk)

    /* -------- Q4_0 1-TOKEN x 4-WEIGHT (4x faster than old 1x1!) -------- */
ASMIE_ALIGN_CODE
ASMIE_L(gq4_m1x4):
    vmovdqa     ymm12, ymmword ptr [rip + ASMIE_L(gm_mask_0f)]
    vmovdqa     ymm13, ymmword ptr [rip + ASMIE_L(gm_ones_i16)]
    vmovdqa     ymm11, ymmword ptr [rip + ASMIE_L(gm_eight_u8)]
    mov         r12, [rsp + GQ4_LOC_OFF + 112]
    mov         rdi, [rsp + GQ4_LOC_OFF + 120]
    mov         r8,  [rsp + GQ4_LOC_OFF + 16]
    mov         r9,  [rsp + GQ4_LOC_OFF + 32]
    mov         r11, [rsp + GQ4_LOC_OFF + 72]

    cmp         r9, 4
    jb          ASMIE_L(gq4_m1_n1_chk)

ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m1_n4):
    lea         r13, [r8  + r11]
    lea         r14, [r13 + r11]
    lea         rdx, [r14 + r11]
    vxorps      ymm0, ymm0, ymm0
    vxorps      ymm1, ymm1, ymm1
    vxorps      ymm2, ymm2, ymm2
    vxorps      ymm3, ymm3, ymm3
    xor         rbp, rbp
    xor         rcx, rcx
    mov         rbx, [rsp + GQ4_LOC_OFF + 40]
    test        rbx, rbx
    jz          ASMIE_L(gq4_m1_n4_hsum)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m1_n4_blk):
    prefetcht0  [r8  + rcx + 576]
    prefetcht0  [r13 + rcx + 576]
    prefetcht0  [r14 + rcx + 576]
    prefetcht0  [rdx + rcx + 576]

    vmovdqu     ymm8,  ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm9,  ymm11, ymm8
    vpmaddwd    ymm9,  ymm9,  ymm13
    movzx       eax,   word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6,  eax
    vcvtph2ps   xmm6,  xmm6
    vshufps     xmm6,  xmm6, xmm6, 0x00

    movzx       eax,  word ptr [r8  + rcx + ASMIE_OFF_Q4_0_D]
    movzx       r10d, word ptr [r13 + rcx + ASMIE_OFF_Q4_0_D]
    shl         r10d, 16
    or          eax,  r10d
    movzx       r10d, word ptr [rdx + rcx + ASMIE_OFF_Q4_0_D]
    shl         r10d, 16
    movzx       esi,  word ptr [r14 + rcx + ASMIE_OFF_Q4_0_D]
    or          r10d, esi
    shl         r10,  32
    or          rax,  r10
    vmovq       xmm7, rax
    vcvtph2ps   xmm7, xmm7
    vmulps      xmm7, xmm7, xmm6

    vmovdqu     xmm14, xmmword ptr [r8  + rcx + ASMIE_OFF_Q4_0_QS]
    vmovdqu     xmm10, xmmword ptr [r13 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm15, xmm14, 4
    vpsrlw      xmm5,  xmm10, 4
    vinserti128 ymm14, ymm14, xmm15, 1
    vinserti128 ymm10, ymm10, xmm5,  1
    vpand       ymm14, ymm14, ymm12
    vpand       ymm10, ymm10, ymm12
    vpmaddubsw  ymm14, ymm14, ymm8
    vpmaddubsw  ymm10, ymm10, ymm8
    vpmaddwd    ymm14, ymm14, ymm13
    vpmaddwd    ymm10, ymm10, ymm13
    vpsubd      ymm14, ymm14, ymm9
    vpsubd      ymm10, ymm10, ymm9
    vcvtdq2ps   ymm14, ymm14
    vcvtdq2ps   ymm10, ymm10
    vbroadcastss ymm15, xmm7
    vfmadd231ps ymm0, ymm14, ymm15
    vshufps     xmm5, xmm7, xmm7, 0x55
    vbroadcastss ymm5, xmm5
    vfmadd231ps ymm1, ymm10, ymm5

    vmovdqu     xmm14, xmmword ptr [r14 + rcx + ASMIE_OFF_Q4_0_QS]
    vmovdqu     xmm10, xmmword ptr [rdx + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm15, xmm14, 4
    vpsrlw      xmm5,  xmm10, 4
    vinserti128 ymm14, ymm14, xmm15, 1
    vinserti128 ymm10, ymm10, xmm5,  1
    vpand       ymm14, ymm14, ymm12
    vpand       ymm10, ymm10, ymm12
    vpmaddubsw  ymm14, ymm14, ymm8
    vpmaddubsw  ymm10, ymm10, ymm8
    vpmaddwd    ymm14, ymm14, ymm13
    vpmaddwd    ymm10, ymm10, ymm13
    vpsubd      ymm14, ymm14, ymm9
    vpsubd      ymm10, ymm10, ymm9
    vcvtdq2ps   ymm14, ymm14
    vcvtdq2ps   ymm10, ymm10
    vshufps     xmm15, xmm7, xmm7, 0xAA
    vbroadcastss ymm15, xmm15
    vfmadd231ps ymm2, ymm14, ymm15
    vshufps     xmm5, xmm7, xmm7, 0xFF
    vbroadcastss ymm5, xmm5
    vfmadd231ps ymm3, ymm10, ymm5

    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    add         rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    dec         rbx
    jnz         ASMIE_L(gq4_m1_n4_blk)

ASMIE_L(gq4_m1_n4_hsum):
    vhaddps     ymm0, ymm0, ymm1
    vhaddps     ymm2, ymm2, ymm3
    vhaddps     ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    test        dword ptr [rsp + GQ4_LOC_OFF + 48], 1
    jz          ASMIE_L(gq4_m1_n4_ovw)
    vaddps      xmm0, xmm0, xmmword ptr [rdi]
ASMIE_L(gq4_m1_n4_ovw):
    vmovups     xmmword ptr [rdi], xmm0
    add         rdi, 16
    lea         r8,  [rdx + r11]
    sub         r9,  4
    cmp         r9,  4
    jae         ASMIE_L(gq4_m1_n4)

ASMIE_L(gq4_m1_n1_chk):
    test        r9, r9
    jz          ASMIE_L(gq4_done)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m1_n1):
    vxorps      ymm0, ymm0, ymm0
    xor         rbp, rbp
    xor         rcx, rcx
    mov         rbx, [rsp + GQ4_LOC_OFF + 40]
    test        rbx, rbx
    jz          ASMIE_L(gq4_m1_n1_st)
ASMIE_ALIGN_LOOP
ASMIE_L(gq4_m1_n1_blk):
    vmovdqu     ymm8,  ymmword ptr [r12 + rbp + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm10, ymm11, ymm8
    vpmaddwd    ymm10, ymm10, ymm13
    vmovdqu     xmm14, xmmword ptr [r8 + rcx + ASMIE_OFF_Q4_0_QS]
    vpsrlw      xmm15, xmm14, 4
    vinserti128 ymm14, ymm14, xmm15, 1
    vpand       ymm14, ymm14, ymm12
    vpmaddubsw  ymm14, ymm14, ymm8
    vpmaddwd    ymm14, ymm14, ymm13
    vpsubd      ymm14, ymm14, ymm10
    vcvtdq2ps   ymm14, ymm14
    movzx       eax, word ptr [r8  + rcx + ASMIE_OFF_Q4_0_D]
    movzx       edx, word ptr [r12 + rbp + ASMIE_OFF_Q8_0_D]
    vmovd       xmm1, eax
    vmovd       xmm2, edx
    vcvtph2ps   xmm1, xmm1
    vcvtph2ps   xmm2, xmm2
    vmulss      xmm1, xmm1, xmm2
    vbroadcastss ymm1, xmm1
    vfmadd231ps ymm0, ymm14, ymm1
    add         rbp, ASMIE_SIZEOF_BLOCK_Q8_0
    add         rcx, ASMIE_SIZEOF_BLOCK_Q4_0
    dec         rbx
    jnz         ASMIE_L(gq4_m1_n1_blk)

    vextractf128 xmm1, ymm0, 1
    vaddps      xmm0, xmm0, xmm1
    vhaddps     xmm0, xmm0, xmm0
    vhaddps     xmm0, xmm0, xmm0
ASMIE_L(gq4_m1_n1_st):
    test        dword ptr [rsp + GQ4_LOC_OFF + 48], 1
    jz          ASMIE_L(gq4_m1_n1_wr)
    vaddss      xmm0, xmm0, dword ptr [rdi]
ASMIE_L(gq4_m1_n1_wr):
    vmovss      dword ptr [rdi], xmm0
    add         rdi, 4
    add         r8,  r11
    dec         r9
    jnz         ASMIE_L(gq4_m1_n1)

ASMIE_L(gq4_done):
    mov         rsp, [rsp + GQ4_LOC_OFF + 152]
    ASMIE_X64_EPILOGUE 6, 10, 1, 0
ASMIE_FUNC_END asmie_gemm_tiled_q4_0_q8_0_avx2

/* ----------------------------------------------------------------------------
 * Read-only 32-byte aligned constants
 * ---------------------------------------------------------------------------- */
ASMIE_SECTION_RODATA
ASMIE_ALIGN_32
ASMIE_L(gm_ones_i16):
    .word 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
ASMIE_L(gm_mask_0f):
    .fill 32, 1, 0x0F
ASMIE_L(gm_eight_u8):
    .fill 32, 1, 0x08

ASMIE_L(gf32_nmask_tbl):
    .long -1, -1, -1, -1, -1, -1, -1, -1
    .long -1, -1, -1, -1, -1, -1, -1, -1
    .long  0,  0,  0,  0,  0,  0,  0,  0
    .long  0,  0,  0,  0,  0,  0,  0,  0

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
