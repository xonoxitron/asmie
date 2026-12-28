/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_cpuid.S
 *
 * Pure x86-64 assembly runtime ISA capability prober:
 *   uint64_t asmie_x86_64_probe_isa_asm(void);
 *
 * Queries CPUID leaves 0, 1, 7 (subleaves 0 & 1) and XGETBV (XCR0) to verify
 * both hardware ISA support AND OS XSAVE state management (XMM/YMM/ZMM/AMX)
 * before advertising AVX, AVX2, FMA, F16C, AVX-512, or AMX bits.
 *
 * Safe on any x86-64 CPU since 2003 (uses zero SSE/AVX instructions).
 * Strict SysV AMD64 & Microsoft Win64 ABI compliance.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* Synchronized with include/asmie/asmie_platform.h */
#define BIT_PORTABLE        0
#define BIT_X86_SSE2        1
#define BIT_X86_SSSE3       2
#define BIT_X86_SSE4_1      3
#define BIT_X86_AVX         4
#define BIT_X86_F16C        5
#define BIT_X86_FMA         6
#define BIT_X86_AVX2        7
#define BIT_X86_AVX512F     8
#define BIT_X86_AVX512BW    9
#define BIT_X86_AVX512VL    10
#define BIT_X86_AVX512_VNNI 11
#define BIT_X86_AVX512_BF16 12
#define BIT_X86_AVX512_FP16 13
#define BIT_X86_AMX_INT8    14
#define BIT_X86_AVX_VNNI    15

/* uint64_t asmie_x86_64_probe_isa_asm(void) */
ASMIE_FUNC_HIDDEN asmie_x86_64_probe_isa_asm
    /* Save rbx (clobbered by cpuid); use_avx=0 so safe on SSE2-only CPUs. */
    ASMIE_X64_PROLOGUE 1, 1, 0, 0, 0

    mov         r8d, (1 << BIT_PORTABLE)    /* r8 = accumulated ASMIE_ISA_* mask */

    /* Leaf 0: max standard CPUID leaf */
    xor         eax, eax
    xor         ecx, ecx
    cpuid
    mov         r9d, eax                    /* r9d = max_leaf */
    cmp         r9d, 1
    jb          ASMIE_L(cpuid_done)

    /* Leaf 1: SSE2, SSSE3, SSE4.1, OSXSAVE, AVX, FMA, F16C */
    mov         eax, 1
    xor         ecx, ecx
    cpuid
    mov         r10d, ecx                   /* r10d = leaf1.ecx */
    mov         r11d, edx                   /* r11d = leaf1.edx */

    /* EDX bit 26: SSE2 */
    bt          r11d, 26
    jnc         ASMIE_L(chk_ssse3)
    or          r8d, (1 << BIT_X86_SSE2)

ASMIE_L(chk_ssse3):
    /* ECX bit 9: SSSE3 */
    bt          r10d, 9
    jnc         ASMIE_L(chk_sse41)
    or          r8d, (1 << BIT_X86_SSSE3)

ASMIE_L(chk_sse41):
    /* ECX bit 19: SSE4.1 */
    bt          r10d, 19
    jnc         ASMIE_L(chk_osxsave)
    or          r8d, (1 << BIT_X86_SSE4_1)

ASMIE_L(chk_osxsave):
    /* Require BOTH OSXSAVE (ECX bit 27) AND AVX (ECX bit 28) before xgetbv */
    mov         eax, r10d
    and         eax, ((1 << 27) | (1 << 28))
    cmp         eax, ((1 << 27) | (1 << 28))
    jne         ASMIE_L(cpuid_done)

    /* XGETBV(XCR0): verify OS preserves XMM (bit 1) + YMM (bit 2) */
    xor         ecx, ecx
    xgetbv                                  /* edx:eax = XCR0 */
    mov         esi, eax                    /* esi = XCR0 low 32 bits */
    and         eax, 0x06
    cmp         eax, 0x06
    jne         ASMIE_L(cpuid_done)

    /* OS supports YMM state -> advertise AVX */
    or          r8d, (1 << BIT_X86_AVX)

    /* Leaf 1 ECX bit 29: F16C */
    bt          r10d, 29
    jnc         ASMIE_L(chk_fma)
    or          r8d, (1 << BIT_X86_F16C)

ASMIE_L(chk_fma):
    /* Leaf 1 ECX bit 12: FMA */
    bt          r10d, 12
    jnc         ASMIE_L(chk_leaf7)
    or          r8d, (1 << BIT_X86_FMA)

ASMIE_L(chk_leaf7):
    cmp         r9d, 7
    jb          ASMIE_L(cpuid_done)

    /* Leaf 7, subleaf 0: AVX2, AVX-512F/BW/VL/VNNI/FP16, AMX-INT8 */
    mov         eax, 7
    xor         ecx, ecx
    cpuid
    mov         edi, eax                    /* edi = max subleaf of leaf 7 */
    mov         r9d, ebx                    /* r9d = leaf7_0.ebx */
    mov         r10d, ecx                   /* r10d = leaf7_0.ecx */
    mov         r11d, edx                   /* r11d = leaf7_0.edx */

    /* EBX bit 5: AVX2 */
    bt          r9d, 5
    jnc         ASMIE_L(chk_leaf7_1_pre)
    or          r8d, (1 << BIT_X86_AVX2)

ASMIE_L(chk_leaf7_1_pre):
    /* Leaf 7, subleaf 1: AVX-VNNI (EAX bit 4, requires OS AVX only) & AVX-512 BF16 (EAX bit 5) */
    cmp         edi, 1
    jb          ASMIE_L(no_leaf7_1)
    mov         eax, 7
    mov         ecx, 1
    cpuid
    mov         edi, eax                    /* edi = leaf7_1.eax */
    bt          edi, 4
    jnc         ASMIE_L(chk_zmm_os)
    or          r8d, (1 << BIT_X86_AVX_VNNI)
    jmp         ASMIE_L(chk_zmm_os)

ASMIE_L(no_leaf7_1):
    xor         edi, edi

ASMIE_L(chk_zmm_os):
    /* Verify OS XCR0 enables opmask (5), ZMM_Hi256 (6), Hi16_ZMM (7) + XMM/YMM (1,2) */
    mov         eax, esi
    and         eax, 0xE6
    cmp         eax, 0xE6
    jne         ASMIE_L(chk_amx)

    /* EBX bit 16: AVX-512F */
    bt          r9d, 16
    jnc         ASMIE_L(chk_amx)
    or          r8d, (1 << BIT_X86_AVX512F)

    /* EBX bit 30: AVX-512BW */
    bt          r9d, 30
    jnc         ASMIE_L(chk_avx512vl)
    or          r8d, (1 << BIT_X86_AVX512BW)

ASMIE_L(chk_avx512vl):
    /* EBX bit 31: AVX-512VL */
    bt          r9d, 31
    jnc         ASMIE_L(chk_avx512vnni)
    or          r8d, (1 << BIT_X86_AVX512VL)

ASMIE_L(chk_avx512vnni):
    /* ECX bit 11: AVX-512 VNNI */
    bt          r10d, 11
    jnc         ASMIE_L(chk_avx512fp16)
    or          r8d, (1 << BIT_X86_AVX512_VNNI)

ASMIE_L(chk_avx512fp16):
    /* EDX bit 23: AVX-512 FP16 */
    bt          r11d, 23
    jnc         ASMIE_L(chk_avx512bf16)
    or          r8d, (1 << BIT_X86_AVX512_FP16)

ASMIE_L(chk_avx512bf16):
    /* Leaf 7, subleaf 1 EAX bit 5: AVX-512 BF16 (already fetched in edi) */
    bt          edi, 5
    jnc         ASMIE_L(chk_amx)
    or          r8d, (1 << BIT_X86_AVX512_BF16)

ASMIE_L(chk_amx):
    /* AMX-INT8 requires leaf7_0 EDX bit 25 AND OS XCR0 XTILE bits (17,18) */
    mov         eax, esi
    and         eax, 0x00060000
    cmp         eax, 0x00060000
    jne         ASMIE_L(cpuid_done)
    bt          r11d, 25
    jnc         ASMIE_L(cpuid_done)
    or          r8d, (1 << BIT_X86_AMX_INT8)

ASMIE_L(cpuid_done):
    mov         eax, r8d                    /* zero-extends to 64-bit rax */
    ASMIE_X64_EPILOGUE 1, 0, 0, 0
ASMIE_FUNC_END asmie_x86_64_probe_isa_asm

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
