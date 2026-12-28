/*
 * ASMIE - Assembly Inference Engine
 * src/platform/platform_cpu.c - Runtime & Compile-Time CPU ISA Feature Probing
 *
 * Strictly freestanding ISO C99 compatible under -ffreestanding -DASMIE_FREESTANDING=1.
 * Supports x86_64 (CPUID + XGETBV), AArch64 (Linux getauxval / macOS sysctlbyname),
 * ARM Cortex-M (compile-time DSP/VFP/MVE), RISC-V (RVV 1.0), and WebAssembly SIMD128.
 */

#if !defined(ASMIE_FREESTANDING) || (ASMIE_FREESTANDING == 0)
#  if defined(__linux__) && !defined(_GNU_SOURCE)
#    define _GNU_SOURCE
#  endif
#  ifndef _DEFAULT_SOURCE
#    define _DEFAULT_SOURCE
#  endif
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#    define _DARWIN_C_SOURCE
#  endif
#endif

#include "asmie/asmie_platform.h"

#if !ASMIE_FREESTANDING
#  if ASMIE_OS_LINUX
#    include <sched.h>
#    include <stdio.h>
#    include <unistd.h>
#    if ASMIE_ARCH_AARCH64 || ASMIE_ARCH_ARM32 || ASMIE_ARCH_RISCV64 || ASMIE_ARCH_RISCV32
#      include <sys/auxv.h>
#    endif
#  elif ASMIE_OS_MACOS
#    include <sys/sysctl.h>
#    include <sys/types.h>
#    include <unistd.h>
#  elif ASMIE_OS_BSD
#    include <unistd.h>
#  elif ASMIE_OS_WINDOWS
#    ifndef WIN32_LEAN_AND_MEAN
#      define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    if ASMIE_ARCH_X86_64 && ASMIE_CC_MSVC
#      include <intrin.h>
#    endif
#  endif
#endif

/* ============================================================================
 * 1. Internal Freestanding Helpers
 * ============================================================================ */

static void asmie_str_copy(char *dst, size_t dst_cap, const char *src) {
    size_t i = 0U;
    if (dst == NULL || dst_cap == 0U) {
        return;
    }
    if (src != NULL) {
        while (i + 1U < dst_cap && src[i] != '\0') {
            dst[i] = src[i];
            i++;
        }
    }
    dst[i] = '\0';
}

/* ============================================================================
 * 2. Architecture-Specific ISA Probing
 * ============================================================================ */

#if ASMIE_ARCH_X86_64

#if ASMIE_USE_ASM
extern uint64_t asmie_x86_64_probe_isa_asm(void);
#else

static void asmie_x86_cpuid(uint32_t leaf, uint32_t subleaf,
                            uint32_t *eax, uint32_t *ebx,
                            uint32_t *ecx, uint32_t *edx) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    __asm__ __volatile__(
        "cpuid"
        : "=a"(*eax), "=b"(*ebx), "=c"(*ecx), "=d"(*edx)
        : "a"(leaf), "c"(subleaf)
    );
#elif ASMIE_CC_MSVC
    int regs[4];
    __cpuidex(regs, (int)leaf, (int)subleaf);
    *eax = (uint32_t)regs[0];
    *ebx = (uint32_t)regs[1];
    *ecx = (uint32_t)regs[2];
    *edx = (uint32_t)regs[3];
#else
    ASMIE_UNUSED(leaf);
    ASMIE_UNUSED(subleaf);
    *eax = 0U;
    *ebx = 0U;
    *ecx = 0U;
    *edx = 0U;
#endif
}

static uint64_t asmie_x86_xgetbv0(void) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    uint32_t lo = 0U, hi = 0U;
    __asm__ __volatile__(
        ".byte 0x0f, 0x01, 0xd0"
        : "=a"(lo), "=d"(hi)
        : "c"(0U)
    );
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#elif ASMIE_CC_MSVC
    return (uint64_t)_xgetbv(0);
#else
    return UINT64_C(0);
#endif
}

static uint64_t asmie_x86_64_probe_isa_c(void) {
    uint64_t flags = ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2;
    uint32_t max_leaf = 0U, ebx = 0U, ecx = 0U, edx = 0U;
    uint32_t eax1 = 0U, ebx1 = 0U, ecx1 = 0U, edx1 = 0U;
    int os_avx = 0;
    int os_avx512 = 0;

    asmie_x86_cpuid(0U, 0U, &max_leaf, &ebx, &ecx, &edx);
    if (max_leaf < 1U) {
        return flags;
    }

    asmie_x86_cpuid(1U, 0U, &eax1, &ebx1, &ecx1, &edx1);
    if ((edx1 & (UINT32_C(1) << 26)) != 0U) {
        flags |= ASMIE_ISA_X86_SSE2;
    }
    if ((ecx1 & (UINT32_C(1) << 9)) != 0U) {
        flags |= ASMIE_ISA_X86_SSSE3;
    }
    if ((ecx1 & (UINT32_C(1) << 19)) != 0U) {
        flags |= ASMIE_ISA_X86_SSE4_1;
    }

    /* Check OSXSAVE (ECX bit 27) and AVX (ECX bit 28) before invoking XGETBV */
    if ((ecx1 & (UINT32_C(1) << 27)) != 0U && (ecx1 & (UINT32_C(1) << 28)) != 0U) {
        uint64_t xcr0 = asmie_x86_xgetbv0();
        if ((xcr0 & UINT64_C(0x6)) == UINT64_C(0x6)) {
            os_avx = 1;
            flags |= ASMIE_ISA_X86_AVX;
            if ((ecx1 & (UINT32_C(1) << 12)) != 0U) {
                flags |= ASMIE_ISA_X86_FMA;
            }
            if ((ecx1 & (UINT32_C(1) << 29)) != 0U) {
                flags |= ASMIE_ISA_X86_F16C;
            }
        }
        /* XCR0 bits 5 (opmask), 6 (ZMM_Hi256), 7 (Hi16_ZMM) + bits 1,2 */
        if ((xcr0 & UINT64_C(0xE6)) == UINT64_C(0xE6)) {
            os_avx512 = 1;
        }
    }

    if (max_leaf >= 7U) {
        uint32_t eax7 = 0U, ebx7 = 0U, ecx7 = 0U, edx7 = 0U;
        uint32_t eax71 = 0U, ebx71 = 0U, ecx71 = 0U, edx71 = 0U;
        asmie_x86_cpuid(7U, 0U, &eax7, &ebx7, &ecx7, &edx7);
        if (os_avx && (ebx7 & (UINT32_C(1) << 5)) != 0U) {
            flags |= ASMIE_ISA_X86_AVX2;
        }
        if (eax7 >= 1U) {
            asmie_x86_cpuid(7U, 1U, &eax71, &ebx71, &ecx71, &edx71);
            if (os_avx && (eax71 & (UINT32_C(1) << 4)) != 0U) {
                flags |= ASMIE_ISA_X86_AVX_VNNI;
            }
        }
        if (os_avx512 && (ebx7 & (UINT32_C(1) << 16)) != 0U) {
            flags |= ASMIE_ISA_X86_AVX512F;
            if ((ebx7 & (UINT32_C(1) << 30)) != 0U) {
                flags |= ASMIE_ISA_X86_AVX512BW;
            }
            if ((ebx7 & (UINT32_C(1) << 31)) != 0U) {
                flags |= ASMIE_ISA_X86_AVX512VL;
            }
            if ((ecx7 & (UINT32_C(1) << 11)) != 0U) {
                flags |= ASMIE_ISA_X86_AVX512_VNNI;
            }
            if ((edx7 & (UINT32_C(1) << 23)) != 0U) {
                flags |= ASMIE_ISA_X86_AVX512_FP16;
            }
            if ((eax71 & (UINT32_C(1) << 5)) != 0U) {
                flags |= ASMIE_ISA_X86_AVX512_BF16;
            }
        }
        if ((edx7 & (UINT32_C(1) << 25)) != 0U) {
            uint64_t xcr0_amx = asmie_x86_xgetbv0();
            if ((xcr0_amx & UINT64_C(0x00060000)) == UINT64_C(0x00060000)) {
                flags |= ASMIE_ISA_X86_AMX_INT8;
            }
        }
    }

    return flags;
}
#endif /* ASMIE_USE_ASM */

#elif ASMIE_ARCH_AARCH64

#if ASMIE_OS_MACOS && !ASMIE_FREESTANDING
static int asmie_macos_sysctl_flag(const char *name) {
    int val = 0;
    size_t len = sizeof(val);
    if (sysctlbyname(name, &val, &len, NULL, 0U) == 0 && val != 0) {
        return 1;
    }
    return 0;
}
#endif

static uint64_t asmie_aarch64_probe_isa(void) {
    uint64_t flags = ASMIE_ISA_PORTABLE | ASMIE_ISA_ARM64_NEON;

#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
    {
#  ifndef AT_HWCAP
#    define AT_HWCAP 16
#  endif
#  ifndef AT_HWCAP2
#    define AT_HWCAP2 26
#  endif
        unsigned long hwcap  = getauxval(AT_HWCAP);
        unsigned long hwcap2 = getauxval(AT_HWCAP2);

        /* Linux arch/arm64/include/uapi/asm/hwcap.h bit positions */
        if ((hwcap & (1UL << 10)) != 0UL) { /* HWCAP_ASIMDHP */
            flags |= ASMIE_ISA_ARM64_FP16;
        }
        if ((hwcap & (1UL << 20)) != 0UL) { /* HWCAP_ASIMDDP */
            flags |= ASMIE_ISA_ARM64_DOTPROD;
        }
        if ((hwcap & (1UL << 22)) != 0UL) { /* HWCAP_SVE */
            flags |= ASMIE_ISA_ARM64_SVE;
            if ((hwcap2 & (1UL << 1)) != 0UL) { /* HWCAP2_SVE2 (requires SVE) */
                flags |= ASMIE_ISA_ARM64_SVE2;
            }
        }
        if ((hwcap2 & (1UL << 13)) != 0UL) { /* HWCAP2_I8MM */
            flags |= ASMIE_ISA_ARM64_I8MM;
        }
        if ((hwcap2 & (1UL << 14)) != 0UL) { /* HWCAP2_BF16 */
            flags |= ASMIE_ISA_ARM64_BF16;
        }
        if ((hwcap2 & (1UL << 23)) != 0UL) { /* HWCAP2_SME */
            flags |= ASMIE_ISA_ARM64_SME;
        }
    }
#elif ASMIE_OS_MACOS && !ASMIE_FREESTANDING
    if (asmie_macos_sysctl_flag("hw.optional.arm.FEAT_FP16") ||
        asmie_macos_sysctl_flag("hw.optional.neon_fp16")) {
        flags |= ASMIE_ISA_ARM64_FP16;
    }
    if (asmie_macos_sysctl_flag("hw.optional.arm.FEAT_DotProd")) {
        flags |= ASMIE_ISA_ARM64_DOTPROD;
    }
    if (asmie_macos_sysctl_flag("hw.optional.arm.FEAT_I8MM")) {
        flags |= ASMIE_ISA_ARM64_I8MM;
    }
    if (asmie_macos_sysctl_flag("hw.optional.arm.FEAT_BF16")) {
        flags |= ASMIE_ISA_ARM64_BF16;
    }
    if (asmie_macos_sysctl_flag("hw.optional.arm.FEAT_SME")) {
        flags |= ASMIE_ISA_ARM64_SME;
    }
#else
    /* Compile-time fallback for freestanding / bare-metal / other AArch64 */
#  ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
    flags |= ASMIE_ISA_ARM64_FP16;
#  endif
#  ifdef __ARM_FEATURE_DOTPROD
    flags |= ASMIE_ISA_ARM64_DOTPROD;
#  endif
#  ifdef __ARM_FEATURE_MATMUL_INT8
    flags |= ASMIE_ISA_ARM64_I8MM;
#  endif
#  ifdef __ARM_FEATURE_BF16
    flags |= ASMIE_ISA_ARM64_BF16;
#  endif
#  ifdef __ARM_FEATURE_SVE
    flags |= ASMIE_ISA_ARM64_SVE;
#  endif
#  ifdef __ARM_FEATURE_SVE2
    flags |= ASMIE_ISA_ARM64_SVE2;
#  endif
#endif

    return flags;
}

#elif ASMIE_ARCH_ARM32

static uint64_t asmie_arm32_probe_isa(void) {
    uint64_t flags = ASMIE_ISA_PORTABLE;
#ifdef __thumb__
    flags |= ASMIE_ISA_ARM_THUMB;
#endif
#if defined(__ARM_FEATURE_DSP) || defined(__ARM_FEATURE_SIMD32)
    flags |= ASMIE_ISA_ARM_DSP;
#endif
#if defined(__VFP_FP__) && !defined(__SOFTFP__)
    flags |= ASMIE_ISA_ARM_VFP_F32;
#endif
#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE > 0)
    flags |= ASMIE_ISA_ARM_MVE;
#endif
#ifdef __ARM_NEON
    flags |= ASMIE_ISA_ARM_NEON32;
#endif
#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
    {
#  ifndef AT_HWCAP
#    define AT_HWCAP 16
#  endif
        unsigned long hwcap = getauxval(AT_HWCAP);
        if ((hwcap & (1UL << 6)) != 0UL) { /* HWCAP_VFP */
            flags |= ASMIE_ISA_ARM_VFP_F32;
        }
        if ((hwcap & (1UL << 12)) != 0UL) { /* HWCAP_NEON */
            flags |= ASMIE_ISA_ARM_NEON32;
        }
    }
#endif
    return flags;
}

#elif ASMIE_ARCH_RISCV64 || ASMIE_ARCH_RISCV32

static uint64_t asmie_riscv_probe_isa(void) {
    uint64_t flags = ASMIE_ISA_PORTABLE;
#if defined(__riscv_mul) && defined(__riscv_atomic)
    flags |= ASMIE_ISA_RV_GC;
#endif
#ifdef __riscv_vector
    flags |= ASMIE_ISA_RV_RVV_1_0;
#endif
#ifdef __riscv_zfh
    flags |= ASMIE_ISA_RV_ZFH;
#endif
#ifdef __riscv_zvfh
    flags |= ASMIE_ISA_RV_ZVFH;
#endif
#ifdef __riscv_zbb
    flags |= ASMIE_ISA_RV_ZBB;
#endif
#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
    {
#  ifndef AT_HWCAP
#    define AT_HWCAP 16
#  endif
        unsigned long hwcap = getauxval(AT_HWCAP);
        if ((hwcap & (1UL << ('V' - 'A'))) != 0UL) {
            flags |= ASMIE_ISA_RV_RVV_1_0;
        }
        if ((hwcap & (1UL << ('C' - 'A'))) != 0UL &&
            (hwcap & (1UL << ('M' - 'A'))) != 0UL &&
            (hwcap & (1UL << ('A' - 'A'))) != 0UL) {
            flags |= ASMIE_ISA_RV_GC;
        }
    }
#endif
    return flags;
}

#elif ASMIE_ARCH_WASM32 || ASMIE_ARCH_WASM64

static uint64_t asmie_wasm_probe_isa(void) {
    uint64_t flags = ASMIE_ISA_PORTABLE;
#ifdef __wasm_simd128__
    flags |= ASMIE_ISA_WASM_SIMD128;
#endif
#ifdef __wasm_relaxed_simd__
    flags |= ASMIE_ISA_WASM_RELAXED;
#endif
    return flags;
}

#endif

/* ============================================================================
 * 3. Public CPU Detection API
 * ============================================================================ */

uint64_t asmie_cpu_detect_isa(void) {
#if ASMIE_ARCH_X86_64
#  if ASMIE_USE_ASM
    return asmie_x86_64_probe_isa_asm() | ASMIE_ISA_PORTABLE;
#  else
    return asmie_x86_64_probe_isa_c() | ASMIE_ISA_PORTABLE;
#  endif
#elif ASMIE_ARCH_AARCH64
    return asmie_aarch64_probe_isa();
#elif ASMIE_ARCH_ARM32
    return asmie_arm32_probe_isa();
#elif ASMIE_ARCH_RISCV64 || ASMIE_ARCH_RISCV32
    return asmie_riscv_probe_isa();
#elif ASMIE_ARCH_WASM32 || ASMIE_ARCH_WASM64
    return asmie_wasm_probe_isa();
#else
    return ASMIE_ISA_PORTABLE;
#endif
}

asmie_status_t asmie_cpu_check_isa(uint64_t requested_isa, uint64_t *missing_out) {
    uint64_t host_isa;
    uint64_t req;
    uint64_t missing;

    if (missing_out != NULL) {
        *missing_out = UINT64_C(0);
    }
    if (requested_isa == ASMIE_ISA_NONE || requested_isa == ASMIE_ISA_PORTABLE) {
        return ASMIE_OK;
    }
    host_isa = asmie_cpu_detect_isa() | ASMIE_ISA_PORTABLE;
    req      = requested_isa | ASMIE_ISA_PORTABLE;
    missing  = req & ~host_isa;
    if (missing != UINT64_C(0)) {
        if (missing_out != NULL) {
            *missing_out = missing;
        }
        return ASMIE_ERR_UNSUPPORTED;
    }
    return ASMIE_OK;
}

#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
static uint32_t asmie_linux_read_cache_size(const char *path) {
    FILE *fp = fopen(path, "r");
    unsigned long val = 0UL;
    char suffix = '\0';
    int n;

    if (fp == NULL) {
        return 0U;
    }
    n = fscanf(fp, "%lu%c", &val, &suffix);
    fclose(fp);
    if (n < 1) {
        return 0U;
    }
    if (n >= 2) {
        if (suffix == 'K' || suffix == 'k') {
            val *= 1024UL;
        } else if (suffix == 'M' || suffix == 'm') {
            val *= 1024UL * 1024UL;
        }
    }
    return (uint32_t)val;
}
#endif

static uint32_t asmie_detect_num_cores(void) {
#if !ASMIE_FREESTANDING
#  if ASMIE_OS_LINUX || ASMIE_OS_MACOS || ASMIE_OS_BSD
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n >= 1L) {
        return (uint32_t)n;
    }
#  elif ASMIE_OS_WINDOWS
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (si.dwNumberOfProcessors >= 1U) {
        return (uint32_t)si.dwNumberOfProcessors;
    }
#  endif
#endif
    return 1U;
}

void asmie_cpu_get_info(asmie_cpu_info_t *out) {
    uint64_t isa;
    const char *name = "portable-c99";

    if (out == NULL) {
        return;
    }

    isa = asmie_cpu_detect_isa();
    out->isa_flags       = isa;
    out->num_cores       = asmie_detect_num_cores();
    out->l1d_bytes       = 0U;
    out->l2_bytes        = 0U;
    out->l3_bytes        = 0U;
    out->cacheline_bytes = ASMIE_CACHELINE_SIZE;
    out->vlen_bytes      = 4U;

#if ASMIE_ARCH_X86_64
    out->l1d_bytes = 32768U;
    out->l2_bytes  = 262144U;
    if ((isa & (ASMIE_ISA_X86_AVX512F | ASMIE_ISA_X86_AVX512BW | ASMIE_ISA_X86_AVX512VL)) ==
        (ASMIE_ISA_X86_AVX512F | ASMIE_ISA_X86_AVX512BW | ASMIE_ISA_X86_AVX512VL)) {
        out->vlen_bytes = 64U;
        name = ((isa & ASMIE_ISA_X86_AVX512_VNNI) != 0U)
                   ? "x86_64-avx512-vnni"
                   : "x86_64-avx512";
    } else if ((isa & ASMIE_ISA_X86_AVX2) != 0U) {
        out->vlen_bytes = 32U;
        name = ((isa & ASMIE_ISA_X86_FMA) != 0U) ? "x86_64-avx2-fma" : "x86_64-avx2";
    } else if ((isa & ASMIE_ISA_X86_SSE2) != 0U) {
        out->vlen_bytes = 16U;
        name = "x86_64-sse2";
    }
#elif ASMIE_ARCH_AARCH64
    out->l1d_bytes  = 65536U;
    out->l2_bytes   = 524288U;
    out->vlen_bytes = 16U;
    if ((isa & (ASMIE_ISA_ARM64_SVE | ASMIE_ISA_ARM64_SVE2)) ==
        (ASMIE_ISA_ARM64_SVE | ASMIE_ISA_ARM64_SVE2)) {
        name = "aarch64-sve2";
    } else if ((isa & ASMIE_ISA_ARM64_I8MM) != 0U) {
        name = "aarch64-neon-i8mm";
    } else if ((isa & ASMIE_ISA_ARM64_DOTPROD) != 0U) {
        name = "aarch64-neon-dotprod";
    } else {
        name = "aarch64-neon";
    }
#elif ASMIE_ARCH_ARM_CORTEX_M
    out->cacheline_bytes = 32U;
    if ((isa & ASMIE_ISA_ARM_MVE) != 0U) {
        out->vlen_bytes = 16U;
        name = "cortex-m-mve";
    } else if ((isa & ASMIE_ISA_ARM_DSP) != 0U) {
        out->vlen_bytes = 4U;
        name = "cortex-m4-dsp";
    } else {
        out->vlen_bytes = 4U;
        name = "cortex-m0plus-thumb";
    }
#elif ASMIE_ARCH_ARM32
    out->l1d_bytes       = 32768U;
    out->cacheline_bytes = 64U;
    if ((isa & ASMIE_ISA_ARM_NEON32) != 0U) {
        out->vlen_bytes = 16U;
        name = "armv7-neon";
    } else if ((isa & ASMIE_ISA_ARM_DSP) != 0U) {
        out->vlen_bytes = 4U;
        name = "armv7-dsp";
    } else {
        out->vlen_bytes = 4U;
        name = "armv7-scalar";
    }
#elif ASMIE_ARCH_RISCV64 || ASMIE_ARCH_RISCV32
    if ((isa & ASMIE_ISA_RV_RVV_1_0) != 0U) {
        out->vlen_bytes = 16U;
        name = ASMIE_ARCH_RISCV64 ? "riscv64-rvv1.0" : "riscv32-rvv1.0";
    } else {
        out->vlen_bytes = 4U;
        name = ASMIE_ARCH_RISCV64 ? "riscv64-scalar" : "riscv32-scalar";
    }
#elif ASMIE_ARCH_WASM32 || ASMIE_ARCH_WASM64
    if ((isa & ASMIE_ISA_WASM_SIMD128) != 0U) {
        out->vlen_bytes = 16U;
        name = "wasm-simd128";
    } else {
        out->vlen_bytes = 4U;
        name = "wasm-scalar";
    }
#endif

#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
    {
        uint32_t c;
        c = asmie_linux_read_cache_size("/sys/devices/system/cpu/cpu0/cache/index0/size");
        if (c != 0U) {
            out->l1d_bytes = c;
        }
        c = asmie_linux_read_cache_size("/sys/devices/system/cpu/cpu0/cache/index2/size");
        if (c != 0U) {
            out->l2_bytes = c;
        }
        c = asmie_linux_read_cache_size("/sys/devices/system/cpu/cpu0/cache/index3/size");
        if (c != 0U) {
            out->l3_bytes = c;
        }
    }
#endif

    asmie_str_copy(out->arch_name, sizeof(out->arch_name), name);
}

const char *asmie_isa_name(uint64_t isa_bit) {
    switch (isa_bit) {
        case ASMIE_ISA_NONE:            return "none";
        case ASMIE_ISA_PORTABLE:        return "portable";
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_ISA_X86_SSE2:        return "x86-sse2";
        case ASMIE_ISA_X86_SSSE3:       return "x86-ssse3";
        case ASMIE_ISA_X86_SSE4_1:      return "x86-sse4.1";
        case ASMIE_ISA_X86_AVX:         return "x86-avx";
        case ASMIE_ISA_X86_F16C:        return "x86-f16c";
        case ASMIE_ISA_X86_FMA:         return "x86-fma";
        case ASMIE_ISA_X86_AVX2:        return "x86-avx2";
        case ASMIE_ISA_X86_AVX512F:     return "x86-avx512f";
        case ASMIE_ISA_X86_AVX512BW:    return "x86-avx512bw";
        case ASMIE_ISA_X86_AVX512VL:    return "x86-avx512vl";
        case ASMIE_ISA_X86_AVX512_VNNI: return "x86-avx512-vnni";
        case ASMIE_ISA_X86_AVX512_BF16: return "x86-avx512-bf16";
        case ASMIE_ISA_X86_AVX512_FP16: return "x86-avx512-fp16";
        case ASMIE_ISA_X86_AMX_INT8:    return "x86-amx-int8";
        case ASMIE_ISA_X86_AVX_VNNI:    return "x86-avx-vnni";
        case ASMIE_ISA_ARM64_NEON:      return "arm64-neon";
        case ASMIE_ISA_ARM64_FP16:      return "arm64-fp16";
        case ASMIE_ISA_ARM64_DOTPROD:   return "arm64-dotprod";
        case ASMIE_ISA_ARM64_I8MM:      return "arm64-i8mm";
        case ASMIE_ISA_ARM64_BF16:      return "arm64-bf16";
        case ASMIE_ISA_ARM64_SVE:       return "arm64-sve";
        case ASMIE_ISA_ARM64_SVE2:      return "arm64-sve2";
        case ASMIE_ISA_ARM64_SME:       return "arm64-sme";
#endif
        case ASMIE_ISA_ARM_THUMB:       return "arm-thumb";
        case ASMIE_ISA_ARM_DSP:         return "arm-dsp";
        case ASMIE_ISA_ARM_VFP_F32:     return "arm-vfp-f32";
        case ASMIE_ISA_ARM_MVE:         return "arm-mve";
        case ASMIE_ISA_ARM_NEON32:      return "arm-neon32";
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_ISA_RV_GC:           return "rv-gc";
        case ASMIE_ISA_RV_RVV_1_0:      return "rv-rvv1.0";
        case ASMIE_ISA_RV_ZFH:          return "rv-zfh";
        case ASMIE_ISA_RV_ZVFH:         return "rv-zvfh";
        case ASMIE_ISA_RV_ZBB:          return "rv-zbb";
        case ASMIE_ISA_WASM_SIMD128:    return "wasm-simd128";
        case ASMIE_ISA_WASM_RELAXED:    return "wasm-relaxed-simd";
#endif
        default:                        return "unknown";
    }
}

#if !ASMIE_ARCH_ARM_CORTEX_M

#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
static int asmie_linux_read_int(const char *path, int *out_val) {
    FILE *fp = fopen(path, "r");
    int v = 0;
    if (fp == NULL) {
        return 0;
    }
    if (fscanf(fp, "%d", &v) != 1) {
        fclose(fp);
        return 0;
    }
    fclose(fp);
    *out_val = v;
    return 1;
}

static int asmie_linux_parse_cpulist(const char *path, uint8_t *bitmap, size_t max_cpus) {
    FILE *fp = fopen(path, "r");
    char buf[512];
    const char *p;
    int any = 0;

    if (fp == NULL) {
        return 0;
    }
    if (fgets(buf, (int)sizeof(buf), fp) == NULL) {
        fclose(fp);
        return 0;
    }
    fclose(fp);

    p = buf;
    while (*p != '\0') {
        unsigned long a = 0UL;
        unsigned long b = 0UL;
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n' || *p == '\r') {
            p++;
        }
        if (*p < '0' || *p > '9') {
            break;
        }
        while (*p >= '0' && *p <= '9') {
            a = a * 10UL + (unsigned long)(*p - '0');
            p++;
        }
        b = a;
        if (*p == '-') {
            p++;
            b = 0UL;
            while (*p >= '0' && *p <= '9') {
                b = b * 10UL + (unsigned long)(*p - '0');
                p++;
            }
        }
        if (b >= a) {
            unsigned long c;
            for (c = a; c <= b && c < (unsigned long)max_cpus; c++) {
                bitmap[c] = 1U;
                any = 1;
            }
        }
    }
    return any;
}
#endif /* ASMIE_OS_LINUX && !ASMIE_FREESTANDING */

/* Physical P-core detection respecting OS affinity masks (0 B impact on Cortex-M). */
uint32_t asmie_cpu_physical_cores(void);
uint32_t asmie_cpu_physical_cores(void) {
#if ASMIE_FREESTANDING
    return 1U;
#elif ASMIE_OS_LINUX
    cpu_set_t aff;
    int have_aff = 0;
    uint8_t is_pcore[1024];
    int have_pcore = 0;
    struct {
        int     pkg;
        int     core;
        uint8_t pcore;
    } seen[512];
    uint32_t n_seen = 0U;
    uint32_t n_pcore_seen = 0U;
    uint32_t n_allowed = 0U;
    uint32_t limit = (uint32_t)CPU_SETSIZE;
    uint32_t c;

    if (limit > 1024U) {
        limit = 1024U;
    }
    CPU_ZERO(&aff);
    if (sched_getaffinity(0, sizeof(aff), &aff) == 0) {
        have_aff = 1;
    }

    for (c = 0U; c < 1024U; c++) {
        is_pcore[c] = 0U;
    }
    /* Intel hybrid P-core PMU export (/sys/devices/cpu_core/cpus -> CPUID 0x1A CoreType 0x40) */
    have_pcore = asmie_linux_parse_cpulist("/sys/devices/cpu_core/cpus", is_pcore, 1024U);

    if (!have_aff) {
        uint32_t onln = asmie_detect_num_cores();
        if (onln < limit) {
            limit = onln;
        }
    }

    for (c = 0U; c < limit; c++) {
        char path[96];
        int pkg = 0;
        int core = -1;
        int dup = 0;
        uint32_t k;

        if (have_aff && !CPU_ISSET((int)c, &aff)) {
            continue;
        }
        n_allowed++;

        (void)snprintf(path, sizeof(path),
                       "/sys/devices/system/cpu/cpu%u/topology/core_id", c);
        if (!asmie_linux_read_int(path, &core)) {
            continue;
        }
        (void)snprintf(path, sizeof(path),
                       "/sys/devices/system/cpu/cpu%u/topology/physical_package_id", c);
        (void)asmie_linux_read_int(path, &pkg);

        for (k = 0U; k < n_seen; k++) {
            if (seen[k].pkg == pkg && seen[k].core == core) {
                if (have_pcore && is_pcore[c] && !seen[k].pcore) {
                    seen[k].pcore = 1U;
                    n_pcore_seen++;
                }
                dup = 1;
                break;
            }
        }
        if (!dup && n_seen < 512U) {
            seen[n_seen].pkg   = pkg;
            seen[n_seen].core  = core;
            seen[n_seen].pcore = (have_pcore && is_pcore[c]) ? 1U : 0U;
            if (seen[n_seen].pcore) {
                n_pcore_seen++;
            }
            n_seen++;
        }
    }

    if (have_pcore && n_pcore_seen > 0U) {
        return n_pcore_seen;
    }
    if (n_seen > 0U) {
        return n_seen;
    }
    if (n_allowed > 0U) {
        return n_allowed;
    }
    return asmie_detect_num_cores();
#elif ASMIE_OS_MACOS
    int val = 0;
    size_t len = sizeof(val);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &val, &len, NULL, 0U) == 0 && val >= 1) {
        return (uint32_t)val;
    }
    len = sizeof(val);
    if (sysctlbyname("hw.physicalcpu", &val, &len, NULL, 0U) == 0 && val >= 1) {
        return (uint32_t)val;
    }
    return asmie_detect_num_cores();
#elif ASMIE_OS_WINDOWS
    DWORD len = 0;
    (void)GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    if (len > 0) {
        BYTE *buf = (BYTE *)HeapAlloc(GetProcessHeap(), 0, len);
        if (buf != NULL) {
            if (GetLogicalProcessorInformationEx(
                    RelationProcessorCore,
                    (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf, &len)) {
                BYTE *cur = buf;
                BYTE *end = buf + len;
                BYTE max_eff = 0;
                uint32_t total_cores = 0U;
                uint32_t p_cores = 0U;
                while (cur < end) {
                    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info =
                        (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)cur;
                    if (info->Size == 0) {
                        break;
                    }
                    if (info->Relationship == RelationProcessorCore) {
                        if (info->Processor.EfficiencyClass > max_eff) {
                            max_eff = info->Processor.EfficiencyClass;
                        }
                        total_cores++;
                    }
                    cur += info->Size;
                }
                cur = buf;
                while (cur < end) {
                    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info =
                        (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)cur;
                    if (info->Size == 0) {
                        break;
                    }
                    if (info->Relationship == RelationProcessorCore &&
                        info->Processor.EfficiencyClass == max_eff) {
                        p_cores++;
                    }
                    cur += info->Size;
                }
                HeapFree(GetProcessHeap(), 0, buf);
                if (p_cores > 0U) {
                    return p_cores;
                }
                if (total_cores > 0U) {
                    return total_cores;
                }
            } else {
                HeapFree(GetProcessHeap(), 0, buf);
            }
        }
    }
    return asmie_detect_num_cores();
#else
    return asmie_detect_num_cores();
#endif
}
#endif
