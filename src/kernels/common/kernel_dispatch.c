/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/common/kernel_dispatch.c - Universal Runtime ISA Kernel Dispatcher
 *
 * Always seeds every slot in `asmie_kops_t` with the freestanding ISO C99
 * reference kernels first so NO slot can ever be NULL, then overlays the
 * compiled architecture's hand-written assembly microkernels when ASMIE_USE_ASM=1.
 */

#include "asmie/asmie_kernels.h"

static void asmie_kernels_apply_arch(asmie_kops_t *kops, uint64_t isa) {
#if ASMIE_USE_ASM
#  if ASMIE_ARCH_X86_64
    asmie_kernels_register_x86_64(kops, isa);
#  elif ASMIE_ARCH_AARCH64
    asmie_kernels_register_aarch64(kops, isa);
#  elif ASMIE_ARCH_ARM_CORTEX_M || ASMIE_ARCH_ARM32
    asmie_kernels_register_arm_mcu(kops, isa);
#  elif ASMIE_ARCH_RISCV64 || ASMIE_ARCH_RISCV32
    asmie_kernels_register_riscv(kops, isa);
#  elif ASMIE_ARCH_WASM32 || ASMIE_ARCH_WASM64
    asmie_kernels_register_wasm(kops, isa);
#  else
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa);
#  endif
#else
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa);
#endif
}

asmie_status_t asmie_kernels_init_checked(asmie_kops_t *kops,
                                          uint64_t isa_override,
                                          uint64_t *missing_out) {
    uint64_t host_isa;
    uint64_t isa;

    if (missing_out != NULL) {
        *missing_out = UINT64_C(0);
    }
    if (kops == NULL) {
        return ASMIE_ERR_INVALID_ARG;
    }

    /* Guarantee every function pointer in kops is populated and non-NULL */
    asmie_kernels_init_portable(kops);

    if (isa_override == ASMIE_ISA_PORTABLE) {
        return ASMIE_OK;
    }

    host_isa = asmie_cpu_detect_isa() | ASMIE_ISA_PORTABLE;
    if (isa_override != ASMIE_ISA_NONE) {
        uint64_t missing = (isa_override | ASMIE_ISA_PORTABLE) & ~host_isa;
        if (missing != UINT64_C(0)) {
            if (missing_out != NULL) {
                *missing_out = missing;
            }
            return ASMIE_ERR_UNSUPPORTED;
        }
        isa = isa_override | ASMIE_ISA_PORTABLE;
    } else {
        isa = host_isa;
    }

    asmie_kernels_apply_arch(kops, isa);
    return ASMIE_OK;
}

void asmie_kernels_init(asmie_kops_t *kops, uint64_t isa_override) {
    uint64_t host_isa;
    uint64_t isa;

    if (kops == NULL) {
        return;
    }

    /* Guarantee every function pointer in kops is populated and non-NULL */
    asmie_kernels_init_portable(kops);

    if (isa_override == ASMIE_ISA_PORTABLE) {
        return;
    }

    host_isa = asmie_cpu_detect_isa() | ASMIE_ISA_PORTABLE;
    /* Intersect isa_override with host_isa so unsupported overrides can never SIGILL */
    isa = (isa_override != ASMIE_ISA_NONE)
              ? ((isa_override & host_isa) | ASMIE_ISA_PORTABLE)
              : host_isa;

    if (isa == ASMIE_ISA_PORTABLE) {
        return;
    }
    asmie_kernels_apply_arch(kops, isa);
}

#if ASMIE_OS_WINDOWS
/* Ensure 100% 1:1 pkg/libasmie.def DLL export linkage on both MSVC (ASM=OFF) and MinGW (ASM=ON). */
#  if !ASMIE_USE_ASM || !ASMIE_ARCH_X86_64
void asmie_kernels_register_x86_64(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}
#  endif
#  if !ASMIE_USE_ASM || !ASMIE_ARCH_AARCH64
void asmie_kernels_register_aarch64(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}
#  endif
#  if !ASMIE_USE_ASM || !(ASMIE_ARCH_ARM_CORTEX_M || ASMIE_ARCH_ARM32)
void asmie_kernels_register_arm_mcu(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}
#  endif
#  if !ASMIE_USE_ASM || !(ASMIE_ARCH_RISCV64 || ASMIE_ARCH_RISCV32)
void asmie_kernels_register_riscv(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}
#  endif
#  if !ASMIE_USE_ASM || !(ASMIE_ARCH_WASM32 || ASMIE_ARCH_WASM64)
void asmie_kernels_register_wasm(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}
#  endif
#endif
