/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/common/kernel_dispatch.c - Universal Runtime ISA Kernel Dispatcher
 *
 * Always seeds every slot in `asmie_kops_t` with the freestanding ISO C99
 * reference kernels first so NO slot can ever be NULL, then overlays the
 * compiled architecture's hand-written assembly microkernels when ASMIE_USE_ASM=1.
 */

#include "asmie/asmie_kernels.h"

void asmie_kernels_init(asmie_kops_t *kops, uint64_t isa_override) {
    uint64_t isa;

    if (kops == NULL) {
        return;
    }

    /* Guarantee every function pointer in kops is populated and non-NULL */
    asmie_kernels_init_portable(kops);

    if (isa_override == ASMIE_ISA_PORTABLE) {
        return;
    }

    isa = (isa_override != UINT64_C(0))
              ? (isa_override | ASMIE_ISA_PORTABLE)
              : asmie_cpu_detect_isa();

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
    ASMIE_UNUSED(isa);
#  endif
#else
    ASMIE_UNUSED(isa);
#endif
}
