/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/riscv/riscv_dispatch.c - RISC-V RV64GC / RV32IM + RVV 1.0 Dispatcher
 */

#include "asmie/asmie_kernels.h"

#if ASMIE_ARCH_RISCV64 || ASMIE_ARCH_RISCV32

extern void asmie_spin_barrier_wait_rv(asmie_barrier_t *b, uint32_t n_threads);

#if defined(__riscv_vector)
extern void asmie_vec_dot_f32_rvv(float *out, const float *w, const float *x, size_t n);
extern void asmie_gemv_f32_rvv(float *y, const float *w, const float *x, size_t m, size_t k);
extern void asmie_vec_dot_q8_0_q8_0_rvv(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_vec_dot_q4_0_q8_0_rvv(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_q4_0_q8_0_rvv(float *y, const void *w, const void *x_q8,
                                     size_t m, size_t k);
extern void asmie_gemv_tq1_58_lut_rvv(float *y, const void *w_tiles, const void *lut,
                                      size_t m, size_t k);
extern void asmie_fused_gate_up_swiglu_tq1_58_rvv(float *out, const void *w_gate_tiles,
                                                  const void *w_up_tiles, const void *lut,
                                                  size_t m, size_t k);
extern void asmie_rmsnorm_f32_rvv(float *out, const float *x, const float *weight,
                                  size_t n, float eps);
extern void asmie_vec_add_f32_rvv(float *dst, const float *a, const float *b, size_t n);
#endif

void asmie_kernels_register_riscv(asmie_kops_t *kops, uint64_t isa_flags) {
    if (kops == NULL) {
        return;
    }

#if defined(__riscv_atomic)
    kops->spin_barrier_wait = asmie_spin_barrier_wait_rv;
#endif

#if defined(__riscv_vector)
    if ((isa_flags & ASMIE_ISA_RV_RVV_1_0) != UINT64_C(0)) {
        kops->vec_dot_f32                 = asmie_vec_dot_f32_rvv;
        kops->gemv_f32                    = asmie_gemv_f32_rvv;
        kops->vec_dot_q8_0_q8_0           = asmie_vec_dot_q8_0_q8_0_rvv;
        kops->vec_dot_q4_0_q8_0           = asmie_vec_dot_q4_0_q8_0_rvv;
        kops->gemv_q4_0_q8_0              = asmie_gemv_q4_0_q8_0_rvv;
        kops->gemv_tq1_58_lut             = asmie_gemv_tq1_58_lut_rvv;
        kops->fused_gate_up_swiglu_tq1_58 = asmie_fused_gate_up_swiglu_tq1_58_rvv;
        kops->rmsnorm_f32                 = asmie_rmsnorm_f32_rvv;
        kops->vec_add_f32                 = asmie_vec_add_f32_rvv;
        kops->backend_name                = ASMIE_ARCH_RISCV64 ? "riscv64-rvv1.0" : "riscv32-rvv1.0";
        kops->active_isa                  = isa_flags | ASMIE_ISA_PORTABLE | ASMIE_ISA_RV_RVV_1_0;
        return;
    }
#else
    ASMIE_UNUSED(isa_flags);
#endif

    kops->backend_name = ASMIE_ARCH_RISCV64 ? "riscv64-scalar" : "riscv32-scalar";
    kops->active_isa   = isa_flags | ASMIE_ISA_PORTABLE;
}

#else /* Non-RISC-V host stub */

void asmie_kernels_register_riscv(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}

#endif
