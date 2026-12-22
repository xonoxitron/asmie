/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/arm_mcu/arm_mcu_dispatch.c
 *
 * ARM32 & Bare-Metal ARM Cortex-M kernel registration:
 *   - ARMv7-A Linux (NEON + VFPv3/4 + DSP, hosted multi-core):
 *       Thumb-2 DSP + VFP kernels + real ldrex/strex/wfe/sev spin barrier.
 *   - Cortex-M4 / M4F / M7 / M33 (__ARM_FEATURE_DSP, bare-metal MCU):
 *       Thumb-2 DSP (smlad / sxtb16) + zero-multiply TQ1_58 LUT + optional
 *       FPv4-SP VFP kernels + 2-byte single-core NOP barrier.
 *   - Cortex-M0 / M0+ (!__ARM_FEATURE_DSP):
 *       Ultra-tiny pure ARMv6-M Thumb-1 zero-multiply TQ1_58 LUT + compact
 *       Q8_0 / Q4_0 dot kernels + 2-byte single-core NOP barrier.
 *
 * Strictly freestanding ISO C99 (-Wall -Wextra -Werror -pedantic -Os).
 * ============================================================================ */

#include "asmie/asmie_kernels.h"

#if defined(__arm__) || defined(__thumb__) || defined(_M_ARM)

#if defined(__ARM_FEATURE_DSP)

extern void asmie_vec_dot_q8_0_q8_0_m4(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_q8_0_q8_0_m4(float *y, const void *w, const void *x_q8, size_t m, size_t k);
extern void asmie_vec_dot_q4_0_q8_0_m4(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_gemv_q4_0_q8_0_m4(float *y, const void *w, const void *x_q8, size_t m, size_t k);
extern void asmie_vec_dot_tq1_58_lut_m4(float *out, const void *w_row, const void *lut, size_t n);
extern void asmie_gemv_tq1_58_lut_m4(float *y, const void *w_tiles, const void *lut, size_t m, size_t k);
extern void asmie_vec_dot_f32_m4(float *out, const float *w, const float *x, size_t n);
extern void asmie_gemv_f32_m4(float *y, const float *w, const float *x, size_t m, size_t k);
extern void asmie_vec_add_f32_m4(float *dst, const float *a, const float *b, size_t n);
extern void asmie_rmsnorm_f32_m4(float *out, const float *x, const float *weight,
                                 size_t n, float eps);
#if ASMIE_MCU || ASMIE_NO_THREADS
extern void asmie_arm_mcu_spin_barrier_wait_m4(asmie_barrier_t *b, uint32_t n_threads);
#else
extern void asmie_armv7_spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads);
#endif

#else /* ARMv6-M Cortex-M0 / M0+ pure Thumb-1 */

extern void asmie_vec_dot_tq1_58_lut_m0(float *out, const void *w_row, const void *lut, size_t n);
extern void asmie_gemv_tq1_58_lut_m0(float *y, const void *w_tiles, const void *lut, size_t m, size_t k);
extern void asmie_vec_dot_q8_0_q8_0_m0(float *out, const void *w, const void *x_q8, size_t n);
extern void asmie_vec_dot_q4_0_q8_0_m0(float *out, const void *w, const void *x_q8, size_t n);
#if ASMIE_MCU || ASMIE_NO_THREADS
extern void asmie_arm_mcu_spin_barrier_wait_m0(asmie_barrier_t *b, uint32_t n_threads);
#endif

#endif /* __ARM_FEATURE_DSP */

void asmie_kernels_register_arm_mcu(asmie_kops_t *kops, uint64_t isa_flags) {
    if (kops == NULL) {
        return;
    }
    ASMIE_UNUSED(isa_flags);

#if defined(__ARM_FEATURE_DSP)
    kops->vec_dot_q8_0_q8_0  = asmie_vec_dot_q8_0_q8_0_m4;
    kops->gemv_q8_0_q8_0     = asmie_gemv_q8_0_q8_0_m4;
    kops->vec_dot_q4_0_q8_0  = asmie_vec_dot_q4_0_q8_0_m4;
    kops->gemv_q4_0_q8_0     = asmie_gemv_q4_0_q8_0_m4;
    kops->vec_dot_tq1_58_lut = asmie_vec_dot_tq1_58_lut_m4;
    kops->gemv_tq1_58_lut    = asmie_gemv_tq1_58_lut_m4;
    kops->vec_dot_f32        = asmie_vec_dot_f32_m4;
    kops->gemv_f32           = asmie_gemv_f32_m4;
    kops->vec_add_f32        = asmie_vec_add_f32_m4;
    kops->rmsnorm_f32        = asmie_rmsnorm_f32_m4;

#  if ASMIE_MCU || ASMIE_NO_THREADS
    kops->spin_barrier_wait  = asmie_arm_mcu_spin_barrier_wait_m4;
#  elif !defined(__SANITIZE_THREAD__)
    kops->spin_barrier_wait  = asmie_armv7_spin_barrier_wait;
#  endif

#  if defined(__ARM_NEON) && !ASMIE_MCU
    kops->backend_name = "armv7a-neon-dsp";
    kops->active_isa   = ASMIE_ISA_ARM_THUMB | ASMIE_ISA_ARM_DSP |
                         ASMIE_ISA_ARM_VFP_F32 | ASMIE_ISA_ARM_NEON32;
#  elif defined(__VFP_FP__) && !defined(__SOFTFP__)
    kops->backend_name = "arm-cortex-m4f-dsp";
    kops->active_isa   = ASMIE_ISA_ARM_THUMB | ASMIE_ISA_ARM_DSP | ASMIE_ISA_ARM_VFP_F32;
#  else
    kops->backend_name = "arm-cortex-m4-dsp";
    kops->active_isa   = ASMIE_ISA_ARM_THUMB | ASMIE_ISA_ARM_DSP;
#  endif

#else /* Pure ARMv6-M Cortex-M0 / M0+ Thumb-1 */
    kops->vec_dot_tq1_58_lut = asmie_vec_dot_tq1_58_lut_m0;
    kops->gemv_tq1_58_lut    = asmie_gemv_tq1_58_lut_m0;
    kops->vec_dot_q8_0_q8_0  = asmie_vec_dot_q8_0_q8_0_m0;
    kops->vec_dot_q4_0_q8_0  = asmie_vec_dot_q4_0_q8_0_m0;
#  if ASMIE_MCU || ASMIE_NO_THREADS
    kops->spin_barrier_wait  = asmie_arm_mcu_spin_barrier_wait_m0;
#  endif
    kops->backend_name       = "arm-cortex-m0plus-thumb1";
    kops->active_isa         = ASMIE_ISA_ARM_THUMB;
#endif
}

#else

void asmie_kernels_register_arm_mcu(asmie_kops_t *kops, uint64_t isa_flags) {
    ASMIE_UNUSED(kops);
    ASMIE_UNUSED(isa_flags);
}

#endif /* __arm__ || __thumb__ || _M_ARM */
