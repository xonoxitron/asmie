/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/aarch64/aarch64_barrier.S
 *
 * Low-power cacheline-isolated spinning barrier for AArch64 (AAPCS64).
 * Uses ARMv8.0 LL/SC (ldaxr/stlxr) + sevl/wfe/sev event signaling.
 * Strictly avoids x18 for Apple Silicon / Windows ARM64 compatibility.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if defined(__aarch64__) || defined(_M_ARM64)

ASMIE_FILE_HEADER

/*
 * void asmie_aarch64_spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads)
 *   x0 : b (count at +0, gen at +64 — isolated cachelines)
 *   w1 : n_threads
 */
ASMIE_FUNC_HIDDEN asmie_aarch64_spin_barrier_wait
    cbz     x0, ASMIE_L(a64_bar_done)
    cmp     w1, #1
    b.ls    ASMIE_L(a64_bar_done)

    add     x2, x0, #ASMIE_OFF_BARRIER_GEN
    ldar    w3, [x2]                        /* Acquire old generation BEFORE arrival */

ASMIE_ALIGN_LOOP
ASMIE_L(a64_bar_retry):
    ldaxr   w4, [x0]                        /* Load-acquire exclusive count */
    add     w5, w4, #1
    stlxr   w6, w5, [x0]                    /* Store-release exclusive count + 1 */
    cbnz    w6, ASMIE_L(a64_bar_retry)

    cmp     w5, w1
    b.eq    ASMIE_L(a64_bar_last)

    sevl                                    /* Prime local event register for 1st pass */
ASMIE_ALIGN_LOOP
ASMIE_L(a64_bar_spin):
    wfe                                     /* Sleep until monitor clear or sev */
    ldaxr   w4, [x2]                        /* Arm global monitor on gen cacheline */
    cmp     w4, w3
    b.eq    ASMIE_L(a64_bar_spin)
    clrex                                   /* Release monitor upon wake */
    dmb     ish
    ret

ASMIE_L(a64_bar_last):
    str     wzr, [x0]                       /* Reset count = 0 before opening gate */
    dmb     ishst
    add     w3, w3, #1
    stlr    w3, [x2]                        /* Release-store gen + 1 */
    dsb     ish
    sev                                     /* Wake all WFE-parked cores */

ASMIE_L(a64_bar_done):
    ret
ASMIE_FUNC_END asmie_aarch64_spin_barrier_wait

#endif /* __aarch64__ || _M_ARM64 */

ASMIE_FILE_FOOTER
