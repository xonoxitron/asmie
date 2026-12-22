/* ============================================================================
 * ASMIE - Assembly Inference Engine
 * File: src/kernels/x86_64/x86_64_barrier.S
 *
 * Cacheline-isolated lock-free sense-reversing spin barrier:
 *   void asmie_x86_64_spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads);
 *
 * Memory layout (asmie_barrier_t, 128B):
 *   +0  : volatile uint32_t count (Cacheline 0)
 *   +64 : volatile uint32_t gen   (Cacheline 1 — prevents MESI false sharing)
 *
 * Uses TSO-ordered snapshot of `gen`, atomic `lock xadd` arrival increment,
 * `pause` spin-wait for SMT/power efficiency, and store-ordered generation flip.
 * ============================================================================ */

#include "../common/asm_macros.inc"

#if ASMIE_ARCH_X86_64

ASMIE_FILE_HEADER

/* void asmie_x86_64_spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads) */
ASMIE_FUNC_HIDDEN asmie_x86_64_spin_barrier_wait
    ASMIE_X64_PROLOGUE 2, 0, 0, 0, 0

    test        rdi, rdi
    jz          ASMIE_L(bar_done)
    cmp         esi, 1
    jbe         ASMIE_L(bar_done)

    /* Snapshot current generation BEFORE atomic arrival increment.
     * Under x86-64 TSO, this load cannot be reordered after `lock xadd`. */
    mov         edx, dword ptr [rdi + ASMIE_OFF_BARRIER_GEN]

    mov         eax, 1
    lock xadd   dword ptr [rdi + ASMIE_OFF_BARRIER_COUNT], eax
    inc         eax
    cmp         eax, esi
    je          ASMIE_L(bar_last)

ASMIE_ALIGN_LOOP
ASMIE_L(bar_spin):
    ASMIE_X64_PAUSE
    cmp         dword ptr [rdi + ASMIE_OFF_BARRIER_GEN], edx
    je          ASMIE_L(bar_spin)
    jmp         ASMIE_L(bar_done)

ASMIE_L(bar_last):
    /* All n_threads have arrived; zero count before flipping generation. */
    mov         dword ptr [rdi + ASMIE_OFF_BARRIER_COUNT], 0
    sfence
    lea         eax, [edx + 1]
    mov         dword ptr [rdi + ASMIE_OFF_BARRIER_GEN], eax

ASMIE_L(bar_done):
    ASMIE_X64_EPILOGUE 0, 0, 0, 0
ASMIE_FUNC_END asmie_x86_64_spin_barrier_wait

ASMIE_FILE_FOOTER

#endif /* ASMIE_ARCH_X86_64 */
