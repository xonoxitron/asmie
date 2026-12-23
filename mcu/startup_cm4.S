/*
 * ASMIE - Assembly Inference Engine
 * Bare-Metal Startup & Vector Table for ARM Cortex-M4 / M4F (ARMv7E-M)
 *
 * Responsibilities:
 *   1. Provide standard 16-entry ARMv7-M core exception vector table
 *   2. Initialize MSP to _estack
 *   3. Copy .data from Flash (_sidata) to SRAM (_sdata .. _edata)
 *   4. Zero .bss (_sbss .. _ebss)
 *   5. Enable CP10/CP11 FPU in SCB->CPACR when compiled with FPU (__ARM_FP)
 *   6. Branch to main() with zero libc / zero CRT overhead
 */

    .syntax unified
#if defined(__ARM_ARCH_7EM__)
    .cpu cortex-m4
#else
    .cpu cortex-m3
#endif
    .thumb

    .global g_pfnVectors
    .global Reset_Handler
    .global Default_Handler

    .extern _estack
    .extern _sidata
    .extern _sdata
    .extern _edata
    .extern _sbss
    .extern _ebss
    .extern main

/* ============================================================================
 * Vector Table (placed at 0x08000000 via .isr_vector)
 * ============================================================================ */
    .section .isr_vector, "a", %progbits
    .align 2
    .type g_pfnVectors, %object
g_pfnVectors:
    .word _estack               /*  0: Initial Main Stack Pointer */
    .word Reset_Handler         /*  1: Reset */
    .word NMI_Handler           /*  2: NMI */
    .word HardFault_Handler     /*  3: HardFault */
    .word MemManage_Handler     /*  4: MemManage Fault */
    .word BusFault_Handler      /*  5: BusFault */
    .word UsageFault_Handler    /*  6: UsageFault */
    .word 0                     /*  7: Reserved */
    .word 0                     /*  8: Reserved */
    .word 0                     /*  9: Reserved */
    .word 0                     /* 10: Reserved */
    .word SVC_Handler           /* 11: SVCall */
    .word DebugMon_Handler      /* 12: Debug Monitor */
    .word 0                     /* 13: Reserved */
    .word PendSV_Handler        /* 14: PendSV */
    .word SysTick_Handler       /* 15: SysTick */
    .size g_pfnVectors, .-g_pfnVectors

/* ============================================================================
 * Reset_Handler
 * ============================================================================ */
    .section .text.Reset_Handler, "ax", %progbits
    .align 2
    .thumb_func
    .type Reset_Handler, %function
Reset_Handler:
    /* Ensure MSP points to top of SRAM (important if jumped to from bootloader) */
    ldr     r0, =_estack
    mov     sp, r0

    /* Copy .data initializers from Flash (_sidata) into SRAM (_sdata.._edata) */
    ldr     r0, =_sdata
    ldr     r1, =_edata
    ldr     r2, =_sidata
    b       .L_cm4_copy_check
.L_cm4_copy_loop:
    ldr     r3, [r2], #4
    str     r3, [r0], #4
.L_cm4_copy_check:
    cmp     r0, r1
    blo     .L_cm4_copy_loop

    /* Zero-initialize .bss (_sbss.._ebss) */
    ldr     r0, =_sbss
    ldr     r1, =_ebss
    movs    r2, #0
    b       .L_cm4_zero_check
.L_cm4_zero_loop:
    str     r2, [r0], #4
.L_cm4_zero_check:
    cmp     r0, r1
    blo     .L_cm4_zero_loop

#if defined(__ARM_FP)
    /* Enable FPU: SCB->CPACR (0xE000ED88) bits [23:20] = 0b1111 (CP10/CP11 full access) */
    ldr     r0, =0xE000ED88
    ldr     r1, [r0]
    orr     r1, r1, #(0x0F << 20)
    str     r1, [r0]
    dsb
    isb
#endif

    /* Enter bare-metal C99 main() */
    bl      main

    /* Low-power idle halt if main() returns */
.L_cm4_halt:
    wfi
    b       .L_cm4_halt
    .size Reset_Handler, .-Reset_Handler

/* ============================================================================
 * Default Exception Handler & Weak Aliases
 * ============================================================================ */
    .section .text.Default_Handler, "ax", %progbits
    .align 2
    .thumb_func
    .type Default_Handler, %function
Default_Handler:
    b       Default_Handler
    .size Default_Handler, .-Default_Handler

    .weak NMI_Handler
    .thumb_set NMI_Handler, Default_Handler

    .weak HardFault_Handler
    .thumb_set HardFault_Handler, Default_Handler

    .weak MemManage_Handler
    .thumb_set MemManage_Handler, Default_Handler

    .weak BusFault_Handler
    .thumb_set BusFault_Handler, Default_Handler

    .weak UsageFault_Handler
    .thumb_set UsageFault_Handler, Default_Handler

    .weak SVC_Handler
    .thumb_set SVC_Handler, Default_Handler

    .weak DebugMon_Handler
    .thumb_set DebugMon_Handler, Default_Handler

    .weak PendSV_Handler
    .thumb_set PendSV_Handler, Default_Handler

    .weak SysTick_Handler
    .thumb_set SysTick_Handler, Default_Handler

    .section .note.GNU-stack,"",%progbits
