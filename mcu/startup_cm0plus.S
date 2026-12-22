/*
 * ASMIE - Assembly Inference Engine
 * Bare-Metal Startup & Vector Table for ARM Cortex-M0+ (ARMv6-M, pure Thumb-1)
 *
 * Strictly uses 16-bit ARMv6-M Thumb-1 instructions only (no Thumb-2, no DSP,
 * no FPU). Safe on Cortex-M0 and Cortex-M0+ silicon (RP2040, STM32G0, LPC8xx).
 */

    .syntax unified
    .cpu cortex-m0plus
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
 * ARMv6-M Vector Table (placed at 0x08000000 via .isr_vector)
 * ============================================================================ */
    .section .isr_vector, "a", %progbits
    .align 2
    .type g_pfnVectors, %object
g_pfnVectors:
    .word _estack               /*  0: Initial Main Stack Pointer */
    .word Reset_Handler         /*  1: Reset */
    .word NMI_Handler           /*  2: NMI */
    .word HardFault_Handler     /*  3: HardFault */
    .word 0                     /*  4: Reserved on ARMv6-M */
    .word 0                     /*  5: Reserved on ARMv6-M */
    .word 0                     /*  6: Reserved on ARMv6-M */
    .word 0                     /*  7: Reserved */
    .word 0                     /*  8: Reserved */
    .word 0                     /*  9: Reserved */
    .word 0                     /* 10: Reserved */
    .word SVC_Handler           /* 11: SVCall */
    .word 0                     /* 12: Reserved on ARMv6-M */
    .word 0                     /* 13: Reserved */
    .word PendSV_Handler        /* 14: PendSV */
    .word SysTick_Handler       /* 15: SysTick */
    .size g_pfnVectors, .-g_pfnVectors

/* ============================================================================
 * Reset_Handler (pure ARMv6-M Thumb-1)
 * ============================================================================ */
    .section .text.Reset_Handler, "ax", %progbits
    .align 2
    .thumb_func
    .type Reset_Handler, %function
Reset_Handler:
    /* Set MSP to top of SRAM */
    ldr     r0, =_estack
    mov     sp, r0

    /* Copy .data from Flash (_sidata) to SRAM (_sdata.._edata) */
    ldr     r0, =_sdata
    ldr     r1, =_edata
    ldr     r2, =_sidata
    b       .L_cm0_copy_check
.L_cm0_copy_loop:
    ldmia   r2!, {r3}
    stmia   r0!, {r3}
.L_cm0_copy_check:
    cmp     r0, r1
    blo     .L_cm0_copy_loop

    /* Zero .bss (_sbss.._ebss) */
    ldr     r0, =_sbss
    ldr     r1, =_ebss
    movs    r2, #0
    b       .L_cm0_zero_check
.L_cm0_zero_loop:
    stmia   r0!, {r2}
.L_cm0_zero_check:
    cmp     r0, r1
    blo     .L_cm0_zero_loop

    /* Enter bare-metal C99 main() */
    bl      main

    /* Low-power idle halt if main() returns */
.L_cm0_halt:
    wfi
    b       .L_cm0_halt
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

    .weak SVC_Handler
    .thumb_set SVC_Handler, Default_Handler

    .weak PendSV_Handler
    .thumb_set PendSV_Handler, Default_Handler

    .weak SysTick_Handler
    .thumb_set SysTick_Handler, Default_Handler

    .section .note.GNU-stack,"",%progbits
