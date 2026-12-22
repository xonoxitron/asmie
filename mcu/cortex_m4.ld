/*
 * ASMIE - Assembly Inference Engine
 * Bare-Metal Linker Script for ARM Cortex-M4 / M4F (STM32F4 / nRF52840 class)
 *
 * Memory Map:
 *   FLASH : 256 KB @ 0x08000000 (XIP code + .rodata + embedded .asmie model)
 *   SRAM  :  64 KB @ 0x20000000 (.data + .bss + static-liveness arena + stack)
 *
 * Exported Linker Symbols:
 *   _estack              Top of stack (8-byte aligned)
 *   _sidata / _sdata / _edata   Initialized data load/run bounds
 *   _sbss / _ebss        Zero-initialized BSS bounds
 *   __text_start / __text_end   Engine executable code bounds
 *   __model_flash_start / __model_flash_end  Embedded XIP .asmie model bounds
 *   __flash_end / __flash_used  End of Flash image & total Flash bytes used
 *   __sram_used          Total static SRAM used (.data + .bss)
 */

ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 256K
    SRAM  (rwx) : ORIGIN = 0x20000000, LENGTH = 64K
}

_estack         = ORIGIN(SRAM) + LENGTH(SRAM);
_Min_Stack_Size = 0x800; /* 2 KB guaranteed bare-metal call stack */

SECTIONS
{
    /* Cortex-M vector table at base of Flash (0x08000000) */
    .isr_vector : ALIGN(4)
    {
        __isr_vector_start = .;
        KEEP(*(.isr_vector))
        . = ALIGN(4);
        __isr_vector_end = .;
    } > FLASH

    /* Engine & firmware machine code (Thumb-2 + DSP) */
    .text : ALIGN(4)
    {
        __text_start = .;
        *(.text.Reset_Handler)
        *(.text .text.*)
        *(.glue_7)
        *(.glue_7t)
        . = ALIGN(4);
        __text_end = .;
    } > FLASH

    /* XIP embedded .asmie v1 micro-LLM weights (stays strictly in Flash!) */
    .rodata.asmie_model : ALIGN(16)
    {
        __model_flash_start = .;
        KEEP(*(.rodata.asmie_model))
        . = ALIGN(16);
        __model_flash_end = .;
    } > FLASH

    /* Read-only engine constants, LUT tables, strings */
    .rodata : ALIGN(4)
    {
        __rodata_start = .;
        *(.rodata .rodata.*)
        . = ALIGN(4);
        __rodata_end = .;
    } > FLASH

    /* ARM exception unwind tables (empty in freestanding C99, kept minimal) */
    .ARM.extab : ALIGN(4)
    {
        *(.ARM.extab* .gnu.linkonce.armextab.*)
    } > FLASH

    .ARM.exidx : ALIGN(4)
    {
        __exidx_start = .;
        *(.ARM.exidx* .gnu.linkonce.armexidx.*)
        __exidx_end = .;
    } > FLASH

    /* Initialized mutable data: stored in Flash, copied to SRAM at reset */
    _sidata = LOADADDR(.data);

    .data : ALIGN(4)
    {
        _sdata = .;
        *(.data .data.*)
        . = ALIGN(4);
        _edata = .;
    } > SRAM AT > FLASH

    __flash_end  = LOADADDR(.data) + SIZEOF(.data);
    __flash_used = __flash_end - ORIGIN(FLASH);

    /* Zero-initialized SRAM: model metadata, static-liveness arena, KV cache */
    .bss (NOLOAD) : ALIGN(8)
    {
        _sbss = .;
        __bss_start__ = _sbss;
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(8);
        _ebss = .;
        __bss_end__ = _ebss;
    } > SRAM

    __sram_used  = _ebss - ORIGIN(SRAM);
    __stack_size = _Min_Stack_Size;

    /* Link-time safety assertions */
    ASSERT(__flash_end <= (ORIGIN(FLASH) + LENGTH(FLASH)),
           "ASMIE ERROR: Flash image exceeds 256 KB Flash capacity!")
    ASSERT((_ebss + _Min_Stack_Size) <= _estack,
           "ASMIE ERROR: SRAM (.data + .bss + stack) exceeds 64 KB SRAM capacity!")

    /DISCARD/ :
    {
        *(.comment)
        *(.note.GNU-stack)
    }
}
