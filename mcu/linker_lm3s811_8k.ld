/*
 * ASMIE-NANO - Pure Fixed-Point Zero-Float Tiny-LLM Engine
 * Bare-Metal Linker Script for TI Stellaris LM3S811EVB (ARM Cortex-M3)
 *
 * Hardware Memory Map (matches real LM3S811 silicon & QEMU -M lm3s811evb):
 *   FLASH : 64 KB @ 0x00000000 (XIP code + .rodata + embedded ASMN model)
 *   SRAM  :  8 KB @ 0x20000000 (.data + .bss + static Nano workspace + stack)
 *
 * Enforces strict 64 KB Flash and 8 KB total SRAM limits at link time!
 */

ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x00000000, LENGTH = 64K
    SRAM  (rwx) : ORIGIN = 0x20000000, LENGTH = 8K
}

_estack         = ORIGIN(SRAM) + LENGTH(SRAM);
_Min_Stack_Size = 0x400; /* 1 KB guaranteed bare-metal call stack */

SECTIONS
{
    /* ARMv7-M vector table at base of Flash (0x00000000) */
    .isr_vector : ALIGN(4)
    {
        __isr_vector_start = .;
        KEEP(*(.isr_vector))
        . = ALIGN(4);
        __isr_vector_end = .;
    } > FLASH

    /* ASMIE-NANO engine & firmware machine code (< 3 KB target!) */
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

    /* XIP embedded ASMN v1 tiny-LLM weights (stays strictly in Flash!) */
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

    /* Zero-initialized SRAM: model handle, ctx handle, static Nano SRAM (< 2 KB!) */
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

    /* Strict LM3S811 64 KB Flash / 8 KB SRAM link-time verification */
    ASSERT(__flash_end <= (ORIGIN(FLASH) + LENGTH(FLASH)),
           "ASMIE-NANO ERROR: Flash image exceeds 64 KB LM3S811 Flash!")
    ASSERT((_ebss + _Min_Stack_Size) <= _estack,
           "ASMIE-NANO ERROR: SRAM (.data + .bss + stack) exceeds 8 KB LM3S811 SRAM!")

    /DISCARD/ :
    {
        *(.comment)
        *(.note.GNU-stack)
    }
}
