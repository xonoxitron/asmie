/*
 * ASMIE-NANO - $0.10 WCH CH32V003 (RISC-V RV32EC: 16 KB Flash, 2 KB SRAM, 48 MHz)
 * mcu/targets/ch32v003_rv32ec_2kb.c
 *
 * Ready-to-flash bare-metal reference firmware for the ultra-low-cost WCH
 * CH32V003F4P6 microcontroller (48 MHz QingKe V2A RV32EC core, 16 KB Flash,
 * 2 KB SRAM, zero hardware multiply/divide, zero FPU).
 *
 * Memory Budget on CH32V003 (2,048 B SRAM / 16,384 B Flash):
 *   - ASMN XIP Model : 2,416 B strictly in Flash (0x08000000, 0 B copied to RAM)
 *   - Engine + App   : ~3.2 KB RV32EC Flash (0 float, 0 malloc, 0 libc)
 *   - Static SRAM    : 1,528 B total (60 B model + 60 B ctx + 1,408 B arena)
 *   - Free Stack     : 520 B headroom inside 2,048 B SRAM
 *
 * Build Command (riscv32-unknown-elf-gcc / xpack-riscv-none-elf-gcc):
 *   riscv32-unknown-elf-gcc -march=rv32ec -mabi=ilp32e -Os -flto \
 *     -ffunction-sections -fdata-sections -Wl,--gc-sections -nostdlib \
 *     -Iinclude -Imcu -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 \
 *     -DASMIE_NANO_TQ2_ONLY=1 \
 *     mcu/targets/ch32v003_rv32ec_2kb.c src/nano/asmie_nano.c -o ch32v003_nano.elf
 */

#include <stdint.h>
#include "asmie/asmie_nano.h"
#include "nano_model_flash.h"

/* ============================================================================
 * 1. CH32V003 Hardware MMIO Registers (Reference Manual RM v1.7)
 * ============================================================================ */

#define CH32_REG32(addr)    (*(volatile uint32_t *)(uintptr_t)(addr))

/* RCC (Reset & Clock Control @ 0x40021000) */
#define CH32_RCC_APB2PCENR  CH32_REG32(0x40021018U)
#define CH32_RCC_IOPDEN     (UINT32_C(1) << 5)
#define CH32_RCC_USART1EN   (UINT32_C(1) << 14)

/* GPIOD (PD5 = USART1_TX @ 0x40011400) */
#define CH32_GPIOD_CFGLR    CH32_REG32(0x40011400U)

/* USART1 (@ 0x40013800) */
#define CH32_USART1_STATR   CH32_REG32(0x40013800U)
#define CH32_USART1_DATAR   CH32_REG32(0x40013804U)
#define CH32_USART1_BRR     CH32_REG32(0x40013808U)
#define CH32_USART1_CTLR1   CH32_REG32(0x4001380CU)
#define CH32_USART_TXE      (UINT32_C(1) << 7)

/* QingKe V2A PFIC 32-bit SysTick (@ 0xE000F000) */
#define CH32_STK_CTLR       CH32_REG32(0xE000F000U)
#define CH32_STK_CNT        CH32_REG32(0xE000F008U)

/* ============================================================================
 * 2. Static SRAM Budget: 60 B + 60 B + 1,408 B = 1,528 B (< 2,048 B SRAM!)
 * ============================================================================ */

static asmie_nano_model_t g_ch32_model;
static asmie_nano_ctx_t   g_ch32_ctx;
#if defined(__GNUC__) || defined(__clang__)
static uint8_t g_ch32_sram[ASMIE_NANO_DEMO_SRAM_BYTES] __attribute__((aligned(4)));
#else
static uint8_t g_ch32_sram[ASMIE_NANO_DEMO_SRAM_BYTES];
#endif

static void ch32_uart_init(void) {
#if defined(__riscv)
    /* Enable GPIOD + USART1 clocks, configure PD5 AF Push-Pull, 115200 @ 48 MHz */
    CH32_RCC_APB2PCENR |= (CH32_RCC_IOPDEN | CH32_RCC_USART1EN);
    CH32_GPIOD_CFGLR   &= ~(UINT32_C(0x0F) << 20);
    CH32_GPIOD_CFGLR   |=  (UINT32_C(0x0B) << 20);
    CH32_USART1_BRR     = UINT32_C(417);          /* 48,000,000 / 115,200 */
    CH32_USART1_CTLR1   = UINT32_C(0x2008);       /* UE | TE */
    /* Enable QingKe SysTick up-counter at HCLK (48 MHz) */
    CH32_STK_CTLR       = UINT32_C(0x05);         /* STE | STCLK=HCLK */
#endif
}

static void ch32_putc(char c) {
#if defined(__riscv)
    while ((CH32_USART1_STATR & CH32_USART_TXE) == UINT32_C(0)) {
    }
    CH32_USART1_DATAR = (uint32_t)(uint8_t)c;
#else
    (void)c;
#endif
}

static void ch32_puts(const char *s) {
    while (*s != '\0') {
        ch32_putc(*s++);
    }
}

static void ch32_put_u32(uint32_t v) {
    static const uint32_t p10[10] = {
        UINT32_C(1000000000), UINT32_C(100000000), UINT32_C(10000000),
        UINT32_C(1000000),    UINT32_C(100000),    UINT32_C(10000),
        UINT32_C(1000),       UINT32_C(100),       UINT32_C(10),
        UINT32_C(1)
    };
    uint32_t i;
    uint8_t  started = UINT8_C(0);
    for (i = UINT32_C(0); i < UINT32_C(10); i++) {
        uint8_t d = UINT8_C(0);
        while (v >= p10[i]) {
            v -= p10[i];
            d++;
        }
        if (d != UINT8_C(0) || started != UINT8_C(0) || i == UINT32_C(9)) {
            ch32_putc((char)('0' + (char)d));
            started = UINT8_C(1);
        }
    }
}

static uint32_t ch32_cycles(void) {
#if defined(__riscv)
    return CH32_STK_CNT;
#else
    return UINT32_C(0);
#endif
}

int ch32v003_nano_app(void);

int ch32v003_nano_app(void) {
    uint16_t tok = UINT16_C(2);
    uint32_t step;
    uint32_t cyc_total = UINT32_C(0);

    ch32_uart_init();
    ch32_puts("ASMIE-NANO CH32V003 RV32EC 2KB SRAM ");
    ch32_puts(asmie_nano_backend_name());
    ch32_puts("\r\n");

    if (asmie_nano_model_init(&g_ch32_model,
                              asmie_nano_model_blob,
                              (uint32_t)sizeof(asmie_nano_model_blob)) != ASMIE_NANO_OK ||
        asmie_nano_ctx_init(&g_ch32_ctx,
                            &g_ch32_model,
                            g_ch32_sram,
                            (uint32_t)sizeof(g_ch32_sram)) != ASMIE_NANO_OK) {
        ch32_puts("[ERR] init\r\n");
        return 1;
    }

    ch32_puts("[GEN] ");
    for (step = UINT32_C(0); step < UINT32_C(16); step++) {
        uint32_t t0 = ch32_cycles();
        if (asmie_nano_forward(&g_ch32_ctx, tok, NULL) != ASMIE_NANO_OK) {
            return 2;
        }
        cyc_total += (ch32_cycles() - t0);
        tok = asmie_nano_argmax(g_ch32_ctx.scratch32, g_ch32_model.hdr.vocab);
        ch32_putc((char)('!' + (char)(tok & UINT16_C(63))));
    }

    ch32_puts("\r\n[STAT] cyc/tok=");
    ch32_put_u32(cyc_total >> 4U);
    ch32_puts("\r\n[DONE] CH32V003 OK\r\n");

    asmie_nano_ctx_zeroize(&g_ch32_ctx);
    return 0;
}

#if !defined(ASMIE_TARGET_SYNTAX_CHECK)
int main(void) {
    int rc = ch32v003_nano_app();
#if defined(__riscv)
    for (;;) {
        __asm__ volatile ("wfi");
    }
#endif
    return rc;
}
#endif
