/*
 * ASMIE - Assembly Inference Engine
 * mcu_hal.h - Minimal Bare-Metal MCU Hardware Abstraction & Host-Sim Interface
 *
 * Output backend selection (bare-metal):
 *   - ASMIE_MCU_HOST_SIM=1       : Linux/macOS host stdio live-execution mode
 *   - ASMIE_MCU_OUT_UART_STM32=1 : STM32F4 USART2 TX MMIO (0x40004400) [default]
 *   - ASMIE_MCU_OUT_UART_CMSDK=1 : ARM MPS2/CMSDK UART0 TX MMIO (0x40004000)
 *   - ASMIE_MCU_OUT_ITM=1        : ARM Cortex-M4 SWO ITM Port 0 (0xE0000000)
 *   - ASMIE_MCU_OUT_SEMIHOST=1   : ARM Semihosting bkpt #0xAB (SYS_WRITEC)
 */

#ifndef ASMIE_MCU_HAL_H
#define ASMIE_MCU_HAL_H

#include <stddef.h>
#include <stdint.h>

/* Initialize UART/ITM output and cycle counter (DWT CYCCNT on M4, SysTick on M0+). */
void mcu_hal_init(void);

/* Character and string output (zero printf, zero libc, zero heap). */
void mcu_putc(char c);
void mcu_puts(const char *s);
void mcu_write(const char *s, size_t len);

/* Minimal decimal / hex integer formatters for UART diagnostics. */
void mcu_put_u32(uint32_t value);
void mcu_put_i32(int32_t value);
void mcu_put_hex32(uint32_t value);

/* Cycle counter read/reset (DWT->CYCCNT on Cortex-M4, SysTick on Cortex-M0+). */
void     mcu_cycles_reset(void);
uint32_t mcu_cycles_read(void);

/* Clean exit hook for semihosting QEMU verification (0 bytes on bare-metal HW). */
#if defined(ASMIE_MCU_OUT_SEMIHOST) && (ASMIE_MCU_OUT_SEMIHOST == 1)
void mcu_halt(int exit_code);
#else
#  define mcu_halt(exit_code) ((void)(exit_code))
#endif

#endif /* ASMIE_MCU_HAL_H */
