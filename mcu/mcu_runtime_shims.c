/*
 * ASMIE - Assembly Inference Engine
 * mcu_runtime_shims.c - Zero-Libc Bare-Metal Runtime Shims, UART/ITM & DWT Driver
 *
 * Provides:
 *   1. Tiny freestanding memcpy/memset/memmove/memcmp (+ ARM EABI __aeabi_*
 *      entry points) so bare-metal links cleanly under -nostdlib without libc.
 *   2. Minimal polling UART / ITM / Semihosting output driver (zero printf).
 *   3. Cortex-M4 DWT->CYCCNT and Cortex-M0+ SysTick hardware cycle counter.
 *   4. Identical API under -DASMIE_MCU_HOST_SIM=1 for live Linux verification.
 */

#include "mcu_hal.h"
#include "asmie/asmie_platform.h"

#if defined(ASMIE_MCU_HOST_SIM) && (ASMIE_MCU_HOST_SIM == 1)

#include <stdio.h>
#include <time.h>

static uint64_t g_sim_cycle_base = 0U;

static uint64_t host_cycle_now(void) {
#if defined(__x86_64__) || defined(_M_X64)
    uint32_t lo = 0U, hi = 0U;
    __asm__ volatile ("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32U) | (uint64_t)lo;
#elif defined(__aarch64__)
    uint64_t cnt = 0U;
    __asm__ volatile ("mrs %0, cntvct_el0" : "=r"(cnt));
    return cnt;
#else
    return (uint64_t)clock();
#endif
}

void mcu_hal_init(void) {
    g_sim_cycle_base = host_cycle_now();
}

void mcu_putc(char c) {
    (void)fputc((unsigned char)c, stdout);
}

void mcu_cycles_reset(void) {
    g_sim_cycle_base = host_cycle_now();
}

uint32_t mcu_cycles_read(void) {
    uint64_t now = host_cycle_now();
    return (uint32_t)(now - g_sim_cycle_base);
}

#else /* Bare-metal ARM Cortex-M implementation (ZERO libc, ZERO OS) */

/* ============================================================================
 * 1. Freestanding Compiler Libcall Shims (-nostdlib safe)
 * ============================================================================ */

void  *memcpy(void *ASMIE_RESTRICT dst, const void *ASMIE_RESTRICT src, size_t n);
void  *memmove(void *dst, const void *src, size_t n);
void  *memset(void *dst, int c, size_t n);
int    memcmp(const void *a, const void *b, size_t n);
size_t strlen(const char *s);

#if defined(__ARM_EABI__)
void __aeabi_memcpy(void *dst, const void *src, size_t n);
void __aeabi_memcpy4(void *dst, const void *src, size_t n);
void __aeabi_memcpy8(void *dst, const void *src, size_t n);
void __aeabi_memmove(void *dst, const void *src, size_t n);
void __aeabi_memmove4(void *dst, const void *src, size_t n);
void __aeabi_memmove8(void *dst, const void *src, size_t n);
void __aeabi_memset(void *dst, size_t n, int c);
void __aeabi_memset4(void *dst, size_t n, int c);
void __aeabi_memset8(void *dst, size_t n, int c);
void __aeabi_memclr(void *dst, size_t n);
void __aeabi_memclr4(void *dst, size_t n);
void __aeabi_memclr8(void *dst, size_t n);
#endif

void *memcpy(void *ASMIE_RESTRICT dst, const void *ASMIE_RESTRICT src, size_t n) {
    volatile uint8_t       *d = (volatile uint8_t *)dst;
    const volatile uint8_t *s = (const volatile uint8_t *)src;
    while (n != 0U) {
        *d++ = *s++;
        n--;
    }
    return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
    volatile uint8_t       *d = (volatile uint8_t *)dst;
    const volatile uint8_t *s = (const volatile uint8_t *)src;
    if (d == s || n == 0U) {
        return dst;
    }
    if ((uintptr_t)d < (uintptr_t)s) {
        while (n != 0U) {
            *d++ = *s++;
            n--;
        }
    } else {
        d += n;
        s += n;
        while (n != 0U) {
            *--d = *--s;
            n--;
        }
    }
    return dst;
}

void *memset(void *dst, int c, size_t n) {
    volatile uint8_t *d = (volatile uint8_t *)dst;
    uint8_t           v = (uint8_t)c;
    while (n != 0U) {
        *d++ = v;
        n--;
    }
    return dst;
}

int memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    while (n != 0U) {
        if (*pa != *pb) {
            return (int)*pa - (int)*pb;
        }
        pa++;
        pb++;
        n--;
    }
    return 0;
}

size_t strlen(const char *s) {
    const char *p = s;
    while (*p != '\0') {
        p++;
    }
    return (size_t)(p - s);
}

#if defined(__ARM_EABI__)
/*
 * ARM EABI memory helper entry points emitted by arm-none-eabi-gcc under -Os.
 * Note: __aeabi_memset takes (dst, n, c): 2nd and 3rd args are swapped vs C!
 */
void __aeabi_memcpy(void *dst, const void *src, size_t n) {
    (void)memcpy(dst, src, n);
}
void __aeabi_memcpy4(void *dst, const void *src, size_t n) {
    (void)memcpy(dst, src, n);
}
void __aeabi_memcpy8(void *dst, const void *src, size_t n) {
    (void)memcpy(dst, src, n);
}
void __aeabi_memmove(void *dst, const void *src, size_t n) {
    (void)memmove(dst, src, n);
}
void __aeabi_memmove4(void *dst, const void *src, size_t n) {
    (void)memmove(dst, src, n);
}
void __aeabi_memmove8(void *dst, const void *src, size_t n) {
    (void)memmove(dst, src, n);
}
void __aeabi_memset(void *dst, size_t n, int c) {
    (void)memset(dst, c, n);
}
void __aeabi_memset4(void *dst, size_t n, int c) {
    (void)memset(dst, c, n);
}
void __aeabi_memset8(void *dst, size_t n, int c) {
    (void)memset(dst, c, n);
}
void __aeabi_memclr(void *dst, size_t n) {
    (void)memset(dst, 0, n);
}
void __aeabi_memclr4(void *dst, size_t n) {
    (void)memset(dst, 0, n);
}
void __aeabi_memclr8(void *dst, size_t n) {
    (void)memset(dst, 0, n);
}
#endif /* __ARM_EABI__ */

/* ============================================================================
 * 2. Bare-Metal MMIO Registers (UART / ITM / DWT / SysTick)
 * ============================================================================ */

#define MCU_REG32(addr) (*(volatile uint32_t *)(uintptr_t)(addr))

/* ARM Cortex-M CoreDebug & DWT (ARMv7-M / Cortex-M4) */
#define MCU_COREDEBUG_DEMCR  UINT32_C(0xE000EDFC)
#define MCU_DEMCR_TRCENA     (UINT32_C(1) << 24)
#define MCU_DWT_CTRL         UINT32_C(0xE0001000)
#define MCU_DWT_CYCCNT       UINT32_C(0xE0001004)
#define MCU_DWT_CYCCNTENA    (UINT32_C(1) << 0)

/* ARM Cortex-M SysTick (present on BOTH Cortex-M0+ and Cortex-M4) */
#define MCU_SYST_CSR         UINT32_C(0xE000E010)
#define MCU_SYST_RVR         UINT32_C(0xE000E014)
#define MCU_SYST_CVR         UINT32_C(0xE000E018)
#define MCU_SYST_RELOAD_MAX  UINT32_C(0x00FFFFFF)

/* ARM Cortex-M4 ITM Stimulus Port 0 */
#define MCU_ITM_STIM0        UINT32_C(0xE0000000)
#define MCU_ITM_TER          UINT32_C(0xE0000E00)
#define MCU_ITM_TCR          UINT32_C(0xE0000E80)

/* STM32F4 USART2 (APB1 @ 0x40004400) */
#define MCU_STM32_USART2_SR  UINT32_C(0x40004400)
#define MCU_STM32_USART2_DR  UINT32_C(0x40004404)
#define MCU_STM32_USART_TXE  (UINT32_C(1) << 7)

/* ARM MPS2 / CMSDK APB UART0 (@ 0x40004000) */
#define MCU_CMSDK_UART0_DATA UINT32_C(0x40004000)
#define MCU_CMSDK_UART0_STAT UINT32_C(0x40004004)
#define MCU_CMSDK_UART0_CTRL UINT32_C(0x40004008)
#define MCU_CMSDK_UART0_BAUD UINT32_C(0x40004010)

void mcu_hal_init(void) {
#if defined(ASMIE_MCU_OUT_UART_CMSDK) && (ASMIE_MCU_OUT_UART_CMSDK == 1)
    MCU_REG32(MCU_CMSDK_UART0_BAUD) = UINT32_C(16);
    MCU_REG32(MCU_CMSDK_UART0_CTRL) = UINT32_C(1); /* TX enable */
#endif

#if defined(__ARM_ARCH_7M__) || defined(__ARM_ARCH_7EM__)
    /* Enable Cortex-M3/M4 DWT cycle counter (CYCCNT) AND SysTick fallback
     * (real silicon clocks DWT->CYCCNT; QEMU mps2/lm3s clocks SysTick!). */
    MCU_REG32(MCU_COREDEBUG_DEMCR) |= MCU_DEMCR_TRCENA;
    MCU_REG32(MCU_DWT_CYCCNT) = 0U;
    MCU_REG32(MCU_DWT_CTRL) |= MCU_DWT_CYCCNTENA;
#endif
    /* Enable 24-bit core-clock SysTick down-counter on all Cortex-M cores */
    MCU_REG32(MCU_SYST_CSR) = 0U;
    MCU_REG32(MCU_SYST_RVR) = MCU_SYST_RELOAD_MAX;
    MCU_REG32(MCU_SYST_CVR) = 0U;
    MCU_REG32(MCU_SYST_CSR) = UINT32_C(0x05); /* ENABLE | CLKSOURCE=CPU */
}

void mcu_putc(char c) {
#if defined(ASMIE_MCU_OUT_SEMIHOST) && (ASMIE_MCU_OUT_SEMIHOST == 1)
    /* ARM Semihosting SYS_WRITEC (op 0x03) via bkpt #0xAB */
    volatile uint8_t ch = (uint8_t)c;
    register uint32_t r0 __asm__("r0") = UINT32_C(0x03);
    register const volatile uint8_t *r1 __asm__("r1") = &ch;
    __asm__ volatile ("bkpt #0xAB" : : "r"(r0), "r"(r1) : "memory");
#elif defined(ASMIE_MCU_OUT_ITM) && (ASMIE_MCU_OUT_ITM == 1)
    /* SWO / ITM Stimulus Port 0 (Cortex-M4) */
    if ((MCU_REG32(MCU_ITM_TCR) & UINT32_C(1)) != 0U &&
        (MCU_REG32(MCU_ITM_TER) & UINT32_C(1)) != 0U) {
        while (MCU_REG32(MCU_ITM_STIM0) == 0U) {
        }
        *(volatile uint8_t *)(uintptr_t)MCU_ITM_STIM0 = (uint8_t)c;
    }
#elif defined(ASMIE_MCU_OUT_UART_CMSDK) && (ASMIE_MCU_OUT_UART_CMSDK == 1)
    while ((MCU_REG32(MCU_CMSDK_UART0_STAT) & UINT32_C(1)) != 0U) {
    }
    MCU_REG32(MCU_CMSDK_UART0_DATA) = (uint32_t)(uint8_t)c;
#else
    /* Default: STM32F4 / STM32G0 USART2 polling TX */
    while ((MCU_REG32(MCU_STM32_USART2_SR) & MCU_STM32_USART_TXE) == 0U) {
    }
    MCU_REG32(MCU_STM32_USART2_DR) = (uint32_t)(uint8_t)c;
#endif
}

void mcu_cycles_reset(void) {
#if defined(__ARM_ARCH_7M__) || defined(__ARM_ARCH_7EM__)
    MCU_REG32(MCU_DWT_CYCCNT) = 0U;
#endif
    MCU_REG32(MCU_SYST_CVR) = 0U;
}

uint32_t mcu_cycles_read(void) {
#if defined(__ARM_ARCH_7M__) || defined(__ARM_ARCH_7EM__)
    uint32_t dwt = MCU_REG32(MCU_DWT_CYCCNT);
    if (dwt != 0U) {
        return dwt;
    }
#endif
    return (MCU_SYST_RELOAD_MAX - (MCU_REG32(MCU_SYST_CVR) & MCU_SYST_RELOAD_MAX));
}

#if defined(ASMIE_MCU_OUT_SEMIHOST) && (ASMIE_MCU_OUT_SEMIHOST == 1)
void mcu_halt(int exit_code) {
    /* ARM Semihosting SYS_EXIT (0x18): 0x20026 = ApplicationExit (status 0) */
    register uint32_t r0 __asm__("r0") = UINT32_C(0x18);
    register uint32_t r1 __asm__("r1") = (exit_code == 0)
                                             ? UINT32_C(0x20026)
                                             : UINT32_C(0x20023);
    __asm__ volatile ("bkpt #0xAB" : : "r"(r0), "r"(r1) : "memory");
    for (;;) {
    }
}
#endif

#endif /* ASMIE_MCU_HOST_SIM */

/* ============================================================================
 * 3. Shared Zero-Printf Formatting Helpers (Bare-Metal & Host-Sim Identical)
 * ============================================================================ */

void mcu_puts(const char *s) {
    if (!s) {
        return;
    }
    while (*s != '\0') {
        mcu_putc(*s++);
    }
}

void mcu_write(const char *s, size_t len) {
    size_t i;
    if (!s) {
        return;
    }
    for (i = 0U; i < len; i++) {
        mcu_putc(s[i]);
    }
}

void mcu_put_u32(uint32_t value) {
#if defined(__ARM_ARCH_6M__)
    /* Compact 44B Thumb-1 decimal printer (0 libgcc __aeabi_uidiv!) */
    static const uint32_t p10[10] = {
        UINT32_C(1000000000), UINT32_C(100000000), UINT32_C(10000000),
        UINT32_C(1000000),    UINT32_C(100000),    UINT32_C(10000),
        UINT32_C(1000),       UINT32_C(100),       UINT32_C(10),
        UINT32_C(1)
    };
    uint32_t i;
    uint8_t  started = 0U;
    for (i = 0U; i < 10U; i++) {
        uint32_t d = p10[i];
        uint8_t  ch = 0U;
        while (value >= d) {
            value -= d;
            ch++;
        }
        if (ch != 0U || started != 0U || i == 9U) {
            mcu_putc((char)('0' + (char)ch));
            started = 1U;
        }
    }
#else
    char     buf[12];
    uint32_t pos = 0U;
    if (value == 0U) {
        mcu_putc('0');
        return;
    }
    while (value != 0U) {
        uint32_t q = value / 10U;
        uint32_t r = value - (q * 10U);
        buf[pos++] = (char)('0' + (char)r);
        value = q;
    }
    while (pos != 0U) {
        pos--;
        mcu_putc(buf[pos]);
    }
#endif
}

void mcu_put_i32(int32_t value) {
    uint32_t mag;
    if (value < 0) {
        mcu_putc('-');
        mag = (uint32_t)(-(value + 1)) + 1U;
    } else {
        mag = (uint32_t)value;
    }
    mcu_put_u32(mag);
}

void mcu_put_hex32(uint32_t value) {
    uint32_t i;
    mcu_puts("0x");
    for (i = 0U; i < 8U; i++) {
        uint32_t d = value >> 28U;
        mcu_putc((char)(d + ((d < 10U) ? (uint32_t)'0' : (uint32_t)('A' - 10))));
        value <<= 4U;
    }
}
