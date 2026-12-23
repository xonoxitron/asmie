/*
 * ASMIE - Assembly Inference Engine
 * src/platform/platform_sec.c - Secret Zeroization & Constant-Time Comparison
 *
 * Strictly freestanding ISO C99 (zero libc dependencies). Placed in its own
 * translation unit so bare-metal MCU builds pay 0 bytes unless referenced.
 */

#include "asmie/asmie_platform.h"

void asmie_secure_zero(void *ptr, size_t n) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    size_t i;

    if (p == NULL || n == 0U) {
        return;
    }
    for (i = 0U; i < n; ++i) {
        p[i] = 0U;
    }
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    __asm__ __volatile__("" : : "r"(p) : "memory");
#endif
}

bool asmie_ct_memeq(const void *a, const void *b, size_t n) {
    const volatile uint8_t *pa = (const volatile uint8_t *)a;
    const volatile uint8_t *pb = (const volatile uint8_t *)b;
    uint32_t diff = 0U;
    size_t i;

    if (n == 0U) {
        return true;
    }
    if (pa == NULL || pb == NULL) {
        return false;
    }
    for (i = 0U; i < n; ++i) {
        diff |= (uint32_t)(pa[i] ^ pb[i]);
    }
    return (diff == 0U);
}
