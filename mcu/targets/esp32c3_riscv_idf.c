/*
 * ASMIE-NANO - Espressif ESP32-C3 / ESP32-S3 Embedded Node (ESP-IDF)
 * mcu/targets/esp32c3_riscv_idf.c
 *
 * Ready-to-flash ESP-IDF reference component for ESP32-C3 (160 MHz RISC-V
 * RV32IMC) and ESP32-S3 (240 MHz dual-core Xtensa LX7). Executes the 2,416 B
 * ASMN model straight from XIP QSPI DROM Flash with 1,528 B static DRAM, zero
 * heap allocations, deterministic microsecond latency, and secure SRAM wipe
 * prior to deep sleep.
 *
 * ESP-IDF CMakeLists.txt snippet:
 *   idf_component_register(
 *       SRCS "esp32c3_riscv_idf.c" "../../src/nano/asmie_nano.c"
 *       INCLUDE_DIRS "../../include" "../../mcu"
 *   )
 *   target_compile_definitions(${COMPONENT_LIB} PRIVATE ASMIE_FREESTANDING=1)
 *
 * Build & Flash:
 *   idf.py set-target esp32c3 && idf.py build flash monitor
 */

#include <stdint.h>
#include <stddef.h>
#include "asmie/asmie_nano.h"
#include "nano_model_flash.h"

#if defined(ESP_PLATFORM)
#  include "esp_log.h"
#  include "esp_sleep.h"
#  include "esp_timer.h"
static const char *const TAG = "asmie_nano";
#  define ESP_NANO_LOGI(...) ESP_LOGI(TAG, __VA_ARGS__)
#  define ESP_NANO_US()      ((uint64_t)esp_timer_get_time())
#  define ESP_NANO_SLEEP_S(s) do { \
       esp_sleep_enable_timer_wakeup((uint64_t)(s) * UINT64_C(1000000)); \
       esp_deep_sleep_start(); \
   } while (0)
#else
/* Standalone compile-verification hooks when built outside ESP-IDF */
#  define ESP_NANO_LOGI(...)  ((void)0)
#  define ESP_NANO_US()       UINT64_C(0)
#  define ESP_NANO_SLEEP_S(s) ((void)(s))
#endif

/* Strictly static DRAM footprint: 1,528 B (< 2 KB, ZERO heap_caps_malloc!) */
static asmie_nano_model_t g_esp_model;
static asmie_nano_ctx_t   g_esp_ctx;
#if defined(__GNUC__) || defined(__clang__)
static uint8_t g_esp_sram[ASMIE_NANO_DEMO_SRAM_BYTES] __attribute__((aligned(4)));
#else
static uint8_t g_esp_sram[ASMIE_NANO_DEMO_SRAM_BYTES];
#endif

int esp32_nano_run_once(uint32_t gen_tokens, uint32_t *out_hash);

int esp32_nano_run_once(uint32_t gen_tokens, uint32_t *out_hash) {
    static const uint8_t prompt[4] = { 2U, 18U, 12U, 0U };
    uint16_t tok = UINT16_C(0);
    uint32_t step;
    uint32_t hash = UINT32_C(5381);
    uint64_t t0_us;
    uint64_t dt_us;
    int      st;

    st = asmie_nano_model_init(&g_esp_model,
                               asmie_nano_model_blob,
                               (uint32_t)sizeof(asmie_nano_model_blob));
    if (st != ASMIE_NANO_OK) {
        return st;
    }
    st = asmie_nano_ctx_init(&g_esp_ctx,
                             &g_esp_model,
                             g_esp_sram,
                             (uint32_t)sizeof(g_esp_sram));
    if (st != ASMIE_NANO_OK) {
        return st;
    }

    for (step = UINT32_C(0); step < UINT32_C(4); step++) {
        st = asmie_nano_forward(&g_esp_ctx, (uint16_t)prompt[step], NULL);
        if (st != ASMIE_NANO_OK) {
            asmie_nano_ctx_zeroize(&g_esp_ctx);
            return st;
        }
        tok = asmie_nano_argmax(g_esp_ctx.scratch32, g_esp_model.hdr.vocab);
    }

    t0_us = ESP_NANO_US();
    for (step = UINT32_C(0); step < gen_tokens; step++) {
        uint32_t i;
        st = asmie_nano_forward(&g_esp_ctx, tok, NULL);
        if (st != ASMIE_NANO_OK) {
            asmie_nano_ctx_zeroize(&g_esp_ctx);
            return st;
        }
        tok = asmie_nano_argmax(g_esp_ctx.scratch32, g_esp_model.hdr.vocab);
        hash = ((hash << 5U) + hash) ^ (uint32_t)tok;
        for (i = UINT32_C(0); i < (uint32_t)g_esp_model.hdr.vocab; i++) {
            hash = ((hash << 5U) + hash) ^ (uint32_t)g_esp_ctx.scratch32[i];
        }
    }
    dt_us = ESP_NANO_US() - t0_us;
    (void)dt_us;

    ESP_NANO_LOGI("backend=%s tokens=%u total_us=%llu hash=0x%08X",
                  asmie_nano_backend_name(),
                  (unsigned)gen_tokens,
                  (unsigned long long)dt_us,
                  (unsigned)hash);
    if (out_hash) {
        *out_hash = hash;
    }

    /* Zeroize activations + KV cache before deep sleep */
    asmie_nano_ctx_zeroize(&g_esp_ctx);
    return ASMIE_NANO_OK;
}

#if defined(ESP_PLATFORM)
void app_main(void) {
    uint32_t hash = UINT32_C(0);
    if (esp32_nano_run_once(16U, &hash) == ASMIE_NANO_OK) {
        ESP_NANO_LOGI("ASMIE-NANO complete (hash=0x%08X), entering deep sleep",
                      (unsigned)hash);
    }
    ESP_NANO_SLEEP_S(30);
}
#endif
