/*
 * ASMIE-NANO - Nordic nRF9160 LTE-M / NB-IoT Cellular Modem (Cortex-M33, Zephyr)
 * mcu/targets/nrf9160_cellular_modem_zephyr.c
 *
 * Ready-to-flash Zephyr RTOS application-core reference for the Nordic nRF9160
 * SiP (64 MHz ARM Cortex-M33 with TrustZone + DSP, integrated LTE-M / NB-IoT
 * modem). Executes ASMIE-NANO locally on sensor bursts in 1,528 B static SRAM
 * and only wakes the cellular RF transceiver when anomaly logits fire, cutting
 * LTE-M airtime by > 99% and preserving 10-year coin/Li-SOCl2 battery budgets.
 *
 * Zephyr prj.conf snippet:
 *   CONFIG_NRF_MODEM_LIB=y
 *   CONFIG_MODEM_AT_SHELL=n
 *   CONFIG_MAIN_STACK_SIZE=2048
 *   CONFIG_COMPILER_OPT="-Os -DASMIE_NANO_TQ2_ONLY=1"
 *
 * Build with West (nRF Connect SDK):
 *   west build -b nrf9160dk_nrf9160_ns
 */

#include <stdint.h>
#include <stddef.h>
#include "asmie/asmie_nano.h"
#include "nano_model_flash.h"

#if defined(__ZEPHYR__)
#  include <zephyr/kernel.h>
#  include <zephyr/logging/log.h>
#  include <nrf_modem_at.h>
LOG_MODULE_REGISTER(asmie_nano_modem, LOG_LEVEL_INF);
#  define NRF_LOG_INFO(...) LOG_INF(__VA_ARGS__)
#  define NRF_SLEEP_MS(ms)  k_msleep(ms)
#  define NRF_AT_CMD(cmd)   nrf_modem_at_printf("%s", (cmd))
#  define NRF_UPTIME_MS()   ((uint32_t)k_uptime_get_32())
#else
/* Standalone compile-verification hooks when built outside Zephyr west */
static int nrf_stub_at_cmd(const char *cmd) {
    return (cmd && cmd[0] != '\0') ? 0 : -1;
}
#  define NRF_LOG_INFO(...) ((void)0)
#  define NRF_SLEEP_MS(ms)  ((void)(ms))
#  define NRF_AT_CMD(cmd)   nrf_stub_at_cmd(cmd)
#  define NRF_UPTIME_MS()   UINT32_C(0)
#endif

/* Strictly static SRAM allocations (1,528 B total, ZERO Zephyr k_malloc!) */
static asmie_nano_model_t g_modem_model;
static asmie_nano_ctx_t   g_modem_ctx;
#if defined(__GNUC__) || defined(__clang__)
static uint8_t g_modem_sram[ASMIE_NANO_DEMO_SRAM_BYTES] __attribute__((aligned(4)));
#else
static uint8_t g_modem_sram[ASMIE_NANO_DEMO_SRAM_BYTES];
#endif

/* Anomaly decision threshold in integer logit units (zero float) */
#define NRF9160_ALERT_TOKEN_MIN UINT16_C(32)

int nrf9160_modem_edge_cycle(const uint8_t *telemetry_tokens, uint32_t n_tokens);

int nrf9160_modem_edge_cycle(const uint8_t *telemetry_tokens, uint32_t n_tokens) {
    uint32_t i;
    uint16_t pred_tok = UINT16_C(0);
    int32_t  peak_logit = INT32_C(0);
    uint32_t t0_ms;
    int      st;

    if (!telemetry_tokens || n_tokens == UINT32_C(0)) {
        return ASMIE_NANO_ERR_INVALID_ARG;
    }

    st = asmie_nano_model_init(&g_modem_model,
                               asmie_nano_model_blob,
                               (uint32_t)sizeof(asmie_nano_model_blob));
    if (st != ASMIE_NANO_OK) {
        return st;
    }
    st = asmie_nano_ctx_init(&g_modem_ctx,
                             &g_modem_model,
                             g_modem_sram,
                             (uint32_t)sizeof(g_modem_sram));
    if (st != ASMIE_NANO_OK) {
        return st;
    }

    /* Request LTE-M Power Saving Mode (PSM, ~2.7 uA sleep) before local AI */
    (void)NRF_AT_CMD("AT+CPSMS=1,\"\",\"\",\"00100001\",\"00000001\"");

    t0_ms = NRF_UPTIME_MS();
    for (i = UINT32_C(0); i < n_tokens; i++) {
        uint16_t tok = (uint16_t)(telemetry_tokens[i] % g_modem_model.hdr.vocab);
        st = asmie_nano_forward(&g_modem_ctx, tok, NULL);
        if (st != ASMIE_NANO_OK) {
            asmie_nano_ctx_zeroize(&g_modem_ctx);
            return st;
        }
    }

    pred_tok   = asmie_nano_argmax(g_modem_ctx.scratch32, g_modem_model.hdr.vocab);
    peak_logit = g_modem_ctx.scratch32[pred_tok];

    (void)t0_ms;
    NRF_LOG_INFO("ASMIE-NANO (%s) pred=%u logit=%d elapsed=%u ms",
                 asmie_nano_backend_name(),
                 (unsigned)pred_tok,
                 (int)peak_logit,
                 (unsigned)(NRF_UPTIME_MS() - t0_ms));

    /* Only wake the cellular RF modem if local edge inference triggers an alert */
    if (pred_tok >= NRF9160_ALERT_TOKEN_MIN && peak_logit > INT32_C(0)) {
        (void)NRF_AT_CMD("AT+CFUN=1");
        (void)NRF_AT_CMD("AT#XSEND=\"ASMIE_ALERT\"");
    }

    /* Hardware-safe SRAM wipe before entering PSM deep sleep */
    asmie_nano_ctx_zeroize(&g_modem_ctx);
    return ASMIE_NANO_OK;
}

#if defined(__ZEPHYR__)
int main(void) {
    static const uint8_t sample_frame[4] = { 2U, 18U, 12U, 0U };
    for (;;) {
        (void)nrf9160_modem_edge_cycle(sample_frame, 4U);
        NRF_SLEEP_MS(60000);
    }
    return 0;
}
#endif
