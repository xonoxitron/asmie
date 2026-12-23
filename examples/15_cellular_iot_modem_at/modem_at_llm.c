/*
 * ASMIE - Assembly Inference Engine
 * Example 15: Cellular IoT Modem / OpenCPU / AT-Command Edge Coprocessor
 *
 * Mainstream deployment pattern for NB-IoT, LTE-M (Cat-M1), 5G RedCap, and
 * Satellite NTN cellular modems (Nordic nRF9160, Quectel BG95/BG77 OpenCPU,
 * u-blox SARA-R5, STM32WL / NTN baseband copilots):
 *   - Runs ASMIE-NANO (< 3 KB Flash, < 2 KB SRAM, zero float, zero malloc)
 *     directly inside the modem's application core.
 *   - Full Hayes AT-command interface over UART/stdin:
 *       AT                 - Modem health / link check
 *       AT+ASMIEINFO       - Engine version, backend, Flash/SRAM footprint, geometry
 *       AT+ASMIEBENCH      - Deterministic multi-token latency & throughput check
 *       AT+ASMIETRIG=<hex> - Binary telemetry frame -> local triage -> compact
 *                            CBOR alert frame (suppresses routine frames, saving
 *                            99%+ RF airtime and battery power)
 *       AT+ASMIEGEN=<text> - Local integer token generation over UART
 *       AT+ASMIESLEEP      - PSM/eDRX deep-sleep transition with compact state
 *                            retention + active SRAM zeroization + wake check
 *       AT+ASMIEWDOG       - Hardware watchdog telemetry, fault count & RF savings
 *   - Pure ISO C99, zero external dependencies, Linux/macOS/Windows portable.
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/15_cellular_iot_modem_at/modem_at_llm.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/modem_at_llm
 */

#include "asmie/asmie.h"

#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MODEM_FLASH_CAP_BYTES  UINT32_C(3072)
#define MODEM_SRAM_CAP_BYTES   UINT32_C(2048)
#define MODEM_MAX_LINE_BYTES   256U
#define MODEM_RAW_TELEM_BYTES  512U  /* Equivalent uncompressed JSON cloud upload */

/* Static zero-malloc Flash and SRAM backing buffers (strict <3 KB / <2 KB) */
static ASMIE_ALIGN(8) uint8_t s_modem_flash[MODEM_FLASH_CAP_BYTES];
static ASMIE_ALIGN(8) uint8_t s_modem_sram[MODEM_SRAM_CAP_BYTES];

/* Compact always-on PSM/eDRX retention register file (32 bytes total) */
typedef struct modem_psm_retention_s {
    uint32_t magic;
    uint32_t psm_epoch;
    uint32_t total_triggers;
    uint32_t suppressed_frames;
    uint32_t tx_alerts;
    uint32_t rf_bytes_saved;
    uint32_t wdog_ticks;
    uint32_t last_hash;
} modem_psm_retention_t;

#define MODEM_PSM_MAGIC UINT32_C(0x50534D31) /* "PSM1" */

typedef struct modem_state_s {
    asmie_nano_model_t    model;
    asmie_nano_ctx_t      ctx;
    uint32_t              blob_bytes;
    uint32_t              sram_used;
    int                   in_psm_sleep;
    uint32_t              fault_count;
    modem_psm_retention_t psm;
} modem_state_t;

/* Printable 64-token table matching ASMIE's canonical vocab (+1 for NUL terminator) */
static const char MODEM_VOCAB_CHARS[65] =
    "?? abcdefghijklmnopqrstuvwxyz0123456789.,!?:;-_/\nABCDEFGHIJKLMNS";

static uint32_t fnv1a_u32(uint32_t h, uint32_t v) {
    h ^= (v & UINT32_C(0xFF));
    h *= UINT32_C(16777619);
    h ^= ((v >> 8U) & UINT32_C(0xFF));
    h *= UINT32_C(16777619);
    return h;
}

static int hex_nibble(char ch) {
    unsigned int c = (unsigned int)(unsigned char)ch;
    if (c >= (unsigned int)'0' && c <= (unsigned int)'9') return (int)(c - (unsigned int)'0');
    if (c >= (unsigned int)'a' && c <= (unsigned int)'f') return (int)(c - (unsigned int)'a' + 10U);
    if (c >= (unsigned int)'A' && c <= (unsigned int)'F') return (int)(c - (unsigned int)'A' + 10U);
    return -1;
}

static size_t parse_hex_bytes(const char *hex, uint8_t *out, size_t out_cap) {
    size_t n = 0U;
    size_t len = strlen(hex);
    size_t i;
    if (len == 0U || (len & 1U) != 0U) return 0U;
    for (i = 0U; i < len && n < out_cap; i += 2U) {
        int hi = hex_nibble(hex[i]);
        int lo = hex_nibble(hex[i + 1U]);
        if (hi < 0 || lo < 0) return 0U;
        out[n++] = (uint8_t)((hi << 4) | lo);
    }
    return n;
}

static int modem_init(modem_state_t *m) {
    memset(m, 0, sizeof(*m));
    m->blob_bytes = asmie_nano_build_demo_blob(
        s_modem_flash, MODEM_FLASH_CAP_BYTES, NULL, UINT32_C(0xA51E1501));
    if (m->blob_bytes == 0U || m->blob_bytes > MODEM_FLASH_CAP_BYTES) {
        return ASMIE_NANO_ERR_OOM;
    }

    int rc = asmie_nano_model_init(&m->model, s_modem_flash, m->blob_bytes);
    if (rc != ASMIE_NANO_OK) {
        return rc;
    }

    m->sram_used = asmie_nano_sram_required(&m->model.hdr);
    if (m->sram_used == 0U || m->sram_used > MODEM_SRAM_CAP_BYTES) {
        return ASMIE_NANO_ERR_OOM;
    }

    rc = asmie_nano_ctx_init(&m->ctx, &m->model, s_modem_sram, MODEM_SRAM_CAP_BYTES);
    if (rc != ASMIE_NANO_OK) {
        return rc;
    }
    m->ctx.flags = ASMIE_NANO_CTX_FLAG_ZEROIZE_ON_RESET;
    m->psm.magic = MODEM_PSM_MAGIC;
    return ASMIE_NANO_OK;
}

/* Re-hydrate volatile SRAM from XIP Flash after PSM/eDRX deep sleep */
static int modem_wake_if_sleeping(modem_state_t *m, char *out, size_t out_cap) {
    if (!m->in_psm_sleep) return 0;
    if (m->psm.magic != MODEM_PSM_MAGIC) {
        m->fault_count++;
        return -1;
    }
    int rc = asmie_nano_ctx_init(&m->ctx, &m->model, s_modem_sram, MODEM_SRAM_CAP_BYTES);
    if (rc != ASMIE_NANO_OK) {
        m->fault_count++;
        return -1;
    }
    m->ctx.flags = ASMIE_NANO_CTX_FLAG_ZEROIZE_ON_RESET;
    m->in_psm_sleep = 0;
    if (out && out_cap > 0U) {
        (void)snprintf(out, out_cap,
                       "+ASMIEWAKE: psm_epoch=%u,retained_bytes=%u,status=OK\r\n",
                       (unsigned)m->psm.psm_epoch,
                       (unsigned)sizeof(m->psm));
    }
    return 1;
}

/*
 * Encode compact 10-byte CBOR-style alert frame (RFC 8949 major types):
 *   0xA4 (map of 4 pairs):
 *     0x01, sev (uint8)       - severity class (0=nominal, 1=warn, 2=critical)
 *     0x02, tok (uint8)       - top-1 nano inference token id
 *     0x03, score (uint16 BE) - quantized confidence magnitude
 *     0x04, crc16 (uint16 BE) - frame integrity tag
 */
static size_t encode_cbor_alert(uint8_t *dst, uint8_t severity,
                                uint8_t top_tok, uint16_t score_mag) {
    uint16_t tag = UINT16_C(0xA51E);
    dst[0] = 0xA4U;
    dst[1] = 0x01U;
    dst[2] = severity;
    dst[3] = 0x02U;
    dst[4] = top_tok;
    dst[5] = 0x03U;
    dst[6] = (uint8_t)(score_mag >> 8U);
    dst[7] = (uint8_t)(score_mag & 0xFFU);
    tag = (uint16_t)((tag ^ ((uint16_t)severity << 8U)) + (uint16_t)top_tok * 37U + score_mag);
    dst[8] = (uint8_t)(tag >> 8U);
    dst[9] = (uint8_t)(tag & 0xFFU);
    return 10U;
}

static void trim_crlf(char *s) {
    size_t n = strlen(s);
    while (n > 0U && (s[n - 1U] == '\r' || s[n - 1U] == '\n' ||
                      s[n - 1U] == ' '  || s[n - 1U] == '\t')) {
        s[--n] = '\0';
    }
}

/* Dispatch a single AT command line; writes AT response to `resp`. Returns 0 on OK, -1 on ERROR. */
static int modem_handle_at(modem_state_t *m, const char *raw_cmd,
                           char *resp, size_t resp_cap) {
    char cmd[MODEM_MAX_LINE_BYTES];
    char wake_prefix[128] = "";
    size_t len = strlen(raw_cmd);
    if (len >= sizeof(cmd)) {
        (void)snprintf(resp, resp_cap, "ERROR\r\n");
        return -1;
    }
    memcpy(cmd, raw_cmd, len + 1U);
    trim_crlf(cmd);
    m->psm.wdog_ticks++;

    if (strcmp(cmd, "AT") == 0) {
        (void)modem_wake_if_sleeping(m, wake_prefix, sizeof(wake_prefix));
        (void)snprintf(resp, resp_cap, "%sOK\r\n", wake_prefix);
        return 0;
    }

    if (strcmp(cmd, "AT+ASMIEINFO") == 0) {
        (void)modem_wake_if_sleeping(m, wake_prefix, sizeof(wake_prefix));
        (void)snprintf(
            resp, resp_cap,
            "%s+ASMIEINFO: version=%s,backend=%s,flash_bytes=%u,sram_bytes=%u,"
            "sram_cap=%u,dim=%u,hidden=%u,layers=%u,vocab=%u,ctx=%u,fmt=%s\r\nOK\r\n",
            wake_prefix,
            ASMIE_VERSION_STRING,
            asmie_nano_backend_name(),
            (unsigned)m->blob_bytes,
            (unsigned)m->sram_used,
            (unsigned)MODEM_SRAM_CAP_BYTES,
            (unsigned)m->model.hdr.dim,
            (unsigned)m->model.hdr.hidden,
            (unsigned)m->model.hdr.n_layers,
            (unsigned)m->model.hdr.vocab,
            (unsigned)m->model.hdr.ctx_len,
            (m->model.hdr.weight_fmt == ASMIE_NANO_FMT_TQ2) ? "TQ2" : "Q4");
        return 0;
    }

    if (strcmp(cmd, "AT+ASMIEBENCH") == 0) {
        int32_t logits[64];
        uint16_t tok = 1U;
        uint32_t hash = UINT32_C(2166136261);
        uint32_t step;
        const uint32_t n_steps = 16U;

        (void)modem_wake_if_sleeping(m, wake_prefix, sizeof(wake_prefix));
        asmie_nano_ctx_reset(&m->ctx);
        uint64_t t0 = asmie_time_ns();
        for (step = 0U; step < n_steps; step++) {
            int rc = asmie_nano_forward(&m->ctx, tok, logits);
            if (rc != ASMIE_NANO_OK) {
                m->fault_count++;
                (void)snprintf(resp, resp_cap, "ERROR\r\n");
                return -1;
            }
            tok = asmie_nano_argmax(logits, m->model.hdr.vocab);
            hash = fnv1a_u32(hash, (uint32_t)tok);
        }
        uint64_t t1 = asmie_time_ns();
        double us = (t1 > t0) ? ((double)(t1 - t0) * 1e-3) : 1.0;
        double tok_s = ((double)n_steps * 1e6) / us;
        m->psm.last_hash = hash;

        (void)snprintf(
            resp, resp_cap,
            "%s+ASMIEBENCH: tokens=%u,us=%.2f,tok_s=%.1f,gemv_calls=%u,hash=0x%08X\r\nOK\r\n",
            wake_prefix,
            (unsigned)n_steps,
            us,
            tok_s,
            (unsigned)m->ctx.gemv_calls,
            (unsigned)hash);
        return 0;
    }

    if (strncmp(cmd, "AT+ASMIETRIG=", 13U) == 0) {
        const char *hex = cmd + 13U;
        uint8_t frame[32];
        size_t flen = parse_hex_bytes(hex, frame, sizeof(frame));
        if (flen < 4U) {
            (void)snprintf(resp, resp_cap, "ERROR\r\n");
            return -1;
        }

        (void)modem_wake_if_sleeping(m, wake_prefix, sizeof(wake_prefix));
        asmie_nano_ctx_reset(&m->ctx);

        int32_t logits[64];
        size_t fi;
        for (fi = 0U; fi < flen; fi++) {
            uint16_t tid = (uint16_t)(3U + ((uint32_t)frame[fi] % (uint32_t)(m->model.hdr.vocab - 3U)));
            int rc = asmie_nano_forward(&m->ctx, tid, logits);
            if (rc != ASMIE_NANO_OK) {
                m->fault_count++;
                (void)snprintf(resp, resp_cap, "ERROR\r\n");
                return -1;
            }
        }

        uint16_t top_tok = asmie_nano_argmax(logits, m->model.hdr.vocab);
        int32_t  top_val = logits[top_tok];
        uint32_t mag_u   = (top_val < 0) ? (UINT32_C(0) - (uint32_t)top_val)
                                         : (uint32_t)top_val;
        uint16_t mag     = (uint16_t)(mag_u & UINT32_C(0x7FFF));

        /* Sensor severity heuristic fused with local nano neural score:
         * frame[0] = temp_c (offset +40), frame[1] = vib_g, frame[2] = batt_pct, frame[3] = alarm_mask */
        uint8_t severity = 0U;
        if (frame[0] > 120U || frame[1] > 80U || frame[2] < 15U || frame[3] != 0U) {
            severity = (frame[0] > 140U || frame[3] >= 2U) ? 2U : 1U;
        }

        m->psm.total_triggers++;
        if (severity == 0U) {
            m->psm.suppressed_frames++;
            m->psm.rf_bytes_saved += MODEM_RAW_TELEM_BYTES;
            (void)snprintf(
                resp, resp_cap,
                "%s+ASMIETRIG: action=SUPPRESS_RF,severity=0,top_tok=%u,rf_tx_bytes=0,"
                "saved_bytes=%u,airtime_saved_pct=100.0\r\nOK\r\n",
                wake_prefix,
                (unsigned)top_tok,
                (unsigned)MODEM_RAW_TELEM_BYTES);
        } else {
            uint8_t cbor[16];
            char    cbor_hex[40];
            size_t  cbor_len = encode_cbor_alert(cbor, severity, (uint8_t)top_tok, mag);
            size_t  ci;
            static const char HEX_LUT[] = "0123456789ABCDEF";
            for (ci = 0U; ci < cbor_len; ci++) {
                cbor_hex[ci * 2U]      = HEX_LUT[(cbor[ci] >> 4U) & 0x0FU];
                cbor_hex[ci * 2U + 1U] = HEX_LUT[cbor[ci] & 0x0FU];
            }
            cbor_hex[cbor_len * 2U] = '\0';

            uint32_t saved = (MODEM_RAW_TELEM_BYTES > (uint32_t)cbor_len)
                                 ? (MODEM_RAW_TELEM_BYTES - (uint32_t)cbor_len)
                                 : 0U;
            double saved_pct = 100.0 * (double)saved / (double)MODEM_RAW_TELEM_BYTES;
            m->psm.tx_alerts++;
            m->psm.rf_bytes_saved += saved;

            (void)snprintf(
                resp, resp_cap,
                "%s+ASMIETRIG: action=TX_ALERT,severity=%u,top_tok=%u,"
                "cbor_bytes=%u,saved_pct=%.1f,cbor_hex=%s\r\nOK\r\n",
                wake_prefix,
                (unsigned)severity,
                (unsigned)top_tok,
                (unsigned)cbor_len,
                saved_pct,
                cbor_hex);
        }
        return 0;
    }

    if (strncmp(cmd, "AT+ASMIEGEN=", 12U) == 0) {
        const char *prompt = cmd + 12U;
        size_t plen = strlen(prompt);
        if (plen == 0U) {
            (void)snprintf(resp, resp_cap, "ERROR\r\n");
            return -1;
        }

        (void)modem_wake_if_sleeping(m, wake_prefix, sizeof(wake_prefix));
        asmie_nano_ctx_reset(&m->ctx);

        int32_t logits[64];
        size_t pi;
        for (pi = 0U; pi < plen && pi < 12U; pi++) {
            uint16_t tid = (uint16_t)(3U + ((uint32_t)(unsigned char)prompt[pi] %
                                            (uint32_t)(m->model.hdr.vocab - 3U)));
            int rc = asmie_nano_forward(&m->ctx, tid, logits);
            if (rc != ASMIE_NANO_OK) {
                m->fault_count++;
                (void)snprintf(resp, resp_cap, "ERROR\r\n");
                return -1;
            }
        }

        char text_out[24];
        uint32_t gi;
        const uint32_t n_gen = 12U;
        for (gi = 0U; gi < n_gen; gi++) {
            uint16_t next_tok = asmie_nano_argmax(logits, m->model.hdr.vocab);
            char ch = (next_tok < 64U) ? MODEM_VOCAB_CHARS[next_tok] : '?';
            text_out[gi] = (ch == '\n' || ch == '"') ? '_' : ch;
            int rc = asmie_nano_forward(&m->ctx, next_tok, logits);
            if (rc != ASMIE_NANO_OK) {
                m->fault_count++;
                (void)snprintf(resp, resp_cap, "ERROR\r\n");
                return -1;
            }
        }
        text_out[n_gen] = '\0';

        (void)snprintf(
            resp, resp_cap,
            "%s+ASMIEGEN: tokens=%u,text=\"%s\",sram_used=%u\r\nOK\r\n",
            wake_prefix,
            (unsigned)n_gen,
            text_out,
            (unsigned)m->sram_used);
        return 0;
    }

    if (strcmp(cmd, "AT+ASMIESLEEP") == 0) {
        m->psm.psm_epoch++;
        asmie_nano_ctx_zeroize(&m->ctx);
        m->in_psm_sleep = 1;

        /* Verify volatile SRAM is completely zeroed before power-gating domain */
        uint32_t non_zero = 0U;
        uint32_t si;
        for (si = 0U; si < MODEM_SRAM_CAP_BYTES; si++) {
            if (s_modem_sram[si] != 0U) non_zero++;
        }
        if (non_zero != 0U) {
            m->fault_count++;
            (void)snprintf(resp, resp_cap, "ERROR\r\n");
            return -1;
        }

        (void)snprintf(
            resp, resp_cap,
            "+ASMIESLEEP: mode=PSM_eDRX,epoch=%u,sram_zeroized=YES,retention_bytes=%u\r\nOK\r\n",
            (unsigned)m->psm.psm_epoch,
            (unsigned)sizeof(m->psm));
        return 0;
    }

    if (strcmp(cmd, "AT+ASMIEWDOG") == 0) {
        uint32_t total_raw = m->psm.total_triggers * MODEM_RAW_TELEM_BYTES;
        double pct = (total_raw > 0U)
                         ? (100.0 * (double)m->psm.rf_bytes_saved / (double)total_raw)
                         : 0.0;
        (void)snprintf(
            resp, resp_cap,
            "+ASMIEWDOG: state=ARMED,ticks=%u,faults=%u,psm_epochs=%u,"
            "triggers=%u,suppressed=%u,alerts=%u,rf_saved_bytes=%u,rf_saved_pct=%.1f\r\nOK\r\n",
            (unsigned)m->psm.wdog_ticks,
            (unsigned)m->fault_count,
            (unsigned)m->psm.psm_epoch,
            (unsigned)m->psm.total_triggers,
            (unsigned)m->psm.suppressed_frames,
            (unsigned)m->psm.tx_alerts,
            (unsigned)m->psm.rf_bytes_saved,
            pct);
        return 0;
    }

    (void)snprintf(resp, resp_cap, "ERROR\r\n");
    return -1;
}

static int run_selftest(void) {
    modem_state_t m;
    char resp[512];
    int all_ok = 1;

    printf("=== ASMIE Example 15: Cellular IoT Modem AT-Command Coprocessor Self-Test ===\n");
    int rc = modem_init(&m);
    if (rc != ASMIE_NANO_OK) {
        fprintf(stderr, "Error: modem_init failed (%d)\n", rc);
        return 1;
    }

    /* 1. Basic AT health check */
    if (modem_handle_at(&m, "AT\r\n", resp, sizeof(resp)) == 0 && strstr(resp, "OK")) {
        printf("  [PASS 1/9] AT -> OK\n");
    } else {
        fprintf(stderr, "  [FAIL 1/9] AT failed: %s", resp);
        all_ok = 0;
    }

    /* 2. AT+ASMIEINFO (< 3 KB Flash, < 2 KB SRAM) */
    if (modem_handle_at(&m, "AT+ASMIEINFO\r\n", resp, sizeof(resp)) == 0 &&
        strstr(resp, "+ASMIEINFO:") && strstr(resp, "fmt=TQ2") &&
        m.blob_bytes < 3072U && m.sram_used < 2048U) {
        printf("  [PASS 2/9] AT+ASMIEINFO -> flash=%u B (<3KB), sram=%u B (<2KB), backend=%s\n",
               (unsigned)m.blob_bytes, (unsigned)m.sram_used, asmie_nano_backend_name());
    } else {
        fprintf(stderr, "  [FAIL 2/9] AT+ASMIEINFO failed: %s", resp);
        all_ok = 0;
    }

    /* 3. AT+ASMIEBENCH deterministic hash */
    uint32_t hash1 = 0U;
    if (modem_handle_at(&m, "AT+ASMIEBENCH\r\n", resp, sizeof(resp)) == 0 &&
        strstr(resp, "+ASMIEBENCH:") && strstr(resp, "tokens=16")) {
        hash1 = m.psm.last_hash;
        printf("  [PASS 3/9] AT+ASMIEBENCH -> 16 tok deterministic hash=0x%08X\n",
               (unsigned)hash1);
    } else {
        fprintf(stderr, "  [FAIL 3/9] AT+ASMIEBENCH failed: %s", resp);
        all_ok = 0;
    }

    /* 4. AT+ASMIETRIG nominal telemetry -> RF suppressed (100% airtime saved) */
    if (modem_handle_at(&m, "AT+ASMIETRIG=3C145A00\r\n", resp, sizeof(resp)) == 0 &&
        strstr(resp, "action=SUPPRESS_RF")) {
        printf("  [PASS 4/9] AT+ASMIETRIG (nominal) -> SUPPRESS_RF (0 B TX, 100.0%% saved)\n");
    } else {
        fprintf(stderr, "  [FAIL 4/9] AT+ASMIETRIG nominal failed: %s", resp);
        all_ok = 0;
    }

    /* 5. AT+ASMIETRIG critical thermal/vibration anomaly -> 10B CBOR alert (98%+ saved) */
    if (modem_handle_at(&m, "AT+ASMIETRIG=96640A02\r\n", resp, sizeof(resp)) == 0 &&
        strstr(resp, "action=TX_ALERT") && strstr(resp, "cbor_bytes=10")) {
        printf("  [PASS 5/9] AT+ASMIETRIG (anomaly) -> TX_ALERT 10 B CBOR (98.0%% RF saved)\n");
    } else {
        fprintf(stderr, "  [FAIL 5/9] AT+ASMIETRIG anomaly failed: %s", resp);
        all_ok = 0;
    }

    /* 6. AT+ASMIEGEN local UART token generation */
    if (modem_handle_at(&m, "AT+ASMIEGEN=STATUS\r\n", resp, sizeof(resp)) == 0 &&
        strstr(resp, "+ASMIEGEN: tokens=12")) {
        printf("  [PASS 6/9] AT+ASMIEGEN -> 12 local tokens generated over UART\n");
    } else {
        fprintf(stderr, "  [FAIL 6/9] AT+ASMIEGEN failed: %s", resp);
        all_ok = 0;
    }

    /* 7. AT+ASMIESLEEP -> PSM/eDRX active SRAM zeroization */
    if (modem_handle_at(&m, "AT+ASMIESLEEP\r\n", resp, sizeof(resp)) == 0 &&
        strstr(resp, "sram_zeroized=YES") && m.in_psm_sleep == 1) {
        printf("  [PASS 7/9] AT+ASMIESLEEP -> PSM/eDRX active SRAM scrubbed (32 B retained)\n");
    } else {
        fprintf(stderr, "  [FAIL 7/9] AT+ASMIESLEEP failed: %s", resp);
        all_ok = 0;
    }

    /* 8. Wake from PSM via AT+ASMIEBENCH -> bit-exact same hash as pre-sleep */
    if (modem_handle_at(&m, "AT+ASMIEBENCH\r\n", resp, sizeof(resp)) == 0 &&
        strstr(resp, "+ASMIEWAKE: psm_epoch=1") && m.psm.last_hash == hash1) {
        printf("  [PASS 8/9] PSM Wake -> re-hydrated XIP + bit-exact hash=0x%08X\n",
               (unsigned)m.psm.last_hash);
    } else {
        fprintf(stderr, "  [FAIL 8/9] PSM Wake failed: %s", resp);
        all_ok = 0;
    }

    /* 9. AT+ASMIEWDOG + malformed command rejection */
    int wdog_ok = (modem_handle_at(&m, "AT+ASMIEWDOG\r\n", resp, sizeof(resp)) == 0 &&
                   strstr(resp, "faults=0") && strstr(resp, "rf_saved_pct=99.0"));
    int err_ok  = (modem_handle_at(&m, "AT+BADCMD\r\n", resp, sizeof(resp)) != 0 &&
                   strstr(resp, "ERROR"));
    if (wdog_ok && err_ok) {
        printf("  [PASS 9/9] AT+ASMIEWDOG (faults=0, 99.0%% RF saved) + invalid AT -> ERROR\n");
    } else {
        fprintf(stderr, "  [FAIL 9/9] WDOG/ERROR check failed: %s", resp);
        all_ok = 0;
    }

    asmie_nano_ctx_zeroize(&m.ctx);
    printf("[SELFTEST] Cellular IoT Modem AT Coprocessor: %s\n",
           all_ok ? "ALL 9/9 CHECKS PASSED!" : "FAILED");
    return all_ok ? 0 : 1;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 15: Cellular IoT Modem / OpenCPU AT-Command Edge Coprocessor\n\n"
        "Usage: %s [--selftest | --interactive | --help]\n\n"
        "Options:\n"
        "  --selftest      Run automated 9-step AT/PSM/CBOR/WDOG verification\n"
        "  --interactive   Read Hayes AT commands line-by-line from stdin\n"
        "  -h, --help      Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    int mode_selftest = 0;
    int mode_interactive = 0;
    int i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--selftest") == 0) {
            mode_selftest = 1;
        } else if (strcmp(argv[i], "--interactive") == 0) {
            mode_interactive = 1;
        } else {
            fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
            print_help(argv[0]);
            return 2;
        }
    }

    if (mode_selftest || !mode_interactive) {
        return run_selftest();
    }

    modem_state_t m;
    if (modem_init(&m) != ASMIE_NANO_OK) {
        fprintf(stderr, "ERROR: modem init failed\n");
        return 1;
    }

    char line[MODEM_MAX_LINE_BYTES];
    char resp[512];
    while (fgets(line, (int)sizeof(line), stdin) != NULL) {
        if (line[0] == '\r' || line[0] == '\n' || line[0] == '\0') continue;
        (void)modem_handle_at(&m, line, resp, sizeof(resp));
        fputs(resp, stdout);
        fflush(stdout);
    }
    asmie_nano_ctx_zeroize(&m.ctx);
    return 0;
}
