/*
 * ASMIE-NANO - Arduino Uno / Nano (ATmega328P: 32 KB Flash, 2 KB SRAM, 16 MHz)
 * mcu/targets/arduino_atmega328p_2kb.ino
 *
 * Ready-to-flash reference sketch proving a 2-layer Transformer LLM running
 * directly out of 8-bit AVR Harvard PROGMEM Flash in < 2 KB SRAM with ZERO
 * malloc, ZERO floating-point arithmetic, and ZERO external libraries.
 *
 * Memory Budget on ATmega328P (2,048 B SRAM / 32,768 B Flash):
 *   - Model weights : 2,416 B strictly in PROGMEM Flash (0 B copied to SRAM!)
 *   - Engine code   : ~3.5 KB AVR Flash (0 soft-float, 0 malloc)
 *   - Static SRAM   : 1,408 B arena + ~96 B model/ctx handles = ~1,504 B (< 2 KB)
 *   - Headroom      : ~544 B free for AVR call stack + HardwareSerial buffers
 *
 * Build & Flash (Arduino CLI):
 *   cp include/asmie/asmie_nano.h mcu/nano_model_flash.h src/nano/asmie_nano.c \
 *      <sketch_dir>/
 *   arduino-cli compile --fqbn arduino:avr:uno <sketch_dir>
 *   arduino-cli upload  --fqbn arduino:avr:uno -p /dev/ttyACM0 <sketch_dir>
 */

#include <Arduino.h>
#include <stdint.h>

/*
 * On __AVR__, asmie_nano.h automatically maps ASMIE_NANO_FLASH_READ_U8(ptr)
 * to pgm_read_byte(ptr) and ASMIE_NANO_PROGMEM to PROGMEM!
 */
#include "asmie/asmie_nano.h"
#include "nano_model_flash.h"

/* Strictly static SRAM allocations (ZERO malloc / ZERO heap fragmentation) */
static asmie_nano_model_t g_model;
static asmie_nano_ctx_t   g_ctx;
static uint8_t            g_sram[ASMIE_NANO_DEMO_SRAM_BYTES];
static uint16_t           g_cur_tok = 1U;

static void run_nano_burst(uint8_t steps) {
    uint8_t  i;
    uint32_t t0 = micros();

    Serial.print(F("[GEN] "));
    for (i = 0U; i < steps; i++) {
        int st = asmie_nano_forward(&g_ctx, g_cur_tok, NULL);
        if (st != ASMIE_NANO_OK) {
            Serial.print(F("\r\n[ERR] fwd="));
            Serial.println(st);
            return;
        }
        g_cur_tok = asmie_nano_argmax(g_ctx.scratch32, g_model.hdr.vocab);
        Serial.write((uint8_t)('!' + (uint8_t)(g_cur_tok & 63U)));
    }
    {
        uint32_t dt_us = micros() - t0;
        uint32_t us_tok = (steps > 0U) ? (dt_us / (uint32_t)steps) : 0U;
        Serial.print(F("\r\n[STAT] us/tok="));
        Serial.print(us_tok);
        if (us_tok > 0U) {
            Serial.print(F(" tok/s="));
            Serial.print((uint32_t)(UINT32_C(1000000) / us_tok));
        }
        Serial.print(F(" pos="));
        Serial.println(g_ctx.cur_pos);
    }
}

void setup(void) {
    int st;

    Serial.begin(115200);
    while (!Serial) {
    }
    Serial.println(F("\r\n=== ASMIE-NANO ATmega328P (2 KB SRAM / PROGMEM XIP) ==="));
    Serial.print(F("[ISA] "));
    Serial.println(asmie_nano_backend_name());

    /* Parse & CRC32-verify 2,416 B ASMN blob straight out of AVR PROGMEM */
    st = asmie_nano_model_init(&g_model,
                               asmie_nano_model_blob,
                               (uint32_t)sizeof(asmie_nano_model_blob));
    if (st != ASMIE_NANO_OK) {
        Serial.print(F("[ERR] model_init="));
        Serial.println(st);
        return;
    }

    st = asmie_nano_ctx_init(&g_ctx, &g_model, g_sram, (uint32_t)sizeof(g_sram));
    if (st != ASMIE_NANO_OK) {
        Serial.print(F("[ERR] ctx_init="));
        Serial.println(st);
        return;
    }

    Serial.print(F("[MEM] PROGMEM="));
    Serial.print((uint32_t)sizeof(asmie_nano_model_blob));
    Serial.print(F(" B | SRAM="));
    Serial.print((uint32_t)(sizeof(g_model) + sizeof(g_ctx) + sizeof(g_sram)));
    Serial.println(F(" / 2048 B"));

    run_nano_burst(16U);
    Serial.println(F("[CMD] Send any ASCII byte to decode, 'r'=reset, 'z'=zeroize"));
}

void loop(void) {
    if (Serial.available() > 0) {
        int ch = Serial.read();
        if (ch == 'r') {
            asmie_nano_ctx_reset(&g_ctx);
            g_cur_tok = 1U;
            Serial.println(F("[OK] KV cache reset"));
        } else if (ch == 'z') {
            asmie_nano_ctx_zeroize(&g_ctx);
            g_cur_tok = 1U;
            Serial.println(F("[OK] SRAM securely zeroized"));
        } else if (ch >= 0) {
            g_cur_tok = (uint16_t)((uint8_t)ch & 63U);
            run_nano_burst(8U);
        }
    }
}
