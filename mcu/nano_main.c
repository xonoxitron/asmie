/*
 * ASMIE-NANO - Pure Fixed-Point Zero-Float Bare-Metal MCU Firmware
 * mcu/nano_main.c
 *
 * Proves real multi-layer Transformer inference on ultra-tiny MCUs in:
 *   - < 3,072 B (3 KB) Flash .text (ZERO float, ZERO libgcc, ZERO libc!)
 *   - < 2,048 B (2 KB) total static SRAM (.data + .bss, ZERO malloc!)
 *   - 2,416 B XIP Flash ASMN model (0 B weight copy to RAM, CRC32 checked)
 *
 * Runs identically on:
 *   - ARM Cortex-M0+ (microbit 16 KB SRAM, pure Thumb-1 TQ2 ASM)
 *   - ARM Cortex-M3  (lm3s811evb 8 KB SRAM, Thumb-1 TQ2 ASM)
 *   - ARM Cortex-M4  (mps2-an386, Thumb-2 IT TQ2 + sxtb16/smlad DSP ASM)
 *   - Linux / macOS / Windows Host Simulation (-DASMIE_MCU_HOST_SIM=1)
 */

#include "asmie/asmie_nano.h"
#include "mcu_hal.h"
#include "nano_model_flash.h"

#define NANO_PROMPT_LEN 4U
#define NANO_GEN_STEPS  16U

/*
 * Cycle counter scaling for 16 timed decode tokens:
 *   Real silicon (DWT CYCCNT / core SysTick = 1:1 CPU cycles):
 *     cyc_per_tok = (total_cyc * 1) >> 4
 *   QEMU -icount shift=0 (1 ns = 1 instruction; SysTick clocks at board Hz):
 *     microbit (16 MHz -> 62.5 insns/tick):  NUM=125, DEN_SHIFT=5
 *     lm3s811  (12.5 MHz -> 80 insns/tick):  NUM=5,   DEN_SHIFT=0
 *     mps2     (25 MHz -> 40 insns/tick):    NUM=5,   DEN_SHIFT=1
 */
#ifndef ASMIE_MCU_CYCLE_NUM
#  define ASMIE_MCU_CYCLE_NUM 1U
#endif
#ifndef ASMIE_MCU_CYCLE_DEN_SHIFT
#  define ASMIE_MCU_CYCLE_DEN_SHIFT 4U
#endif

/* Single static SRAM struct: 60B + 60B + 1408B = 1,528 B (< 2 KB total!) */
static struct {
    asmie_nano_model_t model;
    asmie_nano_ctx_t   ctx;
#if defined(__GNUC__) || defined(__clang__)
    uint8_t            sram[ASMIE_NANO_DEMO_SRAM_BYTES] __attribute__((aligned(4)));
#else
    uint8_t            sram[ASMIE_NANO_DEMO_SRAM_BYTES];
#endif
} g_nano;

static uint32_t nano_fw_tps(uint32_t clk_hz, uint32_t cyc) {
    if (cyc == 0U) {
        return 0U;
    }
#if defined(__ARM_ARCH_6M__)
    {
        uint32_t q = 0U;
        while (clk_hz >= cyc) {
            clk_hz -= cyc;
            q++;
        }
        return q;
    }
#else
    return clk_hz / cyc;
#endif
}

int main(void) {
    static const uint8_t prompt[NANO_PROMPT_LEN] = { 2U, 18U, 12U, 0U };
    static const uint8_t mhz_mul[3] = { 1U, 3U, 4U }; /* 16 / 48 / 64 MHz */
    uint32_t total_cyc = 0U;
    uint32_t cyc_tok;
    uint32_t hash = UINT32_C(5381);
    uint16_t tok  = 0U;
    uint32_t step, i;

    mcu_hal_init();
    mcu_puts("ASMIE-NANO ");
    mcu_puts(asmie_nano_backend_name());
    mcu_puts("\r\n[GEN] ");

    if (asmie_nano_model_init(&g_nano.model, asmie_nano_model_blob,
                              (uint32_t)sizeof(asmie_nano_model_blob)) != ASMIE_NANO_OK ||
        asmie_nano_ctx_init(&g_nano.ctx, &g_nano.model,
                            g_nano.sram, (uint32_t)sizeof(g_nano.sram)) != ASMIE_NANO_OK) {
        mcu_halt(1);
        return 1;
    }

    for (step = 0U; step < (NANO_PROMPT_LEN + NANO_GEN_STEPS); step++) {
        uint16_t in_tok = (step < NANO_PROMPT_LEN) ? (uint16_t)prompt[step] : tok;
        uint32_t is_gen = (step >= NANO_PROMPT_LEN);
        if (is_gen) {
            mcu_putc((char)('!' + (char)(in_tok & 63U)));
            mcu_cycles_reset();
        }
        if (asmie_nano_forward(&g_nano.ctx, in_tok, NULL) != ASMIE_NANO_OK) {
            mcu_halt(2);
            return 2;
        }
        tok = asmie_nano_argmax(g_nano.ctx.scratch32, g_nano.model.hdr.vocab);
        if (is_gen) {
            const int32_t *lg = g_nano.ctx.scratch32;
            uint32_t       v  = (uint32_t)g_nano.model.hdr.vocab;
            total_cyc += mcu_cycles_read();
            hash = ((hash << 5U) + hash) ^ (uint32_t)tok;
            for (i = 0U; i < v; i++) {
                hash = ((hash << 5U) + hash) ^ (uint32_t)lg[i];
            }
        }
    }

    cyc_tok = (total_cyc * (uint32_t)ASMIE_MCU_CYCLE_NUM) >> (uint32_t)ASMIE_MCU_CYCLE_DEN_SHIFT;
    mcu_puts("\r\n[STAT] cyc=");
    mcu_put_u32(cyc_tok);
    mcu_puts(" tps=");
    for (i = 0U; i < 3U; i++) {
        if (i != 0U) {
            mcu_putc('/');
        }
        mcu_put_u32(nano_fw_tps(UINT32_C(16000000) * (uint32_t)mhz_mul[i], cyc_tok));
    }
    mcu_puts(" hash=");
    mcu_put_hex32(hash);
    mcu_puts("\r\n[DONE] ASMIE NANO OK\r\n");

    asmie_nano_ctx_zeroize(&g_nano.ctx);
    mcu_halt(0);
    return 0;
}
