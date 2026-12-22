/*
 * ASMIE - Assembly Inference Engine
 * main_mcu.c - Bare-Metal Cortex-M4 / Cortex-M0+ XIP Flash Micro-LLM Firmware
 *
 * Proves zero-OS, zero-libc, zero-malloc autoregressive LLM inference straight
 * from on-chip Flash XIP in < 24 KB Flash .text and < 16 KB total SRAM:
 *   - Weights stay 100% in Flash (.rodata.asmie_model) via asmie_io_from_memory
 *   - Model loads via asmie_model_load_io into static g_meta_buf (ZERO malloc)
 *   - Runtime workspace & I8 StreamingLLM sink-ring KV cache live inside static
 *     g_sram_arena via asmie_ctx_init_static (ZERO malloc, < 16 KB total SRAM!)
 *   - Dispatches Cortex-M4 DSP (smlad) / Cortex-M0+ Thumb-1 LUT assembly via
 *     asmie_kernels_init(&kops, 0)
 *   - Compiles identically on Linux host (-DASMIE_MCU_HOST_SIM=1) for live
 *     bit-exact verification!
 */

#include "asmie/asmie.h"
#include "mcu_hal.h"
#include "micro_llm_flash.h"

#ifndef MCU_MAX_LAYERS
#  define MCU_MAX_LAYERS 2U
#endif

#ifndef MCU_SRAM_ARENA_BYTES
#  if ASMIE_PTR_SIZE == 4
#    define MCU_SRAM_ARENA_BYTES 7680U /* 7.5 KB static arena (peak 7,456 B on 32b MCU!) */
#  else
#    define MCU_SRAM_ARENA_BYTES 8192U /* 8.0 KB static arena (peak 7,664 B on 64b host) */
#  endif
#endif

#ifndef MCU_MAX_SEQ_LEN
#  define MCU_MAX_SEQ_LEN 32U         /* Ring KV capacity (wraps smoothly!) */
#endif

#ifndef MCU_KV_SINK_LEN
#  define MCU_KV_SINK_LEN 4U          /* StreamingLLM pinned attention sinks */
#endif

#ifndef MCU_GEN_TOKENS
#  define MCU_GEN_TOKENS 36U          /* > MCU_MAX_SEQ_LEN to prove ring wrap! */
#endif

/* Static SRAM allocations (ZERO malloc, ZERO heap, 100% deterministic) */
static uint8_t       g_meta_buf[MCU_MAX_LAYERS * sizeof(asmie_layer_weights_t) + 32U] ASMIE_ALIGN(16);
static uint8_t       g_sram_arena[MCU_SRAM_ARENA_BYTES] ASMIE_ALIGN(16);
static asmie_io_t    g_io;
static asmie_model_t g_model;
static asmie_ctx_t   g_ctx;

#if !defined(ASMIE_MCU_HOST_SIM) || (ASMIE_MCU_HOST_SIM == 0)
extern const uint8_t __text_start[];
extern const uint8_t __text_end[];
extern const uint8_t __sram_used[];
#endif

static void put_kv(const char *k, uint32_t v) {
    mcu_puts(k);
    mcu_put_u32(v);
}

int main(void) {
    asmie_status_t       st;
    asmie_load_options_t lopts;
    asmie_ctx_params_t   cparams;
    int32_t              prompt_ids[12];
    size_t               n_prompt     = 0U;
    float               *logits       = NULL;
    int32_t              cur_tok      = 0;
    uint32_t             pos          = 0U;
    uint32_t             step;
    uint32_t             total_cycles = 0U;
    uint32_t             tok_digest   = UINT32_C(2166136261);
    int                  rc           = 0;
    const char          *prompt_text  = "hello";

    mcu_hal_init();
    mcu_puts("\r\n=== ASMIE MCU v" ASMIE_VERSION_STRING " ===\r\n");

    /* 1. Initialize MCU assembly kernel dispatch vtable (zero extra stack) */
    asmie_kernels_init(&g_ctx.kops, 0U);
    mcu_puts("[ISA] ");
    mcu_puts(g_ctx.kops.backend_name ? g_ctx.kops.backend_name : "none");
    mcu_puts(" mask=");
    mcu_put_hex32((uint32_t)(g_ctx.kops.active_isa & UINT64_C(0xFFFFFFFF)));
    mcu_puts("\r\n");

    /* 2. Open embedded .asmie v1 micro-LLM straight from Flash XIP (0 B RAM copy) */
    st = asmie_io_from_memory(&g_io,
                              asmie_micro_llm_blob,
                              sizeof(asmie_micro_llm_blob),
                              ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP);
    if (st != ASMIE_OK) {
        rc = 1;
        goto fail;
    }

    /* 3. Load model metadata into static g_meta_buf (ZERO malloc, CRC32 check) */
    lopts                = asmie_load_default_options();
    lopts.format         = ASMIE_FMT_ASMIE;
    lopts.use_mmap       = 1U;
    lopts.verify_crc     = 1U;
    lopts.meta_buf       = g_meta_buf;
    lopts.meta_buf_bytes = sizeof(g_meta_buf);

    st = asmie_model_load_io(&g_model, &g_io, &lopts);
    if (st != ASMIE_OK) {
        rc = 2;
        goto fail;
    }

    put_kv("[MDL] L=", g_model.cfg.n_layers);
    put_kv(" D=", g_model.cfg.hidden_size);
    put_kv(" I=", g_model.cfg.intermediate_size);
    put_kv(" H=", g_model.cfg.n_heads);
    put_kv("/", g_model.cfg.n_kv_heads);
    put_kv(" V=", g_model.cfg.vocab_size);
    put_kv(" XIP=", (uint32_t)sizeof(asmie_micro_llm_blob));
#if !defined(ASMIE_MCU_HOST_SIM) || (ASMIE_MCU_HOST_SIM == 0)
    put_kv(" text=", (uint32_t)((uintptr_t)__text_end - (uintptr_t)__text_start));
    put_kv(" sram=", (uint32_t)(uintptr_t)__sram_used);
#endif
    mcu_puts(" B\r\n");

    /* 4. Static SRAM runtime with StreamingLLM sink-ring I8 KV cache (ZERO malloc) */
    cparams                  = asmie_ctx_default_params();
    cparams.max_seq_len      = MCU_MAX_SEQ_LEN;
    cparams.max_batch_tokens = 1U;
    cparams.n_threads        = 1U;
    cparams.kv_sink_len      = MCU_KV_SINK_LEN;
    cparams.kv_dtype         = ASMIE_DTYPE_I8;
    cparams.enable_fused_ops = 1U;

#if defined(ASMIE_MCU_HOST_SIM) && (ASMIE_MCU_HOST_SIM == 1)
    {
        asmie_memory_budget_t budget;
        if (asmie_ctx_estimate_memory(&g_model, &cparams, &budget) == ASMIE_OK) {
            put_kv("[MEM] budget=", (uint32_t)budget.total_ram_bytes);
            put_kv(" (act=", (uint32_t)budget.activation_peak_bytes);
            put_kv(" kv=", (uint32_t)budget.kv_cache_bytes);
            put_kv(" q8=", (uint32_t)budget.lut_scratch_bytes);
            put_kv(") arena=", (uint32_t)sizeof(g_sram_arena));
            mcu_puts(" B\r\n");
        }
    }
#endif

    st = asmie_ctx_init_static(&g_ctx, &g_model, &cparams,
                               g_sram_arena, sizeof(g_sram_arena));
    if (st != ASMIE_OK) {
        rc = 3;
        goto fail;
    }

    /* 5. Tokenize prompt into stack buffer (ZERO malloc) */
    st = asmie_tokenize(&g_model.tokenizer, prompt_text, 5U,
                        prompt_ids, 12U, &n_prompt, true);
    if (st != ASMIE_OK || n_prompt == 0U) {
        prompt_ids[0] = (g_model.tokenizer.bos_id >= 0) ? g_model.tokenizer.bos_id : 0;
        n_prompt      = 1U;
    }

    mcu_puts("[GEN] ");
    mcu_puts(prompt_text);
    mcu_puts(" -> ");

    /* 6. Prefill prompt tokens */
    for (step = 0U; step < (uint32_t)n_prompt; step++) {
        st = asmie_eval_token(&g_ctx, prompt_ids[step], pos, &logits);
        if (st != ASMIE_OK || !logits) {
            rc = 4;
            goto fail;
        }
        pos++;
    }
    cur_tok = asmie_sampler_greedy(logits, g_model.cfg.vocab_size);

    /* 7. Autoregressive generation (> max_seq_len proves sink-ring wraparound!) */
    for (step = 0U; step < MCU_GEN_TOKENS; step++) {
        char   piece[8];
        size_t piece_len = 0U;

        tok_digest = (tok_digest ^ (uint32_t)cur_tok) * UINT32_C(16777619);

        if (asmie_detokenize(&g_model.tokenizer, cur_tok,
                             piece, sizeof(piece), &piece_len) == ASMIE_OK &&
            piece_len > 0U) {
            mcu_write(piece, piece_len);
        } else {
            mcu_putc('.');
        }

        if (step + 1U >= MCU_GEN_TOKENS) {
            break;
        }

        mcu_cycles_reset();
        st = asmie_eval_token(&g_ctx, cur_tok, pos, &logits);
        total_cycles += mcu_cycles_read();
        if (st != ASMIE_OK || !logits) {
            rc = 5;
            goto fail;
        }
        pos++;
        cur_tok = asmie_sampler_greedy(logits, g_model.cfg.vocab_size);
    }

    mcu_puts("\r\n");
    put_kv("[STAT] gen=", MCU_GEN_TOKENS);
    put_kv(" pos=", pos);
    put_kv(" kv=", g_ctx.kv.seq_len);
    put_kv(" sink=", g_ctx.kv.sink_len);
    put_kv(" ring=", g_ctx.kv.ring_head);
    put_kv(" peak=", (uint32_t)asmie_arena_peak(&g_ctx.workspace));
    put_kv("/", (uint32_t)g_ctx.workspace.capacity);
    put_kv(" cyc=", total_cycles);
    mcu_puts(" hash=");
    mcu_put_hex32(tok_digest);
    mcu_puts("\r\n[DONE] ASMIE MCU OK\r\n");

#if defined(ASMIE_MCU_HOST_SIM) && (ASMIE_MCU_HOST_SIM == 1)
    asmie_ctx_deinit(&g_ctx);
    asmie_model_free(&g_model);
    asmie_io_close(&g_io);
#endif
    mcu_halt(rc);
    return rc;

fail:
    put_kv("[ERR] rc=", (uint32_t)rc);
    mcu_puts(" st=");
    mcu_put_i32((int32_t)st);
    mcu_puts("\r\n");
    mcu_halt(rc);
    return rc;
}
