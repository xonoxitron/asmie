/*
 * ASMIE - Assembly Inference Engine
 * Example 07: Strict Zero-Malloc Embedded / RTOS / Flash-XIP Deployment
 *
 * ZERO `malloc()`, ZERO `calloc()`, ZERO `free()` anywhere in the lifecycle!
 * Demonstrates the exact bare-metal MCU / RTOS / avionics deployment pattern:
 *   1. Static-liveness memory aliasing (`asmie_liveness_plan` + `asmie_liveness_verify`)
 *   2. Execute-In-Place (XIP) load directly from a fixed ROM/Flash byte array
 *      via `asmie_io_from_memory` (0 bytes copied for weights!)
 *   3. Static metadata arena (`opts.meta_buf`) -> `model.owns_meta == 0`
 *   4. Deterministic pre-allocation RAM budget (`asmie_ctx_estimate_memory`)
 *   5. Fixed static SRAM workspace initialization (`asmie_ctx_init_static`)
 *      with I8 KV cache + StreamingLLM attention-sink ring wraparound
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/07_zero_malloc_embedded/zero_malloc_static.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/zero_malloc_static
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Fixed static buffers (BSS / simulated Flash ROM + SRAM; ZERO heap!) */
#define SIM_FLASH_ROM_CAP  (2U * 1024U * 1024U)
#define SIM_META_SRAM_CAP  (64U * 1024U)
#define SIM_RUN_SRAM_CAP   (1024U * 1024U)

static uint8_t       s_flash_rom[SIM_FLASH_ROM_CAP] ASMIE_ALIGN(64);
static uint8_t       s_meta_sram[SIM_META_SRAM_CAP] ASMIE_ALIGN(64);
static uint8_t       s_run_sram[SIM_RUN_SRAM_CAP]   ASMIE_ALIGN(64);
static asmie_io_t    s_io;
static asmie_model_t s_model;
static asmie_ctx_t   s_ctx;

static int parse_u32(const char *s, uint32_t *out) {
    char *end = NULL;
    unsigned long long val;
    if (!s || s[0] == '\0' || s[0] == '-') {
        return 0;
    }
    errno = 0;
    val = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || val > (unsigned long long)UINT32_MAX) {
        return 0;
    }
    *out = (uint32_t)val;
    return 1;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 07: Strict Zero-Malloc Embedded / RTOS / Flash-XIP Pattern\n\n"
        "Usage: %s --model <model.asmie> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>     Native .asmie v1 model (<= 2 MiB; e.g. mcu_micro_llm.asmie)\n"
        "  -p, --prompt <text>    Input prompt (default: \"hello\")\n"
        "  -n, --max-tokens <N>   Tokens to generate (> ring-cap proves wrap! default: 40)\n"
        "  --ring-cap <N>         Fixed I8 KV ring slots (default: 32)\n"
        "  --sink-len <N>         Pinned StreamingLLM sink slots (default: 4)\n"
        "  -h, --help             Show this help message\n",
        prog);
}

/* Demonstrate static-liveness tensor aliasing and formal zero-overlap verification. */
static int demo_liveness_planner(void) {
    asmie_liveness_buf_t graph[8] = {
        /* id, first_op, last_op, align, size_bytes, offset_out */
        {0U, 0U, 9U, 16U,  256U, ASMIE_LIVENESS_OFFSET_INVALID}, /* x (residual stream) */
        {1U, 1U, 8U, 16U,  256U, ASMIE_LIVENESS_OFFSET_INVALID}, /* xb (norm buffer)    */
        {2U, 2U, 4U, 16U,  256U, ASMIE_LIVENESS_OFFSET_INVALID}, /* Q projection        */
        {3U, 2U, 3U, 16U,  128U, ASMIE_LIVENESS_OFFSET_INVALID}, /* K (dead after KV)   */
        {4U, 2U, 3U, 16U,  128U, ASMIE_LIVENESS_OFFSET_INVALID}, /* V (dead after KV)   */
        {5U, 4U, 5U, 16U,  256U, ASMIE_LIVENESS_OFFSET_INVALID}, /* Attn output         */
        {6U, 6U, 8U, 16U,  512U, ASMIE_LIVENESS_OFFSET_INVALID}, /* FFN gate (aliases Q/K/V!) */
        {7U, 6U, 7U, 16U,  512U, ASMIE_LIVENESS_OFFSET_INVALID}  /* FFN up   (aliases Attn!)  */
    };
    const size_t n_bufs = sizeof(graph) / sizeof(graph[0]);
    size_t raw_total = 0U;
    size_t peak_bytes = 0U;
    size_t idx;

    for (idx = 0U; idx < n_bufs; idx++) {
        raw_total += graph[idx].size_bytes;
    }

    asmie_status_t st = asmie_liveness_plan(graph, n_bufs, &peak_bytes);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_liveness_plan failed: %s\n", asmie_status_str(st));
        return 0;
    }

    st = asmie_liveness_verify(graph, n_bufs, peak_bytes);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_liveness_verify failed: %s\n", asmie_status_str(st));
        return 0;
    }

    double saved_pct = (raw_total > 0U)
                           ? (100.0 * (double)(raw_total - peak_bytes) / (double)raw_total)
                           : 0.0;
    printf("[LIVENESS] Planned & formally verified %zu tensors: raw=%zu B -> aliased peak=%zu B (%.1f%% SRAM saved!)\n",
           n_bufs, raw_total, peak_bytes, saved_pct);
    return 1;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt     = "hello";
    uint32_t    max_tokens = 40U;
    uint32_t    ring_cap   = 32U;
    uint32_t    sink_len   = 4U;
    int         arg_i;

    for (arg_i = 1; arg_i < argc; arg_i++) {
        const char *a = argv[arg_i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && arg_i + 1 < argc) {
            model_path = argv[++arg_i];
        } else if ((strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) && arg_i + 1 < argc) {
            prompt = argv[++arg_i];
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &max_tokens) || max_tokens == 0U) {
                fprintf(stderr, "Error: invalid --max-tokens\n");
                return 2;
            }
        } else if (strcmp(a, "--ring-cap") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &ring_cap) || ring_cap == 0U) {
                fprintf(stderr, "Error: invalid --ring-cap\n");
                return 2;
            }
        } else if (strcmp(a, "--sink-len") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &sink_len)) {
                fprintf(stderr, "Error: invalid --sink-len\n");
                return 2;
            }
        } else {
            fprintf(stderr, "Error: unknown or incomplete option '%s'\n", a);
            print_help(argv[0]);
            return 2;
        }
    }

    if (!model_path) {
        fprintf(stderr, "Error: --model <model.asmie> is required\n");
        print_help(argv[0]);
        return 2;
    }
    if (sink_len >= ring_cap) {
        fprintf(stderr, "Error: --sink-len (%u) must be < --ring-cap (%u)\n",
                (unsigned)sink_len, (unsigned)ring_cap);
        return 2;
    }

    printf("=== ASMIE Zero-Malloc Embedded / RTOS Flash-XIP Demo ===\n");

    /* 1. Static-liveness memory planner & formal verification */
    if (!demo_liveness_planner()) {
        return 1;
    }

    /* 2. Simulate Flash ROM image by reading .asmie directly into static ROM array */
    FILE *fp = fopen(model_path, "rb");
    if (!fp) {
        fprintf(stderr, "Error: cannot open '%s'\n", model_path);
        return 1;
    }
    (void)fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    rewind(fp);
    if (fsz <= 64L || (size_t)fsz > sizeof(s_flash_rom)) {
        fprintf(stderr, "Error: ROM file size %ld invalid (must be 65..%zu bytes)\n",
                fsz, sizeof(s_flash_rom));
        (void)fclose(fp);
        return 1;
    }
    size_t rom_bytes = fread(s_flash_rom, 1U, (size_t)fsz, fp);
    (void)fclose(fp);
    if (rom_bytes != (size_t)fsz) {
        fprintf(stderr, "Error: short read loading ROM image\n");
        return 1;
    }

    /* 3. Bind XIP IO directly over static ROM array (zero weight copy!) */
    memset(&s_io, 0, sizeof(s_io));
    asmie_status_t st = asmie_io_from_memory(&s_io, s_flash_rom, rom_bytes,
                                             ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_io_from_memory failed: %s\n", asmie_status_str(st));
        return 1;
    }

    /* 4. Load model metadata into fixed static s_meta_sram (ZERO malloc!) */
    asmie_load_options_t lopts = asmie_load_default_options();
    lopts.format         = ASMIE_FMT_ASMIE;
    lopts.use_mmap       = 1U;
    lopts.verify_crc     = 1U;
    lopts.meta_buf       = s_meta_sram;
    lopts.meta_buf_bytes = sizeof(s_meta_sram);

    memset(&s_model, 0, sizeof(s_model));
    st = asmie_model_load_io(&s_model, &s_io, &lopts);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: zero-malloc asmie_model_load_io failed: %s\n",
                asmie_status_str(st));
        asmie_io_close(&s_io);
        return 1;
    }
    if (s_model.owns_meta != 0U) {
        fprintf(stderr, "Error: model unexpectedly allocated heap metadata!\n");
        asmie_model_free(&s_model);
        asmie_io_close(&s_io);
        return 1;
    }

    printf("[FLASH-XIP] Mounted %zu B ROM in-place | dtype=%s | L=%u D=%u V=%u | owns_meta=%u\n",
           rom_bytes,
           asmie_dtype_name(s_model.cfg.weight_dtype),
           (unsigned)s_model.cfg.n_layers,
           (unsigned)s_model.cfg.hidden_size,
           (unsigned)s_model.cfg.vocab_size,
           (unsigned)s_model.owns_meta);

    /* 5. Compute deterministic RAM budget BEFORE initializing runtime */
    asmie_ctx_params_t cparams = asmie_ctx_default_params();
    cparams.max_seq_len      = ring_cap;
    cparams.max_batch_tokens = 1U;
    cparams.n_threads        = 1U;
    cparams.kv_sink_len      = sink_len;
    cparams.kv_dtype         = ASMIE_DTYPE_I8;
    cparams.enable_fused_ops = 1U;

    asmie_memory_budget_t budget;
    memset(&budget, 0, sizeof(budget));
    st = asmie_ctx_estimate_memory(&s_model, &cparams, &budget);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_estimate_memory failed: %s\n", asmie_status_str(st));
        asmie_model_free(&s_model);
        asmie_io_close(&s_io);
        return 1;
    }

    printf("[BUDGET] Deterministic SRAM: total=%zu B (act=%zu B, kv_i8=%zu B, quant/lut=%zu B)\n",
           budget.total_ram_bytes,
           budget.activation_peak_bytes,
           budget.kv_cache_bytes,
           budget.lut_scratch_bytes);

    if (budget.total_ram_bytes > sizeof(s_run_sram)) {
        fprintf(stderr, "Error: model RAM budget %zu exceeds static s_run_sram (%zu B)\n",
                budget.total_ram_bytes, sizeof(s_run_sram));
        asmie_model_free(&s_model);
        asmie_io_close(&s_io);
        return 1;
    }

    /* 6. Zero-malloc static context initialization over fixed s_run_sram */
    memset(&s_ctx, 0, sizeof(s_ctx));
    st = asmie_ctx_init_static(&s_ctx, &s_model, &cparams, s_run_sram, sizeof(s_run_sram));
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_init_static failed: %s\n", asmie_status_str(st));
        asmie_model_free(&s_model);
        asmie_io_close(&s_io);
        return 1;
    }
    if (s_ctx.owns_backing_ram != 0U || s_ctx.owns_tp != 0U) {
        fprintf(stderr, "Error: static context allocated dynamic resources!\n");
        asmie_ctx_deinit(&s_ctx);
        asmie_model_free(&s_model);
        asmie_io_close(&s_io);
        return 1;
    }

    /* 7. Zero-malloc tokenization + autoregressive loop crossing ring wraparound */
    int32_t prompt_ids[32];
    size_t  n_prompt = 0U;
    st = asmie_tokenize(&s_model.tokenizer, prompt, strlen(prompt),
                        prompt_ids, sizeof(prompt_ids) / sizeof(prompt_ids[0]),
                        &n_prompt, true);
    if (st != ASMIE_OK || n_prompt == 0U) {
        prompt_ids[0] = (s_model.tokenizer.bos_id >= 0) ? s_model.tokenizer.bos_id : 0;
        n_prompt      = 1U;
    }

    float   *logits = NULL;
    uint32_t pos    = 0U;
    size_t   pi;
    for (pi = 0U; pi < n_prompt; pi++) {
        st = asmie_eval_token(&s_ctx, prompt_ids[pi], pos, &logits);
        if (st != ASMIE_OK || !logits) {
            fprintf(stderr, "Error: prefill failed at pos=%u: %s\n",
                    (unsigned)pos, asmie_status_str(st));
            asmie_ctx_deinit(&s_ctx);
            asmie_model_free(&s_model);
            asmie_io_close(&s_io);
            return 1;
        }
        pos++;
    }

    printf("[GEN] Prompt=\"%s\" -> ", prompt);
    int32_t  cur_tok = asmie_sampler_greedy(logits, s_model.cfg.vocab_size);
    uint32_t step;
    for (step = 0U; step < max_tokens; step++) {
        char   piece[32];
        size_t plen = 0U;
        if (asmie_detokenize(&s_model.tokenizer, cur_tok,
                             piece, sizeof(piece), &plen) == ASMIE_OK && plen > 0U) {
            (void)fwrite(piece, 1U, plen, stdout);
        }
        if (step + 1U >= max_tokens) {
            break;
        }
        st = asmie_eval_token(&s_ctx, cur_tok, pos, &logits);
        if (st != ASMIE_OK || !logits) {
            fprintf(stderr, "\nError: decode failed at step=%u: %s\n",
                    (unsigned)step, asmie_status_str(st));
            asmie_ctx_deinit(&s_ctx);
            asmie_model_free(&s_model);
            asmie_io_close(&s_io);
            return 1;
        }
        pos++;
        cur_tok = asmie_sampler_greedy(logits, s_model.cfg.vocab_size);
    }
    printf("\n");

    int wrapped = (s_ctx.kv.total_seen > (uint64_t)s_ctx.kv.max_seq_len);
    printf("[VERIFY] ZERO heap allocations! backend=%s | gen=%u tok | total_seen=%llu | "
           "kv_i8=%u/%u (sink=%u, ring_head=%u, wrapped=%s) | arena_peak=%zu B\n",
           s_ctx.kops.backend_name ? s_ctx.kops.backend_name : "portable-c99",
           (unsigned)max_tokens,
           (unsigned long long)s_ctx.kv.total_seen,
           (unsigned)s_ctx.kv.seq_len,
           (unsigned)s_ctx.kv.max_seq_len,
           (unsigned)s_ctx.kv.sink_len,
           (unsigned)s_ctx.kv.ring_head,
           wrapped ? "YES" : "NO",
           asmie_arena_peak(&s_ctx.workspace));

    asmie_ctx_deinit(&s_ctx);
    asmie_model_free(&s_model);
    asmie_io_close(&s_io);
    return 0;
}
