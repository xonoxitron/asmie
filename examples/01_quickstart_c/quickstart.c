/*
 * ASMIE - Assembly Inference Engine
 * Example 01: Quickstart C99 Streaming Inference
 *
 * Demonstrates the minimal end-to-end C99 API:
 *   1. Inspect host CPU architecture and detected SIMD/ISA features
 *   2. Auto-detect & load ANY model format (.asmie, GGUF, SafeTensors, ONNX, llama2.c)
 *   3. Create a deterministic execution context (automatic assembly backend dispatch)
 *   4. Stream generated tokens live with TTFT and throughput (tok/s) telemetry
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/01_quickstart_c/quickstart.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/quickstart
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct stream_metrics_s {
    uint64_t t_start_ns;
    uint64_t t_first_tok_ns;
    uint32_t token_count;
} stream_metrics_t;

static int on_stream_token(int32_t token_id, const char *piece,
                           size_t piece_len, void *user_ctx) {
    stream_metrics_t *m = (stream_metrics_t *)user_ctx;
    ASMIE_UNUSED(token_id);

    if (m->token_count == 0U) {
        m->t_first_tok_ns = asmie_time_ns();
    }
    m->token_count++;

    if (piece && piece_len > 0U) {
        (void)fwrite(piece, 1U, piece_len, stdout);
        (void)fflush(stdout);
    }
    return 0; /* Return non-zero to stop generation early */
}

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

static int parse_f32(const char *s, float *out) {
    char *end = NULL;
    double val;
    if (!s || s[0] == '\0') {
        return 0;
    }
    errno = 0;
    val = strtod(s, &end);
    if (errno == ERANGE || !end || *end != '\0' || !isfinite(val)) {
        return 0;
    }
    *out = (float)val;
    return 1;
}

static int parse_kv_dtype(const char *s, asmie_dtype_t *out) {
    if (strcmp(s, "f32") == 0)  { *out = ASMIE_DTYPE_F32;  return 1; }
    if (strcmp(s, "f16") == 0)  { *out = ASMIE_DTYPE_F16;  return 1; }
    if (strcmp(s, "i8") == 0)   { *out = ASMIE_DTYPE_I8;   return 1; }
    if (strcmp(s, "q8_0") == 0) { *out = ASMIE_DTYPE_Q8_0; return 1; }
    if (strcmp(s, "q4_0") == 0) { *out = ASMIE_DTYPE_Q4_0; return 1; }
    return 0;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 01: Quickstart C99 Streaming Inference\n\n"
        "Usage: %s --model <path> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>        Model path (.asmie, .gguf, .safetensors, .onnx, .bin)\n"
        "  -p, --prompt <text>       Input prompt (default: \"Hello ASMIE\")\n"
        "  -n, --max-tokens <N>      Maximum tokens to generate (default: 32)\n"
        "  --temp <float>            Sampling temperature; 0 = greedy (default: 0.0)\n"
        "  -t, --threads <N>         Worker threads; 0 = auto (default: 0)\n"
        "  --kv-dtype <dtype>        KV cache dtype: f32|f16|i8|q8_0|q4_0 (default: f16)\n"
        "  -h, --help                Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char   *model_path = NULL;
    const char   *prompt     = "Hello ASMIE";
    uint32_t      max_tokens = 32U;
    uint32_t      n_threads  = 0U;
    float         temp       = 0.0f;
    asmie_dtype_t kv_dtype   = ASMIE_DTYPE_F16;
    int           arg_i;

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
            if (!parse_u32(argv[++arg_i], &max_tokens)) {
                fprintf(stderr, "Error: invalid --max-tokens value\n");
                return 2;
            }
        } else if (strcmp(a, "--temp") == 0 && arg_i + 1 < argc) {
            if (!parse_f32(argv[++arg_i], &temp) || temp < 0.0f) {
                fprintf(stderr, "Error: invalid --temp value\n");
                return 2;
            }
        } else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &n_threads)) {
                fprintf(stderr, "Error: invalid --threads value\n");
                return 2;
            }
        } else if (strcmp(a, "--kv-dtype") == 0 && arg_i + 1 < argc) {
            if (!parse_kv_dtype(argv[++arg_i], &kv_dtype)) {
                fprintf(stderr, "Error: invalid --kv-dtype (expected f32|f16|i8|q8_0|q4_0)\n");
                return 2;
            }
        } else {
            fprintf(stderr, "Error: unknown or incomplete option '%s'\n", a);
            print_help(argv[0]);
            return 2;
        }
    }

    if (!model_path) {
        fprintf(stderr, "Error: --model <path> is required\n");
        print_help(argv[0]);
        return 2;
    }

    /* 1. Query host CPU & ISA features */
    asmie_cpu_info_t ci;
    asmie_cpu_get_info(&ci);
    printf("[ASMIE v%s] CPU: %s | cores=%u | VLEN=%uB | ISA=0x%016llx\n",
           ASMIE_VERSION_STRING,
           ci.arch_name[0] ? ci.arch_name : "generic",
           (unsigned)ci.num_cores,
           (unsigned)ci.vlen_bytes,
           (unsigned long long)ci.isa_flags);

    /* 2. Auto-detect format and load model (zero-copy mmap/XIP when available) */
    asmie_load_options_t lopts = asmie_load_default_options();
    lopts.format     = ASMIE_FMT_AUTO;
    lopts.use_mmap   = 1U;
    lopts.verify_crc = 1U;

    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_file(&model, model_path, &lopts);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed to load '%s': %s (%d)\n",
                model_path, asmie_status_str(st), (int)st);
        return 1;
    }

    printf("[MODEL] format=%s | dtype=%s | L=%u D=%u FFN=%u H=%u/%u V=%u | size=%.1f KiB\n",
           asmie_format_name((asmie_format_t)model.format_id),
           asmie_dtype_name(model.cfg.weight_dtype),
           (unsigned)model.cfg.n_layers,
           (unsigned)model.cfg.hidden_size,
           (unsigned)model.cfg.intermediate_size,
           (unsigned)model.cfg.n_heads,
           (unsigned)(model.cfg.n_kv_heads ? model.cfg.n_kv_heads : model.cfg.n_heads),
           (unsigned)model.cfg.vocab_size,
           (double)model.io.size / 1024.0);

    /* 3. Create execution context with automatic assembly backend dispatch */
    asmie_ctx_params_t cparams = asmie_ctx_default_params();
    cparams.n_threads = n_threads;
    cparams.kv_dtype  = kv_dtype;

    asmie_ctx_t *ctx = NULL;
    st = asmie_ctx_create(&ctx, &model, &cparams);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_create failed: %s (%d)\n",
                asmie_status_str(st), (int)st);
        asmie_model_free(&model);
        return 1;
    }

    printf("[BACKEND] %s | kv=%s | peak_ram=%.1f KiB\n",
           ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
           asmie_dtype_name(ctx->kv.kv_dtype),
           (double)ctx->perf.peak_ram_bytes / 1024.0);

    /* 4. Stream generated tokens with TTFT & throughput telemetry */
    stream_metrics_t metrics;
    memset(&metrics, 0, sizeof(metrics));
    metrics.t_start_ns = asmie_time_ns();

    asmie_gen_params_t gparams = asmie_gen_default_params();
    gparams.max_new_tokens      = max_tokens;
    gparams.sampler.temperature = temp;
    gparams.sampler.seed        = UINT64_C(42);
    gparams.on_token            = on_stream_token;
    gparams.user_ctx            = &metrics;

    printf("[PROMPT] %s\n[OUTPUT] ", prompt);
    (void)fflush(stdout);

    st = asmie_generate_text(ctx, prompt, strlen(prompt), &gparams);
    uint64_t t_end_ns = asmie_time_ns();
    printf("\n");

    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_generate_text failed: %s (%d)\n",
                asmie_status_str(st), (int)st);
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    double total_ms = (t_end_ns >= metrics.t_start_ns)
                          ? ((double)(t_end_ns - metrics.t_start_ns) * 1e-6)
                          : 0.0;
    double ttft_ms  = (metrics.token_count > 0U && metrics.t_first_tok_ns >= metrics.t_start_ns)
                          ? ((double)(metrics.t_first_tok_ns - metrics.t_start_ns) * 1e-6)
                          : total_ms;
    double decode_s = (metrics.token_count > 1U && t_end_ns > metrics.t_first_tok_ns)
                          ? ((double)(t_end_ns - metrics.t_first_tok_ns) * 1e-9)
                          : (total_ms * 1e-3);
    double tok_s    = (decode_s > 0.0 && metrics.token_count > 0U)
                          ? ((double)(metrics.token_count > 1U ? (metrics.token_count - 1U)
                                                               : metrics.token_count) / decode_s)
                          : 0.0;

    printf("[METRICS] generated=%u tok | TTFT=%.2f ms | total=%.2f ms | decode=%.1f tok/s | "
           "prompt_tok=%llu eval_tok=%llu\n",
           (unsigned)metrics.token_count,
           ttft_ms,
           total_ms,
           tok_s,
           (unsigned long long)ctx->perf.prompt_tokens,
           (unsigned long long)ctx->perf.eval_tokens);

    asmie_ctx_destroy(ctx);
    asmie_model_free(&model);
    return 0;
}
