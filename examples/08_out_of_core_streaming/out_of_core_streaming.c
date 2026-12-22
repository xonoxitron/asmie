/*
 * ASMIE - Assembly Inference Engine
 * Example 08: Out-of-Core Layer Streaming (70B–671B+ Oversized Model Pattern)
 *
 * Demonstrates running models larger than available RAM:
 *   - Opens the same checkpoint in BOTH:
 *       Mode A: Standard OS `mmap` (`use_mmap=1, stream_layers=0`)
 *       Mode B: Out-of-Core Layer Streaming (`use_mmap=0, stream_layers=1`)
 *   - Compares deterministic peak RAM vs total model weight size
 *   - Runs identical autoregressive generation on both contexts, logs total
 *     `bytes_streamed`, and proves exact logit parity (`max_abs_diff < 1e-6`)
 *     and 100% identical generated tokens!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/08_out_of_core_streaming/out_of_core_streaming.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/out_of_core_streaming
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
        "ASMIE Example 08: Out-of-Core Layer Streaming (70B-671B+ RAM-Constrained Pattern)\n\n"
        "Usage: %s --model <path> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>      Model path (.asmie, .gguf, .safetensors, .onnx, .bin)\n"
        "  -p, --prompt <text>     Input prompt (default: \"Hello ASMIE\")\n"
        "  -n, --max-tokens <N>    Greedy tokens to compare (default: 16)\n"
        "  -t, --threads <N>       Worker threads (default: 1)\n"
        "  -h, --help              Show this help message\n",
        prog);
}

static float max_abs_diff_f32(const float *a, const float *b, uint32_t n) {
    float md = 0.0f;
    uint32_t i;
    for (i = 0U; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            return (float)HUGE_VAL;
        }
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt     = "Hello ASMIE";
    uint32_t    max_tokens = 16U;
    uint32_t    n_threads  = 1U;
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
        } else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &n_threads)) {
                fprintf(stderr, "Error: invalid --threads\n");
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

    /* Mode A: Standard zero-copy mmap */
    asmie_load_options_t lo_mmap = asmie_load_default_options();
    lo_mmap.use_mmap      = 1U;
    lo_mmap.stream_layers = 0U;
    lo_mmap.verify_crc    = 1U;

    asmie_model_t m_mmap;
    memset(&m_mmap, 0, sizeof(m_mmap));
    asmie_status_t st = asmie_model_load_file(&m_mmap, model_path, &lo_mmap);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: mmap load failed: %s\n", asmie_status_str(st));
        return 1;
    }

    /* Mode B: Out-of-core layer streaming (never keeps full model resident in RAM!) */
    asmie_load_options_t lo_stream = asmie_load_default_options();
    lo_stream.use_mmap      = 0U;
    lo_stream.stream_layers = 1U;
    lo_stream.verify_crc    = 1U;

    asmie_model_t m_stream;
    memset(&m_stream, 0, sizeof(m_stream));
    st = asmie_model_load_file(&m_stream, model_path, &lo_stream);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: stream_layers load failed: %s\n", asmie_status_str(st));
        asmie_model_free(&m_mmap);
        return 1;
    }

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len      = (m_mmap.cfg.max_seq_len > 64U) ? 64U : m_mmap.cfg.max_seq_len;
    cp.max_batch_tokens = 1U;
    cp.n_threads        = n_threads;
    cp.kv_dtype         = ASMIE_DTYPE_F32;

    asmie_memory_budget_t b_mmap, b_stream;
    memset(&b_mmap, 0, sizeof(b_mmap));
    memset(&b_stream, 0, sizeof(b_stream));
    (void)asmie_ctx_estimate_memory(&m_mmap, &cp, &b_mmap);
    (void)asmie_ctx_estimate_memory(&m_stream, &cp, &b_stream);

    printf("=== ASMIE Out-of-Core Layer Streaming vs Mmap Parity ===\n");
    printf("  Model File      : %s (%s, %llu B / %.1f KiB)\n",
           model_path,
           asmie_dtype_name(m_mmap.cfg.weight_dtype),
           (unsigned long long)m_mmap.io.size,
           (double)m_mmap.io.size / 1024.0);
    printf("  Mmap RAM Budget : total=%zu B (weights mapped via VM: %llu B)\n",
           b_mmap.total_ram_bytes, (unsigned long long)m_mmap.io.size);
    printf("  Stream Budget   : total=%zu B (staging=%zu B, act=%zu B, kv=%zu B)\n",
           b_stream.total_ram_bytes,
           b_stream.stream_buf_bytes,
           b_stream.activation_peak_bytes,
           b_stream.kv_cache_bytes);

    asmie_ctx_t *ctx_m = NULL;
    asmie_ctx_t *ctx_s = NULL;
    st = asmie_ctx_create(&ctx_m, &m_mmap, &cp);
    if (st == ASMIE_OK) {
        st = asmie_ctx_create(&ctx_s, &m_stream, &cp);
    }
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_create failed: %s\n", asmie_status_str(st));
        asmie_ctx_destroy(ctx_m);
        asmie_ctx_destroy(ctx_s);
        asmie_model_free(&m_stream);
        asmie_model_free(&m_mmap);
        return 1;
    }

    int32_t prompt_ids[64];
    size_t  n_prompt = 0U;
    st = asmie_tokenize(&m_mmap.tokenizer, prompt, strlen(prompt),
                        prompt_ids, sizeof(prompt_ids) / sizeof(prompt_ids[0]),
                        &n_prompt, true);
    if (st != ASMIE_OK || n_prompt == 0U) {
        prompt_ids[0] = (m_mmap.tokenizer.bos_id >= 0) ? m_mmap.tokenizer.bos_id : 0;
        n_prompt      = 1U;
    }
    if (n_prompt + max_tokens >= cp.max_seq_len) {
        if (cp.max_seq_len > max_tokens + 1U) {
            n_prompt = (size_t)(cp.max_seq_len - max_tokens - 1U);
        } else {
            n_prompt = 1U;
        }
    }

    float   *log_m = NULL;
    float   *log_s = NULL;
    float    worst_diff = 0.0f;
    uint32_t V = m_mmap.cfg.vocab_size;
    uint32_t pos = 0U;
    int      all_ok = 1;
    uint64_t t_s0 = asmie_time_ns();

    /* Step-by-step prefill comparison */
    {
        size_t pi;
        for (pi = 0U; pi < n_prompt; pi++) {
            if (asmie_eval_token(ctx_m, prompt_ids[pi], pos, &log_m) != ASMIE_OK ||
                asmie_eval_token(ctx_s, prompt_ids[pi], pos, &log_s) != ASMIE_OK) {
                all_ok = 0;
                break;
            }
            float d = max_abs_diff_f32(log_m, log_s, V);
            if (d > worst_diff) worst_diff = d;
            pos++;
        }
    }

    /* Step-by-step greedy decode comparison */
    int32_t tok_m = all_ok ? asmie_sampler_greedy(log_m, V) : 0;
    int32_t tok_s = all_ok ? asmie_sampler_greedy(log_s, V) : 0;
    uint32_t tok_matches = 0U;
    uint32_t step;

    for (step = 0U; step < max_tokens && all_ok; step++) {
        if (tok_m == tok_s) {
            tok_matches++;
        } else {
            fprintf(stderr, "Error: token divergence at step %u: mmap=%d vs stream=%d\n",
                    (unsigned)step, (int)tok_m, (int)tok_s);
            all_ok = 0;
            break;
        }
        if (step + 1U >= max_tokens || pos >= cp.max_seq_len) {
            break;
        }
        if (asmie_eval_token(ctx_m, tok_m, pos, &log_m) != ASMIE_OK ||
            asmie_eval_token(ctx_s, tok_s, pos, &log_s) != ASMIE_OK) {
            all_ok = 0;
            break;
        }
        float d = max_abs_diff_f32(log_m, log_s, V);
        if (d > worst_diff) worst_diff = d;
        pos++;
        tok_m = asmie_sampler_greedy(log_m, V);
        tok_s = asmie_sampler_greedy(log_s, V);
    }
    uint64_t t_s1 = asmie_time_ns();

    double elapsed_ms = (t_s1 >= t_s0) ? ((double)(t_s1 - t_s0) * 1e-6) : 0.0;
    int streamed_ok = (ctx_s->perf.bytes_streamed > 0U);
    int parity_ok   = all_ok && (worst_diff < 1e-6f) && (tok_matches == max_tokens) && streamed_ok;

    printf("[RESULT] Compared %zu prompt + %u generated tokens in %.2f ms\n",
           n_prompt, (unsigned)tok_matches, elapsed_ms);
    printf("  Bytes Streamed  : %llu B (%.2f MiB)\n",
           (unsigned long long)ctx_s->perf.bytes_streamed,
           (double)ctx_s->perf.bytes_streamed / (1024.0 * 1024.0));
    printf("  Worst Logit Diff: %.3e (threshold < 1.000e-06)\n", (double)worst_diff);
    printf("  Token Parity    : %u / %u identical | Status: %s\n",
           (unsigned)tok_matches, (unsigned)max_tokens,
           parity_ok ? "EXACT PASS" : "FAILED");

    asmie_ctx_destroy(ctx_s);
    asmie_ctx_destroy(ctx_m);
    asmie_model_free(&m_stream);
    asmie_model_free(&m_mmap);
    return parity_ok ? 0 : 1;
}
