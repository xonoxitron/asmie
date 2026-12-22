/*
 * ASMIE - Assembly Inference Engine
 * Example 05: Lossless Speculative Decoding — All 3 Modes Side-by-Side
 *
 * Compares standard autoregressive decoding against ALL 3 lossless speculative
 * decoding modes built into ASMIE:
 *   1. Baseline Autoregressive  (`ASMIE_SPEC_NONE`)
 *   2. Suffix N-Gram Lookup     (`ASMIE_SPEC_NGRAM`, 0 extra memory / 0 FLOPs)
 *   3. LayerSkip Self-Spec      (`ASMIE_SPEC_LAYERSKIP`, early-exit layers + KV rollback)
 *   4. External Draft Model     (`ASMIE_SPEC_DRAFT_MODEL`, e.g. Q4_0 draft -> F32 target)
 *
 * Verifies 100% BIT-IDENTICAL greedy token output across every mode and prints
 * a live acceptance-rate & throughput comparison table!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/05_speculative_decoding/speculative_demo.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/speculative_demo
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct spec_result_s {
    const char *label;
    int32_t    *tokens;
    uint32_t    n_gen;
    uint64_t    drafted;
    uint64_t    accepted;
    double      elapsed_ms;
    double      tok_per_sec;
    int         exact_match;
} spec_result_t;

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
        "ASMIE Example 05: Speculative Decoding (N-Gram, LayerSkip & Draft Model Parity)\n\n"
        "Usage: %s --model <target_model> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>        Target model path (e.g. tiny_llama_f32.asmie)\n"
        "  --draft-model <path>      Optional heterogeneous draft model (e.g. tiny_llama_q4_0.asmie)\n"
        "  -p, --prompt <text>       Prompt text (default: \"hello world hello world \")\n"
        "  -n, --max-tokens <N>      Tokens to generate per mode (default: 24)\n"
        "  --draft-k <N>             Draft tokens proposed per step (default: 4)\n"
        "  --exit-layer <N>          LayerSkip early-exit layer (default: auto)\n"
        "  -t, --threads <N>         Worker threads (default: 1)\n"
        "  -h, --help                Show this help message\n",
        prog);
}

static int run_mode(const asmie_model_t *target,
                    asmie_model_t *draft_opt,
                    const int32_t *prompt_ids,
                    uint32_t n_prompt,
                    uint32_t max_tokens,
                    uint32_t n_threads,
                    asmie_spec_mode_t mode,
                    uint32_t draft_k,
                    uint32_t exit_layer,
                    const char *label,
                    spec_result_t *res) {
    memset(res, 0, sizeof(*res));
    res->label  = label;
    res->tokens = (int32_t *)calloc((size_t)max_tokens, sizeof(int32_t));
    if (!res->tokens) {
        return 0;
    }

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len      = (target->cfg.max_seq_len >= n_prompt + max_tokens + 8U)
                              ? target->cfg.max_seq_len
                              : (n_prompt + max_tokens + 8U);
    cp.max_batch_tokens = 32U;
    cp.n_threads        = n_threads;
    cp.kv_dtype         = ASMIE_DTYPE_F32;
    cp.spec.mode        = mode;
    cp.spec.draft_k     = draft_k;
    cp.spec.ngram_min   = 2U;
    cp.spec.ngram_max   = 5U;
    cp.spec.draft_exit_layer = exit_layer;
    cp.spec.draft_model      = (mode == ASMIE_SPEC_DRAFT_MODEL) ? draft_opt : NULL;

    asmie_ctx_t *ctx = NULL;
    asmie_status_t st = asmie_ctx_create(&ctx, target, &cp);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: [%s] asmie_ctx_create failed: %s\n",
                label, asmie_status_str(st));
        free(res->tokens);
        res->tokens = NULL;
        return 0;
    }

    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens      = max_tokens;
    gp.stop_token_id       = 999999; /* Force full length for strict token-by-token parity */
    gp.sampler.temperature = 0.0f;   /* Greedy argmax -> bit-exact deterministic sequence */
    gp.sampler.seed        = UINT64_C(42);

    uint64_t t0 = asmie_time_ns();
    st = asmie_generate_tokens(ctx, prompt_ids, n_prompt, &gp, res->tokens, &res->n_gen);
    uint64_t t1 = asmie_time_ns();

    res->drafted     = ctx->perf.spec_drafted;
    res->accepted    = ctx->perf.spec_accepted;
    res->elapsed_ms  = (t1 >= t0) ? ((double)(t1 - t0) * 1e-6) : 0.0;
    res->tok_per_sec = (res->elapsed_ms > 0.0)
                           ? ((double)res->n_gen / (res->elapsed_ms * 1e-3))
                           : 0.0;

    asmie_ctx_destroy(ctx);

    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: [%s] asmie_generate_tokens failed: %s\n",
                label, asmie_status_str(st));
        free(res->tokens);
        res->tokens = NULL;
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *draft_path = NULL;
    const char *prompt     = "hello world hello world ";
    uint32_t    max_tokens = 24U;
    uint32_t    draft_k    = 4U;
    uint32_t    exit_layer = 0U;
    uint32_t    n_threads  = 1U;
    int         arg_i;

    for (arg_i = 1; arg_i < argc; arg_i++) {
        const char *a = argv[arg_i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && arg_i + 1 < argc) {
            model_path = argv[++arg_i];
        } else if (strcmp(a, "--draft-model") == 0 && arg_i + 1 < argc) {
            draft_path = argv[++arg_i];
        } else if ((strcmp(a, "-p") == 0 || strcmp(a, "--prompt") == 0) && arg_i + 1 < argc) {
            prompt = argv[++arg_i];
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &max_tokens) || max_tokens == 0U) {
                fprintf(stderr, "Error: invalid --max-tokens\n");
                return 2;
            }
        } else if (strcmp(a, "--draft-k") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &draft_k)) {
                fprintf(stderr, "Error: invalid --draft-k\n");
                return 2;
            }
        } else if (strcmp(a, "--exit-layer") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &exit_layer)) {
                fprintf(stderr, "Error: invalid --exit-layer\n");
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

    asmie_load_options_t lopts = asmie_load_default_options();
    asmie_model_t target;
    memset(&target, 0, sizeof(target));
    asmie_status_t st = asmie_model_load_file(&target, model_path, &lopts);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed to load target '%s': %s\n",
                model_path, asmie_status_str(st));
        return 1;
    }

    asmie_model_t draft;
    memset(&draft, 0, sizeof(draft));
    int has_draft = 0;
    if (draft_path) {
        st = asmie_model_load_file(&draft, draft_path, &lopts);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to load draft '%s': %s\n",
                    draft_path, asmie_status_str(st));
            asmie_model_free(&target);
            return 1;
        }
        has_draft = 1;
    }

    if (exit_layer == 0U || exit_layer >= target.cfg.n_layers) {
        exit_layer = (target.cfg.n_layers > 1U) ? (target.cfg.n_layers / 2U) : 1U;
        if (exit_layer == 0U) exit_layer = 1U;
    }

    int32_t prompt_ids[256];
    size_t  n_prompt = 0U;
    st = asmie_tokenize(&target.tokenizer, prompt, strlen(prompt),
                        prompt_ids, sizeof(prompt_ids) / sizeof(prompt_ids[0]),
                        &n_prompt, true);
    if (st != ASMIE_OK || n_prompt == 0U) {
        prompt_ids[0] = (target.tokenizer.bos_id >= 0) ? target.tokenizer.bos_id : 0;
        n_prompt      = 1U;
    }

    printf("=== ASMIE Speculative Decoding Side-by-Side Parity Benchmark ===\n");
    printf("  Target Model : %s (%s, L=%u, D=%u, V=%u)\n",
           model_path, asmie_dtype_name(target.cfg.weight_dtype),
           (unsigned)target.cfg.n_layers, (unsigned)target.cfg.hidden_size,
           (unsigned)target.cfg.vocab_size);
    if (has_draft) {
        printf("  Draft Model  : %s (%s, L=%u, D=%u, V=%u)\n",
               draft_path, asmie_dtype_name(draft.cfg.weight_dtype),
               (unsigned)draft.cfg.n_layers, (unsigned)draft.cfg.hidden_size,
               (unsigned)draft.cfg.vocab_size);
    }
    printf("  Prompt       : \"%s\" (%zu tokens) | max_new=%u | draft_k=%u | exit_layer=%u\n\n",
           prompt, n_prompt, (unsigned)max_tokens, (unsigned)draft_k, (unsigned)exit_layer);

    spec_result_t results[4];
    memset(results, 0, sizeof(results));
    size_t n_modes = has_draft ? 4U : 3U;
    int    ok = 1;

    ok = ok && run_mode(&target, NULL, prompt_ids, (uint32_t)n_prompt, max_tokens, n_threads,
                        ASMIE_SPEC_NONE, 0U, 0U, "Baseline (Autoregressive)", &results[0]);
    ok = ok && run_mode(&target, NULL, prompt_ids, (uint32_t)n_prompt, max_tokens, n_threads,
                        ASMIE_SPEC_NGRAM, draft_k, 0U, "Spec: Suffix N-Gram", &results[1]);
    ok = ok && run_mode(&target, NULL, prompt_ids, (uint32_t)n_prompt, max_tokens, n_threads,
                        ASMIE_SPEC_LAYERSKIP, draft_k, exit_layer, "Spec: LayerSkip Self", &results[2]);
    if (has_draft) {
        ok = ok && run_mode(&target, &draft, prompt_ids, (uint32_t)n_prompt, max_tokens, n_threads,
                            ASMIE_SPEC_DRAFT_MODEL, draft_k, exit_layer,
                            "Spec: External Draft", &results[3]);
    }

    int all_exact = ok;
    if (ok) {
        printf("%-26s | %5s | %7s | %8s | %7s | %8s | %9s | %7s | %s\n",
               "Mode", "Toks", "Drafted", "Accepted", "Acc%", "Time(ms)", "tok/s", "Speedup", "Parity");
        printf("---------------------------+-------+---------+----------+---------+----------+-----------+---------+-----------\n");

        size_t i;
        for (i = 0U; i < n_modes; i++) {
            int exact = (results[i].n_gen == results[0].n_gen) &&
                        (memcmp(results[i].tokens, results[0].tokens,
                                (size_t)results[0].n_gen * sizeof(int32_t)) == 0);
            results[i].exact_match = exact;
            if (!exact) {
                all_exact = 0;
            }
            double acc_pct = (results[i].drafted > 0U)
                                 ? (100.0 * (double)results[i].accepted / (double)results[i].drafted)
                                 : 0.0;
            double speedup = (results[i].elapsed_ms > 0.0)
                                 ? (results[0].elapsed_ms / results[i].elapsed_ms)
                                 : 1.0;
            printf("%-26s | %5u | %7llu | %8llu | %6.1f%% | %8.2f | %9.1f | %6.2fx | %s\n",
                   results[i].label,
                   (unsigned)results[i].n_gen,
                   (unsigned long long)results[i].drafted,
                   (unsigned long long)results[i].accepted,
                   acc_pct,
                   results[i].elapsed_ms,
                   results[i].tok_per_sec,
                   speedup,
                   exact ? "BIT-EXACT" : "MISMATCH!");
        }
        printf("\n[VERIFY] Greedy token parity across all %zu modes: %s\n",
               n_modes, all_exact ? "100% BIT-IDENTICAL PASS" : "FAILED");
    }

    {
        size_t i;
        for (i = 0U; i < 4U; i++) {
            free(results[i].tokens);
        }
    }
    if (has_draft) {
        asmie_model_free(&draft);
    }
    asmie_model_free(&target);
    return all_exact ? 0 : 1;
}
