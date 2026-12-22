/*
 * ASMIE - Assembly Inference Engine
 * Example 02: Multi-Turn Interactive Chat REPL with Rolling KV-Cache Reuse
 *             & StreamingLLM Attention-Sink Infinite Context
 *
 * Features:
 *   - System prompt prefilled once; each turn evaluates ONLY new turn tokens
 *     (zero redundant prompt re-evaluation across turns!)
 *   - StreamingLLM attention-sink ring buffer (--sink-len + --ring-cap) keeps
 *     initial system sink tokens pinned while smoothly rolling infinite turns
 *   - Slash commands: /reset, /stats, /quit
 *   - Non-interactive --script "turn1|turn2|..." mode for CI / automated tests
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/02_interactive_chat/chat_repl.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/chat_repl
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct chat_session_s {
    const asmie_model_t  *model;
    asmie_ctx_t          *ctx;
    const char           *system_prompt;
    uint32_t              max_turn_tokens;
    asmie_sampler_config_t sampler_cfg;
    asmie_sampler_state_t  sampler;
    int32_t               recent_buf[256];
    uint32_t              turns_completed;
    uint64_t              total_reused_kv;
    uint64_t              total_new_prompt_toks;
    uint64_t              total_generated_toks;
} chat_session_t;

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
        "ASMIE Example 02: Multi-Turn Chat REPL (Rolling KV Reuse + StreamingLLM Sinks)\n\n"
        "Usage: %s --model <path> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>        Model path (.asmie, .gguf, .safetensors, .onnx, .bin)\n"
        "  --system <text>           System prompt (default: \"You are ASMIE, an assembly LLM.\")\n"
        "  -n, --max-tokens <N>      Max generated tokens per turn (default: 16)\n"
        "  --temp <float>            Sampling temperature; 0 = greedy (default: 0.0)\n"
        "  --sink-len <N>            StreamingLLM pinned attention-sink tokens (default: 4)\n"
        "  --ring-cap <N>            Total KV cache ring capacity (default: 32)\n"
        "  --kv-dtype <dtype>        KV cache dtype: f32|f16|i8|q8_0|q4_0 (default: i8)\n"
        "  -t, --threads <N>         Worker threads; 0 = auto (default: 0)\n"
        "  --script <t1|t2|...>      Non-interactive pipe-separated turns/commands for testing\n"
        "  -h, --help                Show this help message\n\n"
        "Interactive commands: /reset, /stats, /quit\n",
        prog);
}

static asmie_status_t chat_prefill_system(chat_session_t *sess) {
    char     sys_buf[512];
    int32_t  ids[512];
    size_t   n_ids = 0U;
    float   *logits = NULL;
    asmie_status_t st;

    asmie_ctx_reset_kv(sess->ctx);
    asmie_sampler_init(&sess->sampler, &sess->sampler_cfg, sess->recent_buf);

    if (!sess->system_prompt || sess->system_prompt[0] == '\0') {
        return ASMIE_OK;
    }

    (void)snprintf(sys_buf, sizeof(sys_buf), "System: %s\n", sess->system_prompt);
    st = asmie_tokenize(&sess->model->tokenizer, sys_buf, strlen(sys_buf),
                        ids, sizeof(ids) / sizeof(ids[0]), &n_ids, true);
    if (st != ASMIE_OK) {
        return st;
    }
    if (n_ids == 0U) {
        return ASMIE_OK;
    }

    /* Respect linear KV ceiling when sink ring is disabled */
    if (sess->ctx->kv.sink_len == 0U && n_ids >= sess->ctx->kv.max_seq_len) {
        n_ids = (sess->ctx->kv.max_seq_len > 2U) ? (sess->ctx->kv.max_seq_len - 2U) : 1U;
    }

    st = asmie_eval_batch(sess->ctx, ids, (uint32_t)n_ids, 0U, &logits);
    if (st != ASMIE_OK) {
        return st;
    }
    sess->total_new_prompt_toks += (uint64_t)n_ids;
    printf("[SYSTEM] Prefilled %zu system tokens (kv_slots=%u/%u, sink=%u)\n",
           n_ids,
           (unsigned)sess->ctx->kv.seq_len,
           (unsigned)sess->ctx->kv.max_seq_len,
           (unsigned)sess->ctx->kv.sink_len);
    return ASMIE_OK;
}

static void chat_print_stats(const chat_session_t *sess) {
    const asmie_kv_cache_t *kv = &sess->ctx->kv;
    printf("[STATS] turns=%u | kv_used=%u/%u (sink=%u, ring_head=%u, total_seen=%llu) | "
           "reused_kv_toks=%llu | new_prompt_toks=%llu | gen_toks=%llu | backend=%s\n",
           (unsigned)sess->turns_completed,
           (unsigned)kv->seq_len,
           (unsigned)kv->max_seq_len,
           (unsigned)kv->sink_len,
           (unsigned)kv->ring_head,
           (unsigned long long)kv->total_seen,
           (unsigned long long)sess->total_reused_kv,
           (unsigned long long)sess->total_new_prompt_toks,
           (unsigned long long)sess->total_generated_toks,
           sess->ctx->kops.backend_name ? sess->ctx->kops.backend_name : "portable-c99");
}

static asmie_status_t chat_run_turn(chat_session_t *sess, const char *user_msg) {
    char     turn_buf[1024];
    int32_t  ids[512];
    size_t   n_ids = 0U;
    float   *logits = NULL;
    uint32_t pos0;
    uint64_t reused_kv;
    uint64_t t0_ns;
    uint64_t t1_ns;
    uint32_t gen = 0U;
    int32_t  stop_id;
    asmie_status_t st;

    reused_kv = sess->ctx->kv.total_seen;
    pos0      = (uint32_t)sess->ctx->kv.total_seen;

    (void)snprintf(turn_buf, sizeof(turn_buf), "User: %s\nAssistant:", user_msg);
    st = asmie_tokenize(&sess->model->tokenizer, turn_buf, strlen(turn_buf),
                        ids, sizeof(ids) / sizeof(ids[0]), &n_ids,
                        (reused_kv == 0U));
    if (st != ASMIE_OK) {
        return st;
    }
    if (n_ids == 0U) {
        ids[0] = (sess->model->tokenizer.bos_id >= 0) ? sess->model->tokenizer.bos_id : 0;
        n_ids  = 1U;
    }

    if (sess->ctx->kv.sink_len == 0U) {
        if (pos0 >= sess->ctx->kv.max_seq_len) {
            printf("[WARN] Linear KV cache full (%u/%u). Run /reset or enable --sink-len.\n",
                   (unsigned)pos0, (unsigned)sess->ctx->kv.max_seq_len);
            return ASMIE_OK;
        }
        if (pos0 + (uint32_t)n_ids > sess->ctx->kv.max_seq_len) {
            n_ids = (size_t)(sess->ctx->kv.max_seq_len - pos0);
        }
    }

    t0_ns = asmie_time_ns();

    /* Evaluate ONLY the new turn tokens, reusing 100% of cached KV history! */
    st = asmie_eval_batch(sess->ctx, ids, (uint32_t)n_ids, pos0, &logits);
    if (st != ASMIE_OK || !logits) {
        return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
    }

    uint32_t pos = pos0 + (uint32_t)n_ids;
    stop_id = (sess->model->tokenizer.type != ASMIE_TOK_NONE &&
               sess->model->tokenizer.eos_id >= 0)
                  ? sess->model->tokenizer.eos_id
                  : -1;

    printf("User> %s\nAssistant> ", user_msg);
    (void)fflush(stdout);

    int32_t next_tok = asmie_sampler_sample(&sess->sampler, logits,
                                            sess->model->cfg.vocab_size,
                                            &sess->ctx->workspace);

    while (gen < sess->max_turn_tokens) {
        char   piece[256];
        size_t plen = 0U;

        if (stop_id >= 0 && next_tok == stop_id) {
            break;
        }

        if (asmie_detokenize(&sess->model->tokenizer, next_tok,
                             piece, sizeof(piece) - 1U, &plen) == ASMIE_OK &&
            plen > 0U) {
            (void)fwrite(piece, 1U, plen, stdout);
            (void)fflush(stdout);
        }
        gen++;

        if (sess->ctx->kv.sink_len == 0U && pos >= sess->ctx->kv.max_seq_len) {
            break;
        }

        /* Always feed the emitted token into KV so the next turn reuses it! */
        st = asmie_eval_token(sess->ctx, next_tok, pos, &logits);
        if (st != ASMIE_OK || !logits) {
            printf("\n");
            return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
        }
        pos++;

        if (gen < sess->max_turn_tokens) {
            next_tok = asmie_sampler_sample(&sess->sampler, logits,
                                            sess->model->cfg.vocab_size,
                                            &sess->ctx->workspace);
        }
    }

    t1_ns = asmie_time_ns();
    printf("\n");

    sess->turns_completed++;
    sess->total_reused_kv       += reused_kv;
    sess->total_new_prompt_toks += (uint64_t)n_ids;
    sess->total_generated_toks  += (uint64_t)gen;

    printf("  [turn %u] reused_kv=%llu new_prompt=%zu gen=%u | kv=%u/%u ring_head=%u total_seen=%llu | %.2f ms\n",
           (unsigned)sess->turns_completed,
           (unsigned long long)reused_kv,
           n_ids,
           (unsigned)gen,
           (unsigned)sess->ctx->kv.seq_len,
           (unsigned)sess->ctx->kv.max_seq_len,
           (unsigned)sess->ctx->kv.ring_head,
           (unsigned long long)sess->ctx->kv.total_seen,
           (t1_ns >= t0_ns) ? ((double)(t1_ns - t0_ns) * 1e-6) : 0.0);
    return ASMIE_OK;
}

static int handle_line(chat_session_t *sess, const char *line, int *should_quit) {
    if (!line || line[0] == '\0') {
        return 1;
    }
    if (strcmp(line, "/quit") == 0 || strcmp(line, "/exit") == 0) {
        *should_quit = 1;
        return 1;
    }
    if (strcmp(line, "/stats") == 0) {
        chat_print_stats(sess);
        return 1;
    }
    if (strcmp(line, "/reset") == 0) {
        printf("[RESET] Clearing rolling KV cache and re-prefilling system prompt...\n");
        return (chat_prefill_system(sess) == ASMIE_OK);
    }
    return (chat_run_turn(sess, line) == ASMIE_OK);
}

int main(int argc, char **argv) {
    const char   *model_path    = NULL;
    const char   *system_prompt = "You are ASMIE, an assembly LLM.";
    const char   *script_arg    = NULL;
    uint32_t      max_tokens    = 16U;
    uint32_t      sink_len      = 4U;
    uint32_t      ring_cap      = 32U;
    uint32_t      n_threads     = 0U;
    float         temp          = 0.0f;
    asmie_dtype_t kv_dtype      = ASMIE_DTYPE_I8;
    int           arg_i;

    for (arg_i = 1; arg_i < argc; arg_i++) {
        const char *a = argv[arg_i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && arg_i + 1 < argc) {
            model_path = argv[++arg_i];
        } else if (strcmp(a, "--system") == 0 && arg_i + 1 < argc) {
            system_prompt = argv[++arg_i];
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &max_tokens)) {
                fprintf(stderr, "Error: invalid --max-tokens\n");
                return 2;
            }
        } else if (strcmp(a, "--temp") == 0 && arg_i + 1 < argc) {
            if (!parse_f32(argv[++arg_i], &temp) || temp < 0.0f) {
                fprintf(stderr, "Error: invalid --temp\n");
                return 2;
            }
        } else if (strcmp(a, "--sink-len") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &sink_len)) {
                fprintf(stderr, "Error: invalid --sink-len\n");
                return 2;
            }
        } else if (strcmp(a, "--ring-cap") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &ring_cap) || ring_cap == 0U) {
                fprintf(stderr, "Error: invalid --ring-cap\n");
                return 2;
            }
        } else if (strcmp(a, "--kv-dtype") == 0 && arg_i + 1 < argc) {
            if (!parse_kv_dtype(argv[++arg_i], &kv_dtype)) {
                fprintf(stderr, "Error: invalid --kv-dtype\n");
                return 2;
            }
        } else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &n_threads)) {
                fprintf(stderr, "Error: invalid --threads\n");
                return 2;
            }
        } else if (strcmp(a, "--script") == 0 && arg_i + 1 < argc) {
            script_arg = argv[++arg_i];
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
    if (sink_len >= ring_cap) {
        fprintf(stderr, "Error: --sink-len (%u) must be strictly less than --ring-cap (%u)\n",
                (unsigned)sink_len, (unsigned)ring_cap);
        return 2;
    }

    asmie_load_options_t lopts = asmie_load_default_options();
    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_file(&model, model_path, &lopts);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed to load '%s': %s\n", model_path, asmie_status_str(st));
        return 1;
    }

    asmie_ctx_params_t cparams = asmie_ctx_default_params();
    cparams.max_seq_len      = ring_cap;
    cparams.max_batch_tokens = 32U;
    cparams.n_threads        = n_threads;
    cparams.kv_sink_len      = sink_len;
    cparams.kv_dtype         = kv_dtype;

    asmie_ctx_t *ctx = NULL;
    st = asmie_ctx_create(&ctx, &model, &cparams);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_create failed: %s\n", asmie_status_str(st));
        asmie_model_free(&model);
        return 1;
    }

    printf("=== ASMIE Multi-Turn Chat REPL (backend=%s, kv=%s, ring=%u, sink=%u) ===\n",
           ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
           asmie_dtype_name(kv_dtype),
           (unsigned)ring_cap,
           (unsigned)sink_len);

    chat_session_t sess;
    memset(&sess, 0, sizeof(sess));
    sess.model           = &model;
    sess.ctx             = ctx;
    sess.system_prompt   = system_prompt;
    sess.max_turn_tokens = max_tokens;
    sess.sampler_cfg     = asmie_sampler_default_config();
    sess.sampler_cfg.temperature   = temp;
    sess.sampler_cfg.seed          = UINT64_C(42);
    sess.sampler_cfg.repeat_last_n = 64U;

    st = chat_prefill_system(&sess);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: system prompt prefill failed: %s\n", asmie_status_str(st));
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    int ok = 1;
    int should_quit = 0;

    if (script_arg) {
        /* Non-interactive scripted mode: turns delimited by '|' */
        const char *cur = script_arg;
        while (*cur != '\0' && !should_quit && ok) {
            const char *bar = strchr(cur, '|');
            char        item[512];
            size_t      len = bar ? (size_t)(bar - cur) : strlen(cur);
            if (len >= sizeof(item)) {
                len = sizeof(item) - 1U;
            }
            memcpy(item, cur, len);
            item[len] = '\0';
            ok = handle_line(&sess, item, &should_quit);
            if (!bar) {
                break;
            }
            cur = bar + 1;
        }
    } else {
        /* Interactive stdin REPL */
        char line[1024];
        printf("Type a message, or /reset, /stats, /quit.\n");
        while (!should_quit && ok) {
            printf("> ");
            (void)fflush(stdout);
            if (!fgets(line, (int)sizeof(line), stdin)) {
                break;
            }
            size_t n = strlen(line);
            while (n > 0U && (line[n - 1U] == '\n' || line[n - 1U] == '\r')) {
                line[--n] = '\0';
            }
            ok = handle_line(&sess, line, &should_quit);
        }
    }

    chat_print_stats(&sess);
    asmie_ctx_destroy(ctx);
    asmie_model_free(&model);
    return ok ? 0 : 1;
}
