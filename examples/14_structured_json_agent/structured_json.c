/*
 * ASMIE - Assembly Inference Engine
 * Example 14: Structured JSON/Enum Agent, Logit Processor, Profiler & Zeroization
 *
 * Production agent workflow showcasing ASMIE v0.2.0 security & observability APIs:
 *   1. Cryptographic model provenance via streaming `asmie_io_sha256()` + `asmie_sha256_hex()`
 *   2. Zero-malloc RFC 8259 JSON constrained decoding via `asmie_grammar_init_json()`
 *   3. Zero-malloc closed-set ENUM decoding via `asmie_grammar_init_enum()`
 *   4. Custom pre-sampling `asmie_logit_proc_cb` hook (suppressing `<unk>` / biasing tokens)
 *   5. Opt-in per-op cycle & latency profiler (`ASMIE_CTX_FLAG_PROFILE`, `asmie_ctx_get_profile()`)
 *   6. Confidential memory scrubbing (`ASMIE_CTX_FLAG_ZEROIZE_ON_FREE`, `asmie_ctx_zeroize()`,
 *      `asmie_secure_zero()`)
 *
 * 100% ISO C99, zero external dependencies, Linux/macOS/Windows portable.
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/14_structured_json_agent/structured_json.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/structured_json
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct agent_logit_ctx_s {
    int32_t  ban_token_id;
    uint64_t invocations;
} agent_logit_ctx_t;

/* Custom pre-sampling logit processor: masks disallowed token ID to -INFINITY. */
static void agent_logit_processor(float *logits, uint32_t vocab_size, void *user_ctx) {
    agent_logit_ctx_t *lc = (agent_logit_ctx_t *)user_ctx;
    if (!lc || !logits) return;
    lc->invocations++;
    if (lc->ban_token_id >= 0 && (uint32_t)lc->ban_token_id < vocab_size) {
        logits[lc->ban_token_id] = -(float)HUGE_VAL;
    }
}

typedef struct text_capture_s {
    char     buf[1024];
    size_t   len;
    uint32_t tokens;
} text_capture_t;

static int on_agent_token(int32_t tok_id, const char *piece,
                          size_t piece_len, void *user_ctx) {
    text_capture_t *cap = (text_capture_t *)user_ctx;
    ASMIE_UNUSED(tok_id);
    cap->tokens++;
    if (piece && piece_len > 0U && cap->len + piece_len < sizeof(cap->buf)) {
        memcpy(cap->buf + cap->len, piece, piece_len);
        cap->len += piece_len;
        cap->buf[cap->len] = '\0';
    }
    return 0;
}

static int parse_u32(const char *s, uint32_t *out) {
    char *end = NULL;
    unsigned long long val;
    if (!s || s[0] == '\0' || s[0] == '-') return 0;
    errno = 0;
    val = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || val > (unsigned long long)UINT32_MAX) return 0;
    *out = (uint32_t)val;
    return 1;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 14: Structured JSON/Enum Agent, Logit Hook, Profiler & Zeroization\n\n"
        "Usage: %s --model <path> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>      Model path (.asmie, .gguf, .safetensors, .onnx, .bin)\n"
        "  -p, --prompt <text>     Prompt text (default: \"Return JSON status:\")\n"
        "  -n, --max-tokens <N>    Max JSON tokens (default: 24)\n"
        "  -t, --threads <N>       Worker threads (default: 1)\n"
        "  -h, --help              Show this help message\n",
        prog);
}

static void print_profile_row(const char *op_name, const asmie_op_profile_entry_t *e,
                              uint64_t total_ns) {
    double pct = (total_ns > 0U) ? (100.0 * (double)e->ns / (double)total_ns) : 0.0;
    printf("  %-10s | %6llu calls | %9.2f us (%5.1f%%) | %12llu cyc\n",
           op_name,
           (unsigned long long)e->calls,
           (double)e->ns * 1e-3,
           pct,
           (unsigned long long)e->cycles);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt     = "Return JSON status:";
    uint32_t    max_tokens = 24U;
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

    printf("=== ASMIE v%s Structured JSON/Enum Agent, Profiler & Zeroization ===\n",
           ASMIE_VERSION_STRING);

    /* 1. Load model (auto-verifies CRC32 & embedded SHA-256 if present) + compute SHA-256 digest */
    asmie_load_options_t lo = asmie_load_default_options();
    lo.verify_crc = 1U;

    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_file(&model, model_path, &lo);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed to load '%s': %s\n", model_path, asmie_status_str(st));
        return 1;
    }

    uint8_t digest[32];
    uint8_t digest_check[32];
    char    sha_hex[65];
    st = asmie_io_sha256(&model.io, UINT64_C(0), model.io.size, digest);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_io_sha256 failed: %s\n", asmie_status_str(st));
        asmie_model_free(&model);
        return 1;
    }
    st = asmie_io_sha256(&model.io, UINT64_C(0), model.io.size, digest_check);
    if (st != ASMIE_OK || !asmie_ct_memeq(digest, digest_check, 32U)) {
        fprintf(stderr, "Error: constant-time SHA-256 consistency check failed\n");
        asmie_model_free(&model);
        return 1;
    }
    asmie_sha256_hex(digest, sha_hex);
    printf("[PROVENANCE] %s (%s, %llu B)\n  SHA-256 : %s\n",
           model_path,
           asmie_format_name((asmie_format_t)model.format_id),
           (unsigned long long)model.io.size,
           sha_hex);

    /* 2. Create context with opt-in per-op profiler + zeroize-on-free enabled */
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.n_threads = n_threads;
    cp.kv_dtype  = ASMIE_DTYPE_F32;
    cp.flags     = ASMIE_CTX_FLAG_PROFILE | ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
    if (model.cfg.max_seq_len >= 16U) {
        cp.kv_sink_len = 4U;
    }

    asmie_ctx_t *ctx = NULL;
    st = asmie_ctx_create(&ctx, &model, &cp);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_create failed: %s\n", asmie_status_str(st));
        asmie_model_free(&model);
        return 1;
    }
    printf("[CONTEXT] backend=%s | flags=PROFILE|ZEROIZE_ON_FREE\n",
           ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99");

    /* 3. Stage A: Zero-malloc RFC 8259 JSON constrained decoding + custom logit processor */
    asmie_grammar_t json_gram;
    st = asmie_grammar_init_json(&json_gram);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_grammar_init_json failed: %s\n", asmie_status_str(st));
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    agent_logit_ctx_t lctx;
    lctx.ban_token_id = (model.tokenizer.unk_id >= 0) ? model.tokenizer.unk_id : 0;
    lctx.invocations  = 0U;

    text_capture_t json_cap;
    memset(&json_cap, 0, sizeof(json_cap));

    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens         = max_tokens;
    gp.sampler.temperature    = 0.0f;
    gp.sampler.seed           = UINT64_C(42);
    gp.sampler.logit_proc     = agent_logit_processor;
    gp.sampler.logit_proc_ctx = &lctx;
    gp.sampler.grammar        = &json_gram;
    gp.sampler.grammar_tok    = &model.tokenizer;
    gp.on_token               = on_agent_token;
    gp.user_ctx               = &json_cap;

    st = asmie_generate_text(ctx, prompt, strlen(prompt), &gp);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: JSON constrained generation failed: %s\n", asmie_status_str(st));
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }
    printf("[JSON-MODE] tokens=%u | logit_proc_calls=%llu | complete=%u | output=\"%s\"\n",
           (unsigned)json_cap.tokens,
           (unsigned long long)lctx.invocations,
           (unsigned)json_gram.complete,
           json_cap.buf);

    /* 4. Stage B: Zero-malloc Closed-Set ENUM classification ("pass" | "fail" | "skip") */
    static const char * const verdict_choices[3] = { "pass", "fail", "skip" };
    asmie_grammar_t enum_gram;
    st = asmie_grammar_init_enum(&enum_gram, verdict_choices, 3U);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_grammar_init_enum failed: %s\n", asmie_status_str(st));
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    asmie_ctx_reset_kv(ctx);
    text_capture_t enum_cap;
    memset(&enum_cap, 0, sizeof(enum_cap));

    asmie_gen_params_t ep = asmie_gen_default_params();
    ep.max_new_tokens         = 8U;
    ep.sampler.temperature    = 0.0f;
    ep.sampler.seed           = UINT64_C(42);
    ep.sampler.logit_proc     = agent_logit_processor;
    ep.sampler.logit_proc_ctx = &lctx;
    ep.sampler.grammar        = &enum_gram;
    ep.sampler.grammar_tok    = &model.tokenizer;
    ep.on_token               = on_agent_token;
    ep.user_ctx               = &enum_cap;

    const char *enum_prompt = "Verdict:";
    st = asmie_generate_text(ctx, enum_prompt, strlen(enum_prompt), &ep);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: ENUM constrained generation failed: %s\n", asmie_status_str(st));
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    int enum_valid = 0;
    {
        size_t ci_idx;
        for (ci_idx = 0U; ci_idx < 3U; ci_idx++) {
            size_t clen = strlen(verdict_choices[ci_idx]);
            if (strncmp(enum_cap.buf, verdict_choices[ci_idx], clen) == 0) {
                enum_valid = 1;
                break;
            }
        }
    }
    printf("[ENUM-MODE] choices={pass,fail,skip} | tokens=%u | complete=%u | output=\"%s\" (%s)\n",
           (unsigned)enum_cap.tokens,
           (unsigned)enum_gram.complete,
           enum_cap.buf,
           enum_valid ? "MATCHED" : "PREFIX/FALLBACK");

    /* 5. Per-Op Cycle & Latency Profile Breakdown */
    asmie_op_profile_t prof;
    memset(&prof, 0, sizeof(prof));
    st = asmie_ctx_get_profile(ctx, &prof);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_get_profile failed: %s\n", asmie_status_str(st));
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    uint64_t total_op_ns = prof.norm.ns + prof.qkv.ns + prof.rope.ns + prof.attn.ns +
                           prof.ffn.ns + prof.lm_head.ns + prof.sample.ns + prof.other.ns;
    printf("[PROFILE] Per-op latency breakdown (tokens_profiled=%llu, sum=%.2f us):\n",
           (unsigned long long)prof.tokens_profiled, (double)total_op_ns * 1e-3);
    print_profile_row("norm",    &prof.norm,    total_op_ns);
    print_profile_row("qkv",     &prof.qkv,     total_op_ns);
    print_profile_row("rope",    &prof.rope,    total_op_ns);
    print_profile_row("attn",    &prof.attn,    total_op_ns);
    print_profile_row("ffn",     &prof.ffn,     total_op_ns);
    print_profile_row("lm_head", &prof.lm_head, total_op_ns);
    print_profile_row("sample",  &prof.sample,  total_op_ns);
    print_profile_row("other",   &prof.other,   total_op_ns);

    asmie_ctx_reset_profile(ctx);
    memset(&prof, 0, sizeof(prof));
    (void)asmie_ctx_get_profile(ctx, &prof);
    if (prof.tokens_profiled != 0U) {
        fprintf(stderr, "Error: asmie_ctx_reset_profile did not reset tokens_profiled\n");
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    /* 6. Confidential zeroization verification */
    asmie_ctx_zeroize(ctx);
    int logits_scrubbed = 1;
    if (ctx->logits) {
        uint32_t v;
        for (v = 0U; v < model.cfg.vocab_size; v++) {
            if (ctx->logits[v] != 0.0f) {
                logits_scrubbed = 0;
                break;
            }
        }
    }
    asmie_secure_zero(&json_cap, sizeof(json_cap));
    asmie_secure_zero(&enum_cap, sizeof(enum_cap));

    printf("[ZEROIZE] Context KV/workspace/logits scrubbed=%s | logit_proc_calls=%llu\n",
           logits_scrubbed ? "YES" : "NO",
           (unsigned long long)lctx.invocations);

    int ok = (lctx.invocations > 0U) && logits_scrubbed && enum_valid;
    asmie_ctx_destroy(ctx);
    asmie_model_free(&model);
    printf("[DONE] Structured JSON/Enum agent workflow %s\n", ok ? "PASSED" : "FAILED");
    return ok ? 0 : 1;
}
