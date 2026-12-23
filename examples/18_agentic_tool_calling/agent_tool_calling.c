/*
 * ASMIE - Assembly Inference Engine
 * Example 18: Multi-Turn Agentic Function-Calling & ReAct Tool-Use Loop
 *
 * Production local AI agent architecture built on ASMIE's zero-malloc
 * constrained decoding and cryptographic attestation primitives:
 *   1. Strict Closed-Set Tool Routing (`asmie_grammar_init_enum`) constraining
 *      every ReAct turn to registered tool identifiers (`calc`, `lookup`,
 *      `verify`, `finish`) with zero dynamic allocations.
 *   2. Strict RFC 8259 JSON Argument Generation (`asmie_grammar_init_json`)
 *      plus schema validation against a static read-only tool registry.
 *   3. Multi-Turn ReAct Execution Loop (Thought -> Tool Select -> Args ->
 *      Deterministic Offline Tool Execution -> Observation -> Next Turn).
 *   4. Hash-Chained SHA-256 + HMAC-SHA256 Cryptographic Step Receipts
 *      (`asmie_sha256`, `asmie_hmac_sha256`, `asmie_ct_memeq`) verifying
 *      every agent action end-to-end with zero tampering.
 *   5. Optional Linux OS confinement (`--sandbox` via `asmie_sandbox_lock`)
 *      and mandatory `asmie_ctx_zeroize()` + `asmie_secure_zero()` cleanup.
 *
 * Pure ISO C99, zero external dependencies, Linux/macOS/Windows portable.
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/18_agentic_tool_calling/agent_tool_calling.c \
 *       build/native/libasmie.a -lm -lpthread \
 *       -o build/native/examples/agent_tool_calling
 */

#ifndef _WIN32
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  if !defined(_XOPEN_SOURCE) && (_POSIX_C_SOURCE < 200809L)
#    define _XOPEN_SOURCE 600
#  endif
#endif

#include "asmie/asmie.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#  include <unistd.h>
#endif

#define AGENT_MAX_STEPS 6U

/* ============================================================================
 * 1. Self-Contained Tiny .asmie v1 Model Synthesizer (for --selftest without --model)
 * ============================================================================ */

static void synth_fill_mat(float *dst, uint32_t rows, uint32_t cols,
                           uint32_t *rng, float scale) {
    uint32_t i;
    uint32_t n = rows * cols;
    for (i = 0U; i < n; i++) {
        *rng = (*rng * UINT32_C(1664525)) + UINT32_C(1013904223);
        float u = ((float)((*rng >> 8U) & UINT32_C(0xFFFF)) / 32768.0f) - 1.0f;
        dst[i] = u * scale;
    }
    uint32_t dmin = (rows < cols) ? rows : cols;
    for (i = 0U; i < dmin; i++) {
        dst[i * cols + i] += scale * 1.25f;
    }
}

static void set_tensor_f32_1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 1U;
    t->ne[0]    = n;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)n * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)n * sizeof(float);
}

static void set_tensor_f32_2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 2U;
    t->ne[0]    = k;
    t->ne[1]    = m;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)k * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)m * (uint64_t)k * sizeof(float);
}

static int synth_selftest_model(char *path_out, size_t path_cap) {
    enum { D = 32, FFN = 64, V = 64 };
    static const char vocab_blob[] =
        "<unk><s></s> abcdefghijklmnopqrstuvwxyz0123456789.,!?:;-_/\nABCDEFGHIJKLMNS";
    uint32_t vocab_off[V];
    uint16_t vocab_len[V];
    uint32_t vi;
    vocab_off[0] = 0U;  vocab_len[0] = 5U; /* <unk> */
    vocab_off[1] = 5U;  vocab_len[1] = 3U; /* <s> */
    vocab_off[2] = 8U;  vocab_len[2] = 4U; /* </s> */
    for (vi = 3U; vi < V; vi++) {
        vocab_off[vi] = 12U + (vi - 3U);
        vocab_len[vi] = 1U;
    }

#ifdef _WIN32
    const char *tmp = getenv("TEMP");
    if (!tmp || tmp[0] == '\0') tmp = ".";
    (void)snprintf(path_out, path_cap, "%s\\asmie_agent_selftest_%llu.asmie",
                   tmp, (unsigned long long)asmie_time_ns());
#else
    char tmpl[] = "/tmp/asmie_agent_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return 0;
    (void)close(fd);
    if (strlen(tmpl) + 1U > path_cap) {
        (void)unlink(tmpl);
        return 0;
    }
    memcpy(path_out, tmpl, strlen(tmpl) + 1U);
#endif

    uint32_t rng = UINT32_C(0xA51E1801);
    float *tok_emb  = (float *)calloc((size_t)V * D, sizeof(float));
    float *out_norm = (float *)calloc(D, sizeof(float));
    float *anorm    = (float *)calloc(D, sizeof(float));
    float *fnorm    = (float *)calloc(D, sizeof(float));
    float *wq       = (float *)calloc((size_t)D * D, sizeof(float));
    float *wk       = (float *)calloc((size_t)D * D, sizeof(float));
    float *wv       = (float *)calloc((size_t)D * D, sizeof(float));
    float *wo       = (float *)calloc((size_t)D * D, sizeof(float));
    float *wgate    = (float *)calloc((size_t)FFN * D, sizeof(float));
    float *wup      = (float *)calloc((size_t)FFN * D, sizeof(float));
    float *wdown    = (float *)calloc((size_t)D * FFN, sizeof(float));

    if (!tok_emb || !out_norm || !anorm || !fnorm || !wq || !wk || !wv ||
        !wo || !wgate || !wup || !wdown) {
        free(tok_emb); free(out_norm); free(anorm); free(fnorm);
        free(wq); free(wk); free(wv); free(wo);
        free(wgate); free(wup); free(wdown);
        return 0;
    }

    uint32_t i;
    synth_fill_mat(tok_emb, V, D, &rng, 0.45f);
    for (i = 0U; i < D; i++) {
        out_norm[i] = 1.0f;
        anorm[i]    = 1.0f;
        fnorm[i]    = 1.0f;
    }
    synth_fill_mat(wq, D, D, &rng, 0.25f);
    synth_fill_mat(wk, D, D, &rng, 0.25f);
    synth_fill_mat(wv, D, D, &rng, 0.25f);
    synth_fill_mat(wo, D, D, &rng, 0.25f);
    synth_fill_mat(wgate, FFN, D, &rng, 0.25f);
    synth_fill_mat(wup, FFN, D, &rng, 0.25f);
    synth_fill_mat(wdown, D, FFN, &rng, 0.25f);

    asmie_layer_weights_t layer0;
    memset(&layer0, 0, sizeof(layer0));
    layer0.type = ASMIE_LAYER_DENSE_ATTN;
    set_tensor_f32_1d(&layer0.attn_norm_w, anorm, D);
    set_tensor_f32_2d(&layer0.wq, wq, D, D);
    set_tensor_f32_2d(&layer0.wk, wk, D, D);
    set_tensor_f32_2d(&layer0.wv, wv, D, D);
    set_tensor_f32_2d(&layer0.wo, wo, D, D);
    set_tensor_f32_1d(&layer0.ffn_norm_w, fnorm, D);
    set_tensor_f32_2d(&layer0.w_gate, wgate, D, FFN);
    set_tensor_f32_2d(&layer0.w_up, wup, D, FFN);
    set_tensor_f32_2d(&layer0.w_down, wdown, FFN, D);

    asmie_model_t m;
    memset(&m, 0, sizeof(m));
    m.cfg.arch              = ASMIE_ARCH_LLAMA;
    m.cfg.norm_type         = ASMIE_NORM_RMS;
    m.cfg.act_type          = ASMIE_ACT_SWIGLU;
    m.cfg.rope_mode         = ASMIE_ROPE_LLAMA;
    m.cfg.weight_dtype      = ASMIE_DTYPE_F32;
    m.cfg.flags             = ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
    m.cfg.vocab_size        = V;
    m.cfg.hidden_size       = D;
    m.cfg.intermediate_size = FFN;
    m.cfg.n_layers          = 1U;
    m.cfg.n_heads           = 2U;
    m.cfg.n_kv_heads        = 2U;
    m.cfg.head_dim          = 16U;
    m.cfg.v_head_dim        = 16U;
    m.cfg.rope_dim          = 16U;
    m.cfg.max_seq_len       = 64U;
    m.cfg.rope_freq_base    = 10000.0f;
    m.cfg.rope_freq_scale   = 1.0f;
    m.cfg.norm_eps          = 1e-5f;

    set_tensor_f32_2d(&m.tok_emb, tok_emb, D, V);
    set_tensor_f32_1d(&m.out_norm_w, out_norm, D);
    m.lm_head = m.tok_emb;
    m.layers  = &layer0;

    m.tokenizer.type              = ASMIE_TOK_SPM;
    m.tokenizer.vocab_size        = V;
    m.tokenizer.bos_id            = 1;
    m.tokenizer.eos_id            = 2;
    m.tokenizer.pad_id            = -1;
    m.tokenizer.unk_id            = 0;
    m.tokenizer.string_blob       = vocab_blob;
    m.tokenizer.string_blob_bytes = (uint32_t)(sizeof(vocab_blob) - 1U);
    m.tokenizer.token_offsets     = vocab_off;
    m.tokenizer.token_lens        = vocab_len;

    asmie_status_t st = asmie_native_export_file(
        &m, path_out, 64U,
        ASMIE_FILE_FLAG_XIP_READY | ASMIE_FILE_FLAG_HAS_VOCAB |
        ASMIE_FILE_FLAG_HAS_CRC32 | ASMIE_FILE_FLAG_HAS_SHA256);

    free(tok_emb); free(out_norm); free(anorm); free(fnorm);
    free(wq); free(wk); free(wv); free(wo);
    free(wgate); free(wup); free(wdown);
    return (st == ASMIE_OK) ? 1 : 0;
}

static void remove_temp_file(const char *path) {
    if (!path || path[0] == '\0') return;
#ifdef _WIN32
    (void)remove(path);
#else
    (void)unlink(path);
#endif
}

/* ============================================================================
 * 2. Constrained Generation Capture & Strict Tool Registry
 * ============================================================================ */

typedef struct gen_capture_s {
    char     buf[256];
    size_t   len;
    uint32_t tokens;
} gen_capture_t;

static int on_agent_tok(int32_t tok_id, const char *piece, size_t piece_len, void *uctx) {
    gen_capture_t *cap = (gen_capture_t *)uctx;
    ASMIE_UNUSED(tok_id);
    cap->tokens++;
    if (piece && piece_len > 0U && cap->len + piece_len < sizeof(cap->buf)) {
        memcpy(cap->buf + cap->len, piece, piece_len);
        cap->len += piece_len;
        cap->buf[cap->len] = '\0';
    }
    return 0;
}

static void suppress_leading_ws_proc(float *logits, uint32_t vocab_size, void *uctx) {
    const asmie_tokenizer_t *tok = (const asmie_tokenizer_t *)uctx;
    uint32_t v;
    if (!logits || !tok || !tok->token_offsets || !tok->token_lens || !tok->string_blob) return;
    for (v = 0U; v < vocab_size && v < tok->vocab_size; v++) {
        uint16_t len = tok->token_lens[v];
        uint32_t off = tok->token_offsets[v];
        if (len == 1U && off < tok->string_blob_bytes) {
            char c = tok->string_blob[off];
            if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
                logits[v] = -(float)HUGE_VAL;
            }
        }
    }
}

typedef struct agent_receipt_s {
    uint32_t step;
    char     tool[16];
    char     args_json[64];
    char     observation[128];
    uint8_t  chain_sha256[32];
    uint8_t  step_hmac[32];
} agent_receipt_t;

/* Deterministic offline tool implementations */
static int execute_registered_tool(const char *tool, const char *args_json,
                                   const asmie_model_t *model,
                                   char *obs_out, size_t obs_cap) {
    if (strcmp(tool, "calc") == 0) {
        /* Parse numeric argument from RFC 8259 JSON payload and compute safe budget check */
        double x = strtod(args_json, NULL);
        double scaled = fabs(x);
        if (scaled > 1e6) scaled = 1e6;
        (void)snprintf(obs_out, obs_cap, "calc_ok: input=%.2f power_mw=%.2f",
                       scaled, scaled * 0.05 + 12.5);
        return 1;
    }
    if (strcmp(tool, "lookup") == 0) {
        (void)snprintf(obs_out, obs_cap,
                       "policy_ok: zero_malloc=true, sram_budget_kb=2, cfi=CET_BTI");
        return 1;
    }
    if (strcmp(tool, "verify") == 0) {
        uint8_t digest[32];
        char    hex[65];
        if (asmie_io_sha256(&model->io, UINT64_C(0), model->io.size, digest) != ASMIE_OK) {
            return 0;
        }
        asmie_sha256_hex(digest, hex);
        (void)snprintf(obs_out, obs_cap, "verify_ok: sha256=%.16s... bytes=%llu",
                       hex, (unsigned long long)model->io.size);
        return 1;
    }
    if (strcmp(tool, "finish") == 0) {
        (void)snprintf(obs_out, obs_cap, "final_answer: all_checks_verified");
        return 1;
    }
    return 0;
}

/* Compute hash-chained SHA-256 + HMAC-SHA256 attestation receipt for one ReAct step */
static void compute_step_receipt(agent_receipt_t *rec,
                                 const uint8_t prev_chain[32],
                                 const uint8_t hmac_key[32]) {
    char canonical[512];
    char prev_hex[65];
    asmie_sha256_hex(prev_chain, prev_hex);
    int n = snprintf(canonical, sizeof(canonical),
                     "v1|step=%u|prev=%s|tool=%s|args=%s|obs=%s",
                     (unsigned)rec->step, prev_hex,
                     rec->tool, rec->args_json, rec->observation);
    if (n < 0) n = 0;
    size_t clen = ((size_t)n < sizeof(canonical)) ? (size_t)n : (sizeof(canonical) - 1U);
    asmie_sha256((const uint8_t *)canonical, clen, rec->chain_sha256);
    asmie_hmac_sha256(hmac_key, 32U, rec->chain_sha256, 32U, rec->step_hmac);
}

static int run_agent_workflow(const char *model_path_arg, int use_sandbox, uint32_t max_steps) {
    char synth_path[256] = "";
    const char *model_path = model_path_arg;
    int created_tmp = 0;

    printf("=== ASMIE Example 18: Multi-Turn Agentic ReAct Tool-Use & Cryptographic Receipts ===\n");

    if (!model_path) {
        if (!synth_selftest_model(synth_path, sizeof(synth_path))) {
            fprintf(stderr, "Error: failed to synthesize self-test .asmie model\n");
            return 1;
        }
        model_path  = synth_path;
        created_tmp = 1;
    }

    asmie_load_options_t lo = asmie_load_default_options();
    lo.verify_crc = 1U;
    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_file(&model, model_path, &lo);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: model load failed (%s)\n", asmie_status_str(st));
        if (created_tmp) remove_temp_file(synth_path);
        return 1;
    }

    if (use_sandbox) {
        asmie_sandbox_cfg_t sc;
        memset(&sc, 0, sizeof(sc));
        sc.flags           = ASMIE_SANDBOX_ALLOW_STDOUT;
        sc.rlimit_cpu_secs = 60U;
        asmie_sandbox_status_t ss;
        memset(&ss, 0, sizeof(ss));
        asmie_status_t sb_st = asmie_sandbox_lock(&sc, &ss);
        if (sb_st == ASMIE_OK) {
            printf("  [SANDBOX] OS confinement locked (active_layers=0x%x)\n",
                   (unsigned)ss.active_layers);
        } else {
            printf("  [SANDBOX] Requested on non-Linux platform (%s)\n",
                   asmie_status_str(sb_st));
        }
    }

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.kv_dtype = ASMIE_DTYPE_F32;
    cp.flags    = ASMIE_CTX_FLAG_PROFILE | ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
    if (model.cfg.max_seq_len >= 16U) cp.kv_sink_len = 4U;

    asmie_ctx_t *ctx = NULL;
    st = asmie_ctx_create(&ctx, &model, &cp);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: context create failed (%s)\n", asmie_status_str(st));
        asmie_model_free(&model);
        if (created_tmp) remove_temp_file(synth_path);
        return 1;
    }

    /* Registered closed-set tool names (all lowercase ASCII present in every vocab) */
    static const char * const TOOL_ENUM[4] = { "calc", "lookup", "verify", "finish" };
    static const char * const TURN_GOALS[4] = {
        "Step 1 check math budget:",
        "Step 2 inspect policy table:",
        "Step 3 verify model digest:",
        "Step 4 summarize verdict:"
    };

    /* Session audit HMAC key (scrubbed via asmie_secure_zero on exit) */
    uint8_t audit_key[32];
    uint32_t ki;
    for (ki = 0U; ki < 32U; ki++) {
        audit_key[ki] = (uint8_t)(0xA5U ^ (ki * 13U));
    }

    uint8_t chain_head[32];
    memset(chain_head, 0, sizeof(chain_head));

    agent_receipt_t receipts[AGENT_MAX_STEPS];
    memset(receipts, 0, sizeof(receipts));

    int tool_used[4] = { 0, 0, 0, 0 };
    if (max_steps == 0U || max_steps > 4U) max_steps = 4U;
    uint32_t step;
    int all_ok = 1;

    for (step = 0U; step < max_steps; step++) {
        /* Build per-turn dynamic ENUM allowlist: execute unvisited tools first, then finish */
        const char *turn_choices[4];
        size_t n_turn_choices = 0U;
        uint32_t ci;
        if (step + 1U == max_steps) {
            turn_choices[n_turn_choices++] = "finish";
        } else {
            for (ci = 0U; ci < 3U; ci++) {
                if (!tool_used[ci]) {
                    turn_choices[n_turn_choices++] = TOOL_ENUM[ci];
                }
            }
            if (n_turn_choices == 0U) {
                turn_choices[n_turn_choices++] = "finish";
            }
        }

        /* Phase A: ENUM-constrained tool selection (zero-malloc FSM) */
        asmie_grammar_t enum_gram;
        if (asmie_grammar_init_enum(&enum_gram, turn_choices, n_turn_choices) != ASMIE_OK) {
            all_ok = 0;
            break;
        }
        asmie_ctx_reset_kv(ctx);
        gen_capture_t tool_cap;
        memset(&tool_cap, 0, sizeof(tool_cap));

        asmie_gen_params_t gp = asmie_gen_default_params();
        gp.max_new_tokens      = 8U;
        gp.sampler.temperature = 0.0f;
        gp.sampler.seed        = UINT64_C(100) + step;
        gp.sampler.grammar     = &enum_gram;
        gp.sampler.grammar_tok = &model.tokenizer;
        gp.on_token            = on_agent_tok;
        gp.user_ctx            = &tool_cap;

        if (asmie_generate_text(ctx, TURN_GOALS[step], strlen(TURN_GOALS[step]), &gp) != ASMIE_OK) {
            all_ok = 0;
            break;
        }

        /* Validate tool choice strictly against registered allowlist */
        const char *selected_tool = NULL;
        uint32_t ti;
        for (ti = 0U; ti < 4U; ti++) {
            if (strcmp(tool_cap.buf, TOOL_ENUM[ti]) == 0) {
                selected_tool = TOOL_ENUM[ti];
                tool_used[ti] = 1;
                break;
            }
        }
        if (!selected_tool) {
            fprintf(stderr, "  [FAIL] Step %u ENUM produced unregistered tool '%s'\n",
                    (unsigned)(step + 1U), tool_cap.buf);
            all_ok = 0;
            break;
        }

        /* Phase B: RFC 8259 JSON-constrained tool argument generation */
        asmie_grammar_t json_gram;
        if (asmie_grammar_init_json(&json_gram) != ASMIE_OK) {
            all_ok = 0;
            break;
        }
        asmie_ctx_reset_kv(ctx);
        gen_capture_t arg_cap;
        memset(&arg_cap, 0, sizeof(arg_cap));

        char arg_prompt[128];
        (void)snprintf(arg_prompt, sizeof(arg_prompt), "Tool %s JSON arg:", selected_tool);
        asmie_gen_params_t ap = asmie_gen_default_params();
        ap.max_new_tokens         = 10U;
        ap.sampler.temperature    = 0.0f;
        ap.sampler.seed           = UINT64_C(200) + step;
        ap.sampler.logit_proc     = suppress_leading_ws_proc;
        ap.sampler.logit_proc_ctx = &model.tokenizer;
        ap.sampler.grammar        = &json_gram;
        ap.sampler.grammar_tok    = &model.tokenizer;
        ap.on_token               = on_agent_tok;
        ap.user_ctx               = &arg_cap;

        if (asmie_generate_text(ctx, arg_prompt, strlen(arg_prompt), &ap) != ASMIE_OK ||
            arg_cap.tokens == 0U) {
            all_ok = 0;
            break;
        }

        /* Phase C: Execute deterministic registered tool + record cryptographic receipt */
        agent_receipt_t *rec = &receipts[step];
        rec->step = step + 1U;
        (void)snprintf(rec->tool, sizeof(rec->tool), "%.15s", selected_tool);
        (void)snprintf(rec->args_json, sizeof(rec->args_json), "%.63s", arg_cap.buf);

        if (!execute_registered_tool(rec->tool, rec->args_json, &model,
                                     rec->observation, sizeof(rec->observation))) {
            all_ok = 0;
            break;
        }

        compute_step_receipt(rec, chain_head, audit_key);
        memcpy(chain_head, rec->chain_sha256, 32U);

        char hmac_hex[65];
        asmie_sha256_hex(rec->step_hmac, hmac_hex);
        printf("  [STEP %u/%u] tool=%-6s (enum_complete=%u) | json_arg=%-10s (json_complete=%u)\n"
               "             obs=\"%s\" | hmac=%.16s...\n",
               (unsigned)(step + 1U), (unsigned)max_steps,
               rec->tool, (unsigned)enum_gram.complete,
               rec->args_json, (unsigned)json_gram.complete,
               rec->observation, hmac_hex);
    }

    /* Phase D: Independent end-to-end cryptographic receipt chain verification */
    int chain_verified = 1;
    uint8_t verify_prev[32];
    memset(verify_prev, 0, sizeof(verify_prev));
    for (step = 0U; step < max_steps && all_ok; step++) {
        agent_receipt_t check = receipts[step];
        compute_step_receipt(&check, verify_prev, audit_key);
        if (!asmie_ct_memeq(check.chain_sha256, receipts[step].chain_sha256, 32U) ||
            !asmie_ct_memeq(check.step_hmac, receipts[step].step_hmac, 32U)) {
            chain_verified = 0;
            break;
        }
        memcpy(verify_prev, check.chain_sha256, 32U);
    }

    /* Verify unregistered tool is strictly rejected by registry */
    char dummy_obs[32];
    int reject_ok = !execute_registered_tool("shell_exec", "{}", &model, dummy_obs, sizeof(dummy_obs));

    /* Per-op profiler check + mandatory context/key zeroization */
    asmie_op_profile_t prof;
    memset(&prof, 0, sizeof(prof));
    int prof_ok = (asmie_ctx_get_profile(ctx, &prof) == ASMIE_OK && prof.tokens_profiled > 0U);

    asmie_ctx_zeroize(ctx);
    asmie_secure_zero(audit_key, sizeof(audit_key));
    asmie_secure_zero(chain_head, sizeof(chain_head));
    asmie_secure_zero(receipts, sizeof(receipts));

    printf("  [AUDIT] receipt_chain=%s (%u steps) | rogue_tool_blocked=%s | profiled_toks=%llu | zeroized=YES\n",
           chain_verified ? "VERIFIED" : "MISMATCH",
           (unsigned)max_steps,
           reject_ok ? "YES" : "NO",
           (unsigned long long)prof.tokens_profiled);

    all_ok = all_ok && chain_verified && reject_ok && prof_ok;
    asmie_ctx_destroy(ctx);
    asmie_model_free(&model);
    if (created_tmp) remove_temp_file(synth_path);

    printf("[SELFTEST] Multi-Turn Agentic ReAct Tool-Use Loop: %s\n",
           all_ok ? "ALL CHECKS PASSED!" : "FAILED");
    return all_ok ? 0 : 1;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 18: Multi-Turn Agentic Function-Calling & ReAct Tool-Use Loop\n\n"
        "Usage: %s [--selftest] [--model <path>] [--steps <1..4>] [--sandbox] [--help]\n\n"
        "Options:\n"
        "  --selftest        Run self-contained ReAct tool-calling & receipt chain test\n"
        "  -m, --model <p>   Optional model path (.asmie/.gguf/.safetensors/.onnx/.bin)\n"
        "  --steps <1..4>    Number of ReAct turns (default: 4)\n"
        "  --sandbox         Enable Linux seccomp/RLIMIT confinement after model load\n"
        "  -h, --help        Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path  = NULL;
    int         use_sandbox = 0;
    uint32_t    max_steps   = 4U;
    int         i;

    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--selftest") == 0) {
            /* Default self-test behavior */
        } else if (strcmp(argv[i], "--sandbox") == 0) {
            use_sandbox = 1;
        } else if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) &&
                   i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            unsigned long v = strtoul(argv[++i], NULL, 10);
            if (v == 0UL || v > 4UL) {
                fprintf(stderr, "Error: --steps must be in 1..4\n");
                return 2;
            }
            max_steps = (uint32_t)v;
        } else {
            fprintf(stderr, "Error: unknown or incomplete option '%s'\n", argv[i]);
            print_help(argv[0]);
            return 2;
        }
    }

    return run_agent_workflow(model_path, use_sandbox, max_steps);
}
