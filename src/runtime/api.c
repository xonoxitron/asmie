/*
 * ASMIE - Assembly Inference Engine
 * api.c - Status Strings, Model Cleanup & High-Level Streaming Generation API
 *
 * Freestanding core (`asmie_status_str`, `asmie_gen_default_params`,
 * `asmie_generate_tokens`, `asmie_generate_text`, `asmie_model_free`)
 * works with zero malloc on bare-metal MCUs!
 */

#include "../core/core_internal.h"

#if !ASMIE_FREESTANDING
#  include <stdlib.h>
#endif

/* ============================================================================
 * 1. Error Status Diagnostics & Model Cleanup
 * ============================================================================ */

const char *asmie_status_str(asmie_status_t status) {
    switch (status) {
        case ASMIE_OK:              return "OK";
        case ASMIE_ERR_INVALID_ARG: return "INVALID_ARG";
        case ASMIE_ERR_OOM:         return "OOM";
        case ASMIE_ERR_IO:          return "IO_ERROR";
        case ASMIE_ERR_FORMAT:      return "FORMAT_ERROR";
        case ASMIE_ERR_UNSUPPORTED: return "UNSUPPORTED";
        case ASMIE_ERR_CORRUPT:     return "CORRUPT_DATA";
        case ASMIE_ERR_ALIGN:       return "ALIGNMENT_ERROR";
        case ASMIE_ERR_BOUNDS:      return "OUT_OF_BOUNDS";
        case ASMIE_ERR_NOT_FOUND:   return "NOT_FOUND";
        case ASMIE_ERR_STATE:       return "INVALID_STATE";
        case ASMIE_ERR_OVERFLOW:    return "OVERFLOW";
        case ASMIE_ERR_INTERNAL:    return "INTERNAL_ERROR";
        default:                    return "UNKNOWN_ERROR";
    }
}

void asmie_model_free(asmie_model_t *model) {
    if (!model) {
        return;
    }
    if (model->owns_io != 0U) {
        asmie_io_close(&model->io);
        model->owns_io = 0U;
    }
#if !ASMIE_FREESTANDING
    if ((model->owns_meta != 0U ||
         (model->meta_arena.flags & ASMIE_ARENA_FLAG_OWNS_MEMORY) != 0U) &&
        model->meta_arena.base != NULL) {
        free(model->meta_arena.base);
        model->meta_arena.base = NULL;
    }
#endif
    asmie_fs_memzero(model, sizeof(*model));
}

/* ============================================================================
 * 2. High-Level Streaming Generation API (Zero-Malloc Capable!)
 * ============================================================================ */

asmie_gen_params_t asmie_gen_default_params(void) {
    asmie_gen_params_t p;
    asmie_fs_memzero(&p, sizeof(p));
    p.max_new_tokens = 128U;
    p.stop_token_id  = -1; /* Use model->tokenizer.eos_id */
    p.sampler        = asmie_sampler_default_config();
    p.on_token       = NULL;
    p.user_ctx       = NULL;
    return p;
}

static int gen_emit_token(const asmie_model_t *model,
                          const asmie_gen_params_t *params,
                          int32_t tok_id) {
    if (!params || !params->on_token) {
        return 0;
    }
    char   piece[256];
    size_t plen = 0U;
    asmie_status_t st = asmie_detokenize(&model->tokenizer, tok_id,
                                         piece, sizeof(piece) - 1U, &plen);
    if (st != ASMIE_OK) {
        piece[0] = '\0';
        plen     = 0U;
    } else if (plen < sizeof(piece)) {
        piece[plen] = '\0';
    }
    return params->on_token(tok_id, piece, plen, params->user_ctx);
}

asmie_status_t asmie_generate_tokens(asmie_ctx_t *ctx,
                                     const int32_t *prompt_tokens,
                                     uint32_t n_prompt,
                                     const asmie_gen_params_t *params,
                                     int32_t *out_tokens,
                                     uint32_t *n_generated_out) {
    if (!ctx || !ctx->model || (n_prompt > 0U && !prompt_tokens)) {
        return ASMIE_ERR_INVALID_ARG;
    }

    asmie_gen_params_t eff = params ? *params : asmie_gen_default_params();
    if (n_generated_out) {
        *n_generated_out = 0U;
    }
    if (eff.max_new_tokens == 0U) {
        return ASMIE_OK;
    }

    const asmie_model_t *model = ctx->model;
    uint32_t vocab_size = model->cfg.vocab_size;

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (eff.sampler.grammar && !eff.sampler.grammar_tok) {
        eff.sampler.grammar_tok = &model->tokenizer;
    }
    int prof_on = ((ctx->params.flags & ASMIE_CTX_FLAG_PROFILE) != 0U) ? 1 : 0;
#endif

    int32_t stop_id = eff.stop_token_id;
    if (stop_id < 0 &&
        model->tokenizer.type != ASMIE_TOK_NONE &&
        model->tokenizer.vocab_size > 0U &&
        model->tokenizer.eos_id >= 0) {
        stop_id = model->tokenizer.eos_id;
    }

    /* Stack-resident repetition-penalty ring buffer (zero malloc!) */
    int32_t recent_buf[256];
    if (eff.sampler.repeat_last_n > 256U) {
        eff.sampler.repeat_last_n = 256U;
    }
    asmie_sampler_state_t sampler;
    asmie_sampler_init(&sampler, &eff.sampler,
                       (eff.sampler.repeat_last_n > 0U) ? recent_buf : NULL);

    uint32_t pos = (uint32_t)ctx->kv.total_seen;
    float   *logits = NULL;
    asmie_status_t st;

    /* 1. Prefill prompt tokens (or BOS token if prompt empty) */
    if (n_prompt > 0U) {
        uint32_t i;
        for (i = 0U; i < n_prompt; i++) {
            asmie_sampler_record_token(&sampler, prompt_tokens[i]);
            asmie_spec_record_token(&ctx->spec, prompt_tokens[i]);
        }
        st = asmie_eval_batch(ctx, prompt_tokens, n_prompt, pos, &logits);
        if (st != ASMIE_OK) {
#if !ASMIE_ARCH_ARM_CORTEX_M
            if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
                asmie_secure_zero(recent_buf, sizeof(recent_buf));
            }
#endif
            return st;
        }
        pos += n_prompt;
    } else {
        int32_t seed_tok = (model->tokenizer.type != ASMIE_TOK_NONE &&
                            model->tokenizer.vocab_size > 0U &&
                            model->tokenizer.bos_id >= 0 &&
                            (uint32_t)model->tokenizer.bos_id < vocab_size)
                               ? model->tokenizer.bos_id
                               : 0;
        asmie_sampler_record_token(&sampler, seed_tok);
        asmie_spec_record_token(&ctx->spec, seed_tok);
        st = asmie_eval_token(ctx, seed_tok, pos, &logits);
        if (st != ASMIE_OK) {
#if !ASMIE_ARCH_ARM_CORTEX_M
            if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
                asmie_secure_zero(recent_buf, sizeof(recent_buf));
            }
#endif
            return st;
        }
        pos += 1U;
    }

    /* 2. Sample first generated token from prompt logits */
    uint32_t generated = 0U;
    int32_t  next_tok;
    {
#if !ASMIE_ARCH_ARM_CORTEX_M
        uint64_t s_ns0  = prof_on ? asmie_time_ns()     : 0U;
        uint64_t s_cyc0 = prof_on ? asmie_cycle_count() : 0U;
#endif
        next_tok = asmie_sampler_sample(&sampler, logits, vocab_size, &ctx->workspace);
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (prof_on) {
            uint64_t s_ns1  = asmie_time_ns();
            uint64_t s_cyc1 = asmie_cycle_count();
            ctx->op_profile.sample.calls++;
            if (s_ns1  >= s_ns0)  ctx->op_profile.sample.ns     += (s_ns1  - s_ns0);
            if (s_cyc1 >= s_cyc0) ctx->op_profile.sample.cycles += (s_cyc1 - s_cyc0);
        }
#endif
    }
    asmie_spec_record_token(&ctx->spec, next_tok);

    if (stop_id >= 0 && next_tok == stop_id) {
        if (n_generated_out) *n_generated_out = 0U;
#if !ASMIE_ARCH_ARM_CORTEX_M
        if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
            asmie_secure_zero(recent_buf, sizeof(recent_buf));
        }
#endif
        return ASMIE_OK;
    }

    if (out_tokens) {
        out_tokens[generated] = next_tok;
    }
    generated++;
    if (gen_emit_token(model, &eff, next_tok) != 0) {
        if (n_generated_out) *n_generated_out = generated;
#if !ASMIE_ARCH_ARM_CORTEX_M
        if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
            asmie_secure_zero(recent_buf, sizeof(recent_buf));
        }
#endif
        return ASMIE_OK;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (stop_id < 0 && eff.sampler.grammar &&
        asmie_grammar_is_terminal(eff.sampler.grammar)) {
        if (n_generated_out) *n_generated_out = generated;
        if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
            asmie_secure_zero(recent_buf, sizeof(recent_buf));
        }
        return ASMIE_OK;
    }
#endif

    /* 3. Autoregressive / Speculative decode loop */
    while (generated < eff.max_new_tokens) {
        if (ctx->kv.sink_len == 0U && pos >= ctx->kv.max_seq_len) {
            break;
        }

        if (ctx->spec.cfg.mode != ASMIE_SPEC_NONE &&
            (eff.max_new_tokens - generated) > 1U) {
            int32_t  accepted[17];
            uint32_t n_acc = 0U;
            uint32_t room  = eff.max_new_tokens - generated;
            if (room > 17U) room = 17U;

            st = asmie_eval_speculative(ctx, next_tok, pos, &sampler,
                                        accepted, room, &n_acc);
            if (st != ASMIE_OK) {
#if !ASMIE_ARCH_ARM_CORTEX_M
                if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
                    asmie_secure_zero(recent_buf, sizeof(recent_buf));
                }
#endif
                return st;
            }
            if (n_acc == 0U) {
                break;
            }

            int      stopped  = 0;
            uint32_t consumed = 0U;
            uint32_t k;
            for (k = 0U; k < n_acc && generated < eff.max_new_tokens; k++) {
                int32_t tok = accepted[k];
                if (stop_id >= 0 && tok == stop_id) {
                    stopped = 1;
                    break;
                }
                if (out_tokens) {
                    out_tokens[generated] = tok;
                }
                generated++;
                consumed++;
                if (gen_emit_token(model, &eff, tok) != 0) {
                    stopped = 1;
                    break;
                }
            }
            if (stopped && consumed < n_acc && ctx->kv.sink_len == 0U &&
                pos + consumed <= ctx->kv.seq_len) {
                (void)asmie_kv_rollback(&ctx->kv, pos + consumed);
            }
            pos += consumed;
            next_tok = (consumed > 0U) ? accepted[consumed - 1U] : accepted[0];
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (!stopped && stop_id < 0 && eff.sampler.grammar &&
                asmie_grammar_is_terminal(eff.sampler.grammar)) {
                stopped = 1;
            }
#endif
            if (stopped) {
                break;
            }
        } else {
            st = asmie_eval_token(ctx, next_tok, pos, &logits);
            if (st != ASMIE_OK) {
#if !ASMIE_ARCH_ARM_CORTEX_M
                if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
                    asmie_secure_zero(recent_buf, sizeof(recent_buf));
                }
#endif
                return st;
            }
            pos++;
            {
#if !ASMIE_ARCH_ARM_CORTEX_M
                uint64_t s_ns0  = prof_on ? asmie_time_ns()     : 0U;
                uint64_t s_cyc0 = prof_on ? asmie_cycle_count() : 0U;
#endif
                next_tok = asmie_sampler_sample(&sampler, logits, vocab_size, &ctx->workspace);
#if !ASMIE_ARCH_ARM_CORTEX_M
                if (prof_on) {
                    uint64_t s_ns1  = asmie_time_ns();
                    uint64_t s_cyc1 = asmie_cycle_count();
                    ctx->op_profile.sample.calls++;
                    if (s_ns1  >= s_ns0)  ctx->op_profile.sample.ns     += (s_ns1  - s_ns0);
                    if (s_cyc1 >= s_cyc0) ctx->op_profile.sample.cycles += (s_cyc1 - s_cyc0);
                }
#endif
            }
            asmie_spec_record_token(&ctx->spec, next_tok);

            if (stop_id >= 0 && next_tok == stop_id) {
                break;
            }
            if (out_tokens) {
                out_tokens[generated] = next_tok;
            }
            generated++;
            if (gen_emit_token(model, &eff, next_tok) != 0) {
                break;
            }
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (stop_id < 0 && eff.sampler.grammar &&
                asmie_grammar_is_terminal(eff.sampler.grammar)) {
                break;
            }
#endif
        }
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
        asmie_secure_zero(recent_buf, sizeof(recent_buf));
    }
#endif
    if (n_generated_out) {
        *n_generated_out = generated;
    }
    return ASMIE_OK;
}

asmie_status_t asmie_generate_text(asmie_ctx_t *ctx,
                                   const char *prompt,
                                   size_t prompt_len,
                                   const asmie_gen_params_t *params) {
    if (!ctx || !ctx->model || (prompt_len > 0U && !prompt)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (prompt_len > ((~(size_t)0U) / sizeof(int32_t)) - 2U) {
        return ASMIE_ERR_OVERFLOW;
    }

    int32_t  stack_ids[512];
    int32_t *ids_buf = stack_ids;
    size_t   ids_cap = 512U;
    size_t   n_ids   = 0U;
    int      heap_alloc = 0;

#if !ASMIE_FREESTANDING
    if (prompt_len + 2U > ids_cap) {
        size_t   want = prompt_len + 2U;
        int32_t *hbuf = (int32_t *)malloc(want * sizeof(int32_t));
        if (!hbuf) {
            return ASMIE_ERR_OOM;
        }
        ids_buf    = hbuf;
        ids_cap    = want;
        heap_alloc = 1;
    }
#endif

    bool add_bos = (ctx->kv.total_seen == 0U &&
                    ctx->model->tokenizer.type != ASMIE_TOK_NONE &&
                    ctx->model->tokenizer.vocab_size > 0U &&
                    ctx->model->tokenizer.bos_id >= 0);
    asmie_status_t st = asmie_tokenize(&ctx->model->tokenizer, prompt, prompt_len,
                                       ids_buf, ids_cap, &n_ids, add_bos);
    if (st == ASMIE_OK) {
        if (n_ids > (size_t)UINT32_MAX) {
            st = ASMIE_ERR_OVERFLOW;
        } else {
            st = asmie_generate_tokens(ctx, ids_buf, (uint32_t)n_ids, params, NULL, NULL);
        }
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
        asmie_secure_zero(ids_buf, ids_cap * sizeof(int32_t));
    }
#endif
#if !ASMIE_FREESTANDING
    if (heap_alloc) {
        free(ids_buf);
    }
#else
    ASMIE_UNUSED(heap_alloc);
#endif
    return st;
}
