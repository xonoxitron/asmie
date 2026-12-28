/*
 * ASMIE - Assembly Inference Engine
 * api.c - Status Strings, Model Cleanup & High-Level Streaming Generation API
 *
 * Freestanding core (`asmie_status_str`, `asmie_gen_default_params`,
 * `asmie_generate_tokens`, `asmie_generate_text`, `asmie_model_free`)
 * works with zero malloc on bare-metal MCUs!
 */

#include "../core/core_internal.h"
#include "../accel/accel_internal.h"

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

#if !ASMIE_ARCH_ARM_CORTEX_M
static int gen_emit_token_v5(const asmie_model_t *model,
                             const asmie_v5_ctx_ext_t *v5_ext,
                             const asmie_gen_params_t *params,
                             int32_t tok_id) {
    if (!params || !params->on_token) {
        return 0;
    }
    if (v5_ext && v5_ext->tok_index) {
        char   piece[256];
        size_t plen = 0U;
        asmie_status_t st = asmie_detokenize_batch(v5_ext->tok_index, &tok_id, 1U,
                                                   piece, sizeof(piece) - 1U, &plen);
        if (st == ASMIE_OK) {
            if (plen < sizeof(piece)) {
                piece[plen] = '\0';
            }
            return params->on_token(tok_id, piece, plen, params->user_ctx);
        }
    }
    return gen_emit_token(model, params, tok_id);
}

static uint32_t api_v5_linearize_recent(const asmie_sampler_state_t *sampler,
                                        int32_t out_buf[256]) {
    uint32_t cap;
    uint32_t n = 0U;
    uint32_t i;
    if (!sampler || !sampler->recent_tokens || sampler->cfg.repeat_last_n == 0U ||
        sampler->recent_count == 0U) {
        return 0U;
    }
    cap = sampler->cfg.repeat_last_n;
    n = sampler->recent_count;
    if (n > cap) {
        n = cap;
    }
    if (n > 256U) {
        n = 256U;
    }
    uint32_t start = (sampler->recent_head + cap - n) % cap;
    for (i = 0U; i < n; i++) {
        out_buf[i] = sampler->recent_tokens[(start + i) % cap];
    }
    return n;
}

static void api_v5_apply_dola_contrast(float *mature,
                                       const float *early,
                                       uint32_t vocab_size,
                                       const asmie_sampler_ext_t *ext) {
    const float neg_inf = asmie_bits_to_f32(UINT32_C(0xFF800000));
    float max_m = -3.402823466e+38f;
    float max_e = -3.402823466e+38f;
    uint32_t n_m = 0U;
    uint32_t n_e = 0U;
    uint32_t i;

    for (i = 0U; i < vocab_size; i++) {
        if (asmie_fs_isfinitef(mature[i])) {
            if (n_m == 0U || mature[i] > max_m) max_m = mature[i];
            n_m++;
        }
        if (asmie_fs_isfinitef(early[i])) {
            if (n_e == 0U || early[i] > max_e) max_e = early[i];
            n_e++;
        }
    }
    if (n_m <= 1U || n_e == 0U) {
        return;
    }

    double sum_m = 0.0;
    double sum_e = 0.0;
    for (i = 0U; i < vocab_size; i++) {
        if (asmie_fs_isfinitef(mature[i]) && mature[i] >= max_m - 25.0f) {
            sum_m += (double)asmie_fs_expf(mature[i] - max_m);
        }
        if (asmie_fs_isfinitef(early[i]) && early[i] >= max_e - 25.0f) {
            sum_e += (double)asmie_fs_expf(early[i] - max_e);
        }
    }
    if (!(sum_m > 0.0) || !(sum_e > 0.0)) {
        return;
    }

    float log_zm = max_m + asmie_fs_logf((float)sum_m);
    float log_ze = max_e + asmie_fs_logf((float)sum_e);
    float alpha  = (asmie_fs_isfinitef(ext->dola_alpha) && ext->dola_alpha > 0.0f &&
                    ext->dola_alpha <= 1.0f)
                       ? ext->dola_alpha
                       : 0.1f;
    float beta   = (asmie_fs_isfinitef(ext->dola_beta) && ext->dola_beta > 0.0f)
                       ? ext->dola_beta
                       : 0.5f;
    float thresh = max_m + asmie_fs_logf(alpha);

    for (i = 0U; i < vocab_size; i++) {
        float mv = mature[i];
        if (!asmie_fs_isfinitef(mv)) {
            continue;
        }
        if (mv < thresh) {
            mature[i] = neg_inf;
        } else {
            float ev = asmie_fs_isfinitef(early[i]) ? early[i] : (max_e - 25.0f);
            mature[i] = (mv - log_zm) - beta * (ev - log_ze);
        }
    }
}

static int32_t api_v5_sample_token(asmie_ctx_t *ctx,
                                   asmie_v5_ctx_ext_t *v5_ext,
                                   asmie_sampler_state_t *sampler,
                                   float *logits,
                                   uint32_t vocab_size,
                                   int prof_on,
                                   int skip_dola_apc) {
    uint64_t s_ns0  = prof_on ? asmie_time_ns()     : 0U;
    uint64_t s_cyc0 = prof_on ? asmie_cycle_count() : 0U;
    asmie_grammar_t *saved_grammar = NULL;
    int32_t next_tok;

    if (v5_ext && v5_ext->grammar_cache && sampler->cfg.grammar) {
        (void)asmie_grammar_filter_logits_fast(sampler->cfg.grammar,
                                               v5_ext->grammar_cache,
                                               logits, vocab_size);
        saved_grammar        = sampler->cfg.grammar;
        sampler->cfg.grammar = NULL;
    }

    if (v5_ext && v5_ext->has_sampler_ext && v5_ext->sampler_ext.flags != 0U) {
        int32_t  lin_recent[256];
        uint32_t n_lin       = api_v5_linearize_recent(sampler, lin_recent);
        uint32_t saved_flags = v5_ext->sampler_ext.flags;
        if (skip_dola_apc) {
            v5_ext->sampler_ext.flags &= ~ASMIE_SAMPLER_EXT_FLAG_DOLA;
        }
        if (v5_ext->sampler_ext.flags != 0U) {
            (void)asmie_sampler_apply_ext(logits, vocab_size,
                                          lin_recent, n_lin,
                                          &v5_ext->sampler_ext,
                                          &sampler->rng_state);
        }
        v5_ext->sampler_ext.flags = saved_flags;
    }

    next_tok = asmie_sampler_sample(sampler, logits, vocab_size, &ctx->workspace);

    if (saved_grammar) {
        sampler->cfg.grammar = saved_grammar;
        const asmie_tokenizer_t *gtok = sampler->cfg.grammar_tok
                                            ? sampler->cfg.grammar_tok
                                            : &ctx->model->tokenizer;
        (void)asmie_grammar_accept_token(saved_grammar, gtok, next_tok);
    }

    if (prof_on) {
        uint64_t s_ns1  = asmie_time_ns();
        uint64_t s_cyc1 = asmie_cycle_count();
        ctx->op_profile.sample.calls++;
        if (s_ns1  >= s_ns0)  ctx->op_profile.sample.ns     += (s_ns1  - s_ns0);
        if (s_cyc1 >= s_cyc0) ctx->op_profile.sample.cycles += (s_cyc1 - s_cyc0);
    }
    return next_tok;
}

static asmie_status_t api_v5_eval_token_maybe_dola(asmie_ctx_t *ctx,
                                                   asmie_v5_ctx_ext_t *v5_ext,
                                                   int32_t tok,
                                                   uint32_t pos,
                                                   uint32_t vocab_size,
                                                   float **logits_out,
                                                   int *dola_applied_out) {
    if (dola_applied_out) {
        *dola_applied_out = 0;
    }
    if (v5_ext && v5_ext->has_sampler_ext &&
        (v5_ext->sampler_ext.flags & ASMIE_SAMPLER_EXT_FLAG_DOLA) != 0U &&
        ctx->model->cfg.n_layers >= 2U) {
        uint32_t early_l = v5_ext->sampler_ext.dola_early_layer;
        if (early_l == 0U || early_l >= ctx->model->cfg.n_layers) {
            early_l = ctx->model->cfg.n_layers / 2U;
        }
        float  early_stack[4096];
        float *early_buf  = NULL;
        asmie_arena_mark_t arena_mark;
        int    used_arena = 0;

        arena_mark.offset = 0U;
        if (vocab_size <= 4096U) {
            early_buf = early_stack;
        } else {
            size_t need = (size_t)vocab_size * sizeof(float);
            if (asmie_arena_remaining(&ctx->workspace) >= need + 64U) {
                arena_mark = asmie_arena_mark(&ctx->workspace);
                early_buf  = (float *)asmie_arena_alloc(&ctx->workspace, need, 64U);
                if (early_buf) {
                    used_arena = 1;
                } else {
                    asmie_arena_rewind(&ctx->workspace, arena_mark);
                }
            }
        }

        if (early_buf) {
            asmie_status_t dst = asmie_forward_dola_logits(ctx, tok, pos, early_l,
                                                           early_buf, logits_out);
            if (dst == ASMIE_OK && logits_out && *logits_out) {
                api_v5_apply_dola_contrast(*logits_out, early_buf, vocab_size,
                                           &v5_ext->sampler_ext);
                if (dola_applied_out) {
                    *dola_applied_out = 1;
                }
            }
            if (used_arena) {
                asmie_arena_rewind(&ctx->workspace, arena_mark);
            }
            return dst;
        }
    }
    return asmie_eval_token(ctx, tok, pos, logits_out);
}
#endif /* !ASMIE_ARCH_ARM_CORTEX_M */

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
    asmie_v5_ctx_ext_t *v5_ext = asmie_ctx_get_v5_ext(ctx);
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
#if !ASMIE_ARCH_ARM_CORTEX_M
    next_tok = api_v5_sample_token(ctx, v5_ext, &sampler, logits, vocab_size, prof_on, 0);
#else
    next_tok = asmie_sampler_sample(&sampler, logits, vocab_size, &ctx->workspace);
#endif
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
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (gen_emit_token_v5(model, v5_ext, &eff, next_tok) != 0)
#else
    if (gen_emit_token(model, &eff, next_tok) != 0)
#endif
    {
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
#if !ASMIE_ARCH_ARM_CORTEX_M
                if (gen_emit_token_v5(model, v5_ext, &eff, tok) != 0)
#else
                if (gen_emit_token(model, &eff, tok) != 0)
#endif
                {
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
#if !ASMIE_ARCH_ARM_CORTEX_M
            /* Grammar fast-forward deterministic token jump (`ff_tokens`) */
            if (eff.sampler.grammar && v5_ext && v5_ext->grammar_cache &&
                !asmie_grammar_is_terminal(eff.sampler.grammar)) {
                int32_t  ff_buf[16];
                uint32_t ff_cap = eff.max_new_tokens - generated;
                uint32_t n_ff   = 0U;
                if (ff_cap > 16U) ff_cap = 16U;
                if (ctx->kv.sink_len == 0U && pos < ctx->kv.max_seq_len) {
                    uint32_t kv_rem = ctx->kv.max_seq_len - pos;
                    if (ff_cap > kv_rem) ff_cap = kv_rem;
                }
                if (ff_cap > 0U &&
                    asmie_grammar_ff_tokens(eff.sampler.grammar, v5_ext->grammar_cache,
                                            ff_buf, ff_cap, &n_ff) == ASMIE_OK &&
                    n_ff > 0U) {
                    int32_t  ff_batch[17];
                    uint32_t k_used  = 0U;
                    int      ff_stop = 0;
                    uint32_t fk;
                    ff_batch[0] = next_tok;
                    for (fk = 0U; fk < n_ff && generated < eff.max_new_tokens; fk++) {
                        int32_t ft = ff_buf[fk];
                        if (ft < 0 || (uint32_t)ft >= vocab_size) {
                            break;
                        }
                        if (stop_id >= 0 && ft == stop_id) {
                            ff_stop = 1;
                            break;
                        }
                        if (asmie_grammar_accept_token(eff.sampler.grammar,
                                                       eff.sampler.grammar_tok, ft) != ASMIE_OK) {
                            break;
                        }
                        asmie_sampler_record_token(&sampler, ft);
                        asmie_spec_record_token(&ctx->spec, ft);
                        if (out_tokens) {
                            out_tokens[generated] = ft;
                        }
                        generated++;
                        ff_batch[1U + k_used] = ft;
                        k_used++;
                        if (gen_emit_token_v5(model, v5_ext, &eff, ft) != 0) {
                            ff_stop = 1;
                            break;
                        }
                        if (stop_id < 0 && asmie_grammar_is_terminal(eff.sampler.grammar)) {
                            ff_stop = 1;
                            break;
                        }
                    }
                    if (ff_stop || generated >= eff.max_new_tokens) {
                        break;
                    }
                    if (k_used > 0U) {
                        /* Batch-eval [prev next_tok, ff_buf[0..k_used-2]] in one tiled GEMM */
                        st = asmie_eval_batch(ctx, ff_batch, k_used, pos, NULL);
                        if (st != ASMIE_OK) {
                            if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
                                asmie_secure_zero(recent_buf, sizeof(recent_buf));
                            }
                            return st;
                        }
                        pos += k_used;
                        next_tok = ff_batch[k_used];
                        if (ctx->kv.sink_len == 0U && pos >= ctx->kv.max_seq_len) {
                            break;
                        }
                    }
                }
            }
            int dola_applied = 0;
            st = api_v5_eval_token_maybe_dola(ctx, v5_ext, next_tok, pos, vocab_size,
                                              &logits, &dola_applied);
#else
            st = asmie_eval_token(ctx, next_tok, pos, &logits);
#endif
            if (st != ASMIE_OK) {
#if !ASMIE_ARCH_ARM_CORTEX_M
                if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
                    asmie_secure_zero(recent_buf, sizeof(recent_buf));
                }
#endif
                return st;
            }
            pos++;
#if !ASMIE_ARCH_ARM_CORTEX_M
            next_tok = api_v5_sample_token(ctx, v5_ext, &sampler, logits, vocab_size,
                                           prof_on, dola_applied);
#else
            next_tok = asmie_sampler_sample(&sampler, logits, vocab_size, &ctx->workspace);
#endif
            asmie_spec_record_token(&ctx->spec, next_tok);

            if (stop_id >= 0 && next_tok == stop_id) {
                break;
            }
            if (out_tokens) {
                out_tokens[generated] = next_tok;
            }
            generated++;
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (gen_emit_token_v5(model, v5_ext, &eff, next_tok) != 0)
#else
            if (gen_emit_token(model, &eff, next_tok) != 0)
#endif
            {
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
    asmie_status_t st;
#if !ASMIE_ARCH_ARM_CORTEX_M
    {
        asmie_v5_ctx_ext_t *v5_ext = asmie_ctx_get_v5_ext(ctx);
        if (v5_ext && v5_ext->tok_index) {
            st = asmie_tokenize_indexed(v5_ext->tok_index, prompt, prompt_len,
                                        ids_buf, ids_cap, &n_ids, add_bos);
        } else {
            st = asmie_tokenize(&ctx->model->tokenizer, prompt, prompt_len,
                                ids_buf, ids_cap, &n_ids, add_bos);
        }
    }
#else
    st = asmie_tokenize(&ctx->model->tokenizer, prompt, prompt_len,
                        ids_buf, ids_cap, &n_ids, add_bos);
#endif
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
