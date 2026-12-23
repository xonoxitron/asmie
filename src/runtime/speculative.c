/*
 * ASMIE - Assembly Inference Engine
 * speculative.c - Hybrid N-Gram + LayerSkip Self-Speculative + Draft-Model Decoder
 *
 * Guarantees mathematically lossless target output distribution via exact
 * Leviathan et al. (arXiv:2211.17192) rejection sampling with O(1) KV rollback.
 *
 * Strictly freestanding ISO C99 (zero malloc/free, zero libc headers).
 */

#include "../core/core_internal.h"

#define ASMIE_SPEC_MAX_DRAFT 16U

void asmie_spec_record_token(asmie_spec_state_t *spec, int32_t token_id) {
    if (!spec || !spec->history_tokens || spec->history_cap == 0U) {
        return;
    }
    if (spec->history_len < spec->history_cap) {
        spec->history_tokens[spec->history_len++] = token_id;
    } else {
        /* Shift rolling history left by 1 */
        asmie_fs_memmove(spec->history_tokens,
                         spec->history_tokens + 1U,
                         (size_t)(spec->history_cap - 1U) * sizeof(int32_t));
        spec->history_tokens[spec->history_cap - 1U] = token_id;
    }
}

/*
 * Tier A: Zero-overhead Suffix N-Gram Prompt-Lookup Drafting (REST-style).
 * Matches longest suffix in [ngram_min, ngram_max] from newest to oldest history.
 */
static uint32_t spec_draft_ngram(const asmie_spec_state_t *spec,
                                 int32_t *draft_out,
                                 uint32_t max_draft) {
    if (!spec || !spec->history_tokens || max_draft == 0U) {
        return 0U;
    }
    uint32_t hlen = spec->history_len;
    uint32_t nmin = (spec->cfg.ngram_min > 0U) ? spec->cfg.ngram_min : 2U;
    uint32_t nmax = (spec->cfg.ngram_max > 0U)
                        ? ((spec->cfg.ngram_max >= nmin) ? spec->cfg.ngram_max : nmin)
                        : ((nmin > 5U) ? nmin : 5U);
    if (hlen <= nmin) {
        return 0U;
    }
    if (nmax >= hlen) {
        nmax = hlen - 1U;
    }

    uint32_t n;
    for (n = nmax; n >= nmin; n--) {
        const int32_t *suffix = spec->history_tokens + (hlen - n);
        /* Scan backwards from most recent possible match ending at i <= hlen - 2 */
        uint32_t start = hlen - n;
        while (start > 0U) {
            start--;
            uint32_t k;
            int      match = 1;
            for (k = 0U; k < n; k++) {
                if (spec->history_tokens[start + k] != suffix[k]) {
                    match = 0;
                    break;
                }
            }
            if (match) {
                uint32_t cont_pos = start + n;
                uint32_t avail    = hlen - cont_pos;
                if (avail == 0U) {
                    continue;
                }
                uint32_t take = (avail < max_draft) ? avail : max_draft;
                for (k = 0U; k < take; k++) {
                    draft_out[k] = spec->history_tokens[cont_pos + k];
                }
                return take;
            }
        }
        if (n == nmin) {
            break;
        }
    }
    return 0U;
}

/*
 * Tier B: LayerSkip Self-Speculative Early-Exit Drafting (arXiv:2404.16710).
 * Runs layers [0, draft_exit_layer) + final norm + lm_head, greedily proposing
 * `max_draft` candidate tokens, then cleanly rolls back KV cache state!
 */
static uint32_t spec_draft_layerskip(asmie_ctx_t *ctx,
                                     int32_t last_token,
                                     uint32_t pos,
                                     int32_t *draft_out,
                                     uint32_t max_draft) {
    if (!ctx || !ctx->model || max_draft == 0U) {
        return 0U;
    }
    uint32_t n_layers = ctx->model->cfg.n_layers;
    if (n_layers <= 1U) {
        return 0U;
    }
    /* Avoid rolling back across a StreamingLLM ring overwrite */
    if (ctx->kv.sink_len > 0U &&
        ctx->kv.seq_len + max_draft > ctx->kv.max_seq_len) {
        return 0U;
    }
    /* Pure SSM models mutate recurrent state in-place; skip LayerSkip drafting */
    if (ctx->kv.ssm_h_state != NULL) {
        return 0U;
    }

    uint32_t exit_layer = ctx->spec.cfg.draft_exit_layer;
    if (exit_layer == 0U || exit_layer >= n_layers) {
        exit_layer = n_layers / 4U;
        if (exit_layer == 0U) exit_layer = 1U;
    }

    asmie_kv_snapshot_t snap = asmie_kv_snapshot(&ctx->kv);
    uint32_t drafted = 0U;
    int32_t  cur_tok = last_token;
    uint32_t i;

    for (i = 0U; i < max_draft; i++) {
        if (ctx->kv.sink_len == 0U && (pos + i) >= ctx->kv.max_seq_len) {
            break;
        }
        float *d_logits = NULL;
        asmie_status_t st = asmie_forward_token_range(ctx, cur_tok, pos + i,
                                                      exit_layer, 1, &d_logits);
        if (st != ASMIE_OK || !d_logits) {
            break;
        }
        int32_t cand = asmie_sampler_greedy(d_logits, ctx->model->cfg.vocab_size);
        draft_out[drafted++] = cand;
        cur_tok = cand;
    }

    /* Restore exact KV state before full target verification */
    asmie_kv_restore(&ctx->kv, snap);
    return drafted;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
/*
 * Tier C: External Lightweight Draft-Model Speculative Drafting.
 * Keeps the dedicated `draft_ctx` (allocated zero-malloc inside `ctx->workspace`)
 * synchronized with `history_tokens[0..pos-1]`, drafts up to `max_draft` tokens
 * greedily, and rolls back draft KV state cleanly to `pos` before target verification.
 */
static uint32_t spec_draft_external_model(asmie_ctx_t *ctx,
                                          int32_t last_token,
                                          uint32_t pos,
                                          int32_t *draft_out,
                                          uint32_t max_draft) {
    asmie_ctx_t *dctx = asmie_ctx_get_draft(ctx);
    if (!dctx || !dctx->model || max_draft == 0U) {
        return 0U;
    }
    if (dctx->kv.ssm_h_state != NULL) {
        return 0U;
    }
    uint32_t target_vocab = ctx->model->cfg.vocab_size;
    uint32_t draft_vocab  = dctx->model->cfg.vocab_size;
    if (draft_vocab == 0U) {
        return 0U;
    }

    /* Synchronize draft KV prefix [0..pos-1] with recorded history tokens */
    if (dctx->kv.total_seen > (uint64_t)pos) {
        if (dctx->kv.sink_len == 0U && pos <= dctx->kv.seq_len) {
            (void)asmie_kv_rollback(&dctx->kv, pos);
        } else {
            asmie_ctx_reset_kv(dctx);
        }
    }

    if (ctx->spec.history_tokens && ctx->spec.history_len > 0U &&
        dctx->kv.total_seen < (uint64_t)pos) {
        /*
         * history_tokens holds the most recent `history_len` tokens ending with
         * `last_token` at logical index `pos` (so index `h_end = history_len - 1`
         * corresponds to `pos`).
         */
        uint32_t h_end   = (ctx->spec.history_tokens[ctx->spec.history_len - 1U] == last_token)
                               ? (ctx->spec.history_len - 1U)
                               : ctx->spec.history_len;
        uint32_t d_seen  = (uint32_t)dctx->kv.total_seen;
        uint32_t missing = pos - d_seen;
        if (missing <= h_end) {
            uint32_t h_start = h_end - missing;
            uint32_t k;
            for (k = 0U; k < missing; k++) {
                int32_t htok = ctx->spec.history_tokens[h_start + k];
                if (htok < 0 || (uint32_t)htok >= draft_vocab) {
                    return 0U;
                }
                if (dctx->kv.sink_len == 0U && (d_seen + k) >= dctx->kv.max_seq_len) {
                    return 0U;
                }
                asmie_status_t st = asmie_forward_token_range(
                    dctx, htok, d_seen + k, dctx->model->cfg.n_layers, 0, NULL);
                if (st != ASMIE_OK) {
                    return 0U;
                }
            }
        }
    }

    /* Avoid clobbering live ring slots when restoring draft KV snapshot */
    if (dctx->kv.sink_len > 0U &&
        dctx->kv.seq_len + max_draft > dctx->kv.max_seq_len) {
        return 0U;
    }

    uint32_t d_pos0 = (uint32_t)dctx->kv.total_seen;
    asmie_kv_snapshot_t snap = asmie_kv_snapshot(&dctx->kv);
    uint32_t drafted = 0U;
    int32_t  cur_tok = last_token;
    uint32_t i;

    for (i = 0U; i < max_draft; i++) {
        if (cur_tok < 0 || (uint32_t)cur_tok >= draft_vocab) {
            break;
        }
        if (dctx->kv.sink_len == 0U && (d_pos0 + i) >= dctx->kv.max_seq_len) {
            break;
        }
        float *d_logits = NULL;
        asmie_status_t st = asmie_forward_token_range(
            dctx, cur_tok, d_pos0 + i, dctx->model->cfg.n_layers, 1, &d_logits);
        if (st != ASMIE_OK || !d_logits) {
            break;
        }
        int32_t cand = asmie_sampler_greedy(d_logits, draft_vocab);
        if (cand < 0 || (uint32_t)cand >= target_vocab) {
            break;
        }
        draft_out[drafted++] = cand;
        cur_tok = cand;
    }

    asmie_kv_restore(&dctx->kv, snap);
    return drafted;
}
#endif

/*
 * Mathematically Exact Leviathan et al. Verification for a deterministic proposal `cand`
 * (point-mass draft q(x) = 1{x == cand}):
 *   - Greedy (temp <= 0): accept iff cand == argmax(p)
 *   - Stochastic (temp > 0): accept iff u <= p(cand);
 *     on rejection, sample from exact residual norm(max(0, p - q)) = p \ {cand}!
 * Guarantees 100% identical output distribution to standard decoding with zero extra RAM!
 */
static int spec_verify_single(asmie_sampler_state_t *sampler,
                              float *target_logits,
                              uint32_t vocab_size,
                              asmie_arena_t *scratch,
                              int32_t cand,
                              int32_t *emitted_out) {
    if (!sampler || sampler->cfg.temperature <= 0.0f || sampler->cfg.top_k == 1U) {
        /* Apply penalties into a probability/greedy check */
        int32_t best;
        if (sampler) {
            asmie_sampler_build_probs(sampler, target_logits, vocab_size, scratch);
            best = asmie_sampler_greedy(target_logits, vocab_size);
        } else {
            best = asmie_sampler_greedy(target_logits, vocab_size);
        }
        if (cand == best) {
            *emitted_out = cand;
            return 1; /* Accepted */
        }
        *emitted_out = best;
        return 0; /* Rejected -> corrected token */
    }

    /* Stochastic exact Leviathan verification */
    asmie_sampler_build_probs(sampler, target_logits, vocab_size, scratch);
    float p_cand = (cand >= 0 && (uint32_t)cand < vocab_size) ? target_logits[cand] : 0.0f;
    float u      = asmie_sampler_rand_f32(sampler);

    if (p_cand > 0.0f && u <= p_cand) {
        *emitted_out = cand;
        return 1; /* Accepted! */
    }

    /* Rejected: build exact residual distribution max(0, p(x) - 1{x==cand}) */
    if (cand >= 0 && (uint32_t)cand < vocab_size) {
        target_logits[cand] = 0.0f;
    }
    float    rem_sum = 0.0f;
    uint32_t v;
    for (v = 0U; v < vocab_size; v++) {
        rem_sum += target_logits[v];
    }
    if (rem_sum <= 0.0f) {
        /* Degenerate case where p(cand) == 1.0f but u == 1.0f: emit cand */
        *emitted_out = cand;
        return 1;
    }
    float inv_rem = 1.0f / rem_sum;
    for (v = 0U; v < vocab_size; v++) {
        target_logits[v] *= inv_rem;
    }
    *emitted_out = asmie_sampler_draw_from_probs(sampler, target_logits, vocab_size);
    return 0;
}

asmie_status_t asmie_eval_speculative(asmie_ctx_t *ctx,
                                      int32_t last_token,
                                      uint32_t pos,
                                      asmie_sampler_state_t *sampler,
                                      int32_t *out_tokens,
                                      uint32_t max_out,
                                      uint32_t *n_accepted_out) {
    if (!ctx || !ctx->model || !out_tokens || max_out == 0U || !n_accepted_out) {
        return ASMIE_ERR_INVALID_ARG;
    }

    *n_accepted_out = 0U;
    uint32_t vocab_size = ctx->model->cfg.vocab_size;

    /* Ensure last_token is recorded in N-gram history */
    if (ctx->spec.history_tokens &&
        (ctx->spec.history_len == 0U ||
         ctx->spec.history_tokens[ctx->spec.history_len - 1U] != last_token)) {
        asmie_spec_record_token(&ctx->spec, last_token);
    }

    /* Determine max draftable count (leave room for bonus token + KV bounds).
     * Explicit draft_k == 0 disables drafting cleanly (1-token standard eval). */
    uint32_t gamma = ctx->spec.cfg.draft_k;
    if (gamma > ASMIE_SPEC_MAX_DRAFT) gamma = ASMIE_SPEC_MAX_DRAFT;
    if (max_out <= 1U) {
        gamma = 0U;
    } else if (gamma > max_out - 1U) {
        gamma = max_out - 1U;
    }
    if (ctx->kv.sink_len == 0U && ctx->kv.max_seq_len > 0U) {
        if (pos >= ctx->kv.max_seq_len) {
            return ASMIE_ERR_BOUNDS;
        }
        uint32_t room = ctx->kv.max_seq_len - pos - 1U;
        if (gamma > room) gamma = room;
    }

    /* Propose draft tokens based on active speculative mode */
    int32_t  drafts[ASMIE_SPEC_MAX_DRAFT];
    uint32_t n_draft = 0U;

    if (gamma > 0U && ctx->spec.cfg.mode != ASMIE_SPEC_NONE) {
        if (ctx->spec.cfg.mode == ASMIE_SPEC_NGRAM) {
            n_draft = spec_draft_ngram(&ctx->spec, drafts, gamma);
        } else if (ctx->spec.cfg.mode == ASMIE_SPEC_LAYERSKIP) {
            /* Hybrid: try free 0-FLOP N-gram first, fall back to LayerSkip early-exit! */
            n_draft = spec_draft_ngram(&ctx->spec, drafts, gamma);
            if (n_draft == 0U) {
                n_draft = spec_draft_layerskip(ctx, last_token, pos, drafts, gamma);
            }
        } else if (ctx->spec.cfg.mode == ASMIE_SPEC_DRAFT_MODEL) {
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (asmie_ctx_get_draft(ctx) != NULL) {
                n_draft = spec_draft_external_model(ctx, last_token, pos, drafts, gamma);
            } else
#endif
            {
                n_draft = spec_draft_ngram(&ctx->spec, drafts, gamma);
                if (n_draft == 0U) {
                    n_draft = spec_draft_layerskip(ctx, last_token, pos, drafts, gamma);
                }
            }
        }
    }

    /* No draft candidates -> clean single-token standard eval (zero overhead!) */
    if (n_draft == 0U) {
        float *logits = NULL;
        asmie_status_t st = asmie_eval_token(ctx, last_token, pos, &logits);
        if (st != ASMIE_OK) {
            return st;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        int      prof_on = ((ctx->params.flags & ASMIE_CTX_FLAG_PROFILE) != 0U) ? 1 : 0;
        uint64_t s_ns0   = prof_on ? asmie_time_ns()     : 0U;
        uint64_t s_cyc0  = prof_on ? asmie_cycle_count() : 0U;
#endif
        int32_t tok = sampler
                          ? asmie_sampler_sample(sampler, logits, vocab_size, &ctx->workspace)
                          : asmie_sampler_greedy(logits, vocab_size);
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (prof_on) {
            uint64_t s_ns1  = asmie_time_ns();
            uint64_t s_cyc1 = asmie_cycle_count();
            ctx->op_profile.sample.calls++;
            if (s_ns1  >= s_ns0)  ctx->op_profile.sample.ns     += (s_ns1  - s_ns0);
            if (s_cyc1 >= s_cyc0) ctx->op_profile.sample.cycles += (s_cyc1 - s_cyc0);
        }
#endif
        out_tokens[0]   = tok;
        *n_accepted_out = 1U;
        asmie_spec_record_token(&ctx->spec, tok);
        ctx->spec.total_steps++;
        return ASMIE_OK;
    }

    /* Target verification loop:
     * Feed [last_token @ pos, drafts[0] @ pos+1, ..., drafts[n_draft-1] @ pos+n_draft],
     * verifying each draft token against exact target logits with instant stop + KV invariant! */
    uint32_t n_out          = 0U;
    uint32_t n_accepted_drf = 0U;
    int32_t  cur_input      = last_token;
    uint32_t cur_pos        = pos;
    uint32_t i;

    for (i = 0U; i < n_draft; i++) {
        float *t_logits = NULL;
        asmie_status_t st = asmie_eval_token(ctx, cur_input, cur_pos, &t_logits);
        if (st != ASMIE_OK) {
            return st;
        }

        int32_t emitted = 0;
#if !ASMIE_ARCH_ARM_CORTEX_M
        int      prof_on = ((ctx->params.flags & ASMIE_CTX_FLAG_PROFILE) != 0U) ? 1 : 0;
        uint64_t s_ns0   = prof_on ? asmie_time_ns()     : 0U;
        uint64_t s_cyc0  = prof_on ? asmie_cycle_count() : 0U;
#endif
        int accepted = spec_verify_single(sampler, t_logits, vocab_size,
                                          &ctx->workspace, drafts[i], &emitted);
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (prof_on) {
            uint64_t s_ns1  = asmie_time_ns();
            uint64_t s_cyc1 = asmie_cycle_count();
            ctx->op_profile.sample.calls++;
            if (s_ns1  >= s_ns0)  ctx->op_profile.sample.ns     += (s_ns1  - s_ns0);
            if (s_cyc1 >= s_cyc0) ctx->op_profile.sample.cycles += (s_cyc1 - s_cyc0);
        }
#endif

        out_tokens[n_out++] = emitted;
        if (sampler) {
            asmie_sampler_record_token(sampler, emitted);
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (sampler->cfg.grammar && sampler->cfg.grammar_tok &&
                sampler->cfg.grammar->mode != ASMIE_GRAMMAR_NONE) {
                (void)asmie_grammar_accept_token(sampler->cfg.grammar,
                                                 sampler->cfg.grammar_tok,
                                                 emitted);
            }
#endif
        }
        asmie_spec_record_token(&ctx->spec, emitted);

        if (!accepted) {
            /* Rejected at draft i: KV cache currently ends at cur_pos (holding cur_input),
             * which is EXACTLY the prefix before `emitted`! Ready for next step at cur_pos+1! */
            break;
        }

        n_accepted_drf++;
        cur_input = drafts[i];
        cur_pos++;
    }

    /* If all `n_draft` tokens were accepted, evaluate last accepted draft for the bonus token! */
    if (n_accepted_drf == n_draft && n_out < max_out &&
        (ctx->kv.sink_len > 0U || cur_pos < ctx->kv.max_seq_len)) {
        float *bonus_logits = NULL;
        asmie_status_t st = asmie_eval_token(ctx, cur_input, cur_pos, &bonus_logits);
        if (st != ASMIE_OK) {
            return st;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        int      prof_on = ((ctx->params.flags & ASMIE_CTX_FLAG_PROFILE) != 0U) ? 1 : 0;
        uint64_t s_ns0   = prof_on ? asmie_time_ns()     : 0U;
        uint64_t s_cyc0  = prof_on ? asmie_cycle_count() : 0U;
#endif
        int32_t bonus = sampler
                            ? asmie_sampler_sample(sampler, bonus_logits, vocab_size, &ctx->workspace)
                            : asmie_sampler_greedy(bonus_logits, vocab_size);
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (prof_on) {
            uint64_t s_ns1  = asmie_time_ns();
            uint64_t s_cyc1 = asmie_cycle_count();
            ctx->op_profile.sample.calls++;
            if (s_ns1  >= s_ns0)  ctx->op_profile.sample.ns     += (s_ns1  - s_ns0);
            if (s_cyc1 >= s_cyc0) ctx->op_profile.sample.cycles += (s_cyc1 - s_cyc0);
        }
#endif
        out_tokens[n_out++] = bonus;
        asmie_spec_record_token(&ctx->spec, bonus);
    }

    ctx->spec.total_drafted  += (uint64_t)n_draft;
    ctx->spec.total_accepted += (uint64_t)n_accepted_drf;
    ctx->spec.total_steps++;
    ctx->perf.spec_drafted    = ctx->spec.total_drafted;
    ctx->perf.spec_accepted   = ctx->spec.total_accepted;

    *n_accepted_out = n_out;
    return ASMIE_OK;
}
