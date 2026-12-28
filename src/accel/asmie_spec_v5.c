/*
 * ASMIE - Assembly Inference Engine
 * src/accel/asmie_spec_v5.c - O(1) SAM Suffix Automaton & 16-Node Tree Speculative Verify
 *
 * Implements:
 *   1. Fixed-arena zero-malloc O(1) amortized online Suffix Automaton (SAM-Decoding,
 *      arXiv:2411.10666) with root hash table and multi-occurrence endpos tracking.
 *   2. Up to 16-node multi-branch speculative candidate tree drafting (SAM + optional
 *      LayerSkip early-exit fallback) verified in ONE batched tiled-GEMM pass via
 *      asmie_eval_tree_batch() with exact causal ancestor mask.
 *   3. Mathematically lossless tree acceptance path (bit-exact greedy AND exact
 *      multi-child sequential Leviathan stochastic acceptance) + in-place KV compaction
 *      + O(1) KV rollback.
 *
 * Strictly freestanding ISO C99 (zero malloc, zero libc).
 * Wave-2 owner: asmie-v05-spec-runtime
 */

#include "accel_internal.h"

#if !ASMIE_ARCH_ARM_CORTEX_M

extern asmie_status_t asmie_v5_eval_batch_layers(asmie_ctx_t *ctx,
                                                 const int32_t *tokens,
                                                 const uint32_t *depths,
                                                 const uint32_t *tree_mask,
                                                 uint32_t n_tokens,
                                                 uint32_t pos0);
extern asmie_status_t asmie_v5_eval_lm_head_from_batch(asmie_ctx_t *ctx,
                                                       uint32_t batch_idx,
                                                       float **logits_out);

/* ============================================================================
 * 1. Zero-Malloc Fixed-Arena O(1) Online Suffix Automaton (SAM)
 * ============================================================================ */

#define ASMIE_SAM_MAX_HIST     512U
#define ASMIE_SAM_MAX_STATES   1024U
#define ASMIE_SAM_MAX_EDGES    2048U
#define ASMIE_SAM_ROOT_HT_SIZE 1024U
#define ASMIE_SAM_ROOT_HT_MASK (ASMIE_SAM_ROOT_HT_SIZE - 1U)
#define ASMIE_SAM_NONE_POS     UINT32_C(0xFFFFFFFF)
#define ASMIE_SPEC_TREE_MAX    16U

typedef struct asmie_sam_state_s {
    int32_t  len;
    int32_t  link;
    int32_t  edge_head;
    uint32_t endpos;   /* Most recent occurrence end index in hist[] */
    uint32_t endpos2;  /* Second most recent occurrence end index (multi-branch!) */
} asmie_sam_state_t;

typedef struct asmie_sam_edge_s {
    int32_t tok;
    int32_t to;
    int32_t next;
} asmie_sam_edge_t;

typedef struct asmie_sam_root_slot_s {
    int32_t tok;
    int32_t to;
} asmie_sam_root_slot_t;

typedef struct asmie_sam_s {
    int32_t               hist[ASMIE_SAM_MAX_HIST];
    asmie_sam_state_t     states[ASMIE_SAM_MAX_STATES];
    asmie_sam_edge_t      edges[ASMIE_SAM_MAX_EDGES];
    asmie_sam_root_slot_t root_ht[ASMIE_SAM_ROOT_HT_SIZE];
    uint32_t              hist_len;
    uint32_t              n_states;
    uint32_t              n_edges;
    int32_t               last;
} asmie_sam_t;

static uint32_t sam_hash_tok(int32_t tok) {
    uint32_t h = (uint32_t)tok * UINT32_C(2654435761);
    return (h ^ (h >> 16)) & ASMIE_SAM_ROOT_HT_MASK;
}

static void sam_reset(asmie_sam_t *sam) {
    uint32_t i;
    sam->hist_len = 0U;
    sam->n_states = 1U;
    sam->n_edges  = 0U;
    sam->last     = 0;
    sam->states[0].len       = 0;
    sam->states[0].link      = -1;
    sam->states[0].edge_head = -1;
    sam->states[0].endpos    = ASMIE_SAM_NONE_POS;
    sam->states[0].endpos2   = ASMIE_SAM_NONE_POS;
    for (i = 0U; i < ASMIE_SAM_ROOT_HT_SIZE; i++) {
        sam->root_ht[i].tok = 0;
        sam->root_ht[i].to  = -1;
    }
}

static int32_t sam_find_edge(const asmie_sam_t *sam, int32_t state, int32_t tok) {
    if (state == 0) {
        uint32_t slot = sam_hash_tok(tok);
        uint32_t probe;
        for (probe = 0U; probe < ASMIE_SAM_ROOT_HT_SIZE; probe++) {
            const asmie_sam_root_slot_t *s = &sam->root_ht[slot];
            if (s->to < 0) {
                return -1;
            }
            if (s->tok == tok) {
                return s->to;
            }
            slot = (slot + 1U) & ASMIE_SAM_ROOT_HT_MASK;
        }
        return -1;
    }
    int32_t e = sam->states[state].edge_head;
    while (e >= 0) {
        if (sam->edges[e].tok == tok) {
            return sam->edges[e].to;
        }
        e = sam->edges[e].next;
    }
    return -1;
}

static void sam_set_edge(asmie_sam_t *sam, int32_t state, int32_t tok, int32_t to) {
    if (state == 0) {
        uint32_t slot = sam_hash_tok(tok);
        uint32_t probe;
        for (probe = 0U; probe < ASMIE_SAM_ROOT_HT_SIZE; probe++) {
            asmie_sam_root_slot_t *s = &sam->root_ht[slot];
            if (s->to < 0 || s->tok == tok) {
                s->tok = tok;
                s->to  = to;
                return;
            }
            slot = (slot + 1U) & ASMIE_SAM_ROOT_HT_MASK;
        }
        return;
    }
    int32_t e = sam->states[state].edge_head;
    while (e >= 0) {
        if (sam->edges[e].tok == tok) {
            sam->edges[e].to = to;
            return;
        }
        e = sam->edges[e].next;
    }
    if (sam->n_edges < ASMIE_SAM_MAX_EDGES) {
        int32_t ne = (int32_t)sam->n_edges++;
        sam->edges[ne].tok  = tok;
        sam->edges[ne].to   = to;
        sam->edges[ne].next = sam->states[state].edge_head;
        sam->states[state].edge_head = ne;
    }
}

static void sam_extend_raw(asmie_sam_t *sam, int32_t tok) {
    uint32_t pos = sam->hist_len;
    sam->hist[sam->hist_len++] = tok;

    int32_t cur = (int32_t)sam->n_states++;
    sam->states[cur].len       = sam->states[sam->last].len + 1;
    sam->states[cur].link      = 0;
    sam->states[cur].edge_head = -1;
    sam->states[cur].endpos    = pos;
    sam->states[cur].endpos2   = ASMIE_SAM_NONE_POS;

    int32_t p = sam->last;
    while (p >= 0 && sam_find_edge(sam, p, tok) < 0) {
        sam_set_edge(sam, p, tok, cur);
        p = sam->states[p].link;
    }

    if (p < 0) {
        sam->states[cur].link = 0;
    } else {
        int32_t q = sam_find_edge(sam, p, tok);
        if (sam->states[p].len + 1 == sam->states[q].len) {
            sam->states[cur].link = q;
        } else {
            int32_t clone = (int32_t)sam->n_states++;
            sam->states[clone].len       = sam->states[p].len + 1;
            sam->states[clone].link      = sam->states[q].link;
            sam->states[clone].edge_head = -1;
            sam->states[clone].endpos    = sam->states[q].endpos;
            sam->states[clone].endpos2   = sam->states[q].endpos2;

            /* Copy outgoing transitions of q -> clone */
            int32_t qe = sam->states[q].edge_head;
            while (qe >= 0) {
                sam_set_edge(sam, clone, sam->edges[qe].tok, sam->edges[qe].to);
                qe = sam->edges[qe].next;
            }
            while (p >= 0 && sam_find_edge(sam, p, tok) == q) {
                sam_set_edge(sam, p, tok, clone);
                p = sam->states[p].link;
            }
            sam->states[q].link   = clone;
            sam->states[cur].link = clone;
        }
    }

    /* Update ancestor suffix-link endpos recency (O(1) bounded hops) so queries always
     * prefer the MOST RECENT prior occurrence while preserving second occurrence for trees! */
    {
        int32_t  v    = sam->states[cur].link;
        uint32_t hops = 0U;
        while (v > 0 && hops < 16U) {
            if (sam->states[v].endpos != pos) {
                sam->states[v].endpos2 = sam->states[v].endpos;
                sam->states[v].endpos  = pos;
            }
            v = sam->states[v].link;
            hops++;
        }
    }

    sam->last = cur;
}

static void sam_extend(asmie_sam_t *sam, int32_t tok) {
    /* Compact sliding window to newest half if arena nears capacity (zero malloc!) */
    if (sam->hist_len >= ASMIE_SAM_MAX_HIST ||
        sam->n_states + 2U >= ASMIE_SAM_MAX_STATES ||
        sam->n_edges + 64U >= ASMIE_SAM_MAX_EDGES) {
        int32_t  keep[ASMIE_SAM_MAX_HIST / 2U];
        uint32_t keep_n = sam->hist_len / 2U;
        uint32_t start  = sam->hist_len - keep_n;
        uint32_t i;
        for (i = 0U; i < keep_n; i++) {
            keep[i] = sam->hist[start + i];
        }
        sam_reset(sam);
        for (i = 0U; i < keep_n; i++) {
            sam_extend_raw(sam, keep[i]);
        }
    }
    sam_extend_raw(sam, tok);
}

/* ============================================================================
 * 2. 16-Node Speculative Tree Builder (SAM Multi-Branch + Optional LayerSkip)
 * ============================================================================ */

typedef struct spec_tree_s {
    int32_t  tokens[ASMIE_SPEC_TREE_MAX];
    uint32_t depths[ASMIE_SPEC_TREE_MAX];
    int32_t  parent[ASMIE_SPEC_TREE_MAX];
    uint32_t mask[ASMIE_SPEC_TREE_MAX];
    uint32_t n_nodes; /* Includes root node 0 (last_tok) */
} spec_tree_t;

static int tree_find_child(const spec_tree_t *tr, int32_t parent_idx, int32_t tok) {
    uint32_t i;
    for (i = 1U; i < tr->n_nodes; i++) {
        if (tr->parent[i] == parent_idx && tr->tokens[i] == tok) {
            return (int)i;
        }
    }
    return -1;
}

static uint32_t tree_count_children(const spec_tree_t *tr, int32_t parent_idx) {
    uint32_t i, c = 0U;
    for (i = 1U; i < tr->n_nodes; i++) {
        if (tr->parent[i] == parent_idx) {
            c++;
        }
    }
    return c;
}

static int tree_add_node(spec_tree_t *tr, int32_t parent_idx, int32_t tok,
                         uint32_t max_nodes, uint32_t max_branch) {
    int existing = tree_find_child(tr, parent_idx, tok);
    if (existing >= 0) {
        return existing;
    }
    if (tr->n_nodes >= max_nodes || tr->n_nodes >= ASMIE_SPEC_TREE_MAX) {
        return -1;
    }
    if (tree_count_children(tr, parent_idx) >= max_branch) {
        return -1;
    }
    uint32_t idx     = tr->n_nodes++;
    tr->tokens[idx]  = tok;
    tr->parent[idx]  = parent_idx;
    tr->depths[idx]  = tr->depths[parent_idx] + 1U;
    tr->mask[idx]    = tr->mask[parent_idx] | (UINT32_C(1) << idx);
    return (int)idx;
}

static void sam_append_continuation(const asmie_sam_t *sam,
                                    uint32_t match_endpos,
                                    spec_tree_t *tr,
                                    uint32_t max_nodes,
                                    uint32_t max_depth,
                                    uint32_t max_branch) {
    if (match_endpos == ASMIE_SAM_NONE_POS || match_endpos + 1U >= sam->hist_len) {
        return;
    }
    int32_t  cur = 0;
    uint32_t step;
    for (step = 0U; step < max_depth; step++) {
        uint32_t pos = match_endpos + 1U + step;
        if (pos >= sam->hist_len) {
            break;
        }
        int nxt = tree_add_node(tr, cur, sam->hist[pos], max_nodes, max_branch);
        if (nxt < 0) {
            break;
        }
        cur = nxt;
    }
}

static void build_spec_tree(asmie_ctx_t *ctx,
                            const asmie_sam_t *sam,
                            int32_t last_tok,
                            uint32_t pos,
                            const asmie_spec_tree_cfg_t *cfg,
                            uint32_t max_total_nodes,
                            uint32_t max_depth,
                            spec_tree_t *tr) {
    uint32_t max_branch = ((cfg->flags & ASMIE_SPEC_TREE_FLAG_USE_TREE) != 0U &&
                           cfg->max_branch_width > 1U)
                              ? cfg->max_branch_width : 1U;
    if (max_branch > 4U) max_branch = 4U;
    if (max_total_nodes > ASMIE_SPEC_TREE_MAX) max_total_nodes = ASMIE_SPEC_TREE_MAX;

    tr->n_nodes   = 1U;
    tr->tokens[0] = last_tok;
    tr->depths[0] = 0U;
    tr->parent[0] = -1;
    tr->mask[0]   = UINT32_C(1);

    if (max_total_nodes <= 1U || max_depth == 0U) {
        return;
    }

    /* 1. O(1) Suffix Automaton spine-first + adaptive multi-branch drafting */
    if ((cfg->flags & ASMIE_SPEC_TREE_FLAG_USE_SAM) != 0U && sam->hist_len >= 2U) {
        uint32_t min_len = (cfg->min_match_len > 0U) ? cfg->min_match_len : 2U;
        uint32_t cur_end = sam->hist_len - 1U;
        int32_t  p       = sam->states[sam->last].link;
        uint32_t branches_added  = 0U;
        uint32_t best_match_len  = 0U;

        while (p > 0 && (uint32_t)sam->states[p].len >= min_len &&
               tr->n_nodes < max_total_nodes) {
            uint32_t raw_ep1 = sam->states[p].endpos;
            uint32_t raw_ep2 = sam->states[p].endpos2;
            uint32_t ep1     = (raw_ep1 != ASMIE_SAM_NONE_POS && raw_ep1 < cur_end)
                                   ? raw_ep1 : raw_ep2;
            uint32_t ep2     = (raw_ep1 != ASMIE_SAM_NONE_POS && raw_ep1 < cur_end)
                                   ? raw_ep2 : ASMIE_SAM_NONE_POS;
            uint32_t mlen    = (uint32_t)sam->states[p].len;
            uint32_t branch_depth = (branches_added == 0U)
                                        ? max_depth
                                        : ((max_depth > 3U) ? 3U : max_depth);

            if (ep1 != ASMIE_SAM_NONE_POS && ep1 < cur_end && ep1 + 1U < sam->hist_len) {
                uint32_t before = tr->n_nodes;
                sam_append_continuation(sam, ep1, tr, max_total_nodes, branch_depth, max_branch);
                if (tr->n_nodes > before) {
                    if (branches_added == 0U) {
                        best_match_len = mlen;
                    }
                    branches_added++;
                }
            }
            /* Only hedge with a second branch when primary match is short/uncertain
             * and an alternate occurrence has a distinct continuation token!
             * High-confidence long matches (>= min_len + 2) stay on a pure causal
             * spine so batch_attn_worker uses the AVX2 FlashAttention fast path! */
            if (best_match_len >= min_len + 2U && branches_added > 0U) {
                break;
            }
            if (max_branch > 1U && tr->n_nodes < max_total_nodes &&
                ep2 != ASMIE_SAM_NONE_POS && ep2 < cur_end && ep2 != ep1 &&
                ep2 + 1U < sam->hist_len) {
                uint32_t before = tr->n_nodes;
                sam_append_continuation(sam, ep2, tr, max_total_nodes,
                                        (max_depth > 3U) ? 3U : max_depth, max_branch);
                if (tr->n_nodes > before) {
                    branches_added++;
                }
            }
            if (branches_added >= max_branch || (max_branch <= 1U && branches_added > 0U)) {
                break;
            }
            p = sam->states[p].link;
        }
    }

    /* 2. Optional LayerSkip early-exit drafting when SAM had no match */
    if (tr->n_nodes == 1U &&
        (cfg->flags & ASMIE_SPEC_TREE_FLAG_USE_LAYERSKIP) != 0U &&
        ctx->model->cfg.n_layers > 1U &&
        ctx->kv.ssm_h_state == NULL &&
        ctx->deltanet_state == NULL &&
        !(ctx->kv.sink_len > 0U && ctx->kv.seq_len + max_depth > ctx->kv.max_seq_len)) {
        uint32_t exit_l = cfg->draft_exit_layer;
        if (exit_l == 0U || exit_l >= ctx->model->cfg.n_layers) {
            exit_l = ctx->model->cfg.n_layers / 4U;
            if (exit_l == 0U) exit_l = 1U;
        }
        uint32_t ls_k = max_depth;
        if (ls_k > max_total_nodes - 1U) ls_k = max_total_nodes - 1U;
        asmie_kv_snapshot_t snap = asmie_kv_snapshot(&ctx->kv);
        int32_t  cur_tok  = last_tok;
        int32_t  cur_node = 0;
        uint32_t i;
        for (i = 0U; i < ls_k; i++) {
            if (ctx->kv.sink_len == 0U && (pos + i) >= ctx->kv.max_seq_len) {
                break;
            }
            float *d_logits = NULL;
            asmie_status_t st = asmie_forward_token_range(ctx, cur_tok, pos + i,
                                                          exit_l, 1, &d_logits);
            if (st != ASMIE_OK || !d_logits) {
                break;
            }
            int32_t cand = asmie_sampler_greedy(d_logits, ctx->model->cfg.vocab_size);
            int nxt = tree_add_node(tr, cur_node, cand, max_total_nodes, 1U);
            if (nxt < 0) {
                break;
            }
            cur_node = nxt;
            cur_tok  = cand;
        }
        asmie_kv_restore(&ctx->kv, snap);
    }
}

/* ============================================================================
 * 3. In-Place KV Cache Compaction for Accepted Speculative Tree Path
 * ============================================================================ */

static void compact_kv_tree_slots(asmie_kv_cache_t *kv,
                                  uint32_t pos0,
                                  const uint32_t *accepted_nodes,
                                  uint32_t n_path) {
    uint32_t d, l, h;
    if (!kv || !kv->k_data || !kv->v_data || n_path == 0U) {
        return;
    }
    for (d = 0U; d < n_path; d++) {
        uint32_t src_slot = pos0 + accepted_nodes[d];
        uint32_t dst_slot = pos0 + d;
        if (src_slot == dst_slot) {
            continue;
        }
        if (src_slot >= kv->max_seq_len || dst_slot >= kv->max_seq_len) {
            continue;
        }
        for (l = 0U; l < kv->n_layers; l++) {
            uint8_t *kl = (uint8_t *)kv->k_data + (size_t)l * kv->layer_stride_k;
            uint8_t *vl = (uint8_t *)kv->v_data + (size_t)l * kv->layer_stride_v;
            for (h = 0U; h < kv->n_kv_heads; h++) {
                uint8_t *kh = kl + (size_t)h * kv->head_stride_k;
                uint8_t *vh = vl + (size_t)h * kv->head_stride_v;
                asmie_fs_memcpy(kh + (size_t)dst_slot * kv->token_stride_k,
                                kh + (size_t)src_slot * kv->token_stride_k,
                                kv->token_stride_k);
                asmie_fs_memcpy(vh + (size_t)dst_slot * kv->token_stride_v,
                                vh + (size_t)src_slot * kv->token_stride_v,
                                kv->token_stride_v);
                if (kv->kv_dtype == ASMIE_DTYPE_I8 && kv->k_scales && kv->v_scales) {
                    size_t base = ((size_t)l * (size_t)kv->n_kv_heads + (size_t)h) *
                                  (size_t)kv->max_seq_len;
                    kv->k_scales[base + dst_slot] = kv->k_scales[base + src_slot];
                    kv->v_scales[base + dst_slot] = kv->v_scales[base + src_slot];
                }
            }
        }
    }
}

/* ============================================================================
 * 4. Exact Lossless Tree Verification & Public ASMIE_0.5 Entrypoints
 * ============================================================================ */

static int spec_tree_emit_cb(const asmie_ctx_t *ctx,
                             asmie_token_cb cb,
                             void *user_ctx,
                             int32_t tok_id) {
    if (!cb) {
        return 0;
    }
    const asmie_v5_ctx_ext_t *v5 = asmie_ctx_get_v5_ext(ctx);
    char   piece[256];
    size_t plen = 0U;
    asmie_status_t st;
    if (v5 && v5->tok_index != NULL) {
        st = asmie_detokenize_batch(v5->tok_index, &tok_id, 1U,
                                    piece, sizeof(piece) - 1U, &plen);
    } else {
        st = asmie_detokenize(&ctx->model->tokenizer, tok_id,
                              piece, sizeof(piece) - 1U, &plen);
    }
    if (st != ASMIE_OK) {
        piece[0] = '\0';
        plen     = 0U;
    } else if (plen < sizeof(piece)) {
        piece[plen] = '\0';
    }
    return cb(tok_id, piece, plen, user_ctx);
}

static void spec_tree_apply_v5_pre_hooks(const asmie_ctx_t *ctx,
                                         asmie_sampler_state_t *sampler,
                                         float *logits,
                                         uint32_t vocab_size,
                                         asmie_grammar_t **saved_g_out) {
    asmie_v5_ctx_ext_t *v5 = asmie_ctx_get_v5_ext(ctx);
    *saved_g_out = NULL;
    if (!v5 || !sampler) {
        return;
    }
    if (v5->has_sampler_ext != 0U) {
        int32_t  lin_rec[256];
        uint32_t rc = sampler->recent_count;
        if (rc > 256U) rc = 256U;
        if (rc > 0U && sampler->recent_tokens && sampler->cfg.repeat_last_n > 0U) {
            uint32_t cap   = sampler->cfg.repeat_last_n;
            uint32_t start = (sampler->recent_head + cap - rc) % cap;
            uint32_t k;
            for (k = 0U; k < rc; k++) {
                lin_rec[k] = sampler->recent_tokens[(start + k) % cap];
            }
        }
        (void)asmie_sampler_apply_ext(logits, vocab_size,
                                      (rc > 0U) ? lin_rec : NULL, rc,
                                      &v5->sampler_ext, &sampler->rng_state);
    }
    if (v5->grammar_cache != NULL && sampler->cfg.grammar != NULL &&
        sampler->cfg.grammar->mode != ASMIE_GRAMMAR_NONE) {
        if (asmie_grammar_filter_logits_fast(sampler->cfg.grammar, v5->grammar_cache,
                                             logits, vocab_size) == ASMIE_OK) {
            *saved_g_out         = sampler->cfg.grammar;
            sampler->cfg.grammar = NULL;
        }
    }
}

/* Mathematically exact lossless tree node verification against child candidates.
 * Returns index of accepted child node (>= 1) or -1 if rejected (corrected token in *emitted_out). */
static int spec_tree_verify_children(const asmie_ctx_t *ctx,
                                     asmie_sampler_state_t *sampler,
                                     float *logits,
                                     uint32_t vocab_size,
                                     asmie_arena_t *scratch,
                                     const spec_tree_t *tr,
                                     int32_t cur_node,
                                     int32_t *emitted_out) {
    uint32_t child_ids[4];
    uint32_t n_children = 0U;
    uint32_t ci;
    for (ci = 1U; ci < tr->n_nodes && n_children < 4U; ci++) {
        if (tr->parent[ci] == cur_node) {
            child_ids[n_children++] = ci;
        }
    }

    asmie_grammar_t *saved_g = NULL;
    spec_tree_apply_v5_pre_hooks(ctx, sampler, logits, vocab_size, &saved_g);

    /* Leaf node (no children) or greedy decoding */
    if (n_children == 0U ||
        asmie_fs_isnanf(sampler->cfg.temperature) ||
        sampler->cfg.temperature <= 1e-7f ||
        sampler->cfg.top_k == 1U) {
        int32_t tok = asmie_sampler_sample(sampler, logits, vocab_size, scratch);
        if (saved_g) {
            sampler->cfg.grammar = saved_g;
            if (sampler->cfg.grammar_tok &&
                sampler->cfg.grammar->mode != ASMIE_GRAMMAR_NONE) {
                (void)asmie_grammar_accept_token(sampler->cfg.grammar,
                                                 sampler->cfg.grammar_tok,
                                                 tok);
            }
        }
        *emitted_out = tok;
        for (ci = 0U; ci < n_children; ci++) {
            if (tr->tokens[child_ids[ci]] == tok) {
                return (int)child_ids[ci];
            }
        }
        return -1;
    }

    /* Stochastic exact lossless multi-child sequential Leviathan verification */
    asmie_sampler_build_probs(sampler, logits, vocab_size, scratch);
    float rem_mass = 1.0f;
    int   acc_node = -1;
    int32_t chosen = 0;

    for (ci = 0U; ci < n_children; ci++) {
        int32_t cand = tr->tokens[child_ids[ci]];
        float   p_c  = (cand >= 0 && (uint32_t)cand < vocab_size) ? logits[cand] : 0.0f;
        float   p_eff = (rem_mass > 0.0f) ? (p_c / rem_mass) : 0.0f;
        float   u    = asmie_sampler_rand_f32(sampler);

        if (p_eff > 0.0f && u <= p_eff) {
            acc_node = (int)child_ids[ci];
            chosen   = cand;
            break;
        }
        if (cand >= 0 && (uint32_t)cand < vocab_size) {
            rem_mass -= logits[cand];
            logits[cand] = 0.0f;
        }
        if (rem_mass <= 1e-12f) {
            acc_node = (int)child_ids[ci];
            chosen   = cand;
            break;
        }
    }

    if (acc_node < 0) {
        float    rem_sum = 0.0f;
        uint32_t v;
        for (v = 0U; v < vocab_size; v++) {
            rem_sum += logits[v];
        }
        if (rem_sum <= 0.0f) {
            chosen   = tr->tokens[child_ids[0]];
            acc_node = (int)child_ids[0];
        } else {
            float inv = 1.0f / rem_sum;
            for (v = 0U; v < vocab_size; v++) {
                logits[v] *= inv;
            }
            chosen = asmie_sampler_draw_from_probs(sampler, logits, vocab_size);
        }
    }

    if (saved_g) {
        sampler->cfg.grammar = saved_g;
    }
    asmie_sampler_record_token(sampler, chosen);
    if (sampler->cfg.grammar && sampler->cfg.grammar_tok &&
        sampler->cfg.grammar->mode != ASMIE_GRAMMAR_NONE) {
        (void)asmie_grammar_accept_token(sampler->cfg.grammar,
                                         sampler->cfg.grammar_tok,
                                         chosen);
    }
    *emitted_out = chosen;
    return acc_node;
}

asmie_spec_tree_cfg_t asmie_spec_tree_cfg_default(void) {
    asmie_spec_tree_cfg_t cfg;
    asmie_fs_memzero(&cfg, sizeof(cfg));
    cfg.struct_size      = (uint32_t)sizeof(asmie_spec_tree_cfg_t);
    cfg.flags            = ASMIE_SPEC_TREE_FLAG_USE_SAM | ASMIE_SPEC_TREE_FLAG_USE_TREE;
    cfg.max_draft_nodes  = 7U; /* 7 drafts + 1 root = 8 nodes (exact M=8 zero-tail GEMM!) */
    cfg.max_branch_width = 2U;
    cfg.min_match_len    = 2U;
    cfg.draft_exit_layer = 0U;
    return cfg;
}

asmie_status_t asmie_generate_speculative_tree(asmie_ctx_t *ctx,
                                               const int32_t *prompt,
                                               size_t n_prompt,
                                               uint32_t max_new_tokens,
                                               const asmie_spec_tree_cfg_t *tcfg,
                                               const asmie_sampler_config_t *scfg,
                                               asmie_token_cb cb,
                                               void *user_ctx,
                                               asmie_spec_stats_t *stats) {
    if (stats) {
        asmie_fs_memzero(stats, sizeof(*stats));
    }
    if (!ctx || !ctx->model || (n_prompt > 0U && !prompt)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (tcfg && tcfg->struct_size != (uint32_t)sizeof(asmie_spec_tree_cfg_t)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (n_prompt > (size_t)UINT32_MAX) {
        return ASMIE_ERR_OVERFLOW;
    }
    if (max_new_tokens == 0U) {
        return ASMIE_OK;
    }

    asmie_spec_tree_cfg_t eff = tcfg ? *tcfg : asmie_spec_tree_cfg_default();
    if (eff.max_draft_nodes == 0U) {
        eff.max_draft_nodes = 8U;
    }
    if (eff.max_draft_nodes > 15U) {
        eff.max_draft_nodes = 15U;
    }
    if (eff.max_branch_width == 0U) {
        eff.max_branch_width = 1U;
    }
    if (eff.max_branch_width > 4U) {
        eff.max_branch_width = 4U;
    }
    if (eff.min_match_len == 0U) {
        eff.min_match_len = 2U;
    }

    const asmie_model_t *model = ctx->model;
    uint32_t vocab_size = model->cfg.vocab_size;

    asmie_sampler_config_t eff_scfg = scfg ? *scfg : asmie_sampler_default_config();
    if (eff_scfg.grammar && !eff_scfg.grammar_tok) {
        eff_scfg.grammar_tok = &model->tokenizer;
    }
    int32_t recent_buf[256];
    asmie_fs_memzero(recent_buf, sizeof(recent_buf));
    if (eff_scfg.repeat_last_n > 256U) {
        eff_scfg.repeat_last_n = 256U;
    }
    asmie_sampler_state_t sampler;
    asmie_sampler_init(&sampler, &eff_scfg,
                       (eff_scfg.repeat_last_n > 0U) ? recent_buf : NULL);

    /* Zero-malloc SAM arena (prefer workspace mark if room, else stack!) */
    asmie_sam_t        stack_sam;
    asmie_sam_t       *sam        = &stack_sam;
    asmie_arena_mark_t sam_mark   = asmie_arena_mark(&ctx->workspace);
    int                sam_arena  = 0;
    if (asmie_arena_remaining(&ctx->workspace) >= sizeof(asmie_sam_t) + 128U) {
        asmie_sam_t *as = (asmie_sam_t *)asmie_arena_alloc(&ctx->workspace,
                                                           sizeof(asmie_sam_t), 64U);
        if (as) {
            sam       = as;
            sam_arena = 1;
        }
    }
    sam_reset(sam);

    /* Seed SAM from any existing context history (e.g. restored prefix) */
    if (ctx->spec.history_tokens && ctx->spec.history_len > 0U) {
        uint32_t k;
        for (k = 0U; k < ctx->spec.history_len; k++) {
            sam_extend(sam, ctx->spec.history_tokens[k]);
        }
    }

    int32_t stop_id = -1;
    if (model->tokenizer.type != ASMIE_TOK_NONE &&
        model->tokenizer.vocab_size > 0U &&
        model->tokenizer.eos_id >= 0) {
        stop_id = model->tokenizer.eos_id;
    }

    uint64_t t0_ns          = asmie_time_ns();
    uint64_t total_drafted  = 0U;
    uint64_t total_accepted = 0U;
    uint64_t verify_steps   = 0U;
    uint32_t generated      = 0U;
    uint32_t pos            = (uint32_t)ctx->kv.total_seen;
    float   *logits         = NULL;
    asmie_status_t st       = ASMIE_OK;

    /* 1. Prefill prompt tokens (or resume from restored prefix) */
    if (n_prompt > 0U) {
        size_t i;
        for (i = 0U; i < n_prompt; i++) {
            asmie_sampler_record_token(&sampler, prompt[i]);
            sam_extend(sam, prompt[i]);
            asmie_spec_record_token(&ctx->spec, prompt[i]);
        }
        st = asmie_eval_batch(ctx, prompt, (uint32_t)n_prompt, pos, &logits);
        if (st != ASMIE_OK) goto done;
        pos += (uint32_t)n_prompt;
    } else if (ctx->kv.total_seen > 0U && ctx->logits != NULL) {
        logits = ctx->logits;
    } else {
        int32_t seed_tok = (model->tokenizer.type != ASMIE_TOK_NONE &&
                            model->tokenizer.vocab_size > 0U &&
                            model->tokenizer.bos_id >= 0 &&
                            (uint32_t)model->tokenizer.bos_id < vocab_size)
                               ? model->tokenizer.bos_id
                               : 0;
        asmie_sampler_record_token(&sampler, seed_tok);
        sam_extend(sam, seed_tok);
        asmie_spec_record_token(&ctx->spec, seed_tok);
        st = asmie_eval_token(ctx, seed_tok, pos, &logits);
        if (st != ASMIE_OK) goto done;
        pos += 1U;
    }

    /* 2. Sample first generated token */
    int32_t next_tok;
    {
        asmie_grammar_t *saved_g = NULL;
        spec_tree_apply_v5_pre_hooks(ctx, &sampler, logits, vocab_size, &saved_g);
        next_tok = asmie_sampler_sample(&sampler, logits, vocab_size, &ctx->workspace);
        if (saved_g) {
            sampler.cfg.grammar = saved_g;
            if (sampler.cfg.grammar_tok &&
                sampler.cfg.grammar->mode != ASMIE_GRAMMAR_NONE) {
                (void)asmie_grammar_accept_token(sampler.cfg.grammar,
                                                 sampler.cfg.grammar_tok,
                                                 next_tok);
            }
        }
    }
    sam_extend(sam, next_tok);
    asmie_spec_record_token(&ctx->spec, next_tok);

    if (stop_id >= 0 && next_tok == stop_id) {
        goto done;
    }
    generated++;
    if (spec_tree_emit_cb(ctx, cb, user_ctx, next_tok) != 0) {
        goto done;
    }
    if (stop_id < 0 && eff_scfg.grammar && asmie_grammar_is_terminal(eff_scfg.grammar)) {
        goto done;
    }

    /* 3. O(1) SAM + 16-Node Batched Tree Verification Loop */
    while (generated < max_new_tokens) {
        if (ctx->kv.sink_len == 0U && pos >= ctx->kv.max_seq_len) {
            break;
        }

        uint32_t rem_gen    = max_new_tokens - generated;
        uint32_t max_nodes  = (rem_gen > 1U) ? (eff.max_draft_nodes + 1U) : 1U;
        if (max_nodes > ASMIE_SPEC_TREE_MAX) {
            max_nodes = ASMIE_SPEC_TREE_MAX;
        }
        uint32_t max_depth = (rem_gen > 1U) ? (rem_gen - 1U) : 0U;
        if (max_depth > eff.max_draft_nodes) {
            max_depth = eff.max_draft_nodes;
        }
        if (ctx->kv.sink_len == 0U && ctx->kv.max_seq_len > 0U) {
            uint32_t room = ctx->kv.max_seq_len - pos;
            if (max_nodes > room) max_nodes = room;
            if (room <= 1U) {
                max_depth = 0U;
            } else if (max_depth > room - 1U) {
                max_depth = room - 1U;
            }
        }
        /* Avoid tree verification across ring wrap or SSM/DeltaNet mutation */
        if (ctx->kv.ssm_h_state != NULL || ctx->deltanet_state != NULL ||
            (ctx->kv.sink_len > 0U && ctx->kv.seq_len + max_nodes > ctx->kv.max_seq_len)) {
            max_nodes = 1U;
            max_depth = 0U;
        }

        spec_tree_t tr;
        build_spec_tree(ctx, sam, next_tok, pos, &eff, max_nodes, max_depth, &tr);

        if (tr.n_nodes <= 1U) {
            /* Standard 1-token step when no SAM/LayerSkip draft exists */
            st = asmie_eval_token(ctx, next_tok, pos, &logits);
            if (st != ASMIE_OK) goto done;
            pos++;
            verify_steps++;

            asmie_grammar_t *saved_g = NULL;
            spec_tree_apply_v5_pre_hooks(ctx, &sampler, logits, vocab_size, &saved_g);
            next_tok = asmie_sampler_sample(&sampler, logits, vocab_size, &ctx->workspace);
            if (saved_g) {
                sampler.cfg.grammar = saved_g;
                if (sampler.cfg.grammar_tok &&
                    sampler.cfg.grammar->mode != ASMIE_GRAMMAR_NONE) {
                    (void)asmie_grammar_accept_token(sampler.cfg.grammar,
                                                     sampler.cfg.grammar_tok,
                                                     next_tok);
                }
            }
            sam_extend(sam, next_tok);
            asmie_spec_record_token(&ctx->spec, next_tok);

            if (stop_id >= 0 && next_tok == stop_id) {
                break;
            }
            generated++;
            if (spec_tree_emit_cb(ctx, cb, user_ctx, next_tok) != 0) {
                break;
            }
            if (stop_id < 0 && eff_scfg.grammar && asmie_grammar_is_terminal(eff_scfg.grammar)) {
                break;
            }
            continue;
        }

        /* Evaluate entire candidate tree (up to 16 nodes) in ONE batched tiled-GEMM pass! */
        verify_steps++;
        total_drafted += (uint64_t)(tr.n_nodes - 1U);

        float              stack_logits[8192];
        float             *logits_mat  = NULL;
        asmie_arena_mark_t l_mark      = asmie_arena_mark(&ctx->workspace);
        int                used_arena  = 0;
        int                used_layers = 0;
        size_t             mat_elems   = (size_t)tr.n_nodes * (size_t)vocab_size;

        if (vocab_size > 0U &&
            (size_t)tr.n_nodes <= ((~(size_t)0U) / sizeof(float)) / (size_t)vocab_size) {
            if (mat_elems <= 8192U) {
                logits_mat = stack_logits;
                st = asmie_eval_tree_batch(ctx, tr.tokens, tr.depths, tr.mask,
                                           tr.n_nodes, pos, logits_mat);
            } else if (asmie_arena_remaining(&ctx->workspace) >=
                       mat_elems * sizeof(float) + 128U) {
                logits_mat = (float *)asmie_arena_alloc(&ctx->workspace,
                                                        mat_elems * sizeof(float), 64U);
                if (logits_mat) {
                    used_arena = 1;
                    st = asmie_eval_tree_batch(ctx, tr.tokens, tr.depths, tr.mask,
                                               tr.n_nodes, pos, logits_mat);
                } else {
                    st = ASMIE_ERR_OOM;
                }
            } else {
                st = asmie_v5_eval_batch_layers(ctx, tr.tokens, tr.depths, tr.mask,
                                                tr.n_nodes, pos);
                if (st == ASMIE_OK) {
                    used_layers = 1;
                }
            }
        } else {
            st = ASMIE_ERR_OVERFLOW;
        }

        if (st != ASMIE_OK) {
            if (used_arena) asmie_arena_rewind(&ctx->workspace, l_mark);
            goto done;
        }

        /* Walk exact lossless accepted path from root node 0 */
        uint32_t accepted_nodes[ASMIE_SPEC_TREE_MAX];
        uint32_t n_path        = 0U;
        int32_t  cur_node      = 0;
        uint32_t last_row_used = 0U;
        int      stopped       = 0;

        while (generated < max_new_tokens) {
            accepted_nodes[n_path++] = (uint32_t)cur_node;
            last_row_used = (uint32_t)cur_node;

            float *row_logits = NULL;
            if (used_layers) {
                st = asmie_v5_eval_lm_head_from_batch(ctx, (uint32_t)cur_node, &row_logits);
                if (st != ASMIE_OK) {
                    if (used_arena) asmie_arena_rewind(&ctx->workspace, l_mark);
                    goto done;
                }
            } else {
                row_logits = logits_mat + (size_t)cur_node * (size_t)vocab_size;
            }

            int32_t emitted = 0;
            int next_node = spec_tree_verify_children(ctx, &sampler, row_logits, vocab_size,
                                                      &ctx->workspace, &tr, cur_node, &emitted);
            sam_extend(sam, emitted);
            asmie_spec_record_token(&ctx->spec, emitted);
            next_tok = emitted;

            if (next_node >= 0) {
                total_accepted++;
            }

            if (stop_id >= 0 && emitted == stop_id) {
                stopped = 1;
                break;
            }
            generated++;
            if (spec_tree_emit_cb(ctx, cb, user_ctx, emitted) != 0) {
                stopped = 1;
                break;
            }
            if (stop_id < 0 && eff_scfg.grammar && asmie_grammar_is_terminal(eff_scfg.grammar)) {
                stopped = 1;
                break;
            }
            if (next_node < 0 || generated >= max_new_tokens) {
                break;
            }
            cur_node = (int32_t)next_node;
        }

        /* Compact accepted tree path KV slots in-place + O(1) rollback! */
        compact_kv_tree_slots(&ctx->kv, pos, accepted_nodes, n_path);
        if (pos + n_path < ctx->kv.seq_len) {
            (void)asmie_kv_rollback(&ctx->kv, pos + n_path);
        }
        if (!used_layers && logits_mat && ctx->logits) {
            asmie_fs_memcpy(ctx->logits,
                            logits_mat + (size_t)last_row_used * (size_t)vocab_size,
                            (size_t)vocab_size * sizeof(float));
        }
        if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
            if (logits_mat == stack_logits) {
                asmie_secure_zero(stack_logits, mat_elems * sizeof(float));
            } else if (used_arena && logits_mat) {
                asmie_secure_zero(logits_mat, mat_elems * sizeof(float));
            }
        }
        if (used_arena) {
            asmie_arena_rewind(&ctx->workspace, l_mark);
        }

        pos += n_path;
        if (stopped) {
            break;
        }
    }

done:
    if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
        asmie_secure_zero(recent_buf, sizeof(recent_buf));
        asmie_secure_zero(sam, sizeof(*sam));
    }
    if (sam_arena) {
        asmie_arena_rewind(&ctx->workspace, sam_mark);
    }

    ctx->spec.total_drafted  += total_drafted;
    ctx->spec.total_accepted += total_accepted;
    ctx->spec.total_steps    += verify_steps;
    ctx->perf.spec_drafted    = ctx->spec.total_drafted;
    ctx->perf.spec_accepted   = ctx->spec.total_accepted;

    if (stats) {
        uint64_t t1_ns = asmie_time_ns();
        stats->total_drafted   = total_drafted;
        stats->total_accepted  = total_accepted;
        stats->verify_steps    = verify_steps;
        stats->total_generated = (uint64_t)generated;
        stats->elapsed_ns      = (t1_ns >= t0_ns) ? (t1_ns - t0_ns) : 0U;
    }
    return st;
}

#else /* ASMIE_ARCH_ARM_CORTEX_M */

asmie_spec_tree_cfg_t asmie_spec_tree_cfg_default(void) {
    asmie_spec_tree_cfg_t cfg;
    asmie_fs_memzero(&cfg, sizeof(cfg));
    cfg.struct_size = (uint32_t)sizeof(asmie_spec_tree_cfg_t);
    return cfg;
}

asmie_status_t asmie_generate_speculative_tree(asmie_ctx_t *ctx, const int32_t *prompt,
                                               size_t n_prompt, uint32_t max_new_tokens,
                                               const asmie_spec_tree_cfg_t *tcfg,
                                               const asmie_sampler_config_t *scfg,
                                               asmie_token_cb cb, void *user_ctx,
                                               asmie_spec_stats_t *stats) {
    ASMIE_UNUSED(ctx); ASMIE_UNUSED(prompt); ASMIE_UNUSED(n_prompt);
    ASMIE_UNUSED(max_new_tokens); ASMIE_UNUSED(tcfg); ASMIE_UNUSED(scfg);
    ASMIE_UNUSED(cb); ASMIE_UNUSED(user_ctx); ASMIE_UNUSED(stats);
    return ASMIE_ERR_UNSUPPORTED;
}

#endif /* !ASMIE_ARCH_ARM_CORTEX_M */
