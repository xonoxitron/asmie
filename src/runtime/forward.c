/*
 * ASMIE - Assembly Inference Engine
 * forward.c - Universal Multi-Architecture LLM Forward Runtime
 *
 * Supports:
 *   - Dense Transformers (LLaMA 1/2/3, Mistral, Qwen2, Gemma 1/2, Phi-3, GPT-2)
 *   - BitNet b1.58 Ternary Transformers (SubLN + TQ1_58 T-MAC Register-LUT)
 *   - DeepSeek-V2/V3 Multi-Head Latent Attention (MLA)
 *   - Sparse Top-K Mixture-of-Experts (Mixtral, DeepSeek-MoE, Qwen-MoE)
 *   - Linear-Time State Space Models (Mamba, RWKV, Hybrid)
 *   - Fused RMSNorm+Q8_0 Quant, Fused Gate+Up SwiGLU, Online FlashAttention
 *   - Multi-Token Prefill Tiled GEMM, Multi-Threaded Parallel Dispatch, Out-of-Core Streaming
 *   - Static-Liveness Zero-Malloc Arena (100% freestanding C99 on bare-metal MCUs!)
 */

#include "../core/core_internal.h"
#include "../accel/accel_internal.h"

#if !ASMIE_FREESTANDING
#  include <stdlib.h>
#endif

/* ============================================================================
 * 1. Static-Liveness Buffer Slots & Internal Layout Descriptor
 * ============================================================================ */

enum {
    LBUF_X = 0,          /* Residual hidden stream [H] */
    LBUF_XB,             /* Normalized hidden / attn output proj tmp */
    LBUF_Q,              /* Query vector [q_dim] */
    LBUF_K,              /* Key vector [kv_dim] (dead immediately after KV write) */
    LBUF_V,              /* Value vector [v_dim] (dead immediately after KV write) */
    LBUF_ATTN_OUT,       /* Attention head concat [n_heads * v_head_dim] */
    LBUF_ATTN_SCRATCH,   /* Online FlashAttention O(v_head_dim) scratch */
    LBUF_FFN_GATE,       /* FFN gate / activated hidden [ffn_dim] */
    LBUF_FFN_UP,         /* FFN up [ffn_dim] (size 0 if always fused!) */
    LBUF_ACT_QUANT,      /* Dynamic Q8_0 / Q8_K / TQ1_58 LUT activation scratch */
#if !ASMIE_ARCH_ARM_CORTEX_M
    LBUF_ROPE_CS,        /* On-the-fly RoPE cos/sin [rot_dim] */
    LBUF_MOE_ROUTER,     /* MoE router logits [n_experts] */
    LBUF_MOE_ACC,        /* MoE weighted expert output accumulator [H] */
    LBUF_MOE_EXP_OUT,    /* MoE per-expert output [H] (non-aliasing with FFN) */
    LBUF_QKV_TMP,        /* Fused wqkv projection temp [q_dim + kv_dim + v_dim] */
    LBUF_MLA_Q_LAT,      /* MLA compressed Q latent [q_lora_rank] */
    LBUF_MLA_KV_LAT,     /* MLA compressed KV latent [kv_lora_rank + qk_rope_head_dim] */
    LBUF_MLA_KVB,        /* MLA expanded KV_B [n_heads * (qk_nope + v_head_dim)] */
    LBUF_SSM_WORK,       /* Mamba/RWKV SSM scratch */
    LBUF_NORM_TMP,       /* Non-F32 or Gemma (+1) norm weight temp [max(H, ffn_dim)] */
    LBUF_DN_GATE,        /* Gated DeltaNet output gate [o_in_dim] + alpha/beta [2*n_heads] */
    LBUF_MOE_ACT_Q,      /* Dedicated non-aliasing MoE input quant buffer (1x quant!) */
#endif
    LBUF_COUNT
};

#if !ASMIE_ARCH_ARM_CORTEX_M
typedef struct asmie_repack_entry_s {
    const void           *src_data;
    void                 *repacked_data;
    size_t                m;
    size_t                k;
    asmie_repack_layout_t layout;
    uint32_t              grp_rows;
    size_t                grp_bytes;
} asmie_repack_entry_t;
#endif

typedef struct asmie_ctx_layout_s {
    uint32_t             magic;
    uint32_t             n_heads;
    uint32_t             n_kv_heads;
    uint32_t             head_dim;
    uint32_t             v_head_dim;
    uint32_t             q_dim;
    uint32_t             kv_dim;
    uint32_t             v_dim;
    uint32_t             ffn_dim;
    uint32_t             rot_dim;
    float                attn_scale;
    float                norm_eps;
    float                rope_freq_base;
    float                rope_freq_scale;
    uint32_t             has_tq1_58;
    uint32_t             needs_unfused_up;
    size_t               act_quant_bytes;
    size_t               activation_peak_bytes;
    uint8_t             *act_base;
#if !ASMIE_ARCH_ARM_CORTEX_M
    uint32_t             rope_table_len;
    uint32_t             max_batch_tokens;
    uint32_t             has_q8_k;
    uint32_t             has_ssm;
    uint32_t             has_mla;
    uint32_t             mla_absorbed;
    uint32_t             has_moe;
    uint32_t             needs_norm_tmp;
    uint32_t             has_wqkv;
    uint32_t             has_deltanet;
    uint32_t             n_deltanet_layers;
    uint32_t             has_frontier_attn;
    uint32_t             has_attn_gate;
    float               *batch_x;         /* [B, H] */
    float               *batch_xb;        /* [B, max_proj] */
    float               *batch_q;         /* [B, q_dim] */
    float               *batch_k;         /* [B, kv_dim] */
    float               *batch_v;         /* [B, v_dim] */
    float               *batch_ffn_a;     /* [B, ffn_dim] */
    float               *batch_ffn_b;     /* [B, ffn_dim] */
    void                *batch_q8;        /* [B, max_q8_row_bytes] */
    uint32_t             norm_tmp_stride; /* Stride (floats) between w and b in LBUF_NORM_TMP */
    asmie_ctx_t         *draft_ctx;       /* Optional external draft-model context (zero-malloc!) */
    asmie_v5_ctx_ext_t  *v5_ext;          /* Optional v0.5 accel ext (NULL on MCU/host-sim!) */
    asmie_repack_entry_t *repack_entries; /* Optional context-local repacked weight lookup */
    uint32_t             n_repack_entries;
#endif
    asmie_liveness_buf_t bufs[LBUF_COUNT];
} asmie_ctx_layout_t;

#define ASMIE_LAYOUT_MAGIC UINT32_C(0x41534D4C) /* "ASML" */

ASMIE_INLINE asmie_ctx_layout_t *ctx_get_layout(const asmie_ctx_t *ctx) {
    if (!ctx || !ctx->workspace.base) {
        return NULL;
    }
    uintptr_t base = (uintptr_t)ctx->workspace.base;
    uintptr_t aligned = (base + 7U) & ~(uintptr_t)7U;
    asmie_ctx_layout_t *lay = (asmie_ctx_layout_t *)aligned;
    return (lay->magic == ASMIE_LAYOUT_MAGIC) ? lay : NULL;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
asmie_ctx_t *asmie_ctx_get_draft(const asmie_ctx_t *ctx) {
    const asmie_ctx_layout_t *lay = ctx_get_layout(ctx);
    return lay ? lay->draft_ctx : NULL;
}

asmie_v5_ctx_ext_t *asmie_ctx_get_v5_ext(const asmie_ctx_t *ctx) {
    const asmie_ctx_layout_t *lay = ctx_get_layout(ctx);
    return lay ? lay->v5_ext : NULL;
}
#endif

ASMIE_INLINE void *lay_ptr(const asmie_ctx_layout_t *lay, int slot) {
    if (!lay || lay->bufs[slot].size_bytes == 0U) {
        return NULL;
    }
    return asmie_liveness_ptr(lay->act_base, &lay->bufs[slot]);
}

/* ============================================================================
 * 2. Helper Queries & Weight Dtype Analysis
 * ============================================================================ */

static int dtype_uses_q8_k_act(asmie_dtype_t dt, size_t k) {
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(dt);
    ASMIE_UNUSED(k);
    return 0;
#else
    return (dt == ASMIE_DTYPE_Q4_K || dt == ASMIE_DTYPE_Q6_K) &&
           (k > 0U) && ((k % ASMIE_QK_K) == 0U);
#endif
}

static int dtype_uses_q8_0_act(asmie_dtype_t dt, size_t k) {
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(k);
    return (dt == ASMIE_DTYPE_Q8_0 || dt == ASMIE_DTYPE_Q4_0);
#else
    if (dt == ASMIE_DTYPE_Q8_0 || dt == ASMIE_DTYPE_Q4_0 || dt == ASMIE_DTYPE_Q4_1) {
        return 1;
    }
    if ((dt == ASMIE_DTYPE_Q4_K || dt == ASMIE_DTYPE_Q6_K) && !dtype_uses_q8_k_act(dt, k)) {
        return 1;
    }
    return 0;
#endif
}

static int dtype_uses_tq_lut(asmie_dtype_t dt) {
    return (dt == ASMIE_DTYPE_TQ1_58 || dt == ASMIE_DTYPE_TQ1_58_TILE);
}

static int tensor_is_lut_tiled(const asmie_tensor_t *t) {
    return (t->dtype == ASMIE_DTYPE_TQ1_58_TILE) ||
           (t->dtype == ASMIE_DTYPE_TQ1_58 &&
            (t->flags & ASMIE_TENSOR_FLAG_LUT_TILED) != 0U);
}

static int tensor_supports_fused_swiglu(const asmie_tensor_t *wg,
                                        const asmie_tensor_t *wu) {
    if (!asmie_tensor_is_valid(wg) || !asmie_tensor_is_valid(wu)) {
        return 0;
    }
    if (!wg->data || !wu->data) {
        return 0;
    }
    if ((wg->flags & ASMIE_TENSOR_FLAG_TRANSPOSED) != 0U ||
        (wu->flags & ASMIE_TENSOR_FLAG_TRANSPOSED) != 0U) {
        return 0;
    }
    if (wg->dtype != wu->dtype) {
        return 0;
    }
    if (wg->dtype == ASMIE_DTYPE_F32 ||
        wg->dtype == ASMIE_DTYPE_Q8_0 ||
        wg->dtype == ASMIE_DTYPE_Q4_0) {
        return 1;
    }
    if (tensor_is_lut_tiled(wg) && tensor_is_lut_tiled(wu)) {
        return 1;
    }
    return 0;
}

static void inspect_tensor_dtype(const asmie_tensor_t *t, asmie_ctx_layout_t *lay) {
    if (!asmie_tensor_is_valid(t)) {
        return;
    }
    if (dtype_uses_tq_lut(t->dtype)) {
        lay->has_tq1_58 = 1U;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (t->dtype == ASMIE_DTYPE_Q4_K || t->dtype == ASMIE_DTYPE_Q6_K) {
        lay->has_q8_k = 1U;
    }
#endif
}

#if !ASMIE_ARCH_ARM_CORTEX_M
static int mla_can_absorb_model(const asmie_model_t *model,
                                const asmie_ctx_params_t *params) {
    const asmie_model_config_t *cfg = &model->cfg;
    uint32_t lat_dim;
    uint32_t l;

    if (!model || !model->layers || cfg->n_layers == 0U || cfg->kv_lora_rank == 0U) {
        return 0;
    }
    lat_dim = cfg->kv_lora_rank + cfg->qk_rope_head_dim;
    if (lat_dim == 0U || lat_dim > 1024U) {
        return 0;
    }
    if (params && (params->flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U && lat_dim > 256U) {
        return 0;
    }
    for (l = 0U; l < cfg->n_layers; l++) {
        const asmie_layer_weights_t *lw = &model->layers[l];
        if (lw->type == ASMIE_LAYER_MAMBA_SSM || lw->type == ASMIE_LAYER_RWKV_SSM ||
            lw->type == ASMIE_LAYER_GATED_DELTANET) {
            continue;
        }
        if (!asmie_tensor_is_valid(&lw->wkv_a) || !asmie_tensor_is_valid(&lw->wkv_b) ||
            !lw->wkv_b.data || (lw->wkv_b.flags & ASMIE_TENSOR_FLAG_TRANSPOSED) != 0U) {
            return 0;
        }
    }
    return 1;
}

static asmie_model_config_t mla_build_kv_cfg(const asmie_model_config_t *cfg,
                                             uint32_t mla_absorbed) {
    asmie_model_config_t kv_cfg = *cfg;
    if (mla_absorbed != 0U) {
        kv_cfg.n_kv_heads       = 1U;
        kv_cfg.head_dim         = cfg->kv_lora_rank + cfg->qk_rope_head_dim;
        kv_cfg.v_head_dim       = cfg->kv_lora_rank;
        kv_cfg.kv_lora_rank     = 0U;
        kv_cfg.qk_nope_head_dim = 0U;
        kv_cfg.qk_rope_head_dim = 0U;
    }
    return kv_cfg;
}

#if !ASMIE_MCU
static asmie_repack_layout_t repack_resolve_auto(asmie_dtype_t dt) {
    if (dt == ASMIE_DTYPE_Q4_0) {
#if ASMIE_ARCH_AARCH64
        return ASMIE_REPACK_Q4_0_R4;
#else
        return ASMIE_REPACK_Q4_0_R8;
#endif
    }
    if (dt == ASMIE_DTYPE_Q4_K) {
        return ASMIE_REPACK_Q4_K_R4;
    }
    if (dt == ASMIE_DTYPE_Q8_0) {
        return ASMIE_REPACK_Q8_0_R8;
    }
    return ASMIE_REPACK_AUTO;
}

static size_t repack_tensor_req(const asmie_tensor_t *t,
                                asmie_repack_layout_t *layout_out,
                                uint32_t *grp_rows_out,
                                size_t *grp_bytes_out) {
    asmie_repack_layout_t lay_id;
    size_t m, k, req;
    if (!asmie_tensor_is_valid(t) || !t->data ||
        (t->flags & ASMIE_TENSOR_FLAG_TRANSPOSED) != 0U ||
        t->n_dims < 2U) {
        return 0U;
    }
    lay_id = repack_resolve_auto(t->dtype);
    if (lay_id == ASMIE_REPACK_AUTO) {
        return 0U;
    }
    k = (size_t)t->ne[0];
    m = (size_t)t->ne[1];
    req = asmie_repack_bytes_required(t->dtype, m, k, lay_id);
    if (req == 0U) {
        return 0U;
    }
    if (layout_out) {
        *layout_out = lay_id;
    }
    if (grp_rows_out && grp_bytes_out) {
        if (lay_id == ASMIE_REPACK_Q4_0_R4) {
            *grp_rows_out  = 4U;
            *grp_bytes_out = (k / ASMIE_QK_Q4_0) * 72U;
        } else if (lay_id == ASMIE_REPACK_Q4_0_R8) {
            *grp_rows_out  = 8U;
            *grp_bytes_out = (k / ASMIE_QK_Q4_0) * 144U;
        } else if (lay_id == ASMIE_REPACK_Q8_0_R8) {
            *grp_rows_out  = 8U;
            *grp_bytes_out = (k / ASMIE_QK_Q8_0) * 272U;
        } else if (lay_id == ASMIE_REPACK_Q4_K_R4) {
            *grp_rows_out  = 4U;
            *grp_bytes_out = (k / ASMIE_QK_K) * 608U;
        } else if (lay_id == ASMIE_REPACK_Q4_K_R8) {
            *grp_rows_out  = 8U;
            *grp_bytes_out = (k / ASMIE_QK_K) * 1216U;
        } else {
            *grp_rows_out  = 1U;
            *grp_bytes_out = 0U;
        }
    }
    return req;
}

static size_t ctx_calc_repack_bytes(const asmie_model_t *model,
                                    const asmie_ctx_params_t *params,
                                    uint32_t *n_entries_out) {
    size_t   total = 0U;
    uint32_t count = 0U;
    uint32_t l;
    if (n_entries_out) {
        *n_entries_out = 0U;
    }
    if (!model || !model->layers || !params ||
        (params->flags & ASMIE_CTX_FLAG_REPACK_WEIGHTS) == 0U) {
        return 0U;
    }
    for (l = 0U; l < model->cfg.n_layers; l++) {
        const asmie_layer_weights_t *lw = &model->layers[l];
        const asmie_tensor_t *ts[7];
        uint32_t ti;
        ts[0] = &lw->wq;     ts[1] = &lw->wk;   ts[2] = &lw->wv;   ts[3] = &lw->wo;
        ts[4] = &lw->w_gate; ts[5] = &lw->w_up; ts[6] = &lw->w_down;
        for (ti = 0U; ti < 7U; ti++) {
            size_t req = repack_tensor_req(ts[ti], NULL, NULL, NULL);
            if (req > 0U) {
                total += asmie_align_up(req, 64U);
                count++;
            }
        }
    }
    if (count > 0U) {
        total += asmie_align_up((size_t)count * sizeof(asmie_repack_entry_t), 64U);
    }
    if (n_entries_out) {
        *n_entries_out = count;
    }
    return total;
}
#endif /* !ASMIE_MCU */

static void inspect_norm_tensor(const asmie_tensor_t *t, asmie_ctx_layout_t *lay) {
    if (asmie_tensor_is_valid(t) &&
        (t->dtype != ASMIE_DTYPE_F32 || !t->data ||
         (t->flags & ASMIE_TENSOR_FLAG_STREAM) != 0U)) {
        lay->needs_norm_tmp = 1U;
    }
}
#endif

static void ctx_analyze_model(const asmie_model_t *model,
                              const asmie_ctx_params_t *params,
                              asmie_ctx_layout_t *lay) {
    const asmie_model_config_t *cfg = &model->cfg;
    asmie_fs_memzero(lay, sizeof(*lay));
    lay->magic = ASMIE_LAYOUT_MAGIC;

    uint32_t H = cfg->hidden_size;
    lay->n_heads    = (cfg->n_heads > 0U) ? cfg->n_heads : 1U;
    lay->n_kv_heads = (cfg->n_kv_heads > 0U) ? cfg->n_kv_heads : lay->n_heads;
    lay->head_dim   = (cfg->head_dim > 0U) ? cfg->head_dim : (H / lay->n_heads);
    lay->v_head_dim = (cfg->v_head_dim > 0U) ? cfg->v_head_dim : lay->head_dim;

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (cfg->kv_lora_rank > 0U) {
        lay->has_mla = 1U;
        if (cfg->qk_nope_head_dim + cfg->qk_rope_head_dim > 0U) {
            lay->head_dim = cfg->qk_nope_head_dim + cfg->qk_rope_head_dim;
        }
        lay->mla_absorbed = (uint32_t)mla_can_absorb_model(model, params);
    }
#endif

    lay->q_dim  = lay->n_heads * lay->head_dim;
    lay->kv_dim = lay->n_kv_heads * lay->head_dim;
    lay->v_dim  = lay->n_kv_heads * lay->v_head_dim;

    uint32_t ffn_d = cfg->intermediate_size;
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (cfg->expert_ffn_dim > ffn_d) {
        ffn_d = cfg->expert_ffn_dim;
    }
#endif
    if (ffn_d == 0U) {
        ffn_d = H;
    }
    lay->ffn_dim = ffn_d;

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (lay->has_mla && cfg->qk_rope_head_dim > 0U) {
        lay->rot_dim = cfg->qk_rope_head_dim;
    } else
#endif
    if (cfg->rope_dim > 0U && cfg->rope_dim <= lay->head_dim) {
        lay->rot_dim = cfg->rope_dim;
    } else {
        lay->rot_dim = lay->head_dim;
    }

#if ASMIE_ARCH_ARM_CORTEX_M
    /* 0.0f lets portable_flash_attn_head_f32 compute 1/sqrt(head_dim) via portable_rsqrtf
     * without linking a duplicate asmie_fs_sqrtf/rsqrtf into forward.o! */
    lay->attn_scale = cfg->attn_scale;
#else
    lay->attn_scale = (cfg->attn_scale > 0.0f)
                          ? cfg->attn_scale
                          : (1.0f / asmie_fs_sqrtf((float)lay->head_dim));
#endif
    lay->norm_eps        = (cfg->norm_eps > 0.0f) ? cfg->norm_eps : 1e-5f;
    lay->rope_freq_base  = (cfg->rope_freq_base > 0.0f) ? cfg->rope_freq_base : 10000.0f;
    lay->rope_freq_scale = (cfg->rope_freq_scale > 0.0f) ? cfg->rope_freq_scale : 1.0f;

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (cfg->norm_type == ASMIE_NORM_RMS_GEMMA ||
        (cfg->flags & ASMIE_MODEL_FLAG_STREAM_LAYERS) != 0U) {
        lay->needs_norm_tmp = 1U;
    }
    if (cfg->n_experts > 1U) {
        lay->has_moe = 1U;
    }
    if (cfg->arch == ASMIE_ARCH_MAMBA || cfg->arch == ASMIE_ARCH_RWKV ||
        cfg->arch == ASMIE_ARCH_HYBRID || cfg->ssm_d_state > 0U) {
        lay->has_ssm = 1U;
    }
    if (cfg->weight_dtype == ASMIE_DTYPE_Q4_K || cfg->weight_dtype == ASMIE_DTYPE_Q6_K) {
        lay->has_q8_k = 1U;
    }
    inspect_norm_tensor(&model->out_norm_w, lay);
    inspect_norm_tensor(&model->out_norm_b, lay);
#endif

    if (dtype_uses_tq_lut(cfg->weight_dtype)) {
        lay->has_tq1_58 = 1U;
    }
    inspect_tensor_dtype(&model->tok_emb, lay);
    inspect_tensor_dtype(&model->lm_head, lay);

    int all_fused_swiglu = (params->enable_fused_ops != 0U) &&
                           (cfg->act_type == ASMIE_ACT_SWIGLU) &&
                           (cfg->n_experts <= 1U);
    int has_any_gated_ffn = (cfg->act_type == ASMIE_ACT_SWIGLU ||
                             cfg->act_type == ASMIE_ACT_GEGLU);

    uint32_t l;
    for (l = 0U; l < cfg->n_layers && model->layers; l++) {
        const asmie_layer_weights_t *lw = &model->layers[l];
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (lw->type == ASMIE_LAYER_MAMBA_SSM || lw->type == ASMIE_LAYER_RWKV_SSM) {
            lay->has_ssm = 1U;
        }
        if (lw->type == ASMIE_LAYER_MOE_ATTN || lw->type == ASMIE_LAYER_MLA_MOE) {
            lay->has_moe = 1U;
        }
        if (lw->type == ASMIE_LAYER_GATED_DELTANET) {
            lay->has_deltanet = 1U;
            lay->n_deltanet_layers++;
        }
        if (lw->layer_flags != 0U || lw->layer_sliding_window > 0U ||
            lw->layer_rope_freq_base > 0.0f ||
            asmie_tensor_is_valid(&lw->q_norm_w) ||
            asmie_tensor_is_valid(&lw->k_norm_w) ||
            asmie_tensor_is_valid(&lw->wo_gate)) {
            lay->has_frontier_attn = 1U;
        }
        if ((lw->layer_flags & ASMIE_LAYER_FLAG_ATTN_OUT_GATE) != 0U ||
            asmie_tensor_is_valid(&lw->wo_gate)) {
            lay->has_attn_gate = 1U;
        }
        if (asmie_tensor_is_valid(&lw->wqkv)) {
            lay->has_wqkv = 1U;
        }
        inspect_norm_tensor(&lw->attn_norm_w, lay);
        inspect_norm_tensor(&lw->attn_norm_b, lay);
        inspect_norm_tensor(&lw->ffn_norm_w, lay);
        inspect_norm_tensor(&lw->ffn_norm_b, lay);
        inspect_norm_tensor(&lw->attn_sub_norm_w, lay);
        inspect_norm_tensor(&lw->ffn_sub_norm_w, lay);
        inspect_norm_tensor(&lw->q_a_norm, lay);
        inspect_norm_tensor(&lw->kv_a_norm, lay);
        inspect_norm_tensor(&lw->q_norm_w, lay);
        inspect_norm_tensor(&lw->k_norm_w, lay);
        inspect_norm_tensor(&lw->dn_norm_w, lay);
        inspect_tensor_dtype(&lw->wqkv, lay);
        inspect_tensor_dtype(&lw->wq_a, lay);
        inspect_tensor_dtype(&lw->wq_b, lay);
        inspect_tensor_dtype(&lw->wkv_a, lay);
        inspect_tensor_dtype(&lw->wkv_b, lay);
        inspect_tensor_dtype(&lw->moe_router_w, lay);
        inspect_tensor_dtype(&lw->ssm_in_proj, lay);
        inspect_tensor_dtype(&lw->ssm_x_proj, lay);
        inspect_tensor_dtype(&lw->ssm_dt_proj_w, lay);
        inspect_tensor_dtype(&lw->ssm_out_proj, lay);
        inspect_tensor_dtype(&lw->wo_gate, lay);
        inspect_tensor_dtype(&lw->dn_a_proj, lay);
        inspect_tensor_dtype(&lw->dn_b_proj, lay);
        inspect_tensor_dtype(&lw->dn_g_proj, lay);
        if (lw->experts && cfg->n_experts > 0U) {
            uint32_t e;
            for (e = 0U; e < cfg->n_experts; e++) {
                inspect_tensor_dtype(&lw->experts[e].w_gate, lay);
                inspect_tensor_dtype(&lw->experts[e].w_up, lay);
                inspect_tensor_dtype(&lw->experts[e].w_down, lay);
                if (asmie_tensor_is_valid(&lw->experts[e].w_gate)) {
                    has_any_gated_ffn = 1;
                    all_fused_swiglu  = 0;
                }
            }
        }
        if (lw->shared_experts && cfg->n_shared_experts > 0U) {
            uint32_t se;
            for (se = 0U; se < cfg->n_shared_experts; se++) {
                inspect_tensor_dtype(&lw->shared_experts[se].w_gate, lay);
                inspect_tensor_dtype(&lw->shared_experts[se].w_up, lay);
                inspect_tensor_dtype(&lw->shared_experts[se].w_down, lay);
                if (lw->shared_experts[se].w_down.ne[0] > lay->ffn_dim) {
                    lay->ffn_dim = lw->shared_experts[se].w_down.ne[0];
                }
                if (asmie_tensor_is_valid(&lw->shared_experts[se].w_gate)) {
                    has_any_gated_ffn = 1;
                    all_fused_swiglu  = 0;
                }
            }
        }
#endif
        inspect_tensor_dtype(&lw->wq, lay);
        inspect_tensor_dtype(&lw->wk, lay);
        inspect_tensor_dtype(&lw->wv, lay);
        inspect_tensor_dtype(&lw->wo, lay);
        inspect_tensor_dtype(&lw->w_gate, lay);
        inspect_tensor_dtype(&lw->w_up, lay);
        inspect_tensor_dtype(&lw->w_down, lay);

        if (asmie_tensor_is_valid(&lw->w_gate)) {
            has_any_gated_ffn = 1;
            if (all_fused_swiglu &&
                (!tensor_supports_fused_swiglu(&lw->w_gate, &lw->w_up) ||
                 asmie_tensor_is_valid(&lw->b_gate) ||
                 asmie_tensor_is_valid(&lw->b_up))) {
                all_fused_swiglu = 0;
            }
        }
    }

    if (has_any_gated_ffn) {
#if !ASMIE_ARCH_ARM_CORTEX_M
        /* Keep LBUF_FFN_UP planned (aliases Q/K/V/ATTN_OUT) so hot-swappable
         * runtime LoRA adapters on w_gate/w_up always work on any ctx. */
        lay->needs_unfused_up = 1U;
#else
        lay->needs_unfused_up = all_fused_swiglu ? 0U : 1U;
#endif
    } else {
        lay->needs_unfused_up = 0U;
    }

    uint32_t max_k = H;
    if (lay->ffn_dim > max_k) max_k = lay->ffn_dim;
    if (lay->n_heads * lay->v_head_dim > max_k) max_k = lay->n_heads * lay->v_head_dim;
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (lay->has_mla && cfg->kv_lora_rank > max_k) max_k = cfg->kv_lora_rank;
    if (lay->has_mla && cfg->q_lora_rank > max_k) max_k = cfg->q_lora_rank;
    if (lay->has_ssm) {
        uint32_t exp = (cfg->ssm_expand > 0U) ? cfg->ssm_expand : 2U;
        if (H * exp > max_k) max_k = H * exp;
    }
#endif

    /* Size activation quant/LUT scratch strictly for weight dtypes present */
    size_t q_bytes = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, (size_t)max_k);
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (lay->has_q8_k) {
        size_t q8k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_K, (size_t)max_k);
        if (q8k > q_bytes) q_bytes = q8k;
    }
#endif
    if (lay->has_tq1_58) {
        size_t lut_blks = ((size_t)max_k + ASMIE_QK_TQ1_58 - 1U) / ASMIE_QK_TQ1_58;
        size_t lut_b    = lut_blks * sizeof(asmie_lut_block_tq1_58_t);
        if (lut_b > q_bytes) q_bytes = lut_b;
    }
    lay->act_quant_bytes = q_bytes;

#if !ASMIE_ARCH_ARM_CORTEX_M
    uint32_t max_seq = (params->max_seq_len > 0U)
                           ? params->max_seq_len
                           : ((cfg->max_seq_len > 0U) ? cfg->max_seq_len : 256U);
    if (!ASMIE_MCU && cfg->rope_mode != ASMIE_ROPE_NONE &&
        lay->rot_dim >= 2U && max_seq <= 16384U) {
        lay->rope_table_len = max_seq;
    } else {
        lay->rope_table_len = 0U;
    }

    lay->max_batch_tokens = (params->max_batch_tokens > 1U && !ASMIE_MCU)
                                ? params->max_batch_tokens
                                : 1U;
#endif
}

static asmie_status_t ctx_build_liveness_plan(const asmie_model_config_t *cfg,
                                              asmie_ctx_layout_t *lay) {
    uint32_t align    = (ASMIE_MCU) ? 16U : 64U;
    uint32_t H        = cfg->hidden_size;
    uint32_t xb_elems = H;
    if (lay->n_heads * lay->v_head_dim > xb_elems) {
        xb_elems = lay->n_heads * lay->v_head_dim;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    uint32_t norm_elems = (lay->ffn_dim > H) ? lay->ffn_dim : H;
    if (lay->head_dim > norm_elems) norm_elems = lay->head_dim;
    if (lay->v_head_dim > norm_elems) norm_elems = lay->v_head_dim;
    if (lay->n_heads * lay->v_head_dim > norm_elems) {
        norm_elems = lay->n_heads * lay->v_head_dim;
    }
    if (lay->has_mla && cfg->q_lora_rank > norm_elems) norm_elems = cfg->q_lora_rank;
    if (lay->has_mla && cfg->kv_lora_rank > norm_elems) norm_elems = cfg->kv_lora_rank;
    lay->norm_tmp_stride = norm_elems;
#endif
    uint32_t i;
    for (i = 0U; i < LBUF_COUNT; i++) {
        lay->bufs[i].id         = i;
        lay->bufs[i].align      = align;
        lay->bufs[i].size_bytes = 0U;
        lay->bufs[i].first_op   = 0U;
        lay->bufs[i].last_op    = 0U;
        lay->bufs[i].offset_out = ASMIE_LIVENESS_OFFSET_INVALID;
    }

    /* Op timeline per layer:
     *   0: Pre-attn norm   1: QKV + RoPE + KV write   2: Online FlashAttn
     *   3: O-proj + Add    4: Pre-FFN norm            5: Gate+Up+Act
     *   6: Down-proj + Add 7: Residual end */
    lay->bufs[LBUF_X].first_op            = 0U; lay->bufs[LBUF_X].last_op            = 7U;
    lay->bufs[LBUF_X].size_bytes          = (size_t)H * sizeof(float);

    lay->bufs[LBUF_XB].first_op           = 0U; lay->bufs[LBUF_XB].last_op           = 6U;
    lay->bufs[LBUF_XB].size_bytes         = (size_t)xb_elems * sizeof(float);

    lay->bufs[LBUF_Q].first_op            = 1U; lay->bufs[LBUF_Q].last_op            = 2U;
    lay->bufs[LBUF_Q].size_bytes          = (size_t)lay->q_dim * sizeof(float);

    lay->bufs[LBUF_K].first_op            = 1U; lay->bufs[LBUF_K].last_op            = 1U;
    lay->bufs[LBUF_K].size_bytes          = (size_t)lay->kv_dim * sizeof(float);

    lay->bufs[LBUF_V].first_op            = 1U; lay->bufs[LBUF_V].last_op            = 1U;
    lay->bufs[LBUF_V].size_bytes          = (size_t)lay->v_dim * sizeof(float);

    lay->bufs[LBUF_ATTN_OUT].first_op     = 2U; lay->bufs[LBUF_ATTN_OUT].last_op     = 3U;
    lay->bufs[LBUF_ATTN_OUT].size_bytes   = (size_t)lay->n_heads * (size_t)lay->v_head_dim * sizeof(float);

    lay->bufs[LBUF_ATTN_SCRATCH].first_op = 2U; lay->bufs[LBUF_ATTN_SCRATCH].last_op = 2U;
    lay->bufs[LBUF_ATTN_SCRATCH].size_bytes = ((size_t)lay->v_head_dim + 32U) * sizeof(float);

    /* FFN buffers live in [5, 6] -> automatically alias Q, K, V, ATTN_OUT, ATTN_SCRATCH! */
    lay->bufs[LBUF_FFN_GATE].first_op     = 5U; lay->bufs[LBUF_FFN_GATE].last_op     = 6U;
    lay->bufs[LBUF_FFN_GATE].size_bytes   = (size_t)lay->ffn_dim * sizeof(float);

    lay->bufs[LBUF_FFN_UP].first_op       = 5U; lay->bufs[LBUF_FFN_UP].last_op       = 5U;
    lay->bufs[LBUF_FFN_UP].size_bytes     = lay->needs_unfused_up
                                                ? ((size_t)lay->ffn_dim * sizeof(float))
                                                : 0U;

    lay->bufs[LBUF_ACT_QUANT].first_op    = 0U; lay->bufs[LBUF_ACT_QUANT].last_op    = 6U;
    lay->bufs[LBUF_ACT_QUANT].size_bytes  = lay->act_quant_bytes;

#if !ASMIE_ARCH_ARM_CORTEX_M
    lay->bufs[LBUF_ROPE_CS].first_op      = 1U; lay->bufs[LBUF_ROPE_CS].last_op      = 1U;
    lay->bufs[LBUF_ROPE_CS].size_bytes    = (lay->rot_dim > 0U)
                                                ? ((size_t)lay->rot_dim * sizeof(float))
                                                : 0U;

    if (lay->has_moe && cfg->n_experts > 0U) {
        lay->bufs[LBUF_MOE_ROUTER].first_op    = 4U; lay->bufs[LBUF_MOE_ROUTER].last_op  = 6U;
        lay->bufs[LBUF_MOE_ROUTER].size_bytes  = (size_t)cfg->n_experts * sizeof(float);

        lay->bufs[LBUF_MOE_ACC].first_op       = 4U; lay->bufs[LBUF_MOE_ACC].last_op     = 6U;
        lay->bufs[LBUF_MOE_ACC].size_bytes     = (size_t)H * sizeof(float);

        lay->bufs[LBUF_MOE_EXP_OUT].first_op   = 5U; lay->bufs[LBUF_MOE_EXP_OUT].last_op = 6U;
        lay->bufs[LBUF_MOE_EXP_OUT].size_bytes = (size_t)H * sizeof(float);

        lay->bufs[LBUF_MOE_ACT_Q].first_op     = 4U; lay->bufs[LBUF_MOE_ACT_Q].last_op   = 6U;
        lay->bufs[LBUF_MOE_ACT_Q].size_bytes   = lay->act_quant_bytes;
    }

    if (lay->has_wqkv) {
        uint32_t qkv_tot = lay->q_dim + lay->kv_dim + lay->v_dim;
        lay->bufs[LBUF_QKV_TMP].first_op       = 1U; lay->bufs[LBUF_QKV_TMP].last_op     = 1U;
        lay->bufs[LBUF_QKV_TMP].size_bytes     = (size_t)qkv_tot * sizeof(float);
    }

    if (lay->has_mla) {
        lay->bufs[LBUF_MLA_Q_LAT].first_op    = 1U; lay->bufs[LBUF_MLA_Q_LAT].last_op  = 1U;
        lay->bufs[LBUF_MLA_Q_LAT].size_bytes  = (size_t)cfg->q_lora_rank * sizeof(float);

        lay->bufs[LBUF_MLA_KV_LAT].first_op   = 1U; lay->bufs[LBUF_MLA_KV_LAT].last_op = 1U;
        lay->bufs[LBUF_MLA_KV_LAT].size_bytes = (size_t)(cfg->kv_lora_rank + cfg->qk_rope_head_dim) * sizeof(float);

        if (lay->mla_absorbed != 0U) {
            /* Absorbed MLA caches compressed [c_kv || k_R]; no expanded KVB buffer needed! */
            size_t abs_scr = ((size_t)cfg->kv_lora_rank + 32U) * sizeof(float);
            if (abs_scr > lay->bufs[LBUF_ATTN_SCRATCH].size_bytes) {
                lay->bufs[LBUF_ATTN_SCRATCH].size_bytes = abs_scr;
            }
        } else {
            uint32_t kvb_dim = lay->n_heads * (cfg->qk_nope_head_dim + lay->v_head_dim);
            lay->bufs[LBUF_MLA_KVB].first_op      = 1U; lay->bufs[LBUF_MLA_KVB].last_op    = 1U;
            lay->bufs[LBUF_MLA_KVB].size_bytes    = (size_t)kvb_dim * sizeof(float);
        }
    }

    if (lay->has_ssm) {
        uint32_t expand  = (cfg->ssm_expand > 0U) ? cfg->ssm_expand : 2U;
        uint32_t d_inner = H * expand;
        uint32_t d_state = (cfg->ssm_d_state > 0U) ? cfg->ssm_d_state : 16U;
        uint32_t dt_rank = (cfg->ssm_dt_rank > 0U) ? cfg->ssm_dt_rank : 1U;
        size_t   ssm_floats = (size_t)d_inner * 4U + (size_t)d_state * 2U +
                              (size_t)dt_rank + (size_t)d_inner * (size_t)d_state;
        lay->bufs[LBUF_SSM_WORK].first_op     = 1U; lay->bufs[LBUF_SSM_WORK].last_op   = 6U;
        lay->bufs[LBUF_SSM_WORK].size_bytes   = ssm_floats * sizeof(float);
    }

    if (lay->needs_norm_tmp) {
        size_t mult = (cfg->norm_type == ASMIE_NORM_LAYER) ? 2U : 1U;
        lay->bufs[LBUF_NORM_TMP].first_op     = 0U; lay->bufs[LBUF_NORM_TMP].last_op   = 6U;
        lay->bufs[LBUF_NORM_TMP].size_bytes   = (size_t)norm_elems * mult * sizeof(float);
    }

    if (lay->has_attn_gate) {
        size_t o_bytes = (size_t)lay->n_heads * (size_t)lay->v_head_dim * sizeof(float);
        if (o_bytes > lay->bufs[LBUF_Q].size_bytes) {
            lay->bufs[LBUF_Q].size_bytes = o_bytes;
        }
    }

    if (lay->has_deltanet) {
        /* DeltaNet consumes Q, K, V, DN_GATE simultaneously while writing ATTN_OUT */
        lay->bufs[LBUF_K].last_op           = 2U;
        lay->bufs[LBUF_V].last_op           = 2U;
        lay->bufs[LBUF_DN_GATE].first_op    = 1U;
        lay->bufs[LBUF_DN_GATE].last_op     = 2U;
        lay->bufs[LBUF_DN_GATE].size_bytes  =
            ((size_t)lay->n_heads * (size_t)lay->v_head_dim + (size_t)lay->n_heads * 2U) *
            sizeof(float);
    }
#endif

    asmie_status_t st = asmie_liveness_plan(lay->bufs, LBUF_COUNT,
                                            &lay->activation_peak_bytes);
    if (st != ASMIE_OK) {
        return st;
    }
    return asmie_liveness_verify(lay->bufs, LBUF_COUNT, lay->activation_peak_bytes);
}

#if !ASMIE_ARCH_ARM_CORTEX_M
static size_t ctx_calc_deltanet_floats(const asmie_ctx_layout_t *lay) {
    if (!lay || lay->n_deltanet_layers == 0U ||
        lay->n_heads == 0U || lay->head_dim == 0U || lay->v_head_dim == 0U) {
        return 0U;
    }
    size_t max_sz = (~(size_t)0U) / sizeof(float);
    size_t a = (size_t)lay->n_deltanet_layers;
    size_t b = (size_t)lay->n_heads;
    if (a > max_sz / b) return 0U;
    size_t ab = a * b;
    size_t c = (size_t)lay->head_dim;
    if (ab > max_sz / c) return 0U;
    size_t abc = ab * c;
    size_t d = (size_t)lay->v_head_dim;
    if (abc > max_sz / d) return 0U;
    return abc * d;
}

static size_t ctx_calc_batch_bytes(const asmie_model_config_t *cfg,
                                   const asmie_ctx_layout_t *lay) {
    if (lay->max_batch_tokens <= 1U) {
        return 0U;
    }
    size_t align = 64U;
    size_t B = (size_t)lay->max_batch_tokens;
    size_t H = (size_t)cfg->hidden_size;
    size_t max_p = H;
    if ((size_t)lay->q_dim > max_p) max_p = (size_t)lay->q_dim;
    if ((size_t)(lay->n_heads * lay->v_head_dim) > max_p) {
        max_p = (size_t)(lay->n_heads * lay->v_head_dim);
    }
    size_t max_q8_row = lay->act_quant_bytes;
    {
        size_t q8_min = asmie_dtype_row_bytes(
            ASMIE_DTYPE_Q8_0, (lay->ffn_dim > cfg->hidden_size) ? lay->ffn_dim : cfg->hidden_size);
        if (q8_min > max_q8_row) {
            max_q8_row = q8_min;
        }
    }

    size_t total = 0U;
    total += asmie_align_up(B * H * sizeof(float), align);               /* batch_x */
    total += asmie_align_up(B * max_p * sizeof(float), align);           /* batch_xb */
    total += asmie_align_up(B * (size_t)lay->q_dim * sizeof(float), align);
    total += asmie_align_up(B * (size_t)lay->kv_dim * sizeof(float), align);
    total += asmie_align_up(B * (size_t)lay->v_dim * sizeof(float), align);
    total += asmie_align_up(B * (size_t)lay->ffn_dim * sizeof(float), align);
    total += asmie_align_up(B * (size_t)lay->ffn_dim * sizeof(float), align);
    total += asmie_align_up(B * max_q8_row, align);
    return total;
}
#endif

static size_t ctx_calc_stream_bytes(const asmie_model_t *model,
                                    const asmie_ctx_params_t *params) {
    if (params && params->stream_buf_bytes > 0U) {
        return (size_t)params->stream_buf_bytes;
    }
    if ((model->cfg.flags & ASMIE_MODEL_FLAG_STREAM_LAYERS) != 0U) {
        return ASMIE_MCU ? 4096U : (256U * 1024U);
    }
    return 0U;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
/* Zero-overhead opt-in per-op cycle & nanosecond profiler helpers */
typedef struct prof_stamp_s {
    uint64_t ns;
    uint64_t cyc;
} prof_stamp_t;

ASMIE_INLINE int ctx_prof_enabled(const asmie_ctx_t *ctx) {
    return ((ctx->params.flags & ASMIE_CTX_FLAG_PROFILE) != 0U) ? 1 : 0;
}

ASMIE_INLINE prof_stamp_t prof_begin(int enabled) {
    prof_stamp_t s;
    if (ASMIE_UNLIKELY(enabled)) {
        s.ns  = asmie_time_ns();
        s.cyc = asmie_cycle_count();
    } else {
        s.ns  = 0U;
        s.cyc = 0U;
    }
    return s;
}

ASMIE_INLINE void prof_end(int enabled, asmie_op_profile_entry_t *e, prof_stamp_t s) {
    if (ASMIE_UNLIKELY(enabled)) {
        uint64_t ns1  = asmie_time_ns();
        uint64_t cyc1 = asmie_cycle_count();
        e->calls++;
        if (ns1  >= s.ns)  e->ns     += (ns1  - s.ns);
        if (cyc1 >= s.cyc) e->cycles += (cyc1 - s.cyc);
    }
}
#endif

/* ============================================================================
 * 3. Context Defaults, Deterministic Memory Estimator & Initialization
 * ============================================================================ */

asmie_ctx_params_t asmie_ctx_default_params(void) {
    asmie_ctx_params_t p;
    asmie_fs_memzero(&p, sizeof(p));
    p.max_seq_len      = 0U; /* Use model default */
    p.max_batch_tokens = ASMIE_MCU ? 1U : 32U;
    p.n_threads        = ASMIE_MCU ? 1U : 0U;
    p.kv_sink_len      = 0U;
    p.kv_dtype         = ASMIE_MCU ? ASMIE_DTYPE_I8 : ASMIE_DTYPE_F32;
    p.isa_force_mask   = 0U;
    p.enable_fused_ops = 1U;
    p.stream_buf_bytes = 0U;
    p.spec.mode        = ASMIE_SPEC_NONE;
    p.spec.draft_k     = 4U;
    p.spec.ngram_min   = 2U;
    p.spec.ngram_max   = 5U;
    return p;
}

asmie_status_t asmie_ctx_estimate_memory(const asmie_model_t *model,
                                         const asmie_ctx_params_t *params,
                                         asmie_memory_budget_t *budget_out) {
    if (!model || !budget_out) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (model->cfg.hidden_size == 0U || model->cfg.vocab_size == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

    asmie_ctx_params_t eff = params ? *params : asmie_ctx_default_params();
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (eff.isa_force_mask != 0U) {
        asmie_status_t isa_st = asmie_cpu_check_isa(eff.isa_force_mask, NULL);
        if (isa_st != ASMIE_OK) {
            return isa_st;
        }
    }
#endif
    {
        uint32_t eff_max_seq = (eff.max_seq_len > 0U)
                                   ? eff.max_seq_len
                                   : ((model->cfg.max_seq_len > 0U) ? model->cfg.max_seq_len : 256U);
        if (eff.kv_sink_len > 0U && eff.kv_sink_len >= eff_max_seq) {
            return ASMIE_ERR_INVALID_ARG;
        }
    }
    asmie_ctx_layout_t lay;
    ctx_analyze_model(model, &eff, &lay);

    asmie_status_t st = ctx_build_liveness_plan(&model->cfg, &lay);
    if (st != ASMIE_OK) {
        return st;
    }

    size_t align     = (ASMIE_MCU) ? 16U : 64U;
    size_t ssm_bytes = 0U;
#if !ASMIE_ARCH_ARM_CORTEX_M
    asmie_model_config_t kv_cfg = mla_build_kv_cfg(&model->cfg, lay.mla_absorbed);
    size_t kv_bytes  = asmie_kv_calc_bytes(&kv_cfg, &eff, &ssm_bytes);
#else
    size_t kv_bytes  = asmie_kv_calc_bytes(&model->cfg, &eff, &ssm_bytes);
#endif
    size_t stream_b  = ctx_calc_stream_bytes(model, &eff);
    size_t logits_b  = asmie_align_up((size_t)model->cfg.vocab_size * sizeof(float), align);
#if ASMIE_ARCH_ARM_CORTEX_M
    size_t emb_b     = 0U;
    size_t rope_b    = 0U;
    size_t batch_b   = 0U;
    size_t dn_b      = 0U;
    size_t v5_aux_b  = 0U;
#else
    size_t emb_b     = asmie_align_up((size_t)model->cfg.hidden_size * sizeof(float), align);
    size_t rope_b    = (lay.rope_table_len > 0U)
                           ? (2U * asmie_align_up((size_t)lay.rope_table_len *
                                                  (size_t)(lay.rot_dim / 2U) * sizeof(float), align))
                           : 0U;
    size_t batch_b   = ctx_calc_batch_bytes(&model->cfg, &lay);
    size_t dn_floats = ctx_calc_deltanet_floats(&lay);
    if (lay.n_deltanet_layers > 0U &&
        (dn_floats == 0U || dn_floats > (size_t)UINT32_MAX)) {
        return ASMIE_ERR_OVERFLOW;
    }
    size_t dn_b      = (dn_floats > 0U) ? asmie_align_up(dn_floats * sizeof(float), align) : 0U;
    size_t v5_aux_b  = 0U;
#if !ASMIE_MCU
    {
        uint32_t eff_max_seq = (eff.max_seq_len > 0U)
                                   ? eff.max_seq_len
                                   : ((model->cfg.max_seq_len > 0U) ? model->cfg.max_seq_len : 256U);
        if ((eff.flags & ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT) != 0U) {
            v5_aux_b += asmie_align_up((size_t)eff_max_seq * sizeof(float), align);
            v5_aux_b += asmie_align_up((size_t)eff_max_seq * sizeof(uint8_t), align);
        }
        if ((eff.flags & ASMIE_CTX_FLAG_FAST_TOKENIZER) != 0U &&
            model->tokenizer.vocab_size > 0U) {
            size_t tidx_b = asmie_tok_index_estimate_bytes(&model->tokenizer);
            if (tidx_b > 0U) {
                v5_aux_b += asmie_align_up(tidx_b, align);
            }
        }
        if ((eff.flags & ASMIE_CTX_FLAG_REPACK_WEIGHTS) != 0U) {
            v5_aux_b += ctx_calc_repack_bytes(model, &eff, NULL);
        }
        if (lay.has_moe && model->cfg.n_experts > 0U) {
            v5_aux_b += asmie_align_up((size_t)model->cfg.n_experts * sizeof(uint32_t), align);
        }
    }
#endif
#endif
    size_t spec_b    = 0U;
    if (eff.spec.mode != ASMIE_SPEC_NONE) {
        uint32_t hcap = (eff.max_seq_len > 0U) ? eff.max_seq_len
                                               : ((model->cfg.max_seq_len > 0U) ? model->cfg.max_seq_len : 256U);
        if (hcap > 4096U) hcap = 4096U;
        spec_b = asmie_align_up((size_t)hcap * sizeof(int32_t), align);
    }

    size_t lay_b     = asmie_align_up(sizeof(asmie_ctx_layout_t), align);
#if !ASMIE_ARCH_ARM_CORTEX_M && !ASMIE_MCU
    size_t v5_ext_b  = asmie_align_up(sizeof(asmie_v5_ctx_ext_t), align);
#else
    size_t v5_ext_b  = 0U;
#endif
    size_t act_b     = asmie_align_up(lay.activation_peak_bytes, align);
    size_t sampler_b = ASMIE_MCU ? 0U : asmie_align_up(256U * 8U, align);
    size_t draft_b   = 0U;
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (eff.spec.mode == ASMIE_SPEC_DRAFT_MODEL && eff.spec.draft_model != NULL) {
        asmie_ctx_params_t dparams = eff;
        dparams.spec.mode        = ASMIE_SPEC_NONE;
        dparams.spec.draft_model = NULL;
        dparams.max_batch_tokens = 1U;
        dparams.n_threads        = 1U;
        asmie_memory_budget_t dbudget;
        st = asmie_ctx_estimate_memory(eff.spec.draft_model, &dparams, &dbudget);
        if (st != ASMIE_OK) {
            return st;
        }
        draft_b = asmie_align_up(sizeof(asmie_ctx_t), align) +
                  asmie_align_up(dbudget.total_ram_bytes + 128U, align);
    }
#endif
    /* Margin for base pointer alignment padding */
    size_t pad_slack = align * 8U;

    budget_out->activation_peak_bytes = lay.activation_peak_bytes;
    budget_out->kv_cache_bytes        = kv_bytes + dn_b;
    budget_out->lut_scratch_bytes     = lay.act_quant_bytes;
    budget_out->stream_buf_bytes      = stream_b;
    budget_out->sampler_bytes         = sampler_b;
    budget_out->total_ram_bytes       = lay_b + v5_ext_b + v5_aux_b + act_b + kv_bytes + dn_b + logits_b +
                                        emb_b + rope_b + batch_b + stream_b + spec_b +
                                        sampler_b + draft_b + pad_slack;
    return ASMIE_OK;
}

#if !ASMIE_MCU
static void ctx_fill_rope_tables(float *cos_tbl, float *sin_tbl,
                                 uint32_t max_pos, uint32_t rot_dim,
                                 float freq_base, float freq_scale) {
    uint32_t half = rot_dim / 2U;
    float    log_base = asmie_fs_logf(freq_base);
    uint32_t pos, i;

    for (i = 0U; i < half; i++) {
        double exponent = -((double)(2U * i) / (double)rot_dim) * (double)log_base;
        double inv_freq = (double)asmie_fs_expf((float)exponent) * (double)freq_scale;
        for (pos = 0U; pos < max_pos; pos++) {
            float s, c;
            asmie_fs_sincosf((double)pos * inv_freq, &s, &c);
            cos_tbl[(size_t)pos * (size_t)half + (size_t)i] = c;
            sin_tbl[(size_t)pos * (size_t)half + (size_t)i] = s;
        }
    }
}
#endif

#if !ASMIE_ARCH_ARM_CORTEX_M
static void ctx_compute_rope_row(float *cos_row, float *sin_row,
                                 uint32_t pos, uint32_t rot_dim,
                                 float freq_base, float freq_scale) {
    uint32_t half     = rot_dim / 2U;
    float    log_base = asmie_fs_logf(freq_base);
    uint32_t i;

    for (i = 0U; i < half; i++) {
        float exponent = -((float)(2U * i) / (float)rot_dim) * log_base;
#if ASMIE_MCU
        float inv_freq = asmie_fs_expf(exponent) * freq_scale;
        asmie_fs_sincosf((float)pos * inv_freq, &sin_row[i], &cos_row[i]);
#else
        double inv_freq = (double)asmie_fs_expf(exponent) * (double)freq_scale;
        asmie_fs_sincosf((double)pos * inv_freq, &sin_row[i], &cos_row[i]);
#endif
    }
}
#endif

asmie_status_t asmie_ctx_init_static(asmie_ctx_t *ctx,
                                     const asmie_model_t *model,
                                     const asmie_ctx_params_t *params,
                                     void *backing_ram,
                                     size_t backing_ram_bytes) {
    if (!ctx || !model || !backing_ram || backing_ram_bytes == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (model->cfg.hidden_size == 0U || model->cfg.vocab_size == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

    asmie_fs_memzero(ctx, sizeof(*ctx));
    ctx->model  = model;
    ctx->params = params ? *params : asmie_ctx_default_params();
    ctx->owns_backing_ram = 0U;
    ctx->owns_tp          = 0U;

    /* Initialize assembly kernel dispatch table (fail closed on unsupported host ISA) */
#if ASMIE_ARCH_ARM_CORTEX_M
    asmie_kernels_init(&ctx->kops, ctx->params.isa_force_mask);
#else
    {
        asmie_status_t isa_st = asmie_kernels_init_checked(
            &ctx->kops, ctx->params.isa_force_mask, NULL);
        if (isa_st != ASMIE_OK) {
            return isa_st;
        }
    }
#endif

    asmie_status_t st = asmie_arena_init(&ctx->workspace, backing_ram, backing_ram_bytes);
    if (st != ASMIE_OK) {
        return st;
    }

    size_t align = (ASMIE_MCU) ? 16U : 64U;

    /* 1. Allocate internal layout header at start of workspace */
    asmie_ctx_layout_t *lay = (asmie_ctx_layout_t *)asmie_arena_calloc(
        &ctx->workspace, sizeof(asmie_ctx_layout_t), 8U);
    if (!lay) {
        return ASMIE_ERR_OOM;
    }

    ctx_analyze_model(model, &ctx->params, lay);
    st = ctx_build_liveness_plan(&model->cfg, lay);
    if (st != ASMIE_OK) {
        return st;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M && !ASMIE_MCU
    lay->v5_ext = (asmie_v5_ctx_ext_t *)asmie_arena_calloc(
        &ctx->workspace, sizeof(asmie_v5_ctx_ext_t), align);
    if (!lay->v5_ext) {
        return ASMIE_ERR_OOM;
    }
    asmie_kops_v5_init(&lay->v5_ext->kops_v5, ctx->kops.active_isa);
    lay->v5_ext->mla_absorbed = lay->mla_absorbed;
    if ((ctx->params.flags & ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT) != 0U) {
        lay->v5_ext->adaptive_kv     = asmie_adaptive_kv_cfg_default();
        lay->v5_ext->has_adaptive_kv = 1U;
    }
#endif

    /* 2. Allocate static-liveness aliased activation pool */
    lay->act_base = (uint8_t *)asmie_arena_calloc(
        &ctx->workspace, lay->activation_peak_bytes, align);
    if (!lay->act_base) {
        return ASMIE_ERR_OOM;
    }

    /* 3. Allocate persistent logits buffer (and post-norm embedding buffer on non-CM) */
    ctx->logits = (float *)asmie_arena_calloc(
        &ctx->workspace, (size_t)model->cfg.vocab_size * sizeof(float), align);
    if (!ctx->logits) {
        return ASMIE_ERR_OOM;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    ctx->last_embedding = (float *)asmie_arena_calloc(
        &ctx->workspace, (size_t)model->cfg.hidden_size * sizeof(float), align);
    if (!ctx->last_embedding) {
        return ASMIE_ERR_OOM;
    }
    ctx->has_embedding = 0U;
#endif

    /* 4. Initialize KV cache (+ SSM recurrent state if needed; MLA absorbed compressed!) */
#if !ASMIE_ARCH_ARM_CORTEX_M
    {
        asmie_model_config_t kv_cfg = mla_build_kv_cfg(&model->cfg, lay->mla_absorbed);
        st = asmie_kv_init_static(&ctx->kv, &kv_cfg, &ctx->params, &ctx->workspace);
    }
#else
    st = asmie_kv_init_static(&ctx->kv, &model->cfg, &ctx->params, &ctx->workspace);
#endif
    if (st != ASMIE_OK) {
        return st;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M && !ASMIE_MCU
    /* 4A. Wire optional v0.5 acceleration buffers inside ctx->workspace (zero malloc!) */
    if (lay->v5_ext) {
        if ((ctx->params.flags & ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT) != 0U &&
            ctx->kv.max_seq_len > 0U) {
            lay->v5_ext->h2o_scores = (float *)asmie_arena_calloc(
                &ctx->workspace, (size_t)ctx->kv.max_seq_len * sizeof(float), align);
            lay->v5_ext->kv_tier_bits = (uint8_t *)asmie_arena_calloc(
                &ctx->workspace, (size_t)ctx->kv.max_seq_len * sizeof(uint8_t), align);
            if (lay->v5_ext->h2o_scores) {
                lay->v5_ext->h2o_scores_len = (size_t)ctx->kv.max_seq_len;
            }
        }
        if ((ctx->params.flags & ASMIE_CTX_FLAG_FAST_TOKENIZER) != 0U &&
            model->tokenizer.vocab_size > 0U) {
            size_t tidx_b = asmie_tok_index_estimate_bytes(&model->tokenizer);
            if (tidx_b > 0U) {
                void *tbuf = asmie_arena_alloc(&ctx->workspace, tidx_b, align);
                if (tbuf) {
                    asmie_tok_index_t *tidx = NULL;
                    if (asmie_tok_index_init_static(&tidx, &model->tokenizer, tbuf, tidx_b) == ASMIE_OK) {
                        lay->v5_ext->tok_index = tidx;
                    }
                }
            }
        }
        if ((ctx->params.flags & ASMIE_CTX_FLAG_REPACK_WEIGHTS) != 0U && model->layers) {
            uint32_t n_rep = 0U;
            size_t   rep_b = ctx_calc_repack_bytes(model, &ctx->params, &n_rep);
            if (n_rep > 0U && rep_b > 0U) {
                asmie_repack_entry_t *ents = (asmie_repack_entry_t *)asmie_arena_calloc(
                    &ctx->workspace, (size_t)n_rep * sizeof(asmie_repack_entry_t), align);
                if (ents) {
                    uint32_t idx = 0U;
                    uint32_t l;
                    void    *first_ptr = NULL;
                    size_t   used_rep  = 0U;
                    for (l = 0U; l < model->cfg.n_layers && idx < n_rep; l++) {
                        const asmie_layer_weights_t *lw = &model->layers[l];
                        const asmie_tensor_t *ts[7];
                        uint32_t ti;
                        ts[0] = &lw->wq;     ts[1] = &lw->wk;   ts[2] = &lw->wv;   ts[3] = &lw->wo;
                        ts[4] = &lw->w_gate; ts[5] = &lw->w_up; ts[6] = &lw->w_down;
                        for (ti = 0U; ti < 7U && idx < n_rep; ti++) {
                            asmie_repack_layout_t rlay = ASMIE_REPACK_AUTO;
                            uint32_t gr = 0U;
                            size_t   gb = 0U;
                            size_t   req = repack_tensor_req(ts[ti], &rlay, &gr, &gb);
                            if (req == 0U) {
                                continue;
                            }
                            void *dst = asmie_arena_alloc(&ctx->workspace, req, align);
                            if (!dst) {
                                break;
                            }
                            if (asmie_repack_weights(dst, req, ts[ti]->data, ts[ti]->dtype,
                                                     (size_t)ts[ti]->ne[1], (size_t)ts[ti]->ne[0],
                                                     rlay) == ASMIE_OK) {
                                if (!first_ptr) first_ptr = dst;
                                used_rep += req;
                                ents[idx].src_data      = ts[ti]->data;
                                ents[idx].repacked_data = dst;
                                ents[idx].m             = (size_t)ts[ti]->ne[1];
                                ents[idx].k             = (size_t)ts[ti]->ne[0];
                                ents[idx].layout        = rlay;
                                ents[idx].grp_rows      = gr;
                                ents[idx].grp_bytes     = gb;
                                idx++;
                            }
                        }
                    }
                    lay->repack_entries         = ents;
                    lay->n_repack_entries       = idx;
                    lay->v5_ext->repacked_arena = first_ptr;
                    lay->v5_ext->repacked_bytes = used_rep;
                }
            }
        }
        if (lay->has_moe && model->cfg.n_experts > 0U) {
            lay->v5_ext->moe_hot_hits = (uint32_t *)asmie_arena_calloc(
                &ctx->workspace, (size_t)model->cfg.n_experts * sizeof(uint32_t), align);
        }
    }
#endif

#if !ASMIE_ARCH_ARM_CORTEX_M
    /* 4B. Frontier TurboQuant seed, LoRA slot, and Gated DeltaNet recurrent state */
    ctx->turboquant_seed       = UINT32_C(0x54513342); /* "TQ3B" */
    ctx->attached_lora         = NULL;
    ctx->deltanet_state        = NULL;
    ctx->deltanet_state_floats = 0U;
    if (lay->n_deltanet_layers > 0U) {
        size_t dn_floats = ctx_calc_deltanet_floats(lay);
        if (dn_floats == 0U || dn_floats > (size_t)UINT32_MAX) {
            return ASMIE_ERR_OVERFLOW;
        }
        ctx->deltanet_state = (float *)asmie_arena_calloc(
            &ctx->workspace, dn_floats * sizeof(float), align);
        if (!ctx->deltanet_state) {
            return ASMIE_ERR_OOM;
        }
        ctx->deltanet_state_floats = (uint32_t)dn_floats;
    }
#endif

    /* 5. Optional precomputed RoPE cos/sin cache (skipped on tiny MCUs) */
#if !ASMIE_MCU
    if (lay->rope_table_len > 0U && lay->rot_dim >= 2U) {
        size_t tbl_bytes = (size_t)lay->rope_table_len *
                           (size_t)(lay->rot_dim / 2U) * sizeof(float);
        ctx->rope_cos = (float *)asmie_arena_alloc(&ctx->workspace, tbl_bytes, align);
        ctx->rope_sin = (float *)asmie_arena_alloc(&ctx->workspace, tbl_bytes, align);
        if (!ctx->rope_cos || !ctx->rope_sin) {
            return ASMIE_ERR_OOM;
        }
        ctx_fill_rope_tables(ctx->rope_cos, ctx->rope_sin,
                             lay->rope_table_len, lay->rot_dim,
                             lay->rope_freq_base, lay->rope_freq_scale);
    }
#endif

    /* 6. Optional multi-token prefill batch workspace */
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (lay->max_batch_tokens > 1U) {
        size_t B     = (size_t)lay->max_batch_tokens;
        size_t H     = (size_t)model->cfg.hidden_size;
        size_t max_p = H;
        if ((size_t)lay->q_dim > max_p) max_p = (size_t)lay->q_dim;
        if ((size_t)(lay->n_heads * lay->v_head_dim) > max_p) {
            max_p = (size_t)(lay->n_heads * lay->v_head_dim);
        }
        size_t max_q8_row = lay->act_quant_bytes;
        {
            size_t q8_min = asmie_dtype_row_bytes(
                ASMIE_DTYPE_Q8_0, (lay->ffn_dim > H) ? (size_t)lay->ffn_dim : H);
            if (q8_min > max_q8_row) {
                max_q8_row = q8_min;
            }
        }

        lay->batch_x     = (float *)asmie_arena_alloc(&ctx->workspace, B * H * sizeof(float), align);
        lay->batch_xb    = (float *)asmie_arena_alloc(&ctx->workspace, B * max_p * sizeof(float), align);
        lay->batch_q     = (float *)asmie_arena_alloc(&ctx->workspace, B * (size_t)lay->q_dim * sizeof(float), align);
        lay->batch_k     = (float *)asmie_arena_alloc(&ctx->workspace, B * (size_t)lay->kv_dim * sizeof(float), align);
        lay->batch_v     = (float *)asmie_arena_alloc(&ctx->workspace, B * (size_t)lay->v_dim * sizeof(float), align);
        lay->batch_ffn_a = (float *)asmie_arena_alloc(&ctx->workspace, B * (size_t)lay->ffn_dim * sizeof(float), align);
        lay->batch_ffn_b = (float *)asmie_arena_alloc(&ctx->workspace, B * (size_t)lay->ffn_dim * sizeof(float), align);
        lay->batch_q8    = asmie_arena_alloc(&ctx->workspace, B * max_q8_row, align);

        if (!lay->batch_x || !lay->batch_xb || !lay->batch_q ||
            !lay->batch_k || !lay->batch_v || !lay->batch_ffn_a ||
            !lay->batch_ffn_b || !lay->batch_q8) {
            /* Graceful downgrade to single-token decode if caller gave tight SRAM */
            lay->max_batch_tokens = 1U;
        }
    }

    /* 7. Optional out-of-core layer streaming staging buffer */
    size_t stream_b = ctx_calc_stream_bytes(model, &ctx->params);
    if (stream_b > 0U) {
        ctx->stream_staging = asmie_arena_alloc(&ctx->workspace, stream_b, align);
        if (!ctx->stream_staging) {
            return ASMIE_ERR_OOM;
        }
        ctx->stream_staging_bytes = stream_b;
    }
#endif

    /* 8. Speculative decoding history buffer & optional external draft-model context */
    ctx->spec.cfg = ctx->params.spec;
    if (ctx->spec.cfg.mode != ASMIE_SPEC_NONE) {
        uint32_t hcap = ctx->kv.max_seq_len;
        if (hcap > 4096U) hcap = 4096U;
        if (hcap < 64U) hcap = 64U;
        ctx->spec.history_tokens = (int32_t *)asmie_arena_calloc(
            &ctx->workspace, (size_t)hcap * sizeof(int32_t), align);
        if (ctx->spec.history_tokens) {
            ctx->spec.history_cap = hcap;
        }
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (ctx->spec.cfg.mode == ASMIE_SPEC_DRAFT_MODEL &&
        ctx->spec.cfg.draft_model != NULL) {
        asmie_ctx_params_t dparams = ctx->params;
        dparams.spec.mode        = ASMIE_SPEC_NONE;
        dparams.spec.draft_model = NULL;
        dparams.max_batch_tokens = 1U;
        dparams.n_threads        = 1U;
        asmie_memory_budget_t dbudget;
        st = asmie_ctx_estimate_memory(ctx->spec.cfg.draft_model, &dparams, &dbudget);
        if (st != ASMIE_OK) {
            return st;
        }
        size_t dbytes = dbudget.total_ram_bytes + 128U;
        asmie_ctx_t *dctx = (asmie_ctx_t *)asmie_arena_calloc(
            &ctx->workspace, sizeof(asmie_ctx_t), align);
        void *dram = asmie_arena_alloc(&ctx->workspace, dbytes, align);
        if (!dctx || !dram) {
            return ASMIE_ERR_OOM;
        }
        st = asmie_ctx_init_static(dctx, ctx->spec.cfg.draft_model, &dparams, dram, dbytes);
        if (st != ASMIE_OK) {
            return st;
        }
        lay->draft_ctx = dctx;
    }
#endif

    /* 9. Threadpool creation on hosted multi-core builds (physical cores default!) */
#if !ASMIE_NO_THREADS
    {
        uint32_t nt = ctx->params.n_threads;
        if (nt == 0U) {
#if !ASMIE_ARCH_ARM_CORTEX_M
            nt = asmie_cpu_physical_cores();
            if (nt == 0U) {
                nt = 1U;
            }
#else
            asmie_cpu_info_t ci;
            asmie_cpu_get_info(&ci);
            nt = (ci.num_cores > 1U) ? ci.num_cores : 1U;
            if (nt > 8U) nt = 8U;
#endif
        }
        if (nt > 1U) {
            ctx->tp = asmie_threadpool_create(nt);
            if (ctx->tp) {
                ctx->owns_tp = 1U;
            }
        }
    }
#endif

    ctx->perf.peak_ram_bytes = asmie_arena_peak(&ctx->workspace);
    return ASMIE_OK;
}

#if !ASMIE_FREESTANDING
asmie_status_t asmie_ctx_create(asmie_ctx_t **ctx_out,
                                const asmie_model_t *model,
                                const asmie_ctx_params_t *params) {
    if (!ctx_out || !model) {
        return ASMIE_ERR_INVALID_ARG;
    }
    *ctx_out = NULL;

    asmie_memory_budget_t budget;
    asmie_status_t st = asmie_ctx_estimate_memory(model, params, &budget);
    if (st != ASMIE_OK) {
        return st;
    }

    asmie_ctx_t *ctx = (asmie_ctx_t *)malloc(sizeof(asmie_ctx_t));
    if (!ctx) {
        return ASMIE_ERR_OOM;
    }

    size_t alloc_bytes = budget.total_ram_bytes + 256U;
    void  *backing     = malloc(alloc_bytes);
    if (!backing) {
        free(ctx);
        return ASMIE_ERR_OOM;
    }

    st = asmie_ctx_init_static(ctx, model, params, backing, alloc_bytes);
    if (st != ASMIE_OK) {
        asmie_ctx_deinit(ctx);
        free(backing);
        free(ctx);
        return st;
    }

    ctx->owns_backing_ram = 1U;
    *ctx_out = ctx;
    return ASMIE_OK;
}

void asmie_ctx_destroy(asmie_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    uint32_t do_zero = (ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE);
#endif
    asmie_ctx_deinit(ctx);
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (do_zero != 0U) {
        asmie_secure_zero(ctx, sizeof(*ctx));
    }
#endif
    free(ctx);
}
#endif /* !ASMIE_FREESTANDING */

void asmie_ctx_zeroize(asmie_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
    asmie_ctx_layout_t *lay = ctx_get_layout(ctx);
    if (lay && lay->act_base && lay->activation_peak_bytes > 0U) {
        asmie_secure_zero(lay->act_base, lay->activation_peak_bytes);
    }
    if (ctx->logits && ctx->model && ctx->model->cfg.vocab_size > 0U) {
        asmie_secure_zero(ctx->logits, (size_t)ctx->model->cfg.vocab_size * sizeof(float));
    }
    if (ctx->kv.k_data && ctx->kv.n_layers > 0U && ctx->kv.layer_stride_k > 0U) {
        asmie_secure_zero(ctx->kv.k_data, (size_t)ctx->kv.n_layers * ctx->kv.layer_stride_k);
    }
    if (ctx->kv.v_data && ctx->kv.n_layers > 0U && ctx->kv.layer_stride_v > 0U) {
        asmie_secure_zero(ctx->kv.v_data, (size_t)ctx->kv.n_layers * ctx->kv.layer_stride_v);
    }
    if (ctx->kv.k_scales && ctx->kv.n_layers > 0U &&
        ctx->kv.n_kv_heads > 0U && ctx->kv.max_seq_len > 0U) {
        size_t sbytes = (size_t)ctx->kv.n_layers * (size_t)ctx->kv.n_kv_heads *
                        (size_t)ctx->kv.max_seq_len * sizeof(float);
        asmie_secure_zero(ctx->kv.k_scales, sbytes);
    }
    if (ctx->kv.v_scales && ctx->kv.n_layers > 0U &&
        ctx->kv.n_kv_heads > 0U && ctx->kv.max_seq_len > 0U) {
        size_t sbytes = (size_t)ctx->kv.n_layers * (size_t)ctx->kv.n_kv_heads *
                        (size_t)ctx->kv.max_seq_len * sizeof(float);
        asmie_secure_zero(ctx->kv.v_scales, sbytes);
    }
    if (ctx->kv.ssm_conv_state && ctx->kv.ssm_state_bytes > 0U) {
        asmie_secure_zero(ctx->kv.ssm_conv_state, ctx->kv.ssm_state_bytes);
    }
    if (ctx->stream_staging && ctx->stream_staging_bytes > 0U) {
        asmie_secure_zero(ctx->stream_staging, ctx->stream_staging_bytes);
    }
    if (ctx->spec.history_tokens && ctx->spec.history_cap > 0U) {
        asmie_secure_zero(ctx->spec.history_tokens,
                          (size_t)ctx->spec.history_cap * sizeof(int32_t));
    }
    ctx->spec.history_len = 0U;
    ctx->kv.seq_len       = 0U;
    ctx->kv.ring_head     = ctx->kv.sink_len;
    ctx->kv.total_seen    = 0U;

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (lay && lay->max_batch_tokens > 1U && ctx->model) {
        size_t B     = (size_t)lay->max_batch_tokens;
        size_t H     = (size_t)ctx->model->cfg.hidden_size;
        size_t max_p = H;
        if ((size_t)lay->q_dim > max_p) max_p = (size_t)lay->q_dim;
        if ((size_t)(lay->n_heads * lay->v_head_dim) > max_p) {
            max_p = (size_t)(lay->n_heads * lay->v_head_dim);
        }
        size_t max_q8_row = lay->act_quant_bytes;
        {
            size_t q8_min = asmie_dtype_row_bytes(
                ASMIE_DTYPE_Q8_0, (lay->ffn_dim > H) ? (size_t)lay->ffn_dim : H);
            if (q8_min > max_q8_row) {
                max_q8_row = q8_min;
            }
        }
        if (lay->batch_x)     asmie_secure_zero(lay->batch_x,     B * H * sizeof(float));
        if (lay->batch_xb)    asmie_secure_zero(lay->batch_xb,    B * max_p * sizeof(float));
        if (lay->batch_q)     asmie_secure_zero(lay->batch_q,     B * (size_t)lay->q_dim * sizeof(float));
        if (lay->batch_k)     asmie_secure_zero(lay->batch_k,     B * (size_t)lay->kv_dim * sizeof(float));
        if (lay->batch_v)     asmie_secure_zero(lay->batch_v,     B * (size_t)lay->v_dim * sizeof(float));
        if (lay->batch_ffn_a) asmie_secure_zero(lay->batch_ffn_a, B * (size_t)lay->ffn_dim * sizeof(float));
        if (lay->batch_ffn_b) asmie_secure_zero(lay->batch_ffn_b, B * (size_t)lay->ffn_dim * sizeof(float));
        if (lay->batch_q8)    asmie_secure_zero(lay->batch_q8,    B * max_q8_row);
    }
    if (lay && lay->draft_ctx) {
        asmie_ctx_zeroize(lay->draft_ctx);
    }
    if (ctx->last_embedding && ctx->model && ctx->model->cfg.hidden_size > 0U) {
        asmie_secure_zero(ctx->last_embedding,
                          (size_t)ctx->model->cfg.hidden_size * sizeof(float));
    }
    ctx->has_embedding = 0U;
    if (ctx->deltanet_state && ctx->deltanet_state_floats > 0U) {
        asmie_secure_zero(ctx->deltanet_state,
                          (size_t)ctx->deltanet_state_floats * sizeof(float));
    }
    asmie_secure_zero(&ctx->op_profile, sizeof(ctx->op_profile));
#endif
    if (ctx->workspace.base && ctx->workspace.capacity > ctx->workspace.offset) {
        asmie_secure_zero(ctx->workspace.base + ctx->workspace.offset,
                          ctx->workspace.capacity - ctx->workspace.offset);
    }
}

asmie_status_t asmie_ctx_get_profile(const asmie_ctx_t *ctx,
                                     asmie_op_profile_t *out) {
    if (!ctx || !out) {
        return ASMIE_ERR_INVALID_ARG;
    }
#if ASMIE_ARCH_ARM_CORTEX_M
    asmie_fs_memzero(out, sizeof(*out));
    return ASMIE_ERR_UNSUPPORTED;
#else
    *out = ctx->op_profile;
    return ASMIE_OK;
#endif
}

void asmie_ctx_reset_profile(asmie_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    asmie_fs_memzero(&ctx->op_profile, sizeof(ctx->op_profile));
#endif
}

#if !ASMIE_ARCH_ARM_CORTEX_M
asmie_status_t asmie_ctx_get_embedding(const asmie_ctx_t *ctx,
                                       float *out,
                                       uint32_t dim,
                                       uint32_t *out_dim) {
    if (!ctx || !ctx->model) {
        return ASMIE_ERR_INVALID_ARG;
    }
    uint32_t H = ctx->model->cfg.hidden_size;
    if (out_dim) {
        *out_dim = H;
    }
    if (!out) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (ctx->has_embedding == 0U || !ctx->last_embedding) {
        return ASMIE_ERR_STATE;
    }
    if (dim < H) {
        return ASMIE_ERR_BOUNDS;
    }

    /* Scale-invariant L2 normalization (zero overflow/underflow across full float range) */
    const float *src = ctx->last_embedding;
    float max_abs = 0.0f;
    uint32_t i;
    for (i = 0U; i < H; i++) {
        float v = src[i];
        if (asmie_fs_isfinitef(v)) {
            float a = asmie_fs_fabsf(v);
            if (a > max_abs) {
                max_abs = a;
            }
        }
    }
    if (!(max_abs > 0.0f)) {
        asmie_fs_memzero(out, (size_t)H * sizeof(float));
        return ASMIE_OK;
    }

    float inv_max = 1.0f / max_abs;
    float sum_sq  = 0.0f;
    for (i = 0U; i < H; i++) {
        float v = src[i];
        if (asmie_fs_isfinitef(v)) {
            float s = v * inv_max;
            sum_sq += s * s;
        }
    }
    if (!(sum_sq > 0.0f) || !asmie_fs_isfinitef(sum_sq)) {
        asmie_fs_memzero(out, (size_t)H * sizeof(float));
        return ASMIE_OK;
    }

    float inv_norm = inv_max / asmie_fs_sqrtf(sum_sq);
    for (i = 0U; i < H; i++) {
        float v = src[i];
        out[i] = asmie_fs_isfinitef(v) ? (v * inv_norm) : 0.0f;
    }
    return ASMIE_OK;
}
#endif

void asmie_ctx_deinit(asmie_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    {
        asmie_ctx_layout_t *lay = ctx_get_layout(ctx);
        if (lay && lay->draft_ctx) {
            asmie_ctx_deinit(lay->draft_ctx);
            lay->draft_ctx = NULL;
        }
    }
#endif
    if (ctx->owns_tp && ctx->tp) {
        asmie_threadpool_destroy(ctx->tp);
        ctx->tp      = NULL;
        ctx->owns_tp = 0U;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    ctx->has_embedding = 0U;
    if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
        if (ctx->workspace.base && ctx->workspace.capacity > 0U) {
            asmie_secure_zero(ctx->workspace.base, ctx->workspace.capacity);
        }
        asmie_secure_zero(&ctx->perf, sizeof(ctx->perf));
        asmie_secure_zero(&ctx->op_profile, sizeof(ctx->op_profile));
    }
#endif
#if !ASMIE_FREESTANDING
    if (ctx->owns_backing_ram && ctx->workspace.base) {
        free(ctx->workspace.base);
        ctx->workspace.base   = NULL;
        ctx->owns_backing_ram = 0U;
    }
#endif
}

void asmie_ctx_reset_kv(asmie_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
        asmie_ctx_zeroize(ctx);
        return;
    }
#endif
    asmie_kv_reset(&ctx->kv);
    ctx->spec.history_len = 0U;
#if !ASMIE_ARCH_ARM_CORTEX_M
    ctx->has_embedding = 0U;
    if (ctx->deltanet_state && ctx->deltanet_state_floats > 0U) {
        asmie_fs_memzero(ctx->deltanet_state,
                         (size_t)ctx->deltanet_state_floats * sizeof(float));
    }
    {
        asmie_ctx_layout_t *lay = ctx_get_layout(ctx);
        if (lay && lay->draft_ctx) {
            asmie_ctx_reset_kv(lay->draft_ctx);
        }
    }
#endif
}

/* ============================================================================
 * 4. Embedding Dequantization & Ternary Interop Helpers
 * ============================================================================ */

#if !ASMIE_ARCH_ARM_CORTEX_M
static float dot_tq1_0_f32(const void *w_row, const float *x, size_t n) {
    const asmie_block_tq1_0_t *blks = (const asmie_block_tq1_0_t *)w_row;
    size_t nb = n / ASMIE_QK_TQ1_0;
    float  sum = 0.0f;
    size_t b, j, k;

    for (b = 0U; b < nb; b++) {
        float d = asmie_f16_to_f32(blks[b].d);
        const float *xb = x + b * ASMIE_QK_TQ1_0;
        float bsum = 0.0f;
        /* 48 bytes * 5 base-3 weights = 240 weights */
        for (j = 0U; j < 48U; j++) {
            uint8_t q = blks[b].qs[j];
            for (k = 0U; k < 5U; k++) {
                uint8_t xi = (uint8_t)(((uint32_t)q * 3U) >> 8);
                int8_t  w  = (int8_t)xi - 1;
                q = (uint8_t)(q * 3U);
                bsum += (float)w * xb[j + k * 48U];
            }
        }
        /* Remaining 16 weights in qh[4] (4 per byte) */
        for (j = 0U; j < 4U; j++) {
            uint8_t q = blks[b].qh[j];
            for (k = 0U; k < 4U; k++) {
                uint8_t xi = (uint8_t)(((uint32_t)q * 3U) >> 8);
                int8_t  w  = (int8_t)xi - 1;
                q = (uint8_t)(q * 3U);
                bsum += (float)w * xb[240U + j + k * 4U];
            }
        }
        sum += d * bsum;
    }
    return sum;
}

static float dot_tq2_0_f32(const void *w_row, const float *x, size_t n) {
    const asmie_block_tq2_0_t *blks = (const asmie_block_tq2_0_t *)w_row;
    size_t nb = n / ASMIE_QK_TQ2_0;
    float  sum = 0.0f;
    size_t b, j, s;

    for (b = 0U; b < nb; b++) {
        float d = asmie_f16_to_f32(blks[b].d);
        const float *xb = x + b * ASMIE_QK_TQ2_0;
        float bsum = 0.0f;
        for (j = 0U; j < 64U; j++) {
            uint8_t q = blks[b].qs[j];
            for (s = 0U; s < 4U; s++) {
                int8_t w = (int8_t)((q >> (2U * s)) & 3U) - 1;
                bsum += (float)w * xb[j * 4U + s];
            }
        }
        sum += d * bsum;
    }
    return sum;
}
#endif

static void dequant_row_any(const asmie_kops_t *kops,
                            asmie_dtype_t dt,
                            float *dst,
                            const void *src,
                            size_t n) {
    switch (dt) {
        case ASMIE_DTYPE_F32:
            asmie_fs_memcpy(dst, src, n * sizeof(float));
            break;
        case ASMIE_DTYPE_Q8_0:
            kops->dequantize_row_q8_0(dst, src, n);
            break;
        case ASMIE_DTYPE_Q4_0:
            kops->dequantize_row_q4_0(dst, src, n);
            break;
        case ASMIE_DTYPE_TQ1_58:
            kops->dequantize_row_tq1_58(dst, src, n);
            break;
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_DTYPE_F16:
            kops->dequantize_row_f16(dst, (const asmie_f16_t *)src, n);
            break;
        case ASMIE_DTYPE_BF16:
            kops->dequantize_row_bf16(dst, (const asmie_bf16_t *)src, n);
            break;
        case ASMIE_DTYPE_Q4_1:
            kops->dequantize_row_q4_1(dst, src, n);
            break;
        case ASMIE_DTYPE_Q4_K:
            kops->dequantize_row_q4_k(dst, src, n);
            break;
        case ASMIE_DTYPE_Q6_K:
            kops->dequantize_row_q6_k(dst, src, n);
            break;
        case ASMIE_DTYPE_I8: {
            const int8_t *p = (const int8_t *)src;
            size_t i;
            for (i = 0U; i < n; i++) dst[i] = (float)p[i];
            break;
        }
        case ASMIE_DTYPE_MXFP4:
            asmie_dequantize_row_mxfp4(dst, src, n);
            break;
        case ASMIE_DTYPE_TQ1_0: {
            const asmie_block_tq1_0_t *blks = (const asmie_block_tq1_0_t *)src;
            size_t nb = n / ASMIE_QK_TQ1_0;
            size_t b, j, k;
            for (b = 0U; b < nb; b++) {
                float d = asmie_f16_to_f32(blks[b].d);
                float *db = dst + b * ASMIE_QK_TQ1_0;
                for (j = 0U; j < 48U; j++) {
                    uint8_t q = blks[b].qs[j];
                    for (k = 0U; k < 5U; k++) {
                        uint8_t xi = (uint8_t)(((uint32_t)q * 3U) >> 8);
                        q = (uint8_t)(q * 3U);
                        db[j + k * 48U] = d * (float)((int8_t)xi - 1);
                    }
                }
                for (j = 0U; j < 4U; j++) {
                    uint8_t q = blks[b].qh[j];
                    for (k = 0U; k < 4U; k++) {
                        uint8_t xi = (uint8_t)(((uint32_t)q * 3U) >> 8);
                        q = (uint8_t)(q * 3U);
                        db[240U + j + k * 4U] = d * (float)((int8_t)xi - 1);
                    }
                }
            }
            break;
        }
        case ASMIE_DTYPE_TQ2_0: {
            const asmie_block_tq2_0_t *blks = (const asmie_block_tq2_0_t *)src;
            size_t nb = n / ASMIE_QK_TQ2_0;
            size_t b, j, s;
            for (b = 0U; b < nb; b++) {
                float d = asmie_f16_to_f32(blks[b].d);
                float *db = dst + b * ASMIE_QK_TQ2_0;
                for (j = 0U; j < 64U; j++) {
                    uint8_t q = blks[b].qs[j];
                    for (s = 0U; s < 4U; s++) {
                        db[j * 4U + s] = d * (float)((int8_t)((q >> (2U * s)) & 3U) - 1);
                    }
                }
            }
            break;
        }
#endif
        default:
            asmie_fs_memzero(dst, n * sizeof(float));
            break;
    }
}

static asmie_status_t embed_lookup_row(asmie_ctx_t *ctx,
                                       const asmie_tensor_t *emb,
                                       uint32_t row_idx,
                                       float *dst,
                                       uint32_t dim) {
    if (!asmie_tensor_is_valid(emb)) {
        return ASMIE_ERR_STATE;
    }
    size_t row_bytes = (emb->nb[1] > 0U)
                           ? emb->nb[1]
                           : asmie_dtype_row_bytes(emb->dtype, (size_t)dim);
    if (emb->data) {
        const uint8_t *src = (const uint8_t *)emb->data + (size_t)row_idx * row_bytes;
        dequant_row_any(&ctx->kops, emb->dtype, dst, src, (size_t)dim);
        return ASMIE_OK;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if ((emb->flags & ASMIE_TENSOR_FLAG_STREAM) != 0U &&
        ctx->model->io.read_at && ctx->stream_staging &&
        row_bytes <= ctx->stream_staging_bytes) {
        uint64_t off = emb->io_offset + (uint64_t)row_idx * (uint64_t)row_bytes;
        int64_t  got = ctx->model->io.read_at(ctx->model->io.ctx, off,
                                              ctx->stream_staging, row_bytes);
        if (got != (int64_t)row_bytes) {
            return ASMIE_ERR_IO;
        }
        ctx->perf.bytes_streamed += (uint64_t)row_bytes;
        dequant_row_any(&ctx->kops, emb->dtype, dst, ctx->stream_staging, (size_t)dim);
        return ASMIE_OK;
    }
#endif
    return ASMIE_ERR_IO;
}

/* ============================================================================
 * 5. Normalization & Fused Norm+Quant Helpers
 * ============================================================================ */

#if !ASMIE_ARCH_ARM_CORTEX_M
static const float *resolve_norm_vec(asmie_ctx_t *ctx,
                                     const asmie_ctx_layout_t *lay,
                                     const asmie_tensor_t *t,
                                     size_t n,
                                     int add_one,
                                     size_t slot_idx) {
    if (!asmie_tensor_is_valid(t)) {
        return NULL;
    }
    if (t->dtype == ASMIE_DTYPE_F32 && !add_one && t->data) {
        return (const float *)t->data;
    }
    float *tmp_base = (float *)lay_ptr(lay, LBUF_NORM_TMP);
    if (!tmp_base) {
        return NULL;
    }
    float *tmp = tmp_base + slot_idx * (size_t)lay->norm_tmp_stride;
    if (t->data) {
        dequant_row_any(&ctx->kops, t->dtype, tmp, t->data, n);
    } else if ((t->flags & ASMIE_TENSOR_FLAG_STREAM) != 0U &&
               ctx->model->io.read_at && ctx->stream_staging &&
               t->io_bytes <= ctx->stream_staging_bytes) {
        int64_t got = ctx->model->io.read_at(ctx->model->io.ctx, t->io_offset,
                                             ctx->stream_staging, (size_t)t->io_bytes);
        if (got != (int64_t)t->io_bytes) {
            return NULL;
        }
        ctx->perf.bytes_streamed += t->io_bytes;
        dequant_row_any(&ctx->kops, t->dtype, tmp, ctx->stream_staging, n);
    } else {
        return NULL;
    }
    if (add_one) {
        size_t i;
        for (i = 0U; i < n; i++) {
            tmp[i] += 1.0f;
        }
    }
    return tmp;
}
#endif

static void apply_norm_f32(asmie_ctx_t *ctx,
                           const asmie_ctx_layout_t *lay,
                           float *out,
                           const float *x,
                           const asmie_tensor_t *w_t,
                           const asmie_tensor_t *b_t,
                           size_t n,
                           asmie_norm_type_t norm_type,
                           float eps) {
    if (!asmie_tensor_is_valid(w_t)) {
        if (out != x) {
            asmie_fs_memcpy(out, x, n * sizeof(float));
        }
        return;
    }
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(lay);
    ASMIE_UNUSED(b_t);
    ASMIE_UNUSED(norm_type);
    if (w_t->data) {
        ctx->kops.rmsnorm_f32(out, x, (const float *)w_t->data, n, eps);
    } else if (out != x) {
        asmie_fs_memcpy(out, x, n * sizeof(float));
    }
#else
    int add_one = (norm_type == ASMIE_NORM_RMS_GEMMA);
    const float *w = resolve_norm_vec(ctx, lay, w_t, n, add_one, 0U);
    if (!w) {
        if (out != x) asmie_fs_memcpy(out, x, n * sizeof(float));
        return;
    }
    if (norm_type == ASMIE_NORM_LAYER) {
        const float *b = resolve_norm_vec(ctx, lay, b_t, n, 0, 1U);
        ctx->kops.layernorm_f32(out, x, w, b, n, eps);
    } else {
        ctx->kops.rmsnorm_f32(out, x, w, n, eps);
    }
#endif
}

/* ============================================================================
 * 6. Parallelized Universal Matrix-Vector & Fused Gate+Up Dispatchers
 * ============================================================================ */

typedef struct matvec_job_s {
    const asmie_kops_t *kops;
    asmie_dtype_t       dtype;
    int                 lut_tiled;
    int                 use_q8_k;
    float              *y;
    const uint8_t      *w_base;
    size_t              row_bytes;
    size_t              strip_bytes; /* 16-row TQ1_58 tile strip stride */
    const float        *x_f32;
    const void         *x_q8;
    const void         *x_lut;
    size_t              m_total;
    size_t              k;
#if !ASMIE_ARCH_ARM_CORTEX_M
    const asmie_kops_v5_t      *kops_v5;
    const asmie_repack_entry_t *repack;
#endif
} matvec_job_t;

static void matvec_worker(uint32_t tid, uint32_t n_threads,
                          size_t start, size_t end, void *user_ctx) {
    ASMIE_UNUSED(tid);
    ASMIE_UNUSED(n_threads);
    const matvec_job_t *j = (const matvec_job_t *)user_ctx;
    if (start >= end) {
        return;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (j->repack != NULL) {
        const asmie_repack_entry_t *re = j->repack;
        size_t row0 = start * (size_t)re->grp_rows;
        size_t row1 = end * (size_t)re->grp_rows;
        if (row1 > j->m_total) {
            row1 = j->m_total;
        }
        if (row0 < row1) {
            size_t rows = row1 - row0;
            float *y_p  = j->y + row0;
            const uint8_t *w_p = (const uint8_t *)re->repacked_data + start * re->grp_bytes;
            const asmie_kops_v5_t *v5 = j->kops_v5;
            if (v5 && re->layout == ASMIE_REPACK_Q4_0_R8 && v5->gemv_q4_0_r8_q8_0) {
                v5->gemv_q4_0_r8_q8_0(y_p, w_p, j->x_q8, rows, j->k);
            } else if (v5 && re->layout == ASMIE_REPACK_Q4_0_R4 && v5->gemv_q4_0_r4_q8_0) {
                v5->gemv_q4_0_r4_q8_0(y_p, w_p, j->x_q8, rows, j->k);
            } else if (v5 && re->layout == ASMIE_REPACK_Q4_K_R4 && v5->gemv_q4_k_r4_q8_k) {
                v5->gemv_q4_k_r4_q8_k(y_p, w_p, j->x_q8, rows, j->k);
            } else if (v5 && re->layout == ASMIE_REPACK_Q4_K_R8 && v5->gemv_q4_k_r8_q8_k) {
                v5->gemv_q4_k_r8_q8_k(y_p, w_p, j->x_q8, rows, j->k);
            } else if (v5 && re->layout == ASMIE_REPACK_Q8_0_R8 && v5->gemv_q8_0_r8_q8_0) {
                v5->gemv_q8_0_r8_q8_0(y_p, w_p, j->x_q8, rows, j->k);
            } else {
                (void)asmie_gemv_repacked(y_p, w_p, j->x_q8, rows, j->k, re->layout);
            }
        }
        return;
    }
#endif

    if (j->lut_tiled) {
        /* Parallelized over 16-row tile strip indices [start, end) -> always tile-aligned! */
        size_t row0 = start * ASMIE_TILE_M_TQ1_58;
        size_t row1 = end * ASMIE_TILE_M_TQ1_58;
        if (row1 > j->m_total) {
            row1 = j->m_total;
        }
        if (row0 < row1) {
            j->kops->gemv_tq1_58_lut(j->y + row0,
                                     j->w_base + start * j->strip_bytes,
                                     j->x_lut, row1 - row0, j->k);
        }
        return;
    }

    size_t         rows = end - start;
    float         *y    = j->y + start;
    const uint8_t *w    = j->w_base + start * j->row_bytes;

    switch (j->dtype) {
        case ASMIE_DTYPE_F32:
            j->kops->gemv_f32(y, (const float *)(const void *)w, j->x_f32, rows, j->k);
            break;
        case ASMIE_DTYPE_Q8_0:
            j->kops->gemv_q8_0_q8_0(y, w, j->x_q8, rows, j->k);
            break;
        case ASMIE_DTYPE_Q4_0:
            j->kops->gemv_q4_0_q8_0(y, w, j->x_q8, rows, j->k);
            break;
        case ASMIE_DTYPE_TQ1_58: {
            size_t r;
            for (r = 0U; r < rows; r++) {
                j->kops->vec_dot_tq1_58_lut(&y[r], w + r * j->row_bytes, j->x_lut, j->k);
            }
            break;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_DTYPE_F16:
            j->kops->gemv_f16(y, (const asmie_f16_t *)(const void *)w, j->x_f32, rows, j->k);
            break;
        case ASMIE_DTYPE_BF16:
            j->kops->gemv_bf16(y, (const asmie_bf16_t *)(const void *)w, j->x_f32, rows, j->k);
            break;
        case ASMIE_DTYPE_Q4_1:
            j->kops->gemv_q4_1_q8_0(y, w, j->x_q8, rows, j->k);
            break;
        case ASMIE_DTYPE_Q4_K:
            if (j->use_q8_k) {
                j->kops->gemv_q4_k_q8_k(y, w, j->x_q8, rows, j->k);
            } else {
                j->kops->gemv_q4_k_q8_0(y, w, j->x_q8, rows, j->k);
            }
            break;
        case ASMIE_DTYPE_Q6_K:
            if (j->use_q8_k) {
                j->kops->gemv_q6_k_q8_k(y, w, j->x_q8, rows, j->k);
            } else {
                j->kops->gemv_q6_k_q8_0(y, w, j->x_q8, rows, j->k);
            }
            break;
        case ASMIE_DTYPE_TQ1_0: {
            size_t r;
            for (r = 0U; r < rows; r++) {
                y[r] = dot_tq1_0_f32(w + r * j->row_bytes, j->x_f32, j->k);
            }
            break;
        }
        case ASMIE_DTYPE_TQ2_0: {
            size_t r;
            for (r = 0U; r < rows; r++) {
                y[r] = dot_tq2_0_f32(w + r * j->row_bytes, j->x_f32, j->k);
            }
            break;
        }
        case ASMIE_DTYPE_I8: {
            size_t r, c;
            for (r = 0U; r < rows; r++) {
                const int8_t *wr = (const int8_t *)(w + r * j->row_bytes);
                float acc = 0.0f;
                for (c = 0U; c < j->k; c++) {
                    acc += (float)wr[c] * j->x_f32[c];
                }
                y[r] = acc;
            }
            break;
        }
        case ASMIE_DTYPE_MXFP4:
            asmie_gemv_mxfp4_f32(y, w, j->x_f32, rows, j->k);
            break;
#endif
        default:
            asmie_fs_memzero(y, rows * sizeof(float));
            break;
    }
}

/* Activation cache state for a sub-layer so Q8_0 / Q8_K / LUT is computed at most once */
typedef struct act_state_s {
    const float *x_f32;
    void        *q_buf;
    int          has_q8_0;
    int          has_q8_k;
    int          has_tq_lut;
} act_state_t;

static void act_ensure_q8_0(const asmie_kops_t *kops, act_state_t *as, size_t k) {
    if (!as->has_q8_0 && as->x_f32 && as->q_buf) {
        kops->quantize_row_q8_0(as->q_buf, as->x_f32, k);
        as->has_q8_0   = 1;
        as->has_q8_k   = 0;
        as->has_tq_lut = 0;
    }
}

#if !ASMIE_ARCH_ARM_CORTEX_M
static void act_ensure_q8_k(const asmie_kops_t *kops, act_state_t *as, size_t k) {
    if (!as->has_q8_k && as->x_f32 && as->q_buf) {
        kops->quantize_row_q8_k(as->q_buf, as->x_f32, k);
        as->has_q8_k   = 1;
        as->has_q8_0   = 0;
        as->has_tq_lut = 0;
    }
}
#endif

static void act_ensure_tq_lut(const asmie_kops_t *kops, act_state_t *as, size_t k) {
    if (!as->has_tq_lut && as->x_f32 && as->q_buf) {
        kops->lut_build_tq1_58(as->q_buf, as->x_f32, k);
        as->has_tq_lut = 1;
        as->has_q8_0   = 0;
        as->has_q8_k   = 0;
    }
}

static asmie_status_t dispatch_matvec(asmie_ctx_t *ctx,
                                      float *y,
                                      const asmie_tensor_t *W,
                                      act_state_t *as,
                                      size_t m,
                                      size_t k) {
    if (!asmie_tensor_is_valid(W) || m == 0U || k == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    const asmie_ctx_layout_t   *lay_d  = ctx_get_layout(ctx);
    const asmie_kops_v5_t      *v5_k   = (lay_d && lay_d->v5_ext) ? &lay_d->v5_ext->kops_v5 : NULL;
    const asmie_repack_entry_t *rep_e  = NULL;
    if (lay_d && lay_d->repack_entries && lay_d->n_repack_entries > 0U && W->data) {
        uint32_t ri;
        for (ri = 0U; ri < lay_d->n_repack_entries; ri++) {
            if (lay_d->repack_entries[ri].src_data == W->data &&
                lay_d->repack_entries[ri].m == m &&
                lay_d->repack_entries[ri].k == k) {
                rep_e = &lay_d->repack_entries[ri];
                break;
            }
        }
    }
#endif

    int lut_tiled = tensor_is_lut_tiled(W);
    int use_q8_k  = dtype_uses_q8_k_act(W->dtype, k);
    if (use_q8_k) {
#if !ASMIE_ARCH_ARM_CORTEX_M
        act_ensure_q8_k(&ctx->kops, as, k);
#endif
    } else if (dtype_uses_q8_0_act(W->dtype, k)) {
        act_ensure_q8_0(&ctx->kops, as, k);
    } else if (dtype_uses_tq_lut(W->dtype)) {
        act_ensure_tq_lut(&ctx->kops, as, k);
    }

    size_t row_bytes   = (W->nb[1] > 0U) ? W->nb[1] : asmie_dtype_row_bytes(W->dtype, k);
    size_t strip_bytes = ((k + ASMIE_QK_TQ1_58 - 1U) / ASMIE_QK_TQ1_58) *
                         sizeof(asmie_tile_tq1_58_t);

#if !ASMIE_ARCH_ARM_CORTEX_M
    /* Out-of-core chunked streaming if W->data == NULL */
    if (!W->data && (W->flags & ASMIE_TENSOR_FLAG_STREAM) != 0U) {
        const asmie_io_t *io = &ctx->model->io;
        if (!io->read_at || !ctx->stream_staging || ctx->stream_staging_bytes == 0U) {
            return ASMIE_ERR_IO;
        }
        if (io->advise) {
            (void)io->advise(io->ctx, W->io_offset, (size_t)W->io_bytes, ASMIE_IO_ADVICE_WILLNEED);
        }

        if ((W->flags & ASMIE_TENSOR_FLAG_TRANSPOSED) != 0U && W->dtype == ASMIE_DTYPE_F32) {
            /* Streamed transposed F32 weight [K, M] */
            size_t col_bytes = m * sizeof(float);
            size_t max_c     = ctx->stream_staging_bytes / col_bytes;
            if (max_c == 0U) return ASMIE_ERR_OOM;
            asmie_fs_memzero(y, m * sizeof(float));
            size_t c = 0U;
            while (c < k) {
                size_t chunk_c = k - c;
                if (chunk_c > max_c) chunk_c = max_c;
                size_t bytes = chunk_c * col_bytes;
                int64_t got = io->read_at(io->ctx, W->io_offset + (uint64_t)(c * col_bytes),
                                          ctx->stream_staging, bytes);
                if (got != (int64_t)bytes) return ASMIE_ERR_IO;
                ctx->perf.bytes_streamed += (uint64_t)bytes;
                const float *wf = (const float *)ctx->stream_staging;
                size_t cc, rr;
                for (cc = 0U; cc < chunk_c; cc++) {
                    float xc = as->x_f32[c + cc];
                    const float *w_row = wf + cc * m;
                    for (rr = 0U; rr < m; rr++) {
                        y[rr] += xc * w_row[rr];
                    }
                }
                c += chunk_c;
            }
        } else if (lut_tiled) {
            size_t total_strips = (m + ASMIE_TILE_M_TQ1_58 - 1U) / ASMIE_TILE_M_TQ1_58;
            size_t max_strips   = ctx->stream_staging_bytes / strip_bytes;
            if (max_strips == 0U) return ASMIE_ERR_OOM;
            size_t s = 0U;
            while (s < total_strips) {
                size_t chunk_s = total_strips - s;
                if (chunk_s > max_strips) chunk_s = max_strips;
                size_t bytes = chunk_s * strip_bytes;
                int64_t got = io->read_at(io->ctx, W->io_offset + (uint64_t)(s * strip_bytes),
                                          ctx->stream_staging, bytes);
                if (got != (int64_t)bytes) return ASMIE_ERR_IO;
                ctx->perf.bytes_streamed += (uint64_t)bytes;
                size_t r0 = s * ASMIE_TILE_M_TQ1_58;
                size_t r1 = (s + chunk_s) * ASMIE_TILE_M_TQ1_58;
                if (r1 > m) r1 = m;
                ctx->kops.gemv_tq1_58_lut(y + r0, ctx->stream_staging, as->q_buf, r1 - r0, k);
                s += chunk_s;
            }
        } else {
            size_t max_rows = ctx->stream_staging_bytes / row_bytes;
            if (max_rows == 0U) return ASMIE_ERR_OOM;
            size_t r = 0U;
            while (r < m) {
                size_t chunk_r = m - r;
                if (chunk_r > max_rows) chunk_r = max_rows;
                size_t bytes = chunk_r * row_bytes;
                int64_t got = io->read_at(io->ctx, W->io_offset + (uint64_t)(r * row_bytes),
                                          ctx->stream_staging, bytes);
                if (got != (int64_t)bytes) return ASMIE_ERR_IO;
                ctx->perf.bytes_streamed += (uint64_t)bytes;

                matvec_job_t job;
                job.kops        = &ctx->kops;
                job.dtype       = W->dtype;
                job.lut_tiled   = 0;
                job.use_q8_k    = use_q8_k;
                job.y           = y + r;
                job.w_base      = (const uint8_t *)ctx->stream_staging;
                job.row_bytes   = row_bytes;
                job.strip_bytes = strip_bytes;
                job.x_f32       = as->x_f32;
                job.x_q8        = as->q_buf;
                job.x_lut       = as->q_buf;
                job.m_total     = chunk_r;
                job.k           = k;
                job.kops_v5     = v5_k;
                job.repack      = NULL;
                asmie_parallel_for(ctx->tp, chunk_r, 32U, matvec_worker, &job);
                r += chunk_r;
            }
        }
        return ASMIE_OK;
    }

    /* Transposed F32 weight fallback (e.g. raw ONNX [K, M]) */
    if ((W->flags & ASMIE_TENSOR_FLAG_TRANSPOSED) != 0U && W->dtype == ASMIE_DTYPE_F32) {
        const float *wf = (const float *)W->data;
        size_t r, c;
        asmie_fs_memzero(y, m * sizeof(float));
        for (c = 0U; c < k; c++) {
            float xc = as->x_f32[c];
            const float *w_row = wf + c * m;
            for (r = 0U; r < m; r++) {
                y[r] += xc * w_row[r];
            }
        }
        return ASMIE_OK;
    }
#endif

    matvec_job_t job;
    job.kops        = &ctx->kops;
    job.dtype       = W->dtype;
    job.lut_tiled   = lut_tiled;
    job.use_q8_k    = use_q8_k;
    job.y           = y;
    job.w_base      = (const uint8_t *)W->data;
    job.row_bytes   = row_bytes;
    job.strip_bytes = strip_bytes;
    job.x_f32       = as->x_f32;
    job.x_q8        = as->q_buf;
    job.x_lut       = as->q_buf;
    job.m_total     = m;
    job.k           = k;
#if !ASMIE_ARCH_ARM_CORTEX_M
    job.kops_v5     = v5_k;
    job.repack      = rep_e;

    if (rep_e != NULL && rep_e->grp_rows > 0U && rep_e->grp_bytes > 0U) {
        size_t n_groups = (m + (size_t)rep_e->grp_rows - 1U) / (size_t)rep_e->grp_rows;
#if !ASMIE_NO_THREADS
        if (ctx->tp && n_groups >= 4U) {
            asmie_parallel_for(ctx->tp, n_groups, 1U, matvec_worker, &job);
        } else
#endif
        {
            matvec_worker(0U, 1U, 0U, n_groups, &job);
        }
        return ASMIE_OK;
    }
#endif

    if (lut_tiled) {
        size_t n_strips = (m + ASMIE_TILE_M_TQ1_58 - 1U) / ASMIE_TILE_M_TQ1_58;
#if !ASMIE_NO_THREADS
        if (ctx->tp && n_strips >= 4U) {
            asmie_parallel_for(ctx->tp, n_strips, 1U, matvec_worker, &job);
        } else
#endif
        {
            matvec_worker(0U, 1U, 0U, n_strips, &job);
        }
    } else {
#if !ASMIE_NO_THREADS
        if (ctx->tp && m >= 64U) {
            asmie_parallel_for(ctx->tp, m, 32U, matvec_worker, &job);
        } else
#endif
        {
            matvec_worker(0U, 1U, 0U, m, &job);
        }
    }
    return ASMIE_OK;
}

/* Parallelized Fused Dual-Projection Gate+Up SwiGLU */
typedef struct fused_swiglu_job_s {
    const asmie_kops_t *kops;
    asmie_dtype_t       dtype;
    int                 lut_tiled;
    float              *out;
    const uint8_t      *wg_base;
    const uint8_t      *wu_base;
    size_t              row_bytes;
    size_t              strip_bytes;
    const float        *x_f32;
    const void         *x_q;
    size_t              m_total;
    size_t              k;
#if !ASMIE_ARCH_ARM_CORTEX_M
    const asmie_kops_v5_t *kops_v5;
#endif
} fused_swiglu_job_t;

static void fused_swiglu_worker(uint32_t tid, uint32_t n_threads,
                                size_t start, size_t end, void *user_ctx) {
    ASMIE_UNUSED(tid);
    ASMIE_UNUSED(n_threads);
    const fused_swiglu_job_t *j = (const fused_swiglu_job_t *)user_ctx;
    if (start >= end) {
        return;
    }
    if (j->lut_tiled) {
        size_t row0 = start * ASMIE_TILE_M_TQ1_58;
        size_t row1 = end * ASMIE_TILE_M_TQ1_58;
        if (row1 > j->m_total) row1 = j->m_total;
        if (row0 < row1) {
            j->kops->fused_gate_up_swiglu_tq1_58(
                j->out + row0,
                j->wg_base + start * j->strip_bytes,
                j->wu_base + start * j->strip_bytes,
                j->x_q, row1 - row0, j->k);
        }
        return;
    }

    size_t         rows = end - start;
    float         *out  = j->out + start;
    const uint8_t *wg   = j->wg_base + start * j->row_bytes;
    const uint8_t *wu   = j->wu_base + start * j->row_bytes;

    if (j->dtype == ASMIE_DTYPE_F32) {
        j->kops->fused_gate_up_swiglu_f32(out,
                                          (const float *)(const void *)wg,
                                          (const float *)(const void *)wu,
                                          j->x_f32, rows, j->k);
    } else if (j->dtype == ASMIE_DTYPE_Q8_0) {
        j->kops->fused_gate_up_swiglu_q8_0(out, wg, wu, j->x_q, rows, j->k);
    } else if (j->dtype == ASMIE_DTYPE_Q4_0) {
        j->kops->fused_gate_up_swiglu_q4_0(out, wg, wu, j->x_q, rows, j->k);
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    else if (j->dtype == ASMIE_DTYPE_Q4_K && j->kops_v5 &&
             j->kops_v5->fused_gate_up_swiglu_q4_k) {
        j->kops_v5->fused_gate_up_swiglu_q4_k(out, wg, wu, j->x_q, rows, j->k);
    }
#endif
}

static void add_bias_if_valid(asmie_ctx_t *ctx,
                              float *y,
                              const asmie_tensor_t *bias,
                              size_t n) {
    if (!asmie_tensor_is_valid(bias)) {
        return;
    }
    const void *bdata = bias->data;
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (!bdata && (bias->flags & ASMIE_TENSOR_FLAG_STREAM) != 0U &&
        ctx && ctx->model->io.read_at && ctx->stream_staging &&
        bias->io_bytes <= ctx->stream_staging_bytes) {
        int64_t got = ctx->model->io.read_at(ctx->model->io.ctx, bias->io_offset,
                                             ctx->stream_staging, (size_t)bias->io_bytes);
        if (got != (int64_t)bias->io_bytes) {
            return;
        }
        ctx->perf.bytes_streamed += bias->io_bytes;
        bdata = ctx->stream_staging;
    }
#endif
    if (!bdata) {
        return;
    }
    if (bias->dtype == ASMIE_DTYPE_F32) {
        ctx->kops.vec_add_f32(y, y, (const float *)bdata, n);
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    else if (bias->dtype == ASMIE_DTYPE_F16) {
        const asmie_f16_t *bf = (const asmie_f16_t *)bdata;
        size_t i;
        for (i = 0U; i < n; i++) {
            y[i] += asmie_f16_to_f32(bf[i]);
        }
    } else if (bias->dtype == ASMIE_DTYPE_BF16) {
        const asmie_bf16_t *bf = (const asmie_bf16_t *)bdata;
        size_t i;
        for (i = 0U; i < n; i++) {
            y[i] += asmie_bf16_to_f32(bf[i]);
        }
    }
#endif
}

#if !ASMIE_ARCH_ARM_CORTEX_M && !ASMIE_NO_THREADS
/*
 * Fused Single-Barrier Multi-Matrix Parallel GEMV Dispatcher:
 * Combines Q+K+V (or unfused Gate+Up) sharing the same input vector `x` into
 * ONE `asmie_parallel_for` dispatch, eliminating 2 threadpool barriers/layer!
 */
typedef struct multi_matvec_job_s {
    matvec_job_t          jobs[3];
    const asmie_tensor_t *biases[3];
    size_t                units[3];
    uint32_t              n_mats;
    int                   lut_tiled;
} multi_matvec_job_t;

static int dtype_act_class(asmie_dtype_t dt, size_t k) {
    if (dtype_uses_q8_k_act(dt, k)) return 2;
    if (dtype_uses_q8_0_act(dt, k)) return 1;
    if (dtype_uses_tq_lut(dt))      return 3;
    return 0;
}

static void add_bias_slice(const asmie_kops_t *kops,
                           float *y_slice,
                           const asmie_tensor_t *bias,
                           size_t row0,
                           size_t rows) {
    if (!asmie_tensor_is_valid(bias) || !bias->data || rows == 0U) {
        return;
    }
    if (bias->dtype == ASMIE_DTYPE_F32) {
        kops->vec_add_f32(y_slice, y_slice, (const float *)bias->data + row0, rows);
    } else if (bias->dtype == ASMIE_DTYPE_F16) {
        const asmie_f16_t *bf = (const asmie_f16_t *)bias->data + row0;
        size_t i;
        for (i = 0U; i < rows; i++) {
            y_slice[i] += asmie_f16_to_f32(bf[i]);
        }
    } else if (bias->dtype == ASMIE_DTYPE_BF16) {
        const asmie_bf16_t *bf = (const asmie_bf16_t *)bias->data + row0;
        size_t i;
        for (i = 0U; i < rows; i++) {
            y_slice[i] += asmie_bf16_to_f32(bf[i]);
        }
    }
}

static void multi_matvec_worker(uint32_t tid, uint32_t n_threads,
                                size_t start, size_t end, void *user_ctx) {
    multi_matvec_job_t *mj = (multi_matvec_job_t *)user_ctx;
    size_t   base = 0U;
    uint32_t idx;

    for (idx = 0U; idx < mj->n_mats; idx++) {
        size_t u_end = base + mj->units[idx];
        size_t s = (start > base) ? start : base;
        size_t e = (end < u_end) ? end : u_end;
        if (s < e) {
            size_t loc_s = s - base;
            size_t loc_e = e - base;
            matvec_worker(tid, n_threads, loc_s, loc_e, &mj->jobs[idx]);
            if (mj->biases[idx] && asmie_tensor_is_valid(mj->biases[idx])) {
                size_t row0 = mj->lut_tiled ? (loc_s * ASMIE_TILE_M_TQ1_58) : loc_s;
                size_t row1 = mj->lut_tiled ? (loc_e * ASMIE_TILE_M_TQ1_58) : loc_e;
                if (row1 > mj->jobs[idx].m_total) {
                    row1 = mj->jobs[idx].m_total;
                }
                if (row0 < row1) {
                    add_bias_slice(mj->jobs[idx].kops, mj->jobs[idx].y + row0,
                                   mj->biases[idx], row0, row1 - row0);
                }
            }
        }
        base = u_end;
    }
}

static int try_dispatch_fused_multi_matvec(asmie_ctx_t *ctx,
                                           uint32_t n_mats,
                                           float *const ys[],
                                           const asmie_tensor_t *const ws[],
                                           const asmie_tensor_t *const bs[],
                                           const size_t ms[],
                                           act_state_t *as,
                                           size_t k) {
    const asmie_ctx_layout_t *lay_m = ctx_get_layout(ctx);
    const asmie_kops_v5_t    *v5_m  = (lay_m && lay_m->v5_ext) ? &lay_m->v5_ext->kops_v5 : NULL;
    if (!ctx->tp || n_mats < 2U || n_mats > 3U || k == 0U) {
        return 0;
    }
    /* When context-local repacked weights are active, let dispatch_matvec use repacked GEMVs */
    if (lay_m && lay_m->n_repack_entries > 0U) {
        return 0;
    }
    int act_cls   = dtype_act_class(ws[0]->dtype, k);
    int lut_tiled = tensor_is_lut_tiled(ws[0]);
    uint32_t i;
    for (i = 0U; i < n_mats; i++) {
        if (!asmie_tensor_is_valid(ws[i]) || !ws[i]->data || ms[i] == 0U) {
            return 0;
        }
        if ((ws[i]->flags & ASMIE_TENSOR_FLAG_TRANSPOSED) != 0U) {
            return 0;
        }
        if (bs && bs[i] && asmie_tensor_is_valid(bs[i]) && !bs[i]->data) {
            return 0;
        }
        int cls_i = dtype_act_class(ws[i]->dtype, k);
        if (cls_i != act_cls ||
            tensor_is_lut_tiled(ws[i]) != lut_tiled) {
            return 0;
        }
    }

    if (act_cls == 2) {
        act_ensure_q8_k(&ctx->kops, as, k);
    } else if (act_cls == 1) {
        act_ensure_q8_0(&ctx->kops, as, k);
    } else if (act_cls == 3) {
        act_ensure_tq_lut(&ctx->kops, as, k);
    }

    size_t strip_bytes = ((k + ASMIE_QK_TQ1_58 - 1U) / ASMIE_QK_TQ1_58) *
                         sizeof(asmie_tile_tq1_58_t);

    multi_matvec_job_t mj;
    mj.n_mats    = n_mats;
    mj.lut_tiled = lut_tiled;
    size_t total_units = 0U;

    for (i = 0U; i < n_mats; i++) {
        size_t rb = (ws[i]->nb[1] > 0U)
                        ? ws[i]->nb[1]
                        : asmie_dtype_row_bytes(ws[i]->dtype, k);
        mj.jobs[i].kops        = &ctx->kops;
        mj.jobs[i].dtype       = ws[i]->dtype;
        mj.jobs[i].lut_tiled   = lut_tiled;
        mj.jobs[i].use_q8_k    = (act_cls == 2) ? 1 : 0;
        mj.jobs[i].y           = ys[i];
        mj.jobs[i].w_base      = (const uint8_t *)ws[i]->data;
        mj.jobs[i].row_bytes   = rb;
        mj.jobs[i].strip_bytes = strip_bytes;
        mj.jobs[i].x_f32       = as->x_f32;
        mj.jobs[i].x_q8        = as->q_buf;
        mj.jobs[i].x_lut       = as->q_buf;
        mj.jobs[i].m_total     = ms[i];
        mj.jobs[i].k           = k;
        mj.jobs[i].kops_v5     = v5_m;
        mj.jobs[i].repack      = NULL;
        mj.biases[i]           = bs ? bs[i] : NULL;
        mj.units[i]            = lut_tiled
                                     ? ((ms[i] + ASMIE_TILE_M_TQ1_58 - 1U) / ASMIE_TILE_M_TQ1_58)
                                     : ms[i];
        total_units += mj.units[i];
    }

    size_t min_par = lut_tiled ? 4U : 64U;
    if (total_units >= min_par) {
        asmie_parallel_for(ctx->tp, total_units, lut_tiled ? 1U : 32U,
                           multi_matvec_worker, &mj);
    } else {
        multi_matvec_worker(0U, 1U, 0U, total_units, &mj);
    }
    return 1;
}
#endif

/* ============================================================================
 * 7. Parallel Multi-Head Online FlashAttention Worker & Frontier Helpers
 * ============================================================================ */

#if !ASMIE_ARCH_ARM_CORTEX_M
static float frontier_sigmoidf(float v) {
    if (v < -88.0f) return 0.0f;
    if (v >  88.0f) return 1.0f;
    return 1.0f / (1.0f + asmie_fs_expf(-v));
}

static void apply_head_rmsnorm_unit(float *v, uint32_t d, float eps) {
    if (!v || d == 0U) return;
    float ss = 0.0f;
    uint32_t i;
    for (i = 0U; i < d; i++) {
        ss += v[i] * v[i];
    }
    float inv = asmie_fs_rsqrtf(ss / (float)d + eps);
    for (i = 0U; i < d; i++) {
        v[i] *= inv;
    }
}

static void lora_apply_delta(const asmie_ctx_t *ctx,
                             float *y,
                             const float *x,
                             const float *A,
                             const float *B,
                             uint32_t out_dim,
                             uint32_t in_dim) {
    if (ASMIE_LIKELY(ctx->attached_lora == NULL) || !A || !B || !y || !x) {
        return;
    }
    const asmie_lora_t *lora = (const asmie_lora_t *)ctx->attached_lora;
    uint32_t rank  = lora->rank;
    float    scale = lora->scale;
    if (rank == 0U || scale == 0.0f) {
        return;
    }

    /* Fast SIMD LoRA path via ctx->kops.gemv_f32 + vec_add_f32 (zero malloc!) */
    if (rank <= 256U) {
        float h[256];
        float y_tmp[256];
        uint32_t r, i0;
        ctx->kops.gemv_f32(h, A, x, (size_t)rank, (size_t)in_dim);
        for (r = 0U; r < rank; r++) {
            h[r] *= scale;
        }
        for (i0 = 0U; i0 < out_dim; i0 += 256U) {
            uint32_t chunk = out_dim - i0;
            if (chunk > 256U) {
                chunk = 256U;
            }
            ctx->kops.gemv_f32(y_tmp, B + (size_t)i0 * (size_t)rank,
                               h, (size_t)chunk, (size_t)rank);
            ctx->kops.vec_add_f32(y + i0, y + i0, y_tmp, (size_t)chunk);
        }
        return;
    }

    uint32_t r0;
    for (r0 = 0U; r0 < rank; r0 += 256U) {
        float    h[256];
        uint32_t r_chunk = rank - r0;
        if (r_chunk > 256U) {
            r_chunk = 256U;
        }
        uint32_t r, i;
        ctx->kops.gemv_f32(h, A + (size_t)r0 * (size_t)in_dim,
                           x, (size_t)r_chunk, (size_t)in_dim);
        for (r = 0U; r < r_chunk; r++) {
            h[r] *= scale;
        }
        for (i = 0U; i < out_dim; i++) {
            const float *b_row = B + (size_t)i * (size_t)rank + (size_t)r0;
            float acc = 0.0f;
            ctx->kops.vec_dot_f32(&acc, b_row, h, (size_t)r_chunk);
            y[i] += acc;
        }
    }
}
#endif

typedef struct attn_job_s {
    const asmie_kops_t     *kops;
    const asmie_kv_cache_t *kv;
    uint32_t                layer_idx;
    uint32_t                n_heads;
    uint32_t                kv_len;
    uint32_t                ring_head_eff;
    float                   scale;
    float                   softcap;
    const float            *q;
    float                  *attn_out;
    float                  *single_scratch;
#if !ASMIE_ARCH_ARM_CORTEX_M
    uint32_t                sliding_window;
    uint64_t                tq_seed;
    int                     use_tq;
    const asmie_kops_v5_t  *kops_v5;
    float                  *h2o_scores;
    float                   h2o_decay;
    int                     use_fa2_gqa;
#endif
} attn_job_t;

#if !ASMIE_ARCH_ARM_CORTEX_M
static void attn_apply_sliding_window(asmie_attn_params_t *ap, uint32_t sliding_window) {
    if (sliding_window == 0U || ap->kv_len <= sliding_window) {
        return;
    }
    uint32_t skip = ap->kv_len - sliding_window;
    if (ap->ring_cap == 0U) {
        ap->k_cache = (const uint8_t *)ap->k_cache +
                      (size_t)skip * (size_t)ap->kv_stride_bytes;
        ap->v_cache = (const uint8_t *)ap->v_cache +
                      (size_t)skip * (size_t)ap->kv_stride_bytes;
        if (ap->k_scales) ap->k_scales += skip;
        if (ap->v_scales) ap->v_scales += skip;
        ap->kv_len = sliding_window;
    } else if (skip < ap->sink_len) {
        ap->k_cache = (const uint8_t *)ap->k_cache +
                      (size_t)skip * (size_t)ap->kv_stride_bytes;
        ap->v_cache = (const uint8_t *)ap->v_cache +
                      (size_t)skip * (size_t)ap->kv_stride_bytes;
        if (ap->k_scales) ap->k_scales += skip;
        if (ap->v_scales) ap->v_scales += skip;
        ap->sink_len -= skip;
        ap->kv_len    = sliding_window;
    } else {
        uint32_t ring_adv = skip - ap->sink_len;
        ap->k_cache = (const uint8_t *)ap->k_cache +
                      (size_t)ap->sink_len * (size_t)ap->kv_stride_bytes;
        ap->v_cache = (const uint8_t *)ap->v_cache +
                      (size_t)ap->sink_len * (size_t)ap->kv_stride_bytes;
        if (ap->k_scales) ap->k_scales += ap->sink_len;
        if (ap->v_scales) ap->v_scales += ap->sink_len;
        ap->ring_start = (ap->ring_start + ring_adv) % ap->ring_cap;
        ap->sink_len   = 0U;
        ap->kv_len     = sliding_window;
    }
}

static void dispatch_flash_attn_head_v5(const asmie_kops_t *kops,
                                        const asmie_kops_v5_t *v5,
                                        float *out,
                                        const float *q,
                                        const asmie_attn_params_t *ap) {
    if (v5) {
        if (ap->kv_dtype == (uint32_t)ASMIE_DTYPE_Q8_0 && v5->flash_attn_q8_0_head_f32) {
            v5->flash_attn_q8_0_head_f32(out, q, ap);
            return;
        }
        if (ap->kv_dtype == (uint32_t)ASMIE_DTYPE_Q4_0 && v5->flash_attn_q4_0_head_f32) {
            v5->flash_attn_q4_0_head_f32(out, q, ap);
            return;
        }
    }
    kops->flash_attn_head_f32(out, q, ap);
}

static void attn_gqa_group_worker(uint32_t tid, uint32_t n_threads,
                                  size_t start, size_t end, void *user_ctx) {
    ASMIE_UNUSED(tid);
    ASMIE_UNUSED(n_threads);
    const attn_job_t *j = (const attn_job_t *)user_ctx;
    uint32_t group_sz = (j->kv->n_kv_heads > 0U) ? (j->n_heads / j->kv->n_kv_heads) : 1U;
    float local_scratch[256];
    float *scratch = (j->kv->v_head_dim <= 256U) ? local_scratch : NULL;
    size_t kv_h;

    for (kv_h = start; kv_h < end; kv_h++) {
        uint32_t h0 = (uint32_t)kv_h * group_sz;
        asmie_attn_params_t ap;
        asmie_kv_fill_attn_params(j->kv, j->layer_idx, (uint32_t)kv_h,
                                  j->kv_len, j->ring_head_eff,
                                  j->scale, j->softcap, scratch, &ap);
        attn_apply_sliding_window(&ap, j->sliding_window);

        asmie_fa2_params_t v2;
        asmie_fs_memzero(&v2, sizeof(v2));
        v2.struct_size     = (uint32_t)sizeof(asmie_fa2_params_t);
        v2.n_q_heads       = group_sz;
        v2.q_stride_floats = j->kv->head_dim;
        v2.h2o_scores      = (kv_h == 0U && j->layer_idx == 0U) ? j->h2o_scores : NULL;
        v2.h2o_decay       = j->h2o_decay;

        j->kops_v5->flash_attn_gqa_group_f32(
            j->attn_out + (size_t)h0 * (size_t)j->kv->v_head_dim,
            j->q + (size_t)h0 * (size_t)j->kv->head_dim,
            &ap, &v2);
    }
}

/* DeepSeek MLA Matrix-Absorbed Parallel Head Worker:
 *   1. Absorb W_h^{UK} into query: q_abs = [(W_h^{UK})^T * q_h^C || q_h^R]
 *   2. Run FlashAttention directly over compressed [c_kv || k_R] KV cache (head 0)
 *   3. Project latent attention output once: o_h = W_h^{UV} * o_lat
 */
typedef struct mla_abs_job_s {
    const asmie_kops_t     *kops;
    const asmie_kops_v5_t  *kops_v5;
    const asmie_kv_cache_t *kv;
    const asmie_tensor_t   *wkv_b;
    uint32_t                layer_idx;
    uint32_t                n_heads;
    uint32_t                n_kv_heads_orig;
    uint32_t                qk_nope;
    uint32_t                qk_rope;
    uint32_t                kv_rank;
    uint32_t                v_head_dim;
    uint32_t                kv_len;
    uint32_t                ring_head_eff;
    uint32_t                sliding_window;
    uint64_t                tq_seed;
    int                     use_tq;
    float                   scale;
    float                   softcap;
    const float            *q;
    float                  *attn_out;
} mla_abs_job_t;

static void mla_absorbed_head_worker(uint32_t tid, uint32_t n_threads,
                                     size_t start, size_t end, void *user_ctx) {
    ASMIE_UNUSED(tid);
    ASMIE_UNUSED(n_threads);
    const mla_abs_job_t *j = (const mla_abs_job_t *)user_ctx;
    uint32_t qk_hd    = j->qk_nope + j->qk_rope;
    uint32_t kv_rank  = j->kv_rank;
    uint32_t v_hd     = j->v_head_dim;
    size_t   row_b    = (j->wkv_b->nb[1] > 0U)
                            ? j->wkv_b->nb[1]
                            : asmie_dtype_row_bytes(j->wkv_b->dtype, (size_t)kv_rank);
    const uint8_t *wbase = (const uint8_t *)j->wkv_b->data;
    int is_f32 = (j->wkv_b->dtype == ASMIE_DTYPE_F32);
    float q_abs[1024];
    float o_lat[1024];
    float w_row[1024];
    float local_scratch[1056];
    size_t h;

    for (h = start; h < end; h++) {
        uint32_t kv_h = (uint32_t)((h * (size_t)j->n_kv_heads_orig) / (size_t)j->n_heads);
        size_t   row0 = (size_t)kv_h * (size_t)(j->qk_nope + v_hd);
        const float *qh = j->q + h * (size_t)qk_hd;
        float       *oh = j->attn_out + h * (size_t)v_hd;
        uint32_t r;

        /* 1. q_abs[0..kv_rank-1] = (W_h^{UK})^T * q_h^C */
        asmie_fs_memzero(q_abs, (size_t)kv_rank * sizeof(float));
        for (r = 0U; r < j->qk_nope; r++) {
            float qr = qh[r];
            if (qr == 0.0f) continue;
            const uint8_t *rp = wbase + (row0 + (size_t)r) * row_b;
            if (is_f32) {
                j->kops->vec_fma_scale_f32(q_abs, (const float *)(const void *)rp,
                                           (size_t)kv_rank, qr);
            } else {
                dequant_row_any(j->kops, j->wkv_b->dtype, w_row, rp, (size_t)kv_rank);
                j->kops->vec_fma_scale_f32(q_abs, w_row, (size_t)kv_rank, qr);
            }
        }
        if (j->qk_rope > 0U) {
            asmie_fs_memcpy(q_abs + kv_rank, qh + j->qk_nope,
                            (size_t)j->qk_rope * sizeof(float));
        }

        /* 2. Attention directly over compressed latent [c_kv || k_R] (kv_head=0) */
        if (j->use_tq) {
            asmie_kv_attn_head_tq(j->kv, j->layer_idx, 0U,
                                  j->kv_len, j->ring_head_eff,
                                  j->sliding_window, j->tq_seed,
                                  j->scale, j->softcap, q_abs, o_lat);
        } else {
            asmie_attn_params_t ap;
            asmie_kv_fill_attn_params(j->kv, j->layer_idx, 0U,
                                      j->kv_len, j->ring_head_eff,
                                      j->scale, j->softcap, local_scratch, &ap);
            attn_apply_sliding_window(&ap, j->sliding_window);
            dispatch_flash_attn_head_v5(j->kops, j->kops_v5, o_lat, q_abs, &ap);
        }

        /* 3. Project latent output o_h = W_h^{UV} * o_lat */
        const uint8_t *uv_base = wbase + (row0 + (size_t)j->qk_nope) * row_b;
        if (is_f32) {
            j->kops->gemv_f32(oh, (const float *)(const void *)uv_base,
                              o_lat, (size_t)v_hd, (size_t)kv_rank);
        } else {
            for (r = 0U; r < v_hd; r++) {
                float acc = 0.0f;
                dequant_row_any(j->kops, j->wkv_b->dtype, w_row,
                                uv_base + (size_t)r * row_b, (size_t)kv_rank);
                j->kops->vec_dot_f32(&acc, w_row, o_lat, (size_t)kv_rank);
                oh[r] = acc;
            }
        }
    }
}
#endif

static void attn_head_worker(uint32_t tid, uint32_t n_threads,
                             size_t start, size_t end, void *user_ctx) {
    ASMIE_UNUSED(tid);
    const attn_job_t *j = (const attn_job_t *)user_ctx;
    size_t h;
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(n_threads);
    float *scratch = j->single_scratch;
#else
    float  local_scratch[256];
    float *scratch = (n_threads <= 1U && j->single_scratch)
                         ? j->single_scratch
                         : ((j->kv->v_head_dim <= 256U) ? local_scratch : NULL);
#endif

    for (h = start; h < end; h++) {
        uint32_t kv_h = (uint32_t)((h * (size_t)j->kv->n_kv_heads) / (size_t)j->n_heads);
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (j->use_tq) {
            asmie_kv_attn_head_tq(j->kv, j->layer_idx, kv_h,
                                  j->kv_len, j->ring_head_eff,
                                  j->sliding_window, j->tq_seed,
                                  j->scale, j->softcap,
                                  j->q + h * (size_t)j->kv->head_dim,
                                  j->attn_out + h * (size_t)j->kv->v_head_dim);
            continue;
        }
#endif
        asmie_attn_params_t ap;
        asmie_kv_fill_attn_params(j->kv, j->layer_idx, kv_h,
                                  j->kv_len, j->ring_head_eff,
                                  j->scale, j->softcap, scratch, &ap);
#if !ASMIE_ARCH_ARM_CORTEX_M
        attn_apply_sliding_window(&ap, j->sliding_window);
        dispatch_flash_attn_head_v5(j->kops, j->kops_v5,
                                    j->attn_out + h * (size_t)j->kv->v_head_dim,
                                    j->q + h * (size_t)j->kv->head_dim,
                                    &ap);
#else
        j->kops->flash_attn_head_f32(
            j->attn_out + h * (size_t)j->kv->v_head_dim,
            j->q + h * (size_t)j->kv->head_dim,
            &ap);
#endif
    }
}

/* ============================================================================
 * 8. FFN / MoE / SSM Sub-Layer Execution Helpers
 * ============================================================================ */

static asmie_status_t run_dense_ffn(asmie_ctx_t *ctx,
                                    const asmie_ctx_layout_t *lay,
                                    const asmie_tensor_t *w_gate,
                                    const asmie_tensor_t *w_up,
                                    const asmie_tensor_t *w_down,
                                    const asmie_tensor_t *b_gate,
                                    const asmie_tensor_t *b_up,
                                    const asmie_tensor_t *b_down,
                                    const asmie_tensor_t *sub_norm_w,
                                    act_state_t *as_in,
                                    float *out_vec,
                                    uint32_t ffn_dim,
                                    uint32_t hidden_size
#if !ASMIE_ARCH_ARM_CORTEX_M
                                    , const asmie_lora_layer_t *ll
#endif
                                    ) {
    const asmie_model_config_t *cfg = &ctx->model->cfg;
    float *ffn_h = (float *)lay_ptr(lay, LBUF_FFN_GATE);
    asmie_status_t st;
#if !ASMIE_ARCH_ARM_CORTEX_M
    const asmie_lora_t *lora = (const asmie_lora_t *)ctx->attached_lora;
    int lora_ffn_ok = (ll != NULL && lora != NULL &&
                       ffn_dim == lora->ffn_dim &&
                       hidden_size == lora->hidden_size) ? 1 : 0;
    int has_gate_lora = (lora_ffn_ok && ll->w_gate_a && ll->w_gate_b) ? 1 : 0;
    int has_up_lora   = (lora_ffn_ok && ll->w_up_a   && ll->w_up_b)   ? 1 : 0;
    int has_down_lora = (lora_ffn_ok && ll->w_down_a && ll->w_down_b) ? 1 : 0;
#endif

    if (asmie_tensor_is_valid(w_gate)) {
        /* Try Fused Gate+Up SwiGLU fast path! */
#if !ASMIE_ARCH_ARM_CORTEX_M
        const asmie_kops_v5_t *v5_ffn = (lay && lay->v5_ext) ? &lay->v5_ext->kops_v5 : NULL;
        int can_fuse_q4k = (w_gate->dtype == ASMIE_DTYPE_Q4_K &&
                            w_up->dtype == ASMIE_DTYPE_Q4_K &&
                            w_gate->data && w_up->data &&
                            (w_gate->flags & ASMIE_TENSOR_FLAG_TRANSPOSED) == 0U &&
                            (w_up->flags & ASMIE_TENSOR_FLAG_TRANSPOSED) == 0U &&
                            (hidden_size % ASMIE_QK_K) == 0U &&
                            v5_ffn != NULL && v5_ffn->fused_gate_up_swiglu_q4_k != NULL);
        int skip_fused_for_repack = (lay && lay->n_repack_entries > 0U) ? 1 : 0;
#endif
        if (ctx->params.enable_fused_ops != 0U &&
#if !ASMIE_ARCH_ARM_CORTEX_M
            !has_gate_lora && !has_up_lora &&
            !skip_fused_for_repack &&
#endif
            cfg->act_type == ASMIE_ACT_SWIGLU &&
            !asmie_tensor_is_valid(b_gate) &&
            !asmie_tensor_is_valid(b_up) &&
            (tensor_supports_fused_swiglu(w_gate, w_up)
#if !ASMIE_ARCH_ARM_CORTEX_M
             || can_fuse_q4k
#endif
             )) {

            int lut_tiled = tensor_is_lut_tiled(w_gate);
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (can_fuse_q4k) {
                act_ensure_q8_k(&ctx->kops, as_in, (size_t)hidden_size);
            } else
#endif
            if (dtype_uses_q8_0_act(w_gate->dtype, (size_t)hidden_size)) {
                act_ensure_q8_0(&ctx->kops, as_in, (size_t)hidden_size);
            } else if (lut_tiled) {
                act_ensure_tq_lut(&ctx->kops, as_in, (size_t)hidden_size);
            }

            fused_swiglu_job_t fj;
            fj.kops        = &ctx->kops;
            fj.dtype       = w_gate->dtype;
            fj.lut_tiled   = lut_tiled;
            fj.out         = ffn_h;
            fj.wg_base     = (const uint8_t *)w_gate->data;
            fj.wu_base     = (const uint8_t *)w_up->data;
            fj.row_bytes   = (w_gate->nb[1] > 0U)
                                 ? w_gate->nb[1]
                                 : asmie_dtype_row_bytes(w_gate->dtype, (size_t)hidden_size);
            fj.strip_bytes = (((size_t)hidden_size + ASMIE_QK_TQ1_58 - 1U) / ASMIE_QK_TQ1_58) *
                             sizeof(asmie_tile_tq1_58_t);
            fj.x_f32       = as_in->x_f32;
            fj.x_q         = as_in->q_buf;
            fj.m_total     = (size_t)ffn_dim;
            fj.k           = (size_t)hidden_size;
#if !ASMIE_ARCH_ARM_CORTEX_M
            fj.kops_v5     = v5_ffn;
#endif

            if (lut_tiled) {
                size_t n_strips = ((size_t)ffn_dim + ASMIE_TILE_M_TQ1_58 - 1U) / ASMIE_TILE_M_TQ1_58;
#if !ASMIE_NO_THREADS
                if (ctx->tp && n_strips >= 4U) {
                    asmie_parallel_for(ctx->tp, n_strips, 1U, fused_swiglu_worker, &fj);
                } else
#endif
                {
                    fused_swiglu_worker(0U, 1U, 0U, n_strips, &fj);
                }
            } else {
#if !ASMIE_NO_THREADS
                if (ctx->tp && ffn_dim >= 64U) {
                    asmie_parallel_for(ctx->tp, (size_t)ffn_dim, 32U, fused_swiglu_worker, &fj);
                } else
#endif
                {
                    fused_swiglu_worker(0U, 1U, 0U, (size_t)ffn_dim, &fj);
                }
            }
        } else {
            /* Unfused gated FFN path (SwiGLU with bias, GeGLU, Q4_K/Q6_K, ReLU2, mixed dtypes) */
            float *ffn_up = (float *)lay_ptr(lay, LBUF_FFN_UP);
            if (!ffn_up) {
                return ASMIE_ERR_STATE;
            }
            int did_fused_gu = 0;
#if !ASMIE_ARCH_ARM_CORTEX_M && !ASMIE_NO_THREADS
            {
                float *ys[2];
                const asmie_tensor_t *ws[2];
                const asmie_tensor_t *bs[2];
                size_t ms[2];
                ys[0] = ffn_h;  ys[1] = ffn_up;
                ws[0] = w_gate; ws[1] = w_up;
                bs[0] = b_gate; bs[1] = b_up;
                ms[0] = (size_t)ffn_dim; ms[1] = (size_t)ffn_dim;
                did_fused_gu = try_dispatch_fused_multi_matvec(
                    ctx, 2U, ys, ws, bs, ms, as_in, (size_t)hidden_size);
            }
#endif
            if (!did_fused_gu) {
                st = dispatch_matvec(ctx, ffn_h, w_gate, as_in, (size_t)ffn_dim, (size_t)hidden_size);
                if (st != ASMIE_OK) return st;
                add_bias_if_valid(ctx, ffn_h, b_gate, (size_t)ffn_dim);

                st = dispatch_matvec(ctx, ffn_up, w_up, as_in, (size_t)ffn_dim, (size_t)hidden_size);
                if (st != ASMIE_OK) return st;
                add_bias_if_valid(ctx, ffn_up, b_up, (size_t)ffn_dim);
            }
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (has_gate_lora) {
                lora_apply_delta(ctx, ffn_h, as_in->x_f32,
                                 ll->w_gate_a, ll->w_gate_b, ffn_dim, hidden_size);
            }
            if (has_up_lora) {
                lora_apply_delta(ctx, ffn_up, as_in->x_f32,
                                 ll->w_up_a, ll->w_up_b, ffn_dim, hidden_size);
            }
#endif

#if ASMIE_ARCH_ARM_CORTEX_M
            ctx->kops.swiglu_f32(ffn_h, ffn_h, ffn_up, (size_t)ffn_dim);
#else
            if (cfg->act_type == ASMIE_ACT_SWIGLU || cfg->act_type == ASMIE_ACT_SILU) {
                ctx->kops.swiglu_f32(ffn_h, ffn_h, ffn_up, (size_t)ffn_dim);
            } else if (cfg->act_type == ASMIE_ACT_GEGLU || cfg->act_type == ASMIE_ACT_GELU) {
                ctx->kops.geglu_f32(ffn_h, ffn_h, ffn_up, (size_t)ffn_dim);
            } else {
                /* ReLU^2 gated (BitNet b1.58 2B4T) */
                uint32_t i;
                ctx->kops.relu2_f32(ffn_h, ffn_h, (size_t)ffn_dim);
                for (i = 0U; i < ffn_dim; i++) {
                    ffn_h[i] *= ffn_up[i];
                }
            }
#endif
        }
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    else {
        /* Non-gated FFN (GPT-2 / standard MLP: up -> activation -> down) */
        st = dispatch_matvec(ctx, ffn_h, w_up, as_in, (size_t)ffn_dim, (size_t)hidden_size);
        if (st != ASMIE_OK) return st;
        add_bias_if_valid(ctx, ffn_h, b_up, (size_t)ffn_dim);
        if (has_up_lora) {
            lora_apply_delta(ctx, ffn_h, as_in->x_f32,
                             ll->w_up_a, ll->w_up_b, ffn_dim, hidden_size);
        }

        if (cfg->act_type == ASMIE_ACT_GELU || cfg->act_type == ASMIE_ACT_GEGLU) {
            ctx->kops.gelu_f32(ffn_h, ffn_h, (size_t)ffn_dim);
        } else if (cfg->act_type == ASMIE_ACT_RELU2) {
            ctx->kops.relu2_f32(ffn_h, ffn_h, (size_t)ffn_dim);
        } else {
            ctx->kops.silu_f32(ffn_h, ffn_h, (size_t)ffn_dim);
        }
    }
#endif

    /* Optional BitNet SubLN before W_down */
    act_state_t as_down;
    as_down.x_f32      = ffn_h;
    as_down.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
    as_down.has_q8_0   = 0;
    as_down.has_q8_k   = 0;
    as_down.has_tq_lut = 0;

    if (asmie_tensor_is_valid(sub_norm_w)) {
        if (ctx->params.enable_fused_ops != 0U &&
#if !ASMIE_ARCH_ARM_CORTEX_M
            !has_down_lora &&
#endif
            dtype_uses_q8_0_act(w_down->dtype, (size_t)ffn_dim) &&
            sub_norm_w->dtype == ASMIE_DTYPE_F32 &&
            sub_norm_w->data &&
            (ffn_dim % 32U) == 0U &&
            cfg->norm_type != ASMIE_NORM_RMS_GEMMA) {
            ctx->kops.rmsnorm_quant_q8_0(as_down.q_buf, ffn_h,
                                         (const float *)sub_norm_w->data,
                                         (size_t)ffn_dim, lay->norm_eps);
            as_down.has_q8_0 = 1;
        } else {
            asmie_norm_type_t sn_type = (cfg->norm_type == ASMIE_NORM_RMS_GEMMA)
                                            ? ASMIE_NORM_RMS_GEMMA
                                            : ASMIE_NORM_RMS;
            apply_norm_f32(ctx, lay, ffn_h, ffn_h, sub_norm_w, NULL,
                           (size_t)ffn_dim, sn_type, lay->norm_eps);
        }
    }

    st = dispatch_matvec(ctx, out_vec, w_down, &as_down, (size_t)hidden_size, (size_t)ffn_dim);
    if (st != ASMIE_OK) return st;
    add_bias_if_valid(ctx, out_vec, b_down, (size_t)hidden_size);
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (has_down_lora) {
        lora_apply_delta(ctx, out_vec, ffn_h,
                         ll->w_down_a, ll->w_down_b, hidden_size, ffn_dim);
    }
#endif
    return ASMIE_OK;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
static asmie_status_t run_ssm_layer(asmie_ctx_t *ctx,
                                    const asmie_ctx_layout_t *lay,
                                    const asmie_layer_weights_t *lw,
                                    uint32_t layer_idx,
                                    float *x) {
    const asmie_model_config_t *cfg = &ctx->model->cfg;
    uint32_t H       = cfg->hidden_size;
    uint32_t expand  = (cfg->ssm_expand > 0U) ? cfg->ssm_expand : 2U;
    uint32_t d_inner = H * expand;
    uint32_t d_state = (cfg->ssm_d_state > 0U) ? cfg->ssm_d_state : 16U;
    uint32_t d_conv  = (cfg->ssm_d_conv > 0U) ? cfg->ssm_d_conv : 4U;
    uint32_t dt_rank = (cfg->ssm_dt_rank > 0U) ? cfg->ssm_dt_rank : 1U;

    float *xb   = (float *)lay_ptr(lay, LBUF_XB);
    float *work = (float *)lay_ptr(lay, LBUF_SSM_WORK);
    if (!work) {
        return ASMIE_ERR_STATE;
    }

    /* Pre-SSM norm */
    apply_norm_f32(ctx, lay, xb, x, &lw->attn_norm_w, &lw->attn_norm_b,
                   (size_t)H, cfg->norm_type, lay->norm_eps);

    float *x_branch = work;
    float *z_gate   = x_branch + d_inner;
    float *dt_vec   = z_gate   + d_inner;
    float *y_ssm    = dt_vec   + d_inner;
    float *x_dbc    = y_ssm    + d_inner; /* dt_rank + 2*d_state */
    float *a_mat    = x_dbc    + dt_rank + 2U * d_state;

    act_state_t as;
    as.x_f32      = xb;
    as.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
    as.has_q8_0   = 0;
    as.has_q8_k   = 0;
    as.has_tq_lut = 0;

    asmie_status_t st;
    if (asmie_tensor_is_valid(&lw->ssm_in_proj)) {
        st = dispatch_matvec(ctx, x_branch, &lw->ssm_in_proj, &as,
                             (size_t)(2U * d_inner), (size_t)H);
        if (st != ASMIE_OK) return st;
    } else {
        uint32_t i;
        for (i = 0U; i < d_inner; i++) {
            x_branch[i] = xb[i % H];
            z_gate[i]   = 1.0f;
        }
    }

    /* Causal depthwise 1D convolution over per-layer conv_state */
    if (ctx->kv.ssm_conv_state && d_conv > 0U) {
        float *cstate = ctx->kv.ssm_conv_state +
                        (size_t)layer_idx * (size_t)d_inner * (size_t)d_conv;
        const float *cw = (asmie_tensor_is_valid(&lw->ssm_conv1d_w) &&
                           lw->ssm_conv1d_w.dtype == ASMIE_DTYPE_F32)
                              ? (const float *)lw->ssm_conv1d_w.data
                              : NULL;
        const float *cb = (asmie_tensor_is_valid(&lw->ssm_conv1d_b) &&
                           lw->ssm_conv1d_b.dtype == ASMIE_DTYPE_F32)
                              ? (const float *)lw->ssm_conv1d_b.data
                              : NULL;
        uint32_t d, k;
        for (d = 0U; d < d_inner; d++) {
            float *cs = cstate + (size_t)d * (size_t)d_conv;
            for (k = 0U; k + 1U < d_conv; k++) {
                cs[k] = cs[k + 1U];
            }
            cs[d_conv - 1U] = x_branch[d];

            if (cw) {
                float acc = cb ? cb[d] : 0.0f;
                const float *w_d = cw + (size_t)d * (size_t)d_conv;
                for (k = 0U; k < d_conv; k++) {
                    acc += cs[k] * w_d[k];
                }
                x_branch[d] = acc;
            }
        }
    }

    ctx->kops.silu_f32(x_branch, x_branch, (size_t)d_inner);

    /* Selective B, C, dt projections */
    float *dt_raw = x_dbc;
    float *b_vec  = x_dbc + dt_rank;
    float *c_vec  = b_vec + d_state;

    if (asmie_tensor_is_valid(&lw->ssm_x_proj)) {
        act_state_t as_x;
        as_x.x_f32      = x_branch;
        as_x.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
        as_x.has_q8_0   = 0;
        as_x.has_q8_k   = 0;
        as_x.has_tq_lut = 0;
        st = dispatch_matvec(ctx, x_dbc, &lw->ssm_x_proj, &as_x,
                             (size_t)(dt_rank + 2U * d_state), (size_t)d_inner);
        if (st != ASMIE_OK) return st;
    } else {
        asmie_fs_memzero(x_dbc, (size_t)(dt_rank + 2U * d_state) * sizeof(float));
    }

    if (asmie_tensor_is_valid(&lw->ssm_dt_proj_w)) {
        act_state_t as_dt;
        as_dt.x_f32      = dt_raw;
        as_dt.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
        as_dt.has_q8_0   = 0;
        as_dt.has_q8_k   = 0;
        as_dt.has_tq_lut = 0;
        st = dispatch_matvec(ctx, dt_vec, &lw->ssm_dt_proj_w, &as_dt,
                             (size_t)d_inner, (size_t)dt_rank);
        if (st != ASMIE_OK) return st;
        add_bias_if_valid(ctx, dt_vec, &lw->ssm_dt_proj_b, (size_t)d_inner);
    } else {
        uint32_t i;
        for (i = 0U; i < d_inner; i++) dt_vec[i] = 0.0f;
    }

    /* Softplus on dt: log(1 + exp(v)) */
    {
        uint32_t i;
        for (i = 0U; i < d_inner; i++) {
            float v = dt_vec[i];
            if (v < 20.0f) {
                dt_vec[i] = asmie_fs_logf(1.0f + asmie_fs_expf(v));
            }
        }
    }

    /* Continuous decay A = -exp(A_log) */
    {
        size_t a_elems = (size_t)d_inner * (size_t)d_state;
        size_t i;
        if (asmie_tensor_is_valid(&lw->ssm_a_log) && lw->ssm_a_log.data) {
            dequant_row_any(&ctx->kops, lw->ssm_a_log.dtype, a_mat, lw->ssm_a_log.data, a_elems);
            for (i = 0U; i < a_elems; i++) {
                a_mat[i] = -asmie_fs_expf(a_mat[i]);
            }
        } else if (asmie_tensor_is_valid(&lw->ssm_a_log) &&
                   (lw->ssm_a_log.flags & ASMIE_TENSOR_FLAG_STREAM) != 0U &&
                   ctx->model->io.read_at && ctx->stream_staging &&
                   lw->ssm_a_log.io_bytes <= ctx->stream_staging_bytes) {
            int64_t got = ctx->model->io.read_at(ctx->model->io.ctx, lw->ssm_a_log.io_offset,
                                                 ctx->stream_staging, (size_t)lw->ssm_a_log.io_bytes);
            if (got != (int64_t)lw->ssm_a_log.io_bytes) return ASMIE_ERR_IO;
            ctx->perf.bytes_streamed += lw->ssm_a_log.io_bytes;
            dequant_row_any(&ctx->kops, lw->ssm_a_log.dtype, a_mat, ctx->stream_staging, a_elems);
            for (i = 0U; i < a_elems; i++) {
                a_mat[i] = -asmie_fs_expf(a_mat[i]);
            }
        } else {
            for (i = 0U; i < a_elems; i++) {
                a_mat[i] = -1.0f;
            }
        }
    }

    const float *d_skip_ptr = NULL;
    if (asmie_tensor_is_valid(&lw->ssm_d_skip)) {
        if (lw->ssm_d_skip.dtype == ASMIE_DTYPE_F32 && lw->ssm_d_skip.data) {
            d_skip_ptr = (const float *)lw->ssm_d_skip.data;
        } else if ((lw->ssm_d_skip.flags & ASMIE_TENSOR_FLAG_STREAM) != 0U &&
                   lw->ssm_d_skip.dtype == ASMIE_DTYPE_F32 &&
                   ctx->model->io.read_at && ctx->stream_staging &&
                   lw->ssm_d_skip.io_bytes <= ctx->stream_staging_bytes) {
            int64_t got = ctx->model->io.read_at(ctx->model->io.ctx, lw->ssm_d_skip.io_offset,
                                                 ctx->stream_staging, (size_t)lw->ssm_d_skip.io_bytes);
            if (got == (int64_t)lw->ssm_d_skip.io_bytes) {
                ctx->perf.bytes_streamed += lw->ssm_d_skip.io_bytes;
                d_skip_ptr = (const float *)ctx->stream_staging;
            }
        }
    }

    asmie_ssm_params_t sp;
    sp.state    = ctx->kv.ssm_h_state + (size_t)layer_idx * (size_t)d_inner * (size_t)d_state;
    sp.x        = x_branch;
    sp.dt       = dt_vec;
    sp.a_param  = a_mat;
    sp.b_param  = b_vec;
    sp.c_param  = c_vec;
    sp.d_skip   = d_skip_ptr;
    sp.d_inner  = d_inner;
    sp.d_state  = d_state;
    sp.mode     = (lw->type == ASMIE_LAYER_RWKV_SSM || cfg->arch == ASMIE_ARCH_RWKV) ? 1U : 0U;
    sp.reserved = 0U;

    ctx->kops.ssm_scan_step_f32(y_ssm, &sp);

    /* Output SiLU gate & projection */
    ctx->kops.silu_f32(z_gate, z_gate, (size_t)d_inner);
    {
        uint32_t i;
        for (i = 0U; i < d_inner; i++) {
            y_ssm[i] *= z_gate[i];
        }
    }

    if (asmie_tensor_is_valid(&lw->ssm_out_proj)) {
        act_state_t as_o;
        as_o.x_f32      = y_ssm;
        as_o.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
        as_o.has_q8_0   = 0;
        as_o.has_q8_k   = 0;
        as_o.has_tq_lut = 0;
        st = dispatch_matvec(ctx, xb, &lw->ssm_out_proj, &as_o, (size_t)H, (size_t)d_inner);
        if (st != ASMIE_OK) return st;
        ctx->kops.vec_add_f32(x, x, xb, (size_t)H);
    }

    return ASMIE_OK;
}

static asmie_status_t run_deltanet_attn(asmie_ctx_t *ctx,
                                        const asmie_ctx_layout_t *lay,
                                        const asmie_layer_weights_t *lw,
                                        uint32_t dn_idx,
                                        act_state_t *as_attn,
                                        const asmie_lora_layer_t *ll,
                                        float *q_vec,
                                        float *k_vec,
                                        float *v_vec,
                                        float *attn_out) {
    const asmie_model_config_t *cfg = &ctx->model->cfg;
    uint32_t H        = cfg->hidden_size;
    uint32_t o_in_dim = lay->n_heads * lay->v_head_dim;
    float   *dn_buf   = (float *)lay_ptr(lay, LBUF_DN_GATE);
    if (!dn_buf || !ctx->deltanet_state) {
        return ASMIE_ERR_STATE;
    }

    float *dn_gate  = dn_buf;
    float *dn_alpha = dn_gate  + o_in_dim;
    float *dn_beta  = dn_alpha + lay->n_heads;
    asmie_status_t st;

    /* 1. Project Q, K, V */
    if (asmie_tensor_is_valid(&lw->wqkv)) {
        uint32_t qkv_tot = lay->q_dim + lay->kv_dim + lay->v_dim;
        float   *qkv_tmp = (float *)lay_ptr(lay, LBUF_QKV_TMP);
        if (!qkv_tmp) return ASMIE_ERR_STATE;
        st = dispatch_matvec(ctx, qkv_tmp, &lw->wqkv, as_attn, (size_t)qkv_tot, (size_t)H);
        if (st != ASMIE_OK) return st;
        add_bias_if_valid(ctx, qkv_tmp, &lw->bqkv, (size_t)qkv_tot);
        asmie_fs_memcpy(q_vec, qkv_tmp, (size_t)lay->q_dim * sizeof(float));
        asmie_fs_memcpy(k_vec, qkv_tmp + lay->q_dim, (size_t)lay->kv_dim * sizeof(float));
        asmie_fs_memcpy(v_vec, qkv_tmp + lay->q_dim + lay->kv_dim, (size_t)lay->v_dim * sizeof(float));
    } else {
        st = dispatch_matvec(ctx, q_vec, &lw->wq, as_attn, (size_t)lay->q_dim, (size_t)H);
        if (st != ASMIE_OK) return st;
        add_bias_if_valid(ctx, q_vec, &lw->bq, (size_t)lay->q_dim);

        st = dispatch_matvec(ctx, k_vec, &lw->wk, as_attn, (size_t)lay->kv_dim, (size_t)H);
        if (st != ASMIE_OK) return st;
        add_bias_if_valid(ctx, k_vec, &lw->bk, (size_t)lay->kv_dim);

        st = dispatch_matvec(ctx, v_vec, &lw->wv, as_attn, (size_t)lay->v_dim, (size_t)H);
        if (st != ASMIE_OK) return st;
        add_bias_if_valid(ctx, v_vec, &lw->bv, (size_t)lay->v_dim);
    }

    if (ll && ctx->attached_lora) {
        const asmie_lora_t *lora = (const asmie_lora_t *)ctx->attached_lora;
        if (ll->wq_a && ll->wq_b && lay->q_dim == lora->hidden_size && H == lora->hidden_size) {
            lora_apply_delta(ctx, q_vec, as_attn->x_f32, ll->wq_a, ll->wq_b, lay->q_dim, H);
        }
        if (ll->wk_a && ll->wk_b && lay->kv_dim == lora->kv_dim && H == lora->hidden_size) {
            lora_apply_delta(ctx, k_vec, as_attn->x_f32, ll->wk_a, ll->wk_b, lay->kv_dim, H);
        }
        if (ll->wv_a && ll->wv_b && lay->v_dim == lora->kv_dim && H == lora->hidden_size) {
            lora_apply_delta(ctx, v_vec, as_attn->x_f32, ll->wv_a, ll->wv_b, lay->v_dim, H);
        }
    }

    /* 2. Per-head QK-Norm & unit-ball K stabilization for contractive DeltaNet recurrence */
    uint32_t h;
    asmie_norm_type_t qk_nt = (cfg->norm_type == ASMIE_NORM_RMS_GEMMA)
                                  ? ASMIE_NORM_RMS_GEMMA
                                  : ASMIE_NORM_RMS;
    if (asmie_tensor_is_valid(&lw->q_norm_w)) {
        for (h = 0U; h < lay->n_heads; h++) {
            float *qh = q_vec + (size_t)h * (size_t)lay->head_dim;
            apply_norm_f32(ctx, lay, qh, qh, &lw->q_norm_w, NULL,
                           (size_t)lay->head_dim, qk_nt, lay->norm_eps);
        }
    } else if ((lw->layer_flags & ASMIE_LAYER_FLAG_QK_NORM) != 0U) {
        for (h = 0U; h < lay->n_heads; h++) {
            apply_head_rmsnorm_unit(q_vec + (size_t)h * (size_t)lay->head_dim,
                                    lay->head_dim, lay->norm_eps);
        }
    }
    if (asmie_tensor_is_valid(&lw->k_norm_w)) {
        for (h = 0U; h < lay->n_kv_heads; h++) {
            float *kh = k_vec + (size_t)h * (size_t)lay->head_dim;
            apply_norm_f32(ctx, lay, kh, kh, &lw->k_norm_w, NULL,
                           (size_t)lay->head_dim, qk_nt, lay->norm_eps);
        }
    } else if ((lw->layer_flags & ASMIE_LAYER_FLAG_QK_NORM) != 0U) {
        for (h = 0U; h < lay->n_kv_heads; h++) {
            apply_head_rmsnorm_unit(k_vec + (size_t)h * (size_t)lay->head_dim,
                                    lay->head_dim, lay->norm_eps);
        }
    }
    for (h = 0U; h < lay->n_kv_heads; h++) {
        float *kh = k_vec + (size_t)h * (size_t)lay->head_dim;
        float ss = 0.0f;
        uint32_t d;
        for (d = 0U; d < lay->head_dim; d++) {
            ss += kh[d] * kh[d];
        }
        if (ss > 1.0f) {
            float inv = asmie_fs_rsqrtf(ss);
            for (d = 0U; d < lay->head_dim; d++) {
                kh[d] *= inv;
            }
        }
    }

    /* 3. Per-head decay alpha, update rate beta, and optional SiLU output gate */
    if (asmie_tensor_is_valid(&lw->dn_a_proj)) {
        st = dispatch_matvec(ctx, dn_alpha, &lw->dn_a_proj, as_attn,
                             (size_t)lay->n_heads, (size_t)H);
        if (st != ASMIE_OK) return st;
        for (h = 0U; h < lay->n_heads; h++) {
            dn_alpha[h] = frontier_sigmoidf(dn_alpha[h]);
        }
    } else {
        for (h = 0U; h < lay->n_heads; h++) {
            dn_alpha[h] = 0.95f;
        }
    }

    if (asmie_tensor_is_valid(&lw->dn_b_proj)) {
        st = dispatch_matvec(ctx, dn_beta, &lw->dn_b_proj, as_attn,
                             (size_t)lay->n_heads, (size_t)H);
        if (st != ASMIE_OK) return st;
        for (h = 0U; h < lay->n_heads; h++) {
            dn_beta[h] = frontier_sigmoidf(dn_beta[h]);
        }
    } else {
        for (h = 0U; h < lay->n_heads; h++) {
            dn_beta[h] = 0.5f;
        }
    }

    int has_dn_gate = asmie_tensor_is_valid(&lw->dn_g_proj) ? 1 : 0;
    if (has_dn_gate) {
        st = dispatch_matvec(ctx, dn_gate, &lw->dn_g_proj, as_attn,
                             (size_t)o_in_dim, (size_t)H);
        if (st != ASMIE_OK) return st;
    }

    /* 4. Linear-time recurrent DeltaNet step per head */
    size_t head_state_sz = (size_t)lay->head_dim * (size_t)lay->v_head_dim;
    size_t layer_off     = (size_t)dn_idx * (size_t)lay->n_heads * head_state_sz;
    if (layer_off + (size_t)lay->n_heads * head_state_sz > (size_t)ctx->deltanet_state_floats) {
        return ASMIE_ERR_BOUNDS;
    }
    float *layer_state = ctx->deltanet_state + layer_off;

    for (h = 0U; h < lay->n_heads; h++) {
        uint32_t kv_h = (uint32_t)(((size_t)h * (size_t)lay->n_kv_heads) / (size_t)lay->n_heads);
        const float *qh = q_vec + (size_t)h * (size_t)lay->head_dim;
        const float *kh = k_vec + (size_t)kv_h * (size_t)lay->head_dim;
        const float *vh = v_vec + (size_t)kv_h * (size_t)lay->v_head_dim;
        const float *gh = has_dn_gate ? (dn_gate + (size_t)h * (size_t)lay->v_head_dim) : NULL;
        float *oh = attn_out + (size_t)h * (size_t)lay->v_head_dim;
        float *sh = layer_state + (size_t)h * head_state_sz;
        st = asmie_deltanet_step_f32(oh, sh, qh, kh, vh, gh,
                                     dn_alpha[h], dn_beta[h],
                                     lay->head_dim, lay->v_head_dim);
        if (st != ASMIE_OK) return st;
    }

    /* 5. Optional DeltaNet output norm (per-head or full) */
    if (asmie_tensor_is_valid(&lw->dn_norm_w)) {
        if (lw->dn_norm_w.ne[0] == lay->v_head_dim) {
            for (h = 0U; h < lay->n_heads; h++) {
                float *oh = attn_out + (size_t)h * (size_t)lay->v_head_dim;
                apply_norm_f32(ctx, lay, oh, oh, &lw->dn_norm_w, NULL,
                               (size_t)lay->v_head_dim, qk_nt, lay->norm_eps);
            }
        } else {
            apply_norm_f32(ctx, lay, attn_out, attn_out, &lw->dn_norm_w, NULL,
                           (size_t)o_in_dim, qk_nt, lay->norm_eps);
        }
    }

    return ASMIE_OK;
}
#endif /* !ASMIE_ARCH_ARM_CORTEX_M */

/* ============================================================================
 * 9. Single-Token Forward Engine (`asmie_forward_token_range` & `asmie_eval_token`)
 * ============================================================================ */

#if ASMIE_ARCH_ARM_CORTEX_M
asmie_status_t asmie_forward_token_range(asmie_ctx_t *ctx,
                                         int32_t token_id,
                                         uint32_t pos,
                                         uint32_t n_layers_limit,
                                         int compute_logits,
                                         float **logits_out)
#else
static asmie_status_t forward_token_internal(asmie_ctx_t *ctx,
                                             int32_t token_id,
                                             const float *ext_emb,
                                             uint32_t pos,
                                             uint32_t n_layers_limit,
                                             int compute_logits,
                                             uint32_t dola_early_layer,
                                             float *dola_early_logits_out,
                                             float **logits_out)
#endif
{
    if (!ctx || !ctx->model) {
        return ASMIE_ERR_INVALID_ARG;
    }
    const asmie_model_t        *model = ctx->model;
    const asmie_model_config_t *cfg   = &model->cfg;
    const asmie_ctx_layout_t   *lay   = ctx_get_layout(ctx);
    if (!lay) {
        return ASMIE_ERR_STATE;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (!ext_emb && (token_id < 0 || (uint32_t)token_id >= cfg->vocab_size)) {
        return ASMIE_ERR_BOUNDS;
    }
#else
    if (token_id < 0 || (uint32_t)token_id >= cfg->vocab_size) {
        return ASMIE_ERR_BOUNDS;
    }
#endif

    uint32_t n_layers = cfg->n_layers;
    if (n_layers_limit < n_layers) {
        n_layers = n_layers_limit;
    }

    uint32_t H = cfg->hidden_size;
    float   *x = (float *)lay_ptr(lay, LBUF_X);
    float   *xb = (float *)lay_ptr(lay, LBUF_XB);
    if (!x || !xb) {
        return ASMIE_ERR_STATE;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    int prof = ctx_prof_enabled(ctx);
    prof_stamp_t ps = prof_begin(prof);
#endif

    /* 1. Token embedding lookup (or external multimodal embedding copy) */
    asmie_status_t st = ASMIE_OK;
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (ext_emb) {
        asmie_fs_memcpy(x, ext_emb, (size_t)H * sizeof(float));
    } else
#endif
    {
        st = embed_lookup_row(ctx, &model->tok_emb, (uint32_t)token_id, x, H);
        if (st != ASMIE_OK) {
            return st;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        if ((cfg->flags & ASMIE_MODEL_FLAG_SCALE_EMB) != 0U) {
            float sc = asmie_fs_sqrtf((float)H);
            uint32_t i;
            for (i = 0U; i < H; i++) {
                x[i] *= sc;
            }
        }
#endif
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (asmie_tensor_is_valid(&model->pos_emb) && model->pos_emb.ne[1] > 0U) {
        uint32_t pos_clamped = (pos < model->pos_emb.ne[1]) ? pos : (model->pos_emb.ne[1] - 1U);
        st = embed_lookup_row(ctx, &model->pos_emb, pos_clamped, xb, H);
        if (st != ASMIE_OK) return st;
        ctx->kops.vec_add_f32(x, x, xb, (size_t)H);
    }
    prof_end(prof, &ctx->op_profile.other, ps);
#endif

    /* Resolve KV slot once for all attention layers */
    uint32_t phys_slot     = 0U;
    uint32_t new_seq_len   = 0U;
    uint32_t new_ring_head = 0U;
    int      uses_kv       = (ctx->kv.k_data != NULL && ctx->kv.v_data != NULL);
    if (uses_kv) {
        st = asmie_kv_resolve_write_slot(&ctx->kv, pos, &phys_slot,
                                         &new_seq_len, &new_ring_head);
        if (st != ASMIE_OK) {
            return st;
        }
    }

    /* Prepare RoPE cos/sin row pointer for this position.
     * On Cortex-M, leave NULL so ctx->kops.rope_f32 uses portable_math.o on-the-fly
     * without duplicating logf/expf/sincosf inside forward.o! */
    const float *rope_cos_row = NULL;
    const float *rope_sin_row = NULL;
#if !ASMIE_ARCH_ARM_CORTEX_M
    float cs_buf_base = 0.0f;
    if (cfg->rope_mode != ASMIE_ROPE_NONE && lay->rot_dim >= 2U) {
        uint32_t half = lay->rot_dim / 2U;
        if (ctx->rope_cos && ctx->rope_sin && pos < lay->rope_table_len) {
            rope_cos_row = ctx->rope_cos + (size_t)pos * (size_t)half;
            rope_sin_row = ctx->rope_sin + (size_t)pos * (size_t)half;
        } else {
            float *cs_buf = (float *)lay_ptr(lay, LBUF_ROPE_CS);
            if (cs_buf) {
                ctx_compute_rope_row(cs_buf, cs_buf + half, pos, lay->rot_dim,
                                     lay->rope_freq_base, lay->rope_freq_scale);
                rope_cos_row = cs_buf;
                rope_sin_row = cs_buf + half;
                cs_buf_base  = lay->rope_freq_base;
            }
        }
    }
    const asmie_lora_t *attached_lora = (const asmie_lora_t *)ctx->attached_lora;
    int use_tq = ((ctx->params.flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U) ? 1 : 0;
    uint32_t dn_idx = 0U;
#endif

    /* 2. Execute Transformer / MoE / MLA / SSM / Gated DeltaNet layers */
    uint32_t l;
    for (l = 0U; l < n_layers; l++) {
        const asmie_layer_weights_t *lw = &model->layers[l];

#if !ASMIE_ARCH_ARM_CORTEX_M
        const asmie_lora_layer_t *ll =
            (attached_lora && attached_lora->layers && l < attached_lora->n_layers)
                ? &attached_lora->layers[l]
                : NULL;
        int is_deltanet = (lw->type == ASMIE_LAYER_GATED_DELTANET) ? 1 : 0;
        int has_wo_gate = asmie_tensor_is_valid(&lw->wo_gate) ? 1 : 0;

        /* Advise OS page cache for out-of-core layer streaming */
        if (model->io.advise && lw->io_layer_bytes > 0U) {
            (void)model->io.advise(model->io.ctx, lw->io_layer_offset,
                                   (size_t)lw->io_layer_bytes, ASMIE_IO_ADVICE_WILLNEED);
        }

        /* Mamba / RWKV SSM layer branch */
        if (lw->type == ASMIE_LAYER_MAMBA_SSM || lw->type == ASMIE_LAYER_RWKV_SSM ||
            cfg->arch == ASMIE_ARCH_MAMBA || cfg->arch == ASMIE_ARCH_RWKV) {
            ps = prof_begin(prof);
            st = run_ssm_layer(ctx, lay, lw, l, x);
            prof_end(prof, &ctx->op_profile.other, ps);
            if (st != ASMIE_OK) return st;
            continue;
        }
#endif

        /* ---- 2A. Attention / Gated DeltaNet Sub-Layer ---- */
        act_state_t as_attn;
        as_attn.x_f32      = xb;
        as_attn.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
        as_attn.has_q8_0   = 0;
        as_attn.has_q8_k   = 0;
        as_attn.has_tq_lut = 0;

        /* Check if fused rmsnorm_quant_q8_0 can eliminate materializing xb! */
        int can_fuse_attn_norm =
            (ctx->params.enable_fused_ops != 0U) &&
#if !ASMIE_ARCH_ARM_CORTEX_M
            !lay->has_mla &&
            !is_deltanet &&
            !has_wo_gate &&
            (ll == NULL) &&
#endif
            (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
            asmie_tensor_is_valid(&lw->attn_norm_w) &&
            lw->attn_norm_w.dtype == ASMIE_DTYPE_F32 &&
            lw->attn_norm_w.data != NULL &&
            (H % 32U) == 0U;

        if (can_fuse_attn_norm) {
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (asmie_tensor_is_valid(&lw->wqkv)) {
                can_fuse_attn_norm = dtype_uses_q8_0_act(lw->wqkv.dtype, (size_t)H);
            } else
#endif
            {
                can_fuse_attn_norm = dtype_uses_q8_0_act(lw->wq.dtype, (size_t)H) &&
                                     dtype_uses_q8_0_act(lw->wk.dtype, (size_t)H) &&
                                     dtype_uses_q8_0_act(lw->wv.dtype, (size_t)H);
            }
        }

#if !ASMIE_ARCH_ARM_CORTEX_M
        const asmie_kops_v5_t *v5_tok = lay->v5_ext ? &lay->v5_ext->kops_v5 : NULL;
        int can_fuse_attn_q8k = 0;
        if (!can_fuse_attn_norm &&
            ctx->params.enable_fused_ops != 0U &&
            v5_tok && v5_tok->rmsnorm_quant_q8_k &&
            !lay->has_mla && !is_deltanet && !has_wo_gate && (ll == NULL) &&
            (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
            asmie_tensor_is_valid(&lw->attn_norm_w) &&
            lw->attn_norm_w.dtype == ASMIE_DTYPE_F32 &&
            lw->attn_norm_w.data != NULL &&
            (H % ASMIE_QK_K) == 0U) {
            if (asmie_tensor_is_valid(&lw->wqkv)) {
                can_fuse_attn_q8k = dtype_uses_q8_k_act(lw->wqkv.dtype, (size_t)H);
            } else {
                can_fuse_attn_q8k = dtype_uses_q8_k_act(lw->wq.dtype, (size_t)H) &&
                                    dtype_uses_q8_k_act(lw->wk.dtype, (size_t)H) &&
                                    dtype_uses_q8_k_act(lw->wv.dtype, (size_t)H);
            }
        }
        ps = prof_begin(prof);
#endif
        if (can_fuse_attn_norm) {
            ctx->kops.rmsnorm_quant_q8_0(as_attn.q_buf, x,
                                         (const float *)lw->attn_norm_w.data,
                                         (size_t)H, lay->norm_eps);
            as_attn.has_q8_0 = 1;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        else if (can_fuse_attn_q8k) {
            v5_tok->rmsnorm_quant_q8_k(as_attn.q_buf, x,
                                       (const float *)lw->attn_norm_w.data,
                                       (size_t)H, lay->norm_eps);
            as_attn.has_q8_k = 1;
        }
#endif
        else {
            apply_norm_f32(ctx, lay, xb, x, &lw->attn_norm_w, &lw->attn_norm_b,
                           (size_t)H, cfg->norm_type, lay->norm_eps);
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        prof_end(prof, &ctx->op_profile.norm, ps);
#endif

        float *q_vec    = (float *)lay_ptr(lay, LBUF_Q);
        float *k_vec    = (float *)lay_ptr(lay, LBUF_K);
        float *v_vec    = (float *)lay_ptr(lay, LBUF_V);
#if !ASMIE_ARCH_ARM_CORTEX_M
        float *attn_out = (float *)lay_ptr(lay, LBUF_ATTN_OUT);
        uint32_t o_in_dim = lay->n_heads * lay->v_head_dim;

        if (is_deltanet) {
            ps = prof_begin(prof);
            st = run_deltanet_attn(ctx, lay, lw, dn_idx, &as_attn, ll,
                                   q_vec, k_vec, v_vec, attn_out);
            dn_idx++;
            if (st != ASMIE_OK) return st;
        } else {
#endif
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (lay->has_mla && asmie_tensor_is_valid(&lw->wkv_a) &&
            asmie_tensor_is_valid(&lw->wkv_b)) {
            ps = prof_begin(prof);
            /* DeepSeek-V2/V3 Multi-Head Latent Attention (MLA) */
            uint32_t qk_nope = cfg->qk_nope_head_dim;
            uint32_t qk_rope = cfg->qk_rope_head_dim;
            if (qk_nope == 0U && qk_rope == 0U) {
                qk_nope = lay->head_dim;
            }
            uint32_t qk_hd   = qk_nope + qk_rope;
            uint32_t kv_rank = cfg->kv_lora_rank;
            int      has_ql  = (cfg->q_lora_rank > 0U &&
                                asmie_tensor_is_valid(&lw->wq_a) &&
                                asmie_tensor_is_valid(&lw->wq_b));

            /*
             * Run BOTH input-side projections (wq_a/wq AND wkv_a) FIRST while
             * `as_attn` (xb + LBUF_ACT_QUANT) is untouched, before wq_b/wkv_b
             * reuse LBUF_ACT_QUANT for latent activations!
             */
            float *q_lat  = has_ql ? (float *)lay_ptr(lay, LBUF_MLA_Q_LAT) : NULL;
            float *kv_lat = (float *)lay_ptr(lay, LBUF_MLA_KV_LAT);

            if (has_ql) {
                if (!q_lat) return ASMIE_ERR_STATE;
                st = dispatch_matvec(ctx, q_lat, &lw->wq_a, &as_attn,
                                     (size_t)cfg->q_lora_rank, (size_t)H);
                if (st != ASMIE_OK) return st;
            } else {
                st = dispatch_matvec(ctx, q_vec, &lw->wq, &as_attn,
                                     (size_t)lay->q_dim, (size_t)H);
                if (st != ASMIE_OK) return st;
            }

            if (!kv_lat) return ASMIE_ERR_STATE;
            st = dispatch_matvec(ctx, kv_lat, &lw->wkv_a, &as_attn,
                                 (size_t)(kv_rank + qk_rope), (size_t)H);
            if (st != ASMIE_OK) return st;

            if (has_ql) {
                apply_norm_f32(ctx, lay, q_lat, q_lat, &lw->q_a_norm, NULL,
                               (size_t)cfg->q_lora_rank, ASMIE_NORM_RMS, lay->norm_eps);
                act_state_t as_ql;
                as_ql.x_f32 = q_lat; as_ql.q_buf = lay_ptr(lay, LBUF_ACT_QUANT);
                as_ql.has_q8_0 = 0; as_ql.has_q8_k = 0; as_ql.has_tq_lut = 0;
                st = dispatch_matvec(ctx, q_vec, &lw->wq_b, &as_ql,
                                     (size_t)lay->q_dim, (size_t)cfg->q_lora_rank);
                if (st != ASMIE_OK) return st;
            }

            float *c_kv   = kv_lat;
            float *k_rope = kv_lat + kv_rank;
            apply_norm_f32(ctx, lay, c_kv, c_kv, &lw->kv_a_norm, NULL,
                           (size_t)kv_rank, ASMIE_NORM_RMS, lay->norm_eps);
            prof_end(prof, &ctx->op_profile.qkv, ps);

            /* Decoupled RoPE on rotary suffix of Q heads and shared k_rope */
            if (cfg->rope_mode != ASMIE_ROPE_NONE && qk_rope >= 2U &&
                (lw->layer_flags & ASMIE_LAYER_FLAG_NOPE) == 0U) {
                ps = prof_begin(prof);
                asmie_rope_params_t rp;
                rp.cos_row     = rope_cos_row;
                rp.sin_row     = rope_sin_row;
                rp.n_heads     = lay->n_heads;
                rp.head_dim    = qk_rope;
                rp.rot_dim     = qk_rope;
                rp.head_stride = qk_hd;
                rp.mode        = (cfg->rope_mode == ASMIE_ROPE_NEOX) ? 1U : 0U;
                rp.pos         = pos;
                rp.freq_base   = (lw->layer_rope_freq_base > 0.0f)
                                     ? lw->layer_rope_freq_base
                                     : lay->rope_freq_base;
                rp.freq_scale  = lay->rope_freq_scale;
                ctx->kops.rope_f32(q_vec + qk_nope, &rp);

                rp.n_heads     = 1U;
                rp.head_stride = qk_rope;
                ctx->kops.rope_f32(k_rope, &rp);
                prof_end(prof, &ctx->op_profile.rope, ps);
            }

            /* Absorbed MLA: store compressed [c_kv || k_R] (93.3%+ KV savings!) and
             * compute attention directly in latent space without expanding K/V! */
            if (lay->mla_absorbed != 0U) {
                ps = prof_begin(prof);
                if (uses_kv) {
                    if (use_tq) {
                        st = asmie_kv_write_layer_tq(&ctx->kv, l, phys_slot,
                                                     (uint64_t)ctx->turboquant_seed,
                                                     kv_lat, c_kv);
                    } else {
                        st = asmie_kv_write_layer(&ctx->kv, &ctx->kops, l, phys_slot,
                                                  kv_lat, c_kv);
                    }
                    if (st != ASMIE_OK) return st;

                    uint32_t eff_win = 0U;
                    if (lw->layer_sliding_window > 0U) {
                        eff_win = lw->layer_sliding_window;
                    } else if ((lw->layer_flags & ASMIE_LAYER_FLAG_SLIDING_WINDOW) != 0U &&
                               cfg->sliding_window > 0U) {
                        eff_win = cfg->sliding_window;
                    } else if (cfg->sliding_window > 0U &&
                               cfg->arch != ASMIE_ARCH_GEMMA3 &&
                               cfg->arch != ASMIE_ARCH_LLAMA4) {
                        eff_win = cfg->sliding_window;
                    }

                    mla_abs_job_t mj;
                    mj.kops            = &ctx->kops;
                    mj.kops_v5         = v5_tok;
                    mj.kv              = &ctx->kv;
                    mj.wkv_b           = &lw->wkv_b;
                    mj.layer_idx       = l;
                    mj.n_heads         = lay->n_heads;
                    mj.n_kv_heads_orig = lay->n_kv_heads;
                    mj.qk_nope         = qk_nope;
                    mj.qk_rope         = qk_rope;
                    mj.kv_rank         = kv_rank;
                    mj.v_head_dim      = lay->v_head_dim;
                    mj.kv_len          = new_seq_len;
                    mj.ring_head_eff   = new_ring_head;
                    mj.sliding_window  = eff_win;
                    mj.tq_seed         = (uint64_t)ctx->turboquant_seed;
                    mj.use_tq          = use_tq;
                    mj.scale           = lay->attn_scale;
                    mj.softcap         = cfg->attn_logit_softcap;
                    mj.q               = q_vec;
                    mj.attn_out        = attn_out;
#if !ASMIE_NO_THREADS
                    if (ctx->tp && lay->n_heads >= 2U) {
                        asmie_parallel_for(ctx->tp, (size_t)lay->n_heads, 1U,
                                           mla_absorbed_head_worker, &mj);
                    } else
#endif
                    {
                        mla_absorbed_head_worker(0U, 1U, 0U, (size_t)lay->n_heads, &mj);
                    }
                }
            } else {
                /* Fallback expanded MLA path when wkv_b is streamed/transposed/huge */
                ps = prof_begin(prof);
                float *kvb = (float *)lay_ptr(lay, LBUF_MLA_KVB);
                uint32_t mla_kv_h = lay->n_kv_heads;
                act_state_t as_ckv;
                as_ckv.x_f32 = c_kv; as_ckv.q_buf = lay_ptr(lay, LBUF_ACT_QUANT);
                as_ckv.has_q8_0 = 0; as_ckv.has_q8_k = 0; as_ckv.has_tq_lut = 0;
                st = dispatch_matvec(ctx, kvb, &lw->wkv_b, &as_ckv,
                                     (size_t)mla_kv_h * (size_t)(qk_nope + lay->v_head_dim),
                                     (size_t)kv_rank);
                if (st != ASMIE_OK) return st;

                uint32_t h;
                for (h = 0U; h < mla_kv_h; h++) {
                    const float *src_h = kvb + (size_t)h * (size_t)(qk_nope + lay->v_head_dim);
                    float *k_dst = k_vec + (size_t)h * (size_t)qk_hd;
                    float *v_dst = v_vec + (size_t)h * (size_t)lay->v_head_dim;
                    asmie_fs_memcpy(k_dst, src_h, (size_t)qk_nope * sizeof(float));
                    asmie_fs_memcpy(k_dst + qk_nope, k_rope, (size_t)qk_rope * sizeof(float));
                    asmie_fs_memcpy(v_dst, src_h + qk_nope, (size_t)lay->v_head_dim * sizeof(float));
                }
                prof_end(prof, &ctx->op_profile.qkv, ps);
            }
        } else
#endif
        {
            /* Standard MHA / GQA / MQA (fused wqkv or separate wq/wk/wv) */
#if !ASMIE_ARCH_ARM_CORTEX_M
            ps = prof_begin(prof);
            if (asmie_tensor_is_valid(&lw->wqkv)) {
                uint32_t qkv_tot = lay->q_dim + lay->kv_dim + lay->v_dim;
                float   *qkv_tmp = (float *)lay_ptr(lay, LBUF_QKV_TMP);
                if (!qkv_tmp) return ASMIE_ERR_STATE;
                st = dispatch_matvec(ctx, qkv_tmp, &lw->wqkv, &as_attn,
                                     (size_t)qkv_tot, (size_t)H);
                if (st != ASMIE_OK) return st;
                add_bias_if_valid(ctx, qkv_tmp, &lw->bqkv, (size_t)qkv_tot);
                asmie_fs_memcpy(q_vec, qkv_tmp, (size_t)lay->q_dim * sizeof(float));
                asmie_fs_memcpy(k_vec, qkv_tmp + lay->q_dim, (size_t)lay->kv_dim * sizeof(float));
                asmie_fs_memcpy(v_vec, qkv_tmp + lay->q_dim + lay->kv_dim, (size_t)lay->v_dim * sizeof(float));
            } else
#endif
            {
                int did_fused_qkv = 0;
#if !ASMIE_ARCH_ARM_CORTEX_M && !ASMIE_NO_THREADS
                {
                    float *ys[3];
                    const asmie_tensor_t *ws[3];
                    const asmie_tensor_t *bs[3];
                    size_t ms[3];
                    ys[0] = q_vec;   ys[1] = k_vec;   ys[2] = v_vec;
                    ws[0] = &lw->wq; ws[1] = &lw->wk; ws[2] = &lw->wv;
                    bs[0] = &lw->bq; bs[1] = &lw->bk; bs[2] = &lw->bv;
                    ms[0] = (size_t)lay->q_dim;
                    ms[1] = (size_t)lay->kv_dim;
                    ms[2] = (size_t)lay->v_dim;
                    did_fused_qkv = try_dispatch_fused_multi_matvec(
                        ctx, 3U, ys, ws, bs, ms, &as_attn, (size_t)H);
                }
#endif
                if (!did_fused_qkv) {
                    st = dispatch_matvec(ctx, q_vec, &lw->wq, &as_attn, (size_t)lay->q_dim, (size_t)H);
                    if (st != ASMIE_OK) return st;
                    add_bias_if_valid(ctx, q_vec, &lw->bq, (size_t)lay->q_dim);

                    st = dispatch_matvec(ctx, k_vec, &lw->wk, &as_attn, (size_t)lay->kv_dim, (size_t)H);
                    if (st != ASMIE_OK) return st;
                    add_bias_if_valid(ctx, k_vec, &lw->bk, (size_t)lay->kv_dim);

                    st = dispatch_matvec(ctx, v_vec, &lw->wv, &as_attn, (size_t)lay->v_dim, (size_t)H);
                    if (st != ASMIE_OK) return st;
                    add_bias_if_valid(ctx, v_vec, &lw->bv, (size_t)lay->v_dim);
                }
            }
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (ll && attached_lora) {
                if (ll->wq_a && ll->wq_b &&
                    lay->q_dim == attached_lora->hidden_size && H == attached_lora->hidden_size) {
                    lora_apply_delta(ctx, q_vec, xb, ll->wq_a, ll->wq_b, lay->q_dim, H);
                }
                if (ll->wk_a && ll->wk_b &&
                    lay->kv_dim == attached_lora->kv_dim && H == attached_lora->hidden_size) {
                    lora_apply_delta(ctx, k_vec, xb, ll->wk_a, ll->wk_b, lay->kv_dim, H);
                }
                if (ll->wv_a && ll->wv_b &&
                    lay->v_dim == attached_lora->kv_dim && H == attached_lora->hidden_size) {
                    lora_apply_delta(ctx, v_vec, xb, ll->wv_a, ll->wv_b, lay->v_dim, H);
                }
            }
            prof_end(prof, &ctx->op_profile.qkv, ps);

            /* Per-head QK-Norm BEFORE RoPE (Qwen3 / Gemma-3) */
            if ((lw->layer_flags & ASMIE_LAYER_FLAG_QK_NORM) != 0U ||
                asmie_tensor_is_valid(&lw->q_norm_w) ||
                asmie_tensor_is_valid(&lw->k_norm_w)) {
                ps = prof_begin(prof);
                asmie_norm_type_t qk_nt = (cfg->norm_type == ASMIE_NORM_RMS_GEMMA)
                                              ? ASMIE_NORM_RMS_GEMMA
                                              : ASMIE_NORM_RMS;
                uint32_t h;
                if (asmie_tensor_is_valid(&lw->q_norm_w)) {
                    for (h = 0U; h < lay->n_heads; h++) {
                        float *qh = q_vec + (size_t)h * (size_t)lay->head_dim;
                        apply_norm_f32(ctx, lay, qh, qh, &lw->q_norm_w, NULL,
                                       (size_t)lay->head_dim, qk_nt, lay->norm_eps);
                    }
                } else if ((lw->layer_flags & ASMIE_LAYER_FLAG_QK_NORM) != 0U) {
                    for (h = 0U; h < lay->n_heads; h++) {
                        apply_head_rmsnorm_unit(q_vec + (size_t)h * (size_t)lay->head_dim,
                                                lay->head_dim, lay->norm_eps);
                    }
                }
                if (asmie_tensor_is_valid(&lw->k_norm_w)) {
                    for (h = 0U; h < lay->n_kv_heads; h++) {
                        float *kh = k_vec + (size_t)h * (size_t)lay->head_dim;
                        apply_norm_f32(ctx, lay, kh, kh, &lw->k_norm_w, NULL,
                                       (size_t)lay->head_dim, qk_nt, lay->norm_eps);
                    }
                } else if ((lw->layer_flags & ASMIE_LAYER_FLAG_QK_NORM) != 0U) {
                    for (h = 0U; h < lay->n_kv_heads; h++) {
                        apply_head_rmsnorm_unit(k_vec + (size_t)h * (size_t)lay->head_dim,
                                                lay->head_dim, lay->norm_eps);
                    }
                }
                prof_end(prof, &ctx->op_profile.norm, ps);
            }
#endif

            /* Apply RoPE to Q and K (skipped on Llama-4 iRoPE NoPE layers!) */
            if (cfg->rope_mode != ASMIE_ROPE_NONE && lay->rot_dim >= 2U
#if !ASMIE_ARCH_ARM_CORTEX_M
                && (lw->layer_flags & ASMIE_LAYER_FLAG_NOPE) == 0U
#endif
                ) {
#if !ASMIE_ARCH_ARM_CORTEX_M
                const float *eff_cos = rope_cos_row;
                const float *eff_sin = rope_sin_row;
                float eff_rope_base  = lay->rope_freq_base;
                ps = prof_begin(prof);
                if (lw->layer_rope_freq_base > 0.0f) {
                    eff_rope_base = lw->layer_rope_freq_base;
                }
                if (eff_rope_base != lay->rope_freq_base ||
                    (eff_cos == NULL || (ctx->rope_cos == NULL && cs_buf_base != eff_rope_base))) {
                    uint32_t half = lay->rot_dim / 2U;
                    if (eff_rope_base == lay->rope_freq_base &&
                        ctx->rope_cos && ctx->rope_sin && pos < lay->rope_table_len) {
                        eff_cos = ctx->rope_cos + (size_t)pos * (size_t)half;
                        eff_sin = ctx->rope_sin + (size_t)pos * (size_t)half;
                    } else {
                        float *cs_buf = (float *)lay_ptr(lay, LBUF_ROPE_CS);
                        if (cs_buf) {
                            if (cs_buf_base != eff_rope_base) {
                                ctx_compute_rope_row(cs_buf, cs_buf + half, pos, lay->rot_dim,
                                                     eff_rope_base, lay->rope_freq_scale);
                                cs_buf_base = eff_rope_base;
                            }
                            eff_cos = cs_buf;
                            eff_sin = cs_buf + half;
                        }
                    }
                }
#endif
                asmie_rope_params_t rp;
#if ASMIE_ARCH_ARM_CORTEX_M
                rp.cos_row     = rope_cos_row;
                rp.sin_row     = rope_sin_row;
                rp.freq_base   = lay->rope_freq_base;
#else
                rp.cos_row     = eff_cos;
                rp.sin_row     = eff_sin;
                rp.freq_base   = eff_rope_base;
#endif
                rp.n_heads     = lay->n_heads;
                rp.head_dim    = lay->head_dim;
                rp.rot_dim     = lay->rot_dim;
                rp.head_stride = lay->head_dim;
                rp.mode        = (cfg->rope_mode == ASMIE_ROPE_NEOX) ? 1U : 0U;
                rp.pos         = pos;
                rp.freq_scale  = lay->rope_freq_scale;
                ctx->kops.rope_f32(q_vec, &rp);

                rp.n_heads = lay->n_kv_heads;
                ctx->kops.rope_f32(k_vec, &rp);
#if !ASMIE_ARCH_ARM_CORTEX_M
                prof_end(prof, &ctx->op_profile.rope, ps);
#endif
            }
        }

        /* Append K, V into quantized / sink-ring / TurboQuant 3-bit KV cache */
#if !ASMIE_ARCH_ARM_CORTEX_M
        int did_mla_absorbed = (lay->has_mla && lay->mla_absorbed != 0U &&
                                asmie_tensor_is_valid(&lw->wkv_a) &&
                                asmie_tensor_is_valid(&lw->wkv_b));
        if (!did_mla_absorbed) {
        ps = prof_begin(prof);
#endif
        if (uses_kv) {
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (use_tq) {
                st = asmie_kv_write_layer_tq(&ctx->kv, l, phys_slot,
                                             (uint64_t)ctx->turboquant_seed, k_vec, v_vec);
            } else
#endif
            {
                st = asmie_kv_write_layer(&ctx->kv, &ctx->kops, l, phys_slot, k_vec, v_vec);
            }
            if (st != ASMIE_OK) return st;
        }

        /* Online-Tiled FlashAttention across query heads (O(v_head_dim) working SRAM!) */
#if ASMIE_ARCH_ARM_CORTEX_M
        float *attn_out = (float *)lay_ptr(lay, LBUF_ATTN_OUT);
#endif
        if (uses_kv) {
            attn_job_t aj;
            aj.kops           = &ctx->kops;
            aj.kv             = &ctx->kv;
            aj.layer_idx      = l;
            aj.n_heads        = lay->n_heads;
            aj.kv_len         = new_seq_len;
            aj.ring_head_eff  = new_ring_head;
            aj.scale          = lay->attn_scale;
            aj.softcap        = cfg->attn_logit_softcap;
            aj.q              = q_vec;
            aj.attn_out       = attn_out;
            aj.single_scratch = (float *)lay_ptr(lay, LBUF_ATTN_SCRATCH);
#if !ASMIE_ARCH_ARM_CORTEX_M
            {
                uint32_t eff_win = 0U;
                if (lw->layer_sliding_window > 0U) {
                    eff_win = lw->layer_sliding_window;
                } else if ((lw->layer_flags & ASMIE_LAYER_FLAG_SLIDING_WINDOW) != 0U &&
                           cfg->sliding_window > 0U) {
                    eff_win = cfg->sliding_window;
                } else if (cfg->sliding_window > 0U &&
                           cfg->arch != ASMIE_ARCH_GEMMA3 &&
                           cfg->arch != ASMIE_ARCH_LLAMA4) {
                    eff_win = cfg->sliding_window;
                }
                aj.sliding_window = eff_win;
                aj.tq_seed        = (uint64_t)ctx->turboquant_seed;
                aj.use_tq         = use_tq;
                aj.kops_v5        = v5_tok;
                aj.h2o_scores     = (lay->v5_ext && lay->v5_ext->has_adaptive_kv)
                                        ? lay->v5_ext->h2o_scores : NULL;
                aj.h2o_decay      = (lay->v5_ext && lay->v5_ext->has_adaptive_kv)
                                        ? lay->v5_ext->adaptive_kv.h2o_decay : 0.99f;
                aj.use_fa2_gqa    = (!use_tq && v5_tok && v5_tok->flash_attn_gqa_group_f32 &&
                                     ctx->kv.n_kv_heads > 0U &&
                                     (lay->n_heads % ctx->kv.n_kv_heads) == 0U &&
                                     lay->head_dim == lay->v_head_dim &&
                                     (((ctx->params.flags & ASMIE_CTX_FLAG_FLASH_ATTN_V2) != 0U &&
                                       lay->n_heads > ctx->kv.n_kv_heads) ||
                                      aj.h2o_scores != NULL));
            }
            if (aj.use_fa2_gqa) {
#if !ASMIE_NO_THREADS
                if (ctx->tp && ctx->kv.n_kv_heads >= 2U) {
                    asmie_parallel_for(ctx->tp, (size_t)ctx->kv.n_kv_heads, 1U,
                                       attn_gqa_group_worker, &aj);
                } else
#endif
                {
                    attn_gqa_group_worker(0U, 1U, 0U, (size_t)ctx->kv.n_kv_heads, &aj);
                }
            } else
#endif
            {
#if !ASMIE_NO_THREADS
                if (ctx->tp && lay->n_heads >= 2U) {
                    asmie_parallel_for(ctx->tp, (size_t)lay->n_heads, 1U, attn_head_worker, &aj);
                } else
#endif
                {
                    attn_head_worker(0U, 1U, 0U, (size_t)lay->n_heads, &aj);
                }
            }
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        } /* end !did_mla_absorbed */
        } /* end standard/MLA attention vs Gated DeltaNet */
#endif

#if !ASMIE_ARCH_ARM_CORTEX_M
        /* Optional attention output sigmoid gate (wo_gate * xb -> attn_out *= sigmoid(gate)) */
        if (has_wo_gate) {
            act_state_t as_gate;
            as_gate.x_f32      = xb;
            as_gate.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
            as_gate.has_q8_0   = 0;
            as_gate.has_q8_k   = 0;
            as_gate.has_tq_lut = 0;
            /* LBUF_Q is dead after attention and sized >= o_in_dim when lay->has_attn_gate */
            st = dispatch_matvec(ctx, q_vec, &lw->wo_gate, &as_gate,
                                 (size_t)o_in_dim, (size_t)H);
            if (st != ASMIE_OK) return st;
            uint32_t gi;
            for (gi = 0U; gi < o_in_dim; gi++) {
                attn_out[gi] *= frontier_sigmoidf(q_vec[gi]);
            }
        }
#endif

        /* Optional BitNet SubLN before Wo */
#if ASMIE_ARCH_ARM_CORTEX_M
        uint32_t o_in_dim = lay->n_heads * lay->v_head_dim;
#endif
        act_state_t as_o;
        as_o.x_f32      = attn_out;
        as_o.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
        as_o.has_q8_0   = 0;
        as_o.has_q8_k   = 0;
        as_o.has_tq_lut = 0;

        if (asmie_tensor_is_valid(&lw->attn_sub_norm_w)) {
            if (ctx->params.enable_fused_ops != 0U &&
#if !ASMIE_ARCH_ARM_CORTEX_M
                !(ll && ll->wo_a && ll->wo_b) &&
#endif
                dtype_uses_q8_0_act(lw->wo.dtype, (size_t)o_in_dim) &&
                lw->attn_sub_norm_w.dtype == ASMIE_DTYPE_F32 &&
                lw->attn_sub_norm_w.data &&
                (o_in_dim % 32U) == 0U &&
                cfg->norm_type != ASMIE_NORM_RMS_GEMMA) {
                ctx->kops.rmsnorm_quant_q8_0(as_o.q_buf, attn_out,
                                             (const float *)lw->attn_sub_norm_w.data,
                                             (size_t)o_in_dim, lay->norm_eps);
                as_o.has_q8_0 = 1;
            } else {
                asmie_norm_type_t sn_type = (cfg->norm_type == ASMIE_NORM_RMS_GEMMA)
                                                ? ASMIE_NORM_RMS_GEMMA
                                                : ASMIE_NORM_RMS;
                apply_norm_f32(ctx, lay, attn_out, attn_out, &lw->attn_sub_norm_w, NULL,
                               (size_t)o_in_dim, sn_type, lay->norm_eps);
            }
        }

        /* Output projection Wo + residual add */
        st = dispatch_matvec(ctx, xb, &lw->wo, &as_o, (size_t)H, (size_t)o_in_dim);
        if (st != ASMIE_OK) return st;
        add_bias_if_valid(ctx, xb, &lw->bo, (size_t)H);
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (ll && attached_lora && ll->wo_a && ll->wo_b &&
            H == attached_lora->hidden_size && o_in_dim == attached_lora->hidden_size) {
            lora_apply_delta(ctx, xb, attn_out, ll->wo_a, ll->wo_b, H, o_in_dim);
        }
#endif
        ctx->kops.vec_add_f32(x, x, xb, (size_t)H);
#if !ASMIE_ARCH_ARM_CORTEX_M
        prof_end(prof, &ctx->op_profile.attn, ps);
#endif

        /* ---- 2B. FFN / Sparse MoE Sub-Layer ---- */
#if ASMIE_ARCH_ARM_CORTEX_M
        int is_moe_layer = 0;
#else
        int is_moe_layer = (cfg->n_experts > 1U && lw->experts != NULL &&
                            asmie_tensor_is_valid(&lw->moe_router_w));
#endif

        act_state_t as_ffn;
        as_ffn.x_f32      = xb;
        as_ffn.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
        as_ffn.has_q8_0   = 0;
        as_ffn.has_q8_k   = 0;
        as_ffn.has_tq_lut = 0;

        int can_fuse_ffn_norm =
            !is_moe_layer &&
#if !ASMIE_ARCH_ARM_CORTEX_M
            (ll == NULL) &&
#endif
            (ctx->params.enable_fused_ops != 0U) &&
            (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
            asmie_tensor_is_valid(&lw->ffn_norm_w) &&
            lw->ffn_norm_w.dtype == ASMIE_DTYPE_F32 &&
            lw->ffn_norm_w.data != NULL &&
            (H % 32U) == 0U &&
            dtype_uses_q8_0_act(lw->w_up.dtype, (size_t)H) &&
            (!asmie_tensor_is_valid(&lw->w_gate) || dtype_uses_q8_0_act(lw->w_gate.dtype, (size_t)H));

#if !ASMIE_ARCH_ARM_CORTEX_M
        int can_fuse_ffn_q8k =
            !can_fuse_ffn_norm && !is_moe_layer && (ll == NULL) &&
            (ctx->params.enable_fused_ops != 0U) &&
            v5_tok && v5_tok->rmsnorm_quant_q8_k &&
            (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
            asmie_tensor_is_valid(&lw->ffn_norm_w) &&
            lw->ffn_norm_w.dtype == ASMIE_DTYPE_F32 &&
            lw->ffn_norm_w.data != NULL &&
            (H % ASMIE_QK_K) == 0U &&
            dtype_uses_q8_k_act(lw->w_up.dtype, (size_t)H) &&
            (!asmie_tensor_is_valid(&lw->w_gate) || dtype_uses_q8_k_act(lw->w_gate.dtype, (size_t)H));
        ps = prof_begin(prof);
#endif
        if (can_fuse_ffn_norm) {
            ctx->kops.rmsnorm_quant_q8_0(as_ffn.q_buf, x,
                                         (const float *)lw->ffn_norm_w.data,
                                         (size_t)H, lay->norm_eps);
            as_ffn.has_q8_0 = 1;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        else if (can_fuse_ffn_q8k) {
            v5_tok->rmsnorm_quant_q8_k(as_ffn.q_buf, x,
                                       (const float *)lw->ffn_norm_w.data,
                                       (size_t)H, lay->norm_eps);
            as_ffn.has_q8_k = 1;
        }
#endif
        else {
            apply_norm_f32(ctx, lay, xb, x, &lw->ffn_norm_w, &lw->ffn_norm_b,
                           (size_t)H, cfg->norm_type, lay->norm_eps);
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        prof_end(prof, &ctx->op_profile.norm, ps);
        ps = prof_begin(prof);
#endif

#if !ASMIE_ARCH_ARM_CORTEX_M
        if (is_moe_layer) {
            /* Sparse Top-K Mixture-of-Experts FFN */
            uint32_t n_exp = cfg->n_experts;
            uint32_t k_act = (cfg->n_experts_used > 0U && cfg->n_experts_used <= n_exp)
                                 ? cfg->n_experts_used
                                 : 1U;
            uint32_t exp_ffn = (cfg->expert_ffn_dim > 0U) ? cfg->expert_ffn_dim : lay->ffn_dim;
            float   *router  = (float *)lay_ptr(lay, LBUF_MOE_ROUTER);
            float   *moe_acc = (float *)lay_ptr(lay, LBUF_MOE_ACC);

            st = dispatch_matvec(ctx, router, &lw->moe_router_w, &as_ffn,
                                 (size_t)n_exp, (size_t)H);
            if (st != ASMIE_OK) return st;
            ctx->kops.softmax_f32(router, router, (size_t)n_exp);

            /* Select top-K active experts (zero heap allocation!) */
            uint32_t top_idx[32];
            float    top_val[32];
            if (k_act > 32U) k_act = 32U;

            uint32_t ki, ei;
            float    w_sum = 0.0f;
            for (ki = 0U; ki < k_act; ki++) {
                uint32_t best_e = 0U;
                float    best_v = -1e30f;
                for (ei = 0U; ei < n_exp; ei++) {
                    int used = 0;
                    uint32_t prev;
                    for (prev = 0U; prev < ki; prev++) {
                        if (top_idx[prev] == ei) {
                            used = 1;
                            break;
                        }
                    }
                    if (!used && router[ei] > best_v) {
                        best_v = router[ei];
                        best_e = ei;
                    }
                }
                top_idx[ki] = best_e;
                top_val[ki] = best_v;
                w_sum += best_v;
            }
            if (w_sum > 0.0f) {
                float inv_w = 1.0f / w_sum;
                for (ki = 0U; ki < k_act; ki++) {
                    top_val[ki] *= inv_w;
                }
            }

            asmie_fs_memzero(moe_acc, (size_t)H * sizeof(float));

            /* Dedicated non-aliasing MoE input quant state: quantize `xb` ONCE across
             * ALL k_act routed experts + n_shared shared experts (zero re-quantization!) */
            void *moe_q_buf = lay_ptr(lay, LBUF_MOE_ACT_Q);
            act_state_t as_moe_in;
            as_moe_in.x_f32      = as_ffn.x_f32;
            as_moe_in.q_buf      = moe_q_buf ? moe_q_buf : as_ffn.q_buf;
            as_moe_in.has_q8_0   = 0;
            as_moe_in.has_q8_k   = 0;
            as_moe_in.has_tq_lut = 0;

            float *exp_out = (float *)lay_ptr(lay, LBUF_MOE_EXP_OUT);
            for (ki = 0U; ki < k_act; ki++) {
                const asmie_moe_expert_t *ex = &lw->experts[top_idx[ki]];
                if (lay->v5_ext && lay->v5_ext->moe_hot_hits && top_idx[ki] < n_exp) {
                    lay->v5_ext->moe_hot_hits[top_idx[ki]]++;
                }
                if (!moe_q_buf) {
                    as_moe_in.has_q8_0   = 0;
                    as_moe_in.has_q8_k   = 0;
                    as_moe_in.has_tq_lut = 0;
                }
                st = run_dense_ffn(ctx, lay, &ex->w_gate, &ex->w_up, &ex->w_down,
                                   NULL, NULL, NULL, NULL,
                                   &as_moe_in, exp_out, exp_ffn, H, NULL);
                if (st != ASMIE_OK) return st;
                ctx->kops.vec_fma_scale_f32(moe_acc, exp_out, (size_t)H, top_val[ki]);
            }

            /* Always-active shared experts (DeepSeek-MoE) reusing cached `as_moe_in`! */
            if (cfg->n_shared_experts > 0U && lw->shared_experts) {
                uint32_t se;
                for (se = 0U; se < cfg->n_shared_experts; se++) {
                    const asmie_moe_expert_t *ex = &lw->shared_experts[se];
                    uint32_t sh_ffn = (ex->w_down.ne[0] > 0U) ? ex->w_down.ne[0] : exp_ffn;
                    if (!moe_q_buf) {
                        as_moe_in.has_q8_0   = 0;
                        as_moe_in.has_q8_k   = 0;
                        as_moe_in.has_tq_lut = 0;
                    }
                    st = run_dense_ffn(ctx, lay, &ex->w_gate, &ex->w_up, &ex->w_down,
                                       NULL, NULL, NULL, NULL,
                                       &as_moe_in, exp_out, sh_ffn, H, NULL);
                    if (st != ASMIE_OK) return st;
                    ctx->kops.vec_add_f32(moe_acc, moe_acc, exp_out, (size_t)H);
                }
            }

            ctx->kops.vec_add_f32(x, x, moe_acc, (size_t)H);
        } else
#endif
        {
            float *ffn_out = xb;
            st = run_dense_ffn(ctx, lay,
                               &lw->w_gate, &lw->w_up, &lw->w_down,
                               &lw->b_gate, &lw->b_up, &lw->b_down,
                               &lw->ffn_sub_norm_w,
                               &as_ffn, ffn_out,
                               (cfg->intermediate_size > 0U) ? cfg->intermediate_size : lay->ffn_dim,
                               H
#if !ASMIE_ARCH_ARM_CORTEX_M
                               , ll
#endif
                               );
            if (st != ASMIE_OK) return st;
            ctx->kops.vec_add_f32(x, x, ffn_out, (size_t)H);
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        prof_end(prof, &ctx->op_profile.ffn, ps);
#endif

#if !ASMIE_ARCH_ARM_CORTEX_M
        /* Single-pass DoLa premature layer exit logits (zero duplicate layer compute!) */
        if (dola_early_logits_out != NULL && dola_early_layer > 0U &&
            (l + 1U) == dola_early_layer && (l + 1U) < n_layers) {
            const asmie_tensor_t *head_w =
                ((cfg->flags & ASMIE_MODEL_FLAG_TIE_EMBEDDINGS) != 0U ||
                 !asmie_tensor_is_valid(&model->lm_head))
                    ? &model->tok_emb
                    : &model->lm_head;
            act_state_t as_eh;
            as_eh.x_f32      = xb;
            as_eh.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
            as_eh.has_q8_0   = 0;
            as_eh.has_q8_k   = 0;
            as_eh.has_tq_lut = 0;
            apply_norm_f32(ctx, lay, xb, x, &model->out_norm_w, &model->out_norm_b,
                           (size_t)H, cfg->norm_type, lay->norm_eps);
            st = dispatch_matvec(ctx, dola_early_logits_out, head_w, &as_eh,
                                 (size_t)cfg->vocab_size, (size_t)H);
            if (st != ASMIE_OK) return st;
            if (cfg->final_logit_softcap > 0.0f) {
                float cap = cfg->final_logit_softcap;
                float inv_cap = 1.0f / cap;
                uint32_t v;
                for (v = 0U; v < cfg->vocab_size; v++) {
                    dola_early_logits_out[v] = cap * asmie_fs_tanhf(dola_early_logits_out[v] * inv_cap);
                }
            }
        }

        if (model->io.advise && lw->io_layer_bytes > 0U &&
            (cfg->flags & ASMIE_MODEL_FLAG_STREAM_LAYERS) != 0U) {
            (void)model->io.advise(model->io.ctx, lw->io_layer_offset,
                                   (size_t)lw->io_layer_bytes, ASMIE_IO_ADVICE_DONTNEED);
        }
#endif
    }

    /* Commit KV cache logical length & ring pointer */
    if (uses_kv) {
        asmie_kv_commit_slot(&ctx->kv, pos, new_seq_len, new_ring_head);
    } else {
        ctx->kv.total_seen = (uint64_t)pos + 1U;
    }

    /* 3. Final Norm + LM Head + Optional Gemma-2 Logit Softcap */
    if (compute_logits) {
        const asmie_tensor_t *head_w =
            ((cfg->flags & ASMIE_MODEL_FLAG_TIE_EMBEDDINGS) != 0U ||
             !asmie_tensor_is_valid(&model->lm_head))
                ? &model->tok_emb
                : &model->lm_head;

        act_state_t as_head;
        as_head.x_f32      = xb;
        as_head.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
        as_head.has_q8_0   = 0;
        as_head.has_q8_k   = 0;
        as_head.has_tq_lut = 0;

#if !ASMIE_ARCH_ARM_CORTEX_M
        ps = prof_begin(prof);
#endif
        if (ctx->params.enable_fused_ops != 0U &&
            dtype_uses_q8_0_act(head_w->dtype, (size_t)H) &&
            (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
            asmie_tensor_is_valid(&model->out_norm_w) &&
            model->out_norm_w.dtype == ASMIE_DTYPE_F32 &&
            model->out_norm_w.data != NULL &&
            (H % 32U) == 0U) {
            ctx->kops.rmsnorm_quant_q8_0(as_head.q_buf, x,
                                         (const float *)model->out_norm_w.data,
                                         (size_t)H, lay->norm_eps);
            as_head.has_q8_0 = 1;
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (ctx->last_embedding) {
                ctx->kops.rmsnorm_f32(ctx->last_embedding, x,
                                      (const float *)model->out_norm_w.data,
                                      (size_t)H, lay->norm_eps);
                ctx->has_embedding = 1U;
            }
#endif
        } else {
            apply_norm_f32(ctx, lay, xb, x, &model->out_norm_w, &model->out_norm_b,
                           (size_t)H, cfg->norm_type, lay->norm_eps);
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (ctx->last_embedding) {
                asmie_fs_memcpy(ctx->last_embedding, xb, (size_t)H * sizeof(float));
                ctx->has_embedding = 1U;
            }
#endif
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        prof_end(prof, &ctx->op_profile.norm, ps);
        ps = prof_begin(prof);
#endif

        st = dispatch_matvec(ctx, ctx->logits, head_w, &as_head,
                             (size_t)cfg->vocab_size, (size_t)H);
        if (st != ASMIE_OK) return st;

#if !ASMIE_ARCH_ARM_CORTEX_M
        if (cfg->final_logit_softcap > 0.0f) {
            float cap = cfg->final_logit_softcap;
            float inv_cap = 1.0f / cap;
            uint32_t v;
            for (v = 0U; v < cfg->vocab_size; v++) {
                ctx->logits[v] = cap * asmie_fs_tanhf(ctx->logits[v] * inv_cap);
            }
        }
        prof_end(prof, &ctx->op_profile.lm_head, ps);
#endif

        if (logits_out) {
            *logits_out = ctx->logits;
        }
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (ASMIE_UNLIKELY(prof)) {
        ctx->op_profile.tokens_profiled++;
    }
#endif

    return ASMIE_OK;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
asmie_status_t asmie_forward_token_range(asmie_ctx_t *ctx,
                                         int32_t token_id,
                                         uint32_t pos,
                                         uint32_t n_layers_limit,
                                         int compute_logits,
                                         float **logits_out) {
    return forward_token_internal(ctx, token_id, NULL, pos,
                                  n_layers_limit, compute_logits,
                                  0U, NULL, logits_out);
}

asmie_status_t asmie_forward_hidden_range(asmie_ctx_t *ctx,
                                          const float *emb_vec,
                                          uint32_t pos,
                                          uint32_t n_layers_limit,
                                          int compute_logits,
                                          float **logits_out) {
    if (!emb_vec) {
        return ASMIE_ERR_INVALID_ARG;
    }
    return forward_token_internal(ctx, 0, emb_vec, pos,
                                  n_layers_limit, compute_logits,
                                  0U, NULL, logits_out);
}
#endif

asmie_status_t asmie_eval_token(asmie_ctx_t *ctx,
                                int32_t token_id,
                                uint32_t pos,
                                float **logits_out) {
    if (!ctx || !ctx->model) {
        return ASMIE_ERR_INVALID_ARG;
    }
    uint64_t t0 = asmie_time_ns();
    asmie_status_t st = asmie_forward_token_range(ctx, token_id, pos,
                                                  ctx->model->cfg.n_layers,
                                                  1, logits_out);
    uint64_t t1 = asmie_time_ns();
    if (st == ASMIE_OK) {
        ctx->perf.eval_tokens++;
        if (t1 >= t0) {
            ctx->perf.eval_time_ns += (t1 - t0);
        }
    }
    return st;
}

/* ============================================================================
 * 10. Multi-Token Prefill Engine (`asmie_eval_batch` using Tiled GEMM!)
 * ============================================================================ */

#if ASMIE_ARCH_ARM_CORTEX_M
asmie_status_t asmie_eval_batch(asmie_ctx_t *ctx,
                                const int32_t *tokens,
                                uint32_t n_tokens,
                                uint32_t pos0,
                                float **logits_out) {
    if (!ctx || !ctx->model || !tokens || n_tokens == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    uint32_t t;
    for (t = 0U; t < n_tokens; t++) {
        int want_logits = (t + 1U == n_tokens);
        asmie_status_t st = asmie_forward_token_range(
            ctx, tokens[t], pos0 + t, ctx->model->cfg.n_layers,
            want_logits, want_logits ? logits_out : NULL);
        if (st != ASMIE_OK) return st;
    }
    return ASMIE_OK;
}
#else
static int weight_supports_tiled_gemm(const asmie_kops_v5_t *v5,
                                      const asmie_tensor_t *W,
                                      uint32_t k_in) {
    if (!asmie_tensor_is_valid(W) || !W->data || k_in == 0U) {
        return 0;
    }
    if ((W->flags & ASMIE_TENSOR_FLAG_TRANSPOSED) != 0U) {
        return 0;
    }
    if (W->dtype == ASMIE_DTYPE_F32) {
        return 1;
    }
    if ((W->dtype == ASMIE_DTYPE_Q8_0 || W->dtype == ASMIE_DTYPE_Q4_0) &&
        (k_in % 32U) == 0U) {
        return 1;
    }
    if (v5) {
        if (W->dtype == ASMIE_DTYPE_Q4_K && (k_in % ASMIE_QK_K) == 0U &&
            v5->gemm_tiled_q4_k_q8_k != NULL) {
            return 1;
        }
        if (W->dtype == ASMIE_DTYPE_Q6_K && (k_in % ASMIE_QK_K) == 0U &&
            v5->gemm_tiled_q6_k_q8_k != NULL) {
            return 1;
        }
        if (W->dtype == ASMIE_DTYPE_MXFP4 && (k_in % ASMIE_QK_MXFP4) == 0U) {
            return 1;
        }
        if (tensor_is_lut_tiled(W) && v5->gemm_tiled_tq1_58_lut != NULL) {
            return 1;
        }
    }
    return 0;
}

typedef struct gemm_job_s {
    const asmie_kops_t    *kops;
    const asmie_kops_v5_t *kops_v5;
    asmie_dtype_t          dtype_b;
    int                    lut_tiled;
    float                 *c_base;
    const void            *a_base;
    const uint8_t         *b_base;
    uint32_t               m_tokens;
    uint32_t               n_total;
    uint32_t               col_block; /* Strip granularity: 16 cols = 64B cacheline & TQ1_58 tile */
    uint32_t               k;
    uint64_t               ldc_bytes;
    uint64_t               lda_bytes;
    uint64_t               ldb_bytes;
} gemm_job_t;

static void gemm_col_worker(uint32_t tid, uint32_t n_threads,
                            size_t start, size_t end, void *user_ctx) {
    ASMIE_UNUSED(tid);
    ASMIE_UNUSED(n_threads);
    const gemm_job_t *j = (const gemm_job_t *)user_ctx;
    if (start >= end) {
        return;
    }

    size_t col0 = start * (size_t)j->col_block;
    size_t col1 = end * (size_t)j->col_block;
    if (col1 > (size_t)j->n_total) {
        col1 = (size_t)j->n_total;
    }
    if (col0 >= col1) {
        return;
    }

    asmie_gemm_params_t gp;
    gp.m         = j->m_tokens;
    gp.n         = (uint32_t)(col1 - col0);
    gp.k         = j->k;
    gp.flags     = ASMIE_GEMM_FLAG_B_TRANSPOSE;
    gp.ldc_bytes = j->ldc_bytes;
    gp.lda_bytes = j->lda_bytes;
    gp.ldb_bytes = j->ldb_bytes;
    gp.dtype_b   = (uint32_t)j->dtype_b;

    float         *c_ptr = j->c_base + col0;
    const uint8_t *b_ptr = j->lut_tiled
                               ? (j->b_base + start * (size_t)j->ldb_bytes)
                               : (j->b_base + col0 * (size_t)j->ldb_bytes);

    if (j->dtype_b == ASMIE_DTYPE_F32) {
        gp.dtype_a = (uint32_t)ASMIE_DTYPE_F32;
        j->kops->gemm_tiled_f32(c_ptr, j->a_base, b_ptr, &gp);
    } else if (j->dtype_b == ASMIE_DTYPE_Q8_0) {
        gp.dtype_a = (uint32_t)ASMIE_DTYPE_Q8_0;
        j->kops->gemm_tiled_q8_0_q8_0(c_ptr, j->a_base, b_ptr, &gp);
    } else if (j->dtype_b == ASMIE_DTYPE_Q4_0) {
        gp.dtype_a = (uint32_t)ASMIE_DTYPE_Q8_0;
        j->kops->gemm_tiled_q4_0_q8_0(c_ptr, j->a_base, b_ptr, &gp);
    } else if (j->dtype_b == ASMIE_DTYPE_Q4_K && j->kops_v5 &&
               j->kops_v5->gemm_tiled_q4_k_q8_k) {
        gp.dtype_a = (uint32_t)ASMIE_DTYPE_Q8_K;
        j->kops_v5->gemm_tiled_q4_k_q8_k(c_ptr, j->a_base, b_ptr, &gp);
    } else if (j->dtype_b == ASMIE_DTYPE_Q6_K && j->kops_v5 &&
               j->kops_v5->gemm_tiled_q6_k_q8_k) {
        gp.dtype_a = (uint32_t)ASMIE_DTYPE_Q8_K;
        j->kops_v5->gemm_tiled_q6_k_q8_k(c_ptr, j->a_base, b_ptr, &gp);
    } else if (j->dtype_b == ASMIE_DTYPE_MXFP4) {
        gp.dtype_a = (uint32_t)ASMIE_DTYPE_F32;
        (void)asmie_gemm_tiled_mxfp4_f32(c_ptr, j->a_base, b_ptr, &gp);
    } else if (j->lut_tiled && j->kops_v5 && j->kops_v5->gemm_tiled_tq1_58_lut) {
        gp.dtype_a = (uint32_t)ASMIE_DTYPE_TQ1_58;
        j->kops_v5->gemm_tiled_tq1_58_lut(c_ptr, j->a_base, b_ptr, &gp);
    }
}

/* Exact SIMD-dot online softmax for speculative tree-masked attention nodes.
 * Supports F32, F16, I8, Q8_0, Q4_0, and TurboQuant 3-bit KV caches! */
static void tree_attn_head_masked(const asmie_kops_t *kops,
                                  const asmie_kv_cache_t *kv,
                                  uint32_t layer_idx,
                                  uint32_t kv_head_idx,
                                  uint32_t prefix_len,
                                  uint32_t n_tree_nodes,
                                  uint32_t node_mask,
                                  uint32_t sliding_window,
                                  uint64_t tq_seed,
                                  int use_tq,
                                  float scale,
                                  float softcap,
                                  const float *q,
                                  float *out) {
    uint32_t hd  = kv->head_dim;
    uint32_t vhd = kv->v_head_dim;
    const uint8_t *k_head = (const uint8_t *)kv->k_data +
                            (size_t)layer_idx * kv->layer_stride_k +
                            (size_t)kv_head_idx * kv->head_stride_k;
    const uint8_t *v_head = (const uint8_t *)kv->v_data +
                            (size_t)layer_idx * kv->layer_stride_v +
                            (size_t)kv_head_idx * kv->head_stride_v;
    const float *k_sc = NULL;
    const float *v_sc = NULL;
    if (kv->kv_dtype == ASMIE_DTYPE_I8 && kv->k_scales && kv->v_scales) {
        size_t sc_base = ((size_t)layer_idx * (size_t)kv->n_kv_heads + (size_t)kv_head_idx) *
                         (size_t)kv->max_seq_len;
        k_sc = &kv->k_scales[sc_base];
        v_sc = &kv->v_scales[sc_base];
    }

    /* Count active ancestor tree slots for sliding-window start calculation */
    uint32_t n_anc = 0U;
    uint32_t ni;
    for (ni = 0U; ni < n_tree_nodes; ni++) {
        if (((node_mask >> ni) & 1U) != 0U) {
            n_anc++;
        }
    }
    uint32_t total_vis = prefix_len + n_anc;
    uint32_t p_start   = 0U;
    if (sliding_window > 0U && total_vis > sliding_window) {
        uint32_t drop = total_vis - sliding_window;
        p_start = (drop < prefix_len) ? drop : prefix_len;
    }

    if (hd > 512U || vhd > 512U) {
        asmie_fs_memzero(out, (size_t)vhd * sizeof(float));
        return;
    }

    float k_tmp[512];
    float v_tmp[512];
    float q_rot[256];
    float o_acc[256];
    uint32_t dk_pad = 1U;
    uint32_t dv_pad = 1U;
    uint64_t seed_k = 0U;
    uint64_t seed_v = 0U;

    if (use_tq) {
        if (hd > 256U || vhd > 256U) {
            asmie_fs_memzero(out, (size_t)vhd * sizeof(float));
            return;
        }
        while (dk_pad < hd && dk_pad < 256U) dk_pad <<= 1U;
        while (dv_pad < vhd && dv_pad < 256U) dv_pad <<= 1U;
        seed_k = (tq_seed ^ ((uint64_t)layer_idx * UINT64_C(0x9E3779B97F4A7C15))) ^
                 (uint64_t)kv_head_idx;
        seed_v = (tq_seed ^ ((uint64_t)layer_idx * UINT64_C(0x9E3779B97F4A7C15)) ^
                  UINT64_C(0xBF58476D1CE4E5B9)) ^
                 (uint64_t)kv_head_idx;
        asmie_fs_memzero(q_rot, (size_t)dk_pad * sizeof(float));
        asmie_fs_memcpy(q_rot, q, (size_t)hd * sizeof(float));
        (void)asmie_fwht_f32(q_rot, dk_pad, seed_k);
        asmie_fs_memzero(o_acc, (size_t)dv_pad * sizeof(float));
    } else {
        asmie_fs_memzero(out, (size_t)vhd * sizeof(float));
    }

    float max_s = -3.402823466e+38f;
    float sum_e = 0.0f;
    int   first = 1;
    uint32_t total_slots = prefix_len + n_tree_nodes;
    uint32_t s, d;

    for (s = p_start; s < total_slots; s++) {
        if (s >= prefix_len) {
            uint32_t bit = s - prefix_len;
            if (((node_mask >> bit) & 1U) == 0U) {
                continue;
            }
        }
        const uint8_t *kp = k_head + (size_t)s * kv->token_stride_k;
        const uint8_t *vp = v_head + (size_t)s * kv->token_stride_v;
        float score = 0.0f;

        if (use_tq) {
            score = asmie_turboquant_dot_3bit(q_rot, kp, dk_pad) * scale;
            if (softcap > 0.0f) {
                score = softcap * asmie_fs_tanhf(score / softcap);
            }
            (void)asmie_turboquant_unpack_3bit(v_tmp, vp, dv_pad);
            if (first) {
                max_s = score;
                sum_e = 1.0f;
                asmie_fs_memcpy(o_acc, v_tmp, (size_t)dv_pad * sizeof(float));
                first = 0;
            } else if (score > max_s) {
                float corr = asmie_fs_expf(max_s - score);
                sum_e = sum_e * corr + 1.0f;
                for (d = 0U; d < dv_pad; d++) {
                    o_acc[d] = o_acc[d] * corr + v_tmp[d];
                }
                max_s = score;
            } else {
                float w = asmie_fs_expf(score - max_s);
                sum_e += w;
                kops->vec_fma_scale_f32(o_acc, v_tmp, (size_t)dv_pad, w);
            }
            continue;
        }

        if (kv->kv_dtype == ASMIE_DTYPE_F32) {
            kops->vec_dot_f32(&score, (const float *)(const void *)kp, q, (size_t)hd);
        } else if (kv->kv_dtype == ASMIE_DTYPE_F16) {
            kops->vec_dot_f16(&score, (const asmie_f16_t *)(const void *)kp, q, (size_t)hd);
        } else if (kv->kv_dtype == ASMIE_DTYPE_I8) {
            const int8_t *ki = (const int8_t *)kp;
            float sc = k_sc ? k_sc[s] : 1.0f;
            float dot = 0.0f;
            for (d = 0U; d < hd; d++) {
                dot += (float)ki[d] * q[d];
            }
            score = dot * sc;
        } else {
            dequant_row_any(kops, kv->kv_dtype, k_tmp, kp, (size_t)hd);
            kops->vec_dot_f32(&score, k_tmp, q, (size_t)hd);
        }

        score *= scale;
        if (softcap > 0.0f) {
            score = softcap * asmie_fs_tanhf(score / softcap);
        }

        const float *v_ptr = v_tmp;
        if (kv->kv_dtype == ASMIE_DTYPE_F32) {
            v_ptr = (const float *)(const void *)vp;
        } else if (kv->kv_dtype == ASMIE_DTYPE_I8) {
            const int8_t *vi = (const int8_t *)vp;
            float sc = v_sc ? v_sc[s] : 1.0f;
            for (d = 0U; d < vhd; d++) {
                v_tmp[d] = (float)vi[d] * sc;
            }
        } else {
            dequant_row_any(kops, kv->kv_dtype, v_tmp, vp, (size_t)vhd);
        }

        if (first) {
            max_s = score;
            sum_e = 1.0f;
            asmie_fs_memcpy(out, v_ptr, (size_t)vhd * sizeof(float));
            first = 0;
        } else if (score > max_s) {
            float corr = asmie_fs_expf(max_s - score);
            sum_e = sum_e * corr + 1.0f;
            for (d = 0U; d < vhd; d++) {
                out[d] = out[d] * corr + v_ptr[d];
            }
            max_s = score;
        } else {
            float w = asmie_fs_expf(score - max_s);
            sum_e += w;
            kops->vec_fma_scale_f32(out, v_ptr, (size_t)vhd, w);
        }
    }

    if (use_tq) {
        if (sum_e > 0.0f) {
            float inv_l = 1.0f / sum_e;
            for (d = 0U; d < dv_pad; d++) o_acc[d] *= inv_l;
        }
        (void)asmie_fwht_f32(o_acc, dv_pad, seed_v);
        asmie_fs_memcpy(out, o_acc, (size_t)vhd * sizeof(float));
    } else if (sum_e > 0.0f) {
        float inv_l = 1.0f / sum_e;
        for (d = 0U; d < vhd; d++) {
            out[d] *= inv_l;
        }
    }
}

typedef struct batch_attn_job_s {
    const asmie_kops_t     *kops;
    const asmie_kops_v5_t  *kops_v5;
    const asmie_kv_cache_t *kv;
    uint32_t                layer_idx;
    uint32_t                n_heads;
    uint32_t                q_dim;
    uint32_t                o_in_dim;
    const uint32_t         *seq_lens;
    const uint32_t         *ring_heads;
    uint32_t                sliding_window;
    uint64_t                tq_seed;
    int                     use_tq;
    uint32_t                tree_prefix_len;
    uint32_t                tree_n_nodes;
    const uint32_t         *tree_mask;
    float                   scale;
    float                   softcap;
    const float            *batch_q;
    float                  *batch_out;
} batch_attn_job_t;

static void batch_attn_worker(uint32_t tid, uint32_t n_threads,
                              size_t start, size_t end, void *user_ctx) {
    ASMIE_UNUSED(tid);
    ASMIE_UNUSED(n_threads);
    const batch_attn_job_t *j = (const batch_attn_job_t *)user_ctx;
    float local_scratch[256];
    float *scratch = (j->kv->v_head_dim <= 256U) ? local_scratch : NULL;
    size_t idx;

    for (idx = start; idx < end; idx++) {
        uint32_t t    = (uint32_t)(idx / (size_t)j->n_heads);
        uint32_t h    = (uint32_t)(idx % (size_t)j->n_heads);
        uint32_t kv_h = (uint32_t)(((size_t)h * (size_t)j->kv->n_kv_heads) / (size_t)j->n_heads);

        const float *q_ptr = j->batch_q   + (size_t)t * (size_t)j->q_dim    + (size_t)h * (size_t)j->kv->head_dim;
        float       *o_ptr = j->batch_out + (size_t)t * (size_t)j->o_in_dim + (size_t)h * (size_t)j->kv->v_head_dim;

        if (j->tree_mask != NULL) {
            uint32_t mask_t    = j->tree_mask[t];
            uint32_t contig    = (t < 31U) ? ((UINT32_C(1) << (t + 1U)) - 1U) : UINT32_MAX;
            if (mask_t != contig) {
                tree_attn_head_masked(j->kops, j->kv, j->layer_idx, kv_h,
                                      j->tree_prefix_len, j->tree_n_nodes, mask_t,
                                      j->sliding_window, j->tq_seed, j->use_tq,
                                      j->scale, j->softcap, q_ptr, o_ptr);
                continue;
            }
        }

        if (j->use_tq) {
            asmie_kv_attn_head_tq(j->kv, j->layer_idx, kv_h,
                                  j->seq_lens[t], j->ring_heads[t],
                                  j->sliding_window, j->tq_seed,
                                  j->scale, j->softcap, q_ptr, o_ptr);
            continue;
        }

        asmie_attn_params_t ap;
        asmie_kv_fill_attn_params(j->kv, j->layer_idx, kv_h,
                                  j->seq_lens[t], j->ring_heads[t],
                                  j->scale, j->softcap, scratch, &ap);
        attn_apply_sliding_window(&ap, j->sliding_window);
        dispatch_flash_attn_head_v5(j->kops, j->kops_v5, o_ptr, q_ptr, &ap);
    }
}

/* act_q_mode: 0 = unquantized, 1 = Q8_0 valid, 2 = Q8_K valid, 3 = TQ1_58 LUT valid */
static asmie_status_t dispatch_batch_proj_ex(asmie_ctx_t *ctx,
                                             float *c_out,
                                             const asmie_tensor_t *W,
                                             const float *a_f32,
                                             void *a_q8_buf,
                                             int *act_q_mode,
                                             uint32_t B,
                                             uint32_t n_out,
                                             uint32_t k_in,
                                             int c_can_pad) {
    const asmie_ctx_layout_t *lay = ctx_get_layout(ctx);
    const asmie_kops_v5_t    *v5  = (lay && lay->v5_ext) ? &lay->v5_ext->kops_v5 : NULL;

    if (weight_supports_tiled_gemm(v5, W, k_in) && B > 1U) {
        const void *a_ptr     = a_f32;
        size_t      lda_b     = (size_t)k_in * sizeof(float);
        int         lut_tiled = tensor_is_lut_tiled(W);
        uint32_t    eff_m     = B;

        if (W->dtype == ASMIE_DTYPE_Q8_0 || W->dtype == ASMIE_DTYPE_Q4_0) {
            size_t q8_row = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, (size_t)k_in);
            if (*act_q_mode != 1) {
                uint32_t t;
                for (t = 0U; t < B; t++) {
                    ctx->kops.quantize_row_q8_0((uint8_t *)a_q8_buf + (size_t)t * q8_row,
                                                a_f32 + (size_t)t * (size_t)k_in,
                                                (size_t)k_in);
                }
                *act_q_mode = 1;
            }
            /* Eliminate M-tail weight re-reads in SIMD tiled GEMMs (e.g. B=6,7 -> M=8
             * single weight pass instead of 2-3x DRAM passes!) when caller scratch has slack */
            if (c_can_pad && lay && lay->max_batch_tokens >= 8U) {
                uint32_t pad_m = B;
                if (W->dtype == ASMIE_DTYPE_Q4_0) {
                    if (B == 3U) {
                        pad_m = 4U;
                    } else if (B == 6U || B == 7U) {
                        pad_m = 8U;
                    } else if (B == 11U) {
                        pad_m = 12U;
                    } else if (B == 14U || B == 15U) {
                        pad_m = 16U;
                    }
                } else if (W->dtype == ASMIE_DTYPE_Q8_0) {
                    if (B >= 3U && B < 8U) {
                        pad_m = 8U;
                    } else if (B >= 11U && B < 16U) {
                        pad_m = 16U;
                    }
                }
                if (pad_m > B && pad_m <= lay->max_batch_tokens) {
                    uint32_t pt;
                    for (pt = B; pt < pad_m; pt++) {
                        asmie_fs_memcpy((uint8_t *)a_q8_buf + (size_t)pt * q8_row,
                                        a_q8_buf, q8_row);
                    }
                    eff_m = pad_m;
                }
            }
            a_ptr = a_q8_buf;
            lda_b = q8_row;
        } else if (W->dtype == ASMIE_DTYPE_Q4_K || W->dtype == ASMIE_DTYPE_Q6_K) {
            size_t q8k_row = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_K, (size_t)k_in);
            if (*act_q_mode != 2) {
                uint32_t t;
                for (t = 0U; t < B; t++) {
                    ctx->kops.quantize_row_q8_k((uint8_t *)a_q8_buf + (size_t)t * q8k_row,
                                                a_f32 + (size_t)t * (size_t)k_in,
                                                (size_t)k_in);
                }
                *act_q_mode = 2;
            }
            a_ptr = a_q8_buf;
            lda_b = q8k_row;
        } else if (lut_tiled) {
            size_t lut_row = (((size_t)k_in + ASMIE_QK_TQ1_58 - 1U) / ASMIE_QK_TQ1_58) *
                             sizeof(asmie_lut_block_tq1_58_t);
            if (*act_q_mode != 3) {
                uint32_t t;
                for (t = 0U; t < B; t++) {
                    ctx->kops.lut_build_tq1_58((uint8_t *)a_q8_buf + (size_t)t * lut_row,
                                               a_f32 + (size_t)t * (size_t)k_in,
                                               (size_t)k_in);
                }
                *act_q_mode = 3;
            }
            a_ptr = a_q8_buf;
            lda_b = lut_row;
        }

        size_t ldb_b = lut_tiled
                           ? ((((size_t)k_in + ASMIE_QK_TQ1_58 - 1U) / ASMIE_QK_TQ1_58) *
                              sizeof(asmie_tile_tq1_58_t))
                           : ((W->nb[1] > 0U)
                                  ? W->nb[1]
                                  : asmie_dtype_row_bytes(W->dtype, (size_t)k_in));
        uint32_t col_block = 16U; /* 64B cacheline aligned + exact 6x16/4x4 & TQ1_58 tile */
        size_t   n_blocks  = ((size_t)n_out + (size_t)col_block - 1U) / (size_t)col_block;

        gemm_job_t gj;
        gj.kops      = &ctx->kops;
        gj.kops_v5   = v5;
        gj.dtype_b   = W->dtype;
        gj.lut_tiled = lut_tiled;
        gj.c_base    = c_out;
        gj.a_base    = a_ptr;
        gj.b_base    = (const uint8_t *)W->data;
        gj.m_tokens  = eff_m;
        gj.n_total   = n_out;
        gj.col_block = col_block;
        gj.k         = k_in;
        gj.ldc_bytes = (uint64_t)n_out * sizeof(float);
        gj.lda_bytes = (uint64_t)lda_b;
        gj.ldb_bytes = (uint64_t)ldb_b;

#if !ASMIE_NO_THREADS
        if (ctx->tp && n_blocks >= 2U) {
            asmie_parallel_for(ctx->tp, n_blocks, 1U, gemm_col_worker, &gj);
        } else
#endif
        {
            gemm_col_worker(0U, 1U, 0U, n_blocks, &gj);
        }
        return ASMIE_OK;
    }

    /* Safe fallback to per-token matvec for non-tiled dtypes (F16, BF16, Q4_1, etc.) */
    uint32_t t;
    for (t = 0U; t < B; t++) {
        act_state_t as;
        as.x_f32      = a_f32 + (size_t)t * (size_t)k_in;
        as.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
        as.has_q8_0   = 0;
        as.has_q8_k   = 0;
        as.has_tq_lut = 0;
        asmie_status_t st = dispatch_matvec(ctx, c_out + (size_t)t * (size_t)n_out,
                                            W, &as, (size_t)n_out, (size_t)k_in);
        if (st != ASMIE_OK) return st;
    }
    return ASMIE_OK;
}

static asmie_status_t dispatch_batch_proj(asmie_ctx_t *ctx,
                                          float *c_out,
                                          const asmie_tensor_t *W,
                                          const float *a_f32,
                                          void *a_q8_buf,
                                          int *act_q_mode,
                                          uint32_t B,
                                          uint32_t n_out,
                                          uint32_t k_in) {
    return dispatch_batch_proj_ex(ctx, c_out, W, a_f32, a_q8_buf, act_q_mode,
                                  B, n_out, k_in, 0);
}

/* Zero-malloc Token-Grouped Batched Sparse MoE Prefill (Tiled GEMM per active expert!) */
static asmie_status_t run_moe_batch_layer(asmie_ctx_t *ctx,
                                          const asmie_ctx_layout_t *lay,
                                          const asmie_layer_weights_t *lw,
                                          uint32_t B) {
    const asmie_model_config_t *cfg = &ctx->model->cfg;
    uint32_t H       = cfg->hidden_size;
    uint32_t n_exp   = cfg->n_experts;
    uint32_t k_act   = (cfg->n_experts_used > 0U && cfg->n_experts_used <= n_exp)
                           ? cfg->n_experts_used : 1U;
    uint32_t exp_ffn = (cfg->expert_ffn_dim > 0U) ? cfg->expert_ffn_dim : lay->ffn_dim;
    float   *router  = (float *)lay_ptr(lay, LBUF_MOE_ROUTER);
    float   *exp_out = (float *)lay_ptr(lay, LBUF_MOE_EXP_OUT);
    int      can_grp_gemm = (lay->q_dim >= H && exp_ffn <= lay->ffn_dim) ? 1 : 0;

    if (k_act > 32U) k_act = 32U;
    if (B > 64U) return ASMIE_ERR_BOUNDS;

    uint32_t top_idx[64][32];
    float    top_val[64][32];
    uint32_t t, ki, ei;

    /* 1. Compute router top-K assignments for all B tokens */
    for (t = 0U; t < B; t++) {
        act_state_t as_r;
        as_r.x_f32      = lay->batch_xb + (size_t)t * (size_t)H;
        as_r.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
        as_r.has_q8_0   = 0;
        as_r.has_q8_k   = 0;
        as_r.has_tq_lut = 0;
        asmie_status_t st = dispatch_matvec(ctx, router, &lw->moe_router_w, &as_r,
                                            (size_t)n_exp, (size_t)H);
        if (st != ASMIE_OK) return st;
        ctx->kops.softmax_f32(router, router, (size_t)n_exp);

        float w_sum = 0.0f;
        for (ki = 0U; ki < k_act; ki++) {
            uint32_t best_e = 0U;
            float    best_v = -1e30f;
            for (ei = 0U; ei < n_exp; ei++) {
                int used = 0;
                uint32_t prev;
                for (prev = 0U; prev < ki; prev++) {
                    if (top_idx[t][prev] == ei) {
                        used = 1;
                        break;
                    }
                }
                if (!used && router[ei] > best_v) {
                    best_v = router[ei];
                    best_e = ei;
                }
            }
            top_idx[t][ki] = best_e;
            top_val[t][ki] = best_v;
            w_sum += best_v;
            if (lay->v5_ext && lay->v5_ext->moe_hot_hits && best_e < n_exp) {
                lay->v5_ext->moe_hot_hits[best_e]++;
            }
        }
        if (w_sum > 0.0f) {
            float inv_w = 1.0f / w_sum;
            for (ki = 0U; ki < k_act; ki++) {
                top_val[t][ki] *= inv_w;
            }
        }
    }

    /* 2. Token-grouped dispatch per expert: tiled GEMM when >= 2 tokens hit expert `ei`! */
    for (ei = 0U; ei < n_exp; ei++) {
        uint8_t  grp_tok[64];
        float    grp_wt[64];
        uint32_t G = 0U;
        for (t = 0U; t < B; t++) {
            for (ki = 0U; ki < k_act; ki++) {
                if (top_idx[t][ki] == ei) {
                    grp_tok[G] = (uint8_t)t;
                    grp_wt[G]  = top_val[t][ki];
                    G++;
                    break;
                }
            }
        }
        if (G == 0U) {
            continue;
        }
        const asmie_moe_expert_t *ex = &lw->experts[ei];
        if (G >= 2U && can_grp_gemm) {
            /* Gather G input rows into lay->batch_q (dead after attention, >= B*H floats!) */
            uint32_t g;
            for (g = 0U; g < G; g++) {
                asmie_fs_memcpy(lay->batch_q + (size_t)g * (size_t)H,
                                lay->batch_xb + (size_t)grp_tok[g] * (size_t)H,
                                (size_t)H * sizeof(float));
            }
            int qm = 0;
            asmie_status_t st;
            if (asmie_tensor_is_valid(&ex->w_gate)) {
                st = dispatch_batch_proj(ctx, lay->batch_ffn_a, &ex->w_gate, lay->batch_q,
                                         lay->batch_q8, &qm, G, exp_ffn, H);
                if (st != ASMIE_OK) return st;
                st = dispatch_batch_proj(ctx, lay->batch_ffn_b, &ex->w_up, lay->batch_q,
                                         lay->batch_q8, &qm, G, exp_ffn, H);
                if (st != ASMIE_OK) return st;
                for (g = 0U; g < G; g++) {
                    float *ga = lay->batch_ffn_a + (size_t)g * (size_t)exp_ffn;
                    float *up = lay->batch_ffn_b + (size_t)g * (size_t)exp_ffn;
                    if (cfg->act_type == ASMIE_ACT_SWIGLU || cfg->act_type == ASMIE_ACT_SILU) {
                        ctx->kops.swiglu_f32(ga, ga, up, (size_t)exp_ffn);
                    } else if (cfg->act_type == ASMIE_ACT_GEGLU || cfg->act_type == ASMIE_ACT_GELU) {
                        ctx->kops.geglu_f32(ga, ga, up, (size_t)exp_ffn);
                    } else {
                        uint32_t i;
                        ctx->kops.relu2_f32(ga, ga, (size_t)exp_ffn);
                        for (i = 0U; i < exp_ffn; i++) ga[i] *= up[i];
                    }
                }
            } else {
                st = dispatch_batch_proj(ctx, lay->batch_ffn_a, &ex->w_up, lay->batch_q,
                                         lay->batch_q8, &qm, G, exp_ffn, H);
                if (st != ASMIE_OK) return st;
                for (g = 0U; g < G; g++) {
                    float *ga = lay->batch_ffn_a + (size_t)g * (size_t)exp_ffn;
                    if (cfg->act_type == ASMIE_ACT_GELU || cfg->act_type == ASMIE_ACT_GEGLU) {
                        ctx->kops.gelu_f32(ga, ga, (size_t)exp_ffn);
                    } else if (cfg->act_type == ASMIE_ACT_RELU2) {
                        ctx->kops.relu2_f32(ga, ga, (size_t)exp_ffn);
                    } else {
                        ctx->kops.silu_f32(ga, ga, (size_t)exp_ffn);
                    }
                }
            }
            qm = 0;
            st = dispatch_batch_proj(ctx, lay->batch_q, &ex->w_down, lay->batch_ffn_a,
                                     lay->batch_q8, &qm, G, H, exp_ffn);
            if (st != ASMIE_OK) return st;
            for (g = 0U; g < G; g++) {
                ctx->kops.vec_fma_scale_f32(lay->batch_x + (size_t)grp_tok[g] * (size_t)H,
                                            lay->batch_q + (size_t)g * (size_t)H,
                                            (size_t)H, grp_wt[g]);
            }
        } else {
            uint32_t g;
            for (g = 0U; g < G; g++) {
                act_state_t as_ex;
                as_ex.x_f32      = lay->batch_xb + (size_t)grp_tok[g] * (size_t)H;
                as_ex.q_buf      = lay_ptr(lay, LBUF_MOE_ACT_Q);
                if (!as_ex.q_buf) as_ex.q_buf = lay_ptr(lay, LBUF_ACT_QUANT);
                as_ex.has_q8_0   = 0;
                as_ex.has_q8_k   = 0;
                as_ex.has_tq_lut = 0;
                asmie_status_t st = run_dense_ffn(ctx, lay, &ex->w_gate, &ex->w_up, &ex->w_down,
                                                  NULL, NULL, NULL, NULL,
                                                  &as_ex, exp_out, exp_ffn, H, NULL);
                if (st != ASMIE_OK) return st;
                ctx->kops.vec_fma_scale_f32(lay->batch_x + (size_t)grp_tok[g] * (size_t)H,
                                            exp_out, (size_t)H, grp_wt[g]);
            }
        }
    }

    /* 3. Always-active shared experts (batched tiled GEMM across all B tokens!) */
    if (cfg->n_shared_experts > 0U && lw->shared_experts) {
        uint32_t se;
        for (se = 0U; se < cfg->n_shared_experts; se++) {
            const asmie_moe_expert_t *ex = &lw->shared_experts[se];
            uint32_t sh_ffn = (ex->w_down.ne[0] > 0U) ? ex->w_down.ne[0] : exp_ffn;
            if (B >= 2U && lay->q_dim >= H && sh_ffn <= lay->ffn_dim) {
                int qm = 0;
                asmie_status_t st;
                if (asmie_tensor_is_valid(&ex->w_gate)) {
                    st = dispatch_batch_proj(ctx, lay->batch_ffn_a, &ex->w_gate, lay->batch_xb,
                                             lay->batch_q8, &qm, B, sh_ffn, H);
                    if (st != ASMIE_OK) return st;
                    st = dispatch_batch_proj(ctx, lay->batch_ffn_b, &ex->w_up, lay->batch_xb,
                                             lay->batch_q8, &qm, B, sh_ffn, H);
                    if (st != ASMIE_OK) return st;
                    for (t = 0U; t < B; t++) {
                        float *ga = lay->batch_ffn_a + (size_t)t * (size_t)sh_ffn;
                        float *up = lay->batch_ffn_b + (size_t)t * (size_t)sh_ffn;
                        if (cfg->act_type == ASMIE_ACT_SWIGLU || cfg->act_type == ASMIE_ACT_SILU) {
                            ctx->kops.swiglu_f32(ga, ga, up, (size_t)sh_ffn);
                        } else if (cfg->act_type == ASMIE_ACT_GEGLU || cfg->act_type == ASMIE_ACT_GELU) {
                            ctx->kops.geglu_f32(ga, ga, up, (size_t)sh_ffn);
                        } else {
                            uint32_t i;
                            ctx->kops.relu2_f32(ga, ga, (size_t)sh_ffn);
                            for (i = 0U; i < sh_ffn; i++) ga[i] *= up[i];
                        }
                    }
                } else {
                    st = dispatch_batch_proj(ctx, lay->batch_ffn_a, &ex->w_up, lay->batch_xb,
                                             lay->batch_q8, &qm, B, sh_ffn, H);
                    if (st != ASMIE_OK) return st;
                    for (t = 0U; t < B; t++) {
                        float *ga = lay->batch_ffn_a + (size_t)t * (size_t)sh_ffn;
                        if (cfg->act_type == ASMIE_ACT_GELU || cfg->act_type == ASMIE_ACT_GEGLU) {
                            ctx->kops.gelu_f32(ga, ga, (size_t)sh_ffn);
                        } else if (cfg->act_type == ASMIE_ACT_RELU2) {
                            ctx->kops.relu2_f32(ga, ga, (size_t)sh_ffn);
                        } else {
                            ctx->kops.silu_f32(ga, ga, (size_t)sh_ffn);
                        }
                    }
                }
                qm = 0;
                st = dispatch_batch_proj(ctx, lay->batch_q, &ex->w_down, lay->batch_ffn_a,
                                         lay->batch_q8, &qm, B, H, sh_ffn);
                if (st != ASMIE_OK) return st;
                for (t = 0U; t < B; t++) {
                    ctx->kops.vec_add_f32(lay->batch_x + (size_t)t * (size_t)H,
                                          lay->batch_x + (size_t)t * (size_t)H,
                                          lay->batch_q + (size_t)t * (size_t)H,
                                          (size_t)H);
                }
            } else {
                for (t = 0U; t < B; t++) {
                    act_state_t as_ex;
                    as_ex.x_f32      = lay->batch_xb + (size_t)t * (size_t)H;
                    as_ex.q_buf      = lay_ptr(lay, LBUF_MOE_ACT_Q);
                    if (!as_ex.q_buf) as_ex.q_buf = lay_ptr(lay, LBUF_ACT_QUANT);
                    as_ex.has_q8_0   = 0;
                    as_ex.has_q8_k   = 0;
                    as_ex.has_tq_lut = 0;
                    asmie_status_t st = run_dense_ffn(ctx, lay, &ex->w_gate, &ex->w_up, &ex->w_down,
                                                      NULL, NULL, NULL, NULL,
                                                      &as_ex, exp_out, sh_ffn, H, NULL);
                    if (st != ASMIE_OK) return st;
                    ctx->kops.vec_add_f32(lay->batch_x + (size_t)t * (size_t)H,
                                          lay->batch_x + (size_t)t * (size_t)H,
                                          exp_out, (size_t)H);
                }
            }
        }
    }
    return ASMIE_OK;
}

static int can_use_batch_prefill(const asmie_ctx_t *ctx,
                                 const asmie_ctx_layout_t *lay) {
    const asmie_model_config_t *cfg = &ctx->model->cfg;
    if (lay->max_batch_tokens <= 1U || !lay->batch_x) {
        return 0;
    }
    if (lay->q_dim < cfg->hidden_size && lay->ffn_dim < cfg->hidden_size) {
        return 0;
    }
    if (lay->has_mla || lay->has_ssm || lay->has_deltanet || lay->has_wqkv) {
        return 0;
    }
    if ((cfg->flags & ASMIE_MODEL_FLAG_STREAM_LAYERS) != 0U) {
        return 0;
    }
    return 1;
}

/* Unified Batched Tiled-GEMM Forward Core:
 *   emit_mode == 0 : emit last-token logits only (-> ctx->logits)
 *   emit_mode == 1 : emit ALL [n_tokens, vocab_size] logits (-> logits_mat_out)
 *   emit_mode == 2 : run layers ONLY (leave post-layer hidden states in lay->batch_x[0..B-1])
 *   tree_mask != NULL : evaluate <= 16 speculative tree nodes in ONE pass with ancestor mask! */
static asmie_status_t eval_batch_core(asmie_ctx_t *ctx,
                                      const int32_t *tokens,
                                      uint32_t n_tokens,
                                      uint32_t pos0,
                                      const uint32_t *tree_depths,
                                      const uint32_t *tree_mask,
                                      int emit_mode,
                                      float *logits_mat_out,
                                      float **last_logits_out) {
    const asmie_model_t        *model = ctx->model;
    const asmie_model_config_t *cfg   = &model->cfg;
    const asmie_ctx_layout_t   *lay   = ctx_get_layout(ctx);
    const asmie_kops_v5_t      *v5    = (lay && lay->v5_ext) ? &lay->v5_ext->kops_v5 : NULL;
    const asmie_lora_t         *attached_lora = (const asmie_lora_t *)ctx->attached_lora;
    int      use_tq     = ((ctx->params.flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U) ? 1 : 0;
    uint32_t H          = cfg->hidden_size;
    uint32_t ffn_dim    = (cfg->intermediate_size > 0U) ? cfg->intermediate_size : lay->ffn_dim;
    uint32_t o_in_dim   = lay->n_heads * lay->v_head_dim;
    uint32_t offset_tok = 0U;
    int      prof       = ctx_prof_enabled(ctx);
    prof_stamp_t ps;

    if (tree_mask != NULL && (n_tokens > 16U || n_tokens > lay->max_batch_tokens)) {
        return ASMIE_ERR_BOUNDS;
    }
    if (emit_mode == 2 && n_tokens > lay->max_batch_tokens) {
        return ASMIE_ERR_BOUNDS;
    }

    while (offset_tok < n_tokens) {
        uint32_t B = n_tokens - offset_tok;
        if (B > lay->max_batch_tokens) {
            B = lay->max_batch_tokens;
        }
        if (B > 64U) {
            B = 64U;
        }
        int is_last_chunk = (offset_tok + B == n_tokens);
        uint32_t t;

        /* 1. Embed chunk [0..B-1] into batch_x[B, H] */
        ps = prof_begin(prof);
        for (t = 0U; t < B; t++) {
            int32_t tok = tokens[offset_tok + t];
            if (tok < 0 || (uint32_t)tok >= cfg->vocab_size) {
                return ASMIE_ERR_BOUNDS;
            }
            float *xt = lay->batch_x + (size_t)t * (size_t)H;
            asmie_status_t st = embed_lookup_row(ctx, &model->tok_emb, (uint32_t)tok, xt, H);
            if (st != ASMIE_OK) return st;
            if ((cfg->flags & ASMIE_MODEL_FLAG_SCALE_EMB) != 0U) {
                float sc = asmie_fs_sqrtf((float)H);
                uint32_t i;
                for (i = 0U; i < H; i++) xt[i] *= sc;
            }
            if (asmie_tensor_is_valid(&model->pos_emb) && model->pos_emb.ne[1] > 0U) {
                uint32_t p  = tree_depths ? (pos0 + tree_depths[t]) : (pos0 + offset_tok + t);
                uint32_t pc = (p < model->pos_emb.ne[1]) ? p : (model->pos_emb.ne[1] - 1U);
                float *tmp  = (float *)lay_ptr(lay, LBUF_XB);
                st = embed_lookup_row(ctx, &model->pos_emb, pc, tmp, H);
                if (st != ASMIE_OK) return st;
                ctx->kops.vec_add_f32(xt, xt, tmp, (size_t)H);
            }
        }
        prof_end(prof, &ctx->op_profile.other, ps);

        /* Pre-resolve KV write slots & causal snapshots for tokens 0..B-1 in this chunk */
        uint32_t phys_slots[64];
        uint32_t seq_lens[64];
        uint32_t ring_heads[64];
        int      chunk_has_ring_wrap = 0;
        {
            asmie_kv_cache_t sim_kv = ctx->kv;
            if (sim_kv.sink_len > 0U &&
                (sim_kv.seq_len + B > sim_kv.max_seq_len ||
                 sim_kv.total_seen + (uint64_t)B > (uint64_t)sim_kv.max_seq_len)) {
                chunk_has_ring_wrap = 1;
            }
            for (t = 0U; t < B; t++) {
                uint32_t p = pos0 + offset_tok + t;
                asmie_status_t st = asmie_kv_resolve_write_slot(
                    &sim_kv, p, &phys_slots[t], &seq_lens[t], &ring_heads[t]);
                if (st != ASMIE_OK) return st;
                asmie_kv_commit_slot(&sim_kv, p, seq_lens[t], ring_heads[t]);
            }
        }

        /* 2. Layer loop with Multi-Threaded Tiled GEMM projections! */
        uint32_t l;
        for (l = 0U; l < cfg->n_layers; l++) {
            const asmie_layer_weights_t *lw = &model->layers[l];
            const asmie_lora_layer_t    *ll =
                (attached_lora && attached_lora->layers && l < attached_lora->n_layers)
                    ? &attached_lora->layers[l] : NULL;
            int has_wo_gate = asmie_tensor_is_valid(&lw->wo_gate) ? 1 : 0;
            asmie_status_t st;
            int act_q_mode = 0;

            /* Pre-attention norm across B tokens (fused Q8_0 or Q8_K when applicable!) */
            int fuse_b_attn_q8 =
                (ctx->params.enable_fused_ops != 0U) &&
                (ll == NULL) && !has_wo_gate &&
                (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
                asmie_tensor_is_valid(&lw->attn_norm_w) &&
                lw->attn_norm_w.dtype == ASMIE_DTYPE_F32 &&
                lw->attn_norm_w.data != NULL &&
                (H % 32U) == 0U &&
                (lw->wq.dtype == ASMIE_DTYPE_Q8_0 || lw->wq.dtype == ASMIE_DTYPE_Q4_0) &&
                (lw->wk.dtype == ASMIE_DTYPE_Q8_0 || lw->wk.dtype == ASMIE_DTYPE_Q4_0) &&
                (lw->wv.dtype == ASMIE_DTYPE_Q8_0 || lw->wv.dtype == ASMIE_DTYPE_Q4_0);

            int fuse_b_attn_q8k =
                !fuse_b_attn_q8 &&
                (ctx->params.enable_fused_ops != 0U) &&
                (ll == NULL) && !has_wo_gate &&
                v5 && v5->rmsnorm_quant_q8_k &&
                (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
                asmie_tensor_is_valid(&lw->attn_norm_w) &&
                lw->attn_norm_w.dtype == ASMIE_DTYPE_F32 &&
                lw->attn_norm_w.data != NULL &&
                (H % ASMIE_QK_K) == 0U &&
                weight_supports_tiled_gemm(v5, &lw->wq, H) &&
                weight_supports_tiled_gemm(v5, &lw->wk, H) &&
                weight_supports_tiled_gemm(v5, &lw->wv, H) &&
                (lw->wq.dtype == ASMIE_DTYPE_Q4_K || lw->wq.dtype == ASMIE_DTYPE_Q6_K) &&
                (lw->wk.dtype == ASMIE_DTYPE_Q4_K || lw->wk.dtype == ASMIE_DTYPE_Q6_K) &&
                (lw->wv.dtype == ASMIE_DTYPE_Q4_K || lw->wv.dtype == ASMIE_DTYPE_Q6_K);

            ps = prof_begin(prof);
            if (fuse_b_attn_q8) {
                size_t q8_row = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, (size_t)H);
                for (t = 0U; t < B; t++) {
                    ctx->kops.rmsnorm_quant_q8_0(
                        (uint8_t *)lay->batch_q8 + (size_t)t * q8_row,
                        lay->batch_x + (size_t)t * (size_t)H,
                        (const float *)lw->attn_norm_w.data,
                        (size_t)H, lay->norm_eps);
                }
                act_q_mode = 1;
            } else if (fuse_b_attn_q8k) {
                size_t q8k_row = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_K, (size_t)H);
                for (t = 0U; t < B; t++) {
                    v5->rmsnorm_quant_q8_k(
                        (uint8_t *)lay->batch_q8 + (size_t)t * q8k_row,
                        lay->batch_x + (size_t)t * (size_t)H,
                        (const float *)lw->attn_norm_w.data,
                        (size_t)H, lay->norm_eps);
                }
                act_q_mode = 2;
            } else {
                for (t = 0U; t < B; t++) {
                    apply_norm_f32(ctx, lay,
                                   lay->batch_xb + (size_t)t * (size_t)H,
                                   lay->batch_x  + (size_t)t * (size_t)H,
                                   &lw->attn_norm_w, &lw->attn_norm_b,
                                   (size_t)H, cfg->norm_type, lay->norm_eps);
                }
            }
            prof_end(prof, &ctx->op_profile.norm, ps);

            /* Tiled GEMM for Q, K, V */
            ps = prof_begin(prof);
            st = dispatch_batch_proj_ex(ctx, lay->batch_q, &lw->wq, lay->batch_xb,
                                        lay->batch_q8, &act_q_mode, B, lay->q_dim, H, 1);
            if (st != ASMIE_OK) return st;
            st = dispatch_batch_proj_ex(ctx, lay->batch_k, &lw->wk, lay->batch_xb,
                                        lay->batch_q8, &act_q_mode, B, lay->kv_dim, H, 1);
            if (st != ASMIE_OK) return st;
            st = dispatch_batch_proj_ex(ctx, lay->batch_v, &lw->wv, lay->batch_xb,
                                        lay->batch_q8, &act_q_mode, B, lay->v_dim, H, 1);
            if (st != ASMIE_OK) return st;

            if (ll && attached_lora) {
                for (t = 0U; t < B; t++) {
                    const float *xbt = lay->batch_xb + (size_t)t * (size_t)H;
                    if (ll->wq_a && ll->wq_b &&
                        lay->q_dim == attached_lora->hidden_size && H == attached_lora->hidden_size) {
                        lora_apply_delta(ctx, lay->batch_q + (size_t)t * (size_t)lay->q_dim,
                                         xbt, ll->wq_a, ll->wq_b, lay->q_dim, H);
                    }
                    if (ll->wk_a && ll->wk_b &&
                        lay->kv_dim == attached_lora->kv_dim && H == attached_lora->hidden_size) {
                        lora_apply_delta(ctx, lay->batch_k + (size_t)t * (size_t)lay->kv_dim,
                                         xbt, ll->wk_a, ll->wk_b, lay->kv_dim, H);
                    }
                    if (ll->wv_a && ll->wv_b &&
                        lay->v_dim == attached_lora->kv_dim && H == attached_lora->hidden_size) {
                        lora_apply_delta(ctx, lay->batch_v + (size_t)t * (size_t)lay->v_dim,
                                         xbt, ll->wv_a, ll->wv_b, lay->v_dim, H);
                    }
                }
            }
            prof_end(prof, &ctx->op_profile.qkv, ps);

            uint32_t eff_win = 0U;
            if (lw->layer_sliding_window > 0U) {
                eff_win = lw->layer_sliding_window;
            } else if ((lw->layer_flags & ASMIE_LAYER_FLAG_SLIDING_WINDOW) != 0U &&
                       cfg->sliding_window > 0U) {
                eff_win = cfg->sliding_window;
            } else if (cfg->sliding_window > 0U &&
                       cfg->arch != ASMIE_ARCH_GEMMA3 &&
                       cfg->arch != ASMIE_ARCH_LLAMA4) {
                eff_win = cfg->sliding_window;
            }

            /* Save pre-attention normalized xb into batch_k/stack if wo_gate is active */
            float eff_rope_base = (lw->layer_rope_freq_base > 0.0f)
                                      ? lw->layer_rope_freq_base
                                      : lay->rope_freq_base;

            /* Per-token biases, QK-Norm, RoPE, KV append */
            for (t = 0U; t < B; t++) {
                uint32_t p  = tree_depths ? (pos0 + tree_depths[t]) : (pos0 + offset_tok + t);
                float   *qt = lay->batch_q + (size_t)t * (size_t)lay->q_dim;
                float   *kt = lay->batch_k + (size_t)t * (size_t)lay->kv_dim;
                float   *vt = lay->batch_v + (size_t)t * (size_t)lay->v_dim;

                add_bias_if_valid(ctx, qt, &lw->bq, (size_t)lay->q_dim);
                add_bias_if_valid(ctx, kt, &lw->bk, (size_t)lay->kv_dim);
                add_bias_if_valid(ctx, vt, &lw->bv, (size_t)lay->v_dim);

                /* Per-head QK-Norm BEFORE RoPE (Qwen3 / Gemma-3) */
                if ((lw->layer_flags & ASMIE_LAYER_FLAG_QK_NORM) != 0U ||
                    asmie_tensor_is_valid(&lw->q_norm_w) ||
                    asmie_tensor_is_valid(&lw->k_norm_w)) {
                    asmie_norm_type_t qk_nt = (cfg->norm_type == ASMIE_NORM_RMS_GEMMA)
                                                  ? ASMIE_NORM_RMS_GEMMA
                                                  : ASMIE_NORM_RMS;
                    uint32_t h;
                    if (asmie_tensor_is_valid(&lw->q_norm_w)) {
                        for (h = 0U; h < lay->n_heads; h++) {
                            float *qh = qt + (size_t)h * (size_t)lay->head_dim;
                            apply_norm_f32(ctx, lay, qh, qh, &lw->q_norm_w, NULL,
                                           (size_t)lay->head_dim, qk_nt, lay->norm_eps);
                        }
                    } else if ((lw->layer_flags & ASMIE_LAYER_FLAG_QK_NORM) != 0U) {
                        for (h = 0U; h < lay->n_heads; h++) {
                            apply_head_rmsnorm_unit(qt + (size_t)h * (size_t)lay->head_dim,
                                                    lay->head_dim, lay->norm_eps);
                        }
                    }
                    if (asmie_tensor_is_valid(&lw->k_norm_w)) {
                        for (h = 0U; h < lay->n_kv_heads; h++) {
                            float *kh = kt + (size_t)h * (size_t)lay->head_dim;
                            apply_norm_f32(ctx, lay, kh, kh, &lw->k_norm_w, NULL,
                                           (size_t)lay->head_dim, qk_nt, lay->norm_eps);
                        }
                    } else if ((lw->layer_flags & ASMIE_LAYER_FLAG_QK_NORM) != 0U) {
                        for (h = 0U; h < lay->n_kv_heads; h++) {
                            apply_head_rmsnorm_unit(kt + (size_t)h * (size_t)lay->head_dim,
                                                    lay->head_dim, lay->norm_eps);
                        }
                    }
                }

                if (cfg->rope_mode != ASMIE_ROPE_NONE && lay->rot_dim >= 2U &&
                    (lw->layer_flags & ASMIE_LAYER_FLAG_NOPE) == 0U) {
                    ps = prof_begin(prof);
                    uint32_t     half = lay->rot_dim / 2U;
                    const float *cr   = NULL;
                    const float *sr   = NULL;
                    if (eff_rope_base == lay->rope_freq_base &&
                        ctx->rope_cos && ctx->rope_sin && p < lay->rope_table_len) {
                        cr = ctx->rope_cos + (size_t)p * (size_t)half;
                        sr = ctx->rope_sin + (size_t)p * (size_t)half;
                    } else {
                        float *cs_buf = (float *)lay_ptr(lay, LBUF_ROPE_CS);
                        if (cs_buf) {
                            ctx_compute_rope_row(cs_buf, cs_buf + half, p, lay->rot_dim,
                                                 eff_rope_base, lay->rope_freq_scale);
                            cr = cs_buf;
                            sr = cs_buf + half;
                        }
                    }
                    asmie_rope_params_t rp;
                    rp.cos_row     = cr;
                    rp.sin_row     = sr;
                    rp.n_heads     = lay->n_heads;
                    rp.head_dim    = lay->head_dim;
                    rp.rot_dim     = lay->rot_dim;
                    rp.head_stride = lay->head_dim;
                    rp.mode        = (cfg->rope_mode == ASMIE_ROPE_NEOX) ? 1U : 0U;
                    rp.pos         = p;
                    rp.freq_base   = eff_rope_base;
                    rp.freq_scale  = lay->rope_freq_scale;
                    ctx->kops.rope_f32(qt, &rp);
                    rp.n_heads = lay->n_kv_heads;
                    ctx->kops.rope_f32(kt, &rp);
                    prof_end(prof, &ctx->op_profile.rope, ps);
                }

                ps = prof_begin(prof);
                if (use_tq) {
                    st = asmie_kv_write_layer_tq(&ctx->kv, l, phys_slots[t],
                                                 (uint64_t)ctx->turboquant_seed, kt, vt);
                } else {
                    st = asmie_kv_write_layer(&ctx->kv, &ctx->kops, l, phys_slots[t], kt, vt);
                }
                if (st != ASMIE_OK) return st;

                /* When ring wraps within chunk, run per-token attention immediately */
                if (chunk_has_ring_wrap) {
                    float *ot = lay->batch_xb + (size_t)t * (size_t)o_in_dim;
                    attn_job_t aj;
                    aj.kops           = &ctx->kops;
                    aj.kv             = &ctx->kv;
                    aj.layer_idx      = l;
                    aj.n_heads        = lay->n_heads;
                    aj.kv_len         = seq_lens[t];
                    aj.ring_head_eff  = ring_heads[t];
                    aj.scale          = lay->attn_scale;
                    aj.softcap        = cfg->attn_logit_softcap;
                    aj.q              = qt;
                    aj.attn_out       = ot;
                    aj.single_scratch = (float *)lay_ptr(lay, LBUF_ATTN_SCRATCH);
                    aj.sliding_window = eff_win;
                    aj.tq_seed        = (uint64_t)ctx->turboquant_seed;
                    aj.use_tq         = use_tq;
                    aj.kops_v5        = v5;
                    aj.h2o_scores     = NULL;
                    aj.h2o_decay      = 0.99f;
                    aj.use_fa2_gqa    = 0;
#if !ASMIE_NO_THREADS
                    if (ctx->tp && lay->n_heads >= 2U) {
                        asmie_parallel_for(ctx->tp, (size_t)lay->n_heads, 1U, attn_head_worker, &aj);
                    } else
#endif
                    {
                        attn_head_worker(0U, 1U, 0U, (size_t)lay->n_heads, &aj);
                    }
                }
                prof_end(prof, &ctx->op_profile.attn, ps);
            }

            /* Fast path: ONE single parallel dispatch across all B * n_heads (token, head) pairs! */
            ps = prof_begin(prof);
            /* If wo_gate is active, compute sigmoid gate BEFORE batch_xb is overwritten by attn_out! */
            if (has_wo_gate) {
                /* batch_ffn_a is dead during attention; use it to hold wo_gate output if sized >= o_in_dim */
                if (lay->ffn_dim >= o_in_dim) {
                    st = dispatch_batch_proj(ctx, lay->batch_ffn_a, &lw->wo_gate, lay->batch_xb,
                                             lay->batch_q8, &act_q_mode, B, o_in_dim, H);
                    if (st != ASMIE_OK) return st;
                }
            }

            if (!chunk_has_ring_wrap) {
                batch_attn_job_t baj;
                baj.kops            = &ctx->kops;
                baj.kops_v5         = v5;
                baj.kv              = &ctx->kv;
                baj.layer_idx       = l;
                baj.n_heads         = lay->n_heads;
                baj.q_dim           = lay->q_dim;
                baj.o_in_dim        = o_in_dim;
                baj.seq_lens        = seq_lens;
                baj.ring_heads      = ring_heads;
                baj.sliding_window  = eff_win;
                baj.tq_seed         = (uint64_t)ctx->turboquant_seed;
                baj.use_tq          = use_tq;
                baj.tree_prefix_len = pos0;
                baj.tree_n_nodes    = B;
                baj.tree_mask       = tree_mask;
                baj.scale           = lay->attn_scale;
                baj.softcap         = cfg->attn_logit_softcap;
                baj.batch_q         = lay->batch_q;
                baj.batch_out       = lay->batch_xb;

                size_t total_th = (size_t)B * (size_t)lay->n_heads;
#if !ASMIE_NO_THREADS
                if (ctx->tp && total_th >= 2U) {
                    asmie_parallel_for(ctx->tp, total_th, 1U, batch_attn_worker, &baj);
                } else
#endif
                {
                    batch_attn_worker(0U, 1U, 0U, total_th, &baj);
                }
            }

            if (has_wo_gate) {
                if (lay->ffn_dim >= o_in_dim) {
                    for (t = 0U; t < B; t++) {
                        float *ot = lay->batch_xb    + (size_t)t * (size_t)o_in_dim;
                        float *gt = lay->batch_ffn_a + (size_t)t * (size_t)o_in_dim;
                        uint32_t gi;
                        for (gi = 0U; gi < o_in_dim; gi++) {
                            ot[gi] *= frontier_sigmoidf(gt[gi]);
                        }
                    }
                } else {
                    float *xb_tmp = (float *)lay_ptr(lay, LBUF_XB);
                    float *g_tmp  = (float *)lay_ptr(lay, LBUF_Q);
                    for (t = 0U; t < B; t++) {
                        apply_norm_f32(ctx, lay, xb_tmp, lay->batch_x + (size_t)t * (size_t)H,
                                       &lw->attn_norm_w, &lw->attn_norm_b,
                                       (size_t)H, cfg->norm_type, lay->norm_eps);
                        act_state_t as_g;
                        as_g.x_f32 = xb_tmp; as_g.q_buf = lay_ptr(lay, LBUF_ACT_QUANT);
                        as_g.has_q8_0 = 0; as_g.has_q8_k = 0; as_g.has_tq_lut = 0;
                        st = dispatch_matvec(ctx, g_tmp, &lw->wo_gate, &as_g,
                                             (size_t)o_in_dim, (size_t)H);
                        if (st != ASMIE_OK) return st;
                        float *ot = lay->batch_xb + (size_t)t * (size_t)o_in_dim;
                        uint32_t gi;
                        for (gi = 0U; gi < o_in_dim; gi++) {
                            ot[gi] *= frontier_sigmoidf(g_tmp[gi]);
                        }
                    }
                }
            }

            if (asmie_tensor_is_valid(&lw->attn_sub_norm_w)) {
                asmie_norm_type_t sn_type = (cfg->norm_type == ASMIE_NORM_RMS_GEMMA)
                                                ? ASMIE_NORM_RMS_GEMMA
                                                : ASMIE_NORM_RMS;
                for (t = 0U; t < B; t++) {
                    float *ot = lay->batch_xb + (size_t)t * (size_t)o_in_dim;
                    apply_norm_f32(ctx, lay, ot, ot, &lw->attn_sub_norm_w, NULL,
                                   (size_t)o_in_dim, sn_type, lay->norm_eps);
                }
            }

            /* Tiled GEMM for Wo -> batch_q (if q_dim >= H) or batch_ffn_a + residual add */
            act_q_mode = 0;
            float *wo_dst = (lay->q_dim >= H) ? lay->batch_q : lay->batch_ffn_a;
            st = dispatch_batch_proj_ex(ctx, wo_dst, &lw->wo, lay->batch_xb,
                                        lay->batch_q8, &act_q_mode, B, H, o_in_dim, 1);
            if (st != ASMIE_OK) return st;

            for (t = 0U; t < B; t++) {
                float *ot = wo_dst        + (size_t)t * (size_t)H;
                float *xt = lay->batch_x  + (size_t)t * (size_t)H;
                add_bias_if_valid(ctx, ot, &lw->bo, (size_t)H);
                if (ll && attached_lora && ll->wo_a && ll->wo_b &&
                    H == attached_lora->hidden_size && o_in_dim == attached_lora->hidden_size) {
                    lora_apply_delta(ctx, ot, lay->batch_xb + (size_t)t * (size_t)o_in_dim,
                                     ll->wo_a, ll->wo_b, H, o_in_dim);
                }
                ctx->kops.vec_add_f32(xt, xt, ot, (size_t)H);
            }
            prof_end(prof, &ctx->op_profile.attn, ps);

            /* Pre-FFN norm across B tokens (Dense or Sparse MoE!) */
            int is_moe_layer = (cfg->n_experts > 1U && lw->experts != NULL &&
                                asmie_tensor_is_valid(&lw->moe_router_w));
            act_q_mode = 0;
            int fuse_b_ffn_q8 =
                !is_moe_layer && (ll == NULL) &&
                (ctx->params.enable_fused_ops != 0U) &&
                (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
                asmie_tensor_is_valid(&lw->ffn_norm_w) &&
                lw->ffn_norm_w.dtype == ASMIE_DTYPE_F32 &&
                lw->ffn_norm_w.data != NULL &&
                (H % 32U) == 0U &&
                (lw->w_up.dtype == ASMIE_DTYPE_Q8_0 || lw->w_up.dtype == ASMIE_DTYPE_Q4_0) &&
                (!asmie_tensor_is_valid(&lw->w_gate) ||
                 lw->w_gate.dtype == ASMIE_DTYPE_Q8_0 || lw->w_gate.dtype == ASMIE_DTYPE_Q4_0);

            int fuse_b_ffn_q8k =
                !fuse_b_ffn_q8 && !is_moe_layer && (ll == NULL) &&
                (ctx->params.enable_fused_ops != 0U) &&
                v5 && v5->rmsnorm_quant_q8_k &&
                (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
                asmie_tensor_is_valid(&lw->ffn_norm_w) &&
                lw->ffn_norm_w.dtype == ASMIE_DTYPE_F32 &&
                lw->ffn_norm_w.data != NULL &&
                (H % ASMIE_QK_K) == 0U &&
                weight_supports_tiled_gemm(v5, &lw->w_up, H) &&
                (lw->w_up.dtype == ASMIE_DTYPE_Q4_K || lw->w_up.dtype == ASMIE_DTYPE_Q6_K) &&
                (!asmie_tensor_is_valid(&lw->w_gate) ||
                 (weight_supports_tiled_gemm(v5, &lw->w_gate, H) &&
                  (lw->w_gate.dtype == ASMIE_DTYPE_Q4_K || lw->w_gate.dtype == ASMIE_DTYPE_Q6_K)));

            ps = prof_begin(prof);
            if (fuse_b_ffn_q8) {
                size_t q8_row = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, (size_t)H);
                for (t = 0U; t < B; t++) {
                    ctx->kops.rmsnorm_quant_q8_0(
                        (uint8_t *)lay->batch_q8 + (size_t)t * q8_row,
                        lay->batch_x + (size_t)t * (size_t)H,
                        (const float *)lw->ffn_norm_w.data,
                        (size_t)H, lay->norm_eps);
                }
                act_q_mode = 1;
            } else if (fuse_b_ffn_q8k) {
                size_t q8k_row = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_K, (size_t)H);
                for (t = 0U; t < B; t++) {
                    v5->rmsnorm_quant_q8_k(
                        (uint8_t *)lay->batch_q8 + (size_t)t * q8k_row,
                        lay->batch_x + (size_t)t * (size_t)H,
                        (const float *)lw->ffn_norm_w.data,
                        (size_t)H, lay->norm_eps);
                }
                act_q_mode = 2;
            } else {
                for (t = 0U; t < B; t++) {
                    apply_norm_f32(ctx, lay,
                                   lay->batch_xb + (size_t)t * (size_t)H,
                                   lay->batch_x  + (size_t)t * (size_t)H,
                                   &lw->ffn_norm_w, &lw->ffn_norm_b,
                                   (size_t)H, cfg->norm_type, lay->norm_eps);
                }
            }
            prof_end(prof, &ctx->op_profile.norm, ps);

            /* FFN / Token-Grouped Sparse MoE */
            ps = prof_begin(prof);
            if (is_moe_layer) {
                st = run_moe_batch_layer(ctx, lay, lw, B);
                if (st != ASMIE_OK) return st;
            } else {
                if (asmie_tensor_is_valid(&lw->w_gate)) {
                    st = dispatch_batch_proj_ex(ctx, lay->batch_ffn_a, &lw->w_gate, lay->batch_xb,
                                                lay->batch_q8, &act_q_mode, B, ffn_dim, H, 1);
                    if (st != ASMIE_OK) return st;
                    st = dispatch_batch_proj_ex(ctx, lay->batch_ffn_b, &lw->w_up, lay->batch_xb,
                                                lay->batch_q8, &act_q_mode, B, ffn_dim, H, 1);
                    if (st != ASMIE_OK) return st;

                    for (t = 0U; t < B; t++) {
                        float *ga = lay->batch_ffn_a + (size_t)t * (size_t)ffn_dim;
                        float *up = lay->batch_ffn_b + (size_t)t * (size_t)ffn_dim;
                        add_bias_if_valid(ctx, ga, &lw->b_gate, (size_t)ffn_dim);
                        add_bias_if_valid(ctx, up, &lw->b_up, (size_t)ffn_dim);
                        if (ll && attached_lora && ffn_dim == attached_lora->ffn_dim &&
                            H == attached_lora->hidden_size) {
                            const float *xbt = lay->batch_xb + (size_t)t * (size_t)H;
                            if (ll->w_gate_a && ll->w_gate_b) {
                                lora_apply_delta(ctx, ga, xbt, ll->w_gate_a, ll->w_gate_b, ffn_dim, H);
                            }
                            if (ll->w_up_a && ll->w_up_b) {
                                lora_apply_delta(ctx, up, xbt, ll->w_up_a, ll->w_up_b, ffn_dim, H);
                            }
                        }
                        if (cfg->act_type == ASMIE_ACT_SWIGLU || cfg->act_type == ASMIE_ACT_SILU) {
                            ctx->kops.swiglu_f32(ga, ga, up, (size_t)ffn_dim);
                        } else if (cfg->act_type == ASMIE_ACT_GEGLU || cfg->act_type == ASMIE_ACT_GELU) {
                            ctx->kops.geglu_f32(ga, ga, up, (size_t)ffn_dim);
                        } else {
                            uint32_t i;
                            ctx->kops.relu2_f32(ga, ga, (size_t)ffn_dim);
                            for (i = 0U; i < ffn_dim; i++) ga[i] *= up[i];
                        }
                        if (asmie_tensor_is_valid(&lw->ffn_sub_norm_w)) {
                            asmie_norm_type_t sn_type = (cfg->norm_type == ASMIE_NORM_RMS_GEMMA)
                                                            ? ASMIE_NORM_RMS_GEMMA
                                                            : ASMIE_NORM_RMS;
                            apply_norm_f32(ctx, lay, ga, ga, &lw->ffn_sub_norm_w, NULL,
                                           (size_t)ffn_dim, sn_type, lay->norm_eps);
                        }
                    }
                } else {
                    st = dispatch_batch_proj_ex(ctx, lay->batch_ffn_a, &lw->w_up, lay->batch_xb,
                                                lay->batch_q8, &act_q_mode, B, ffn_dim, H, 1);
                    if (st != ASMIE_OK) return st;
                    for (t = 0U; t < B; t++) {
                        float *ga = lay->batch_ffn_a + (size_t)t * (size_t)ffn_dim;
                        add_bias_if_valid(ctx, ga, &lw->b_up, (size_t)ffn_dim);
                        if (ll && attached_lora && ll->w_up_a && ll->w_up_b &&
                            ffn_dim == attached_lora->ffn_dim && H == attached_lora->hidden_size) {
                            lora_apply_delta(ctx, ga, lay->batch_xb + (size_t)t * (size_t)H,
                                             ll->w_up_a, ll->w_up_b, ffn_dim, H);
                        }
                        if (cfg->act_type == ASMIE_ACT_GELU || cfg->act_type == ASMIE_ACT_GEGLU) {
                            ctx->kops.gelu_f32(ga, ga, (size_t)ffn_dim);
                        } else if (cfg->act_type == ASMIE_ACT_RELU2) {
                            ctx->kops.relu2_f32(ga, ga, (size_t)ffn_dim);
                        } else {
                            ctx->kops.silu_f32(ga, ga, (size_t)ffn_dim);
                        }
                        if (asmie_tensor_is_valid(&lw->ffn_sub_norm_w)) {
                            asmie_norm_type_t sn_type = (cfg->norm_type == ASMIE_NORM_RMS_GEMMA)
                                                            ? ASMIE_NORM_RMS_GEMMA
                                                            : ASMIE_NORM_RMS;
                            apply_norm_f32(ctx, lay, ga, ga, &lw->ffn_sub_norm_w, NULL,
                                           (size_t)ffn_dim, sn_type, lay->norm_eps);
                        }
                    }
                }

                /* Tiled GEMM for W_down + residual add */
                act_q_mode = 0;
                st = dispatch_batch_proj_ex(ctx, lay->batch_xb, &lw->w_down, lay->batch_ffn_a,
                                            lay->batch_q8, &act_q_mode, B, H, ffn_dim, 1);
                if (st != ASMIE_OK) return st;
                for (t = 0U; t < B; t++) {
                    float *dt = lay->batch_xb + (size_t)t * (size_t)H;
                    float *xt = lay->batch_x  + (size_t)t * (size_t)H;
                    add_bias_if_valid(ctx, dt, &lw->b_down, (size_t)H);
                    if (ll && attached_lora && ll->w_down_a && ll->w_down_b &&
                        H == attached_lora->hidden_size && ffn_dim == attached_lora->ffn_dim) {
                        lora_apply_delta(ctx, dt, lay->batch_ffn_a + (size_t)t * (size_t)ffn_dim,
                                         ll->w_down_a, ll->w_down_b, H, ffn_dim);
                    }
                    ctx->kops.vec_add_f32(xt, xt, dt, (size_t)H);
                }
            }
            prof_end(prof, &ctx->op_profile.ffn, ps);
        }

        /* Commit KV cache to end of chunk */
        asmie_kv_commit_slot(&ctx->kv, pos0 + offset_tok + B - 1U,
                             seq_lens[B - 1U], ring_heads[B - 1U]);

        /* 3. Final Norm + LM Head */
        if (emit_mode == 1 && logits_mat_out != NULL) {
            /* Batched tiled-GEMM LM Head for ALL B tokens (head_w read ONCE!) */
            const asmie_tensor_t *head_w =
                ((cfg->flags & ASMIE_MODEL_FLAG_TIE_EMBEDDINGS) != 0U ||
                 !asmie_tensor_is_valid(&model->lm_head))
                    ? &model->tok_emb
                    : &model->lm_head;
            int h_qmode = 0;
            int fuse_h_q8 =
                (ctx->params.enable_fused_ops != 0U) &&
                (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
                asmie_tensor_is_valid(&model->out_norm_w) &&
                model->out_norm_w.dtype == ASMIE_DTYPE_F32 &&
                model->out_norm_w.data != NULL &&
                (H % 32U) == 0U &&
                weight_supports_tiled_gemm(v5, head_w, H) &&
                (head_w->dtype == ASMIE_DTYPE_Q8_0 || head_w->dtype == ASMIE_DTYPE_Q4_0);

            ps = prof_begin(prof);
            if (fuse_h_q8) {
                size_t q8_row = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, (size_t)H);
                for (t = 0U; t < B; t++) {
                    ctx->kops.rmsnorm_quant_q8_0(
                        (uint8_t *)lay->batch_q8 + (size_t)t * q8_row,
                        lay->batch_x + (size_t)t * (size_t)H,
                        (const float *)model->out_norm_w.data,
                        (size_t)H, lay->norm_eps);
                }
                h_qmode = 1;
                if (is_last_chunk && ctx->last_embedding) {
                    ctx->kops.rmsnorm_f32(ctx->last_embedding,
                                          lay->batch_x + (size_t)(B - 1U) * (size_t)H,
                                          (const float *)model->out_norm_w.data,
                                          (size_t)H, lay->norm_eps);
                    ctx->has_embedding = 1U;
                }
            } else {
                for (t = 0U; t < B; t++) {
                    apply_norm_f32(ctx, lay,
                                   lay->batch_xb + (size_t)t * (size_t)H,
                                   lay->batch_x  + (size_t)t * (size_t)H,
                                   &model->out_norm_w, &model->out_norm_b,
                                   (size_t)H, cfg->norm_type, lay->norm_eps);
                }
                if (is_last_chunk && ctx->last_embedding) {
                    asmie_fs_memcpy(ctx->last_embedding,
                                    lay->batch_xb + (size_t)(B - 1U) * (size_t)H,
                                    (size_t)H * sizeof(float));
                    ctx->has_embedding = 1U;
                }
            }
            prof_end(prof, &ctx->op_profile.norm, ps);

            ps = prof_begin(prof);
            float *chunk_logits = logits_mat_out + (size_t)offset_tok * (size_t)cfg->vocab_size;
            asmie_status_t st = dispatch_batch_proj(ctx, chunk_logits, head_w, lay->batch_xb,
                                                    lay->batch_q8, &h_qmode, B,
                                                    cfg->vocab_size, H);
            if (st != ASMIE_OK) return st;

            if (cfg->final_logit_softcap > 0.0f) {
                float cap = cfg->final_logit_softcap;
                float inv_cap = 1.0f / cap;
                size_t total_v = (size_t)B * (size_t)cfg->vocab_size;
                size_t vi;
                for (vi = 0U; vi < total_v; vi++) {
                    chunk_logits[vi] = cap * asmie_fs_tanhf(chunk_logits[vi] * inv_cap);
                }
            }
            prof_end(prof, &ctx->op_profile.lm_head, ps);

            if (is_last_chunk && ctx->logits) {
                asmie_fs_memcpy(ctx->logits,
                                chunk_logits + (size_t)(B - 1U) * (size_t)cfg->vocab_size,
                                (size_t)cfg->vocab_size * sizeof(float));
                if (last_logits_out) {
                    *last_logits_out = ctx->logits;
                }
            }
        } else if (emit_mode == 0 && is_last_chunk) {
            const float *x_last = lay->batch_x + (size_t)(B - 1U) * (size_t)H;
            float       *xb     = (float *)lay_ptr(lay, LBUF_XB);
            const asmie_tensor_t *head_w =
                ((cfg->flags & ASMIE_MODEL_FLAG_TIE_EMBEDDINGS) != 0U ||
                 !asmie_tensor_is_valid(&model->lm_head))
                    ? &model->tok_emb
                    : &model->lm_head;

            act_state_t as_h;
            as_h.x_f32 = xb; as_h.q_buf = lay_ptr(lay, LBUF_ACT_QUANT);
            as_h.has_q8_0 = 0; as_h.has_q8_k = 0; as_h.has_tq_lut = 0;

            ps = prof_begin(prof);
            if (ctx->params.enable_fused_ops != 0U &&
                dtype_uses_q8_0_act(head_w->dtype, (size_t)H) &&
                (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
                asmie_tensor_is_valid(&model->out_norm_w) &&
                model->out_norm_w.dtype == ASMIE_DTYPE_F32 &&
                model->out_norm_w.data != NULL &&
                (H % 32U) == 0U) {
                ctx->kops.rmsnorm_quant_q8_0(as_h.q_buf, x_last,
                                             (const float *)model->out_norm_w.data,
                                             (size_t)H, lay->norm_eps);
                as_h.has_q8_0 = 1;
                if (ctx->last_embedding) {
                    ctx->kops.rmsnorm_f32(ctx->last_embedding, x_last,
                                          (const float *)model->out_norm_w.data,
                                          (size_t)H, lay->norm_eps);
                    ctx->has_embedding = 1U;
                }
            } else {
                apply_norm_f32(ctx, lay, xb, x_last, &model->out_norm_w, &model->out_norm_b,
                               (size_t)H, cfg->norm_type, lay->norm_eps);
                if (ctx->last_embedding) {
                    asmie_fs_memcpy(ctx->last_embedding, xb, (size_t)H * sizeof(float));
                    ctx->has_embedding = 1U;
                }
            }
            prof_end(prof, &ctx->op_profile.norm, ps);

            ps = prof_begin(prof);
            asmie_status_t st = dispatch_matvec(ctx, ctx->logits, head_w, &as_h,
                                                (size_t)cfg->vocab_size, (size_t)H);
            if (st != ASMIE_OK) return st;

            if (cfg->final_logit_softcap > 0.0f) {
                float cap = cfg->final_logit_softcap;
                float inv_cap = 1.0f / cap;
                uint32_t v;
                for (v = 0U; v < cfg->vocab_size; v++) {
                    ctx->logits[v] = cap * asmie_fs_tanhf(ctx->logits[v] * inv_cap);
                }
            }
            prof_end(prof, &ctx->op_profile.lm_head, ps);
            if (last_logits_out) {
                *last_logits_out = ctx->logits;
            }
        }

        if (ASMIE_UNLIKELY(prof)) {
            ctx->op_profile.tokens_profiled += (uint64_t)B;
        }
        offset_tok += B;
    }

    return ASMIE_OK;
}

asmie_status_t asmie_eval_batch(asmie_ctx_t *ctx,
                                const int32_t *tokens,
                                uint32_t n_tokens,
                                uint32_t pos0,
                                float **logits_out) {
    if (!ctx || !ctx->model || !tokens || n_tokens == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (pos0 > UINT32_MAX - n_tokens) {
        return ASMIE_ERR_BOUNDS;
    }

    const asmie_model_config_t *cfg = &ctx->model->cfg;
    const asmie_ctx_layout_t   *lay = ctx_get_layout(ctx);
    if (!lay) {
        return ASMIE_ERR_STATE;
    }

    uint64_t t_start = asmie_time_ns();
    asmie_status_t st;

    if (n_tokens == 1U || !can_use_batch_prefill(ctx, lay)) {
        uint32_t t;
        for (t = 0U; t < n_tokens; t++) {
            int want_logits = (t + 1U == n_tokens);
            st = asmie_forward_token_range(
                ctx, tokens[t], pos0 + t, cfg->n_layers,
                want_logits, want_logits ? logits_out : NULL);
            if (st != ASMIE_OK) return st;
        }
    } else {
        st = eval_batch_core(ctx, tokens, n_tokens, pos0, NULL, NULL,
                             0, NULL, logits_out);
        if (st != ASMIE_OK) return st;
    }

    uint64_t t_end = asmie_time_ns();
    ctx->perf.prompt_tokens += (uint64_t)n_tokens;
    if (t_end >= t_start) {
        ctx->perf.prompt_time_ns += (t_end - t_start);
    }
    return ASMIE_OK;
}

/* Internal zero-malloc large-vocab batched layer runner + on-demand LM head row */
asmie_status_t asmie_v5_eval_batch_layers(asmie_ctx_t *ctx,
                                          const int32_t *tokens,
                                          const uint32_t *depths,
                                          const uint32_t *tree_mask,
                                          uint32_t n_tokens,
                                          uint32_t pos0);

asmie_status_t asmie_v5_eval_batch_layers(asmie_ctx_t *ctx,
                                          const int32_t *tokens,
                                          const uint32_t *depths,
                                          const uint32_t *tree_mask,
                                          uint32_t n_tokens,
                                          uint32_t pos0) {
    const asmie_ctx_layout_t *lay;
    if (!ctx || !ctx->model || !tokens || n_tokens == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    lay = ctx_get_layout(ctx);
    if (!lay || !can_use_batch_prefill(ctx, lay) || n_tokens > lay->max_batch_tokens) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    return eval_batch_core(ctx, tokens, n_tokens, pos0, depths, tree_mask,
                           2, NULL, NULL);
}

asmie_status_t asmie_v5_eval_lm_head_from_batch(asmie_ctx_t *ctx,
                                                uint32_t batch_idx,
                                                float **logits_out);

asmie_status_t asmie_v5_eval_lm_head_from_batch(asmie_ctx_t *ctx,
                                                uint32_t batch_idx,
                                                float **logits_out) {
    const asmie_model_t        *model;
    const asmie_model_config_t *cfg;
    const asmie_ctx_layout_t   *lay;
    if (!ctx || !ctx->model) {
        return ASMIE_ERR_INVALID_ARG;
    }
    model = ctx->model;
    cfg   = &model->cfg;
    lay   = ctx_get_layout(ctx);
    if (!lay || !lay->batch_x || batch_idx >= lay->max_batch_tokens) {
        return ASMIE_ERR_BOUNDS;
    }

    uint32_t H = cfg->hidden_size;
    const float *x_row = lay->batch_x + (size_t)batch_idx * (size_t)H;
    float *xb = (float *)lay_ptr(lay, LBUF_XB);
    const asmie_tensor_t *head_w =
        ((cfg->flags & ASMIE_MODEL_FLAG_TIE_EMBEDDINGS) != 0U ||
         !asmie_tensor_is_valid(&model->lm_head))
            ? &model->tok_emb
            : &model->lm_head;

    act_state_t as_h;
    as_h.x_f32      = xb;
    as_h.q_buf      = lay_ptr(lay, LBUF_ACT_QUANT);
    as_h.has_q8_0   = 0;
    as_h.has_q8_k   = 0;
    as_h.has_tq_lut = 0;

    if (ctx->params.enable_fused_ops != 0U &&
        dtype_uses_q8_0_act(head_w->dtype, (size_t)H) &&
        (cfg->norm_type == ASMIE_NORM_RMS || cfg->norm_type == ASMIE_NORM_SUBLN) &&
        asmie_tensor_is_valid(&model->out_norm_w) &&
        model->out_norm_w.dtype == ASMIE_DTYPE_F32 &&
        model->out_norm_w.data != NULL &&
        (H % 32U) == 0U) {
        ctx->kops.rmsnorm_quant_q8_0(as_h.q_buf, x_row,
                                     (const float *)model->out_norm_w.data,
                                     (size_t)H, lay->norm_eps);
        as_h.has_q8_0 = 1;
    } else {
        apply_norm_f32(ctx, lay, xb, x_row, &model->out_norm_w, &model->out_norm_b,
                       (size_t)H, cfg->norm_type, lay->norm_eps);
    }

    asmie_status_t st = dispatch_matvec(ctx, ctx->logits, head_w, &as_h,
                                        (size_t)cfg->vocab_size, (size_t)H);
    if (st != ASMIE_OK) return st;

    if (cfg->final_logit_softcap > 0.0f) {
        float cap = cfg->final_logit_softcap;
        float inv_cap = 1.0f / cap;
        uint32_t v;
        for (v = 0U; v < cfg->vocab_size; v++) {
            ctx->logits[v] = cap * asmie_fs_tanhf(ctx->logits[v] * inv_cap);
        }
    }
    if (logits_out) {
        *logits_out = ctx->logits;
    }
    return ASMIE_OK;
}

/* Single batched tiled-GEMM forward pass emitting ALL [n_tokens, vocab_size] logits! */
asmie_status_t asmie_eval_batch_all_logits(asmie_ctx_t *ctx,
                                           const int32_t *tokens,
                                           uint32_t n_tokens,
                                           uint32_t pos0,
                                           float *logits_matrix_out) {
    const asmie_ctx_layout_t *lay;
    uint64_t t0;
    asmie_status_t st;

    if (!ctx || !ctx->model || !tokens || n_tokens == 0U || !logits_matrix_out) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (pos0 > UINT32_MAX - n_tokens) {
        return ASMIE_ERR_BOUNDS;
    }
    lay = ctx_get_layout(ctx);
    if (!lay) {
        return ASMIE_ERR_STATE;
    }

    t0 = asmie_time_ns();
    if (n_tokens > 1U && can_use_batch_prefill(ctx, lay)) {
        st = eval_batch_core(ctx, tokens, n_tokens, pos0, NULL, NULL,
                             1, logits_matrix_out, NULL);
        if (st == ASMIE_OK) {
            uint64_t t1 = asmie_time_ns();
            ctx->perf.eval_tokens += (uint64_t)n_tokens;
            if (t1 >= t0) {
                ctx->perf.eval_time_ns += (t1 - t0);
            }
        }
        return st;
    }

    /* Safe fallback when batch workspace unavailable or non-dense arch (MLA/SSM/DeltaNet) */
    {
        uint32_t i;
        size_t   V = (size_t)ctx->model->cfg.vocab_size;
        for (i = 0U; i < n_tokens; i++) {
            float *row = NULL;
            st = asmie_eval_token(ctx, tokens[i], pos0 + i, &row);
            if (st != ASMIE_OK) {
                return st;
            }
            asmie_fs_memcpy(logits_matrix_out + (size_t)i * V, row, V * sizeof(float));
        }
    }
    return ASMIE_OK;
}

/* Single batched tiled-GEMM 16-node speculative tree verification with causal ancestor mask! */
asmie_status_t asmie_eval_tree_batch(asmie_ctx_t *ctx,
                                     const int32_t *tokens,
                                     const uint32_t *depths,
                                     const uint32_t *tree_mask,
                                     uint32_t n_nodes,
                                     uint32_t pos0,
                                     float *logits_matrix_out) {
    const asmie_ctx_layout_t *lay;
    uint64_t t0;
    asmie_status_t st;

    if (!ctx || !ctx->model || !tokens || !depths || !tree_mask ||
        n_nodes == 0U || n_nodes > 16U || !logits_matrix_out) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (pos0 > UINT32_MAX - n_nodes) {
        return ASMIE_ERR_BOUNDS;
    }
    lay = ctx_get_layout(ctx);
    if (!lay) {
        return ASMIE_ERR_STATE;
    }

    t0 = asmie_time_ns();
    if (n_nodes > 1U && can_use_batch_prefill(ctx, lay) &&
        n_nodes <= lay->max_batch_tokens &&
        ctx->kv.sink_len == 0U && pos0 + n_nodes <= ctx->kv.max_seq_len) {
        st = eval_batch_core(ctx, tokens, n_nodes, pos0, depths, tree_mask,
                             1, logits_matrix_out, NULL);
        if (st == ASMIE_OK) {
            uint64_t t1 = asmie_time_ns();
            ctx->perf.eval_tokens += (uint64_t)n_nodes;
            if (t1 >= t0) {
                ctx->perf.eval_time_ns += (t1 - t0);
            }
        }
        return st;
    }

    /* Exact serial fallback when max_batch_tokens==1 or ring-wrap/non-dense arch */
    {
        size_t V = (size_t)ctx->model->cfg.vocab_size;
        asmie_kv_snapshot_t base_snap = asmie_kv_snapshot(&ctx->kv);
        uint32_t i;
        for (i = 0U; i < n_nodes; i++) {
            uint32_t mask_i = tree_mask[i];
            uint32_t j, p_off = 0U;
            float   *row = NULL;
            asmie_kv_restore(&ctx->kv, base_snap);
            for (j = 0U; j <= i; j++) {
                if (((mask_i >> j) & 1U) == 0U) {
                    continue;
                }
                int want_l = (j == i) ? 1 : 0;
                st = asmie_forward_token_range(ctx, tokens[j], pos0 + p_off,
                                               ctx->model->cfg.n_layers,
                                               want_l, want_l ? &row : NULL);
                if (st != ASMIE_OK) {
                    asmie_kv_restore(&ctx->kv, base_snap);
                    return st;
                }
                p_off++;
            }
            if (row) {
                asmie_fs_memcpy(logits_matrix_out + (size_t)i * V, row, V * sizeof(float));
            }
        }
        /* Restore base snapshot and evaluate linear nodes so caller KV compaction stays valid */
        asmie_kv_restore(&ctx->kv, base_snap);
        for (i = 0U; i < n_nodes; i++) {
            st = asmie_forward_token_range(ctx, tokens[i], pos0 + i,
                                           ctx->model->cfg.n_layers, 0, NULL);
            if (st != ASMIE_OK) {
                return st;
            }
        }
    }
    return ASMIE_OK;
}

/* True single-pass DoLa layer-contrastive forward (zero duplicate layer compute or KV write!) */
asmie_status_t asmie_forward_dola_logits(asmie_ctx_t *ctx,
                                         int32_t token_id,
                                         uint32_t pos,
                                         uint32_t early_layer,
                                         float *early_logits_out,
                                         float **mature_logits_out) {
    uint64_t t0;
    asmie_status_t st;

    if (!ctx || !ctx->model || !early_logits_out) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (ctx->model->cfg.n_layers <= 1U) {
        st = asmie_eval_token(ctx, token_id, pos, mature_logits_out);
        if (st == ASMIE_OK && ctx->logits) {
            asmie_fs_memcpy(early_logits_out, ctx->logits,
                            (size_t)ctx->model->cfg.vocab_size * sizeof(float));
        }
        return st;
    }
    if (early_layer == 0U || early_layer >= ctx->model->cfg.n_layers) {
        early_layer = ctx->model->cfg.n_layers / 2U;
        if (early_layer == 0U) {
            early_layer = 1U;
        }
    }

    t0 = asmie_time_ns();
    st = forward_token_internal(ctx, token_id, NULL, pos,
                                ctx->model->cfg.n_layers, 1,
                                early_layer, early_logits_out,
                                mature_logits_out);
    if (st == ASMIE_OK) {
        uint64_t t1 = asmie_time_ns();
        ctx->perf.eval_tokens++;
        if (t1 >= t0) {
            ctx->perf.eval_time_ns += (t1 - t0);
        }
    }
    return st;
}
#endif /* !ASMIE_ARCH_ARM_CORTEX_M */
