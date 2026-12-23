/*
 * ASMIE - Assembly Inference Engine
 * kv_cache.c - Quantized & StreamingLLM Attention-Sink Ring KV Cache + SSM State
 *
 * Supports F32, F16, I8 (dynamic per-token symmetric quantization), Q8_0, Q4_0,
 * GQA/MQA, DeepSeek MLA (v_head_dim != head_dim), StreamingLLM sink-ring wrap,
 * speculative decoding rollback, and Mamba/RWKV recurrent state.
 *
 * Strictly freestanding ISO C99 (zero malloc/free, zero libc headers).
 */

#include "core_internal.h"

static int kv_dtype_supported(asmie_dtype_t dt) {
#if ASMIE_ARCH_ARM_CORTEX_M
    return (dt == ASMIE_DTYPE_F32 || dt == ASMIE_DTYPE_I8);
#else
    return (dt == ASMIE_DTYPE_F32  || dt == ASMIE_DTYPE_F16  ||
            dt == ASMIE_DTYPE_I8   || dt == ASMIE_DTYPE_Q8_0 ||
            dt == ASMIE_DTYPE_Q4_0);
#endif
}

static uint32_t kv_effective_max_seq(const asmie_model_config_t *cfg,
                                     const asmie_ctx_params_t *params) {
    if (params && params->max_seq_len > 0U) {
        return params->max_seq_len;
    }
    if (cfg && cfg->max_seq_len > 0U) {
        return cfg->max_seq_len;
    }
    return 256U;
}

static void kv_effective_dims(const asmie_model_config_t *cfg,
                              uint32_t *n_kv_heads_out,
                              uint32_t *head_dim_out,
                              uint32_t *v_head_dim_out) {
    uint32_t n_heads    = (cfg->n_heads > 0U) ? cfg->n_heads : 1U;
    uint32_t n_kv_heads = (cfg->n_kv_heads > 0U) ? cfg->n_kv_heads : n_heads;
    uint32_t head_dim   = (cfg->head_dim > 0U) ? cfg->head_dim : (cfg->hidden_size / n_heads);
    uint32_t v_head_dim = (cfg->v_head_dim > 0U) ? cfg->v_head_dim : head_dim;

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (cfg->kv_lora_rank > 0U && (cfg->qk_nope_head_dim + cfg->qk_rope_head_dim) > 0U) {
        head_dim = cfg->qk_nope_head_dim + cfg->qk_rope_head_dim;
    }
#endif

    *n_kv_heads_out = n_kv_heads;
    *head_dim_out   = head_dim;
    *v_head_dim_out = v_head_dim;
}

static size_t kv_token_stride(asmie_dtype_t dt, uint32_t head_dim, uint32_t v_head_dim) {
    size_t sk = asmie_dtype_row_bytes(dt, (size_t)head_dim);
    size_t sv = asmie_dtype_row_bytes(dt, (size_t)v_head_dim);
    /*
     * Unified token stride ensures asmie_attn_params_t.kv_stride_bytes indexes
     * both K and V accurately even for asymmetric DeepSeek MLA (head_dim != v_head_dim).
     */
    return (sk >= sv) ? sk : sv;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
static uint32_t kv_tq_pad_dim(uint32_t d) {
    uint32_t p = 1U;
    while (p < d && p < 256U) {
        p <<= 1U;
    }
    return p;
}

static size_t kv_tq_token_stride(uint32_t head_dim, uint32_t v_head_dim) {
    uint32_t dk = kv_tq_pad_dim(head_dim);
    uint32_t dv = kv_tq_pad_dim(v_head_dim);
    size_t   sk = (size_t)(2U + ((dk * 3U + 7U) >> 3U));
    size_t   sv = (size_t)(2U + ((dv * 3U + 7U) >> 3U));
    return (sk >= sv) ? sk : sv;
}
#endif

static size_t kv_calc_ssm_bytes(const asmie_model_config_t *cfg) {
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(cfg);
    return 0U;
#else
    if (!cfg || (cfg->ssm_d_state == 0U &&
                 cfg->arch != ASMIE_ARCH_MAMBA &&
                 cfg->arch != ASMIE_ARCH_RWKV &&
                 cfg->arch != ASMIE_ARCH_HYBRID)) {
        return 0U;
    }
    uint32_t expand  = (cfg->ssm_expand > 0U) ? cfg->ssm_expand : 2U;
    uint32_t d_inner = cfg->hidden_size * expand;
    uint32_t d_state = (cfg->ssm_d_state > 0U) ? cfg->ssm_d_state : 16U;
    uint32_t d_conv  = (cfg->ssm_d_conv > 0U) ? cfg->ssm_d_conv : 4U;
    size_t   per_layer_conv = (size_t)d_inner * (size_t)d_conv * sizeof(float);
    size_t   per_layer_h    = (size_t)d_inner * (size_t)d_state * sizeof(float);
    size_t   align = (ASMIE_MCU) ? 16U : 64U;
    return asmie_align_up((size_t)cfg->n_layers * per_layer_conv, align) +
           asmie_align_up((size_t)cfg->n_layers * per_layer_h, align);
#endif
}

size_t asmie_kv_calc_bytes(const asmie_model_config_t *cfg,
                           const asmie_ctx_params_t *params,
                           size_t *ssm_bytes_out) {
    if (!cfg) {
        if (ssm_bytes_out) {
            *ssm_bytes_out = 0U;
        }
        return 0U;
    }

    size_t align     = (ASMIE_MCU) ? 16U : 64U;
    size_t ssm_bytes = kv_calc_ssm_bytes(cfg);
    if (ssm_bytes_out) {
        *ssm_bytes_out = ssm_bytes;
    }

    /* Pure SSM models (Mamba/RWKV) need no attention KV cache */
    if (cfg->arch == ASMIE_ARCH_MAMBA || cfg->arch == ASMIE_ARCH_RWKV) {
        return ssm_bytes;
    }

    asmie_dtype_t dt = (params && kv_dtype_supported(params->kv_dtype))
                           ? params->kv_dtype
                           : ASMIE_DTYPE_F32;
    uint32_t max_seq = kv_effective_max_seq(cfg, params);
    uint32_t n_kv_heads, head_dim, v_head_dim;
    kv_effective_dims(cfg, &n_kv_heads, &head_dim, &v_head_dim);

#if !ASMIE_ARCH_ARM_CORTEX_M
    int is_tq = (params && (params->flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U) ? 1 : 0;
    size_t tok_stride = is_tq ? kv_tq_token_stride(head_dim, v_head_dim)
                              : kv_token_stride(dt, head_dim, v_head_dim);
#else
    size_t tok_stride = kv_token_stride(dt, head_dim, v_head_dim);
#endif
    size_t head_bytes = (size_t)max_seq * tok_stride;
    size_t layer_bytes = (size_t)n_kv_heads * head_bytes;
    size_t kv_plane = asmie_align_up((size_t)cfg->n_layers * layer_bytes, align);

    size_t total = kv_plane * 2U; /* K + V */
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (!is_tq && dt == ASMIE_DTYPE_I8) {
#else
    if (dt == ASMIE_DTYPE_I8) {
#endif
        size_t scale_elems = (size_t)cfg->n_layers * (size_t)n_kv_heads * (size_t)max_seq;
        size_t scale_bytes = asmie_align_up(scale_elems * sizeof(float), align);
        total += scale_bytes * 2U;
    }

    return total + ssm_bytes;
}

asmie_status_t asmie_kv_init_static(asmie_kv_cache_t *kv,
                                    const asmie_model_config_t *cfg,
                                    const asmie_ctx_params_t *params,
                                    asmie_arena_t *arena) {
    if (!kv || !cfg || !arena) {
        return ASMIE_ERR_INVALID_ARG;
    }

    asmie_fs_memzero(kv, sizeof(*kv));

    asmie_dtype_t dt = (params) ? params->kv_dtype : ASMIE_DTYPE_F32;
#if !ASMIE_ARCH_ARM_CORTEX_M
    int is_tq = (params && (params->flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U) ? 1 : 0;
    if (!is_tq && !kv_dtype_supported(dt)) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    if (is_tq) {
        dt = ASMIE_DTYPE_U8; /* Packed TurboQuant 3-bit stream */
    }
#else
    if (!kv_dtype_supported(dt)) {
        return ASMIE_ERR_UNSUPPORTED;
    }
#endif

    uint32_t max_seq = kv_effective_max_seq(cfg, params);
    uint32_t sink_len = params ? params->kv_sink_len : 0U;
    if (sink_len >= max_seq && sink_len > 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

    uint32_t n_kv_heads, head_dim, v_head_dim;
    kv_effective_dims(cfg, &n_kv_heads, &head_dim, &v_head_dim);

    kv->kv_dtype    = dt;
    kv->n_layers    = cfg->n_layers;
    kv->n_kv_heads  = n_kv_heads;
    kv->head_dim    = head_dim;
    kv->v_head_dim  = v_head_dim;
    kv->max_seq_len = max_seq;
    kv->sink_len    = sink_len;
    kv->seq_len     = 0U;
    kv->ring_head   = sink_len;
    kv->total_seen  = 0U;

    size_t align = (ASMIE_MCU) ? 16U : 64U;

    if (cfg->arch != ASMIE_ARCH_MAMBA && cfg->arch != ASMIE_ARCH_RWKV &&
        cfg->n_layers > 0U && n_kv_heads > 0U && max_seq > 0U) {
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (is_tq && (head_dim > 256U || v_head_dim > 256U)) {
            return ASMIE_ERR_UNSUPPORTED;
        }
        size_t tok_stride = is_tq ? kv_tq_token_stride(head_dim, v_head_dim)
                                  : kv_token_stride(dt, head_dim, v_head_dim);
#else
        size_t tok_stride = kv_token_stride(dt, head_dim, v_head_dim);
#endif
#if !ASMIE_ARCH_ARM_CORTEX_M
        if (tok_stride == 0U || (size_t)max_seq > (~(size_t)0U) / tok_stride) {
            return ASMIE_ERR_OVERFLOW;
        }
#endif
        kv->token_stride_k = tok_stride;
        kv->token_stride_v = tok_stride;
        kv->head_stride_k  = (size_t)max_seq * tok_stride;
        kv->head_stride_v  = kv->head_stride_k;
#if !ASMIE_ARCH_ARM_CORTEX_M
        if ((size_t)n_kv_heads > (~(size_t)0U) / kv->head_stride_k) {
            return ASMIE_ERR_OVERFLOW;
        }
#endif
        kv->layer_stride_k = (size_t)n_kv_heads * kv->head_stride_k;
        kv->layer_stride_v = kv->layer_stride_k;
#if !ASMIE_ARCH_ARM_CORTEX_M
        if ((size_t)cfg->n_layers > (~(size_t)0U) / kv->layer_stride_k) {
            return ASMIE_ERR_OVERFLOW;
        }
#endif

        size_t total_k = (size_t)cfg->n_layers * kv->layer_stride_k;
        size_t total_v = (size_t)cfg->n_layers * kv->layer_stride_v;

        kv->k_data = asmie_arena_calloc(arena, total_k, align);
        kv->v_data = asmie_arena_calloc(arena, total_v, align);
        if (!kv->k_data || !kv->v_data) {
            return ASMIE_ERR_OOM;
        }

        if (dt == ASMIE_DTYPE_I8) {
            size_t scale_bytes = (size_t)cfg->n_layers * (size_t)n_kv_heads *
                                 (size_t)max_seq * sizeof(float);
            kv->k_scales = (float *)asmie_arena_calloc(arena, scale_bytes, align);
            kv->v_scales = (float *)asmie_arena_calloc(arena, scale_bytes, align);
            if (!kv->k_scales || !kv->v_scales) {
                return ASMIE_ERR_OOM;
            }
        }
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    size_t ssm_bytes = kv_calc_ssm_bytes(cfg);
    if (ssm_bytes > 0U) {
        uint32_t expand     = (cfg->ssm_expand > 0U) ? cfg->ssm_expand : 2U;
        uint32_t d_inner    = cfg->hidden_size * expand;
        uint32_t d_state    = (cfg->ssm_d_state > 0U) ? cfg->ssm_d_state : 16U;
        uint32_t d_conv     = (cfg->ssm_d_conv > 0U) ? cfg->ssm_d_conv : 4U;
        size_t   conv_bytes = (size_t)cfg->n_layers * (size_t)d_inner *
                              (size_t)d_conv * sizeof(float);
        size_t   h_off      = asmie_align_up(conv_bytes, align);
        size_t   h_bytes    = (size_t)cfg->n_layers * (size_t)d_inner *
                              (size_t)d_state * sizeof(float);
        size_t   total_ssm  = h_off + h_bytes;
        uint8_t *ssm_base   = (uint8_t *)asmie_arena_calloc(arena, total_ssm, align);
        if (!ssm_base) {
            return ASMIE_ERR_OOM;
        }
        kv->ssm_conv_state  = (float *)(void *)ssm_base;
        kv->ssm_h_state     = (float *)(void *)(ssm_base + h_off);
        kv->ssm_state_bytes = total_ssm;
    }
#endif

    return ASMIE_OK;
}

void asmie_kv_reset(asmie_kv_cache_t *kv) {
    if (!kv) {
        return;
    }
    kv->seq_len    = 0U;
    kv->ring_head  = kv->sink_len;
    kv->total_seen = 0U;

    if (kv->ssm_conv_state && kv->ssm_state_bytes > 0U) {
        asmie_fs_memzero(kv->ssm_conv_state, kv->ssm_state_bytes);
    }
}

asmie_kv_snapshot_t asmie_kv_snapshot(const asmie_kv_cache_t *kv) {
    asmie_kv_snapshot_t s;
    if (!kv) {
        s.seq_len    = 0U;
        s.ring_head  = 0U;
        s.total_seen = 0U;
        return s;
    }
    s.seq_len    = kv->seq_len;
    s.ring_head  = kv->ring_head;
    s.total_seen = kv->total_seen;
    return s;
}

void asmie_kv_restore(asmie_kv_cache_t *kv, asmie_kv_snapshot_t snap) {
    if (!kv) {
        return;
    }
    kv->seq_len    = snap.seq_len;
    kv->ring_head  = snap.ring_head;
    kv->total_seen = snap.total_seen;
}

asmie_status_t asmie_kv_rollback(asmie_kv_cache_t *kv, uint32_t target_seq_len) {
    if (!kv) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (target_seq_len > kv->max_seq_len) {
        return ASMIE_ERR_BOUNDS;
    }
    if (target_seq_len > kv->seq_len) {
        return ASMIE_ERR_INVALID_ARG;
    }

    /*
     * Linear mode, pre-wrap ring, or rollback into/before the pinned sink region:
     * reset ring_head to sink_len and set logical count directly.
     */
    if (kv->sink_len == 0U ||
        target_seq_len == 0U ||
        target_seq_len < kv->sink_len ||
        (kv->ring_head == kv->sink_len && kv->total_seen <= (uint64_t)kv->max_seq_len)) {
        kv->seq_len    = target_seq_len;
        kv->ring_head  = kv->sink_len;
        kv->total_seen = (uint64_t)target_seq_len;
        return ASMIE_OK;
    }

    /*
     * StreamingLLM wrapped-ring rollback:
     * Discards the newest `delta = kv->seq_len - target_seq_len` entries at the
     * tail of the ring while keeping `kv->ring_head` pinned on the oldest
     * surviving ring entry so chronological attention order remains 100% intact.
     */
    uint32_t delta = kv->seq_len - target_seq_len;
    kv->seq_len    = target_seq_len;
    if (kv->total_seen >= (uint64_t)delta) {
        kv->total_seen -= (uint64_t)delta;
    } else {
        kv->total_seen = (uint64_t)target_seq_len;
    }
    return ASMIE_OK;
}

asmie_status_t asmie_kv_resolve_write_slot(const asmie_kv_cache_t *kv,
                                           uint32_t pos,
                                           uint32_t *phys_slot_out,
                                           uint32_t *new_seq_len_out,
                                           uint32_t *new_ring_head_out) {
    if (!kv || !phys_slot_out || !new_seq_len_out || !new_ring_head_out) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (kv->max_seq_len == 0U) {
        return ASMIE_ERR_BOUNDS;
    }

    if (kv->sink_len == 0U) {
        /* Standard linear KV cache */
        if (pos >= kv->max_seq_len) {
            return ASMIE_ERR_BOUNDS;
        }
        *phys_slot_out     = pos;
        *new_seq_len_out   = pos + 1U;
        *new_ring_head_out = 0U;
        return ASMIE_OK;
    }

    /* StreamingLLM attention-sink + circular ring buffer */
    uint32_t ring_cap = kv->max_seq_len - kv->sink_len;
    if (ring_cap == 0U) {
        return ASMIE_ERR_STATE;
    }

    if (pos < kv->sink_len) {
        /* Filling or rewriting pinned attention-sink region [0, sink_len) */
        *phys_slot_out     = pos;
        *new_seq_len_out   = pos + 1U;
        *new_ring_head_out = kv->sink_len;
        return ASMIE_OK;
    }

    /* Pre-wrap linear overwrite of an earlier position before any eviction */
    if (kv->ring_head == kv->sink_len &&
        kv->total_seen <= (uint64_t)kv->max_seq_len &&
        pos < kv->max_seq_len &&
        pos < kv->seq_len) {
        *phys_slot_out     = pos;
        *new_seq_len_out   = pos + 1U;
        *new_ring_head_out = kv->sink_len;
        return ASMIE_OK;
    }

    uint32_t ring_start = 0U;
    if (kv->ring_head >= kv->sink_len) {
        ring_start = kv->ring_head - kv->sink_len;
        if (ring_start >= ring_cap) {
            ring_start %= ring_cap;
        }
    }

    if (kv->seq_len < kv->max_seq_len) {
        /* Ring has free capacity (initial fill OR refilling after wrapped rollback) */
        uint32_t ring_used = (kv->seq_len > kv->sink_len)
                                 ? (kv->seq_len - kv->sink_len)
                                 : 0U;
        uint32_t write_off = ring_start + ring_used;
        if (write_off >= ring_cap) {
            write_off -= ring_cap;
        }
        *phys_slot_out     = kv->sink_len + write_off;
        *new_seq_len_out   = ((kv->seq_len < kv->sink_len) ? kv->sink_len : kv->seq_len) + 1U;
        *new_ring_head_out = kv->sink_len + ring_start;
        return ASMIE_OK;
    }

    /* Ring is full: evict oldest slot at ring_start and advance ring_head by 1 */
    uint32_t next_start = ring_start + 1U;
    if (next_start >= ring_cap) {
        next_start = 0U;
    }
    *phys_slot_out     = kv->sink_len + ring_start;
    *new_seq_len_out   = kv->max_seq_len;
    *new_ring_head_out = kv->sink_len + next_start;
    return ASMIE_OK;
}

void asmie_kv_commit_slot(asmie_kv_cache_t *kv,
                          uint32_t pos,
                          uint32_t new_seq_len,
                          uint32_t new_ring_head) {
    if (!kv) {
        return;
    }
    kv->seq_len    = new_seq_len;
    kv->ring_head  = new_ring_head;
    kv->total_seen = (uint64_t)pos + 1U;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
/* Freestanding Q4_0 row quantizer for Q4_0 KV cache (supports partial tail blocks!) */
static void kv_quantize_row_q4_0(void *dst_q4, const float *src, uint32_t n) {
    asmie_block_q4_0_t *blks = (asmie_block_q4_0_t *)dst_q4;
    uint32_t nb = (n + 31U) / 32U;
    uint32_t b, j;

    for (b = 0U; b < nb; b++) {
        uint32_t base = b * 32U;
        float    amax = 0.0f;
        float    maxv = 0.0f;
        for (j = 0U; j < 32U; j++) {
            if (base + j < n) {
                float av = asmie_fs_fabsf(src[base + j]);
                if (av > amax) {
                    amax = av;
                    maxv = src[base + j];
                }
            }
        }
        float d  = maxv / -8.0f;
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        blks[b].d = asmie_f32_to_f16(d);

        for (j = 0U; j < 16U; j++) {
            int32_t q0 = 8;
            int32_t q1 = 8;
            if (base + j < n) {
                float v0 = src[base + j] * id + 8.5f;
                q0 = (v0 < 0.0f) ? 0 : (int32_t)v0;
                if (q0 > 15) q0 = 15;
            }
            if (base + j + 16U < n) {
                float v1 = src[base + j + 16U] * id + 8.5f;
                q1 = (v1 < 0.0f) ? 0 : (int32_t)v1;
                if (q1 > 15) q1 = 15;
            }
            blks[b].qs[j] = (uint8_t)((uint32_t)q0 | ((uint32_t)q1 << 4));
        }
    }
}
#endif

static void kv_store_vec(asmie_dtype_t dt,
                         const asmie_kops_t *kops,
                         void *dst,
                         float *scale_dst,
                         const float *src,
                         uint32_t dim) {
    switch (dt) {
        case ASMIE_DTYPE_F32:
            asmie_fs_memcpy(dst, src, (size_t)dim * sizeof(float));
            break;
        case ASMIE_DTYPE_I8: {
            float s = 0.0f;
            if (kops && kops->quantize_row_i8) {
                kops->quantize_row_i8((int8_t *)dst, &s, src, (size_t)dim);
            }
            if (scale_dst) {
                *scale_dst = s;
            }
            break;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_DTYPE_F16: {
            asmie_f16_t *out = (asmie_f16_t *)dst;
            uint32_t i;
            for (i = 0U; i < dim; i++) {
                out[i] = asmie_f32_to_f16(src[i]);
            }
            break;
        }
        case ASMIE_DTYPE_Q8_0:
            if (kops && kops->quantize_row_q8_0) {
                uint32_t full = dim & ~31U;
                if (full > 0U) {
                    kops->quantize_row_q8_0(dst, src, (size_t)full);
                }
                if (full < dim) {
                    float pad[32];
                    asmie_fs_memzero(pad, sizeof(pad));
                    asmie_fs_memcpy(pad, src + full, (size_t)(dim - full) * sizeof(float));
                    asmie_block_q8_0_t *blk_tail =
                        (asmie_block_q8_0_t *)dst + (full / 32U);
                    kops->quantize_row_q8_0(blk_tail, pad, 32U);
                }
            }
            break;
        case ASMIE_DTYPE_Q4_0:
            kv_quantize_row_q4_0(dst, src, dim);
            break;
#endif
        default:
            break;
    }
}

asmie_status_t asmie_kv_write_layer(asmie_kv_cache_t *kv,
                                    const asmie_kops_t *kops,
                                    uint32_t layer_idx,
                                    uint32_t phys_slot,
                                    const float *k_vec,
                                    const float *v_vec) {
    if (!kv || !k_vec || !v_vec || !kv->k_data || !kv->v_data) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (layer_idx >= kv->n_layers || phys_slot >= kv->max_seq_len) {
        return ASMIE_ERR_BOUNDS;
    }

    uint32_t h;
    uint8_t *k_layer = (uint8_t *)kv->k_data + (size_t)layer_idx * kv->layer_stride_k;
    uint8_t *v_layer = (uint8_t *)kv->v_data + (size_t)layer_idx * kv->layer_stride_v;

    for (h = 0U; h < kv->n_kv_heads; h++) {
        uint8_t *k_dst = k_layer + (size_t)h * kv->head_stride_k +
                         (size_t)phys_slot * kv->token_stride_k;
        uint8_t *v_dst = v_layer + (size_t)h * kv->head_stride_v +
                         (size_t)phys_slot * kv->token_stride_v;
        float *k_sc = NULL;
        float *v_sc = NULL;
        if (kv->kv_dtype == ASMIE_DTYPE_I8 && kv->k_scales && kv->v_scales) {
            size_t sc_off = ((size_t)layer_idx * (size_t)kv->n_kv_heads + (size_t)h) *
                            (size_t)kv->max_seq_len + (size_t)phys_slot;
            k_sc = &kv->k_scales[sc_off];
            v_sc = &kv->v_scales[sc_off];
        }

        kv_store_vec(kv->kv_dtype, kops, k_dst, k_sc,
                     k_vec + (size_t)h * (size_t)kv->head_dim, kv->head_dim);
        kv_store_vec(kv->kv_dtype, kops, v_dst, v_sc,
                     v_vec + (size_t)h * (size_t)kv->v_head_dim, kv->v_head_dim);
    }

    return ASMIE_OK;
}

void asmie_kv_fill_attn_params(const asmie_kv_cache_t *kv,
                               uint32_t layer_idx,
                               uint32_t kv_head_idx,
                               uint32_t kv_len,
                               uint32_t ring_head_eff,
                               float scale,
                               float softcap,
                               float *scratch,
                               asmie_attn_params_t *out) {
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

    uint32_t ring_cap   = 0U;
    uint32_t ring_start = 0U;
    if (kv->sink_len > 0U && kv->max_seq_len > kv->sink_len) {
        ring_cap = kv->max_seq_len - kv->sink_len;
        if (ring_head_eff >= kv->sink_len) {
            ring_start = (ring_head_eff - kv->sink_len) % ring_cap;
        }
    }

    out->k_cache         = k_head;
    out->v_cache         = v_head;
    out->k_scales        = k_sc;
    out->v_scales        = v_sc;
    out->scratch         = scratch;
    out->kv_len          = kv_len;
    out->head_dim        = kv->head_dim;
    out->v_head_dim      = kv->v_head_dim;
    out->kv_stride_bytes = (uint32_t)kv->token_stride_k;
    out->kv_dtype        = (uint32_t)kv->kv_dtype;
    out->sink_len        = kv->sink_len;
    out->ring_start      = ring_start;
    out->ring_cap        = ring_cap;
    out->scale           = scale;
    out->softcap         = softcap;
}

#if !ASMIE_ARCH_ARM_CORTEX_M
asmie_status_t asmie_kv_write_layer_tq(asmie_kv_cache_t *kv,
                                       uint32_t layer_idx,
                                       uint32_t phys_slot,
                                       uint64_t seed,
                                       const float *k_vec,
                                       const float *v_vec) {
    if (!kv || !k_vec || !v_vec || !kv->k_data || !kv->v_data) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (layer_idx >= kv->n_layers || phys_slot >= kv->max_seq_len) {
        return ASMIE_ERR_BOUNDS;
    }
    uint32_t dk_pad = kv_tq_pad_dim(kv->head_dim);
    uint32_t dv_pad = kv_tq_pad_dim(kv->v_head_dim);
    if (dk_pad > 256U || dv_pad > 256U) {
        return ASMIE_ERR_UNSUPPORTED;
    }

    uint64_t seed_k = seed ^ ((uint64_t)layer_idx * UINT64_C(0x9E3779B97F4A7C15));
    uint64_t seed_v = seed_k ^ UINT64_C(0xBF58476D1CE4E5B9);
    uint8_t *k_layer = (uint8_t *)kv->k_data + (size_t)layer_idx * kv->layer_stride_k;
    uint8_t *v_layer = (uint8_t *)kv->v_data + (size_t)layer_idx * kv->layer_stride_v;
    float    rot_buf[256];
    uint32_t h;

    for (h = 0U; h < kv->n_kv_heads; h++) {
        uint8_t *k_dst = k_layer + (size_t)h * kv->head_stride_k +
                         (size_t)phys_slot * kv->token_stride_k;
        uint8_t *v_dst = v_layer + (size_t)h * kv->head_stride_v +
                         (size_t)phys_slot * kv->token_stride_v;

        asmie_fs_memzero(rot_buf, (size_t)dk_pad * sizeof(float));
        asmie_fs_memcpy(rot_buf, k_vec + (size_t)h * (size_t)kv->head_dim,
                        (size_t)kv->head_dim * sizeof(float));
        asmie_status_t st = asmie_fwht_f32(rot_buf, dk_pad, seed_k ^ (uint64_t)h);
        if (st != ASMIE_OK) return st;
        st = asmie_turboquant_pack_3bit(k_dst, rot_buf, dk_pad);
        if (st != ASMIE_OK) return st;

        asmie_fs_memzero(rot_buf, (size_t)dv_pad * sizeof(float));
        asmie_fs_memcpy(rot_buf, v_vec + (size_t)h * (size_t)kv->v_head_dim,
                        (size_t)kv->v_head_dim * sizeof(float));
        st = asmie_fwht_f32(rot_buf, dv_pad, seed_v ^ (uint64_t)h);
        if (st != ASMIE_OK) return st;
        st = asmie_turboquant_pack_3bit(v_dst, rot_buf, dv_pad);
        if (st != ASMIE_OK) return st;
    }
    return ASMIE_OK;
}

void asmie_kv_attn_head_tq(const asmie_kv_cache_t *kv,
                           uint32_t layer_idx,
                           uint32_t kv_head_idx,
                           uint32_t kv_len,
                           uint32_t ring_head_eff,
                           uint32_t sliding_window,
                           uint64_t seed,
                           float scale,
                           float softcap,
                           const float *q,
                           float *out) {
    if (!kv || !q || !out || kv_len == 0U) {
        return;
    }
    uint32_t dk_pad = kv_tq_pad_dim(kv->head_dim);
    uint32_t dv_pad = kv_tq_pad_dim(kv->v_head_dim);
    if (dk_pad > 256U || dv_pad > 256U) {
        asmie_fs_memzero(out, (size_t)kv->v_head_dim * sizeof(float));
        return;
    }

    uint64_t seed_k = (seed ^ ((uint64_t)layer_idx * UINT64_C(0x9E3779B97F4A7C15))) ^
                      (uint64_t)kv_head_idx;
    uint64_t seed_v = (seed ^ ((uint64_t)layer_idx * UINT64_C(0x9E3779B97F4A7C15)) ^
                       UINT64_C(0xBF58476D1CE4E5B9)) ^
                      (uint64_t)kv_head_idx;

    float q_rot[256];
    float v_rot[256];
    float o_rot[256];
    asmie_fs_memzero(q_rot, (size_t)dk_pad * sizeof(float));
    asmie_fs_memcpy(q_rot, q, (size_t)kv->head_dim * sizeof(float));
    (void)asmie_fwht_f32(q_rot, dk_pad, seed_k);
    asmie_fs_memzero(o_rot, (size_t)dv_pad * sizeof(float));

    const uint8_t *k_head = (const uint8_t *)kv->k_data +
                            (size_t)layer_idx * kv->layer_stride_k +
                            (size_t)kv_head_idx * kv->head_stride_k;
    const uint8_t *v_head = (const uint8_t *)kv->v_data +
                            (size_t)layer_idx * kv->layer_stride_v +
                            (size_t)kv_head_idx * kv->head_stride_v;

    uint32_t ring_cap   = 0U;
    uint32_t ring_start = 0U;
    if (kv->sink_len > 0U && kv->max_seq_len > kv->sink_len) {
        ring_cap = kv->max_seq_len - kv->sink_len;
        if (ring_head_eff >= kv->sink_len) {
            ring_start = (ring_head_eff - kv->sink_len) % ring_cap;
        }
    }

    uint32_t t_start = 0U;
    if (sliding_window > 0U && kv_len > sliding_window) {
        t_start = kv_len - sliding_window;
    }

    float max_s = -3.402823466e+38f;
    float sum_e = 0.0f;
    int   first = 1;
    uint32_t t, j;

    for (t = t_start; t < kv_len; t++) {
        uint32_t phys = t;
        if (kv->sink_len > 0U && ring_cap > 0U && t >= kv->sink_len) {
            uint32_t off = (ring_start + (t - kv->sink_len)) % ring_cap;
            phys = kv->sink_len + off;
        }

        const uint8_t *kp = k_head + (size_t)phys * kv->token_stride_k;
        const uint8_t *vp = v_head + (size_t)phys * kv->token_stride_v;

        float s = asmie_turboquant_dot_3bit(q_rot, kp, dk_pad) * scale;
        if (softcap > 0.0f) {
            s = softcap * asmie_fs_tanhf(s / softcap);
        }

        (void)asmie_turboquant_unpack_3bit(v_rot, vp, dv_pad);

        if (first) {
            max_s = s;
            sum_e = 1.0f;
            for (j = 0U; j < dv_pad; j++) {
                o_rot[j] = v_rot[j];
            }
            first = 0;
        } else if (s > max_s) {
            float corr = asmie_fs_expf(max_s - s);
            sum_e = sum_e * corr + 1.0f;
            for (j = 0U; j < dv_pad; j++) {
                o_rot[j] = o_rot[j] * corr + v_rot[j];
            }
            max_s = s;
        } else {
            float w = asmie_fs_expf(s - max_s);
            sum_e += w;
            for (j = 0U; j < dv_pad; j++) {
                o_rot[j] += w * v_rot[j];
            }
        }
    }

    if (sum_e > 0.0f) {
        float inv_l = 1.0f / sum_e;
        for (j = 0U; j < dv_pad; j++) {
            o_rot[j] *= inv_l;
        }
    }

    /* Orthonormal involution FWHT(FWHT(v, seed_v), seed_v) == v restores unrotated output! */
    (void)asmie_fwht_f32(o_rot, dv_pad, seed_v);
    asmie_fs_memcpy(out, o_rot, (size_t)kv->v_head_dim * sizeof(float));
}
#endif
