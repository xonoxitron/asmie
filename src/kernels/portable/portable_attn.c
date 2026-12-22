/*
 * ASMIE - Assembly Inference Engine
 * src/kernels/portable/portable_attn.c - Online-Tiled FlashAttention & SSM Scan
 *
 * 100% freestanding ISO C99, O(v_head_dim) working memory (zero O(seq_len) buffers!).
 * Supports:
 *   - F32, F16, I8 (per-token scales), Q8_0, and Q4_0 KV caches
 *   - StreamingLLM attention-sink + circular ring buffer wrap
 *   - Gemma-2 logit softcapping (softcap * tanh(s / softcap))
 *   - DeepSeek MLA asymmetric head_dim != v_head_dim
 *   - Mamba selective scan (mode == 0) & RWKV matrix WKV step (mode == 1)
 */

#include "portable_internal.h"

#define ASMIE_ATTN_TILE_BC 16U

/* ============================================================================
 * 1. Typed KV Dot & Weighted V Accumulation Helpers
 * ============================================================================ */

static size_t asmie_kv_default_stride(uint32_t kv_dtype, uint32_t dim) {
    switch ((asmie_dtype_t)kv_dtype) {
        case ASMIE_DTYPE_F32:  return (size_t)dim * sizeof(float);
        case ASMIE_DTYPE_I8:   return (size_t)dim * sizeof(int8_t);
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_DTYPE_F16:  return (size_t)dim * sizeof(asmie_f16_t);
        case ASMIE_DTYPE_Q8_0: return (((size_t)dim + ASMIE_QK_Q8_0 - 1U) / ASMIE_QK_Q8_0) * sizeof(asmie_block_q8_0_t);
        case ASMIE_DTYPE_Q4_0: return (((size_t)dim + ASMIE_QK_Q4_0 - 1U) / ASMIE_QK_Q4_0) * sizeof(asmie_block_q4_0_t);
#endif
        default:               return (size_t)dim * sizeof(float);
    }
}

static float asmie_dot_q_k_typed(const float *q, const uint8_t *k_ptr,
                                 const float *k_scales, uint32_t phys,
                                 uint32_t head_dim, uint32_t kv_dtype) {
    float acc = 0.0f;
    uint32_t d;

    switch ((asmie_dtype_t)kv_dtype) {
        case ASMIE_DTYPE_F32: {
            const float *kf = (const float *)(const void *)k_ptr;
            for (d = 0U; d < head_dim; ++d) {
                acc += q[d] * kf[d];
            }
            return acc;
        }
        case ASMIE_DTYPE_I8: {
            const int8_t *ki = (const int8_t *)k_ptr;
            float ks = (k_scales != NULL) ? k_scales[phys] : 1.0f;
            for (d = 0U; d < head_dim; ++d) {
                acc += q[d] * (float)ki[d];
            }
            return acc * ks;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_DTYPE_F16: {
            const asmie_f16_t *kh = (const asmie_f16_t *)(const void *)k_ptr;
            for (d = 0U; d < head_dim; ++d) {
                acc += q[d] * asmie_f16_to_f32(kh[d]);
            }
            return acc;
        }
        case ASMIE_DTYPE_Q8_0: {
            const asmie_block_q8_0_t *kb = (const asmie_block_q8_0_t *)(const void *)k_ptr;
            uint32_t nb = (head_dim + ASMIE_QK_Q8_0 - 1U) / ASMIE_QK_Q8_0;
            uint32_t b, j;
            for (b = 0U; b < nb; ++b) {
                uint32_t base = b * ASMIE_QK_Q8_0;
                uint32_t lim  = (head_dim - base < ASMIE_QK_Q8_0) ? (head_dim - base) : ASMIE_QK_Q8_0;
                float dk = asmie_f16_to_f32(kb[b].d);
                float sub = 0.0f;
                const float *qb = q + base;
                for (j = 0U; j < lim; ++j) {
                    sub += qb[j] * (float)kb[b].qs[j];
                }
                acc += dk * sub;
            }
            return acc;
        }
        case ASMIE_DTYPE_Q4_0: {
            const asmie_block_q4_0_t *kb = (const asmie_block_q4_0_t *)(const void *)k_ptr;
            uint32_t nb = (head_dim + ASMIE_QK_Q4_0 - 1U) / ASMIE_QK_Q4_0;
            uint32_t b, j;
            for (b = 0U; b < nb; ++b) {
                uint32_t base = b * ASMIE_QK_Q4_0;
                float dk = asmie_f16_to_f32(kb[b].d);
                float sub = 0.0f;
                const float *qb = q + base;
                for (j = 0U; j < 16U; ++j) {
                    uint8_t byte = kb[b].qs[j];
                    if (base + j < head_dim) {
                        sub += qb[j] * (float)((int32_t)(byte & 0x0FU) - 8);
                    }
                    if (base + j + 16U < head_dim) {
                        sub += qb[j + 16U] * (float)((int32_t)(byte >> 4) - 8);
                    }
                }
                acc += dk * sub;
            }
            return acc;
        }
#endif
        default:
            return 0.0f;
    }
}

static void asmie_axpy_v_typed(float *o, const uint8_t *v_ptr, float w,
                               const float *v_scales, uint32_t phys,
                               uint32_t v_head_dim, uint32_t kv_dtype) {
    uint32_t d;

    switch ((asmie_dtype_t)kv_dtype) {
        case ASMIE_DTYPE_F32: {
            const float *vf = (const float *)(const void *)v_ptr;
            for (d = 0U; d < v_head_dim; ++d) {
                o[d] += w * vf[d];
            }
            break;
        }
        case ASMIE_DTYPE_I8: {
            const int8_t *vi = (const int8_t *)v_ptr;
            float ws = w * ((v_scales != NULL) ? v_scales[phys] : 1.0f);
            for (d = 0U; d < v_head_dim; ++d) {
                o[d] += ws * (float)vi[d];
            }
            break;
        }
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_DTYPE_F16: {
            const asmie_f16_t *vh = (const asmie_f16_t *)(const void *)v_ptr;
            for (d = 0U; d < v_head_dim; ++d) {
                o[d] += w * asmie_f16_to_f32(vh[d]);
            }
            break;
        }
        case ASMIE_DTYPE_Q8_0: {
            const asmie_block_q8_0_t *vb = (const asmie_block_q8_0_t *)(const void *)v_ptr;
            uint32_t nb = (v_head_dim + ASMIE_QK_Q8_0 - 1U) / ASMIE_QK_Q8_0;
            uint32_t b, j;
            for (b = 0U; b < nb; ++b) {
                uint32_t base = b * ASMIE_QK_Q8_0;
                uint32_t lim  = (v_head_dim - base < ASMIE_QK_Q8_0) ? (v_head_dim - base) : ASMIE_QK_Q8_0;
                float wv = w * asmie_f16_to_f32(vb[b].d);
                float *ob = o + base;
                for (j = 0U; j < lim; ++j) {
                    ob[j] += wv * (float)vb[b].qs[j];
                }
            }
            break;
        }
        case ASMIE_DTYPE_Q4_0: {
            const asmie_block_q4_0_t *vb = (const asmie_block_q4_0_t *)(const void *)v_ptr;
            uint32_t nb = (v_head_dim + ASMIE_QK_Q4_0 - 1U) / ASMIE_QK_Q4_0;
            uint32_t b, j;
            for (b = 0U; b < nb; ++b) {
                uint32_t base = b * ASMIE_QK_Q4_0;
                float wv = w * asmie_f16_to_f32(vb[b].d);
                float *ob = o + base;
                for (j = 0U; j < 16U; ++j) {
                    uint8_t byte = vb[b].qs[j];
                    if (base + j < v_head_dim) {
                        ob[j] += wv * (float)((int32_t)(byte & 0x0FU) - 8);
                    }
                    if (base + j + 16U < v_head_dim) {
                        ob[j + 16U] += wv * (float)((int32_t)(byte >> 4) - 8);
                    }
                }
            }
            break;
        }
#endif
        default:
            break;
    }
}

/* ============================================================================
 * 2. Online-Tiled FlashAttention (O(v_head_dim) Working SRAM)
 * ============================================================================ */

void asmie_portable_flash_attn_head_f32(float *out, const float *q,
                                        const asmie_attn_params_t *p) {
    const uint8_t *k_base;
    const uint8_t *v_base;
    float *o_acc;
    uint32_t kv_len, head_dim, v_head_dim, kv_dtype;
    uint32_t sink_len, ring_start, ring_cap;
    size_t k_stride, v_stride;
    float scale, softcap, inv_softcap;
    float m_run = 0.0f;
    float l_run = 0.0f;
    float inv_l;
    uint32_t t0, d;

    if (out == NULL || q == NULL || p == NULL) {
        return;
    }

    head_dim   = p->head_dim;
    v_head_dim = (p->v_head_dim != 0U) ? p->v_head_dim : head_dim;
    kv_len     = p->kv_len;
    kv_dtype   = p->kv_dtype;
    sink_len   = p->sink_len;
    ring_start = p->ring_start;
    ring_cap   = p->ring_cap;

    if (head_dim == 0U || v_head_dim == 0U) {
        return;
    }

    /* Protect against out == q aliasing if caller provided scratch */
    o_acc = (out == q && p->scratch != NULL) ? p->scratch : out;
    for (d = 0U; d < v_head_dim; ++d) {
        o_acc[d] = 0.0f;
    }
    if (kv_len == 0U || p->k_cache == NULL || p->v_cache == NULL) {
        if (o_acc != out) {
            for (d = 0U; d < v_head_dim; ++d) {
                out[d] = 0.0f;
            }
        }
        return;
    }

    k_base   = (const uint8_t *)p->k_cache;
    v_base   = (const uint8_t *)p->v_cache;
    k_stride = (p->kv_stride_bytes != 0U)
                   ? (size_t)p->kv_stride_bytes
                   : asmie_kv_default_stride(kv_dtype, head_dim);
    v_stride = (p->kv_stride_bytes != 0U)
                   ? (size_t)p->kv_stride_bytes
                   : asmie_kv_default_stride(kv_dtype, v_head_dim);

    scale       = (p->scale != 0.0f) ? p->scale : asmie_portable_rsqrtf((float)head_dim);
    softcap     = p->softcap;
    inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (t0 = 0U; t0 < kv_len; t0 += ASMIE_ATTN_TILE_BC) {
        uint32_t t_end = t0 + ASMIE_ATTN_TILE_BC;
        uint32_t tile_n;
        float scores[ASMIE_ATTN_TILE_BC];
        uint32_t phys_idx[ASMIE_ATTN_TILE_BC];
        float m_tile = 0.0f;
        float m_new;
        uint32_t j;

        if (t_end > kv_len) {
            t_end = kv_len;
        }
        tile_n = t_end - t0;

        /* 1. Compute B_c tile scores resolving StreamingLLM sink-ring slot */
        for (j = 0U; j < tile_n; ++j) {
            uint32_t t = t0 + j;
            uint32_t phys = (t < sink_len || ring_cap == 0U)
                                ? t
                                : (sink_len + ((ring_start + (t - sink_len)) % ring_cap));
            const uint8_t *k_ptr = k_base + (size_t)phys * k_stride;
            float s = asmie_dot_q_k_typed(q, k_ptr, p->k_scales, phys, head_dim, kv_dtype) * scale;

            if (softcap > 0.0f) {
                s = softcap * asmie_portable_tanhf(s * inv_softcap);
            }
            phys_idx[j] = phys;
            scores[j]   = s;
            if (j == 0U || s > m_tile) {
                m_tile = s;
            }
        }

        /* 2. Single online softmax rescale per B_c-token tile */
        if (t0 == 0U) {
            m_new = m_tile;
        } else {
            m_new = (m_tile > m_run) ? m_tile : m_run;
            if (m_new > m_run) {
                float alpha = asmie_portable_expf(m_run - m_new);
                l_run *= alpha;
                for (d = 0U; d < v_head_dim; ++d) {
                    o_acc[d] *= alpha;
                }
            }
        }

        /* 3. Accumulate exp(scores[j] - m_new) * V[phys_idx[j]] */
        for (j = 0U; j < tile_n; ++j) {
            float diff = (scores[j] == m_new) ? 0.0f : (scores[j] - m_new);
            float w = asmie_portable_expf(diff);
            uint32_t phys = phys_idx[j];
            const uint8_t *v_ptr = v_base + (size_t)phys * v_stride;
            l_run += w;
            asmie_axpy_v_typed(o_acc, v_ptr, w, p->v_scales, phys, v_head_dim, kv_dtype);
        }

        m_run = m_new;
    }

    /* 4. Deferred single normalization (FlashAttention-2) */
    inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (d = 0U; d < v_head_dim; ++d) {
        out[d] = o_acc[d] * inv_l;
    }
}

/* ============================================================================
 * 3. State Space Model (Mamba Selective Scan & RWKV Matrix WKV) Step
 * ============================================================================ */

void asmie_portable_ssm_scan_step_f32(float *out, const asmie_ssm_params_t *p) {
    uint32_t d_inner, d_state, i, s;

    if (out == NULL || p == NULL || p->state == NULL || p->x == NULL ||
        p->a_param == NULL || p->b_param == NULL || p->c_param == NULL) {
        return;
    }
    d_inner = p->d_inner;
    d_state = p->d_state;

    if (p->mode == 0U) {
        /* Mode 0: Mamba Selective Scan (ZOH discretization)
         *   a_bar = exp(dt[i] * A[i, s])
         *   h[i, s] = a_bar * h[i, s] + (dt[i] * B[s]) * x[i]
         *   out[i]  = sum_s(h[i, s] * C[s]) + D[i] * x[i]
         */
        for (i = 0U; i < d_inner; ++i) {
            float xi  = p->x[i];
            float dti = (p->dt != NULL) ? p->dt[i] : 1.0f;
            float y   = (p->d_skip != NULL) ? (p->d_skip[i] * xi) : 0.0f;
            size_t row_off = (size_t)i * (size_t)d_state;

            for (s = 0U; s < d_state; ++s) {
                size_t idx  = row_off + (size_t)s;
                float a_bar = asmie_portable_expf(dti * p->a_param[idx]);
                float b_bar = dti * p->b_param[s];
                float h_new = a_bar * p->state[idx] + b_bar * xi;
                p->state[idx] = h_new;
                y += h_new * p->c_param[s];
            }
            out[i] = y;
        }
    } else {
        /* Mode 1: RWKV Matrix WKV Step
         *   kv      = B[s] * x[i]  (key * value)
         *   out[i]  = sum_s(C[s] * (state[i, s] + D[i] * kv))
         *   state[i, s] = exp(dt[i] * A[i, s]) * state[i, s] + kv
         */
        for (i = 0U; i < d_inner; ++i) {
            float xi  = p->x[i];
            float dti = (p->dt != NULL) ? p->dt[i] : 1.0f;
            float u   = (p->d_skip != NULL) ? p->d_skip[i] : 0.0f;
            float y   = 0.0f;
            size_t row_off = (size_t)i * (size_t)d_state;

            for (s = 0U; s < d_state; ++s) {
                size_t idx  = row_off + (size_t)s;
                float kv    = p->b_param[s] * xi;
                float h_old = p->state[idx];
                float decay = asmie_portable_expf(dti * p->a_param[idx]);
                y += p->c_param[s] * (h_old + u * kv);
                p->state[idx] = decay * h_old + kv;
            }
            out[i] = y;
        }
    }
}
