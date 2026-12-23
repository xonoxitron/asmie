/*
 * ASMIE - Assembly Inference Engine
 * format_gguf.c - Zero-Dependency Native GGUF v2 & v3 Model Loader
 *
 * Parses GGUF headers, all 13 KV metadata types (including nested arrays),
 * model architecture & hyperparameters, embedded tokenizer (tokens/scores/merges),
 * and zero-copy aligned tensor payloads across all GGML dtypes.
 */

#include "formats_internal.h"

#if ASMIE_FREESTANDING

asmie_status_t asmie_load_gguf(asmie_model_t *model_out,
                               const asmie_io_t *io,
                               const asmie_load_options_t *opts) {
    ASMIE_UNUSED(model_out);
    ASMIE_UNUSED(io);
    ASMIE_UNUSED(opts);
    return ASMIE_ERR_UNSUPPORTED;
}

#else /* !ASMIE_FREESTANDING */

#include <stdlib.h>

/* GGUF KV value types (gguf spec v2/v3) */
enum {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12
};

static asmie_dtype_t ggml_type_to_asmie(uint32_t ggml_type) {
    switch (ggml_type) {
        case 0U:  return ASMIE_DTYPE_F32;
        case 1U:  return ASMIE_DTYPE_F16;
        case 2U:  return ASMIE_DTYPE_Q4_0;
        case 3U:  return ASMIE_DTYPE_Q4_1;
        case 8U:  return ASMIE_DTYPE_Q8_0;
        case 12U: return ASMIE_DTYPE_Q4_K;
        case 14U: return ASMIE_DTYPE_Q6_K;
        case 15U: return ASMIE_DTYPE_Q8_K;
        case 24U: return ASMIE_DTYPE_I8;
        case 25U: return ASMIE_DTYPE_I16;
        case 26U: return ASMIE_DTYPE_I32;
        case 30U: return ASMIE_DTYPE_BF16;
        case 34U: return ASMIE_DTYPE_TQ1_0;
        case 35U: return ASMIE_DTYPE_TQ2_0;
        case 36U: return ASMIE_DTYPE_TQ1_58; /* Optional ASMIE extension */
        case 39U: return ASMIE_DTYPE_MXFP4;  /* GGML_TYPE_MXFP4 = 39 (OCP MX v1.0) */
        case 158U: return ASMIE_DTYPE_TQ1_58;
        default:  return ASMIE_DTYPE_COUNT;
    }
}

#if !ASMIE_ARCH_ARM_CORTEX_M
typedef enum gguf_frontier_kind_e {
    GGUF_FT_NONE = 0,
    GGUF_FT_Q_NORM,
    GGUF_FT_K_NORM,
    GGUF_FT_WO_GATE,
    GGUF_FT_DN_A,
    GGUF_FT_DN_B,
    GGUF_FT_DN_G,
    GGUF_FT_DN_NORM
} gguf_frontier_kind_t;

static gguf_frontier_kind_t gguf_parse_frontier_tensor(const char *name, uint16_t *layer_out) {
    const char *p = name;
    const char *sub = NULL;
    uint32_t lval = 0U;
    size_t digits = 0U;

    if (!name) {
        return GGUF_FT_NONE;
    }
    if (fmt_str_has_prefix(p, "blk.")) {
        p += 4;
    } else if (fmt_str_has_prefix(p, "model.layers.")) {
        p += 13;
    } else if (fmt_str_has_prefix(p, "layers.")) {
        p += 7;
    } else {
        return GGUF_FT_NONE;
    }

    while (p[digits] >= '0' && p[digits] <= '9') {
        lval = lval * 10U + (uint32_t)(p[digits] - '0');
        if (lval > 65534U) {
            return GGUF_FT_NONE;
        }
        ++digits;
    }
    if (digits == 0U || p[digits] != '.') {
        return GGUF_FT_NONE;
    }
    sub = p + digits + 1U;
    if (layer_out) {
        *layer_out = (uint16_t)lval;
    }

    /* QK-Norm (Qwen3 / Qwen3-Next / Gemma-3 / Llama-4) */
    if (fmt_strcmp(sub, "attn_q_norm.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.q_norm.weight") == 0 ||
        fmt_strcmp(sub, "attention.q_norm.weight") == 0) {
        return GGUF_FT_Q_NORM;
    }
    if (fmt_strcmp(sub, "attn_k_norm.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.k_norm.weight") == 0 ||
        fmt_strcmp(sub, "attention.k_norm.weight") == 0) {
        return GGUF_FT_K_NORM;
    }

    /* Attention Output Gate (Qwen3-Next) */
    if (fmt_strcmp(sub, "attn_output_gate.weight") == 0 ||
        fmt_strcmp(sub, "attn_gate.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.o_gate.weight") == 0) {
        return GGUF_FT_WO_GATE;
    }

    /* Gated DeltaNet Linear-Attention Projections (Qwen3-Next) */
    if (fmt_strcmp(sub, "ssm_alpha.weight") == 0 ||
        fmt_strcmp(sub, "ssm_alpha") == 0 ||
        fmt_strcmp(sub, "linear_attn.a_proj.weight") == 0 ||
        fmt_strcmp(sub, "deltanet.a_proj.weight") == 0 ||
        fmt_strcmp(sub, "dn_a_proj.weight") == 0) {
        return GGUF_FT_DN_A;
    }
    if (fmt_strcmp(sub, "ssm_beta.weight") == 0 ||
        fmt_strcmp(sub, "ssm_beta") == 0 ||
        fmt_strcmp(sub, "linear_attn.b_proj.weight") == 0 ||
        fmt_strcmp(sub, "deltanet.b_proj.weight") == 0 ||
        fmt_strcmp(sub, "dn_b_proj.weight") == 0) {
        return GGUF_FT_DN_B;
    }
    if (fmt_strcmp(sub, "ssm_g.weight") == 0 ||
        fmt_strcmp(sub, "ssm_gate.weight") == 0 ||
        fmt_strcmp(sub, "linear_attn.g_proj.weight") == 0 ||
        fmt_strcmp(sub, "deltanet.g_proj.weight") == 0 ||
        fmt_strcmp(sub, "dn_g_proj.weight") == 0) {
        return GGUF_FT_DN_G;
    }
    if (fmt_strcmp(sub, "ssm_norm.weight") == 0 ||
        fmt_strcmp(sub, "linear_attn.norm.weight") == 0 ||
        fmt_strcmp(sub, "deltanet.norm.weight") == 0 ||
        fmt_strcmp(sub, "dn_norm.weight") == 0) {
        return GGUF_FT_DN_NORM;
    }

    return GGUF_FT_NONE;
}

static void gguf_bind_frontier_tensor(asmie_model_t *model,
                                      gguf_frontier_kind_t kind,
                                      uint16_t layer_idx,
                                      const asmie_tensor_t *t) {
    asmie_layer_weights_t *L;
    if (!model || !model->layers || (uint32_t)layer_idx >= model->cfg.n_layers) {
        return;
    }
    L = &model->layers[layer_idx];
    if (t->io_bytes > 0U) {
        uint64_t t_start = t->io_offset;
        uint64_t t_end = t->io_offset + t->io_bytes;
        if (L->io_layer_bytes == 0U) {
            L->io_layer_offset = t_start;
            L->io_layer_bytes = t->io_bytes;
        } else {
            uint64_t cur_end = L->io_layer_offset + L->io_layer_bytes;
            if (t_start < L->io_layer_offset) L->io_layer_offset = t_start;
            if (t_end > cur_end) cur_end = t_end;
            L->io_layer_bytes = cur_end - L->io_layer_offset;
        }
    }
    switch (kind) {
        case GGUF_FT_Q_NORM:
            L->q_norm_w = *t;
            L->layer_flags |= ASMIE_LAYER_FLAG_QK_NORM;
            break;
        case GGUF_FT_K_NORM:
            L->k_norm_w = *t;
            L->layer_flags |= ASMIE_LAYER_FLAG_QK_NORM;
            break;
        case GGUF_FT_WO_GATE:
            L->wo_gate = *t;
            L->layer_flags |= ASMIE_LAYER_FLAG_ATTN_OUT_GATE;
            break;
        case GGUF_FT_DN_A:
            L->dn_a_proj = *t;
            L->type = ASMIE_LAYER_GATED_DELTANET;
            break;
        case GGUF_FT_DN_B:
            L->dn_b_proj = *t;
            L->type = ASMIE_LAYER_GATED_DELTANET;
            break;
        case GGUF_FT_DN_G:
            L->dn_g_proj = *t;
            L->type = ASMIE_LAYER_GATED_DELTANET;
            break;
        case GGUF_FT_DN_NORM:
            L->dn_norm_w = *t;
            L->type = ASMIE_LAYER_GATED_DELTANET;
            break;
        case GGUF_FT_NONE:
        default:
            break;
    }
}
#endif /* !ASMIE_ARCH_ARM_CORTEX_M */

typedef struct gguf_reader_s {
    const asmie_io_t *io;
    uint64_t          pos;
    uint64_t          skip_ops;
} gguf_reader_t;

static asmie_status_t gr_read(gguf_reader_t *r, void *dst, size_t n) {
    asmie_status_t st = fmt_io_read_exact(r->io, r->pos, dst, n);
    if (st == ASMIE_OK) {
        r->pos += (uint64_t)n;
    }
    return st;
}

static asmie_status_t gr_u8(gguf_reader_t *r, uint8_t *out) {
    return gr_read(r, out, 1U);
}

static asmie_status_t gr_u16(gguf_reader_t *r, uint16_t *out) {
    uint8_t b[2];
    asmie_status_t st = gr_read(r, b, 2U);
    if (st == ASMIE_OK) *out = fmt_read_u16_le(b);
    return st;
}

static asmie_status_t gr_u32(gguf_reader_t *r, uint32_t *out) {
    uint8_t b[4];
    asmie_status_t st = gr_read(r, b, 4U);
    if (st == ASMIE_OK) *out = fmt_read_u32_le(b);
    return st;
}

static asmie_status_t gr_u64(gguf_reader_t *r, uint64_t *out) {
    uint8_t b[8];
    asmie_status_t st = gr_read(r, b, 8U);
    if (st == ASMIE_OK) *out = fmt_read_u64_le(b);
    return st;
}

static asmie_status_t gr_f32(gguf_reader_t *r, float *out) {
    uint8_t b[4];
    asmie_status_t st = gr_read(r, b, 4U);
    if (st == ASMIE_OK) *out = fmt_read_f32_le(b);
    return st;
}

static asmie_status_t gr_f64(gguf_reader_t *r, double *out) {
    uint8_t b[8];
    asmie_status_t st = gr_read(r, b, 8U);
    if (st == ASMIE_OK) *out = fmt_read_f64_le(b);
    return st;
}

static asmie_status_t gr_skip(gguf_reader_t *r, uint64_t n) {
    if (n > r->io->size || r->pos > r->io->size - n) {
        return ASMIE_ERR_BOUNDS;
    }
    r->pos += n;
    return ASMIE_OK;
}

static asmie_status_t gr_string_buf(gguf_reader_t *r, char *out, size_t out_cap, uint64_t *raw_len_out) {
    uint64_t slen = 0U;
    asmie_status_t st = gr_u64(r, &slen);
    if (st != ASMIE_OK) return st;
    if (slen > r->io->size || r->pos > r->io->size - slen) {
        return ASMIE_ERR_BOUNDS;
    }
    if (raw_len_out) *raw_len_out = slen;
    if (out && out_cap > 0U) {
        size_t copy_n = (slen < (uint64_t)(out_cap - 1U)) ? (size_t)slen : (out_cap - 1U);
        st = gr_read(r, out, copy_n);
        if (st != ASMIE_OK) return st;
        out[copy_n] = '\0';
        if (slen > (uint64_t)copy_n) {
            return gr_skip(r, slen - (uint64_t)copy_n);
        }
        return ASMIE_OK;
    }
    return gr_skip(r, slen);
}

static size_t gguf_scalar_size(uint32_t vtype) {
    switch (vtype) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1U;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2U;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4U;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8U;
        default:                return 0U;
    }
}

static asmie_status_t gr_skip_value(gguf_reader_t *r, uint32_t vtype, int depth) {
    size_t sz;
    if (depth > FMT_MAX_GGUF_DEPTH) {
        return ASMIE_ERR_FORMAT;
    }
    if (r->skip_ops >= (uint64_t)FMT_MAX_GGUF_SKIP_OPS) {
        return ASMIE_ERR_FORMAT;
    }
    ++r->skip_ops;
    sz = gguf_scalar_size(vtype);
    if (sz > 0U) {
        return gr_skip(r, (uint64_t)sz);
    }
    if (vtype == GGUF_TYPE_STRING) {
        return gr_string_buf(r, NULL, 0U, NULL);
    }
    if (vtype == GGUF_TYPE_ARRAY) {
        uint32_t elem_type = 0U;
        uint64_t count = 0U;
        asmie_status_t st;
        st = gr_u32(r, &elem_type);
        if (st != ASMIE_OK) return st;
        st = gr_u64(r, &count);
        if (st != ASMIE_OK) return st;
        sz = gguf_scalar_size(elem_type);
        if (sz > 0U) {
            if (count > ((r->io->size - r->pos) / (uint64_t)sz)) {
                return ASMIE_ERR_BOUNDS;
            }
            return gr_skip(r, count * (uint64_t)sz);
        }
        /* Non-scalar elements (STRING >= 8B, ARRAY >= 12B) each consume >= 8B */
        if (count > ((r->io->size - r->pos) / 8U)) {
            return ASMIE_ERR_BOUNDS;
        }
        {
            uint64_t i;
            for (i = 0U; i < count; ++i) {
                st = gr_skip_value(r, elem_type, depth + 1);
                if (st != ASMIE_OK) return st;
            }
        }
        return ASMIE_OK;
    }
    return ASMIE_ERR_FORMAT;
}

static asmie_status_t gr_read_u64_coerce(gguf_reader_t *r, uint32_t vtype, uint64_t *out) {
    uint8_t u8 = 0U;
    uint16_t u16 = 0U;
    uint32_t u32 = 0U;
    uint64_t u64 = 0U;
    asmie_status_t st;
    switch (vtype) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_BOOL:
            st = gr_u8(r, &u8);
            *out = (uint64_t)u8;
            return st;
        case GGUF_TYPE_INT8:
            st = gr_u8(r, &u8);
            *out = (uint64_t)(int64_t)(int8_t)u8;
            return st;
        case GGUF_TYPE_UINT16:
            st = gr_u16(r, &u16);
            *out = (uint64_t)u16;
            return st;
        case GGUF_TYPE_INT16:
            st = gr_u16(r, &u16);
            *out = (uint64_t)(int64_t)(int16_t)u16;
            return st;
        case GGUF_TYPE_UINT32:
            st = gr_u32(r, &u32);
            *out = (uint64_t)u32;
            return st;
        case GGUF_TYPE_INT32:
            st = gr_u32(r, &u32);
            *out = (uint64_t)(int64_t)(int32_t)u32;
            return st;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
            st = gr_u64(r, &u64);
            *out = u64;
            return st;
        default:
            return gr_skip_value(r, vtype, 0);
    }
}

static asmie_status_t gr_read_f32_coerce(gguf_reader_t *r, uint32_t vtype, float *out) {
    if (vtype == GGUF_TYPE_FLOAT32) {
        return gr_f32(r, out);
    }
    if (vtype == GGUF_TYPE_FLOAT64) {
        double d = 0.0;
        asmie_status_t st = gr_f64(r, &d);
        *out = (float)d;
        return st;
    }
    {
        uint64_t u = 0U;
        asmie_status_t st = gr_read_u64_coerce(r, vtype, &u);
        *out = (float)u;
        return st;
    }
}

typedef struct gguf_tensor_rec_s {
    char          name[256];
    asmie_dtype_t dtype;
    uint32_t      n_dims;
    uint32_t      ne[4];
    uint64_t      rel_offset;
    uint64_t      nbytes;
} gguf_tensor_rec_t;

typedef struct gguf_tok_meta_s {
    asmie_tok_type_t type;
    int32_t          bos_id;
    int32_t          eos_id;
    int32_t          pad_id;
    int32_t          unk_id;
    int32_t          eot_id;
    uint64_t         tokens_arr_off;
    uint32_t         tokens_count;
    uint32_t         tokens_str_bytes;
    uint64_t         scores_arr_off;
    uint32_t         scores_count;
    uint64_t         merges_arr_off;
    uint32_t         merges_count;
    uint32_t         merges_str_bytes;
} gguf_tok_meta_t;

asmie_status_t asmie_load_gguf(asmie_model_t *model_out,
                               const asmie_io_t *io,
                               const asmie_load_options_t *opts) {
    gguf_reader_t r;
    uint8_t magic[4];
    uint32_t version = 0U;
    uint64_t n_tensors = 0U;
    uint64_t n_kv = 0U;
    uint32_t alignment = 32U;
    gguf_tok_meta_t tmeta;
    gguf_tensor_rec_t *trecs = NULL;
    asmie_status_t st = ASMIE_OK;
    uint64_t i, data_start;
    int can_mmap, stream_mode, copy_payloads;
    size_t needed_arena;
    char arch_str[64];
#if !ASMIE_ARCH_ARM_CORTEX_M
    float local_rope_freq_base = 0.0f;
    uint32_t full_attn_interval = 0U;
    uint32_t nope_layer_interval = 0U;
#endif

    if (!model_out || !io) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (io->size < 24U) {
        return ASMIE_ERR_FORMAT;
    }

    fmt_memset(model_out, 0U, sizeof(*model_out));
    model_out->io = *io;
    model_out->format_id = (uint32_t)ASMIE_FMT_GGUF;
    fmt_memset(&tmeta, 0U, sizeof(tmeta));
    tmeta.type = ASMIE_TOK_NONE;
    tmeta.bos_id = 1;
    tmeta.eos_id = 2;
    tmeta.pad_id = -1;
    tmeta.unk_id = 0;
    tmeta.eot_id = -1;
    arch_str[0] = '\0';

    r.io = io;
    r.pos = 0U;
    r.skip_ops = 0U;

    if ((st = gr_read(&r, magic, 4U)) != ASMIE_OK) return st;
    if (magic[0] != 'G' || magic[1] != 'G' || magic[2] != 'U' || magic[3] != 'F') {
        return ASMIE_ERR_FORMAT;
    }
    if ((st = gr_u32(&r, &version)) != ASMIE_OK) return st;
    if (version != 2U && version != 3U) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    if ((st = gr_u64(&r, &n_tensors)) != ASMIE_OK) return st;
    if ((st = gr_u64(&r, &n_kv)) != ASMIE_OK) return st;
    if (n_tensors == 0U || n_tensors > (uint64_t)FMT_MAX_TENSORS ||
        n_kv > (uint64_t)FMT_MAX_KV_COUNT) {
        return ASMIE_ERR_FORMAT;
    }
    /* Every KV takes >= 12B and every tensor info takes >= 32B on disk */
    if (n_kv > ((io->size - r.pos) / 12U) || n_tensors > ((io->size - r.pos) / 32U)) {
        return ASMIE_ERR_BOUNDS;
    }

    /* ---- 1. Parse All GGUF KV Metadata Entries ---- */
    for (i = 0U; i < n_kv; ++i) {
        char key[256];
        uint32_t vtype = 0U;
        uint64_t uval = 0U;
        float fval = 0.0f;

        if ((st = gr_string_buf(&r, key, sizeof(key), NULL)) != ASMIE_OK) goto cleanup;
        if ((st = gr_u32(&r, &vtype)) != ASMIE_OK) goto cleanup;

        if (fmt_strcmp(key, "general.alignment") == 0) {
            if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
            if (uval >= 1U && uval <= 65536U && asmie_is_pow2((size_t)uval)) {
                alignment = (uint32_t)uval;
            }
        } else if (fmt_strcmp(key, "general.architecture") == 0 && vtype == GGUF_TYPE_STRING) {
            if ((st = gr_string_buf(&r, arch_str, sizeof(arch_str), NULL)) != ASMIE_OK) goto cleanup;
            fmt_apply_arch_defaults(&model_out->cfg, fmt_arch_from_name(arch_str));
        } else if (fmt_strcmp(key, "tokenizer.ggml.model") == 0 && vtype == GGUF_TYPE_STRING) {
            char tm[32];
            if ((st = gr_string_buf(&r, tm, sizeof(tm), NULL)) != ASMIE_OK) goto cleanup;
            if (fmt_strcasecmp(tm, "llama") == 0 || fmt_strcasecmp(tm, "spm") == 0) {
                tmeta.type = ASMIE_TOK_SPM;
            } else if (fmt_strcasecmp(tm, "gpt2") == 0 || fmt_strcasecmp(tm, "bpe") == 0) {
                tmeta.type = ASMIE_TOK_BPE;
            } else if (fmt_strcasecmp(tm, "bert") == 0 || fmt_strcasecmp(tm, "wordpiece") == 0) {
                tmeta.type = ASMIE_TOK_WORDPIECE;
            } else if (fmt_strcasecmp(tm, "raw") == 0 || fmt_strcasecmp(tm, "byte") == 0) {
                tmeta.type = ASMIE_TOK_RAW_BYTE;
            } else {
                tmeta.type = ASMIE_TOK_SPM;
            }
        } else if (fmt_strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
            if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
            tmeta.bos_id = (int32_t)uval;
        } else if (fmt_strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
            if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
            tmeta.eos_id = (int32_t)uval;
        } else if (fmt_strcmp(key, "tokenizer.ggml.padding_token_id") == 0) {
            if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
            tmeta.pad_id = (int32_t)uval;
        } else if (fmt_strcmp(key, "tokenizer.ggml.unknown_token_id") == 0) {
            if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
            tmeta.unk_id = (int32_t)uval;
        } else if (fmt_strcmp(key, "tokenizer.ggml.eot_token_id") == 0) {
            if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
            tmeta.eot_id = (int32_t)uval;
        } else if (fmt_strcmp(key, "tokenizer.ggml.tokens") == 0 && vtype == GGUF_TYPE_ARRAY) {
            uint32_t et = 0U;
            uint64_t cnt = 0U, k;
            uint64_t total_str = 0U;
            if ((st = gr_u32(&r, &et)) != ASMIE_OK) goto cleanup;
            if ((st = gr_u64(&r, &cnt)) != ASMIE_OK) goto cleanup;
            if (et != GGUF_TYPE_STRING || cnt > (uint64_t)FMT_MAX_VOCAB_SIZE) {
                st = ASMIE_ERR_FORMAT;
                goto cleanup;
            }
            if (cnt > ((io->size - r.pos) / 8U)) {
                st = ASMIE_ERR_BOUNDS;
                goto cleanup;
            }
            tmeta.tokens_arr_off = r.pos;
            tmeta.tokens_count = (uint32_t)cnt;
            for (k = 0U; k < cnt; ++k) {
                uint64_t sl = 0U;
                if ((st = gr_string_buf(&r, NULL, 0U, &sl)) != ASMIE_OK) goto cleanup;
                if (sl > (uint64_t)FMT_MAX_TOKEN_LEN) {
                    st = ASMIE_ERR_FORMAT;
                    goto cleanup;
                }
                if (sl + 1U > (uint64_t)(UINT32_MAX - 1U) - total_str) {
                    st = ASMIE_ERR_OVERFLOW;
                    goto cleanup;
                }
                total_str += sl + 1U;
            }
            tmeta.tokens_str_bytes = (uint32_t)total_str;
            if (tmeta.type == ASMIE_TOK_NONE) {
                tmeta.type = ASMIE_TOK_SPM;
            }
        } else if (fmt_strcmp(key, "tokenizer.ggml.scores") == 0 && vtype == GGUF_TYPE_ARRAY) {
            uint32_t et = 0U;
            uint64_t cnt = 0U;
            if ((st = gr_u32(&r, &et)) != ASMIE_OK) goto cleanup;
            if ((st = gr_u64(&r, &cnt)) != ASMIE_OK) goto cleanup;
            if (et == GGUF_TYPE_FLOAT32) {
                if (cnt > (uint64_t)FMT_MAX_VOCAB_SIZE) {
                    st = ASMIE_ERR_FORMAT;
                    goto cleanup;
                }
                if (cnt > ((io->size - r.pos) / 4U)) {
                    st = ASMIE_ERR_BOUNDS;
                    goto cleanup;
                }
                tmeta.scores_arr_off = r.pos;
                tmeta.scores_count = (uint32_t)cnt;
                if ((st = gr_skip(&r, cnt * 4U)) != ASMIE_OK) goto cleanup;
            } else {
                size_t esz = gguf_scalar_size(et);
                if (esz > 0U) {
                    if (cnt > ((io->size - r.pos) / (uint64_t)esz)) {
                        st = ASMIE_ERR_BOUNDS;
                        goto cleanup;
                    }
                    if ((st = gr_skip(&r, cnt * (uint64_t)esz)) != ASMIE_OK) goto cleanup;
                } else {
                    uint64_t k;
                    if (cnt > ((io->size - r.pos) / 8U)) {
                        st = ASMIE_ERR_BOUNDS;
                        goto cleanup;
                    }
                    for (k = 0U; k < cnt; ++k) {
                        if ((st = gr_skip_value(&r, et, 1)) != ASMIE_OK) goto cleanup;
                    }
                }
            }
        } else if (fmt_strcmp(key, "tokenizer.ggml.merges") == 0 && vtype == GGUF_TYPE_ARRAY) {
            uint32_t et = 0U;
            uint64_t cnt = 0U, k;
            uint64_t total_m = 0U;
            if ((st = gr_u32(&r, &et)) != ASMIE_OK) goto cleanup;
            if ((st = gr_u64(&r, &cnt)) != ASMIE_OK) goto cleanup;
            if (et == GGUF_TYPE_STRING) {
                if (cnt > (uint64_t)FMT_MAX_VOCAB_SIZE) {
                    st = ASMIE_ERR_FORMAT;
                    goto cleanup;
                }
                if (cnt > ((io->size - r.pos) / 8U)) {
                    st = ASMIE_ERR_BOUNDS;
                    goto cleanup;
                }
                tmeta.merges_arr_off = r.pos;
                tmeta.merges_count = (uint32_t)cnt;
                for (k = 0U; k < cnt; ++k) {
                    uint64_t sl = 0U;
                    if ((st = gr_string_buf(&r, NULL, 0U, &sl)) != ASMIE_OK) goto cleanup;
                    if (sl > (uint64_t)FMT_MAX_TOKEN_LEN) {
                        st = ASMIE_ERR_FORMAT;
                        goto cleanup;
                    }
                    if (sl + 1U > (uint64_t)(UINT32_MAX - 1U) - total_m) {
                        st = ASMIE_ERR_OVERFLOW;
                        goto cleanup;
                    }
                    total_m += sl + 1U;
                }
                tmeta.merges_str_bytes = (uint32_t)total_m;
            } else {
                size_t esz = gguf_scalar_size(et);
                if (esz > 0U) {
                    if (cnt > ((io->size - r.pos) / (uint64_t)esz)) {
                        st = ASMIE_ERR_BOUNDS;
                        goto cleanup;
                    }
                    if ((st = gr_skip(&r, cnt * (uint64_t)esz)) != ASMIE_OK) goto cleanup;
                } else {
                    if (cnt > ((io->size - r.pos) / 8U)) {
                        st = ASMIE_ERR_BOUNDS;
                        goto cleanup;
                    }
                    for (k = 0U; k < cnt; ++k) {
                        if ((st = gr_skip_value(&r, et, 1)) != ASMIE_OK) goto cleanup;
                    }
                }
            }
        } else if (!fmt_str_has_prefix(key, "general.") && !fmt_str_has_prefix(key, "tokenizer.")) {
            /* Match architecture-scoped hyperparameters by suffix after first '.' */
            const char *dot = key;
            while (*dot != '\0' && *dot != '.') ++dot;
            if (*dot == '.') {
                const char *suf = dot + 1;
                if (fmt_strcmp(suf, "block_count") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_LAYERS) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.n_layers = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "embedding_length") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HIDDEN_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.hidden_size = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "feed_forward_length") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_INTERMEDIATE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.intermediate_size = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "context_length") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_SEQ_LEN) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.max_seq_len = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "vocab_size") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_VOCAB_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.vocab_size = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "attention.head_count") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HEADS) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.n_heads = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "attention.head_count_kv") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HEADS) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.n_kv_heads = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "attention.key_length") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HIDDEN_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.head_dim = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "attention.value_length") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HIDDEN_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.v_head_dim = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "attention.layer_norm_rms_epsilon") == 0 ||
                           fmt_strcmp(suf, "attention.layer_norm_epsilon") == 0) {
                    if ((st = gr_read_f32_coerce(&r, vtype, &fval)) != ASMIE_OK) goto cleanup;
                    if (!fmt_f32_is_finite(fval) || fval < 0.0f) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.norm_eps = fval;
                } else if (fmt_strcmp(suf, "attention.sliding_window") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_SEQ_LEN) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.sliding_window = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "attention.logit_softcapping") == 0 ||
                           fmt_strcmp(suf, "attn_logit_softcapping") == 0) {
                    if ((st = gr_read_f32_coerce(&r, vtype, &fval)) != ASMIE_OK) goto cleanup;
                    if (!fmt_f32_is_finite(fval) || fval < 0.0f) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.attn_logit_softcap = fval;
                } else if (fmt_strcmp(suf, "final_logit_softcapping") == 0) {
                    if ((st = gr_read_f32_coerce(&r, vtype, &fval)) != ASMIE_OK) goto cleanup;
                    if (!fmt_f32_is_finite(fval) || fval < 0.0f) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.final_logit_softcap = fval;
                } else if (fmt_strcmp(suf, "attention.kv_lora_rank") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HIDDEN_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.kv_lora_rank = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "attention.q_lora_rank") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HIDDEN_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.q_lora_rank = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "rope.dimension_count") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HIDDEN_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.rope_dim = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "rope.freq_base") == 0) {
                    if ((st = gr_read_f32_coerce(&r, vtype, &fval)) != ASMIE_OK) goto cleanup;
                    if (!fmt_f32_is_finite(fval) || fval < 0.0f) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.rope_freq_base = fval;
#if !ASMIE_ARCH_ARM_CORTEX_M
                } else if (fmt_strcmp(suf, "rope.freq_base_local") == 0) {
                    if ((st = gr_read_f32_coerce(&r, vtype, &fval)) != ASMIE_OK) goto cleanup;
                    if (!fmt_f32_is_finite(fval) || fval < 0.0f) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    local_rope_freq_base = fval;
                } else if (fmt_strcmp(suf, "attention.sliding_window_pattern") == 0 ||
                           fmt_strcmp(suf, "full_attention_interval") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval <= (uint64_t)FMT_MAX_LAYERS) {
                        full_attn_interval = (uint32_t)uval;
                    }
                } else if (fmt_strcmp(suf, "rope.nope_layer_interval") == 0 ||
                           fmt_strcmp(suf, "attention.nope_layer_interval") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval <= (uint64_t)FMT_MAX_LAYERS) {
                        nope_layer_interval = (uint32_t)uval;
                    }
#endif
                } else if (fmt_strcmp(suf, "rope.scaling.factor") == 0) {
                    if ((st = gr_read_f32_coerce(&r, vtype, &fval)) != ASMIE_OK) goto cleanup;
                    if (!fmt_f32_is_finite(fval) || fval < 0.0f) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.rope_freq_scale = fval;
                } else if (fmt_strcmp(suf, "expert_count") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_EXPERTS) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.n_experts = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "expert_used_count") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_EXPERTS) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.n_experts_used = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "expert_feed_forward_length") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_INTERMEDIATE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.expert_ffn_dim = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "expert_shared_count") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_SHARED_EXPERTS) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.n_shared_experts = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "ssm.state_size") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HIDDEN_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.ssm_d_state = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "ssm.conv_kernel") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HIDDEN_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.ssm_d_conv = (uint32_t)uval;
                } else if (fmt_strcmp(suf, "ssm.time_step_rank") == 0) {
                    if ((st = gr_read_u64_coerce(&r, vtype, &uval)) != ASMIE_OK) goto cleanup;
                    if (uval > (uint64_t)FMT_MAX_HIDDEN_SIZE) { st = ASMIE_ERR_FORMAT; goto cleanup; }
                    model_out->cfg.ssm_dt_rank = (uint32_t)uval;
                } else {
                    if ((st = gr_skip_value(&r, vtype, 0)) != ASMIE_OK) goto cleanup;
                }
            } else {
                if ((st = gr_skip_value(&r, vtype, 0)) != ASMIE_OK) goto cleanup;
            }
        } else {
            if ((st = gr_skip_value(&r, vtype, 0)) != ASMIE_OK) goto cleanup;
        }
    }

    if (model_out->cfg.vocab_size == 0U && tmeta.tokens_count > 0U) {
        model_out->cfg.vocab_size = tmeta.tokens_count;
    }

    /* ---- 2. Parse Tensor Info Directory ---- */
    {
        size_t nt_sz = 0U, alloc_bytes = 0U;
        if (!fmt_u64_to_size(n_tensors, &nt_sz) ||
            !fmt_size_mul_checked(nt_sz, sizeof(gguf_tensor_rec_t), &alloc_bytes)) {
            st = ASMIE_ERR_OVERFLOW;
            goto cleanup;
        }
        trecs = (gguf_tensor_rec_t *)calloc(nt_sz, sizeof(gguf_tensor_rec_t));
        if (!trecs) {
            st = ASMIE_ERR_OOM;
            goto cleanup;
        }
    }

    for (i = 0U; i < n_tensors; ++i) {
        uint32_t nd = 0U, gtype = 0U, d;
        uint16_t lidx = ASMIE_LAYER_NONE, eidx = ASMIE_EXPERT_NONE;
        int is_sh = 0;

        if ((st = gr_string_buf(&r, trecs[i].name, sizeof(trecs[i].name), NULL)) != ASMIE_OK) goto cleanup;
        if ((st = gr_u32(&r, &nd)) != ASMIE_OK) goto cleanup;
        if (nd == 0U || nd > 4U) {
            st = ASMIE_ERR_FORMAT;
            goto cleanup;
        }
        trecs[i].n_dims = nd;
        for (d = 0U; d < 4U; ++d) {
            if (d < nd) {
                uint64_t dv = 0U;
                if ((st = gr_u64(&r, &dv)) != ASMIE_OK) goto cleanup;
                if (dv == 0U || dv > (uint64_t)UINT32_MAX) {
                    st = ASMIE_ERR_FORMAT;
                    goto cleanup;
                }
                trecs[i].ne[d] = (uint32_t)dv;
            } else {
                trecs[i].ne[d] = 1U;
            }
        }
        if ((st = gr_u32(&r, &gtype)) != ASMIE_OK) goto cleanup;
        if ((st = gr_u64(&r, &trecs[i].rel_offset)) != ASMIE_OK) goto cleanup;

        trecs[i].dtype = ggml_type_to_asmie(gtype);
        if (trecs[i].dtype == ASMIE_DTYPE_COUNT) {
            st = ASMIE_ERR_UNSUPPORTED;
            goto cleanup;
        }
        if (!fmt_tensor_nbytes_checked(trecs[i].dtype, nd, trecs[i].ne, &trecs[i].nbytes)) {
            st = ASMIE_ERR_OVERFLOW;
            goto cleanup;
        }

        /* Infer layer/expert counts if absent from KV metadata */
        {
            asmie_tensor_role_t role_chk = fmt_map_tensor_name_to_role(trecs[i].name, &lidx, &eidx, &is_sh);
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (role_chk == ASMIE_ROLE_UNKNOWN) {
                (void)gguf_parse_frontier_tensor(trecs[i].name, &lidx);
            }
#else
            ASMIE_UNUSED(role_chk);
#endif
        }
        if (lidx != ASMIE_LAYER_NONE) {
            if ((uint32_t)lidx >= FMT_MAX_LAYERS) {
                st = ASMIE_ERR_FORMAT;
                goto cleanup;
            }
            if ((uint32_t)lidx + 1U > model_out->cfg.n_layers) {
                model_out->cfg.n_layers = (uint32_t)lidx + 1U;
            }
        }
        if (is_sh && model_out->cfg.n_shared_experts == 0U) {
            model_out->cfg.n_shared_experts = 1U;
        } else if (eidx != ASMIE_EXPERT_NONE) {
            if ((uint32_t)eidx >= FMT_MAX_EXPERTS) {
                st = ASMIE_ERR_FORMAT;
                goto cleanup;
            }
            if ((uint32_t)eidx + 1U > model_out->cfg.n_experts) {
                model_out->cfg.n_experts = (uint32_t)eidx + 1U;
            }
        }
    }

    if (!fmt_align_up_u64_checked(r.pos, (uint64_t)alignment, &data_start) ||
        data_start > io->size) {
        st = ASMIE_ERR_BOUNDS;
        goto cleanup;
    }

    /* Pre-validate every tensor's file range before allocating meta_arena */
    for (i = 0U; i < n_tensors; ++i) {
        uint64_t abs_off;
        if (trecs[i].rel_offset > io->size - data_start) {
            st = ASMIE_ERR_BOUNDS;
            goto cleanup;
        }
        abs_off = data_start + trecs[i].rel_offset;
        if (trecs[i].nbytes > io->size - abs_off) {
            st = ASMIE_ERR_BOUNDS;
            goto cleanup;
        }
    }

    /* ---- 3. Size & Allocate Single meta_arena ---- */
    can_mmap = (io->map_ptr != NULL);
    stream_mode = (opts && opts->stream_layers != 0U) ? 1 : 0;
    copy_payloads = (!can_mmap && !stream_mode) ? 1 : 0;

    if (!fmt_calc_layers_arena_bytes_checked(&model_out->cfg, &needed_arena) ||
        !fmt_size_add_checked(needed_arena, 256U, &needed_arena)) {
        st = ASMIE_ERR_OVERFLOW;
        goto cleanup;
    }
    if (tmeta.tokens_count > 0U) {
        size_t tc = (size_t)tmeta.tokens_count;
        size_t b_off, b_sc, b_len, b_str, b_mrg;
        if (!fmt_size_mul_checked(tc, sizeof(uint32_t), &b_off) ||
            !fmt_size_mul_checked(tc, sizeof(float), &b_sc) ||
            !fmt_size_mul_checked(tc, sizeof(uint16_t), &b_len) ||
            !fmt_size_add_checked((size_t)tmeta.tokens_str_bytes, 16U, &b_str) ||
            !fmt_size_add_checked(needed_arena, b_off + 16U, &needed_arena) ||
            !fmt_size_add_checked(needed_arena, b_sc + 16U, &needed_arena) ||
            !fmt_size_add_checked(needed_arena, b_len + 16U, &needed_arena) ||
            !fmt_size_add_checked(needed_arena, b_str, &needed_arena)) {
            st = ASMIE_ERR_OVERFLOW;
            goto cleanup;
        }
        if (tmeta.merges_count > 0U) {
            if (!fmt_size_add_checked((size_t)tmeta.merges_str_bytes, 16U, &b_mrg) ||
                !fmt_size_add_checked(needed_arena, b_mrg, &needed_arena)) {
                st = ASMIE_ERR_OVERFLOW;
                goto cleanup;
            }
        }
    }
    if (copy_payloads) {
        uint64_t payload_sum = 0U;
        for (i = 0U; i < n_tensors; ++i) {
            uint64_t aligned_nb = 0U;
            size_t add_sz = 0U;
            if (!fmt_u64_add_checked(payload_sum, trecs[i].nbytes, &payload_sum) ||
                payload_sum > io->size ||
                !fmt_align_up_u64_checked(trecs[i].nbytes, 64U, &aligned_nb) ||
                !fmt_u64_add_checked(aligned_nb, 64U, &aligned_nb) ||
                !fmt_u64_to_size(aligned_nb, &add_sz) ||
                !fmt_size_add_checked(needed_arena, add_sz, &needed_arena)) {
                st = ASMIE_ERR_OVERFLOW;
                goto cleanup;
            }
        }
    }

    if (opts && opts->meta_buf != NULL) {
        fmt_arena_init(&model_out->meta_arena, opts->meta_buf, opts->meta_buf_bytes, 0U);
        model_out->owns_meta = 0U;
    } else {
        void *mem;
        if (needed_arena > FMT_MAX_META_ARENA_BYTES) {
            st = ASMIE_ERR_OOM;
            goto cleanup;
        }
        mem = malloc(needed_arena);
        if (!mem) {
            st = ASMIE_ERR_OOM;
            goto cleanup;
        }
        fmt_arena_init(&model_out->meta_arena, mem, needed_arena, ASMIE_ARENA_FLAG_OWNS_MEMORY);
        model_out->owns_meta = 1U;
    }

    if ((st = fmt_alloc_model_layers(model_out)) != ASMIE_OK) goto fail_model;

    /* ---- 4. Unpack Embedded GGUF Tokenizer Directly Into meta_arena ---- */
    if (tmeta.tokens_count > 0U) {
        uint32_t V = tmeta.tokens_count;
        uint32_t *offs = (uint32_t *)fmt_arena_calloc(&model_out->meta_arena, (size_t)V * sizeof(uint32_t), 8U);
        float    *sc   = (float *)fmt_arena_calloc(&model_out->meta_arena, (size_t)V * sizeof(float), 8U);
        uint16_t *lens = (uint16_t *)fmt_arena_calloc(&model_out->meta_arena, (size_t)V * sizeof(uint16_t), 8U);
        char     *sblob = (char *)fmt_arena_alloc(&model_out->meta_arena, (size_t)tmeta.tokens_str_bytes + 1U, 8U);
        char     *mblob = NULL;
        uint32_t k, cur_off = 0U;
        gguf_reader_t tr;

        if (!offs || !sc || !lens || !sblob) {
            st = ASMIE_ERR_OOM;
            goto fail_model;
        }
        tr.io = io;
        tr.pos = tmeta.tokens_arr_off;
        tr.skip_ops = 0U;
        for (k = 0U; k < V; ++k) {
            uint64_t sl = 0U;
            if ((st = gr_u64(&tr, &sl)) != ASMIE_OK) goto fail_model;
            if (sl > (uint64_t)FMT_MAX_TOKEN_LEN ||
                sl >= (uint64_t)(tmeta.tokens_str_bytes + 1U - cur_off)) {
                st = ASMIE_ERR_BOUNDS;
                goto fail_model;
            }
            offs[k] = cur_off;
            lens[k] = (uint16_t)sl;
            if (sl > 0U) {
                if ((st = gr_read(&tr, sblob + cur_off, (size_t)sl)) != ASMIE_OK) goto fail_model;
            }
            sblob[cur_off + (uint32_t)sl] = '\0';
            cur_off += (uint32_t)sl + 1U;
        }
        sblob[cur_off] = '\0';

        if (tmeta.scores_arr_off != 0U && tmeta.scores_count > 0U) {
            uint32_t sc_n = (tmeta.scores_count < V) ? tmeta.scores_count : V;
            tr.pos = tmeta.scores_arr_off;
            for (k = 0U; k < sc_n; ++k) {
                if ((st = gr_f32(&tr, &sc[k])) != ASMIE_OK) goto fail_model;
            }
        }
        if (tmeta.merges_arr_off != 0U && tmeta.merges_count > 0U) {
            uint32_t mcur = 0U;
            mblob = (char *)fmt_arena_alloc(&model_out->meta_arena, (size_t)tmeta.merges_str_bytes + 1U, 8U);
            if (!mblob) {
                st = ASMIE_ERR_OOM;
                goto fail_model;
            }
            tr.pos = tmeta.merges_arr_off;
            for (k = 0U; k < tmeta.merges_count; ++k) {
                uint64_t sl = 0U;
                if ((st = gr_u64(&tr, &sl)) != ASMIE_OK) goto fail_model;
                if (sl > (uint64_t)FMT_MAX_TOKEN_LEN ||
                    sl >= (uint64_t)(tmeta.merges_str_bytes + 1U - mcur)) {
                    st = ASMIE_ERR_BOUNDS;
                    goto fail_model;
                }
                if (sl > 0U) {
                    if ((st = gr_read(&tr, mblob + mcur, (size_t)sl)) != ASMIE_OK) goto fail_model;
                }
                mblob[mcur + (uint32_t)sl] = '\n';
                mcur += (uint32_t)sl + 1U;
            }
            mblob[mcur] = '\0';
        }

        model_out->tokenizer.type              = tmeta.type;
        model_out->tokenizer.vocab_size        = V;
        model_out->tokenizer.bos_id            = tmeta.bos_id;
        model_out->tokenizer.eos_id            = tmeta.eos_id;
        model_out->tokenizer.pad_id            = tmeta.pad_id;
        model_out->tokenizer.unk_id            = tmeta.unk_id;
        model_out->tokenizer.eot_id            = tmeta.eot_id;
        model_out->tokenizer.string_blob       = sblob;
        model_out->tokenizer.string_blob_bytes = cur_off;
        model_out->tokenizer.token_offsets     = offs;
        model_out->tokenizer.token_lens        = lens;
        model_out->tokenizer.token_scores      = sc;
        model_out->tokenizer.merges_blob       = mblob;
        model_out->tokenizer.n_merges          = tmeta.merges_count;
    }

    /* ---- 5. Map & Bind All Tensors Zero-Copy ---- */
    for (i = 0U; i < n_tensors; ++i) {
        uint64_t abs_off;
        uint64_t nbytes = trecs[i].nbytes;
        uint16_t lidx = ASMIE_LAYER_NONE, eidx = ASMIE_EXPERT_NONE;
        int is_sh = 0;
        asmie_tensor_role_t role;
        asmie_tensor_t t;
        uint32_t tflags = 0U;
        void *ptr = NULL;

        if (trecs[i].rel_offset > io->size - data_start) {
            st = ASMIE_ERR_BOUNDS;
            goto fail_model;
        }
        abs_off = data_start + trecs[i].rel_offset;
        if (nbytes > io->size - abs_off) {
            st = ASMIE_ERR_BOUNDS;
            goto fail_model;
        }

        role = fmt_map_tensor_name_to_role(trecs[i].name, &lidx, &eidx, &is_sh);
#if !ASMIE_ARCH_ARM_CORTEX_M
        {
            gguf_frontier_kind_t fkind = GGUF_FT_NONE;
            if (role == ASMIE_ROLE_UNKNOWN) {
                fkind = gguf_parse_frontier_tensor(trecs[i].name, &lidx);
                if (fkind == GGUF_FT_NONE) {
                    continue;
                }
            }
            if (can_mmap && !stream_mode) {
                size_t map_sz = 0U;
                const void *p;
                if (!fmt_u64_to_size(nbytes, &map_sz)) {
                    st = ASMIE_ERR_OVERFLOW;
                    goto fail_model;
                }
                p = fmt_io_map_or_null(io, abs_off, map_sz);
                if (!p) {
                    st = ASMIE_ERR_IO;
                    goto fail_model;
                }
                ptr = (void *)(uintptr_t)p;
            } else if (copy_payloads) {
                size_t cp_sz = 0U;
                if (!fmt_u64_to_size(nbytes, &cp_sz)) {
                    st = ASMIE_ERR_OVERFLOW;
                    goto fail_model;
                }
                ptr = fmt_arena_alloc(&model_out->meta_arena, cp_sz, 64U);
                if (!ptr) {
                    st = ASMIE_ERR_OOM;
                    goto fail_model;
                }
                if ((st = fmt_io_read_exact(io, abs_off, ptr, cp_sz)) != ASMIE_OK) {
                    goto fail_model;
                }
            } else {
                ptr = NULL;
                tflags |= ASMIE_TENSOR_FLAG_STREAM;
            }

            fmt_tensor_setup(&t, trecs[i].dtype, trecs[i].n_dims, trecs[i].ne,
                             tflags, ptr, abs_off, nbytes);
            if (fkind != GGUF_FT_NONE) {
                gguf_bind_frontier_tensor(model_out, fkind, lidx, &t);
            } else if ((st = fmt_bind_tensor_role(model_out, role, lidx, eidx, is_sh, &t)) != ASMIE_OK) {
                goto fail_model;
            }
        }
#else
        if (role == ASMIE_ROLE_UNKNOWN) {
            continue;
        }

        if (can_mmap && !stream_mode) {
            size_t map_sz = 0U;
            const void *p;
            if (!fmt_u64_to_size(nbytes, &map_sz)) {
                st = ASMIE_ERR_OVERFLOW;
                goto fail_model;
            }
            p = fmt_io_map_or_null(io, abs_off, map_sz);
            if (!p) {
                st = ASMIE_ERR_IO;
                goto fail_model;
            }
            ptr = (void *)(uintptr_t)p;
        } else if (copy_payloads) {
            size_t cp_sz = 0U;
            if (!fmt_u64_to_size(nbytes, &cp_sz)) {
                st = ASMIE_ERR_OVERFLOW;
                goto fail_model;
            }
            ptr = fmt_arena_alloc(&model_out->meta_arena, cp_sz, 64U);
            if (!ptr) {
                st = ASMIE_ERR_OOM;
                goto fail_model;
            }
            if ((st = fmt_io_read_exact(io, abs_off, ptr, cp_sz)) != ASMIE_OK) {
                goto fail_model;
            }
        } else {
            ptr = NULL;
            tflags |= ASMIE_TENSOR_FLAG_STREAM;
        }

        fmt_tensor_setup(&t, trecs[i].dtype, trecs[i].n_dims, trecs[i].ne,
                         tflags, ptr, abs_off, nbytes);
        if ((st = fmt_bind_tensor_role(model_out, role, lidx, eidx, is_sh, &t)) != ASMIE_OK) {
            goto fail_model;
        }
#endif
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    if (model_out->layers != NULL) {
        uint32_t l;
        for (l = 0U; l < model_out->cfg.n_layers; ++l) {
            asmie_layer_weights_t *L = &model_out->layers[l];
            if (full_attn_interval > 1U && ((l + 1U) % full_attn_interval) != 0U) {
                if (model_out->cfg.sliding_window > 0U) {
                    L->layer_flags |= ASMIE_LAYER_FLAG_SLIDING_WINDOW;
                    L->layer_sliding_window = model_out->cfg.sliding_window;
                }
                if (local_rope_freq_base > 0.0f) {
                    L->layer_rope_freq_base = local_rope_freq_base;
                }
            }
            if (nope_layer_interval > 1U && ((l + 1U) % nope_layer_interval) == 0U) {
                L->layer_flags |= ASMIE_LAYER_FLAG_NOPE;
            }
        }
    }
#endif

    if (stream_mode) {
        model_out->cfg.flags |= ASMIE_MODEL_FLAG_STREAM_LAYERS;
    }
    fmt_finalize_model_config(model_out);
    if ((st = fmt_validate_model_config(model_out)) != ASMIE_OK) {
        goto fail_model;
    }
    free(trecs);
    return ASMIE_OK;

fail_model:
    if (model_out->owns_meta && model_out->meta_arena.base) {
        free(model_out->meta_arena.base);
        model_out->meta_arena.base = NULL;
        model_out->owns_meta = 0U;
    }
cleanup:
    free(trecs);
    return st;
}

#endif /* !ASMIE_FREESTANDING */
