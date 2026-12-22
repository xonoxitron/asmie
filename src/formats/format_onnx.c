/*
 * ASMIE - Assembly Inference Engine
 * format_onnx.c - Pure C99 Zero-Dependency ONNX (.onnx) Protobuf Wire-Format Decoder
 *
 * Decodes ONNX ModelProto -> GraphProto -> TensorProto initializers & NodeProto graph
 * without protobuf/onnxruntime dependencies:
 *   - Supports raw_data (zero-copy mmap), float_data (packed & unpacked), int32_data,
 *     and external_data companion files.
 *   - Supports FLOAT, FLOAT16, BFLOAT16, INT8, UINT8, INT16, INT32.
 *   - Infers architecture, norm_type, act_type, n_layers, hidden_size, n_heads,
 *     n_kv_heads from GraphProto nodes, metadata_props, and initializer shapes
 *     (and optionally merges companion config.json & tokenizer files).
 */

#include "formats_internal.h"

#if ASMIE_FREESTANDING

asmie_status_t asmie_load_onnx(asmie_model_t *model_out,
                               const asmie_io_t *io,
                               const asmie_load_options_t *opts) {
    ASMIE_UNUSED(model_out);
    ASMIE_UNUSED(io);
    ASMIE_UNUSED(opts);
    return ASMIE_ERR_UNSUPPORTED;
}

#else /* !ASMIE_FREESTANDING */

#include <stdlib.h>

/* ONNX TensorProto DataType enum */
enum {
    ONNX_DTYPE_FLOAT    = 1,
    ONNX_DTYPE_UINT8    = 2,
    ONNX_DTYPE_INT8     = 3,
    ONNX_DTYPE_INT16    = 5,
    ONNX_DTYPE_INT32    = 6,
    ONNX_DTYPE_FLOAT16  = 10,
    ONNX_DTYPE_BFLOAT16 = 16
};

static asmie_dtype_t onnx_dtype_to_asmie(int32_t dt) {
    switch (dt) {
        case ONNX_DTYPE_FLOAT:    return ASMIE_DTYPE_F32;
        case ONNX_DTYPE_FLOAT16:  return ASMIE_DTYPE_F16;
        case ONNX_DTYPE_BFLOAT16: return ASMIE_DTYPE_BF16;
        case ONNX_DTYPE_INT8:     return ASMIE_DTYPE_I8;
        case ONNX_DTYPE_UINT8:    return ASMIE_DTYPE_U8;
        case ONNX_DTYPE_INT16:    return ASMIE_DTYPE_I16;
        case ONNX_DTYPE_INT32:    return ASMIE_DTYPE_I32;
        default:                  return ASMIE_DTYPE_COUNT;
    }
}

/* ============================================================================
 * 1. Minimal Zero-Dependency Protobuf Wire-Format Reader (Over IO Slice)
 * ============================================================================ */

typedef struct pb_stream_s {
    const asmie_io_t *io;
    const uint8_t    *mapped; /* Optional fast direct pointer if mmap'd */
    uint64_t          pos;
    uint64_t          end;
} pb_stream_t;

static asmie_status_t pb_read_bytes(pb_stream_t *s, void *dst, size_t n) {
    if ((uint64_t)n > s->end - s->pos) {
        return ASMIE_ERR_BOUNDS;
    }
    if (s->mapped) {
        fmt_memcpy(dst, s->mapped + s->pos, n);
        s->pos += (uint64_t)n;
        return ASMIE_OK;
    }
    {
        asmie_status_t st = fmt_io_read_exact(s->io, s->pos, dst, n);
        if (st == ASMIE_OK) {
            s->pos += (uint64_t)n;
        }
        return st;
    }
}

static asmie_status_t pb_read_varint(pb_stream_t *s, uint64_t *out) {
    uint64_t val = 0U;
    unsigned shift = 0U;
    while (s->pos < s->end && shift < 64U) {
        uint8_t b = 0U;
        if (s->mapped) {
            b = s->mapped[s->pos++];
        } else {
            asmie_status_t st = fmt_io_read_exact(s->io, s->pos, &b, 1U);
            if (st != ASMIE_OK) return st;
            ++s->pos;
        }
        val |= (uint64_t)(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0U) {
            *out = val;
            return ASMIE_OK;
        }
        shift += 7U;
    }
    return ASMIE_ERR_FORMAT;
}

static asmie_status_t pb_read_tag(pb_stream_t *s, uint32_t *field_out, uint32_t *wire_out) {
    uint64_t tag = 0U;
    asmie_status_t st = pb_read_varint(s, &tag);
    if (st != ASMIE_OK) return st;
    *field_out = (uint32_t)(tag >> 3);
    *wire_out = (uint32_t)(tag & 7U);
    return (*field_out != 0U) ? ASMIE_OK : ASMIE_ERR_FORMAT;
}

static asmie_status_t pb_read_fixed32(pb_stream_t *s, uint32_t *out) {
    uint8_t b[4];
    asmie_status_t st = pb_read_bytes(s, b, 4U);
    if (st == ASMIE_OK) *out = fmt_read_u32_le(b);
    return st;
}

static asmie_status_t pb_skip_field(pb_stream_t *s, uint32_t wire_type) {
    uint64_t tmp = 0U;
    switch (wire_type) {
        case 0U: return pb_read_varint(s, &tmp);
        case 1U:
            if (s->end - s->pos < 8U) return ASMIE_ERR_BOUNDS;
            s->pos += 8U;
            return ASMIE_OK;
        case 2U: {
            asmie_status_t st = pb_read_varint(s, &tmp);
            if (st != ASMIE_OK) return st;
            if (tmp > s->end - s->pos) return ASMIE_ERR_BOUNDS;
            s->pos += tmp;
            return ASMIE_OK;
        }
        case 5U:
            if (s->end - s->pos < 4U) return ASMIE_ERR_BOUNDS;
            s->pos += 4U;
            return ASMIE_OK;
        default:
            return ASMIE_ERR_FORMAT;
    }
}

static asmie_status_t pb_read_string(pb_stream_t *s, char *out, size_t cap) {
    uint64_t len = 0U;
    asmie_status_t st = pb_read_varint(s, &len);
    if (st != ASMIE_OK) return st;
    if (len > s->end - s->pos) return ASMIE_ERR_BOUNDS;
    if (out && cap > 0U) {
        size_t copy_n = (len < (uint64_t)(cap - 1U)) ? (size_t)len : (cap - 1U);
        if (copy_n > 0U) {
            st = pb_read_bytes(s, out, copy_n);
            if (st != ASMIE_OK) return st;
        }
        out[copy_n] = '\0';
        s->pos += (len - (uint64_t)copy_n);
    } else {
        s->pos += len;
    }
    return ASMIE_OK;
}

/* ============================================================================
 * 2. ONNX Initializer & Node Metadata Records
 * ============================================================================ */

typedef enum onnx_storage_kind_e {
    ONNX_STORE_NONE       = 0,
    ONNX_STORE_RAW_DATA   = 1, /* Contiguous raw bytes inside .onnx file */
    ONNX_STORE_FLOAT_PACK = 2, /* Packed float_data (contiguous LE f32 in .onnx) */
    ONNX_STORE_FLOAT_UNPK = 3, /* Unpacked repeated float_data fields (copied to heap) */
    ONNX_STORE_INT32_DATA = 4, /* int32_data values (copied/narrowed to heap) */
    ONNX_STORE_EXTERNAL   = 5  /* External data file */
} onnx_storage_kind_t;

typedef struct onnx_init_rec_s {
    char                name[256];
    asmie_dtype_t       dtype;
    uint32_t            n_dims;
    uint32_t            ne[4];
    onnx_storage_kind_t store_kind;
    uint64_t            file_off;
    uint64_t            file_len;
    uint8_t            *heap_data; /* Only for unpacked float_data/int32_data */
    size_t              heap_bytes;
    char                ext_location[256];
    uint64_t            ext_offset;
    uint64_t            ext_length;
} onnx_init_rec_t;

static asmie_status_t parse_string_kv(pb_stream_t *s, uint64_t sub_end,
                                      char *k_out, size_t k_cap,
                                      char *v_out, size_t v_cap) {
    pb_stream_t sub = *s;
    sub.end = sub_end;
    k_out[0] = '\0';
    v_out[0] = '\0';
    while (sub.pos < sub.end) {
        uint32_t fn = 0U, wt = 0U;
        asmie_status_t st = pb_read_tag(&sub, &fn, &wt);
        if (st != ASMIE_OK) return st;
        if (fn == 1U && wt == 2U) {
            if ((st = pb_read_string(&sub, k_out, k_cap)) != ASMIE_OK) return st;
        } else if (fn == 2U && wt == 2U) {
            if ((st = pb_read_string(&sub, v_out, v_cap)) != ASMIE_OK) return st;
        } else {
            if ((st = pb_skip_field(&sub, wt)) != ASMIE_OK) return st;
        }
    }
    s->pos = sub_end;
    return ASMIE_OK;
}

static asmie_status_t parse_tensor_proto(pb_stream_t *s, uint64_t sub_end,
                                         onnx_init_rec_t *rec) {
    pb_stream_t sub = *s;
    uint32_t raw_dims[4];
    uint32_t raw_nd = 0U;
    int32_t onnx_dt = 0;
    int data_location = 0;
    float *unpk_floats = NULL;
    size_t unpk_f_len = 0U, unpk_f_cap = 0U;
    int32_t *unpk_i32 = NULL;
    size_t unpk_i_len = 0U, unpk_i_cap = 0U;
    asmie_status_t st = ASMIE_OK;

    sub.end = sub_end;
    fmt_memset(rec, 0U, sizeof(*rec));
    rec->dtype = ASMIE_DTYPE_COUNT;

    while (sub.pos < sub.end) {
        uint32_t fn = 0U, wt = 0U;
        if ((st = pb_read_tag(&sub, &fn, &wt)) != ASMIE_OK) goto fail;

        if (fn == 1U && wt == 0U) {
            uint64_t dv = 0U;
            if ((st = pb_read_varint(&sub, &dv)) != ASMIE_OK) goto fail;
            if (raw_nd < 4U) raw_dims[raw_nd++] = (uint32_t)dv;
        } else if (fn == 1U && wt == 2U) {
            uint64_t plen = 0U, pend;
            if ((st = pb_read_varint(&sub, &plen)) != ASMIE_OK) goto fail;
            if (plen > sub.end - sub.pos) { st = ASMIE_ERR_BOUNDS; goto fail; }
            pend = sub.pos + plen;
            while (sub.pos < pend) {
                uint64_t dv = 0U;
                if ((st = pb_read_varint(&sub, &dv)) != ASMIE_OK) goto fail;
                if (raw_nd < 4U) raw_dims[raw_nd++] = (uint32_t)dv;
            }
        } else if (fn == 2U && wt == 0U) {
            uint64_t dv = 0U;
            if ((st = pb_read_varint(&sub, &dv)) != ASMIE_OK) goto fail;
            onnx_dt = (int32_t)dv;
        } else if (fn == 4U && wt == 2U) {
            /* Packed repeated float float_data */
            uint64_t plen = 0U;
            if ((st = pb_read_varint(&sub, &plen)) != ASMIE_OK) goto fail;
            if (plen > sub.end - sub.pos || (plen & 3U) != 0U) { st = ASMIE_ERR_BOUNDS; goto fail; }
            rec->store_kind = ONNX_STORE_FLOAT_PACK;
            rec->file_off = sub.pos;
            rec->file_len = plen;
            sub.pos += plen;
        } else if (fn == 4U && wt == 5U) {
            /* Unpacked repeated float float_data */
            uint32_t bits = 0U;
            if ((st = pb_read_fixed32(&sub, &bits)) != ASMIE_OK) goto fail;
            if (unpk_f_len == unpk_f_cap) {
                size_t nc = (unpk_f_cap == 0U) ? 64U : (unpk_f_cap * 2U);
                float *nf = (float *)realloc(unpk_floats, nc * sizeof(float));
                if (!nf) { st = ASMIE_ERR_OOM; goto fail; }
                unpk_floats = nf;
                unpk_f_cap = nc;
            }
            unpk_floats[unpk_f_len++] = asmie_bits_to_f32(bits);
        } else if (fn == 5U && (wt == 0U || wt == 2U)) {
            /* int32_data (unpacked or packed) */
            uint64_t pend = sub.pos;
            if (wt == 2U) {
                uint64_t plen = 0U;
                if ((st = pb_read_varint(&sub, &plen)) != ASMIE_OK) goto fail;
                if (plen > sub.end - sub.pos) { st = ASMIE_ERR_BOUNDS; goto fail; }
                pend = sub.pos + plen;
            }
            do {
                uint64_t iv = 0U;
                if ((st = pb_read_varint(&sub, &iv)) != ASMIE_OK) goto fail;
                if (unpk_i_len == unpk_i_cap) {
                    size_t nc = (unpk_i_cap == 0U) ? 64U : (unpk_i_cap * 2U);
                    int32_t *ni = (int32_t *)realloc(unpk_i32, nc * sizeof(int32_t));
                    if (!ni) { st = ASMIE_ERR_OOM; goto fail; }
                    unpk_i32 = ni;
                    unpk_i_cap = nc;
                }
                unpk_i32[unpk_i_len++] = (int32_t)iv;
            } while (wt == 2U && sub.pos < pend);
        } else if (fn == 8U && wt == 2U) {
            if ((st = pb_read_string(&sub, rec->name, sizeof(rec->name))) != ASMIE_OK) goto fail;
        } else if (fn == 9U && wt == 2U) {
            uint64_t rlen = 0U;
            if ((st = pb_read_varint(&sub, &rlen)) != ASMIE_OK) goto fail;
            if (rlen > sub.end - sub.pos) { st = ASMIE_ERR_BOUNDS; goto fail; }
            rec->store_kind = ONNX_STORE_RAW_DATA;
            rec->file_off = sub.pos;
            rec->file_len = rlen;
            sub.pos += rlen;
        } else if (fn == 13U && wt == 2U) {
            uint64_t kvlen = 0U;
            char ek[64], ev[256];
            if ((st = pb_read_varint(&sub, &kvlen)) != ASMIE_OK) goto fail;
            if (kvlen > sub.end - sub.pos) { st = ASMIE_ERR_BOUNDS; goto fail; }
            if ((st = parse_string_kv(&sub, sub.pos + kvlen, ek, sizeof(ek), ev, sizeof(ev))) != ASMIE_OK) {
                goto fail;
            }
            if (fmt_strcmp(ek, "location") == 0) {
                fmt_memcpy(rec->ext_location, ev, fmt_strlen(ev) + 1U);
            } else if (fmt_strcmp(ek, "offset") == 0) {
                rec->ext_offset = (uint64_t)strtoull(ev, NULL, 10);
            } else if (fmt_strcmp(ek, "length") == 0) {
                rec->ext_length = (uint64_t)strtoull(ev, NULL, 10);
            }
        } else if (fn == 14U && wt == 0U) {
            uint64_t dl = 0U;
            if ((st = pb_read_varint(&sub, &dl)) != ASMIE_OK) goto fail;
            data_location = (int)dl;
        } else {
            if ((st = pb_skip_field(&sub, wt)) != ASMIE_OK) goto fail;
        }
    }

    rec->dtype = onnx_dtype_to_asmie(onnx_dt);
    if (raw_nd == 0U) {
        rec->n_dims = 1U;
        rec->ne[0] = 1U;
    } else {
        uint32_t d;
        rec->n_dims = raw_nd;
        for (d = 0U; d < raw_nd; ++d) {
            rec->ne[d] = raw_dims[raw_nd - 1U - d];
        }
    }
    {
        uint32_t d;
        for (d = rec->n_dims; d < 4U; ++d) rec->ne[d] = 1U;
    }

    if (data_location == 1 && rec->ext_location[0] != '\0') {
        rec->store_kind = ONNX_STORE_EXTERNAL;
    } else if (rec->store_kind == ONNX_STORE_NONE && unpk_f_len > 0U) {
        rec->store_kind = ONNX_STORE_FLOAT_UNPK;
        rec->heap_data = (uint8_t *)unpk_floats;
        rec->heap_bytes = unpk_f_len * sizeof(float);
        unpk_floats = NULL;
    } else if (rec->store_kind == ONNX_STORE_NONE && unpk_i_len > 0U && rec->dtype != ASMIE_DTYPE_COUNT) {
        size_t elem_b = fmt_dtype_row_bytes(rec->dtype, 1U);
        uint8_t *packed = (uint8_t *)malloc(unpk_i_len * elem_b);
        size_t k;
        if (!packed) { st = ASMIE_ERR_OOM; goto fail; }
        for (k = 0U; k < unpk_i_len; ++k) {
            if (elem_b == 1U) {
                packed[k] = (uint8_t)(unpk_i32[k] & 0xFF);
            } else if (elem_b == 2U) {
                fmt_write_u16_le(packed + k * 2U, (uint16_t)(unpk_i32[k] & 0xFFFF));
            } else {
                fmt_write_u32_le(packed + k * 4U, (uint32_t)unpk_i32[k]);
            }
        }
        rec->store_kind = ONNX_STORE_INT32_DATA;
        rec->heap_data = packed;
        rec->heap_bytes = unpk_i_len * elem_b;
    }

    free(unpk_floats);
    free(unpk_i32);
    s->pos = sub_end;
    return ASMIE_OK;

fail:
    free(unpk_floats);
    free(unpk_i32);
    free(rec->heap_data);
    rec->heap_data = NULL;
    return st;
}

static asmie_status_t parse_node_proto(pb_stream_t *s, uint64_t sub_end,
                                       asmie_model_config_t *cfg) {
    pb_stream_t sub = *s;
    char op_type[64];
    op_type[0] = '\0';
    sub.end = sub_end;

    while (sub.pos < sub.end) {
        uint32_t fn = 0U, wt = 0U;
        asmie_status_t st = pb_read_tag(&sub, &fn, &wt);
        if (st != ASMIE_OK) return st;
        if (fn == 4U && wt == 2U) {
            if ((st = pb_read_string(&sub, op_type, sizeof(op_type))) != ASMIE_OK) return st;
        } else if (fn == 5U && wt == 2U) {
            /* AttributeProto: field 1=name, field 3=i(int64), field 2=f(float) */
            uint64_t alen = 0U, aend;
            pb_stream_t asub;
            char aname[64];
            int64_t a_int = 0;
            int has_int = 0;
            if ((st = pb_read_varint(&sub, &alen)) != ASMIE_OK) return st;
            if (alen > sub.end - sub.pos) return ASMIE_ERR_BOUNDS;
            aend = sub.pos + alen;
            asub = sub;
            asub.end = aend;
            aname[0] = '\0';
            while (asub.pos < asub.end) {
                uint32_t afn = 0U, awt = 0U;
                if ((st = pb_read_tag(&asub, &afn, &awt)) != ASMIE_OK) return st;
                if (afn == 1U && awt == 2U) {
                    if ((st = pb_read_string(&asub, aname, sizeof(aname))) != ASMIE_OK) return st;
                } else if (afn == 3U && awt == 0U) {
                    uint64_t iv = 0U;
                    if ((st = pb_read_varint(&asub, &iv)) != ASMIE_OK) return st;
                    a_int = (int64_t)iv;
                    has_int = 1;
                } else {
                    if ((st = pb_skip_field(&asub, awt)) != ASMIE_OK) return st;
                }
            }
            if (has_int && a_int > 0) {
                if (fmt_strcmp(aname, "num_heads") == 0 && cfg->n_heads == 0U) {
                    cfg->n_heads = (uint32_t)a_int;
                } else if ((fmt_strcmp(aname, "kv_num_heads") == 0 ||
                            fmt_strcmp(aname, "num_key_value_heads") == 0) &&
                           cfg->n_kv_heads == 0U) {
                    cfg->n_kv_heads = (uint32_t)a_int;
                }
            }
            sub.pos = aend;
        } else {
            if ((st = pb_skip_field(&sub, wt)) != ASMIE_OK) return st;
        }
    }

    if (fmt_strcmp(op_type, "SimplifiedLayerNormalization") == 0 ||
        fmt_strcmp(op_type, "RMSNormalization") == 0) {
        cfg->norm_type = ASMIE_NORM_RMS;
    } else if (fmt_strcmp(op_type, "LayerNormalization") == 0) {
        cfg->norm_type = ASMIE_NORM_LAYER;
    } else if (fmt_strcmp(op_type, "Gelu") == 0 || fmt_strcmp(op_type, "FastGelu") == 0) {
        cfg->act_type = ASMIE_ACT_GELU;
    } else if (fmt_strcmp(op_type, "Silu") == 0 || fmt_strcmp(op_type, "SwiGLU") == 0) {
        cfg->act_type = ASMIE_ACT_SWIGLU;
    } else if (fmt_strcmp(op_type, "RotaryEmbedding") == 0) {
        cfg->rope_mode = ASMIE_ROPE_LLAMA;
    }

    s->pos = sub_end;
    return ASMIE_OK;
}

static void apply_onnx_metadata_prop(const char *k, const char *v, asmie_model_config_t *cfg) {
    if (fmt_strcmp(k, "arch") == 0 || fmt_strcmp(k, "model_type") == 0) {
        fmt_apply_arch_defaults(cfg, fmt_arch_from_name(v));
    } else if (fmt_strcmp(k, "hidden_size") == 0) {
        cfg->hidden_size = (uint32_t)strtoul(v, NULL, 10);
    } else if (fmt_strcmp(k, "intermediate_size") == 0) {
        cfg->intermediate_size = (uint32_t)strtoul(v, NULL, 10);
    } else if (fmt_strcmp(k, "num_hidden_layers") == 0 || fmt_strcmp(k, "n_layers") == 0) {
        cfg->n_layers = (uint32_t)strtoul(v, NULL, 10);
    } else if (fmt_strcmp(k, "num_attention_heads") == 0 || fmt_strcmp(k, "n_heads") == 0) {
        cfg->n_heads = (uint32_t)strtoul(v, NULL, 10);
    } else if (fmt_strcmp(k, "num_key_value_heads") == 0 || fmt_strcmp(k, "n_kv_heads") == 0) {
        cfg->n_kv_heads = (uint32_t)strtoul(v, NULL, 10);
    } else if (fmt_strcmp(k, "vocab_size") == 0) {
        cfg->vocab_size = (uint32_t)strtoul(v, NULL, 10);
    } else if (fmt_strcmp(k, "max_seq_len") == 0 || fmt_strcmp(k, "max_position_embeddings") == 0) {
        cfg->max_seq_len = (uint32_t)strtoul(v, NULL, 10);
    } else if (fmt_strcmp(k, "rms_norm_eps") == 0 || fmt_strcmp(k, "norm_eps") == 0) {
        cfg->norm_eps = (float)strtod(v, NULL);
    } else if (fmt_strcmp(k, "rope_theta") == 0 || fmt_strcmp(k, "rope_freq_base") == 0) {
        cfg->rope_freq_base = (float)strtod(v, NULL);
    } else if (fmt_strcmp(k, "tie_word_embeddings") == 0) {
        if (fmt_strcmp(v, "1") == 0 || fmt_strcasecmp(v, "true") == 0) {
            cfg->flags |= ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
        }
    }
}

asmie_status_t asmie_load_onnx(asmie_model_t *model_out,
                               const asmie_io_t *io,
                               const asmie_load_options_t *opts) {
    pb_stream_t root;
    onnx_init_rec_t *inits = NULL;
    size_t n_inits = 0U, cap_inits = 0U, i;
    fmt_parsed_vocab_t pvocab;
    int32_t cfg_bos = -1, cfg_eos = -1, cfg_pad = -1;
    int can_mmap, stream_mode;
    int saw_graph = 0;
    size_t needed_arena;
    asmie_status_t st = ASMIE_OK;

    if (!model_out || !io) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (io->size < 4U) {
        return ASMIE_ERR_FORMAT;
    }

    fmt_memset(model_out, 0U, sizeof(*model_out));
    fmt_memset(&pvocab, 0U, sizeof(pvocab));
    model_out->io = *io;
    model_out->format_id = (uint32_t)ASMIE_FMT_ONNX;

    root.io = io;
    root.mapped = (const uint8_t *)fmt_io_map_or_null(io, 0U, (size_t)io->size);
    root.pos = 0U;
    root.end = io->size;

    /* ---- 1. Decode Top-Level ModelProto ---- */
    while (root.pos < root.end) {
        uint32_t fn = 0U, wt = 0U;
        if ((st = pb_read_tag(&root, &fn, &wt)) != ASMIE_OK) goto cleanup;

        if (fn == 7U && wt == 2U) {
            /* GraphProto */
            uint64_t glen = 0U, gend;
            pb_stream_t g;
            if ((st = pb_read_varint(&root, &glen)) != ASMIE_OK) goto cleanup;
            if (glen > root.end - root.pos) { st = ASMIE_ERR_BOUNDS; goto cleanup; }
            gend = root.pos + glen;
            g = root;
            g.end = gend;
            saw_graph = 1;

            while (g.pos < g.end) {
                uint32_t gfn = 0U, gwt = 0U;
                if ((st = pb_read_tag(&g, &gfn, &gwt)) != ASMIE_OK) goto cleanup;
                if (gfn == 1U && gwt == 2U) {
                    /* NodeProto */
                    uint64_t nlen = 0U;
                    if ((st = pb_read_varint(&g, &nlen)) != ASMIE_OK) goto cleanup;
                    if (nlen > g.end - g.pos) { st = ASMIE_ERR_BOUNDS; goto cleanup; }
                    if ((st = parse_node_proto(&g, g.pos + nlen, &model_out->cfg)) != ASMIE_OK) {
                        goto cleanup;
                    }
                } else if (gfn == 5U && gwt == 2U) {
                    /* TensorProto initializer */
                    uint64_t tlen = 0U;
                    onnx_init_rec_t rec;
                    if ((st = pb_read_varint(&g, &tlen)) != ASMIE_OK) goto cleanup;
                    if (tlen > g.end - g.pos) { st = ASMIE_ERR_BOUNDS; goto cleanup; }
                    if ((st = parse_tensor_proto(&g, g.pos + tlen, &rec)) != ASMIE_OK) {
                        goto cleanup;
                    }
                    if (rec.name[0] != '\0' && rec.dtype != ASMIE_DTYPE_COUNT &&
                        rec.store_kind != ONNX_STORE_NONE) {
                        if (n_inits == cap_inits) {
                            size_t nc = (cap_inits == 0U) ? 64U : (cap_inits * 2U);
                            onnx_init_rec_t *ni = (onnx_init_rec_t *)realloc(
                                inits, nc * sizeof(onnx_init_rec_t));
                            if (!ni) {
                                free(rec.heap_data);
                                st = ASMIE_ERR_OOM;
                                goto cleanup;
                            }
                            inits = ni;
                            cap_inits = nc;
                        }
                        inits[n_inits++] = rec;
                    } else {
                        free(rec.heap_data);
                    }
                } else {
                    if ((st = pb_skip_field(&g, gwt)) != ASMIE_OK) goto cleanup;
                }
            }
            root.pos = gend;
        } else if (fn == 14U && wt == 2U) {
            /* ModelProto metadata_props */
            uint64_t mlen = 0U;
            char mk[128], mv[256];
            if ((st = pb_read_varint(&root, &mlen)) != ASMIE_OK) goto cleanup;
            if (mlen > root.end - root.pos) { st = ASMIE_ERR_BOUNDS; goto cleanup; }
            if ((st = parse_string_kv(&root, root.pos + mlen, mk, sizeof(mk), mv, sizeof(mv))) != ASMIE_OK) {
                goto cleanup;
            }
            apply_onnx_metadata_prop(mk, mv, &model_out->cfg);
        } else {
            if ((st = pb_skip_field(&root, wt)) != ASMIE_OK) goto cleanup;
        }
    }

    if (!saw_graph) {
        st = ASMIE_ERR_FORMAT;
        goto cleanup;
    }

    /* Optional companion config.json overrides/supplements inferred config */
    if (opts && opts->config_json_path != NULL && opts->config_json_path[0] != '\0') {
        st = fmt_load_config_json_file(opts->config_json_path, &model_out->cfg,
                                       &cfg_bos, &cfg_eos, &cfg_pad);
        if (st != ASMIE_OK) goto cleanup;
    }

    /* Infer missing layer / expert counts from initializer names */
    for (i = 0U; i < n_inits; ++i) {
        uint16_t lidx = ASMIE_LAYER_NONE, eidx = ASMIE_EXPERT_NONE;
        int is_sh = 0;
        fmt_map_tensor_name_to_role(inits[i].name, &lidx, &eidx, &is_sh);
        if (lidx != ASMIE_LAYER_NONE && (uint32_t)lidx + 1U > model_out->cfg.n_layers) {
            model_out->cfg.n_layers = (uint32_t)lidx + 1U;
        }
        if (is_sh && model_out->cfg.n_shared_experts == 0U) {
            model_out->cfg.n_shared_experts = 1U;
        } else if (eidx != ASMIE_EXPERT_NONE && (uint32_t)eidx + 1U > model_out->cfg.n_experts) {
            model_out->cfg.n_experts = (uint32_t)eidx + 1U;
        }
    }

    /* Optional companion tokenizer */
    if (opts && opts->tokenizer_path != NULL && opts->tokenizer_path[0] != '\0') {
        st = fmt_load_external_tokenizer_file(opts->tokenizer_path,
                                              model_out->cfg.vocab_size, &pvocab);
        if (st != ASMIE_OK) goto cleanup;
        if (cfg_bos >= 0) pvocab.bos_id = cfg_bos;
        if (cfg_eos >= 0) pvocab.eos_id = cfg_eos;
        if (cfg_pad >= 0) pvocab.pad_id = cfg_pad;
    }

    /* ---- 2. Compute Exact meta_arena Footprint ---- */
    can_mmap = (io->map_ptr != NULL);
    stream_mode = (opts && opts->stream_layers != 0U) ? 1 : 0;

    needed_arena = fmt_calc_layers_arena_bytes(&model_out->cfg) +
                   fmt_parsed_vocab_arena_bytes(&pvocab) + 256U;
    for (i = 0U; i < n_inits; ++i) {
        uint64_t expected_b = fmt_tensor_nbytes(inits[i].dtype, inits[i].n_dims, inits[i].ne);
        if (inits[i].store_kind == ONNX_STORE_FLOAT_UNPK ||
            inits[i].store_kind == ONNX_STORE_INT32_DATA) {
            needed_arena += asmie_align_up(inits[i].heap_bytes, 64U) + 64U;
        } else if (inits[i].store_kind == ONNX_STORE_EXTERNAL) {
            uint64_t elen = (inits[i].ext_length != 0U) ? inits[i].ext_length : expected_b;
            needed_arena += (size_t)fmt_align_up_u64(elen, 64U) + 64U;
        } else if (!can_mmap && !stream_mode) {
            needed_arena += (size_t)fmt_align_up_u64(inits[i].file_len, 64U) + 64U;
        } else if (can_mmap && !stream_mode &&
                   ((inits[i].file_off & 3U) != 0U)) {
            /* Protobuf raw_data offsets may be unaligned; copy to 64B-aligned arena if needed */
            needed_arena += (size_t)fmt_align_up_u64(inits[i].file_len, 64U) + 64U;
        }
    }

    if (opts && opts->meta_buf != NULL) {
        fmt_arena_init(&model_out->meta_arena, opts->meta_buf, opts->meta_buf_bytes, 0U);
        model_out->owns_meta = 0U;
    } else {
        void *mem = malloc(needed_arena);
        if (!mem) {
            st = ASMIE_ERR_OOM;
            goto cleanup;
        }
        fmt_arena_init(&model_out->meta_arena, mem, needed_arena, ASMIE_ARENA_FLAG_OWNS_MEMORY);
        model_out->owns_meta = 1U;
    }

    if ((st = fmt_alloc_model_layers(model_out)) != ASMIE_OK) goto fail_model;
    if (pvocab.vocab_size > 0U) {
        if ((st = fmt_parsed_vocab_commit(&pvocab, &model_out->meta_arena,
                                          &model_out->tokenizer)) != ASMIE_OK) {
            goto fail_model;
        }
    }

    /* ---- 3. Bind All Initializer Tensors ---- */
    for (i = 0U; i < n_inits; ++i) {
        uint16_t lidx = ASMIE_LAYER_NONE, eidx = ASMIE_EXPERT_NONE;
        int is_sh = 0;
        asmie_tensor_role_t role;
        asmie_tensor_t t;
        uint32_t tflags = 0U;
        void *ptr = NULL;
        uint64_t io_off = 0U, io_len = 0U;

        role = fmt_map_tensor_name_to_role(inits[i].name, &lidx, &eidx, &is_sh);
        if (role == ASMIE_ROLE_UNKNOWN) {
            continue;
        }

        if (inits[i].store_kind == ONNX_STORE_FLOAT_UNPK ||
            inits[i].store_kind == ONNX_STORE_INT32_DATA) {
            ptr = fmt_arena_alloc(&model_out->meta_arena, inits[i].heap_bytes, 64U);
            if (!ptr) { st = ASMIE_ERR_OOM; goto fail_model; }
            fmt_memcpy(ptr, inits[i].heap_data, inits[i].heap_bytes);
            io_len = (uint64_t)inits[i].heap_bytes;
        } else if (inits[i].store_kind == ONNX_STORE_EXTERNAL) {
            char ext_path[1024];
            uint8_t *ext_buf = NULL;
            size_t ext_sz = 0U;
            uint64_t expected_b = fmt_tensor_nbytes(inits[i].dtype, inits[i].n_dims, inits[i].ne);
            uint64_t take_len = (inits[i].ext_length != 0U) ? inits[i].ext_length : expected_b;
            const char *base_path = (opts && opts->config_json_path) ? opts->config_json_path : NULL;
            if (base_path && fmt_join_dir_path(base_path, inits[i].ext_location, ext_path, sizeof(ext_path))) {
                st = fmt_read_entire_file(ext_path, &ext_buf, &ext_sz);
            } else {
                st = fmt_read_entire_file(inits[i].ext_location, &ext_buf, &ext_sz);
            }
            if (st != ASMIE_OK) goto fail_model;
            if (take_len > (uint64_t)ext_sz || inits[i].ext_offset > (uint64_t)ext_sz - take_len) {
                free(ext_buf);
                st = ASMIE_ERR_BOUNDS;
                goto fail_model;
            }
            ptr = fmt_arena_alloc(&model_out->meta_arena, (size_t)take_len, 64U);
            if (!ptr) { free(ext_buf); st = ASMIE_ERR_OOM; goto fail_model; }
            fmt_memcpy(ptr, ext_buf + (size_t)inits[i].ext_offset, (size_t)take_len);
            free(ext_buf);
            io_len = take_len;
        } else {
            /* RAW_DATA or packed FLOAT_DATA inside the .onnx stream */
            io_off = inits[i].file_off;
            io_len = inits[i].file_len;
            if (can_mmap && !stream_mode) {
                const void *p = fmt_io_map_or_null(io, io_off, (size_t)io_len);
                if (!p) { st = ASMIE_ERR_IO; goto fail_model; }
                if ((((uintptr_t)p) & 3U) == 0U) {
                    ptr = (void *)(uintptr_t)p; /* Zero-copy aligned! */
                } else {
                    /* Ensure 64B alignment for SIMD kernels even if protobuf varint shifted offset */
                    ptr = fmt_arena_alloc(&model_out->meta_arena, (size_t)io_len, 64U);
                    if (!ptr) { st = ASMIE_ERR_OOM; goto fail_model; }
                    fmt_memcpy(ptr, p, (size_t)io_len);
                }
            } else if (!stream_mode) {
                ptr = fmt_arena_alloc(&model_out->meta_arena, (size_t)io_len, 64U);
                if (!ptr) { st = ASMIE_ERR_OOM; goto fail_model; }
                if ((st = fmt_io_read_exact(io, io_off, ptr, (size_t)io_len)) != ASMIE_OK) {
                    goto fail_model;
                }
            } else {
                ptr = NULL;
                tflags |= ASMIE_TENSOR_FLAG_STREAM;
            }
        }

        fmt_tensor_setup(&t, inits[i].dtype, inits[i].n_dims, inits[i].ne,
                         tflags, ptr, io_off, io_len);
        if ((st = fmt_bind_tensor_role(model_out, role, lidx, eidx, is_sh, &t)) != ASMIE_OK) {
            goto fail_model;
        }
    }

    if (stream_mode) {
        model_out->cfg.flags |= ASMIE_MODEL_FLAG_STREAM_LAYERS;
    }
    fmt_finalize_model_config(model_out);
    for (i = 0U; i < n_inits; ++i) free(inits[i].heap_data);
    free(inits);
    fmt_parsed_vocab_free(&pvocab);
    return ASMIE_OK;

fail_model:
    if (model_out->owns_meta && model_out->meta_arena.base) {
        free(model_out->meta_arena.base);
        model_out->meta_arena.base = NULL;
        model_out->owns_meta = 0U;
    }
cleanup:
    for (i = 0U; i < n_inits; ++i) free(inits[i].heap_data);
    free(inits);
    fmt_parsed_vocab_free(&pvocab);
    return st;
}

#endif /* !ASMIE_FREESTANDING */
