/*
 * ASMIE - Assembly Inference Engine
 * format_dispatch.c - Unified Format Probe, Dispatcher, Canonical Tensor Mapper,
 *                     Freestanding CRC32 & Hosted Companion Config/Tokenizer Parsers
 */

#include "formats_internal.h"

#if !ASMIE_FREESTANDING
#include <stdio.h>
#include <stdlib.h>
#endif

/* ============================================================================
 * 1. Default Options & Format Names
 * ============================================================================ */

asmie_load_options_t asmie_load_default_options(void) {
    asmie_load_options_t opts;
    fmt_memset(&opts, 0U, sizeof(opts));
    opts.format = ASMIE_FMT_AUTO;
    opts.use_mmap = 1U;
    opts.stream_layers = 0U;
    opts.verify_crc = 1U;
    return opts;
}

const char *asmie_format_name(asmie_format_t fmt) {
    switch (fmt) {
        case ASMIE_FMT_AUTO:        return "auto";
        case ASMIE_FMT_ASMIE:       return "asmie";
        case ASMIE_FMT_GGUF:        return "gguf";
        case ASMIE_FMT_SAFETENSORS: return "safetensors";
        case ASMIE_FMT_ONNX:        return "onnx";
        case ASMIE_FMT_LLAMA2C:     return "llama2c";
        default:                    return "unknown";
    }
}

/* ============================================================================
 * 2. Freestanding IEEE 802.3 CRC32 & FNV-1a 64-Bit Hash
 * ============================================================================ */

uint32_t fmt_crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    size_t i;
    uint32_t c = crc ^ UINT32_C(0xFFFFFFFF);
    for (i = 0U; i < len; ++i) {
        int b;
        c ^= (uint32_t)data[i];
        for (b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(c & 1U));
            c = (c >> 1) ^ (UINT32_C(0xEDB88320) & mask);
        }
    }
    return c ^ UINT32_C(0xFFFFFFFF);
}

uint32_t fmt_crc32_compute(const uint8_t *data, size_t len) {
    return fmt_crc32_update(0U, data, len);
}

uint64_t fmt_fnv1a_64(const char *data, size_t len) {
    uint64_t h = UINT64_C(0xCBF29CE484222325);
    size_t i;
    for (i = 0U; i < len; ++i) {
        h ^= (uint64_t)(unsigned char)data[i];
        h *= UINT64_C(0x100000001B3);
    }
    return h;
}

/* ============================================================================
 * 3. Tensor Footprint & Stride Setup Helpers (Freestanding)
 * ============================================================================ */

static void fmt_dtype_block_params(asmie_dtype_t dtype,
                                   uint32_t *block_shift_out,
                                   uint32_t *block_bytes_out) {
    static const uint8_t shifts[ASMIE_DTYPE_COUNT] = {
        0U, 0U, 0U, 5U, 5U, 5U, 8U, 8U, 8U, 7U, 7U, 8U, 8U, 0U, 0U, 0U, 0U, 5U
    };
    static const uint16_t bytes[ASMIE_DTYPE_COUNT] = {
        4U, 2U, 2U, 34U, 18U, 20U, 144U, 210U, 292U, 34U, 34U, 54U, 66U, 1U, 2U, 4U, 1U, 17U
    };
    if ((unsigned)dtype < (unsigned)ASMIE_DTYPE_COUNT) {
        *block_shift_out = (uint32_t)shifts[dtype];
        *block_bytes_out = (uint32_t)bytes[dtype];
    } else {
        *block_shift_out = 0U;
        *block_bytes_out = 0U;
    }
}

size_t fmt_dtype_row_bytes(asmie_dtype_t dtype, uint32_t ne0) {
    uint32_t sh = 0U, bb = 0U;
    uint32_t nblocks;
    if (ne0 == 0U) {
        return 0U;
    }
    fmt_dtype_block_params(dtype, &sh, &bb);
    if (bb == 0U) {
        return 0U;
    }
    nblocks = ((ne0 - 1U) >> sh) + 1U;
#if ASMIE_ARCH_ARM_CORTEX_M
    {
        uint32_t prod = 0U;
        if (!fmt_u32_mul_checked(nblocks, bb, &prod)) {
            return 0U;
        }
        return (size_t)prod;
    }
#else
    {
        uint64_t prod = (uint64_t)nblocks * (uint64_t)bb;
        if (prod > (uint64_t)SIZE_MAX) {
            return 0U;
        }
        return (size_t)prod;
    }
#endif
}

int fmt_tensor_nbytes_checked(asmie_dtype_t dtype, uint32_t n_dims,
                              const uint32_t ne[4], uint64_t *bytes_out) {
    uint32_t sh = 0U, bb = 0U;
    uint32_t d;

    if (!bytes_out || n_dims == 0U || n_dims > 4U) {
        return 0;
    }
    for (d = 0U; d < n_dims; ++d) {
        if (ne[d] == 0U) {
            return 0;
        }
    }
    fmt_dtype_block_params(dtype, &sh, &bb);
    if (bb == 0U) {
        return 0;
    }

#if ASMIE_ARCH_ARM_CORTEX_M
    {
        uint32_t acc = 1U;
        uint32_t factors[5];
        uint32_t nf = 0U;
        if (dtype == ASMIE_DTYPE_TQ1_58_TILE) {
            uint32_t n1 = (n_dims >= 2U) ? ne[1] : 1U;
            factors[nf++] = ((ne[0] - 1U) >> 7U) + 1U;
            factors[nf++] = ((n1 - 1U) >> 4U) + 1U;
            factors[nf++] = (uint32_t)sizeof(asmie_tile_tq1_58_t);
            d = 2U;
        } else {
            factors[nf++] = ((ne[0] - 1U) >> sh) + 1U;
            factors[nf++] = bb;
            d = 1U;
        }
        for (; d < n_dims; ++d) {
            factors[nf++] = ne[d];
        }
        for (d = 0U; d < nf; ++d) {
            uint64_t p = (uint64_t)acc * (uint64_t)factors[d];
            if (p > (uint64_t)UINT32_MAX) {
                return 0;
            }
            acc = (uint32_t)p;
        }
        *bytes_out = (uint64_t)acc;
        return 1;
    }
#else
    {
        uint64_t acc;
        uint64_t n1 = (n_dims >= 2U) ? (uint64_t)ne[1] : 1U;
        uint64_t n2 = (n_dims >= 3U) ? (uint64_t)ne[2] : 1U;
        uint64_t n3 = (n_dims >= 4U) ? (uint64_t)ne[3] : 1U;

        if (dtype == ASMIE_DTYPE_TQ1_58_TILE) {
            uint64_t kb = (uint64_t)(((ne[0] - 1U) >> 7U) + 1U);
            uint64_t mt = (uint64_t)((((n_dims >= 2U ? ne[1] : 1U) - 1U) >> 4U) + 1U);
            if (!fmt_u64_mul_checked(mt, kb, &acc) ||
                !fmt_u64_mul_checked(acc, (uint64_t)sizeof(asmie_tile_tq1_58_t), &acc) ||
                !fmt_u64_mul_checked(acc, n2, &acc) ||
                !fmt_u64_mul_checked(acc, n3, &acc)) {
                return 0;
            }
            *bytes_out = acc;
            return 1;
        }
        {
            uint64_t nb = (uint64_t)(((ne[0] - 1U) >> sh) + 1U);
            if (!fmt_u64_mul_checked(nb, (uint64_t)bb, &acc) ||
                !fmt_u64_mul_checked(acc, n1, &acc) ||
                !fmt_u64_mul_checked(acc, n2, &acc) ||
                !fmt_u64_mul_checked(acc, n3, &acc)) {
                return 0;
            }
            *bytes_out = acc;
            return 1;
        }
    }
#endif
}

uint64_t fmt_tensor_nbytes(asmie_dtype_t dtype, uint32_t n_dims, const uint32_t ne[4]) {
    uint64_t bytes = 0U;
    if (!fmt_tensor_nbytes_checked(dtype, n_dims, ne, &bytes)) {
        return 0U;
    }
    return bytes;
}

void fmt_tensor_setup(asmie_tensor_t *t, asmie_dtype_t dtype,
                      uint32_t n_dims, const uint32_t ne[4],
                      uint32_t flags, void *data,
                      uint64_t io_offset, uint64_t io_bytes) {
    uint32_t be = 1U, bb = 0U;
    uint32_t i;
    fmt_memset(t, 0U, sizeof(*t));
    t->dtype = dtype;
    t->n_dims = n_dims;
    for (i = 0U; i < 4U; ++i) {
        t->ne[i] = (i < n_dims) ? ne[i] : 1U;
    }
    fmt_dtype_block_params(dtype, &be, &bb);
    t->nb[0] = (size_t)bb;
    if (dtype == ASMIE_DTYPE_TQ1_58_TILE) {
        uint32_t k_blocks = (t->ne[0] + ASMIE_QK_TQ1_58 - 1U) / ASMIE_QK_TQ1_58;
        uint32_t m_tiles = (t->ne[1] + ASMIE_TILE_M_TQ1_58 - 1U) / ASMIE_TILE_M_TQ1_58;
        t->nb[1] = (size_t)k_blocks * sizeof(asmie_tile_tq1_58_t);
        t->nb[2] = (size_t)m_tiles * t->nb[1];
        t->nb[3] = (size_t)t->ne[2] * t->nb[2];
    } else {
        t->nb[1] = fmt_dtype_row_bytes(dtype, t->ne[0]);
        t->nb[2] = t->nb[1] * (size_t)t->ne[1];
        t->nb[3] = t->nb[2] * (size_t)t->ne[2];
    }
    t->flags = flags;
    if (dtype == ASMIE_DTYPE_TQ1_58_TILE) {
        t->flags |= ASMIE_TENSOR_FLAG_LUT_TILED;
    }
    t->data = data;
    t->io_offset = io_offset;
    t->io_bytes = (io_bytes != 0U) ? io_bytes : fmt_tensor_nbytes(dtype, n_dims, t->ne);
}

/* ============================================================================
 * 4. Format Auto-Detection Probe (100% Freestanding)
 * ============================================================================ */

#if !ASMIE_FREESTANDING
static int fmt_probe_varint(const uint8_t *buf, size_t len, size_t *pos, uint64_t *val) {
    uint64_t result = 0U;
    unsigned shift = 0U;
    while (*pos < len && shift < 64U) {
        uint8_t b = buf[(*pos)++];
        if (shift == 63U && b > 1U) {
            return 0;
        }
        result |= (uint64_t)(b & 0x7FU) << shift;
        if ((b & 0x80U) == 0U) {
            *val = result;
            return 1;
        }
        shift += 7U;
    }
    return 0;
}

static int fmt_probe_onnx_header(const asmie_io_t *io, const uint8_t *hdr, size_t hdr_len) {
    /* Walk top-level protobuf tags of ModelProto within header/file bounds. */
    uint64_t file_pos = 0U;
    int saw_ir_version = 0;
    int saw_graph = 0;
    int saw_opset_or_prod = 0;
    int fields = 0;
    uint8_t tmp[16];

    while (file_pos < io->size && fields < 16) {
        size_t avail;
        size_t local_pos = 0U;
        uint64_t tag = 0U;
        uint32_t field_num;
        uint32_t wire_type;
        const uint8_t *buf;

        if (file_pos < hdr_len) {
            buf = hdr + file_pos;
            avail = hdr_len - (size_t)file_pos;
        } else {
            size_t to_read = 16U;
            if (io->size - file_pos < (uint64_t)to_read) {
                to_read = (size_t)(io->size - file_pos);
            }
            if (fmt_io_read_exact(io, file_pos, tmp, to_read) != ASMIE_OK) {
                return 0;
            }
            buf = tmp;
            avail = to_read;
        }

        if (!fmt_probe_varint(buf, avail, &local_pos, &tag)) {
            return 0;
        }
        field_num = (uint32_t)(tag >> 3);
        wire_type = (uint32_t)(tag & 7U);
        file_pos += (uint64_t)local_pos;

        if (field_num == 0U || field_num > 32U) {
            return 0;
        }
        if (wire_type == 0U) {
            uint64_t v = 0U;
            size_t vpos = 0U;
            if (file_pos < hdr_len) {
                if (!fmt_probe_varint(hdr + file_pos, hdr_len - (size_t)file_pos, &vpos, &v)) {
                    return 0;
                }
            } else {
                size_t to_read = 10U;
                if (io->size - file_pos < (uint64_t)to_read) {
                    to_read = (size_t)(io->size - file_pos);
                }
                if (fmt_io_read_exact(io, file_pos, tmp, to_read) != ASMIE_OK) {
                    return 0;
                }
                if (!fmt_probe_varint(tmp, to_read, &vpos, &v)) {
                    return 0;
                }
            }
            file_pos += (uint64_t)vpos;
            if (field_num == 1U) {
                if (v < 1U || v > 100U) {
                    return 0;
                }
                saw_ir_version = 1;
            } else if (field_num != 5U) {
                return 0;
            }
        } else if (wire_type == 2U) {
            uint64_t slen = 0U;
            size_t vpos = 0U;
            if (file_pos < hdr_len) {
                if (!fmt_probe_varint(hdr + file_pos, hdr_len - (size_t)file_pos, &vpos, &slen)) {
                    return 0;
                }
            } else {
                size_t to_read = 10U;
                if (io->size - file_pos < (uint64_t)to_read) {
                    to_read = (size_t)(io->size - file_pos);
                }
                if (fmt_io_read_exact(io, file_pos, tmp, to_read) != ASMIE_OK) {
                    return 0;
                }
                if (!fmt_probe_varint(tmp, to_read, &vpos, &slen)) {
                    return 0;
                }
            }
            file_pos += (uint64_t)vpos;
            if (slen > io->size || file_pos > io->size - slen) {
                return 0;
            }
            if (field_num == 7U) {
                saw_graph = 1;
            } else if (field_num == 2U || field_num == 3U || field_num == 4U ||
                       field_num == 6U || field_num == 8U || field_num == 14U ||
                       field_num == 20U || field_num == 25U) {
                saw_opset_or_prod = 1;
            } else {
                return 0;
            }
            file_pos += slen;
        } else {
            return 0;
        }
        ++fields;
        if (saw_graph && (saw_ir_version || saw_opset_or_prod)) {
            return 1;
        }
    }
    return (saw_graph || (saw_ir_version && saw_opset_or_prod));
}

static int fmt_probe_llama2c_v0(const asmie_io_t *io, const uint8_t *hdr, size_t hdr_len) {
    int32_t dim, hdim, n_layers, n_heads, n_kv, vocab_raw, seq_len;
    uint32_t vocab;
    uint64_t head_dim, kv_dim, min_floats, min_bytes;

    if (hdr_len < 28U || io->size <= 28U) {
        return 0;
    }
    dim       = fmt_read_i32_le(hdr + 0);
    hdim      = fmt_read_i32_le(hdr + 4);
    n_layers  = fmt_read_i32_le(hdr + 8);
    n_heads   = fmt_read_i32_le(hdr + 12);
    n_kv      = fmt_read_i32_le(hdr + 16);
    vocab_raw = fmt_read_i32_le(hdr + 20);
    seq_len   = fmt_read_i32_le(hdr + 24);

    if (dim <= 0 || dim > 65536 || (dim & 1) != 0) return 0;
    if (hdim <= 0 || hdim > 262144) return 0;
    if (n_layers <= 0 || n_layers > 256) return 0;
    if (n_heads <= 0 || n_heads > 256 || (dim % n_heads) != 0) return 0;
    if (n_kv <= 0 || n_kv > n_heads || (n_heads % n_kv) != 0) return 0;
    if (vocab_raw == 0 || vocab_raw < -1000000 || vocab_raw > 1000000) return 0;
    if (seq_len <= 0 || seq_len > 1048576) return 0;

    vocab = (vocab_raw < 0) ? (uint32_t)(-vocab_raw) : (uint32_t)vocab_raw;
    head_dim = (uint64_t)dim / (uint64_t)n_heads;
    kv_dim = head_dim * (uint64_t)n_kv;

    min_floats = (uint64_t)vocab * (uint64_t)dim;
    min_floats += (uint64_t)n_layers * (uint64_t)dim;             /* rms_att */
    min_floats += (uint64_t)n_layers * (uint64_t)dim * (uint64_t)dim; /* wq */
    min_floats += (uint64_t)n_layers * kv_dim * (uint64_t)dim;    /* wk */
    min_floats += (uint64_t)n_layers * kv_dim * (uint64_t)dim;    /* wv */
    min_floats += (uint64_t)n_layers * (uint64_t)dim * (uint64_t)dim; /* wo */
    min_floats += (uint64_t)n_layers * (uint64_t)dim;             /* rms_ffn */
    min_floats += (uint64_t)n_layers * (uint64_t)hdim * (uint64_t)dim * 3U; /* w1,w2,w3 */
    min_floats += (uint64_t)dim;                                  /* rms_final */
    if (vocab_raw < 0) {
        min_floats += (uint64_t)vocab * (uint64_t)dim;            /* wcls */
    }
    min_bytes = 28U + min_floats * 4U;
    if (io->size == min_bytes) {
        return 1;
    }
    /* Classic v0 also includes freq_cis_real + freq_cis_imag = seq_len * head_dim * 4 bytes */
    if (io->size == min_bytes + (uint64_t)seq_len * head_dim * 4U) {
        return 1;
    }
    return 0;
}
#endif /* !ASMIE_FREESTANDING */

asmie_format_t asmie_format_probe(const asmie_io_t *io) {
#if ASMIE_ARCH_ARM_CORTEX_M
    uint8_t hdr[4];
    if (!io || io->size < 64U) {
        return ASMIE_FMT_AUTO;
    }
    if (fmt_io_read_exact(io, 0U, hdr, 4U) != ASMIE_OK) {
        return ASMIE_FMT_AUTO;
    }
    if (hdr[0] == ASMIE_NATIVE_MAGIC_0 &&
        hdr[1] == ASMIE_NATIVE_MAGIC_1 &&
        hdr[2] == ASMIE_NATIVE_MAGIC_2 &&
        hdr[3] == ASMIE_NATIVE_MAGIC_3) {
        return ASMIE_FMT_ASMIE;
    }
    return ASMIE_FMT_AUTO;
#else
    uint8_t hdr[64];
    size_t n;

    if (!io || io->size < 8U) {
        return ASMIE_FMT_AUTO;
    }
    n = (io->size < sizeof(hdr)) ? (size_t)io->size : sizeof(hdr);
    if (fmt_io_read_exact(io, 0U, hdr, n) != ASMIE_OK) {
        return ASMIE_FMT_AUTO;
    }

    /* 1. Native .asmie v1 ("ASMI") */
    if (n >= 64U &&
        hdr[0] == ASMIE_NATIVE_MAGIC_0 &&
        hdr[1] == ASMIE_NATIVE_MAGIC_1 &&
        hdr[2] == ASMIE_NATIVE_MAGIC_2 &&
        hdr[3] == ASMIE_NATIVE_MAGIC_3) {
        return ASMIE_FMT_ASMIE;
    }

    /* 2. GGUF v2 / v3 ("GGUF") */
    if (n >= 24U &&
        hdr[0] == 'G' && hdr[1] == 'G' && hdr[2] == 'U' && hdr[3] == 'F') {
        return ASMIE_FMT_GGUF;
    }

    /* 3. llama2.c v1 / v2 (magic 0x616b3432 "ak42") */
    if (io->size >= 256U && fmt_read_u32_le(hdr) == UINT32_C(0x616B3432)) {
        return ASMIE_FMT_LLAMA2C;
    }

    /* 4. SafeTensors: <u64_le header_len> followed by '{' */
    if (n >= 10U) {
        uint64_t st_len = fmt_read_u64_le(hdr);
        if (st_len >= 2U && st_len < (UINT64_C(1) << 28) &&
            st_len <= io->size - 8U) {
            size_t j = 8U;
            while (j < n && (hdr[j] == ' ' || hdr[j] == '\t' || hdr[j] == '\r' || hdr[j] == '\n')) {
                ++j;
            }
            if (j < n && hdr[j] == '{') {
                return ASMIE_FMT_SAFETENSORS;
            }
        }
    }

#if !ASMIE_FREESTANDING
    /* 5. llama2.c v0 exact FP32 size match (check before ONNX protobuf to avoid accidental tag match) */
    if (fmt_probe_llama2c_v0(io, hdr, n)) {
        return ASMIE_FMT_LLAMA2C;
    }

    /* 6. ONNX protobuf ModelProto */
    if (fmt_probe_onnx_header(io, hdr, n)) {
        return ASMIE_FMT_ONNX;
    }
#endif

    return ASMIE_FMT_AUTO;
#endif /* ASMIE_ARCH_ARM_CORTEX_M */
}

/* ============================================================================
 * 5. Unified Dispatcher (`asmie_model_load_io` & hosted `asmie_model_load_file`)
 * ============================================================================ */

asmie_status_t asmie_model_load_io(asmie_model_t *model_out,
                                   const asmie_io_t *io,
                                   const asmie_load_options_t *opts) {
    asmie_load_options_t local_opts;
    asmie_format_t fmt;

    if (!model_out || !io) {
        return ASMIE_ERR_INVALID_ARG;
    }
    local_opts = opts ? *opts : asmie_load_default_options();
    fmt = local_opts.format;
    if (fmt == ASMIE_FMT_AUTO) {
        fmt = asmie_format_probe(io);
    }

#if ASMIE_ARCH_ARM_CORTEX_M
    if (fmt == ASMIE_FMT_ASMIE) {
        return asmie_load_native(model_out, io, &local_opts);
    }
    return (fmt == ASMIE_FMT_AUTO) ? ASMIE_ERR_FORMAT : ASMIE_ERR_UNSUPPORTED;
#else
    if (local_opts.verify_sha256 != 0U) {
        if (fmt_has_non_zero_sha256(local_opts.expected_sha256)) {
            uint8_t actual_sha[32];
            asmie_status_t hst = asmie_io_sha256(io, 0U, io->size, actual_sha);
            if (hst != ASMIE_OK) {
                return hst;
            }
            if (!asmie_ct_memeq(actual_sha, local_opts.expected_sha256, 32U)) {
                return ASMIE_ERR_CORRUPT;
            }
            /* Pinned full-file SHA-256 verified; clear before delegating so we don't re-hash */
            local_opts.verify_sha256 = 0U;
            fmt_memset(local_opts.expected_sha256, 0U, 32U);
        } else if (fmt != ASMIE_FMT_ASMIE) {
            /* Embedded-only SHA-256 verification requested on a format without embedded digest */
            return ASMIE_ERR_CORRUPT;
        }
    }

    switch (fmt) {
        case ASMIE_FMT_ASMIE:
            return asmie_load_native(model_out, io, &local_opts);
        case ASMIE_FMT_GGUF:
            return asmie_load_gguf(model_out, io, &local_opts);
        case ASMIE_FMT_SAFETENSORS:
            return asmie_load_safetensors(model_out, io, &local_opts);
        case ASMIE_FMT_ONNX:
            return asmie_load_onnx(model_out, io, &local_opts);
        case ASMIE_FMT_LLAMA2C:
            return asmie_load_llama2c(model_out, io, &local_opts);
        default:
            return ASMIE_ERR_FORMAT;
    }
#endif
}

#if !ASMIE_FREESTANDING
static int fmt_file_exists(const char *path) {
    FILE *fp;
    if (!path || path[0] == '\0') {
        return 0;
    }
    fp = fopen(path, "rb");
    if (!fp) {
        return 0;
    }
    fclose(fp);
    return 1;
}

int fmt_join_dir_path(const char *base_file_path, const char *filename,
                      char *out, size_t out_cap) {
    size_t blen, flen, slash_pos, i;
    int has_slash = 0;
    if (!base_file_path || !filename || !out || out_cap == 0U) {
        return 0;
    }
    blen = fmt_strlen(base_file_path);
    flen = fmt_strlen(filename);
    slash_pos = 0U;
    for (i = 0U; i < blen; ++i) {
        if (base_file_path[i] == '/' || base_file_path[i] == '\\') {
            slash_pos = i;
            has_slash = 1;
        }
    }
    if (has_slash) {
        size_t dir_len = slash_pos + 1U;
        if (dir_len + flen + 1U > out_cap) {
            return 0;
        }
        fmt_memcpy(out, base_file_path, dir_len);
        fmt_memcpy(out + dir_len, filename, flen + 1U);
    } else {
        if (flen + 1U > out_cap) {
            return 0;
        }
        fmt_memcpy(out, filename, flen + 1U);
    }
    return 1;
}

asmie_status_t asmie_model_load_file(asmie_model_t *model_out,
                                     const char *path,
                                     const asmie_load_options_t *opts) {
    asmie_load_options_t local_opts;
    asmie_io_t io;
    asmie_status_t st;
    char auto_cfg[1024];
    char auto_tok[1024];

    if (!model_out || !path || path[0] == '\0') {
        return ASMIE_ERR_INVALID_ARG;
    }
    local_opts = opts ? *opts : asmie_load_default_options();
    fmt_memset(&io, 0U, sizeof(io));

    if (local_opts.use_mmap) {
        st = asmie_io_open_mmap(&io, path);
        if (st != ASMIE_OK) {
            st = asmie_io_open_file(&io, path);
        }
    } else {
        st = asmie_io_open_file(&io, path);
    }
    if (st != ASMIE_OK) {
        return st;
    }

    /* Auto-discover companion config.json / tokenizer.json / tokenizer.bin in same directory */
    if (local_opts.config_json_path == NULL) {
        if (fmt_join_dir_path(path, "config.json", auto_cfg, sizeof(auto_cfg)) &&
            fmt_file_exists(auto_cfg)) {
            local_opts.config_json_path = auto_cfg;
        }
    }
    if (local_opts.tokenizer_path == NULL) {
        if (fmt_join_dir_path(path, "tokenizer.json", auto_tok, sizeof(auto_tok)) &&
            fmt_file_exists(auto_tok)) {
            local_opts.tokenizer_path = auto_tok;
        } else if (fmt_join_dir_path(path, "tokenizer.bin", auto_tok, sizeof(auto_tok)) &&
                   fmt_file_exists(auto_tok)) {
            local_opts.tokenizer_path = auto_tok;
        }
    }

    st = asmie_model_load_io(model_out, &io, &local_opts);
    if (st != ASMIE_OK) {
        asmie_io_close(&io);
        return st;
    }
    model_out->owns_io = 1U;
    return ASMIE_OK;
}
#endif /* !ASMIE_FREESTANDING */

/* ============================================================================
 * 6. Architecture Defaults & Universal Canonical Tensor-Name Mapper (Hosted)
 * ============================================================================ */

#if !ASMIE_FREESTANDING
asmie_arch_type_t fmt_arch_from_name(const char *name) {
    if (!name || name[0] == '\0') {
        return ASMIE_ARCH_UNKNOWN;
    }
    if (fmt_strcasecmp(name, "llama") == 0 ||
        fmt_strcasecmp(name, "mistral") == 0 ||
        fmt_strcasecmp(name, "smollm") == 0 ||
        fmt_strcasecmp(name, "tinyllama") == 0) {
        return ASMIE_ARCH_LLAMA;
    }
    if (fmt_strcasecmp(name, "qwen3") == 0 ||
        fmt_strcasecmp(name, "qwen3moe") == 0 ||
        fmt_strcasecmp(name, "qwen3_moe") == 0 ||
        fmt_strcasecmp(name, "qwen3next") == 0 ||
        fmt_strcasecmp(name, "qwen3_next") == 0 ||
        fmt_strcasecmp(name, "qwen3-next") == 0) {
        return ASMIE_ARCH_QWEN3_NEXT;
    }
    if (fmt_strcasecmp(name, "llama4") == 0 ||
        fmt_strcasecmp(name, "llama-4") == 0 ||
        fmt_strcasecmp(name, "llama4_scout") == 0 ||
        fmt_strcasecmp(name, "llama4_maverick") == 0) {
        return ASMIE_ARCH_LLAMA4;
    }
    if (fmt_strcasecmp(name, "gemma3") == 0 ||
        fmt_strcasecmp(name, "gemma-3") == 0) {
        return ASMIE_ARCH_GEMMA3;
    }
    if (fmt_strcasecmp(name, "qwen2") == 0 ||
        fmt_strcasecmp(name, "qwen") == 0 ||
        fmt_strcasecmp(name, "qwen2_moe") == 0) {
        return ASMIE_ARCH_QWEN2;
    }
    if (fmt_strcasecmp(name, "gemma") == 0 ||
        fmt_strcasecmp(name, "gemma2") == 0) {
        return ASMIE_ARCH_GEMMA;
    }
    if (fmt_strcasecmp(name, "phi2") == 0 ||
        fmt_strcasecmp(name, "phi3") == 0 ||
        fmt_strcasecmp(name, "phi") == 0) {
        return ASMIE_ARCH_PHI3;
    }
    if (fmt_strcasecmp(name, "gpt2") == 0) {
        return ASMIE_ARCH_GPT2;
    }
    if (fmt_strcasecmp(name, "bitnet") == 0 ||
        fmt_strcasecmp(name, "bitnet-b1.58") == 0) {
        return ASMIE_ARCH_BITNET;
    }
    if (fmt_strcasecmp(name, "deepseek2") == 0 ||
        fmt_strcasecmp(name, "deepseek_v2") == 0 ||
        fmt_strcasecmp(name, "deepseek_v3") == 0) {
        return ASMIE_ARCH_DEEPSEEK_MLA;
    }
    if (fmt_strcasecmp(name, "mixtral") == 0 ||
        fmt_strcasecmp(name, "gpt_oss") == 0 ||
        fmt_strcasecmp(name, "gpt-oss") == 0 ||
        fmt_strcasecmp(name, "gptoss") == 0) {
        return ASMIE_ARCH_MIXTRAL_MOE;
    }
    if (fmt_strcasecmp(name, "mamba") == 0 ||
        fmt_strcasecmp(name, "mamba2") == 0) {
        return ASMIE_ARCH_MAMBA;
    }
    if (fmt_strcasecmp(name, "rwkv") == 0 ||
        fmt_strcasecmp(name, "rwkv6") == 0) {
        return ASMIE_ARCH_RWKV;
    }
    return ASMIE_ARCH_LLAMA;
}

void fmt_apply_arch_defaults(asmie_model_config_t *cfg, asmie_arch_type_t arch) {
    cfg->arch = arch;
    switch (arch) {
        case ASMIE_ARCH_QWEN2:
            cfg->norm_type = ASMIE_NORM_RMS;
            cfg->act_type = ASMIE_ACT_SWIGLU;
            cfg->rope_mode = ASMIE_ROPE_NEOX;
            cfg->flags |= ASMIE_MODEL_FLAG_HAS_QKV_BIAS;
            break;
        case ASMIE_ARCH_QWEN3_NEXT:
            cfg->norm_type = ASMIE_NORM_RMS;
            cfg->act_type = ASMIE_ACT_SWIGLU;
            cfg->rope_mode = ASMIE_ROPE_NEOX;
            break;
        case ASMIE_ARCH_LLAMA4:
            cfg->norm_type = ASMIE_NORM_RMS;
            cfg->act_type = ASMIE_ACT_SWIGLU;
            cfg->rope_mode = ASMIE_ROPE_LLAMA;
            break;
        case ASMIE_ARCH_GEMMA:
        case ASMIE_ARCH_GEMMA3:
            cfg->norm_type = ASMIE_NORM_RMS_GEMMA;
            cfg->act_type = ASMIE_ACT_GEGLU;
            cfg->rope_mode = ASMIE_ROPE_NEOX;
            cfg->flags |= ASMIE_MODEL_FLAG_TIE_EMBEDDINGS | ASMIE_MODEL_FLAG_SCALE_EMB;
            break;
        case ASMIE_ARCH_PHI3:
            cfg->norm_type = ASMIE_NORM_RMS;
            cfg->act_type = ASMIE_ACT_SWIGLU;
            cfg->rope_mode = ASMIE_ROPE_NEOX;
            break;
        case ASMIE_ARCH_GPT2:
            cfg->norm_type = ASMIE_NORM_LAYER;
            cfg->act_type = ASMIE_ACT_GELU;
            cfg->rope_mode = ASMIE_ROPE_NONE;
            cfg->flags |= ASMIE_MODEL_FLAG_HAS_POS_EMB | ASMIE_MODEL_FLAG_HAS_QKV_BIAS |
                          ASMIE_MODEL_FLAG_HAS_FFN_BIAS | ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
            break;
        case ASMIE_ARCH_BITNET:
            cfg->norm_type = ASMIE_NORM_SUBLN;
            cfg->act_type = ASMIE_ACT_RELU2;
            cfg->rope_mode = ASMIE_ROPE_LLAMA;
            break;
        case ASMIE_ARCH_DEEPSEEK_MLA:
            cfg->norm_type = ASMIE_NORM_RMS;
            cfg->act_type = ASMIE_ACT_SWIGLU;
            cfg->rope_mode = ASMIE_ROPE_LLAMA;
            break;
        case ASMIE_ARCH_MIXTRAL_MOE:
            cfg->norm_type = ASMIE_NORM_RMS;
            cfg->act_type = ASMIE_ACT_SWIGLU;
            cfg->rope_mode = ASMIE_ROPE_LLAMA;
            break;
        case ASMIE_ARCH_MAMBA:
            cfg->norm_type = ASMIE_NORM_RMS;
            cfg->act_type = ASMIE_ACT_SILU;
            cfg->rope_mode = ASMIE_ROPE_NONE;
            break;
        case ASMIE_ARCH_RWKV:
            cfg->norm_type = ASMIE_NORM_LAYER;
            cfg->act_type = ASMIE_ACT_RELU2;
            cfg->rope_mode = ASMIE_ROPE_NONE;
            break;
        case ASMIE_ARCH_LLAMA:
        default:
            cfg->norm_type = ASMIE_NORM_RMS;
            cfg->act_type = ASMIE_ACT_SWIGLU;
            cfg->rope_mode = ASMIE_ROPE_LLAMA;
            break;
    }
}

static int fmt_parse_u16_prefix(const char *s, uint16_t *val_out, const char **rest_out) {
    uint32_t v = 0U;
    size_t digits = 0U;
    while (s[digits] >= '0' && s[digits] <= '9') {
        v = v * 10U + (uint32_t)(s[digits] - '0');
        if (v > 65534U) {
            return 0;
        }
        ++digits;
    }
    if (digits == 0U) {
        return 0;
    }
    *val_out = (uint16_t)v;
    *rest_out = s + digits;
    return 1;
}

static const char *fmt_extract_layer_prefix(const char *name, uint16_t *layer_out) {
    static const char *const prefixes[] = {
        "blk.",
        "model.layers.",
        "layers.",
        "transformer.h.",
        "h.",
        "backbone.layers.",
        "rwkv.blocks.",
        "blocks.",
        "layer.",
        "layer_"
    };
    size_t i;
    const char *s = name;

    /* Strip leading '/' common in some ONNX exports */
    if (s[0] == '/') {
        ++s;
    }

    for (i = 0U; i < sizeof(prefixes) / sizeof(prefixes[0]); ++i) {
        if (fmt_str_has_prefix(s, prefixes[i])) {
            const char *num_start = s + fmt_strlen(prefixes[i]);
            const char *after_num = NULL;
            uint16_t layer_idx = 0U;
            if (fmt_parse_u16_prefix(num_start, &layer_idx, &after_num) &&
                (after_num[0] == '.' || after_num[0] == '_')) {
                *layer_out = layer_idx;
                return after_num + 1;
            }
        }
    }
    return NULL;
}

asmie_tensor_role_t fmt_map_tensor_name_to_role(const char *name,
                                                uint16_t *layer_out,
                                                uint16_t *expert_out,
                                                int *is_shared_expert_out) {
    uint16_t layer = ASMIE_LAYER_NONE;
    uint16_t expert = ASMIE_EXPERT_NONE;
    int shared_exp = 0;
    const char *sub;
    const char *s;

    if (layer_out) *layer_out = ASMIE_LAYER_NONE;
    if (expert_out) *expert_out = ASMIE_EXPERT_NONE;
    if (is_shared_expert_out) *is_shared_expert_out = 0;
    if (!name || name[0] == '\0') {
        return ASMIE_ROLE_UNKNOWN;
    }

    s = (name[0] == '/') ? (name + 1) : name;

    /* ---- 1. Global tensors ---- */
    if (fmt_strcmp(s, "token_embd.weight") == 0 ||
        fmt_strcmp(s, "model.embed_tokens.weight") == 0 ||
        fmt_strcmp(s, "embed_tokens.weight") == 0 ||
        fmt_strcmp(s, "tok_embeddings.weight") == 0 ||
        fmt_strcmp(s, "transformer.wte.weight") == 0 ||
        fmt_strcmp(s, "wte.weight") == 0 ||
        fmt_strcmp(s, "backbone.embeddings.weight") == 0 ||
        fmt_strcmp(s, "tok_emb") == 0) {
        return ASMIE_ROLE_TOK_EMB;
    }
    if (fmt_strcmp(s, "position_embd.weight") == 0 ||
        fmt_strcmp(s, "transformer.wpe.weight") == 0 ||
        fmt_strcmp(s, "wpe.weight") == 0 ||
        fmt_strcmp(s, "model.embed_positions.weight") == 0 ||
        fmt_strcmp(s, "pos_emb") == 0) {
        return ASMIE_ROLE_POS_EMB;
    }
    if (fmt_strcmp(s, "output_norm.weight") == 0 ||
        fmt_strcmp(s, "model.norm.weight") == 0 ||
        fmt_strcmp(s, "norm.weight") == 0 ||
        fmt_strcmp(s, "transformer.ln_f.weight") == 0 ||
        fmt_strcmp(s, "ln_f.weight") == 0 ||
        fmt_strcmp(s, "backbone.norm_f.weight") == 0 ||
        fmt_strcmp(s, "out_norm_w") == 0) {
        return ASMIE_ROLE_OUT_NORM_W;
    }
    if (fmt_strcmp(s, "output_norm.bias") == 0 ||
        fmt_strcmp(s, "model.norm.bias") == 0 ||
        fmt_strcmp(s, "transformer.ln_f.bias") == 0 ||
        fmt_strcmp(s, "ln_f.bias") == 0 ||
        fmt_strcmp(s, "out_norm_b") == 0) {
        return ASMIE_ROLE_OUT_NORM_B;
    }
    if (fmt_strcmp(s, "output.weight") == 0 ||
        fmt_strcmp(s, "lm_head.weight") == 0 ||
        fmt_strcmp(s, "head.weight") == 0 ||
        fmt_strcmp(s, "lm_head") == 0) {
        return ASMIE_ROLE_LM_HEAD;
    }

    /* ---- 2. Per-layer tensors ---- */
    sub = fmt_extract_layer_prefix(s, &layer);
    if (!sub) {
        return ASMIE_ROLE_UNKNOWN;
    }
    if (layer_out) *layer_out = layer;

    /* Attention & Pre-Norm */
    if (fmt_strcmp(sub, "attn_norm.weight") == 0 ||
        fmt_strcmp(sub, "input_layernorm.weight") == 0 ||
        fmt_strcmp(sub, "attention_norm.weight") == 0 ||
        fmt_strcmp(sub, "ln_1.weight") == 0 ||
        fmt_strcmp(sub, "norm.weight") == 0) {
        return ASMIE_ROLE_ATTN_NORM_W;
    }
    if (fmt_strcmp(sub, "attn_norm.bias") == 0 ||
        fmt_strcmp(sub, "input_layernorm.bias") == 0 ||
        fmt_strcmp(sub, "ln_1.bias") == 0) {
        return ASMIE_ROLE_ATTN_NORM_B;
    }
    if (fmt_strcmp(sub, "attn_sub_norm.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.inner_attn_ln.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.attn_sub_norm.weight") == 0) {
        return ASMIE_ROLE_ATTN_SUB_NORM_W;
    }
    if (fmt_strcmp(sub, "attn_q.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.q_proj.weight") == 0 ||
        fmt_strcmp(sub, "attention.wq.weight") == 0) {
        return ASMIE_ROLE_ATTN_WQ;
    }
    if (fmt_strcmp(sub, "attn_k.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.k_proj.weight") == 0 ||
        fmt_strcmp(sub, "attention.wk.weight") == 0) {
        return ASMIE_ROLE_ATTN_WK;
    }
    if (fmt_strcmp(sub, "attn_v.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.v_proj.weight") == 0 ||
        fmt_strcmp(sub, "attention.wv.weight") == 0) {
        return ASMIE_ROLE_ATTN_WV;
    }
    if (fmt_strcmp(sub, "attn_output.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.o_proj.weight") == 0 ||
        fmt_strcmp(sub, "attention.wo.weight") == 0 ||
        fmt_strcmp(sub, "attn.c_proj.weight") == 0) {
        return ASMIE_ROLE_ATTN_WO;
    }
    if (fmt_strcmp(sub, "attn_q.bias") == 0 ||
        fmt_strcmp(sub, "self_attn.q_proj.bias") == 0) {
        return ASMIE_ROLE_ATTN_BQ;
    }
    if (fmt_strcmp(sub, "attn_k.bias") == 0 ||
        fmt_strcmp(sub, "self_attn.k_proj.bias") == 0) {
        return ASMIE_ROLE_ATTN_BK;
    }
    if (fmt_strcmp(sub, "attn_v.bias") == 0 ||
        fmt_strcmp(sub, "self_attn.v_proj.bias") == 0) {
        return ASMIE_ROLE_ATTN_BV;
    }
    if (fmt_strcmp(sub, "attn_output.bias") == 0 ||
        fmt_strcmp(sub, "self_attn.o_proj.bias") == 0 ||
        fmt_strcmp(sub, "attn.c_proj.bias") == 0) {
        return ASMIE_ROLE_ATTN_BO;
    }
    if (fmt_strcmp(sub, "attn_qkv.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.qkv_proj.weight") == 0 ||
        fmt_strcmp(sub, "attn.c_attn.weight") == 0) {
        return ASMIE_ROLE_ATTN_WQKV;
    }
    if (fmt_strcmp(sub, "attn_qkv.bias") == 0 ||
        fmt_strcmp(sub, "self_attn.qkv_proj.bias") == 0 ||
        fmt_strcmp(sub, "attn.c_attn.bias") == 0) {
        return ASMIE_ROLE_ATTN_BQKV;
    }

    /* DeepSeek MLA */
    if (fmt_strcmp(sub, "attn_q_a.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.q_a_proj.weight") == 0) {
        return ASMIE_ROLE_MLA_WQ_A;
    }
    if (fmt_strcmp(sub, "attn_q_a_norm.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.q_a_layernorm.weight") == 0) {
        return ASMIE_ROLE_MLA_Q_A_NORM;
    }
    if (fmt_strcmp(sub, "attn_q_b.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.q_b_proj.weight") == 0) {
        return ASMIE_ROLE_MLA_WQ_B;
    }
    if (fmt_strcmp(sub, "attn_kv_a_mqa.weight") == 0 ||
        fmt_strcmp(sub, "attn_kv_a.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.kv_a_proj_with_mqa.weight") == 0) {
        return ASMIE_ROLE_MLA_WKV_A;
    }
    if (fmt_strcmp(sub, "attn_kv_a_norm.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.kv_a_layernorm.weight") == 0) {
        return ASMIE_ROLE_MLA_KV_A_NORM;
    }
    if (fmt_strcmp(sub, "attn_kv_b.weight") == 0 ||
        fmt_strcmp(sub, "self_attn.kv_b_proj.weight") == 0) {
        return ASMIE_ROLE_MLA_WKV_B;
    }

    /* FFN Norms */
    if (fmt_strcmp(sub, "ffn_norm.weight") == 0 ||
        fmt_strcmp(sub, "post_attention_layernorm.weight") == 0 ||
        fmt_strcmp(sub, "pre_feedforward_layernorm.weight") == 0 ||
        fmt_strcmp(sub, "ln_2.weight") == 0) {
        return ASMIE_ROLE_FFN_NORM_W;
    }
    if (fmt_strcmp(sub, "ffn_norm.bias") == 0 ||
        fmt_strcmp(sub, "post_attention_layernorm.bias") == 0 ||
        fmt_strcmp(sub, "ln_2.bias") == 0) {
        return ASMIE_ROLE_FFN_NORM_B;
    }
    if (fmt_strcmp(sub, "ffn_sub_norm.weight") == 0 ||
        fmt_strcmp(sub, "mlp.ffn_sub_norm.weight") == 0 ||
        fmt_strcmp(sub, "mlp.sub_norm.weight") == 0) {
        return ASMIE_ROLE_FFN_SUB_NORM_W;
    }

    /* Dense FFN */
    if (fmt_strcmp(sub, "ffn_gate.weight") == 0 ||
        fmt_strcmp(sub, "mlp.gate_proj.weight") == 0 ||
        fmt_strcmp(sub, "feed_forward.w1.weight") == 0) {
        return ASMIE_ROLE_FFN_W_GATE;
    }
    if (fmt_strcmp(sub, "ffn_up.weight") == 0 ||
        fmt_strcmp(sub, "mlp.up_proj.weight") == 0 ||
        fmt_strcmp(sub, "feed_forward.w3.weight") == 0 ||
        fmt_strcmp(sub, "mlp.c_fc.weight") == 0) {
        return ASMIE_ROLE_FFN_W_UP;
    }
    if (fmt_strcmp(sub, "ffn_down.weight") == 0 ||
        fmt_strcmp(sub, "mlp.down_proj.weight") == 0 ||
        fmt_strcmp(sub, "feed_forward.w2.weight") == 0 ||
        fmt_strcmp(sub, "mlp.c_proj.weight") == 0) {
        return ASMIE_ROLE_FFN_W_DOWN;
    }
    if (fmt_strcmp(sub, "ffn_gate.bias") == 0 ||
        fmt_strcmp(sub, "mlp.gate_proj.bias") == 0) {
        return ASMIE_ROLE_FFN_B_GATE;
    }
    if (fmt_strcmp(sub, "ffn_up.bias") == 0 ||
        fmt_strcmp(sub, "mlp.up_proj.bias") == 0 ||
        fmt_strcmp(sub, "mlp.c_fc.bias") == 0) {
        return ASMIE_ROLE_FFN_B_UP;
    }
    if (fmt_strcmp(sub, "ffn_down.bias") == 0 ||
        fmt_strcmp(sub, "mlp.down_proj.bias") == 0 ||
        fmt_strcmp(sub, "mlp.c_proj.bias") == 0) {
        return ASMIE_ROLE_FFN_B_DOWN;
    }

    /* Sparse MoE Router */
    if (fmt_strcmp(sub, "ffn_gate_inp.weight") == 0 ||
        fmt_strcmp(sub, "block_sparse_moe.gate.weight") == 0 ||
        fmt_strcmp(sub, "mlp.gate.weight") == 0) {
        return ASMIE_ROLE_MOE_ROUTER_W;
    }

    /* Sparse MoE Shared Experts */
    if (fmt_strcmp(sub, "ffn_gate_shexp.weight") == 0 ||
        fmt_strcmp(sub, "mlp.shared_experts.gate_proj.weight") == 0) {
        shared_exp = 1;
        expert = 0U;
        if (expert_out) *expert_out = expert;
        if (is_shared_expert_out) *is_shared_expert_out = shared_exp;
        return ASMIE_ROLE_MOE_EXP_GATE;
    }
    if (fmt_strcmp(sub, "ffn_up_shexp.weight") == 0 ||
        fmt_strcmp(sub, "mlp.shared_experts.up_proj.weight") == 0) {
        shared_exp = 1;
        expert = 0U;
        if (expert_out) *expert_out = expert;
        if (is_shared_expert_out) *is_shared_expert_out = shared_exp;
        return ASMIE_ROLE_MOE_EXP_UP;
    }
    if (fmt_strcmp(sub, "ffn_down_shexp.weight") == 0 ||
        fmt_strcmp(sub, "mlp.shared_experts.down_proj.weight") == 0) {
        shared_exp = 1;
        expert = 0U;
        if (expert_out) *expert_out = expert;
        if (is_shared_expert_out) *is_shared_expert_out = shared_exp;
        return ASMIE_ROLE_MOE_EXP_DOWN;
    }

    /* Sparse MoE Stacked 3D Expert Tensors (GGUF ffn_*_exps.weight -> expert_idx = NONE) */
    if (fmt_strcmp(sub, "ffn_gate_exps.weight") == 0) return ASMIE_ROLE_MOE_EXP_GATE;
    if (fmt_strcmp(sub, "ffn_up_exps.weight") == 0)   return ASMIE_ROLE_MOE_EXP_UP;
    if (fmt_strcmp(sub, "ffn_down_exps.weight") == 0) return ASMIE_ROLE_MOE_EXP_DOWN;

    /* Sparse MoE Per-Expert Indexed Tensors */
    {
        const char *after = NULL;
        if (fmt_str_has_prefix(sub, "ffn_gate.") &&
            fmt_parse_u16_prefix(sub + 9, &expert, &after) &&
            fmt_strcmp(after, ".weight") == 0) {
            if (expert_out) *expert_out = expert;
            return ASMIE_ROLE_MOE_EXP_GATE;
        }
        if (fmt_str_has_prefix(sub, "ffn_up.") &&
            fmt_parse_u16_prefix(sub + 7, &expert, &after) &&
            fmt_strcmp(after, ".weight") == 0) {
            if (expert_out) *expert_out = expert;
            return ASMIE_ROLE_MOE_EXP_UP;
        }
        if (fmt_str_has_prefix(sub, "ffn_down.") &&
            fmt_parse_u16_prefix(sub + 9, &expert, &after) &&
            fmt_strcmp(after, ".weight") == 0) {
            if (expert_out) *expert_out = expert;
            return ASMIE_ROLE_MOE_EXP_DOWN;
        }
        if (fmt_str_has_prefix(sub, "block_sparse_moe.experts.") ||
            fmt_str_has_prefix(sub, "mlp.experts.")) {
            const char *p = fmt_str_has_prefix(sub, "mlp.experts.")
                                ? (sub + 12)
                                : (sub + 25);
            if (fmt_parse_u16_prefix(p, &expert, &after) && after[0] == '.') {
                ++after;
                if (expert_out) *expert_out = expert;
                if (fmt_strcmp(after, "w1.weight") == 0 ||
                    fmt_strcmp(after, "gate_proj.weight") == 0) {
                    return ASMIE_ROLE_MOE_EXP_GATE;
                }
                if (fmt_strcmp(after, "w3.weight") == 0 ||
                    fmt_strcmp(after, "up_proj.weight") == 0) {
                    return ASMIE_ROLE_MOE_EXP_UP;
                }
                if (fmt_strcmp(after, "w2.weight") == 0 ||
                    fmt_strcmp(after, "down_proj.weight") == 0) {
                    return ASMIE_ROLE_MOE_EXP_DOWN;
                }
            }
        }
    }

    /* SSM (Mamba / RWKV) */
    if (fmt_strcmp(sub, "ssm_in.weight") == 0 ||
        fmt_strcmp(sub, "mixer.in_proj.weight") == 0) {
        return ASMIE_ROLE_SSM_IN_PROJ;
    }
    if (fmt_strcmp(sub, "ssm_conv1d.weight") == 0 ||
        fmt_strcmp(sub, "mixer.conv1d.weight") == 0) {
        return ASMIE_ROLE_SSM_CONV1D_W;
    }
    if (fmt_strcmp(sub, "ssm_conv1d.bias") == 0 ||
        fmt_strcmp(sub, "mixer.conv1d.bias") == 0) {
        return ASMIE_ROLE_SSM_CONV1D_B;
    }
    if (fmt_strcmp(sub, "ssm_x.weight") == 0 ||
        fmt_strcmp(sub, "mixer.x_proj.weight") == 0) {
        return ASMIE_ROLE_SSM_X_PROJ;
    }
    if (fmt_strcmp(sub, "ssm_dt.weight") == 0 ||
        fmt_strcmp(sub, "mixer.dt_proj.weight") == 0) {
        return ASMIE_ROLE_SSM_DT_PROJ_W;
    }
    if (fmt_strcmp(sub, "ssm_dt.bias") == 0 ||
        fmt_strcmp(sub, "mixer.dt_proj.bias") == 0) {
        return ASMIE_ROLE_SSM_DT_PROJ_B;
    }
    if (fmt_strcmp(sub, "ssm_a") == 0 ||
        fmt_strcmp(sub, "ssm_a.weight") == 0 ||
        fmt_strcmp(sub, "mixer.A_log") == 0) {
        return ASMIE_ROLE_SSM_A_LOG;
    }
    if (fmt_strcmp(sub, "ssm_d") == 0 ||
        fmt_strcmp(sub, "ssm_d.weight") == 0 ||
        fmt_strcmp(sub, "mixer.D") == 0) {
        return ASMIE_ROLE_SSM_D_SKIP;
    }
    if (fmt_strcmp(sub, "ssm_out.weight") == 0 ||
        fmt_strcmp(sub, "mixer.out_proj.weight") == 0) {
        return ASMIE_ROLE_SSM_OUT_PROJ;
    }

    return ASMIE_ROLE_UNKNOWN;
}
#endif /* !ASMIE_FREESTANDING */

/* ============================================================================
 * 7. Bind Canonical Role Into Model & Layer Structs (Freestanding)
 * ============================================================================ */

#if !ASMIE_ARCH_ARM_CORTEX_M
static void fmt_update_layer_io_span(asmie_layer_weights_t *L, const asmie_tensor_t *t) {
    uint64_t t_start = t->io_offset;
    uint64_t t_end = t->io_offset + t->io_bytes;
    if (t->io_bytes == 0U) {
        return;
    }
    if (L->io_layer_bytes == 0U) {
        L->io_layer_offset = t_start;
        L->io_layer_bytes = t->io_bytes;
    } else {
        uint64_t cur_end = L->io_layer_offset + L->io_layer_bytes;
        uint64_t new_start = (t_start < L->io_layer_offset) ? t_start : L->io_layer_offset;
        uint64_t new_end = (t_end > cur_end) ? t_end : cur_end;
        L->io_layer_offset = new_start;
        L->io_layer_bytes = new_end - new_start;
    }
}
#endif

asmie_status_t fmt_bind_tensor_role(asmie_model_t *model,
                                    asmie_tensor_role_t role,
                                    uint16_t layer_idx,
                                    uint16_t expert_idx,
                                    int is_shared_expert,
                                    const asmie_tensor_t *tensor) {
    asmie_layer_weights_t *L;
    asmie_tensor_t *dst = NULL;

    if (!model || !tensor) {
        return ASMIE_ERR_INVALID_ARG;
    }

    switch (role) {
        case ASMIE_ROLE_TOK_EMB:    dst = &model->tok_emb;    break;
        case ASMIE_ROLE_POS_EMB:    dst = &model->pos_emb;    break;
        case ASMIE_ROLE_OUT_NORM_W: dst = &model->out_norm_w; break;
        case ASMIE_ROLE_OUT_NORM_B: dst = &model->out_norm_b; break;
        case ASMIE_ROLE_LM_HEAD:    dst = &model->lm_head;    break;
        default: break;
    }
    if (dst != NULL) {
        *dst = *tensor;
        return ASMIE_OK;
    }

    if (layer_idx == ASMIE_LAYER_NONE || !model->layers || layer_idx >= model->cfg.n_layers) {
        return ASMIE_OK; /* Ignore unknown/out-of-range auxiliary tensors cleanly */
    }
    L = &model->layers[layer_idx];
#if !ASMIE_ARCH_ARM_CORTEX_M
    fmt_update_layer_io_span(L, tensor);
#endif

    switch (role) {
        case ASMIE_ROLE_ATTN_NORM_W:     dst = &L->attn_norm_w;     break;
        case ASMIE_ROLE_ATTN_WQ:         dst = &L->wq;              break;
        case ASMIE_ROLE_ATTN_WK:         dst = &L->wk;              break;
        case ASMIE_ROLE_ATTN_WV:         dst = &L->wv;              break;
        case ASMIE_ROLE_ATTN_WO:         dst = &L->wo;              break;
        case ASMIE_ROLE_ATTN_SUB_NORM_W: dst = &L->attn_sub_norm_w; break;
        case ASMIE_ROLE_FFN_NORM_W:      dst = &L->ffn_norm_w;      break;
        case ASMIE_ROLE_FFN_SUB_NORM_W:  dst = &L->ffn_sub_norm_w;  break;
        case ASMIE_ROLE_FFN_W_GATE:      dst = &L->w_gate;          break;
        case ASMIE_ROLE_FFN_W_UP:        dst = &L->w_up;            break;
        case ASMIE_ROLE_FFN_W_DOWN:      dst = &L->w_down;          break;
#if !ASMIE_ARCH_ARM_CORTEX_M
        case ASMIE_ROLE_ATTN_NORM_B:     dst = &L->attn_norm_b;     break;
        case ASMIE_ROLE_ATTN_BQ:         dst = &L->bq;              break;
        case ASMIE_ROLE_ATTN_BK:         dst = &L->bk;              break;
        case ASMIE_ROLE_ATTN_BV:         dst = &L->bv;              break;
        case ASMIE_ROLE_ATTN_BO:         dst = &L->bo;              break;
        case ASMIE_ROLE_ATTN_WQKV:       dst = &L->wqkv;            break;
        case ASMIE_ROLE_ATTN_BQKV:       dst = &L->bqkv;            break;

        case ASMIE_ROLE_MLA_WQ_A:        dst = &L->wq_a;            break;
        case ASMIE_ROLE_MLA_Q_A_NORM:    dst = &L->q_a_norm;        break;
        case ASMIE_ROLE_MLA_WQ_B:        dst = &L->wq_b;            break;
        case ASMIE_ROLE_MLA_WKV_A:       dst = &L->wkv_a;           break;
        case ASMIE_ROLE_MLA_KV_A_NORM:   dst = &L->kv_a_norm;       break;
        case ASMIE_ROLE_MLA_WKV_B:       dst = &L->wkv_b;           break;

        case ASMIE_ROLE_FFN_NORM_B:      dst = &L->ffn_norm_b;      break;
        case ASMIE_ROLE_FFN_B_GATE:      dst = &L->b_gate;          break;
        case ASMIE_ROLE_FFN_B_UP:        dst = &L->b_up;            break;
        case ASMIE_ROLE_FFN_B_DOWN:      dst = &L->b_down;          break;
        case ASMIE_ROLE_MOE_ROUTER_W:    dst = &L->moe_router_w;    break;

        case ASMIE_ROLE_MOE_EXP_GATE:
        case ASMIE_ROLE_MOE_EXP_UP:
        case ASMIE_ROLE_MOE_EXP_DOWN:
            if (is_shared_expert) {
                if (L->shared_experts && expert_idx < model->cfg.n_shared_experts) {
                    if (role == ASMIE_ROLE_MOE_EXP_GATE)      dst = &L->shared_experts[expert_idx].w_gate;
                    else if (role == ASMIE_ROLE_MOE_EXP_UP)   dst = &L->shared_experts[expert_idx].w_up;
                    else                                      dst = &L->shared_experts[expert_idx].w_down;
                }
            } else if (expert_idx == ASMIE_EXPERT_NONE && tensor->n_dims == 3U && L->experts) {
                uint32_t e;
                uint32_t n_exp = tensor->ne[2];
                if (n_exp > model->cfg.n_experts) {
                    n_exp = model->cfg.n_experts;
                }
                for (e = 0U; e < n_exp; ++e) {
                    asmie_tensor_t slice;
                    uint32_t ne2[4];
                    uint64_t slice_bytes = (uint64_t)tensor->nb[2];
                    uint64_t slice_off = tensor->io_offset + (uint64_t)e * slice_bytes;
                    void *slice_ptr = tensor->data
                        ? (void *)((uint8_t *)tensor->data + (size_t)e * tensor->nb[2])
                        : NULL;
                    ne2[0] = tensor->ne[0];
                    ne2[1] = tensor->ne[1];
                    ne2[2] = 1U;
                    ne2[3] = 1U;
                    fmt_tensor_setup(&slice, tensor->dtype, 2U, ne2,
                                     tensor->flags | ASMIE_TENSOR_FLAG_VIEW,
                                     slice_ptr, slice_off, slice_bytes);
                    if (role == ASMIE_ROLE_MOE_EXP_GATE)      L->experts[e].w_gate = slice;
                    else if (role == ASMIE_ROLE_MOE_EXP_UP)   L->experts[e].w_up   = slice;
                    else                                      L->experts[e].w_down = slice;
                }
            } else if (L->experts && expert_idx < model->cfg.n_experts) {
                if (role == ASMIE_ROLE_MOE_EXP_GATE)      dst = &L->experts[expert_idx].w_gate;
                else if (role == ASMIE_ROLE_MOE_EXP_UP)   dst = &L->experts[expert_idx].w_up;
                else                                      dst = &L->experts[expert_idx].w_down;
            }
            break;

        case ASMIE_ROLE_SSM_IN_PROJ:     dst = &L->ssm_in_proj;     break;
        case ASMIE_ROLE_SSM_CONV1D_W:    dst = &L->ssm_conv1d_w;    break;
        case ASMIE_ROLE_SSM_CONV1D_B:    dst = &L->ssm_conv1d_b;    break;
        case ASMIE_ROLE_SSM_X_PROJ:      dst = &L->ssm_x_proj;      break;
        case ASMIE_ROLE_SSM_DT_PROJ_W:   dst = &L->ssm_dt_proj_w;   break;
        case ASMIE_ROLE_SSM_DT_PROJ_B:   dst = &L->ssm_dt_proj_b;   break;
        case ASMIE_ROLE_SSM_A_LOG:       dst = &L->ssm_a_log;       break;
        case ASMIE_ROLE_SSM_D_SKIP:      dst = &L->ssm_d_skip;      break;
        case ASMIE_ROLE_SSM_OUT_PROJ:    dst = &L->ssm_out_proj;    break;
#endif
        default:
            ASMIE_UNUSED(expert_idx);
            ASMIE_UNUSED(is_shared_expert);
            break;
    }
    if (dst != NULL) {
        *dst = *tensor;
    }
    return ASMIE_OK;
}

/* ============================================================================
 * 8. Post-Load Hyperparameter Inference & Finalization (Freestanding)
 * ============================================================================ */

void fmt_finalize_model_config(asmie_model_t *model) {
    asmie_model_config_t *c = &model->cfg;

#if ASMIE_ARCH_ARM_CORTEX_M
    if (c->n_kv_heads == 0U) c->n_kv_heads = c->n_heads;
    if (c->head_dim == 0U && c->n_heads > 0U) c->head_dim = c->hidden_size / c->n_heads;
    if (c->v_head_dim == 0U) c->v_head_dim = c->head_dim;
    if (c->rope_dim == 0U) c->rope_dim = c->head_dim;
    if (!fmt_f32_is_pos_finite(c->rope_freq_base))  c->rope_freq_base  = 10000.0f;
    if (!fmt_f32_is_pos_finite(c->rope_freq_scale)) c->rope_freq_scale = 1.0f;
    if (!fmt_f32_is_pos_finite(c->norm_eps))        c->norm_eps        = 1e-5f;
    if (!asmie_tensor_is_valid(&model->lm_head) && asmie_tensor_is_valid(&model->tok_emb)) {
        model->lm_head = model->tok_emb;
        model->lm_head.flags |= ASMIE_TENSOR_FLAG_VIEW;
        c->flags |= ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
    }
#else
    uint32_t l;

    if (asmie_tensor_is_valid(&model->tok_emb) && model->tok_emb.n_dims >= 2U) {
        if (c->hidden_size == 0U) c->hidden_size = model->tok_emb.ne[0];
        if (c->vocab_size == 0U)  c->vocab_size  = model->tok_emb.ne[1];
    }

    if (model->layers && c->n_layers > 0U) {
        const asmie_layer_weights_t *L0 = &model->layers[0];
        if (c->hidden_size == 0U && asmie_tensor_is_valid(&L0->attn_norm_w)) {
            c->hidden_size = L0->attn_norm_w.ne[0];
        }
        if (c->intermediate_size == 0U) {
            if (asmie_tensor_is_valid(&L0->w_gate)) {
                c->intermediate_size = L0->w_gate.ne[1];
            } else if (asmie_tensor_is_valid(&L0->w_up)) {
                c->intermediate_size = L0->w_up.ne[1];
            }
        }
        if (c->weight_dtype == ASMIE_DTYPE_F32) {
            if (asmie_tensor_is_valid(&L0->wq)) {
                c->weight_dtype = L0->wq.dtype;
            } else if (asmie_tensor_is_valid(&L0->wqkv)) {
                c->weight_dtype = L0->wqkv.dtype;
            } else if (asmie_tensor_is_valid(&L0->w_gate)) {
                c->weight_dtype = L0->w_gate.dtype;
            } else if (asmie_tensor_is_valid(&L0->ssm_in_proj)) {
                c->weight_dtype = L0->ssm_in_proj.dtype;
            } else if (asmie_tensor_is_valid(&L0->dn_a_proj)) {
                c->weight_dtype = L0->dn_a_proj.dtype;
            }
        }
        if (c->n_heads > 0U && c->head_dim == 0U && c->hidden_size > 0U) {
            if (asmie_tensor_is_valid(&L0->wq) && L0->wq.ne[1] >= c->n_heads) {
                c->head_dim = L0->wq.ne[1] / c->n_heads;
            } else {
                c->head_dim = c->hidden_size / c->n_heads;
            }
        }
        if (c->n_kv_heads == 0U && c->head_dim > 0U && asmie_tensor_is_valid(&L0->wk)) {
            c->n_kv_heads = L0->wk.ne[1] / c->head_dim;
        }
    }

    if (c->arch == ASMIE_ARCH_UNKNOWN) c->arch = ASMIE_ARCH_LLAMA;
    if (c->n_heads == 0U && c->hidden_size > 0U) {
        c->n_heads = (c->hidden_size >= 64U) ? (c->hidden_size / 64U) : 1U;
        if (c->n_heads == 0U) c->n_heads = 1U;
    }
    if (c->n_kv_heads == 0U) c->n_kv_heads = c->n_heads;
    if (c->head_dim == 0U && c->n_heads > 0U) c->head_dim = c->hidden_size / c->n_heads;
    if (c->v_head_dim == 0U) c->v_head_dim = c->head_dim;
    if (c->rope_dim == 0U) c->rope_dim = c->head_dim;
    if (!(c->rope_freq_base > 0.0f) || !fmt_f32_is_finite(c->rope_freq_base)) c->rope_freq_base = 10000.0f;
    if (!(c->rope_freq_scale > 0.0f) || !fmt_f32_is_finite(c->rope_freq_scale)) c->rope_freq_scale = 1.0f;
    if (!(c->norm_eps > 0.0f) || !fmt_f32_is_finite(c->norm_eps)) c->norm_eps = 1e-5f;
    if (!(c->attn_logit_softcap >= 0.0f) || !fmt_f32_is_finite(c->attn_logit_softcap)) c->attn_logit_softcap = 0.0f;
    if (!(c->final_logit_softcap >= 0.0f) || !fmt_f32_is_finite(c->final_logit_softcap)) c->final_logit_softcap = 0.0f;
    if (c->max_seq_len == 0U) c->max_seq_len = 2048U;
    if (c->n_experts > 0U && c->n_experts_used == 0U) c->n_experts_used = 2U;
    if (c->n_experts > 0U && c->moe_layer_freq == 0U) c->moe_layer_freq = 1U;

    /* Tie lm_head to tok_emb if explicitly tied or lm_head absent */
    if (!asmie_tensor_is_valid(&model->lm_head) && asmie_tensor_is_valid(&model->tok_emb)) {
        model->lm_head = model->tok_emb;
        model->lm_head.flags |= ASMIE_TENSOR_FLAG_VIEW;
        c->flags |= ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
    }
    if (asmie_tensor_is_valid(&model->pos_emb)) {
        c->flags |= ASMIE_MODEL_FLAG_HAS_POS_EMB;
    }

    /* Classify each layer type & frontier flags */
    for (l = 0U; l < c->n_layers && model->layers != NULL; ++l) {
        asmie_layer_weights_t *L = &model->layers[l];
        if (asmie_tensor_is_valid(&L->bq) || asmie_tensor_is_valid(&L->bqkv)) {
            c->flags |= ASMIE_MODEL_FLAG_HAS_QKV_BIAS;
        }
        if (asmie_tensor_is_valid(&L->b_up) || asmie_tensor_is_valid(&L->b_down)) {
            c->flags |= ASMIE_MODEL_FLAG_HAS_FFN_BIAS;
        }
        if (asmie_tensor_is_valid(&L->q_norm_w) || asmie_tensor_is_valid(&L->k_norm_w)) {
            L->layer_flags |= ASMIE_LAYER_FLAG_QK_NORM;
        }
        if (asmie_tensor_is_valid(&L->wo_gate)) {
            L->layer_flags |= ASMIE_LAYER_FLAG_ATTN_OUT_GATE;
        }
        if (c->arch == ASMIE_ARCH_GEMMA3 && c->sliding_window > 0U &&
            L->layer_sliding_window == 0U && ((l + 1U) % 6U) != 0U) {
            L->layer_flags |= ASMIE_LAYER_FLAG_SLIDING_WINDOW;
            L->layer_sliding_window = c->sliding_window;
        }
        if (c->arch == ASMIE_ARCH_LLAMA4 && ((l + 1U) % 4U) == 0U) {
            L->layer_flags |= ASMIE_LAYER_FLAG_NOPE;
        }
        if (asmie_tensor_is_valid(&L->dn_a_proj) || asmie_tensor_is_valid(&L->dn_b_proj) ||
            asmie_tensor_is_valid(&L->dn_g_proj) || asmie_tensor_is_valid(&L->dn_norm_w)) {
            L->type = ASMIE_LAYER_GATED_DELTANET;
        } else if (asmie_tensor_is_valid(&L->ssm_in_proj)) {
            L->type = (c->arch == ASMIE_ARCH_RWKV) ? ASMIE_LAYER_RWKV_SSM : ASMIE_LAYER_MAMBA_SSM;
        } else if (asmie_tensor_is_valid(&L->wkv_a)) {
            L->type = ASMIE_LAYER_MLA_MOE;
        } else if (asmie_tensor_is_valid(&L->moe_router_w) && L->experts != NULL) {
            L->type = ASMIE_LAYER_MOE_ATTN;
        } else {
            L->type = ASMIE_LAYER_DENSE_ATTN;
        }
    }
#endif
}

asmie_status_t fmt_validate_model_config(const asmie_model_t *model) {
    const asmie_model_config_t *c;
    if (!model) {
        return ASMIE_ERR_INVALID_ARG;
    }
    c = &model->cfg;
    if (c->n_layers == 0U || c->n_layers > FMT_MAX_LAYERS ||
        c->hidden_size == 0U || c->hidden_size > FMT_MAX_HIDDEN_SIZE ||
        c->vocab_size == 0U || c->vocab_size > FMT_MAX_VOCAB_SIZE ||
        c->n_heads == 0U || c->n_heads > FMT_MAX_HEADS ||
        c->n_kv_heads == 0U || c->n_kv_heads > c->n_heads ||
        (c->n_heads % c->n_kv_heads) != 0U ||
        c->head_dim == 0U ||
        c->max_seq_len == 0U || c->max_seq_len > FMT_MAX_SEQ_LEN ||
        c->intermediate_size > FMT_MAX_INTERMEDIATE ||
#if !ASMIE_ARCH_ARM_CORTEX_M
        c->n_experts > FMT_MAX_EXPERTS ||
        c->n_shared_experts > FMT_MAX_SHARED_EXPERTS ||
#endif
        !asmie_tensor_is_valid(&model->tok_emb) || !model->layers) {
        return ASMIE_ERR_FORMAT;
    }
    return ASMIE_OK;
}

/* ============================================================================
 * 9. Hosted-Only Shared Utilities (JSON Parser, config.json, External Tokenizers)
 * ============================================================================ */

#if !ASMIE_FREESTANDING

int fmt_is_safe_rel_path(const char *rel_path) {
    size_t i = 0U;
    size_t seg_start = 0U;
    if (!rel_path || rel_path[0] == '\0') {
        return 0;
    }
    /* Reject absolute Unix/Windows paths and drive prefixes (e.g. "/etc/...", "C:...") */
    if (rel_path[0] == '/' || rel_path[0] == '\\') {
        return 0;
    }
    while (1) {
        char ch = rel_path[i];
        if (ch == '\0' || ch == '/' || ch == '\\') {
            size_t seg_len = i - seg_start;
            /* Reject empty segments ("a//b"), "." traversal, and ".." parent traversal */
            if (seg_len == 0U || (seg_len == 2U && rel_path[seg_start] == '.' && rel_path[seg_start + 1U] == '.')) {
                return 0;
            }
            if (ch == '\0') {
                break;
            }
            seg_start = i + 1U;
        } else {
            /* Reject drive colons and ASCII control characters */
            if (ch == ':' || (unsigned char)ch < 0x20U) {
                return 0;
            }
        }
        ++i;
    }
    return 1;
}

int fmt_calc_layers_arena_bytes_checked(const asmie_model_config_t *cfg, size_t *out) {
    size_t total = 0U;
    if (!cfg || !out) {
        return 0;
    }
    if (cfg->n_layers > FMT_MAX_LAYERS ||
        cfg->n_experts > FMT_MAX_EXPERTS ||
        cfg->n_shared_experts > FMT_MAX_SHARED_EXPERTS) {
        return 0;
    }
    if (cfg->n_layers > 0U) {
        size_t lbytes = 0U;
        if (!fmt_size_mul_checked((size_t)cfg->n_layers, sizeof(asmie_layer_weights_t), &lbytes) ||
            lbytes > SIZE_MAX - 32U) {
            return 0;
        }
        total = asmie_align_up(lbytes, 16U) + 16U;
        if (cfg->n_experts > 0U) {
            size_t per_l = 0U, exp_tot = 0U;
            if (!fmt_size_mul_checked((size_t)cfg->n_experts, sizeof(asmie_moe_expert_t), &per_l) ||
                per_l > SIZE_MAX - 32U) {
                return 0;
            }
            per_l = asmie_align_up(per_l, 16U) + 16U;
            if (!fmt_size_mul_checked((size_t)cfg->n_layers, per_l, &exp_tot) ||
                !fmt_size_add_checked(total, exp_tot, &total)) {
                return 0;
            }
        }
        if (cfg->n_shared_experts > 0U) {
            size_t per_l = 0U, sh_tot = 0U;
            if (!fmt_size_mul_checked((size_t)cfg->n_shared_experts, sizeof(asmie_moe_expert_t), &per_l) ||
                per_l > SIZE_MAX - 32U) {
                return 0;
            }
            per_l = asmie_align_up(per_l, 16U) + 16U;
            if (!fmt_size_mul_checked((size_t)cfg->n_layers, per_l, &sh_tot) ||
                !fmt_size_add_checked(total, sh_tot, &total)) {
                return 0;
            }
        }
    }
    *out = total;
    return 1;
}

asmie_status_t fmt_alloc_model_layers(asmie_model_t *model) {
    uint32_t l;
    if (model->cfg.n_layers == 0U) {
        model->layers = NULL;
        return ASMIE_OK;
    }
    model->layers = (asmie_layer_weights_t *)fmt_arena_calloc(
        &model->meta_arena,
        (size_t)model->cfg.n_layers * sizeof(asmie_layer_weights_t),
        16U);
    if (!model->layers) {
        return ASMIE_ERR_OOM;
    }
    for (l = 0U; l < model->cfg.n_layers; ++l) {
        if (model->cfg.n_experts > 0U) {
            model->layers[l].experts = (asmie_moe_expert_t *)fmt_arena_calloc(
                &model->meta_arena,
                (size_t)model->cfg.n_experts * sizeof(asmie_moe_expert_t),
                16U);
            if (!model->layers[l].experts) {
                return ASMIE_ERR_OOM;
            }
        }
        if (model->cfg.n_shared_experts > 0U) {
            model->layers[l].shared_experts = (asmie_moe_expert_t *)fmt_arena_calloc(
                &model->meta_arena,
                (size_t)model->cfg.n_shared_experts * sizeof(asmie_moe_expert_t),
                16U);
            if (!model->layers[l].shared_experts) {
                return ASMIE_ERR_OOM;
            }
        }
    }
    return ASMIE_OK;
}

asmie_status_t fmt_read_entire_file(const char *path, uint8_t **data_out, size_t *size_out) {
    FILE *fp;
    long fsz;
    uint8_t *buf;
    size_t nread;

    if (!path || !data_out || !size_out) {
        return ASMIE_ERR_INVALID_ARG;
    }
    *data_out = NULL;
    *size_out = 0U;

    fp = fopen(path, "rb");
    if (!fp) {
        return ASMIE_ERR_NOT_FOUND;
    }
    if (fseek(fp, 0L, SEEK_END) != 0) {
        fclose(fp);
        return ASMIE_ERR_IO;
    }
    fsz = ftell(fp);
    if (fsz < 0L || (uint64_t)fsz > FMT_MAX_COMPANION_FILE ||
        (uint64_t)fsz >= (uint64_t)SIZE_MAX) {
        fclose(fp);
        return ASMIE_ERR_BOUNDS;
    }
    if (fseek(fp, 0L, SEEK_SET) != 0) {
        fclose(fp);
        return ASMIE_ERR_IO;
    }

    buf = (uint8_t *)malloc((size_t)fsz + 1U);
    if (!buf) {
        fclose(fp);
        return ASMIE_ERR_OOM;
    }
    nread = (fsz > 0L) ? fread(buf, 1U, (size_t)fsz, fp) : 0U;
    fclose(fp);
    if (nread != (size_t)fsz) {
        free(buf);
        return ASMIE_ERR_IO;
    }
    buf[nread] = 0U;
    *data_out = buf;
    *size_out = nread;
    return ASMIE_OK;
}

/* ---- Minimal Zero-Dependency JSON Scanner ---- */

void fmt_json_skip_ws(fmt_json_cursor_t *c) {
    while (c->p < c->end) {
        char ch = *c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
            ++c->p;
        } else {
            break;
        }
    }
}

int fmt_json_expect_char(fmt_json_cursor_t *c, char ch) {
    fmt_json_skip_ws(c);
    if (c->p < c->end && *c->p == ch) {
        ++c->p;
        return 1;
    }
    return 0;
}

static int fmt_hex_digit(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
    return -1;
}

static void fmt_append_utf8(char *out, size_t cap, size_t *len, uint32_t cp) {
    char tmp[4];
    size_t n = 0U;
    size_t i;
    if (cp <= 0x7FU) {
        tmp[0] = (char)cp;
        n = 1U;
    } else if (cp <= 0x7FFU) {
        tmp[0] = (char)(0xC0U | (cp >> 6));
        tmp[1] = (char)(0x80U | (cp & 0x3FU));
        n = 2U;
    } else if (cp <= 0xFFFFU) {
        tmp[0] = (char)(0xE0U | (cp >> 12));
        tmp[1] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        tmp[2] = (char)(0x80U | (cp & 0x3FU));
        n = 3U;
    } else if (cp <= 0x10FFFFU) {
        tmp[0] = (char)(0xF0U | (cp >> 18));
        tmp[1] = (char)(0x80U | ((cp >> 12) & 0x3FU));
        tmp[2] = (char)(0x80U | ((cp >> 6) & 0x3FU));
        tmp[3] = (char)(0x80U | (cp & 0x3FU));
        n = 4U;
    }
    for (i = 0U; i < n; ++i) {
        if (out && (*len + 1U < cap)) {
            out[*len] = tmp[i];
        }
        ++(*len);
    }
}

int fmt_json_read_string(fmt_json_cursor_t *c, char *out, size_t out_cap, size_t *out_len) {
    size_t len = 0U;
    fmt_json_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') {
        return 0;
    }
    ++c->p;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') {
            if (out && out_cap > 0U) {
                size_t term = (len < out_cap) ? len : (out_cap - 1U);
                out[term] = '\0';
            }
            if (out_len) *out_len = len;
            return 1;
        }
        if (ch == '\\') {
            char esc;
            if (c->p >= c->end) return 0;
            esc = *c->p++;
            switch (esc) {
                case '"':  ch = '"';  break;
                case '\\': ch = '\\'; break;
                case '/':  ch = '/';  break;
                case 'b':  ch = '\b'; break;
                case 'f':  ch = '\f'; break;
                case 'n':  ch = '\n'; break;
                case 'r':  ch = '\r'; break;
                case 't':  ch = '\t'; break;
                case 'u': {
                    uint32_t cp = 0U;
                    int k;
                    if (c->end - c->p < 4) return 0;
                    for (k = 0; k < 4; ++k) {
                        int d = fmt_hex_digit(c->p[k]);
                        if (d < 0) return 0;
                        cp = (cp << 4) | (uint32_t)d;
                    }
                    c->p += 4;
                    /* Surrogate pair handling */
                    if (cp >= 0xD800U && cp <= 0xDBFFU &&
                        c->end - c->p >= 6 && c->p[0] == '\\' && c->p[1] == 'u') {
                        uint32_t lo = 0U;
                        int ok_lo = 1;
                        for (k = 0; k < 4; ++k) {
                            int d = fmt_hex_digit(c->p[2 + k]);
                            if (d < 0) { ok_lo = 0; break; }
                            lo = (lo << 4) | (uint32_t)d;
                        }
                        if (ok_lo && lo >= 0xDC00U && lo <= 0xDFFFU) {
                            c->p += 6;
                            cp = 0x10000U + (((cp - 0xD800U) << 10) | (lo - 0xDC00U));
                        }
                    }
                    fmt_append_utf8(out, out_cap, &len, cp);
                    continue;
                }
                default:
                    ch = esc;
                    break;
            }
        }
        if (out && (len + 1U < out_cap)) {
            out[len] = ch;
        }
        ++len;
    }
    return 0;
}

int fmt_json_read_i64(fmt_json_cursor_t *c, int64_t *out) {
    char tmp[64];
    size_t n = 0U;
    const char *start_p;
    char *endp = NULL;
    int has_float_chars = 0;

    fmt_json_skip_ws(c);
    if (c->p >= c->end) return 0;
    start_p = c->p;
    while (c->p < c->end && n + 1U < sizeof(tmp)) {
        char ch = *c->p;
        if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+') {
            tmp[n++] = ch;
            ++c->p;
        } else if (ch == '.' || ch == 'e' || ch == 'E') {
            has_float_chars = 1;
            tmp[n++] = ch;
            ++c->p;
        } else {
            break;
        }
    }
    if (n == 0U || (n + 1U == sizeof(tmp) && c->p < c->end &&
                    ((*c->p >= '0' && *c->p <= '9') || *c->p == '.' || *c->p == 'e' || *c->p == 'E'))) {
        c->p = start_p;
        return 0;
    }
    tmp[n] = '\0';
    if (!has_float_chars) {
        /* Exact integer parse (avoids UB from huge double -> int64_t casts) */
        int neg = 0;
        size_t i = 0U;
        uint64_t acc = 0U;
        uint64_t limit;
        if (tmp[i] == '-') { neg = 1; ++i; }
        else if (tmp[i] == '+') { ++i; }
        if (i >= n || tmp[i] < '0' || tmp[i] > '9') {
            c->p = start_p;
            return 0;
        }
        limit = neg ? (UINT64_C(9223372036854775808)) : (UINT64_C(9223372036854775807));
        for (; i < n; ++i) {
            uint64_t digit;
            if (tmp[i] < '0' || tmp[i] > '9') {
                c->p = start_p;
                return 0;
            }
            digit = (uint64_t)(tmp[i] - '0');
            if (acc > (limit - digit) / 10U) {
                c->p = start_p;
                return 0;
            }
            acc = acc * 10U + digit;
        }
        if (neg) {
            *out = (acc == UINT64_C(9223372036854775808)) ? INT64_MIN : -(int64_t)acc;
        } else {
            *out = (int64_t)acc;
        }
        return 1;
    }
    {
        double dv = strtod(tmp, &endp);
        if (endp != tmp + n || !(dv >= -9.0e18 && dv <= 9.0e18)) {
            c->p = start_p;
            return 0;
        }
        *out = (int64_t)dv;
        return 1;
    }
}

int fmt_json_read_f64(fmt_json_cursor_t *c, double *out) {
    char tmp[64];
    size_t n = 0U;
    const char *start_p;
    char *endp = NULL;
    double dv;

    fmt_json_skip_ws(c);
    if (c->p >= c->end) return 0;
    start_p = c->p;
    while (c->p < c->end && n + 1U < sizeof(tmp)) {
        char ch = *c->p;
        if ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' ||
            ch == '.' || ch == 'e' || ch == 'E') {
            tmp[n++] = ch;
            ++c->p;
        } else {
            break;
        }
    }
    if (n == 0U) return 0;
    tmp[n] = '\0';
    dv = strtod(tmp, &endp);
    if (endp != tmp + n || !(dv == dv)) {
        c->p = start_p;
        return 0;
    }
    *out = dv;
    return 1;
}

int fmt_json_read_bool(fmt_json_cursor_t *c, int *out) {
    fmt_json_skip_ws(c);
    if (c->end - c->p >= 4 && fmt_memcmp(c->p, "true", 4U) == 0) {
        c->p += 4;
        *out = 1;
        return 1;
    }
    if (c->end - c->p >= 5 && fmt_memcmp(c->p, "false", 5U) == 0) {
        c->p += 5;
        *out = 0;
        return 1;
    }
    return 0;
}

static int fmt_json_skip_value_depth(fmt_json_cursor_t *c, int depth) {
    if (depth > FMT_MAX_JSON_DEPTH) return 0;
    fmt_json_skip_ws(c);
    if (c->p >= c->end) return 0;

    if (*c->p == '"') {
        return fmt_json_read_string(c, NULL, 0U, NULL);
    }
    if (*c->p == '{') {
        ++c->p;
        fmt_json_skip_ws(c);
        if (c->p < c->end && *c->p == '}') {
            ++c->p;
            return 1;
        }
        while (c->p < c->end) {
            if (!fmt_json_read_string(c, NULL, 0U, NULL)) return 0;
            if (!fmt_json_expect_char(c, ':')) return 0;
            if (!fmt_json_skip_value_depth(c, depth + 1)) return 0;
            fmt_json_skip_ws(c);
            if (c->p < c->end && *c->p == ',') {
                ++c->p;
                continue;
            }
            if (c->p < c->end && *c->p == '}') {
                ++c->p;
                return 1;
            }
            return 0;
        }
        return 0;
    }
    if (*c->p == '[') {
        ++c->p;
        fmt_json_skip_ws(c);
        if (c->p < c->end && *c->p == ']') {
            ++c->p;
            return 1;
        }
        while (c->p < c->end) {
            if (!fmt_json_skip_value_depth(c, depth + 1)) return 0;
            fmt_json_skip_ws(c);
            if (c->p < c->end && *c->p == ',') {
                ++c->p;
                continue;
            }
            if (c->p < c->end && *c->p == ']') {
                ++c->p;
                return 1;
            }
            return 0;
        }
        return 0;
    }
    if (c->end - c->p >= 4 && fmt_memcmp(c->p, "true", 4U) == 0)  { c->p += 4; return 1; }
    if (c->end - c->p >= 5 && fmt_memcmp(c->p, "false", 5U) == 0) { c->p += 5; return 1; }
    if (c->end - c->p >= 4 && fmt_memcmp(c->p, "null", 4U) == 0)  { c->p += 4; return 1; }
    {
        double dummy = 0.0;
        return fmt_json_read_f64(c, &dummy);
    }
}

int fmt_json_skip_value(fmt_json_cursor_t *c) {
    return fmt_json_skip_value_depth(c, 0);
}

/* ---- HuggingFace config.json Loader ---- */

asmie_status_t fmt_load_config_json_file(const char *path,
                                         asmie_model_config_t *cfg,
                                         int32_t *bos_out,
                                         int32_t *eos_out,
                                         int32_t *pad_out) {
    uint8_t *data = NULL;
    size_t size = 0U;
    fmt_json_cursor_t c;
    asmie_status_t st;
    char key[128];
    char sval[128];

    st = fmt_read_entire_file(path, &data, &size);
    if (st != ASMIE_OK) {
        return st;
    }

    c.p = (const char *)data;
    c.end = (const char *)data + size;

    if (!fmt_json_expect_char(&c, '{')) {
        free(data);
        return ASMIE_ERR_FORMAT;
    }
    fmt_json_skip_ws(&c);
    if (c.p < c.end && *c.p == '}') {
        free(data);
        return ASMIE_OK;
    }

    while (c.p < c.end) {
        int64_t iv = 0;
        double dv = 0.0;
        int bv = 0;
        if (!fmt_json_read_string(&c, key, sizeof(key), NULL)) {
            free(data);
            return ASMIE_ERR_FORMAT;
        }
        if (!fmt_json_expect_char(&c, ':')) {
            free(data);
            return ASMIE_ERR_FORMAT;
        }
        fmt_json_skip_ws(&c);
        if (c.p >= c.end) {
            free(data);
            return ASMIE_ERR_FORMAT;
        }

        if (fmt_strcmp(key, "model_type") == 0 && *c.p == '"') {
            if (fmt_json_read_string(&c, sval, sizeof(sval), NULL)) {
                fmt_apply_arch_defaults(cfg, fmt_arch_from_name(sval));
            }
        } else if (fmt_strcmp(key, "hidden_size") == 0 || fmt_strcmp(key, "n_embd") == 0) {
            if (!fmt_json_read_i64(&c, &iv) || iv <= 0 || iv > (int64_t)FMT_MAX_HIDDEN_SIZE) {
                free(data); return ASMIE_ERR_FORMAT;
            }
            cfg->hidden_size = (uint32_t)iv;
        } else if (fmt_strcmp(key, "intermediate_size") == 0 || fmt_strcmp(key, "n_inner") == 0) {
            if (*c.p == 'n') {
                if (!fmt_json_skip_value(&c)) { free(data); return ASMIE_ERR_FORMAT; }
            } else {
                if (!fmt_json_read_i64(&c, &iv) || iv <= 0 || iv > (int64_t)FMT_MAX_INTERMEDIATE) {
                    free(data); return ASMIE_ERR_FORMAT;
                }
                cfg->intermediate_size = (uint32_t)iv;
            }
        } else if (fmt_strcmp(key, "num_hidden_layers") == 0 || fmt_strcmp(key, "n_layer") == 0) {
            if (!fmt_json_read_i64(&c, &iv) || iv <= 0 || iv > (int64_t)FMT_MAX_LAYERS) {
                free(data); return ASMIE_ERR_FORMAT;
            }
            cfg->n_layers = (uint32_t)iv;
        } else if (fmt_strcmp(key, "num_attention_heads") == 0 || fmt_strcmp(key, "n_head") == 0) {
            if (!fmt_json_read_i64(&c, &iv) || iv <= 0 || iv > (int64_t)FMT_MAX_HEADS) {
                free(data); return ASMIE_ERR_FORMAT;
            }
            cfg->n_heads = (uint32_t)iv;
        } else if (fmt_strcmp(key, "num_key_value_heads") == 0) {
            if (*c.p == 'n') {
                if (!fmt_json_skip_value(&c)) { free(data); return ASMIE_ERR_FORMAT; }
            } else {
                if (!fmt_json_read_i64(&c, &iv) || iv <= 0 || iv > (int64_t)FMT_MAX_HEADS) {
                    free(data); return ASMIE_ERR_FORMAT;
                }
                cfg->n_kv_heads = (uint32_t)iv;
            }
        } else if (fmt_strcmp(key, "head_dim") == 0 && *c.p != 'n') {
            if (!fmt_json_read_i64(&c, &iv) || iv <= 0 || iv > (int64_t)FMT_MAX_HIDDEN_SIZE) {
                free(data); return ASMIE_ERR_FORMAT;
            }
            cfg->head_dim = (uint32_t)iv;
        } else if (fmt_strcmp(key, "vocab_size") == 0) {
            if (!fmt_json_read_i64(&c, &iv) || iv <= 0 || iv > (int64_t)FMT_MAX_VOCAB_SIZE) {
                free(data); return ASMIE_ERR_FORMAT;
            }
            cfg->vocab_size = (uint32_t)iv;
        } else if (fmt_strcmp(key, "max_position_embeddings") == 0 || fmt_strcmp(key, "n_positions") == 0) {
            if (!fmt_json_read_i64(&c, &iv) || iv <= 0 || iv > (int64_t)FMT_MAX_SEQ_LEN) {
                free(data); return ASMIE_ERR_FORMAT;
            }
            cfg->max_seq_len = (uint32_t)iv;
        } else if ((fmt_strcmp(key, "rms_norm_eps") == 0 || fmt_strcmp(key, "layer_norm_epsilon") == 0) &&
                   fmt_json_read_f64(&c, &dv)) {
            if (dv > 0.0 && dv < 1.0) cfg->norm_eps = (float)dv;
        } else if (fmt_strcmp(key, "rope_theta") == 0 && fmt_json_read_f64(&c, &dv)) {
            if (dv > 0.0 && dv < 1.0e12) cfg->rope_freq_base = (float)dv;
        } else if (fmt_strcmp(key, "tie_word_embeddings") == 0 && fmt_json_read_bool(&c, &bv)) {
            if (bv) cfg->flags |= ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
            else    cfg->flags &= ~ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
        } else if ((fmt_strcmp(key, "num_local_experts") == 0 || fmt_strcmp(key, "n_routed_experts") == 0) &&
                   fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_EXPERTS) cfg->n_experts = (uint32_t)iv;
        } else if (fmt_strcmp(key, "num_experts_per_tok") == 0 && fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_EXPERTS) cfg->n_experts_used = (uint32_t)iv;
        } else if (fmt_strcmp(key, "moe_intermediate_size") == 0 && fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_INTERMEDIATE) cfg->expert_ffn_dim = (uint32_t)iv;
        } else if (fmt_strcmp(key, "n_shared_experts") == 0 && fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_SHARED_EXPERTS) cfg->n_shared_experts = (uint32_t)iv;
        } else if (fmt_strcmp(key, "kv_lora_rank") == 0 && fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_HIDDEN_SIZE) cfg->kv_lora_rank = (uint32_t)iv;
        } else if (fmt_strcmp(key, "q_lora_rank") == 0 && fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_HIDDEN_SIZE) cfg->q_lora_rank = (uint32_t)iv;
        } else if (fmt_strcmp(key, "qk_nope_head_dim") == 0 && fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_HIDDEN_SIZE) cfg->qk_nope_head_dim = (uint32_t)iv;
        } else if (fmt_strcmp(key, "qk_rope_head_dim") == 0 && fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_HIDDEN_SIZE) cfg->qk_rope_head_dim = (uint32_t)iv;
        } else if (fmt_strcmp(key, "v_head_dim") == 0 && fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_HIDDEN_SIZE) cfg->v_head_dim = (uint32_t)iv;
        } else if (fmt_strcmp(key, "sliding_window") == 0 && *c.p != 'n' && fmt_json_read_i64(&c, &iv)) {
            if (iv > 0 && iv <= (int64_t)FMT_MAX_SEQ_LEN) cfg->sliding_window = (uint32_t)iv;
        } else if (fmt_strcmp(key, "attn_logit_softcapping") == 0 && *c.p != 'n' && fmt_json_read_f64(&c, &dv)) {
            if (dv >= 0.0 && dv < 1.0e9) cfg->attn_logit_softcap = (float)dv;
        } else if (fmt_strcmp(key, "final_logit_softcapping") == 0 && *c.p != 'n' && fmt_json_read_f64(&c, &dv)) {
            if (dv >= 0.0 && dv < 1.0e9) cfg->final_logit_softcap = (float)dv;
        } else if (fmt_strcmp(key, "bos_token_id") == 0 && *c.p != 'n' && fmt_json_read_i64(&c, &iv)) {
            if (bos_out && iv >= -1 && iv <= (int64_t)FMT_MAX_VOCAB_SIZE) *bos_out = (int32_t)iv;
        } else if (fmt_strcmp(key, "eos_token_id") == 0 && *c.p != 'n' && *c.p != '[' && fmt_json_read_i64(&c, &iv)) {
            if (eos_out && iv >= -1 && iv <= (int64_t)FMT_MAX_VOCAB_SIZE) *eos_out = (int32_t)iv;
        } else if (fmt_strcmp(key, "pad_token_id") == 0 && *c.p != 'n' && fmt_json_read_i64(&c, &iv)) {
            if (pad_out && iv >= -1 && iv <= (int64_t)FMT_MAX_VOCAB_SIZE) *pad_out = (int32_t)iv;
        } else if (fmt_strcmp(key, "hidden_act") == 0 && *c.p == '"') {
            if (fmt_json_read_string(&c, sval, sizeof(sval), NULL)) {
                if (fmt_strcasecmp(sval, "silu") == 0) cfg->act_type = ASMIE_ACT_SWIGLU;
                else if (fmt_strcasecmp(sval, "gelu") == 0 ||
                         fmt_strcasecmp(sval, "gelu_pytorch_tanh") == 0) {
                    cfg->act_type = (cfg->arch == ASMIE_ARCH_GEMMA) ? ASMIE_ACT_GEGLU : ASMIE_ACT_GELU;
                } else if (fmt_strcasecmp(sval, "relu2") == 0) {
                    cfg->act_type = ASMIE_ACT_RELU2;
                }
            }
        } else if (fmt_strcmp(key, "rope_mode") == 0 && *c.p == '"') {
            if (fmt_json_read_string(&c, sval, sizeof(sval), NULL)) {
                if (fmt_strcasecmp(sval, "llama") == 0) cfg->rope_mode = ASMIE_ROPE_LLAMA;
                else if (fmt_strcasecmp(sval, "neox") == 0) cfg->rope_mode = ASMIE_ROPE_NEOX;
                else if (fmt_strcasecmp(sval, "none") == 0) cfg->rope_mode = ASMIE_ROPE_NONE;
            }
        } else {
            if (!fmt_json_skip_value(&c)) {
                free(data);
                return ASMIE_ERR_FORMAT;
            }
        }

        fmt_json_skip_ws(&c);
        if (c.p < c.end && *c.p == ',') {
            ++c.p;
            continue;
        }
        if (c.p < c.end && *c.p == '}') {
            ++c.p;
            free(data);
            return ASMIE_OK;
        }
        free(data);
        return ASMIE_ERR_FORMAT;
    }

    free(data);
    return ASMIE_ERR_FORMAT;
}

/* ---- External Tokenizer Loader (Karpathy tokenizer.bin & HuggingFace tokenizer.json) ---- */

void fmt_parsed_vocab_free(fmt_parsed_vocab_t *pv) {
    if (!pv) return;
    free(pv->offsets);
    free(pv->lens);
    free(pv->scores);
    free(pv->string_blob);
    free(pv->merges_blob);
    fmt_memset(pv, 0U, sizeof(*pv));
}

size_t fmt_parsed_vocab_arena_bytes(const fmt_parsed_vocab_t *pv) {
    size_t total = 0U;
    if (!pv || pv->vocab_size == 0U) {
        return 0U;
    }
    total += asmie_align_up((size_t)pv->vocab_size * sizeof(uint32_t), 8U) + 8U;
    total += asmie_align_up((size_t)pv->vocab_size * sizeof(float), 8U) + 8U;
    total += asmie_align_up((size_t)pv->vocab_size * sizeof(uint16_t), 8U) + 8U;
    total += asmie_align_up((size_t)pv->string_blob_bytes + 1U, 8U) + 8U;
    if (pv->merges_blob && pv->merges_blob_bytes > 0U) {
        total += asmie_align_up((size_t)pv->merges_blob_bytes + 1U, 8U) + 8U;
    }
    return total;
}

asmie_status_t fmt_parsed_vocab_commit(const fmt_parsed_vocab_t *pv,
                                       asmie_arena_t *arena,
                                       asmie_tokenizer_t *tok_out) {
    uint32_t *offs;
    float    *scores;
    uint16_t *lens;
    char     *sblob;
    char     *mblob = NULL;

    if (!pv || pv->vocab_size == 0U) {
        return ASMIE_OK;
    }
    offs = (uint32_t *)fmt_arena_alloc(arena, (size_t)pv->vocab_size * sizeof(uint32_t), 8U);
    scores = (float *)fmt_arena_alloc(arena, (size_t)pv->vocab_size * sizeof(float), 8U);
    lens = (uint16_t *)fmt_arena_alloc(arena, (size_t)pv->vocab_size * sizeof(uint16_t), 8U);
    sblob = (char *)fmt_arena_alloc(arena, (size_t)pv->string_blob_bytes + 1U, 8U);
    if (!offs || !scores || !lens || !sblob) {
        return ASMIE_ERR_OOM;
    }
    fmt_memcpy(offs, pv->offsets, (size_t)pv->vocab_size * sizeof(uint32_t));
    if (pv->scores) {
        fmt_memcpy(scores, pv->scores, (size_t)pv->vocab_size * sizeof(float));
    } else {
        fmt_memset(scores, 0U, (size_t)pv->vocab_size * sizeof(float));
    }
    fmt_memcpy(lens, pv->lens, (size_t)pv->vocab_size * sizeof(uint16_t));
    if (pv->string_blob_bytes > 0U) {
        fmt_memcpy(sblob, pv->string_blob, pv->string_blob_bytes);
    }
    sblob[pv->string_blob_bytes] = '\0';

    if (pv->merges_blob && pv->merges_blob_bytes > 0U) {
        mblob = (char *)fmt_arena_alloc(arena, (size_t)pv->merges_blob_bytes + 1U, 8U);
        if (!mblob) {
            return ASMIE_ERR_OOM;
        }
        fmt_memcpy(mblob, pv->merges_blob, pv->merges_blob_bytes);
        mblob[pv->merges_blob_bytes] = '\0';
    }

    tok_out->type = pv->type;
    tok_out->vocab_size = pv->vocab_size;
    tok_out->bos_id = pv->bos_id;
    tok_out->eos_id = pv->eos_id;
    tok_out->pad_id = pv->pad_id;
    tok_out->unk_id = pv->unk_id;
    tok_out->eot_id = pv->eot_id;
    tok_out->string_blob = sblob;
    tok_out->string_blob_bytes = pv->string_blob_bytes;
    tok_out->token_offsets = offs;
    tok_out->token_lens = lens;
    tok_out->token_scores = scores;
    tok_out->merges_blob = mblob;
    tok_out->n_merges = pv->n_merges;
    tok_out->flags = 0U;
    return ASMIE_OK;
}

static asmie_status_t fmt_parse_tokenizer_bin(const uint8_t *buf, size_t len,
                                              uint32_t expected_vocab,
                                              fmt_parsed_vocab_t *out) {
    size_t pos = 4U;
    uint32_t count = 0U;
    size_t total_str = 0U;
    uint32_t i;

    if (len < 4U) {
        return ASMIE_ERR_FORMAT;
    }
    /* Pass 1: count entries and string blob size */
    while (pos < len) {
        int32_t tlen;
        if (expected_vocab > 0U && count >= expected_vocab) {
            break;
        }
        if (len - pos < 8U) {
            return ASMIE_ERR_FORMAT;
        }
        tlen = fmt_read_i32_le(buf + pos + 4U);
        pos += 8U;
        if (tlen < 0 || (size_t)tlen > len - pos || tlen > 65535) {
            return ASMIE_ERR_FORMAT;
        }
        if (count >= FMT_MAX_VOCAB_SIZE ||
            total_str > (size_t)UINT32_MAX - (size_t)tlen - 2U) {
            return ASMIE_ERR_OVERFLOW;
        }
        pos += (size_t)tlen;
        total_str += (size_t)tlen + 1U;
        ++count;
    }
    if (count == 0U) {
        return ASMIE_ERR_FORMAT;
    }

    fmt_memset(out, 0U, sizeof(*out));
    out->type = ASMIE_TOK_SPM;
    out->vocab_size = count;
    out->unk_id = 0;
    out->bos_id = (count > 1U) ? 1 : 0;
    out->eos_id = (count > 2U) ? 2 : 0;
    out->pad_id = -1;
    out->eot_id = -1;
    out->string_blob_bytes = (uint32_t)total_str;

    out->offsets = (uint32_t *)calloc(count, sizeof(uint32_t));
    out->lens = (uint16_t *)calloc(count, sizeof(uint16_t));
    out->scores = (float *)calloc(count, sizeof(float));
    out->string_blob = (char *)malloc(total_str + 1U);
    if (!out->offsets || !out->lens || !out->scores || !out->string_blob) {
        fmt_parsed_vocab_free(out);
        return ASMIE_ERR_OOM;
    }

    pos = 4U;
    total_str = 0U;
    for (i = 0U; i < count; ++i) {
        float score = fmt_read_f32_le(buf + pos);
        uint32_t tlen = (uint32_t)fmt_read_i32_le(buf + pos + 4U);
        pos += 8U;
        out->scores[i] = score;
        out->offsets[i] = (uint32_t)total_str;
        out->lens[i] = (uint16_t)tlen;
        if (tlen > 0U) {
            fmt_memcpy(out->string_blob + total_str, buf + pos, tlen);
        }
        out->string_blob[total_str + tlen] = '\0';
        total_str += tlen + 1U;
        pos += tlen;
    }
    return ASMIE_OK;
}

typedef struct fmt_tok_pair_s {
    uint32_t id;
    char    *piece;
    uint16_t len;
} fmt_tok_pair_t;

static asmie_status_t fmt_parse_tokenizer_json(const uint8_t *buf, size_t len,
                                               fmt_parsed_vocab_t *out) {
    fmt_json_cursor_t c;
    char key[128];
    fmt_tok_pair_t *pairs = NULL;
    size_t pairs_len = 0U, pairs_cap = 0U;
    uint32_t max_id = 0U;
    char *merges_buf = NULL;
    size_t merges_len = 0U, merges_cap = 0U;
    uint32_t n_merges = 0U;
    asmie_tok_type_t ttype = ASMIE_TOK_BPE;
    int32_t bos_id = 1, eos_id = 2, unk_id = 0, pad_id = -1;
    size_t i, total_str;

    c.p = (const char *)buf;
    c.end = (const char *)buf + len;
    if (!fmt_json_expect_char(&c, '{')) {
        return ASMIE_ERR_FORMAT;
    }

    fmt_json_skip_ws(&c);
    while (c.p < c.end && *c.p != '}') {
        if (!fmt_json_read_string(&c, key, sizeof(key), NULL) ||
            !fmt_json_expect_char(&c, ':')) {
            goto fail;
        }
        if (fmt_strcmp(key, "model") == 0) {
            char mkey[64];
            if (!fmt_json_expect_char(&c, '{')) goto fail;
            fmt_json_skip_ws(&c);
            while (c.p < c.end && *c.p != '}') {
                if (!fmt_json_read_string(&c, mkey, sizeof(mkey), NULL) ||
                    !fmt_json_expect_char(&c, ':')) {
                    goto fail;
                }
                if (fmt_strcmp(mkey, "type") == 0) {
                    char mtype[32];
                    if (fmt_json_read_string(&c, mtype, sizeof(mtype), NULL)) {
                        if (fmt_strcasecmp(mtype, "WordPiece") == 0) ttype = ASMIE_TOK_WORDPIECE;
                        else if (fmt_strcasecmp(mtype, "Unigram") == 0) ttype = ASMIE_TOK_SPM;
                        else ttype = ASMIE_TOK_BPE;
                    }
                } else if (fmt_strcmp(mkey, "vocab") == 0) {
                    fmt_json_skip_ws(&c);
                    if (c.p < c.end && *c.p == '{') {
                        ++c.p;
                        fmt_json_skip_ws(&c);
                        while (c.p < c.end && *c.p != '}') {
                            char piece[512];
                            size_t plen = 0U;
                            int64_t id_val = 0;
                            if (!fmt_json_read_string(&c, piece, sizeof(piece), &plen) ||
                                !fmt_json_expect_char(&c, ':') ||
                                !fmt_json_read_i64(&c, &id_val)) {
                                goto fail;
                            }
                            if (id_val >= 0 && id_val < 524288 && pairs_len < 524288U) {
                                size_t clen = (plen < sizeof(piece)) ? plen : (sizeof(piece) - 1U);
                                if (pairs_len == pairs_cap) {
                                    size_t ncap = (pairs_cap == 0U) ? 256U : (pairs_cap * 2U);
                                    fmt_tok_pair_t *np = (fmt_tok_pair_t *)realloc(
                                        pairs, ncap * sizeof(fmt_tok_pair_t));
                                    if (!np) goto fail_oom;
                                    pairs = np;
                                    pairs_cap = ncap;
                                }
                                pairs[pairs_len].id = (uint32_t)id_val;
                                pairs[pairs_len].len = (uint16_t)clen;
                                pairs[pairs_len].piece = (char *)malloc(clen + 1U);
                                if (!pairs[pairs_len].piece) goto fail_oom;
                                fmt_memcpy(pairs[pairs_len].piece, piece, clen);
                                pairs[pairs_len].piece[clen] = '\0';
                                if ((uint32_t)id_val >= max_id) max_id = (uint32_t)id_val + 1U;
                                ++pairs_len;
                            }
                            fmt_json_skip_ws(&c);
                            if (c.p < c.end && *c.p == ',') ++c.p;
                            fmt_json_skip_ws(&c);
                        }
                        if (!fmt_json_expect_char(&c, '}')) goto fail;
                    } else {
                        if (!fmt_json_skip_value(&c)) goto fail;
                    }
                } else if (fmt_strcmp(mkey, "merges") == 0) {
                    if (!fmt_json_expect_char(&c, '[')) goto fail;
                    fmt_json_skip_ws(&c);
                    while (c.p < c.end && *c.p != ']') {
                        char mline[512];
                        size_t mlen = 0U;
                        if (*c.p == '"') {
                            if (!fmt_json_read_string(&c, mline, sizeof(mline), &mlen)) goto fail;
                        } else if (*c.p == '[') {
                            char a[256], b[256];
                            size_t al = 0U, bl = 0U;
                            ++c.p;
                            if (!fmt_json_read_string(&c, a, sizeof(a), &al) ||
                                !fmt_json_expect_char(&c, ',') ||
                                !fmt_json_read_string(&c, b, sizeof(b), &bl) ||
                                !fmt_json_expect_char(&c, ']')) {
                                goto fail;
                            }
                            if (al < sizeof(a) && bl < sizeof(b) && al + 1U + bl < sizeof(mline)) {
                                fmt_memcpy(mline, a, al);
                                mline[al] = ' ';
                                fmt_memcpy(mline + al + 1U, b, bl);
                                mlen = al + 1U + bl;
                                mline[mlen] = '\0';
                            }
                        } else {
                            goto fail;
                        }
                        if (mlen > 0U && mlen < sizeof(mline) && merges_len < (size_t)64U * 1024U * 1024U) {
                            if (merges_len + mlen + 2U > merges_cap) {
                                size_t ncap = (merges_cap == 0U) ? 1024U : (merges_cap * 2U);
                                while (ncap < merges_len + mlen + 2U) ncap *= 2U;
                                {
                                    char *nb = (char *)realloc(merges_buf, ncap);
                                    if (!nb) goto fail_oom;
                                    merges_buf = nb;
                                    merges_cap = ncap;
                                }
                            }
                            fmt_memcpy(merges_buf + merges_len, mline, mlen);
                            merges_buf[merges_len + mlen] = '\n';
                            merges_len += mlen + 1U;
                            merges_buf[merges_len] = '\0';
                            ++n_merges;
                        }
                        fmt_json_skip_ws(&c);
                        if (c.p < c.end && *c.p == ',') ++c.p;
                        fmt_json_skip_ws(&c);
                    }
                    if (!fmt_json_expect_char(&c, ']')) goto fail;
                } else {
                    if (!fmt_json_skip_value(&c)) goto fail;
                }
                fmt_json_skip_ws(&c);
                if (c.p < c.end && *c.p == ',') ++c.p;
                fmt_json_skip_ws(&c);
            }
            if (!fmt_json_expect_char(&c, '}')) goto fail;
        } else if (fmt_strcmp(key, "added_tokens") == 0) {
            if (!fmt_json_expect_char(&c, '[')) goto fail;
            fmt_json_skip_ws(&c);
            while (c.p < c.end && *c.p != ']') {
                char content[128];
                int64_t tid = -1;
                content[0] = '\0';
                if (!fmt_json_expect_char(&c, '{')) goto fail;
                fmt_json_skip_ws(&c);
                while (c.p < c.end && *c.p != '}') {
                    char akey[64];
                    if (!fmt_json_read_string(&c, akey, sizeof(akey), NULL) ||
                        !fmt_json_expect_char(&c, ':')) goto fail;
                    if (fmt_strcmp(akey, "id") == 0) {
                        if (!fmt_json_read_i64(&c, &tid)) goto fail;
                    } else if (fmt_strcmp(akey, "content") == 0) {
                        if (!fmt_json_read_string(&c, content, sizeof(content), NULL)) goto fail;
                    } else {
                        if (!fmt_json_skip_value(&c)) goto fail;
                    }
                    fmt_json_skip_ws(&c);
                    if (c.p < c.end && *c.p == ',') ++c.p;
                    fmt_json_skip_ws(&c);
                }
                if (!fmt_json_expect_char(&c, '}')) goto fail;
                if (tid >= 0) {
                    if (fmt_strcmp(content, "<s>") == 0 || fmt_strcmp(content, "<bos>") == 0 ||
                        fmt_strcmp(content, "<|begin_of_text|>") == 0) {
                        bos_id = (int32_t)tid;
                    } else if (fmt_strcmp(content, "</s>") == 0 || fmt_strcmp(content, "<eos>") == 0 ||
                               fmt_strcmp(content, "<|end_of_text|>") == 0) {
                        eos_id = (int32_t)tid;
                    } else if (fmt_strcmp(content, "<unk>") == 0) {
                        unk_id = (int32_t)tid;
                    } else if (fmt_strcmp(content, "<pad>") == 0) {
                        pad_id = (int32_t)tid;
                    }
                }
                fmt_json_skip_ws(&c);
                if (c.p < c.end && *c.p == ',') ++c.p;
                fmt_json_skip_ws(&c);
            }
            if (!fmt_json_expect_char(&c, ']')) goto fail;
        } else {
            if (!fmt_json_skip_value(&c)) goto fail;
        }

        fmt_json_skip_ws(&c);
        if (c.p < c.end && *c.p == ',') ++c.p;
        fmt_json_skip_ws(&c);
    }
    if (!fmt_json_expect_char(&c, '}')) {
        goto fail;
    }

    if (max_id == 0U) {
        goto fail;
    }

    fmt_memset(out, 0U, sizeof(*out));
    out->type = ttype;
    out->vocab_size = max_id;
    out->bos_id = (bos_id < (int32_t)max_id) ? bos_id : 0;
    out->eos_id = (eos_id < (int32_t)max_id) ? eos_id : 0;
    out->unk_id = (unk_id < (int32_t)max_id) ? unk_id : 0;
    out->pad_id = pad_id;
    out->eot_id = -1;
    out->n_merges = n_merges;
    out->merges_blob = merges_buf;
    out->merges_blob_bytes = (uint32_t)merges_len;
    merges_buf = NULL;

    total_str = 0U;
    for (i = 0U; i < pairs_len; ++i) {
        total_str += (size_t)pairs[i].len + 1U;
    }
    /* Reserve 1 empty byte at offset 0 for any sparse missing token IDs */
    total_str += 1U;

    out->offsets = (uint32_t *)calloc(max_id, sizeof(uint32_t));
    out->lens = (uint16_t *)calloc(max_id, sizeof(uint16_t));
    out->scores = (float *)calloc(max_id, sizeof(float));
    out->string_blob = (char *)malloc(total_str + 1U);
    if (!out->offsets || !out->lens || !out->scores || !out->string_blob) {
        goto fail_oom;
    }
    out->string_blob[0] = '\0';
    total_str = 1U;
    for (i = 0U; i < pairs_len; ++i) {
        uint32_t id = pairs[i].id;
        out->offsets[id] = (uint32_t)total_str;
        out->lens[id] = pairs[i].len;
        out->scores[id] = -(float)id;
        if (pairs[i].len > 0U) {
            fmt_memcpy(out->string_blob + total_str, pairs[i].piece, pairs[i].len);
        }
        out->string_blob[total_str + pairs[i].len] = '\0';
        total_str += (size_t)pairs[i].len + 1U;
    }
    out->string_blob_bytes = (uint32_t)total_str;

    for (i = 0U; i < pairs_len; ++i) free(pairs[i].piece);
    free(pairs);
    return ASMIE_OK;

fail_oom:
    for (i = 0U; i < pairs_len; ++i) free(pairs[i].piece);
    free(pairs);
    free(merges_buf);
    fmt_parsed_vocab_free(out);
    return ASMIE_ERR_OOM;

fail:
    for (i = 0U; i < pairs_len; ++i) free(pairs[i].piece);
    free(pairs);
    free(merges_buf);
    fmt_parsed_vocab_free(out);
    return ASMIE_ERR_FORMAT;
}

asmie_status_t fmt_load_external_tokenizer_file(const char *path,
                                                uint32_t expected_vocab,
                                                fmt_parsed_vocab_t *out) {
    uint8_t *data = NULL;
    size_t size = 0U;
    asmie_status_t st;
    size_t i = 0U;

    fmt_memset(out, 0U, sizeof(*out));
    st = fmt_read_entire_file(path, &data, &size);
    if (st != ASMIE_OK) {
        return st;
    }
    while (i < size && (data[i] == ' ' || data[i] == '\t' || data[i] == '\r' || data[i] == '\n')) {
        ++i;
    }
    if (i < size && data[i] == '{') {
        st = fmt_parse_tokenizer_json(data, size, out);
    } else {
        st = fmt_parse_tokenizer_bin(data, size, expected_vocab, out);
    }
    free(data);
    return st;
}
#endif /* !ASMIE_FREESTANDING */
