/*
 * ASMIE - Assembly Inference Engine
 * formats_internal.h - Shared Freestanding & Hosted Helpers for Model Format Loaders
 *
 * Strictly internal to src/formats/. Pure ISO C99 freestanding safe at top level;
 * hosted helpers (filesystem / JSON / external tokenizers) are cleanly guarded
 * with #if !ASMIE_FREESTANDING.
 */

#ifndef ASMIE_FORMATS_INTERNAL_H
#define ASMIE_FORMATS_INTERNAL_H

#include "asmie/asmie_arena.h"
#include "asmie/asmie_formats.h"
#include "asmie/asmie_model.h"
#include "asmie/asmie_platform.h"
#include "asmie/asmie_types.h"

/* ============================================================================
 * 0. Hard Security Limits (Prevent DoS / Overflow / Allocation Bombs)
 * ============================================================================ */

#define FMT_MAX_LAYERS         1024U
#define FMT_MAX_EXPERTS        2048U
#define FMT_MAX_SHARED_EXPERTS 256U
#define FMT_MAX_HEADS          1024U
#define FMT_MAX_HIDDEN_SIZE    262144U
#define FMT_MAX_INTERMEDIATE   1048576U
#define FMT_MAX_VOCAB_SIZE     2000000U
#define FMT_MAX_SEQ_LEN        16777216U
#define FMT_MAX_TENSORS        1000000U
#define FMT_MAX_KV_COUNT       1000000U
#define FMT_MAX_TOKEN_LEN      65535U
#define FMT_MAX_JSON_DEPTH     64
#define FMT_MAX_GGUF_DEPTH     16
#define FMT_MAX_GGUF_SKIP_OPS  4000000U
#define FMT_MAX_ONNX_DEPTH     16
#define FMT_MAX_ONNX_NODES     1000000U
#define FMT_MAX_COMPANION_FILE (UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024))
#if ASMIE_PTR_SIZE >= 8
#define FMT_MAX_META_ARENA_BYTES ((size_t)UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024))
#else
#define FMT_MAX_META_ARENA_BYTES ((size_t)512U * 1024U * 1024U)
#endif

/* ============================================================================
 * 1. Freestanding Memory & String Primitives (Zero libc Dependency)
 * ============================================================================ */

ASMIE_INLINE void fmt_memset(void *dst, uint8_t val, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    size_t i;
    for (i = 0U; i < n; ++i) {
        p[i] = val;
    }
}

ASMIE_INLINE void fmt_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    size_t i;
    for (i = 0U; i < n; ++i) {
        d[i] = s[i];
    }
}

ASMIE_INLINE int fmt_memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    size_t i;
    for (i = 0U; i < n; ++i) {
        if (pa[i] != pb[i]) {
            return (pa[i] < pb[i]) ? -1 : 1;
        }
    }
    return 0;
}

ASMIE_INLINE size_t fmt_strlen(const char *s) {
    size_t n = 0U;
    if (!s) {
        return 0U;
    }
    while (s[n] != '\0') {
        ++n;
    }
    return n;
}

ASMIE_INLINE int fmt_strcmp(const char *a, const char *b) {
    size_t i = 0U;
    while (a[i] != '\0' && a[i] == b[i]) {
        ++i;
    }
    return (int)(unsigned char)a[i] - (int)(unsigned char)b[i];
}

ASMIE_INLINE int fmt_strncmp(const char *a, const char *b, size_t n) {
    size_t i;
    for (i = 0U; i < n; ++i) {
        if (a[i] != b[i] || a[i] == '\0') {
            return (int)(unsigned char)a[i] - (int)(unsigned char)b[i];
        }
    }
    return 0;
}

ASMIE_INLINE char fmt_tolower(char c) {
    if (c >= 'A' && c <= 'Z') {
        return (char)(c + ('a' - 'A'));
    }
    return c;
}

ASMIE_INLINE int fmt_strcasecmp(const char *a, const char *b) {
    size_t i = 0U;
    while (a[i] != '\0' && fmt_tolower(a[i]) == fmt_tolower(b[i])) {
        ++i;
    }
    return (int)(unsigned char)fmt_tolower(a[i]) - (int)(unsigned char)fmt_tolower(b[i]);
}

ASMIE_INLINE int fmt_str_has_prefix(const char *s, const char *prefix) {
    size_t i = 0U;
    while (prefix[i] != '\0') {
        if (s[i] != prefix[i]) {
            return 0;
        }
        ++i;
    }
    return 1;
}

ASMIE_INLINE int fmt_str_has_suffix(const char *s, const char *suffix) {
    size_t slen = fmt_strlen(s);
    size_t plen = fmt_strlen(suffix);
    if (plen > slen) {
        return 0;
    }
    return fmt_memcmp(s + (slen - plen), suffix, plen) == 0;
}

/* ============================================================================
 * 2. Checked Arithmetic, Alignment & Endian-Safe Little-Endian Decoders
 * ============================================================================ */

ASMIE_INLINE int fmt_u64_add_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

ASMIE_INLINE int fmt_u64_mul_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0U && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

ASMIE_INLINE int fmt_size_add_checked(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

ASMIE_INLINE int fmt_size_mul_checked(size_t a, size_t b, size_t *out) {
    if (a != 0U && b > SIZE_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

ASMIE_INLINE int fmt_u64_to_size(uint64_t v, size_t *out) {
    if (v > (uint64_t)SIZE_MAX) {
        return 0;
    }
    *out = (size_t)v;
    return 1;
}

ASMIE_INLINE uint64_t fmt_align_up_u64(uint64_t val, uint64_t align) {
    if (align <= 1U) {
        return val;
    }
    return (val + (align - 1U)) & ~(align - 1U);
}

ASMIE_INLINE int fmt_align_up_u64_checked(uint64_t val, uint64_t align, uint64_t *out) {
    if (align <= 1U) {
        *out = val;
        return 1;
    }
    if (val > UINT64_MAX - (align - 1U)) {
        return 0;
    }
    *out = (val + (align - 1U)) & ~(align - 1U);
    return 1;
}

ASMIE_INLINE int fmt_u32_mul_checked(uint32_t a, uint32_t b, uint32_t *out) {
    uint64_t p = (uint64_t)a * (uint64_t)b;
    if (p > (uint64_t)UINT32_MAX) {
        return 0;
    }
    *out = (uint32_t)p;
    return 1;
}

ASMIE_INLINE int fmt_f32_is_finite(float f) {
    uint32_t bits = asmie_f32_to_bits(f);
    return ((bits & UINT32_C(0x7F800000)) != UINT32_C(0x7F800000));
}

ASMIE_INLINE int fmt_f32_is_pos_finite(float f) {
    uint32_t bits = asmie_f32_to_bits(f);
    return (bits > 0U && bits < UINT32_C(0x7F800000));
}

ASMIE_INLINE uint16_t fmt_read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

ASMIE_INLINE uint32_t fmt_read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

ASMIE_INLINE int32_t fmt_read_i32_le(const uint8_t *p) {
    return (int32_t)fmt_read_u32_le(p);
}

ASMIE_INLINE uint64_t fmt_read_u64_le(const uint8_t *p) {
    return (uint64_t)fmt_read_u32_le(p) |
           ((uint64_t)fmt_read_u32_le(p + 4) << 32);
}

ASMIE_INLINE float fmt_read_f32_le(const uint8_t *p) {
    return asmie_bits_to_f32(fmt_read_u32_le(p));
}

ASMIE_INLINE double fmt_read_f64_le(const uint8_t *p) {
    union {
        uint64_t u;
        double   d;
    } cvt;
    cvt.u = fmt_read_u64_le(p);
    return cvt.d;
}

ASMIE_INLINE void fmt_write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

ASMIE_INLINE void fmt_write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

ASMIE_INLINE void fmt_write_u64_le(uint8_t *p, uint64_t v) {
    fmt_write_u32_le(p, (uint32_t)(v & UINT64_C(0xFFFFFFFF)));
    fmt_write_u32_le(p + 4, (uint32_t)((v >> 32) & UINT64_C(0xFFFFFFFF)));
}

ASMIE_INLINE void fmt_write_f32_le(uint8_t *p, float f) {
    fmt_write_u32_le(p, asmie_f32_to_bits(f));
}

/* ============================================================================
 * 3. Safe IO & Freestanding Bump Arena Helpers
 * ============================================================================ */

ASMIE_INLINE asmie_status_t fmt_io_read_exact(const asmie_io_t *io, uint64_t offset,
                                              void *dst, size_t len) {
    if (!io || (!dst && len > 0U)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (len == 0U) {
        return ASMIE_OK;
    }
    if ((uint64_t)len > io->size || offset > io->size - (uint64_t)len) {
        return ASMIE_ERR_BOUNDS;
    }
    if (io->map_ptr != NULL) {
        const void *p = io->map_ptr(io->ctx, offset, len);
        if (p != NULL) {
            fmt_memcpy(dst, p, len);
            return ASMIE_OK;
        }
    }
    if (io->read_at == NULL) {
        return ASMIE_ERR_IO;
    }
    {
        uint8_t *out = (uint8_t *)dst;
        size_t done = 0U;
        while (done < len) {
            int64_t got = io->read_at(io->ctx, offset + (uint64_t)done,
                                      out + done, len - done);
            if (got <= 0 || (uint64_t)got > (uint64_t)(len - done)) {
                return ASMIE_ERR_IO;
            }
            done += (size_t)got;
        }
    }
    return ASMIE_OK;
}

ASMIE_INLINE const void *fmt_io_map_or_null(const asmie_io_t *io, uint64_t offset,
                                            size_t len) {
    if (!io || io->map_ptr == NULL) {
        return NULL;
    }
    if ((uint64_t)len > io->size || offset > io->size - (uint64_t)len) {
        return NULL;
    }
    return io->map_ptr(io->ctx, offset, len);
}

ASMIE_INLINE void fmt_arena_init(asmie_arena_t *a, void *buf, size_t cap, uint32_t flags) {
    a->base = (uint8_t *)buf;
    a->capacity = cap;
    a->offset = 0U;
    a->high_water = 0U;
    a->flags = flags;
    a->reserved = 0U;
}

ASMIE_INLINE void *fmt_arena_alloc(asmie_arena_t *a, size_t size_bytes, size_t align) {
    uintptr_t base_addr;
    uintptr_t cur_addr;
    uintptr_t aligned_addr;
    size_t start_off;
    size_t end_off;

    if (!a || !a->base || a->offset > a->capacity) {
        return NULL;
    }
    if (align == 0U) {
        align = 8U;
    }
    if (!asmie_is_pow2(align)) {
        return NULL;
    }
    base_addr = (uintptr_t)a->base;
    cur_addr = base_addr + a->offset;
    if (cur_addr < base_addr || cur_addr > UINTPTR_MAX - (align - 1U)) {
        return NULL;
    }
    aligned_addr = (cur_addr + (align - 1U)) & ~(uintptr_t)(align - 1U);
    start_off = (size_t)(aligned_addr - base_addr);
    if (start_off > a->capacity || size_bytes > a->capacity - start_off) {
        return NULL;
    }
    end_off = start_off + size_bytes;
    a->offset = end_off;
    if (end_off > a->high_water) {
        a->high_water = end_off;
    }
    return (void *)(a->base + start_off);
}

ASMIE_INLINE void *fmt_arena_calloc(asmie_arena_t *a, size_t size_bytes, size_t align) {
    void *p = fmt_arena_alloc(a, size_bytes, align);
    if (p && size_bytes > 0U) {
        fmt_memset(p, 0U, size_bytes);
    }
    return p;
}

/* ============================================================================
 * 4. Shared Declarations Implemented in format_dispatch.c
 * ============================================================================ */

/* Freestanding IEEE 802.3 CRC32 (matches Python zlib.crc32 bit-for-bit) */
uint32_t fmt_crc32_update(uint32_t crc, const uint8_t *data, size_t len);
uint32_t fmt_crc32_compute(const uint8_t *data, size_t len);

/* Internal streaming SHA-256 context (implemented in format_crypto.c) */
typedef struct fmt_sha256_ctx_s {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t  buf[64];
    size_t   buf_len;
} fmt_sha256_ctx_t;

void fmt_sha256_init(fmt_sha256_ctx_t *ctx);
ASMIE_NOINLINE void fmt_sha256_update(fmt_sha256_ctx_t *ctx, const uint8_t *data, size_t len);
void fmt_sha256_final(fmt_sha256_ctx_t *ctx, uint8_t out_digest[32]);

ASMIE_INLINE int fmt_has_non_zero_sha256(const uint8_t digest[32]) {
    uint8_t acc = 0U;
    size_t i;
    for (i = 0U; i < 32U; ++i) {
        acc |= digest[i];
    }
    return (acc != 0U) ? 1 : 0;
}

/* FNV-1a 64-bit string hash */
uint64_t fmt_fnv1a_64(const char *data, size_t len);

/* Tensor byte footprint & stride helpers (freestanding, overflow-checked) */
size_t   fmt_dtype_row_bytes(asmie_dtype_t dtype, uint32_t ne0);
int      fmt_tensor_nbytes_checked(asmie_dtype_t dtype, uint32_t n_dims,
                                   const uint32_t ne[4], uint64_t *bytes_out);
uint64_t fmt_tensor_nbytes(asmie_dtype_t dtype, uint32_t n_dims, const uint32_t ne[4]);
void     fmt_tensor_setup(asmie_tensor_t *t, asmie_dtype_t dtype,
                          uint32_t n_dims, const uint32_t ne[4],
                          uint32_t flags, void *data,
                          uint64_t io_offset, uint64_t io_bytes);

/* Bind tensor into model / model->layers[layer_idx] by canonical role */
asmie_status_t fmt_bind_tensor_role(asmie_model_t *model,
                                    asmie_tensor_role_t role,
                                    uint16_t layer_idx,
                                    uint16_t expert_idx,
                                    int is_shared_expert,
                                    const asmie_tensor_t *tensor);

/* Finalize inferred hyperparams, layer types, and tied lm_head */
void fmt_finalize_model_config(asmie_model_t *model);

/* Validate final model configuration invariants (no div-by-zero / impossible dims) */
asmie_status_t fmt_validate_model_config(const asmie_model_t *model);

/* Shared hosted-only helpers (config.json, tokenizer.bin, tokenizer.json, file I/O) */
#if !ASMIE_FREESTANDING
/* Architecture name -> default config presets */
asmie_arch_type_t fmt_arch_from_name(const char *name);
void fmt_apply_arch_defaults(asmie_model_config_t *cfg, asmie_arch_type_t arch);

/* Universal canonical tensor-name mapper (GGUF / HF SafeTensors / GPT-2 / ONNX) */
asmie_tensor_role_t fmt_map_tensor_name_to_role(const char *name,
                                                uint16_t *layer_out,
                                                uint16_t *expert_out,
                                                int *is_shared_expert_out);

/* Security validator: rejects absolute paths, drive letters, '..', control chars */
int fmt_is_safe_rel_path(const char *rel_path);

asmie_status_t fmt_read_entire_file(const char *path, uint8_t **data_out, size_t *size_out);

/* Parse HuggingFace config.json into cfg + optional bos/eos/pad ids */
asmie_status_t fmt_load_config_json_file(const char *path,
                                         asmie_model_config_t *cfg,
                                         int32_t *bos_out,
                                         int32_t *eos_out,
                                         int32_t *pad_out);

/* Pre-parsed external tokenizer intermediate representation (for single-arena sizing) */
typedef struct fmt_parsed_vocab_s {
    asmie_tok_type_t type;
    uint32_t         vocab_size;
    int32_t          bos_id;
    int32_t          eos_id;
    int32_t          pad_id;
    int32_t          unk_id;
    int32_t          eot_id;
    uint32_t         n_merges;
    uint32_t         string_blob_bytes;
    uint32_t         merges_blob_bytes;
    uint32_t        *offsets;
    uint16_t        *lens;
    float           *scores;
    char            *string_blob;
    char            *merges_blob;
} fmt_parsed_vocab_t;

void fmt_parsed_vocab_free(fmt_parsed_vocab_t *pv);
size_t fmt_parsed_vocab_arena_bytes(const fmt_parsed_vocab_t *pv);
asmie_status_t fmt_parsed_vocab_commit(const fmt_parsed_vocab_t *pv,
                                       asmie_arena_t *arena,
                                       asmie_tokenizer_t *tok_out);
asmie_status_t fmt_load_external_tokenizer_file(const char *path,
                                                uint32_t expected_vocab,
                                                fmt_parsed_vocab_t *out);

/* Compute arena size for layers + experts + shared experts (overflow-checked) */
int fmt_calc_layers_arena_bytes_checked(const asmie_model_config_t *cfg, size_t *out);
asmie_status_t fmt_alloc_model_layers(asmie_model_t *model);

/* Minimal zero-dep JSON scanner primitives shared by SafeTensors & config/tokenizer */
typedef struct fmt_json_cursor_s {
    const char *p;
    const char *end;
} fmt_json_cursor_t;

void fmt_json_skip_ws(fmt_json_cursor_t *c);
int  fmt_json_expect_char(fmt_json_cursor_t *c, char ch);
int  fmt_json_read_string(fmt_json_cursor_t *c, char *out, size_t out_cap, size_t *out_len);
int  fmt_json_read_i64(fmt_json_cursor_t *c, int64_t *out);
int  fmt_json_read_f64(fmt_json_cursor_t *c, double *out);
int  fmt_json_read_bool(fmt_json_cursor_t *c, int *out);
int  fmt_json_skip_value(fmt_json_cursor_t *c);

/* Helper to resolve a relative path next to a base file path */
int fmt_join_dir_path(const char *base_file_path, const char *filename,
                      char *out, size_t out_cap);
#endif /* !ASMIE_FREESTANDING */

#endif /* ASMIE_FORMATS_INTERNAL_H */
