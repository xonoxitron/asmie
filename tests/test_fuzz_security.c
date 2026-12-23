/*
 * ASMIE - Assembly Inference Engine
 * tests/test_fuzz_security.c - Adversarial Security, Malformed Input, Overflow &
 *                              Leak-Free Error-Path Hardening Suite
 *
 * Hammers ALL 5 format parsers (.asmie v1, GGUF v2/v3, SafeTensors, ONNX protobuf,
 * llama2.c v0/v1/v2) + asmie_format_probe() + asmie_io_from_memory() with 150+
 * adversarial, truncated, integer-overflow, divide-by-zero, bad-CRC, deep-nesting,
 * path-traversal, and deterministic mutation payloads.
 *
 * Designed to pass with ZERO crashes, ZERO ASan/UBSan violations, and ZERO LSan leaks.
 */

#include "test_compat.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asmie/asmie.h"

/* ============================================================================
 * Harness & Helpers
 * ============================================================================ */

static int g_run  = 0;
static int g_fail = 0;

#define CHECK_COND(cond, fmt, ...)                                             \
    do {                                                                       \
        g_run++;                                                               \
        if (!(cond)) {                                                         \
            g_fail++;                                                          \
            fprintf(stderr, "  [FAIL] %s:%d: " fmt "\n",                       \
                    __FILE__, __LINE__, __VA_ARGS__);                          \
        }                                                                      \
    } while (0)

#define CHECK_MSG(cond, msg)                                                   \
    do {                                                                       \
        g_run++;                                                               \
        if (!(cond)) {                                                         \
            g_fail++;                                                          \
            fprintf(stderr, "  [FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);  \
        }                                                                      \
    } while (0)

static uint64_t g_rng = UINT64_C(0xA5A55A5AF00DFACE);

static uint64_t rng_u64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * UINT64_C(2685821657736338717);
}

static void wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void wr_u64(uint8_t *p, uint64_t v) {
    wr_u32(p, (uint32_t)(v & UINT64_C(0xFFFFFFFF)));
    wr_u32(p + 4, (uint32_t)(v >> 32));
}

/* ============================================================================
 * Deterministic Crash-Shrinking Minimizer (Delta-Debugging + Byte-Zeroing)
 * ============================================================================ */

typedef int (*fuzz_pred_fn)(const uint8_t *buf, size_t len, const void *ctx);

/*
 * Deterministically shrinks a failing/triggering payload `buf[0..len)` in-place:
 *   1. Power-of-two chunk deletion (`chunk = len/2` down to `1`)
 *   2. Single-byte zeroing pass to strip non-essential byte values
 * Returns minimized length (<= len), bounded by `max_evals` predicate calls.
 */
static size_t fuzz_shrink_repro(uint8_t *buf, size_t len,
                                fuzz_pred_fn pred, const void *ctx,
                                size_t max_evals) {
    if (buf == NULL || len <= 1U || pred == NULL) {
        return len;
    }
    uint8_t *tmp = (uint8_t *)malloc(len);
    if (tmp == NULL) {
        return len;
    }

    size_t evals = 0U;
    size_t cur_len = len;

    /* Pass 1: Binary-granularity chunk deletion (ddmin) */
    for (size_t chunk = cur_len / 2U; chunk >= 1U && evals < max_evals; chunk /= 2U) {
        size_t pos = 0U;
        while (pos + chunk <= cur_len && cur_len > 1U && evals < max_evals) {
            size_t cand_len = cur_len - chunk;
            if (cand_len == 0U) {
                break;
            }
            if (pos > 0U) {
                memcpy(tmp, buf, pos);
            }
            if (pos + chunk < cur_len) {
                memcpy(tmp + pos, buf + pos + chunk, cur_len - (pos + chunk));
            }
            evals++;
            if (pred(tmp, cand_len, ctx) != 0) {
                memcpy(buf, tmp, cand_len);
                cur_len = cand_len;
                /* Stay at same `pos` to greedily delete adjacent redundant chunks */
            } else {
                pos += chunk;
            }
        }
    }

    /* Pass 2: Single-byte zeroing pass for canonical minimal witness */
    for (size_t i = 0U; i < cur_len && evals < max_evals; i++) {
        if (buf[i] == 0U) {
            continue;
        }
        uint8_t saved = buf[i];
        buf[i] = 0U;
        evals++;
        if (pred(buf, cur_len, ctx) == 0) {
            buf[i] = saved;
        }
    }

    free(tmp);
    return cur_len;
}

static void fuzz_dump_minimized(const char *label, const uint8_t *buf, size_t len) {
    fprintf(stderr, "    [SHRINK] %s minimal reproducer (%zu bytes): ", label, len);
    size_t show = (len < 64U) ? len : 64U;
    for (size_t i = 0U; i < show; i++) {
        fprintf(stderr, "%02x", (unsigned int)buf[i]);
    }
    if (len > show) {
        fprintf(stderr, "...");
    }
    fprintf(stderr, "\n");
}

typedef struct fuzz_accept_ctx_s {
    asmie_format_t fmt;
    int            use_static_meta;
} fuzz_accept_ctx_t;

static int fuzz_unexpected_accept_pred(const uint8_t *buf, size_t len, const void *u) {
    const fuzz_accept_ctx_t *fc = (const fuzz_accept_ctx_t *)u;
    asmie_io_t io;
    memset(&io, 0, sizeof(io));
    if (asmie_io_from_memory(&io, buf, len,
                             ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) != ASMIE_OK) {
        return 0;
    }
    static uint8_t meta_buf[16384];
    asmie_load_options_t opts = asmie_load_default_options();
    opts.format     = fc->fmt;
    opts.verify_crc = 1U;
    if (fc->use_static_meta) {
        opts.meta_buf       = meta_buf;
        opts.meta_buf_bytes = sizeof(meta_buf);
    }
    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_io(&model, &io, &opts);
    asmie_model_free(&model);
    asmie_io_close(&io);
    return (st == ASMIE_OK) ? 1 : 0;
}

/*
 * Feed an untrusted buffer to the requested loader (or AUTO) and assert:
 *   - No crash / ASan / UBSan
 *   - If `must_reject`, loader MUST return != ASMIE_OK (and shrinks reproducer on failure!)
 *   - Always cleans up via asmie_model_free() & asmie_io_close() (0 leaks!)
 */
static void fuzz_feed(const uint8_t *buf, size_t len, asmie_format_t fmt,
                      int must_reject, const char *label) {
    asmie_io_t io;
    memset(&io, 0, sizeof(io));
    asmie_status_t iost = asmie_io_from_memory(&io, buf, len,
                                               ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP);
    if (iost != ASMIE_OK) {
        /* 0-byte or NULL io cleanly rejected by io_from_memory */
        g_run++;
        return;
    }

    /* Always exercise magic probe too */
    (void)asmie_format_probe(&io);

    asmie_load_options_t opts = asmie_load_default_options();
    opts.format     = fmt;
    opts.verify_crc = 1U;

    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_io(&model, &io, &opts);
    if (must_reject) {
        CHECK_COND(st != ASMIE_OK, "[%s] malicious payload unexpectedly succeeded!", label);
        if (st == ASMIE_OK && buf != NULL && len > 0U) {
            uint8_t *copy = (uint8_t *)malloc(len);
            if (copy != NULL) {
                memcpy(copy, buf, len);
                fuzz_accept_ctx_t fc;
                fc.fmt             = fmt;
                fc.use_static_meta = 0;
                size_t min_len = fuzz_shrink_repro(copy, len, fuzz_unexpected_accept_pred, &fc, 512U);
                fuzz_dump_minimized(label, copy, min_len);
                free(copy);
            }
        }
    } else {
        g_run++;
    }
    asmie_model_free(&model);
    asmie_io_close(&io);
}

/* Also exercise static zero-malloc meta_buf path on native .asmie attacks */
static void fuzz_feed_native_static(const uint8_t *buf, size_t len, const char *label) {
    asmie_io_t io;
    memset(&io, 0, sizeof(io));
    if (asmie_io_from_memory(&io, buf, len, ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) != ASMIE_OK) {
        g_run++;
        return;
    }
    static uint8_t meta_buf[16384];
    asmie_load_options_t opts = asmie_load_default_options();
    opts.format         = ASMIE_FMT_ASMIE;
    opts.verify_crc     = 1U;
    opts.meta_buf       = meta_buf;
    opts.meta_buf_bytes = sizeof(meta_buf);

    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_io(&model, &io, &opts);
    CHECK_COND(st != ASMIE_OK, "[%s:static] malicious .asmie unexpectedly succeeded!", label);
    if (st == ASMIE_OK && buf != NULL && len > 0U) {
        uint8_t *copy = (uint8_t *)malloc(len);
        if (copy != NULL) {
            memcpy(copy, buf, len);
            fuzz_accept_ctx_t fc;
            fc.fmt             = ASMIE_FMT_ASMIE;
            fc.use_static_meta = 1;
            size_t min_len = fuzz_shrink_repro(copy, len, fuzz_unexpected_accept_pred, &fc, 512U);
            fuzz_dump_minimized(label, copy, min_len);
            free(copy);
        }
    }
    asmie_model_free(&model);
    asmie_io_close(&io);
}

/* ============================================================================
 * 1. Generic Truncated / Empty / NULL / Random Noise Payloads
 * ============================================================================ */

static void test_generic_malformed(void) {
    printf("  [FUZZ 1/7] Generic empty, truncated, NULL, all-zero, all-0xFF & random blobs...\n");

    /* NULL API arguments */
    asmie_model_t m;
    memset(&m, 0, sizeof(m));
    CHECK_MSG(asmie_format_probe(NULL) == ASMIE_FMT_AUTO, "probe(NULL) should return AUTO");
    CHECK_MSG(asmie_model_load_io(NULL, NULL, NULL) != ASMIE_OK, "load_io(NULL) must fail");
    CHECK_MSG(asmie_model_load_file(&m, "/nonexistent/asmie/path.gguf", NULL) != ASMIE_OK,
              "load_file nonexistent must fail");
    CHECK_MSG(asmie_model_load_file(&m, "", NULL) != ASMIE_OK, "load_file empty path must fail");

    /* Tiny buffers: 0, 1, 2, 3, 4, 7, 8, 15, 16, 27, 28, 31, 63, 64 bytes */
    static const size_t tiny_lens[] = {0, 1, 2, 3, 4, 7, 8, 15, 16, 27, 28, 31, 63, 64};
    uint8_t zero_buf[64];
    uint8_t ff_buf[64];
    memset(zero_buf, 0x00, sizeof(zero_buf));
    memset(ff_buf,   0xFF, sizeof(ff_buf));

    static const asmie_format_t fmts[] = {
        ASMIE_FMT_AUTO, ASMIE_FMT_ASMIE, ASMIE_FMT_GGUF,
        ASMIE_FMT_SAFETENSORS, ASMIE_FMT_ONNX, ASMIE_FMT_LLAMA2C
    };
    for (size_t fi = 0; fi < sizeof(fmts) / sizeof(fmts[0]); fi++) {
        for (size_t li = 0; li < sizeof(tiny_lens) / sizeof(tiny_lens[0]); li++) {
            fuzz_feed(zero_buf, tiny_lens[li], fmts[fi], 1, "zero-tiny");
            fuzz_feed(ff_buf,   tiny_lens[li], fmts[fi], 1, "ff-tiny");
        }
    }

    /* 32 deterministic random blobs across all 5 formats */
    uint8_t rnd[512];
    for (int seed = 0; seed < 32; seed++) {
        size_t len = 1U + (size_t)(rng_u64() % sizeof(rnd));
        for (size_t i = 0; i < len; i++) rnd[i] = (uint8_t)(rng_u64() & 0xFFU);
        for (size_t fi = 0; fi < sizeof(fmts) / sizeof(fmts[0]); fi++) {
            fuzz_feed(rnd, len, fmts[fi], 0, "random-noise");
        }
    }
}

/* ============================================================================
 * 2. Native `.asmie` v1 Adversarial Payloads
 * ============================================================================ */

static void build_base_asmie_buf(uint8_t buf[512]) {
    memset(buf, 0, 512);
    asmie_file_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0]            = 'A';
    hdr.magic[1]            = 'S';
    hdr.magic[2]            = 'M';
    hdr.magic[3]            = 'I';
    hdr.version             = ASMIE_NATIVE_VERSION;
    hdr.header_size         = 64U;
    hdr.flags               = ASMIE_FILE_FLAG_XIP_READY;
    hdr.tensor_align        = 64U;
    hdr.n_tensors           = 1U;
    hdr.hparams_offset      = 64U;
    hdr.tensor_table_offset = 192U;
    hdr.hparams_size        = 128U;
    hdr.data_offset         = 320U;
    hdr.total_file_size     = 512U;
    memcpy(buf, &hdr, sizeof(hdr));

    asmie_file_hparams_t hp;
    memset(&hp, 0, sizeof(hp));
    hp.arch              = ASMIE_ARCH_LLAMA;
    hp.vocab_size        = 16U;
    hp.hidden_size       = 32U;
    hp.intermediate_size = 64U;
    hp.n_layers          = 1U;
    hp.n_heads           = 2U;
    hp.n_kv_heads        = 2U;
    hp.head_dim          = 16U;
    hp.max_seq_len       = 32U;
    memcpy(buf + 64, &hp, sizeof(hp));

    asmie_file_tensor_desc_t td;
    memset(&td, 0, sizeof(td));
    td.role        = ASMIE_ROLE_OUT_NORM_W;
    td.layer_idx   = ASMIE_LAYER_NONE;
    td.expert_idx  = ASMIE_EXPERT_NONE;
    td.dtype       = ASMIE_DTYPE_F32;
    td.n_dims      = 1U;
    td.ne[0]       = 32U;
    td.data_offset = 320U;
    td.data_size   = 128U;
    memcpy(buf + 192, &td, sizeof(td));
}

static void test_asmie_adversarial(void) {
    printf("  [FUZZ 2/7] Native .asmie v1 adversarial header/overflow/div0/vocab/CRC attacks...\n");

    uint8_t buf[512];

    /* Wrong version */
    build_base_asmie_buf(buf);
    wr_u16(buf + 4, 99U);
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-bad-ver");

    /* Wrong header_size */
    build_base_asmie_buf(buf);
    wr_u16(buf + 6, 32U);
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-bad-hdrsz");

    /* tensor_align == 0 (div-by-zero / align bug!) & non-pow2 == 3 */
    build_base_asmie_buf(buf);
    wr_u32(buf + 12, 0U);
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-align-0");
    fuzz_feed_native_static(buf, sizeof(buf), "asmie-align-0");

    build_base_asmie_buf(buf);
    wr_u32(buf + 12, 3U);
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-align-3");

    /* n_tensors overflow (0xFFFFFFFF * 64 wraps 32-bit/64-bit!) */
    build_base_asmie_buf(buf);
    wr_u32(buf + 16, UINT32_C(0xFFFFFFFF));
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-ntensors-overflow");
    fuzz_feed_native_static(buf, sizeof(buf), "asmie-ntensors-overflow");

    /* hparams_offset past EOF */
    build_base_asmie_buf(buf);
    wr_u32(buf + 20, 480U);
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-hparams-oob");

    /* tensor_table_offset past EOF */
    build_base_asmie_buf(buf);
    wr_u32(buf + 24, 500U);
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-ttab-oob");

    /* total_file_size > actual io.size */
    build_base_asmie_buf(buf);
    wr_u64(buf + 56, UINT64_C(0x7FFFFFFFFFFFFFFF));
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-total-size-huge");

    /* Bad CRC32 flag set with wrong checksum */
    build_base_asmie_buf(buf);
    wr_u32(buf + 8, ASMIE_FILE_FLAG_HAS_CRC32);
    wr_u32(buf + 28, UINT32_C(0xDEADBEEF));
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-bad-crc32");

    /* Divide-by-zero hyperparams: hidden_size=0, n_heads=0, n_layers=0, vocab_size=0, huge n_layers */
    static const size_t hp_offs[] = {24, 28, 36, 40, 44};
    for (size_t i = 0; i < sizeof(hp_offs) / sizeof(hp_offs[0]); i++) {
        build_base_asmie_buf(buf);
        wr_u32(buf + 64 + hp_offs[i], 0U);
        fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-zero-hparam");
    }
    build_base_asmie_buf(buf);
    wr_u32(buf + 64 + 36, UINT32_C(0x7FFFFFFF)); /* huge n_layers */
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-huge-nlayers");
    fuzz_feed_native_static(buf, sizeof(buf), "asmie-huge-nlayers");

    /* Tensor descriptor attacks: offset+size wraparound, invalid dtype, n_dims=99, huge ne[], bad layer_idx */
    build_base_asmie_buf(buf);
    wr_u64(buf + 192 + 40, UINT64_C(0xFFFFFFFFFFFFFFF0));
    wr_u64(buf + 192 + 48, UINT64_C(128));
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-td-wraparound");

    build_base_asmie_buf(buf);
    wr_u16(buf + 192 + 14, 999U); /* invalid dtype */
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-td-bad-dtype");

    build_base_asmie_buf(buf);
    wr_u32(buf + 192 + 20, 99U); /* n_dims = 99 */
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-td-bad-ndims");

    build_base_asmie_buf(buf);
    wr_u32(buf + 192 + 24, UINT32_C(0xFFFFFFFF));
    wr_u32(buf + 192 + 28, UINT32_C(0xFFFFFFFF));
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-td-ne-overflow");

    /* Truncated / OOB vocab section */
    build_base_asmie_buf(buf);
    wr_u32(buf + 8, ASMIE_FILE_FLAG_HAS_VOCAB);
    wr_u64(buf + 32, 320U);
    wr_u32(buf + 40, 192U);
    wr_u32(buf + 320 + 4, UINT32_C(0x0FFFFFFF)); /* huge vocab_size in vocab header */
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_ASMIE, 1, "asmie-vocab-huge");

    /* Static meta_buf too tiny (16 bytes) must cleanly fail with OOM, not corrupt memory */
    build_base_asmie_buf(buf);
    {
        asmie_io_t io;
        asmie_io_from_memory(&io, buf, sizeof(buf), ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP);
        uint8_t tiny_meta[16];
        asmie_load_options_t opts = asmie_load_default_options();
        opts.format         = ASMIE_FMT_ASMIE;
        opts.meta_buf       = tiny_meta;
        opts.meta_buf_bytes = sizeof(tiny_meta);
        asmie_model_t model;
        memset(&model, 0, sizeof(model));
        CHECK_MSG(asmie_model_load_io(&model, &io, &opts) != ASMIE_OK,
                  "tiny meta_buf must reject cleanly");
        asmie_model_free(&model);
        asmie_io_close(&io);
    }
}

/* ============================================================================
 * 3. GGUF v2/v3 Adversarial Payloads
 * ============================================================================ */

static void test_gguf_adversarial(void) {
    printf("  [FUZZ 3/7] GGUF v2/v3 adversarial versions, huge counts, nested array bombs & OOB strings...\n");

    uint8_t buf[512];

    /* Bad version (0, 1, 99) */
    static const uint32_t bad_vers[] = {0U, 1U, 99U};
    for (size_t i = 0; i < 3U; i++) {
        memset(buf, 0, sizeof(buf));
        memcpy(buf, "GGUF", 4);
        wr_u32(buf + 4, bad_vers[i]);
        fuzz_feed(buf, 64, ASMIE_FMT_GGUF, 1, "gguf-bad-ver");
    }

    /* Huge n_tensors & huge n_kv */
    memset(buf, 0, sizeof(buf));
    memcpy(buf, "GGUF", 4);
    wr_u32(buf + 4, 3U);
    wr_u64(buf + 8,  UINT64_C(0xFFFFFFFFFFFFFFFF)); /* n_tensors */
    wr_u64(buf + 16, 0U);
    fuzz_feed(buf, 64, ASMIE_FMT_GGUF, 1, "gguf-huge-ntensors");

    memset(buf, 0, sizeof(buf));
    memcpy(buf, "GGUF", 4);
    wr_u32(buf + 4, 3U);
    wr_u64(buf + 8,  0U);
    wr_u64(buf + 16, UINT64_C(0xFFFFFFFFFFFFFFFF)); /* n_kv */
    fuzz_feed(buf, 64, ASMIE_FMT_GGUF, 1, "gguf-huge-nkv");

    /* Truncated KV string claiming 0x7FFFFFFFFFFFFFFF bytes */
    memset(buf, 0, sizeof(buf));
    memcpy(buf, "GGUF", 4);
    wr_u32(buf + 4, 3U);
    wr_u64(buf + 8,  0U);
    wr_u64(buf + 16, 1U);
    wr_u64(buf + 24, UINT64_C(0x7FFFFFFFFFFFFFFF)); /* key length */
    fuzz_feed(buf, 64, ASMIE_FMT_GGUF, 1, "gguf-huge-keylen");

    /* Deeply nested GGUF_TYPE_ARRAY bomb (type 9 = ARRAY, len=1, elem_type=9, ...) */
    memset(buf, 0, sizeof(buf));
    memcpy(buf, "GGUF", 4);
    wr_u32(buf + 4, 3U);
    wr_u64(buf + 8,  0U);
    wr_u64(buf + 16, 1U);
    wr_u64(buf + 24, 1U); /* key len = 1 */
    buf[32] = 'a';
    size_t pos = 33;
    while (pos + 12 < sizeof(buf)) {
        wr_u32(buf + pos, 9U); /* GGUF_TYPE_ARRAY */
        pos += 4;
        if (pos + 12 >= sizeof(buf)) break;
        wr_u32(buf + pos, 9U); /* element type = ARRAY */
        wr_u64(buf + pos + 4, 1U); /* count = 1 */
        pos += 12;
    }
    fuzz_feed(buf, pos, ASMIE_FMT_GGUF, 1, "gguf-nested-array-bomb");

    /* Invalid KV type 99 */
    memset(buf, 0, sizeof(buf));
    memcpy(buf, "GGUF", 4);
    wr_u32(buf + 4, 3U);
    wr_u64(buf + 8,  0U);
    wr_u64(buf + 16, 1U);
    wr_u64(buf + 24, 1U);
    buf[32] = 'k';
    wr_u32(buf + 33, 99U);
    fuzz_feed(buf, 64, ASMIE_FMT_GGUF, 1, "gguf-bad-kvtype");

    /* Tensor info with n_dims=99 & huge dims */
    memset(buf, 0, sizeof(buf));
    memcpy(buf, "GGUF", 4);
    wr_u32(buf + 4, 3U);
    wr_u64(buf + 8,  1U); /* 1 tensor */
    wr_u64(buf + 16, 0U); /* 0 kv */
    wr_u64(buf + 24, 4U);
    memcpy(buf + 32, "test", 4);
    wr_u32(buf + 36, 99U); /* n_dims = 99 */
    fuzz_feed(buf, 128, ASMIE_FMT_GGUF, 1, "gguf-td-ndims-99");
}

/* ============================================================================
 * 4. SafeTensors Adversarial Payloads
 * ============================================================================ */

static void test_safetensors_adversarial(void) {
    printf("  [FUZZ 4/7] SafeTensors adversarial header lengths, JSON nesting & offset wraps...\n");

    uint8_t buf[512];

    /* hdr_len == 0, hdr_len == UINT64_MAX (8 + hdr_len wraps!), hdr_len > file_size */
    static const uint64_t bad_hlens[] = {0U, UINT64_C(0xFFFFFFFFFFFFFFFF), UINT64_C(0xFFFFFFFFFFFFFFF8), 999999U};
    for (size_t i = 0; i < 4U; i++) {
        memset(buf, 0, sizeof(buf));
        wr_u64(buf, bad_hlens[i]);
        buf[8] = '{';
        fuzz_feed(buf, 64, ASMIE_FMT_SAFETENSORS, 1, "st-bad-hdrlen");
    }

    /* Malformed JSON payloads */
    static const char *bad_jsons[] = {
        "{",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[100,50]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":[0,999999999]}}",
        "{\"w\":{\"dtype\":\"F32\",\"shape\":[1000000000,1000000000],\"data_offsets\":[0,4]}}",
        "{\"w\":{\"dtype\":\"BOGUS99\",\"shape\":[4],\"data_offsets\":[0,16]}}",
        "{\"w\":\"not_an_object\"}",
        "{\"a\":[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[",
        "{\"unterminated_str\": \"hello\\u12",
    };
    for (size_t i = 0; i < sizeof(bad_jsons) / sizeof(bad_jsons[0]); i++) {
        size_t jl = strlen(bad_jsons[i]);
        memset(buf, 0, sizeof(buf));
        wr_u64(buf, (uint64_t)jl);
        memcpy(buf + 8, bad_jsons[i], jl);
        fuzz_feed(buf, 8U + jl + 16U, ASMIE_FMT_SAFETENSORS, 1, "st-bad-json");
    }
}

/* ============================================================================
 * 5. ONNX Protobuf Adversarial Payloads (Varint Shift UB, Nesting, Path Traversal)
 * ============================================================================ */

static void test_onnx_adversarial(void) {
    printf("  [FUZZ 5/7] ONNX protobuf varint overflow, invalid wire types & external_data path traversal...\n");

    uint8_t buf[512];

    /* 1. Runaway 20-byte varint (shift >= 64 UB check!) */
    memset(buf, 0, sizeof(buf));
    buf[0] = 0x08; /* field 1, varint */
    memset(buf + 1, 0x80, 20);
    buf[21] = 0x01;
    fuzz_feed(buf, 32, ASMIE_FMT_ONNX, 1, "onnx-varint-overflow");

    /* 2. Invalid wire types 6 & 7 */
    buf[0] = (1U << 3) | 6U;
    fuzz_feed(buf, 16, ASMIE_FMT_ONNX, 1, "onnx-wiretype-6");
    buf[0] = (1U << 3) | 7U;
    fuzz_feed(buf, 16, ASMIE_FMT_ONNX, 1, "onnx-wiretype-7");

    /* 3. Length-delimited field claiming 0x7FFFFFFF bytes */
    buf[0] = (7U << 3) | 2U; /* GraphProto field 7, len-delim */
    buf[1] = 0xFF; buf[2] = 0xFF; buf[3] = 0xFF; buf[4] = 0xFF; buf[5] = 0x07;
    fuzz_feed(buf, 16, ASMIE_FMT_ONNX, 1, "onnx-huge-ldelim");

    /* 4. ONNX TensorProto with external_data path traversal ("../../../etc/passwd" & "/etc/passwd") */
    static const char *evil_paths[2] = {"../../../etc/passwd", "/etc/passwd"};
    for (int ep = 0; ep < 2; ep++) {
        const char *path = evil_paths[ep];
        size_t plen = strlen(path);

        /* Build StringStringEntryProto { key(1)="location", value(2)=evil_path } */
        uint8_t kv[128];
        size_t klen = 0;
        kv[klen++] = (1U << 3) | 2U; kv[klen++] = 8U;
        memcpy(kv + klen, "location", 8); klen += 8;
        kv[klen++] = (2U << 3) | 2U; kv[klen++] = (uint8_t)plen;
        memcpy(kv + klen, path, plen); klen += plen;

        /* Build TensorProto { dims(1)=4, data_type(2)=1(FLOAT), name(8)="token_embd.weight",
         *                     data_location(14)=1(EXTERNAL), external_data(13)=kv } */
        uint8_t tp[256];
        size_t tlen = 0;
        tp[tlen++] = (1U << 3) | 0U; tp[tlen++] = 4U;
        tp[tlen++] = (2U << 3) | 0U; tp[tlen++] = 1U;
        const char *tname = "token_embd.weight";
        tp[tlen++] = (8U << 3) | 2U; tp[tlen++] = (uint8_t)strlen(tname);
        memcpy(tp + tlen, tname, strlen(tname)); tlen += strlen(tname);
        tp[tlen++] = (14U << 3) | 0U; tp[tlen++] = 1U; /* EXTERNAL */
        tp[tlen++] = (13U << 3) | 2U; tp[tlen++] = (uint8_t)klen;
        memcpy(tp + tlen, kv, klen); tlen += klen;

        /* Wrap in GraphProto (initializer = field 5) inside ModelProto (ir_version=1, graph=7) */
        uint8_t gp[320];
        size_t glen = 0;
        gp[glen++] = (5U << 3) | 2U; gp[glen++] = (uint8_t)tlen;
        memcpy(gp + glen, tp, tlen); glen += tlen;

        size_t mlen = 0;
        buf[mlen++] = (1U << 3) | 0U; buf[mlen++] = 8U; /* ir_version = 8 */
        buf[mlen++] = (7U << 3) | 2U;
        if (glen < 128U) {
            buf[mlen++] = (uint8_t)glen;
        } else {
            buf[mlen++] = (uint8_t)((glen & 0x7FU) | 0x80U);
            buf[mlen++] = (uint8_t)(glen >> 7);
        }
        memcpy(buf + mlen, gp, glen); mlen += glen;

        /* Test via both in-memory load AND temporary file load (where external_data resolution runs!) */
        fuzz_feed(buf, mlen, ASMIE_FMT_ONNX, 1, "onnx-path-traversal-mem");

        char tmpp[512];
        if (asmie_test_mktemp_file(tmpp, sizeof(tmpp), "asmie_evil_onnx")) {
            FILE *fp = fopen(tmpp, "wb");
            if (fp) {
                (void)fwrite(buf, 1U, mlen, fp);
                fclose(fp);
            }
            asmie_model_t mod;
            memset(&mod, 0, sizeof(mod));
            asmie_load_options_t opts = asmie_load_default_options();
            opts.format = ASMIE_FMT_ONNX;
            asmie_status_t st = asmie_model_load_file(&mod, tmpp, &opts);
            CHECK_COND(st != ASMIE_OK, "ONNX external_data traversal '%s' was NOT rejected!", path);
            asmie_model_free(&mod);
            asmie_test_unlink(tmpp);
        }
    }
}

/* ============================================================================
 * 6. llama2.c (.bin v0 & ak42 v1/v2) Adversarial Payloads
 * ============================================================================ */

static void test_llama2c_adversarial(void) {
    printf("  [FUZZ 6/7] llama2.c (.bin v0 & ak42 v2) div0, INT32_MIN negation UB & overflow...\n");

    uint8_t buf[512];
    int32_t hdr[7];

    /* Zero dims / n_heads / n_kv_heads / n_layers / vocab / seq_len */
    for (int zf = 0; zf < 7; zf++) {
        hdr[0] = 64; hdr[1] = 128; hdr[2] = 2; hdr[3] = 4; hdr[4] = 2; hdr[5] = 64; hdr[6] = 32;
        hdr[zf] = 0;
        memset(buf, 0, sizeof(buf));
        memcpy(buf, hdr, sizeof(hdr));
        fuzz_feed(buf, sizeof(buf), ASMIE_FMT_LLAMA2C, 1, "llama2c-zero-field");
    }

    /* INT32_MIN vocab_size (unary negation -INT32_MIN is signed-overflow UB in C99!) */
    hdr[0] = 64; hdr[1] = 128; hdr[2] = 2; hdr[3] = 4; hdr[4] = 2; hdr[5] = INT32_MIN; hdr[6] = 32;
    memset(buf, 0, sizeof(buf));
    memcpy(buf, hdr, sizeof(hdr));
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_LLAMA2C, 1, "llama2c-int32min-vocab");

    /* n_kv_heads > n_heads */
    hdr[0] = 64; hdr[1] = 128; hdr[2] = 2; hdr[3] = 2; hdr[4] = 4; hdr[5] = 64; hdr[6] = 32;
    memset(buf, 0, sizeof(buf));
    memcpy(buf, hdr, sizeof(hdr));
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_LLAMA2C, 1, "llama2c-kvgtq");

    /* Huge dims overflowing size */
    hdr[0] = 0x10000000; hdr[1] = 0x10000000; hdr[2] = 1000; hdr[3] = 32; hdr[4] = 32; hdr[5] = 32000; hdr[6] = 4096;
    memset(buf, 0, sizeof(buf));
    memcpy(buf, hdr, sizeof(hdr));
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_LLAMA2C, 1, "llama2c-huge-dims");

    /* ak42 v2 with group_size = 0 (div-by-zero!) */
    memset(buf, 0, sizeof(buf));
    wr_u32(buf + 0, UINT32_C(0x616B3432)); /* "ak42" */
    wr_u32(buf + 4, 2U);                   /* version 2 */
    hdr[0] = 64; hdr[1] = 128; hdr[2] = 2; hdr[3] = 4; hdr[4] = 2; hdr[5] = 64; hdr[6] = 32;
    memcpy(buf + 8, hdr, sizeof(hdr));
    buf[36] = 1U;          /* shared_classifier */
    wr_u32(buf + 37, 0U);  /* group_size == 0! */
    fuzz_feed(buf, sizeof(buf), ASMIE_FMT_LLAMA2C, 1, "llama2c-ak42-gs0");
}

/* ============================================================================
 * 7. Systematic Truncation & Bit-Flip Sweep on Real Valid 5-Format Checkpoints
 * ============================================================================ */

static uint8_t *slurp(const char *path, size_t *sz_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *b = (uint8_t *)malloc((size_t)sz);
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) {
        free(b); fclose(f); return NULL;
    }
    fclose(f);
    *sz_out = (size_t)sz;
    return b;
}

static void test_valid_file_mutations(void) {
    printf("  [FUZZ 7/7] Systematic truncation & header bit-flip sweep across all 5 real formats...\n");

    const char *gen = asmie_test_locate_gen_models();
    if (!gen) {
        CHECK_MSG(0, "Could not locate tools/gen_test_models.py for mutation sweep");
        return;
    }

    char tmpl[512];
    char *tdir = asmie_test_mkdtemp(tmpl, sizeof(tmpl), "asmie_fuzz");
    if (!tdir) return;

    if (asmie_test_run_gen_models(gen, tdir, 1) != 0) {
        asmie_test_rm_rf(tdir);
        CHECK_MSG(0, "gen_test_models.py failed");
        return;
    }

    struct {
        const char    *fname;
        asmie_format_t fmt;
    } targets[] = {
        {"tiny_llama_f32.asmie",   ASMIE_FMT_ASMIE},
        {"bitnet_tq1_58.asmie",    ASMIE_FMT_ASMIE},
        {"tiny_llama.gguf",        ASMIE_FMT_GGUF},
        {"tiny_llama.safetensors", ASMIE_FMT_SAFETENSORS},
        {"tiny_llama.onnx",        ASMIE_FMT_ONNX},
        {"tiny_llama.bin",         ASMIE_FMT_LLAMA2C},
        {"tiny_llama_q80.bin",     ASMIE_FMT_LLAMA2C},
    };

    for (size_t ti = 0; ti < sizeof(targets) / sizeof(targets[0]); ti++) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", tdir, targets[ti].fname);
        size_t sz = 0;
        uint8_t *orig = slurp(path, &sz);
        CHECK_COND(orig != NULL && sz > 64U, "Failed reading %s", path);
        if (!orig) continue;

        /* Truncate at 8 points: EVERY truncated file MUST reject cleanly with 0 leaks! */
        size_t cuts[8];
        cuts[0] = 1U;
        cuts[1] = 16U;
        cuts[2] = 63U;
        cuts[3] = 128U;
        cuts[4] = 256U;
        cuts[5] = sz / 4U;
        cuts[6] = sz / 2U;
        cuts[7] = sz - 1U;
        for (size_t ci = 0; ci < 8U; ci++) {
            if (cuts[ci] < sz) {
                /* Allocate exact truncated length so ASan catches ANY 1-byte OOB over-read! */
                uint8_t *trunc = (uint8_t *)malloc(cuts[ci]);
                memcpy(trunc, orig, cuts[ci]);
                fuzz_feed(trunc, cuts[ci], targets[ti].fmt, 1, targets[ti].fname);
                free(trunc);
            }
        }

        /* 12 deterministic header/body byte-flip mutations */
        uint8_t *mut = (uint8_t *)malloc(sz);
        for (int mi = 0; mi < 12; mi++) {
            memcpy(mut, orig, sz);
            size_t off = (mi < 8) ? (size_t)(rng_u64() % (sz < 256U ? sz : 256U))
                                  : (size_t)(rng_u64() % sz);
            mut[off] ^= (uint8_t)(1U << (rng_u64() & 7U));
            fuzz_feed(mut, sz, targets[ti].fmt, 0, targets[ti].fname);
        }
        free(mut);
        free(orig);
    }

    asmie_test_rm_rf(tdir);
}

/* ============================================================================
 * 8. Deterministic Crash-Shrinking Minimizer Self-Test
 * ============================================================================ */

static int pred_contains_magic(const uint8_t *buf, size_t len, const void *ctx) {
    const char *needle = (const char *)ctx;
    size_t nlen = strlen(needle);
    if (len < nlen) return 0;
    for (size_t i = 0U; i + nlen <= len; i++) {
        if (memcmp(buf + i, needle, nlen) == 0) {
            return 1;
        }
    }
    return 0;
}

static int pred_header_and_min_len(const uint8_t *buf, size_t len, const void *ctx) {
    (void)ctx;
    return (len >= 8U && buf[0] == 'G' && buf[1] == 'G' &&
            buf[2] == 'U' && buf[3] == 'F' && buf[7] == 0x5AU) ? 1 : 0;
}

static int pred_parser_rejects(const uint8_t *buf, size_t len, const void *ctx) {
    (void)ctx;
    asmie_io_t io;
    memset(&io, 0, sizeof(io));
    if (asmie_io_from_memory(&io, buf, len,
                             ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) != ASMIE_OK) {
        return 0;
    }
    asmie_load_options_t opts = asmie_load_default_options();
    opts.format = ASMIE_FMT_AUTO;
    asmie_model_t m;
    memset(&m, 0, sizeof(m));
    asmie_status_t st = asmie_model_load_io(&m, &io, &opts);
    asmie_model_free(&m);
    asmie_io_close(&io);
    return (st != ASMIE_OK) ? 1 : 0;
}

static void test_deterministic_shrinker(void) {
    printf("  [FUZZ 8/8] Deterministic crash-shrinking minimizer (ddmin + byte-zeroing)...\n");

    /* Case 1: 512-byte random noise hiding a 4-byte trigger "ASMI" at offset 217 */
    uint8_t blob1[512];
    uint8_t blob1_copy[512];
    for (size_t i = 0U; i < sizeof(blob1); i++) {
        blob1[i] = (uint8_t)(0x21U + (rng_u64() % 60U));
    }
    memcpy(blob1 + 217, "ASMI", 4U);
    memcpy(blob1_copy, blob1, sizeof(blob1));

    size_t min1 = fuzz_shrink_repro(blob1, sizeof(blob1), pred_contains_magic, "ASMI", 4096U);
    size_t min1b = fuzz_shrink_repro(blob1_copy, sizeof(blob1_copy), pred_contains_magic, "ASMI", 4096U);
    CHECK_COND(min1 == 4U && memcmp(blob1, "ASMI", 4U) == 0,
               "shrinker case 1 failed: min1=%zu", min1);
    CHECK_COND(min1 == min1b && memcmp(blob1, blob1_copy, min1) == 0,
               "shrinker determinism mismatch (%zu vs %zu)", min1, min1b);

    /* Case 2: Header + required trailing sentinel at index 7 -> must shrink to 8B with zeros in [4..6] */
    uint8_t blob2[320];
    for (size_t i = 0U; i < sizeof(blob2); i++) {
        blob2[i] = (uint8_t)(0xA0U + (i & 0x1FU));
    }
    blob2[0] = 'G'; blob2[1] = 'G'; blob2[2] = 'U'; blob2[3] = 'F';
    blob2[7] = 0x5AU;
    size_t min2 = fuzz_shrink_repro(blob2, sizeof(blob2), pred_header_and_min_len, NULL, 4096U);
    CHECK_COND(min2 == 8U && memcmp(blob2, "GGUF", 4U) == 0 &&
               blob2[4] == 0U && blob2[5] == 0U && blob2[6] == 0U && blob2[7] == 0x5AU,
               "shrinker case 2 byte-zeroing failed: min2=%zu [%02x,%02x,%02x,%02x]",
               min2, blob2[4], blob2[5], blob2[6], blob2[7]);

    /* Case 3: Real parser rejection predicate shrinks a 256B bogus blob to 1 zero byte cleanly */
    uint8_t blob3[256];
    memset(blob3, 0xCC, sizeof(blob3));
    size_t min3 = fuzz_shrink_repro(blob3, sizeof(blob3), pred_parser_rejects, NULL, 2048U);
    CHECK_COND(min3 == 1U && blob3[0] == 0U,
               "shrinker case 3 real-parser failed: min3=%zu b0=0x%02x", min3, blob3[0]);
}

int main(void) {
    printf("=== ASMIE Adversarial Security, Fuzz & Error-Path Leak Audit ===\n");

    test_generic_malformed();
    test_asmie_adversarial();
    test_gguf_adversarial();
    test_safetensors_adversarial();
    test_onnx_adversarial();
    test_llama2c_adversarial();
    test_valid_file_mutations();
    test_deterministic_shrinker();

    printf("=== test_fuzz_security: %d checks run, %d failed ===\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
