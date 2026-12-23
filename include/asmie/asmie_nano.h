/*
 * ASMIE-NANO - Pure Fixed-Point Zero-Float Tiny-LLM Engine ABI
 * include/asmie/asmie_nano.h
 *
 * Strictly freestanding ISO C99 header (<stdint.h>, <stddef.h>, <stdbool.h> ONLY).
 * ZERO float or double types anywhere: portable across 8-bit AVR (ATmega328P),
 * 16-bit MCUs, 32-bit RV32EC / ARM Cortex-M0+ / M4 / ESP32-C3 / nRF9160,
 * WebAssembly, and 64-bit servers.
 *
 * Scales down to < 2 KB SRAM and < 3 KB Flash using 2-bit packed ternary
 * weights (TQ2: 4 trits/byte, zero-multiply add/sub inner loop) or 4-bit
 * symmetric packed weights (Q4: 2 nibbles/byte) executed in-place (XIP)
 * directly from ROM/Flash with zero dynamic memory allocation.
 */

#ifndef ASMIE_NANO_H
#define ASMIE_NANO_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Standalone Symbol Visibility, Static Assert & Harvard Flash XIP Macros
 * ============================================================================ */

#ifndef ASMIE_API
#  if (defined(_WIN32) || defined(_WIN64)) && defined(ASMIE_SHARED_BUILD) && (ASMIE_SHARED_BUILD)
#    define ASMIE_API __declspec(dllexport)
#  elif (defined(_WIN32) || defined(_WIN64)) && defined(ASMIE_SHARED_USE) && (ASMIE_SHARED_USE)
#    define ASMIE_API __declspec(dllimport)
#  elif (defined(__GNUC__) || defined(__clang__)) && defined(ASMIE_SHARED_BUILD) && (ASMIE_SHARED_BUILD)
#    define ASMIE_API __attribute__((visibility("default")))
#  else
#    define ASMIE_API
#  endif
#endif

#if defined(__cplusplus) && (__cplusplus >= 201103L)
#  define ASMIE_NANO_STATIC_ASSERT(cond, id) static_assert((cond), #id)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#  define ASMIE_NANO_STATIC_ASSERT(cond, id) _Static_assert((cond), #id)
#else
#  define ASMIE_NANO_STATIC_ASSERT(cond, id) \
     extern int asmie_nano_static_assert_##id[(cond) ? 1 : -1]
#endif

/*
 * Harvard / Flash XIP byte read primitive:
 *   - On 8-bit AVR (__AVR__), reads directly from program Flash via pgm_read_byte.
 *   - On Von Neumann MCUs & hosted CPUs, performs a direct const uint8_t load.
 *   - Callers on external SPI/QSPI flash may override before including this header.
 */
#ifndef ASMIE_NANO_FLASH_READ_U8
#  if defined(__AVR__)
#    include <avr/pgmspace.h>
#    define ASMIE_NANO_FLASH_READ_U8(ptr) ((uint8_t)pgm_read_byte((const void *)(ptr)))
#  else
#    define ASMIE_NANO_FLASH_READ_U8(ptr) (*(const uint8_t *)(ptr))
#  endif
#endif

#ifndef ASMIE_NANO_PROGMEM
#  if defined(__AVR__)
#    define ASMIE_NANO_PROGMEM PROGMEM
#  else
#    define ASMIE_NANO_PROGMEM
#  endif
#endif

/* ============================================================================
 * 2. Binary Container Constants, Weight Formats & Status Codes
 * ============================================================================ */

#define ASMIE_NANO_MAGIC       UINT32_C(0x4E4D5341) /* "ASMN" little-endian */
#define ASMIE_NANO_VERSION     UINT16_C(1)

/* Weight quantization encodings */
#define ASMIE_NANO_FMT_TQ2     UINT8_C(1) /* 2-bit ternary, 4 trits/byte: 00=0, 01=+1, 10=-1, 11=0 */
#define ASMIE_NANO_FMT_Q4      UINT8_C(2) /* 4-bit signed symmetric, 2 nibbles/byte: lo=[3:0], hi=[7:4] */

/* Header capability flags (asmie_nano_hdr_t.flags) */
#define ASMIE_NANO_FLAG_HAS_CRC32 (UINT16_C(1) << 0) /* crc32 covers payload [32..32+data_bytes) */
#define ASMIE_NANO_FLAG_TIE_EMB   (UINT16_C(1) << 1) /* lm_head aliases tok_emb (saves Flash) */
#define ASMIE_NANO_FLAG_XIP_FLASH (UINT16_C(1) << 2) /* Blob executes in-place from ROM/Flash */

/* Context behavior flags (asmie_nano_ctx_t.flags) */
#define ASMIE_NANO_CTX_FLAG_ZEROIZE_ON_RESET (UINT16_C(1) << 0)

/* Status codes (numerically aligned with asmie_status_t) */
#define ASMIE_NANO_OK               0
#define ASMIE_NANO_ERR_INVALID_ARG (-1)
#define ASMIE_NANO_ERR_OOM         (-2)
#define ASMIE_NANO_ERR_FORMAT      (-4)
#define ASMIE_NANO_ERR_UNSUPPORTED (-5)
#define ASMIE_NANO_ERR_CORRUPT     (-6)
#define ASMIE_NANO_ERR_BOUNDS      (-8)
#define ASMIE_NANO_ERR_OVERFLOW    (-11)

/* Compute exact packed bytes for a single weight row of length `k`. */
static inline uint32_t asmie_nano_row_bytes(uint16_t k, uint8_t weight_fmt) {
    if (weight_fmt == ASMIE_NANO_FMT_TQ2) {
        return ((uint32_t)k + UINT32_C(3)) >> 2U;
    }
    if (weight_fmt == ASMIE_NANO_FMT_Q4) {
        return ((uint32_t)k + UINT32_C(1)) >> 1U;
    }
    return UINT32_C(0);
}

/* ============================================================================
 * 3. Frozen 32-Byte ASMN Binary Header & Payload Layout
 *
 * Little-Endian Binary Layout (zero alignment padding, XIP Flash ready):
 *   [0 .. 31]        asmie_nano_hdr_t (32 B)
 *   [off_tok_emb]    int8_t  tok_emb[vocab * dim]                    (Q7 signed)
 *   [off_layers]     n_layers consecutive blocks of `layer_stride` bytes:
 *                      uint8_t attn_norm[dim]                        (Q1.7, 128=1.0)
 *                      packed  wq[dim, dim]                          (weight_fmt)
 *                      packed  wk[kv_dim, dim]                       (weight_fmt)
 *                      packed  wv[kv_dim, dim]                       (weight_fmt)
 *                      packed  wo[dim, dim]                          (weight_fmt)
 *                      uint8_t ffn_norm[dim]                         (Q1.7, 128=1.0)
 *                      packed  w_gate[hidden, dim]                   (weight_fmt)
 *                      packed  w_up[hidden, dim]                     (weight_fmt)
 *                      packed  w_down[dim, hidden]                   (weight_fmt)
 *   [off_final_norm] uint8_t final_norm[dim]                         (Q1.7, 128=1.0)
 *   [off_lm_head]    if TIE_EMB: aliases off_tok_emb (0 extra bytes)
 *                    else: packed lm_head[vocab, dim]                (weight_fmt)
 * ============================================================================ */

typedef struct asmie_nano_hdr_s {
    uint32_t magic;           /* +0  : ASMIE_NANO_MAGIC ("ASMN" = 0x4E4D5341) */
    uint16_t version;         /* +4  : ASMIE_NANO_VERSION (1) */
    uint16_t flags;           /* +6  : ASMIE_NANO_FLAG_* */
    uint16_t dim;             /* +8  : Model hidden size (multiple of 4, >= 4) */
    uint16_t hidden;          /* +10 : FFN intermediate size (multiple of 4, >= 4) */
    uint16_t vocab;           /* +12 : Vocabulary size (>= 2) */
    uint16_t ctx_len;         /* +14 : Maximum KV sequence length (>= 1) */
    uint8_t  n_layers;        /* +16 : Number of transformer layers (>= 1) */
    uint8_t  n_heads;         /* +17 : Number of query heads (>= 1, divides dim) */
    uint8_t  n_kv_heads;      /* +18 : Number of KV heads (>= 1, divides n_heads) */
    uint8_t  weight_fmt;      /* +19 : ASMIE_NANO_FMT_TQ2 (1) or ASMIE_NANO_FMT_Q4 (2) */
    uint8_t  act_shift;       /* +20 : Post-GEMV fixed-point right shift (0 = auto) */
    uint8_t  rope_base_shift; /* +21 : Integer RoPE phase shift (0 = default) */
    uint16_t reserved;        /* +22 : Reserved (must be 0) */
    uint32_t data_bytes;      /* +24 : Payload byte count following 32B header */
    uint32_t crc32;           /* +28 : Optional CRC32 over payload [32..32+data_bytes) */
} asmie_nano_hdr_t;

ASMIE_NANO_STATIC_ASSERT(sizeof(asmie_nano_hdr_t) == 32U, nano_hdr_size_32);
ASMIE_NANO_STATIC_ASSERT(offsetof(asmie_nano_hdr_t, dim) == 8U, nano_hdr_dim_off);
ASMIE_NANO_STATIC_ASSERT(offsetof(asmie_nano_hdr_t, ctx_len) == 14U, nano_hdr_ctx_off);
ASMIE_NANO_STATIC_ASSERT(offsetof(asmie_nano_hdr_t, n_layers) == 16U, nano_hdr_layers_off);
ASMIE_NANO_STATIC_ASSERT(offsetof(asmie_nano_hdr_t, weight_fmt) == 19U, nano_hdr_fmt_off);
ASMIE_NANO_STATIC_ASSERT(offsetof(asmie_nano_hdr_t, reserved) == 22U, nano_hdr_rsv_off);
ASMIE_NANO_STATIC_ASSERT(offsetof(asmie_nano_hdr_t, data_bytes) == 24U, nano_hdr_data_off);
ASMIE_NANO_STATIC_ASSERT(offsetof(asmie_nano_hdr_t, crc32) == 28U, nano_hdr_crc_off);

/* ============================================================================
 * 4. Frozen Zero-Malloc Model & Runtime Context Handles
 * ============================================================================ */

typedef struct asmie_nano_model_s {
    const uint8_t   *blob;           /* XIP Flash / ROM / RAM pointer to ASMN blob */
    uint32_t         blob_bytes;     /* Total byte size of blob (>= 32 + data_bytes) */
    asmie_nano_hdr_t hdr;            /* Decoded little-endian header copy */
    uint32_t         off_tok_emb;    /* Byte offset to tok_emb */
    uint32_t         off_layers;     /* Byte offset to layer 0 */
    uint32_t         layer_stride;   /* Exact byte stride per transformer layer */
    uint32_t         off_final_norm; /* Byte offset to final_norm */
    uint32_t         off_lm_head;    /* Byte offset to lm_head (or off_tok_emb if tied) */
} asmie_nano_model_t;

typedef struct asmie_nano_ctx_s {
    const asmie_nano_model_t *model;
    uint8_t                  *sram;        /* Caller-owned static SRAM buffer */
    uint32_t                  sram_bytes;  /* Capacity of `sram` in bytes */
    int8_t                   *x;           /* Residual stream [dim] */
    int8_t                   *xb;          /* Normed activation [dim] */
    int8_t                   *xb2;         /* Secondary activation [dim] */
    int8_t                   *q;           /* Query buffer [dim] */
    int8_t                   *hb;          /* FFN gate buffer [hidden] */
    int8_t                   *hb2;         /* FFN up buffer [hidden] */
    int8_t                   *kv_k;        /* Int8 KV K cache [n_layers * ctx_len * kv_dim] */
    int8_t                   *kv_v;        /* Int8 KV V cache [n_layers * ctx_len * kv_dim] */
    int32_t                  *scratch32;   /* 4B-aligned accumulator / logits [max(vocab, ctx_len, dim)] */
    uint16_t                  cur_pos;     /* Current sequence position (wraps at ctx_len) */
    uint16_t                  flags;       /* Bitmask of ASMIE_NANO_CTX_FLAG_* */
    uint32_t                  tokens_done; /* Total tokens forwarded since init/reset */
    uint32_t                  gemv_calls;  /* Total integer GEMV invocations */
} asmie_nano_ctx_t;

/* ============================================================================
 * 5. Frozen ASMIE-NANO Public C99 API (10 Zero-Float, Zero-Malloc Functions)
 * ============================================================================ */

/* Compute exact static SRAM bytes required for `hdr`, or 0 if `hdr` is invalid. */
ASMIE_API uint32_t asmie_nano_sram_required(const asmie_nano_hdr_t *hdr);

/* Parse, validate (magic, geometry, bounds, optional CRC32), and bind XIP blob. */
ASMIE_API int asmie_nano_model_init(asmie_nano_model_t *model,
                                    const uint8_t *blob,
                                    uint32_t blob_bytes);

/* Partition caller-supplied static `sram` buffer and bind `ctx` to `model`. */
ASMIE_API int asmie_nano_ctx_init(asmie_nano_ctx_t *ctx,
                                  const asmie_nano_model_t *model,
                                  uint8_t *sram,
                                  uint32_t sram_bytes);

/* Reset sequence cursor, counters, and KV cache without re-initializing model. */
ASMIE_API void asmie_nano_ctx_reset(asmie_nano_ctx_t *ctx);

/* Compiler-barrier-safe scrub of all activation, KV cache, and scratch SRAM. */
ASMIE_API void asmie_nano_ctx_zeroize(asmie_nano_ctx_t *ctx);

/*
 * Run one zero-float integer Transformer decode step for `token_id`.
 * Writes `hdr.vocab` integer logits into `logits_out` (or leaves them in
 * `ctx->scratch32` when `logits_out == NULL`). Returns ASMIE_NANO_OK or < 0.
 */
ASMIE_API int asmie_nano_forward(asmie_nano_ctx_t *ctx,
                                 uint16_t token_id,
                                 int32_t *logits_out);

/* Deterministic greedy argmax over `vocab` integer logits. */
ASMIE_API uint16_t asmie_nano_argmax(const int32_t *logits, uint16_t vocab);

/* Deterministic zero-float integer top-K sampler (xorshift32 PRNG). */
ASMIE_API uint16_t asmie_nano_sample(const int32_t *logits,
                                     uint16_t vocab,
                                     uint16_t top_k,
                                     uint32_t *rng_state);

/*
 * Synthesize a deterministic, valid ASMN binary blob (for MCU demos, tests,
 * and zero-download benchmarking).
 *   - Pass `out_buf == NULL` to query the exact required byte size.
 *   - Pass `cfg == NULL` for the canonical <2 KB SRAM / <3 KB Flash demo model
 *     (dim=16, hidden=32, vocab=64, n_layers=2, n_heads=2, n_kv_heads=2,
 *      ctx_len=16, TQ2, TIE_EMB | HAS_CRC32 -> 2,416 B Flash, 1,408 B SRAM).
 * Returns exact blob size in bytes, or 0 if `cfg` is invalid or `out_cap` too small.
 */
ASMIE_API uint32_t asmie_nano_build_demo_blob(uint8_t *out_buf,
                                              uint32_t out_cap,
                                              const asmie_nano_hdr_t *cfg,
                                              uint32_t seed);

/* Return active nano integer GEMV backend identifier string. */
ASMIE_API const char *asmie_nano_backend_name(void);

#ifdef __cplusplus
}
#endif

#endif /* ASMIE_NANO_H */
