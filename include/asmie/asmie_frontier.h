/*
 * ASMIE - Assembly Inference Engine
 * asmie_frontier.h - 2026 Frontier Inference Primitives ABI
 *
 * Strictly acyclic freestanding ISO C99 header (includes ONLY asmie_model.h).
 * Zero external dependencies; zero-malloc inference hot path.
 *
 * Covers:
 *   1. Fast Walsh-Hadamard Transform (FWHT) & TurboQuant 3-bit KV Compression
 *   2. OCP MXFP4 (E8M0 + E2M1) Quantization & SIMD Microkernels
 *   3. Gated DeltaNet Linear-Time Recurrent Attention Step (Qwen3-Next)
 *   4. Zero-Malloc Runtime Hot-Swappable LoRA Adapters (.asml container)
 *   5. Radix Prefix KV & Recurrent State Snapshot / Restore
 *   6. Training-Free N-Gram / Suffix Speculative Decoding & Embedding Eval
 */

#ifndef ASMIE_FRONTIER_H
#define ASMIE_FRONTIER_H

#include "asmie_model.h"

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * 1. Fast Walsh-Hadamard Transform (FWHT) & TurboQuant 3-Bit KV Compression
 *
 * TurboQuant 3-bit wire layout (`asmie_turboquant_packed_bytes(d)` bytes):
 *   - Bytes [0..1]  : asmie_f16_t radial norm ||x||_2 (or 0 if zero vector)
 *   - Bytes [2..end]: LSB-first bit-packed 3-bit Lloyd-Max codes c[0..d-1] in [0..7]
 *     for symmetric unit-Gaussian centroids scaled by ||x||_2 / sqrt(d):
 *       {-2.1520f, -1.3440f, -0.7560f, -0.2451f,
 *        +0.2451f, +0.7560f, +1.3440f, +2.1520f}
 * ============================================================================ */

/*
 * In-place orthonormal randomized Fast Walsh-Hadamard Transform (power-of-2 `n`).
 * Applies deterministic Rademacher sign flips keyed by `seed`, runs butterfly
 * FWHT, scales by 1/sqrt(n), and satisfies involution:
 *   Apply signs -> FWHT / sqrt(n); reverse is FWHT / sqrt(n) -> same signs,
 *   or pure symmetric FWHT(FWHT(x)) == x when called with the same seed contract.
 */
ASMIE_API asmie_status_t asmie_fwht_f32(float *x, uint32_t n, uint64_t seed);

/* Exact packed byte size for a d-dimensional TurboQuant 3-bit KV vector: 2 + ((d*3 + 7) / 8). */
ASMIE_API uint32_t asmie_turboquant_packed_bytes(uint32_t d);

/* Pack a pre-rotated FP32 KV vector `src_rotated[0..d-1]` into 3-bit TurboQuant bytes. */
ASMIE_API asmie_status_t asmie_turboquant_pack_3bit(uint8_t *dst,
                                                    const float *src_rotated,
                                                    uint32_t d);

/* Compute inner product <q_rotated, dequant(k_packed)> directly from 3-bit codes. */
ASMIE_API float asmie_turboquant_dot_3bit(const float *q_rotated,
                                          const uint8_t *k_packed,
                                          uint32_t d);

/* Unpack 3-bit TurboQuant codes back into rotated FP32 vector `dst_rotated[0..d-1]`. */
ASMIE_API asmie_status_t asmie_turboquant_unpack_3bit(float *dst_rotated,
                                                      const uint8_t *src_packed,
                                                      uint32_t d);

/* ============================================================================
 * 2. OCP MXFP4 (E8M0 + E2M1) Quantization & GEMV Microkernels
 * ============================================================================ */

/* Quantize `n` FP32 elements into ceil(n/32) 17-byte `asmie_block_mxfp4_t` blocks. */
ASMIE_API void asmie_quantize_row_mxfp4(void *dst_mxfp4, const float *src, size_t n);

/* Dequantize `n` OCP MXFP4 weights into `dst[0..n-1]` FP32. */
ASMIE_API void asmie_dequantize_row_mxfp4(float *dst, const void *src_mxfp4, size_t n);

/* Inner product <w_mxfp4, x> over `k` elements (dispatches AVX2/NEON/portable). */
ASMIE_API float asmie_vec_dot_mxfp4_f32(const void *w_mxfp4, const float *x, size_t k);

/* Matrix-vector multiply y[m] = W_mxfp4[m, k] * x[k]. */
ASMIE_API void asmie_gemv_mxfp4_f32(float *y, const void *w_mxfp4,
                                    const float *x, size_t m, size_t k);

/* ============================================================================
 * 3. Gated DeltaNet Linear-Time Recurrent Attention Step (Qwen3-Next)
 *
 * Updates recurrent state S[d_k, d_v] in-place with zero allocations:
 *   1. S <- alpha * S
 *   2. pred[j] = sum_i S[i, j] * k[i]
 *   3. S[i, j] += beta * k[i] * (v[j] - pred[j])
 *   4. y[j] = sum_i S[i, j] * q[i]
 *   5. out[j] = (gate != NULL) ? (y[j] * silu(gate[j])) : y[j]
 * ============================================================================ */

ASMIE_API asmie_status_t asmie_deltanet_step_f32(float *out,
                                                 float *state,
                                                 const float *q,
                                                 const float *k,
                                                 const float *v,
                                                 const float *gate,
                                                 float alpha,
                                                 float beta,
                                                 uint32_t d_k,
                                                 uint32_t d_v);

/* ============================================================================
 * 4. Zero-Malloc Runtime Hot-Swappable LoRA Adapters (.asml Binary Container)
 * ============================================================================ */

#define ASMIE_LORA_MAGIC           UINT32_C(0x4C4D5341) /* "ASML" little-endian */
#define ASMIE_LORA_VERSION         UINT16_C(1)
#define ASMIE_LORA_FLAG_HAS_SHA256 (UINT32_C(1) << 0)   /* Trailing 32B SHA-256 over [0..EOF-32) */

/* Target projection bitmask for .asml serialization */
#define ASMIE_LORA_TARGET_WQ     (UINT32_C(1) << 0)
#define ASMIE_LORA_TARGET_WK     (UINT32_C(1) << 1)
#define ASMIE_LORA_TARGET_WV     (UINT32_C(1) << 2)
#define ASMIE_LORA_TARGET_WO     (UINT32_C(1) << 3)
#define ASMIE_LORA_TARGET_WGATE  (UINT32_C(1) << 4)
#define ASMIE_LORA_TARGET_WUP    (UINT32_C(1) << 5)
#define ASMIE_LORA_TARGET_WDOWN  (UINT32_C(1) << 6)

/* Fixed 48-byte .asml file header */
typedef struct asmie_lora_file_hdr_s {
    uint32_t magic;         /* +0  : ASMIE_LORA_MAGIC ("ASML") */
    uint16_t version;       /* +4  : ASMIE_LORA_VERSION (1) */
    uint16_t reserved0;     /* +6  : 0 */
    uint32_t flags;         /* +8  : ASMIE_LORA_FLAG_* */
    uint32_t n_layers;      /* +12 : Number of adapted layers */
    uint32_t rank;          /* +16 : LoRA rank r (>= 1) */
    float    alpha;         /* +20 : LoRA alpha (effective scale = alpha / rank) */
    uint32_t hidden_size;   /* +24 : Model hidden dimension */
    uint32_t kv_dim;        /* +28 : Model KV projection dimension (n_kv_heads * head_dim) */
    uint32_t ffn_dim;       /* +32 : Model FFN intermediate dimension */
    uint32_t target_mask;   /* +36 : Bitmask of ASMIE_LORA_TARGET_* present per layer */
    uint64_t payload_bytes; /* +40 : FP32 weight payload byte count */
} asmie_lora_file_hdr_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_lora_file_hdr_t) == 48, lora_file_hdr_size_48);
ASMIE_STATIC_ASSERT(offsetof(asmie_lora_file_hdr_t, payload_bytes) == 40, lora_file_hdr_payload_off);

/*
 * Per-layer LoRA low-rank matrices (NULL pointers disable that projection):
 *   delta_y = scale * (B * (A * x))
 *   where A is [rank, in_dim] row-major and B is [out_dim, rank] row-major.
 */
typedef struct asmie_lora_layer_s {
    const float *wq_a;
    const float *wq_b;
    const float *wk_a;
    const float *wk_b;
    const float *wv_a;
    const float *wv_b;
    const float *wo_a;
    const float *wo_b;
    const float *w_gate_a;
    const float *w_gate_b;
    const float *w_up_a;
    const float *w_up_b;
    const float *w_down_a;
    const float *w_down_b;
} asmie_lora_layer_t;

typedef struct asmie_lora_s {
    uint32_t            n_layers;
    uint32_t            rank;
    float               alpha;
    float               scale;       /* Precomputed alpha / (float)rank */
    uint32_t            hidden_size;
    uint32_t            kv_dim;
    uint32_t            ffn_dim;
    asmie_lora_layer_t *layers;      /* Array[n_layers] */
    void               *blob_alloc;  /* Owned backing buffer (NULL if caller-managed) */
    size_t              blob_bytes;
    uint8_t             sha256[32];  /* Digest of loaded/exported adapter */
} asmie_lora_t;

ASMIE_API asmie_status_t asmie_lora_init(asmie_lora_t *lora,
                                         uint32_t n_layers,
                                         uint32_t rank,
                                         float alpha,
                                         uint32_t hidden_size,
                                         uint32_t kv_dim,
                                         uint32_t ffn_dim,
                                         asmie_lora_layer_t *layers);

#if !ASMIE_FREESTANDING
ASMIE_API asmie_status_t asmie_lora_export_file(const asmie_lora_t *lora,
                                                const char *path,
                                                uint32_t flags);

ASMIE_API asmie_status_t asmie_lora_load_file(asmie_lora_t *lora,
                                              const char *path,
                                              const uint8_t *expected_sha256);
#endif

ASMIE_API void           asmie_lora_free(asmie_lora_t *lora);
ASMIE_API asmie_status_t asmie_ctx_attach_lora(asmie_ctx_t *ctx,
                                               const asmie_lora_t *lora);
ASMIE_API void           asmie_ctx_detach_lora(asmie_ctx_t *ctx);

/* ============================================================================
 * 5. Radix Prefix KV & Recurrent State Snapshot / Restore
 * ============================================================================ */

#define ASMIE_PREFIX_MAGIC   UINT32_C(0x58505341) /* "ASPX" little-endian */
#define ASMIE_PREFIX_VERSION UINT16_C(1)

/* Exact byte size required to snapshot `ctx`'s active KV + SSM/DeltaNet state. */
ASMIE_API size_t asmie_ctx_prefix_size(const asmie_ctx_t *ctx);

/* Serialize active KV cache + recurrent state + CRC32 into caller buffer `buf`. */
ASMIE_API asmie_status_t asmie_ctx_prefix_save(const asmie_ctx_t *ctx,
                                               uint8_t *buf,
                                               size_t cap,
                                               size_t *out_bytes);

/* Validate CRC32 & model geometry compatibility, then restore snapshot into `ctx`. */
ASMIE_API asmie_status_t asmie_ctx_prefix_restore(asmie_ctx_t *ctx,
                                                  const uint8_t *buf,
                                                  size_t len);

/* ============================================================================
 * 6. Training-Free N-Gram / Suffix Speculative Decoding & Embedding Eval
 * ============================================================================ */

typedef struct asmie_spec_stats_s {
    uint64_t total_drafted;   /* Total candidate tokens drafted */
    uint64_t total_accepted;  /* Total draft tokens accepted verbatim */
    uint64_t verify_steps;    /* Number of verification steps executed */
    uint64_t total_generated; /* Total tokens emitted (accepted + bonus) */
    uint64_t elapsed_ns;      /* Monotonic wall time in nanoseconds */
} asmie_spec_stats_t;

/*
 * Lossless training-free N-gram / suffix prompt-lookup speculative generation.
 * Matches suffix of length `ngram_len` against history to draft up to `draft_k`
 * tokens and verifies them in a single target batch pass with exact greedy/sampled
 * equivalence and automatic KV rollback on mismatch.
 */
ASMIE_API asmie_status_t asmie_generate_speculative_ngram(
    asmie_ctx_t *ctx,
    const int32_t *prompt,
    size_t n_prompt,
    uint32_t max_new_tokens,
    uint32_t ngram_len,
    uint32_t draft_k,
    const asmie_sampler_config_t *scfg,
    asmie_token_cb cb,
    void *user_ctx,
    asmie_spec_stats_t *stats);

/*
 * Feed an external FP32 embedding vector (e.g. projected vision patch or audio
 * mel feature) directly into the Transformer forward pass at sequence position `pos`.
 */
ASMIE_API asmie_status_t asmie_eval_embedding(asmie_ctx_t *ctx,
                                              const float *emb_vec,
                                              uint32_t dim,
                                              uint32_t pos,
                                              float *logits_out);

/* Return active frontier SIMD acceleration tier label (e.g. "x86_64-avx2-frontier"). */
ASMIE_API const char *asmie_frontier_backend_name(void);

ASMIE_EXTERN_C_END

#endif /* ASMIE_FRONTIER_H */
