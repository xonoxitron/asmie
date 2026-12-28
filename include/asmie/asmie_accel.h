/*
 * ASMIE - Assembly Inference Engine
 * asmie_accel.h - v0.5.0 Acceleration, Smart KV, Grammar, Sampler & Repack ABI
 *
 * Strictly acyclic freestanding ISO C99 header (includes ONLY asmie_frontier.h).
 * Zero external dependencies; zero libc headers; zero-malloc inference hot path.
 *
 * All ASMIE_0.5 public symbols chain cleanly off ASMIE_0.4 (SONAME libasmie.so.0)
 * with ZERO size/offset changes to any frozen v0.1..v0.4 public struct.
 */

#ifndef ASMIE_ACCEL_H
#define ASMIE_ACCEL_H

#include "asmie_frontier.h"

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * 0. Extended Context Feature Flags (unused bits 3..6 of asmie_ctx_params_t.flags)
 * ============================================================================ */

#define ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT (UINT32_C(1) << 3)
#define ASMIE_CTX_FLAG_REPACK_WEIGHTS      (UINT32_C(1) << 4)
#define ASMIE_CTX_FLAG_FAST_TOKENIZER      (UINT32_C(1) << 5)
#define ASMIE_CTX_FLAG_FLASH_ATTN_V2       (UINT32_C(1) << 6)

/* ============================================================================
 * 1. O(1) Hash/Trie 151K-Vocab Tokenizer Index (Zero-Malloc Hot Path)
 * ============================================================================ */

typedef struct asmie_tok_index_s asmie_tok_index_t;

/* Exact static buffer size required by asmie_tok_index_init_static(). */
ASMIE_API size_t asmie_tok_index_estimate_bytes(const asmie_tokenizer_t *tok);

/* Zero-malloc static initialization of a fast tokenizer index inside caller buffer. */
ASMIE_API asmie_status_t asmie_tok_index_init_static(asmie_tok_index_t **out_idx,
                                                     const asmie_tokenizer_t *tok,
                                                     void *buf,
                                                     size_t buf_bytes);

#if !ASMIE_FREESTANDING
/* Hosted allocation & cleanup wrappers for asmie_tok_index_t. */
ASMIE_API asmie_status_t asmie_tok_index_create(asmie_tok_index_t **out_idx,
                                                const asmie_tokenizer_t *tok);
ASMIE_API void           asmie_tok_index_destroy(asmie_tok_index_t *idx);
#endif

/* O(N log N) BPE / Viterbi SPM tokenization with zero hot-path allocations. */
ASMIE_API asmie_status_t asmie_tokenize_indexed(const asmie_tok_index_t *idx,
                                                const char *text,
                                                size_t text_len,
                                                int32_t *out_ids,
                                                size_t max_ids,
                                                size_t *out_count,
                                                bool add_bos);

/* Batch detokenize `n_tokens` IDs into contiguous UTF-8 buffer with O(1) lookup. */
ASMIE_API asmie_status_t asmie_detokenize_batch(const asmie_tok_index_t *idx,
                                                const int32_t *token_ids,
                                                size_t n_tokens,
                                                char *out_buf,
                                                size_t out_cap,
                                                size_t *out_len);

/* Attach an immutable fast tokenizer index to `ctx` (NULL detaches). */
ASMIE_API asmie_status_t asmie_ctx_set_tok_index(asmie_ctx_t *ctx,
                                                 const asmie_tok_index_t *idx);

/* ============================================================================
 * 2. Precomputed 151K-Vocab XGrammar Bitset + TokTrie + JSON Schema / GBNF
 * ============================================================================ */

typedef struct asmie_grammar_cache_s asmie_grammar_cache_t;

typedef enum asmie_grammar_v5_kind_e {
    ASMIE_GRAMMAR_V5_JSON        = 1, /* Strict RFC 8259 JSON adaptive bitset */
    ASMIE_GRAMMAR_V5_ENUM        = 2, /* Closed-set exact string enumeration */
    ASMIE_GRAMMAR_V5_JSON_SCHEMA = 3, /* JSON Schema subset (object/props/required/enum) */
    ASMIE_GRAMMAR_V5_GBNF        = 4  /* Lightweight GBNF / regex-DFA grammar */
} asmie_grammar_v5_kind_t;

/* Exact static buffer size required by asmie_grammar_cache_init_static(). */
ASMIE_API size_t asmie_grammar_cache_estimate_bytes(const asmie_tokenizer_t *tok,
                                                    asmie_grammar_mode_t mode);

/* Zero-malloc static compiler for precomputed grammar bitsets. */
ASMIE_API asmie_status_t asmie_grammar_cache_init_static(
    asmie_grammar_cache_t **out_cache,
    const asmie_tokenizer_t *tok,
    asmie_grammar_mode_t mode,
    const char * const *enum_choices,
    uint32_t n_choices,
    void *buf,
    size_t buf_bytes);

#if !ASMIE_FREESTANDING
ASMIE_API asmie_status_t asmie_grammar_cache_create(
    asmie_grammar_cache_t **out_cache,
    const asmie_tokenizer_t *tok,
    asmie_grammar_mode_t mode,
    const char * const *enum_choices,
    uint32_t n_choices);

/* Compile a JSON-Schema or GBNF specification into a precomputed bitset cache. */
ASMIE_API asmie_status_t asmie_grammar_cache_create_spec(
    asmie_grammar_cache_t **out_cache,
    const asmie_tokenizer_t *tok,
    asmie_grammar_v5_kind_t kind,
    const char *spec_text,
    size_t spec_len);

ASMIE_API void           asmie_grammar_cache_destroy(asmie_grammar_cache_t *cache);
ASMIE_API asmie_status_t asmie_grammar_cache_save_file(
    const asmie_grammar_cache_t *cache,
    const char *path);
ASMIE_API asmie_status_t asmie_grammar_cache_load_file(
    asmie_grammar_cache_t **out_cache,
    const asmie_tokenizer_t *tok,
    const char *path);
#endif

/* Sub-40us SIMD bitset logit mask over full 151K+ vocabulary (zero malloc). */
ASMIE_API asmie_status_t asmie_grammar_filter_logits_fast(
    const asmie_grammar_t *g,
    const asmie_grammar_cache_t *cache,
    float *logits,
    uint32_t vocab_size);

/* Emit deterministic fast-forward tokens (`ff_tokens`) when grammar forces a prefix. */
ASMIE_API asmie_status_t asmie_grammar_ff_tokens(
    const asmie_grammar_t *g,
    const asmie_grammar_cache_t *cache,
    int32_t *out_tokens,
    uint32_t max_tokens,
    uint32_t *out_count);

/* Attach an immutable precomputed grammar cache to `ctx` (NULL detaches). */
ASMIE_API asmie_status_t asmie_ctx_set_grammar_cache(
    asmie_ctx_t *ctx,
    const asmie_grammar_cache_t *cache);

/* ============================================================================
 * 3. Native Token-ID Radix Prefix Cache (SGLang-Style Zero-Copy Prefix Tree)
 * ============================================================================ */

typedef struct asmie_radix_cache_s asmie_radix_cache_t;

typedef struct asmie_radix_cfg_s {
    uint32_t struct_size;    /* sizeof(asmie_radix_cfg_t) */
    uint32_t max_entries;    /* Max cached prefix nodes (default 64) */
    size_t   max_bytes;      /* Total RAM cap in bytes (default 256 MiB) */
    uint32_t min_prefix_len; /* Min token prefix length to index (default 16) */
    uint32_t flags;          /* Reserved (0) */
} asmie_radix_cfg_t;

typedef struct asmie_radix_stats_s {
    uint32_t struct_size;    /* sizeof(asmie_radix_stats_t) */
    uint32_t active_entries;
    size_t   used_bytes;
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint64_t tokens_saved;
} asmie_radix_stats_t;

ASMIE_API asmie_radix_cfg_t asmie_radix_cfg_default(void);

#if !ASMIE_FREESTANDING
ASMIE_API asmie_status_t asmie_radix_cache_create(asmie_radix_cache_t **out_cache,
                                                  const asmie_radix_cfg_t *cfg);
ASMIE_API void           asmie_radix_cache_destroy(asmie_radix_cache_t *cache);
#endif

ASMIE_API void           asmie_radix_cache_clear(asmie_radix_cache_t *cache);
ASMIE_API asmie_status_t asmie_radix_cache_insert(asmie_radix_cache_t *cache,
                                                  const asmie_ctx_t *ctx,
                                                  const int32_t *tokens,
                                                  size_t n_tokens);
ASMIE_API size_t         asmie_radix_cache_longest_match(
    const asmie_radix_cache_t *cache,
    const int32_t *tokens,
    size_t n_tokens,
    uint64_t *match_id_out);
ASMIE_API asmie_status_t asmie_radix_cache_restore(asmie_radix_cache_t *cache,
                                                   asmie_ctx_t *ctx,
                                                   const int32_t *tokens,
                                                   size_t n_tokens,
                                                   size_t *matched_tokens_out);
ASMIE_API asmie_status_t asmie_radix_cache_stats(const asmie_radix_cache_t *cache,
                                                 asmie_radix_stats_t *out_stats);

/* ============================================================================
 * 4. Self-Speculative Decoding: O(1) SAM Suffix Automaton & Tree Verification
 * ============================================================================ */

#define ASMIE_SPEC_TREE_FLAG_USE_SAM       (UINT32_C(1) << 0)
#define ASMIE_SPEC_TREE_FLAG_USE_LAYERSKIP (UINT32_C(1) << 1)
#define ASMIE_SPEC_TREE_FLAG_USE_TREE      (UINT32_C(1) << 2)

typedef struct asmie_spec_tree_cfg_s {
    uint32_t struct_size;      /* sizeof(asmie_spec_tree_cfg_t) */
    uint32_t flags;            /* Bitmask of ASMIE_SPEC_TREE_FLAG_* */
    uint32_t max_draft_nodes;  /* Tree/draft node budget (1..16, default 8) */
    uint32_t max_branch_width; /* Max branching factor (1..4, default 2) */
    uint32_t min_match_len;    /* Min SAM suffix match length (default 2) */
    uint32_t draft_exit_layer; /* Optional LayerSkip early exit layer (0 = auto) */
} asmie_spec_tree_cfg_t;

ASMIE_API asmie_spec_tree_cfg_t asmie_spec_tree_cfg_default(void);

ASMIE_API asmie_status_t asmie_generate_speculative_tree(
    asmie_ctx_t *ctx,
    const int32_t *prompt,
    size_t n_prompt,
    uint32_t max_new_tokens,
    const asmie_spec_tree_cfg_t *tcfg,
    const asmie_sampler_config_t *scfg,
    asmie_token_cb cb,
    void *user_ctx,
    asmie_spec_stats_t *stats);

/* ============================================================================
 * 5. Adaptive Mixed-Bit TurboQuant KV + 1-Bit QJL Residual + H2O Eviction
 * ============================================================================ */

#define ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL (UINT32_C(1) << 0)
#define ASMIE_ADAPTIVE_KV_FLAG_H2O_EVICT    (UINT32_C(1) << 1)

typedef struct asmie_adaptive_kv_cfg_s {
    uint32_t struct_size;    /* sizeof(asmie_adaptive_kv_cfg_t) */
    uint32_t flags;          /* Bitmask of ASMIE_ADAPTIVE_KV_FLAG_* */
    uint32_t sink_tokens;    /* Pinned attention sinks (default 4) */
    uint32_t recent_tokens;  /* High-precision recent window (default 64) */
    uint32_t heavy_hitter_k; /* Top-K H2O heavy hitters retained (default 64) */
    uint8_t  sink_bits;      /* Bit-width for sink/recent tier (2, 3, or 4; default 4) */
    uint8_t  mid_bits;       /* Bit-width for H2O/mid tier (2, 3, or 4; default 3) */
    uint8_t  tail_bits;      /* Bit-width for cold tail tier (2, 3, or 4; default 2) */
    uint8_t  reserved0;
    float    h2o_decay;      /* Exponential attention-score decay in (0, 1] (default 0.99f) */
} asmie_adaptive_kv_cfg_t;

ASMIE_API asmie_adaptive_kv_cfg_t asmie_adaptive_kv_cfg_default(void);

ASMIE_API asmie_status_t asmie_ctx_set_adaptive_kv(
    asmie_ctx_t *ctx,
    const asmie_adaptive_kv_cfg_t *cfg);

/* Exact packed byte count for `bits` in {2,3,4} + optional 1-bit QJL residual. */
ASMIE_API uint32_t asmie_turboquant_packed_bytes_nbits(uint32_t d,
                                                       uint32_t bits,
                                                       uint32_t flags);

ASMIE_API asmie_status_t asmie_turboquant_pack_nbits(uint8_t *dst,
                                                     const float *src_rotated,
                                                     uint32_t d,
                                                     uint32_t bits,
                                                     uint32_t flags);

/* Cross-ABI <= 6 pure ptr/int args, writes inner product to *out (0 float ret). */
ASMIE_API asmie_status_t asmie_turboquant_dot_nbits(float *out,
                                                    const float *q_rotated,
                                                    const uint8_t *k_packed,
                                                    uint32_t d,
                                                    uint32_t bits,
                                                    uint32_t flags);

ASMIE_API asmie_status_t asmie_turboquant_unpack_nbits(float *dst_rotated,
                                                       const uint8_t *src_packed,
                                                       uint32_t d,
                                                       uint32_t bits,
                                                       uint32_t flags);

/* ============================================================================
 * 6. Advanced Samplers: Top-NSigma, DRY, XTC, DynaTemp, Mirostat v2, DoLa
 * ============================================================================ */

#define ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA  (UINT32_C(1) << 0)
#define ASMIE_SAMPLER_EXT_FLAG_DRY         (UINT32_C(1) << 1)
#define ASMIE_SAMPLER_EXT_FLAG_XTC         (UINT32_C(1) << 2)
#define ASMIE_SAMPLER_EXT_FLAG_DYNATEMP    (UINT32_C(1) << 3)
#define ASMIE_SAMPLER_EXT_FLAG_MIROSTAT_V2 (UINT32_C(1) << 4)
#define ASMIE_SAMPLER_EXT_FLAG_DOLA        (UINT32_C(1) << 5)

typedef struct asmie_sampler_ext_s {
    uint32_t struct_size;        /* sizeof(asmie_sampler_ext_t) */
    uint32_t flags;              /* Bitmask of ASMIE_SAMPLER_EXT_FLAG_* */
    float    top_nsigma;         /* Keep logits >= max - n*sigma (0.0f = off) */
    float    dry_multiplier;     /* DRY penalty multiplier (0.0f = off) */
    float    dry_base;           /* DRY exponential base (default 1.75f) */
    uint32_t dry_allowed_length; /* Min match length before penalty (default 2) */
    uint32_t dry_penalty_last_n; /* History window (0 = full recent_tokens) */
    float    xtc_probability;    /* XTC activation probability in [0, 1] */
    float    xtc_threshold;      /* XTC min prob threshold (default 0.1f) */
    float    dynatemp_range;     /* Entropy-adaptive +/- temp delta (0.0f = off) */
    float    dynatemp_exponent;  /* Entropy curve exponent (default 1.0f) */
    float    mirostat_tau;       /* Mirostat v2 target surprise (default 5.0f) */
    float    mirostat_eta;       /* Mirostat v2 learning rate (default 0.1f) */
    float    mirostat_mu;        /* Running Mirostat v2 threshold (init 2*tau) */
    uint32_t dola_early_layer;   /* Premature DoLa contrast layer (0 = auto N/2) */
    float    dola_alpha;         /* APC plausibility mask alpha (default 0.1f) */
    float    dola_beta;          /* DoLa contrast weight beta (default 0.5f) */
} asmie_sampler_ext_t;

ASMIE_API asmie_sampler_ext_t asmie_sampler_ext_default(void);

/* Apply enabled v0.5 extended sampler transforms in-place (zero malloc). */
ASMIE_API asmie_status_t asmie_sampler_apply_ext(float *logits,
                                                 uint32_t vocab_size,
                                                 const int32_t *recent_tokens,
                                                 uint32_t recent_count,
                                                 asmie_sampler_ext_t *ext,
                                                 uint64_t *rng_state);

/* Attach extended sampler config to `ctx` for asmie_generate_tokens() (NULL disables). */
ASMIE_API asmie_status_t asmie_ctx_set_sampler_ext(asmie_ctx_t *ctx,
                                                   const asmie_sampler_ext_t *ext);

/* ============================================================================
 * 7. Online Weight Repacking & Extended v0.5 SIMD Kernels (GEMM / FA-2)
 * ============================================================================ */

typedef enum asmie_repack_layout_e {
    ASMIE_REPACK_AUTO    = 0, /* Select optimal interleaved layout for active host ISA */
    ASMIE_REPACK_Q4_0_R4 = 1, /* 4-row interleaved Q4_0 (72 B / 4x32, ARM SDOT/I8MM) */
    ASMIE_REPACK_Q4_0_R8 = 2, /* 8-row interleaved Q4_0 (144 B / 8x32, x86 AVX2/VNNI) */
    ASMIE_REPACK_Q4_K_R4 = 3, /* 4-row interleaved Q4_K w/ unpacked u8 scales (608 B / 4x256) */
    ASMIE_REPACK_Q8_0_R8 = 4, /* 8-row interleaved Q8_0 (272 B / 8x32, x86 AVX2/VNNI) */
    ASMIE_REPACK_Q4_K_R8 = 5  /* 8-row interleaved Q4_K w/ unpacked u8 scales (1216 B / 8x256) */
} asmie_repack_layout_t;

typedef struct asmie_fa2_params_s {
    uint32_t struct_size;     /* sizeof(asmie_fa2_params_t) */
    uint32_t n_q_heads;       /* Query heads in this GQA group (1..16) */
    uint32_t q_stride_floats; /* Stride between query heads in Q and O (floats) */
    uint32_t tree_nodes;      /* 0 = standard causal/decode; 1..16 = speculative tree verify */
    uint32_t tree_mask[16];   /* Bit j set iff tree node j is ancestor of node i */
    float   *h2o_scores;      /* Optional [kv_len] H2O attention-score accumulator (or NULL) */
    float    h2o_decay;       /* Decay multiplier applied to h2o_scores */
    uint32_t flags;           /* Reserved (0) */
} asmie_fa2_params_t;

ASMIE_API size_t asmie_repack_bytes_required(asmie_dtype_t src_dtype,
                                             size_t m,
                                             size_t k,
                                             asmie_repack_layout_t layout);

ASMIE_API asmie_status_t asmie_repack_weights(void *dst,
                                              size_t dst_bytes,
                                              const void *src,
                                              asmie_dtype_t src_dtype,
                                              size_t m,
                                              size_t k,
                                              asmie_repack_layout_t layout);

/* <= 6 args cross-ABI contract for all SIMD-dispatched v0.5 kernels */
ASMIE_API asmie_status_t asmie_gemv_repacked(float *y,
                                             const void *w_repacked,
                                             const void *x_quant,
                                             size_t m,
                                             size_t k,
                                             asmie_repack_layout_t layout);

ASMIE_API asmie_status_t asmie_gemm_tiled_mxfp4_f32(float *c,
                                                    const void *a,
                                                    const void *b_mxfp4,
                                                    const asmie_gemm_params_t *p);

ASMIE_API asmie_status_t asmie_gemm_tiled_q4_k_q8_k(float *c,
                                                    const void *a_q8k,
                                                    const void *b_q4k,
                                                    const asmie_gemm_params_t *p);

ASMIE_API asmie_status_t asmie_flash_attn_v2_f32(float *out,
                                                 const float *q,
                                                 const asmie_attn_params_t *base,
                                                 const asmie_fa2_params_t *v2);

/* Return active v0.5 acceleration backend label (e.g. "x86_64-avx2-v5"). */
ASMIE_API const char *asmie_accel_backend_name(void);

ASMIE_EXTERN_C_END

#endif /* ASMIE_ACCEL_H */
