/*
 * ASMIE - Assembly Inference Engine
 * src/accel/accel_internal.h - Internal v0.5.0 Acceleration Seam & Kernel VTable
 *
 * Strictly freestanding ISO C99. Connects all 6 Wave-2 subsystems cleanly
 * without modifying any frozen public struct size/offset (asmie_kops_t == 472 B,
 * asmie_ctx_t == 1200 B / 632 B MCU).
 *
 * Every symbol declared here is internal (hidden by pkg/libasmie.map local:*).
 */

#ifndef ASMIE_ACCEL_INTERNAL_H
#define ASMIE_ACCEL_INTERNAL_H

#include "../core/core_internal.h"

#if !ASMIE_ARCH_ARM_CORTEX_M

/* ============================================================================
 * 1. Internal v0.5 Extended Kernel VTable (0 B growth to public asmie_kops_t!)
 * ============================================================================ */

typedef struct asmie_kops_v5_s {
    const char *backend_name;
    uint64_t    active_isa;

    /* Online weight-repacked decode GEMVs */
    void (*gemv_q4_0_r4_q8_0)(float *y, const void *w_r4, const void *x_q8, size_t m, size_t k);
    void (*gemv_q4_0_r8_q8_0)(float *y, const void *w_r8, const void *x_q8, size_t m, size_t k);
    void (*gemv_q4_k_r4_q8_k)(float *y, const void *w_r4, const void *x_q8k, size_t m, size_t k);
    void (*gemv_q4_k_r8_q8_k)(float *y, const void *w_r8, const void *x_q8k, size_t m, size_t k);
    void (*gemv_q8_0_r8_q8_0)(float *y, const void *w_r8, const void *x_q8, size_t m, size_t k);

    /* New v0.5 quantized prefill GEMMs (M=1..N with zero M<8 cliff) */
    void (*gemm_tiled_q4_k_q8_k)(float *c, const void *a_q8k, const void *b_q4k,
                                 const asmie_gemm_params_t *p);
    void (*gemm_tiled_q6_k_q8_k)(float *c, const void *a_q8k, const void *b_q6k,
                                 const asmie_gemm_params_t *p);
    void (*gemm_tiled_mxfp4_q8_0)(float *c, const void *a_q8, const void *b_mxfp4,
                                  const asmie_gemm_params_t *p);
    void (*gemm_tiled_tq1_58_lut)(float *c, const void *a_lut, const void *b_tiles,
                                  const asmie_gemm_params_t *p);

    /* Integer MXFP4 x Q8_0 decode GEMV */
    void (*gemv_mxfp4_q8_0)(float *y, const void *w_mxfp4, const void *x_q8,
                            size_t m, size_t k);

    /* Fused layer norm+quant & Q4_K SwiGLU kernels */
    void (*rmsnorm_quant_q8_k)(void *out_q8k, const float *x, const float *w,
                               size_t n, float eps);
    void (*add_rmsnorm_quant_q8_0)(float *x_inout, const float *res, void *out_q8,
                                   const float *w, size_t n, float eps);
    void (*add_rmsnorm_quant_q8_k)(float *x_inout, const float *res, void *out_q8k,
                                   const float *w, size_t n, float eps);
    void (*fused_gate_up_swiglu_q4_k)(float *out, const void *w_gate, const void *w_up,
                                      const void *x_q8k, size_t m, size_t k);

    /* Quantized KV FlashAttention-2, SIMD TurboQuant+QJL, Grammar Bitset & Sampler */
    void (*flash_attn_q8_0_head_f32)(float *out, const float *q,
                                     const asmie_attn_params_t *p);
    void (*flash_attn_q4_0_head_f32)(float *out, const float *q,
                                     const asmie_attn_params_t *p);
    void (*flash_attn_gqa_group_f32)(float *out, const float *q,
                                     const asmie_attn_params_t *base,
                                     const asmie_fa2_params_t *v2);
    void (*turboquant_dot_3bit_simd)(float *out, const float *q_rot,
                                     const uint8_t *k_packed, uint32_t d);
    void (*turboquant_dot_qjl_1bit)(float *out, const float *q_s,
                                    const uint8_t *z_bits, uint32_t d);
    void (*apply_token_mask_f32)(float *logits, const uint64_t *bitset,
                                 uint32_t vocab_size);
    int32_t (*argmax_f32)(const float *x, uint32_t n);
} asmie_kops_v5_t;

/* Populate `v5` with portable defaults then overlay host x86_64 / AArch64 v5 ASM. */
void asmie_kops_v5_init(asmie_kops_v5_t *v5, uint64_t isa_flags);

/* Per-architecture v5 overlays (implemented in x86_64_dispatch.c / aarch64_dispatch.c) */
void asmie_kops_v5_register_x86_64(asmie_kops_v5_t *v5, uint64_t isa_flags);
void asmie_kops_v5_register_aarch64(asmie_kops_v5_t *v5, uint64_t isa_flags);

/* ============================================================================
 * 2. Private Per-Context v0.5 Extension Block (Attached via asmie_ctx_layout_t)
 *    Allocated from ctx->workspace ONLY when !ASMIE_MCU -> 0 B on Cortex-M &
 *    0 B on MCU host-sim!
 * ============================================================================ */

typedef struct asmie_v5_ctx_ext_s {
    const asmie_tok_index_t     *tok_index;      /* Attached fast tokenizer index */
    const asmie_grammar_cache_t *grammar_cache;  /* Attached XGrammar bitset cache */
    asmie_sampler_ext_t          sampler_ext;    /* Active extended sampler params + Mirostat mu */
    uint32_t                     has_sampler_ext;
    asmie_adaptive_kv_cfg_t      adaptive_kv;    /* Active adaptive TurboQuant + H2O cfg */
    uint32_t                     has_adaptive_kv;
    float                       *h2o_scores;     /* Optional H2O per-slot score table */
    size_t                       h2o_scores_len;
    uint8_t                     *kv_tier_bits;   /* Optional per-slot precision tag */
    uint32_t                     mla_absorbed;   /* 1 if MLA KV stores compressed [c_kv||k_R] */
    void                        *repacked_arena; /* Optional context-local repacked weights */
    size_t                       repacked_bytes;
    void                        *sam_state;      /* Optional arena-backed O(1) SAM automaton */
    size_t                       sam_bytes;
    uint32_t                    *moe_hot_hits;   /* Optional per-expert hit counters */
    asmie_kops_v5_t              kops_v5;        /* Active v5 extended kernel vtable */
} asmie_v5_ctx_ext_t;

/* Retrieve private v5 extension attached to `ctx` (NULL on MCU or invalid ctx). */
asmie_v5_ctx_ext_t *asmie_ctx_get_v5_ext(const asmie_ctx_t *ctx);

/* ============================================================================
 * 3. Cross-Bucket Internal Hooks (Strict Disjoint Wave-2 Ownership Seams)
 * ============================================================================ */

/* platform_cpu.c -> forward.c: physical P-core count (>= 1) to avoid SMT oversubscription */
uint32_t asmie_cpu_physical_cores(void);

/* asmie_attn_v5.c -> frontier_runtime.c: fast slicing-by-8 / HW CRC32 IEEE 802.3 */
uint32_t asmie_v5_crc32_ieee(uint32_t seed, const void *data, size_t len);

/* grammar.c -> asmie_grammar_v5.c: step frozen JSON/ENUM FSM over raw bytes */
int asmie_grammar_step_bytes_internal(asmie_grammar_t *g,
                                      const uint8_t *bytes,
                                      size_t len);

/* forward.c -> speculative.c / asmie_spec_v5.c / frontier_runtime.c:
 * Single batched GEMM pass returning all `n_tokens` rows of [n_tokens, vocab_size] logits. */
asmie_status_t asmie_eval_batch_all_logits(asmie_ctx_t *ctx,
                                           const int32_t *tokens,
                                           uint32_t n_tokens,
                                           uint32_t pos0,
                                           float *logits_matrix_out);

/* forward.c -> asmie_spec_v5.c:
 * Multi-branch speculative tree verification (up to 16 nodes) with ancestor bitmask. */
asmie_status_t asmie_eval_tree_batch(asmie_ctx_t *ctx,
                                     const int32_t *tokens,
                                     const uint32_t *depths,
                                     const uint32_t *tree_mask,
                                     uint32_t n_nodes,
                                     uint32_t pos0,
                                     float *logits_matrix_out);

/* forward.c -> asmie_sampler_v5.c / api.c:
 * DoLa layer-contrastive forward returning both premature and mature logits. */
asmie_status_t asmie_forward_dola_logits(asmie_ctx_t *ctx,
                                         int32_t token_id,
                                         uint32_t pos,
                                         uint32_t early_layer,
                                         float *early_logits_out,
                                         float **mature_logits_out);

#endif /* !ASMIE_ARCH_ARM_CORTEX_M */

#endif /* ASMIE_ACCEL_INTERNAL_H */
