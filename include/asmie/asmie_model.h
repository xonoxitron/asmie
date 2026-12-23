/*
 * ASMIE - Assembly Inference Engine
 * asmie_model.h - Universal LLM Architecture IR, KV Cache, Tokenizer, Sampler & Runtime Context
 *
 * Supports:
 *   - Dense Transformers (LLaMA 1/2/3, Mistral, Qwen2/2.5, Gemma 1/2, Phi-2/3, GPT-2)
 *   - BitNet b1.58 Ternary Transformers (SubLN + TQ1_58 LUT weights)
 *   - GQA / MQA and DeepSeek-V2/V3 Multi-Head Latent Attention (MLA)
 *   - Sparse Top-K Mixture-of-Experts (Mixtral, DeepSeek-MoE, Qwen-MoE)
 *   - Linear-Time State Space Models (Mamba / Mamba-2 / RWKV / Hybrid)
 *   - Quantized (F32/F16/I8/Q8_0/Q4_0) & Attention-Sink Ring KV Cache (StreamingLLM)
 *   - Zero-Overhead Self-Speculative (N-gram / LayerSkip) & Draft-Model Decoding
 *   - Deterministic Zero-Malloc Static SRAM MCU Profile & 671B+ Streaming Server Profile
 */

#ifndef ASMIE_MODEL_H
#define ASMIE_MODEL_H

#include "asmie_arena.h"
#include "asmie_kernels.h"
#include "asmie_platform.h"
#include "asmie_types.h"

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * 1. Architecture, Norm, Activation, RoPE & Layer Enums
 * ============================================================================ */

typedef enum asmie_arch_type_e {
    ASMIE_ARCH_UNKNOWN      = 0,
    ASMIE_ARCH_LLAMA        = 1,  /* LLaMA 1/2/3, Mistral, TinyLlama, SmolLM */
    ASMIE_ARCH_QWEN2        = 2,  /* Qwen 2 / 2.5 (QKV biases, GQA) */
    ASMIE_ARCH_GEMMA        = 3,  /* Gemma 1/2 (RMSNorm+1, GeGLU, softcap) */
    ASMIE_ARCH_PHI3         = 4,  /* Phi-2/3 (fused QKV / LayerNorm / partial RoPE) */
    ASMIE_ARCH_GPT2         = 5,  /* GPT-2 (abs pos emb, LayerNorm, GELU, biases) */
    ASMIE_ARCH_BITNET       = 6,  /* BitNet b1.58 (SubLN, TQ1_58 ternary) */
    ASMIE_ARCH_DEEPSEEK_MLA = 7,  /* DeepSeek-V2/V3 (Multi-Head Latent Attn + MoE) */
    ASMIE_ARCH_MIXTRAL_MOE  = 8,  /* Sparse Top-K MoE Transformer */
    ASMIE_ARCH_MAMBA        = 9,  /* Mamba / Mamba-2 Selective SSM */
    ASMIE_ARCH_RWKV         = 10, /* RWKV linear-time RNN/SSM */
    ASMIE_ARCH_HYBRID       = 11, /* Hybrid Attention + SSM layers */
    ASMIE_ARCH_QWEN3_NEXT   = 12, /* Qwen3 / Qwen3-Next (QK-Norm, 3:1 Gated DeltaNet + MoE) */
    ASMIE_ARCH_LLAMA4       = 13, /* Llama-4 Scout/Maverick (iRoPE/NoPE + MoE) */
    ASMIE_ARCH_GEMMA3       = 14  /* Gemma-3 (QK-Norm + local/global sliding window & RoPE) */
} asmie_arch_type_t;

typedef enum asmie_layer_type_e {
    ASMIE_LAYER_DENSE_ATTN     = 0,
    ASMIE_LAYER_MOE_ATTN       = 1,
    ASMIE_LAYER_MLA_MOE        = 2,
    ASMIE_LAYER_MAMBA_SSM      = 3,
    ASMIE_LAYER_RWKV_SSM       = 4,
    ASMIE_LAYER_GATED_DELTANET = 5
} asmie_layer_type_t;

/* Per-layer structural flags (asmie_layer_weights_t.layer_flags) */
#define ASMIE_LAYER_FLAG_NOPE           (UINT32_C(1) << 0) /* Skip RoPE on this layer (Llama-4 iRoPE) */
#define ASMIE_LAYER_FLAG_QK_NORM        (UINT32_C(1) << 1) /* Per-head Q/K RMSNorm (Qwen3 / Gemma-3) */
#define ASMIE_LAYER_FLAG_ATTN_OUT_GATE  (UINT32_C(1) << 2) /* Sigmoid output gate wo_gate after attention */
#define ASMIE_LAYER_FLAG_SLIDING_WINDOW (UINT32_C(1) << 3) /* Enforce per-layer sliding window (Gemma-3) */

typedef enum asmie_norm_type_e {
    ASMIE_NORM_RMS       = 0, /* Standard RMSNorm */
    ASMIE_NORM_RMS_GEMMA = 1, /* Gemma RMSNorm: y = x * rsqrt(ms + eps) * (1 + w) */
    ASMIE_NORM_LAYER     = 2, /* LayerNorm with optional bias */
    ASMIE_NORM_SUBLN     = 3  /* BitNet SubLN (pre + post sub-layer RMSNorm) */
} asmie_norm_type_t;

typedef enum asmie_act_type_e {
    ASMIE_ACT_SWIGLU = 0, /* silu(gate) * up */
    ASMIE_ACT_GEGLU  = 1, /* gelu(gate) * up */
    ASMIE_ACT_SILU   = 2,
    ASMIE_ACT_GELU   = 3,
    ASMIE_ACT_RELU2  = 4  /* max(0, x)^2 (BitNet / Primer) */
} asmie_act_type_t;

typedef enum asmie_rope_mode_e {
    ASMIE_ROPE_LLAMA = 0, /* Interleaved pairs (2i, 2i+1) */
    ASMIE_ROPE_NEOX  = 1, /* Split-half (i, i + rot_dim/2) */
    ASMIE_ROPE_NONE  = 2  /* Learned absolute positional embeddings */
} asmie_rope_mode_t;

/* Model capability / structural flags */
#define ASMIE_MODEL_FLAG_TIE_EMBEDDINGS (UINT32_C(1) << 0) /* lm_head aliases tok_emb */
#define ASMIE_MODEL_FLAG_HAS_QKV_BIAS   (UINT32_C(1) << 1)
#define ASMIE_MODEL_FLAG_HAS_FFN_BIAS   (UINT32_C(1) << 2)
#define ASMIE_MODEL_FLAG_HAS_POS_EMB    (UINT32_C(1) << 3)
#define ASMIE_MODEL_FLAG_XIP_WEIGHTS    (UINT32_C(1) << 4) /* Weights execute in-place from Flash */
#define ASMIE_MODEL_FLAG_STREAM_LAYERS  (UINT32_C(1) << 5) /* Out-of-core layer streaming */
#define ASMIE_MODEL_FLAG_SCALE_EMB      (UINT32_C(1) << 6) /* Gemma sqrt(hidden_size) emb scaling */

/* ============================================================================
 * 2. Universal Model Hyperparameter Configuration
 * ============================================================================ */

typedef struct asmie_model_config_s {
    asmie_arch_type_t arch;
    asmie_norm_type_t norm_type;
    asmie_act_type_t  act_type;
    asmie_rope_mode_t rope_mode;
    asmie_dtype_t     weight_dtype;
    uint32_t          flags;

    /* Core Transformer dimensions */
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;

    /* RoPE & Numerical parameters */
    uint32_t rope_dim;            /* <= head_dim; 0 implies full head_dim */
    float    rope_freq_base;      /* Typically 10000.0f or 500000.0f */
    float    rope_freq_scale;     /* 1.0f default; <1.0f for linear scaling */
    float    norm_eps;            /* Typically 1e-5f or 1e-6f */
    float    attn_scale;          /* 0.0f -> auto 1/sqrt(head_dim) */
    float    attn_logit_softcap;  /* Gemma-2 attention logit cap (0 = off) */
    float    final_logit_softcap; /* Gemma-2 final logit cap (0 = off) */
    uint32_t sliding_window;      /* 0 = full attention */

    /* Multi-Head Latent Attention (DeepSeek-V2/V3) */
    uint32_t kv_lora_rank;
    uint32_t q_lora_rank;
    uint32_t qk_nope_head_dim;
    uint32_t qk_rope_head_dim;
    uint32_t v_head_dim;          /* 0 -> same as head_dim */

    /* Sparse Mixture-of-Experts (MoE) */
    uint32_t n_experts;           /* 0 = dense FFN */
    uint32_t n_experts_used;      /* Top-K active experts per token */
    uint32_t n_shared_experts;    /* Always-active shared experts (DeepSeek) */
    uint32_t expert_ffn_dim;      /* Per-expert intermediate_size */
    uint32_t moe_layer_freq;      /* Every Nth layer is MoE (1 = all) */

    /* State Space Model (Mamba / RWKV) */
    uint32_t ssm_d_state;
    uint32_t ssm_d_conv;
    uint32_t ssm_dt_rank;
    uint32_t ssm_expand;
} asmie_model_config_t;

/* ============================================================================
 * 3. Canonical Layer & Model Weight Containers
 * ============================================================================ */

typedef struct asmie_moe_expert_s {
    asmie_tensor_t w_gate;
    asmie_tensor_t w_up;
    asmie_tensor_t w_down;
} asmie_moe_expert_t;

typedef struct asmie_layer_weights_s {
    asmie_layer_type_t type;

    /* Pre-attention / pre-SSM norm */
    asmie_tensor_t attn_norm_w;
    asmie_tensor_t attn_norm_b;

    /* Standard / GQA / MQA Attention projections */
    asmie_tensor_t wq;
    asmie_tensor_t wk;
    asmie_tensor_t wv;
    asmie_tensor_t wo;
    asmie_tensor_t bq;
    asmie_tensor_t bk;
    asmie_tensor_t bv;
    asmie_tensor_t bo;
    asmie_tensor_t wqkv;          /* Optional fused QKV (Phi/GPT-2) */
    asmie_tensor_t bqkv;

    /* DeepSeek MLA projections */
    asmie_tensor_t wq_a;
    asmie_tensor_t q_a_norm;
    asmie_tensor_t wq_b;
    asmie_tensor_t wkv_a;
    asmie_tensor_t kv_a_norm;
    asmie_tensor_t wkv_b;

    /* BitNet SubLN / Gemma post-attention norm */
    asmie_tensor_t attn_sub_norm_w;
    asmie_tensor_t ffn_norm_w;
    asmie_tensor_t ffn_norm_b;
    asmie_tensor_t ffn_sub_norm_w;

    /* Dense FFN projections */
    asmie_tensor_t w_gate;
    asmie_tensor_t w_up;
    asmie_tensor_t w_down;
    asmie_tensor_t b_gate;
    asmie_tensor_t b_up;
    asmie_tensor_t b_down;

    /* Sparse MoE routing & experts */
    asmie_tensor_t      moe_router_w;
    asmie_moe_expert_t *experts;        /* Array[n_experts] or NULL */
    asmie_moe_expert_t *shared_experts; /* Array[n_shared_experts] or NULL */

    /* SSM (Mamba / RWKV) weights */
    asmie_tensor_t ssm_in_proj;
    asmie_tensor_t ssm_conv1d_w;
    asmie_tensor_t ssm_conv1d_b;
    asmie_tensor_t ssm_x_proj;
    asmie_tensor_t ssm_dt_proj_w;
    asmie_tensor_t ssm_dt_proj_b;
    asmie_tensor_t ssm_a_log;
    asmie_tensor_t ssm_d_skip;
    asmie_tensor_t ssm_out_proj;

    /* Out-of-core layer streaming byte span in backing IO (for 671B+ models) */
    uint64_t io_layer_offset;
    uint64_t io_layer_bytes;
#if !ASMIE_ARCH_ARM_CORTEX_M
    /* 2026 Frontier layer extensions (Qwen3-Next Gated DeltaNet, QK-Norm, Llama-4 iRoPE, Gemma-3; 0 B on Cortex-M) */
    asmie_tensor_t q_norm_w;
    asmie_tensor_t k_norm_w;
    asmie_tensor_t wo_gate;
    asmie_tensor_t dn_a_proj;
    asmie_tensor_t dn_b_proj;
    asmie_tensor_t dn_g_proj;
    asmie_tensor_t dn_norm_w;
    uint32_t       layer_flags;
    uint32_t       layer_sliding_window;
    float          layer_rope_freq_base;
#endif
} asmie_layer_weights_t;

/* ============================================================================
 * 4. Zero-Malloc Tokenizer (BPE / SentencePiece / WordPiece / Byte-Level)
 * ============================================================================ */

typedef enum asmie_tok_type_e {
    ASMIE_TOK_NONE      = 0,
    ASMIE_TOK_SPM       = 1, /* SentencePiece Unigram / BPE (LLaMA 1/2, llama2.c) */
    ASMIE_TOK_BPE       = 2, /* Byte-level BPE (LLaMA 3, GPT-2, Qwen2) */
    ASMIE_TOK_WORDPIECE = 3,
    ASMIE_TOK_RAW_BYTE  = 4  /* 256-entry direct byte tokenizer for micro-LLMs */
} asmie_tok_type_t;

typedef struct asmie_tokenizer_s {
    asmie_tok_type_t type;
    uint32_t         vocab_size;
    int32_t          bos_id;
    int32_t          eos_id;
    int32_t          pad_id;
    int32_t          unk_id;
    int32_t          eot_id;

    /* XIP / mmap-friendly flat tables (zero per-token heap allocations) */
    const char     *string_blob;
    uint32_t        string_blob_bytes;
    const uint32_t *token_offsets; /* Array[vocab_size] into string_blob */
    const uint16_t *token_lens;    /* Array[vocab_size] */
    const float    *token_scores;  /* Array[vocab_size] (SentencePiece) or NULL */

    /* Optional BPE merge rank table */
    const char     *merges_blob;
    uint32_t        n_merges;
    uint32_t        flags;
} asmie_tokenizer_t;

ASMIE_API asmie_status_t asmie_tokenize(const asmie_tokenizer_t *tok,
                                        const char *text, size_t text_len,
                                        int32_t *out_ids, size_t max_ids,
                                        size_t *out_count, bool add_bos);

ASMIE_API asmie_status_t asmie_detokenize(const asmie_tokenizer_t *tok,
                                          int32_t token_id,
                                          char *out_buf, size_t out_cap,
                                          size_t *out_len);

/* ============================================================================
 * 5. Model Handle
 * ============================================================================ */

typedef struct asmie_model_s {
    asmie_model_config_t   cfg;
    asmie_io_t             io;           /* Backing mmap / XIP Flash / stream */
    asmie_tokenizer_t      tokenizer;

    /* Global embeddings & output head */
    asmie_tensor_t         tok_emb;
    asmie_tensor_t         pos_emb;      /* Optional (GPT-2) */
    asmie_tensor_t         out_norm_w;
    asmie_tensor_t         out_norm_b;
    asmie_tensor_t         lm_head;      /* Aliases tok_emb if TIE_EMBEDDINGS */

    /* Per-layer weight descriptors */
    asmie_layer_weights_t *layers;       /* Array[cfg.n_layers] */

    /* Ownership / metadata arena (for layer descriptor arrays on MCU or host) */
    asmie_arena_t          meta_arena;
    uint32_t               format_id;    /* Source asmie_format_t */
    uint32_t               owns_io;
    uint32_t               owns_meta;
    uint32_t               reserved;
} asmie_model_t;

ASMIE_API void asmie_model_free(asmie_model_t *model);

/* ============================================================================
 * 6. Quantized & Attention-Sink Ring KV Cache + SSM Recurrent State
 * ============================================================================ */

typedef enum asmie_kv_quant_e {
    ASMIE_KV_F32        = 0,
    ASMIE_KV_F16        = 1,
    ASMIE_KV_I8         = 2,
    ASMIE_KV_Q8_0       = 3,
    ASMIE_KV_Q4_0       = 4,
    ASMIE_KV_TURBOQUANT = 5 /* FWHT orthonormal rotation + 3-bit Lloyd-Max KV compression */
} asmie_kv_quant_t;

typedef struct asmie_kv_cache_s {
    asmie_dtype_t kv_dtype;         /* F32, F16, I8, Q8_0, Q4_0 */
    uint32_t      n_layers;
    uint32_t      n_kv_heads;
    uint32_t      head_dim;
    uint32_t      v_head_dim;

    /* Ring buffer / StreamingLLM attention-sink geometry */
    uint32_t      max_seq_len;      /* Total allocated token slots per layer */
    uint32_t      sink_len;         /* Pinned sink tokens [0, sink_len); 0 = linear */
    uint32_t      seq_len;          /* Currently valid KV tokens (<= max_seq_len) */
    uint32_t      ring_head;        /* Next eviction/write slot in [sink_len, max_seq_len) */
    uint64_t      total_seen;       /* Monotonic logical position counter */

    /* Flat backing buffers (allocated inside arena or caller SRAM) */
    void         *k_data;
    void         *v_data;
    float        *k_scales;         /* Per-token-head scales for I8 KV cache */
    float        *v_scales;
    size_t        layer_stride_k;   /* Bytes per layer in k_data */
    size_t        layer_stride_v;   /* Bytes per layer in v_data */
    size_t        head_stride_k;    /* Bytes per kv_head within a layer */
    size_t        head_stride_v;
    size_t        token_stride_k;   /* Bytes per token within a head */
    size_t        token_stride_v;

    /* Optional PagedAttention block table (server multi-sequence) */
    uint32_t      page_size;        /* 0 = contiguous / ring */
    uint32_t      n_pages;
    int32_t      *page_table;

    /* Optional SSM recurrent state (Mamba / RWKV / Hybrid) */
    float        *ssm_conv_state;
    float        *ssm_h_state;
    size_t        ssm_state_bytes;
} asmie_kv_cache_t;

/* ============================================================================
 * 7. Constrained Decoding: Logit Processor Hook & Zero-Malloc Grammar FSM
 * ============================================================================ */

/*
 * Optional pre-sampling logit processor callback invoked inside
 * asmie_sampler_sample() before temperature/top-k/top-p selection.
 * May mask disallowed token IDs to -INFINITY or apply biases in-place.
 */
typedef void (*asmie_logit_proc_cb)(float *logits, uint32_t vocab_size,
                                    void *user_ctx);

typedef enum asmie_grammar_mode_e {
    ASMIE_GRAMMAR_NONE = 0, /* Unconstrained decoding */
    ASMIE_GRAMMAR_JSON = 1, /* Strict RFC 8259 JSON object/value FSM */
    ASMIE_GRAMMAR_ENUM = 2  /* Closed-set exact string enumeration FSM */
} asmie_grammar_mode_t;

#define ASMIE_GRAMMAR_MAX_DEPTH 32U

/*
 * Fixed-size, zero-malloc freestanding constrained decoding state machine.
 * Supports up to 32 levels of nested JSON containers or arbitrary closed-set
 * string enumerations with zero dynamic allocations.
 */
typedef struct asmie_grammar_s {
    asmie_grammar_mode_t mode;
    uint8_t              stack[ASMIE_GRAMMAR_MAX_DEPTH]; /* JSON container stack */
    uint32_t             depth;              /* Active nesting depth (0..32) */
    uint32_t             state;              /* Mode-specific FSM state */
    uint32_t             substate;           /* String escape / unicode / literal cursor */
    uint32_t             json_flags;         /* Auxiliary JSON token/separator flags */
    const char * const  *enum_choices;       /* Caller-owned array[n_choices] (ENUM mode) */
    uint32_t             n_choices;          /* Number of enum choices */
    uint32_t             matched_prefix_len; /* Bytes matched so far (ENUM mode) */
    uint32_t             matched_choice_idx; /* Representative surviving choice index */
    uint32_t             failed;             /* 1 if emitted stream diverged from grammar */
    uint32_t             complete;           /* 1 if grammar reached a valid accepting state */
} asmie_grammar_t;

ASMIE_API asmie_status_t asmie_grammar_init_json(asmie_grammar_t *g);
ASMIE_API asmie_status_t asmie_grammar_init_enum(asmie_grammar_t *g,
                                                 const char * const *choices,
                                                 uint32_t n_choices);
ASMIE_API void           asmie_grammar_reset(asmie_grammar_t *g);
ASMIE_API asmie_status_t asmie_grammar_filter_logits(const asmie_grammar_t *g,
                                                     const asmie_tokenizer_t *tok,
                                                     float *logits,
                                                     uint32_t vocab_size);
ASMIE_API asmie_status_t asmie_grammar_accept_token(asmie_grammar_t *g,
                                                    const asmie_tokenizer_t *tok,
                                                    int32_t token_id);

/* ============================================================================
 * 8. Sampler Configuration & Deterministic PRNG State
 * ============================================================================ */

typedef struct asmie_sampler_config_s {
    float                    temperature;      /* 0.0f = greedy argmax */
    float                    top_p;            /* Nucleus threshold in (0, 1]; 1.0f = disabled */
    float                    min_p;            /* Min-P threshold in [0, 1); 0.0f = disabled */
    uint32_t                 top_k;            /* 0 = disabled */
    float                    repeat_penalty;   /* 1.0f = disabled */
    float                    freq_penalty;     /* 0.0f = disabled */
    float                    presence_penalty; /* 0.0f = disabled */
    uint32_t                 repeat_last_n;    /* Penalty lookback window */
    uint64_t                 seed;             /* Deterministic xorshift64* PRNG seed */
    asmie_logit_proc_cb      logit_proc;       /* Optional pre-sampling logit processor */
    void                    *logit_proc_ctx;   /* Opaque user pointer for logit_proc */
    asmie_grammar_t         *grammar;          /* Optional constrained decoding FSM */
    const asmie_tokenizer_t *grammar_tok;      /* Tokenizer paired with `grammar` */
} asmie_sampler_config_t;

typedef struct asmie_sampler_state_s {
    asmie_sampler_config_t cfg;
    uint64_t               rng_state;
    int32_t               *recent_tokens; /* Ring buffer[repeat_last_n] or NULL */
    uint32_t               recent_count;
    uint32_t               recent_head;
} asmie_sampler_state_t;

ASMIE_API asmie_sampler_config_t asmie_sampler_default_config(void);
ASMIE_API void    asmie_sampler_init(asmie_sampler_state_t *st,
                                     const asmie_sampler_config_t *cfg,
                                     int32_t *recent_buf);
ASMIE_API int32_t asmie_sampler_greedy(const float *logits, uint32_t vocab_size);
ASMIE_API int32_t asmie_sampler_sample(asmie_sampler_state_t *st,
                                       float *logits, uint32_t vocab_size,
                                       asmie_arena_t *scratch);

/* ============================================================================
 * 9. Speculative Decoding (N-gram / LayerSkip / Draft Model)
 * ============================================================================ */

typedef enum asmie_spec_mode_e {
    ASMIE_SPEC_NONE        = 0,
    ASMIE_SPEC_NGRAM       = 1, /* Zero-memory prompt-lookup N-gram suffix match */
    ASMIE_SPEC_LAYERSKIP   = 2, /* Self-speculative early exit at draft_exit_layer */
    ASMIE_SPEC_DRAFT_MODEL = 3  /* External lightweight draft model */
} asmie_spec_mode_t;

typedef struct asmie_spec_config_s {
    asmie_spec_mode_t mode;
    uint32_t          draft_k;          /* Tokens drafted per verify step (e.g. 4..8) */
    uint32_t          ngram_min;        /* Min match length (e.g. 2) */
    uint32_t          ngram_max;        /* Max match length (e.g. 5) */
    uint32_t          draft_exit_layer; /* LayerSkip early-exit layer index */
    asmie_model_t    *draft_model;      /* Only for ASMIE_SPEC_DRAFT_MODEL */
} asmie_spec_config_t;

typedef struct asmie_spec_state_s {
    asmie_spec_config_t cfg;
    int32_t            *history_tokens; /* Prompt + generated ring for N-gram lookup */
    uint32_t            history_cap;
    uint32_t            history_len;
    uint64_t            total_drafted;
    uint64_t            total_accepted;
    uint64_t            total_steps;
} asmie_spec_state_t;

/*
 * Token emission callback invoked for each generated token.
 * Return 0 to continue generation, or non-zero to stop early.
 */
typedef int (*asmie_token_cb)(int32_t token_id, const char *piece,
                              size_t piece_len, void *user_ctx);

/* ============================================================================
 * 10. Execution Context, Parameters, Telemetry & Per-Op Cycle Profiler
 * ============================================================================ */

#define ASMIE_CTX_FLAG_ZEROIZE_ON_FREE (UINT32_C(1) << 0) /* Scrub RAM/KV/logits on deinit/reset */
#define ASMIE_CTX_FLAG_PROFILE         (UINT32_C(1) << 1) /* Collect per-op cycle/ns telemetry */
#define ASMIE_CTX_FLAG_TURBOQUANT_KV   (UINT32_C(1) << 2) /* Enable 3-bit FWHT TurboQuant KV cache */

typedef struct asmie_ctx_params_s {
    uint32_t            max_seq_len;        /* 0 -> use model default */
    uint32_t            max_batch_tokens;   /* Prefill tile width (1 for MCU decode-only) */
    uint32_t            n_threads;          /* 0 -> auto; 1 for MCU / single-thread */
    uint32_t            kv_sink_len;        /* StreamingLLM sink count (0 = linear KV) */
    asmie_dtype_t       kv_dtype;           /* F32, F16, I8, Q8_0, Q4_0 */
    uint64_t            isa_force_mask;     /* 0 -> auto-detect best ISA */
    uint32_t            enable_fused_ops;   /* 1 -> fused RMSNorm+Q8_0 & Gate+Up SwiGLU */
    uint32_t            stream_buf_bytes;   /* Out-of-core layer staging buffer (0 = auto) */
    asmie_spec_config_t spec;
    uint32_t            flags;              /* Bitmask of ASMIE_CTX_FLAG_* */
} asmie_ctx_params_t;

typedef struct asmie_perf_stats_s {
    uint64_t prompt_tokens;
    uint64_t eval_tokens;
    uint64_t prompt_time_ns;
    uint64_t eval_time_ns;
    uint64_t bytes_streamed;
    size_t   peak_ram_bytes;
    uint64_t spec_drafted;
    uint64_t spec_accepted;
} asmie_perf_stats_t;

typedef struct asmie_op_profile_entry_s {
    uint64_t calls;
    uint64_t ns;
    uint64_t cycles;
} asmie_op_profile_entry_t;

typedef struct asmie_op_profile_s {
    asmie_op_profile_entry_t norm;
    asmie_op_profile_entry_t qkv;
    asmie_op_profile_entry_t rope;
    asmie_op_profile_entry_t attn;
    asmie_op_profile_entry_t ffn;
    asmie_op_profile_entry_t lm_head;
    asmie_op_profile_entry_t sample;
    asmie_op_profile_entry_t other;
    uint64_t                 tokens_profiled;
} asmie_op_profile_t;

typedef struct asmie_ctx_s {
    const asmie_model_t *model;
    asmie_ctx_params_t   params;
    asmie_kops_t         kops;
    asmie_arena_t        workspace;       /* Static-liveness activation arena */
    asmie_kv_cache_t     kv;
    asmie_threadpool_t  *tp;
    asmie_spec_state_t   spec;
    asmie_perf_stats_t   perf;

    /* Pre-planned static-liveness activation buffers & RoPE cos/sin cache */
    float               *logits;          /* Array[cfg.vocab_size] */
    float               *rope_cos;        /* Optional precomputed cos table */
    float               *rope_sin;        /* Optional precomputed sin table */
    void                *stream_staging;  /* Out-of-core double-buffered layer stage */
    size_t               stream_staging_bytes;
    uint32_t             owns_backing_ram;
    uint32_t             owns_tp;
#if !ASMIE_ARCH_ARM_CORTEX_M
    asmie_op_profile_t   op_profile;      /* Per-op cycle/ns profiler (0 B on Cortex-M) */
    float               *last_embedding;  /* Post-final-norm hidden state [cfg.hidden_size] (0 B on Cortex-M) */
    uint32_t             has_embedding;   /* 1 after eval_token/eval_batch populates last_embedding */
    uint32_t             turboquant_seed; /* Deterministic FWHT Rademacher seed for TurboQuant KV */
    const void          *attached_lora;   /* Opaque const asmie_lora_t * (keeps header DAG acyclic) */
    float               *deltanet_state;  /* Gated DeltaNet recurrent state (0 B on Cortex-M) */
    uint32_t             deltanet_state_floats;
#endif
} asmie_ctx_t;

ASMIE_API asmie_ctx_params_t asmie_ctx_default_params(void);

/* Deterministically compute exact peak RAM required BEFORE allocating a byte. */
ASMIE_API asmie_status_t asmie_ctx_estimate_memory(const asmie_model_t *model,
                                                   const asmie_ctx_params_t *params,
                                                   asmie_memory_budget_t *budget_out);

/*
 * Zero-malloc static initialization over caller-provided SRAM/RAM buffer.
 * Ideal for bare-metal Cortex-M MCUs and deterministic real-time systems.
 */
ASMIE_API asmie_status_t asmie_ctx_init_static(asmie_ctx_t *ctx,
                                               const asmie_model_t *model,
                                               const asmie_ctx_params_t *params,
                                               void *backing_ram,
                                               size_t backing_ram_bytes);

#if !ASMIE_FREESTANDING
/* Hosted convenience allocation & cleanup wrappers. */
ASMIE_API asmie_status_t asmie_ctx_create(asmie_ctx_t **ctx_out,
                                          const asmie_model_t *model,
                                          const asmie_ctx_params_t *params);
ASMIE_API void           asmie_ctx_destroy(asmie_ctx_t *ctx);
#endif

ASMIE_API void           asmie_ctx_deinit(asmie_ctx_t *ctx);
ASMIE_API void           asmie_ctx_reset_kv(asmie_ctx_t *ctx);
ASMIE_API void           asmie_ctx_zeroize(asmie_ctx_t *ctx);
ASMIE_API asmie_status_t asmie_ctx_get_profile(const asmie_ctx_t *ctx,
                                               asmie_op_profile_t *out);
ASMIE_API void           asmie_ctx_reset_profile(asmie_ctx_t *ctx);

#if !ASMIE_ARCH_ARM_CORTEX_M
/*
 * Copy the L2-normalized final post-norm hidden state from the most recent
 * asmie_eval_token() or asmie_eval_batch() call into `out[0..hidden_size-1]`.
 * Writes `cfg.hidden_size` into `*out_dim` when non-NULL.
 * Returns ASMIE_ERR_STATE if no token has been evaluated yet, or
 * ASMIE_ERR_BOUNDS if `dim < cfg.hidden_size`.
 */
ASMIE_API asmie_status_t asmie_ctx_get_embedding(const asmie_ctx_t *ctx,
                                                 float *out,
                                                 uint32_t dim,
                                                 uint32_t *out_dim);
#endif

/* Single-token decode step (invokes assembly GEMV & fused microkernels). */
ASMIE_API asmie_status_t asmie_eval_token(asmie_ctx_t *ctx,
                                          int32_t token_id,
                                          uint32_t pos,
                                          float **logits_out);

/* Multi-token prefill step (invokes register-tiled assembly GEMM microkernels). */
ASMIE_API asmie_status_t asmie_eval_batch(asmie_ctx_t *ctx,
                                          const int32_t *tokens,
                                          uint32_t n_tokens,
                                          uint32_t pos0,
                                          float **logits_out);

/* Speculative draft + target batch verification step. */
ASMIE_API asmie_status_t asmie_eval_speculative(asmie_ctx_t *ctx,
                                                int32_t last_token,
                                                uint32_t pos,
                                                asmie_sampler_state_t *sampler,
                                                int32_t *out_tokens,
                                                uint32_t max_out,
                                                uint32_t *n_accepted_out);

ASMIE_EXTERN_C_END

#endif /* ASMIE_MODEL_H */
