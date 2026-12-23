/*
 * ASMIE - Assembly Inference Engine
 * asmie_kernels.h - Cross-ABI Assembly Kernel Dispatch VTable & Parameter Structs
 *
 * STRICT CROSS-ABI CONTRACT (SysV AMD64 / Win64 / AAPCS64 / AAPCS32 / RV64 / WASM):
 *   1. Every assembly-backed kernel takes <= 6 total arguments (hot paths <= 4-5
 *      pure pointer/integer arguments so Win64 and AAPCS32 need zero stack spills).
 *   2. Zero `float` return values: scalar dot outputs write to `float *out` to
 *      eliminate soft-float vs hard-float ABI divergence on ARM Cortex-M & RISC-V.
 *   3. All parameter structs have compile-time asserted fixed byte offsets with
 *      zero hidden padding for direct assembly displacement loads.
 */

#ifndef ASMIE_KERNELS_H
#define ASMIE_KERNELS_H

#include "asmie_platform.h"
#include "asmie_types.h"

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * 1. Fixed-Offset Assembly Kernel Parameter Structs
 * ============================================================================ */

#define ASMIE_GEMM_FLAG_ACCUM       (UINT32_C(1) << 0) /* C += A * B^T (else overwrite) */
#define ASMIE_GEMM_FLAG_B_TRANSPOSE (UINT32_C(1) << 1) /* B is [N, K] row-major (default) */

/*
 * Tiled GEMM parameters (48 bytes; IDENTICAL layout on 32-bit and 64-bit!).
 * Passed as arg 4: gemm_tiled_*(float *c, const void *a, const void *b, const asmie_gemm_params_t *p)
 */
typedef struct asmie_gemm_params_s {
    uint32_t m;         /* +0  : Output rows (tokens) */
    uint32_t n;         /* +4  : Output cols (out_features) */
    uint32_t k;         /* +8  : Inner reduction dimension */
    uint32_t flags;     /* +12 : ASMIE_GEMM_FLAG_* */
    uint64_t ldc_bytes; /* +16 : Row stride of C in bytes */
    uint64_t lda_bytes; /* +24 : Row stride of A in bytes */
    uint64_t ldb_bytes; /* +32 : Row stride of B in bytes */
    uint32_t dtype_a;   /* +40 : asmie_dtype_t of A */
    uint32_t dtype_b;   /* +44 : asmie_dtype_t of B */
} asmie_gemm_params_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_gemm_params_t) == 48, gemm_params_size_48);
ASMIE_STATIC_ASSERT(offsetof(asmie_gemm_params_t, m) == 0, gemm_params_m_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_gemm_params_t, n) == 4, gemm_params_n_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_gemm_params_t, k) == 8, gemm_params_k_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_gemm_params_t, flags) == 12, gemm_params_flags_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_gemm_params_t, ldc_bytes) == 16, gemm_params_ldc_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_gemm_params_t, lda_bytes) == 24, gemm_params_lda_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_gemm_params_t, ldb_bytes) == 32, gemm_params_ldb_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_gemm_params_t, dtype_a) == 40, gemm_params_dta_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_gemm_params_t, dtype_b) == 44, gemm_params_dtb_off);

/*
 * Rotary Positional Embedding parameters:
 *   64-bit: 48 bytes (cos_row@0, sin_row@8, n_heads@16, head_dim@20, rot_dim@24,
 *                     head_stride@28, mode@32, pos@36, freq_base@40, freq_scale@44)
 *   32-bit: 40 bytes (cos_row@0, sin_row@4, n_heads@8,  head_dim@12, rot_dim@16,
 *                     head_stride@20, mode@24, pos@28, freq_base@32, freq_scale@36)
 * Passed as arg 2: rope_f32(float *x, const asmie_rope_params_t *p)
 */
typedef struct asmie_rope_params_s {
    const float *cos_row;     /* Precomputed cos[rot_dim/2] for `pos` (or NULL) */
    const float *sin_row;     /* Precomputed sin[rot_dim/2] for `pos` (or NULL) */
    uint32_t     n_heads;     /* Number of heads in x */
    uint32_t     head_dim;    /* Full elements per head */
    uint32_t     rot_dim;     /* Rotary elements per head (<= head_dim, even) */
    uint32_t     head_stride; /* Stride between heads in floats (>= head_dim) */
    uint32_t     mode;        /* 0 = LLAMA interleaved (2i,2i+1), 1 = NEOX split-half */
    uint32_t     pos;         /* Sequence position (fallback if cos/sin NULL) */
    float        freq_base;   /* RoPE theta base (e.g. 10000.0f / 500000.0f) */
    float        freq_scale;  /* Frequency scaling factor (default 1.0f) */
} asmie_rope_params_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_rope_params_t) == (2U * ASMIE_PTR_SIZE + 32U), rope_params_size);
ASMIE_STATIC_ASSERT(offsetof(asmie_rope_params_t, n_heads) == (2U * ASMIE_PTR_SIZE), rope_params_nheads_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_rope_params_t, mode) == (2U * ASMIE_PTR_SIZE + 16U), rope_params_mode_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_rope_params_t, freq_base) == (2U * ASMIE_PTR_SIZE + 24U), rope_params_base_off);

/*
 * Online-Tiled FlashAttention Head parameters (O(head_dim) working SRAM):
 *   Supports F32, F16, I8 (per-token scale), Q8_0, and Q4_0 KV caches,
 *   GQA/MQA, StreamingLLM attention-sink ring buffer, Gemma-2 softcap, and
 *   DeepSeek MLA (head_dim != v_head_dim).
 *
 *   64-bit: 80 bytes (5 ptrs @ 0..32, 8x u32 @ 40..68, 2x float @ 72..76)
 *   32-bit: 60 bytes (5 ptrs @ 0..16, 8x u32 @ 20..48, 2x float @ 52..56)
 * Passed as arg 3: flash_attn_head_f32(float *out, const float *q, const asmie_attn_params_t *p)
 */
typedef struct asmie_attn_params_s {
    const void  *k_cache;         /* Base pointer for this KV head's K tokens */
    const void  *v_cache;         /* Base pointer for this KV head's V tokens */
    const float *k_scales;        /* Per-token scale array for I8 KV cache (or NULL) */
    const float *v_scales;        /* Per-token scale array for I8 KV cache (or NULL) */
    float       *scratch;         /* Optional O(head_dim) scratch buffer */
    uint32_t     kv_len;          /* Number of valid KV tokens to attend */
    uint32_t     head_dim;        /* Q / K head dimension */
    uint32_t     v_head_dim;      /* V / output head dimension (== head_dim unless MLA) */
    uint32_t     kv_stride_bytes; /* Byte stride between consecutive token slots */
    uint32_t     kv_dtype;        /* asmie_dtype_t (F32, F16, I8, Q8_0, Q4_0) */
    uint32_t     sink_len;        /* StreamingLLM pinned sink tokens [0, sink_len) */
    uint32_t     ring_start;      /* Ring offset in [0, ring_cap) */
    uint32_t     ring_cap;        /* Ring window capacity (max_seq - sink_len; 0 = linear) */
    float        scale;           /* Attention scale (typically 1.0f / sqrt(head_dim)) */
    float        softcap;         /* Gemma-2 logit softcap (0.0f = disabled) */
} asmie_attn_params_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_attn_params_t) == (5U * ASMIE_PTR_SIZE + 40U), attn_params_size);
ASMIE_STATIC_ASSERT(offsetof(asmie_attn_params_t, kv_len) == (5U * ASMIE_PTR_SIZE), attn_params_kvlen_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_attn_params_t, kv_dtype) == (5U * ASMIE_PTR_SIZE + 16U), attn_params_dtype_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_attn_params_t, scale) == (5U * ASMIE_PTR_SIZE + 32U), attn_params_scale_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_attn_params_t, softcap) == (5U * ASMIE_PTR_SIZE + 36U), attn_params_softcap_off);

/*
 * State Space Model (Mamba / RWKV) single-token recurrent scan step parameters.
 * Passed as arg 2: ssm_scan_step_f32(float *out, const asmie_ssm_params_t *p)
 */
typedef struct asmie_ssm_params_s {
    float       *state;   /* Recurrent hidden state [d_inner, d_state] (in/out) */
    const float *x;       /* Input projection [d_inner] */
    const float *dt;      /* Discretization step delta [d_inner] */
    const float *a_param; /* Continuous decay A [d_inner, d_state] */
    const float *b_param; /* Selective input matrix B [d_state] */
    const float *c_param; /* Selective output matrix C [d_state] */
    const float *d_skip;  /* Residual skip vector D [d_inner] (optional) */
    uint32_t     d_inner;
    uint32_t     d_state;
    uint32_t     mode;    /* 0 = Mamba selective scan, 1 = RWKV WKV step */
    uint32_t     reserved;
} asmie_ssm_params_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_ssm_params_t) == (7U * ASMIE_PTR_SIZE + 16U), ssm_params_size);
ASMIE_STATIC_ASSERT(offsetof(asmie_ssm_params_t, d_inner) == (7U * ASMIE_PTR_SIZE), ssm_params_dinner_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_ssm_params_t, d_state) == (7U * ASMIE_PTR_SIZE + 4U), ssm_params_dstate_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_ssm_params_t, mode) == (7U * ASMIE_PTR_SIZE + 8U), ssm_params_mode_off);

/* ============================================================================
 * 2. Kernel Operations Dispatch VTable (`asmie_kops_t`)
 * ============================================================================ */

typedef struct asmie_kops_s {
    const char *backend_name; /* Active backend label (e.g. "x86_64-avx2-fma") */
    uint64_t    active_isa;   /* Active ASMIE_ISA_* bitmask */

    /* ---- 2.1 Vector Dot Products (4 pure ptr/int args, write to *out) ---- */
    void (*vec_dot_f32)(float *out, const float *w, const float *x, size_t n);
    void (*vec_dot_f16)(float *out, const asmie_f16_t *w, const float *x, size_t n);
    void (*vec_dot_bf16)(float *out, const asmie_bf16_t *w, const float *x, size_t n);
    void (*vec_dot_q8_0_q8_0)(float *out, const void *w, const void *x_q8, size_t n);
    void (*vec_dot_q4_0_q8_0)(float *out, const void *w, const void *x_q8, size_t n);
    void (*vec_dot_q4_1_q8_0)(float *out, const void *w, const void *x_q8, size_t n);
    void (*vec_dot_q4_k_q8_0)(float *out, const void *w, const void *x_q8, size_t n);
    void (*vec_dot_q6_k_q8_0)(float *out, const void *w, const void *x_q8, size_t n);
    void (*vec_dot_q4_k_q8_k)(float *out, const void *w, const void *x_q8k, size_t n);
    void (*vec_dot_q6_k_q8_k)(float *out, const void *w, const void *x_q8k, size_t n);
    void (*vec_dot_tq1_58_lut)(float *out, const void *w_row, const void *lut, size_t n);

    /* ---- 2.2 Decode GEMV: y[m] = W[m, k] * x[k] (5 pure ptr/int args) ---- */
    void (*gemv_f32)(float *y, const float *w, const float *x, size_t m, size_t k);
    void (*gemv_f16)(float *y, const asmie_f16_t *w, const float *x, size_t m, size_t k);
    void (*gemv_bf16)(float *y, const asmie_bf16_t *w, const float *x, size_t m, size_t k);
    void (*gemv_q8_0_q8_0)(float *y, const void *w, const void *x_q8, size_t m, size_t k);
    void (*gemv_q4_0_q8_0)(float *y, const void *w, const void *x_q8, size_t m, size_t k);
    void (*gemv_q4_1_q8_0)(float *y, const void *w, const void *x_q8, size_t m, size_t k);
    void (*gemv_q4_k_q8_0)(float *y, const void *w, const void *x_q8, size_t m, size_t k);
    void (*gemv_q6_k_q8_0)(float *y, const void *w, const void *x_q8, size_t m, size_t k);
    void (*gemv_q4_k_q8_k)(float *y, const void *w, const void *x_q8k, size_t m, size_t k);
    void (*gemv_q6_k_q8_k)(float *y, const void *w, const void *x_q8k, size_t m, size_t k);
    void (*gemv_tq1_58_lut)(float *y, const void *w_tiles, const void *lut, size_t m, size_t k);

    /* ---- 2.3 Fused Dual-Projection Gate+Up SwiGLU (6 pure ptr/int args) ---- */
    void (*fused_gate_up_swiglu_f32)(float *out, const float *w_gate, const float *w_up,
                                     const float *x, size_t m, size_t k);
    void (*fused_gate_up_swiglu_q8_0)(float *out, const void *w_gate, const void *w_up,
                                      const void *x_q8, size_t m, size_t k);
    void (*fused_gate_up_swiglu_q4_0)(float *out, const void *w_gate, const void *w_up,
                                      const void *x_q8, size_t m, size_t k);
    void (*fused_gate_up_swiglu_tq1_58)(float *out, const void *w_gate_tiles,
                                        const void *w_up_tiles, const void *lut,
                                        size_t m, size_t k);

    /* ---- 2.4 Multi-Token Prefill Tiled GEMM (4 pure ptr args) ---- */
    void (*gemm_tiled_f32)(float *c, const void *a, const void *b,
                           const asmie_gemm_params_t *p);
    void (*gemm_tiled_q4_0_q8_0)(float *c, const void *a_q8, const void *b_q4,
                                 const asmie_gemm_params_t *p);
    void (*gemm_tiled_q8_0_q8_0)(float *c, const void *a_q8, const void *b_q8,
                                 const asmie_gemm_params_t *p);

    /* ---- 2.5 Normalization & Fused Norm+Quant (<= 6 args) ---- */
    void (*rmsnorm_f32)(float *out, const float *x, const float *weight,
                        size_t n, float eps);
    void (*rmsnorm_quant_q8_0)(void *out_q8, const float *x, const float *weight,
                               size_t n, float eps);
    void (*layernorm_f32)(float *out, const float *x, const float *weight,
                          const float *bias, size_t n, float eps);

    /* ---- 2.6 Activations, Softmax, RoPE, FlashAttention & SSM ---- */
    void (*swiglu_f32)(float *out, const float *gate, const float *up, size_t n);
    void (*geglu_f32)(float *out, const float *gate, const float *up, size_t n);
    void (*silu_f32)(float *out, const float *x, size_t n);
    void (*gelu_f32)(float *out, const float *x, size_t n);
    void (*relu2_f32)(float *out, const float *x, size_t n);
    void (*softmax_f32)(float *out, const float *x, size_t n);
    void (*rope_f32)(float *x, const asmie_rope_params_t *p);
    void (*flash_attn_head_f32)(float *out, const float *q,
                                const asmie_attn_params_t *p);
    void (*ssm_scan_step_f32)(float *out, const asmie_ssm_params_t *p);

    /* ---- 2.7 Quantization, Dequantization & T-MAC LUT Builder ---- */
    void (*quantize_row_q8_0)(void *dst_q8, const float *src, size_t n);
    void (*quantize_row_q8_k)(void *dst_q8k, const float *src, size_t n);
    void (*quantize_row_i8)(int8_t *dst, float *scale_out, const float *src, size_t n);
    void (*dequantize_row_f16)(float *dst, const asmie_f16_t *src, size_t n);
    void (*dequantize_row_bf16)(float *dst, const asmie_bf16_t *src, size_t n);
    void (*dequantize_row_q8_0)(float *dst, const void *src_q8, size_t n);
    void (*dequantize_row_q4_0)(float *dst, const void *src_q4, size_t n);
    void (*dequantize_row_q4_1)(float *dst, const void *src_q4_1, size_t n);
    void (*dequantize_row_q4_k)(float *dst, const void *src_q4k, size_t n);
    void (*dequantize_row_q6_k)(float *dst, const void *src_q6k, size_t n);
    void (*dequantize_row_tq1_58)(float *dst, const void *src_tq, size_t n);
    void (*lut_build_tq1_58)(void *lut_out, const float *x, size_t k);
    void (*pack_tile_tq1_58)(void *tile_out, const void *blocks_16rows, size_t k);

    /* ---- 2.8 Elementwise Ops & Assembly Spin Barrier ---- */
    void (*vec_add_f32)(float *dst, const float *a, const float *b, size_t n);
    void (*vec_fma_scale_f32)(float *dst, const float *x, size_t n, float scale);
    void (*spin_barrier_wait)(asmie_barrier_t *b, uint32_t n_threads);
} asmie_kops_t;

/* ============================================================================
 * 3. Runtime Dispatcher & Per-Architecture Backend Registration
 * ============================================================================ */

/*
 * Populate `kops` with the highest-performance assembly backend supported by
 * the current CPU. Pass `isa_override == 0` for automatic runtime detection,
 * or `ASMIE_ISA_PORTABLE` to force pure freestanding C99 reference kernels.
 */
ASMIE_API void asmie_kernels_init(asmie_kops_t *kops, uint64_t isa_override);

/*
 * Fail-closed kernel dispatcher: validates `isa_override` against host CPU
 * capabilities before installing assembly microkernels.
 *   - `isa_override == 0`: auto-detects best supported ISA and returns ASMIE_OK.
 *   - `isa_override` is a subset of `asmie_cpu_detect_isa()` (or `ASMIE_ISA_PORTABLE`):
 *     initializes `kops` for that downgraded tier and returns ASMIE_OK.
 *   - Any feature bit absent on this host: writes the missing mask to
 *     `*missing_out` (if non-NULL), does NOT install unsupported assembly kernels,
 *     and returns ASMIE_ERR_UNSUPPORTED.
 */
ASMIE_API asmie_status_t asmie_kernels_init_checked(asmie_kops_t *kops,
                                                    uint64_t isa_override,
                                                    uint64_t *missing_out);

/* Populate every slot in `kops` with the universal freestanding C99 reference. */
ASMIE_API void asmie_kernels_init_portable(asmie_kops_t *kops);

/* Architecture backend overlays (invoked automatically by asmie_kernels_init) */
ASMIE_API void asmie_kernels_register_x86_64(asmie_kops_t *kops, uint64_t isa_flags);
ASMIE_API void asmie_kernels_register_aarch64(asmie_kops_t *kops, uint64_t isa_flags);
ASMIE_API void asmie_kernels_register_arm_mcu(asmie_kops_t *kops, uint64_t isa_flags);
ASMIE_API void asmie_kernels_register_riscv(asmie_kops_t *kops, uint64_t isa_flags);
ASMIE_API void asmie_kernels_register_wasm(asmie_kops_t *kops, uint64_t isa_flags);

ASMIE_EXTERN_C_END

#endif /* ASMIE_KERNELS_H */
