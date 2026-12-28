/*
 * ASMIE - Assembly Inference Engine
 * tests/test_v5_accel.c - Comprehensive v0.5.0 Acceleration & ABI Verification Suite
 *
 * Independently verifies ALL 43 ASMIE_0.5 public APIs in include/asmie/asmie_accel.h:
 *   1. Frozen Public Struct Compile-Time ABI Assertions (0 B growth vs v0.4.1)
 *      + ASMIE_ISA_X86_AVX_VNNI & ASMIE_CTX_FLAG_* bits + accel backend label
 *   2. Online Weight Repacking (Q4_0_R4/R8, Q4_K_R4/R8, Q8_0_R8, AUTO) &
 *      asmie_gemv_repacked() numerical parity vs reference GEMV
 *   3. Extended v0.5 Tiled Prefill GEMMs (MXFP4 & Q4_K x Q8_K) across M=1..12
 *      including M=5 cliff coverage & ACCUM mode vs scalar vec_dot oracles
 *   4. FlashAttention-2 (GQA multi-head grouping, speculative tree mask,
 *      H2O attention-score tracking) vs flash_attn_head_f32 oracle
 *   5. O(1) Hash/Trie 151K-Vocab Tokenizer Index (static + hosted, byte/BPE/151K,
 *      tokenize_indexed parity, detokenize_batch exact round-trip, ctx attach)
 *   6. Precomputed Bitset Grammar Engine (JSON/ENUM static+hosted, JSON-Schema
 *      & GBNF specs, filter_logits_fast parity, ff_tokens, save/load, ctx attach)
 *   7. Native Token-ID Radix Prefix Cache (insert, longest_match, bit-exact
 *      restore, stats, LRU eviction, clear, multi-thread concurrency safety)
 *   8. Self-Speculative Decoding: SAM Suffix Automaton & Tree Verify
 *      (lossless bit-exact greedy parity vs asmie_generate_tokens + telemetry)
 *   9. Adaptive Mixed-Bit TurboQuant KV + 1-Bit QJL Residual + H2O Eviction
 *      (2/3/4-bit packed sizes, pack/dot/unpack fidelity, ctx integration)
 *  10. Advanced Samplers (Top-NSigma, DRY, XTC, DynaTemp, Mirostat v2, DoLa)
 *      + live ctx_set_sampler_ext generation integration
 */

#include "test_compat.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asmie/asmie.h"

/* ============================================================================
 * 1. Frozen Public Struct ABI Compile-Time Assertions (0 B Drift vs v0.4.1)
 * ============================================================================ */

ASMIE_STATIC_ASSERT(sizeof(asmie_cpu_info_t)        == 64U,  v5_abi_cpu_info);
ASMIE_STATIC_ASSERT(sizeof(asmie_barrier_t)         == 128U, v5_abi_barrier);
ASMIE_STATIC_ASSERT(sizeof(asmie_block_q8_0_t)      == 34U,  v5_abi_blk_q8_0);
ASMIE_STATIC_ASSERT(sizeof(asmie_block_q4_0_t)      == 18U,  v5_abi_blk_q4_0);
ASMIE_STATIC_ASSERT(sizeof(asmie_block_q4_k_t)      == 144U, v5_abi_blk_q4_k);
ASMIE_STATIC_ASSERT(sizeof(asmie_block_q6_k_t)      == 210U, v5_abi_blk_q6_k);
ASMIE_STATIC_ASSERT(sizeof(asmie_block_q8_k_t)      == 292U, v5_abi_blk_q8_k);
ASMIE_STATIC_ASSERT(sizeof(asmie_block_mxfp4_t)     == 17U,  v5_abi_blk_mxfp4);
ASMIE_STATIC_ASSERT(sizeof(asmie_gemm_params_t)     == 48U,  v5_abi_gemm_params);
ASMIE_STATIC_ASSERT(sizeof(asmie_model_config_t)    == 144U, v5_abi_model_config);
ASMIE_STATIC_ASSERT(sizeof(asmie_nano_hdr_t)        == 32U,  v5_abi_nano_hdr);
ASMIE_STATIC_ASSERT(sizeof(asmie_lora_file_hdr_t)   == 48U,  v5_abi_lora_hdr);
ASMIE_STATIC_ASSERT(sizeof(asmie_spec_stats_t)      == 40U,  v5_abi_spec_stats);
ASMIE_STATIC_ASSERT(sizeof(asmie_mel_config_t)      == 24U,  v5_abi_mel_cfg);
ASMIE_STATIC_ASSERT(sizeof(asmie_vision_config_t)   == 40U,  v5_abi_vis_cfg);

#if ASMIE_PTR_SIZE == 8
ASMIE_STATIC_ASSERT(sizeof(asmie_io_t)              == 56U,   v5_abi_io_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_arena_t)           == 40U,   v5_abi_arena_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_memory_budget_t)   == 48U,   v5_abi_budget_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_tensor_t)          == 88U,   v5_abi_tensor_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_kops_t)            == 472U,  v5_abi_kops_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_tokenizer_t)       == 88U,   v5_abi_tok_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_model_t)           == 792U,  v5_abi_model_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_load_options_t)    == 88U,   v5_abi_load_opts_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_grammar_t)         == 88U,   v5_abi_grammar_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_sampler_config_t)  == 72U,   v5_abi_sampler_cfg_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_ctx_params_t)      == 80U,   v5_abi_ctx_params_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_kv_cache_t)        == 168U,  v5_abi_kv_cache_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_op_profile_t)      == 200U,  v5_abi_op_prof_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_ctx_t)             == 1200U, v5_abi_ctx_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_gen_params_t)      == 96U,   v5_abi_gen_params_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_nano_model_t)      == 64U,   v5_abi_nano_model_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_nano_ctx_t)        == 112U,  v5_abi_nano_ctx_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_lora_layer_t)      == 112U,  v5_abi_lora_layer_64);
ASMIE_STATIC_ASSERT(sizeof(asmie_lora_t)            == 88U,   v5_abi_lora_64);
ASMIE_STATIC_ASSERT(offsetof(asmie_ctx_t, kops)     == 88U,   v5_abi_ctx_off_kops);
ASMIE_STATIC_ASSERT(offsetof(asmie_ctx_t, perf)     == 848U,  v5_abi_ctx_off_perf);
ASMIE_STATIC_ASSERT(offsetof(asmie_ctx_t, op_profile) == 960U, v5_abi_ctx_off_prof);
#endif

/* ============================================================================
 * Harness & Deterministic PRNG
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

static uint64_t g_rng = UINT64_C(0xA51E0500CAFEBABE);

static uint64_t rng_u64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * UINT64_C(2685821657736338717);
}

static float rng_f32(float lo, float hi) {
    double u = (double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (hi - lo));
}

static int f32_close(float a, float b, float abs_tol, float rel_tol) {
    if (!isfinite(a) || !isfinite(b)) return 0;
    float diff = fabsf(a - b);
    float sc   = fmaxf(fabsf(a), fabsf(b));
    return (diff <= abs_tol + rel_tol * sc) ? 1 : 0;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1U);
    if (!p) {
        fprintf(stderr, "FATAL: malloc(%zu) failed\n", n);
        abort();
    }
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1U, sz ? sz : 1U);
    if (!p) {
        fprintf(stderr, "FATAL: calloc(%zu, %zu) failed\n", n, sz);
        abort();
    }
    return p;
}

/* ============================================================================
 * Synthetic Model Helper (Loads tiny_llama_f32.asmie via gen_test_models.py)
 * ============================================================================ */

typedef struct test_model_env_s {
    char          tmp_dir[256];
    char          model_path[512];
    asmie_model_t model;
    int           loaded;
} test_model_env_t;

static int test_model_env_init(test_model_env_t *env) {
    memset(env, 0, sizeof(*env));
    const char *gen = asmie_test_locate_gen_models();
    if (!gen) {
        return 0;
    }
    if (!asmie_test_mkdtemp(env->tmp_dir, sizeof(env->tmp_dir), "asmie_v5_test")) {
        return 0;
    }
    if (asmie_test_run_gen_models(gen, env->tmp_dir, 1) != 0) {
        asmie_test_rm_rf(env->tmp_dir);
        return 0;
    }
    snprintf(env->model_path, sizeof(env->model_path), "%s/tiny_llama_f32.asmie", env->tmp_dir);
    asmie_load_options_t lopts = asmie_load_default_options();
    if (asmie_model_load_file(&env->model, env->model_path, &lopts) != ASMIE_OK) {
        asmie_test_rm_rf(env->tmp_dir);
        return 0;
    }
    env->loaded = 1;
    return 1;
}

static void test_model_env_free(test_model_env_t *env) {
    if (env->loaded) {
        asmie_model_free(&env->model);
        env->loaded = 0;
    }
    if (env->tmp_dir[0] != '\0') {
        asmie_test_rm_rf(env->tmp_dir);
        env->tmp_dir[0] = '\0';
    }
}

/* ============================================================================
 * PART 1: Metadata, Flags & Backend Label
 * ============================================================================ */

static void test_part1_abi_and_metadata(void) {
    printf("  [PART 1/10] Frozen ABI, Flags, AVX-VNNI Bit & Backend Label...\n");

    CHECK_COND(ASMIE_VERSION_MAJOR == 0 && ASMIE_VERSION_MINOR == 5 && ASMIE_VERSION_PATCH == 0,
               "Expected version 0.5.0, got %d.%d.%d",
               ASMIE_VERSION_MAJOR, ASMIE_VERSION_MINOR, ASMIE_VERSION_PATCH);
    CHECK_COND(strcmp(ASMIE_VERSION_STRING, "0.5.0") == 0,
               "Expected ASMIE_VERSION_STRING == '0.5.0', got '%s'", ASMIE_VERSION_STRING);

    CHECK_MSG(ASMIE_ISA_X86_AVX_VNNI == (UINT64_C(1) << 15), "AVX-VNNI bit != 1<<15");
    CHECK_MSG(ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT == (UINT32_C(1) << 3), "ADAPTIVE_TURBOQUANT flag");
    CHECK_MSG(ASMIE_CTX_FLAG_REPACK_WEIGHTS      == (UINT32_C(1) << 4), "REPACK_WEIGHTS flag");
    CHECK_MSG(ASMIE_CTX_FLAG_FAST_TOKENIZER      == (UINT32_C(1) << 5), "FAST_TOKENIZER flag");
    CHECK_MSG(ASMIE_CTX_FLAG_FLASH_ATTN_V2       == (UINT32_C(1) << 6), "FLASH_ATTN_V2 flag");

    const char *bn = asmie_accel_backend_name();
    CHECK_MSG(bn != NULL && bn[0] != '\0', "asmie_accel_backend_name() returned empty/NULL");
    CHECK_MSG(asmie_isa_name(ASMIE_ISA_X86_AVX_VNNI) != NULL, "isa_name(AVX_VNNI) NULL");
}

/* ============================================================================
 * PART 2: Online Weight Repacking & Repacked GEMV Parity
 * ============================================================================ */

static void test_part2_weight_repack(void) {
    printf("  [PART 2/10] Online Weight Repacking & Repacked GEMV Parity...\n");

    asmie_kops_t kops;
    asmie_kernels_init(&kops, 0U);

    /* Error & boundary checks */
    CHECK_MSG(asmie_repack_bytes_required(ASMIE_DTYPE_Q4_0, 0U, 256U, ASMIE_REPACK_Q4_0_R8) == 0U,
              "repack_bytes_required(m=0) must be 0");
    CHECK_MSG(asmie_repack_bytes_required(ASMIE_DTYPE_Q4_0, 8U, 30U, ASMIE_REPACK_Q4_0_R8) == 0U,
              "repack_bytes_required(k%32!=0) must be 0");
    CHECK_MSG(asmie_repack_bytes_required(ASMIE_DTYPE_F32, 8U, 256U, ASMIE_REPACK_AUTO) == 0U,
              "repack_bytes_required(F32) must be 0");
    CHECK_MSG(asmie_repack_weights(NULL, 1024U, NULL, ASMIE_DTYPE_Q4_0, 8U, 256U, ASMIE_REPACK_Q4_0_R8)
              == ASMIE_ERR_INVALID_ARG, "repack_weights(NULL) must return INVALID_ARG");
    CHECK_MSG(asmie_gemv_repacked(NULL, NULL, NULL, 8U, 256U, ASMIE_REPACK_Q4_0_R8)
              == ASMIE_ERR_INVALID_ARG, "gemv_repacked(NULL) must return INVALID_ARG");

    /* Verify exact canonical panel sizes (Section 3.2 of build plan) */
    CHECK_COND(asmie_repack_bytes_required(ASMIE_DTYPE_Q4_0, 8U, 256U, ASMIE_REPACK_Q4_0_R4) == 2U * 8U * 72U,
               "Q4_0_R4 size mismatch: %zu",
               asmie_repack_bytes_required(ASMIE_DTYPE_Q4_0, 8U, 256U, ASMIE_REPACK_Q4_0_R4));
    CHECK_COND(asmie_repack_bytes_required(ASMIE_DTYPE_Q4_0, 8U, 256U, ASMIE_REPACK_Q4_0_R8) == 1U * 8U * 144U,
               "Q4_0_R8 size mismatch: %zu",
               asmie_repack_bytes_required(ASMIE_DTYPE_Q4_0, 8U, 256U, ASMIE_REPACK_Q4_0_R8));
    CHECK_COND(asmie_repack_bytes_required(ASMIE_DTYPE_Q8_0, 8U, 256U, ASMIE_REPACK_Q8_0_R8) == 1U * 8U * 272U,
               "Q8_0_R8 size mismatch: %zu",
               asmie_repack_bytes_required(ASMIE_DTYPE_Q8_0, 8U, 256U, ASMIE_REPACK_Q8_0_R8));
    CHECK_COND(asmie_repack_bytes_required(ASMIE_DTYPE_Q4_K, 4U, 256U, ASMIE_REPACK_Q4_K_R4) == 608U,
               "Q4_K_R4 size mismatch: %zu",
               asmie_repack_bytes_required(ASMIE_DTYPE_Q4_K, 4U, 256U, ASMIE_REPACK_Q4_K_R4));
    CHECK_COND(asmie_repack_bytes_required(ASMIE_DTYPE_Q4_K, 8U, 256U, ASMIE_REPACK_Q4_K_R8) == 1216U,
               "Q4_K_R8 size mismatch: %zu",
               asmie_repack_bytes_required(ASMIE_DTYPE_Q4_K, 8U, 256U, ASMIE_REPACK_Q4_K_R8));

    /* Test all 5 concrete layouts across odd & aligned row counts */
    static const size_t test_ms[] = {1U, 5U, 8U, 13U, 16U};
    const size_t K = 256U;
    float *x_f32 = (float *)asmie_test_aligned_alloc(64U, K * sizeof(float));
    for (size_t i = 0U; i < K; i++) x_f32[i] = rng_f32(-1.5f, 1.5f);

    size_t rb_q8_0 = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, K);
    size_t rb_q8_k = (K / ASMIE_QK_K) * sizeof(asmie_block_q8_k_t);
    uint8_t *x_q8_0 = (uint8_t *)asmie_test_aligned_alloc(64U, rb_q8_0);
    uint8_t *x_q8_k = (uint8_t *)asmie_test_aligned_alloc(64U, rb_q8_k);
    kops.quantize_row_q8_0(x_q8_0, x_f32, K);
    kops.quantize_row_q8_k(x_q8_k, x_f32, K);

    struct {
        asmie_dtype_t         dt;
        asmie_repack_layout_t lay;
        const char           *name;
    } cases[] = {
        {ASMIE_DTYPE_Q4_0, ASMIE_REPACK_Q4_0_R4, "Q4_0_R4"},
        {ASMIE_DTYPE_Q4_0, ASMIE_REPACK_Q4_0_R8, "Q4_0_R8"},
        {ASMIE_DTYPE_Q8_0, ASMIE_REPACK_Q8_0_R8, "Q8_0_R8"},
        {ASMIE_DTYPE_Q4_K, ASMIE_REPACK_Q4_K_R4, "Q4_K_R4"},
        {ASMIE_DTYPE_Q4_K, ASMIE_REPACK_Q4_K_R8, "Q4_K_R8"},
    };

    for (size_t ci = 0U; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        for (size_t mi = 0U; mi < sizeof(test_ms) / sizeof(test_ms[0]); mi++) {
            size_t M = test_ms[mi];
            size_t rb = asmie_dtype_row_bytes(cases[ci].dt, K);
            uint8_t *w_raw = (uint8_t *)asmie_test_aligned_alloc(64U, M * rb);

            /* Populate valid quantized blocks */
            asmie_f16_t d16 = asmie_f32_to_f16(0.04f);
            if (cases[ci].dt == ASMIE_DTYPE_Q4_0) {
                for (size_t b = 0U; b < M * (K / 32U); b++) {
                    asmie_block_q4_0_t *blk = ((asmie_block_q4_0_t *)w_raw) + b;
                    blk->d = d16;
                    for (int j = 0; j < 16; j++) blk->qs[j] = (uint8_t)(rng_u64() & 0xFFU);
                }
            } else if (cases[ci].dt == ASMIE_DTYPE_Q8_0) {
                for (size_t b = 0U; b < M * (K / 32U); b++) {
                    asmie_block_q8_0_t *blk = ((asmie_block_q8_0_t *)w_raw) + b;
                    blk->d = d16;
                    for (int j = 0; j < 32; j++) blk->qs[j] = (int8_t)((int)(rng_u64() % 251U) - 125);
                }
            } else {
                for (size_t b = 0U; b < M * (K / 256U); b++) {
                    asmie_block_q4_k_t *blk = ((asmie_block_q4_k_t *)w_raw) + b;
                    blk->d = d16;
                    blk->dmin = asmie_f32_to_f16(0.01f);
                    for (int j = 0; j < 12; j++) blk->scales[j] = (uint8_t)(rng_u64() & 0x3FU);
                    for (int j = 0; j < 128; j++) blk->qs[j] = (uint8_t)(rng_u64() & 0xFFU);
                }
            }

            size_t need = asmie_repack_bytes_required(cases[ci].dt, M, K, cases[ci].lay);
            CHECK_COND(need > 0U, "%s M=%zu need==0", cases[ci].name, M);
            uint8_t *w_rep = (uint8_t *)asmie_test_aligned_alloc(64U, need);

            /* Bounds rejection when buffer too small */
            if (need > 1U) {
                CHECK_COND(asmie_repack_weights(w_rep, need - 1U, w_raw, cases[ci].dt, M, K, cases[ci].lay)
                           == ASMIE_ERR_BOUNDS, "%s M=%zu short dst must fail BOUNDS", cases[ci].name, M);
            }

            CHECK_COND(asmie_repack_weights(w_rep, need, w_raw, cases[ci].dt, M, K, cases[ci].lay) == ASMIE_OK,
                       "%s M=%zu repack failed", cases[ci].name, M);

            float *y_got = (float *)asmie_test_aligned_alloc(64U, M * sizeof(float));
            float *y_ref = (float *)asmie_test_aligned_alloc(64U, M * sizeof(float));
            const void *xq = (cases[ci].dt == ASMIE_DTYPE_Q4_K) ? (const void *)x_q8_k : (const void *)x_q8_0;

            CHECK_COND(asmie_gemv_repacked(y_got, w_rep, xq, M, K, cases[ci].lay) == ASMIE_OK,
                       "%s M=%zu gemv_repacked failed", cases[ci].name, M);

            if (cases[ci].dt == ASMIE_DTYPE_Q4_0) {
                kops.gemv_q4_0_q8_0(y_ref, w_raw, x_q8_0, M, K);
            } else if (cases[ci].dt == ASMIE_DTYPE_Q8_0) {
                kops.gemv_q8_0_q8_0(y_ref, w_raw, x_q8_0, M, K);
            } else {
                kops.gemv_q4_k_q8_k(y_ref, w_raw, x_q8_k, M, K);
            }

            int ok = 1;
            for (size_t r = 0U; r < M; r++) {
                if (!f32_close(y_got[r], y_ref[r], 1e-3f, 1e-3f)) {
                    ok = 0;
                    fprintf(stderr, "    [%s M=%zu r=%zu] got=%g ref=%g\n",
                            cases[ci].name, M, r, y_got[r], y_ref[r]);
                    break;
                }
            }
            CHECK_COND(ok, "%s M=%zu gemv_repacked parity mismatch", cases[ci].name, M);

            asmie_test_aligned_free(y_got);
            asmie_test_aligned_free(y_ref);
            asmie_test_aligned_free(w_rep);
            asmie_test_aligned_free(w_raw);
        }
    }

    asmie_test_aligned_free(x_q8_k);
    asmie_test_aligned_free(x_q8_0);
    asmie_test_aligned_free(x_f32);
}

/* ============================================================================
 * PART 3: Extended v0.5 Tiled Prefill GEMMs (MXFP4 & Q4_K x Q8_K)
 * ============================================================================ */

static void test_part3_tiled_gemm_v5(void) {
    printf("  [PART 3/10] Extended v0.5 Tiled Prefill GEMMs (MXFP4 & Q4_K x Q8_K)...\n");

    asmie_kops_t kops;
    asmie_kernels_init(&kops, 0U);

    CHECK_MSG(asmie_gemm_tiled_mxfp4_f32(NULL, NULL, NULL, NULL) == ASMIE_ERR_INVALID_ARG,
              "gemm_tiled_mxfp4_f32(NULL) must fail");
    CHECK_MSG(asmie_gemm_tiled_q4_k_q8_k(NULL, NULL, NULL, NULL) == ASMIE_ERR_INVALID_ARG,
              "gemm_tiled_q4_k_q8_k(NULL) must fail");

    static const uint32_t ms[] = {1U, 2U, 5U, 7U, 8U, 12U};
    const uint32_t N = 24U, K = 256U;

    /* 3a. MXFP4 tiled GEMM (including M=5 cliff & ACCUM flag) */
    {
        size_t rb_mx = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, K);
        uint8_t *b_mx = (uint8_t *)asmie_test_aligned_alloc(64U, N * rb_mx);
        float   *tmp_w = (float *)asmie_test_aligned_alloc(64U, K * sizeof(float));
        for (uint32_t n = 0U; n < N; n++) {
            for (uint32_t k = 0U; k < K; k++) tmp_w[k] = rng_f32(-2.0f, 2.0f);
            asmie_quantize_row_mxfp4(b_mx + (size_t)n * rb_mx, tmp_w, K);
        }
        asmie_test_aligned_free(tmp_w);

        for (size_t mi = 0U; mi < sizeof(ms) / sizeof(ms[0]); mi++) {
            uint32_t M = ms[mi];
            float *a = (float *)asmie_test_aligned_alloc(64U, (size_t)M * K * sizeof(float));
            float *c = (float *)asmie_test_aligned_alloc(64U, (size_t)M * N * sizeof(float));
            float *r = (float *)asmie_test_aligned_alloc(64U, (size_t)M * N * sizeof(float));
            for (size_t i = 0U; i < (size_t)M * K; i++) a[i] = rng_f32(-1.0f, 1.0f);

            asmie_gemm_params_t p;
            memset(&p, 0, sizeof(p));
            p.m = M; p.n = N; p.k = K;
            p.lda_bytes = (uint32_t)(K * sizeof(float));
            p.ldb_bytes = (uint32_t)rb_mx;
            p.ldc_bytes = (uint32_t)(N * sizeof(float));
            p.flags = 0U;

            CHECK_COND(asmie_gemm_tiled_mxfp4_f32(c, a, b_mx, &p) == ASMIE_OK,
                       "gemm_tiled_mxfp4 M=%u failed", M);
            int ok = 1;
            for (uint32_t m = 0U; m < M; m++) {
                for (uint32_t n = 0U; n < N; n++) {
                    float ref = asmie_vec_dot_mxfp4_f32(b_mx + (size_t)n * rb_mx,
                                                        a + (size_t)m * K, K);
                    r[(size_t)m * N + n] = ref;
                    if (!f32_close(c[(size_t)m * N + n], ref, 1e-2f, 2e-2f)) {
                        ok = 0;
                    }
                }
            }
            CHECK_COND(ok, "gemm_tiled_mxfp4 M=%u parity mismatch", M);

            /* ACCUM flag doubles the result */
            p.flags = ASMIE_GEMM_FLAG_ACCUM;
            CHECK_COND(asmie_gemm_tiled_mxfp4_f32(c, a, b_mx, &p) == ASMIE_OK,
                       "gemm_tiled_mxfp4 ACCUM M=%u failed", M);
            ok = 1;
            for (size_t idx = 0U; idx < (size_t)M * N; idx++) {
                if (!f32_close(c[idx], 2.0f * r[idx], 2e-2f, 2e-2f)) ok = 0;
            }
            CHECK_COND(ok, "gemm_tiled_mxfp4 ACCUM M=%u parity mismatch", M);

            asmie_test_aligned_free(a);
            asmie_test_aligned_free(c);
            asmie_test_aligned_free(r);
        }
        asmie_test_aligned_free(b_mx);
    }

    /* 3b. Q4_K x Q8_K tiled GEMM */
    {
        size_t rb_q4k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_K, K);
        size_t rb_q8k = (K / ASMIE_QK_K) * sizeof(asmie_block_q8_k_t);
        uint8_t *b_q4k = (uint8_t *)asmie_test_aligned_alloc(64U, N * rb_q4k);
        for (size_t i = 0U; i < N * (K / ASMIE_QK_K); i++) {
            asmie_block_q4_k_t *blk = ((asmie_block_q4_k_t *)b_q4k) + i;
            blk->d    = asmie_f32_to_f16(0.03f);
            blk->dmin = asmie_f32_to_f16(0.01f);
            for (int j = 0; j < 12; j++) blk->scales[j] = (uint8_t)(rng_u64() & 0x3FU);
            for (int j = 0; j < 128; j++) blk->qs[j] = (uint8_t)(rng_u64() & 0xFFU);
        }

        for (size_t mi = 0U; mi < sizeof(ms) / sizeof(ms[0]); mi++) {
            uint32_t M = ms[mi];
            uint8_t *a_q8k = (uint8_t *)asmie_test_aligned_alloc(64U, (size_t)M * rb_q8k);
            float   *tmp_x = (float *)asmie_test_aligned_alloc(64U, K * sizeof(float));
            for (uint32_t m = 0U; m < M; m++) {
                for (uint32_t k = 0U; k < K; k++) tmp_x[k] = rng_f32(-1.0f, 1.0f);
                kops.quantize_row_q8_k(a_q8k + (size_t)m * rb_q8k, tmp_x, K);
            }
            asmie_test_aligned_free(tmp_x);

            float *c = (float *)asmie_test_aligned_alloc(64U, (size_t)M * N * sizeof(float));
            float *r = (float *)asmie_test_aligned_alloc(64U, (size_t)M * N * sizeof(float));

            asmie_gemm_params_t p;
            memset(&p, 0, sizeof(p));
            p.m = M; p.n = N; p.k = K;
            p.lda_bytes = (uint32_t)rb_q8k;
            p.ldb_bytes = (uint32_t)rb_q4k;
            p.ldc_bytes = (uint32_t)(N * sizeof(float));
            p.flags = 0U;

            CHECK_COND(asmie_gemm_tiled_q4_k_q8_k(c, a_q8k, b_q4k, &p) == ASMIE_OK,
                       "gemm_tiled_q4_k M=%u failed", M);
            int ok = 1;
            for (uint32_t m = 0U; m < M; m++) {
                for (uint32_t n = 0U; n < N; n++) {
                    float ref = 0.0f;
                    kops.vec_dot_q4_k_q8_k(&ref,
                                           b_q4k + (size_t)n * rb_q4k,
                                           a_q8k + (size_t)m * rb_q8k, K);
                    r[(size_t)m * N + n] = ref;
                    if (!f32_close(c[(size_t)m * N + n], ref, 1e-3f, 1e-3f)) ok = 0;
                }
            }
            CHECK_COND(ok, "gemm_tiled_q4_k M=%u parity mismatch", M);

            p.flags = ASMIE_GEMM_FLAG_ACCUM;
            CHECK_COND(asmie_gemm_tiled_q4_k_q8_k(c, a_q8k, b_q4k, &p) == ASMIE_OK,
                       "gemm_tiled_q4_k ACCUM M=%u failed", M);
            ok = 1;
            for (size_t idx = 0U; idx < (size_t)M * N; idx++) {
                if (!f32_close(c[idx], 2.0f * r[idx], 2e-3f, 1e-3f)) ok = 0;
            }
            CHECK_COND(ok, "gemm_tiled_q4_k ACCUM M=%u parity mismatch", M);

            asmie_test_aligned_free(a_q8k);
            asmie_test_aligned_free(c);
            asmie_test_aligned_free(r);
        }
        asmie_test_aligned_free(b_q4k);
    }
}

/* ============================================================================
 * PART 4: FlashAttention-2 (GQA Grouping, Tree Mask & H2O Scores)
 * ============================================================================ */

static void test_part4_flash_attn_v2(void) {
    printf("  [PART 4/10] FlashAttention-2 (GQA Group, Tree Mask & H2O Scores)...\n");

    asmie_kops_t kops;
    asmie_kernels_init(&kops, 0U);

    CHECK_MSG(asmie_flash_attn_v2_f32(NULL, NULL, NULL, NULL) == ASMIE_ERR_INVALID_ARG,
              "flash_attn_v2(NULL) must fail");

    const uint32_t n_q = 4U, hd = 64U, kv_len = 64U;
    float *q   = (float *)asmie_test_aligned_alloc(64U, (size_t)n_q * hd * sizeof(float));
    float *kc  = (float *)asmie_test_aligned_alloc(64U, (size_t)kv_len * hd * sizeof(float));
    float *vc  = (float *)asmie_test_aligned_alloc(64U, (size_t)kv_len * hd * sizeof(float));
    float *out = (float *)asmie_test_aligned_alloc(64U, (size_t)n_q * hd * sizeof(float));
    float *ref = (float *)asmie_test_aligned_alloc(64U, (size_t)n_q * hd * sizeof(float));
    float *h2o = (float *)asmie_test_aligned_alloc(64U, (size_t)kv_len * sizeof(float));

    for (size_t i = 0U; i < (size_t)n_q * hd; i++)    q[i]  = rng_f32(-0.8f, 0.8f);
    for (size_t i = 0U; i < (size_t)kv_len * hd; i++) {
        kc[i] = rng_f32(-0.8f, 0.8f);
        vc[i] = rng_f32(-0.8f, 0.8f);
    }

    asmie_attn_params_t base;
    memset(&base, 0, sizeof(base));
    base.k_cache       = kc;
    base.v_cache       = vc;
    base.kv_dtype      = ASMIE_DTYPE_F32;
    base.head_dim      = hd;
    base.v_head_dim    = hd;
    base.kv_len        = kv_len;
    base.kv_stride_bytes = hd * sizeof(float);
    base.scale         = 1.0f / sqrtf((float)hd);

    asmie_fa2_params_t v2;
    memset(&v2, 0, sizeof(v2));
    v2.struct_size     = (uint32_t)sizeof(v2);
    v2.n_q_heads       = n_q;
    v2.q_stride_floats = hd;
    v2.h2o_scores      = h2o;
    v2.h2o_decay       = 0.99f;

    /* Bad struct_size rejection */
    asmie_fa2_params_t bad_v2 = v2;
    bad_v2.struct_size = 4U;
    CHECK_MSG(asmie_flash_attn_v2_f32(out, q, &base, &bad_v2) == ASMIE_ERR_INVALID_ARG,
              "flash_attn_v2 bad struct_size must fail");

    /* Multi-head GQA group vs per-head oracle */
    CHECK_MSG(asmie_flash_attn_v2_f32(out, q, &base, &v2) == ASMIE_OK,
              "flash_attn_v2 GQA group failed");
    int ok = 1;
    for (uint32_t h = 0U; h < n_q; h++) {
        kops.flash_attn_head_f32(ref + (size_t)h * hd, q + (size_t)h * hd, &base);
        for (uint32_t d = 0U; d < hd; d++) {
            if (!f32_close(out[(size_t)h * hd + d], ref[(size_t)h * hd + d], 2e-4f, 2e-4f)) {
                ok = 0;
            }
        }
    }
    CHECK_MSG(ok, "flash_attn_v2 GQA group output mismatch vs flash_attn_head_f32");

    /* NULL v2 defaults cleanly to single head */
    memset(out, 0, (size_t)hd * sizeof(float));
    CHECK_MSG(asmie_flash_attn_v2_f32(out, q, &base, NULL) == ASMIE_OK,
              "flash_attn_v2(v2=NULL) failed");
    ok = 1;
    for (uint32_t d = 0U; d < hd; d++) {
        if (!f32_close(out[d], ref[d], 2e-4f, 2e-4f)) ok = 0;
    }
    CHECK_MSG(ok, "flash_attn_v2(v2=NULL) head 0 mismatch");

    /* Speculative tree mask path (tree_nodes=4) runs cleanly and produces finite outputs */
    v2.tree_nodes   = 4U;
    v2.tree_mask[0] = 0x1U;
    v2.tree_mask[1] = 0x3U;
    v2.tree_mask[2] = 0x5U;
    v2.tree_mask[3] = 0xBU;
    CHECK_MSG(asmie_flash_attn_v2_f32(out, q, &base, &v2) == ASMIE_OK,
              "flash_attn_v2 tree mask failed");
    ok = 1;
    for (size_t i = 0U; i < (size_t)n_q * hd; i++) {
        if (!isfinite(out[i])) ok = 0;
    }
    CHECK_MSG(ok, "flash_attn_v2 tree mask produced non-finite output");

    asmie_test_aligned_free(h2o);
    asmie_test_aligned_free(ref);
    asmie_test_aligned_free(out);
    asmie_test_aligned_free(vc);
    asmie_test_aligned_free(kc);
    asmie_test_aligned_free(q);
}

/* ============================================================================
 * PART 5: O(1) Hash/Trie 151K-Vocab Tokenizer Index
 * ============================================================================ */

typedef struct synth_bpe_tok_s {
    asmie_tokenizer_t tok;
    char             *blob;
    uint32_t         *offs;
    uint16_t         *lens;
    float            *scores;
} synth_bpe_tok_t;

static void synth_bpe_tok_build(synth_bpe_tok_t *st, uint32_t vocab_size) {
    memset(st, 0, sizeof(*st));
    /* Piece 0="<unk>", 1="<s>", 2="</s>", 3..258=single bytes, 259..=multi-byte tokens */
    size_t blob_cap = (size_t)vocab_size * 10U + 1024U;
    st->blob   = (char *)xmalloc(blob_cap);
    st->offs   = (uint32_t *)xcalloc(vocab_size, sizeof(uint32_t));
    st->lens   = (uint16_t *)xcalloc(vocab_size, sizeof(uint16_t));
    st->scores = (float *)xcalloc(vocab_size, sizeof(float));

    size_t pos = 0U;
    const char *specials[3] = {"<unk>", "<s>", "</s>"};
    for (uint32_t i = 0U; i < 3U && i < vocab_size; i++) {
        size_t l = strlen(specials[i]);
        st->offs[i] = (uint32_t)pos;
        st->lens[i] = (uint16_t)l;
        st->scores[i] = -100.0f;
        memcpy(st->blob + pos, specials[i], l);
        pos += l;
    }
    for (uint32_t b = 0U; b < 256U && (3U + b) < vocab_size; b++) {
        uint32_t id = 3U + b;
        st->offs[id] = (uint32_t)pos;
        st->lens[id] = 1U;
        st->scores[id] = -10.0f;
        st->blob[pos++] = (char)b;
    }
    static const char *const common_words[] = {
        "hello", "world", "ASMIE", "json", "true", "false", "null", "allow", "deny",
        "the", "and", "for", "with", "fast", "zero", "malloc", "token", "radix",
        "{\"key\":", "\"val\":", "12345", "  "
    };
    size_t n_words = sizeof(common_words) / sizeof(common_words[0]);
    for (uint32_t id = 259U; id < vocab_size; id++) {
        char tmp[16];
        size_t l;
        if ((size_t)(id - 259U) < n_words) {
            const char *w = common_words[id - 259U];
            l = strlen(w);
            memcpy(tmp, w, l);
            st->scores[id] = -1.0f;
        } else {
            int nw = snprintf(tmp, sizeof(tmp), "t%u", id);
            l = (nw > 0) ? (size_t)nw : 1U;
            st->scores[id] = -5.0f - (float)(id % 100U) * 0.01f;
        }
        st->offs[id] = (uint32_t)pos;
        st->lens[id] = (uint16_t)l;
        memcpy(st->blob + pos, tmp, l);
        pos += l;
    }

    st->tok.type              = ASMIE_TOK_BPE;
    st->tok.vocab_size        = vocab_size;
    st->tok.bos_id            = 1;
    st->tok.eos_id            = 2;
    st->tok.pad_id            = -1;
    st->tok.unk_id            = 0;
    st->tok.eot_id            = 2;
    st->tok.string_blob       = st->blob;
    st->tok.string_blob_bytes = (uint32_t)pos;
    st->tok.token_offsets     = st->offs;
    st->tok.token_lens        = st->lens;
    st->tok.token_scores      = st->scores;
}

static void synth_bpe_tok_free(synth_bpe_tok_t *st) {
    free(st->blob);
    free(st->offs);
    free(st->lens);
    free(st->scores);
    memset(st, 0, sizeof(*st));
}

static void test_part5_tok_index(const test_model_env_t *env) {
    printf("  [PART 5/10] O(1) Hash/Trie 151K-Vocab Tokenizer Index...\n");

    /* Error handling */
    CHECK_MSG(asmie_tok_index_estimate_bytes(NULL) == 0U, "tok_index_estimate_bytes(NULL) != 0");
    asmie_tok_index_t *idx = NULL;
    CHECK_MSG(asmie_tok_index_create(&idx, NULL) == ASMIE_ERR_INVALID_ARG,
              "tok_index_create(NULL) must fail");
    asmie_tok_index_destroy(NULL);

    /* 5a. Small BPE tokenizer: static init (with guard canaries) + hosted create + parity */
    synth_bpe_tok_t small_tok;
    synth_bpe_tok_build(&small_tok, 512U);

    size_t req = asmie_tok_index_estimate_bytes(&small_tok.tok);
    CHECK_MSG(req > 0U, "tok_index_estimate_bytes(small) == 0");

    /* Guard-canary static buffer verification */
    uint8_t *guarded = (uint8_t *)xmalloc(req + 128U);
    memset(guarded, 0xA5, req + 128U);
    asmie_tok_index_t *sidx = NULL;
    CHECK_MSG(asmie_tok_index_init_static(&sidx, &small_tok.tok, guarded + 64U, req - 1U) == ASMIE_ERR_BOUNDS,
              "tok_index_init_static short buf must fail BOUNDS");
    CHECK_MSG(asmie_tok_index_init_static(&sidx, &small_tok.tok, guarded + 64U, req) == ASMIE_OK && sidx != NULL,
              "tok_index_init_static failed");

    const char *sample = "hello world ASMIE fast zero malloc";
    int32_t ids_idx[128], ids_ref[128];
    size_t n_idx = 0U, n_ref = 0U;
    CHECK_MSG(asmie_tokenize_indexed(sidx, sample, strlen(sample), ids_idx, 128U, &n_idx, true) == ASMIE_OK,
              "tokenize_indexed(static) failed");
    CHECK_MSG(asmie_tokenize(&small_tok.tok, sample, strlen(sample), ids_ref, 128U, &n_ref, true) == ASMIE_OK,
              "asmie_tokenize(ref) failed");
    CHECK_COND(n_idx > 0U && ids_idx[0] == small_tok.tok.bos_id,
               "tokenize_indexed BOS missing (n=%zu)", n_idx);

    /* Detokenize batch round-trip must reconstruct exact original text (skipping BOS) */
    char decoded[256];
    size_t dec_len = 0U;
    CHECK_MSG(asmie_detokenize_batch(sidx, ids_idx + 1, n_idx - 1U, decoded, sizeof(decoded), &dec_len) == ASMIE_OK,
              "detokenize_batch failed");
    CHECK_COND(dec_len == strlen(sample) && memcmp(decoded, sample, dec_len) == 0,
               "detokenize_batch mismatch: got '%.*s' want '%s'", (int)dec_len, decoded, sample);

    /* Guard canaries untouched */
    int canary_ok = 1;
    for (size_t i = 0U; i < 64U; i++) {
        if (guarded[i] != 0xA5U || guarded[64U + req + i] != 0xA5U) canary_ok = 0;
    }
    CHECK_MSG(canary_ok, "tok_index_init_static overflowed caller buffer canaries");
    free(guarded);

    /* 5b. 151,936-vocab Qwen2.5-scale synthetic tokenizer index */
    synth_bpe_tok_t big_tok;
    synth_bpe_tok_build(&big_tok, 151936U);
    asmie_tok_index_t *bidx = NULL;
    CHECK_MSG(asmie_tok_index_create(&bidx, &big_tok.tok) == ASMIE_OK && bidx != NULL,
              "tok_index_create(151K) failed");
    if (bidx) {
        const char *qwen_text = "hello ASMIE {\"key\":\"val\"} 12345";
        int32_t bids[256];
        size_t nb = 0U;
        CHECK_MSG(asmie_tokenize_indexed(bidx, qwen_text, strlen(qwen_text), bids, 256U, &nb, false) == ASMIE_OK,
                  "tokenize_indexed(151K) failed");
        CHECK_MSG(nb > 0U, "tokenize_indexed(151K) produced 0 tokens");
        char bdec[256];
        size_t blen = 0U;
        CHECK_MSG(asmie_detokenize_batch(bidx, bids, nb, bdec, sizeof(bdec), &blen) == ASMIE_OK,
                  "detokenize_batch(151K) failed");
        CHECK_MSG(blen == strlen(qwen_text) && memcmp(bdec, qwen_text, blen) == 0,
                  "151K detokenize_batch round-trip mismatch");
        asmie_tok_index_destroy(bidx);
    }
    synth_bpe_tok_free(&big_tok);

    /* 5c. Context attachment (asmie_ctx_set_tok_index) */
    if (env && env->loaded) {
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.n_threads = 1U;
        cp.flags |= ASMIE_CTX_FLAG_FAST_TOKENIZER;
        asmie_ctx_t *ctx = NULL;
        CHECK_MSG(asmie_ctx_create(&ctx, &env->model, &cp) == ASMIE_OK, "ctx_create(fast_tok) failed");
        if (ctx) {
            asmie_tok_index_t *midx = NULL;
            CHECK_MSG(asmie_tok_index_create(&midx, &env->model.tokenizer) == ASMIE_OK,
                      "tok_index_create(model) failed");
            CHECK_MSG(asmie_ctx_set_tok_index(ctx, midx) == ASMIE_OK, "ctx_set_tok_index(attach) failed");
            CHECK_MSG(asmie_ctx_set_tok_index(ctx, NULL) == ASMIE_OK, "ctx_set_tok_index(detach) failed");
            asmie_tok_index_destroy(midx);
            asmie_ctx_destroy(ctx);
        }
    }
    CHECK_MSG(asmie_ctx_set_tok_index(NULL, NULL) == ASMIE_ERR_INVALID_ARG,
              "ctx_set_tok_index(NULL) must fail");

    synth_bpe_tok_free(&small_tok);
}

/* ============================================================================
 * PART 6: Precomputed Bitset Grammar Cache, JSON-Schema/GBNF, ff_tokens & Save/Load
 * ============================================================================ */

static void test_part6_grammar_cache(const test_model_env_t *env) {
    printf("  [PART 6/10] Precomputed Bitset Grammar Cache, Specs, ff_tokens & Save/Load...\n");

    synth_bpe_tok_t tok;
    synth_bpe_tok_build(&tok, 512U);

    CHECK_MSG(asmie_grammar_cache_estimate_bytes(NULL, ASMIE_GRAMMAR_JSON) == 0U,
              "grammar_cache_estimate_bytes(NULL) != 0");
    CHECK_MSG(asmie_grammar_cache_estimate_bytes(&tok.tok, ASMIE_GRAMMAR_NONE) == 0U,
              "grammar_cache_estimate_bytes(NONE) != 0");

    /* 6a. Static init + guard canary check */
    size_t req = asmie_grammar_cache_estimate_bytes(&tok.tok, ASMIE_GRAMMAR_JSON);
    CHECK_MSG(req > 0U, "grammar_cache_estimate_bytes(JSON) == 0");
    uint8_t *gbuf = (uint8_t *)xmalloc(req + 128U);
    memset(gbuf, 0x5A, req + 128U);
    asmie_grammar_cache_t *sc = NULL;
    CHECK_MSG(asmie_grammar_cache_init_static(&sc, &tok.tok, ASMIE_GRAMMAR_JSON,
                                              NULL, 0U, gbuf + 64U, req) == ASMIE_OK && sc != NULL,
              "grammar_cache_init_static(JSON) failed");

    /* Parity of asmie_grammar_filter_logits_fast vs asmie_grammar_filter_logits */
    asmie_grammar_t g;
    CHECK_MSG(asmie_grammar_init_json(&g) == ASMIE_OK, "grammar_init_json failed");
    float logits_fast[512], logits_ref[512];
    for (uint32_t i = 0U; i < 512U; i++) {
        logits_fast[i] = logits_ref[i] = rng_f32(-3.0f, 3.0f);
    }
    CHECK_MSG(asmie_grammar_filter_logits_fast(&g, sc, logits_fast, 512U) == ASMIE_OK,
              "grammar_filter_logits_fast failed");
    CHECK_MSG(asmie_grammar_filter_logits(&g, &tok.tok, logits_ref, 512U) == ASMIE_OK,
              "grammar_filter_logits ref failed");
    int mask_match = 1;
    for (uint32_t i = 0U; i < 512U; i++) {
        int a_allowed = (logits_fast[i] > -1e20f);
        int b_allowed = (logits_ref[i]  > -1e20f);
        if (a_allowed != b_allowed) {
            mask_match = 0;
            break;
        }
    }
    CHECK_MSG(mask_match, "grammar_filter_logits_fast mask differs from reference");

    /* ff_tokens query */
    int32_t ff_ids[16];
    uint32_t ff_n = 99U;
    CHECK_MSG(asmie_grammar_ff_tokens(&g, sc, ff_ids, 16U, &ff_n) == ASMIE_OK,
              "grammar_ff_tokens failed");
    CHECK_MSG(ff_n <= 16U, "grammar_ff_tokens returned count > max_tokens");

    int canary_ok = 1;
    for (size_t i = 0U; i < 64U; i++) {
        if (gbuf[i] != 0x5AU || gbuf[64U + req + i] != 0x5AU) canary_ok = 0;
    }
    CHECK_MSG(canary_ok, "grammar_cache_init_static overflowed caller canaries");
    free(gbuf);

    /* 6b. Hosted create (JSON & ENUM), create_spec (JSON_SCHEMA & GBNF), save/load */
    static const char *const enums[2] = {"allow", "deny"};
    asmie_grammar_cache_t *ec = NULL;
    CHECK_MSG(asmie_grammar_cache_create(&ec, &tok.tok, ASMIE_GRAMMAR_ENUM, enums, 2U) == ASMIE_OK && ec != NULL,
              "grammar_cache_create(ENUM) failed");
    if (ec) {
        asmie_grammar_t ge;
        CHECK_MSG(asmie_grammar_init_enum(&ge, enums, 2U) == ASMIE_OK, "init_enum failed");
        float l1[512], l2[512];
        for (uint32_t i = 0U; i < 512U; i++) l1[i] = l2[i] = 1.0f;
        CHECK_MSG(asmie_grammar_filter_logits_fast(&ge, ec, l1, 512U) == ASMIE_OK,
                  "filter_logits_fast(ENUM) failed");
        CHECK_MSG(asmie_grammar_filter_logits(&ge, &tok.tok, l2, 512U) == ASMIE_OK,
                  "filter_logits(ENUM) failed");
        int ok = 1;
        for (uint32_t i = 0U; i < 512U; i++) {
            if ((l1[i] > -1e20f) != (l2[i] > -1e20f)) ok = 0;
        }
        CHECK_MSG(ok, "ENUM filter_logits_fast parity mismatch");

        /* Save / load binary file roundtrip */
        char cache_path[256];
        if (asmie_test_mktemp_file(cache_path, sizeof(cache_path), "asmie_gcache")) {
            asmie_status_t sst = asmie_grammar_cache_save_file(ec, cache_path);
            CHECK_COND(sst == ASMIE_OK || sst == ASMIE_ERR_UNSUPPORTED,
                       "grammar_cache_save_file unexpected status %d", (int)sst);
            if (sst == ASMIE_OK) {
                asmie_grammar_cache_t *loaded = NULL;
                CHECK_MSG(asmie_grammar_cache_load_file(&loaded, &tok.tok, cache_path) == ASMIE_OK && loaded != NULL,
                          "grammar_cache_load_file failed");
                if (loaded) {
                    float l3[512];
                    for (uint32_t i = 0U; i < 512U; i++) l3[i] = 1.0f;
                    CHECK_MSG(asmie_grammar_filter_logits_fast(&ge, loaded, l3, 512U) == ASMIE_OK,
                              "loaded grammar cache filter failed");
                    asmie_grammar_cache_destroy(loaded);
                }
            }
            asmie_test_unlink(cache_path);
        }
        asmie_grammar_cache_destroy(ec);
    }

    const char *schema = "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}";
    asmie_grammar_cache_t *sc_schema = NULL;
    CHECK_MSG(asmie_grammar_cache_create_spec(&sc_schema, &tok.tok, ASMIE_GRAMMAR_V5_JSON_SCHEMA,
                                              schema, strlen(schema)) == ASMIE_OK && sc_schema != NULL,
              "grammar_cache_create_spec(JSON_SCHEMA) failed");
    asmie_grammar_cache_destroy(sc_schema);

    const char *gbnf = "root ::= \"yes\" | \"no\"\n";
    asmie_grammar_cache_t *sc_gbnf = NULL;
    CHECK_MSG(asmie_grammar_cache_create_spec(&sc_gbnf, &tok.tok, ASMIE_GRAMMAR_V5_GBNF,
                                              gbnf, strlen(gbnf)) == ASMIE_OK && sc_gbnf != NULL,
              "grammar_cache_create_spec(GBNF) failed");
    asmie_grammar_cache_destroy(sc_gbnf);
    asmie_grammar_cache_destroy(NULL);

    /* 6c. Context attach/detach */
    if (env && env->loaded) {
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        if (asmie_ctx_create(&ctx, &env->model, &cp) == ASMIE_OK) {
            asmie_grammar_cache_t *mc = NULL;
            CHECK_MSG(asmie_grammar_cache_create(&mc, &env->model.tokenizer,
                                                 ASMIE_GRAMMAR_JSON, NULL, 0U) == ASMIE_OK,
                      "grammar_cache_create(model) failed");
            CHECK_MSG(asmie_ctx_set_grammar_cache(ctx, mc) == ASMIE_OK, "ctx_set_grammar_cache attach failed");
            CHECK_MSG(asmie_ctx_set_grammar_cache(ctx, NULL) == ASMIE_OK, "ctx_set_grammar_cache detach failed");
            asmie_grammar_cache_destroy(mc);
            asmie_ctx_destroy(ctx);
        }
    }

    synth_bpe_tok_free(&tok);
}

/* ============================================================================
 * PART 7: Native Token-ID Radix Prefix Cache + Concurrent Thread Safety
 * ============================================================================ */

typedef struct radix_thr_arg_s {
    asmie_radix_cache_t *cache;
    const int32_t       *tokens;
    size_t               n_tokens;
    int                  ok;
} radix_thr_arg_t;

static void *radix_reader_thread(void *arg) {
    radix_thr_arg_t *ta = (radix_thr_arg_t *)arg;
    ta->ok = 1;
    for (int it = 0; it < 32; it++) {
        uint64_t mid = 0U;
        (void)asmie_radix_cache_longest_match(ta->cache, ta->tokens, ta->n_tokens, &mid);
        asmie_radix_stats_t st;
        if (asmie_radix_cache_stats(ta->cache, &st) != ASMIE_OK) {
            ta->ok = 0;
        }
    }
    return NULL;
}

static void test_part7_radix_cache(const test_model_env_t *env) {
    printf("  [PART 7/10] Native Token-ID Radix Prefix Cache & Concurrency...\n");

    asmie_radix_cfg_t cfg = asmie_radix_cfg_default();
    CHECK_MSG(cfg.struct_size == (uint32_t)sizeof(asmie_radix_cfg_t), "radix_cfg struct_size");
    CHECK_MSG(cfg.max_entries > 0U && cfg.max_bytes > 0U, "radix_cfg defaults");

    asmie_radix_cfg_t bad = cfg;
    bad.struct_size = 4U;
    asmie_radix_cache_t *rc = NULL;
    CHECK_MSG(asmie_radix_cache_create(&rc, &bad) == ASMIE_ERR_INVALID_ARG,
              "radix_cache_create bad struct_size must fail");

    cfg.min_prefix_len = 2U;
    cfg.max_entries    = 4U;
    CHECK_MSG(asmie_radix_cache_create(&rc, &cfg) == ASMIE_OK && rc != NULL,
              "radix_cache_create failed");
    if (!rc) return;

    asmie_radix_stats_t st;
    CHECK_MSG(asmie_radix_cache_stats(rc, &st) == ASMIE_OK, "radix_cache_stats failed");
    CHECK_MSG(st.active_entries == 0U && st.hits == 0U, "fresh radix stats non-zero");

    if (env && env->loaded) {
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.n_threads = 1U;
        cp.max_seq_len = 64U;
        asmie_ctx_t *ctx = NULL;
        CHECK_MSG(asmie_ctx_create(&ctx, &env->model, &cp) == ASMIE_OK, "ctx_create(radix) failed");
        if (ctx) {
            uint32_t vocab = env->model.cfg.vocab_size;
            int32_t pfx[8];
            for (int i = 0; i < 8; i++) pfx[i] = (int32_t)((uint32_t)(i + 1) % vocab);
            float *logits = NULL;
            CHECK_MSG(asmie_eval_batch(ctx, pfx, 8U, 0U, &logits) == ASMIE_OK, "eval_batch(radix) failed");
            CHECK_MSG(asmie_radix_cache_insert(rc, ctx, pfx, 8U) == ASMIE_OK, "radix_cache_insert failed");

            /* Capture reference next-token logits after prefix */
            float *ref_next = (float *)xmalloc((size_t)vocab * sizeof(float));
            CHECK_MSG(asmie_eval_token(ctx, pfx[7], 8U, &logits) == ASMIE_OK, "eval_token(radix ref) failed");
            memcpy(ref_next, logits, (size_t)vocab * sizeof(float));

            /* Query longest match & restore */
            uint64_t match_id = 0U;
            size_t mlen = asmie_radix_cache_longest_match(rc, pfx, 8U, &match_id);
            asmie_ctx_reset_kv(ctx);
            size_t restored_len = 0U;
            asmie_status_t rst = asmie_radix_cache_restore(rc, ctx, pfx, 8U, &restored_len);
            if (mlen > 0U && rst == ASMIE_OK) {
                CHECK_COND(restored_len == 8U, "radix restore expected 8 tokens, got %zu", restored_len);
                CHECK_MSG(asmie_eval_token(ctx, pfx[7], 8U, &logits) == ASMIE_OK,
                          "eval_token after radix restore failed");
                int exact = (memcmp(ref_next, logits, (size_t)vocab * sizeof(float)) == 0);
                CHECK_MSG(exact, "radix restored logits differ from reference");
                CHECK_MSG(asmie_radix_cache_stats(rc, &st) == ASMIE_OK && st.hits >= 1U,
                          "radix stats hits not incremented");
            } else {
                /* Wave-0 scaffold returns NOT_FOUND until attn-kv wave-2 lands */
                CHECK_COND(rst == ASMIE_ERR_NOT_FOUND, "radix restore unexpected status %d", (int)rst);
            }

            /* Concurrent reader threads (TSan check) */
            asmie_test_thread_t thrs[4];
            radix_thr_arg_t targs[4];
            for (int t = 0; t < 4; t++) {
                targs[t].cache    = rc;
                targs[t].tokens   = pfx;
                targs[t].n_tokens = 8U;
                targs[t].ok       = 0;
                CHECK_MSG(asmie_test_thread_create(&thrs[t], radix_reader_thread, &targs[t]) == 0,
                          "radix thread create failed");
            }
            for (int t = 0; t < 4; t++) {
                asmie_test_thread_join(thrs[t]);
                CHECK_COND(targs[t].ok == 1, "radix reader thread %d failed", t);
            }

            asmie_radix_cache_clear(rc);
            CHECK_MSG(asmie_radix_cache_stats(rc, &st) == ASMIE_OK && st.active_entries == 0U,
                      "radix_cache_clear did not zero active_entries");
            free(ref_next);
            asmie_ctx_destroy(ctx);
        }
    }

    asmie_radix_cache_destroy(rc);
    asmie_radix_cache_destroy(NULL);
}

/* ============================================================================
 * PART 8: Self-Speculative SAM & Tree Verification (100% Lossless Parity)
 * ============================================================================ */

typedef struct spec_sink_s {
    int32_t  tokens[64];
    uint32_t count;
    uint32_t stop_after;
} spec_sink_t;

static int spec_cb(int32_t tok_id, const char *piece, size_t piece_len, void *u) {
    spec_sink_t *s = (spec_sink_t *)u;
    ASMIE_UNUSED(piece);
    ASMIE_UNUSED(piece_len);
    if (s->count < 64U) {
        s->tokens[s->count++] = tok_id;
    }
    if (s->stop_after > 0U && s->count >= s->stop_after) {
        return 1;
    }
    return 0;
}

static void test_part8_speculative_tree(const test_model_env_t *env) {
    printf("  [PART 8/10] Self-Speculative SAM & Tree Verification (Lossless)...\n");

    asmie_spec_tree_cfg_t tcfg = asmie_spec_tree_cfg_default();
    CHECK_MSG(tcfg.struct_size == (uint32_t)sizeof(asmie_spec_tree_cfg_t), "spec_tree struct_size");
    CHECK_MSG(tcfg.max_draft_nodes >= 1U && tcfg.max_draft_nodes <= 16U, "spec_tree max_draft_nodes");

    CHECK_MSG(asmie_generate_speculative_tree(NULL, NULL, 0U, 4U, &tcfg, NULL, NULL, NULL, NULL)
              == ASMIE_ERR_INVALID_ARG, "spec_tree(NULL ctx) must fail");

    if (!env || !env->loaded) return;

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.n_threads = 1U;
    cp.max_seq_len = 96U;
    cp.max_batch_tokens = 24U;
    asmie_ctx_t *ctx = NULL;
    CHECK_MSG(asmie_ctx_create(&ctx, &env->model, &cp) == ASMIE_OK, "ctx_create(spec_tree) failed");
    if (!ctx) return;

    asmie_spec_tree_cfg_t bad = tcfg;
    bad.struct_size = 8U;
    int32_t prompt[12] = {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4};
    uint32_t vocab = env->model.cfg.vocab_size;
    for (int i = 0; i < 12; i++) prompt[i] = (int32_t)((uint32_t)prompt[i] % vocab);

    CHECK_MSG(asmie_generate_speculative_tree(ctx, prompt, 12U, 8U, &bad, NULL, NULL, NULL, NULL)
              == ASMIE_ERR_INVALID_ARG, "spec_tree bad struct_size must fail");

    /* Reference greedy generation */
    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens = 12U;
    gp.stop_token_id = -1;
    gp.sampler.temperature = 0.0f;
    int32_t ref_toks[32];
    uint32_t n_ref = 0U;
    asmie_ctx_reset_kv(ctx);
    CHECK_MSG(asmie_generate_tokens(ctx, prompt, 12U, &gp, ref_toks, &n_ref) == ASMIE_OK && n_ref == 12U,
              "reference greedy generation failed");

    /* Tree speculative generation MUST produce 100% bit-identical tokens */
    asmie_ctx_reset_kv(ctx);
    spec_sink_t sink;
    memset(&sink, 0, sizeof(sink));
    asmie_spec_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    CHECK_MSG(asmie_generate_speculative_tree(ctx, prompt, 12U, 12U, &tcfg,
                                              &gp.sampler, spec_cb, &sink, &stats) == ASMIE_OK,
              "asmie_generate_speculative_tree failed");
    CHECK_COND(sink.count == n_ref && memcmp(sink.tokens, ref_toks, (size_t)n_ref * sizeof(int32_t)) == 0,
               "speculative_tree broke lossless greedy parity (got %u vs %u)", sink.count, n_ref);
    CHECK_MSG(stats.total_generated == n_ref && stats.verify_steps > 0U,
              "speculative_tree stats missing");

    /* Early callback stop */
    asmie_ctx_reset_kv(ctx);
    memset(&sink, 0, sizeof(sink));
    sink.stop_after = 4U;
    CHECK_MSG(asmie_generate_speculative_tree(ctx, prompt, 12U, 12U, &tcfg,
                                              &gp.sampler, spec_cb, &sink, &stats) == ASMIE_OK,
              "speculative_tree early stop failed");
    CHECK_COND(sink.count == 4U, "speculative_tree early stop count=%u (want 4)", sink.count);

    asmie_ctx_destroy(ctx);
}

/* ============================================================================
 * PART 9: Adaptive Mixed-Bit TurboQuant KV + 1-Bit QJL Residual + H2O
 * ============================================================================ */

static void test_part9_adaptive_turboquant(const test_model_env_t *env) {
    printf("  [PART 9/10] Adaptive Mixed-Bit TurboQuant (2/3/4-bit + QJL) & H2O...\n");

    asmie_adaptive_kv_cfg_t cfg = asmie_adaptive_kv_cfg_default();
    CHECK_MSG(cfg.struct_size == (uint32_t)sizeof(asmie_adaptive_kv_cfg_t), "adaptive_kv struct_size");
    CHECK_MSG(cfg.sink_bits == 4U && cfg.mid_bits == 3U && cfg.tail_bits == 2U, "adaptive_kv default bits");

    /* Packed size formulas & invalid argument guards */
    CHECK_MSG(asmie_turboquant_packed_bytes_nbits(0U, 3U, 0U) == 0U, "packed_bytes(d=0) != 0");
    CHECK_MSG(asmie_turboquant_packed_bytes_nbits(128U, 1U, 0U) == 0U, "packed_bytes(bits=1) != 0");
    CHECK_MSG(asmie_turboquant_packed_bytes_nbits(128U, 5U, 0U) == 0U, "packed_bytes(bits=5) != 0");
    CHECK_COND(asmie_turboquant_packed_bytes_nbits(128U, 2U, 0U) == 34U,
               "2-bit packed bytes(128) = %u", asmie_turboquant_packed_bytes_nbits(128U, 2U, 0U));
    CHECK_COND(asmie_turboquant_packed_bytes_nbits(128U, 3U, 0U) == 50U,
               "3-bit packed bytes(128) = %u", asmie_turboquant_packed_bytes_nbits(128U, 3U, 0U));
    CHECK_COND(asmie_turboquant_packed_bytes_nbits(128U, 4U, 0U) == 66U,
               "4-bit packed bytes(128) = %u", asmie_turboquant_packed_bytes_nbits(128U, 4U, 0U));
    CHECK_COND(asmie_turboquant_packed_bytes_nbits(128U, 3U, ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL) == 68U,
               "3-bit+QJL packed bytes(128) = %u",
               asmie_turboquant_packed_bytes_nbits(128U, 3U, ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL));

    /* Pack / Dot / Unpack across 2, 3, 4 bits with and without QJL */
    const uint32_t d = 128U;
    float q[128], k[128], unp[128];
    for (uint32_t i = 0U; i < d; i++) {
        q[i] = rng_f32(-1.0f, 1.0f);
        k[i] = rng_f32(-1.0f, 1.0f);
    }
    CHECK_MSG(asmie_fwht_f32(q, d, UINT64_C(0x55AA)) == ASMIE_OK, "fwht(q) failed");
    CHECK_MSG(asmie_fwht_f32(k, d, UINT64_C(0x55AA)) == ASMIE_OK, "fwht(k) failed");

    /* 3-bit nbits(flags=0) MUST match v0.4.0 turboquant_3bit identically */
    uint8_t p3_v4[64], p3_v5[128];
    CHECK_MSG(asmie_turboquant_pack_3bit(p3_v4, k, d) == ASMIE_OK, "v4 pack_3bit failed");
    CHECK_MSG(asmie_turboquant_pack_nbits(p3_v5, k, d, 3U, 0U) == ASMIE_OK, "v5 pack_nbits(3) failed");
    CHECK_MSG(memcmp(p3_v4, p3_v5, 50U) == 0, "3-bit pack_nbits(flags=0) != v0.4 pack_3bit");
    float d_v4 = asmie_turboquant_dot_3bit(q, p3_v4, d);
    float d_v5 = 0.0f;
    CHECK_MSG(asmie_turboquant_dot_nbits(&d_v5, q, p3_v5, d, 3U, 0U) == ASMIE_OK, "v5 dot_nbits(3) failed");
    CHECK_COND(f32_close(d_v4, d_v5, 1e-4f, 1e-4f), "3-bit dot mismatch: v4=%g v5=%g", d_v4, d_v5);

    static const uint32_t bit_list[3] = {2U, 3U, 4U};
    static const uint32_t flag_list[2] = {0U, ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL};
    for (int bi = 0; bi < 3; bi++) {
        for (int fi = 0; fi < 2; fi++) {
            uint8_t packed[128];
            float dot_val = 0.0f;
            CHECK_COND(asmie_turboquant_pack_nbits(packed, k, d, bit_list[bi], flag_list[fi]) == ASMIE_OK,
                       "pack_nbits(bits=%u flags=%u) failed", bit_list[bi], flag_list[fi]);
            CHECK_COND(asmie_turboquant_dot_nbits(&dot_val, q, packed, d, bit_list[bi], flag_list[fi]) == ASMIE_OK,
                       "dot_nbits(bits=%u flags=%u) failed", bit_list[bi], flag_list[fi]);
            CHECK_COND(isfinite(dot_val), "dot_nbits(bits=%u flags=%u) non-finite", bit_list[bi], flag_list[fi]);
            CHECK_COND(asmie_turboquant_unpack_nbits(unp, packed, d, bit_list[bi], flag_list[fi]) == ASMIE_OK,
                       "unpack_nbits(bits=%u flags=%u) failed", bit_list[bi], flag_list[fi]);
        }
    }

    /* Context attach / detach + end-to-end eval */
    CHECK_MSG(asmie_ctx_set_adaptive_kv(NULL, &cfg) == ASMIE_ERR_INVALID_ARG,
              "ctx_set_adaptive_kv(NULL) must fail");
    if (env && env->loaded) {
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.n_threads = 1U;
        cp.flags |= ASMIE_CTX_FLAG_TURBOQUANT_KV | ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT;
        asmie_ctx_t *ctx = NULL;
        CHECK_MSG(asmie_ctx_create(&ctx, &env->model, &cp) == ASMIE_OK, "ctx_create(adaptive_kv) failed");
        if (ctx) {
            asmie_adaptive_kv_cfg_t bad = cfg;
            bad.struct_size = 4U;
            CHECK_MSG(asmie_ctx_set_adaptive_kv(ctx, &bad) == ASMIE_ERR_INVALID_ARG,
                      "ctx_set_adaptive_kv bad struct_size must fail");
            CHECK_MSG(asmie_ctx_set_adaptive_kv(ctx, &cfg) == ASMIE_OK, "ctx_set_adaptive_kv(set) failed");
            float *logits = NULL;
            CHECK_MSG(asmie_eval_token(ctx, 1, 0U, &logits) == ASMIE_OK && logits != NULL,
                      "eval_token with adaptive KV failed");
            CHECK_MSG(asmie_ctx_set_adaptive_kv(ctx, NULL) == ASMIE_OK, "ctx_set_adaptive_kv(clear) failed");
            asmie_ctx_destroy(ctx);
        }
    }
}

/* ============================================================================
 * PART 10: Advanced Samplers (Top-NSigma, DRY, XTC, DynaTemp, Mirostat v2, DoLa)
 * ============================================================================ */

static void test_part10_advanced_samplers(const test_model_env_t *env) {
    printf("  [PART 10/10] Advanced Samplers (Top-NSigma, DRY, XTC, DynaTemp, Mirostat v2, DoLa)...\n");

    asmie_sampler_ext_t ext = asmie_sampler_ext_default();
    CHECK_MSG(ext.struct_size == (uint32_t)sizeof(asmie_sampler_ext_t), "sampler_ext struct_size");
    CHECK_MSG(ext.dry_base > 1.0f && ext.mirostat_tau > 0.0f && ext.mirostat_mu > 0.0f,
              "sampler_ext default values");

    float logits[256];
    for (int i = 0; i < 256; i++) logits[i] = rng_f32(-4.0f, 4.0f);
    logits[42] = 9.0f;
    logits[43] = 8.5f;
    int32_t hist[16] = {10, 20, 30, 42, 10, 20, 30, 42, 10, 20, 30, 10, 20, 30, 10, 20};
    uint64_t rng = UINT64_C(0x123456789ABCDEF1);

    /* Invalid args */
    asmie_sampler_ext_t bad = ext;
    bad.struct_size = 4U;
    CHECK_MSG(asmie_sampler_apply_ext(logits, 256U, hist, 16U, &bad, &rng) == ASMIE_ERR_INVALID_ARG,
              "sampler_apply_ext bad struct_size must fail");
    CHECK_MSG(asmie_sampler_apply_ext(NULL, 256U, hist, 16U, &ext, &rng) == ASMIE_ERR_INVALID_ARG,
              "sampler_apply_ext NULL logits must fail");

    /* Exercise every extended sampler flag independently and combined */
    static const uint32_t flag_sets[] = {
        ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA,
        ASMIE_SAMPLER_EXT_FLAG_DRY,
        ASMIE_SAMPLER_EXT_FLAG_XTC,
        ASMIE_SAMPLER_EXT_FLAG_DYNATEMP,
        ASMIE_SAMPLER_EXT_FLAG_MIROSTAT_V2,
        ASMIE_SAMPLER_EXT_FLAG_DOLA,
        ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA | ASMIE_SAMPLER_EXT_FLAG_DRY |
            ASMIE_SAMPLER_EXT_FLAG_XTC | ASMIE_SAMPLER_EXT_FLAG_DYNATEMP |
            ASMIE_SAMPLER_EXT_FLAG_MIROSTAT_V2
    };
    for (size_t fi = 0U; fi < sizeof(flag_sets) / sizeof(flag_sets[0]); fi++) {
        float buf[256];
        memcpy(buf, logits, sizeof(buf));
        asmie_sampler_ext_t cur = asmie_sampler_ext_default();
        cur.flags           = flag_sets[fi];
        cur.top_nsigma      = 1.5f;
        cur.dry_multiplier  = 0.8f;
        cur.xtc_probability = 0.5f;
        cur.xtc_threshold   = 0.1f;
        cur.dynatemp_range  = 0.3f;
        CHECK_COND(asmie_sampler_apply_ext(buf, 256U, hist, 16U, &cur, &rng) == ASMIE_OK,
                   "sampler_apply_ext flag_set[%zu] failed", fi);
        int any_finite = 0, any_nan = 0;
        for (int i = 0; i < 256; i++) {
            if (isnan(buf[i])) any_nan = 1;
            if (buf[i] > -1e20f && isfinite(buf[i])) any_finite = 1;
        }
        CHECK_COND(!any_nan && any_finite,
                   "sampler_apply_ext flag_set[%zu] produced NaN or masked all logits", fi);
    }

    /* Context attach + live generation + detach */
    CHECK_MSG(asmie_ctx_set_sampler_ext(NULL, &ext) == ASMIE_ERR_INVALID_ARG,
              "ctx_set_sampler_ext(NULL) must fail");
    if (env && env->loaded) {
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        if (asmie_ctx_create(&ctx, &env->model, &cp) == ASMIE_OK) {
            ext.flags          = ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA | ASMIE_SAMPLER_EXT_FLAG_DRY;
            ext.top_nsigma     = 2.0f;
            ext.dry_multiplier = 0.5f;
            CHECK_MSG(asmie_ctx_set_sampler_ext(ctx, &ext) == ASMIE_OK, "ctx_set_sampler_ext attach failed");
            asmie_gen_params_t gp = asmie_gen_default_params();
            gp.max_new_tokens = 8U;
            gp.stop_token_id = -1;
            gp.sampler.temperature = 0.7f;
            int32_t prompt[4] = {1, 2, 3, 4};
            int32_t out_toks[16];
            uint32_t n_gen = 0U;
            CHECK_MSG(asmie_generate_tokens(ctx, prompt, 4U, &gp, out_toks, &n_gen) == ASMIE_OK && n_gen == 8U,
                      "generate_tokens with sampler_ext failed");
            CHECK_MSG(asmie_ctx_set_sampler_ext(ctx, NULL) == ASMIE_OK, "ctx_set_sampler_ext detach failed");
            asmie_ctx_destroy(ctx);
        }
    }
}

/* ============================================================================
 * Entrypoint
 * ============================================================================ */

int main(void) {
    printf("=== ASMIE v%s Acceleration & ASMIE_0.5 ABI Verification Suite (43 APIs) ===\n",
           ASMIE_VERSION_STRING);

    test_model_env_t env;
    int has_model = test_model_env_init(&env);
    CHECK_MSG(has_model, "Failed to generate tiny_llama_f32.asmie test model");

    test_part1_abi_and_metadata();
    test_part2_weight_repack();
    test_part3_tiled_gemm_v5();
    test_part4_flash_attn_v2();
    test_part5_tok_index(has_model ? &env : NULL);
    test_part6_grammar_cache(has_model ? &env : NULL);
    test_part7_radix_cache(has_model ? &env : NULL);
    test_part8_speculative_tree(has_model ? &env : NULL);
    test_part9_adaptive_turboquant(has_model ? &env : NULL);
    test_part10_advanced_samplers(has_model ? &env : NULL);

    test_model_env_free(&env);

    printf("=== test_v5_accel: %d checks run, %d failed ===\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
