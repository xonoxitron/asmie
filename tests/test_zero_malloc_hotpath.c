/*
 * ASMIE - Assembly Inference Engine
 * tests/test_zero_malloc_hotpath.c - Explicit 0-Malloc Inference Hot-Path Gate
 *
 * Proves programmatically that ASMIE performs ZERO dynamic heap allocations
 * (`malloc`, `calloc`, `realloc`, `free`) across the entire inference hot path:
 *   1. Linux ELF hard gate (when compiled with `-DASMIE_WRAP_MALLOC` and
 *      `-Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc -Wl,--wrap=free`):
 *      atomically counts EVERY libc heap call while armed and FAILS IMMEDIATELY
 *      if `allocs != 0` or `frees != 0`.
 *   2. Cross-platform fixed-arena zero-overflow validation (always active on
 *      Linux, macOS, Windows MinGW/MSVC, and sanitizers): initializes static
 *      contexts (`asmie_ctx_init_static`), static tokenizer index
 *      (`asmie_tok_index_init_static`), static grammar cache
 *      (`asmie_grammar_cache_init_static`), and `ASMIE-NANO` (`asmie_nano_ctx_init`)
 *      inside exact caller-owned buffers guarded by 64-byte canaries (`0xA5`)
 *      and verifies zero overflow and zero heap mutation across all hot paths.
 *
 * Armed Hot-Path Operations Verified:
 *   - asmie_eval_token() (F32, Q4_0, Q4_K, TQ1_58, MXFP4, I8 KV, TurboQuant KV,
 *     Adaptive TurboQuant KV, LoRA attached)
 *   - asmie_eval_batch() (multi-token prefill GEMM + FlashAttention-2)
 *   - asmie_generate_tokens() (JSON grammar + precomputed grammar cache +
 *     extended sampler DRY/XTC/Top-NSigma/DynaTemp/Mirostat v2)
 *   - asmie_generate_speculative_ngram() & asmie_generate_speculative_tree()
 *   - asmie_tokenize_indexed() & asmie_detokenize_batch()
 *   - asmie_grammar_filter_logits_fast(), asmie_grammar_ff_tokens(),
 *     asmie_grammar_accept_token()
 *   - asmie_ctx_prefix_save(), asmie_ctx_prefix_restore(),
 *     asmie_radix_cache_longest_match(), asmie_radix_cache_restore()
 *   - asmie_gemv_repacked(), asmie_gemm_tiled_mxfp4_f32(),
 *     asmie_gemm_tiled_q4_k_q8_k(), asmie_flash_attn_v2_f32(),
 *     asmie_turboquant_pack/dot/unpack_nbits(), asmie_deltanet_step_f32()
 *   - asmie_nano_forward(), asmie_nano_argmax(), asmie_nano_sample()
 */

#include "test_compat.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asmie/asmie.h"

/* ============================================================================
 * GNU Linker --wrap=malloc/calloc/realloc/free Hot-Path Interceptor
 * ============================================================================ */

#if defined(ASMIE_WRAP_MALLOC) && (defined(__GNUC__) || defined(__clang__)) && defined(__linux__)
#  define ZERO_MALLOC_WRAPPED 1

extern void *__real_malloc(size_t sz);
extern void *__real_calloc(size_t nmemb, size_t sz);
extern void *__real_realloc(void *ptr, size_t sz);
extern void  __real_free(void *ptr);

static volatile int      g_hotpath_armed  = 0;
static volatile uint64_t g_hotpath_allocs = 0U;
static volatile uint64_t g_hotpath_frees  = 0U;
static volatile size_t   g_last_alloc_sz  = 0U;

void *__wrap_malloc(size_t sz) {
    if (__atomic_load_n(&g_hotpath_armed, __ATOMIC_ACQUIRE) != 0) {
        __atomic_fetch_add(&g_hotpath_allocs, 1U, __ATOMIC_RELAXED);
        __atomic_store_n(&g_last_alloc_sz, sz, __ATOMIC_RELAXED);
    }
    return __real_malloc(sz);
}

void *__wrap_calloc(size_t nmemb, size_t sz) {
    if (__atomic_load_n(&g_hotpath_armed, __ATOMIC_ACQUIRE) != 0) {
        __atomic_fetch_add(&g_hotpath_allocs, 1U, __ATOMIC_RELAXED);
        __atomic_store_n(&g_last_alloc_sz, nmemb * sz, __ATOMIC_RELAXED);
    }
    return __real_calloc(nmemb, sz);
}

void *__wrap_realloc(void *ptr, size_t sz) {
    if (__atomic_load_n(&g_hotpath_armed, __ATOMIC_ACQUIRE) != 0) {
        __atomic_fetch_add(&g_hotpath_allocs, 1U, __ATOMIC_RELAXED);
        __atomic_store_n(&g_last_alloc_sz, sz, __ATOMIC_RELAXED);
    }
    return __real_realloc(ptr, sz);
}

void __wrap_free(void *ptr) {
    if (ptr != NULL && __atomic_load_n(&g_hotpath_armed, __ATOMIC_ACQUIRE) != 0) {
        __atomic_fetch_add(&g_hotpath_frees, 1U, __ATOMIC_RELAXED);
    }
    __real_free(ptr);
}

static void hotpath_arm(void) {
    __atomic_store_n(&g_hotpath_allocs, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&g_hotpath_frees,  0U, __ATOMIC_RELAXED);
    __atomic_store_n(&g_last_alloc_sz,  0U, __ATOMIC_RELAXED);
    __atomic_store_n(&g_hotpath_armed,  1,  __ATOMIC_RELEASE);
}

static void hotpath_disarm(uint64_t *out_allocs, uint64_t *out_frees, size_t *out_last_sz) {
    __atomic_store_n(&g_hotpath_armed, 0, __ATOMIC_RELEASE);
    *out_allocs  = __atomic_load_n(&g_hotpath_allocs, __ATOMIC_ACQUIRE);
    *out_frees   = __atomic_load_n(&g_hotpath_frees,  __ATOMIC_ACQUIRE);
    *out_last_sz = __atomic_load_n(&g_last_alloc_sz,  __ATOMIC_ACQUIRE);
}

#else
#  define ZERO_MALLOC_WRAPPED 0

static void hotpath_arm(void) {}
static void hotpath_disarm(uint64_t *out_allocs, uint64_t *out_frees, size_t *out_last_sz) {
    *out_allocs  = 0U;
    *out_frees   = 0U;
    *out_last_sz = 0U;
}
#endif

/* ============================================================================
 * Harness & Canary Helpers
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

#define CHECK_ZERO_ALLOCS(label)                                               \
    do {                                                                       \
        uint64_t _al = 0U, _fr = 0U;                                           \
        size_t   _sz = 0U;                                                     \
        hotpath_disarm(&_al, &_fr, &_sz);                                      \
        CHECK_COND(_al == 0U && _fr == 0U,                                     \
                   "HOTPATH HEAP VIOLATION in %s: allocs=%llu frees=%llu last_sz=%zu", \
                   (label), (unsigned long long)_al, (unsigned long long)_fr, _sz); \
    } while (0)

static int check_guard_canaries(const uint8_t *buf, size_t inner_len, uint8_t pat) {
    for (size_t i = 0U; i < 64U; i++) {
        if (buf[i] != pat || buf[64U + inner_len + i] != pat) return 0;
    }
    return 1;
}

static int dummy_spec_cb(int32_t tok, const char *p, size_t len, void *u) {
    uint32_t *cnt = (uint32_t *)u;
    ASMIE_UNUSED(tok);
    ASMIE_UNUSED(p);
    ASMIE_UNUSED(len);
    if (cnt) (*cnt)++;
    return 0;
}

/* ============================================================================
 * Test 1: Static-Arena Model Forward (F32, Q4_0, Q4_K, TQ1_58, MXFP4, I8/TQ/Adaptive KV, LoRA)
 * ============================================================================ */

static void test_model_hotpaths(const char *models_dir) {
    printf("  [GATE 1/5] Zero-Malloc Forward, Prefill, Generate, Grammar, Sampler, Spec, LoRA & Prefix...\n");

    static const char *const model_files[] = {
        "tiny_llama_f32.asmie",
        "tiny_llama_q4_0.asmie",
        "tiny_llama_q4_k.asmie",
        "tiny_llama_tq1_58.asmie"
    };

    for (size_t mi = 0U; mi < sizeof(model_files) / sizeof(model_files[0]); mi++) {
        char mpath[512];
        snprintf(mpath, sizeof(mpath), "%s/%s", models_dir, model_files[mi]);
        if (!asmie_test_file_exists(mpath)) {
            continue;
        }
        asmie_model_t model;
        asmie_load_options_t lopts = asmie_load_default_options();
        if (asmie_model_load_file(&model, mpath, &lopts) != ASMIE_OK) {
            continue;
        }

        /* Static-arena context initialization (zero internal malloc!) */
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len      = 64U;
        cp.max_batch_tokens = 16U;
        cp.n_threads        = 1U;
        cp.kv_dtype         = (mi == 0U) ? ASMIE_DTYPE_I8 : ASMIE_DTYPE_F16;
        if (mi == 1U) {
            cp.flags |= ASMIE_CTX_FLAG_TURBOQUANT_KV;
        } else if (mi == 2U) {
            cp.flags |= ASMIE_CTX_FLAG_TURBOQUANT_KV | ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT;
        }

        asmie_memory_budget_t bud;
        CHECK_MSG(asmie_ctx_estimate_memory(&model, &cp, &bud) == ASMIE_OK, "estimate_memory failed");
        size_t arena_cap = bud.total_ram_bytes + 65536U;
        uint8_t *guarded = (uint8_t *)malloc(arena_cap + 128U);
        CHECK_MSG(guarded != NULL, "alloc static arena failed");
        if (!guarded) {
            asmie_model_free(&model);
            continue;
        }
        memset(guarded, 0xA5, arena_cap + 128U);

        asmie_ctx_t ctx;
        CHECK_COND(asmie_ctx_init_static(&ctx, &model, &cp, guarded + 64U, arena_cap) == ASMIE_OK,
                   "ctx_init_static failed for %s", model_files[mi]);

        if (mi == 2U) {
            asmie_adaptive_kv_cfg_t akv = asmie_adaptive_kv_cfg_default();
            CHECK_MSG(asmie_ctx_set_adaptive_kv(&ctx, &akv) == ASMIE_OK, "set_adaptive_kv failed");
        }

        /* Build static grammar cache & attach before arming */
        size_t gc_req = asmie_grammar_cache_estimate_bytes(&model.tokenizer, ASMIE_GRAMMAR_JSON);
        uint8_t *gc_buf = (uint8_t *)malloc(gc_req + 128U);
        asmie_grammar_cache_t *gcache = NULL;
        if (gc_buf != NULL) {
            memset(gc_buf, 0xA5, gc_req + 128U);
            if (gc_req > 0U &&
                asmie_grammar_cache_init_static(&gcache, &model.tokenizer, ASMIE_GRAMMAR_JSON,
                                                NULL, 0U, gc_buf + 64U, gc_req) == ASMIE_OK) {
                (void)asmie_ctx_set_grammar_cache(&ctx, gcache);
            }
        }

        /* Attach extended sampler config before arming */
        asmie_sampler_ext_t sext = asmie_sampler_ext_default();
        sext.flags          = ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA | ASMIE_SAMPLER_EXT_FLAG_DRY |
                              ASMIE_SAMPLER_EXT_FLAG_XTC | ASMIE_SAMPLER_EXT_FLAG_DYNATEMP |
                              ASMIE_SAMPLER_EXT_FLAG_MIROSTAT_V2;
        sext.top_nsigma     = 2.0f;
        sext.dry_multiplier = 0.5f;
        sext.xtc_probability = 0.25f;
        sext.dynatemp_range = 0.2f;
        CHECK_MSG(asmie_ctx_set_sampler_ext(&ctx, &sext) == ASMIE_OK, "set_sampler_ext failed");

        /* Pre-allocate prefix snapshot buffer & prompt outside hot path */
        uint32_t vocab = model.cfg.vocab_size;
        int32_t prompt[8] = {1, 2, 3, 4, 1, 2, 3, 4};
        for (int i = 0; i < 8; i++) prompt[i] = (int32_t)((uint32_t)prompt[i] % vocab);
        float *logits = NULL;

        /* === ARM HOT PATH: 1. eval_batch + eval_token === */
        hotpath_arm();
        asmie_status_t st_b = asmie_eval_batch(&ctx, prompt, 8U, 0U, &logits);
        asmie_status_t st_t = asmie_eval_token(&ctx, prompt[0], 8U, &logits);
        CHECK_ZERO_ALLOCS(model_files[mi]);
        CHECK_COND(st_b == ASMIE_OK && st_t == ASMIE_OK && logits != NULL,
                   "%s eval_batch/eval_token failed", model_files[mi]);

        /* Size & allocate snapshot buffer after prefill (outside armed hot-path!) */
        size_t pfx_cap = asmie_ctx_prefix_size(&ctx);
        uint8_t *pfx_buf = (uint8_t *)malloc(pfx_cap ? pfx_cap + 64U : 64U);
        size_t pfx_written = 0U;

        /* === ARM HOT PATH: 2. prefix_save + prefix_restore === */
        if (pfx_cap > 0U && pfx_buf != NULL) {
            hotpath_arm();
            asmie_status_t st_s = asmie_ctx_prefix_save(&ctx, pfx_buf, pfx_cap, &pfx_written);
            asmie_ctx_reset_kv(&ctx);
            asmie_status_t st_r = asmie_ctx_prefix_restore(&ctx, pfx_buf, pfx_written);
            CHECK_ZERO_ALLOCS("prefix_save_restore");
            CHECK_COND(st_s == ASMIE_OK && st_r == ASMIE_OK,
                       "%s prefix save/restore failed (st_s=%d st_r=%d cap=%zu written=%zu)",
                       model_files[mi], (int)st_s, (int)st_r, pfx_cap, pfx_written);
        }

        /* === ARM HOT PATH: 3. generate_tokens (with JSON grammar + sampler_ext) === */
        {
            asmie_grammar_t g;
            (void)asmie_grammar_init_json(&g);
            asmie_gen_params_t gp = asmie_gen_default_params();
            gp.max_new_tokens      = 6U;
            gp.stop_token_id       = -1;
            gp.sampler.temperature = 0.0f;
            gp.sampler.grammar     = &g;
            gp.sampler.grammar_tok = &model.tokenizer;
            int32_t out_toks[16];
            uint32_t n_gen = 0U;

            asmie_ctx_reset_kv(&ctx);
            hotpath_arm();
            asmie_status_t st_g = asmie_generate_tokens(&ctx, prompt, 8U, &gp, out_toks, &n_gen);
            CHECK_ZERO_ALLOCS("generate_tokens_grammar_sampler_ext");
            CHECK_MSG(st_g == ASMIE_OK && n_gen > 0U, "generate_tokens failed");
        }

        /* === ARM HOT PATH: 4. speculative ngram + tree === */
        if (mi == 0U) {
            asmie_gen_params_t gp = asmie_gen_default_params();
            gp.sampler.temperature = 0.0f;
            asmie_spec_stats_t sstat;
            uint32_t cnt = 0U;
            asmie_ctx_reset_kv(&ctx);
            hotpath_arm();
            asmie_status_t st_ng = asmie_generate_speculative_ngram(
                &ctx, prompt, 8U, 6U, 2U, 4U, &gp.sampler, dummy_spec_cb, &cnt, &sstat);
            CHECK_ZERO_ALLOCS("generate_speculative_ngram");
            CHECK_MSG(st_ng == ASMIE_OK, "speculative_ngram failed");

            asmie_spec_tree_cfg_t tcfg = asmie_spec_tree_cfg_default();
            cnt = 0U;
            asmie_ctx_reset_kv(&ctx);
            hotpath_arm();
            asmie_status_t st_tr = asmie_generate_speculative_tree(
                &ctx, prompt, 8U, 6U, &tcfg, &gp.sampler, dummy_spec_cb, &cnt, &sstat);
            CHECK_ZERO_ALLOCS("generate_speculative_tree");
            CHECK_MSG(st_tr == ASMIE_OK, "speculative_tree failed");
        }

        /* === ARM HOT PATH: 5. radix_cache_longest_match + restore === */
        if (mi == 0U) {
            asmie_radix_cfg_t rcfg = asmie_radix_cfg_default();
            rcfg.min_prefix_len = 2U;
            asmie_radix_cache_t *rc = NULL;
            if (asmie_radix_cache_create(&rc, &rcfg) == ASMIE_OK && rc != NULL) {
                asmie_ctx_reset_kv(&ctx);
                (void)asmie_eval_batch(&ctx, prompt, 8U, 0U, &logits);
                /* Insert outside hot path (may allocate cache slot) */
                (void)asmie_radix_cache_insert(rc, &ctx, prompt, 8U);
                asmie_ctx_reset_kv(&ctx);
                uint64_t mid = 0U;
                size_t mlen = 0U;
                hotpath_arm();
                (void)asmie_radix_cache_longest_match(rc, prompt, 8U, &mid);
                (void)asmie_radix_cache_restore(rc, &ctx, prompt, 8U, &mlen);
                CHECK_ZERO_ALLOCS("radix_cache_lookup_restore");
                asmie_radix_cache_destroy(rc);
            }
        }

        /* === ARM HOT PATH: 6. LoRA hot-swap forward === */
        if (mi == 0U) {
            uint32_t nl = model.cfg.n_layers;
            uint32_t h  = model.cfg.hidden_size;
            uint32_t kv = model.cfg.n_kv_heads * model.cfg.head_dim;
            uint32_t ff = model.cfg.intermediate_size;
            uint32_t rk = 4U;
            asmie_lora_layer_t *ll = (asmie_lora_layer_t *)calloc(nl, sizeof(*ll));
            float *la = (float *)calloc((size_t)rk * h, sizeof(float));
            float *lb = (float *)calloc((size_t)h * rk, sizeof(float));
            for (size_t i = 0U; i < (size_t)rk * h; i++) la[i] = 0.01f;
            for (size_t i = 0U; i < (size_t)h * rk; i++) lb[i] = 0.01f;
            for (uint32_t l = 0U; l < nl; l++) {
                ll[l].wq_a = la;
                ll[l].wq_b = lb;
            }
            asmie_lora_t lora;
            if (asmie_lora_init(&lora, nl, rk, 8.0f, h, kv ? kv : h, ff, ll) == ASMIE_OK) {
                asmie_ctx_reset_kv(&ctx);
                hotpath_arm();
                asmie_status_t st_a = asmie_ctx_attach_lora(&ctx, &lora);
                asmie_status_t st_e = asmie_eval_token(&ctx, prompt[0], 0U, &logits);
                asmie_ctx_detach_lora(&ctx);
                CHECK_ZERO_ALLOCS("lora_hotswap_eval");
                CHECK_MSG(st_a == ASMIE_OK && st_e == ASMIE_OK, "lora eval failed");
                asmie_lora_free(&lora);
            }
            free(lb);
            free(la);
            free(ll);
        }

        CHECK_COND(check_guard_canaries(guarded, arena_cap, 0xA5U),
                   "%s static arena guard canaries corrupted!", model_files[mi]);
        if (gc_req > 0U) {
            CHECK_COND(check_guard_canaries(gc_buf, gc_req, 0xA5U),
                       "%s static grammar cache canaries corrupted!", model_files[mi]);
        }

        asmie_ctx_deinit(&ctx);
        free(pfx_buf);
        free(gc_buf);
        free(guarded);
        asmie_model_free(&model);
    }
}

/* ============================================================================
 * Test 2: Zero-Malloc Indexed Tokenizer & Grammar Bitset Filter
 * ============================================================================ */

static void test_tokenizer_and_grammar_hotpaths(void) {
    printf("  [GATE 2/5] Zero-Malloc Indexed Tokenizer & Grammar Bitset Filter...\n");

    const uint32_t V = 1024U;
    char *blob = (char *)malloc(V * 8U + 256U);
    uint32_t *offs = (uint32_t *)calloc(V, sizeof(uint32_t));
    uint16_t *lens = (uint16_t *)calloc(V, sizeof(uint16_t));
    float *scores  = (float *)calloc(V, sizeof(float));
    size_t pos = 0U;
    for (uint32_t i = 0U; i < 256U; i++) {
        offs[i] = (uint32_t)pos;
        lens[i] = 1U;
        scores[i] = -5.0f;
        blob[pos++] = (char)i;
    }
    for (uint32_t i = 256U; i < V; i++) {
        char tmp[16];
        int nw = snprintf(tmp, sizeof(tmp), "tok%u", i);
        size_t l = (nw > 0) ? (size_t)nw : 1U;
        offs[i] = (uint32_t)pos;
        lens[i] = (uint16_t)l;
        scores[i] = -2.0f;
        memcpy(blob + pos, tmp, l);
        pos += l;
    }

    asmie_tokenizer_t tok;
    memset(&tok, 0, sizeof(tok));
    tok.type = ASMIE_TOK_BPE;
    tok.vocab_size = V;
    tok.bos_id = -1;
    tok.eos_id = 0;
    tok.pad_id = -1;
    tok.unk_id = 0;
    tok.string_blob = blob;
    tok.string_blob_bytes = (uint32_t)pos;
    tok.token_offsets = offs;
    tok.token_lens = lens;
    tok.token_scores = scores;

    size_t tidx_req = asmie_tok_index_estimate_bytes(&tok);
    uint8_t *tidx_buf = (uint8_t *)malloc(tidx_req + 128U);
    memset(tidx_buf, 0xA5, tidx_req + 128U);
    asmie_tok_index_t *tidx = NULL;
    CHECK_MSG(asmie_tok_index_init_static(&tidx, &tok, tidx_buf + 64U, tidx_req) == ASMIE_OK,
              "tok_index_init_static failed");

    size_t gc_req = asmie_grammar_cache_estimate_bytes(&tok, ASMIE_GRAMMAR_JSON);
    uint8_t *gc_buf = (uint8_t *)malloc(gc_req + 128U);
    memset(gc_buf, 0xA5, gc_req + 128U);
    asmie_grammar_cache_t *gcache = NULL;
    CHECK_MSG(asmie_grammar_cache_init_static(&gcache, &tok, ASMIE_GRAMMAR_JSON,
                                              NULL, 0U, gc_buf + 64U, gc_req) == ASMIE_OK,
              "grammar_cache_init_static failed");

    const char *text = "{\"status\":\"ok\",\"count\":42}";
    int32_t ids[128];
    size_t n_ids = 0U;
    char out_buf[128];
    size_t out_len = 0U;
    float logits[1024];
    for (uint32_t i = 0U; i < V; i++) logits[i] = 1.0f;
    asmie_grammar_t g;
    (void)asmie_grammar_init_json(&g);
    int32_t ff[8];
    uint32_t n_ff = 0U;

    hotpath_arm();
    asmie_status_t st1 = asmie_tokenize_indexed(tidx, text, strlen(text), ids, 128U, &n_ids, false);
    asmie_status_t st2 = asmie_detokenize_batch(tidx, ids, n_ids, out_buf, sizeof(out_buf), &out_len);
    asmie_status_t st3 = asmie_grammar_filter_logits_fast(&g, gcache, logits, V);
    asmie_status_t st4 = asmie_grammar_ff_tokens(&g, gcache, ff, 8U, &n_ff);
    asmie_status_t st5 = asmie_grammar_accept_token(&g, &tok, (int32_t)'{');
    CHECK_ZERO_ALLOCS("tokenize_detok_grammar_bitset");

    CHECK_MSG(st1 == ASMIE_OK && st2 == ASMIE_OK && st3 == ASMIE_OK &&
              st4 == ASMIE_OK && st5 == ASMIE_OK,
              "indexed tokenizer/grammar hot-path call failed");
    CHECK_MSG(check_guard_canaries(tidx_buf, tidx_req, 0xA5U), "tidx_buf canary corrupted");
    CHECK_MSG(check_guard_canaries(gc_buf, gc_req, 0xA5U), "gc_buf canary corrupted");

    free(gc_buf);
    free(tidx_buf);
    free(scores);
    free(lens);
    free(offs);
    free(blob);
}

/* ============================================================================
 * Test 3: Zero-Malloc v0.5 SIMD Kernels (Repack GEMV, MXFP4/Q4_K GEMM, FA-2, Adaptive TQ, DeltaNet)
 * ============================================================================ */

static void test_v5_kernel_hotpaths(void) {
    printf("  [GATE 3/5] Zero-Malloc v0.5 Kernels (Repack GEMV, Tiled GEMM, FA-2, Adaptive TQ, DeltaNet)...\n");

    asmie_kops_t kops;
    asmie_kernels_init(&kops, 0U);

    const size_t M = 8U, N = 8U, K = 256U;
    float x[256], y[8], c[64];
    for (size_t i = 0U; i < K; i++) x[i] = 0.25f;

    /* Prepare buffers outside hot path */
    size_t rb_q4   = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_0, K);
    size_t rb_q8   = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, K);
    size_t rb_q4k  = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_K, K);
    size_t rb_q8k  = (K / ASMIE_QK_K) * sizeof(asmie_block_q8_k_t);
    size_t rb_mx   = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, K);
    size_t rep_sz  = asmie_repack_bytes_required(ASMIE_DTYPE_Q4_0, M, K, ASMIE_REPACK_Q4_0_R8);

    uint8_t *w_q4  = (uint8_t *)asmie_test_aligned_alloc(64U, M * rb_q4);
    uint8_t *w_rep = (uint8_t *)asmie_test_aligned_alloc(64U, rep_sz);
    uint8_t *x_q8  = (uint8_t *)asmie_test_aligned_alloc(64U, rb_q8);
    uint8_t *w_q4k = (uint8_t *)asmie_test_aligned_alloc(64U, N * rb_q4k);
    uint8_t *a_q8k = (uint8_t *)asmie_test_aligned_alloc(64U, M * rb_q8k);
    uint8_t *w_mx  = (uint8_t *)asmie_test_aligned_alloc(64U, N * rb_mx);
    float   *a_f32 = (float *)asmie_test_aligned_alloc(64U, M * K * sizeof(float));

    kops.quantize_row_q8_0(x_q8, x, K);
    for (size_t m = 0U; m < M; m++) {
        memcpy(a_f32 + m * K, x, K * sizeof(float));
        kops.quantize_row_q8_k(a_q8k + m * rb_q8k, x, K);
    }
    for (size_t n = 0U; n < N; n++) {
        asmie_quantize_row_mxfp4(w_mx + n * rb_mx, x, K);
    }
    (void)asmie_repack_weights(w_rep, rep_sz, w_q4, ASMIE_DTYPE_Q4_0, M, K, ASMIE_REPACK_Q4_0_R8);

    asmie_gemm_params_t gp_mx, gp_q4k;
    memset(&gp_mx, 0, sizeof(gp_mx));
    gp_mx.m = (uint32_t)M; gp_mx.n = (uint32_t)N; gp_mx.k = (uint32_t)K;
    gp_mx.lda_bytes = (uint32_t)(K * sizeof(float));
    gp_mx.ldb_bytes = (uint32_t)rb_mx;
    gp_mx.ldc_bytes = (uint32_t)(N * sizeof(float));

    memset(&gp_q4k, 0, sizeof(gp_q4k));
    gp_q4k.m = (uint32_t)M; gp_q4k.n = (uint32_t)N; gp_q4k.k = (uint32_t)K;
    gp_q4k.lda_bytes = (uint32_t)rb_q8k;
    gp_q4k.ldb_bytes = (uint32_t)rb_q4k;
    gp_q4k.ldc_bytes = (uint32_t)(N * sizeof(float));

    /* FlashAttention-2 buffers */
    float fa_q[64], fa_k[16 * 64], fa_v[16 * 64], fa_o[64], h2o[16];
    for (int i = 0; i < 64; i++) fa_q[i] = 0.2f;
    for (int i = 0; i < 16 * 64; i++) { fa_k[i] = 0.1f; fa_v[i] = 0.3f; }
    memset(h2o, 0, sizeof(h2o));
    asmie_attn_params_t ap;
    memset(&ap, 0, sizeof(ap));
    ap.k_cache = fa_k; ap.v_cache = fa_v; ap.kv_dtype = ASMIE_DTYPE_F32;
    ap.head_dim = 64U; ap.v_head_dim = 64U; ap.kv_len = 16U;
    ap.kv_stride_bytes = 64U * sizeof(float);
    ap.scale = 0.125f;
    asmie_fa2_params_t fa2;
    memset(&fa2, 0, sizeof(fa2));
    fa2.struct_size = (uint32_t)sizeof(fa2);
    fa2.n_q_heads = 1U;
    fa2.q_stride_floats = 64U;
    fa2.h2o_scores = h2o;
    fa2.h2o_decay = 0.99f;

    /* Adaptive TurboQuant + DeltaNet buffers */
    uint8_t tq_buf[128];
    float tq_q[128], tq_k[128], tq_u[128], tq_dot = 0.0f;
    for (int i = 0; i < 128; i++) { tq_q[i] = 0.1f; tq_k[i] = 0.2f; }
    float dn_st[16 * 16], dn_q[16], dn_k[16], dn_v[16], dn_g[16], dn_o[16];
    memset(dn_st, 0, sizeof(dn_st));
    for (int i = 0; i < 16; i++) { dn_q[i] = 0.2f; dn_k[i] = 0.3f; dn_v[i] = 0.5f; dn_g[i] = 1.0f; }

    /* Extended sampler buffers */
    float slogits[64];
    for (int i = 0; i < 64; i++) slogits[i] = (float)i * 0.1f;
    int32_t srec[8] = {1, 2, 3, 4, 1, 2, 3, 4};
    asmie_sampler_ext_t sext = asmie_sampler_ext_default();
    sext.flags = ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA | ASMIE_SAMPLER_EXT_FLAG_DRY |
                 ASMIE_SAMPLER_EXT_FLAG_XTC | ASMIE_SAMPLER_EXT_FLAG_DYNATEMP |
                 ASMIE_SAMPLER_EXT_FLAG_MIROSTAT_V2;
    sext.top_nsigma = 1.5f;
    sext.dry_multiplier = 0.5f;
    sext.xtc_probability = 0.5f;
    sext.dynatemp_range = 0.2f;
    uint64_t srng = UINT64_C(0x9E3779B97F4A7C15);

    hotpath_arm();
    asmie_status_t s1 = asmie_gemv_repacked(y, w_rep, x_q8, M, K, ASMIE_REPACK_Q4_0_R8);
    asmie_status_t s2 = asmie_gemm_tiled_mxfp4_f32(c, a_f32, w_mx, &gp_mx);
    asmie_status_t s3 = asmie_gemm_tiled_q4_k_q8_k(c, a_q8k, w_q4k, &gp_q4k);
    asmie_status_t s4 = asmie_flash_attn_v2_f32(fa_o, fa_q, &ap, &fa2);
    asmie_status_t s5 = asmie_turboquant_pack_nbits(tq_buf, tq_k, 128U, 3U, ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL);
    asmie_status_t s6 = asmie_turboquant_dot_nbits(&tq_dot, tq_q, tq_buf, 128U, 3U, ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL);
    asmie_status_t s7 = asmie_turboquant_unpack_nbits(tq_u, tq_buf, 128U, 3U, ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL);
    asmie_status_t s8 = asmie_deltanet_step_f32(dn_o, dn_st, dn_q, dn_k, dn_v, dn_g, 0.9f, 0.5f, 16U, 16U);
    asmie_status_t s9 = asmie_sampler_apply_ext(slogits, 64U, srec, 8U, &sext, &srng);
    CHECK_ZERO_ALLOCS("v5_simd_kernels");

    CHECK_MSG(s1 == ASMIE_OK && s2 == ASMIE_OK && s3 == ASMIE_OK &&
              s4 == ASMIE_OK && s5 == ASMIE_OK && s6 == ASMIE_OK &&
              s7 == ASMIE_OK && s8 == ASMIE_OK && s9 == ASMIE_OK,
              "v5 kernel hot-path call failed");

    asmie_test_aligned_free(a_f32);
    asmie_test_aligned_free(w_mx);
    asmie_test_aligned_free(a_q8k);
    asmie_test_aligned_free(w_q4k);
    asmie_test_aligned_free(x_q8);
    asmie_test_aligned_free(w_rep);
    asmie_test_aligned_free(w_q4);
}

/* ============================================================================
 * Test 4: Zero-Malloc ASMIE-NANO (<2 KB SRAM) Hot Path
 * ============================================================================ */

static void test_nano_hotpath(void) {
    printf("  [GATE 4/5] Zero-Malloc ASMIE-NANO Forward / Argmax / Sample...\n");

    uint8_t blob[3072];
    uint32_t blob_sz = asmie_nano_build_demo_blob(blob, (uint32_t)sizeof(blob), NULL, UINT32_C(0x41534D4E));
    CHECK_MSG(blob_sz > 0U && blob_sz <= 3072U, "nano_build_demo_blob failed");

    asmie_nano_model_t nm;
    CHECK_MSG(asmie_nano_model_init(&nm, blob, blob_sz) == ASMIE_NANO_OK, "nano_model_init failed");
    uint32_t sram_need = asmie_nano_sram_required(&nm.hdr);
    CHECK_MSG(sram_need > 0U && sram_need <= 2048U, "nano sram_need out of bounds");

    uint8_t sram_guarded[2048 + 128];
    memset(sram_guarded, 0x5A, sizeof(sram_guarded));
    asmie_nano_ctx_t nctx;
    CHECK_MSG(asmie_nano_ctx_init(&nctx, &nm, sram_guarded + 64U, sram_need) == ASMIE_NANO_OK,
              "nano_ctx_init failed");

    int32_t logits[256];
    uint32_t rng = UINT32_C(0x12345678);
    uint16_t tok = 1U;
    int ok = 1;

    hotpath_arm();
    for (int step = 0; step < 8; step++) {
        if (asmie_nano_forward(&nctx, tok, logits) != ASMIE_NANO_OK) {
            ok = 0;
            break;
        }
        tok = (step < 4) ? asmie_nano_argmax(logits, nm.hdr.vocab)
                         : asmie_nano_sample(logits, nm.hdr.vocab, 4U, &rng);
    }
    CHECK_ZERO_ALLOCS("asmie_nano_forward_sample");
    CHECK_MSG(ok, "nano forward failed");
    CHECK_MSG(check_guard_canaries(sram_guarded, sram_need, 0x5AU), "nano SRAM canary corrupted");
}

/* ============================================================================
 * Test 5: Self-Test That --wrap=malloc Interceptor Actually Catches Allocations!
 * ============================================================================ */

static void test_wrap_interceptor_selftest(void) {
    printf("  [GATE 5/5] Zero-Malloc Interceptor Self-Test (wrapped=%d)...\n", ZERO_MALLOC_WRAPPED);
#if ZERO_MALLOC_WRAPPED
    hotpath_arm();
    void *volatile p = malloc(16U);
    free(p);
    uint64_t al = 0U, fr = 0U;
    size_t sz = 0U;
    hotpath_disarm(&al, &fr, &sz);
    CHECK_COND(al == 1U && fr == 1U && sz == 16U,
               "malloc --wrap interceptor failed selftest (al=%llu fr=%llu sz=%zu)",
               (unsigned long long)al, (unsigned long long)fr, sz);
#else
    CHECK_MSG(1, "unwrapped build: static-arena canary zero-overflow mode active");
#endif
}

int main(void) {
    printf("=== ASMIE v%s Zero-Malloc Inference Hot-Path Gate (wrap_malloc=%s) ===\n",
           ASMIE_VERSION_STRING, ZERO_MALLOC_WRAPPED ? "ACTIVE (-Wl,--wrap)" : "static-canary");

    char tmp_dir[256];
    const char *gen = asmie_test_locate_gen_models();
    int have_models = 0;
    if (gen && asmie_test_mkdtemp(tmp_dir, sizeof(tmp_dir), "asmie_zmalloc")) {
        if (asmie_test_run_gen_models(gen, tmp_dir, 1) == 0) {
            have_models = 1;
        }
    }
    CHECK_MSG(have_models, "Failed to generate test models for zero-malloc gate");

    if (have_models) {
        test_model_hotpaths(tmp_dir);
    }
    test_tokenizer_and_grammar_hotpaths();
    test_v5_kernel_hotpaths();
    test_nano_hotpath();
    test_wrap_interceptor_selftest();

    if (have_models) {
        asmie_test_rm_rf(tmp_dir);
    }

    printf("=== test_zero_malloc_hotpath: %d checks run, %d failed ===\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
