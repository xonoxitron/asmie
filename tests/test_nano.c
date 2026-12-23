/*
 * ASMIE - Assembly Inference Engine
 * tests/test_nano.c - ASMIE-NANO (<2 KB SRAM / <3 KB Flash Zero-Float Engine)
 *                     & v0.3.0 Embedding Extraction Verification Suite
 *
 * Strictly ISO C99, Win32/macOS/Linux portable via tests/test_compat.h.
 * Verifies:
 *   1. Frozen 32B ASMN header ABI, row byte helpers, and backend label
 *   2. Canonical <2 KB SRAM / <3 KB Flash demo blob synthesis, size query & budget caps
 *   3. Deterministic TQ2 multi-step forward across ctx_len wraparound, reset & zeroize
 *   4. Deterministic zero-float integer top-K sampler & edge-case safety
 *   5. Custom TQ2 & Q4 configs (tied/untied lm_head, GQA n_kv_heads < n_heads)
 *   6. Adversarial malformed, truncated, OOB-token, and CRC32-tampered ASMN blobs
 *   7. v0.3.0 asmie_ctx_get_embedding() L2-normalization, determinism, reset & zeroize
 */

#include "test_compat.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "asmie/asmie.h"
#include "asmie/asmie_nano.h"

/* ============================================================================
 * Harness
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

static void wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static void wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

/* ============================================================================
 * PART 1: ABI Contracts & Row Size Helpers
 * ============================================================================ */

static void test_nano_abi_and_helpers(void) {
    printf("  [NANO 1/7] Frozen ASMN header ABI, row_bytes & backend name...\n");

    CHECK_COND(sizeof(asmie_nano_hdr_t) == 32U,
               "expected sizeof(asmie_nano_hdr_t)==32, got %zu", sizeof(asmie_nano_hdr_t));
    CHECK_MSG(asmie_nano_row_bytes(16U, ASMIE_NANO_FMT_TQ2) == 4U, "TQ2 row_bytes(16) != 4");
    CHECK_MSG(asmie_nano_row_bytes(17U, ASMIE_NANO_FMT_TQ2) == 5U, "TQ2 row_bytes(17) != 5");
    CHECK_MSG(asmie_nano_row_bytes(16U, ASMIE_NANO_FMT_Q4) == 8U,  "Q4 row_bytes(16) != 8");
    CHECK_MSG(asmie_nano_row_bytes(17U, ASMIE_NANO_FMT_Q4) == 9U,  "Q4 row_bytes(17) != 9");
    CHECK_MSG(asmie_nano_row_bytes(16U, 0U) == 0U, "invalid fmt 0 must yield 0");
    CHECK_MSG(asmie_nano_row_bytes(16U, 99U) == 0U, "invalid fmt 99 must yield 0");

    const char *bn = asmie_nano_backend_name();
    CHECK_MSG(bn != NULL && bn[0] != '\0', "asmie_nano_backend_name() returned empty/NULL");
    printf("    Active nano backend: %s\n", bn ? bn : "(null)");
}

/* ============================================================================
 * PART 2: Canonical <2 KB SRAM / <3 KB Flash Demo Model & Hard Budget Caps
 * ============================================================================ */

static void test_nano_canonical_demo_budget(void) {
    printf("  [NANO 2/7] Canonical <2 KB SRAM / <3 KB Flash demo & hard caps...\n");

    uint32_t need_flash = asmie_nano_build_demo_blob(NULL, 0U, NULL, UINT32_C(0x13572468));
    CHECK_COND(need_flash > 32U && need_flash < 3072U,
               "canonical demo Flash %u B must be in (32, 3072)", need_flash);

    /* Undersized output buffer MUST fail cleanly with 0 */
    uint8_t tiny[64];
    CHECK_MSG(asmie_nano_build_demo_blob(tiny, sizeof(tiny), NULL, UINT32_C(0x13572468)) == 0U,
              "undersized blob buffer must return 0");

    uint8_t *blob = (uint8_t *)malloc(need_flash);
    CHECK_MSG(blob != NULL, "malloc canonical demo blob failed");
    if (!blob) return;

    uint32_t written = asmie_nano_build_demo_blob(blob, need_flash, NULL, UINT32_C(0x13572468));
    CHECK_COND(written == need_flash, "written %u != queried %u", written, need_flash);

    asmie_nano_model_t model;
    memset(&model, 0, sizeof(model));
    int rc = asmie_nano_model_init(&model, blob, written);
    CHECK_COND(rc == ASMIE_NANO_OK, "model_init failed: %d", rc);
    CHECK_MSG(model.hdr.magic == ASMIE_NANO_MAGIC, "bad decoded magic");
    CHECK_MSG(model.hdr.version == ASMIE_NANO_VERSION, "bad decoded version");
    CHECK_MSG(model.hdr.weight_fmt == ASMIE_NANO_FMT_TQ2, "canonical demo must use TQ2");
    CHECK_MSG((model.hdr.flags & ASMIE_NANO_FLAG_TIE_EMB) != 0U, "canonical demo must tie emb");
    CHECK_MSG((model.hdr.flags & ASMIE_NANO_FLAG_HAS_CRC32) != 0U, "canonical demo must carry CRC32");

    uint32_t need_sram = asmie_nano_sram_required(&model.hdr);
    CHECK_COND(need_sram > 0U && need_sram < 2048U,
               "canonical demo SRAM %u B must be strictly < 2048 B", need_sram);
    printf("    Canonical ASMN demo: Flash=%u B (<3 KB), SRAM=%u B (<2 KB)\n",
           written, need_sram);

    /* Hard static 2048 B SRAM cap + undersized SRAM rejection */
    static uint8_t s_sram[2048];
    asmie_nano_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    CHECK_MSG(asmie_nano_ctx_init(&ctx, &model, s_sram, need_sram - 1U) == ASMIE_NANO_ERR_OOM,
              "ctx_init with need_sram-1 must return ASMIE_NANO_ERR_OOM");
    CHECK_MSG(asmie_nano_ctx_init(&ctx, &model, s_sram, need_sram) == ASMIE_NANO_OK,
              "ctx_init with exact need_sram failed");
    CHECK_MSG(ctx.x != NULL && ctx.kv_k != NULL && ctx.kv_v != NULL && ctx.scratch32 != NULL,
              "ctx_init left internal SRAM slice pointers NULL");
    CHECK_MSG(((uintptr_t)ctx.scratch32 & 3U) == 0U,
              "ctx.scratch32 must be 4-byte aligned");

    free(blob);
}

/* ============================================================================
 * PART 3: Multi-Step Forward, Wraparound, Determinism, Reset & Zeroization
 * ============================================================================ */

static void test_nano_forward_reset_zeroize(void) {
    printf("  [NANO 3/7] Multi-step TQ2 forward, KV wraparound, determinism, reset & zeroize...\n");

    uint32_t sz = asmie_nano_build_demo_blob(NULL, 0U, NULL, UINT32_C(0xCAFEBABE));
    uint8_t *blob = (uint8_t *)malloc(sz);
    CHECK_MSG(blob != NULL && asmie_nano_build_demo_blob(blob, sz, NULL, UINT32_C(0xCAFEBABE)) == sz,
              "failed building canonical demo blob");
    if (!blob) return;

    asmie_nano_model_t model;
    memset(&model, 0, sizeof(model));
    CHECK_MSG(asmie_nano_model_init(&model, blob, sz) == ASMIE_NANO_OK, "model_init failed");

    uint32_t sram_req = asmie_nano_sram_required(&model.hdr);
    uint8_t *sram_a = (uint8_t *)malloc(sram_req);
    uint8_t *sram_b = (uint8_t *)malloc(sram_req);
    CHECK_MSG(sram_a != NULL && sram_b != NULL, "malloc SRAM failed");
    if (!sram_a || !sram_b) { free(sram_a); free(sram_b); free(blob); return; }

    /* Fill SRAM with non-zero canary pattern to prove init/zeroize never relies on calloc */
    memset(sram_a, 0xA5, sram_req);
    memset(sram_b, 0x5A, sram_req);

    asmie_nano_ctx_t ctx_a, ctx_b;
    memset(&ctx_a, 0, sizeof(ctx_a));
    memset(&ctx_b, 0, sizeof(ctx_b));
    CHECK_MSG(asmie_nano_ctx_init(&ctx_a, &model, sram_a, sram_req) == ASMIE_NANO_OK, "ctx_a init");
    CHECK_MSG(asmie_nano_ctx_init(&ctx_b, &model, sram_b, sram_req) == ASMIE_NANO_OK, "ctx_b init");

    uint16_t V = model.hdr.vocab;
    int32_t *logits_a = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    int32_t *logits_r = (int32_t *)malloc((size_t)V * sizeof(int32_t));
    CHECK_MSG(logits_a != NULL && logits_r != NULL, "malloc logits failed");
    if (!logits_a || !logits_r) {
        free(logits_a); free(logits_r); free(sram_a); free(sram_b); free(blob);
        return;
    }

    /* Run 24 steps (> ctx_len=16 -> verifies ring wraparound!), comparing explicit out vs NULL out */
    uint16_t tok_a = 1U, tok_b = 1U;
    uint16_t hist[24];
    int all_match = 1;
    int argmax_ok = 1;

    for (uint32_t step = 0U; step < 24U; step++) {
        int r1 = asmie_nano_forward(&ctx_a, tok_a, logits_a);
        int r2 = asmie_nano_forward(&ctx_b, tok_b, NULL); /* writes directly into ctx_b.scratch32 */
        if (r1 != ASMIE_NANO_OK || r2 != ASMIE_NANO_OK) {
            all_match = 0;
            break;
        }
        if (memcmp(logits_a, ctx_b.scratch32, (size_t)V * sizeof(int32_t)) != 0) {
            all_match = 0;
        }
        uint16_t next_a = asmie_nano_argmax(logits_a, V);
        uint16_t next_b = asmie_nano_argmax(ctx_b.scratch32, V);
        /* Verify argmax matches manual linear scan */
        uint16_t manual_best = 0U;
        for (uint16_t v = 1U; v < V; v++) {
            if (logits_a[v] > logits_a[manual_best]) manual_best = v;
        }
        if (next_a != manual_best || next_a != next_b) {
            argmax_ok = 0;
        }
        hist[step] = next_a;
        tok_a = next_a;
        tok_b = next_b;
    }
    CHECK_MSG(all_match, "ctx_a (logits_out) vs ctx_b (scratch32) diverged across 24 steps");
    CHECK_MSG(argmax_ok, "asmie_nano_argmax mismatch vs manual scan");
    CHECK_COND(ctx_a.tokens_done == 24U && ctx_a.gemv_calls > 0U,
               "unexpected counters: tokens_done=%u gemv_calls=%u",
               ctx_a.tokens_done, ctx_a.gemv_calls);

    /* Reset ctx_a and assert 100% bit-identical replay of all 24 tokens */
    ctx_a.flags |= ASMIE_NANO_CTX_FLAG_ZEROIZE_ON_RESET;
    asmie_nano_ctx_reset(&ctx_a);
    CHECK_MSG(ctx_a.cur_pos == 0U && ctx_a.tokens_done == 0U && ctx_a.gemv_calls == 0U,
              "ctx_reset did not clear counters");
    {
        uint16_t tok = 1U;
        int replay_ok = 1;
        for (uint32_t step = 0U; step < 24U; step++) {
            if (asmie_nano_forward(&ctx_a, tok, logits_r) != ASMIE_NANO_OK) {
                replay_ok = 0;
                break;
            }
            tok = asmie_nano_argmax(logits_r, V);
            if (tok != hist[step]) replay_ok = 0;
        }
        CHECK_MSG(replay_ok, "replay after asmie_nano_ctx_reset diverged");
    }

    /* Zeroization check: every byte of caller's SRAM MUST be scrubbed to 0x00 */
    asmie_nano_ctx_zeroize(&ctx_a);
    {
        const volatile uint8_t *vp = (const volatile uint8_t *)sram_a;
        size_t dirty = 0U;
        for (uint32_t i = 0U; i < sram_req; i++) {
            if (vp[i] != 0U) dirty++;
        }
        CHECK_COND(dirty == 0U, "asmie_nano_ctx_zeroize left %zu non-zero bytes in SRAM", dirty);
    }

    free(logits_a);
    free(logits_r);
    free(sram_a);
    free(sram_b);
    free(blob);
}

/* ============================================================================
 * PART 4: Deterministic Integer Top-K Sampler & Overflow Safety
 * ============================================================================ */

static void test_nano_sampler(void) {
    printf("  [NANO 4/7] Deterministic integer top-K sampler & edge-case safety...\n");

    int32_t logits[32];
    for (int i = 0; i < 32; i++) logits[i] = -500 + i * 10;
    /* Place clear top-4 peaks at indices 3, 11, 19, 27 */
    logits[3]  = 1200;
    logits[11] = 1500;
    logits[19] = 1800; /* argmax */
    logits[27] = 1100;

    /* top_k == 1 MUST match argmax identically */
    uint32_t rng1 = UINT32_C(0x12345678);
    for (int i = 0; i < 16; i++) {
        CHECK_MSG(asmie_nano_sample(logits, 32U, 1U, &rng1) == 19U,
                  "top_k=1 must always return argmax (19)");
    }

    /* top_k == 4 MUST only emit indices in {3, 11, 19, 27} and be deterministic */
    uint32_t s1 = UINT32_C(0x9E3779B9);
    uint32_t s2 = UINT32_C(0x9E3779B9);
    int in_top4 = 1;
    int determ  = 1;
    for (int i = 0; i < 64; i++) {
        uint16_t a = asmie_nano_sample(logits, 32U, 4U, &s1);
        uint16_t b = asmie_nano_sample(logits, 32U, 4U, &s2);
        if (a != b) determ = 0;
        if (a != 3U && a != 11U && a != 19U && a != 27U) in_top4 = 0;
    }
    CHECK_MSG(in_top4, "top_k=4 sampled an index outside the top-4 peaks");
    CHECK_MSG(determ, "asmie_nano_sample not deterministic for identical seed");

    /* Extreme INT32_MIN / INT32_MAX / all-equal / edge args (0 UB under UBSan!) */
    {
        int32_t ext[4] = {INT32_MIN, INT32_MAX, INT32_MIN + 1, 0};
        uint32_t rng = 0U; /* seed 0 edge case */
        uint16_t pick = asmie_nano_sample(ext, 4U, 2U, &rng);
        CHECK_COND(pick == 1U || pick == 3U, "extreme INT32 top_k=2 picked %u", pick);

        int32_t eq[4] = {-42, -42, -42, -42};
        pick = asmie_nano_sample(eq, 4U, 4U, &rng);
        CHECK_COND(pick < 4U, "all-equal logits picked OOB %u", pick);

        CHECK_MSG(asmie_nano_argmax(NULL, 4U) == 0U, "argmax(NULL) must return 0");
        CHECK_MSG(asmie_nano_argmax(eq, 0U) == 0U, "argmax(vocab=0) must return 0");
        CHECK_MSG(asmie_nano_sample(NULL, 4U, 2U, &rng) == 0U, "sample(NULL) must return 0");
        CHECK_MSG(asmie_nano_sample(eq, 0U, 2U, &rng) == 0U, "sample(vocab=0) must return 0");
    }
}

/* ============================================================================
 * PART 5: Custom TQ2 & Q4 Formats, Untied lm_head & GQA (n_kv_heads < n_heads)
 * ============================================================================ */

static void test_nano_formats_and_gqa(void) {
    printf("  [NANO 5/7] Custom TQ2 & Q4 configs (tied/untied lm_head, GQA)...\n");

    struct {
        const char *label;
        uint8_t     fmt;
        uint16_t    flags;
        uint16_t    dim;
        uint16_t    hidden;
        uint16_t    vocab;
        uint16_t    ctx_len;
        uint8_t     n_layers;
        uint8_t     n_heads;
        uint8_t     n_kv_heads;
    } cfgs[] = {
        {"TQ2_untied_GQA", ASMIE_NANO_FMT_TQ2, ASMIE_NANO_FLAG_HAS_CRC32,
         16U, 32U, 32U, 8U, 2U, 4U, 2U},
        {"Q4_tied_GQA",    ASMIE_NANO_FMT_Q4,  ASMIE_NANO_FLAG_TIE_EMB | ASMIE_NANO_FLAG_HAS_CRC32,
         16U, 24U, 32U, 12U, 2U, 4U, 2U},
        {"Q4_untied_MQA",  ASMIE_NANO_FMT_Q4,  ASMIE_NANO_FLAG_HAS_CRC32,
         12U, 24U, 24U, 8U, 1U, 3U, 1U},
    };

    for (size_t ci = 0U; ci < sizeof(cfgs) / sizeof(cfgs[0]); ci++) {
        asmie_nano_hdr_t h;
        memset(&h, 0, sizeof(h));
        h.magic      = ASMIE_NANO_MAGIC;
        h.version    = ASMIE_NANO_VERSION;
        h.flags      = cfgs[ci].flags;
        h.dim        = cfgs[ci].dim;
        h.hidden     = cfgs[ci].hidden;
        h.vocab      = cfgs[ci].vocab;
        h.ctx_len    = cfgs[ci].ctx_len;
        h.n_layers   = cfgs[ci].n_layers;
        h.n_heads    = cfgs[ci].n_heads;
        h.n_kv_heads = cfgs[ci].n_kv_heads;
        h.weight_fmt = cfgs[ci].fmt;

        uint32_t sz = asmie_nano_build_demo_blob(NULL, 0U, &h, (uint32_t)(100U + ci));
        CHECK_COND(sz > 32U, "[%s] size query failed", cfgs[ci].label);
        uint8_t *blob = (uint8_t *)malloc(sz);
        CHECK_COND(blob != NULL && asmie_nano_build_demo_blob(blob, sz, &h, (uint32_t)(100U + ci)) == sz,
                   "[%s] build_demo_blob failed", cfgs[ci].label);
        if (!blob) continue;

        asmie_nano_model_t m;
        memset(&m, 0, sizeof(m));
        CHECK_COND(asmie_nano_model_init(&m, blob, sz) == ASMIE_NANO_OK,
                   "[%s] model_init failed", cfgs[ci].label);

        uint32_t sreq = asmie_nano_sram_required(&m.hdr);
        uint8_t *sram = (uint8_t *)malloc(sreq);
        asmie_nano_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        CHECK_COND(sram != NULL && asmie_nano_ctx_init(&ctx, &m, sram, sreq) == ASMIE_NANO_OK,
                   "[%s] ctx_init failed", cfgs[ci].label);

        /* Run ctx_len + 4 steps to test wraparound on every config */
        int32_t *logits = (int32_t *)malloc((size_t)cfgs[ci].vocab * sizeof(int32_t));
        uint16_t tok = 0U;
        int ok = 1;
        for (uint32_t s = 0U; s < (uint32_t)cfgs[ci].ctx_len + 4U; s++) {
            if (asmie_nano_forward(&ctx, tok, logits) != ASMIE_NANO_OK) { ok = 0; break; }
            tok = asmie_nano_argmax(logits, cfgs[ci].vocab);
            if (tok >= cfgs[ci].vocab) ok = 0;
        }
        CHECK_COND(ok, "[%s] multi-step forward failed", cfgs[ci].label);

        free(logits);
        free(sram);
        free(blob);
    }
}

/* ============================================================================
 * PART 6: Adversarial Malformed, Truncated, Tampered & OOB-Token Security
 * ============================================================================ */

static void test_nano_adversarial_security(void) {
    printf("  [NANO 6/7] Adversarial malformed, truncated, OOB-token & CRC32 tamper checks...\n");

    asmie_nano_model_t m;
    asmie_nano_ctx_t   ctx;
    memset(&m, 0, sizeof(m));
    memset(&ctx, 0, sizeof(ctx));

    /* NULL argument guards */
    CHECK_MSG(asmie_nano_sram_required(NULL) == 0U, "sram_required(NULL) must return 0");
    CHECK_MSG(asmie_nano_model_init(NULL, NULL, 0U) < 0, "model_init(NULL) must fail");
    CHECK_MSG(asmie_nano_ctx_init(NULL, NULL, NULL, 0U) < 0, "ctx_init(NULL) must fail");
    CHECK_MSG(asmie_nano_forward(NULL, 0U, NULL) < 0, "forward(NULL) must fail");
    asmie_nano_ctx_reset(NULL);
    asmie_nano_ctx_zeroize(NULL);
    g_run += 2;

    uint32_t sz = asmie_nano_build_demo_blob(NULL, 0U, NULL, UINT32_C(0x55AA33CC));
    uint8_t *good = (uint8_t *)malloc(sz);
    CHECK_MSG(good != NULL && asmie_nano_build_demo_blob(good, sz, NULL, UINT32_C(0x55AA33CC)) == sz,
              "failed building baseline blob");
    if (!good) return;

    /* Exact-length truncations (ASan catches any 1-byte over-read!) */
    static const uint32_t cuts[5] = {0U, 1U, 31U, 32U, 64U};
    for (size_t i = 0U; i < 5U; i++) {
        uint32_t clen = (cuts[i] < sz) ? cuts[i] : (sz - 1U);
        uint8_t *t = (clen > 0U) ? (uint8_t *)malloc(clen) : NULL;
        if (t && clen > 0U) memcpy(t, good, clen);
        memset(&m, 0, sizeof(m));
        CHECK_COND(asmie_nano_model_init(&m, t ? t : good, clen) != ASMIE_NANO_OK,
                   "truncated blob (%u B) unexpectedly accepted", clen);
        free(t);
    }
    /* Truncate by exactly 1 byte */
    {
        uint8_t *t = (uint8_t *)malloc(sz - 1U);
        memcpy(t, good, sz - 1U);
        memset(&m, 0, sizeof(m));
        CHECK_MSG(asmie_nano_model_init(&m, t, sz - 1U) != ASMIE_NANO_OK,
                  "sz-1 truncated blob unexpectedly accepted");
        free(t);
    }

    uint8_t *mut = (uint8_t *)malloc(sz);
    CHECK_MSG(mut != NULL, "malloc mut failed");
    if (!mut) { free(good); return; }

    /* 1-bit payload tamper -> MUST return ASMIE_NANO_ERR_CORRUPT */
    memcpy(mut, good, sz);
    mut[sz - 1U] ^= 0x01U;
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) == ASMIE_NANO_ERR_CORRUPT,
              "1-bit payload tamper must return ASMIE_NANO_ERR_CORRUPT");

    /* 1-bit CRC32 tamper -> MUST return ASMIE_NANO_ERR_CORRUPT */
    memcpy(mut, good, sz);
    mut[28] ^= 0x80U;
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) == ASMIE_NANO_ERR_CORRUPT,
              "1-bit CRC32 tamper must return ASMIE_NANO_ERR_CORRUPT");

    /* Bad magic, bad version, non-zero reserved, bad weight_fmt, invalid dims/heads */
    memcpy(mut, good, sz); wr_u32_le(mut + 0, UINT32_C(0xDEADBEEF));
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) != ASMIE_NANO_OK, "bad magic accepted");

    memcpy(mut, good, sz); wr_u16_le(mut + 4, 99U);
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) != ASMIE_NANO_OK, "bad version accepted");

    memcpy(mut, good, sz); wr_u16_le(mut + 8, 5U); /* dim not multiple of 4 */
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) != ASMIE_NANO_OK, "non-mult4 dim=5 accepted");

    memcpy(mut, good, sz); wr_u16_le(mut + 12, 1U); /* vocab < 2 */
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) != ASMIE_NANO_OK, "vocab=1 accepted");

    memcpy(mut, good, sz); mut[16] = 0U; /* n_layers == 0 */
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) != ASMIE_NANO_OK, "n_layers=0 accepted");

    memcpy(mut, good, sz); mut[17] = 3U; /* n_heads=3 does not divide dim=16 */
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) != ASMIE_NANO_OK, "indivisible n_heads accepted");

    memcpy(mut, good, sz); mut[18] = 3U; /* n_kv_heads=3 does not divide n_heads=2 */
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) != ASMIE_NANO_OK, "bad n_kv_heads accepted");

    memcpy(mut, good, sz); mut[19] = 7U; /* invalid weight_fmt */
    CHECK_MSG(asmie_nano_model_init(&m, mut, sz) != ASMIE_NANO_OK, "bad weight_fmt accepted");

    /* OOB token_id in asmie_nano_forward() MUST fail closed */
    CHECK_MSG(asmie_nano_model_init(&m, good, sz) == ASMIE_NANO_OK, "clean reload failed");
    uint32_t sreq = asmie_nano_sram_required(&m.hdr);
    uint8_t *sram = (uint8_t *)malloc(sreq);
    CHECK_MSG(sram != NULL && asmie_nano_ctx_init(&ctx, &m, sram, sreq) == ASMIE_NANO_OK, "ctx init");
    if (sram) {
        CHECK_MSG(asmie_nano_forward(&ctx, m.hdr.vocab, NULL) < 0,
                  "forward(token_id == vocab) must fail closed");
        CHECK_MSG(asmie_nano_forward(&ctx, UINT16_C(0xFFFF), NULL) < 0,
                  "forward(token_id == 0xFFFF) must fail closed");
        free(sram);
    }

    free(mut);
    free(good);
}

/* ============================================================================
 * PART 7: v0.3.0 asmie_ctx_get_embedding() (Local RAG & /v1/embeddings API)
 * ============================================================================ */

static void test_ctx_embeddings(void) {
    printf("  [NANO 7/7] v0.3.0 asmie_ctx_get_embedding() L2-norm, determinism & zeroize...\n");

    const char *gen = asmie_test_locate_gen_models();
    CHECK_MSG(gen != NULL, "Could not locate tools/gen_test_models.py");
    if (!gen) return;

    char tdir_buf[512];
    char *tdir = asmie_test_mkdtemp(tdir_buf, sizeof(tdir_buf), "asmie_emb");
    CHECK_MSG(tdir != NULL, "asmie_test_mkdtemp failed");
    if (!tdir) return;

    if (asmie_test_run_gen_models(gen, tdir, 1) != 0) {
        asmie_test_rm_rf(tdir);
        CHECK_MSG(0, "gen_test_models.py failed");
        return;
    }

    char p_model[1024];
    snprintf(p_model, sizeof(p_model), "%s/tiny_llama_f32.asmie", tdir);

    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    CHECK_MSG(asmie_model_load_file(&model, p_model, NULL) == ASMIE_OK,
              "failed loading tiny_llama_f32.asmie");

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len      = 32U;
    cp.max_batch_tokens = 8U;
    cp.n_threads        = 1U;
    cp.flags            = ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;

    asmie_ctx_t *ctx = NULL;
    CHECK_MSG(asmie_ctx_create(&ctx, &model, &cp) == ASMIE_OK && ctx != NULL,
              "asmie_ctx_create failed");
    if (!ctx) {
        asmie_model_free(&model);
        asmie_test_rm_rf(tdir);
        return;
    }

    uint32_t H = model.cfg.hidden_size;
    float *emb1 = (float *)asmie_test_aligned_alloc(64, (size_t)H * sizeof(float));
    float *emb2 = (float *)asmie_test_aligned_alloc(64, (size_t)H * sizeof(float));
    float *emb3 = (float *)asmie_test_aligned_alloc(64, (size_t)H * sizeof(float));
    uint32_t out_dim = 0U;

    /* Before any forward pass: must NOT return ASMIE_OK */
    CHECK_MSG(asmie_ctx_get_embedding(ctx, emb1, H, &out_dim) != ASMIE_OK,
              "get_embedding before eval must fail");
    CHECK_MSG(asmie_ctx_get_embedding(NULL, emb1, H, &out_dim) != ASMIE_OK,
              "get_embedding(NULL ctx) must fail");
    CHECK_MSG(asmie_ctx_get_embedding(ctx, NULL, H, &out_dim) != ASMIE_OK,
              "get_embedding(NULL out) must fail");

    /* Single-token eval -> valid L2-normalized embedding */
    float *logits = NULL;
    CHECK_MSG(asmie_eval_token(ctx, 1, 0U, &logits) == ASMIE_OK, "eval_token(1) failed");
    CHECK_MSG(asmie_ctx_get_embedding(ctx, emb1, H - 1U, &out_dim) != ASMIE_OK,
              "get_embedding with dim < hidden_size must fail closed");
    CHECK_MSG(asmie_ctx_get_embedding(ctx, emb1, H, &out_dim) == ASMIE_OK && out_dim == H,
              "get_embedding after eval_token failed");

    double norm_sq = 0.0;
    int all_finite = 1;
    for (uint32_t i = 0U; i < H; i++) {
        if (emb1[i] != emb1[i] || fabsf(emb1[i]) > 1e6f) all_finite = 0;
        norm_sq += (double)emb1[i] * (double)emb1[i];
    }
    double l2 = sqrt(norm_sq);
    CHECK_COND(all_finite && fabs(l2 - 1.0) < 1e-4,
               "embedding not unit L2-normalized: l2=%.6f finite=%d", l2, all_finite);

    /* Different token produces distinct embedding */
    CHECK_MSG(asmie_eval_token(ctx, 7, 1U, &logits) == ASMIE_OK, "eval_token(7) failed");
    CHECK_MSG(asmie_ctx_get_embedding(ctx, emb2, H, &out_dim) == ASMIE_OK,
              "get_embedding(step 2) failed");
    double cos_12 = 0.0;
    for (uint32_t i = 0U; i < H; i++) cos_12 += (double)emb1[i] * (double)emb2[i];
    CHECK_COND(fabs(cos_12) < 0.99999,
               "distinct token sequence produced identical embedding (cos=%.6f)", cos_12);

    /* Reset KV clears embedding, then batch prefill [1, 7] reproduces step-2 embedding */
    asmie_ctx_reset_kv(ctx);
    CHECK_MSG(asmie_ctx_get_embedding(ctx, emb3, H, &out_dim) != ASMIE_OK,
              "get_embedding after reset_kv must fail until next eval");

    int32_t batch_toks[2] = {1, 7};
    CHECK_MSG(asmie_eval_batch(ctx, batch_toks, 2U, 0U, &logits) == ASMIE_OK,
              "eval_batch([1,7]) failed");
    CHECK_MSG(asmie_ctx_get_embedding(ctx, emb3, H, &out_dim) == ASMIE_OK,
              "get_embedding after eval_batch failed");
    double cos_23 = 0.0;
    for (uint32_t i = 0U; i < H; i++) cos_23 += (double)emb2[i] * (double)emb3[i];
    CHECK_COND(cos_23 > 0.9999,
               "batch vs decode embedding diverged (cos=%.6f)", cos_23);

    /* Zeroize scrubs embedding state */
    asmie_ctx_zeroize(ctx);
    CHECK_MSG(asmie_ctx_get_embedding(ctx, emb3, H, &out_dim) != ASMIE_OK,
              "get_embedding after zeroize must fail");

    asmie_test_aligned_free(emb1);
    asmie_test_aligned_free(emb2);
    asmie_test_aligned_free(emb3);
    asmie_ctx_destroy(ctx);
    asmie_model_free(&model);
    asmie_test_rm_rf(tdir);
}

/* ============================================================================
 * Entrypoint
 * ============================================================================ */

int main(void) {
    printf("=== ASMIE v%s ASMIE-NANO (<2KB SRAM) & Embeddings Verification Suite ===\n",
           ASMIE_VERSION_STRING);

    test_nano_abi_and_helpers();
    test_nano_canonical_demo_budget();
    test_nano_forward_reset_zeroize();
    test_nano_sampler();
    test_nano_formats_and_gqa();
    test_nano_adversarial_security();
    test_ctx_embeddings();

    printf("=== test_nano: %d checks run, %d failed ===\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
