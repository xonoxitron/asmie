/*
 * ASMIE - Assembly Inference Engine
 * tests/test_runtime.c - Core Runtime, Liveness Arena, KV Cache, Tokenizer,
 *                        Sampler, Multi-Arch Forward & Speculative Decoding Suite
 *
 * Tests:
 *   1. Bump arena & static-liveness tensor aliasing planner (zero overlap + RAM savings)
 *   2. Zero-malloc tokenizer (Raw Byte, SentencePiece SPM, Byte-Level BPE round-trip)
 *   3. Sampler (greedy, determinism, top-k, top-p, min-p, repetition penalty)
 *   4. KV Cache dtypes (F32, F16, I8, Q8_0, Q4_0), StreamingLLM sink-ring wraparound,
 *      and deterministic static memory budgeting (zero malloc via asmie_ctx_init_static)
 *   5. Multi-architecture forward passes:
 *      - Dense LLaMA/GQA (F32, Q8_0, Q4_0)
 *      - BitNet b1.58 TQ1_58 T-MAC 16x128 tile LUT
 *      - DeepSeek MLA (kv_lora_rank > 0, head_dim != v_head_dim)
 *      - Sparse MoE (top-K routing + shared experts)
 *      - Mamba Selective SSM (recurrent state)
 *   6. Prefill (asmie_eval_batch) vs token-by-token decode (asmie_eval_token) (< 1e-4)
 *   7. Multi-thread (1T vs 4T) exact logit equivalence (< 1e-5)
 *   8. Lossless Speculative Decoding (N-gram & LayerSkip bit-exact greedy parity + rollback)
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "asmie/asmie.h"

/* ============================================================================
 * Harness & Deterministic Helpers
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

static uint64_t g_rng = UINT64_C(0xD1B54A32D192ED03);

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

static void *alloc_aligned(size_t align, size_t size) {
    void *p = NULL;
    size_t sz = (size == 0U) ? align : size;
    if (align < sizeof(void *)) align = sizeof(void *);
    if (posix_memalign(&p, align, sz) != 0) abort();
    memset(p, 0, sz);
    return p;
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float md = 0.0f;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static int all_finite_f32(const float *a, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

/* ============================================================================
 * 1. Arena & Static-Liveness Tensor Aliasing Planner
 * ============================================================================ */

static void test_arena_and_liveness(void) {
    printf("  [TEST] Static-liveness arena & interval aliasing planner...\n");

    uint8_t *buf = (uint8_t *)alloc_aligned(64, 4096);
    asmie_arena_t arena;
    CHECK_COND(asmie_arena_init(&arena, buf, 4096) == ASMIE_OK, "arena_init failed (%d)", 0);
    CHECK_COND(asmie_arena_used(&arena) == 0U && asmie_arena_remaining(&arena) == 4096U,
               "arena initial state mismatch (%zu/%zu)",
               asmie_arena_used(&arena), asmie_arena_remaining(&arena));

    void *p1 = asmie_arena_alloc(&arena, 13, 64);
    void *p2 = asmie_arena_calloc(&arena, 128, 32);
    CHECK_MSG(p1 != NULL && ((uintptr_t)p1 % 64U) == 0U, "arena 64B alignment failed");
    CHECK_MSG(p2 != NULL && ((uintptr_t)p2 % 32U) == 0U, "arena 32B alignment failed");
    int z_ok = (p2 != NULL);
    for (size_t i = 0; p2 != NULL && i < 128; i++) {
        if (((uint8_t *)p2)[i] != 0) z_ok = 0;
    }
    CHECK_MSG(z_ok, "arena_calloc did not zero memory");

    asmie_arena_mark_t mk = asmie_arena_mark(&arena);
    void *p3 = asmie_arena_alloc(&arena, 512, 64);
    CHECK_MSG(p3 != NULL, "arena alloc after mark failed");
    size_t peak_before = asmie_arena_peak(&arena);
    asmie_arena_rewind(&arena, mk);
    CHECK_COND(asmie_arena_used(&arena) == mk.offset, "arena rewind failed (%zu vs %zu)",
               asmie_arena_used(&arena), mk.offset);
    CHECK_COND(asmie_arena_peak(&arena) == peak_before, "arena peak not preserved on rewind (%zu)",
               asmie_arena_peak(&arena));

    /* OOM returns NULL and leaves offset untouched */
    size_t off_pre = asmie_arena_used(&arena);
    void *oom = asmie_arena_alloc(&arena, 8192, 64);
    CHECK_MSG(oom == NULL && asmie_arena_used(&arena) == off_pre, "arena OOM handling failed");
    asmie_arena_reset(&arena);
    CHECK_MSG(asmie_arena_used(&arena) == 0U, "arena_reset failed");
    free(buf);

    /* Realistic Transformer layer liveness graph (mirrors ARCHITECTURE.md §3.3) */
    asmie_liveness_buf_t lbufs[] = {
        /* id, first_op, last_op, align, size_bytes, offset_out */
        {0, 0, 6, 64, 4096,  ASMIE_LIVENESS_OFFSET_INVALID}, /* x residual */
        {1, 0, 1, 64, 4096,  ASMIE_LIVENESS_OFFSET_INVALID}, /* xb normed */
        {2, 0, 1, 64, 1088,  ASMIE_LIVENESS_OFFSET_INVALID}, /* x_q8 */
        {3, 1, 2, 64, 4096,  ASMIE_LIVENESS_OFFSET_INVALID}, /* q */
        {4, 1, 2, 64, 1024,  ASMIE_LIVENESS_OFFSET_INVALID}, /* k */
        {5, 1, 2, 64, 1024,  ASMIE_LIVENESS_OFFSET_INVALID}, /* v */
        {6, 2, 3, 64, 4096,  ASMIE_LIVENESS_OFFSET_INVALID}, /* attn_out */
        {7, 4, 5, 64, 4096,  ASMIE_LIVENESS_OFFSET_INVALID}, /* xb2 normed */
        {8, 4, 5, 64, 1088,  ASMIE_LIVENESS_OFFSET_INVALID}, /* x_q8_2 */
        {9, 5, 6, 64, 11264, ASMIE_LIVENESS_OFFSET_INVALID}, /* ffn_hidden */
        {10, 6, 6, 64, 4096, ASMIE_LIVENESS_OFFSET_INVALID}, /* ffn_out */
    };
    const size_t n_lbufs = sizeof(lbufs) / sizeof(lbufs[0]);
    size_t naive_sum = 0;
    for (size_t i = 0; i < n_lbufs; i++) naive_sum += lbufs[i].size_bytes;

    size_t peak_bytes = 0;
    asmie_status_t st = asmie_liveness_plan(lbufs, n_lbufs, &peak_bytes);
    CHECK_COND(st == ASMIE_OK, "asmie_liveness_plan returned %d", (int)st);
    CHECK_COND(asmie_liveness_verify(lbufs, n_lbufs, peak_bytes) == ASMIE_OK,
               "asmie_liveness_verify failed on planned graph (peak=%zu)", peak_bytes);

    /* Independent zero-overlap & alignment audit */
    int overlap_err = 0, align_err = 0;
    for (size_t i = 0; i < n_lbufs; i++) {
        if ((lbufs[i].offset_out % lbufs[i].align) != 0U) align_err = 1;
        if (lbufs[i].offset_out + lbufs[i].size_bytes > peak_bytes) overlap_err = 1;
        for (size_t j = i + 1; j < n_lbufs; j++) {
            int time_overlap = !(lbufs[i].last_op < lbufs[j].first_op ||
                                 lbufs[j].last_op < lbufs[i].first_op);
            if (time_overlap) {
                size_t a0 = lbufs[i].offset_out, a1 = a0 + lbufs[i].size_bytes;
                size_t b0 = lbufs[j].offset_out, b1 = b0 + lbufs[j].size_bytes;
                if (!(a1 <= b0 || b1 <= a0)) overlap_err = 1;
            }
        }
    }
    CHECK_MSG(!align_err, "liveness planner produced misaligned offset");
    CHECK_MSG(!overlap_err, "liveness planner produced live-overlapping byte ranges");

    /* Prove genuine RAM savings (>= 35% vs naive sum) */
    double savings = 1.0 - ((double)peak_bytes / (double)naive_sum);
    printf("    Liveness RAM savings: naive=%zu B -> aliased peak=%zu B (%.1f%% saved)\n",
           naive_sum, peak_bytes, savings * 100.0);
    CHECK_COND(peak_bytes < naive_sum && savings >= 0.35,
               "Expected >=35%% peak RAM savings, got %.1f%% (%zu vs %zu)",
               savings * 100.0, peak_bytes, naive_sum);

    /* Negative test: corrupt plan with overlapping live tensors -> verify MUST reject! */
    lbufs[1].offset_out = lbufs[0].offset_out; /* both live at op 0..1 */
    CHECK_COND(asmie_liveness_verify(lbufs, n_lbufs, peak_bytes) != ASMIE_OK,
               "asmie_liveness_verify failed to catch overlapping live buffers (%d)", 0);
}

/* ============================================================================
 * 2. Zero-Malloc Tokenizer (Raw Byte, SPM, BPE) Round-Trip
 * ============================================================================ */

static void test_tokenizer(void) {
    printf("  [TEST] Zero-malloc Tokenizer (Raw Byte, SPM, BPE)...\n");

    /* 2a. ASMIE_TOK_RAW_BYTE (256-entry direct byte tokenizer) */
    char raw_blob[512];
    uint32_t raw_off[256];
    uint16_t raw_len[256];
    for (uint32_t i = 0; i < 256U; i++) {
        raw_blob[2U * i]      = (char)i;
        raw_blob[2U * i + 1U] = '\0';
        raw_off[i]            = 2U * i;
        raw_len[i]            = 1U;
    }
    asmie_tokenizer_t tok_raw;
    memset(&tok_raw, 0, sizeof(tok_raw));
    tok_raw.type              = ASMIE_TOK_RAW_BYTE;
    tok_raw.vocab_size        = 256U;
    tok_raw.bos_id            = 1;
    tok_raw.eos_id            = 2;
    tok_raw.string_blob       = raw_blob;
    tok_raw.string_blob_bytes = sizeof(raw_blob);
    tok_raw.token_offsets     = raw_off;
    tok_raw.token_lens        = raw_len;

    const char *sample = "ASMIE 1.58-bit T-MAC on 32KB SRAM!";
    size_t slen = strlen(sample);
    int32_t ids[128];
    size_t n_ids = 0;
    CHECK_COND(asmie_tokenize(&tok_raw, sample, slen, ids, 128, &n_ids, false) == ASMIE_OK,
               "raw-byte tokenize failed (%zu)", n_ids);
    CHECK_COND(n_ids == slen, "raw-byte n_ids=%zu expected %zu", n_ids, slen);

    char decoded[128];
    size_t pos = 0;
    for (size_t i = 0; i < n_ids; i++) {
        size_t plen = 0;
        CHECK_COND(asmie_detokenize(&tok_raw, ids[i], decoded + pos, sizeof(decoded) - pos, &plen) == ASMIE_OK,
                   "raw-byte detokenize failed at %zu", i);
        pos += plen;
    }
    decoded[pos] = '\0';
    CHECK_COND(pos == slen && memcmp(decoded, sample, slen) == 0,
               "raw-byte round-trip mismatch: got '%s'", decoded);

    /* With BOS prepended */
    size_t n_bos = 0;
    CHECK_COND(asmie_tokenize(&tok_raw, sample, slen, ids, 128, &n_bos, true) == ASMIE_OK,
               "raw-byte tokenize(add_bos) failed (%zu)", n_bos);
    CHECK_COND(n_bos == slen + 1U && ids[0] == tok_raw.bos_id,
               "raw-byte BOS missing (n=%zu id0=%d)", n_bos, ids[0]);

    /* 2b. ASMIE_TOK_SPM (SentencePiece scored BPE merges) */
    static const char *spm_pieces[] = {
        "<unk>", "<s>", "</s>",
        "H", "e", "l", "o", " ", "w", "r", "d", "!",
        "He", "ll", "lo", "Hel", "Hello", "wo", "wor", "world", " world"
    };
    static const float spm_scores[] = {
        -100.0f, 0.0f, 0.0f,
        -5.0f, -5.0f, -5.0f, -5.0f, -5.0f, -5.0f, -5.0f, -5.0f, -5.0f,
        -2.0f, -2.5f, -2.5f, -1.5f, -0.5f, -2.5f, -1.8f, -0.8f, -0.4f
    };
    const uint32_t V = (uint32_t)(sizeof(spm_pieces) / sizeof(spm_pieces[0]));
    char spm_blob[256];
    uint32_t spm_off[32];
    uint16_t spm_len[32];
    uint32_t cur = 0;
    for (uint32_t i = 0; i < V; i++) {
        size_t l = strlen(spm_pieces[i]);
        spm_off[i] = cur;
        spm_len[i] = (uint16_t)l;
        memcpy(spm_blob + cur, spm_pieces[i], l + 1U);
        cur += (uint32_t)(l + 1U);
    }

    asmie_tokenizer_t tok_spm;
    memset(&tok_spm, 0, sizeof(tok_spm));
    tok_spm.type              = ASMIE_TOK_SPM;
    tok_spm.vocab_size        = V;
    tok_spm.unk_id            = 0;
    tok_spm.bos_id            = 1;
    tok_spm.eos_id            = 2;
    tok_spm.string_blob       = spm_blob;
    tok_spm.string_blob_bytes = cur;
    tok_spm.token_offsets     = spm_off;
    tok_spm.token_lens        = spm_len;
    tok_spm.token_scores      = spm_scores;

    const char *hw = "Hello world!";
    CHECK_COND(asmie_tokenize(&tok_spm, hw, strlen(hw), ids, 128, &n_ids, false) == ASMIE_OK,
               "SPM tokenize failed (%zu)", n_ids);
    CHECK_COND(n_ids <= 4U, "SPM did not merge tokens properly (got %zu tokens)", n_ids);
    pos = 0;
    for (size_t i = 0; i < n_ids; i++) {
        size_t plen = 0;
        CHECK_COND(asmie_detokenize(&tok_spm, ids[i], decoded + pos, sizeof(decoded) - pos, &plen) == ASMIE_OK,
                   "SPM detokenize failed at %zu", i);
        pos += plen;
    }
    decoded[pos] = '\0';
    CHECK_COND(strcmp(decoded, hw) == 0, "SPM round-trip mismatch: got '%s'", decoded);

    /* 2c. ASMIE_TOK_BPE with explicit merges_blob */
    const char *merges = "H e\nHe l\nl o\nHel lo\nw o\nwo r\nwor l\nworl d\n";
    asmie_tokenizer_t tok_bpe = tok_spm;
    tok_bpe.type        = ASMIE_TOK_BPE;
    tok_bpe.merges_blob = merges;
    tok_bpe.n_merges    = 8U;

    CHECK_COND(asmie_tokenize(&tok_bpe, hw, strlen(hw), ids, 128, &n_ids, false) == ASMIE_OK,
               "BPE tokenize failed (%zu)", n_ids);
    pos = 0;
    for (size_t i = 0; i < n_ids; i++) {
        size_t plen = 0;
        CHECK_COND(asmie_detokenize(&tok_bpe, ids[i], decoded + pos, sizeof(decoded) - pos, &plen) == ASMIE_OK,
                   "BPE detokenize failed at %zu", i);
        pos += plen;
    }
    decoded[pos] = '\0';
    CHECK_COND(strcmp(decoded, hw) == 0, "BPE round-trip mismatch: got '%s'", decoded);
}

/* ============================================================================
 * 3. Sampler (Greedy, Determinism, Top-K, Top-P, Min-P, Repetition Penalty)
 * ============================================================================ */

static void test_sampler(void) {
    printf("  [TEST] Sampler (greedy, determinism, top-k, top-p, min-p, repeat penalty)...\n");

    const uint32_t V = 64U;
    float base_logits[64];
    for (uint32_t i = 0; i < V; i++) {
        base_logits[i] = -3.0f + 0.05f * (float)i;
    }
    base_logits[11] = 4.2f;
    base_logits[27] = 5.5f;
    base_logits[42] = 6.0f;

    /* Greedy argmax */
    CHECK_COND(asmie_sampler_greedy(base_logits, V) == 42,
               "asmie_sampler_greedy expected 42, got %d", asmie_sampler_greedy(base_logits, V));

    uint8_t scratch_mem[4096];
    asmie_arena_t scratch;
    asmie_arena_init(&scratch, scratch_mem, sizeof(scratch_mem));

    /* Determinism with fixed seed */
    asmie_sampler_config_t cfg = asmie_sampler_default_config();
    cfg.temperature = 0.9f;
    cfg.top_k       = 16U;
    cfg.top_p       = 0.95f;
    cfg.min_p       = 0.0f;
    cfg.seed        = UINT64_C(0xCAFEBABE12345678);

    asmie_sampler_state_t s1, s2;
    asmie_sampler_init(&s1, &cfg, NULL);
    asmie_sampler_init(&s2, &cfg, NULL);
    int det_ok = 1;
    for (int step = 0; step < 50; step++) {
        float l1[64], l2[64];
        memcpy(l1, base_logits, sizeof(l1));
        memcpy(l2, base_logits, sizeof(l2));
        asmie_arena_reset(&scratch);
        int32_t t1 = asmie_sampler_sample(&s1, l1, V, &scratch);
        asmie_arena_reset(&scratch);
        int32_t t2 = asmie_sampler_sample(&s2, l2, V, &scratch);
        if (t1 != t2 || t1 < 0 || (uint32_t)t1 >= V) det_ok = 0;
    }
    CHECK_MSG(det_ok, "Sampler determinism failed for identical seeds");

    /* Top-K = 3: must ONLY emit tokens from {42, 27, 11} */
    cfg = asmie_sampler_default_config();
    cfg.temperature = 1.0f;
    cfg.top_k       = 3U;
    cfg.top_p       = 1.0f;
    cfg.min_p       = 0.0f;
    cfg.seed        = 42U;
    asmie_sampler_init(&s1, &cfg, NULL);
    int topk_ok = 1;
    for (int i = 0; i < 200; i++) {
        float l[64];
        memcpy(l, base_logits, sizeof(l));
        asmie_arena_reset(&scratch);
        int32_t tok = asmie_sampler_sample(&s1, l, V, &scratch);
        if (tok != 42 && tok != 27 && tok != 11) topk_ok = 0;
    }
    CHECK_MSG(topk_ok, "Sampler top_k=3 emitted token outside top-3");

    /* Top-P = 0.5 with one dominant logit -> always picks 42 */
    float dom_logits[64];
    for (uint32_t i = 0; i < V; i++) dom_logits[i] = 0.0f;
    dom_logits[42] = 6.0f; /* softmax prob > 0.85 */
    cfg = asmie_sampler_default_config();
    cfg.temperature = 1.0f;
    cfg.top_k       = 0U;
    cfg.top_p       = 0.5f;
    cfg.min_p       = 0.0f;
    cfg.seed        = 7U;
    asmie_sampler_init(&s1, &cfg, NULL);
    int topp_ok = 1;
    for (int i = 0; i < 100; i++) {
        float l[64];
        memcpy(l, dom_logits, sizeof(l));
        asmie_arena_reset(&scratch);
        int32_t tok = asmie_sampler_sample(&s1, l, V, &scratch);
        if (tok != 42) topp_ok = 0;
    }
    CHECK_MSG(topp_ok, "Sampler top_p=0.5 failed on dominant token");

    /* Min-P = 0.25: logits at 6.0 and 5.5 survive (exp(-0.5)=0.61 >= 0.25), 4.2 (exp(-1.8)=0.165 < 0.25) filtered! */
    cfg = asmie_sampler_default_config();
    cfg.temperature = 1.0f;
    cfg.top_k       = 0U;
    cfg.top_p       = 1.0f;
    cfg.min_p       = 0.25f;
    cfg.seed        = 99U;
    asmie_sampler_init(&s1, &cfg, NULL);
    int minp_ok = 1;
    for (int i = 0; i < 200; i++) {
        float l[64];
        memcpy(l, base_logits, sizeof(l));
        asmie_arena_reset(&scratch);
        int32_t tok = asmie_sampler_sample(&s1, l, V, &scratch);
        if (tok != 42 && tok != 27) minp_ok = 0;
    }
    CHECK_MSG(minp_ok, "Sampler min_p=0.25 emitted token below threshold");

    /* Repetition penalty: greedy picks 42 first, then penalty=2.0 lowers 6.0 -> 3.0 so 27 (5.5) wins! */
    int32_t recent[8];
    memset(recent, 0, sizeof(recent));
    cfg = asmie_sampler_default_config();
    cfg.temperature    = 0.0f;
    cfg.repeat_penalty = 2.0f;
    cfg.repeat_last_n  = 8U;
    asmie_sampler_init(&s1, &cfg, recent);
    float lrep1[64], lrep2[64];
    memcpy(lrep1, base_logits, sizeof(lrep1));
    memcpy(lrep2, base_logits, sizeof(lrep2));
    asmie_arena_reset(&scratch);
    int32_t first_tok = asmie_sampler_sample(&s1, lrep1, V, &scratch);
    asmie_arena_reset(&scratch);
    int32_t second_tok = asmie_sampler_sample(&s1, lrep2, V, &scratch);
    CHECK_COND(first_tok == 42 && second_tok == 27,
               "Sampler repetition penalty expected (42 -> 27), got (%d -> %d)",
               first_tok, second_tok);
}

/* ============================================================================
 * Synthetic In-Memory Model Builders (Zero External Files!)
 * ============================================================================ */

typedef struct synth_model_buf_s {
    asmie_model_t model;
    void        **ptrs;
    size_t        n_ptrs;
    size_t        cap_ptrs;
} synth_model_buf_t;

static void *synth_alloc(synth_model_buf_t *sb, size_t size) {
    if (sb->n_ptrs == sb->cap_ptrs) {
        size_t ncap = (sb->cap_ptrs == 0U) ? 64U : sb->cap_ptrs * 2U;
        void **np   = (void **)realloc(sb->ptrs, ncap * sizeof(void *));
        if (!np) abort();
        sb->ptrs     = np;
        sb->cap_ptrs = ncap;
    }
    void *p = alloc_aligned(64, size);
    sb->ptrs[sb->n_ptrs++] = p;
    return p;
}

static void synth_free(synth_model_buf_t *sb) {
    for (size_t i = 0; i < sb->n_ptrs; i++) {
        free(sb->ptrs[i]);
    }
    free(sb->ptrs);
    memset(sb, 0, sizeof(*sb));
}

static asmie_tensor_t make_1d_f32(synth_model_buf_t *sb, uint32_t n, float lo, float hi) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype   = ASMIE_DTYPE_F32;
    t.n_dims  = 1U;
    t.ne[0]   = n;
    t.nb[0]   = sizeof(float);
    t.io_bytes = (uint64_t)n * sizeof(float);
    float *d  = (float *)synth_alloc(sb, (size_t)t.io_bytes);
    for (uint32_t i = 0; i < n; i++) d[i] = rng_f32(lo, hi);
    t.data = d;
    return t;
}

static asmie_tensor_t make_2d_weight(synth_model_buf_t *sb, const asmie_kops_t *kops,
                                     asmie_dtype_t dt, uint32_t M, uint32_t K, float scale) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype  = dt;
    t.n_dims = 2U;
    t.ne[0]  = K;
    t.ne[1]  = M;

    float *tmp = (float *)alloc_aligned(64, (size_t)M * K * sizeof(float));
    for (size_t i = 0; i < (size_t)M * K; i++) {
        tmp[i] = rng_f32(-scale, scale);
    }

    if (dt == ASMIE_DTYPE_F32) {
        size_t bytes = (size_t)M * K * sizeof(float);
        float *dst = (float *)synth_alloc(sb, bytes);
        memcpy(dst, tmp, bytes);
        t.nb[0] = sizeof(float);
        t.nb[1] = (size_t)K * sizeof(float);
        t.data  = dst;
        t.io_bytes = bytes;
    } else if (dt == ASMIE_DTYPE_Q8_0) {
        size_t rb = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, K);
        uint8_t *dst = (uint8_t *)synth_alloc(sb, (size_t)M * rb);
        for (uint32_t r = 0; r < M; r++) {
            kops->quantize_row_q8_0(dst + (size_t)r * rb, tmp + (size_t)r * K, K);
        }
        t.nb[0] = sizeof(asmie_block_q8_0_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_Q4_0) {
        size_t nb = K / 32U;
        size_t rb = nb * sizeof(asmie_block_q4_0_t);
        asmie_block_q4_0_t *dst = (asmie_block_q4_0_t *)synth_alloc(sb, (size_t)M * rb);
        for (uint32_t r = 0; r < M; r++) {
            for (size_t b = 0; b < nb; b++) {
                const float *src = tmp + (size_t)r * K + b * 32U;
                float amax = 0.0f;
                for (size_t i = 0; i < 32U; i++) {
                    if (fabsf(src[i]) > amax) amax = fabsf(src[i]);
                }
                float d  = amax / 7.0f;
                float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
                asmie_block_q4_0_t *blk = &dst[(size_t)r * nb + b];
                blk->d = asmie_f32_to_f16(d);
                for (size_t j = 0; j < 16U; j++) {
                    int lo = (int)lrintf(src[j] * id) + 8;
                    int hi = (int)lrintf(src[j + 16U] * id) + 8;
                    if (lo < 0) lo = 0;
                    if (lo > 15) lo = 15;
                    if (hi < 0) hi = 0;
                    if (hi > 15) hi = 15;
                    blk->qs[j] = (uint8_t)(lo | (hi << 4));
                }
            }
        }
        t.nb[0] = sizeof(asmie_block_q4_0_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_F16) {
        size_t rb = (size_t)K * sizeof(asmie_f16_t);
        asmie_f16_t *dst = (asmie_f16_t *)synth_alloc(sb, (size_t)M * rb);
        for (size_t i = 0; i < (size_t)M * K; i++) dst[i] = asmie_f32_to_f16(tmp[i]);
        t.nb[0] = sizeof(asmie_f16_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_BF16) {
        size_t rb = (size_t)K * sizeof(asmie_bf16_t);
        asmie_bf16_t *dst = (asmie_bf16_t *)synth_alloc(sb, (size_t)M * rb);
        for (size_t i = 0; i < (size_t)M * K; i++) dst[i] = asmie_f32_to_bf16(tmp[i]);
        t.nb[0] = sizeof(asmie_bf16_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_Q4_1) {
        size_t nb = K / 32U;
        size_t rb = nb * sizeof(asmie_block_q4_1_t);
        asmie_block_q4_1_t *dst = (asmie_block_q4_1_t *)synth_alloc(sb, (size_t)M * rb);
        for (uint32_t r = 0; r < M; r++) {
            for (size_t b = 0; b < nb; b++) {
                asmie_block_q4_1_t *blk = &dst[(size_t)r * nb + b];
                blk->d = asmie_f32_to_f16(scale * 0.1f);
                blk->m = asmie_f32_to_f16(-scale * 0.7f);
                for (size_t j = 0; j < 16U; j++) {
                    uint8_t lo = (uint8_t)(rng_u64() & 0x0FU);
                    uint8_t hi = (uint8_t)(rng_u64() & 0x0FU);
                    blk->qs[j] = (uint8_t)(lo | (hi << 4));
                }
            }
        }
        t.nb[0] = sizeof(asmie_block_q4_1_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_Q4_K) {
        size_t nb = K / 256U;
        size_t rb = nb * sizeof(asmie_block_q4_k_t);
        asmie_block_q4_k_t *dst = (asmie_block_q4_k_t *)synth_alloc(sb, (size_t)M * rb);
        for (uint32_t r = 0; r < M; r++) {
            for (size_t b = 0; b < nb; b++) {
                asmie_block_q4_k_t *blk = &dst[(size_t)r * nb + b];
                blk->d    = asmie_f32_to_f16(scale * 0.02f);
                blk->dmin = asmie_f32_to_f16(scale * 0.01f);
                for (size_t j = 0; j < 12U; j++) blk->scales[j] = (uint8_t)(rng_u64() & 0x3FU);
                for (size_t j = 0; j < 128U; j++) blk->qs[j] = (uint8_t)(rng_u64() & 0xFFU);
            }
        }
        t.nb[0] = sizeof(asmie_block_q4_k_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_Q6_K) {
        size_t nb = K / 256U;
        size_t rb = nb * sizeof(asmie_block_q6_k_t);
        asmie_block_q6_k_t *dst = (asmie_block_q6_k_t *)synth_alloc(sb, (size_t)M * rb);
        for (uint32_t r = 0; r < M; r++) {
            for (size_t b = 0; b < nb; b++) {
                asmie_block_q6_k_t *blk = &dst[(size_t)r * nb + b];
                blk->d = asmie_f32_to_f16(scale * 0.01f);
                for (size_t j = 0; j < 128U; j++) blk->ql[j] = (uint8_t)(rng_u64() & 0xFFU);
                for (size_t j = 0; j < 64U; j++)  blk->qh[j] = (uint8_t)(rng_u64() & 0xFFU);
                for (size_t j = 0; j < 16U; j++)  blk->scales[j] = (int8_t)((int)(rng_u64() % 15U) - 7);
            }
        }
        t.nb[0] = sizeof(asmie_block_q6_k_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_TQ1_58) {
        size_t nb = K / 128U;
        size_t rb = nb * sizeof(asmie_block_tq1_58_t);
        asmie_block_tq1_58_t *dst = (asmie_block_tq1_58_t *)synth_alloc(sb, (size_t)M * rb);
        for (uint32_t r = 0; r < M; r++) {
            for (size_t b = 0; b < nb; b++) {
                asmie_block_tq1_58_t *blk = &dst[(size_t)r * nb + b];
                blk->d = asmie_f32_to_f16(scale);
                for (size_t j = 0; j < 32U; j++) {
                    uint8_t lo = (uint8_t)(rng_u64() % 9U);
                    uint8_t hi = (uint8_t)(rng_u64() % 9U);
                    blk->qs[j] = (uint8_t)(lo | (hi << 4));
                }
            }
        }
        t.nb[0] = sizeof(asmie_block_tq1_58_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_TQ1_0) {
        size_t nb = K / 256U;
        size_t rb = nb * sizeof(asmie_block_tq1_0_t);
        asmie_block_tq1_0_t *dst = (asmie_block_tq1_0_t *)synth_alloc(sb, (size_t)M * rb);
        for (uint32_t r = 0; r < M; r++) {
            for (size_t b = 0; b < nb; b++) {
                asmie_block_tq1_0_t *blk = &dst[(size_t)r * nb + b];
                blk->d = asmie_f32_to_f16(scale);
                for (size_t j = 0; j < 48U; j++) blk->qs[j] = (uint8_t)(rng_u64() % 243U);
                for (size_t j = 0; j < 4U; j++)  blk->qh[j] = (uint8_t)(rng_u64() % 81U);
            }
        }
        t.nb[0] = sizeof(asmie_block_tq1_0_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_TQ2_0) {
        size_t nb = K / 256U;
        size_t rb = nb * sizeof(asmie_block_tq2_0_t);
        asmie_block_tq2_0_t *dst = (asmie_block_tq2_0_t *)synth_alloc(sb, (size_t)M * rb);
        for (uint32_t r = 0; r < M; r++) {
            for (size_t b = 0; b < nb; b++) {
                asmie_block_tq2_0_t *blk = &dst[(size_t)r * nb + b];
                blk->d = asmie_f32_to_f16(scale);
                for (size_t j = 0; j < 64U; j++) {
                    uint8_t b0 = (uint8_t)(rng_u64() % 3U);
                    uint8_t b1 = (uint8_t)(rng_u64() % 3U);
                    uint8_t b2 = (uint8_t)(rng_u64() % 3U);
                    uint8_t b3 = (uint8_t)(rng_u64() % 3U);
                    blk->qs[j] = (uint8_t)(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
                }
            }
        }
        t.nb[0] = sizeof(asmie_block_tq2_0_t);
        t.nb[1] = rb;
        t.data  = dst;
        t.io_bytes = (uint64_t)M * rb;
    } else if (dt == ASMIE_DTYPE_TQ1_58_TILE) {
        size_t nb   = K / 128U;
        size_t n_rg = (M + 15U) / 16U;
        size_t mpad = n_rg * 16U;
        asmie_block_tq1_58_t *rows = (asmie_block_tq1_58_t *)alloc_aligned(64, mpad * nb * sizeof(*rows));
        for (uint32_t r = 0; r < M; r++) {
            for (size_t b = 0; b < nb; b++) {
                asmie_block_tq1_58_t *blk = &rows[(size_t)r * nb + b];
                blk->d = asmie_f32_to_f16(scale);
                const float *src = tmp + (size_t)r * K + b * 128U;
                float thresh = scale * 0.33f;
                for (size_t j = 0; j < 32U; j++) {
                    int w0 = (src[2U * j] > thresh) ? 2 : ((src[2U * j] < -thresh) ? 0 : 1);
                    int w1 = (src[2U * j + 1U] > thresh) ? 2 : ((src[2U * j + 1U] < -thresh) ? 0 : 1);
                    int w2 = (src[2U * j + 64U] > thresh) ? 2 : ((src[2U * j + 64U] < -thresh) ? 0 : 1);
                    int w3 = (src[2U * j + 65U] > thresh) ? 2 : ((src[2U * j + 65U] < -thresh) ? 0 : 1);
                    uint8_t lo = (uint8_t)(3 * w0 + w1);
                    uint8_t hi = (uint8_t)(3 * w2 + w3);
                    blk->qs[j] = (uint8_t)(lo | (hi << 4));
                }
            }
        }
        size_t bytes = n_rg * nb * sizeof(asmie_tile_tq1_58_t);
        asmie_tile_tq1_58_t *tiles = (asmie_tile_tq1_58_t *)synth_alloc(sb, bytes);
        for (size_t rg = 0; rg < n_rg; rg++) {
            kops->pack_tile_tq1_58(tiles + rg * nb, rows + rg * 16U * nb, K);
        }
        free(rows);
        t.flags    = ASMIE_TENSOR_FLAG_LUT_TILED;
        t.nb[0]    = sizeof(asmie_tile_tq1_58_t);
        t.nb[1]    = nb * sizeof(asmie_tile_tq1_58_t);
        t.data     = tiles;
        t.io_bytes = bytes;
    }

    free(tmp);
    return t;
}

static void build_dense_llama(synth_model_buf_t *sb, const asmie_kops_t *kops,
                              asmie_dtype_t wdt, uint32_t n_layers,
                              uint32_t H, uint32_t FFN, uint32_t nh, uint32_t nkvh,
                              uint32_t vocab, uint32_t max_seq, uint64_t seed) {
    memset(sb, 0, sizeof(*sb));
    g_rng = seed;
    asmie_model_config_t *c = &sb->model.cfg;
    c->arch              = (wdt == ASMIE_DTYPE_TQ1_58_TILE) ? ASMIE_ARCH_BITNET : ASMIE_ARCH_LLAMA;
    c->norm_type         = (wdt == ASMIE_DTYPE_TQ1_58_TILE) ? ASMIE_NORM_SUBLN : ASMIE_NORM_RMS;
    c->act_type          = ASMIE_ACT_SWIGLU;
    c->rope_mode         = ASMIE_ROPE_LLAMA;
    c->weight_dtype      = wdt;
    c->vocab_size        = vocab;
    c->hidden_size       = H;
    c->intermediate_size = FFN;
    c->n_layers          = n_layers;
    c->n_heads           = nh;
    c->n_kv_heads        = nkvh;
    c->head_dim          = H / nh;
    c->v_head_dim        = H / nh;
    c->max_seq_len       = max_seq;
    c->rope_dim          = H / nh;
    c->rope_freq_base    = 10000.0f;
    c->rope_freq_scale   = 1.0f;
    c->norm_eps          = 1e-5f;

    float s_emb = 0.25f;
    float s_w   = 1.0f / sqrtf((float)H);
    sb->model.tok_emb    = make_2d_weight(sb, kops, ASMIE_DTYPE_F32, vocab, H, s_emb);
    sb->model.out_norm_w = make_1d_f32(sb, H, 0.8f, 1.2f);
    sb->model.lm_head    = make_2d_weight(sb, kops, ASMIE_DTYPE_F32, vocab, H, s_w);

    sb->model.layers = (asmie_layer_weights_t *)synth_alloc(sb, n_layers * sizeof(asmie_layer_weights_t));
    for (uint32_t l = 0; l < n_layers; l++) {
        asmie_layer_weights_t *lw = &sb->model.layers[l];
        lw->type        = ASMIE_LAYER_DENSE_ATTN;
        lw->attn_norm_w = make_1d_f32(sb, H, 0.8f, 1.2f);
        lw->ffn_norm_w  = make_1d_f32(sb, H, 0.8f, 1.2f);
        if (c->norm_type == ASMIE_NORM_SUBLN) {
            lw->attn_sub_norm_w = make_1d_f32(sb, H, 0.8f, 1.2f);
            lw->ffn_sub_norm_w  = make_1d_f32(sb, FFN, 0.8f, 1.2f);
        }
        lw->wq     = make_2d_weight(sb, kops, wdt, nh * c->head_dim, H, s_w);
        lw->wk     = make_2d_weight(sb, kops, wdt, nkvh * c->head_dim, H, s_w);
        lw->wv     = make_2d_weight(sb, kops, wdt, nkvh * c->head_dim, H, s_w);
        lw->wo     = make_2d_weight(sb, kops, wdt, H, nh * c->head_dim, s_w);
        lw->w_gate = make_2d_weight(sb, kops, wdt, FFN, H, s_w);
        lw->w_up   = make_2d_weight(sb, kops, wdt, FFN, H, s_w);
        lw->w_down = make_2d_weight(sb, kops, wdt, H, FFN, 1.0f / sqrtf((float)FFN));
    }
}

/* ============================================================================
 * 4. KV Cache Dtypes, StreamingLLM Sink-Ring Wraparound & Static Memory Budget
 * ============================================================================ */

static void test_kv_cache_and_sink_ring(const asmie_kops_t *kops) {
    printf("  [TEST] KV Cache (F32/F16/I8/Q8_0/Q4_0), Static SRAM Init & Sink-Ring Wraparound...\n");

    synth_model_buf_t sb;
    build_dense_llama(&sb, kops, ASMIE_DTYPE_F32, 2U, 64U, 128U, 4U, 2U, 64U, 32U, 1001U);

    static const asmie_dtype_t kv_dts[] = {
        ASMIE_DTYPE_F32, ASMIE_DTYPE_F16, ASMIE_DTYPE_I8, ASMIE_DTYPE_Q8_0, ASMIE_DTYPE_Q4_0
    };
    static const int32_t seq[8] = {3, 7, 15, 22, 5, 19, 31, 44};
    float ref_logits[64];

    for (size_t di = 0; di < sizeof(kv_dts) / sizeof(kv_dts[0]); di++) {
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len      = 32U;
        cp.max_batch_tokens = 1U;
        cp.n_threads        = 1U;
        cp.kv_dtype         = kv_dts[di];

        asmie_memory_budget_t bud;
        CHECK_COND(asmie_ctx_estimate_memory(&sb.model, &cp, &bud) == ASMIE_OK && bud.total_ram_bytes > 0U,
                   "estimate_memory failed for kv_dtype=%s", asmie_dtype_name(kv_dts[di]));

        /* Zero-malloc static initialization! */
        void *sram = alloc_aligned(64, bud.total_ram_bytes + 4096U);
        asmie_ctx_t ctx;
        CHECK_COND(asmie_ctx_init_static(&ctx, &sb.model, &cp, sram, bud.total_ram_bytes + 4096U) == ASMIE_OK,
                   "ctx_init_static failed for kv_dtype=%s (budget=%zu)",
                   asmie_dtype_name(kv_dts[di]), bud.total_ram_bytes);

        float *logits = NULL;
        for (uint32_t p = 0; p < 8U; p++) {
            CHECK_COND(asmie_eval_token(&ctx, seq[p], p, &logits) == ASMIE_OK,
                       "eval_token failed kv_dtype=%s pos=%u", asmie_dtype_name(kv_dts[di]), p);
            CHECK_COND(logits != NULL && all_finite_f32(logits, 64U),
                       "non-finite logits kv_dtype=%s pos=%u", asmie_dtype_name(kv_dts[di]), p);
        }

        if (di == 0) {
            memcpy(ref_logits, logits, sizeof(ref_logits));
        } else {
            double csim = cosine_sim(logits, ref_logits, 64U);
            double min_cos = (kv_dts[di] == ASMIE_DTYPE_Q4_0) ? 0.90 : 0.99;
            CHECK_COND(csim >= min_cos,
                       "KV dtype=%s cosine_sim vs F32 too low: %.5f (min %.2f)",
                       asmie_dtype_name(kv_dts[di]), csim, min_cos);
        }

        asmie_ctx_deinit(&ctx);
        free(sram);
    }

    /* StreamingLLM Sink-Ring wraparound: max_seq_len=16, sink_len=4, stream 36 tokens! */
    asmie_ctx_params_t ring_cp = asmie_ctx_default_params();
    ring_cp.max_seq_len      = 16U;
    ring_cp.kv_sink_len      = 4U;
    ring_cp.max_batch_tokens = 1U;
    ring_cp.n_threads        = 1U;
    ring_cp.kv_dtype         = ASMIE_DTYPE_I8;

    asmie_ctx_t *rctx = NULL;
    CHECK_COND(asmie_ctx_create(&rctx, &sb.model, &ring_cp) == ASMIE_OK, "ring ctx_create failed (%d)", 0);
    for (uint32_t p = 0; p < 36U; p++) {
        float *logits = NULL;
        int32_t tok = (int32_t)((p * 7U + 3U) % 64U);
        CHECK_COND(asmie_eval_token(rctx, tok, p, &logits) == ASMIE_OK,
                   "sink-ring eval_token failed at pos=%u", p);
        CHECK_COND(logits != NULL && all_finite_f32(logits, 64U),
                   "sink-ring non-finite logits at pos=%u", p);
        CHECK_COND(rctx->kv.seq_len <= 16U,
                   "sink-ring seq_len exceeded capacity: %u > 16", rctx->kv.seq_len);
    }
    CHECK_COND(rctx->kv.seq_len == 16U && rctx->kv.total_seen == 36U,
               "sink-ring final state mismatch: seq_len=%u total_seen=%llu",
               rctx->kv.seq_len, (unsigned long long)rctx->kv.total_seen);
    asmie_ctx_destroy(rctx);

    synth_free(&sb);
}

/* ============================================================================
 * 5. Multi-Architecture Forward Passes (Dense, BitNet TQ1_58, MLA, MoE, Mamba)
 * ============================================================================ */

static void test_multi_arch_forward(const asmie_kops_t *kops) {
    printf("  [TEST] Multi-Arch Forward (Dense Q8/Q4, BitNet TQ1_58, DeepSeek MLA, Sparse MoE, Mamba SSM)...\n");

    /* 5a. Dense LLaMA Q8_0 & Q4_0 */
    static const asmie_dtype_t dts[] = {ASMIE_DTYPE_Q8_0, ASMIE_DTYPE_Q4_0};
    for (size_t i = 0; i < 2; i++) {
        synth_model_buf_t sb;
        build_dense_llama(&sb, kops, dts[i], 2U, 64U, 128U, 4U, 2U, 64U, 32U, 2000U + i);
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK,
                   "Dense %s ctx_create failed", asmie_dtype_name(dts[i]));
        float *logits = NULL;
        for (uint32_t p = 0; p < 5U; p++) {
            CHECK_COND(asmie_eval_token(ctx, (int32_t)(p + 1U), p, &logits) == ASMIE_OK &&
                       all_finite_f32(logits, 64U),
                       "Dense %s forward failed at pos=%u", asmie_dtype_name(dts[i]), p);
        }
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }

    /* 5b. BitNet b1.58 TQ1_58 16x128 Tile LUT */
    {
        synth_model_buf_t sb;
        build_dense_llama(&sb, kops, ASMIE_DTYPE_TQ1_58_TILE, 2U, 128U, 256U, 4U, 2U, 64U, 32U, 3001U);
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "BitNet TQ1_58 ctx_create failed (%d)", 0);
        float *logits = NULL;
        for (uint32_t p = 0; p < 5U; p++) {
            CHECK_COND(asmie_eval_token(ctx, (int32_t)(p + 2U), p, &logits) == ASMIE_OK &&
                       all_finite_f32(logits, 64U),
                       "BitNet TQ1_58 forward failed at pos=%u", p);
        }
        /* Cross-ISA check: portable vs auto must match closely on BitNet TQ1_58! */
        float l_auto[64];
        memcpy(l_auto, logits, sizeof(l_auto));
        asmie_ctx_destroy(ctx);

        cp.isa_force_mask = ASMIE_ISA_PORTABLE;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "BitNet portable ctx_create failed (%d)", 0);
        for (uint32_t p = 0; p < 5U; p++) {
            CHECK_COND(asmie_eval_token(ctx, (int32_t)(p + 2U), p, &logits) == ASMIE_OK,
                       "BitNet portable forward failed at pos=%u", p);
        }
        float diff = max_abs_diff(l_auto, logits, 64U);
        CHECK_COND(diff < 1e-4f, "BitNet TQ1_58 auto vs portable logit diff=%.3e", (double)diff);
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }

    /* 5c. DeepSeek MLA (kv_lora_rank=32, q_lora_rank=32, nope=16, rope=16, v_head_dim=24) */
    {
        synth_model_buf_t sb;
        memset(&sb, 0, sizeof(sb));
        g_rng = 4001U;
        asmie_model_config_t *c = &sb.model.cfg;
        c->arch              = ASMIE_ARCH_DEEPSEEK_MLA;
        c->norm_type         = ASMIE_NORM_RMS;
        c->act_type          = ASMIE_ACT_SWIGLU;
        c->rope_mode         = ASMIE_ROPE_LLAMA;
        c->weight_dtype      = ASMIE_DTYPE_F32;
        c->vocab_size        = 48U;
        c->hidden_size       = 64U;
        c->intermediate_size = 128U;
        c->n_layers          = 2U;
        c->n_heads           = 2U;
        c->n_kv_heads        = 2U;
        c->qk_nope_head_dim  = 16U;
        c->qk_rope_head_dim  = 16U;
        c->head_dim          = 32U;
        c->v_head_dim        = 24U;
        c->kv_lora_rank      = 32U;
        c->q_lora_rank       = 32U;
        c->max_seq_len       = 32U;
        c->rope_dim          = 16U;
        c->rope_freq_base    = 10000.0f;
        c->rope_freq_scale   = 1.0f;
        c->norm_eps          = 1e-5f;

        sb.model.tok_emb    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 48U, 64U, 0.25f);
        sb.model.out_norm_w = make_1d_f32(&sb, 64U, 0.8f, 1.2f);
        sb.model.lm_head    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 48U, 64U, 0.12f);
        sb.model.layers     = (asmie_layer_weights_t *)synth_alloc(&sb, 2U * sizeof(asmie_layer_weights_t));
        for (uint32_t l = 0; l < 2U; l++) {
            asmie_layer_weights_t *lw = &sb.model.layers[l];
            lw->type        = ASMIE_LAYER_MLA_MOE;
            lw->attn_norm_w = make_1d_f32(&sb, 64U, 0.8f, 1.2f);
            lw->wq_a        = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 32U, 64U, 0.12f);
            lw->q_a_norm    = make_1d_f32(&sb, 32U, 0.8f, 1.2f);
            lw->wq_b        = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 2U * 32U, 32U, 0.12f);
            lw->wkv_a       = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 32U + 16U, 64U, 0.12f);
            lw->kv_a_norm   = make_1d_f32(&sb, 32U, 0.8f, 1.2f);
            lw->wkv_b       = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 2U * (16U + 24U), 32U, 0.12f);
            lw->wo          = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 2U * 24U, 0.12f);
            lw->ffn_norm_w  = make_1d_f32(&sb, 64U, 0.8f, 1.2f);
            lw->w_gate      = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 128U, 64U, 0.12f);
            lw->w_up        = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 128U, 64U, 0.12f);
            lw->w_down      = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 128U, 0.08f);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "DeepSeek MLA ctx_create failed (%d)", 0);
        float *logits = NULL;
        for (uint32_t p = 0; p < 5U; p++) {
            CHECK_COND(asmie_eval_token(ctx, (int32_t)(p + 1U), p, &logits) == ASMIE_OK &&
                       all_finite_f32(logits, 48U),
                       "DeepSeek MLA forward failed at pos=%u", p);
        }
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }

    /* 5d. Sparse MoE (4 routed experts, top-2 + 1 shared expert) */
    {
        synth_model_buf_t sb;
        build_dense_llama(&sb, kops, ASMIE_DTYPE_F32, 2U, 64U, 64U, 4U, 2U, 48U, 32U, 5001U);
        sb.model.cfg.arch             = ASMIE_ARCH_MIXTRAL_MOE;
        sb.model.cfg.n_experts        = 4U;
        sb.model.cfg.n_experts_used   = 2U;
        sb.model.cfg.n_shared_experts = 1U;
        sb.model.cfg.expert_ffn_dim   = 64U;
        sb.model.cfg.moe_layer_freq   = 1U;

        for (uint32_t l = 0; l < 2U; l++) {
            asmie_layer_weights_t *lw = &sb.model.layers[l];
            lw->type         = ASMIE_LAYER_MOE_ATTN;
            lw->moe_router_w = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 4U, 64U, 0.2f);
            lw->experts      = (asmie_moe_expert_t *)synth_alloc(&sb, 4U * sizeof(asmie_moe_expert_t));
            for (uint32_t e = 0; e < 4U; e++) {
                lw->experts[e].w_gate = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 64U, 0.12f);
                lw->experts[e].w_up   = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 64U, 0.12f);
                lw->experts[e].w_down = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 64U, 0.12f);
            }
            lw->shared_experts = (asmie_moe_expert_t *)synth_alloc(&sb, sizeof(asmie_moe_expert_t));
            lw->shared_experts[0].w_gate = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 64U, 0.12f);
            lw->shared_experts[0].w_up   = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 64U, 0.12f);
            lw->shared_experts[0].w_down = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 64U, 0.12f);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "Sparse MoE ctx_create failed (%d)", 0);
        float *logits = NULL;
        for (uint32_t p = 0; p < 5U; p++) {
            CHECK_COND(asmie_eval_token(ctx, (int32_t)(p + 3U), p, &logits) == ASMIE_OK &&
                       all_finite_f32(logits, 48U),
                       "Sparse MoE forward failed at pos=%u", p);
        }
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }

    /* 5e. Mamba Selective SSM (linear-time O(1) recurrent state) */
    {
        synth_model_buf_t sb;
        memset(&sb, 0, sizeof(sb));
        g_rng = 6001U;
        asmie_model_config_t *c = &sb.model.cfg;
        c->arch         = ASMIE_ARCH_MAMBA;
        c->norm_type    = ASMIE_NORM_RMS;
        c->act_type     = ASMIE_ACT_SILU;
        c->rope_mode    = ASMIE_ROPE_NONE;
        c->weight_dtype = ASMIE_DTYPE_F32;
        c->vocab_size   = 48U;
        c->hidden_size  = 32U;
        c->n_layers     = 2U;
        c->max_seq_len  = 32U;
        c->norm_eps     = 1e-5f;
        c->ssm_d_state  = 8U;
        c->ssm_d_conv   = 4U;
        c->ssm_dt_rank  = 8U;
        c->ssm_expand   = 2U;
        uint32_t d_inner = c->hidden_size * c->ssm_expand; /* 64 */

        sb.model.tok_emb    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 48U, 32U, 0.25f);
        sb.model.out_norm_w = make_1d_f32(&sb, 32U, 0.8f, 1.2f);
        sb.model.lm_head    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 48U, 32U, 0.15f);
        sb.model.layers     = (asmie_layer_weights_t *)synth_alloc(&sb, 2U * sizeof(asmie_layer_weights_t));
        for (uint32_t l = 0; l < 2U; l++) {
            asmie_layer_weights_t *lw = &sb.model.layers[l];
            lw->type          = ASMIE_LAYER_MAMBA_SSM;
            lw->attn_norm_w   = make_1d_f32(&sb, 32U, 0.8f, 1.2f);
            lw->ssm_in_proj   = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 2U * d_inner, 32U, 0.15f);
            lw->ssm_conv1d_w  = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, d_inner, 4U, 0.25f);
            lw->ssm_conv1d_b  = make_1d_f32(&sb, d_inner, -0.1f, 0.1f);
            lw->ssm_x_proj    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 8U + 2U * 8U, d_inner, 0.15f);
            lw->ssm_dt_proj_w = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, d_inner, 8U, 0.15f);
            lw->ssm_dt_proj_b = make_1d_f32(&sb, d_inner, -2.0f, -0.5f);
            lw->ssm_a_log     = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, d_inner, 8U, 0.5f);
            lw->ssm_d_skip    = make_1d_f32(&sb, d_inner, 0.5f, 1.5f);
            lw->ssm_out_proj  = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 32U, d_inner, 0.12f);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "Mamba SSM ctx_create failed (%d)", 0);
        float *logits = NULL;
        for (uint32_t p = 0; p < 6U; p++) {
            CHECK_COND(asmie_eval_token(ctx, (int32_t)(p + 1U), p, &logits) == ASMIE_OK &&
                       all_finite_f32(logits, 48U),
                       "Mamba SSM forward failed at pos=%u", p);
        }
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }
}

/* ============================================================================
 * 6. Prefill vs Decode, Multi-Thread (1T vs 4T), & Lossless Speculative Decoding
 * ============================================================================ */

static void test_prefill_mt_and_speculative(const asmie_kops_t *kops) {
    printf("  [TEST] Prefill vs Decode (<1e-4), 1T vs 4T (<1e-5), & Lossless Speculative (N-Gram & LayerSkip)...\n");

    synth_model_buf_t sb;
    build_dense_llama(&sb, kops, ASMIE_DTYPE_F32, 4U, 64U, 128U, 4U, 2U, 64U, 64U, 7777U);

    static const int32_t prompt[8] = {5, 11, 23, 37, 5, 11, 23, 37};

    /* 6a. Prefill (asmie_eval_batch) vs token-by-token decode (asmie_eval_token) */
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len      = 64U;
    cp.max_batch_tokens = 16U;
    cp.n_threads        = 1U;

    asmie_ctx_t *ctx_tok = NULL, *ctx_bat = NULL;
    CHECK_COND(asmie_ctx_create(&ctx_tok, &sb.model, &cp) == ASMIE_OK, "ctx_tok create failed (%d)", 0);
    CHECK_COND(asmie_ctx_create(&ctx_bat, &sb.model, &cp) == ASMIE_OK, "ctx_bat create failed (%d)", 0);

    float *l_tok = NULL, *l_bat = NULL;
    for (uint32_t i = 0; i < 8U; i++) {
        CHECK_COND(asmie_eval_token(ctx_tok, prompt[i], i, &l_tok) == ASMIE_OK, "eval_token failed (%u)", i);
    }
    CHECK_COND(asmie_eval_batch(ctx_bat, prompt, 8U, 0U, &l_bat) == ASMIE_OK, "eval_batch failed (%d)", 0);

    float diff_prefill = max_abs_diff(l_tok, l_bat, 64U);
    CHECK_COND(diff_prefill < 1e-4f, "Prefill vs token-by-token logit diff=%.3e (>= 1e-4)", (double)diff_prefill);

    /* Continue decoding 4 more tokens on both and check KV cache consistency! */
    for (uint32_t step = 0; step < 4U; step++) {
        int32_t next_id = asmie_sampler_greedy(l_tok, 64U);
        CHECK_COND(asmie_eval_token(ctx_tok, next_id, 8U + step, &l_tok) == ASMIE_OK, "decode tok failed (%u)", step);
        CHECK_COND(asmie_eval_token(ctx_bat, next_id, 8U + step, &l_bat) == ASMIE_OK, "decode bat failed (%u)", step);
        float d = max_abs_diff(l_tok, l_bat, 64U);
        CHECK_COND(d < 1e-4f, "Post-prefill decode step %u logit diff=%.3e", step, (double)d);
    }

    /* 6b. Multi-thread (1T vs 4T) exact equivalence */
    asmie_ctx_params_t cp4 = cp;
    cp4.n_threads = 4U;
    asmie_ctx_t *ctx_4t = NULL;
    CHECK_COND(asmie_ctx_create(&ctx_4t, &sb.model, &cp4) == ASMIE_OK, "ctx_4t create failed (%d)", 0);
    asmie_ctx_reset_kv(ctx_tok);
    float *l_1t = NULL, *l_4t = NULL;
    for (uint32_t i = 0; i < 8U; i++) {
        CHECK_COND(asmie_eval_token(ctx_tok, prompt[i], i, &l_1t) == ASMIE_OK, "1T eval failed (%u)", i);
        CHECK_COND(asmie_eval_token(ctx_4t,  prompt[i], i, &l_4t) == ASMIE_OK, "4T eval failed (%u)", i);
        float dmt = max_abs_diff(l_1t, l_4t, 64U);
        CHECK_COND(dmt < 1e-5f, "1T vs 4T logit diff=%.3e at pos=%u", (double)dmt, i);
    }

    /* 6c. Lossless Speculative Decoding: Baseline vs N-Gram vs LayerSkip (Greedy BIT-EXACT!) */
    const uint32_t gen_n = 12U;
    int32_t out_base[32], out_ngram[32], out_lskip[32];
    uint32_t n_base = 0, n_ngram = 0, n_lskip = 0;

    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens      = gen_n;
    gp.stop_token_id       = 9999; /* do not stop early */
    gp.sampler.temperature = 0.0f; /* deterministic greedy */

    /* Baseline (no speculation) */
    asmie_ctx_reset_kv(ctx_tok);
    CHECK_COND(asmie_generate_tokens(ctx_tok, prompt, 8U, &gp, out_base, &n_base) == ASMIE_OK &&
               n_base == gen_n,
               "Baseline generate_tokens failed (n=%u)", n_base);

    /* N-Gram Speculative Decoding */
    asmie_ctx_params_t cp_ng = cp;
    cp_ng.spec.mode      = ASMIE_SPEC_NGRAM;
    cp_ng.spec.draft_k   = 4U;
    cp_ng.spec.ngram_min = 2U;
    cp_ng.spec.ngram_max = 4U;
    asmie_ctx_t *ctx_ng = NULL;
    CHECK_COND(asmie_ctx_create(&ctx_ng, &sb.model, &cp_ng) == ASMIE_OK, "ngram ctx_create failed (%d)", 0);
    CHECK_COND(asmie_generate_tokens(ctx_ng, prompt, 8U, &gp, out_ngram, &n_ngram) == ASMIE_OK &&
               n_ngram == gen_n,
               "N-gram generate_tokens failed (n=%u)", n_ngram);
    CHECK_COND(memcmp(out_base, out_ngram, gen_n * sizeof(int32_t)) == 0,
               "N-gram speculative output differed from exact greedy baseline (%d)", 0);

    /* LayerSkip Self-Speculative Decoding (exit layer 2 of 4) */
    asmie_ctx_params_t cp_ls = cp;
    cp_ls.spec.mode             = ASMIE_SPEC_LAYERSKIP;
    cp_ls.spec.draft_k          = 4U;
    cp_ls.spec.draft_exit_layer = 2U;
    asmie_ctx_t *ctx_ls = NULL;
    CHECK_COND(asmie_ctx_create(&ctx_ls, &sb.model, &cp_ls) == ASMIE_OK, "layerskip ctx_create failed (%d)", 0);
    CHECK_COND(asmie_generate_tokens(ctx_ls, prompt, 8U, &gp, out_lskip, &n_lskip) == ASMIE_OK &&
               n_lskip == gen_n,
               "LayerSkip generate_tokens failed (n=%u)", n_lskip);
    CHECK_COND(memcmp(out_base, out_lskip, gen_n * sizeof(int32_t)) == 0,
               "LayerSkip speculative output differed from exact greedy baseline (%d)", 0);
    CHECK_COND(ctx_ls->spec.total_drafted > 0U,
               "LayerSkip never drafted any tokens (total_drafted=%llu)",
               (unsigned long long)ctx_ls->spec.total_drafted);

    printf("    Speculative stats: N-gram drafted=%llu accepted=%llu | LayerSkip drafted=%llu accepted=%llu\n",
           (unsigned long long)ctx_ng->spec.total_drafted,
           (unsigned long long)ctx_ng->spec.total_accepted,
           (unsigned long long)ctx_ls->spec.total_drafted,
           (unsigned long long)ctx_ls->spec.total_accepted);

    asmie_ctx_destroy(ctx_tok);
    asmie_ctx_destroy(ctx_bat);
    asmie_ctx_destroy(ctx_4t);
    asmie_ctx_destroy(ctx_ng);
    asmie_ctx_destroy(ctx_ls);
    synth_free(&sb);
}

/* ============================================================================
 * 7. Extended Architectures & All Quantization Dtypes
 *    (GPT-2, Gemma-2, Phi-3, BitNet ReLU2+RowTQ, MLA q_lora=0, RWKV, Hybrid,
 *     Tied Embeddings, and F16/BF16/Q4_1/Q4_K/Q6_K/TQ1_0/TQ2_0 Forward)
 * ============================================================================ */

static void test_extended_architectures(const asmie_kops_t *kops) {
    printf("  [TEST] Extended Arches (GPT-2, Gemma-2, Phi-3, BitNet ReLU2, MLA q_lora=0, RWKV, Hybrid, All Dtypes)...\n");

    static const int32_t seq[4] = {2, 9, 17, 25};

    /* 7a. GPT-2 (abs pos_emb, LayerNorm, GELU non-gated MLP, QKV/FFN/out biases) */
    {
        synth_model_buf_t sb;
        memset(&sb, 0, sizeof(sb));
        g_rng = 8101U;
        uint32_t H = 64U, FFN = 128U, nh = 4U, V = 48U, S = 32U;
        asmie_model_config_t *c = &sb.model.cfg;
        c->arch              = ASMIE_ARCH_GPT2;
        c->norm_type         = ASMIE_NORM_LAYER;
        c->act_type          = ASMIE_ACT_GELU;
        c->rope_mode         = ASMIE_ROPE_NONE;
        c->weight_dtype      = ASMIE_DTYPE_F32;
        c->flags             = ASMIE_MODEL_FLAG_HAS_POS_EMB |
                               ASMIE_MODEL_FLAG_HAS_QKV_BIAS |
                               ASMIE_MODEL_FLAG_HAS_FFN_BIAS;
        c->vocab_size        = V;
        c->hidden_size       = H;
        c->intermediate_size = FFN;
        c->n_layers          = 2U;
        c->n_heads           = nh;
        c->n_kv_heads        = nh;
        c->head_dim          = H / nh;
        c->v_head_dim        = H / nh;
        c->max_seq_len       = S;
        c->norm_eps          = 1e-5f;

        sb.model.tok_emb    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, V, H, 0.25f);
        sb.model.pos_emb    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, S, H, 0.1f);
        sb.model.out_norm_w = make_1d_f32(&sb, H, 0.8f, 1.2f);
        sb.model.out_norm_b = make_1d_f32(&sb, H, -0.1f, 0.1f);
        sb.model.lm_head    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, V, H, 0.12f);
        sb.model.layers     = (asmie_layer_weights_t *)synth_alloc(&sb, 2U * sizeof(asmie_layer_weights_t));
        for (uint32_t l = 0; l < 2U; l++) {
            asmie_layer_weights_t *lw = &sb.model.layers[l];
            lw->type        = ASMIE_LAYER_DENSE_ATTN;
            lw->attn_norm_w = make_1d_f32(&sb, H, 0.8f, 1.2f);
            lw->attn_norm_b = make_1d_f32(&sb, H, -0.1f, 0.1f);
            lw->wq          = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, H, H, 0.12f);
            lw->wk          = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, H, H, 0.12f);
            lw->wv          = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, H, H, 0.12f);
            lw->wo          = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, H, H, 0.12f);
            lw->bq          = make_1d_f32(&sb, H, -0.1f, 0.1f);
            lw->bk          = make_1d_f32(&sb, H, -0.1f, 0.1f);
            lw->bv          = make_1d_f32(&sb, H, -0.1f, 0.1f);
            lw->bo          = make_1d_f32(&sb, H, -0.1f, 0.1f);
            lw->ffn_norm_w  = make_1d_f32(&sb, H, 0.8f, 1.2f);
            lw->ffn_norm_b  = make_1d_f32(&sb, H, -0.1f, 0.1f);
            /* Non-gated MLP: w_gate intentionally empty, w_up + w_down + biases */
            lw->w_up        = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, FFN, H, 0.12f);
            lw->b_up        = make_1d_f32(&sb, FFN, -0.1f, 0.1f);
            lw->w_down      = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, H, FFN, 0.08f);
            lw->b_down      = make_1d_f32(&sb, H, -0.1f, 0.1f);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = S; cp.max_batch_tokens = 8U; cp.n_threads = 1U;
        asmie_ctx_t *ct = NULL, *cb = NULL;
        CHECK_COND(asmie_ctx_create(&ct, &sb.model, &cp) == ASMIE_OK, "GPT-2 ct create failed (%d)", 0);
        CHECK_COND(asmie_ctx_create(&cb, &sb.model, &cp) == ASMIE_OK, "GPT-2 cb create failed (%d)", 0);
        float *lt = NULL, *lb = NULL;
        for (uint32_t i = 0; i < 4U; i++) {
            CHECK_COND(asmie_eval_token(ct, seq[i], i, &lt) == ASMIE_OK && all_finite_f32(lt, V),
                       "GPT-2 eval_token failed at %u", i);
        }
        CHECK_COND(asmie_eval_batch(cb, seq, 4U, 0U, &lb) == ASMIE_OK && all_finite_f32(lb, V),
                   "GPT-2 eval_batch failed (%d)", 0);
        CHECK_COND(max_abs_diff(lt, lb, V) < 1e-4f,
                   "GPT-2 prefill vs decode diff=%.3e", (double)max_abs_diff(lt, lb, V));
        asmie_ctx_destroy(ct);
        asmie_ctx_destroy(cb);
        synth_free(&sb);
    }

    /* 7b. Gemma-2 (RMSNorm+1, GeGLU, SCALE_EMB, attn & final logit softcap, post-norms) */
    {
        synth_model_buf_t sb;
        build_dense_llama(&sb, kops, ASMIE_DTYPE_F32, 2U, 64U, 128U, 4U, 2U, 48U, 32U, 8201U);
        asmie_model_config_t *c = &sb.model.cfg;
        c->arch                = ASMIE_ARCH_GEMMA;
        c->norm_type           = ASMIE_NORM_RMS_GEMMA;
        c->act_type            = ASMIE_ACT_GEGLU;
        c->flags              |= ASMIE_MODEL_FLAG_SCALE_EMB;
        c->attn_logit_softcap  = 50.0f;
        c->final_logit_softcap = 10.0f;
        /* Boost lm_head slightly so softcap actively clamps logits */
        float *lm = (float *)sb.model.lm_head.data;
        for (size_t i = 0; i < 48U * 64U; i++) lm[i] *= 8.0f;
        for (uint32_t l = 0; l < 2U; l++) {
            sb.model.layers[l].attn_sub_norm_w = make_1d_f32(&sb, 64U, -0.1f, 0.2f);
            sb.model.layers[l].ffn_sub_norm_w  = make_1d_f32(&sb, 128U, -0.1f, 0.2f);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.max_batch_tokens = 8U; cp.n_threads = 1U;
        asmie_ctx_t *ct = NULL, *cb = NULL;
        CHECK_COND(asmie_ctx_create(&ct, &sb.model, &cp) == ASMIE_OK, "Gemma-2 ct create failed (%d)", 0);
        CHECK_COND(asmie_ctx_create(&cb, &sb.model, &cp) == ASMIE_OK, "Gemma-2 cb create failed (%d)", 0);
        float *lt = NULL, *lb = NULL;
        for (uint32_t i = 0; i < 4U; i++) {
            CHECK_COND(asmie_eval_token(ct, seq[i], i, &lt) == ASMIE_OK && all_finite_f32(lt, 48U),
                       "Gemma-2 eval_token failed at %u", i);
        }
        CHECK_COND(asmie_eval_batch(cb, seq, 4U, 0U, &lb) == ASMIE_OK && all_finite_f32(lb, 48U),
                   "Gemma-2 eval_batch failed (%d)", 0);
        int cap_ok = 1;
        for (uint32_t i = 0; i < 48U; i++) {
            if (fabsf(lt[i]) > 10.001f || fabsf(lb[i]) > 10.001f) cap_ok = 0;
        }
        CHECK_MSG(cap_ok, "Gemma-2 final_logit_softcap=10.0 did not bound output logits");
        CHECK_COND(max_abs_diff(lt, lb, 48U) < 1e-4f,
                   "Gemma-2 prefill vs decode diff=%.3e", (double)max_abs_diff(lt, lb, 48U));
        asmie_ctx_destroy(ct);
        asmie_ctx_destroy(cb);
        synth_free(&sb);
    }

    /* 7c. Phi-3 (fused wqkv + bqkv, partial NeoX RoPE rope_dim = head_dim / 2) */
    {
        synth_model_buf_t sb;
        build_dense_llama(&sb, kops, ASMIE_DTYPE_F32, 2U, 64U, 128U, 4U, 2U, 48U, 32U, 8301U);
        asmie_model_config_t *c = &sb.model.cfg;
        c->arch      = ASMIE_ARCH_PHI3;
        c->rope_mode = ASMIE_ROPE_NEOX;
        c->rope_dim  = c->head_dim / 2U; /* partial RoPE */
        c->flags    |= ASMIE_MODEL_FLAG_HAS_QKV_BIAS;
        uint32_t qkv_out = c->n_heads * c->head_dim + 2U * c->n_kv_heads * c->head_dim;
        for (uint32_t l = 0; l < 2U; l++) {
            asmie_layer_weights_t *lw = &sb.model.layers[l];
            memset(&lw->wq, 0, sizeof(lw->wq));
            memset(&lw->wk, 0, sizeof(lw->wk));
            memset(&lw->wv, 0, sizeof(lw->wv));
            lw->wqkv = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, qkv_out, 64U, 0.12f);
            lw->bqkv = make_1d_f32(&sb, qkv_out, -0.05f, 0.05f);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.max_batch_tokens = 8U; cp.n_threads = 1U;
        asmie_ctx_t *ct = NULL, *cb = NULL;
        CHECK_COND(asmie_ctx_create(&ct, &sb.model, &cp) == ASMIE_OK, "Phi-3 ct create failed (%d)", 0);
        CHECK_COND(asmie_ctx_create(&cb, &sb.model, &cp) == ASMIE_OK, "Phi-3 cb create failed (%d)", 0);
        float *lt = NULL, *lb = NULL;
        for (uint32_t i = 0; i < 4U; i++) {
            CHECK_COND(asmie_eval_token(ct, seq[i], i, &lt) == ASMIE_OK && all_finite_f32(lt, 48U),
                       "Phi-3 eval_token failed at %u", i);
        }
        CHECK_COND(asmie_eval_batch(cb, seq, 4U, 0U, &lb) == ASMIE_OK && all_finite_f32(lb, 48U),
                   "Phi-3 eval_batch failed (%d)", 0);
        CHECK_COND(max_abs_diff(lt, lb, 48U) < 1e-4f,
                   "Phi-3 prefill vs decode diff=%.3e", (double)max_abs_diff(lt, lb, 48U));
        asmie_ctx_destroy(ct);
        asmie_ctx_destroy(cb);
        synth_free(&sb);
    }

    /* 7d. BitNet SubLN + ReLU2 + Row-Major TQ1_58 + Tied Embeddings */
    {
        synth_model_buf_t sb;
        build_dense_llama(&sb, kops, ASMIE_DTYPE_TQ1_58, 2U, 128U, 256U, 4U, 2U, 48U, 32U, 8401U);
        sb.model.cfg.arch      = ASMIE_ARCH_BITNET;
        sb.model.cfg.norm_type = ASMIE_NORM_SUBLN;
        sb.model.cfg.act_type  = ASMIE_ACT_RELU2;
        sb.model.cfg.flags    |= ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
        memset(&sb.model.lm_head, 0, sizeof(sb.model.lm_head)); /* must alias tok_emb */
        for (uint32_t l = 0; l < 2U; l++) {
            sb.model.layers[l].attn_sub_norm_w = make_1d_f32(&sb, 128U, 0.8f, 1.2f);
            sb.model.layers[l].ffn_sub_norm_w  = make_1d_f32(&sb, 256U, 0.8f, 1.2f);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "BitNet ReLU2+RowTQ create failed (%d)", 0);
        float *logits = NULL;
        for (uint32_t i = 0; i < 4U; i++) {
            CHECK_COND(asmie_eval_token(ctx, seq[i], i, &logits) == ASMIE_OK && all_finite_f32(logits, 48U),
                       "BitNet ReLU2+RowTQ+Tied forward failed at %u", i);
        }
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }

    /* 7e. DeepSeek MLA with q_lora_rank == 0 (direct wq, no wq_a/wq_b) */
    {
        synth_model_buf_t sb;
        memset(&sb, 0, sizeof(sb));
        g_rng = 8501U;
        asmie_model_config_t *c = &sb.model.cfg;
        c->arch              = ASMIE_ARCH_DEEPSEEK_MLA;
        c->norm_type         = ASMIE_NORM_RMS;
        c->act_type          = ASMIE_ACT_SWIGLU;
        c->rope_mode         = ASMIE_ROPE_LLAMA;
        c->weight_dtype      = ASMIE_DTYPE_F32;
        c->vocab_size        = 48U;
        c->hidden_size       = 64U;
        c->intermediate_size = 128U;
        c->n_layers          = 2U;
        c->n_heads           = 2U;
        c->n_kv_heads        = 2U;
        c->qk_nope_head_dim  = 16U;
        c->qk_rope_head_dim  = 16U;
        c->head_dim          = 32U;
        c->v_head_dim        = 24U;
        c->kv_lora_rank      = 32U;
        c->q_lora_rank       = 0U; /* Direct wq! */
        c->max_seq_len       = 32U;
        c->rope_dim          = 16U;
        c->rope_freq_base    = 10000.0f;
        c->rope_freq_scale   = 1.0f;
        c->norm_eps          = 1e-5f;

        sb.model.tok_emb    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 48U, 64U, 0.25f);
        sb.model.out_norm_w = make_1d_f32(&sb, 64U, 0.8f, 1.2f);
        sb.model.lm_head    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 48U, 64U, 0.12f);
        sb.model.layers     = (asmie_layer_weights_t *)synth_alloc(&sb, 2U * sizeof(asmie_layer_weights_t));
        for (uint32_t l = 0; l < 2U; l++) {
            asmie_layer_weights_t *lw = &sb.model.layers[l];
            lw->type        = ASMIE_LAYER_MLA_MOE;
            lw->attn_norm_w = make_1d_f32(&sb, 64U, 0.8f, 1.2f);
            lw->wq          = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 2U * 32U, 64U, 0.12f);
            lw->wkv_a       = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 32U + 16U, 64U, 0.12f);
            lw->kv_a_norm   = make_1d_f32(&sb, 32U, 0.8f, 1.2f);
            lw->wkv_b       = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 2U * (16U + 24U), 32U, 0.12f);
            lw->wo          = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 2U * 24U, 0.12f);
            lw->ffn_norm_w  = make_1d_f32(&sb, 64U, 0.8f, 1.2f);
            lw->w_gate      = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 128U, 64U, 0.12f);
            lw->w_up        = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 128U, 64U, 0.12f);
            lw->w_down      = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 64U, 128U, 0.08f);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "MLA q_lora=0 create failed (%d)", 0);
        float *logits = NULL;
        for (uint32_t i = 0; i < 4U; i++) {
            CHECK_COND(asmie_eval_token(ctx, seq[i], i, &logits) == ASMIE_OK && all_finite_f32(logits, 48U),
                       "MLA q_lora=0 forward failed at %u", i);
        }
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }

    /* 7f. RWKV SSM (ASMIE_ARCH_RWKV, ASMIE_LAYER_RWKV_SSM) */
    {
        synth_model_buf_t sb;
        memset(&sb, 0, sizeof(sb));
        g_rng = 8601U;
        asmie_model_config_t *c = &sb.model.cfg;
        c->arch         = ASMIE_ARCH_RWKV;
        c->norm_type    = ASMIE_NORM_RMS;
        c->act_type     = ASMIE_ACT_SILU;
        c->rope_mode    = ASMIE_ROPE_NONE;
        c->weight_dtype = ASMIE_DTYPE_F32;
        c->vocab_size   = 48U;
        c->hidden_size  = 32U;
        c->n_layers     = 2U;
        c->max_seq_len  = 32U;
        c->norm_eps     = 1e-5f;
        c->ssm_d_state  = 8U;
        c->ssm_d_conv   = 4U;
        c->ssm_dt_rank  = 8U;
        c->ssm_expand   = 2U;
        uint32_t d_inner = c->hidden_size * c->ssm_expand;

        sb.model.tok_emb    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 48U, 32U, 0.25f);
        sb.model.out_norm_w = make_1d_f32(&sb, 32U, 0.8f, 1.2f);
        sb.model.lm_head    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 48U, 32U, 0.15f);
        sb.model.layers     = (asmie_layer_weights_t *)synth_alloc(&sb, 2U * sizeof(asmie_layer_weights_t));
        for (uint32_t l = 0; l < 2U; l++) {
            asmie_layer_weights_t *lw = &sb.model.layers[l];
            lw->type          = ASMIE_LAYER_RWKV_SSM;
            lw->attn_norm_w   = make_1d_f32(&sb, 32U, 0.8f, 1.2f);
            lw->ssm_in_proj   = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 2U * d_inner, 32U, 0.15f);
            lw->ssm_conv1d_w  = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, d_inner, 4U, 0.25f);
            lw->ssm_conv1d_b  = make_1d_f32(&sb, d_inner, -0.1f, 0.1f);
            lw->ssm_x_proj    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 8U + 2U * 8U, d_inner, 0.15f);
            lw->ssm_dt_proj_w = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, d_inner, 8U, 0.15f);
            lw->ssm_dt_proj_b = make_1d_f32(&sb, d_inner, -2.0f, -0.5f);
            lw->ssm_a_log     = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, d_inner, 8U, 0.5f);
            lw->ssm_d_skip    = make_1d_f32(&sb, d_inner, 0.5f, 1.5f);
            lw->ssm_out_proj  = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 32U, d_inner, 0.12f);
        }

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "RWKV SSM create failed (%d)", 0);
        float *logits = NULL;
        for (uint32_t i = 0; i < 6U; i++) {
            CHECK_COND(asmie_eval_token(ctx, seq[i % 4U], i, &logits) == ASMIE_OK && all_finite_f32(logits, 48U),
                       "RWKV SSM forward failed at %u", i);
        }
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }

    /* 7g. Hybrid Attention + Mamba SSM (layer 0 = DENSE_ATTN, layer 1 = MAMBA_SSM) */
    {
        synth_model_buf_t sb;
        build_dense_llama(&sb, kops, ASMIE_DTYPE_F32, 2U, 32U, 64U, 2U, 2U, 48U, 32U, 8701U);
        asmie_model_config_t *c = &sb.model.cfg;
        c->arch        = ASMIE_ARCH_HYBRID;
        c->ssm_d_state = 8U;
        c->ssm_d_conv  = 4U;
        c->ssm_dt_rank = 8U;
        c->ssm_expand  = 2U;
        uint32_t d_inner = 64U;
        asmie_layer_weights_t *l1 = &sb.model.layers[1];
        memset(l1, 0, sizeof(*l1));
        l1->type          = ASMIE_LAYER_MAMBA_SSM;
        l1->attn_norm_w   = make_1d_f32(&sb, 32U, 0.8f, 1.2f);
        l1->ssm_in_proj   = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 2U * d_inner, 32U, 0.15f);
        l1->ssm_conv1d_w  = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, d_inner, 4U, 0.25f);
        l1->ssm_conv1d_b  = make_1d_f32(&sb, d_inner, -0.1f, 0.1f);
        l1->ssm_x_proj    = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 8U + 2U * 8U, d_inner, 0.15f);
        l1->ssm_dt_proj_w = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, d_inner, 8U, 0.15f);
        l1->ssm_dt_proj_b = make_1d_f32(&sb, d_inner, -2.0f, -0.5f);
        l1->ssm_a_log     = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, d_inner, 8U, 0.5f);
        l1->ssm_d_skip    = make_1d_f32(&sb, d_inner, 0.5f, 1.5f);
        l1->ssm_out_proj  = make_2d_weight(&sb, kops, ASMIE_DTYPE_F32, 32U, d_inner, 0.12f);

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "Hybrid Attn+SSM create failed (%d)", 0);
        float *logits = NULL;
        for (uint32_t i = 0; i < 4U; i++) {
            CHECK_COND(asmie_eval_token(ctx, seq[i], i, &logits) == ASMIE_OK && all_finite_f32(logits, 48U),
                       "Hybrid Attn+SSM forward failed at %u", i);
        }
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }

    /* 7h. Dense forward pass across ALL remaining weight dtypes (F16/BF16/Q4_1/Q4_K/Q6_K/TQ1_0/TQ2_0) */
    {
        static const asmie_dtype_t extra_dts[] = {
            ASMIE_DTYPE_F16, ASMIE_DTYPE_BF16, ASMIE_DTYPE_Q4_1,
            ASMIE_DTYPE_Q4_K, ASMIE_DTYPE_Q6_K, ASMIE_DTYPE_TQ1_0, ASMIE_DTYPE_TQ2_0
        };
        for (size_t di = 0; di < sizeof(extra_dts) / sizeof(extra_dts[0]); di++) {
            synth_model_buf_t sb;
            /* Use H=256, FFN=256 so 256-elem superblocks (Q4_K/Q6_K/TQ1_0/TQ2_0) divide cleanly */
            build_dense_llama(&sb, kops, extra_dts[di], 1U, 256U, 256U, 4U, 2U, 32U, 16U, 8800U + di);
            asmie_ctx_params_t cp = asmie_ctx_default_params();
            cp.max_seq_len = 16U; cp.n_threads = 1U;
            asmie_ctx_t *ctx = NULL;
            CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK,
                       "Dense %s ctx_create failed", asmie_dtype_name(extra_dts[di]));
            float *logits = NULL;
            for (uint32_t p = 0; p < 3U; p++) {
                CHECK_COND(asmie_eval_token(ctx, (int32_t)(p + 1U), p, &logits) == ASMIE_OK &&
                           all_finite_f32(logits, 32U),
                           "Dense %s forward failed at pos=%u", asmie_dtype_name(extra_dts[di]), p);
            }
            asmie_ctx_destroy(ctx);
            synth_free(&sb);
        }
    }
}

/* ============================================================================
 * 8. Out-of-Core Layer Streaming (`stream_layers=1`) vs `mmap` Bit-Exactness
 * ============================================================================ */

static void test_out_of_core_streaming(const asmie_kops_t *kops) {
    printf("  [TEST] Out-of-core layer streaming (`stream_layers=1`) vs `mmap` bit-exactness...\n");

    static const asmie_dtype_t sdts[2] = { ASMIE_DTYPE_F32, ASMIE_DTYPE_Q8_0 };
    static const int32_t toks[6] = {3, 14, 27, 8, 41, 19};

    for (size_t di = 0; di < 2U; di++) {
        synth_model_buf_t sb;
        build_dense_llama(&sb, kops, sdts[di], 2U, 64U, 128U, 4U, 2U, 64U, 32U, 9100U + di);

        char tmp_path[] = "/tmp/asmie_stream_test_XXXXXX";
        int fd = mkstemp(tmp_path);
        CHECK_COND(fd >= 0, "mkstemp failed (%d)", fd);
        if (fd >= 0) close(fd);

        asmie_status_t est = asmie_native_export_file(&sb.model, tmp_path, 64U,
                                                      ASMIE_FILE_FLAG_XIP_READY | ASMIE_FILE_FLAG_HAS_CRC32);
        CHECK_COND(est == ASMIE_OK, "export(%s) for streaming test failed (%d)",
                   asmie_dtype_name(sdts[di]), (int)est);

        asmie_model_t m_mmap, m_stream;
        memset(&m_mmap, 0, sizeof(m_mmap));
        memset(&m_stream, 0, sizeof(m_stream));

        asmie_load_options_t lo_m = asmie_load_default_options();
        lo_m.use_mmap = 1U; lo_m.stream_layers = 0U; lo_m.verify_crc = 1U;
        CHECK_COND(asmie_model_load_file(&m_mmap, tmp_path, &lo_m) == ASMIE_OK,
                   "mmap load(%s) failed", asmie_dtype_name(sdts[di]));

        asmie_load_options_t lo_s = asmie_load_default_options();
        lo_s.use_mmap = 0U; lo_s.stream_layers = 1U; lo_s.verify_crc = 1U;
        CHECK_COND(asmie_model_load_file(&m_stream, tmp_path, &lo_s) == ASMIE_OK,
                   "stream_layers load(%s) failed", asmie_dtype_name(sdts[di]));

        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 32U; cp.max_batch_tokens = 8U; cp.n_threads = 1U;
        asmie_ctx_t *cm = NULL, *cs = NULL;
        CHECK_COND(asmie_ctx_create(&cm, &m_mmap, &cp) == ASMIE_OK, "mmap ctx create failed (%d)", 0);
        CHECK_COND(asmie_ctx_create(&cs, &m_stream, &cp) == ASMIE_OK, "stream ctx create failed (%d)", 0);

        float *lm = NULL, *ls = NULL;
        for (uint32_t i = 0; i < 6U; i++) {
            CHECK_COND(asmie_eval_token(cm, toks[i], i, &lm) == ASMIE_OK, "mmap eval failed (%u)", i);
            CHECK_COND(asmie_eval_token(cs, toks[i], i, &ls) == ASMIE_OK, "stream eval failed (%u)", i);
            float d = max_abs_diff(lm, ls, 64U);
            CHECK_COND(d < 1e-6f, "stream vs mmap (%s) pos=%u diff=%.3e",
                       asmie_dtype_name(sdts[di]), i, (double)d);
        }
        CHECK_COND(cs->perf.bytes_streamed > 0U,
                   "stream_layers(%s) recorded bytes_streamed==0", asmie_dtype_name(sdts[di]));

        asmie_ctx_destroy(cm);
        asmie_ctx_destroy(cs);
        asmie_model_free(&m_mmap);
        asmie_model_free(&m_stream);
        unlink(tmp_path);
        synth_free(&sb);
    }
}

/* ============================================================================
 * 9. Multi-Lap Sink-Ring Wrap + Speculative Rollback + External Draft Model
 * ============================================================================ */

static void test_sink_ring_and_draft_model_spec(const asmie_kops_t *kops) {
    printf("  [TEST] Multi-lap Sink-Ring Speculative Rollback & External Draft Model (`ASMIE_SPEC_DRAFT_MODEL`)...\n");

    synth_model_buf_t sb_tgt, sb_drf;
    build_dense_llama(&sb_tgt, kops, ASMIE_DTYPE_F32, 4U, 64U, 128U, 4U, 2U, 64U, 64U, 9301U);
    build_dense_llama(&sb_drf, kops, ASMIE_DTYPE_F32, 1U, 64U, 128U, 4U, 2U, 64U, 64U, 9302U);

    static const int32_t prompt[8] = {4, 12, 20, 28, 4, 12, 20, 28};
    const uint32_t gen_n = 24U; /* crosses max_seq_len=12 twice (3+ ring laps)! */

    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens      = gen_n;
    gp.stop_token_id       = 9999;
    gp.sampler.temperature = 0.0f;

    /* 9a. Multi-lap sink-ring (max_seq_len=12, sink_len=4, ring_cap=8):
     *     Baseline vs N-Gram vs LayerSkip across wrap boundaries */
    asmie_ctx_params_t cp_ring = asmie_ctx_default_params();
    cp_ring.max_seq_len      = 12U;
    cp_ring.kv_sink_len      = 4U;
    cp_ring.max_batch_tokens = 8U;
    cp_ring.n_threads        = 1U;
    cp_ring.kv_dtype         = ASMIE_DTYPE_F32;

    int32_t out_base[32], out_ng[32], out_ls[32];
    uint32_t n_base = 0, n_ng = 0, n_ls = 0;

    asmie_ctx_t *cb = NULL, *cng = NULL, *cls = NULL;
    CHECK_COND(asmie_ctx_create(&cb, &sb_tgt.model, &cp_ring) == ASMIE_OK, "ring base create failed (%d)", 0);
    CHECK_COND(asmie_generate_tokens(cb, prompt, 8U, &gp, out_base, &n_base) == ASMIE_OK && n_base == gen_n,
               "ring baseline gen failed (n=%u)", n_base);

    asmie_ctx_params_t cp_ng = cp_ring;
    cp_ng.spec.mode = ASMIE_SPEC_NGRAM; cp_ng.spec.draft_k = 4U;
    cp_ng.spec.ngram_min = 2U; cp_ng.spec.ngram_max = 4U;
    CHECK_COND(asmie_ctx_create(&cng, &sb_tgt.model, &cp_ng) == ASMIE_OK, "ring ngram create failed (%d)", 0);
    CHECK_COND(asmie_generate_tokens(cng, prompt, 8U, &gp, out_ng, &n_ng) == ASMIE_OK && n_ng == gen_n,
               "ring ngram gen failed (n=%u)", n_ng);
    CHECK_COND(memcmp(out_base, out_ng, gen_n * sizeof(int32_t)) == 0,
               "Multi-lap sink-ring N-gram speculative diverged from greedy baseline (%d)", 0);

    asmie_ctx_params_t cp_ls = cp_ring;
    cp_ls.spec.mode = ASMIE_SPEC_LAYERSKIP; cp_ls.spec.draft_k = 4U; cp_ls.spec.draft_exit_layer = 2U;
    CHECK_COND(asmie_ctx_create(&cls, &sb_tgt.model, &cp_ls) == ASMIE_OK, "ring lskip create failed (%d)", 0);
    CHECK_COND(asmie_generate_tokens(cls, prompt, 8U, &gp, out_ls, &n_ls) == ASMIE_OK && n_ls == gen_n,
               "ring lskip gen failed (n=%u)", n_ls);
    CHECK_COND(memcmp(out_base, out_ls, gen_n * sizeof(int32_t)) == 0,
               "Multi-lap sink-ring LayerSkip speculative diverged from greedy baseline (%d)", 0);

    asmie_ctx_destroy(cb);
    asmie_ctx_destroy(cng);
    asmie_ctx_destroy(cls);

    /* 9b. External Draft Model (`ASMIE_SPEC_DRAFT_MODEL`) & `draft_k == 0` edge case */
    asmie_ctx_params_t cp_lin = asmie_ctx_default_params();
    cp_lin.max_seq_len = 64U; cp_lin.max_batch_tokens = 8U; cp_lin.n_threads = 1U;
    const uint32_t gen_lin = 12U;
    gp.max_new_tokens = gen_lin;

    int32_t lin_base[32], lin_drf[32], lin_k0[32];
    uint32_t nl_base = 0, nl_drf = 0, nl_k0 = 0;

    asmie_ctx_t *clb = NULL, *cld = NULL, *clk0 = NULL;
    CHECK_COND(asmie_ctx_create(&clb, &sb_tgt.model, &cp_lin) == ASMIE_OK, "lin base create failed (%d)", 0);
    CHECK_COND(asmie_generate_tokens(clb, prompt, 8U, &gp, lin_base, &nl_base) == ASMIE_OK && nl_base == gen_lin,
               "lin base gen failed (%u)", nl_base);

    asmie_ctx_params_t cp_dm = cp_lin;
    cp_dm.spec.mode             = ASMIE_SPEC_DRAFT_MODEL;
    cp_dm.spec.draft_k          = 4U;
    cp_dm.spec.draft_exit_layer = 2U;
    cp_dm.spec.draft_model      = &sb_drf.model;
    CHECK_COND(asmie_ctx_create(&cld, &sb_tgt.model, &cp_dm) == ASMIE_OK, "draft_model create failed (%d)", 0);
    CHECK_COND(asmie_generate_tokens(cld, prompt, 8U, &gp, lin_drf, &nl_drf) == ASMIE_OK && nl_drf == gen_lin,
               "draft_model gen failed (%u)", nl_drf);
    CHECK_COND(memcmp(lin_base, lin_drf, gen_lin * sizeof(int32_t)) == 0,
               "ASMIE_SPEC_DRAFT_MODEL diverged from greedy baseline (%d)", 0);

    /* draft_k == 0 edge case must cleanly match baseline */
    asmie_ctx_params_t cp_k0 = cp_lin;
    cp_k0.spec.mode = ASMIE_SPEC_LAYERSKIP; cp_k0.spec.draft_k = 0U; cp_k0.spec.draft_exit_layer = 2U;
    CHECK_COND(asmie_ctx_create(&clk0, &sb_tgt.model, &cp_k0) == ASMIE_OK, "draft_k=0 create failed (%d)", 0);
    CHECK_COND(asmie_generate_tokens(clk0, prompt, 8U, &gp, lin_k0, &nl_k0) == ASMIE_OK && nl_k0 == gen_lin,
               "draft_k=0 gen failed (%u)", nl_k0);
    CHECK_COND(memcmp(lin_base, lin_k0, gen_lin * sizeof(int32_t)) == 0,
               "draft_k=0 diverged from greedy baseline (%d)", 0);

    asmie_ctx_destroy(clb);
    asmie_ctx_destroy(cld);
    asmie_ctx_destroy(clk0);
    synth_free(&sb_tgt);
    synth_free(&sb_drf);
}

/* ============================================================================
 * 10. WordPiece Tokenizer & Tokenizer Edge Cases (Empty, Invalid UTF-8, Bounds)
 * ============================================================================ */

static void test_tokenizer_wordpiece_and_edges(void) {
    printf("  [TEST] WordPiece Tokenizer & Edge Cases (Empty, Invalid UTF-8, Truncation, Bounds)...\n");

    static const char *wp_pieces[] = {
        "[UNK]", "[CLS]", "[SEP]",
        "play", "##ing", "##er", "un", "##able", "hello", "world"
    };
    const uint32_t V = (uint32_t)(sizeof(wp_pieces) / sizeof(wp_pieces[0]));
    char blob[256];
    uint32_t offs[16];
    uint16_t lens[16];
    uint32_t cur = 0;
    for (uint32_t i = 0; i < V; i++) {
        size_t l = strlen(wp_pieces[i]);
        offs[i] = cur;
        lens[i] = (uint16_t)l;
        memcpy(blob + cur, wp_pieces[i], l + 1U);
        cur += (uint32_t)(l + 1U);
    }

    asmie_tokenizer_t tok;
    memset(&tok, 0, sizeof(tok));
    tok.type              = ASMIE_TOK_WORDPIECE;
    tok.vocab_size        = V;
    tok.unk_id            = 0;
    tok.bos_id            = 1;
    tok.eos_id            = 2;
    tok.string_blob       = blob;
    tok.string_blob_bytes = cur;
    tok.token_offsets     = offs;
    tok.token_lens        = lens;

    int32_t ids[32];
    size_t n = 0;
    const char *text = "playing player unable hello world xyz";
    CHECK_COND(asmie_tokenize(&tok, text, strlen(text), ids, 32U, &n, false) == ASMIE_OK,
               "WordPiece tokenize failed (%zu)", n);
    /* Expect: play(3), ##ing(4), play(3), ##er(5), un(6), ##able(7), hello(8), world(9), [UNK](0) */
    CHECK_COND(n == 9U && ids[0] == 3 && ids[1] == 4 && ids[2] == 3 && ids[3] == 5 &&
               ids[4] == 6 && ids[5] == 7 && ids[6] == 8 && ids[7] == 9 && ids[8] == 0,
               "WordPiece IDs mismatch (n=%zu: %d,%d,%d,%d,%d,%d,%d,%d,%d)",
               n, ids[0], ids[1], ids[2], ids[3], ids[4], ids[5], ids[6], ids[7], ids[8]);

    /* Detokenize WordPiece ##ing -> "ing" */
    char dbuf[32];
    size_t dlen = 0;
    CHECK_COND(asmie_detokenize(&tok, 4, dbuf, sizeof(dbuf), &dlen) == ASMIE_OK &&
               dlen == 3U && memcmp(dbuf, "ing", 3U) == 0,
               "WordPiece detokenize '##ing' failed (len=%zu)", dlen);

    /* Edge: empty string (with & without BOS) */
    n = 99U;
    CHECK_COND(asmie_tokenize(&tok, "", 0U, ids, 32U, &n, false) == ASMIE_OK && n == 0U,
               "Empty string tokenize(add_bos=false) expected n=0, got %zu", n);
    CHECK_COND(asmie_tokenize(&tok, "", 0U, ids, 32U, &n, true) == ASMIE_OK && n == 1U && ids[0] == 1,
               "Empty string tokenize(add_bos=true) expected [bos], got n=%zu id0=%d", n, ids[0]);

    /* Edge: invalid / truncated UTF-8 bytes must not crash or hang */
    const char bad_utf8[6] = { (char)0xFF, (char)0xFE, (char)0xC3, (char)0x80, (char)0xE2, (char)0x82 };
    CHECK_COND(asmie_tokenize(&tok, bad_utf8, sizeof(bad_utf8), ids, 32U, &n, false) == ASMIE_OK,
               "WordPiece invalid UTF-8 tokenize failed (%zu)", n);

    asmie_tokenizer_t tok_bpe = tok;
    tok_bpe.type = ASMIE_TOK_BPE;
    CHECK_COND(asmie_tokenize(&tok_bpe, bad_utf8, sizeof(bad_utf8), ids, 32U, &n, false) == ASMIE_OK,
               "BPE invalid UTF-8 tokenize failed (%zu)", n);

    /* Edge: max_ids = 0 / small buffer returns ASMIE_ERR_BOUNDS */
    CHECK_COND(asmie_tokenize(&tok, "hello", 5U, ids, 0U, &n, false) == ASMIE_ERR_BOUNDS,
               "tokenize(max_ids=0) did not return ASMIE_ERR_BOUNDS (%d)", 0);
    CHECK_COND(asmie_tokenize(&tok, "hello world", 11U, ids, 1U, &n, false) == ASMIE_ERR_BOUNDS,
               "tokenize(max_ids=1 for 2 tokens) did not return ASMIE_ERR_BOUNDS (%d)", 0);

    /* Edge: detokenize out-of-range token_id, out_cap=0, vocab_size=0, NULL args */
    CHECK_COND(asmie_detokenize(&tok, -1, dbuf, sizeof(dbuf), &dlen) != ASMIE_OK,
               "detokenize(-1) should fail (%d)", 0);
    CHECK_COND(asmie_detokenize(&tok, 99999, dbuf, sizeof(dbuf), &dlen) != ASMIE_OK,
               "detokenize(99999) should fail (%d)", 0);
    CHECK_COND(asmie_detokenize(&tok, 3, dbuf, 0U, &dlen) != ASMIE_OK,
               "detokenize(out_cap=0) should fail (%d)", 0);
    CHECK_COND(asmie_tokenize(NULL, "hi", 2U, ids, 8U, &n, false) == ASMIE_ERR_INVALID_ARG,
               "tokenize(NULL) should return INVALID_ARG (%d)", 0);

    asmie_tokenizer_t tok_empty;
    memset(&tok_empty, 0, sizeof(tok_empty));
    tok_empty.type = ASMIE_TOK_SPM;
    tok_empty.vocab_size = 0U;
    CHECK_COND(asmie_detokenize(&tok_empty, 0, dbuf, sizeof(dbuf), &dlen) != ASMIE_OK,
               "detokenize on vocab_size=0 should fail (%d)", 0);
}

/* ============================================================================
 * 11. Sampler, Arena, Alignment & Threadpool Edge Cases
 * ============================================================================ */

typedef struct tp_sum_ctx_s {
    uint32_t *flags;
    size_t    n;
} tp_sum_ctx_t;

static void tp_mark_worker(uint32_t tid, uint32_t nt, size_t start, size_t end, void *uctx) {
    ASMIE_UNUSED(tid);
    ASMIE_UNUSED(nt);
    tp_sum_ctx_t *c = (tp_sum_ctx_t *)uctx;
    for (size_t i = start; i < end; i++) {
        c->flags[i] = 1U;
    }
}

static void test_edge_sampler_arena_tp(const asmie_kops_t *kops) {
    printf("  [TEST] Sampler, Arena, Alignment & Threadpool Edge Cases...\n");

    /* 11a. Sampler edge cases */
    uint8_t scratch_mem[4096];
    asmie_arena_t scratch;
    asmie_arena_init(&scratch, scratch_mem, sizeof(scratch_mem));

    float one_logit[1] = { -12.5f };
    CHECK_COND(asmie_sampler_greedy(one_logit, 1U) == 0, "greedy(V=1) != 0 (%d)", 0);
    CHECK_COND(asmie_sampler_greedy(one_logit, 0U) == 0, "greedy(V=0) != 0 (%d)", 0);

    asmie_sampler_config_t sc = asmie_sampler_default_config();
    sc.temperature = 0.8f; sc.top_k = 100U; sc.top_p = 0.9f; sc.min_p = 0.05f;
    asmie_sampler_state_t ss;
    asmie_sampler_init(&ss, &sc, NULL);
    float l1[1] = { 3.0f };
    CHECK_COND(asmie_sampler_sample(&ss, l1, 1U, &scratch) == 0, "sample(V=1) != 0 (%d)", 0);

    /* NaN / -Inf / +Inf logits must not crash and must return valid token in [0, V) */
    float wild[8];
    wild[0] = asmie_bits_to_f32(UINT32_C(0x7FC00000)); /* NaN */
    wild[1] = asmie_bits_to_f32(UINT32_C(0xFF800000)); /* -Inf */
    wild[2] = -5.0f;
    wild[3] = 2.5f;
    wild[4] = asmie_bits_to_f32(UINT32_C(0x7FC00000)); /* NaN */
    wild[5] = 4.0f;
    wild[6] = -10.0f;
    wild[7] = 1.0f;
    int32_t g_wild = asmie_sampler_greedy(wild, 8U);
    CHECK_COND(g_wild >= 0 && g_wild < 8, "greedy(NaN/-Inf) out of bounds: %d", g_wild);

    float wild_cp[8];
    memcpy(wild_cp, wild, sizeof(wild));
    asmie_arena_reset(&scratch);
    int32_t s_wild = asmie_sampler_sample(&ss, wild_cp, 8U, &scratch);
    CHECK_COND(s_wild >= 0 && s_wild < 8, "sample(NaN/-Inf) out of bounds: %d", s_wild);

    /* Extreme temperature / top_p=0 / min_p=0.9999 + freq_penalty & presence_penalty */
    sc = asmie_sampler_default_config();
    sc.temperature = 1e-6f; sc.top_k = 999U; sc.top_p = 0.0f; sc.min_p = 0.9999f;
    asmie_sampler_init(&ss, &sc, NULL);
    float ext_l[8] = {0.1f, 0.2f, 5.0f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f};
    asmie_arena_reset(&scratch);
    CHECK_COND(asmie_sampler_sample(&ss, ext_l, 8U, &scratch) == 2,
               "extreme temp/min_p sampler did not pick dominant token 2 (%d)", 0);

    int32_t rec_fp[8];
    memset(rec_fp, 0, sizeof(rec_fp));
    sc = asmie_sampler_default_config();
    sc.temperature      = 0.0f;
    sc.repeat_penalty   = 1.0f;
    sc.freq_penalty     = 2.0f;
    sc.presence_penalty = 3.0f;
    sc.repeat_last_n    = 8U;
    asmie_sampler_init(&ss, &sc, rec_fp);
    float fp1[8] = {0.0f, 5.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float fp2[8] = {0.0f, 5.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    asmie_arena_reset(&scratch);
    int32_t ft1 = asmie_sampler_sample(&ss, fp1, 8U, &scratch);
    asmie_arena_reset(&scratch);
    int32_t ft2 = asmie_sampler_sample(&ss, fp2, 8U, &scratch);
    CHECK_COND(ft1 == 1 && ft2 == 2,
               "freq/presence penalty expected (1 -> 2), got (%d -> %d)", ft1, ft2);

    /* 11b. Arena, asmie_align_up & Liveness Planner edge cases */
    CHECK_COND(asmie_align_up(0U, 64U) == 0U, "align_up(0,64) != 0 (%d)", 0);
    CHECK_COND(asmie_align_up(17U, 0U) == 17U, "align_up(17,0) != 17 (%d)", 0);
    CHECK_COND(asmie_align_up(17U, 1U) == 17U, "align_up(17,1) != 17 (%d)", 0);
    CHECK_COND(asmie_align_up(17U, 3U) == 18U, "align_up(17,3) != 18 (%zu)", asmie_align_up(17U, 3U));
    CHECK_COND(asmie_align_up(17U, 12U) == 24U, "align_up(17,12) != 24 (%zu)", asmie_align_up(17U, 12U));
    CHECK_COND(asmie_align_up(~(size_t)0U - 5U, 64U) == ~(size_t)0U,
               "align_up(SIZE_MAX-5, 64) did not saturate (%zu)", asmie_align_up(~(size_t)0U - 5U, 64U));
    CHECK_COND(asmie_align_up(~(size_t)0U - 2U, 12U) == ~(size_t)0U,
               "align_up(SIZE_MAX-2, 12) did not saturate (%zu)", asmie_align_up(~(size_t)0U - 2U, 12U));

    asmie_arena_t bad_a;
    CHECK_COND(asmie_arena_init(NULL, scratch_mem, 128U) == ASMIE_ERR_INVALID_ARG,
               "arena_init(NULL) did not reject (%d)", 0);
    CHECK_COND(asmie_arena_init(&bad_a, NULL, 128U) == ASMIE_ERR_INVALID_ARG,
               "arena_init(buf=NULL) did not reject (%d)", 0);
    asmie_arena_reset(&scratch);
    void *zptr = asmie_arena_alloc(&scratch, 0U, 0U);
    CHECK_MSG(zptr != NULL, "arena_alloc(size=0, align=0) returned NULL");
    void *nonpow2 = asmie_arena_alloc(&scratch, 32U, 3U); /* non-pow2 align should reject or align safely */
    ASMIE_UNUSED(nonpow2);

    size_t peak0 = 999U;
    CHECK_COND(asmie_liveness_plan(NULL, 0U, &peak0) == ASMIE_OK && peak0 == 0U,
               "liveness_plan(n_bufs=0) failed (peak=%zu)", peak0);
    asmie_liveness_buf_t inv_buf[1] = {{0, 5, 2, 64, 128, ASMIE_LIVENESS_OFFSET_INVALID}};
    CHECK_COND(asmie_liveness_plan(inv_buf, 1U, &peak0) != ASMIE_OK,
               "liveness_plan(first_op > last_op) did not reject (%d)", 0);

    /* 11c. Threadpool & API boundary edge cases */
    uint32_t marks[128];
    tp_sum_ctx_t tctx = { marks, 128U };

    /* NULL threadpool executes inline */
    memset(marks, 0, sizeof(marks));
    asmie_parallel_for(NULL, 17U, 4U, tp_mark_worker, &tctx);
    int all_m = 1;
    for (size_t i = 0; i < 17U; i++) if (marks[i] != 1U) all_m = 0;
    CHECK_MSG(all_m, "asmie_parallel_for(NULL, 17) did not execute all items inline");

    /* n_threads = 0, 1, 4 with total_items = 0 and grain_size = 0 */
    static const uint32_t nts[3] = { 0U, 1U, 4U };
    for (size_t ti = 0; ti < 3U; ti++) {
        asmie_threadpool_t *tp = asmie_threadpool_create(nts[ti]);
        asmie_parallel_for(tp, 0U, 1U, tp_mark_worker, &tctx); /* 0 items -> no-op */
        memset(marks, 0, sizeof(marks));
        asmie_parallel_for(tp, 64U, 0U, tp_mark_worker, &tctx); /* grain=0 -> auto */
        int ok = 1;
        for (size_t i = 0; i < 64U; i++) if (marks[i] != 1U) ok = 0;
        CHECK_COND(ok, "asmie_parallel_for(nt=%u, grain=0) missed items", nts[ti]);
        asmie_threadpool_destroy(tp);
    }

    /* API edge cases: eval_batch(n_tokens=0) and out-of-range token_id */
    {
        synth_model_buf_t sb;
        build_dense_llama(&sb, kops, ASMIE_DTYPE_F32, 1U, 32U, 64U, 2U, 2U, 32U, 16U, 9901U);
        asmie_ctx_params_t cp = asmie_ctx_default_params();
        cp.max_seq_len = 16U; cp.max_batch_tokens = 4U; cp.n_threads = 1U;
        asmie_ctx_t *ctx = NULL;
        CHECK_COND(asmie_ctx_create(&ctx, &sb.model, &cp) == ASMIE_OK, "edge ctx create failed (%d)", 0);
        float *logits = NULL;
        int32_t dummy_t[1] = {0};
        CHECK_COND(asmie_eval_batch(ctx, dummy_t, 0U, 0U, &logits) != ASMIE_OK,
                   "eval_batch(n_tokens=0) should return error (%d)", 0);
        CHECK_COND(asmie_eval_token(ctx, -1, 0U, &logits) != ASMIE_OK,
                   "eval_token(token_id=-1) should return error (%d)", 0);
        CHECK_COND(asmie_eval_token(ctx, 9999, 0U, &logits) != ASMIE_OK,
                   "eval_token(token_id=9999) should return error (%d)", 0);
        asmie_ctx_destroy(ctx);
        synth_free(&sb);
    }
}

int main(void) {
    printf("=== ASMIE Runtime Verification Suite ===\n");

    asmie_kops_t kops;
    memset(&kops, 0, sizeof(kops));
    asmie_kernels_init(&kops, 0U);
    printf("  Active backend: %s\n", kops.backend_name ? kops.backend_name : "(null)");

    test_arena_and_liveness();
    test_tokenizer();
    test_sampler();
    test_kv_cache_and_sink_ring(&kops);
    test_multi_arch_forward(&kops);
    test_prefill_mt_and_speculative(&kops);
    test_extended_architectures(&kops);
    test_out_of_core_streaming(&kops);
    test_sink_ring_and_draft_model_spec(&kops);
    test_tokenizer_wordpiece_and_edges();
    test_edge_sampler_arena_tp(&kops);

    printf("=== test_runtime: %d checks run, %d failed ===\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
