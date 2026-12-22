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
    int z_ok = 1;
    for (size_t i = 0; i < 128; i++) {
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
        sb->ptrs = (void **)realloc(sb->ptrs, ncap * sizeof(void *));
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

    printf("=== test_runtime: %d checks run, %d failed ===\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
