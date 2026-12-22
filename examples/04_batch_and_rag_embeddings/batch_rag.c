/*
 * ASMIE - Assembly Inference Engine
 * Example 04: Retrieval-Augmented Generation (RAG), Embeddings & Batch Prefill
 *
 * Demonstrates a complete mainstream RAG pipeline in pure C99:
 *   1. Encodes a mini technical document store + user query via ASMIE forward pass
 *      (`asmie_eval_batch`) and L2-normalizes each embedding vector using ASMIE's
 *      native assembly `ctx->kops.vec_dot_f32` microkernel
 *   2. Computes cosine similarity via `ctx->kops.vec_dot_f32` and retrieves top-k
 *      most relevant context chunks
 *   3. Builds a grounded prompt, prefills it in a single tiled-GEMM batch call
 *      (`asmie_eval_batch`), and streams the grounded response!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/04_batch_and_rag_embeddings/batch_rag.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/batch_rag
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct rag_doc_s {
    const char *id;
    const char *title;
    const char *body;
} rag_doc_t;

static const rag_doc_t g_corpus[] = {
    {
        "doc-mcu",
        "Bare-Metal Cortex-M4/M0+ Zero-Malloc XIP",
        "ASMIE runs on microcontrollers from Flash XIP with zero malloc and <16KB SRAM."
    },
    {
        "doc-avx2",
        "x86_64 AVX2/AVX-512 Assembly Kernels",
        "Hand-written x86_64 assembly implements T-MAC LUT vpshufb, Q4_K, and tiled GEMM."
    },
    {
        "doc-spec",
        "Lossless Speculative Decoding",
        "N-gram suffix match, LayerSkip early-exit, and draft models keep greedy tokens exact."
    },
    {
        "doc-formats",
        "Universal 5-Format Model Ingestion",
        "Load .asmie, GGUF v3, HuggingFace SafeTensors, ONNX protobuf, and llama2.c natively."
    },
    {
        "doc-stream",
        "671B Out-of-Core Layer Streaming",
        "Stream oversized MoE layers from disk on demand with exact parity against mmap."
    },
    {
        "doc-wasm",
        "Browser & Node.js WebAssembly SIMD128",
        "Execute f32x4, i32x4.dot_i16x8_s, and i8x16.swizzle LUT kernels inside V8 and browsers."
    }
};

#define RAG_CORPUS_LEN (sizeof(g_corpus) / sizeof(g_corpus[0]))

typedef struct scored_doc_s {
    size_t doc_idx;
    float  score;
} scored_doc_t;

static int parse_u32(const char *s, uint32_t *out) {
    char *end = NULL;
    unsigned long long val;
    if (!s || s[0] == '\0' || s[0] == '-') {
        return 0;
    }
    errno = 0;
    val = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || val > (unsigned long long)UINT32_MAX) {
        return 0;
    }
    *out = (uint32_t)val;
    return 1;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 04: RAG Semantic Retrieval + Assembly vec_dot_f32 + Batch Prefill\n\n"
        "Usage: %s --model <path> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>     Model path (.asmie, .gguf, .safetensors, .onnx, .bin)\n"
        "  -q, --query <text>     User search query (default: \"microcontrollers Flash SRAM\")\n"
        "  -k, --top-k <N>        Number of chunks to retrieve (default: 2)\n"
        "  -n, --max-tokens <N>   Max grounded answer tokens (default: 24)\n"
        "  -t, --threads <N>      Worker threads; 0 = auto (default: 0)\n"
        "  -h, --help             Show this help message\n",
        prog);
}

/*
 * Encode text into a unit-normalized feature vector of length `vocab_size`
 * using ASMIE's batch forward pass + assembly `kops.vec_dot_f32` for L2 norm.
 */
static asmie_status_t compute_text_embedding(asmie_ctx_t *ctx,
                                             const asmie_model_t *model,
                                             const char *text,
                                             float *emb_out,
                                             uint32_t emb_dim) {
    int32_t  ids[256];
    size_t   n_ids = 0U;
    float   *logits = NULL;
    asmie_status_t st;

    asmie_ctx_reset_kv(ctx);
    st = asmie_tokenize(&model->tokenizer, text, strlen(text),
                        ids, sizeof(ids) / sizeof(ids[0]), &n_ids, true);
    if (st != ASMIE_OK) {
        return st;
    }
    if (n_ids == 0U) {
        ids[0] = (model->tokenizer.bos_id >= 0) ? model->tokenizer.bos_id : 0;
        n_ids  = 1U;
    }
    if (ctx->kv.sink_len == 0U && n_ids > ctx->kv.max_seq_len) {
        n_ids = ctx->kv.max_seq_len;
    }

    st = asmie_eval_batch(ctx, ids, (uint32_t)n_ids, 0U, &logits);
    if (st != ASMIE_OK || !logits) {
        return (st != ASMIE_OK) ? st : ASMIE_ERR_INTERNAL;
    }

    memcpy(emb_out, logits, (size_t)emb_dim * sizeof(float));

    /* L2-normalize using ASMIE's native assembly vec_dot_f32! */
    float norm_sq = 0.0f;
    ctx->kops.vec_dot_f32(&norm_sq, emb_out, emb_out, (size_t)emb_dim);
    if (norm_sq > 1e-12f) {
        float inv_norm = 1.0f / sqrtf(norm_sq);
        uint32_t j;
        for (j = 0U; j < emb_dim; j++) {
            emb_out[j] *= inv_norm;
        }
    }
    return ASMIE_OK;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *query      = "microcontrollers Flash SRAM";
    uint32_t    top_k      = 2U;
    uint32_t    max_tokens = 24U;
    uint32_t    n_threads  = 0U;
    int         arg_i;

    for (arg_i = 1; arg_i < argc; arg_i++) {
        const char *a = argv[arg_i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && arg_i + 1 < argc) {
            model_path = argv[++arg_i];
        } else if ((strcmp(a, "-q") == 0 || strcmp(a, "--query") == 0) && arg_i + 1 < argc) {
            query = argv[++arg_i];
        } else if ((strcmp(a, "-k") == 0 || strcmp(a, "--top-k") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &top_k) || top_k == 0U) {
                fprintf(stderr, "Error: invalid --top-k\n");
                return 2;
            }
        } else if ((strcmp(a, "-n") == 0 || strcmp(a, "--max-tokens") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &max_tokens)) {
                fprintf(stderr, "Error: invalid --max-tokens\n");
                return 2;
            }
        } else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &n_threads)) {
                fprintf(stderr, "Error: invalid --threads\n");
                return 2;
            }
        } else {
            fprintf(stderr, "Error: unknown or incomplete option '%s'\n", a);
            print_help(argv[0]);
            return 2;
        }
    }

    if (!model_path) {
        fprintf(stderr, "Error: --model <path> is required\n");
        print_help(argv[0]);
        return 2;
    }
    if (top_k > (uint32_t)RAG_CORPUS_LEN) {
        top_k = (uint32_t)RAG_CORPUS_LEN;
    }

    asmie_load_options_t lopts = asmie_load_default_options();
    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_file(&model, model_path, &lopts);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed to load '%s': %s\n", model_path, asmie_status_str(st));
        return 1;
    }

    asmie_ctx_params_t cparams = asmie_ctx_default_params();
    cparams.max_batch_tokens = 32U;
    cparams.n_threads        = n_threads;
    cparams.kv_dtype         = ASMIE_DTYPE_F32;
    if (model.cfg.max_seq_len >= 16U) {
        cparams.kv_sink_len = 4U; /* Enables long grounded prompts even on compact models */
    }

    asmie_ctx_t *ctx = NULL;
    st = asmie_ctx_create(&ctx, &model, &cparams);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_create failed: %s\n", asmie_status_str(st));
        asmie_model_free(&model);
        return 1;
    }

    uint32_t emb_dim = model.cfg.vocab_size;
    float *doc_embs  = (float *)calloc(RAG_CORPUS_LEN * (size_t)emb_dim, sizeof(float));
    float *query_emb = (float *)calloc((size_t)emb_dim, sizeof(float));
    if (!doc_embs || !query_emb) {
        fprintf(stderr, "Error: out of memory allocating embedding store\n");
        free(query_emb);
        free(doc_embs);
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    printf("=== ASMIE RAG & Batch Prefill Pipeline (backend=%s, emb_dim=%u) ===\n",
           ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
           (unsigned)emb_dim);

    /* 1. Index corpus documents */
    uint64_t t_idx0 = asmie_time_ns();
    size_t d_i;
    for (d_i = 0U; d_i < RAG_CORPUS_LEN; d_i++) {
        char combined[256];
        (void)snprintf(combined, sizeof(combined), "%s: %s",
                       g_corpus[d_i].title, g_corpus[d_i].body);
        st = compute_text_embedding(ctx, &model, combined,
                                    doc_embs + d_i * (size_t)emb_dim, emb_dim);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed embedding doc %zu: %s\n",
                    d_i, asmie_status_str(st));
            free(query_emb);
            free(doc_embs);
            asmie_ctx_destroy(ctx);
            asmie_model_free(&model);
            return 1;
        }
    }
    st = compute_text_embedding(ctx, &model, query, query_emb, emb_dim);
    uint64_t t_idx1 = asmie_time_ns();
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed embedding query: %s\n", asmie_status_str(st));
        free(query_emb);
        free(doc_embs);
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    /* 2. Rank corpus via assembly kops.vec_dot_f32 cosine similarity */
    scored_doc_t ranked[RAG_CORPUS_LEN];
    for (d_i = 0U; d_i < RAG_CORPUS_LEN; d_i++) {
        float cos_sim = 0.0f;
        ctx->kops.vec_dot_f32(&cos_sim, query_emb,
                              doc_embs + d_i * (size_t)emb_dim,
                              (size_t)emb_dim);
        ranked[d_i].doc_idx = d_i;
        ranked[d_i].score   = cos_sim;
    }

    /* Insertion sort descending by cosine similarity */
    for (d_i = 1U; d_i < RAG_CORPUS_LEN; d_i++) {
        scored_doc_t key = ranked[d_i];
        size_t pos_j = d_i;
        while (pos_j > 0U && ranked[pos_j - 1U].score < key.score) {
            ranked[pos_j] = ranked[pos_j - 1U];
            pos_j--;
        }
        ranked[pos_j] = key;
    }

    printf("[INDEX] Embedded %zu docs + query in %.2f ms (using assembly vec_dot_f32)\n",
           RAG_CORPUS_LEN,
           (t_idx1 >= t_idx0) ? ((double)(t_idx1 - t_idx0) * 1e-6) : 0.0);
    printf("[RETRIEVE] Query: \"%s\" -> Top-%u chunks:\n", query, (unsigned)top_k);

    char grounded[2048];
    size_t g_used = 0U;
    {
        int w = snprintf(grounded, sizeof(grounded), "Context:\n");
        if (w > 0 && (size_t)w < sizeof(grounded)) {
            g_used += (size_t)w;
        }
    }
    for (d_i = 0U; d_i < (size_t)top_k; d_i++) {
        const rag_doc_t *doc = &g_corpus[ranked[d_i].doc_idx];
        printf("  #%zu [score=%+.4f] %-12s | %s\n",
               d_i + 1U, (double)ranked[d_i].score, doc->id, doc->title);
        int w = snprintf(grounded + g_used, sizeof(grounded) - g_used,
                         "[%zu] %s\n", d_i + 1U, doc->body);
        if (w > 0 && (size_t)w < sizeof(grounded) - g_used) {
            g_used += (size_t)w;
        }
    }
    {
        int w = snprintf(grounded + g_used, sizeof(grounded) - g_used,
                         "Q: %s\nA:", query);
        if (w > 0 && (size_t)w < sizeof(grounded) - g_used) {
            g_used += (size_t)w;
        }
    }

    /* 3. Batch-prefill grounded prompt via asmie_eval_batch & stream grounded answer */
    int32_t prompt_ids[512];
    size_t  n_prompt = 0U;
    st = asmie_tokenize(&model.tokenizer, grounded, g_used,
                        prompt_ids, sizeof(prompt_ids) / sizeof(prompt_ids[0]),
                        &n_prompt, true);
    if (st != ASMIE_OK || n_prompt == 0U) {
        fprintf(stderr, "Error: tokenizing grounded prompt failed: %s\n", asmie_status_str(st));
        free(query_emb);
        free(doc_embs);
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    asmie_ctx_reset_kv(ctx);
    float   *logits = NULL;
    uint64_t t_pre0 = asmie_time_ns();
    st = asmie_eval_batch(ctx, prompt_ids, (uint32_t)n_prompt, 0U, &logits);
    uint64_t t_pre1 = asmie_time_ns();
    if (st != ASMIE_OK || !logits) {
        fprintf(stderr, "Error: asmie_eval_batch prefill failed: %s\n", asmie_status_str(st));
        free(query_emb);
        free(doc_embs);
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    double prefill_ms = (t_pre1 >= t_pre0) ? ((double)(t_pre1 - t_pre0) * 1e-6) : 0.0;
    printf("[PREFILL] %zu grounded tokens via asmie_eval_batch() in %.2f ms\n[ANSWER] ",
           n_prompt, prefill_ms);
    (void)fflush(stdout);

    int32_t  next_tok = asmie_sampler_greedy(logits, model.cfg.vocab_size);
    uint32_t pos      = (uint32_t)n_prompt;
    uint32_t gen;
    uint32_t emitted  = 0U;
    int32_t  stop_id  = (model.tokenizer.type != ASMIE_TOK_NONE && model.tokenizer.eos_id >= 0)
                            ? model.tokenizer.eos_id
                            : -1;

    for (gen = 0U; gen < max_tokens; gen++) {
        char   piece[256];
        size_t plen = 0U;
        if (stop_id >= 0 && next_tok == stop_id) {
            break;
        }
        if (asmie_detokenize(&model.tokenizer, next_tok,
                             piece, sizeof(piece) - 1U, &plen) == ASMIE_OK &&
            plen > 0U) {
            (void)fwrite(piece, 1U, plen, stdout);
            (void)fflush(stdout);
        }
        emitted++;
        if (gen + 1U >= max_tokens) {
            break;
        }
        st = asmie_eval_token(ctx, next_tok, pos, &logits);
        if (st != ASMIE_OK || !logits) {
            break;
        }
        pos++;
        next_tok = asmie_sampler_greedy(logits, model.cfg.vocab_size);
    }
    printf("\n[DONE] RAG pipeline complete (%u generated tokens)\n", (unsigned)emitted);

    free(query_emb);
    free(doc_embs);
    asmie_ctx_destroy(ctx);
    asmie_model_free(&model);
    return (st == ASMIE_OK) ? 0 : 1;
}
