/*
 * ASMIE - Assembly Inference Engine
 * tests/test_formats.c - Universal 5-Format Cross-Equivalence, Native .asmie
 *                        Export/CRC32 Round-Trip & Zero-Malloc XIP Verification
 *
 * Generates identical-weight micro-LLM checkpoints via `tools/gen_test_models.py`
 * into a temporary `/tmp` directory (cleaned up on exit) across ALL 5 formats:
 *   1. Native `.asmie` v1 (F32, Q8_0, Q4_0, TQ1_58)
 *   2. GGUF v3 (`.gguf`)
 *   3. HuggingFace SafeTensors (`.safetensors` + `config.json`)
 *   4. ONNX Protobuf (`.onnx`)
 *   5. Karpathy llama2.c (`.bin` + optional `tokenizer.bin`)
 *
 * Verifies:
 *   - Magic probing (`asmie_format_probe`) for every format
 *   - Identical logits (< 1e-5) and identical greedy tokens across ALL 5 F32 formats
 *   - Quantized `.asmie` (Q8_0, Q4_0, TQ1_58) loading & forward pass correctness
 *   - `asmie_native_export_file` -> reload -> CRC32 verification -> corrupt rejection
 *   - Zero-`malloc` XIP memory-buffer load (`asmie_io_from_memory` + `meta_buf` +
 *     `asmie_ctx_init_static`) bit-consistent with host file load!
 */

#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "asmie/asmie.h"

/* ============================================================================
 * Harness & Path Utilities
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

static void *alloc_aligned(size_t align, size_t size) {
    void *p = NULL;
    size_t sz = (size == 0U) ? align : size;
    if (align < sizeof(void *)) align = sizeof(void *);
    if (posix_memalign(&p, align, sz) != 0) abort();
    memset(p, 0, sz);
    return p;
}

static int str_ends_with(const char *s, const char *suf) {
    size_t ls = strlen(s), lf = strlen(suf);
    return (ls >= lf) && (strcmp(s + ls - lf, suf) == 0);
}

static int file_exists(const char *path) {
    struct stat st;
    return (path != NULL && path[0] != '\0' && stat(path, &st) == 0);
}

static void remove_dir_recursive(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *ent;
    char child[1024];
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        snprintf(child, sizeof(child), "%s/%s", dir, ent->d_name);
        struct stat st;
        if (stat(child, &st) == 0 && S_ISDIR(st.st_mode)) {
            remove_dir_recursive(child);
        } else {
            unlink(child);
        }
    }
    closedir(d);
    rmdir(dir);
}

static uint8_t *read_whole_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return NULL; }
    rewind(f);
    uint8_t *buf = (uint8_t *)alloc_aligned(64, (size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *len_out = (size_t)sz;
    return buf;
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
 * Model Execution Helper
 * ============================================================================ */

static int run_model_probe(const asmie_model_t *model, const char *label,
                           float **last_logits_out, uint32_t *vocab_out,
                           int32_t out_tokens[8]) {
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len      = (model->cfg.max_seq_len > 64U) ? 64U : model->cfg.max_seq_len;
    cp.max_batch_tokens = 1U;
    cp.n_threads        = 1U;
    cp.kv_dtype         = ASMIE_DTYPE_F32;

    asmie_ctx_t *ctx = NULL;
    asmie_status_t st = asmie_ctx_create(&ctx, model, &cp);
    CHECK_COND(st == ASMIE_OK && ctx != NULL, "[%s] ctx_create failed (%d)", label, (int)st);
    if (st != ASMIE_OK || !ctx) return 0;

    uint32_t V = model->cfg.vocab_size;
    if (V == 0U) { asmie_ctx_destroy(ctx); return 0; }
    int32_t prompt[4] = {0, 0, 0, 0};
    for (uint32_t i = 0; i < 4U; i++) {
        prompt[i] = (int32_t)((i + 1U) % V);
    }

    float *logits = NULL;
    for (uint32_t p = 0; p < 4U; p++) {
        st = asmie_eval_token(ctx, prompt[p], p, &logits);
        CHECK_COND(st == ASMIE_OK && logits != NULL, "[%s] eval_token failed pos=%u (%d)", label, p, (int)st);
        if (st != ASMIE_OK || !logits) { asmie_ctx_destroy(ctx); return 0; }
    }

    /* Save logits after prompt */
    float *saved = (float *)alloc_aligned(64, (size_t)V * sizeof(float));
    memcpy(saved, logits, (size_t)V * sizeof(float));
    int finite_ok = 1;
    for (uint32_t i = 0; i < V; i++) {
        if (!isfinite(saved[i])) finite_ok = 0;
    }
    CHECK_COND(finite_ok, "[%s] produced non-finite logits", label);

    /* Generate 8 greedy tokens */
    int32_t cur = asmie_sampler_greedy(logits, V);
    out_tokens[0] = cur;
    for (uint32_t s = 1U; s < 8U; s++) {
        st = asmie_eval_token(ctx, cur, 4U + s - 1U, &logits);
        CHECK_COND(st == ASMIE_OK, "[%s] greedy decode failed step=%u (%d)", label, s, (int)st);
        cur = asmie_sampler_greedy(logits, V);
        out_tokens[s] = cur;
    }

    *last_logits_out = saved;
    *vocab_out       = V;
    asmie_ctx_destroy(ctx);
    return 1;
}

/* ============================================================================
 * Discovered Model File Set
 * ============================================================================ */

typedef struct model_paths_s {
    char asmie_f32[512];
    char asmie_q8[512];
    char asmie_q4[512];
    char asmie_tq[512];
    char asmie_mcu[512];
    char gguf[512];
    char safetensors[512];
    char config_json[512];
    char onnx[512];
    char llama2c[512];
    char llama2c_q80[512];
    char tokenizer_bin[512];
} model_paths_t;

static void discover_models(const char *dir, model_paths_t *mp) {
    memset(mp, 0, sizeof(*mp));
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        const char *name = ent->d_name;
        if (name[0] == '.') continue;
        char full[512];
        snprintf(full, sizeof(full), "%s/%s", dir, name);

        if (str_ends_with(name, ".asmie")) {
            if (strstr(name, "f32") != NULL || strstr(name, "fp32") != NULL) {
                snprintf(mp->asmie_f32, sizeof(mp->asmie_f32), "%s", full);
            } else if (strstr(name, "q8_0") != NULL || strstr(name, "q8") != NULL) {
                snprintf(mp->asmie_q8, sizeof(mp->asmie_q8), "%s", full);
            } else if (strstr(name, "q4_0") != NULL || strstr(name, "q4") != NULL) {
                snprintf(mp->asmie_q4, sizeof(mp->asmie_q4), "%s", full);
            } else if (strstr(name, "mcu") != NULL) {
                snprintf(mp->asmie_mcu, sizeof(mp->asmie_mcu), "%s", full);
            } else if (strstr(name, "tq1_58") != NULL || strstr(name, "tq") != NULL ||
                       strstr(name, "bitnet") != NULL) {
                snprintf(mp->asmie_tq, sizeof(mp->asmie_tq), "%s", full);
            } else if (mp->asmie_f32[0] == '\0') {
                snprintf(mp->asmie_f32, sizeof(mp->asmie_f32), "%s", full);
            }
        } else if (str_ends_with(name, ".gguf")) {
            if (mp->gguf[0] == '\0' || strstr(name, "f32") != NULL) {
                snprintf(mp->gguf, sizeof(mp->gguf), "%s", full);
            }
        } else if (str_ends_with(name, ".safetensors")) {
            snprintf(mp->safetensors, sizeof(mp->safetensors), "%s", full);
        } else if (strcmp(name, "config.json") == 0 || str_ends_with(name, "config.json")) {
            snprintf(mp->config_json, sizeof(mp->config_json), "%s", full);
        } else if (str_ends_with(name, ".onnx")) {
            snprintf(mp->onnx, sizeof(mp->onnx), "%s", full);
        } else if (strcmp(name, "tokenizer.bin") == 0) {
            snprintf(mp->tokenizer_bin, sizeof(mp->tokenizer_bin), "%s", full);
        } else if (str_ends_with(name, ".bin")) {
            if (strstr(name, "q80") != NULL || strstr(name, "q8_0") != NULL) {
                snprintf(mp->llama2c_q80, sizeof(mp->llama2c_q80), "%s", full);
            } else {
                snprintf(mp->llama2c, sizeof(mp->llama2c), "%s", full);
            }
        }
    }
    closedir(d);
}

static void check_probe_format(const char *path, asmie_format_t expected, const char *label) {
    asmie_io_t io;
    memset(&io, 0, sizeof(io));
    asmie_status_t st = asmie_io_open_mmap(&io, path);
    CHECK_COND(st == ASMIE_OK, "[probe:%s] io_open_mmap('%s') failed (%d)", label, path, (int)st);
    if (st != ASMIE_OK) return;
    asmie_format_t got = asmie_format_probe(&io);
    CHECK_COND(got == expected, "[probe:%s] expected %s(%d), got %s(%d)",
               label, asmie_format_name(expected), (int)expected,
               asmie_format_name(got), (int)got);
    asmie_io_close(&io);
}

int main(void) {
    printf("=== ASMIE Universal 5-Format Verification Suite ===\n");

    char tmp_tmpl[] = "/tmp/asmie_fmt_test_XXXXXX";
    char *tmp_dir = mkdtemp(tmp_tmpl);
    CHECK_MSG(tmp_dir != NULL, "mkdtemp failed");
    if (!tmp_dir) return 1;

    /* Locate tools/gen_test_models.py (works from repo root or build/cmake) */
    const char *gen_script = NULL;
    if (file_exists("tools/gen_test_models.py")) {
        gen_script = "tools/gen_test_models.py";
    } else if (file_exists("../../tools/gen_test_models.py")) {
        gen_script = "../../tools/gen_test_models.py";
    } else if (file_exists("../tools/gen_test_models.py")) {
        gen_script = "../tools/gen_test_models.py";
    }
    CHECK_MSG(gen_script != NULL, "Could not locate tools/gen_test_models.py");
    if (!gen_script) {
        remove_dir_recursive(tmp_dir);
        return 1;
    }

    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "python3 \"%s\" --out-dir \"%s\"", gen_script, tmp_dir);
    printf("  [GEN] Running: %s\n", cmd);
    int rc = system(cmd);
    CHECK_COND(rc == 0, "gen_test_models.py exited with code %d", rc);
    if (rc != 0) {
        remove_dir_recursive(tmp_dir);
        return 1;
    }

    model_paths_t mp;
    discover_models(tmp_dir, &mp);
    printf("  [FILES]\n"
           "    .asmie (F32)  : %s\n"
           "    .asmie (Q8_0) : %s\n"
           "    .asmie (Q4_0) : %s\n"
           "    .asmie (TQ158): %s\n"
           "    .gguf         : %s\n"
           "    .safetensors  : %s (cfg: %s)\n"
           "    .onnx         : %s\n"
           "    llama2.c .bin : %s (tok: %s)\n",
           mp.asmie_f32, mp.asmie_q8, mp.asmie_q4, mp.asmie_tq,
           mp.gguf, mp.safetensors, mp.config_json, mp.onnx, mp.llama2c, mp.tokenizer_bin);

    CHECK_MSG(file_exists(mp.asmie_f32),   "Missing F32 .asmie test model");
    CHECK_MSG(file_exists(mp.gguf),        "Missing .gguf test model");
    CHECK_MSG(file_exists(mp.safetensors), "Missing .safetensors test model");
    CHECK_MSG(file_exists(mp.onnx),        "Missing .onnx test model");
    CHECK_MSG(file_exists(mp.llama2c),     "Missing llama2.c .bin test model");

    /* 1. Format magic probing across all 5 formats */
    if (file_exists(mp.asmie_f32))   check_probe_format(mp.asmie_f32,   ASMIE_FMT_ASMIE,       "asmie");
    if (file_exists(mp.gguf))        check_probe_format(mp.gguf,        ASMIE_FMT_GGUF,        "gguf");
    if (file_exists(mp.safetensors)) check_probe_format(mp.safetensors, ASMIE_FMT_SAFETENSORS, "safetensors");
    if (file_exists(mp.onnx))        check_probe_format(mp.onnx,        ASMIE_FMT_ONNX,        "onnx");
    if (file_exists(mp.llama2c))     check_probe_format(mp.llama2c,     ASMIE_FMT_LLAMA2C,     "llama2c");

    /* 2. Load ALL 5 F32 formats and assert IDENTICAL logits (< 1e-5) & IDENTICAL tokens! */
    float   *ref_logits = NULL;
    uint32_t ref_vocab  = 0;
    int32_t  ref_toks[8];
    memset(ref_toks, 0, sizeof(ref_toks));

    struct {
        const char    *name;
        const char    *path;
        asmie_format_t fmt;
        const char    *cfg;
        const char    *tok;
    } f32_formats[5] = {
        {"asmie_f32",   mp.asmie_f32,   ASMIE_FMT_ASMIE,       NULL,           NULL},
        {"gguf_v3",     mp.gguf,        ASMIE_FMT_GGUF,        NULL,           NULL},
        {"safetensors", mp.safetensors, ASMIE_FMT_SAFETENSORS, mp.config_json, mp.tokenizer_bin},
        {"onnx_pb",     mp.onnx,        ASMIE_FMT_ONNX,        mp.config_json, mp.tokenizer_bin},
        {"llama2c_bin", mp.llama2c,     ASMIE_FMT_LLAMA2C,     NULL,           mp.tokenizer_bin},
    };

    for (size_t i = 0; i < 5U; i++) {
        if (!file_exists(f32_formats[i].path)) continue;
        asmie_load_options_t opts = asmie_load_default_options();
        opts.format           = ASMIE_FMT_AUTO;
        opts.verify_crc       = 1U;
        opts.config_json_path = (f32_formats[i].cfg && f32_formats[i].cfg[0]) ? f32_formats[i].cfg : NULL;
        opts.tokenizer_path   = (f32_formats[i].tok && f32_formats[i].tok[0]) ? f32_formats[i].tok : NULL;

        asmie_model_t model;
        memset(&model, 0, sizeof(model));
        asmie_status_t st = asmie_model_load_file(&model, f32_formats[i].path, &opts);
        CHECK_COND(st == ASMIE_OK, "[%s] asmie_model_load_file failed (%d: %s)",
                   f32_formats[i].name, (int)st, asmie_status_str(st));
        if (st != ASMIE_OK) continue;

        float   *logits = NULL;
        uint32_t V      = 0;
        int32_t  toks[8];
        memset(toks, 0, sizeof(toks));
        if (run_model_probe(&model, f32_formats[i].name, &logits, &V, toks)) {
            if (ref_logits == NULL) {
                ref_logits = logits;
                ref_vocab  = V;
                memcpy(ref_toks, toks, sizeof(ref_toks));
                printf("  [REF] %s: vocab=%u, greedy=[%d,%d,%d,%d,...]\n",
                       f32_formats[i].name, V, toks[0], toks[1], toks[2], toks[3]);
            } else {
                CHECK_COND(V == ref_vocab, "[%s] vocab mismatch %u vs %u",
                           f32_formats[i].name, V, ref_vocab);
                float diff = (V == ref_vocab) ? max_abs_diff(logits, ref_logits, V) : INFINITY;
                int tok_eq = (memcmp(toks, ref_toks, sizeof(ref_toks)) == 0);
                printf("  [CMP] %-12s vs asmie_f32: max_abs_diff=%.3e | tokens_match=%s\n",
                       f32_formats[i].name, (double)diff, tok_eq ? "YES" : "NO");
                CHECK_COND(diff < 1e-5f, "[%s] logit drift vs asmie_f32: %.3e (>= 1e-5)",
                           f32_formats[i].name, (double)diff);
                CHECK_COND(tok_eq, "[%s] greedy tokens diverged from asmie_f32",
                           f32_formats[i].name);
                free(logits);
            }
        }

        /* 3. Native .asmie export -> reload -> CRC32 verify -> corrupt detection (from GGUF) */
        if (i == 1U && ref_logits != NULL) {
            char exp_path[600];
            snprintf(exp_path, sizeof(exp_path), "%s/exported_from_gguf.asmie", tmp_dir);
            asmie_status_t est = asmie_native_export_file(
                &model, exp_path, 64U,
                ASMIE_FILE_FLAG_XIP_READY | ASMIE_FILE_FLAG_HAS_CRC32 | ASMIE_FILE_FLAG_HAS_VOCAB);
            CHECK_COND(est == ASMIE_OK, "asmie_native_export_file failed (%d)", (int)est);

            if (est == ASMIE_OK) {
                asmie_load_options_t eopts = asmie_load_default_options();
                eopts.verify_crc = 1U;
                asmie_model_t exp_m;
                memset(&exp_m, 0, sizeof(exp_m));
                est = asmie_model_load_file(&exp_m, exp_path, &eopts);
                CHECK_COND(est == ASMIE_OK, "Reload exported .asmie with CRC32 failed (%d)", (int)est);
                if (est == ASMIE_OK) {
                    float *elog = NULL;
                    uint32_t eV = 0;
                    int32_t etoks[8];
                    if (run_model_probe(&exp_m, "exported_asmie", &elog, &eV, etoks)) {
                        float ediff = max_abs_diff(elog, ref_logits, ref_vocab);
                        CHECK_COND(ediff < 1e-5f && memcmp(etoks, ref_toks, sizeof(ref_toks)) == 0,
                                   "Exported .asmie round-trip drift=%.3e", (double)ediff);
                        free(elog);
                    }
                    asmie_model_free(&exp_m);
                }

                /* Corrupt 1 byte after header (offset 80) -> CRC32 MUST fail! */
                size_t elen = 0;
                uint8_t *ebuf = read_whole_file(exp_path, &elen);
                if (ebuf && elen > 96U) {
                    ebuf[80] ^= 0xFFU;
                    asmie_io_t bad_io;
                    asmie_io_from_memory(&bad_io, ebuf, elen, ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP);
                    asmie_model_t bad_m;
                    memset(&bad_m, 0, sizeof(bad_m));
                    asmie_load_options_t bopts = asmie_load_default_options();
                    bopts.verify_crc = 1U;
                    asmie_status_t bst = asmie_model_load_io(&bad_m, &bad_io, &bopts);
                    CHECK_COND(bst == ASMIE_ERR_CORRUPT,
                               "Corrupted .asmie expected ASMIE_ERR_CORRUPT, got %d (%s)",
                               (int)bst, asmie_status_str(bst));
                    if (bst == ASMIE_OK) asmie_model_free(&bad_m);
                    asmie_io_close(&bad_io);
                }
                free(ebuf);
            }
        }

        asmie_model_free(&model);
    }

    /* 4. Quantized .asmie & v2 llama2.c variants (Q8_0, Q4_0, TQ1_58, MCU XIP, ak42) */
    struct {
        const char *name;
        const char *path;
        double      min_cos;
    } q_models[5] = {
        {"asmie_q8_0",   mp.asmie_q8,    0.95},
        {"asmie_q4_0",   mp.asmie_q4,    0.70},
        {"asmie_tq1_58", mp.asmie_tq,   -1.0},
        {"asmie_mcu",    mp.asmie_mcu,  -1.0},
        {"llama2c_q80",  mp.llama2c_q80, 0.95},
    };
    for (size_t i = 0; i < 5U; i++) {
        if (!file_exists(q_models[i].path)) {
            printf("  [WARN] Optional quantized model not generated: %s\n", q_models[i].name);
            continue;
        }
        asmie_load_options_t opts = asmie_load_default_options();
        opts.verify_crc = 1U;
        if (i == 4U && mp.tokenizer_bin[0]) opts.tokenizer_path = mp.tokenizer_bin;
        asmie_model_t qm;
        memset(&qm, 0, sizeof(qm));
        asmie_status_t st = asmie_model_load_file(&qm, q_models[i].path, &opts);
        CHECK_COND(st == ASMIE_OK, "[%s] load failed (%d)", q_models[i].name, (int)st);
        if (st == ASMIE_OK) {
            float *ql = NULL;
            uint32_t qV = 0;
            int32_t qtoks[8];
            if (run_model_probe(&qm, q_models[i].name, &ql, &qV, qtoks)) {
                if (ref_logits != NULL && qV == ref_vocab && q_models[i].min_cos > 0.0) {
                    double cs = cosine_sim(ql, ref_logits, qV);
                    printf("  [QUANT] %-12s cosine_sim vs F32 = %.5f\n", q_models[i].name, cs);
                    CHECK_COND(cs >= q_models[i].min_cos,
                               "[%s] cosine_sim %.5f < %.2f", q_models[i].name, cs, q_models[i].min_cos);
                } else {
                    printf("  [QUANT] %-12s loaded & executed OK (vocab=%u, greedy=[%d,%d,%d,%d])\n",
                           q_models[i].name, qV, qtoks[0], qtoks[1], qtoks[2], qtoks[3]);
                }
                free(ql);
            }
            asmie_model_free(&qm);
        }
    }

    /* 5. Zero-Malloc XIP Memory-Buffer Load of `.asmie` (MCU Flash Simulation!) */
    if (file_exists(mp.asmie_f32) && ref_logits != NULL) {
        size_t blob_len = 0;
        uint8_t *blob = read_whole_file(mp.asmie_f32, &blob_len);
        CHECK_MSG(blob != NULL && blob_len > 64U, "Failed reading .asmie into XIP buffer");
        if (blob) {
            asmie_io_t xip_io;
            memset(&xip_io, 0, sizeof(xip_io));
            CHECK_COND(asmie_io_from_memory(&xip_io, blob, blob_len,
                                            ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP) == ASMIE_OK,
                       "asmie_io_from_memory failed (%d)", 0);

            /* Static caller-supplied metadata buffer (ZERO malloc!) */
            static uint8_t s_meta_buf[128 * 1024];
            asmie_load_options_t xopts = asmie_load_default_options();
            xopts.verify_crc     = 1U;
            xopts.meta_buf       = s_meta_buf;
            xopts.meta_buf_bytes = sizeof(s_meta_buf);

            asmie_model_t xm;
            memset(&xm, 0, sizeof(xm));
            asmie_status_t st = asmie_model_load_io(&xm, &xip_io, &xopts);
            CHECK_COND(st == ASMIE_OK, "Zero-malloc XIP load_io failed (%d: %s)",
                       (int)st, asmie_status_str(st));
            if (st == ASMIE_OK) {
                CHECK_MSG(xm.owns_meta == 0U, "XIP load allocated heap meta despite meta_buf!");

                asmie_ctx_params_t xcp = asmie_ctx_default_params();
                xcp.max_seq_len      = (xm.cfg.max_seq_len > 64U) ? 64U : xm.cfg.max_seq_len;
                xcp.max_batch_tokens = 1U;
                xcp.n_threads        = 1U;
                xcp.kv_dtype         = ASMIE_DTYPE_F32;

                asmie_memory_budget_t bud;
                CHECK_COND(asmie_ctx_estimate_memory(&xm, &xcp, &bud) == ASMIE_OK,
                           "XIP estimate_memory failed (%d)", 0);

                void *static_ram = alloc_aligned(64, bud.total_ram_bytes + 4096U);
                asmie_ctx_t xctx;
                st = asmie_ctx_init_static(&xctx, &xm, &xcp, static_ram, bud.total_ram_bytes + 4096U);
                CHECK_COND(st == ASMIE_OK, "XIP ctx_init_static failed (%d)", (int)st);
                if (st == ASMIE_OK) {
                    float *xlog = NULL;
                    for (uint32_t p = 0; p < 4U; p++) {
                        int32_t tid = (int32_t)((p + 1U) % xm.cfg.vocab_size);
                        CHECK_COND(asmie_eval_token(&xctx, tid, p, &xlog) == ASMIE_OK,
                                   "XIP eval_token failed pos=%u", p);
                    }
                    float xdiff = max_abs_diff(xlog, ref_logits, ref_vocab);
                    printf("  [XIP] Zero-malloc XIP .asmie vs file load max_abs_diff=%.3e (RAM=%zu B)\n",
                           (double)xdiff, bud.total_ram_bytes);
                    CHECK_COND(xdiff < 1e-6f, "XIP logits diverged from file load: %.3e", (double)xdiff);
                    asmie_ctx_deinit(&xctx);
                }
                free(static_ram);
                asmie_model_free(&xm);
            }
            asmie_io_close(&xip_io);
            free(blob);
        }
    }

    free(ref_logits);
    remove_dir_recursive(tmp_dir);

    printf("=== test_formats: %d checks run, %d failed ===\n", g_run, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
