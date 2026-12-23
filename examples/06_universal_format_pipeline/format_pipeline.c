/*
 * ASMIE - Assembly Inference Engine
 * Example 06: Universal 5-Format Ingestion, Cross-Format Parity & .asmie XIP Export
 *
 * Demonstrates ASMIE's format-agnostic architecture:
 *   1. Probes magic bytes (`asmie_format_probe`) & auto-loads ANY of the 5 formats:
 *      `.asmie`, GGUF v2/v3, HuggingFace SafeTensors, ONNX protobuf, llama2.c `.bin`
 *   2. Prints architecture, dimensions, dtype, tokenizer, and exact RAM budget
 *   3. Optional `--compare <other_model>` proves cross-format logit & token parity
 *   4. Exports an aligned Flash-XIP `.asmie` v1 container (`asmie_native_export_file`),
 *      reloads it with CRC32 verification, proves `0.000e+00` bit-identical logits,
 *      and verifies that 1-byte corruption is rejected with `ASMIE_ERR_CORRUPT`!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/06_universal_format_pipeline/format_pipeline.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/format_pipeline
 */

#ifndef _WIN32
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  if !defined(_XOPEN_SOURCE) && (_POSIX_C_SOURCE < 200809L)
#    define _XOPEN_SOURCE 600
#  endif
#endif

#include "asmie/asmie.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#  include <unistd.h>
#endif

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 06: Universal 5-Format Pipeline & Native .asmie XIP Export\n\n"
        "Usage: %s --model <path> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>            Primary model (.asmie/.gguf/.safetensors/.onnx/.bin)\n"
        "  --config <config.json>        Optional companion config.json\n"
        "  --tokenizer <path>            Optional external tokenizer.bin / tokenizer.json\n"
        "  --compare <other_model>       Optional second model for cross-format parity audit\n"
        "  --compare-config <path>       Optional config.json for --compare model\n"
        "  --compare-tokenizer <path>    Optional tokenizer for --compare model\n"
        "  --export <out.asmie>          Write exported XIP .asmie to specific path\n"
        "  --no-roundtrip                Skip .asmie export / reload / CRC32 verification\n"
        "  -h, --help                    Show this help message\n",
        prog);
}

static const char *arch_label(asmie_arch_type_t arch) {
    switch (arch) {
        case ASMIE_ARCH_LLAMA:        return "llama";
        case ASMIE_ARCH_QWEN2:        return "qwen2";
        case ASMIE_ARCH_GEMMA:        return "gemma";
        case ASMIE_ARCH_PHI3:         return "phi3";
        case ASMIE_ARCH_GPT2:         return "gpt2";
        case ASMIE_ARCH_BITNET:       return "bitnet-b1.58";
        case ASMIE_ARCH_DEEPSEEK_MLA: return "deepseek-mla";
        case ASMIE_ARCH_MIXTRAL_MOE:  return "mixtral-moe";
        case ASMIE_ARCH_MAMBA:        return "mamba-ssm";
        case ASMIE_ARCH_RWKV:         return "rwkv-ssm";
        case ASMIE_ARCH_HYBRID:       return "hybrid";
        default:                      return "unknown";
    }
}

static asmie_format_t probe_file_magic(const char *path) {
    asmie_io_t io;
    memset(&io, 0, sizeof(io));
    if (asmie_io_open_mmap(&io, path) != ASMIE_OK) {
        return ASMIE_FMT_AUTO;
    }
    asmie_format_t fmt = asmie_format_probe(&io);
    asmie_io_close(&io);
    return fmt;
}

static int run_probe_eval(const asmie_model_t *model,
                          float **logits_out,
                          uint32_t *vocab_out,
                          int32_t greedy_out[8]) {
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.max_seq_len      = (model->cfg.max_seq_len > 64U) ? 64U : model->cfg.max_seq_len;
    cp.max_batch_tokens = 1U;
    cp.n_threads        = 1U;
    cp.kv_dtype         = ASMIE_DTYPE_F32;

    asmie_ctx_t *ctx = NULL;
    asmie_status_t st = asmie_ctx_create(&ctx, model, &cp);
    if (st != ASMIE_OK) {
        return 0;
    }

    uint32_t V = model->cfg.vocab_size;
    float   *logits = NULL;
    uint32_t p;
    for (p = 0U; p < 4U; p++) {
        int32_t tid = (int32_t)((p + 1U) % V);
        st = asmie_eval_token(ctx, tid, p, &logits);
        if (st != ASMIE_OK || !logits) {
            asmie_ctx_destroy(ctx);
            return 0;
        }
    }

    float *saved = (float *)malloc((size_t)V * sizeof(float));
    if (!saved) {
        asmie_ctx_destroy(ctx);
        return 0;
    }
    memcpy(saved, logits, (size_t)V * sizeof(float));

    int32_t cur = asmie_sampler_greedy(logits, V);
    greedy_out[0] = cur;
    for (p = 1U; p < 8U; p++) {
        st = asmie_eval_token(ctx, cur, 4U + p - 1U, &logits);
        if (st != ASMIE_OK || !logits) {
            free(saved);
            asmie_ctx_destroy(ctx);
            return 0;
        }
        cur = asmie_sampler_greedy(logits, V);
        greedy_out[p] = cur;
    }

    *logits_out = saved;
    *vocab_out  = V;
    asmie_ctx_destroy(ctx);
    return 1;
}

static float calc_max_abs_diff(const float *a, const float *b, uint32_t n) {
    float md = 0.0f;
    uint32_t i;
    for (i = 0U; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            return (float)HUGE_VAL;
        }
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static double calc_cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    uint32_t i;
    for (i = 0U; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
}

static void print_model_summary(const char *tag, const char *path,
                                asmie_format_t probed, const asmie_model_t *m) {
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    asmie_memory_budget_t bud;
    memset(&bud, 0, sizeof(bud));
    (void)asmie_ctx_estimate_memory(m, &cp, &bud);

    printf("[%s] %s\n", tag, path);
    printf("  Probed Format : %s | Loaded: %s | File Size: %.1f KiB\n",
           asmie_format_name(probed),
           asmie_format_name((asmie_format_t)m->format_id),
           (double)m->io.size / 1024.0);
    printf("  Architecture  : %s | Weight Dtype: %s | L=%u D=%u FFN=%u H=%u/%u V=%u\n",
           arch_label(m->cfg.arch),
           asmie_dtype_name(m->cfg.weight_dtype),
           (unsigned)m->cfg.n_layers,
           (unsigned)m->cfg.hidden_size,
           (unsigned)m->cfg.intermediate_size,
           (unsigned)m->cfg.n_heads,
           (unsigned)(m->cfg.n_kv_heads ? m->cfg.n_kv_heads : m->cfg.n_heads),
           (unsigned)m->cfg.vocab_size);
    printf("  RAM Estimate  : total=%.1f KiB (act=%.1f KiB, kv=%.1f KiB)\n",
           (double)bud.total_ram_bytes / 1024.0,
           (double)bud.activation_peak_bytes / 1024.0,
           (double)bud.kv_cache_bytes / 1024.0);
}

int main(int argc, char **argv) {
    const char *model_path   = NULL;
    const char *cfg_path     = NULL;
    const char *tok_path     = NULL;
    const char *cmp_path     = NULL;
    const char *cmp_cfg      = NULL;
    const char *cmp_tok      = NULL;
    const char *export_path  = NULL;
    int         do_roundtrip = 1;
    int         arg_i;

    for (arg_i = 1; arg_i < argc; arg_i++) {
        const char *a = argv[arg_i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && arg_i + 1 < argc) {
            model_path = argv[++arg_i];
        } else if (strcmp(a, "--config") == 0 && arg_i + 1 < argc) {
            cfg_path = argv[++arg_i];
        } else if (strcmp(a, "--tokenizer") == 0 && arg_i + 1 < argc) {
            tok_path = argv[++arg_i];
        } else if (strcmp(a, "--compare") == 0 && arg_i + 1 < argc) {
            cmp_path = argv[++arg_i];
        } else if (strcmp(a, "--compare-config") == 0 && arg_i + 1 < argc) {
            cmp_cfg = argv[++arg_i];
        } else if (strcmp(a, "--compare-tokenizer") == 0 && arg_i + 1 < argc) {
            cmp_tok = argv[++arg_i];
        } else if (strcmp(a, "--export") == 0 && arg_i + 1 < argc) {
            export_path = argv[++arg_i];
        } else if (strcmp(a, "--no-roundtrip") == 0) {
            do_roundtrip = 0;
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

    printf("=== ASMIE Universal 5-Format Ingestion & .asmie XIP Pipeline ===\n");

    asmie_format_t probed1 = probe_file_magic(model_path);
    asmie_load_options_t lo1 = asmie_load_default_options();
    lo1.format           = ASMIE_FMT_AUTO;
    lo1.verify_crc       = 1U;
    lo1.config_json_path = cfg_path;
    lo1.tokenizer_path   = tok_path;

    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_file(&model, model_path, &lo1);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed to load '%s': %s\n", model_path, asmie_status_str(st));
        return 1;
    }
    print_model_summary("PRIMARY", model_path, probed1, &model);

    float   *ref_logits = NULL;
    uint32_t ref_vocab  = 0U;
    int32_t  ref_toks[8];
    memset(ref_toks, 0, sizeof(ref_toks));
    if (!run_probe_eval(&model, &ref_logits, &ref_vocab, ref_toks)) {
        fprintf(stderr, "Error: forward probe failed on primary model\n");
        asmie_model_free(&model);
        return 1;
    }
    printf("  Greedy Probe  : [%d, %d, %d, %d, %d, %d, %d, %d]\n",
           (int)ref_toks[0], (int)ref_toks[1], (int)ref_toks[2], (int)ref_toks[3],
           (int)ref_toks[4], (int)ref_toks[5], (int)ref_toks[6], (int)ref_toks[7]);

    int all_ok = 1;

    /* Optional cross-format comparison */
    if (cmp_path) {
        asmie_format_t probed2 = probe_file_magic(cmp_path);
        asmie_load_options_t lo2 = asmie_load_default_options();
        lo2.format           = ASMIE_FMT_AUTO;
        lo2.verify_crc       = 1U;
        lo2.config_json_path = cmp_cfg;
        lo2.tokenizer_path   = cmp_tok;

        asmie_model_t other;
        memset(&other, 0, sizeof(other));
        st = asmie_model_load_file(&other, cmp_path, &lo2);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to load --compare '%s': %s\n",
                    cmp_path, asmie_status_str(st));
            all_ok = 0;
        } else {
            print_model_summary("COMPARE", cmp_path, probed2, &other);
            float   *cmp_logits = NULL;
            uint32_t cmp_vocab  = 0U;
            int32_t  cmp_toks[8];
            if (run_probe_eval(&other, &cmp_logits, &cmp_vocab, cmp_toks) &&
                cmp_vocab == ref_vocab) {
                float  diff = calc_max_abs_diff(ref_logits, cmp_logits, ref_vocab);
                double cos  = calc_cosine(ref_logits, cmp_logits, ref_vocab);
                int    teq  = (memcmp(ref_toks, cmp_toks, sizeof(ref_toks)) == 0);
                int    same_dt = (model.cfg.weight_dtype == other.cfg.weight_dtype);
                printf("[PARITY] %s vs %s: max_abs_diff=%.3e | cosine=%.6f | tokens_match=%s\n",
                       asmie_format_name((asmie_format_t)model.format_id),
                       asmie_format_name((asmie_format_t)other.format_id),
                       (double)diff, cos, teq ? "YES" : "NO");
                if (same_dt && (diff >= 1e-5f || !teq)) {
                    fprintf(stderr, "Error: cross-format parity failed (diff=%.3e)\n", (double)diff);
                    all_ok = 0;
                }
                free(cmp_logits);
            } else {
                fprintf(stderr, "Error: compare model evaluation or vocab mismatch\n");
                free(cmp_logits);
                all_ok = 0;
            }
            asmie_model_free(&other);
        }
    }

    /* Export aligned XIP .asmie v1 container + CRC32 verification + 0.000e+00 parity */
    if (do_roundtrip && all_ok) {
        char        tmp_path[512];
        const char *target_out = export_path;
        int         is_temp    = 0;

        if (!target_out) {
#ifdef _WIN32
            const char *tdir = getenv("TEMP");
            if (!tdir || tdir[0] == '\0') tdir = ".";
            (void)snprintf(tmp_path, sizeof(tmp_path), "%s\\asmie_ex06_export_%llu.asmie",
                           tdir, (unsigned long long)asmie_time_ns());
            target_out = tmp_path;
            is_temp    = 1;
#else
            (void)snprintf(tmp_path, sizeof(tmp_path), "/tmp/asmie_ex06_export_XXXXXX");
            int fd = mkstemp(tmp_path);
            if (fd < 0) {
                perror("mkstemp");
                all_ok = 0;
            } else {
                (void)close(fd);
                target_out = tmp_path;
                is_temp    = 1;
            }
#endif
        }

        if (all_ok && target_out) {
            uint32_t exp_flags = ASMIE_FILE_FLAG_XIP_READY |
                                 ASMIE_FILE_FLAG_HAS_VOCAB |
                                 ASMIE_FILE_FLAG_HAS_CRC32;
            st = asmie_native_export_file(&model, target_out, 64U, exp_flags);
            if (st != ASMIE_OK) {
                fprintf(stderr, "Error: asmie_native_export_file failed: %s\n",
                        asmie_status_str(st));
                all_ok = 0;
            } else {
                asmie_load_options_t ropts = asmie_load_default_options();
                ropts.verify_crc = 1U;
                asmie_model_t reloaded;
                memset(&reloaded, 0, sizeof(reloaded));
                st = asmie_model_load_file(&reloaded, target_out, &ropts);
                if (st != ASMIE_OK) {
                    fprintf(stderr, "Error: reload exported .asmie failed: %s\n",
                            asmie_status_str(st));
                    all_ok = 0;
                } else {
                    float   *r_logits = NULL;
                    uint32_t r_vocab  = 0U;
                    int32_t  r_toks[8];
                    if (run_probe_eval(&reloaded, &r_logits, &r_vocab, r_toks) &&
                        r_vocab == ref_vocab) {
                        float rdiff = calc_max_abs_diff(ref_logits, r_logits, ref_vocab);
                        int   rteq  = (memcmp(ref_toks, r_toks, sizeof(ref_toks)) == 0);
                        printf("[EXPORT] Native .asmie v1 XIP round-trip (64B aligned + CRC32):\n"
                               "  Path          : %s (%.1f KiB)\n"
                               "  Logit Diff    : %.3e | Greedy Tokens: %s\n",
                               is_temp ? "<temp cleaned up>" : target_out,
                               (double)reloaded.io.size / 1024.0,
                               (double)rdiff,
                               rteq ? "BIT-IDENTICAL" : "MISMATCH");
                        if (rdiff != 0.0f || !rteq) {
                            fprintf(stderr, "Error: expected exact 0.000e+00 round-trip logits, got %.3e\n",
                                    (double)rdiff);
                            all_ok = 0;
                        }
                        free(r_logits);
                    } else {
                        free(r_logits);
                        all_ok = 0;
                    }
                    asmie_model_free(&reloaded);
                }

                /* Prove CRC32 tamper detection by flipping 1 byte in memory */
                if (all_ok) {
                    FILE *fp = fopen(target_out, "rb");
                    if (fp) {
                        (void)fseek(fp, 0, SEEK_END);
                        long fsz = ftell(fp);
                        rewind(fp);
                        if (fsz > 96L) {
                            uint8_t *copy = (uint8_t *)malloc((size_t)fsz);
                            if (copy && fread(copy, 1U, (size_t)fsz, fp) == (size_t)fsz) {
                                copy[80] ^= 0x5AU; /* Corrupt 1 byte inside hparams */
                                asmie_io_t bad_io;
                                memset(&bad_io, 0, sizeof(bad_io));
                                (void)asmie_io_from_memory(
                                    &bad_io, copy, (size_t)fsz,
                                    ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP);
                                asmie_model_t bad_m;
                                memset(&bad_m, 0, sizeof(bad_m));
                                asmie_load_options_t bopts = asmie_load_default_options();
                                bopts.verify_crc = 1U;
                                asmie_status_t bst = asmie_model_load_io(&bad_m, &bad_io, &bopts);
                                printf("[CRC32]  1-byte tamper check -> %s (%s)\n",
                                       asmie_status_str(bst),
                                       (bst == ASMIE_ERR_CORRUPT) ? "REJECTED OK" : "FAILED");
                                if (bst != ASMIE_ERR_CORRUPT) {
                                    all_ok = 0;
                                    if (bst == ASMIE_OK) asmie_model_free(&bad_m);
                                }
                                asmie_io_close(&bad_io);
                            }
                            free(copy);
                        }
                        (void)fclose(fp);
                    }
                }
            }

            if (is_temp) {
#ifdef _WIN32
                (void)remove(tmp_path);
#else
                (void)unlink(tmp_path);
#endif
            }
        }
    }

    free(ref_logits);
    asmie_model_free(&model);
    printf("[DONE] Format pipeline %s\n", all_ok ? "PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
