/*
 * ASMIE - Assembly Inference Engine
 * main.c - Hosted Command-Line Interface (`asmie-cli`)
 *
 * Zero external dependencies (pure ISO C99 + libasmie).
 */

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Sane CLI abuse-prevention limits */
#define ASMIE_CLI_MAX_TOKENS       UINT32_C(65536)
#define ASMIE_CLI_MAX_THREADS      UINT32_C(256)
#define ASMIE_CLI_MAX_SEQ          UINT32_C(131072)
#define ASMIE_CLI_MAX_DRAFT_K      UINT32_C(16)
#define ASMIE_CLI_MAX_PROMPT_BYTES ((size_t)65536U)

static volatile sig_atomic_t g_cli_interrupted = 0;

static void cli_on_sigint(int sig) {
    ASMIE_UNUSED(sig);
    g_cli_interrupted = 1;
}

static const char *arch_name(asmie_arch_type_t arch) {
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

static const char *norm_name(asmie_norm_type_t n) {
    switch (n) {
        case ASMIE_NORM_RMS:       return "rmsnorm";
        case ASMIE_NORM_RMS_GEMMA: return "rmsnorm-gemma";
        case ASMIE_NORM_LAYER:     return "layernorm";
        case ASMIE_NORM_SUBLN:     return "subln";
        default:                   return "unknown";
    }
}

static const char *act_name(asmie_act_type_t a) {
    switch (a) {
        case ASMIE_ACT_SWIGLU: return "swiglu";
        case ASMIE_ACT_GEGLU:  return "geglu";
        case ASMIE_ACT_SILU:   return "silu";
        case ASMIE_ACT_GELU:   return "gelu";
        case ASMIE_ACT_RELU2:  return "relu2";
        default:               return "unknown";
    }
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "ASMIE v%s - Pure Cross-Platform Assembly LLM Inference Engine\n"
        "\n"
        "Usage: %s [options]\n"
        "\n"
        "Model & Format Options:\n"
        "  -m, --model <path>            Model file (.asmie, .gguf, .safetensors, .onnx, .bin)\n"
        "  --config <config.json>        Optional HuggingFace config.json (SafeTensors/ONNX)\n"
        "  --tokenizer <path>            Optional external tokenizer.bin / tokenizer.json\n"
        "  --export-asmie <out.asmie>    Export loaded model to XIP-ready .asmie v1 container\n"
        "  --no-mmap                     Disable OS mmap (use streamed file IO)\n"
        "  --stream                      Enable out-of-core layer streaming\n"
        "  --info                        Print CPU/ISA info (and model + RAM budget if --model set)\n"
        "\n"
        "Generation & Sampling Options:\n"
        "  -p, --prompt <text>           Input prompt text (default: \"\")\n"
        "  -n, --max-tokens <N>          Maximum new tokens to generate (default: 64)\n"
        "  --temp <float>                Sampling temperature; 0 = greedy (default: 0.7)\n"
        "  --top-k <N>                   Top-K cutoff; 0 = disabled (default: 40)\n"
        "  --top-p <float>               Top-P nucleus threshold (default: 0.9)\n"
        "  --min-p <float>               Min-P threshold (default: 0.05)\n"
        "  --repeat-penalty <float>      Repetition penalty (default: 1.1)\n"
        "  --seed <u64>                  Deterministic PRNG seed (default: 42)\n"
        "\n"
        "Hardware, KV Cache & Speculative Options:\n"
        "  -t, --threads <N>             Worker thread count; 0 = auto (default: 0)\n"
        "  --isa <tier>                  Force ISA: auto|portable|sse2|avx2|avx512|neon|i8mm|sve2|armv7|rvv|wasm\n"
        "  --kv-dtype <dtype>            KV cache dtype: f32|f16|i8|q8_0|q4_0 (default: f32)\n"
        "  --sink-len <N>                StreamingLLM pinned attention-sink tokens (default: 0)\n"
        "  --ring-cap <N>                Total KV cache sequence capacity (default: model max)\n"
        "  --speculative <mode>          Speculative decoding: off|ngram|layerskip|draft (default: off)\n"
        "  --draft-model <path>          External draft model path (for --speculative draft)\n"
        "  --draft-k <N>                 Speculative draft tokens per step (default: 4)\n"
        "  --draft-layer <N>             LayerSkip early-exit layer index (default: auto)\n"
        "  --no-fused                    Disable fused RMSNorm+Q8_0 & Gate+Up SwiGLU paths\n"
        "  -v, --version                 Print version and exit\n"
        "  -h, --help                    Show this help message\n",
        ASMIE_VERSION_STRING, prog);
}

static int parse_isa_flag(const char *s, uint64_t *mask_out) {
    if (strcmp(s, "auto") == 0) {
        *mask_out = 0U;
        return 1;
    }
    if (strcmp(s, "portable") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE;
        return 1;
    }
    if (strcmp(s, "sse2") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2;
        return 1;
    }
    if (strcmp(s, "avx2") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2 | ASMIE_ISA_X86_SSSE3 |
                    ASMIE_ISA_X86_SSE4_1 | ASMIE_ISA_X86_AVX | ASMIE_ISA_X86_AVX2 |
                    ASMIE_ISA_X86_FMA | ASMIE_ISA_X86_F16C;
        return 1;
    }
    if (strcmp(s, "avx512") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2 | ASMIE_ISA_X86_SSSE3 |
                    ASMIE_ISA_X86_SSE4_1 | ASMIE_ISA_X86_AVX | ASMIE_ISA_X86_AVX2 |
                    ASMIE_ISA_X86_FMA | ASMIE_ISA_X86_F16C |
                    ASMIE_ISA_X86_AVX512F | ASMIE_ISA_X86_AVX512BW |
                    ASMIE_ISA_X86_AVX512VL | ASMIE_ISA_X86_AVX512_VNNI;
        return 1;
    }
    if (strcmp(s, "neon") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_ARM64_NEON |
                    ASMIE_ISA_ARM64_FP16 | ASMIE_ISA_ARM64_DOTPROD;
        return 1;
    }
    if (strcmp(s, "i8mm") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_ARM64_NEON |
                    ASMIE_ISA_ARM64_FP16 | ASMIE_ISA_ARM64_DOTPROD |
                    ASMIE_ISA_ARM64_I8MM;
        return 1;
    }
    if (strcmp(s, "sve2") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_ARM64_NEON |
                    ASMIE_ISA_ARM64_FP16 | ASMIE_ISA_ARM64_DOTPROD |
                    ASMIE_ISA_ARM64_I8MM | ASMIE_ISA_ARM64_SVE |
                    ASMIE_ISA_ARM64_SVE2;
        return 1;
    }
    if (strcmp(s, "armv7") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_ARM_DSP |
                    ASMIE_ISA_ARM_VFP_F32 | ASMIE_ISA_ARM_NEON32;
        return 1;
    }
    if (strcmp(s, "rvv") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_RV_GC | ASMIE_ISA_RV_RVV_1_0;
        return 1;
    }
    if (strcmp(s, "wasm") == 0) {
        *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_WASM_SIMD128;
        return 1;
    }
    return 0;
}

static int parse_u32_arg(const char *opt, const char *s, uint32_t *out) {
    if (!s || s[0] == '\0' || s[0] == '-' || s[0] == '+') {
        fprintf(stderr, "Error: invalid unsigned integer for %s: '%s'\n", opt, s ? s : "");
        return 0;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || v > (unsigned long long)UINT32_MAX) {
        fprintf(stderr, "Error: invalid unsigned integer for %s: '%s'\n", opt, s);
        return 0;
    }
    *out = (uint32_t)v;
    return 1;
}

static int parse_u64_arg(const char *opt, const char *s, uint64_t *out) {
    if (!s || s[0] == '\0' || s[0] == '-' || s[0] == '+') {
        fprintf(stderr, "Error: invalid 64-bit unsigned integer for %s: '%s'\n", opt, s ? s : "");
        return 0;
    }
    errno = 0;
    char *end = NULL;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0') {
        fprintf(stderr, "Error: invalid 64-bit unsigned integer for %s: '%s'\n", opt, s);
        return 0;
    }
    *out = (uint64_t)v;
    return 1;
}

static int parse_f32_arg(const char *opt, const char *s,
                         double min_v, int min_inclusive,
                         double max_v, int max_inclusive,
                         float *out) {
    if (!s || s[0] == '\0') {
        fprintf(stderr, "Error: invalid number for %s: ''\n", opt);
        return 0;
    }
    errno = 0;
    char *end = NULL;
    double v = strtod(s, &end);
    if (errno == ERANGE || !end || *end != '\0' || !isfinite(v)) {
        fprintf(stderr, "Error: invalid finite float for %s: '%s'\n", opt, s);
        return 0;
    }
    if ((min_inclusive ? (v < min_v) : (v <= min_v)) ||
        (max_inclusive ? (v > max_v) : (v >= max_v))) {
        fprintf(stderr, "Error: value out of range for %s: '%s'\n", opt, s);
        return 0;
    }
    *out = (float)v;
    return 1;
}

static int require_next_arg(int argc, char **argv, int *i, const char *opt, const char **val_out) {
    if (*i + 1 >= argc) {
        fprintf(stderr, "Error: option '%s' requires a value\n", opt);
        return 0;
    }
    *val_out = argv[++(*i)];
    return 1;
}

static int parse_kv_dtype(const char *s, asmie_dtype_t *dt_out) {
    if (strcmp(s, "f32") == 0)  { *dt_out = ASMIE_DTYPE_F32;  return 1; }
    if (strcmp(s, "f16") == 0)  { *dt_out = ASMIE_DTYPE_F16;  return 1; }
    if (strcmp(s, "i8") == 0)   { *dt_out = ASMIE_DTYPE_I8;   return 1; }
    if (strcmp(s, "q8_0") == 0) { *dt_out = ASMIE_DTYPE_Q8_0; return 1; }
    if (strcmp(s, "q4_0") == 0) { *dt_out = ASMIE_DTYPE_Q4_0; return 1; }
    return 0;
}

static int parse_spec_mode(const char *s, asmie_spec_mode_t *mode_out) {
    if (strcmp(s, "off") == 0 || strcmp(s, "none") == 0) {
        *mode_out = ASMIE_SPEC_NONE;
        return 1;
    }
    if (strcmp(s, "ngram") == 0) {
        *mode_out = ASMIE_SPEC_NGRAM;
        return 1;
    }
    if (strcmp(s, "layerskip") == 0) {
        *mode_out = ASMIE_SPEC_LAYERSKIP;
        return 1;
    }
    if (strcmp(s, "draft") == 0 || strcmp(s, "draft-model") == 0) {
        *mode_out = ASMIE_SPEC_DRAFT_MODEL;
        return 1;
    }
    return 0;
}

static void print_cpu_info(uint64_t isa_force) {
    asmie_cpu_info_t ci;
    asmie_cpu_get_info(&ci);
    asmie_kops_t kops;
    asmie_kernels_init(&kops, isa_force);

    printf("ASMIE v%s\n", ASMIE_VERSION_STRING);
    printf("  CPU Arch      : %s (%u cores, L1d=%u KB, L2=%u KB, VLEN=%u B)\n",
           ci.arch_name[0] ? ci.arch_name : "generic",
           ci.num_cores,
           ci.l1d_bytes / 1024U,
           ci.l2_bytes / 1024U,
           ci.vlen_bytes);
    printf("  Active Backend: %s (ISA mask=0x%016llx)\n",
           kops.backend_name ? kops.backend_name : "portable-c99",
           (unsigned long long)kops.active_isa);
}

static void print_model_info(const asmie_model_t *model,
                             const asmie_ctx_params_t *cparams) {
    const asmie_model_config_t *c = &model->cfg;
    asmie_memory_budget_t b;
    asmie_status_t st = asmie_ctx_estimate_memory(model, cparams, &b);

    printf("Model Info:\n");
    printf("  Format        : %s (%.2f MB)\n",
           asmie_format_name((asmie_format_t)model->format_id),
           (double)model->io.size / (1024.0 * 1024.0));
    printf("  Architecture  : %s (norm=%s, act=%s, dtype=%s)\n",
           arch_name(c->arch), norm_name(c->norm_type),
           act_name(c->act_type), asmie_dtype_name(c->weight_dtype));
    printf("  Dimensions    : layers=%u hidden=%u ffn=%u heads=%u kv_heads=%u head_dim=%u\n",
           c->n_layers, c->hidden_size, c->intermediate_size,
           c->n_heads, c->n_kv_heads ? c->n_kv_heads : c->n_heads,
           c->head_dim ? c->head_dim : (c->n_heads ? c->hidden_size / c->n_heads : 0U));
    printf("  Vocab / Ctx   : vocab=%u max_seq=%u rope_theta=%.1f\n",
           c->vocab_size, c->max_seq_len, (double)c->rope_freq_base);
    if (c->n_experts > 1U) {
        printf("  Sparse MoE    : experts=%u active_top_k=%u shared=%u expert_ffn=%u\n",
               c->n_experts, c->n_experts_used, c->n_shared_experts, c->expert_ffn_dim);
    }
    if (c->kv_lora_rank > 0U) {
        printf("  DeepSeek MLA  : kv_lora=%u q_lora=%u nope=%u rope=%u v_dim=%u\n",
               c->kv_lora_rank, c->q_lora_rank, c->qk_nope_head_dim,
               c->qk_rope_head_dim, c->v_head_dim);
    }
    if (st == ASMIE_OK) {
        printf("Deterministic RAM Budget (kv=%s, sink=%u):\n",
               asmie_dtype_name(cparams->kv_dtype), cparams->kv_sink_len);
        printf("  Activations   : %.2f KB (static-liveness aliased)\n",
               (double)b.activation_peak_bytes / 1024.0);
        printf("  KV Cache      : %.2f KB\n", (double)b.kv_cache_bytes / 1024.0);
        printf("  LUT/Quant Tmp : %.2f KB\n", (double)b.lut_scratch_bytes / 1024.0);
        printf("  Total RAM     : %.2f KB (%.2f MB)\n",
               (double)b.total_ram_bytes / 1024.0,
               (double)b.total_ram_bytes / (1024.0 * 1024.0));
    }
}

typedef struct cli_stream_ctx_s {
    uint64_t t_start_ns;
    uint64_t t_first_tok_ns;
    uint32_t count;
} cli_stream_ctx_t;

static int cli_on_token(int32_t token_id, const char *piece,
                        size_t piece_len, void *user_ctx) {
    ASMIE_UNUSED(token_id);
    if (g_cli_interrupted) {
        return 1;
    }
    cli_stream_ctx_t *sc = (cli_stream_ctx_t *)user_ctx;
    if (sc->count == 0U) {
        sc->t_first_tok_ns = asmie_time_ns();
    }
    sc->count++;
    if (piece && piece_len > 0U) {
        fwrite(piece, 1U, piece_len, stdout);
        fflush(stdout);
    }
    return g_cli_interrupted ? 1 : 0;
}

int main(int argc, char **argv) {
    const char *model_path       = NULL;
    const char *draft_model_path = NULL;
    const char *export_path      = NULL;
    const char *prompt           = "";
    int         info_only        = 0;

    asmie_load_options_t lopts = asmie_load_default_options();
    asmie_ctx_params_t   cparams = asmie_ctx_default_params();
    asmie_gen_params_t   gparams = asmie_gen_default_params();

    gparams.max_new_tokens      = 64U;
    gparams.sampler.temperature = 0.7f;

    int i;
    for (i = 1; i < argc; i++) {
        const char *arg = argv[i];
        const char *val = NULL;
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(arg, "-v") == 0 || strcmp(arg, "--version") == 0) {
            printf("asmie-cli %s\n", ASMIE_VERSION_STRING);
            return 0;
        } else if (strcmp(arg, "--info") == 0) {
            info_only = 1;
        } else if (strcmp(arg, "--no-mmap") == 0) {
            lopts.use_mmap = 0U;
        } else if (strcmp(arg, "--stream") == 0) {
            lopts.stream_layers = 1U;
        } else if (strcmp(arg, "--no-fused") == 0) {
            cparams.enable_fused_ops = 0U;
        } else if (strcmp(arg, "-m") == 0 || strcmp(arg, "--model") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 1;
            model_path = val;
        } else if (strcmp(arg, "--draft-model") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 1;
            draft_model_path = val;
        } else if (strcmp(arg, "--config") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 1;
            lopts.config_json_path = val;
        } else if (strcmp(arg, "--tokenizer") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 1;
            lopts.tokenizer_path = val;
        } else if (strcmp(arg, "--export-asmie") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 1;
            export_path = val;
        } else if (strcmp(arg, "-p") == 0 || strcmp(arg, "--prompt") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 1;
            prompt = val;
        } else if (strcmp(arg, "-n") == 0 || strcmp(arg, "--max-tokens") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &gparams.max_new_tokens)) return 1;
        } else if (strcmp(arg, "--temp") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 1e6, 1, &gparams.sampler.temperature)) return 1;
        } else if (strcmp(arg, "--top-k") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &gparams.sampler.top_k)) return 1;
        } else if (strcmp(arg, "--top-p") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 0, 1.0, 1, &gparams.sampler.top_p)) return 1;
        } else if (strcmp(arg, "--min-p") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 1.0, 1, &gparams.sampler.min_p)) return 1;
        } else if (strcmp(arg, "--repeat-penalty") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 0, 1e4, 1, &gparams.sampler.repeat_penalty)) return 1;
        } else if (strcmp(arg, "--seed") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u64_arg(arg, val, &gparams.sampler.seed)) return 1;
        } else if (strcmp(arg, "-t") == 0 || strcmp(arg, "--threads") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.n_threads)) return 1;
        } else if (strcmp(arg, "--isa") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 1;
            if (!parse_isa_flag(val, &cparams.isa_force_mask)) {
                fprintf(stderr, "Error: unknown --isa '%s'\n", val);
                return 1;
            }
        } else if (strcmp(arg, "--kv-dtype") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 1;
            if (!parse_kv_dtype(val, &cparams.kv_dtype)) {
                fprintf(stderr, "Error: unknown --kv-dtype '%s'\n", val);
                return 1;
            }
        } else if (strcmp(arg, "--sink-len") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.kv_sink_len)) return 1;
        } else if (strcmp(arg, "--ring-cap") == 0 || strcmp(arg, "--max-seq") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.max_seq_len)) return 1;
        } else if (strcmp(arg, "--speculative") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 1;
            if (!parse_spec_mode(val, &cparams.spec.mode)) {
                fprintf(stderr, "Error: unknown --speculative '%s'\n", val);
                return 1;
            }
        } else if (strcmp(arg, "--draft-k") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.spec.draft_k)) return 1;
        } else if (strcmp(arg, "--draft-layer") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.spec.draft_exit_layer)) return 1;
        } else {
            fprintf(stderr, "Error: unrecognized option '%s'\n", arg);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (gparams.max_new_tokens > ASMIE_CLI_MAX_TOKENS) {
        fprintf(stderr, "Error: --max-tokens (%u) exceeds limit (%u)\n",
                gparams.max_new_tokens, ASMIE_CLI_MAX_TOKENS);
        return 1;
    }
    if (cparams.n_threads > ASMIE_CLI_MAX_THREADS) {
        fprintf(stderr, "Error: --threads (%u) exceeds limit (%u)\n",
                cparams.n_threads, ASMIE_CLI_MAX_THREADS);
        return 1;
    }
    if (cparams.max_seq_len > ASMIE_CLI_MAX_SEQ) {
        fprintf(stderr, "Error: --ring-cap/--max-seq (%u) exceeds limit (%u)\n",
                cparams.max_seq_len, ASMIE_CLI_MAX_SEQ);
        return 1;
    }
    if (cparams.spec.draft_k > ASMIE_CLI_MAX_DRAFT_K) {
        fprintf(stderr, "Error: --draft-k (%u) exceeds limit (%u)\n",
                cparams.spec.draft_k, ASMIE_CLI_MAX_DRAFT_K);
        return 1;
    }
    size_t prompt_len = strlen(prompt);
    if (prompt_len > ASMIE_CLI_MAX_PROMPT_BYTES) {
        fprintf(stderr, "Error: --prompt length (%zu bytes) exceeds limit (%zu bytes)\n",
                prompt_len, ASMIE_CLI_MAX_PROMPT_BYTES);
        return 1;
    }

    if (cparams.kv_sink_len > 0U && cparams.max_seq_len > 0U &&
        cparams.kv_sink_len >= cparams.max_seq_len) {
        fprintf(stderr, "Error: --sink-len (%u) must be strictly less than --ring-cap (%u)\n",
                cparams.kv_sink_len, cparams.max_seq_len);
        return 1;
    }

    if (cparams.spec.mode == ASMIE_SPEC_DRAFT_MODEL && !draft_model_path) {
        fprintf(stderr, "Error: --speculative draft requires --draft-model <path>\n");
        return 1;
    }

    if (info_only && !model_path) {
        print_cpu_info(cparams.isa_force_mask);
        return 0;
    }

    if (!model_path) {
        fprintf(stderr, "Error: --model <path> is required (or pass --info / --help)\n");
        return 1;
    }

    asmie_model_t model;
    asmie_model_t draft_model;
    int           has_draft_model = 0;
    memset(&model, 0, sizeof(model));
    memset(&draft_model, 0, sizeof(draft_model));
    asmie_status_t st = asmie_model_load_file(&model, model_path, &lopts);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed to load '%s': %s (%d)\n",
                model_path, asmie_status_str(st), (int)st);
        return 1;
    }

    if (draft_model_path) {
        st = asmie_model_load_file(&draft_model, draft_model_path, &lopts);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to load draft model '%s': %s (%d)\n",
                    draft_model_path, asmie_status_str(st), (int)st);
            asmie_model_free(&model);
            return 1;
        }
        has_draft_model = 1;
        cparams.spec.draft_model = &draft_model;
        if (cparams.spec.mode == ASMIE_SPEC_NONE) {
            cparams.spec.mode = ASMIE_SPEC_DRAFT_MODEL;
        }
    }

    if (info_only) {
        print_cpu_info(cparams.isa_force_mask);
        print_model_info(&model, &cparams);
        if (!export_path) {
            if (has_draft_model) asmie_model_free(&draft_model);
            asmie_model_free(&model);
            return 0;
        }
    }

    if (export_path) {
        uint32_t eflags = ASMIE_FILE_FLAG_XIP_READY | ASMIE_FILE_FLAG_HAS_CRC32;
        if (model.tokenizer.vocab_size > 0U && model.tokenizer.string_blob) {
            eflags |= ASMIE_FILE_FLAG_HAS_VOCAB;
        }
        st = asmie_native_export_file(&model, export_path, 64U, eflags);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to export '%s': %s (%d)\n",
                    export_path, asmie_status_str(st), (int)st);
            if (has_draft_model) asmie_model_free(&draft_model);
            asmie_model_free(&model);
            return 1;
        }
        fprintf(stderr, "[asmie] Exported XIP-ready .asmie v1 model -> %s\n", export_path);
        if (has_draft_model) asmie_model_free(&draft_model);
        asmie_model_free(&model);
        return 0;
    }

    asmie_ctx_t *ctx = NULL;
    st = asmie_ctx_create(&ctx, &model, &cparams);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed to create inference context: %s (%d)\n",
                asmie_status_str(st), (int)st);
        if (has_draft_model) asmie_model_free(&draft_model);
        asmie_model_free(&model);
        return 1;
    }

    g_cli_interrupted = 0;
    (void)signal(SIGINT, cli_on_sigint);

    cli_stream_ctx_t sctx;
    sctx.t_start_ns     = asmie_time_ns();
    sctx.t_first_tok_ns = 0U;
    sctx.count          = 0U;

    gparams.on_token = cli_on_token;
    gparams.user_ctx = &sctx;

    if (prompt[0] != '\0') {
        fputs(prompt, stdout);
        fflush(stdout);
    }

    st = asmie_generate_text(ctx, prompt, prompt_len, &gparams);
    uint64_t t_done_ns = asmie_time_ns();
    fputc('\n', stdout);
    fflush(stdout);

    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: generation failed: %s (%d)\n",
                asmie_status_str(st), (int)st);
        asmie_ctx_destroy(ctx);
        if (has_draft_model) asmie_model_free(&draft_model);
        asmie_model_free(&model);
        return 1;
    }

    double ttft_ms = (sctx.t_first_tok_ns > sctx.t_start_ns)
                         ? ((double)(sctx.t_first_tok_ns - sctx.t_start_ns) / 1e6)
                         : 0.0;
    double total_s = (t_done_ns > sctx.t_start_ns)
                         ? ((double)(t_done_ns - sctx.t_start_ns) / 1e9)
                         : 0.0;
    double eval_s  = (double)ctx->perf.eval_time_ns / 1e9;
    double p_s     = (double)ctx->perf.prompt_time_ns / 1e9;
    double dec_tps = (eval_s > 0.0) ? ((double)ctx->perf.eval_tokens / eval_s) : 0.0;
    double pre_tps = (p_s > 0.0) ? ((double)ctx->perf.prompt_tokens / p_s) : 0.0;

    fprintf(stderr,
            "\n[asmie] backend=%s | tokens=%u | ttft=%.2f ms | "
            "prefill=%.1f tok/s | decode=%.1f tok/s | wall=%.3f s | peak_ram=%.2f KB",
            ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
            sctx.count, ttft_ms, pre_tps, dec_tps, total_s,
            (double)ctx->perf.peak_ram_bytes / 1024.0);
    if (ctx->perf.spec_drafted > 0U) {
        double acc_pct = 100.0 * (double)ctx->perf.spec_accepted / (double)ctx->perf.spec_drafted;
        fprintf(stderr, " | spec=%llu/%llu (%.1f%%)",
                (unsigned long long)ctx->perf.spec_accepted,
                (unsigned long long)ctx->perf.spec_drafted,
                acc_pct);
    }
    fputc('\n', stderr);

    asmie_ctx_destroy(ctx);
    if (has_draft_model) asmie_model_free(&draft_model);
    asmie_model_free(&model);
    return 0;
}
