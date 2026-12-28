/*
 * ASMIE - Assembly Inference Engine
 * main.c - Hosted Agent-Native Command-Line Interface (`asmie-cli`)
 *
 * Exit codes (strict contract):
 *   0 = Success
 *   1 = Runtime, verification, unsupported host ISA, sandbox, or I/O error
 *   2 = CLI usage, syntax, argument range, or missing required flag error
 *
 * Zero external dependencies (pure ISO C99 + libasmie).
 */

#ifndef _WIN32
#  ifndef _DEFAULT_SOURCE
#    define _DEFAULT_SOURCE
#  endif
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#    define _DARWIN_C_SOURCE
#  endif
#endif

#include "asmie/asmie.h"

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if ASMIE_OS_WINDOWS
#  include <fcntl.h>
#  include <io.h>
#  include <sys/stat.h>
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  if defined(__APPLE__)
#    include <sys/sysctl.h>
#  endif
#endif

/* Sane CLI abuse-prevention limits */
#define ASMIE_CLI_MAX_TOKENS       UINT32_C(65536)
#define ASMIE_CLI_MAX_THREADS      UINT32_C(256)
#define ASMIE_CLI_MAX_SEQ          UINT32_C(131072)
#define ASMIE_CLI_MAX_DRAFT_K      UINT32_C(16)
#define ASMIE_CLI_MAX_PROMPT_BYTES ((size_t)65536U)
#define ASMIE_CLI_MAX_CAPTURE      ((size_t)(16U * 1024U * 1024U))

static volatile sig_atomic_t g_cli_interrupted = 0;

static void cli_on_sigint(int sig) {
    ASMIE_UNUSED(sig);
    g_cli_interrupted = 1;
}

static FILE *cli_open_secure_write(const char *path) {
    if (!path || path[0] == '\0') {
        errno = EINVAL;
        return NULL;
    }
#if ASMIE_OS_WINDOWS
    {
        int fd = _open(path, _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
        if (fd < 0) {
            return NULL;
        }
        FILE *fp = _fdopen(fd, "wb");
        if (!fp) {
            int saved = errno;
            (void)_close(fd);
            (void)remove(path);
            errno = saved;
            return NULL;
        }
        return fp;
    }
#else
    {
        int oflags = O_CREAT | O_EXCL | O_WRONLY;
#ifdef O_NOFOLLOW
        oflags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
        oflags |= O_CLOEXEC;
#endif
        int fd = open(path, oflags, (mode_t)0600);
        if (fd < 0) {
            return NULL;
        }
        FILE *fp = fdopen(fd, "wb");
        if (!fp) {
            int saved = errno;
            (void)close(fd);
            (void)unlink(path);
            errno = saved;
            return NULL;
        }
        return fp;
    }
#endif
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
        case ASMIE_ARCH_QWEN3_NEXT:   return "qwen3-next";
        case ASMIE_ARCH_LLAMA4:       return "llama4";
        case ASMIE_ARCH_GEMMA3:       return "gemma3";
        default:                      return "unknown";
    }
}

static const char *kv_type_label(const asmie_ctx_params_t *cparams) {
    if (cparams && (cparams->flags & ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT) != 0U) {
        return "adaptive-tq";
    }
    if (cparams && (cparams->flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U) {
        return "turboquant";
    }
    return asmie_dtype_name(cparams ? cparams->kv_dtype : ASMIE_DTYPE_F32);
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

/* ============================================================================
 * 1. RFC 8259 JSON Output Helpers (Safe UTF-8 + Control-Char Escaping)
 * ============================================================================ */

static size_t valid_utf8_seq_len(const uint8_t *s, size_t rem) {
    if (rem == 0U) return 0U;
    uint8_t b0 = s[0];
    if (b0 < 0x80U) return 1U;
    if (b0 >= 0xC2U && b0 <= 0xDFU) {
        if (rem >= 2U && (s[1] & 0xC0U) == 0x80U) return 2U;
        return 0U;
    }
    if (b0 == 0xE0U) {
        if (rem >= 3U && s[1] >= 0xA0U && s[1] <= 0xBFU && (s[2] & 0xC0U) == 0x80U) return 3U;
        return 0U;
    }
    if ((b0 >= 0xE1U && b0 <= 0xECU) || (b0 >= 0xEEU && b0 <= 0xEFU)) {
        if (rem >= 3U && (s[1] & 0xC0U) == 0x80U && (s[2] & 0xC0U) == 0x80U) return 3U;
        return 0U;
    }
    if (b0 == 0xEDU) {
        if (rem >= 3U && s[1] >= 0x80U && s[1] <= 0x9FU && (s[2] & 0xC0U) == 0x80U) return 3U;
        return 0U;
    }
    if (b0 == 0xF0U) {
        if (rem >= 4U && s[1] >= 0x90U && s[1] <= 0xBFU &&
            (s[2] & 0xC0U) == 0x80U && (s[3] & 0xC0U) == 0x80U) return 4U;
        return 0U;
    }
    if (b0 >= 0xF1U && b0 <= 0xF3U) {
        if (rem >= 4U && (s[1] & 0xC0U) == 0x80U &&
            (s[2] & 0xC0U) == 0x80U && (s[3] & 0xC0U) == 0x80U) return 4U;
        return 0U;
    }
    if (b0 == 0xF4U) {
        if (rem >= 4U && s[1] >= 0x80U && s[1] <= 0x8FU &&
            (s[2] & 0xC0U) == 0x80U && (s[3] & 0xC0U) == 0x80U) return 4U;
        return 0U;
    }
    return 0U;
}

static void json_write_escaped_len(FILE *fp, const char *s, size_t len) {
    fputc('"', fp);
    if (s) {
        const uint8_t *p = (const uint8_t *)s;
        size_t i = 0U;
        while (i < len) {
            uint8_t b = p[i];
            if (b == (uint8_t)'"') {
                fputs("\\\"", fp);
                i++;
            } else if (b == (uint8_t)'\\') {
                fputs("\\\\", fp);
                i++;
            } else if (b == (uint8_t)'\b') {
                fputs("\\b", fp);
                i++;
            } else if (b == (uint8_t)'\f') {
                fputs("\\f", fp);
                i++;
            } else if (b == (uint8_t)'\n') {
                fputs("\\n", fp);
                i++;
            } else if (b == (uint8_t)'\r') {
                fputs("\\r", fp);
                i++;
            } else if (b == (uint8_t)'\t') {
                fputs("\\t", fp);
                i++;
            } else if (b < 0x20U) {
                fprintf(fp, "\\u%04x", (unsigned int)b);
                i++;
            } else if (b < 0x80U) {
                fputc((int)b, fp);
                i++;
            } else {
                size_t seq = valid_utf8_seq_len(p + i, len - i);
                if (seq > 0U) {
                    (void)fwrite(p + i, 1U, seq, fp);
                    i += seq;
                } else {
                    fprintf(fp, "\\u%04x", (unsigned int)b);
                    i++;
                }
            }
        }
    }
    fputc('"', fp);
}

static void json_write_escaped(FILE *fp, const char *s) {
    json_write_escaped_len(fp, s, s ? strlen(s) : 0U);
}

static void json_write_isa_array(FILE *fp, uint64_t mask) {
    fputc('[', fp);
    int first = 1;
    uint32_t bit;
    for (bit = 0U; bit < 64U; bit++) {
        uint64_t b = (UINT64_C(1) << bit);
        if ((mask & b) != 0U) {
            const char *name = asmie_isa_name(b);
            if (!name || name[0] == '\0') {
                continue;
            }
            if (!first) {
                fputs(", ", fp);
            }
            json_write_escaped(fp, name);
            first = 0;
        }
    }
    fputc(']', fp);
}

static void json_write_sandbox_layers(FILE *fp, uint32_t layers) {
    fputc('[', fp);
    int first = 1;
    if ((layers & ASMIE_SANDBOX_LAYER_NO_NEW_PRIVS) != 0U) {
        fputs("\"no_new_privs\"", fp);
        first = 0;
    }
    if ((layers & ASMIE_SANDBOX_LAYER_RLIMIT) != 0U) {
        if (!first) fputs(", ", fp);
        fputs("\"rlimit\"", fp);
        first = 0;
    }
    if ((layers & ASMIE_SANDBOX_LAYER_SECCOMP) != 0U) {
        if (!first) fputs(", ", fp);
        fputs("\"seccomp\"", fp);
        first = 0;
    }
    if ((layers & ASMIE_SANDBOX_LAYER_LANDLOCK) != 0U) {
        if (!first) fputs(", ", fp);
        fputs("\"landlock\"", fp);
    }
    fputc(']', fp);
}

static void json_write_profile_entry(FILE *fp, const char *name,
                                     const asmie_op_profile_entry_t *e,
                                     int trailing_comma) {
    fprintf(fp, "    \"%s\": {\"calls\": %llu, \"ns\": %llu, \"cycles\": %llu}%s\n",
            name,
            (unsigned long long)e->calls,
            (unsigned long long)e->ns,
            (unsigned long long)e->cycles,
            trailing_comma ? "," : "");
}

static void json_write_profile_obj(FILE *fp, const asmie_op_profile_t *p) {
    fputs("{\n", fp);
    fprintf(fp, "    \"tokens_profiled\": %llu,\n",
            (unsigned long long)p->tokens_profiled);
    json_write_profile_entry(fp, "norm",    &p->norm,    1);
    json_write_profile_entry(fp, "qkv",     &p->qkv,     1);
    json_write_profile_entry(fp, "rope",    &p->rope,    1);
    json_write_profile_entry(fp, "attn",    &p->attn,    1);
    json_write_profile_entry(fp, "ffn",     &p->ffn,     1);
    json_write_profile_entry(fp, "lm_head", &p->lm_head, 1);
    json_write_profile_entry(fp, "sample",  &p->sample,  1);
    json_write_profile_entry(fp, "other",   &p->other,   0);
    fputs("  }", fp);
}

/* ============================================================================
 * 2. Usage & Argument Parsers
 * ============================================================================ */

static void print_usage(const char *prog) {
    fprintf(stderr,
        "ASMIE v%s - Pure Cross-Platform Assembly LLM Inference Engine\n"
        "\n"
        "Usage: %s [options]\n"
        "       %s bench [--json] [--suite <all|roofline|gemm|gemv|quant|attn|tokenizer|grammar|spec|radix|kv|e2e>]\n"
        "                [--quick] [--runs N] [--threads T] [--isa <tier>] [--model <path>]\n"
        "                [--baseline <file.json>] [--max-regression <pct>]\n"
        "\n"
        "Model, Format & Integrity Options:\n"
        "  -m, --model <path>            Model file (.asmie, .gguf, .safetensors, .onnx, .bin)\n"
        "  --config <config.json>        Optional HuggingFace config.json (SafeTensors/ONNX)\n"
        "  --tokenizer <path>            Optional external tokenizer.bin / tokenizer.json\n"
        "  --export-asmie <out.asmie>    Export loaded model to XIP-ready .asmie v1 container\n"
        "  --export-sha256               Append trailing SHA-256 digest during --export-asmie\n"
        "  --verify-sha256 <hex|embedded> Verify model SHA-256 (64-hex digest or 'embedded')\n"
        "  --no-mmap                     Disable OS mmap (use streamed file IO)\n"
        "  --stream                      Enable out-of-core layer streaming\n"
        "  --info                        Print CPU/ISA info (and model + RAM budget if --model set)\n"
        "  --host-features               Print detected host CPU/ISA capabilities and exit\n"
        "  --embed                       Emit L2-normalized prompt embedding vector (text or --json)\n"
        "  --nano-bench                  Run built-in ASMIE-NANO (<2 KB SRAM) integer benchmark\n"
        "  --bench                       Alias for 'bench' subcommand (asmie-bench-v2 suite)\n"
        "  --json                        Emit strict machine-readable JSON on stdout\n"
        "\n"
        "Generation, Sampling & Constrained Decoding Options:\n"
        "  -p, --prompt <text>           Input prompt text (default: \"\")\n"
        "  -n, --max-tokens <N>          Maximum new tokens to generate (default: 64)\n"
        "  --temp <float>                Sampling temperature; 0 = greedy (default: 0.7)\n"
        "  --top-k <N>                   Top-K cutoff; 0 = disabled (default: 40)\n"
        "  --top-p <float>               Top-P nucleus threshold (default: 0.9)\n"
        "  --min-p <float>               Min-P threshold (default: 0.05)\n"
        "  --top-nsigma <float>          Top-NSigma statistical logit cutoff (0 = off)\n"
        "  --dry-mult <float>            DRY sequence repetition multiplier (0 = off)\n"
        "  --dry-base <float>            DRY exponential base (default: 1.75)\n"
        "  --xtc-prob <float>            XTC exclude-top-choices probability in [0,1] (0 = off)\n"
        "  --xtc-thresh <float>          XTC probability threshold in (0,0.5] (default: 0.1)\n"
        "  --dynatemp <float>            DynaTemp entropy-adaptive +/- range (0 = off)\n"
        "  --mirostat-tau <float>        Mirostat v2 target surprise tau (0 = off)\n"
        "  --dola                        Enable DoLa premature-layer contrastive decoding\n"
        "  --repeat-penalty <float>      Repetition penalty (default: 1.1)\n"
        "  --seed <u64>                  Deterministic PRNG seed (default: 42)\n"
        "  --json-mode                   Enforce strict zero-malloc RFC 8259 JSON grammar FSM\n"
        "\n",
        ASMIE_VERSION_STRING, prog, prog);
    fprintf(stderr,
        "Hardware, Acceleration, Security, Profiling & Receipt Options:\n"
        "  -t, --threads <N>             Worker thread count; 0 = auto physical cores (default: 0)\n"
        "  --isa <tier>                  Force ISA (fail-closed): auto|portable|sse2|avx2|avx512|neon|i8mm|sve2|armv7|rvv|wasm\n"
        "  --kv-type <type>              KV cache: f32|f16|i8|q8_0|q4_0|turboquant|adaptive-tq (alias: --kv-dtype)\n"
        "  --repack                      Enable online interleaved weight repacking for decode GEMV\n"
        "  --adaptive-kv                 Enable adaptive mixed-bit TurboQuant + QJL + H2O KV cache\n"
        "  --fast-tok                    Enable O(1) hash/trie fast tokenizer index on context\n"
        "  --fa2                         Enable FlashAttention-2 GQA tiled attention path\n"
        "  --sink-len <N>                StreamingLLM pinned attention-sink tokens (default: 0)\n"
        "  --ring-cap <N>                Total KV cache sequence capacity (default: model max)\n"
        "  --lora <path>                 Attach zero-malloc runtime .asml LoRA adapter\n"
        "  --lora-sha256 <hex>           Verify 64-hex SHA-256 digest of --lora adapter\n"
        "  --prefix-save <path>          Save Radix Prefix KV + recurrent state snapshot (ASPX)\n"
        "  --prefix-load <path>          Restore Radix Prefix KV + recurrent state snapshot (ASPX)\n"
        "  --spec-ngram                  Use training-free N-gram/suffix speculative decoding\n"
        "  --spec-tree                   Use O(1) SAM 16-node tree-verified speculative decoding\n"
        "  --speculative <mode>          Speculative decoding: off|ngram|layerskip|draft (default: off)\n"
        "  --draft-model <path>          External draft model path (for --speculative draft)\n"
        "  --draft-k <N>                 Speculative draft tokens/nodes per step (default: 4)\n"
        "  --draft-layer <N>             LayerSkip early-exit layer index (default: auto)\n"
        "  --no-fused                    Disable fused RMSNorm+Q8_0 & Gate+Up SwiGLU paths\n"
        "  --sandbox                     Apply irreversible OS sandbox after model load\n"
        "  --zeroize                     Securely zeroize RAM, KV cache, logits, and CLI buffers\n"
        "  --profile                     Enable opt-in per-op cycle and nanosecond profiler\n"
        "  --receipt <path>              Write canonical asmie-receipt-v1 JSON attestation file\n"
        "  --receipt-key <secret>        HMAC-SHA256 signing key (or ASMIE_RECEIPT_KEY env var)\n"
        "  -v, --version                 Print version and exit\n"
        "  -h, --help                    Show this help message\n"
        "\n"
        "Exit codes: 0 = ok, 1 = runtime/verify/ISA/sandbox error, 2 = CLI usage error\n");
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

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return (int)(c - '0');
    if (c >= 'a' && c <= 'f') return (int)(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return (int)(c - 'A' + 10);
    return -1;
}

static int parse_sha256_hex(const char *s, uint8_t out[32]) {
    if (!s || strlen(s) != 64U) {
        return 0;
    }
    size_t i;
    for (i = 0U; i < 32U; i++) {
        int hi = hex_nibble(s[2U * i]);
        int lo = hex_nibble(s[2U * i + 1U]);
        if (hi < 0 || lo < 0) {
            return 0;
        }
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return 1;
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

static int require_next_arg(int argc, char **argv, int *idx, const char *opt, const char **val_out) {
    if (*idx + 1 >= argc) {
        fprintf(stderr, "Error: option '%s' requires a value\n", opt);
        return 0;
    }
    *val_out = argv[++(*idx)];
    return 1;
}

static int parse_kv_dtype(const char *s, asmie_dtype_t *dt_out, uint32_t *flags_inout) {
    if (strcmp(s, "adaptive-tq") == 0 || strcmp(s, "adaptive_tq") == 0) {
        *dt_out = ASMIE_DTYPE_U8;
        if (flags_inout) {
            *flags_inout |= (ASMIE_CTX_FLAG_TURBOQUANT_KV | ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT);
        }
        return 1;
    }
    if (strcmp(s, "turboquant") == 0 || strcmp(s, "tq3") == 0) {
        *dt_out = ASMIE_DTYPE_U8;
        if (flags_inout) {
            *flags_inout &= ~ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT;
            *flags_inout |= ASMIE_CTX_FLAG_TURBOQUANT_KV;
        }
        return 1;
    }
    if (flags_inout) {
        *flags_inout &= ~(ASMIE_CTX_FLAG_TURBOQUANT_KV | ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT);
    }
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

/* ============================================================================
 * 3. Fail-Closed ISA Validation & Host Feature / Info Reporting
 * ============================================================================ */

static int validate_and_init_isa(uint64_t isa_force, asmie_kops_t *kops_out, int json_err) {
    uint64_t missing = 0U;
    asmie_status_t st = asmie_kernels_init_checked(kops_out, isa_force, &missing);
    if (st == ASMIE_OK) {
        return 1;
    }

    if (json_err) {
        fputs("{\"error\": \"unsupported_isa\", \"missing_mask\": \"0x", stderr);
        fprintf(stderr, "%016llx\", \"missing_features\": ", (unsigned long long)missing);
        json_write_isa_array(stderr, missing);
        fputs("}\n", stderr);
    } else {
        fprintf(stderr, "Error: requested --isa requires unsupported host CPU features (missing=0x%016llx:",
                (unsigned long long)missing);
        uint32_t bit;
        int first = 1;
        for (bit = 0U; bit < 64U; bit++) {
            uint64_t b = (UINT64_C(1) << bit);
            if ((missing & b) != 0U) {
                const char *nm = asmie_isa_name(b);
                fprintf(stderr, "%s%s", first ? " " : ", ", (nm && nm[0]) ? nm : "unknown");
                first = 0;
            }
        }
        fputs(")\n", stderr);
    }
    return 0;
}

static void print_host_features_text(const asmie_cpu_info_t *ci, const asmie_kops_t *kops) {
    printf("ASMIE v%s\n", ASMIE_VERSION_STRING);
    printf("  CPU Arch      : %s (%u cores, L1d=%u KB, L2=%u KB, L3=%u KB, VLEN=%u B)\n",
           ci->arch_name[0] ? ci->arch_name : "generic",
           ci->num_cores,
           ci->l1d_bytes / 1024U,
           ci->l2_bytes / 1024U,
           ci->l3_bytes / 1024U,
           ci->vlen_bytes);
    printf("  Host ISA Mask : 0x%016llx (", (unsigned long long)ci->isa_flags);
    uint32_t bit;
    int first = 1;
    for (bit = 0U; bit < 64U; bit++) {
        uint64_t b = (UINT64_C(1) << bit);
        if ((ci->isa_flags & b) != 0U) {
            const char *nm = asmie_isa_name(b);
            if (nm && nm[0]) {
                printf("%s%s", first ? "" : ", ", nm);
                first = 0;
            }
        }
    }
    printf(")\n");
    printf("  Active Backend: %s (ISA mask=0x%016llx, frontier=%s)\n",
           kops->backend_name ? kops->backend_name : "portable-c99",
           (unsigned long long)kops->active_isa,
           asmie_frontier_backend_name());
}

static void print_host_features_json_fields(FILE *fp, const asmie_cpu_info_t *ci,
                                            const asmie_kops_t *kops, const char *indent) {
    fprintf(fp, "%s\"arch\": ", indent);
    json_write_escaped(fp, ci->arch_name[0] ? ci->arch_name : "generic");
    fprintf(fp, ",\n%s\"num_cores\": %u,\n", indent, ci->num_cores);
    fprintf(fp, "%s\"l1d_bytes\": %u,\n", indent, ci->l1d_bytes);
    fprintf(fp, "%s\"l2_bytes\": %u,\n", indent, ci->l2_bytes);
    fprintf(fp, "%s\"l3_bytes\": %u,\n", indent, ci->l3_bytes);
    fprintf(fp, "%s\"cacheline_bytes\": %u,\n", indent, ci->cacheline_bytes);
    fprintf(fp, "%s\"vlen_bytes\": %u,\n", indent, ci->vlen_bytes);
    fprintf(fp, "%s\"isa_mask\": \"0x%016llx\",\n", indent, (unsigned long long)ci->isa_flags);
    fprintf(fp, "%s\"isa_features\": ", indent);
    json_write_isa_array(fp, ci->isa_flags);
    fprintf(fp, ",\n%s\"active_backend\": ", indent);
    json_write_escaped(fp, kops->backend_name ? kops->backend_name : "portable-c99");
    fprintf(fp, ",\n%s\"frontier_backend\": ", indent);
    json_write_escaped(fp, asmie_frontier_backend_name());
    fprintf(fp, ",\n%s\"active_isa_mask\": \"0x%016llx\"\n",
            indent, (unsigned long long)kops->active_isa);
}

static void print_model_info_text(const asmie_model_t *model,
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
               kv_type_label(cparams), cparams->kv_sink_len);
        printf("  Activations   : %.2f KB (static-liveness aliased)\n",
               (double)b.activation_peak_bytes / 1024.0);
        printf("  KV Cache      : %.2f KB\n", (double)b.kv_cache_bytes / 1024.0);
        printf("  LUT/Quant Tmp : %.2f KB\n", (double)b.lut_scratch_bytes / 1024.0);
        printf("  Total RAM     : %.2f KB (%.2f MB)\n",
               (double)b.total_ram_bytes / 1024.0,
               (double)b.total_ram_bytes / (1024.0 * 1024.0));
    }
}

static void print_info_json(const asmie_cpu_info_t *ci, const asmie_kops_t *kops,
                            const char *model_path, const asmie_model_t *model,
                            const asmie_ctx_params_t *cparams) {
    fputs("{\n  \"version\": ", stdout);
    json_write_escaped(stdout, ASMIE_VERSION_STRING);
    fputs(",\n  \"cpu\": {\n", stdout);
    print_host_features_json_fields(stdout, ci, kops, "    ");
    fputs("  }", stdout);

    if (model) {
        const asmie_model_config_t *c = &model->cfg;
        uint32_t eff_kv_h = c->n_kv_heads ? c->n_kv_heads : c->n_heads;
        uint32_t eff_hd   = c->head_dim ? c->head_dim
                                        : (c->n_heads ? (c->hidden_size / c->n_heads) : 0U);
        asmie_memory_budget_t b;
        asmie_status_t bst = asmie_ctx_estimate_memory(model, cparams, &b);

        fputs(",\n  \"model\": {\n    \"path\": ", stdout);
        json_write_escaped(stdout, model_path ? model_path : "");
        fputs(",\n    \"format\": ", stdout);
        json_write_escaped(stdout, asmie_format_name((asmie_format_t)model->format_id));
        fprintf(stdout, ",\n    \"file_bytes\": %llu,\n", (unsigned long long)model->io.size);
        fputs("    \"arch\": ", stdout);
        json_write_escaped(stdout, arch_name(c->arch));
        fputs(",\n    \"norm\": ", stdout);
        json_write_escaped(stdout, norm_name(c->norm_type));
        fputs(",\n    \"act\": ", stdout);
        json_write_escaped(stdout, act_name(c->act_type));
        fputs(",\n    \"weight_dtype\": ", stdout);
        json_write_escaped(stdout, asmie_dtype_name(c->weight_dtype));
        fprintf(stdout, ",\n    \"n_layers\": %u,\n", c->n_layers);
        fprintf(stdout, "    \"hidden_size\": %u,\n", c->hidden_size);
        fprintf(stdout, "    \"intermediate_size\": %u,\n", c->intermediate_size);
        fprintf(stdout, "    \"n_heads\": %u,\n", c->n_heads);
        fprintf(stdout, "    \"n_kv_heads\": %u,\n", eff_kv_h);
        fprintf(stdout, "    \"head_dim\": %u,\n", eff_hd);
        fprintf(stdout, "    \"vocab_size\": %u,\n", c->vocab_size);
        fprintf(stdout, "    \"max_seq_len\": %u,\n", c->max_seq_len);
        fprintf(stdout, "    \"rope_freq_base\": %.3f,\n", (double)c->rope_freq_base);
        fprintf(stdout, "    \"n_experts\": %u,\n", c->n_experts);
        fprintf(stdout, "    \"kv_lora_rank\": %u\n  }", c->kv_lora_rank);

        if (bst == ASMIE_OK) {
            fputs(",\n  \"ram_budget\": {\n    \"kv_dtype\": ", stdout);
            json_write_escaped(stdout, kv_type_label(cparams));
            fprintf(stdout, ",\n    \"kv_sink_len\": %u,\n", cparams->kv_sink_len);
            fprintf(stdout, "    \"activation_peak_bytes\": %llu,\n",
                    (unsigned long long)b.activation_peak_bytes);
            fprintf(stdout, "    \"kv_cache_bytes\": %llu,\n",
                    (unsigned long long)b.kv_cache_bytes);
            fprintf(stdout, "    \"lut_scratch_bytes\": %llu,\n",
                    (unsigned long long)b.lut_scratch_bytes);
            fprintf(stdout, "    \"stream_buf_bytes\": %llu,\n",
                    (unsigned long long)b.stream_buf_bytes);
            fprintf(stdout, "    \"total_ram_bytes\": %llu\n  }",
                    (unsigned long long)b.total_ram_bytes);
        }
    }
    fputs("\n}\n", stdout);
}

static void print_profile_text(FILE *fp, const asmie_op_profile_t *p) {
    uint64_t tot_ns = p->norm.ns + p->qkv.ns + p->rope.ns + p->attn.ns +
                      p->ffn.ns + p->lm_head.ns + p->sample.ns + p->other.ns;
    double inv_tot = (tot_ns > 0U) ? (100.0 / (double)tot_ns) : 0.0;
    fprintf(fp, "[asmie] Per-Op Profile (tokens=%llu):\n",
            (unsigned long long)p->tokens_profiled);
    fprintf(fp, "  %-8s %8s %12s %14s %6s\n", "op", "calls", "time_ms", "cycles", "share");
    const struct { const char *nm; const asmie_op_profile_entry_t *e; } rows[8] = {
        { "norm",    &p->norm    },
        { "qkv",     &p->qkv     },
        { "rope",    &p->rope    },
        { "attn",    &p->attn    },
        { "ffn",     &p->ffn     },
        { "lm_head", &p->lm_head },
        { "sample",  &p->sample  },
        { "other",   &p->other   }
    };
    size_t r;
    for (r = 0U; r < 8U; r++) {
        fprintf(fp, "  %-8s %8llu %12.3f %14llu %5.1f%%\n",
                rows[r].nm,
                (unsigned long long)rows[r].e->calls,
                (double)rows[r].e->ns / 1e6,
                (unsigned long long)rows[r].e->cycles,
                (double)rows[r].e->ns * inv_tot);
    }
}

/* ============================================================================
 * 4. Token Streaming Callback & Receipt Writer
 * ============================================================================ */

typedef struct cli_stream_ctx_s {
    uint64_t t_start_ns;
    uint64_t t_first_tok_ns;
    uint32_t count;
    int      capture;
    int      suppress_stdout;
    int      oom;
    char    *out_buf;
    size_t   out_len;
    size_t   out_cap;
} cli_stream_ctx_t;

static int cli_capture_append(cli_stream_ctx_t *sc, const char *piece, size_t piece_len) {
    if (!piece || piece_len == 0U) {
        return 1;
    }
    if (piece_len > ASMIE_CLI_MAX_CAPTURE || sc->out_len > ASMIE_CLI_MAX_CAPTURE - piece_len) {
        sc->oom = 1;
        return 0;
    }
    size_t need = sc->out_len + piece_len + 1U;
    if (need > sc->out_cap) {
        size_t new_cap = (sc->out_cap > 0U) ? sc->out_cap : 256U;
        while (new_cap < need) {
            if (new_cap > ASMIE_CLI_MAX_CAPTURE / 2U) {
                new_cap = ASMIE_CLI_MAX_CAPTURE + 1U;
                break;
            }
            new_cap *= 2U;
        }
        if (new_cap < need) {
            sc->oom = 1;
            return 0;
        }
        char *nbuf = (char *)realloc(sc->out_buf, new_cap);
        if (!nbuf) {
            sc->oom = 1;
            return 0;
        }
        sc->out_buf = nbuf;
        sc->out_cap = new_cap;
    }
    memcpy(sc->out_buf + sc->out_len, piece, piece_len);
    sc->out_len += piece_len;
    sc->out_buf[sc->out_len] = '\0';
    return 1;
}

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
    if (sc->capture && piece && piece_len > 0U) {
        if (!cli_capture_append(sc, piece, piece_len)) {
            return 1;
        }
    }
    if (!sc->suppress_stdout && piece && piece_len > 0U) {
        (void)fwrite(piece, 1U, piece_len, stdout);
        fflush(stdout);
    }
    return g_cli_interrupted ? 1 : 0;
}

static int write_receipt_file(FILE *fp,
                              const asmie_ctx_t *ctx,
                              const char *model_hex,
                              const char *prompt_hex,
                              const char *output_hex,
                              uint32_t tokens_generated,
                              uint64_t seed,
                              float temperature,
                              int json_mode,
                              uint32_t sandbox_layers,
                              const char *receipt_key,
                              size_t receipt_key_len) {
    char hmac_hex[65];
    int  has_hmac = 0;

    if (receipt_key && receipt_key_len > 0U) {
        char canonical[512];
        int clen = snprintf(
            canonical, sizeof(canonical),
            "asmie-receipt-v1\n"
            "model_sha256=%s\n"
            "prompt_sha256=%s\n"
            "output_sha256=%s\n"
            "tokens_generated=%u\n"
            "seed=%llu\n",
            model_hex, prompt_hex, output_hex,
            tokens_generated, (unsigned long long)seed);
        if (clen > 0 && (size_t)clen < sizeof(canonical)) {
            uint8_t mac[32];
            asmie_hmac_sha256(receipt_key, receipt_key_len,
                              canonical, (size_t)clen, mac);
            asmie_sha256_hex(mac, hmac_hex);
            asmie_secure_zero(mac, sizeof(mac));
            has_hmac = 1;
        }
        asmie_secure_zero(canonical, sizeof(canonical));
    }

    fputs("{\n", fp);
    fputs("  \"schema\": \"asmie-receipt-v1\",\n", fp);
    fputs("  \"version\": ", fp);
    json_write_escaped(fp, ASMIE_VERSION_STRING);
    fputs(",\n  \"backend\": ", fp);
    json_write_escaped(fp, ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99");
    fprintf(fp, ",\n  \"model_sha256\": \"%s\",\n", model_hex);
    fprintf(fp, "  \"prompt_sha256\": \"%s\",\n", prompt_hex);
    fprintf(fp, "  \"output_sha256\": \"%s\",\n", output_hex);
    fprintf(fp, "  \"prompt_tokens\": %llu,\n", (unsigned long long)ctx->perf.prompt_tokens);
    fprintf(fp, "  \"eval_tokens\": %llu,\n", (unsigned long long)ctx->perf.eval_tokens);
    fprintf(fp, "  \"tokens_generated\": %u,\n", tokens_generated);
    fprintf(fp, "  \"seed\": %llu,\n", (unsigned long long)seed);
    fprintf(fp, "  \"temperature\": %.6f,\n", (double)temperature);
    fprintf(fp, "  \"json_mode\": %s,\n", json_mode ? "true" : "false");
    fputs("  \"sandbox_layers\": ", fp);
    json_write_sandbox_layers(fp, sandbox_layers);
    if (has_hmac) {
        fprintf(fp, ",\n  \"hmac_sha256\": \"%s\"\n", hmac_hex);
    } else {
        fputc('\n', fp);
    }
    fputs("}\n", fp);

    return (fflush(fp) == 0 && !ferror(fp)) ? 1 : 0;
}

/* ============================================================================
 * 5. Built-In ASMIE-NANO (<2 KB SRAM) Benchmark & Prompt Embedding Handlers
 * ============================================================================ */

static int run_nano_bench(uint32_t n_tokens, uint64_t seed, int json_output, int use_zeroize) {
    uint8_t blob_buf[4096];
    uint32_t blob_bytes = asmie_nano_build_demo_blob(
        blob_buf, (uint32_t)sizeof(blob_buf), NULL, (uint32_t)(seed & UINT64_C(0xFFFFFFFF)));
    if (blob_bytes == 0U || blob_bytes > (uint32_t)sizeof(blob_buf)) {
        fprintf(stderr, "Error: asmie_nano_build_demo_blob() failed\n");
        return 1;
    }

    asmie_nano_model_t nmodel;
    int nst = asmie_nano_model_init(&nmodel, blob_buf, blob_bytes);
    if (nst != ASMIE_NANO_OK) {
        fprintf(stderr, "Error: asmie_nano_model_init() failed (%d)\n", nst);
        return 1;
    }

    uint32_t sram_req = asmie_nano_sram_required(&nmodel.hdr);
    uint8_t  sram_buf[2048];
    if (sram_req == 0U || sram_req > (uint32_t)sizeof(sram_buf)) {
        fprintf(stderr, "Error: nano SRAM requirement (%u B) exceeds 2048 B cap\n", sram_req);
        return 1;
    }

    asmie_nano_ctx_t nctx;
    nst = asmie_nano_ctx_init(&nctx, &nmodel, sram_buf, (uint32_t)sizeof(sram_buf));
    if (nst != ASMIE_NANO_OK) {
        fprintf(stderr, "Error: asmie_nano_ctx_init() failed (%d)\n", nst);
        return 1;
    }

    uint32_t steps = (n_tokens > 0U) ? n_tokens : 64U;
    uint16_t cur_tok = (uint16_t)(1U % (uint32_t)nmodel.hdr.vocab);
    uint32_t hash = UINT32_C(2166136261);

    uint64_t t0_ns  = asmie_time_ns();
    uint64_t c0_cyc = asmie_cycle_count();
    uint32_t s;
    for (s = 0U; s < steps; s++) {
        nst = asmie_nano_forward(&nctx, cur_tok, NULL);
        if (nst != ASMIE_NANO_OK) {
            fprintf(stderr, "Error: asmie_nano_forward() failed at step %u (%d)\n", s, nst);
            asmie_nano_ctx_zeroize(&nctx);
            return 1;
        }
        cur_tok = asmie_nano_argmax(nctx.scratch32, nmodel.hdr.vocab);
        hash ^= (uint32_t)(cur_tok & 0xFFU);
        hash *= UINT32_C(16777619);
    }
    uint64_t t1_ns  = asmie_time_ns();
    uint64_t c1_cyc = asmie_cycle_count();

    uint64_t elapsed_ns = (t1_ns >= t0_ns) ? (t1_ns - t0_ns) : 0U;
    uint64_t elapsed_cyc = (c1_cyc >= c0_cyc) ? (c1_cyc - c0_cyc) : 0U;
    double   wall_ms = (double)elapsed_ns / 1e6;
    double   tok_s   = (elapsed_ns > 0U) ? ((double)steps * 1e9 / (double)elapsed_ns) : 0.0;
    uint64_t cyc_per_tok = (steps > 0U) ? (elapsed_cyc / (uint64_t)steps) : 0U;
    const char *backend = asmie_nano_backend_name();
    const char *wfmt = (nmodel.hdr.weight_fmt == ASMIE_NANO_FMT_TQ2) ? "tq2" : "q4";
    uint32_t gemv_calls = nctx.gemv_calls;

    if (use_zeroize) {
        asmie_nano_ctx_zeroize(&nctx);
    }

    if (json_output) {
        fputs("{\n  \"version\": ", stdout);
        json_write_escaped(stdout, ASMIE_VERSION_STRING);
        fputs(",\n  \"engine\": \"asmie-nano\",\n  \"backend\": ", stdout);
        json_write_escaped(stdout, backend ? backend : "nano-c99");
        fprintf(stdout, ",\n  \"flash_bytes\": %u,\n", blob_bytes);
        fprintf(stdout, "  \"sram_bytes\": %u,\n", sram_req);
        fprintf(stdout, "  \"dim\": %u,\n", (unsigned int)nmodel.hdr.dim);
        fprintf(stdout, "  \"hidden\": %u,\n", (unsigned int)nmodel.hdr.hidden);
        fprintf(stdout, "  \"vocab\": %u,\n", (unsigned int)nmodel.hdr.vocab);
        fprintf(stdout, "  \"n_layers\": %u,\n", (unsigned int)nmodel.hdr.n_layers);
        fprintf(stdout, "  \"n_heads\": %u,\n", (unsigned int)nmodel.hdr.n_heads);
        fprintf(stdout, "  \"n_kv_heads\": %u,\n", (unsigned int)nmodel.hdr.n_kv_heads);
        fprintf(stdout, "  \"ctx_len\": %u,\n", (unsigned int)nmodel.hdr.ctx_len);
        fprintf(stdout, "  \"weight_fmt\": \"%s\",\n", wfmt);
        fprintf(stdout, "  \"tokens\": %u,\n", steps);
        fprintf(stdout, "  \"gemv_calls\": %u,\n", gemv_calls);
        fprintf(stdout, "  \"wall_ms\": %.4f,\n", wall_ms);
        fprintf(stdout, "  \"tok_s\": %.2f,\n", tok_s);
        fprintf(stdout, "  \"cycles_total\": %llu,\n", (unsigned long long)elapsed_cyc);
        fprintf(stdout, "  \"cycles_per_tok\": %llu,\n", (unsigned long long)cyc_per_tok);
        fprintf(stdout, "  \"token_hash\": \"0x%08X\"\n}\n", hash);
        fflush(stdout);
    } else {
        printf("ASMIE-NANO v%s Benchmark\n", ASMIE_VERSION_STRING);
        printf("  Backend       : %s (weight_fmt=%s)\n",
               backend ? backend : "nano-c99", wfmt);
        printf("  Footprint     : flash=%u B (< 3 KB) | sram=%u B (< 2 KB)\n",
               blob_bytes, sram_req);
        printf("  Geometry      : L=%u D=%u H=%u heads=%u/%u vocab=%u ctx=%u\n",
               (unsigned int)nmodel.hdr.n_layers,
               (unsigned int)nmodel.hdr.dim,
               (unsigned int)nmodel.hdr.hidden,
               (unsigned int)nmodel.hdr.n_heads,
               (unsigned int)nmodel.hdr.n_kv_heads,
               (unsigned int)nmodel.hdr.vocab,
               (unsigned int)nmodel.hdr.ctx_len);
        printf("  Performance   : tokens=%u | gemv=%u | wall=%.4f ms | speed=%.1f tok/s | cyc/tok=%llu | hash=0x%08X\n",
               steps, gemv_calls, wall_ms, tok_s, (unsigned long long)cyc_per_tok, hash);
    }
    return 0;
}

static int run_embed_mode(asmie_ctx_t *ctx,
                          const asmie_model_t *model,
                          const char *model_path,
                          const char *prompt,
                          size_t prompt_len,
                          int json_output,
                          int use_zeroize) {
    uint32_t dim = model->cfg.hidden_size;
    if (dim == 0U) {
        fprintf(stderr, "Error: invalid model hidden_size=0 for --embed\n");
        return 1;
    }

    size_t   ids_cap = (prompt_len > 0U) ? (prompt_len + 2U) : 4U;
    int32_t *ids_buf = (int32_t *)malloc(ids_cap * sizeof(int32_t));
    float   *emb_buf = (float *)malloc((size_t)dim * sizeof(float));
    if (!ids_buf || !emb_buf) {
        fprintf(stderr, "Error: out of memory allocating embedding buffers\n");
        free(ids_buf);
        free(emb_buf);
        return 1;
    }

    size_t n_ids = 0U;
    bool add_bos = (model->tokenizer.type != ASMIE_TOK_NONE &&
                    model->tokenizer.vocab_size > 0U &&
                    model->tokenizer.bos_id >= 0);

    uint64_t t0 = asmie_time_ns();
    asmie_status_t st = asmie_tokenize(&model->tokenizer, prompt, prompt_len,
                                       ids_buf, ids_cap, &n_ids, add_bos);
    if (st == ASMIE_OK) {
        if (n_ids == 0U) {
            int32_t seed_tok = (model->tokenizer.type != ASMIE_TOK_NONE &&
                                model->tokenizer.vocab_size > 0U &&
                                model->tokenizer.bos_id >= 0 &&
                                (uint32_t)model->tokenizer.bos_id < model->cfg.vocab_size)
                                   ? model->tokenizer.bos_id
                                   : 0;
            ids_buf[0] = seed_tok;
            n_ids = 1U;
        }
        if (ctx->kv.sink_len == 0U && ctx->kv.max_seq_len > 0U &&
            n_ids > (size_t)ctx->kv.max_seq_len) {
            n_ids = (size_t)ctx->kv.max_seq_len;
        }
        if (n_ids > (size_t)UINT32_MAX) {
            st = ASMIE_ERR_OVERFLOW;
        } else {
            st = asmie_eval_batch(ctx, ids_buf, (uint32_t)n_ids, 0U, NULL);
        }
    }

    uint32_t out_dim = 0U;
    if (st == ASMIE_OK) {
        st = asmie_ctx_get_embedding(ctx, emb_buf, dim, &out_dim);
    }
    uint64_t t1 = asmie_time_ns();

    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: --embed failed: %s (%d)\n", asmie_status_str(st), (int)st);
        if (use_zeroize) {
            asmie_secure_zero(ids_buf, ids_cap * sizeof(int32_t));
            asmie_secure_zero(emb_buf, (size_t)dim * sizeof(float));
        }
        free(ids_buf);
        free(emb_buf);
        return 1;
    }

    double wall_ms = (t1 >= t0) ? ((double)(t1 - t0) / 1e6) : 0.0;
    uint32_t k;
    if (json_output) {
        fputs("{\n  \"version\": ", stdout);
        json_write_escaped(stdout, ASMIE_VERSION_STRING);
        fputs(",\n  \"model\": ", stdout);
        json_write_escaped(stdout, model_path);
        fputs(",\n  \"backend\": ", stdout);
        json_write_escaped(stdout, ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99");
        fputs(",\n  \"prompt\": ", stdout);
        json_write_escaped_len(stdout, prompt, prompt_len);
        fprintf(stdout, ",\n  \"prompt_tokens\": %zu,\n", n_ids);
        fprintf(stdout, "  \"dim\": %u,\n", out_dim);
        fprintf(stdout, "  \"l2_normalized\": true,\n");
        fprintf(stdout, "  \"wall_ms\": %.4f,\n", wall_ms);
        fputs("  \"embedding\": [", stdout);
        for (k = 0U; k < out_dim; k++) {
            float v = isfinite(emb_buf[k]) ? emb_buf[k] : 0.0f;
            fprintf(stdout, "%s%.7g", (k > 0U) ? ", " : "", (double)v);
        }
        fputs("]\n}\n", stdout);
        fflush(stdout);
    } else {
        for (k = 0U; k < out_dim; k++) {
            float v = isfinite(emb_buf[k]) ? emb_buf[k] : 0.0f;
            fprintf(stdout, "%s%.7g", (k > 0U) ? " " : "", (double)v);
        }
        fputc('\n', stdout);
        fflush(stdout);
        fprintf(stderr, "[asmie] embed backend=%s | dim=%u | tokens=%zu | wall=%.3f ms\n",
                ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
                out_dim, n_ids, wall_ms);
    }

    if (use_zeroize) {
        asmie_secure_zero(ids_buf, ids_cap * sizeof(int32_t));
        asmie_secure_zero(emb_buf, (size_t)dim * sizeof(float));
    }
    free(ids_buf);
    free(emb_buf);
    return 0;
}

static uint8_t *cli_read_file_all(const char *path, size_t max_bytes, size_t *len_out) {
    if (!path || !len_out) {
        return NULL;
    }
    *len_out = 0U;
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long fsz = ftell(fp);
    if (fsz <= 0 || (unsigned long)fsz > (unsigned long)max_bytes) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    size_t sz = (size_t)fsz;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (fread(buf, 1U, sz, fp) != sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *len_out = sz;
    return buf;
}

static asmie_status_t cli_tokenize_prompt(const asmie_ctx_t *ctx,
                                          const char *prompt,
                                          size_t prompt_len,
                                          int32_t **ids_out,
                                          size_t *n_ids_out) {
    *ids_out   = NULL;
    *n_ids_out = 0U;
    size_t cap = (prompt_len > 0U) ? (prompt_len + 2U) : 4U;
    int32_t *buf = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!buf) {
        return ASMIE_ERR_OOM;
    }
    bool add_bos = (ctx->kv.total_seen == 0U &&
                    ctx->model->tokenizer.type != ASMIE_TOK_NONE &&
                    ctx->model->tokenizer.vocab_size > 0U &&
                    ctx->model->tokenizer.bos_id >= 0);
    size_t n_ids = 0U;
    asmie_status_t st = asmie_tokenize(&ctx->model->tokenizer, prompt, prompt_len,
                                       buf, cap, &n_ids, add_bos);
    if (st != ASMIE_OK) {
        free(buf);
        return st;
    }
    *ids_out   = buf;
    *n_ids_out = n_ids;
    return ASMIE_OK;
}

/* ============================================================================
 * 5b. First-Class `asmie-cli bench` Subcommand (`asmie-bench-v2` JSON Schema)
 * ============================================================================ */

#define CLI_BENCH_MAX_RUNS   64U
#define CLI_BENCH_MAX_ROWS   64U
#define CLI_BENCH_SUITE_ROOFLINE  (UINT32_C(1) << 0)
#define CLI_BENCH_SUITE_GEMM      (UINT32_C(1) << 1)
#define CLI_BENCH_SUITE_GEMV      (UINT32_C(1) << 2)
#define CLI_BENCH_SUITE_QUANT     (UINT32_C(1) << 3)
#define CLI_BENCH_SUITE_ATTN      (UINT32_C(1) << 4)
#define CLI_BENCH_SUITE_TOKENIZER (UINT32_C(1) << 5)
#define CLI_BENCH_SUITE_GRAMMAR   (UINT32_C(1) << 6)
#define CLI_BENCH_SUITE_SPEC      (UINT32_C(1) << 7)
#define CLI_BENCH_SUITE_RADIX     (UINT32_C(1) << 8)
#define CLI_BENCH_SUITE_KV        (UINT32_C(1) << 9)
#define CLI_BENCH_SUITE_E2E       (UINT32_C(1) << 10)
#define CLI_BENCH_SUITE_ALL       UINT32_C(0x7FF)

typedef struct cli_bench_stats_s {
    double cold;
    double median;
    double p95;
    double iqr;
    double ci95_low;
    double ci95_high;
} cli_bench_stats_t;

typedef struct cli_bench_row_s {
    char              name[64];
    char              category[24];
    char              isa[40];
    uint32_t          threads;
    char              shape[48];
    char              unit[16];
    cli_bench_stats_t stats;
    int               higher_is_better;
    double            aux_value;
    char              aux_unit[16];
    double            roofline_pct;
    char              roofline_kind[16];
    uint32_t          hotpath_mallocs;
    uint32_t          output_hash;
} cli_bench_row_t;

typedef struct cli_bench_cmp_s {
    char     name[64];
    uint32_t threads;
    double   cur_med;
    double   base_med;
    double   speedup;
    int      regressed;
} cli_bench_cmp_t;

typedef struct cli_bench_state_s {
    cli_bench_row_t rows[CLI_BENCH_MAX_ROWS];
    uint32_t        n_rows;
    cli_bench_cmp_t cmps[CLI_BENCH_MAX_ROWS];
    uint32_t        n_cmps;
    double          stream_1t_gbps;
    double          stream_mt_gbps;
    double          fma_1t_gflops;
    double          fma_mt_gflops;
    double          vnni_mt_gops;
} cli_bench_state_t;

static void *cli_aligned_alloc(size_t align, size_t bytes) {
    if (align < sizeof(void *)) align = sizeof(void *);
    if (bytes == 0U) bytes = 1U;
    size_t extra = align - 1U + sizeof(void *);
    if (bytes > (~(size_t)0U) - extra) {
        return NULL;
    }
    void *raw = malloc(bytes + extra);
    if (!raw) {
        return NULL;
    }
    uintptr_t addr = (uintptr_t)raw + sizeof(void *);
    uintptr_t aligned = (addr + (uintptr_t)(align - 1U)) & ~(uintptr_t)(align - 1U);
    ((void **)aligned)[-1] = raw;
    return (void *)aligned;
}

static void cli_aligned_free(void *ptr) {
    if (ptr) {
        free(((void **)ptr)[-1]);
    }
}

static uint32_t cli_detect_physical_cores(uint32_t logical_cores) {
    uint32_t fallback = (logical_cores > 0U) ? logical_cores : 1U;
#if defined(__APPLE__)
    {
        int32_t pcores = 0;
        size_t  plen   = sizeof(pcores);
        if (sysctlbyname("hw.physicalcpu", &pcores, &plen, NULL, 0) == 0 && pcores > 0) {
            return (uint32_t)pcores;
        }
    }
#elif defined(__linux__)
    {
        uint32_t keys[512];
        uint32_t n_keys = 0U;
        uint32_t cpu;
        uint32_t limit = (logical_cores > 0U && logical_cores <= 512U) ? logical_cores : 128U;
        for (cpu = 0U; cpu < limit; cpu++) {
            char  path[128];
            FILE *fp;
            long  cid = -1;
            long  pid = 0;
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu%u/topology/core_id", cpu);
            fp = fopen(path, "r");
            if (!fp) {
                continue;
            }
            if (fscanf(fp, "%ld", &cid) != 1) {
                cid = -1;
            }
            fclose(fp);
            if (cid < 0) {
                continue;
            }
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu%u/topology/physical_package_id", cpu);
            fp = fopen(path, "r");
            if (fp) {
                if (fscanf(fp, "%ld", &pid) != 1) {
                    pid = 0;
                }
                fclose(fp);
            }
            uint32_t key = (((uint32_t)(pid & 0xFFFF)) << 16) | ((uint32_t)(cid & 0xFFFF));
            uint32_t k;
            int      seen = 0;
            for (k = 0U; k < n_keys; k++) {
                if (keys[k] == key) {
                    seen = 1;
                    break;
                }
            }
            if (!seen && n_keys < 512U) {
                keys[n_keys++] = key;
            }
        }
        if (n_keys > 0U) {
            return n_keys;
        }
    }
#endif
    return fallback;
}

static void cli_detect_cpu_model(const asmie_cpu_info_t *ci, char *out, size_t cap) {
    const char *fallback = (ci && ci->arch_name[0]) ? ci->arch_name : "generic";
    snprintf(out, cap, "%s", fallback);
#if defined(__APPLE__)
    {
        size_t len = cap;
        if (sysctlbyname("machdep.cpu.brand_string", out, &len, NULL, 0) == 0 && out[0] != '\0') {
            out[cap - 1U] = '\0';
            return;
        }
    }
#elif defined(__linux__)
    {
        FILE *fp = fopen("/proc/cpuinfo", "r");
        if (fp) {
            char line[256];
            while (fgets(line, (int)sizeof(line), fp)) {
                if (strncmp(line, "model name", 10U) == 0 ||
                    strncmp(line, "Model", 5U) == 0) {
                    const char *colon = strchr(line, ':');
                    if (colon) {
                        colon++;
                        while (*colon == ' ' || *colon == '\t') colon++;
                        size_t n = strlen(colon);
                        while (n > 0U && (colon[n - 1U] == '\n' || colon[n - 1U] == '\r' ||
                                          colon[n - 1U] == ' ')) {
                            n--;
                        }
                        if (n > 0U) {
                            if (n >= cap) n = cap - 1U;
                            memcpy(out, colon, n);
                            out[n] = '\0';
                            fclose(fp);
                            return;
                        }
                    }
                }
            }
            fclose(fp);
        }
    }
#endif
}

static void cli_detect_governor(char *out, size_t cap) {
    snprintf(out, cap, "unknown");
#if defined(__linux__)
    {
        FILE *fp = fopen("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", "r");
        if (fp) {
            char buf[64];
            if (fgets(buf, (int)sizeof(buf), fp)) {
                size_t n = strlen(buf);
                while (n > 0U && (buf[n - 1U] == '\n' || buf[n - 1U] == '\r' || buf[n - 1U] == ' ')) {
                    n--;
                }
                if (n > 0U) {
                    if (n >= cap) n = cap - 1U;
                    memcpy(out, buf, n);
                    out[n] = '\0';
                }
            }
            fclose(fp);
        }
    }
#endif
}

static void cli_utc_timestamp(char *out, size_t cap) {
    time_t now = time(NULL);
    struct tm tm_buf;
    struct tm *tm_p = NULL;
#if ASMIE_OS_WINDOWS
    if (gmtime_s(&tm_buf, &now) == 0) {
        tm_p = &tm_buf;
    }
#else
    tm_p = gmtime_r(&now, &tm_buf);
#endif
    if (tm_p) {
        (void)strftime(out, cap, "%Y-%m-%dT%H:%M:%SZ", tm_p);
    } else {
        snprintf(out, cap, "1970-01-01T00:00:00Z");
    }
}

static int cli_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static double cli_sorted_quantile(const double *sorted, uint32_t n, double q) {
    if (n == 0U) return 0.0;
    if (n == 1U) return sorted[0];
    double pos = q * (double)(n - 1U);
    uint32_t lo = (uint32_t)pos;
    uint32_t hi = (lo + 1U < n) ? (lo + 1U) : lo;
    double frac = pos - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static void cli_bench_compute_stats(double cold, const double *samples,
                                    uint32_t n, cli_bench_stats_t *out) {
    double s[CLI_BENCH_MAX_RUNS];
    if (n == 0U) {
        memset(out, 0, sizeof(*out));
        return;
    }
    if (n > CLI_BENCH_MAX_RUNS) n = CLI_BENCH_MAX_RUNS;
    memcpy(s, samples, (size_t)n * sizeof(double));
    qsort(s, n, sizeof(double), cli_cmp_double);

    out->cold   = isfinite(cold) ? cold : 0.0;
    out->median = cli_sorted_quantile(s, n, 0.50);
    out->p95    = cli_sorted_quantile(s, n, 0.95);
    out->iqr    = cli_sorted_quantile(s, n, 0.75) - cli_sorted_quantile(s, n, 0.25);

    /* Deterministic 200-resample bootstrap 95% CI (seed=0x517CC1B727220A95) */
    if (n == 1U) {
        out->ci95_low  = s[0];
        out->ci95_high = s[0];
        return;
    }
    uint64_t rng = UINT64_C(0x517CC1B727220A95);
    double   boot_med[200];
    double   draw[CLI_BENCH_MAX_RUNS];
    memset(draw, 0, sizeof(draw));
    uint32_t b;
    for (b = 0U; b < 200U; b++) {
        uint32_t j;
        for (j = 0U; j < n; j++) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            uint64_t r = rng * UINT64_C(0x2545F4914F6CDD1D);
            draw[j] = samples[(uint32_t)(r % (uint64_t)n)];
        }
        qsort(draw, n, sizeof(double), cli_cmp_double);
        boot_med[b] = cli_sorted_quantile(draw, n, 0.50);
    }
    qsort(boot_med, 200U, sizeof(double), cli_cmp_double);
    out->ci95_low  = cli_sorted_quantile(boot_med, 200U, 0.025);
    out->ci95_high = cli_sorted_quantile(boot_med, 200U, 0.975);
}

static uint32_t cli_bench_hash_f32(const float *v, size_t n) {
    uint32_t h = UINT32_C(2166136261);
    size_t i;
    for (i = 0U; i < n; i++) {
        double d = isfinite(v[i]) ? ((double)v[i] * 10000.0) : 0.0;
        int32_t q = (int32_t)((d >= 0.0) ? floor(d + 0.5) : ceil(d - 0.5));
        uint32_t u = (uint32_t)q;
        h ^= (u & 0xFFU);         h *= UINT32_C(16777619);
        h ^= ((u >> 8) & 0xFFU);  h *= UINT32_C(16777619);
        h ^= ((u >> 16) & 0xFFU); h *= UINT32_C(16777619);
        h ^= ((u >> 24) & 0xFFU); h *= UINT32_C(16777619);
    }
    return h;
}

static uint32_t cli_bench_hash_i32(const int32_t *v, size_t n) {
    uint32_t h = UINT32_C(2166136261);
    size_t i;
    for (i = 0U; i < n; i++) {
        uint32_t u = (uint32_t)v[i];
        h ^= (u & 0xFFU);         h *= UINT32_C(16777619);
        h ^= ((u >> 8) & 0xFFU);  h *= UINT32_C(16777619);
        h ^= ((u >> 16) & 0xFFU); h *= UINT32_C(16777619);
        h ^= ((u >> 24) & 0xFFU); h *= UINT32_C(16777619);
    }
    return h;
}

static float cli_bench_rng_f32(uint64_t *state, float lo, float hi) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    float u = (float)((x * UINT64_C(0x2545F4914F6CDD1D)) >> 40) * (1.0f / 16777216.0f);
    return lo + u * (hi - lo);
}

static void cli_bench_record(cli_bench_state_t *bs,
                             const char *name, const char *category,
                             const char *isa, uint32_t threads,
                             const char *shape, const char *unit,
                             const cli_bench_stats_t *st,
                             int higher_is_better,
                             double aux_val, const char *aux_unit,
                             double roof_pct, const char *roof_kind,
                             uint32_t hotpath_mallocs, uint32_t hash) {
    if (bs->n_rows >= CLI_BENCH_MAX_ROWS) {
        return;
    }
    cli_bench_row_t *r = &bs->rows[bs->n_rows++];
    memset(r, 0, sizeof(*r));
    snprintf(r->name, sizeof(r->name), "%s", name);
    snprintf(r->category, sizeof(r->category), "%s", category);
    snprintf(r->isa, sizeof(r->isa), "%s", isa ? isa : "portable-c99");
    r->threads = threads;
    snprintf(r->shape, sizeof(r->shape), "%s", shape ? shape : "");
    snprintf(r->unit, sizeof(r->unit), "%s", unit ? unit : "");
    r->stats            = *st;
    r->higher_is_better = higher_is_better ? 1 : 0;
    r->aux_value        = isfinite(aux_val) ? aux_val : 0.0;
    snprintf(r->aux_unit, sizeof(r->aux_unit), "%s", aux_unit ? aux_unit : "");
    r->roofline_pct     = isfinite(roof_pct) ? roof_pct : 0.0;
    snprintf(r->roofline_kind, sizeof(r->roofline_kind), "%s", roof_kind ? roof_kind : "");
    r->hotpath_mallocs  = hotpath_mallocs;
    r->output_hash      = hash;
}

/* Roofline parallel jobs */
typedef struct cli_stream_job_s {
    double       *a;
    const double *b;
    const double *c;
    double        scalar;
} cli_stream_job_t;

static void cli_stream_worker(uint32_t tid, uint32_t nt, size_t start, size_t end, void *u) {
    ASMIE_UNUSED(tid); ASMIE_UNUSED(nt);
    cli_stream_job_t *j = (cli_stream_job_t *)u;
    size_t i;
    for (i = start; i < end; i++) {
        j->a[i] = j->b[i] + j->scalar * j->c[i];
    }
}

typedef struct cli_fma_job_s {
    uint64_t iters;
    float    sinks[64];
} cli_fma_job_t;

static void cli_fma_worker(uint32_t tid, uint32_t nt, size_t start, size_t end, void *u) {
    ASMIE_UNUSED(nt);
    cli_fma_job_t *j = (cli_fma_job_t *)u;
    float a0 = 1.0001f, a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
    float a4 = 1.0005f, a5 = 1.0006f, a6 = 1.0007f, a7 = 1.0008f;
    const float b = 0.999999f, c = 0.000001f;
    size_t s;
    for (s = start; s < end; s++) {
        uint64_t it;
        for (it = 0U; it < j->iters; it++) {
            a0 = a0 * b + c; a1 = a1 * b + c; a2 = a2 * b + c; a3 = a3 * b + c;
            a4 = a4 * b + c; a5 = a5 * b + c; a6 = a6 * b + c; a7 = a7 * b + c;
        }
    }
    if (tid < 64U) {
        j->sinks[tid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    }
}

/* Minimal synthetic in-memory transformer for self-contained spec/radix/e2e benches */
typedef struct cli_synth_model_s {
    asmie_model_t model;
    void         *allocs[128];
    uint32_t      n_allocs;
} cli_synth_model_t;

static void *cli_sm_alloc(cli_synth_model_t *sm, size_t bytes) {
    void *p = cli_aligned_alloc(64U, bytes);
    if (p) {
        memset(p, 0, bytes);
        if (sm->n_allocs < 128U) {
            sm->allocs[sm->n_allocs++] = p;
        }
    }
    return p;
}

static void cli_sm_free(cli_synth_model_t *sm) {
    uint32_t i;
    for (i = 0U; i < sm->n_allocs; i++) {
        cli_aligned_free(sm->allocs[i]);
    }
    memset(sm, 0, sizeof(*sm));
}

static asmie_tensor_t cli_sm_1d(cli_synth_model_t *sm, uint32_t n) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype = ASMIE_DTYPE_F32;
    t.n_dims = 1U;
    t.ne[0] = n;
    t.nb[0] = sizeof(float);
    float *p = (float *)cli_sm_alloc(sm, (size_t)n * sizeof(float));
    if (p) {
        uint32_t i;
        for (i = 0U; i < n; i++) p[i] = 1.0f;
    }
    t.data = p;
    t.io_bytes = (uint64_t)n * sizeof(float);
    return t;
}

static asmie_tensor_t cli_sm_2d_q4(cli_synth_model_t *sm, asmie_dtype_t dt,
                                   uint32_t M, uint32_t K, uint64_t *rng) {
    asmie_tensor_t t;
    memset(&t, 0, sizeof(t));
    t.dtype  = dt;
    t.n_dims = 2U;
    t.ne[0]  = K;
    t.ne[1]  = M;
    if (dt == ASMIE_DTYPE_F32) {
        size_t bytes = (size_t)M * (size_t)K * sizeof(float);
        float *p = (float *)cli_sm_alloc(sm, bytes);
        if (p) {
            size_t i;
            for (i = 0U; i < (size_t)M * (size_t)K; i++) {
                p[i] = cli_bench_rng_f32(rng, -0.04f, 0.04f);
            }
        }
        t.nb[0] = sizeof(float);
        t.nb[1] = (uint64_t)K * sizeof(float);
        t.data  = p;
        t.io_bytes = bytes;
    } else {
        size_t rb    = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_0, K);
        size_t bytes = (size_t)M * rb;
        uint8_t *p   = (uint8_t *)cli_sm_alloc(sm, bytes);
        if (p) {
            uint16_t d16 = asmie_f32_to_f16(0.015f);
            size_t nb = (size_t)M * ((size_t)K / ASMIE_QK_Q4_0);
            size_t i;
            for (i = 0U; i < nb; i++) {
                asmie_block_q4_0_t *blk = ((asmie_block_q4_0_t *)p) + i;
                blk->d = d16;
                uint32_t j;
                for (j = 0U; j < 16U; j++) {
                    blk->qs[j] = (uint8_t)(0x5A ^ ((i + j) & 0x3FU));
                }
            }
        }
        t.nb[0] = sizeof(asmie_block_q4_0_t);
        t.nb[1] = (uint64_t)rb;
        t.data  = p;
        t.io_bytes = bytes;
    }
    return t;
}

static int cli_sm_build(cli_synth_model_t *sm, asmie_dtype_t wdt,
                        uint32_t n_layers, uint32_t H, uint32_t FFN,
                        uint32_t nh, uint32_t nkvh, uint32_t vocab,
                        uint32_t max_seq) {
    uint64_t rng = UINT64_C(0xA51E0500C0FFEE11);
    memset(sm, 0, sizeof(*sm));
    asmie_model_config_t *c = &sm->model.cfg;
    c->arch              = ASMIE_ARCH_LLAMA;
    c->norm_type         = ASMIE_NORM_RMS;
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

    sm->model.tok_emb    = cli_sm_2d_q4(sm, ASMIE_DTYPE_F32, vocab, H, &rng);
    sm->model.out_norm_w = cli_sm_1d(sm, H);
    sm->model.lm_head    = cli_sm_2d_q4(sm, wdt, vocab, H, &rng);
    sm->model.layers     = (asmie_layer_weights_t *)cli_sm_alloc(
        sm, (size_t)n_layers * sizeof(asmie_layer_weights_t));
    if (!sm->model.tok_emb.data || !sm->model.out_norm_w.data ||
        !sm->model.lm_head.data || !sm->model.layers) {
        cli_sm_free(sm);
        return 0;
    }

    uint32_t l;
    for (l = 0U; l < n_layers; l++) {
        asmie_layer_weights_t *lw = &sm->model.layers[l];
        lw->type        = ASMIE_LAYER_DENSE_ATTN;
        lw->attn_norm_w = cli_sm_1d(sm, H);
        lw->ffn_norm_w  = cli_sm_1d(sm, H);
        lw->wq          = cli_sm_2d_q4(sm, wdt, nh * c->head_dim, H, &rng);
        lw->wk          = cli_sm_2d_q4(sm, wdt, nkvh * c->head_dim, H, &rng);
        lw->wv          = cli_sm_2d_q4(sm, wdt, nkvh * c->head_dim, H, &rng);
        lw->wo          = cli_sm_2d_q4(sm, wdt, H, nh * c->head_dim, &rng);
        lw->w_gate      = cli_sm_2d_q4(sm, wdt, FFN, H, &rng);
        lw->w_up        = cli_sm_2d_q4(sm, wdt, FFN, H, &rng);
        lw->w_down      = cli_sm_2d_q4(sm, wdt, H, FFN, &rng);
        if (!lw->wq.data || !lw->wk.data || !lw->wv.data || !lw->wo.data ||
            !lw->w_gate.data || !lw->w_up.data || !lw->w_down.data) {
            cli_sm_free(sm);
            return 0;
        }
    }
    sm->model.tokenizer.eos_id = -1;
    sm->model.tokenizer.bos_id = -1;
    return 1;
}

typedef struct cli_bench_spec_sink_s {
    int32_t  tokens[128];
    uint32_t count;
} cli_bench_spec_sink_t;

static int cli_bench_spec_cb(int32_t tok_id, const char *piece, size_t piece_len, void *u) {
    ASMIE_UNUSED(piece); ASMIE_UNUSED(piece_len);
    cli_bench_spec_sink_t *s = (cli_bench_spec_sink_t *)u;
    if (s->count < 128U) {
        s->tokens[s->count++] = tok_id;
    }
    return 0;
}

/* Synthetic BPE tokenizer builder for zero-download tokenizer & grammar suites */
typedef struct cli_synth_tok_s {
    asmie_tokenizer_t tok;
    char             *blob;
    uint32_t         *offs;
    uint16_t         *lens;
    float            *scores;
} cli_synth_tok_t;

static void cli_st_free(cli_synth_tok_t *st) {
    free(st->blob);
    free(st->offs);
    free(st->lens);
    free(st->scores);
    memset(st, 0, sizeof(*st));
}

static int cli_st_build(cli_synth_tok_t *st, uint32_t vocab_size) {
    static const char *const k_common[] = {
        "{", "}", "[", "]", ":", ",", "\"", " ", "\n", "true", "false", "null",
        "\"", "{\"id\":", "\"name\":", "\"value\":", "\"ok\":", ", \"", "\": ",
        "the", "and", "for", "with", "return", "const", "uint32_t", "float",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "42", "100", "true,"
    };
    memset(st, 0, sizeof(*st));
    size_t blob_cap = (size_t)vocab_size * 12U + 4096U;
    st->blob   = (char *)malloc(blob_cap);
    st->offs   = (uint32_t *)malloc((size_t)vocab_size * sizeof(uint32_t));
    st->lens   = (uint16_t *)malloc((size_t)vocab_size * sizeof(uint16_t));
    st->scores = (float *)malloc((size_t)vocab_size * sizeof(float));
    if (!st->blob || !st->offs || !st->lens || !st->scores) {
        cli_st_free(st);
        return 0;
    }

    size_t   pos = 0U;
    uint32_t id;
    for (id = 0U; id < vocab_size; id++) {
        char piece[32];
        size_t plen = 0U;
        if (id == 0U) {
            memcpy(piece, "<bos>", 5U); plen = 5U;
        } else if (id == 1U) {
            memcpy(piece, "<eos>", 5U); plen = 5U;
        } else if (id < 258U) {
            piece[0] = (char)(uint8_t)(id - 2U);
            plen = 1U;
        } else if (id < 258U + (uint32_t)(sizeof(k_common) / sizeof(k_common[0]))) {
            const char *s = k_common[id - 258U];
            plen = strlen(s);
            memcpy(piece, s, plen);
        } else {
            int n = snprintf(piece, sizeof(piece), "tok%u", id);
            plen = (n > 0) ? (size_t)n : 1U;
        }
        if (pos + plen + 1U > blob_cap) {
            plen = 1U;
            piece[0] = 'x';
        }
        st->offs[id] = (uint32_t)pos;
        st->lens[id] = (uint16_t)plen;
        st->scores[id] = -(float)id * 1e-4f;
        memcpy(st->blob + pos, piece, plen);
        pos += plen;
        st->blob[pos++] = '\0';
    }

    st->tok.type              = ASMIE_TOK_BPE;
    st->tok.vocab_size        = vocab_size;
    st->tok.bos_id            = 0;
    st->tok.eos_id            = 1;
    st->tok.pad_id            = -1;
    st->tok.eot_id            = -1;
    st->tok.string_blob       = st->blob;
    st->tok.string_blob_bytes = (uint32_t)pos;
    st->tok.token_offsets     = st->offs;
    st->tok.token_lens        = st->lens;
    st->tok.token_scores      = st->scores;
    return 1;
}

/* Minimal JSON lookup for --baseline <file.json> comparisons */
static int cli_json_extract_num(const char *obj, const char *end, const char *key, double *out) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(obj, pat);
    if (!p || p >= end) return 0;
    p = strchr(p + strlen(pat), ':');
    if (!p || p >= end) return 0;
    p++;
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    char *ep = NULL;
    double v = strtod(p, &ep);
    if (!ep || ep == p || !isfinite(v)) return 0;
    *out = v;
    return 1;
}

static int cli_bench_compare_baseline(cli_bench_state_t *bs,
                                      const char *baseline_path,
                                      double max_reg_pct) {
    size_t blen = 0U;
    uint8_t *raw = cli_read_file_all(baseline_path, (size_t)(16U * 1024U * 1024U), &blen);
    if (!raw) {
        fprintf(stderr, "Error: failed to read baseline JSON '%s'\n", baseline_path);
        return 1;
    }
    char *txt = (char *)malloc(blen + 1U);
    if (!txt) {
        free(raw);
        return 1;
    }
    memcpy(txt, raw, blen);
    txt[blen] = '\0';
    free(raw);

    int any_regressed = 0;
    double thresh = max_reg_pct / 100.0;
    uint32_t i;
    for (i = 0U; i < bs->n_rows && bs->n_cmps < CLI_BENCH_MAX_ROWS; i++) {
        const cli_bench_row_t *r = &bs->rows[i];
        char needle[96];
        snprintf(needle, sizeof(needle), "\"name\": \"%s\"", r->name);
        const char *hit = strstr(txt, needle);
        if (!hit) {
            snprintf(needle, sizeof(needle), "\"name\":\"%s\"", r->name);
            hit = strstr(txt, needle);
        }
        if (!hit) {
            continue;
        }
        const char *obj_end = strchr(hit, '}');
        if (!obj_end) {
            continue;
        }
        double base_med = 0.0, base_lo = 0.0, base_hi = 0.0;
        if (!cli_json_extract_num(hit, obj_end, "median", &base_med) || !(base_med > 0.0)) {
            continue;
        }
        if (!cli_json_extract_num(hit, obj_end, "ci95_low", &base_lo))  base_lo = base_med;
        if (!cli_json_extract_num(hit, obj_end, "ci95_high", &base_hi)) base_hi = base_med;

        double ratio = r->higher_is_better
                           ? (r->stats.median / base_med)
                           : ((r->stats.median > 0.0) ? (base_med / r->stats.median) : 1.0);
        int reg = 0;
        if (r->higher_is_better) {
            if (r->stats.median < base_med * (1.0 - thresh) &&
                r->stats.ci95_high < base_lo * (1.0 - thresh)) {
                reg = 1;
            }
        } else {
            if (r->stats.median > base_med * (1.0 + thresh) &&
                r->stats.ci95_low > base_hi * (1.0 + thresh)) {
                reg = 1;
            }
        }
        cli_bench_cmp_t *cmp = &bs->cmps[bs->n_cmps++];
        size_t nlen = strlen(r->name);
        if (nlen >= sizeof(cmp->name)) {
            nlen = sizeof(cmp->name) - 1U;
        }
        memcpy(cmp->name, r->name, nlen);
        cmp->name[nlen] = '\0';
        cmp->threads   = r->threads;
        cmp->cur_med   = r->stats.median;
        cmp->base_med  = base_med;
        cmp->speedup   = isfinite(ratio) ? ratio : 1.0;
        cmp->regressed = reg;
        if (reg) {
            any_regressed = 1;
        }
    }
    free(txt);
    return any_regressed ? 1 : 0;
}

static int parse_bench_suite(const char *s, uint32_t *mask_out) {
    if (strcmp(s, "all") == 0)       { *mask_out = CLI_BENCH_SUITE_ALL;       return 1; }
    if (strcmp(s, "roofline") == 0)  { *mask_out = CLI_BENCH_SUITE_ROOFLINE;  return 1; }
    if (strcmp(s, "gemm") == 0)      { *mask_out = CLI_BENCH_SUITE_GEMM;      return 1; }
    if (strcmp(s, "gemv") == 0)      { *mask_out = CLI_BENCH_SUITE_GEMV;      return 1; }
    if (strcmp(s, "quant") == 0)     { *mask_out = CLI_BENCH_SUITE_QUANT;     return 1; }
    if (strcmp(s, "attn") == 0)      { *mask_out = CLI_BENCH_SUITE_ATTN;      return 1; }
    if (strcmp(s, "tokenizer") == 0) { *mask_out = CLI_BENCH_SUITE_TOKENIZER; return 1; }
    if (strcmp(s, "grammar") == 0)   { *mask_out = CLI_BENCH_SUITE_GRAMMAR;   return 1; }
    if (strcmp(s, "spec") == 0)      { *mask_out = CLI_BENCH_SUITE_SPEC;      return 1; }
    if (strcmp(s, "radix") == 0)     { *mask_out = CLI_BENCH_SUITE_RADIX;     return 1; }
    if (strcmp(s, "kv") == 0)        { *mask_out = CLI_BENCH_SUITE_KV;        return 1; }
    if (strcmp(s, "e2e") == 0)       { *mask_out = CLI_BENCH_SUITE_E2E;       return 1; }
    return 0;
}

static void print_bench_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s bench [options]\n"
        "\n"
        "Options:\n"
        "  --json                        Emit strict asmie-bench-v2 JSON to stdout\n"
        "  --suite <name>                all|roofline|gemm|gemv|quant|attn|tokenizer|grammar|spec|radix|kv|e2e\n"
        "  --quick                       Compact fast CI subset (< 15 s)\n"
        "  --runs <N>                    Warm statistical runs per benchmark (1..64, default 5 / 3 quick)\n"
        "  -t, --threads <T>             Worker thread count (0 = auto physical cores)\n"
        "  --isa <tier>                  Force ISA tier (fail-closed)\n"
        "  -m, --model <path>            Optional real model for e2e suite\n"
        "  --baseline <file.json>        Compare against baseline asmie-bench-v2 JSON\n"
        "  --max-regression <pct>        Fail exit 1 on CI-significant regression > pct (default 10.0)\n"
        "  -h, --help                    Show this help message\n",
        prog);
}

static int run_bench_mode(int argc, char **argv, int start_idx) {
    int         json_output    = 0;
    int         quick_mode     = 0;
    uint32_t    suite_mask     = CLI_BENCH_SUITE_ALL;
    uint32_t    n_runs         = 0U;
    uint32_t    req_threads    = 0U;
    uint64_t    isa_force_mask = 0U;
    const char *model_path     = NULL;
    const char *baseline_path  = NULL;
    float       max_reg_pct    = 10.0f;

    int i;
    for (i = start_idx; i < argc; i++) {
        const char *arg = argv[i];
        const char *val = NULL;
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            print_bench_usage(argv[0]);
            return 0;
        } else if (strcmp(arg, "--bench") == 0) {
            continue;
        } else if (strcmp(arg, "--json") == 0) {
            json_output = 1;
        } else if (strcmp(arg, "--quick") == 0) {
            quick_mode = 1;
        } else if (strcmp(arg, "--suite") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            if (!parse_bench_suite(val, &suite_mask)) {
                fprintf(stderr, "Error: unknown --suite '%s'\n", val);
                return 2;
            }
        } else if (strcmp(arg, "--runs") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &n_runs)) return 2;
            if (n_runs < 1U || n_runs > CLI_BENCH_MAX_RUNS) {
                fprintf(stderr, "Error: --runs (%u) must be in [1, %u]\n",
                        n_runs, CLI_BENCH_MAX_RUNS);
                return 2;
            }
        } else if (strcmp(arg, "-t") == 0 || strcmp(arg, "--threads") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &req_threads)) return 2;
            if (req_threads > ASMIE_CLI_MAX_THREADS) {
                fprintf(stderr, "Error: --threads (%u) exceeds limit (%u)\n",
                        req_threads, ASMIE_CLI_MAX_THREADS);
                return 2;
            }
        } else if (strcmp(arg, "--isa") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            if (!parse_isa_flag(val, &isa_force_mask)) {
                fprintf(stderr, "Error: unknown --isa '%s'\n", val);
                return 2;
            }
        } else if (strcmp(arg, "-m") == 0 || strcmp(arg, "--model") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            model_path = val;
        } else if (strcmp(arg, "--baseline") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            baseline_path = val;
        } else if (strcmp(arg, "--max-regression") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 100.0, 1, &max_reg_pct)) return 2;
        } else {
            fprintf(stderr, "Error: unrecognized bench option '%s'\n", arg);
            print_bench_usage(argv[0]);
            return 2;
        }
    }

    if (n_runs == 0U) {
        n_runs = quick_mode ? 3U : 5U;
    }

    asmie_cpu_info_t ci;
    asmie_cpu_get_info(&ci);
    asmie_kops_t kops;
    if (!validate_and_init_isa(isa_force_mask, &kops, json_output)) {
        return 1;
    }

    uint32_t phys_cores = cli_detect_physical_cores(ci.num_cores);
    uint32_t bench_mt   = (req_threads > 0U) ? req_threads : phys_cores;
    if (bench_mt == 0U) bench_mt = 1U;
    if (bench_mt > 64U) bench_mt = 64U;

    const char *isa_label = kops.backend_name ? kops.backend_name : "portable-c99";
    const char *v5_label  = asmie_accel_backend_name();
    if (!v5_label || v5_label[0] == '\0') v5_label = isa_label;

    cli_bench_state_t *bs = (cli_bench_state_t *)calloc(1U, sizeof(cli_bench_state_t));
    if (!bs) {
        fprintf(stderr, "Error: out of memory allocating benchmark state\n");
        return 1;
    }

    uint64_t rng = UINT64_C(0x517CC1B727220A95);
    double   samples[CLI_BENCH_MAX_RUNS];

    /* ---- 0. Roofline (STREAM Triad + Peak FMA) ---- */
    if ((suite_mask & CLI_BENCH_SUITE_ROOFLINE) != 0U) {
        asmie_threadpool_t *tp = (bench_mt > 1U) ? asmie_threadpool_create(bench_mt) : NULL;
        const size_t N = quick_mode ? (size_t)524288U : (size_t)2097152U;
        double *a = (double *)cli_aligned_alloc(64U, N * sizeof(double));
        double *b = (double *)cli_aligned_alloc(64U, N * sizeof(double));
        double *c = (double *)cli_aligned_alloc(64U, N * sizeof(double));
        if (a && b && c) {
            size_t k;
            for (k = 0U; k < N; k++) { a[k] = 1.0; b[k] = 2.0; c[k] = 3.0; }
            const double bytes1 = 3.0 * (double)N * (double)sizeof(double);
            cli_stream_job_t sj;
            sj.a = a; sj.b = b; sj.c = c; sj.scalar = 1.5;

            int mt_pass;
            for (mt_pass = 0; mt_pass <= (tp ? 1 : 0); mt_pass++) {
                uint32_t th = mt_pass ? bench_mt : 1U;
                asmie_threadpool_t *cur_tp = mt_pass ? tp : NULL;
                uint64_t tc = asmie_time_ns();
                asmie_parallel_for(cur_tp, N, 4096U, cli_stream_worker, &sj);
                double cold_bw = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;

                uint32_t iters = quick_mode ? 2U : 4U;
                uint32_t r;
                for (r = 0U; r < n_runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    uint32_t it;
                    for (it = 0U; it < iters; it++) {
                        asmie_parallel_for(cur_tp, N, 4096U, cli_stream_worker, &sj);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    samples[r] = (bytes1 * (double)iters / sec) * 1e-9;
                }
                cli_bench_stats_t st;
                cli_bench_compute_stats(cold_bw, samples, n_runs, &st);
                if (!mt_pass) bs->stream_1t_gbps = st.median;
                else          bs->stream_mt_gbps = st.median;
                float s_chk = (float)a[N - 1U];
                char shape[48];
                snprintf(shape, sizeof(shape), "N=%zu,MiB=%.1f", N, bytes1 / (1024.0 * 1024.0));
                cli_bench_record(bs, mt_pass ? "stream_triad_mt" : "stream_triad_1t",
                                 "roofline", "physical-hw", th, shape, "GB/s",
                                 &st, 1, bytes1 / (1024.0 * 1024.0), "MiB",
                                 100.0, "dram", 0U, cli_bench_hash_f32(&s_chk, 1U));
            }
            if (!tp) bs->stream_mt_gbps = bs->stream_1t_gbps;
        }
        cli_aligned_free(a);
        cli_aligned_free(b);
        cli_aligned_free(c);

        {
            cli_fma_job_t fj;
            memset(&fj, 0, sizeof(fj));
            fj.iters = quick_mode ? UINT64_C(300000) : UINT64_C(1000000);
            int mt_pass;
            for (mt_pass = 0; mt_pass <= (tp ? 1 : 0); mt_pass++) {
                uint32_t th = mt_pass ? bench_mt : 1U;
                asmie_threadpool_t *cur_tp = mt_pass ? tp : NULL;
                const double flops1 = (double)th * (double)fj.iters * 16.0;
                uint64_t tc = asmie_time_ns();
                asmie_parallel_for(cur_tp, (size_t)th, 1U, cli_fma_worker, &fj);
                double cold_gf = (flops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                uint32_t r;
                for (r = 0U; r < n_runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    asmie_parallel_for(cur_tp, (size_t)th, 1U, cli_fma_worker, &fj);
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    samples[r] = (flops1 / sec) * 1e-9;
                }
                cli_bench_stats_t st;
                cli_bench_compute_stats(cold_gf, samples, n_runs, &st);
                if (!mt_pass) bs->fma_1t_gflops = st.median;
                else          bs->fma_mt_gflops = st.median;
                cli_bench_record(bs, mt_pass ? "peak_fma_mt" : "peak_fma_1t",
                                 "roofline", isa_label, th, "8xFMA", "GFLOP/s",
                                 &st, 1, 0.0, "", 100.0, "compute", 0U,
                                 cli_bench_hash_f32(fj.sinks, th));
            }
            if (!tp) bs->fma_mt_gflops = bs->fma_1t_gflops;
        }
        if (tp) asmie_threadpool_destroy(tp);
    }

    /* ---- 1. Prefill Tiled GEMM (F32, Q4_0, Q4_K, MXFP4) ---- */
    if ((suite_mask & CLI_BENCH_SUITE_GEMM) != 0U) {
        const uint32_t GM = quick_mode ? 32U : 64U;
        const uint32_t GN = quick_mode ? 256U : 1024U;
        const uint32_t GK = quick_mode ? 256U : 1024U;
        size_t rb_q8  = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, GK);
        size_t rb_q4  = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_0, GK);
        size_t rb_q8k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_K, GK);
        size_t rb_q4k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_K, GK);
        size_t rb_mx  = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, GK);

        float   *A    = (float *)cli_aligned_alloc(64U, (size_t)GM * GK * sizeof(float));
        float   *B    = (float *)cli_aligned_alloc(64U, (size_t)GN * GK * sizeof(float));
        float   *C    = (float *)cli_aligned_alloc(64U, (size_t)GM * GN * sizeof(float));
        uint8_t *Aq8  = (uint8_t *)cli_aligned_alloc(64U, (size_t)GM * rb_q8);
        uint8_t *Bq4  = (uint8_t *)cli_aligned_alloc(64U, (size_t)GN * rb_q4);
        uint8_t *Aq8k = (uint8_t *)cli_aligned_alloc(64U, (size_t)GM * rb_q8k);
        uint8_t *Bq4k = (uint8_t *)cli_aligned_alloc(64U, (size_t)GN * rb_q4k);
        uint8_t *Bmx  = (uint8_t *)cli_aligned_alloc(64U, (size_t)GN * rb_mx);

        if (A && B && C && Aq8 && Bq4 && Aq8k && Bq4k && Bmx) {
            size_t k;
            uint32_t r;
            uint16_t d16 = asmie_f32_to_f16(0.02f);
            for (k = 0U; k < (size_t)GM * GK; k++) A[k] = cli_bench_rng_f32(&rng, -0.5f, 0.5f);
            for (k = 0U; k < (size_t)GN * GK; k++) B[k] = cli_bench_rng_f32(&rng, -0.5f, 0.5f);
            for (r = 0U; r < GM; r++) {
                kops.quantize_row_q8_0(Aq8 + (size_t)r * rb_q8, A + (size_t)r * GK, GK);
                kops.quantize_row_q8_k(Aq8k + (size_t)r * rb_q8k, A + (size_t)r * GK, GK);
            }
            for (k = 0U; k < (size_t)GN * (GK / ASMIE_QK_Q4_0); k++) {
                asmie_block_q4_0_t *blk = ((asmie_block_q4_0_t *)Bq4) + k;
                blk->d = d16;
                memset(blk->qs, (int)(0x5A ^ (k & 0x33U)), 16U);
            }
            for (k = 0U; k < (size_t)GN * (GK / ASMIE_QK_K); k++) {
                asmie_block_q4_k_t *blk = ((asmie_block_q4_k_t *)Bq4k) + k;
                blk->d = d16; blk->dmin = asmie_f32_to_f16(0.005f);
                memset(blk->scales, 0x22, sizeof(blk->scales));
                memset(blk->qs, 0x47, sizeof(blk->qs));
            }
            for (r = 0U; r < GN; r++) {
                asmie_quantize_row_mxfp4(Bmx + (size_t)r * rb_mx, B + (size_t)r * GK, GK);
            }

            const double flops1 = 2.0 * (double)GM * (double)GN * (double)GK;
            char shape[48];
            snprintf(shape, sizeof(shape), "M=%u,N=%u,K=%u", GM, GN, GK);
            int gkind;
            for (gkind = 0; gkind < 4; gkind++) {
                asmie_gemm_params_t gp;
                memset(&gp, 0, sizeof(gp));
                gp.m = GM; gp.n = GN; gp.k = GK;
                gp.ldc_bytes = (uint64_t)GN * sizeof(float);
                const char *gname = "gemm_tiled_f32";
                if (gkind == 0) {
                    gp.lda_bytes = (uint64_t)GK * sizeof(float);
                    gp.ldb_bytes = (uint64_t)GK * sizeof(float);
                    gp.dtype_a = ASMIE_DTYPE_F32; gp.dtype_b = ASMIE_DTYPE_F32;
                } else if (gkind == 1) {
                    gname = "gemm_tiled_q4_0_q8_0";
                    gp.lda_bytes = rb_q8; gp.ldb_bytes = rb_q4;
                    gp.dtype_a = ASMIE_DTYPE_Q8_0; gp.dtype_b = ASMIE_DTYPE_Q4_0;
                } else if (gkind == 2) {
                    gname = "gemm_tiled_q4_k_q8_k";
                    gp.lda_bytes = rb_q8k; gp.ldb_bytes = rb_q4k;
                    gp.dtype_a = ASMIE_DTYPE_Q8_K; gp.dtype_b = ASMIE_DTYPE_Q4_K;
                } else {
                    gname = "gemm_tiled_mxfp4_f32";
                    gp.lda_bytes = (uint64_t)GK * sizeof(float); gp.ldb_bytes = rb_mx;
                    gp.dtype_a = ASMIE_DTYPE_F32; gp.dtype_b = ASMIE_DTYPE_MXFP4;
                }

                uint64_t tc = asmie_time_ns();
                if (gkind == 0)      kops.gemm_tiled_f32(C, A, B, &gp);
                else if (gkind == 1) kops.gemm_tiled_q4_0_q8_0(C, Aq8, Bq4, &gp);
                else if (gkind == 2) (void)asmie_gemm_tiled_q4_k_q8_k(C, Aq8k, Bq4k, &gp);
                else                 (void)asmie_gemm_tiled_mxfp4_f32(C, A, Bmx, &gp);
                double cold_gf = (flops1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;

                uint32_t iters = quick_mode ? 4U : 6U;
                for (r = 0U; r < n_runs; r++) {
                    uint64_t t0 = asmie_time_ns();
                    uint32_t it;
                    for (it = 0U; it < iters; it++) {
                        if (gkind == 0)      kops.gemm_tiled_f32(C, A, B, &gp);
                        else if (gkind == 1) kops.gemm_tiled_q4_0_q8_0(C, Aq8, Bq4, &gp);
                        else if (gkind == 2) (void)asmie_gemm_tiled_q4_k_q8_k(C, Aq8k, Bq4k, &gp);
                        else                 (void)asmie_gemm_tiled_mxfp4_f32(C, A, Bmx, &gp);
                    }
                    double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                    samples[r] = (flops1 * (double)iters / sec) * 1e-9;
                }
                cli_bench_stats_t st;
                cli_bench_compute_stats(cold_gf, samples, n_runs, &st);
                double ms = (st.median > 0.0) ? ((flops1 / (st.median * 1e9)) * 1e3) : 0.0;
                double pct = (bs->fma_1t_gflops > 0.0) ? (100.0 * st.median / bs->fma_1t_gflops) : 0.0;
                cli_bench_record(bs, gname, "gemm", (gkind >= 2) ? v5_label : isa_label,
                                 1U, shape, "GFLOP/s", &st, 1, ms, "ms",
                                 pct, (bs->fma_1t_gflops > 0.0) ? "compute" : "",
                                 0U, cli_bench_hash_f32(C, (size_t)GM * GN));
            }
        }
        cli_aligned_free(A);   cli_aligned_free(B);    cli_aligned_free(C);
        cli_aligned_free(Aq8); cli_aligned_free(Bq4);
        cli_aligned_free(Aq8k); cli_aligned_free(Bq4k); cli_aligned_free(Bmx);
    }

    /* ---- 2 & 3. Decode GEMV + Quantized & Weight-Repacked GEMV ---- */
    if ((suite_mask & (CLI_BENCH_SUITE_GEMV | CLI_BENCH_SUITE_QUANT)) != 0U) {
        const size_t VM = quick_mode ? 1024U : 2048U;
        const size_t VK = quick_mode ? 1024U : 2048U;
        size_t rb_q8  = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_0, VK);
        size_t rb_q4  = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_0, VK);
        size_t rb_q8k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q8_K, VK);
        size_t rb_q4k = asmie_dtype_row_bytes(ASMIE_DTYPE_Q4_K, VK);
        size_t rb_mx  = asmie_dtype_row_bytes(ASMIE_DTYPE_MXFP4, VK);

        float   *x    = (float *)cli_aligned_alloc(64U, VK * sizeof(float));
        float   *y    = (float *)cli_aligned_alloc(64U, VM * sizeof(float));
        uint8_t *xq8  = (uint8_t *)cli_aligned_alloc(64U, rb_q8);
        uint8_t *xq8k = (uint8_t *)cli_aligned_alloc(64U, rb_q8k);
        char shape[48];
        snprintf(shape, sizeof(shape), "M=%zu,K=%zu", VM, VK);

        if (x && y && xq8 && xq8k) {
            size_t k;
            for (k = 0U; k < VK; k++) x[k] = cli_bench_rng_f32(&rng, -0.5f, 0.5f);
            kops.quantize_row_q8_0(xq8, x, VK);
            kops.quantize_row_q8_k(xq8k, x, VK);
            const double flops1 = 2.0 * (double)VM * (double)VK;

            if ((suite_mask & CLI_BENCH_SUITE_GEMV) != 0U) {
                float *wf = (float *)cli_aligned_alloc(64U, VM * VK * sizeof(float));
                if (wf) {
                    for (k = 0U; k < VM * VK; k++) wf[k] = cli_bench_rng_f32(&rng, -0.25f, 0.25f);
                    const double bytes1 = (double)(VM * VK * sizeof(float) + VM * sizeof(float));
                    uint64_t tc = asmie_time_ns();
                    kops.gemv_f32(y, wf, x, VM, VK);
                    double cold_bw = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                    uint32_t iters = quick_mode ? 4U : 8U;
                    uint32_t r;
                    for (r = 0U; r < n_runs; r++) {
                        uint64_t t0 = asmie_time_ns();
                        uint32_t it;
                        for (it = 0U; it < iters; it++) kops.gemv_f32(y, wf, x, VM, VK);
                        double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                        samples[r] = (bytes1 * (double)iters / sec) * 1e-9;
                    }
                    cli_bench_stats_t st;
                    cli_bench_compute_stats(cold_bw, samples, n_runs, &st);
                    double gflops = (bytes1 > 0.0) ? (st.median * (flops1 / bytes1)) : 0.0;
                    double pct = (bs->stream_1t_gbps > 0.0) ? (100.0 * st.median / bs->stream_1t_gbps) : 0.0;
                    cli_bench_record(bs, "gemv_f32", "gemv", isa_label, 1U, shape, "GB/s",
                                     &st, 1, gflops, "GFLOP/s", pct,
                                     (bs->stream_1t_gbps > 0.0) ? "dram" : "", 0U,
                                     cli_bench_hash_f32(y, VM));
                    cli_aligned_free(wf);
                }
            }

            if ((suite_mask & CLI_BENCH_SUITE_QUANT) != 0U) {
                uint16_t d16 = asmie_f32_to_f16(0.02f);
                /* Q4_0 row-major + Q4_0 repacked */
                uint8_t *wq4 = (uint8_t *)cli_aligned_alloc(64U, VM * rb_q4);
                if (wq4) {
                    for (k = 0U; k < VM * (VK / ASMIE_QK_Q4_0); k++) {
                        asmie_block_q4_0_t *blk = ((asmie_block_q4_0_t *)wq4) + k;
                        blk->d = d16;
                        memset(blk->qs, (int)(0x5A ^ (k & 0x3FU)), 16U);
                    }
                    const double bytes1 = (double)(VM * rb_q4 + VM * sizeof(float));
                    uint64_t tc = asmie_time_ns();
                    kops.gemv_q4_0_q8_0(y, wq4, xq8, VM, VK);
                    double cold_bw = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                    uint32_t iters = quick_mode ? 8U : 16U;
                    uint32_t r;
                    for (r = 0U; r < n_runs; r++) {
                        uint64_t t0 = asmie_time_ns();
                        uint32_t it;
                        for (it = 0U; it < iters; it++) kops.gemv_q4_0_q8_0(y, wq4, xq8, VM, VK);
                        double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                        samples[r] = (bytes1 * (double)iters / sec) * 1e-9;
                    }
                    cli_bench_stats_t st;
                    cli_bench_compute_stats(cold_bw, samples, n_runs, &st);
                    double gflops = (bytes1 > 0.0) ? (st.median * (flops1 / bytes1)) : 0.0;
                    double pct = (bs->stream_1t_gbps > 0.0) ? (100.0 * st.median / bs->stream_1t_gbps) : 0.0;
                    cli_bench_record(bs, "gemv_q4_0_q8_0", "quant", isa_label, 1U, shape, "GB/s",
                                     &st, 1, gflops, "GFLOP/s", pct,
                                     (bs->stream_1t_gbps > 0.0) ? "dram" : "", 0U,
                                     cli_bench_hash_f32(y, VM));

                    /* Online Weight-Repacked Q4_0 (explicit arch-optimal concrete layout) */
                    asmie_repack_layout_t q4_lay =
#if ASMIE_ARCH_AARCH64
                        ASMIE_REPACK_Q4_0_R4;
#else
                        ASMIE_REPACK_Q4_0_R8;
#endif
                    size_t rep_sz = asmie_repack_bytes_required(ASMIE_DTYPE_Q4_0, VM, VK, q4_lay);
                    uint8_t *wrep = (rep_sz > 0U) ? (uint8_t *)cli_aligned_alloc(64U, rep_sz) : NULL;
                    if (wrep && asmie_repack_weights(wrep, rep_sz, wq4, ASMIE_DTYPE_Q4_0,
                                                     VM, VK, q4_lay) == ASMIE_OK) {
                        tc = asmie_time_ns();
                        (void)asmie_gemv_repacked(y, wrep, xq8, VM, VK, q4_lay);
                        cold_bw = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                        for (r = 0U; r < n_runs; r++) {
                            uint64_t t0 = asmie_time_ns();
                            uint32_t it;
                            for (it = 0U; it < iters; it++) {
                                (void)asmie_gemv_repacked(y, wrep, xq8, VM, VK, q4_lay);
                            }
                            double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                            samples[r] = (bytes1 * (double)iters / sec) * 1e-9;
                        }
                        cli_bench_compute_stats(cold_bw, samples, n_runs, &st);
                        gflops = (bytes1 > 0.0) ? (st.median * (flops1 / bytes1)) : 0.0;
                        pct = (bs->stream_1t_gbps > 0.0) ? (100.0 * st.median / bs->stream_1t_gbps) : 0.0;
                        cli_bench_record(bs, "gemv_q4_0_repacked", "quant", v5_label, 1U, shape, "GB/s",
                                         &st, 1, gflops, "GFLOP/s", pct,
                                         (bs->stream_1t_gbps > 0.0) ? "dram" : "", 0U,
                                         cli_bench_hash_f32(y, VM));
                    }
                    cli_aligned_free(wrep);
                    cli_aligned_free(wq4);
                }

                /* Q4_K row-major + Q4_K repacked */
                uint8_t *wq4k = (uint8_t *)cli_aligned_alloc(64U, VM * rb_q4k);
                if (wq4k) {
                    for (k = 0U; k < VM * (VK / ASMIE_QK_K); k++) {
                        asmie_block_q4_k_t *blk = ((asmie_block_q4_k_t *)wq4k) + k;
                        blk->d = d16; blk->dmin = asmie_f32_to_f16(0.005f);
                        memset(blk->scales, 0x22, sizeof(blk->scales));
                        memset(blk->qs, 0x47, sizeof(blk->qs));
                    }
                    const double bytes1 = (double)(VM * rb_q4k + VM * sizeof(float));
                    uint64_t tc = asmie_time_ns();
                    kops.gemv_q4_k_q8_k(y, wq4k, xq8k, VM, VK);
                    double cold_bw = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                    uint32_t iters = quick_mode ? 8U : 16U;
                    uint32_t r;
                    for (r = 0U; r < n_runs; r++) {
                        uint64_t t0 = asmie_time_ns();
                        uint32_t it;
                        for (it = 0U; it < iters; it++) kops.gemv_q4_k_q8_k(y, wq4k, xq8k, VM, VK);
                        double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                        samples[r] = (bytes1 * (double)iters / sec) * 1e-9;
                    }
                    cli_bench_stats_t st;
                    cli_bench_compute_stats(cold_bw, samples, n_runs, &st);
                    double gflops = (bytes1 > 0.0) ? (st.median * (flops1 / bytes1)) : 0.0;
                    cli_bench_record(bs, "gemv_q4_k_q8_k", "quant", isa_label, 1U, shape, "GB/s",
                                     &st, 1, gflops, "GFLOP/s", 0.0, "", 0U,
                                     cli_bench_hash_f32(y, VM));

                    size_t rep_sz = asmie_repack_bytes_required(ASMIE_DTYPE_Q4_K, VM, VK, ASMIE_REPACK_Q4_K_R4);
                    uint8_t *wrep = (rep_sz > 0U) ? (uint8_t *)cli_aligned_alloc(64U, rep_sz) : NULL;
                    if (wrep && asmie_repack_weights(wrep, rep_sz, wq4k, ASMIE_DTYPE_Q4_K,
                                                     VM, VK, ASMIE_REPACK_Q4_K_R4) == ASMIE_OK) {
                        tc = asmie_time_ns();
                        (void)asmie_gemv_repacked(y, wrep, xq8k, VM, VK, ASMIE_REPACK_Q4_K_R4);
                        cold_bw = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                        for (r = 0U; r < n_runs; r++) {
                            uint64_t t0 = asmie_time_ns();
                            uint32_t it;
                            for (it = 0U; it < iters; it++) {
                                (void)asmie_gemv_repacked(y, wrep, xq8k, VM, VK, ASMIE_REPACK_Q4_K_R4);
                            }
                            double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                            samples[r] = (bytes1 * (double)iters / sec) * 1e-9;
                        }
                        cli_bench_compute_stats(cold_bw, samples, n_runs, &st);
                        gflops = (bytes1 > 0.0) ? (st.median * (flops1 / bytes1)) : 0.0;
                        cli_bench_record(bs, "gemv_q4_k_repacked", "quant", v5_label, 1U, shape, "GB/s",
                                         &st, 1, gflops, "GFLOP/s", 0.0, "", 0U,
                                         cli_bench_hash_f32(y, VM));
                    }
                    cli_aligned_free(wrep);
                    cli_aligned_free(wq4k);
                }

                /* MXFP4 OCP Microscaling GEMV */
                uint8_t *wmx = (uint8_t *)cli_aligned_alloc(64U, VM * rb_mx);
                if (wmx) {
                    asmie_quantize_row_mxfp4(wmx, x, VK);
                    for (k = 1U; k < VM; k++) memcpy(wmx + k * rb_mx, wmx, rb_mx);
                    const double bytes1 = (double)(VM * rb_mx + VM * sizeof(float));
                    uint64_t tc = asmie_time_ns();
                    asmie_gemv_mxfp4_f32(y, wmx, x, VM, VK);
                    double cold_bw = (bytes1 / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) * 1e-9;
                    uint32_t iters = quick_mode ? 8U : 16U;
                    uint32_t r;
                    for (r = 0U; r < n_runs; r++) {
                        uint64_t t0 = asmie_time_ns();
                        uint32_t it;
                        for (it = 0U; it < iters; it++) asmie_gemv_mxfp4_f32(y, wmx, x, VM, VK);
                        double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                        samples[r] = (bytes1 * (double)iters / sec) * 1e-9;
                    }
                    cli_bench_stats_t st;
                    cli_bench_compute_stats(cold_bw, samples, n_runs, &st);
                    double gflops = (bytes1 > 0.0) ? (st.median * (flops1 / bytes1)) : 0.0;
                    cli_bench_record(bs, "gemv_mxfp4_f32", "quant", asmie_frontier_backend_name(),
                                     1U, shape, "GB/s", &st, 1, gflops, "GFLOP/s",
                                     0.0, "", 0U, cli_bench_hash_f32(y, VM));
                    cli_aligned_free(wmx);
                }
            }
        }
        cli_aligned_free(x); cli_aligned_free(y);
        cli_aligned_free(xq8); cli_aligned_free(xq8k);
    }

    /* ---- 4. FlashAttention-2 vs v1 (GQA 8:1) ---- */
    if ((suite_mask & CLI_BENCH_SUITE_ATTN) != 0U) {
        const uint32_t HD    = quick_mode ? 64U : 128U;
        const uint32_t KVLEN = quick_mode ? 512U : 2048U;
        const uint32_t GQA   = 8U;
        float *q   = (float *)cli_aligned_alloc(64U, (size_t)GQA * HD * sizeof(float));
        float *out = (float *)cli_aligned_alloc(64U, (size_t)GQA * HD * sizeof(float));
        float *scr = (float *)cli_aligned_alloc(64U, ((size_t)HD + 64U) * sizeof(float));
        float *kf  = (float *)cli_aligned_alloc(64U, (size_t)KVLEN * HD * sizeof(float));
        float *vf  = (float *)cli_aligned_alloc(64U, (size_t)KVLEN * HD * sizeof(float));
        if (q && out && scr && kf && vf) {
            size_t k;
            for (k = 0U; k < (size_t)GQA * HD; k++) q[k] = cli_bench_rng_f32(&rng, -0.5f, 0.5f);
            for (k = 0U; k < (size_t)KVLEN * HD; k++) {
                kf[k] = cli_bench_rng_f32(&rng, -0.5f, 0.5f);
                vf[k] = cli_bench_rng_f32(&rng, -0.5f, 0.5f);
            }
            asmie_attn_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.k_cache = kf; ap.v_cache = vf; ap.scratch = scr;
            ap.kv_len = KVLEN; ap.head_dim = HD; ap.v_head_dim = HD;
            ap.kv_stride_bytes = HD * (uint32_t)sizeof(float);
            ap.kv_dtype = ASMIE_DTYPE_F32;
            ap.scale = 1.0f / sqrtf((float)HD);

            asmie_fa2_params_t fa2;
            memset(&fa2, 0, sizeof(fa2));
            fa2.struct_size     = (uint32_t)sizeof(fa2);
            fa2.n_q_heads       = GQA;
            fa2.q_stride_floats = HD;

            char shape[48];
            snprintf(shape, sizeof(shape), "GQA=%u:1,D=%u,KV=%u", GQA, HD, KVLEN);
            const double flops_group = 4.0 * (double)GQA * (double)KVLEN * (double)HD;
            uint32_t iters = quick_mode ? 20U : 40U;
            uint32_t r;

            /* v1 per-head baseline */
            uint64_t tc = asmie_time_ns();
            uint32_t g;
            for (g = 0U; g < GQA; g++) {
                kops.flash_attn_head_f32(out + (size_t)g * HD, q + (size_t)g * HD, &ap);
            }
            double cold_us = ((double)(asmie_time_ns() - tc + 1U) / (double)GQA) * 1e-3;
            for (r = 0U; r < n_runs; r++) {
                uint64_t t0 = asmie_time_ns();
                uint32_t it;
                for (it = 0U; it < iters; it++) {
                    for (g = 0U; g < GQA; g++) {
                        kops.flash_attn_head_f32(out + (size_t)g * HD, q + (size_t)g * HD, &ap);
                    }
                }
                samples[r] = ((double)(asmie_time_ns() - t0 + 1U) / ((double)iters * (double)GQA)) * 1e-3;
            }
            cli_bench_stats_t st;
            cli_bench_compute_stats(cold_us, samples, n_runs, &st);
            double gf = (st.median > 0.0) ? ((flops_group / (double)GQA) / (st.median * 1e3)) : 0.0;
            cli_bench_record(bs, "flash_attn_v1_f32", "attn", isa_label, 1U, shape, "us/head",
                             &st, 0, gf, "GFLOP/s", 0.0, "", 0U,
                             cli_bench_hash_f32(out, (size_t)GQA * HD));

            /* v2 GQA group */
            tc = asmie_time_ns();
            (void)asmie_flash_attn_v2_f32(out, q, &ap, &fa2);
            cold_us = ((double)(asmie_time_ns() - tc + 1U) / (double)GQA) * 1e-3;
            for (r = 0U; r < n_runs; r++) {
                uint64_t t0 = asmie_time_ns();
                uint32_t it;
                for (it = 0U; it < iters; it++) {
                    (void)asmie_flash_attn_v2_f32(out, q, &ap, &fa2);
                }
                samples[r] = ((double)(asmie_time_ns() - t0 + 1U) / ((double)iters * (double)GQA)) * 1e-3;
            }
            cli_bench_compute_stats(cold_us, samples, n_runs, &st);
            gf = (st.median > 0.0) ? ((flops_group / (double)GQA) / (st.median * 1e3)) : 0.0;
            cli_bench_record(bs, "flash_attn_v2_gqa", "attn", v5_label, 1U, shape, "us/head",
                             &st, 0, gf, "GFLOP/s", 0.0, "", 0U,
                             cli_bench_hash_f32(out, (size_t)GQA * HD));
        }
        cli_aligned_free(q); cli_aligned_free(out); cli_aligned_free(scr);
        cli_aligned_free(kf); cli_aligned_free(vf);
    }

    /* ---- 5 & 6. Indexed Tokenizer + XGrammar Bitset Cache ---- */
    if ((suite_mask & (CLI_BENCH_SUITE_TOKENIZER | CLI_BENCH_SUITE_GRAMMAR)) != 0U) {
        const uint32_t TV = quick_mode ? 8192U : 32768U;
        cli_synth_tok_t st_tok;
        if (cli_st_build(&st_tok, TV)) {
            if ((suite_mask & CLI_BENCH_SUITE_TOKENIZER) != 0U) {
                asmie_tok_index_t *tidx = NULL;
                uint64_t tb0 = asmie_time_ns();
                if (asmie_tok_index_create(&tidx, &st_tok.tok) == ASMIE_OK && tidx) {
                    double build_ms = (double)(asmie_time_ns() - tb0) * 1e-6;
                    char payload[512];
                    const char *chunk = "{\"id\": 42, \"name\": \"asmie_v05\", \"ok\": true, \"value\": 100}\n";
                    size_t clen = strlen(chunk);
                    size_t plen = 0U;
                    size_t target_len = quick_mode ? 256U : 512U;
                    while (plen + clen <= target_len) {
                        memcpy(payload + plen, chunk, clen);
                        plen += clen;
                    }
                    int32_t ids[1024];
                    size_t  n_ids = 0U;
                    uint64_t tc = asmie_time_ns();
                    (void)asmie_tokenize_indexed(tidx, payload, plen, ids, 1024U, &n_ids, false);
                    double cold_mbs = ((double)plen / ((double)(asmie_time_ns() - tc + 1U) * 1e-9)) / (1024.0 * 1024.0);
                    uint32_t iters = quick_mode ? 20U : 50U;
                    uint32_t r;
                    for (r = 0U; r < n_runs; r++) {
                        uint64_t t0 = asmie_time_ns();
                        uint32_t it;
                        for (it = 0U; it < iters; it++) {
                            (void)asmie_tokenize_indexed(tidx, payload, plen, ids, 1024U, &n_ids, false);
                        }
                        double sec = (double)(asmie_time_ns() - t0 + 1U) * 1e-9;
                        samples[r] = ((double)plen * (double)iters / sec) / (1024.0 * 1024.0);
                    }
                    cli_bench_stats_t st;
                    cli_bench_compute_stats(cold_mbs, samples, n_runs, &st);
                    char shape[48];
                    snprintf(shape, sizeof(shape), "V=%u,B=%zu", TV, plen);
                    cli_bench_record(bs, "tokenize_indexed_bpe", "tokenizer", v5_label,
                                     1U, shape, "MB/s", &st, 1, build_ms, "build_ms",
                                     0.0, "", 0U, cli_bench_hash_i32(ids, n_ids));
                    asmie_tok_index_destroy(tidx);
                }
            }

            if ((suite_mask & CLI_BENCH_SUITE_GRAMMAR) != 0U) {
                asmie_grammar_cache_t *gcache = NULL;
                uint64_t gb0 = asmie_time_ns();
                if (asmie_grammar_cache_create(&gcache, &st_tok.tok,
                                               ASMIE_GRAMMAR_JSON, NULL, 0U) == ASMIE_OK && gcache) {
                    double comp_ms = (double)(asmie_time_ns() - gb0) * 1e-6;
                    float *logits = (float *)cli_aligned_alloc(64U, (size_t)TV * sizeof(float));
                    if (logits) {
                        asmie_grammar_t g;
                        (void)asmie_grammar_init_json(&g);
                        uint32_t k;
                        for (k = 0U; k < TV; k++) logits[k] = 1.0f;
                        uint64_t tc = asmie_time_ns();
                        (void)asmie_grammar_filter_logits_fast(&g, gcache, logits, TV);
                        double cold_us = (double)(asmie_time_ns() - tc + 1U) * 1e-3;
                        uint32_t iters = quick_mode ? 50U : 200U;
                        uint32_t r;
                        for (r = 0U; r < n_runs; r++) {
                            uint64_t t0 = asmie_time_ns();
                            uint32_t it;
                            for (it = 0U; it < iters; it++) {
                                (void)asmie_grammar_filter_logits_fast(&g, gcache, logits, TV);
                            }
                            samples[r] = ((double)(asmie_time_ns() - t0 + 1U) / (double)iters) * 1e-3;
                        }
                        cli_bench_stats_t st;
                        cli_bench_compute_stats(cold_us, samples, n_runs, &st);
                        char shape[48];
                        snprintf(shape, sizeof(shape), "V=%u,JSON", TV);
                        cli_bench_record(bs, "grammar_bitset_json", "grammar", v5_label,
                                         1U, shape, "us/tok", &st, 0, comp_ms, "compile_ms",
                                         0.0, "", 0U, cli_bench_hash_f32(logits, TV));
                        cli_aligned_free(logits);
                    }
                    asmie_grammar_cache_destroy(gcache);
                }
            }
            cli_st_free(&st_tok);
        }
    }

    /* ---- 7. Adaptive TurboQuant KV (2/3/4-bit + QJL Residual) ---- */
    if ((suite_mask & CLI_BENCH_SUITE_KV) != 0U) {
        const uint32_t HD    = 128U;
        const uint32_t KVLEN = quick_mode ? 512U : 2048U;
        const uint32_t qjl   = ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL;
        uint32_t pb = asmie_turboquant_packed_bytes_nbits(HD, 3U, qjl);
        float   *q  = (float *)cli_aligned_alloc(64U, (size_t)HD * sizeof(float));
        uint8_t *kp = (uint8_t *)cli_aligned_alloc(64U, (size_t)KVLEN * pb);
        if (q && kp && pb > 0U) {
            uint32_t t, j;
            for (j = 0U; j < HD; j++) q[j] = cli_bench_rng_f32(&rng, -0.5f, 0.5f);
            float tmp_k[128];
            for (t = 0U; t < KVLEN; t++) {
                for (j = 0U; j < HD; j++) tmp_k[j] = cli_bench_rng_f32(&rng, -0.5f, 0.5f);
                (void)asmie_turboquant_pack_nbits(kp + (size_t)t * pb, tmp_k, HD, 3U, qjl);
            }
            float acc = 0.0f;
            uint64_t tc = asmie_time_ns();
            for (t = 0U; t < KVLEN; t++) {
                float d = 0.0f;
                (void)asmie_turboquant_dot_nbits(&d, q, kp + (size_t)t * pb, HD, 3U, qjl);
                acc += d;
            }
            double cold_us = (double)(asmie_time_ns() - tc + 1U) * 1e-3;
            uint32_t iters = quick_mode ? 10U : 30U;
            uint32_t r;
            for (r = 0U; r < n_runs; r++) {
                uint64_t t0 = asmie_time_ns();
                uint32_t it;
                acc = 0.0f;
                for (it = 0U; it < iters; it++) {
                    for (t = 0U; t < KVLEN; t++) {
                        float d = 0.0f;
                        (void)asmie_turboquant_dot_nbits(&d, q, kp + (size_t)t * pb, HD, 3U, qjl);
                        acc += d;
                    }
                }
                samples[r] = ((double)(asmie_time_ns() - t0 + 1U) / (double)iters) * 1e-3;
            }
            cli_bench_stats_t st;
            cli_bench_compute_stats(cold_us, samples, n_runs, &st);
            double comp_x = (double)(HD * sizeof(float)) / (double)pb;
            char shape[48];
            snprintf(shape, sizeof(shape), "KV=%u,D=%u,3b+QJL", KVLEN, HD);
            cli_bench_record(bs, "adaptive_tq_dot_3bit_qjl", "kv", v5_label,
                             1U, shape, "us", &st, 0, comp_x, "x_ram",
                             0.0, "", 0U, cli_bench_hash_f32(&acc, 1U));
        }
        cli_aligned_free(q);
        cli_aligned_free(kp);
    }

    /* ---- 8, 9 & 10. Speculative Tree/N-Gram + Radix Prefix Cache + Synthetic E2E ---- */
    if ((suite_mask & (CLI_BENCH_SUITE_SPEC | CLI_BENCH_SUITE_RADIX | CLI_BENCH_SUITE_E2E)) != 0U) {
        const uint32_t SL   = quick_mode ? 4U : 6U;
        const uint32_t SH   = quick_mode ? 128U : 256U;
        const uint32_t SFFN = quick_mode ? 256U : 768U;
        const uint32_t SNH  = quick_mode ? 4U : 8U;
        const uint32_t SV   = 128U;
        cli_synth_model_t sm;
        if (cli_sm_build(&sm, ASMIE_DTYPE_Q4_0, SL, SH, SFFN, SNH, 2U, SV, 256U)) {
            asmie_ctx_params_t cp = asmie_ctx_default_params();
            cp.max_seq_len      = 256U;
            cp.max_batch_tokens = 32U;
            cp.n_threads        = 1U;
            cp.kv_dtype         = ASMIE_DTYPE_I8;
            asmie_ctx_t *ctx = NULL;
            if (asmie_ctx_create(&ctx, &sm.model, &cp) == ASMIE_OK && ctx) {
                /* 8. Speculative Decoding (Greedy vs Batched N-Gram vs SAM Tree) */
                if ((suite_mask & CLI_BENCH_SUITE_SPEC) != 0U) {
                    const uint32_t SGEN = quick_mode ? 24U : 32U;
                    asmie_gen_params_t gp = asmie_gen_default_params();
                    gp.max_new_tokens = SGEN; gp.stop_token_id = -1; gp.sampler.temperature = 0.0f;
                    int32_t seed_p[8] = {1, 2, 3, 4, 1, 2, 3, 4};
                    int32_t base_out[64];
                    uint32_t n_base = 0U;
                    (void)asmie_generate_tokens(ctx, seed_p, 8U, &gp, base_out, &n_base);

                    int32_t prompt[32];
                    uint32_t k;
                    for (k = 0U; k < 8U; k++)  prompt[k] = seed_p[k];
                    for (k = 0U; k < 16U; k++) prompt[8U + k] = (n_base > 0U) ? base_out[k % n_base] : (int32_t)(k + 1U);
                    for (k = 0U; k < 8U; k++)  prompt[24U + k] = seed_p[k];

                    asmie_ctx_reset_kv(ctx);
                    int32_t  ref_toks[64];
                    uint32_t n_ref = 0U;
                    (void)asmie_generate_tokens(ctx, prompt, 32U, &gp, ref_toks, &n_ref);

                    double sp_ngram[CLI_BENCH_MAX_RUNS];
                    double sp_tree[CLI_BENCH_MAX_RUNS];
                    double base_tps = 0.0;
                    uint64_t n_acc = 0U, n_drf = 0U;
                    uint32_t r;
                    for (r = 0U; r < n_runs; r++) {
                        asmie_ctx_reset_kv(ctx);
                        uint64_t t0 = asmie_time_ns();
                        (void)asmie_generate_tokens(ctx, prompt, 32U, &gp, base_out, &n_base);
                        uint64_t dt_base = asmie_time_ns() - t0 + 1U;
                        base_tps = (double)n_base / ((double)dt_base * 1e-9);

                        asmie_ctx_reset_kv(ctx);
                        cli_bench_spec_sink_t sink_ng;
                        memset(&sink_ng, 0, sizeof(sink_ng));
                        asmie_spec_stats_t sstat;
                        memset(&sstat, 0, sizeof(sstat));
                        uint64_t t1 = asmie_time_ns();
                        (void)asmie_generate_speculative_ngram(
                            ctx, prompt, 32U, SGEN, 2U, 5U, &gp.sampler,
                            cli_bench_spec_cb, &sink_ng, &sstat);
                        uint64_t dt_ng = asmie_time_ns() - t1 + 1U;
                        sp_ngram[r] = (double)dt_base / (double)dt_ng;
                        n_acc = sstat.total_accepted;
                        n_drf = sstat.total_drafted;

                        asmie_ctx_reset_kv(ctx);
                        cli_bench_spec_sink_t sink_tr;
                        memset(&sink_tr, 0, sizeof(sink_tr));
                        asmie_spec_tree_cfg_t tcfg = asmie_spec_tree_cfg_default();
                        memset(&sstat, 0, sizeof(sstat));
                        uint64_t t2 = asmie_time_ns();
                        (void)asmie_generate_speculative_tree(
                            ctx, prompt, 32U, SGEN, &tcfg, &gp.sampler,
                            cli_bench_spec_cb, &sink_tr, &sstat);
                        uint64_t dt_tr = asmie_time_ns() - t2 + 1U;
                        sp_tree[r] = (double)dt_base / (double)dt_tr;
                    }
                    cli_bench_stats_t st;
                    char shape[48];
                    snprintf(shape, sizeof(shape), "L=%u,H=%u,gen=%u", SL, SH, SGEN);
                    double acc_pct = (n_drf > 0U) ? (100.0 * (double)n_acc / (double)n_drf) : 0.0;
                    cli_bench_compute_stats(sp_ngram[0], sp_ngram, n_runs, &st);
                    cli_bench_record(bs, "spec_ngram_speedup", "spec", v5_label, 1U, shape, "x",
                                     &st, 1, acc_pct, "acc_pct", 0.0, "", 0U,
                                     cli_bench_hash_i32(ref_toks, n_ref));
                    cli_bench_compute_stats(sp_tree[0], sp_tree, n_runs, &st);
                    cli_bench_record(bs, "spec_tree_sam_speedup", "spec", v5_label, 1U, shape, "x",
                                     &st, 1, base_tps, "base_tps", 0.0, "", 0U,
                                     cli_bench_hash_i32(ref_toks, n_ref));
                }

                /* 9. Radix Prefix Cache + Fast ASPX CRC32 Save/Restore */
                if ((suite_mask & CLI_BENCH_SUITE_RADIX) != 0U) {
                    const uint32_t PLEN = 64U;
                    int32_t ptoks[64];
                    uint32_t k;
                    for (k = 0U; k < PLEN; k++) ptoks[k] = (int32_t)((k * 7U + 3U) % SV);
                    asmie_ctx_reset_kv(ctx);
                    (void)asmie_eval_batch(ctx, ptoks, PLEN, 0U, NULL);

                    asmie_radix_cfg_t rcfg = asmie_radix_cfg_default();
                    asmie_radix_cache_t *rc = NULL;
                    if (asmie_radix_cache_create(&rc, &rcfg) == ASMIE_OK && rc) {
                        (void)asmie_radix_cache_insert(rc, ctx, ptoks, PLEN);
                        size_t snap_sz = asmie_ctx_prefix_size(ctx);
                        size_t matched = 0U;
                        uint64_t tc = asmie_time_ns();
                        asmie_ctx_reset_kv(ctx);
                        (void)asmie_radix_cache_restore(rc, ctx, ptoks, PLEN, &matched);
                        double cold_ms = (double)(asmie_time_ns() - tc + 1U) * 1e-6;
                        uint32_t r;
                        for (r = 0U; r < n_runs; r++) {
                            asmie_ctx_reset_kv(ctx);
                            uint64_t t0 = asmie_time_ns();
                            (void)asmie_radix_cache_restore(rc, ctx, ptoks, PLEN, &matched);
                            samples[r] = (double)(asmie_time_ns() - t0 + 1U) * 1e-6;
                        }
                        cli_bench_stats_t st;
                        cli_bench_compute_stats(cold_ms, samples, n_runs, &st);
                        char shape[48];
                        snprintf(shape, sizeof(shape), "prefix=%u,KB=%.1f", PLEN, (double)snap_sz / 1024.0);
                        int32_t m_i32 = (int32_t)matched;
                        cli_bench_record(bs, "radix_prefix_restore", "radix", v5_label, 1U, shape, "ms",
                                         &st, 0, (double)snap_sz / 1024.0, "KB", 0.0, "", 0U,
                                         cli_bench_hash_i32(&m_i32, 1U));
                        asmie_radix_cache_destroy(rc);
                    }
                }

                /* 10. E2E Prefill + Decode tok/s (optional --model or synthetic Q4_0) */
                if ((suite_mask & CLI_BENCH_SUITE_E2E) != 0U) {
                    asmie_model_t real_model;
                    asmie_ctx_t  *e2e_ctx   = ctx;
                    int           has_real  = 0;
                    uint32_t      e2e_vocab = SV;
                    memset(&real_model, 0, sizeof(real_model));
                    if (model_path) {
                        asmie_load_options_t lo = asmie_load_default_options();
                        if (asmie_model_load_file(&real_model, model_path, &lo) == ASMIE_OK) {
                            asmie_ctx_params_t rcp = asmie_ctx_default_params();
                            rcp.n_threads = bench_mt;
                            rcp.isa_force_mask = isa_force_mask;
                            rcp.max_seq_len = 256U;
                            rcp.max_batch_tokens = 32U;
                            asmie_ctx_t *rctx = NULL;
                            if (asmie_ctx_create(&rctx, &real_model, &rcp) == ASMIE_OK && rctx) {
                                e2e_ctx   = rctx;
                                has_real  = 1;
                                e2e_vocab = real_model.cfg.vocab_size;
                            } else {
                                asmie_model_free(&real_model);
                            }
                        }
                    }

                    const uint32_t PTOK = 32U;
                    const uint32_t DTOK = quick_mode ? 16U : 32U;
                    int32_t ptoks[32];
                    uint32_t k, r;
                    for (k = 0U; k < PTOK; k++) ptoks[k] = (int32_t)((k + 1U) % e2e_vocab);
                    float *lg = NULL;
                    int32_t last_argmax = 0;

                    /* Prefill */
                    asmie_ctx_reset_kv(e2e_ctx);
                    uint64_t tc = asmie_time_ns();
                    (void)asmie_eval_batch(e2e_ctx, ptoks, PTOK, 0U, &lg);
                    double cold_p = (double)PTOK / ((double)(asmie_time_ns() - tc + 1U) * 1e-9);
                    for (r = 0U; r < n_runs; r++) {
                        asmie_ctx_reset_kv(e2e_ctx);
                        uint64_t t0 = asmie_time_ns();
                        (void)asmie_eval_batch(e2e_ctx, ptoks, PTOK, 0U, &lg);
                        samples[r] = (double)PTOK / ((double)(asmie_time_ns() - t0 + 1U) * 1e-9);
                    }
                    cli_bench_stats_t st;
                    cli_bench_compute_stats(cold_p, samples, n_runs, &st);
                    char shape[48];
                    snprintf(shape, sizeof(shape), "%s,P=%u,D=%u",
                             has_real ? "real" : "synth-q4_0", PTOK, DTOK);
                    cli_bench_record(bs, "e2e_prefill_tok_s", "e2e", v5_label,
                                     has_real ? bench_mt : 1U, shape, "tok/s",
                                     &st, 1, (st.median > 0.0) ? (1000.0 * (double)PTOK / st.median) : 0.0,
                                     "ttft_ms", 0.0, "", 0U,
                                     lg ? cli_bench_hash_f32(lg, (e2e_vocab < 64U) ? e2e_vocab : 64U) : 0U);

                    /* Decode */
                    int32_t tok = 1;
                    asmie_ctx_reset_kv(e2e_ctx);
                    (void)asmie_eval_batch(e2e_ctx, ptoks, PTOK, 0U, &lg);
                    tc = asmie_time_ns();
                    for (k = 0U; k < DTOK; k++) {
                        (void)asmie_eval_token(e2e_ctx, tok, PTOK + k, &lg);
                        if (lg) tok = asmie_sampler_greedy(lg, e2e_vocab);
                    }
                    double cold_d = (double)DTOK / ((double)(asmie_time_ns() - tc + 1U) * 1e-9);
                    for (r = 0U; r < n_runs; r++) {
                        asmie_ctx_reset_kv(e2e_ctx);
                        (void)asmie_eval_batch(e2e_ctx, ptoks, PTOK, 0U, &lg);
                        tok = 1;
                        uint64_t t0 = asmie_time_ns();
                        for (k = 0U; k < DTOK; k++) {
                            (void)asmie_eval_token(e2e_ctx, tok, PTOK + k, &lg);
                            if (lg) tok = asmie_sampler_greedy(lg, e2e_vocab);
                        }
                        samples[r] = (double)DTOK / ((double)(asmie_time_ns() - t0 + 1U) * 1e-9);
                        last_argmax = tok;
                    }
                    cli_bench_compute_stats(cold_d, samples, n_runs, &st);
                    cli_bench_record(bs, "e2e_decode_tok_s", "e2e", v5_label,
                                     has_real ? bench_mt : 1U, shape, "tok/s",
                                     &st, 1, (double)e2e_ctx->perf.peak_ram_bytes / (1024.0 * 1024.0),
                                     "ram_mb", 0.0, "", 0U, cli_bench_hash_i32(&last_argmax, 1U));

                    if (has_real) {
                        asmie_ctx_destroy(e2e_ctx);
                        asmie_model_free(&real_model);
                    }
                }
                asmie_ctx_destroy(ctx);
            }
            cli_sm_free(&sm);
        }
    }

    int reg_rc = 0;
    if (baseline_path) {
        reg_rc = cli_bench_compare_baseline(bs, baseline_path, (double)max_reg_pct);
    }

    char cpu_model[128];
    char governor[64];
    char ts_utc[32];
    cli_detect_cpu_model(&ci, cpu_model, sizeof(cpu_model));
    cli_detect_governor(governor, sizeof(governor));
    cli_utc_timestamp(ts_utc, sizeof(ts_utc));

    if (json_output) {
        uint32_t r;
        fputs("{\n", stdout);
        fputs("  \"schema\": \"asmie-bench-v2\",\n", stdout);
        fputs("  \"compat_schema\": \"asmie-bench-v1\",\n", stdout);
        fputs("  \"version\": ", stdout);
        json_write_escaped(stdout, ASMIE_VERSION_STRING);
        fputs(",\n  \"git_sha\": \"unknown\",\n", stdout);
        fputs("  \"timestamp_utc\": ", stdout);
        json_write_escaped(stdout, ts_utc);
        fprintf(stdout, ",\n  \"runs\": %u,\n", n_runs);
        fprintf(stdout, "  \"quick\": %s,\n", quick_mode ? "true" : "false");
        fputs("  \"host\": {\n", stdout);
        fputs("    \"arch\": ", stdout);
        json_write_escaped(stdout, isa_label);
        fputs(",\n    \"cpu_model\": ", stdout);
        json_write_escaped(stdout, cpu_model);
        fprintf(stdout, ",\n    \"cores\": %u,\n", ci.num_cores);
        fprintf(stdout, "    \"physical_cores\": %u,\n", phys_cores);
        fprintf(stdout, "    \"bench_mt\": %u,\n", bench_mt);
        fprintf(stdout, "    \"isa_hex\": \"0x%llx\",\n", (unsigned long long)ci.isa_flags);
        fprintf(stdout, "    \"l1d_kb\": %u,\n", ci.l1d_bytes / 1024U);
        fprintf(stdout, "    \"l2_kb\": %u,\n", ci.l2_bytes / 1024U);
        fprintf(stdout, "    \"l3_kb\": %u,\n", ci.l3_bytes / 1024U);
        fprintf(stdout, "    \"cacheline_b\": %u,\n", ci.cacheline_bytes);
        fputs("    \"governor\": ", stdout);
        json_write_escaped(stdout, governor);
        fputs("\n  },\n", stdout);
        fputs("  \"roofline\": {\n", stdout);
        fprintf(stdout, "    \"stream_triad_1t_gbps\": %.3f,\n", bs->stream_1t_gbps);
        fprintf(stdout, "    \"stream_triad_mt_gbps\": %.3f,\n", bs->stream_mt_gbps);
        fprintf(stdout, "    \"peak_fma_1t_gflops\": %.3f,\n", bs->fma_1t_gflops);
        fprintf(stdout, "    \"peak_fma_mt_gflops\": %.3f,\n", bs->fma_mt_gflops);
        fprintf(stdout, "    \"peak_vnni_mt_gops\": %.3f\n", bs->vnni_mt_gops);
        fputs("  },\n", stdout);
        fputs("  \"benchmarks\": [\n", stdout);
        for (r = 0U; r < bs->n_rows; r++) {
            const cli_bench_row_t *row = &bs->rows[r];
            fputs("    {\n", stdout);
            fputs("      \"name\": ", stdout);     json_write_escaped(stdout, row->name);
            fputs(",\n      \"category\": ", stdout); json_write_escaped(stdout, row->category);
            fputs(",\n      \"isa\": ", stdout);      json_write_escaped(stdout, row->isa);
            fprintf(stdout, ",\n      \"threads\": %u,\n", row->threads);
            fputs("      \"shape\": ", stdout);    json_write_escaped(stdout, row->shape);
            fputs(",\n      \"unit\": ", stdout);     json_write_escaped(stdout, row->unit);
            fprintf(stdout, ",\n      \"cold\": %.4f,\n", row->stats.cold);
            fprintf(stdout, "      \"median\": %.4f,\n", row->stats.median);
            fprintf(stdout, "      \"p95\": %.4f,\n", row->stats.p95);
            fprintf(stdout, "      \"iqr\": %.4f,\n", row->stats.iqr);
            fprintf(stdout, "      \"ci95_low\": %.4f,\n", row->stats.ci95_low);
            fprintf(stdout, "      \"ci95_high\": %.4f,\n", row->stats.ci95_high);
            fprintf(stdout, "      \"higher_is_better\": %s,\n", row->higher_is_better ? "true" : "false");
            fprintf(stdout, "      \"aux_value\": %.4f,\n", row->aux_value);
            fputs("      \"aux_unit\": ", stdout); json_write_escaped(stdout, row->aux_unit);
            fprintf(stdout, ",\n      \"roofline_pct\": %.2f,\n", row->roofline_pct);
            fputs("      \"roofline_kind\": ", stdout); json_write_escaped(stdout, row->roofline_kind);
            fprintf(stdout, ",\n      \"hotpath_mallocs\": %u,\n", row->hotpath_mallocs);
            fprintf(stdout, "      \"output_hash\": \"0x%08x\"\n", row->output_hash);
            fprintf(stdout, "    }%s\n", (r + 1U < bs->n_rows) ? "," : "");
        }
        fputs("  ],\n", stdout);
        fputs("  \"comparisons\": [", stdout);
        if (bs->n_cmps > 0U) {
            fputc('\n', stdout);
            for (r = 0U; r < bs->n_cmps; r++) {
                const cli_bench_cmp_t *cmp = &bs->cmps[r];
                fputs("    {\n      \"name\": ", stdout);
                json_write_escaped(stdout, cmp->name);
                fprintf(stdout, ",\n      \"threads\": %u,\n", cmp->threads);
                fprintf(stdout, "      \"asmie_v05\": %.4f,\n", cmp->cur_med);
                fprintf(stdout, "      \"asmie_v041\": %.4f,\n", cmp->base_med);
                fprintf(stdout, "      \"speedup_vs_v041\": %.4f,\n", cmp->speedup);
                fprintf(stdout, "      \"regressed\": %s\n", cmp->regressed ? "true" : "false");
                fprintf(stdout, "    }%s\n", (r + 1U < bs->n_cmps) ? "," : "");
            }
            fputs("  ]\n", stdout);
        } else {
            fputs("]\n", stdout);
        }
        fputs("}\n", stdout);
        fflush(stdout);
    } else {
        uint32_t r;
        printf("ASMIE v%s Benchmark Suite (%s | %s | %u physical / %u logical cores | runs=%u%s)\n",
               ASMIE_VERSION_STRING, isa_label, cpu_model,
               phys_cores, ci.num_cores, n_runs, quick_mode ? " quick" : "");
        printf("%-26s | %-10s | %3s | %10s %-8s | %18s | %s\n",
               "Benchmark", "Category", "Thr", "Median", "Unit", "95% CI", "Hash");
        printf("---------------------------+------------+-----+---------------------+--------------------+-----------\n");
        for (r = 0U; r < bs->n_rows; r++) {
            const cli_bench_row_t *row = &bs->rows[r];
            printf("%-26s | %-10s | %2uT | %10.2f %-8s | [%7.2f, %7.2f] | 0x%08x\n",
                   row->name, row->category, row->threads,
                   row->stats.median, row->unit,
                   row->stats.ci95_low, row->stats.ci95_high,
                   row->output_hash);
        }
    }

    free(bs);
    return reg_rc;
}

/* ============================================================================
 * 6. Main Entrypoint
 * ============================================================================ */

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "bench") == 0) {
        return run_bench_mode(argc, argv, 2);
    }
    {
        int bi;
        for (bi = 1; bi < argc; bi++) {
            if (strcmp(argv[bi], "--bench") == 0) {
                return run_bench_mode(argc, argv, 1);
            }
        }
    }

    const char *model_path       = NULL;
    const char *draft_model_path = NULL;
    const char *export_path      = NULL;
    const char *receipt_path     = NULL;
    const char *receipt_key_arg  = NULL;
    const char *lora_path        = NULL;
    const char *prefix_save_path = NULL;
    const char *prefix_load_path = NULL;
    const char *prompt           = "";
    int         info_only        = 0;
    int         host_features    = 0;
    int         embed_mode       = 0;
    int         nano_bench       = 0;
    int         json_output      = 0;
    int         json_mode        = 0;
    int         use_sandbox      = 0;
    int         use_zeroize      = 0;
    int         use_profile      = 0;
    int         use_spec_ngram   = 0;
    int         use_spec_tree    = 0;
    int         use_adaptive_kv  = 0;
    int         export_sha256    = 0;
    int         verify_pinned    = 0;
    int         has_lora_sha     = 0;
    uint8_t     lora_expected_sha[32];
    memset(lora_expected_sha, 0, sizeof(lora_expected_sha));

    asmie_load_options_t lopts   = asmie_load_default_options();
    asmie_ctx_params_t   cparams = asmie_ctx_default_params();
    asmie_gen_params_t   gparams = asmie_gen_default_params();
    asmie_sampler_ext_t  sext    = asmie_sampler_ext_default();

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
        } else if (strcmp(arg, "--host-features") == 0) {
            host_features = 1;
        } else if (strcmp(arg, "--embed") == 0) {
            embed_mode = 1;
        } else if (strcmp(arg, "--nano-bench") == 0) {
            nano_bench = 1;
        } else if (strcmp(arg, "--json") == 0) {
            json_output = 1;
        } else if (strcmp(arg, "--json-mode") == 0) {
            json_mode = 1;
        } else if (strcmp(arg, "--sandbox") == 0) {
            use_sandbox = 1;
        } else if (strcmp(arg, "--zeroize") == 0) {
            use_zeroize = 1;
            cparams.flags |= ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
        } else if (strcmp(arg, "--profile") == 0) {
            use_profile = 1;
            cparams.flags |= ASMIE_CTX_FLAG_PROFILE;
        } else if (strcmp(arg, "--spec-ngram") == 0) {
            use_spec_ngram = 1;
        } else if (strcmp(arg, "--spec-tree") == 0) {
            use_spec_tree = 1;
        } else if (strcmp(arg, "--repack") == 0) {
            cparams.flags |= ASMIE_CTX_FLAG_REPACK_WEIGHTS;
        } else if (strcmp(arg, "--adaptive-kv") == 0) {
            use_adaptive_kv = 1;
            cparams.kv_dtype = ASMIE_DTYPE_U8;
            cparams.flags |= (ASMIE_CTX_FLAG_TURBOQUANT_KV | ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT);
        } else if (strcmp(arg, "--fast-tok") == 0) {
            cparams.flags |= ASMIE_CTX_FLAG_FAST_TOKENIZER;
        } else if (strcmp(arg, "--fa2") == 0) {
            cparams.flags |= ASMIE_CTX_FLAG_FLASH_ATTN_V2;
        } else if (strcmp(arg, "--dola") == 0) {
            sext.flags |= ASMIE_SAMPLER_EXT_FLAG_DOLA;
        } else if (strcmp(arg, "--export-sha256") == 0) {
            export_sha256 = 1;
        } else if (strcmp(arg, "--no-mmap") == 0) {
            lopts.use_mmap = 0U;
        } else if (strcmp(arg, "--stream") == 0) {
            lopts.stream_layers = 1U;
        } else if (strcmp(arg, "--no-fused") == 0) {
            cparams.enable_fused_ops = 0U;
        } else if (strcmp(arg, "-m") == 0 || strcmp(arg, "--model") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            model_path = val;
        } else if (strcmp(arg, "--draft-model") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            draft_model_path = val;
        } else if (strcmp(arg, "--config") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            lopts.config_json_path = val;
        } else if (strcmp(arg, "--tokenizer") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            lopts.tokenizer_path = val;
        } else if (strcmp(arg, "--export-asmie") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            export_path = val;
        } else if (strcmp(arg, "--verify-sha256") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            lopts.verify_sha256 = 1U;
            if (strcmp(val, "embedded") == 0) {
                memset(lopts.expected_sha256, 0, sizeof(lopts.expected_sha256));
                verify_pinned = 0;
            } else if (!parse_sha256_hex(val, lopts.expected_sha256)) {
                fprintf(stderr, "Error: --verify-sha256 requires a 64-character hex digest or 'embedded'\n");
                return 2;
            } else {
                verify_pinned = 1;
            }
        } else if (strcmp(arg, "--receipt") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            receipt_path = val;
        } else if (strcmp(arg, "--receipt-key") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            receipt_key_arg = val;
        } else if (strcmp(arg, "-p") == 0 || strcmp(arg, "--prompt") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            prompt = val;
        } else if (strcmp(arg, "-n") == 0 || strcmp(arg, "--max-tokens") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &gparams.max_new_tokens)) return 2;
        } else if (strcmp(arg, "--temp") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 1e6, 1, &gparams.sampler.temperature)) return 2;
        } else if (strcmp(arg, "--top-k") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &gparams.sampler.top_k)) return 2;
        } else if (strcmp(arg, "--top-p") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 0, 1.0, 1, &gparams.sampler.top_p)) return 2;
        } else if (strcmp(arg, "--min-p") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 1.0, 1, &gparams.sampler.min_p)) return 2;
        } else if (strcmp(arg, "--top-nsigma") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 100.0, 1, &sext.top_nsigma)) return 2;
            if (sext.top_nsigma > 0.0f) sext.flags |= ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA;
        } else if (strcmp(arg, "--dry-mult") == 0 || strcmp(arg, "--dry-multiplier") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 100.0, 1, &sext.dry_multiplier)) return 2;
            if (sext.dry_multiplier > 0.0f) sext.flags |= ASMIE_SAMPLER_EXT_FLAG_DRY;
        } else if (strcmp(arg, "--dry-base") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 1.0, 0, 100.0, 1, &sext.dry_base)) return 2;
        } else if (strcmp(arg, "--xtc-prob") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 1.0, 1, &sext.xtc_probability)) return 2;
            if (sext.xtc_probability > 0.0f) sext.flags |= ASMIE_SAMPLER_EXT_FLAG_XTC;
        } else if (strcmp(arg, "--xtc-thresh") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 0, 0.5, 1, &sext.xtc_threshold)) return 2;
        } else if (strcmp(arg, "--dynatemp") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 10.0, 1, &sext.dynatemp_range)) return 2;
            if (sext.dynatemp_range > 0.0f) sext.flags |= ASMIE_SAMPLER_EXT_FLAG_DYNATEMP;
        } else if (strcmp(arg, "--mirostat-tau") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 1, 64.0, 1, &sext.mirostat_tau)) return 2;
            if (sext.mirostat_tau > 0.0f) {
                sext.mirostat_mu = 2.0f * sext.mirostat_tau;
                sext.flags |= ASMIE_SAMPLER_EXT_FLAG_MIROSTAT_V2;
            }
        } else if (strcmp(arg, "--repeat-penalty") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_f32_arg(arg, val, 0.0, 0, 1e4, 1, &gparams.sampler.repeat_penalty)) return 2;
        } else if (strcmp(arg, "--seed") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u64_arg(arg, val, &gparams.sampler.seed)) return 2;
        } else if (strcmp(arg, "-t") == 0 || strcmp(arg, "--threads") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.n_threads)) return 2;
        } else if (strcmp(arg, "--isa") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            if (!parse_isa_flag(val, &cparams.isa_force_mask)) {
                fprintf(stderr, "Error: unknown --isa '%s'\n", val);
                return 2;
            }
        } else if (strcmp(arg, "--kv-dtype") == 0 || strcmp(arg, "--kv-type") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            if (!parse_kv_dtype(val, &cparams.kv_dtype, &cparams.flags)) {
                fprintf(stderr, "Error: unknown %s '%s'\n", arg, val);
                return 2;
            }
            if ((cparams.flags & ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT) != 0U) {
                use_adaptive_kv = 1;
            }
        } else if (strcmp(arg, "--lora") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            lora_path = val;
        } else if (strcmp(arg, "--lora-sha256") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            if (!parse_sha256_hex(val, lora_expected_sha)) {
                fprintf(stderr, "Error: --lora-sha256 requires a 64-character hex digest\n");
                return 2;
            }
            has_lora_sha = 1;
        } else if (strcmp(arg, "--prefix-save") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            prefix_save_path = val;
        } else if (strcmp(arg, "--prefix-load") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            prefix_load_path = val;
        } else if (strcmp(arg, "--sink-len") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.kv_sink_len)) return 2;
        } else if (strcmp(arg, "--ring-cap") == 0 || strcmp(arg, "--max-seq") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.max_seq_len)) return 2;
        } else if (strcmp(arg, "--speculative") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val)) return 2;
            if (!parse_spec_mode(val, &cparams.spec.mode)) {
                fprintf(stderr, "Error: unknown --speculative '%s'\n", val);
                return 2;
            }
        } else if (strcmp(arg, "--draft-k") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.spec.draft_k)) return 2;
        } else if (strcmp(arg, "--draft-layer") == 0) {
            if (!require_next_arg(argc, argv, &i, arg, &val) ||
                !parse_u32_arg(arg, val, &cparams.spec.draft_exit_layer)) return 2;
        } else {
            fprintf(stderr, "Error: unrecognized option '%s'\n", arg);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (gparams.max_new_tokens > ASMIE_CLI_MAX_TOKENS) {
        fprintf(stderr, "Error: --max-tokens (%u) exceeds limit (%u)\n",
                gparams.max_new_tokens, ASMIE_CLI_MAX_TOKENS);
        return 2;
    }
    if (cparams.n_threads > ASMIE_CLI_MAX_THREADS) {
        fprintf(stderr, "Error: --threads (%u) exceeds limit (%u)\n",
                cparams.n_threads, ASMIE_CLI_MAX_THREADS);
        return 2;
    }
    if (cparams.max_seq_len > ASMIE_CLI_MAX_SEQ) {
        fprintf(stderr, "Error: --ring-cap/--max-seq (%u) exceeds limit (%u)\n",
                cparams.max_seq_len, ASMIE_CLI_MAX_SEQ);
        return 2;
    }
    if (cparams.spec.draft_k > ASMIE_CLI_MAX_DRAFT_K) {
        fprintf(stderr, "Error: --draft-k (%u) exceeds limit (%u)\n",
                cparams.spec.draft_k, ASMIE_CLI_MAX_DRAFT_K);
        return 2;
    }
    size_t prompt_len = strlen(prompt);
    if (prompt_len > ASMIE_CLI_MAX_PROMPT_BYTES) {
        fprintf(stderr, "Error: --prompt length (%zu bytes) exceeds limit (%zu bytes)\n",
                prompt_len, ASMIE_CLI_MAX_PROMPT_BYTES);
        return 2;
    }
    if (cparams.kv_sink_len > 0U && cparams.max_seq_len > 0U &&
        cparams.kv_sink_len >= cparams.max_seq_len) {
        fprintf(stderr, "Error: --sink-len (%u) must be strictly less than --ring-cap (%u)\n",
                cparams.kv_sink_len, cparams.max_seq_len);
        return 2;
    }
    if (cparams.spec.mode == ASMIE_SPEC_DRAFT_MODEL && !draft_model_path) {
        fprintf(stderr, "Error: --speculative draft requires --draft-model <path>\n");
        return 2;
    }
    if (has_lora_sha && !lora_path) {
        fprintf(stderr, "Error: --lora-sha256 requires --lora <path>\n");
        return 2;
    }

    /* Fail-closed ISA validation BEFORE executing any assembly dispatch */
    asmie_cpu_info_t ci;
    asmie_cpu_get_info(&ci);
    asmie_kops_t checked_kops;
    if (!validate_and_init_isa(cparams.isa_force_mask, &checked_kops, json_output)) {
        return 1;
    }

    if (host_features) {
        if (json_output) {
            fputs("{\n  \"version\": ", stdout);
            json_write_escaped(stdout, ASMIE_VERSION_STRING);
            fputs(",\n", stdout);
            print_host_features_json_fields(stdout, &ci, &checked_kops, "  ");
            fputs("}\n", stdout);
        } else {
            print_host_features_text(&ci, &checked_kops);
        }
        return 0;
    }

    if (nano_bench) {
        return run_nano_bench(gparams.max_new_tokens, gparams.sampler.seed,
                              json_output, use_zeroize);
    }

    if (info_only && !model_path) {
        if (json_output) {
            print_info_json(&ci, &checked_kops, NULL, NULL, &cparams);
        } else {
            print_host_features_text(&ci, &checked_kops);
        }
        return 0;
    }

    if (!model_path) {
        fprintf(stderr, "Error: --model <path> is required (or pass --host-features / --nano-bench / --info / --help)\n");
        return 2;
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

    if (verify_pinned) {
        /* Guard against caller pinning an all-zero digest (which loader treats as embedded-only) */
        uint8_t actual_sha[32];
        st = asmie_io_sha256(&model.io, 0U, model.io.size, actual_sha);
        if (st != ASMIE_OK || !asmie_ct_memeq(actual_sha, lopts.expected_sha256, 32U)) {
            fprintf(stderr, "Error: SHA-256 verification failed for '%s'\n", model_path);
            asmie_model_free(&model);
            return 1;
        }
    }

    if (draft_model_path) {
        asmie_load_options_t dlopts = lopts;
        dlopts.verify_sha256 = 0U;
        memset(dlopts.expected_sha256, 0, sizeof(dlopts.expected_sha256));
        st = asmie_model_load_file(&draft_model, draft_model_path, &dlopts);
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
        if (json_output) {
            print_info_json(&ci, &checked_kops, model_path, &model, &cparams);
        } else {
            print_host_features_text(&ci, &checked_kops);
            print_model_info_text(&model, &cparams);
        }
        if (!export_path) {
            if (has_draft_model) asmie_model_free(&draft_model);
            asmie_model_free(&model);
            return 0;
        }
    }

    if (export_path) {
        uint32_t eflags = ASMIE_FILE_FLAG_XIP_READY | ASMIE_FILE_FLAG_HAS_CRC32;
        if (export_sha256) {
            eflags |= ASMIE_FILE_FLAG_HAS_SHA256;
        }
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

        char exp_hex[65];
        int  have_exp_sha = 0;
        if (export_sha256 || json_output) {
            asmie_io_t eio;
            memset(&eio, 0, sizeof(eio));
            if (asmie_io_open_file(&eio, export_path) == ASMIE_OK) {
                uint8_t edigest[32];
                if (asmie_io_sha256(&eio, 0U, eio.size, edigest) == ASMIE_OK) {
                    asmie_sha256_hex(edigest, exp_hex);
                    have_exp_sha = 1;
                }
                asmie_io_close(&eio);
            }
        }

        if (json_output) {
            fputs("{\n  \"version\": ", stdout);
            json_write_escaped(stdout, ASMIE_VERSION_STRING);
            fputs(",\n  \"exported\": ", stdout);
            json_write_escaped(stdout, export_path);
            fprintf(stdout, ",\n  \"has_crc32\": true,\n  \"has_sha256\": %s",
                    export_sha256 ? "true" : "false");
            if (have_exp_sha) {
                fprintf(stdout, ",\n  \"sha256\": \"%s\"\n}\n", exp_hex);
            } else {
                fputs("\n}\n", stdout);
            }
        } else if (have_exp_sha) {
            fprintf(stderr, "[asmie] Exported XIP-ready .asmie v1 model -> %s (sha256=%s)\n",
                    export_path, exp_hex);
        } else {
            fprintf(stderr, "[asmie] Exported XIP-ready .asmie v1 model -> %s\n", export_path);
        }

        if (has_draft_model) asmie_model_free(&draft_model);
        asmie_model_free(&model);
        return 0;
    }

    /* Load optional .asml LoRA adapter, prefix snapshot, and open output handles BEFORE sandbox */
    asmie_lora_t lora;
    int          has_lora       = 0;
    uint8_t     *prefix_in_buf  = NULL;
    size_t       prefix_in_len  = 0U;
    FILE        *prefix_save_fp = NULL;
    size_t       prefix_saved_bytes = 0U;
    char         model_sha_hex[65];
    FILE        *receipt_fp     = NULL;
    asmie_ctx_t *ctx            = NULL;
    asmie_grammar_cache_t *gcache = NULL;
    cli_stream_ctx_t sctx;
    char         key_buf[512];
    size_t       key_len        = 0U;
    int          exit_code      = 1;

    memset(&lora, 0, sizeof(lora));
    memset(&sctx, 0, sizeof(sctx));
    memset(key_buf, 0, sizeof(key_buf));
    model_sha_hex[0] = '\0';

    if (lora_path) {
        st = asmie_lora_load_file(&lora, lora_path, has_lora_sha ? lora_expected_sha : NULL);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to load LoRA '%s': %s (%d)\n",
                    lora_path, asmie_status_str(st), (int)st);
            goto cleanup;
        }
        has_lora = 1;
    }

    if (prefix_load_path) {
        prefix_in_buf = cli_read_file_all(prefix_load_path,
                                          (size_t)(512U * 1024U * 1024U),
                                          &prefix_in_len);
        if (!prefix_in_buf) {
            fprintf(stderr, "Error: failed to read prefix snapshot '%s'\n", prefix_load_path);
            goto cleanup;
        }
    }

    if (prefix_save_path) {
        prefix_save_fp = cli_open_secure_write(prefix_save_path);
        if (!prefix_save_fp) {
            fprintf(stderr, "Error: failed to open prefix save path '%s': %s\n",
                    prefix_save_path, strerror(errno));
            goto cleanup;
        }
    }

    if (receipt_path) {
        uint8_t m_digest[32];
        st = asmie_io_sha256(&model.io, 0U, model.io.size, m_digest);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to hash model for receipt: %s (%d)\n",
                    asmie_status_str(st), (int)st);
            goto cleanup;
        }
        asmie_sha256_hex(m_digest, model_sha_hex);

        receipt_fp = cli_open_secure_write(receipt_path);
        if (!receipt_fp) {
            fprintf(stderr, "Error: failed to open receipt path '%s': %s\n",
                    receipt_path, strerror(errno));
            goto cleanup;
        }
    }

    /* Resolve optional receipt HMAC key before sandbox lock */
    {
        const char *env_key = NULL;
        const char *raw_key = receipt_key_arg;
        if (!raw_key && receipt_path) {
            env_key = getenv("ASMIE_RECEIPT_KEY");
            if (env_key && env_key[0] != '\0') {
                raw_key = env_key;
            }
        }
        if (raw_key && raw_key[0] != '\0') {
            key_len = strlen(raw_key);
            if (key_len >= sizeof(key_buf)) {
                key_len = sizeof(key_buf) - 1U;
            }
            memcpy(key_buf, raw_key, key_len);
            key_buf[key_len] = '\0';
        }
    }

    /* Optional post-model-load irreversible OS process sandbox */
    asmie_sandbox_status_t sb_status;
    memset(&sb_status, 0, sizeof(sb_status));
    if (use_sandbox) {
        asmie_sandbox_cfg_t sb_cfg;
        memset(&sb_cfg, 0, sizeof(sb_cfg));
        sb_cfg.flags = ASMIE_SANDBOX_ALLOW_STDOUT;
        if (lopts.stream_layers || !lopts.use_mmap) {
            sb_cfg.flags |= ASMIE_SANDBOX_ALLOW_FS_READ;
            sb_cfg.readonly_path = model_path;
        }
        st = asmie_sandbox_lock(&sb_cfg, &sb_status);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: --sandbox failed: %s (%d)\n",
                    asmie_status_str(st), (int)st);
            goto cleanup;
        }
    }

    st = asmie_ctx_create(&ctx, &model, &cparams);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: failed to create inference context: %s (%d)\n",
                asmie_status_str(st), (int)st);
        goto cleanup;
    }

    if (use_adaptive_kv) {
        asmie_adaptive_kv_cfg_t akv = asmie_adaptive_kv_cfg_default();
        (void)asmie_ctx_set_adaptive_kv(ctx, &akv);
    }

    if (sext.flags != 0U) {
        st = asmie_ctx_set_sampler_ext(ctx, &sext);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to attach v0.5 extended sampler: %s (%d)\n",
                    asmie_status_str(st), (int)st);
            goto cleanup;
        }
    }

    if (has_lora) {
        st = asmie_ctx_attach_lora(ctx, &lora);
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to attach LoRA '%s': %s (%d)\n",
                    lora_path, asmie_status_str(st), (int)st);
            goto cleanup;
        }
    }

    if (prefix_in_buf) {
        st = asmie_ctx_prefix_restore(ctx, prefix_in_buf, prefix_in_len);
        if (use_zeroize) {
            asmie_secure_zero(prefix_in_buf, prefix_in_len);
        }
        free(prefix_in_buf);
        prefix_in_buf = NULL;
        prefix_in_len = 0U;
        if (st != ASMIE_OK) {
            fprintf(stderr, "Error: failed to restore prefix '%s': %s (%d)\n",
                    prefix_load_path, asmie_status_str(st), (int)st);
            goto cleanup;
        }
    }

    if (embed_mode) {
        exit_code = run_embed_mode(ctx, &model, model_path, prompt, prompt_len,
                                   json_output, use_zeroize);
        goto cleanup;
    }

    asmie_grammar_t grammar;
    if (json_mode) {
        (void)asmie_grammar_init_json(&grammar);
        gparams.sampler.grammar     = &grammar;
        gparams.sampler.grammar_tok = &model.tokenizer;
        if (model.tokenizer.vocab_size > 0U &&
            asmie_grammar_cache_create(&gcache, &model.tokenizer,
                                       ASMIE_GRAMMAR_JSON, NULL, 0U) == ASMIE_OK &&
            gcache != NULL) {
            (void)asmie_ctx_set_grammar_cache(ctx, gcache);
        }
    }

    g_cli_interrupted = 0;
    (void)signal(SIGINT, cli_on_sigint);

    sctx.t_start_ns      = asmie_time_ns();
    sctx.capture         = (json_output || receipt_path != NULL) ? 1 : 0;
    sctx.suppress_stdout = json_output ? 1 : 0;

    gparams.on_token = cli_on_token;
    gparams.user_ctx = &sctx;

    if (!json_output && prompt[0] != '\0') {
        fputs(prompt, stdout);
        fflush(stdout);
    }

    if (gparams.max_new_tokens == 0U && prefix_save_fp != NULL && prompt_len > 0U) {
        /* Warm-up prefix prefill mode (-n 0 --prefix-save <path>) */
        int32_t *pids  = NULL;
        size_t   npids = 0U;
        st = cli_tokenize_prompt(ctx, prompt, prompt_len, &pids, &npids);
        if (st == ASMIE_OK && npids > 0U) {
            if (npids > (size_t)UINT32_MAX) {
                st = ASMIE_ERR_OVERFLOW;
            } else {
                st = asmie_eval_batch(ctx, pids, (uint32_t)npids,
                                      (uint32_t)ctx->kv.total_seen, NULL);
            }
        }
        if (pids) {
            if (use_zeroize) {
                asmie_secure_zero(pids, (prompt_len + 2U) * sizeof(int32_t));
            }
            free(pids);
        }
    } else if (use_spec_tree) {
        int32_t *pids  = NULL;
        size_t   npids = 0U;
        st = cli_tokenize_prompt(ctx, prompt, prompt_len, &pids, &npids);
        if (st == ASMIE_OK) {
            asmie_spec_stats_t sstats;
            asmie_spec_tree_cfg_t tcfg = asmie_spec_tree_cfg_default();
            if (cparams.spec.draft_k > 0U) {
                tcfg.max_draft_nodes = cparams.spec.draft_k;
            }
            if (cparams.spec.draft_exit_layer > 0U) {
                tcfg.draft_exit_layer = cparams.spec.draft_exit_layer;
                tcfg.flags |= ASMIE_SPEC_TREE_FLAG_USE_LAYERSKIP;
            }
            st = asmie_generate_speculative_tree(
                ctx, pids, npids, gparams.max_new_tokens, &tcfg,
                &gparams.sampler, cli_on_token, &sctx, &sstats);
        }
        if (pids) {
            if (use_zeroize) {
                asmie_secure_zero(pids, (prompt_len + 2U) * sizeof(int32_t));
            }
            free(pids);
        }
    } else if (use_spec_ngram) {
        int32_t *pids  = NULL;
        size_t   npids = 0U;
        st = cli_tokenize_prompt(ctx, prompt, prompt_len, &pids, &npids);
        if (st == ASMIE_OK) {
            asmie_spec_stats_t sstats;
            uint32_t dk = (cparams.spec.draft_k > 0U) ? cparams.spec.draft_k : 4U;
            st = asmie_generate_speculative_ngram(
                ctx, pids, npids, gparams.max_new_tokens, 3U, dk,
                &gparams.sampler, cli_on_token, &sctx, &sstats);
        }
        if (pids) {
            if (use_zeroize) {
                asmie_secure_zero(pids, (prompt_len + 2U) * sizeof(int32_t));
            }
            free(pids);
        }
    } else {
        st = asmie_generate_text(ctx, prompt, prompt_len, &gparams);
    }

    uint64_t t_done_ns = asmie_time_ns();
    if (!json_output) {
        fputc('\n', stdout);
        fflush(stdout);
    }

    if (st != ASMIE_OK || sctx.oom) {
        fprintf(stderr, "Error: generation failed: %s (%d)\n",
                sctx.oom ? "OOM" : asmie_status_str(st),
                sctx.oom ? (int)ASMIE_ERR_OOM : (int)st);
        goto cleanup;
    }

    if (prefix_save_fp) {
        size_t psz = asmie_ctx_prefix_size(ctx);
        if (psz == 0U) {
            fprintf(stderr, "Error: failed to compute prefix snapshot size\n");
            goto cleanup;
        }
        uint8_t *pbuf = (uint8_t *)malloc(psz);
        if (!pbuf) {
            fprintf(stderr, "Error: out of memory allocating %zu B prefix snapshot\n", psz);
            goto cleanup;
        }
        size_t pwritten = 0U;
        st = asmie_ctx_prefix_save(ctx, pbuf, psz, &pwritten);
        int p_ok = (st == ASMIE_OK && pwritten > 0U &&
                    fwrite(pbuf, 1U, pwritten, prefix_save_fp) == pwritten &&
                    fflush(prefix_save_fp) == 0);
        if (use_zeroize) {
            asmie_secure_zero(pbuf, psz);
        }
        free(pbuf);
        if (fclose(prefix_save_fp) != 0) {
            p_ok = 0;
        }
        prefix_save_fp = NULL;
        if (!p_ok) {
            fprintf(stderr, "Error: failed to write prefix snapshot to '%s'\n", prefix_save_path);
            goto cleanup;
        }
        prefix_saved_bytes = pwritten;
    }

    asmie_op_profile_t prof;
    int have_profile = 0;
    if (use_profile) {
        if (asmie_ctx_get_profile(ctx, &prof) == ASMIE_OK) {
            have_profile = 1;
        }
    }

    int receipt_ok = 1;
    if (receipt_fp) {
        uint8_t p_digest[32];
        uint8_t o_digest[32];
        char    p_hex[65];
        char    o_hex[65];

        asmie_sha256(prompt, prompt_len, p_digest);
        asmie_sha256(sctx.out_buf ? sctx.out_buf : "", sctx.out_len, o_digest);
        asmie_sha256_hex(p_digest, p_hex);
        asmie_sha256_hex(o_digest, o_hex);

        receipt_ok = write_receipt_file(
            receipt_fp, ctx, model_sha_hex, p_hex, o_hex,
            sctx.count, gparams.sampler.seed, gparams.sampler.temperature,
            json_mode, sb_status.active_layers,
            (key_len > 0U) ? key_buf : NULL, key_len);
        if (fclose(receipt_fp) != 0) {
            receipt_ok = 0;
        }
        receipt_fp = NULL;
    }
    if (key_len > 0U) {
        asmie_secure_zero(key_buf, sizeof(key_buf));
        key_len = 0U;
    }
    if (!receipt_ok) {
        fprintf(stderr, "Error: failed to write receipt to '%s'\n", receipt_path);
        goto cleanup;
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

    if (json_output) {
        fputs("{\n  \"version\": ", stdout);
        json_write_escaped(stdout, ASMIE_VERSION_STRING);
        fputs(",\n  \"model\": ", stdout);
        json_write_escaped(stdout, model_path);
        fputs(",\n  \"backend\": ", stdout);
        json_write_escaped(stdout, ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99");
        fputs(",\n  \"kv_type\": ", stdout);
        json_write_escaped(stdout, kv_type_label(&cparams));
        fputs(",\n  \"prompt\": ", stdout);
        json_write_escaped_len(stdout, prompt, prompt_len);
        fputs(",\n  \"output\": ", stdout);
        json_write_escaped_len(stdout, sctx.out_buf ? sctx.out_buf : "", sctx.out_len);
        fprintf(stdout, ",\n  \"tokens_generated\": %u,\n", sctx.count);
        fprintf(stdout, "  \"prompt_tokens\": %llu,\n", (unsigned long long)ctx->perf.prompt_tokens);
        fprintf(stdout, "  \"eval_tokens\": %llu,\n", (unsigned long long)ctx->perf.eval_tokens);
        fprintf(stdout, "  \"ttft_ms\": %.3f,\n", ttft_ms);
        fprintf(stdout, "  \"prefill_tok_s\": %.2f,\n", pre_tps);
        fprintf(stdout, "  \"decode_tok_s\": %.2f,\n", dec_tps);
        fprintf(stdout, "  \"wall_s\": %.6f,\n", total_s);
        fprintf(stdout, "  \"peak_ram_bytes\": %llu,\n",
                (unsigned long long)ctx->perf.peak_ram_bytes);
        fprintf(stdout, "  \"json_mode\": %s,\n", json_mode ? "true" : "false");
        fprintf(stdout, "  \"zeroize\": %s,\n", use_zeroize ? "true" : "false");
        fputs("  \"sandbox_layers\": ", stdout);
        json_write_sandbox_layers(stdout, sb_status.active_layers);
        if (has_lora) {
            fputs(",\n  \"lora_attached\": true", stdout);
        }
        if (prefix_saved_bytes > 0U) {
            fprintf(stdout, ",\n  \"prefix_saved_bytes\": %llu",
                    (unsigned long long)prefix_saved_bytes);
        }
        if (ctx->perf.spec_drafted > 0U) {
            fprintf(stdout, ",\n  \"spec_drafted\": %llu,\n  \"spec_accepted\": %llu",
                    (unsigned long long)ctx->perf.spec_drafted,
                    (unsigned long long)ctx->perf.spec_accepted);
        }
        if (receipt_path) {
            fputs(",\n  \"receipt_path\": ", stdout);
            json_write_escaped(stdout, receipt_path);
        }
        if (have_profile) {
            fputs(",\n  \"profile\": ", stdout);
            json_write_profile_obj(stdout, &prof);
        }
        fputs("\n}\n", stdout);
        fflush(stdout);
    } else {
        fprintf(stderr,
                "\n[asmie] backend=%s | kv=%s | tokens=%u | ttft=%.2f ms | "
                "prefill=%.1f tok/s | decode=%.1f tok/s | wall=%.3f s | peak_ram=%.2f KB",
                ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
                kv_type_label(&cparams),
                sctx.count, ttft_ms, pre_tps, dec_tps, total_s,
                (double)ctx->perf.peak_ram_bytes / 1024.0);
        if (has_lora) {
            fprintf(stderr, " | lora=r%u", lora.rank);
        }
        if (prefix_saved_bytes > 0U) {
            fprintf(stderr, " | prefix_saved=%zu B", prefix_saved_bytes);
        }
        if (ctx->perf.spec_drafted > 0U) {
            double acc_pct = 100.0 * (double)ctx->perf.spec_accepted / (double)ctx->perf.spec_drafted;
            fprintf(stderr, " | spec=%llu/%llu (%.1f%%)",
                    (unsigned long long)ctx->perf.spec_accepted,
                    (unsigned long long)ctx->perf.spec_drafted,
                    acc_pct);
        }
        if (use_sandbox) {
            fprintf(stderr, " | sandbox=0x%x", sb_status.active_layers);
        }
        if (use_zeroize) {
            fputs(" | zeroized=1", stderr);
        }
        if (receipt_path) {
            fprintf(stderr, " | receipt=%s", receipt_path);
        }
        fputc('\n', stderr);
        if (have_profile) {
            print_profile_text(stderr, &prof);
        }
    }

    exit_code = 0;

cleanup:
    if (key_len > 0U) {
        asmie_secure_zero(key_buf, sizeof(key_buf));
    }
    if (prefix_in_buf) {
        if (use_zeroize) {
            asmie_secure_zero(prefix_in_buf, prefix_in_len);
        }
        free(prefix_in_buf);
    }
    if (prefix_save_fp) {
        fclose(prefix_save_fp);
    }
    if (receipt_fp) {
        fclose(receipt_fp);
    }
    if (sctx.out_buf) {
        if (use_zeroize) {
            asmie_secure_zero(sctx.out_buf, sctx.out_cap);
        }
        free(sctx.out_buf);
    }
    if (ctx) {
        (void)asmie_ctx_set_grammar_cache(ctx, NULL);
        asmie_ctx_detach_lora(ctx);
        asmie_ctx_destroy(ctx);
    }
    if (gcache) {
        asmie_grammar_cache_destroy(gcache);
    }
    if (has_lora) {
        asmie_lora_free(&lora);
    }
    if (has_draft_model) {
        asmie_model_free(&draft_model);
    }
    asmie_model_free(&model);
    return exit_code;
}
