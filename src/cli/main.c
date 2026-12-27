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
#if ASMIE_OS_WINDOWS
#  include <fcntl.h>
#  include <io.h>
#  include <sys/stat.h>
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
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
        "  --json                        Emit strict machine-readable JSON on stdout\n"
        "\n"
        "Generation, Sampling & Constrained Decoding Options:\n"
        "  -p, --prompt <text>           Input prompt text (default: \"\")\n"
        "  -n, --max-tokens <N>          Maximum new tokens to generate (default: 64)\n"
        "  --temp <float>                Sampling temperature; 0 = greedy (default: 0.7)\n"
        "  --top-k <N>                   Top-K cutoff; 0 = disabled (default: 40)\n"
        "  --top-p <float>               Top-P nucleus threshold (default: 0.9)\n"
        "  --min-p <float>               Min-P threshold (default: 0.05)\n"
        "  --repeat-penalty <float>      Repetition penalty (default: 1.1)\n"
        "  --seed <u64>                  Deterministic PRNG seed (default: 42)\n"
        "  --json-mode                   Enforce strict zero-malloc RFC 8259 JSON grammar FSM\n"
        "\n"
        "Hardware, Security, Profiling & Receipt Options:\n"
        "  -t, --threads <N>             Worker thread count; 0 = auto (default: 0)\n"
        "  --isa <tier>                  Force ISA (fail-closed): auto|portable|sse2|avx2|avx512|neon|i8mm|sve2|armv7|rvv|wasm\n"
        "  --kv-type <type>              KV cache format: f32|f16|i8|q8_0|q4_0|turboquant (alias: --kv-dtype)\n"
        "  --sink-len <N>                StreamingLLM pinned attention-sink tokens (default: 0)\n"
        "  --ring-cap <N>                Total KV cache sequence capacity (default: model max)\n"
        "  --lora <path>                 Attach zero-malloc runtime .asml LoRA adapter\n"
        "  --lora-sha256 <hex>           Verify 64-hex SHA-256 digest of --lora adapter\n"
        "  --prefix-save <path>          Save Radix Prefix KV + recurrent state snapshot (ASPX)\n"
        "  --prefix-load <path>          Restore Radix Prefix KV + recurrent state snapshot (ASPX)\n"
        "  --spec-ngram                  Use training-free N-gram/suffix speculative decoding\n"
        "  --speculative <mode>          Speculative decoding: off|ngram|layerskip|draft (default: off)\n"
        "  --draft-model <path>          External draft model path (for --speculative draft)\n"
        "  --draft-k <N>                 Speculative draft tokens per step (default: 4)\n"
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
        "Exit codes: 0 = ok, 1 = runtime/verify/ISA/sandbox error, 2 = CLI usage error\n",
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
    if (strcmp(s, "turboquant") == 0 || strcmp(s, "tq3") == 0) {
        *dt_out = ASMIE_DTYPE_U8;
        if (flags_inout) *flags_inout |= ASMIE_CTX_FLAG_TURBOQUANT_KV;
        return 1;
    }
    if (flags_inout) *flags_inout &= ~ASMIE_CTX_FLAG_TURBOQUANT_KV;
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
 * 6. Main Entrypoint
 * ============================================================================ */

int main(int argc, char **argv) {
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
    int         export_sha256    = 0;
    int         verify_pinned    = 0;
    int         has_lora_sha     = 0;
    uint8_t     lora_expected_sha[32];
    memset(lora_expected_sha, 0, sizeof(lora_expected_sha));

    asmie_load_options_t lopts   = asmie_load_default_options();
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
        asmie_ctx_detach_lora(ctx);
        asmie_ctx_destroy(ctx);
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
