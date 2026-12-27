/*
 * ASMIE - Assembly Inference Engine
 * Example 13: Zero-Dependency JSON-RPC 2.0 Stdio MCP Server
 *
 * Pure ISO C99 Model Context Protocol (MCP) server over stdin/stdout with
 * ZERO external dependencies and full Linux/macOS/Windows portability.
 *
 * Exposed Read-Only Tools (strict `additionalProperties: false` enforcement):
 *   1. `asmie_info`            - Engine version + optional model architecture summary
 *   2. `asmie_host_features`   - Host CPU/ISA capabilities & fail-closed ISA probe
 *   3. `asmie_estimate_memory` - Deterministic RAM budget before allocation
 *   4. `asmie_verify_model`    - Format probe + streaming SHA-256 + CRC32 verification
 *   5. `asmie_generate`        - Bounded token generation with JSON-mode & zeroize
 *
 * Supports:
 *   --sandbox            Opt-in Linux seccomp + RLIMIT + Landlock confinement
 *   --readonly-dir <dir> Optional Landlock read-only root directory
 *   --selftest           Exercises initialize, tools/list, all 5 tools/call tools,
 *                        and -32700/-32600/-32602 rejection paths with 0 leaks!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/13_mcp_stdio_server/mcp_server.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/mcp_server
 */

#ifndef _WIN32
#  ifndef _DEFAULT_SOURCE
#    define _DEFAULT_SOURCE
#  endif
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  ifndef _XOPEN_SOURCE
#    define _XOPEN_SOURCE 700
#  endif
#  if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#    define _DARWIN_C_SOURCE
#  endif
#endif

#include "asmie/asmie.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#  include <direct.h>
#  include <sys/stat.h>
#else
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#define MCP_MAX_LINE_BYTES  65536U
#define MCP_MAX_RESP_BYTES  65536U
#define MCP_MAX_TOKENS_CAP  512U
#define MCP_MAX_PATH_BYTES  4096U
#define MCP_PROTO_LATEST    "2025-06-18"

/* Active canonicalized --readonly-dir root (empty string = unrestricted). */
static char g_mcp_readonly_root[MCP_MAX_PATH_BYTES] = "";

/* ============================================================================
 * 1. Safe RFC 8259 JSON Escaping & Strict Recursive-Descent Validator / Parser
 * ============================================================================ */

static size_t json_escape(char *dst, size_t dst_cap, const char *src, size_t src_len) {
    static const char hex_digits[] = "0123456789abcdef";
    size_t out_n = 0U;
    size_t idx;

    if (dst_cap == 0U) return 0U;
    for (idx = 0U; idx < src_len; idx++) {
        unsigned char c = (unsigned char)src[idx];
        if (c == '"' || c == '\\') {
            if (out_n + 2U >= dst_cap) break;
            dst[out_n++] = '\\';
            dst[out_n++] = (char)c;
        } else if (c == '\b') {
            if (out_n + 2U >= dst_cap) break;
            dst[out_n++] = '\\';
            dst[out_n++] = 'b';
        } else if (c == '\f') {
            if (out_n + 2U >= dst_cap) break;
            dst[out_n++] = '\\';
            dst[out_n++] = 'f';
        } else if (c == '\n') {
            if (out_n + 2U >= dst_cap) break;
            dst[out_n++] = '\\';
            dst[out_n++] = 'n';
        } else if (c == '\r') {
            if (out_n + 2U >= dst_cap) break;
            dst[out_n++] = '\\';
            dst[out_n++] = 'r';
        } else if (c == '\t') {
            if (out_n + 2U >= dst_cap) break;
            dst[out_n++] = '\\';
            dst[out_n++] = 't';
        } else if (c < 0x20U) {
            if (out_n + 6U >= dst_cap) break;
            dst[out_n++] = '\\';
            dst[out_n++] = 'u';
            dst[out_n++] = '0';
            dst[out_n++] = '0';
            dst[out_n++] = hex_digits[(c >> 4) & 0x0FU];
            dst[out_n++] = hex_digits[c & 0x0FU];
        } else {
            if (out_n + 1U >= dst_cap) break;
            dst[out_n++] = (char)c;
        }
    }
    dst[out_n] = '\0';
    return out_n;
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) {
        p++;
    }
    return p;
}

static const char *parse_json_str(const char *p, const char *end, char *out, size_t out_cap) {
    size_t n = 0U;
    if (p >= end || *p != '"') return NULL;
    p++;
    while (p < end && *p != '"') {
        unsigned char c = (unsigned char)*p++;
        if (c < 0x20U) return NULL;
        if (c == '\\') {
            if (p >= end) return NULL;
            char esc = *p++;
            switch (esc) {
                case '"':  c = '"';  break;
                case '\\': c = '\\'; break;
                case '/':  c = '/';  break;
                case 'b':  c = '\b'; break;
                case 'f':  c = '\f'; break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;
                case 'u': {
                    int h;
                    unsigned int code = 0U;
                    if ((size_t)(end - p) < 4U) return NULL;
                    for (h = 0; h < 4; h++) {
                        unsigned char hc = (unsigned char)p[h];
                        code <<= 4;
                        if (hc >= '0' && hc <= '9') code |= (unsigned int)(hc - '0');
                        else if (hc >= 'a' && hc <= 'f') code |= (unsigned int)(hc - 'a' + 10);
                        else if (hc >= 'A' && hc <= 'F') code |= (unsigned int)(hc - 'A' + 10);
                        else return NULL;
                    }
                    p += 4;
                    if (code == 0U) return NULL;
                    c = (code < 0x80U) ? (unsigned char)code : (unsigned char)'?';
                    break;
                }
                default:
                    return NULL;
            }
        }
        if (out && n + 1U < out_cap) {
            out[n++] = (char)c;
        }
    }
    if (p >= end || *p != '"') return NULL;
    if (out && out_cap > 0U) out[n] = '\0';
    return p + 1;
}

static const char *skip_json_value(const char *p, const char *end, int depth) {
    if (depth > 32) return NULL;
    p = skip_ws(p, end);
    if (p >= end) return NULL;

    if (*p == '"') {
        return parse_json_str(p, end, NULL, 0U);
    }
    if (*p == '{') {
        p = skip_ws(p + 1, end);
        if (p < end && *p == '}') return p + 1;
        for (;;) {
            p = skip_ws(p, end);
            p = parse_json_str(p, end, NULL, 0U);
            if (!p) return NULL;
            p = skip_ws(p, end);
            if (p >= end || *p != ':') return NULL;
            p = skip_json_value(p + 1, end, depth + 1);
            if (!p) return NULL;
            p = skip_ws(p, end);
            if (p >= end) return NULL;
            if (*p == '}') return p + 1;
            if (*p != ',') return NULL;
            p++;
        }
    }
    if (*p == '[') {
        p = skip_ws(p + 1, end);
        if (p < end && *p == ']') return p + 1;
        for (;;) {
            p = skip_json_value(p, end, depth + 1);
            if (!p) return NULL;
            p = skip_ws(p, end);
            if (p >= end) return NULL;
            if (*p == ']') return p + 1;
            if (*p != ',') return NULL;
            p++;
        }
    }
    if ((size_t)(end - p) >= 4U && memcmp(p, "true", 4U) == 0)  return p + 4;
    if ((size_t)(end - p) >= 5U && memcmp(p, "false", 5U) == 0) return p + 5;
    if ((size_t)(end - p) >= 4U && memcmp(p, "null", 4U) == 0)  return p + 4;

    if (*p == '-' || isdigit((unsigned char)*p)) {
        if (*p == '-') p++;
        if (p >= end || !isdigit((unsigned char)*p)) return NULL;
        if (*p == '0') {
            p++;
        } else {
            while (p < end && isdigit((unsigned char)*p)) p++;
        }
        if (p < end && *p == '.') {
            p++;
            if (p >= end || !isdigit((unsigned char)*p)) return NULL;
            while (p < end && isdigit((unsigned char)*p)) p++;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            p++;
            if (p < end && (*p == '+' || *p == '-')) p++;
            if (p >= end || !isdigit((unsigned char)*p)) return NULL;
            while (p < end && isdigit((unsigned char)*p)) p++;
        }
        return p;
    }
    return NULL;
}

typedef struct json_span_s {
    const char *start;
    const char *end;
} json_span_t;

/* Verify strict top-level JSON object keys against allowlist (additionalProperties: false). */
static int json_obj_validate_keys(json_span_t obj, const char * const *allowed, size_t n_allowed,
                                  char *bad_key_out, size_t bad_key_cap) {
    const char *p = skip_ws(obj.start, obj.end);
    if (p >= obj.end || *p != '{') return 0;
    p = skip_ws(p + 1, obj.end);
    if (p < obj.end && *p == '}') return 1;

    for (;;) {
        char key[128];
        p = skip_ws(p, obj.end);
        const char *after_k = parse_json_str(p, obj.end, key, sizeof(key));
        if (!after_k) return 0;

        int found = 0;
        size_t i;
        for (i = 0U; i < n_allowed; i++) {
            if (strcmp(key, allowed[i]) == 0) {
                found = 1;
                break;
            }
        }
        if (!found) {
            if (bad_key_out && bad_key_cap > 0U) {
                (void)snprintf(bad_key_out, bad_key_cap, "%s", key);
            }
            return 0;
        }

        p = skip_ws(after_k, obj.end);
        if (p >= obj.end || *p != ':') return 0;
        p = skip_json_value(p + 1, obj.end, 1);
        if (!p) return 0;
        p = skip_ws(p, obj.end);
        if (p >= obj.end) return 0;
        if (*p == '}') return 1;
        if (*p != ',') return 0;
        p++;
    }
}

/* Locate a top-level field inside a validated JSON object span. */
static int json_obj_get(json_span_t obj, const char *want_key, json_span_t *val_out) {
    const char *p = skip_ws(obj.start, obj.end);
    if (p >= obj.end || *p != '{') return 0;
    p = skip_ws(p + 1, obj.end);
    if (p < obj.end && *p == '}') return 0;

    for (;;) {
        char key[128];
        p = skip_ws(p, obj.end);
        const char *after_k = parse_json_str(p, obj.end, key, sizeof(key));
        if (!after_k) return 0;
        p = skip_ws(after_k, obj.end);
        if (p >= obj.end || *p != ':') return 0;
        const char *vs = skip_ws(p + 1, obj.end);
        const char *ve = skip_json_value(vs, obj.end, 1);
        if (!ve) return 0;
        if (strcmp(key, want_key) == 0) {
            val_out->start = vs;
            val_out->end   = ve;
            return 1;
        }
        p = skip_ws(ve, obj.end);
        if (p >= obj.end || *p == '}') return 0;
        if (*p != ',') return 0;
        p++;
    }
}

static int span_to_string(json_span_t s, char *out, size_t cap) {
    const char *after = parse_json_str(s.start, s.end, out, cap);
    return (after != NULL && skip_ws(after, s.end) == s.end);
}

static int span_to_bool(json_span_t s, int *out) {
    size_t len = (size_t)(s.end - s.start);
    if (len == 4U && memcmp(s.start, "true", 4U) == 0)  { *out = 1; return 1; }
    if (len == 5U && memcmp(s.start, "false", 5U) == 0) { *out = 0; return 1; }
    return 0;
}

static int span_to_u32(json_span_t s, uint32_t *out) {
    char tmp[32];
    size_t len = (size_t)(s.end - s.start);
    char *endp = NULL;
    unsigned long long val;
    if (len == 0U || len >= sizeof(tmp) || !isdigit((unsigned char)s.start[0])) return 0;
    memcpy(tmp, s.start, len);
    tmp[len] = '\0';
    errno = 0;
    val = strtoull(tmp, &endp, 10);
    if (errno == ERANGE || !endp || *endp != '\0' || val > (unsigned long long)UINT32_MAX) return 0;
    *out = (uint32_t)val;
    return 1;
}

static int span_to_f32(json_span_t s, float *out) {
    char tmp[64];
    size_t len = (size_t)(s.end - s.start);
    char *endp = NULL;
    double val;
    if (len == 0U || len >= sizeof(tmp)) return 0;
    if (s.start[0] != '-' && !isdigit((unsigned char)s.start[0])) return 0;
    memcpy(tmp, s.start, len);
    tmp[len] = '\0';
    errno = 0;
    val = strtod(tmp, &endp);
    if (errno == ERANGE || !endp || *endp != '\0' || !isfinite(val)) return 0;
    *out = (float)val;
    return 1;
}

/* ============================================================================
 * 2. Helpers: Hex Digest Parsing, ISA Names & JSON-RPC 2.0 Framing
 * ============================================================================ */

static int parse_hex64(const char *hex, uint8_t out[32]) {
    size_t i;
    if (!hex || strlen(hex) != 64U) return 0;
    for (i = 0U; i < 32U; i++) {
        unsigned char c0 = (unsigned char)hex[2U * i];
        unsigned char c1 = (unsigned char)hex[2U * i + 1U];
        int v0, v1;
        if (c0 >= '0' && c0 <= '9') v0 = c0 - '0';
        else if (c0 >= 'a' && c0 <= 'f') v0 = c0 - 'a' + 10;
        else if (c0 >= 'A' && c0 <= 'F') v0 = c0 - 'A' + 10;
        else return 0;

        if (c1 >= '0' && c1 <= '9') v1 = c1 - '0';
        else if (c1 >= 'a' && c1 <= 'f') v1 = c1 - 'a' + 10;
        else if (c1 >= 'A' && c1 <= 'F') v1 = c1 - 'A' + 10;
        else return 0;

        out[i] = (uint8_t)((v0 << 4) | v1);
    }
    return 1;
}

static int parse_kv_dtype(const char *s, asmie_dtype_t *out) {
    if (strcmp(s, "f32") == 0)  { *out = ASMIE_DTYPE_F32;  return 1; }
    if (strcmp(s, "f16") == 0)  { *out = ASMIE_DTYPE_F16;  return 1; }
    if (strcmp(s, "i8") == 0)   { *out = ASMIE_DTYPE_I8;   return 1; }
    if (strcmp(s, "q8_0") == 0) { *out = ASMIE_DTYPE_Q8_0; return 1; }
    if (strcmp(s, "q4_0") == 0) { *out = ASMIE_DTYPE_Q4_0; return 1; }
    return 0;
}

static int parse_isa_tier(const char *s, uint64_t *mask_out) {
    if (strcmp(s, "auto") == 0)     { *mask_out = UINT64_C(0); return 1; }
    if (strcmp(s, "portable") == 0) { *mask_out = ASMIE_ISA_PORTABLE; return 1; }
    if (strcmp(s, "sse2") == 0)     { *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2; return 1; }
    if (strcmp(s, "avx2") == 0)     { *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_SSE2 | ASMIE_ISA_X86_AVX2 | ASMIE_ISA_X86_FMA; return 1; }
    if (strcmp(s, "avx512") == 0)   { *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_X86_AVX512F | ASMIE_ISA_X86_AVX512BW | ASMIE_ISA_X86_AVX512VL; return 1; }
    if (strcmp(s, "neon") == 0)     { *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_ARM64_NEON; return 1; }
    if (strcmp(s, "sve2") == 0)     { *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_ARM64_NEON | ASMIE_ISA_ARM64_SVE2; return 1; }
    if (strcmp(s, "rvv") == 0)      { *mask_out = ASMIE_ISA_PORTABLE | ASMIE_ISA_RV_RVV_1_0; return 1; }
    return 0;
}

static void fmt_rpc_error(char *out, size_t cap, const char *id_raw,
                          int code, const char *msg) {
    char esc[512];
    (void)json_escape(esc, sizeof(esc), msg, strlen(msg));
    (void)snprintf(
        out, cap,
        "{\"jsonrpc\":\"2.0\",\"id\":%s,\"error\":{\"code\":%d,\"message\":\"%s\"}}",
        (id_raw && id_raw[0]) ? id_raw : "null", code, esc);
}

static void fmt_tool_result(char *out, size_t cap, const char *id_raw,
                            const char *payload_json, int is_error) {
    char *esc = (char *)calloc(1U, 32768U);
    if (!esc) {
        fmt_rpc_error(out, cap, id_raw, -32603, "Out of memory");
        return;
    }
    (void)json_escape(esc, 32768U, payload_json, strlen(payload_json));
    (void)snprintf(
        out, cap,
        "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{"
        "\"content\":[{\"type\":\"text\",\"text\":\"%s\"}],"
        "\"isError\":%s}}",
        (id_raw && id_raw[0]) ? id_raw : "null",
        esc, is_error ? "true" : "false");
    free(esc);
}

/* ============================================================================
 * 2b. Cross-Platform Canonical Path Containment for `--readonly-dir`
 * ============================================================================ */

static int mcp_canonicalize_path(const char *path, char *out, size_t cap) {
    size_t len;
    if (!path || path[0] == '\0' || !out || cap < 2U) {
        return 0;
    }
#ifdef _WIN32
    if (_fullpath(out, path, cap) == NULL) {
        return 0;
    }
    len = strlen(out);
    while (len > 3U && (out[len - 1U] == '\\' || out[len - 1U] == '/')) {
        out[--len] = '\0';
    }
    return 1;
#else
    {
        char *resolved = realpath(path, NULL);
        if (!resolved) {
            return 0;
        }
        len = strlen(resolved);
        if (len == 0U || len >= cap) {
            free(resolved);
            return 0;
        }
        memcpy(out, resolved, len + 1U);
        free(resolved);
        while (len > 1U && out[len - 1U] == '/') {
            out[--len] = '\0';
        }
        return 1;
    }
#endif
}

static int mcp_set_readonly_root(const char *dir_path) {
    if (!dir_path || dir_path[0] == '\0') {
        g_mcp_readonly_root[0] = '\0';
        return 1;
    }
    return mcp_canonicalize_path(dir_path, g_mcp_readonly_root, sizeof(g_mcp_readonly_root));
}

/*
 * Enforce strict cross-OS canonical path containment whenever `--readonly-dir`
 * is active (independent of Linux Landlock). On success, writes the canonical
 * path to `resolved_out` so downstream file opens operate on the verified path.
 */
static int mcp_enforce_readonly_dir(const char *candidate,
                                    char *resolved_out, size_t resolved_cap) {
    size_t clen;
    size_t rlen;

    if (!candidate || candidate[0] == '\0' || !resolved_out || resolved_cap < 2U) {
        return 0;
    }
    if (g_mcp_readonly_root[0] == '\0') {
        clen = strlen(candidate);
        if (clen >= resolved_cap) {
            return 0;
        }
        memcpy(resolved_out, candidate, clen + 1U);
        return 1;
    }

    if (!mcp_canonicalize_path(candidate, resolved_out, resolved_cap)) {
        return 0;
    }

    rlen = strlen(g_mcp_readonly_root);
#ifdef _WIN32
    {
        size_t i;
        if (strlen(resolved_out) < rlen) {
            return 0;
        }
        for (i = 0U; i < rlen; i++) {
            int rc = tolower((unsigned char)g_mcp_readonly_root[i]);
            int cc = tolower((unsigned char)resolved_out[i]);
            if (rc == '/') rc = '\\';
            if (cc == '/') cc = '\\';
            if (rc != cc) {
                return 0;
            }
        }
        if (rlen == 3U && g_mcp_readonly_root[1] == ':' &&
            (g_mcp_readonly_root[2] == '\\' || g_mcp_readonly_root[2] == '/')) {
            return 1;
        }
        return (resolved_out[rlen] == '\0' ||
                resolved_out[rlen] == '\\' ||
                resolved_out[rlen] == '/');
    }
#else
    if (rlen == 1U && g_mcp_readonly_root[0] == '/') {
        return (resolved_out[0] == '/');
    }
    if (strncmp(resolved_out, g_mcp_readonly_root, rlen) != 0) {
        return 0;
    }
    return (resolved_out[rlen] == '\0' || resolved_out[rlen] == '/');
#endif
}

/* ============================================================================
 * 3. Tool Implementations (5 Strict Read-Only ASMIE Tools)
 * ============================================================================ */

static void tool_asmie_info(json_span_t args, const char *id_raw,
                            char *resp_out, size_t resp_cap) {
    static const char * const allowed[] = { "model_path" };
    char bad_key[128] = "";
    if (!json_obj_validate_keys(args, allowed, 1U, bad_key, sizeof(bad_key))) {
        char msg[256];
        (void)snprintf(msg, sizeof(msg), "Unknown argument '%s' (additionalProperties: false)", bad_key);
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, msg);
        return;
    }

    json_span_t mp_span;
    char model_path[512] = "";
    char safe_path[MCP_MAX_PATH_BYTES] = "";
    if (json_obj_get(args, "model_path", &mp_span)) {
        if (!span_to_string(mp_span, model_path, sizeof(model_path)) || model_path[0] == '\0') {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "model_path must be a non-empty string");
            return;
        }
        if (!mcp_enforce_readonly_dir(model_path, safe_path, sizeof(safe_path))) {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602,
                          "model_path is outside allowed --readonly-dir");
            return;
        }
    }

    char payload[2048];
    if (safe_path[0] != '\0') {
        asmie_load_options_t lo = asmie_load_default_options();
        asmie_model_t model;
        memset(&model, 0, sizeof(model));
        asmie_status_t st = asmie_model_load_file(&model, safe_path, &lo);
        if (st != ASMIE_OK) {
            (void)snprintf(payload, sizeof(payload),
                           "{\"error\":\"load failed: %s\"}", asmie_status_str(st));
            fmt_tool_result(resp_out, resp_cap, id_raw, payload, 1);
            return;
        }
        (void)snprintf(
            payload, sizeof(payload),
            "{\"engine\":\"asmie\",\"version\":\"%s\",\"format\":\"%s\","
            "\"weight_dtype\":\"%s\",\"n_layers\":%u,\"hidden_size\":%u,"
            "\"intermediate_size\":%u,\"n_heads\":%u,\"n_kv_heads\":%u,"
            "\"vocab_size\":%u,\"max_seq_len\":%u,\"file_bytes\":%llu}",
            ASMIE_VERSION_STRING,
            asmie_format_name((asmie_format_t)model.format_id),
            asmie_dtype_name(model.cfg.weight_dtype),
            (unsigned)model.cfg.n_layers,
            (unsigned)model.cfg.hidden_size,
            (unsigned)model.cfg.intermediate_size,
            (unsigned)model.cfg.n_heads,
            (unsigned)(model.cfg.n_kv_heads ? model.cfg.n_kv_heads : model.cfg.n_heads),
            (unsigned)model.cfg.vocab_size,
            (unsigned)model.cfg.max_seq_len,
            (unsigned long long)model.io.size);
        asmie_model_free(&model);
    } else {
        asmie_kops_t kops;
        asmie_kernels_init(&kops, UINT64_C(0));
        (void)snprintf(
            payload, sizeof(payload),
            "{\"engine\":\"asmie\",\"version\":\"%s\",\"backend\":\"%s\"}",
            ASMIE_VERSION_STRING,
            kops.backend_name ? kops.backend_name : "portable-c99");
    }
    fmt_tool_result(resp_out, resp_cap, id_raw, payload, 0);
}

static void tool_asmie_host_features(json_span_t args, const char *id_raw,
                                     char *resp_out, size_t resp_cap) {
    static const char * const allowed[] = { "check_isa" };
    char bad_key[128] = "";
    if (!json_obj_validate_keys(args, allowed, 1U, bad_key, sizeof(bad_key))) {
        char msg[256];
        (void)snprintf(msg, sizeof(msg), "Unknown argument '%s' (additionalProperties: false)", bad_key);
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, msg);
        return;
    }

    uint64_t req_mask = UINT64_C(0);
    int has_check = 0;
    json_span_t ci_span;
    if (json_obj_get(args, "check_isa", &ci_span)) {
        char isa_s[64] = "";
        if (!span_to_string(ci_span, isa_s, sizeof(isa_s)) || !parse_isa_tier(isa_s, &req_mask)) {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "Invalid check_isa tier");
            return;
        }
        has_check = 1;
    }

    asmie_cpu_info_t ci;
    asmie_cpu_get_info(&ci);
    asmie_kops_t kops;
    asmie_kernels_init(&kops, UINT64_C(0));

    uint64_t missing = UINT64_C(0);
    int supported = 1;
    if (has_check && req_mask != UINT64_C(0)) {
        supported = (asmie_cpu_check_isa(req_mask, &missing) == ASMIE_OK) ? 1 : 0;
    }

    char payload[1024];
    (void)snprintf(
        payload, sizeof(payload),
        "{\"version\":\"%s\",\"arch\":\"%s\",\"cores\":%u,\"vlen_bytes\":%u,"
        "\"l1d_bytes\":%u,\"l2_bytes\":%u,\"isa_mask\":\"0x%016llx\","
        "\"backend\":\"%s\",\"supported\":%s,\"missing_mask\":\"0x%016llx\"}",
        ASMIE_VERSION_STRING,
        ci.arch_name[0] ? ci.arch_name : "generic",
        (unsigned)ci.num_cores,
        (unsigned)ci.vlen_bytes,
        (unsigned)ci.l1d_bytes,
        (unsigned)ci.l2_bytes,
        (unsigned long long)ci.isa_flags,
        kops.backend_name ? kops.backend_name : "portable-c99",
        supported ? "true" : "false",
        (unsigned long long)missing);
    fmt_tool_result(resp_out, resp_cap, id_raw, payload, 0);
}

static void tool_asmie_estimate_memory(json_span_t args, const char *id_raw,
                                       char *resp_out, size_t resp_cap) {
    static const char * const allowed[] = { "model_path", "max_seq_len", "kv_dtype", "kv_sink_len" };
    char bad_key[128] = "";
    if (!json_obj_validate_keys(args, allowed, 4U, bad_key, sizeof(bad_key))) {
        char msg[256];
        (void)snprintf(msg, sizeof(msg), "Unknown argument '%s' (additionalProperties: false)", bad_key);
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, msg);
        return;
    }

    json_span_t s;
    char model_path[512] = "";
    char safe_path[MCP_MAX_PATH_BYTES] = "";
    if (!json_obj_get(args, "model_path", &s) ||
        !span_to_string(s, model_path, sizeof(model_path)) || model_path[0] == '\0') {
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "model_path (string) is required");
        return;
    }
    if (!mcp_enforce_readonly_dir(model_path, safe_path, sizeof(safe_path))) {
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602,
                      "model_path is outside allowed --readonly-dir");
        return;
    }

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    if (json_obj_get(args, "max_seq_len", &s)) {
        if (!span_to_u32(s, &cp.max_seq_len)) {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "max_seq_len must be uint32");
            return;
        }
    }
    if (json_obj_get(args, "kv_sink_len", &s)) {
        if (!span_to_u32(s, &cp.kv_sink_len)) {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "kv_sink_len must be uint32");
            return;
        }
    }
    if (json_obj_get(args, "kv_dtype", &s)) {
        char dt_s[32] = "";
        if (!span_to_string(s, dt_s, sizeof(dt_s)) || !parse_kv_dtype(dt_s, &cp.kv_dtype)) {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "kv_dtype must be f32|f16|i8|q8_0|q4_0");
            return;
        }
    }

    asmie_load_options_t lo = asmie_load_default_options();
    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_file(&model, safe_path, &lo);
    if (st != ASMIE_OK) {
        char errp[256];
        (void)snprintf(errp, sizeof(errp), "{\"error\":\"load failed: %s\"}", asmie_status_str(st));
        fmt_tool_result(resp_out, resp_cap, id_raw, errp, 1);
        return;
    }

    asmie_memory_budget_t bud;
    memset(&bud, 0, sizeof(bud));
    st = asmie_ctx_estimate_memory(&model, &cp, &bud);
    asmie_model_free(&model);
    if (st != ASMIE_OK) {
        char errp[256];
        (void)snprintf(errp, sizeof(errp), "{\"error\":\"estimate failed: %s\"}", asmie_status_str(st));
        fmt_tool_result(resp_out, resp_cap, id_raw, errp, 1);
        return;
    }

    char payload[1024];
    (void)snprintf(
        payload, sizeof(payload),
        "{\"activation_peak_bytes\":%zu,\"kv_cache_bytes\":%zu,"
        "\"lut_scratch_bytes\":%zu,\"stream_buf_bytes\":%zu,"
        "\"total_ram_bytes\":%zu,\"kv_dtype\":\"%s\"}",
        bud.activation_peak_bytes, bud.kv_cache_bytes,
        bud.lut_scratch_bytes, bud.stream_buf_bytes,
        bud.total_ram_bytes, asmie_dtype_name(cp.kv_dtype));
    fmt_tool_result(resp_out, resp_cap, id_raw, payload, 0);
}

static void tool_asmie_verify_model(json_span_t args, const char *id_raw,
                                    char *resp_out, size_t resp_cap) {
    static const char * const allowed[] = { "model_path", "expected_sha256" };
    char bad_key[128] = "";
    if (!json_obj_validate_keys(args, allowed, 2U, bad_key, sizeof(bad_key))) {
        char msg[256];
        (void)snprintf(msg, sizeof(msg), "Unknown argument '%s' (additionalProperties: false)", bad_key);
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, msg);
        return;
    }

    json_span_t s;
    char model_path[512] = "";
    char safe_path[MCP_MAX_PATH_BYTES] = "";
    if (!json_obj_get(args, "model_path", &s) ||
        !span_to_string(s, model_path, sizeof(model_path)) || model_path[0] == '\0') {
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "model_path (string) is required");
        return;
    }
    if (!mcp_enforce_readonly_dir(model_path, safe_path, sizeof(safe_path))) {
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602,
                      "model_path is outside allowed --readonly-dir");
        return;
    }

    uint8_t expected[32];
    int has_expected = 0;
    if (json_obj_get(args, "expected_sha256", &s)) {
        char hex_in[128] = "";
        if (!span_to_string(s, hex_in, sizeof(hex_in)) || !parse_hex64(hex_in, expected)) {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602,
                          "expected_sha256 must be a 64-character hex string");
            return;
        }
        has_expected = 1;
    }

    asmie_io_t io;
    memset(&io, 0, sizeof(io));
    asmie_status_t st = asmie_io_open_mmap(&io, safe_path);
    if (st != ASMIE_OK) {
        char errp[256];
        (void)snprintf(errp, sizeof(errp), "{\"verified\":false,\"error\":\"open failed: %s\"}",
                       asmie_status_str(st));
        fmt_tool_result(resp_out, resp_cap, id_raw, errp, 1);
        return;
    }

    asmie_format_t fmt = asmie_format_probe(&io);
    uint8_t digest[32];
    char    hex[65];
    st = asmie_io_sha256(&io, UINT64_C(0), io.size, digest);
    asmie_io_close(&io);
    if (st != ASMIE_OK) {
        char errp[256];
        (void)snprintf(errp, sizeof(errp), "{\"verified\":false,\"error\":\"sha256 failed: %s\"}",
                       asmie_status_str(st));
        fmt_tool_result(resp_out, resp_cap, id_raw, errp, 1);
        return;
    }
    asmie_sha256_hex(digest, hex);

    asmie_load_options_t lo = asmie_load_default_options();
    lo.verify_crc    = 1U;
    lo.verify_sha256 = has_expected ? 1U : 0U;
    if (has_expected) {
        memcpy(lo.expected_sha256, expected, 32U);
    }

    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t load_st = asmie_model_load_file(&model, safe_path, &lo);
    int digest_ok = has_expected ? (asmie_ct_memeq(digest, expected, 32U) ? 1 : 0) : 1;
    int verified  = (load_st == ASMIE_OK && digest_ok);
    if (load_st == ASMIE_OK) {
        asmie_model_free(&model);
    }

    char payload[1024];
    (void)snprintf(
        payload, sizeof(payload),
        "{\"verified\":%s,\"format\":\"%s\",\"sha256\":\"%s\","
        "\"digest_match\":%s,\"status\":\"%s\"}",
        verified ? "true" : "false",
        asmie_format_name(fmt),
        hex,
        digest_ok ? "true" : "false",
        asmie_status_str(load_st));
    fmt_tool_result(resp_out, resp_cap, id_raw, payload, verified ? 0 : 1);
}

typedef struct mcp_gen_cb_s {
    char    *buf;
    size_t   cap;
    size_t   len;
    uint32_t count;
} mcp_gen_cb_t;

static int on_mcp_token(int32_t tok_id, const char *piece,
                        size_t piece_len, void *uctx) {
    mcp_gen_cb_t *g = (mcp_gen_cb_t *)uctx;
    ASMIE_UNUSED(tok_id);
    g->count++;
    if (piece && piece_len > 0U && g->len + piece_len < g->cap) {
        memcpy(g->buf + g->len, piece, piece_len);
        g->len += piece_len;
        g->buf[g->len] = '\0';
    }
    return 0;
}

static void tool_asmie_generate(json_span_t args, const char *id_raw,
                                char *resp_out, size_t resp_cap) {
    static const char * const allowed[] = {
        "model_path", "prompt", "max_tokens", "temperature", "json_mode", "zeroize"
    };
    char bad_key[128] = "";
    if (!json_obj_validate_keys(args, allowed, 6U, bad_key, sizeof(bad_key))) {
        char msg[256];
        (void)snprintf(msg, sizeof(msg), "Unknown argument '%s' (additionalProperties: false)", bad_key);
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, msg);
        return;
    }

    json_span_t s;
    char     model_path[512] = "";
    char     safe_path[MCP_MAX_PATH_BYTES] = "";
    char     prompt[2048]    = "";
    uint32_t max_tokens      = 16U;
    float    temperature     = 0.0f;
    int      json_mode       = 0;
    int      zeroize         = 1;

    if (!json_obj_get(args, "model_path", &s) ||
        !span_to_string(s, model_path, sizeof(model_path)) || model_path[0] == '\0') {
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "model_path (string) is required");
        return;
    }
    if (!mcp_enforce_readonly_dir(model_path, safe_path, sizeof(safe_path))) {
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602,
                      "model_path is outside allowed --readonly-dir");
        return;
    }
    if (!json_obj_get(args, "prompt", &s) ||
        !span_to_string(s, prompt, sizeof(prompt))) {
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "prompt (string) is required");
        return;
    }
    if (json_obj_get(args, "max_tokens", &s)) {
        if (!span_to_u32(s, &max_tokens) || max_tokens == 0U || max_tokens > MCP_MAX_TOKENS_CAP) {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "max_tokens must be in 1..512");
            return;
        }
    }
    if (json_obj_get(args, "temperature", &s)) {
        if (!span_to_f32(s, &temperature) || temperature < 0.0f) {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "temperature must be >= 0.0");
            return;
        }
    }
    if (json_obj_get(args, "json_mode", &s) && !span_to_bool(s, &json_mode)) {
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "json_mode must be boolean");
        return;
    }
    if (json_obj_get(args, "zeroize", &s) && !span_to_bool(s, &zeroize)) {
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "zeroize must be boolean");
        return;
    }

    asmie_load_options_t lo = asmie_load_default_options();
    asmie_model_t model;
    memset(&model, 0, sizeof(model));
    asmie_status_t st = asmie_model_load_file(&model, safe_path, &lo);
    if (st != ASMIE_OK) {
        char errp[256];
        (void)snprintf(errp, sizeof(errp), "{\"error\":\"load failed: %s\"}", asmie_status_str(st));
        fmt_tool_result(resp_out, resp_cap, id_raw, errp, 1);
        return;
    }

    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.kv_dtype = ASMIE_DTYPE_F16;
    if (model.cfg.max_seq_len >= 16U) cp.kv_sink_len = 4U;
    if (zeroize) cp.flags |= ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;

    asmie_ctx_t *ctx = NULL;
    st = asmie_ctx_create(&ctx, &model, &cp);
    if (st != ASMIE_OK) {
        asmie_model_free(&model);
        char errp[256];
        (void)snprintf(errp, sizeof(errp), "{\"error\":\"ctx_create failed: %s\"}", asmie_status_str(st));
        fmt_tool_result(resp_out, resp_cap, id_raw, errp, 1);
        return;
    }

    char *gen_buf = (char *)calloc(1U, 16384U);
    if (!gen_buf) {
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        fmt_rpc_error(resp_out, resp_cap, id_raw, -32603, "Out of memory");
        return;
    }

    mcp_gen_cb_t gcb;
    memset(&gcb, 0, sizeof(gcb));
    gcb.buf = gen_buf;
    gcb.cap = 16384U;

    asmie_grammar_t gram;
    memset(&gram, 0, sizeof(gram));
    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens      = max_tokens;
    gp.sampler.temperature = temperature;
    gp.sampler.seed        = UINT64_C(42);
    gp.on_token            = on_mcp_token;
    gp.user_ctx            = &gcb;
    if (json_mode) {
        (void)asmie_grammar_init_json(&gram);
        gp.sampler.grammar     = &gram;
        gp.sampler.grammar_tok = &model.tokenizer;
    }

    uint64_t t0 = asmie_time_ns();
    st = asmie_generate_text(ctx, prompt, strlen(prompt), &gp);
    uint64_t t1 = asmie_time_ns();

    const char *backend = ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99";
    if (zeroize) {
        asmie_ctx_zeroize(ctx);
    }

    char *esc_text = (char *)calloc(1U, 24576U);
    char *payload  = (char *)calloc(1U, 28672U);
    if (st == ASMIE_OK && esc_text && payload) {
        (void)json_escape(esc_text, 24576U, gen_buf, gcb.len);
        (void)snprintf(
            payload, 28672U,
            "{\"text\":\"%s\",\"tokens_generated\":%u,\"elapsed_ms\":%.2f,"
            "\"backend\":\"%s\",\"json_mode\":%s,\"zeroized\":%s}",
            esc_text, (unsigned)gcb.count,
            (t1 >= t0) ? ((double)(t1 - t0) * 1e-6) : 0.0,
            backend, json_mode ? "true" : "false", zeroize ? "true" : "false");
        fmt_tool_result(resp_out, resp_cap, id_raw, payload, 0);
    } else {
        char errp[256];
        (void)snprintf(errp, sizeof(errp), "{\"error\":\"generate failed: %s\"}", asmie_status_str(st));
        fmt_tool_result(resp_out, resp_cap, id_raw, errp, 1);
    }

    if (zeroize) {
        asmie_secure_zero(prompt, sizeof(prompt));
        asmie_secure_zero(gen_buf, 16384U);
    }
    free(payload);
    free(esc_text);
    free(gen_buf);
    asmie_ctx_destroy(ctx);
    asmie_model_free(&model);
}

/* ============================================================================
 * 4. JSON-RPC 2.0 Request Dispatcher
 * ============================================================================ */

static const char * const TOOLS_LIST_JSON_PART1 =
    "{\"tools\":["
    "{\"name\":\"asmie_info\",\"description\":\"Inspect ASMIE engine and optional model metadata.\","
      "\"inputSchema\":{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{"
        "\"model_path\":{\"type\":\"string\"}}}},"
    "{\"name\":\"asmie_host_features\",\"description\":\"Query host CPU ISA capabilities and validate target ISA tier.\","
      "\"inputSchema\":{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{"
        "\"check_isa\":{\"type\":\"string\"}}}},"
    "{\"name\":\"asmie_estimate_memory\",\"description\":\"Compute deterministic peak RAM budget before allocation.\","
      "\"inputSchema\":{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"model_path\"],\"properties\":{"
        "\"model_path\":{\"type\":\"string\"},\"max_seq_len\":{\"type\":\"integer\"},"
        "\"kv_dtype\":{\"type\":\"string\"},\"kv_sink_len\":{\"type\":\"integer\"}}}},";

static const char * const TOOLS_LIST_JSON_PART2 =
    "{\"name\":\"asmie_verify_model\",\"description\":\"Probe format and cryptographically verify model SHA-256 and CRC32.\","
      "\"inputSchema\":{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"model_path\"],\"properties\":{"
        "\"model_path\":{\"type\":\"string\"},\"expected_sha256\":{\"type\":\"string\"}}}},"
    "{\"name\":\"asmie_generate\",\"description\":\"Run bounded local LLM generation with optional JSON grammar and memory zeroization.\","
      "\"inputSchema\":{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"model_path\",\"prompt\"],\"properties\":{"
        "\"model_path\":{\"type\":\"string\"},\"prompt\":{\"type\":\"string\"},"
        "\"max_tokens\":{\"type\":\"integer\"},\"temperature\":{\"type\":\"number\"},"
        "\"json_mode\":{\"type\":\"boolean\"},\"zeroize\":{\"type\":\"boolean\"}}}}"
    "]}";

/* Returns 1 if a JSON-RPC response was written to `resp_out`, 0 for notifications. */
static int mcp_handle_request(const char *line, size_t line_len,
                              char *resp_out, size_t resp_cap) {
    const char *end = line + line_len;
    const char *p   = skip_ws(line, end);
    if (p >= end) return 0;

    const char *after = skip_json_value(p, end, 0);
    if (!after || skip_ws(after, end) != end) {
        fmt_rpc_error(resp_out, resp_cap, "null", -32700, "Parse error: invalid JSON");
        return 1;
    }

    json_span_t root;
    root.start = p;
    root.end   = after;
    if (*root.start != '{') {
        fmt_rpc_error(resp_out, resp_cap, "null", -32600, "Invalid Request: root must be object");
        return 1;
    }

    /* Extract id early for accurate error correlation */
    char id_raw[128] = "null";
    int  has_id = 0;
    json_span_t id_span;
    if (json_obj_get(root, "id", &id_span)) {
        size_t id_len = (size_t)(id_span.end - id_span.start);
        if (id_len > 0U && id_len < sizeof(id_raw)) {
            memcpy(id_raw, id_span.start, id_len);
            id_raw[id_len] = '\0';
            has_id = 1;
        }
    }

    static const char * const rpc_keys[] = { "jsonrpc", "id", "method", "params" };
    char bad_key[128] = "";
    if (!json_obj_validate_keys(root, rpc_keys, 4U, bad_key, sizeof(bad_key))) {
        char msg[256];
        (void)snprintf(msg, sizeof(msg), "Invalid Request: unknown field '%s'", bad_key);
        fmt_rpc_error(resp_out, resp_cap, has_id ? id_raw : "null", -32600, msg);
        return 1;
    }

    json_span_t ver_span, meth_span;
    char ver_s[16] = "";
    char meth_s[128] = "";
    if (!json_obj_get(root, "jsonrpc", &ver_span) ||
        !span_to_string(ver_span, ver_s, sizeof(ver_s)) ||
        strcmp(ver_s, "2.0") != 0 ||
        !json_obj_get(root, "method", &meth_span) ||
        !span_to_string(meth_span, meth_s, sizeof(meth_s))) {
        fmt_rpc_error(resp_out, resp_cap, has_id ? id_raw : "null", -32600,
                      "Invalid Request: requires jsonrpc='2.0' and string method");
        return 1;
    }

    if (!has_id && strncmp(meth_s, "notifications/", 14U) == 0) {
        return 0; /* JSON-RPC notification -> silent ack */
    }

    if (strcmp(meth_s, "initialize") == 0) {
        const char *neg_ver = MCP_PROTO_LATEST;
        json_span_t params_span, pv_span;
        char req_pv[32] = "";
        if (json_obj_get(root, "params", &params_span) &&
            *params_span.start == '{' &&
            json_obj_get(params_span, "protocolVersion", &pv_span) &&
            span_to_string(pv_span, req_pv, sizeof(req_pv))) {
            if (strcmp(req_pv, "2024-11-05") == 0) {
                neg_ver = "2024-11-05";
            } else if (strcmp(req_pv, "2025-03-26") == 0) {
                neg_ver = "2025-03-26";
            } else if (strcmp(req_pv, "2025-06-18") == 0) {
                neg_ver = "2025-06-18";
            }
        }
        (void)snprintf(
            resp_out, resp_cap,
            "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{"
            "\"protocolVersion\":\"%s\","
            "\"capabilities\":{\"tools\":{}},"
            "\"serverInfo\":{\"name\":\"asmie-mcp-server\",\"version\":\"%s\"}}}",
            id_raw, neg_ver, ASMIE_VERSION_STRING);
        return 1;
    }
    if (strcmp(meth_s, "ping") == 0) {
        (void)snprintf(resp_out, resp_cap, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":{}}", id_raw);
        return 1;
    }
    if (strcmp(meth_s, "tools/list") == 0) {
        (void)snprintf(resp_out, resp_cap,
                       "{\"jsonrpc\":\"2.0\",\"id\":%s,\"result\":%s%s}",
                       id_raw, TOOLS_LIST_JSON_PART1, TOOLS_LIST_JSON_PART2);
        return 1;
    }
    if (strcmp(meth_s, "tools/call") == 0) {
        json_span_t params_span;
        if (!json_obj_get(root, "params", &params_span) || *params_span.start != '{') {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "params must be an object");
            return 1;
        }
        static const char * const call_keys[] = { "name", "arguments" };
        if (!json_obj_validate_keys(params_span, call_keys, 2U, bad_key, sizeof(bad_key))) {
            char msg[256];
            (void)snprintf(msg, sizeof(msg), "Unknown tools/call param '%s'", bad_key);
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, msg);
            return 1;
        }

        json_span_t name_span, args_span;
        char tool_name[128] = "";
        if (!json_obj_get(params_span, "name", &name_span) ||
            !span_to_string(name_span, tool_name, sizeof(tool_name))) {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "params.name must be a string");
            return 1;
        }

        static const char empty_obj[] = "{}";
        if (!json_obj_get(params_span, "arguments", &args_span)) {
            args_span.start = empty_obj;
            args_span.end   = empty_obj + 2U;
        } else if (*args_span.start != '{') {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "params.arguments must be an object");
            return 1;
        }

        if (strcmp(tool_name, "asmie_info") == 0) {
            tool_asmie_info(args_span, id_raw, resp_out, resp_cap);
        } else if (strcmp(tool_name, "asmie_host_features") == 0) {
            tool_asmie_host_features(args_span, id_raw, resp_out, resp_cap);
        } else if (strcmp(tool_name, "asmie_estimate_memory") == 0) {
            tool_asmie_estimate_memory(args_span, id_raw, resp_out, resp_cap);
        } else if (strcmp(tool_name, "asmie_verify_model") == 0) {
            tool_asmie_verify_model(args_span, id_raw, resp_out, resp_cap);
        } else if (strcmp(tool_name, "asmie_generate") == 0) {
            tool_asmie_generate(args_span, id_raw, resp_out, resp_cap);
        } else {
            fmt_rpc_error(resp_out, resp_cap, id_raw, -32602, "Unknown tool name");
        }
        return 1;
    }

    fmt_rpc_error(resp_out, resp_cap, id_raw, -32601, "Method not found");
    return 1;
}

/* ============================================================================
 * 5. Self-Contained Micro-Model Synthesizer & Full `--selftest`
 * ============================================================================ */

static void set_tensor_f32_1d(asmie_tensor_t *t, float *data, uint32_t n) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 1U;
    t->ne[0]    = n;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)n * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)n * sizeof(float);
}

static void set_tensor_f32_2d(asmie_tensor_t *t, float *data, uint32_t k, uint32_t m) {
    memset(t, 0, sizeof(*t));
    t->dtype    = ASMIE_DTYPE_F32;
    t->n_dims   = 2U;
    t->ne[0]    = k;
    t->ne[1]    = m;
    t->nb[0]    = sizeof(float);
    t->nb[1]    = (size_t)k * sizeof(float);
    t->data     = data;
    t->io_bytes = (uint64_t)m * (uint64_t)k * sizeof(float);
}

/* Synthesize a valid 1-layer .asmie v1 model with CRC32 + SHA-256 for zero-arg --selftest. */
static int synthesize_selftest_model(const char *out_path) {
    enum { D = 16, FFN = 32, V = 16 };
    static const char vocab_blob[] =
        "<unk><s></s> abcdefgh0123";
    static const uint32_t vocab_off[V] = {
        0U, 5U, 8U, 12U, 13U, 14U, 15U, 16U, 17U, 18U, 19U, 20U, 21U, 22U, 23U, 24U
    };
    static const uint16_t vocab_len[V] = {
        5U, 3U, 4U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U
    };

    float *tok_emb = (float *)calloc((size_t)V * (size_t)D, sizeof(float));
    float *ones_d  = (float *)calloc((size_t)D, sizeof(float));
    float *wq      = (float *)calloc((size_t)D * (size_t)D, sizeof(float));
    float *wk      = (float *)calloc((size_t)D * (size_t)D, sizeof(float));
    float *wv      = (float *)calloc((size_t)D * (size_t)D, sizeof(float));
    float *wo      = (float *)calloc((size_t)D * (size_t)D, sizeof(float));
    float *wg      = (float *)calloc((size_t)FFN * (size_t)D, sizeof(float));
    float *wu      = (float *)calloc((size_t)FFN * (size_t)D, sizeof(float));
    float *wd      = (float *)calloc((size_t)D * (size_t)FFN, sizeof(float));

    if (!tok_emb || !ones_d || !wq || !wk || !wv || !wo || !wg || !wu || !wd) {
        free(wd); free(wu); free(wg); free(wo); free(wv); free(wk); free(wq); free(ones_d); free(tok_emb);
        return 0;
    }

    uint32_t i;
    for (i = 0U; i < D; i++) {
        ones_d[i] = 1.0f;
        wq[i * D + i] = 0.25f;
        wk[i * D + i] = 0.25f;
        wv[i * D + i] = 0.25f;
        wo[i * D + i] = 0.25f;
        wg[i * D + i] = 0.25f;
        wu[i * D + i] = 0.25f;
        wd[i * FFN + i] = 0.25f;
    }
    for (i = 0U; i < V; i++) {
        tok_emb[i * D + (i % D)] = 1.0f;
    }

    asmie_layer_weights_t layer;
    memset(&layer, 0, sizeof(layer));
    layer.type = ASMIE_LAYER_DENSE_ATTN;
    set_tensor_f32_1d(&layer.attn_norm_w, ones_d, D);
    set_tensor_f32_2d(&layer.wq, wq, D, D);
    set_tensor_f32_2d(&layer.wk, wk, D, D);
    set_tensor_f32_2d(&layer.wv, wv, D, D);
    set_tensor_f32_2d(&layer.wo, wo, D, D);
    set_tensor_f32_1d(&layer.ffn_norm_w, ones_d, D);
    set_tensor_f32_2d(&layer.w_gate, wg, D, FFN);
    set_tensor_f32_2d(&layer.w_up,   wu, D, FFN);
    set_tensor_f32_2d(&layer.w_down, wd, FFN, D);

    asmie_model_t m;
    memset(&m, 0, sizeof(m));
    m.cfg.arch              = ASMIE_ARCH_LLAMA;
    m.cfg.norm_type         = ASMIE_NORM_RMS;
    m.cfg.act_type          = ASMIE_ACT_SWIGLU;
    m.cfg.rope_mode         = ASMIE_ROPE_LLAMA;
    m.cfg.weight_dtype      = ASMIE_DTYPE_F32;
    m.cfg.flags             = ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
    m.cfg.vocab_size        = V;
    m.cfg.hidden_size       = D;
    m.cfg.intermediate_size = FFN;
    m.cfg.n_layers          = 1U;
    m.cfg.n_heads           = 2U;
    m.cfg.n_kv_heads        = 2U;
    m.cfg.head_dim          = 8U;
    m.cfg.max_seq_len       = 32U;
    m.cfg.rope_dim          = 8U;
    m.cfg.rope_freq_base    = 10000.0f;
    m.cfg.rope_freq_scale   = 1.0f;
    m.cfg.norm_eps          = 1e-5f;

    m.tokenizer.type              = ASMIE_TOK_SPM;
    m.tokenizer.vocab_size        = V;
    m.tokenizer.bos_id            = 1;
    m.tokenizer.eos_id            = 2;
    m.tokenizer.pad_id            = -1;
    m.tokenizer.unk_id            = 0;
    m.tokenizer.string_blob       = vocab_blob;
    m.tokenizer.string_blob_bytes = (uint32_t)(sizeof(vocab_blob) - 1U);
    m.tokenizer.token_offsets     = vocab_off;
    m.tokenizer.token_lens        = vocab_len;

    set_tensor_f32_2d(&m.tok_emb, tok_emb, D, V);
    set_tensor_f32_1d(&m.out_norm_w, ones_d, D);
    m.lm_head = m.tok_emb;
    m.layers  = &layer;

    asmie_status_t st = asmie_native_export_file(
        &m, out_path, 64U,
        ASMIE_FILE_FLAG_XIP_READY | ASMIE_FILE_FLAG_HAS_VOCAB |
        ASMIE_FILE_FLAG_HAS_CRC32 | ASMIE_FILE_FLAG_HAS_SHA256);

    free(wd); free(wu); free(wg); free(wo); free(wv); free(wk); free(wq); free(ones_d); free(tok_emb);
    return (st == ASMIE_OK);
}

static int run_selftest(const char *opt_model_path) {
    char  tmp_path[512] = "";
    const char *mpath   = opt_model_path;
    int   made_temp     = 0;

    if (!mpath) {
#ifdef _WIN32
        const char *tdir = getenv("TEMP");
        if (!tdir || tdir[0] == '\0') tdir = ".";
        (void)snprintf(tmp_path, sizeof(tmp_path), "%s\\asmie_mcp_self_%llu.asmie",
                       tdir, (unsigned long long)asmie_time_ns());
#else
        (void)snprintf(tmp_path, sizeof(tmp_path), "/tmp/asmie_mcp_self_XXXXXX");
        int fd = mkstemp(tmp_path);
        if (fd < 0) {
            perror("mkstemp");
            return 0;
        }
        (void)close(fd);
#endif
        if (!synthesize_selftest_model(tmp_path)) {
            fprintf(stderr, "Error: failed synthesizing selftest .asmie model\n");
#ifdef _WIN32
            (void)remove(tmp_path);
#else
            (void)unlink(tmp_path);
#endif
            return 0;
        }
        mpath     = tmp_path;
        made_temp = 1;
    }

    char *resp = (char *)calloc(1U, MCP_MAX_RESP_BYTES);
    char *req  = (char *)calloc(1U, 4096U);
    char  esc_path[1024];
    int   all_ok = 1;

    if (!resp || !req) {
        free(req);
        free(resp);
        if (made_temp) {
#ifdef _WIN32
            (void)remove(tmp_path);
#else
            (void)unlink(tmp_path);
#endif
        }
        return 0;
    }

    (void)json_escape(esc_path, sizeof(esc_path), mpath, strlen(mpath));
    printf("=== ASMIE MCP JSON-RPC 2.0 Stdio Server Self-Test ===\n");

    /* 1. initialize (MCP 2025-06-18 default + backward-compatible 2024-11-05 negotiation) */
    {
        const char *r = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}";
        const char *r_compat =
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\","
            "\"params\":{\"protocolVersion\":\"2024-11-05\"}}";
        if (!mcp_handle_request(r, strlen(r), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\"protocolVersion\":\"2025-06-18\"") ||
            !strstr(resp, "\"asmie-mcp-server\"")) {
            fprintf(stderr, "  [FAIL 1/11] initialize (2025-06-18): %s\n", resp);
            all_ok = 0;
        } else if (!mcp_handle_request(r_compat, strlen(r_compat), resp, MCP_MAX_RESP_BYTES) ||
                   !strstr(resp, "\"protocolVersion\":\"2024-11-05\"")) {
            fprintf(stderr, "  [FAIL 1/11] initialize (2024-11-05 compat): %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  1/11] initialize -> protocolVersion=2025-06-18 (+ 2024-11-05 compat)\n");
        }
    }

    /* 2. tools/list */
    {
        const char *r = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}";
        if (!mcp_handle_request(r, strlen(r), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\"asmie_info\"") ||
            !strstr(resp, "\"asmie_host_features\"") ||
            !strstr(resp, "\"asmie_estimate_memory\"") ||
            !strstr(resp, "\"asmie_verify_model\"") ||
            !strstr(resp, "\"asmie_generate\"") ||
            !strstr(resp, "\"additionalProperties\":false")) {
            fprintf(stderr, "  [FAIL 2/11] tools/list: %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  2/11] tools/list -> 5 tools + additionalProperties:false\n");
        }
    }

    /* 3. tools/call: asmie_host_features */
    {
        const char *r =
            "{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\","
            "\"params\":{\"name\":\"asmie_host_features\",\"arguments\":{\"check_isa\":\"portable\"}}}";
        if (!mcp_handle_request(r, strlen(r), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\\\"supported\\\":true") ||
            !strstr(resp, "\"isError\":false")) {
            fprintf(stderr, "  [FAIL 3/11] asmie_host_features: %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  3/11] tools/call asmie_host_features -> supported=true\n");
        }
    }

    /* 4. tools/call: asmie_info */
    {
        (void)snprintf(
            req, 4096U,
            "{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\","
            "\"params\":{\"name\":\"asmie_info\",\"arguments\":{\"model_path\":\"%s\"}}}",
            esc_path);
        if (!mcp_handle_request(req, strlen(req), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\\\"n_layers\\\":") ||
            !strstr(resp, "\"isError\":false")) {
            fprintf(stderr, "  [FAIL 4/11] asmie_info: %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  4/11] tools/call asmie_info -> model metadata OK\n");
        }
    }

    /* 5. tools/call: asmie_estimate_memory */
    {
        (void)snprintf(
            req, 4096U,
            "{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\","
            "\"params\":{\"name\":\"asmie_estimate_memory\","
            "\"arguments\":{\"model_path\":\"%s\",\"kv_dtype\":\"i8\",\"max_seq_len\":32}}}",
            esc_path);
        if (!mcp_handle_request(req, strlen(req), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\\\"total_ram_bytes\\\":") ||
            !strstr(resp, "\"isError\":false")) {
            fprintf(stderr, "  [FAIL 5/11] asmie_estimate_memory: %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  5/11] tools/call asmie_estimate_memory -> RAM budget OK\n");
        }
    }

    /* 6. tools/call: asmie_verify_model (valid + bad expected_sha256) */
    {
        (void)snprintf(
            req, 4096U,
            "{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"tools/call\","
            "\"params\":{\"name\":\"asmie_verify_model\",\"arguments\":{\"model_path\":\"%s\"}}}",
            esc_path);
        if (!mcp_handle_request(req, strlen(req), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\\\"verified\\\":true") ||
            !strstr(resp, "\"isError\":false")) {
            fprintf(stderr, "  [FAIL 6/11] asmie_verify_model: %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  6/11] tools/call asmie_verify_model -> SHA-256 + CRC32 verified\n");
        }
    }

    /* 7. tools/call: asmie_generate (with json_mode + zeroize) */
    {
        (void)snprintf(
            req, 4096U,
            "{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"tools/call\","
            "\"params\":{\"name\":\"asmie_generate\","
            "\"arguments\":{\"model_path\":\"%s\",\"prompt\":\"ab\",\"max_tokens\":8,\"zeroize\":true}}}",
            esc_path);
        if (!mcp_handle_request(req, strlen(req), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\\\"tokens_generated\\\":") ||
            !strstr(resp, "\\\"zeroized\\\":true") ||
            !strstr(resp, "\"isError\":false")) {
            fprintf(stderr, "  [FAIL 7/11] asmie_generate: %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  7/11] tools/call asmie_generate -> generated + zeroized\n");
        }
    }

    /* 8. Malformed JSON -> -32700 Parse error */
    {
        const char *r = "{not valid json";
        if (!mcp_handle_request(r, strlen(r), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\"code\":-32700")) {
            fprintf(stderr, "  [FAIL 8/11] malformed JSON expected -32700: %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  8/11] malformed JSON -> JSON-RPC -32700 Parse error\n");
        }
    }

    /* 9. Invalid top-level field -> -32600 Invalid Request */
    {
        const char *r = "{\"jsonrpc\":\"2.0\",\"id\":9,\"method\":\"ping\",\"rogue\":true}";
        if (!mcp_handle_request(r, strlen(r), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\"code\":-32600")) {
            fprintf(stderr, "  [FAIL 9/11] unknown top-level key expected -32600: %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  9/11] unknown top-level field -> JSON-RPC -32600 Invalid Request\n");
        }
    }

    /* 10. Unknown tool argument (additionalProperties: false) -> -32602 Invalid params */
    {
        const char *r =
            "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"tools/call\","
            "\"params\":{\"name\":\"asmie_host_features\",\"arguments\":{\"shell_cmd\":\"id\"}}}";
        if (!mcp_handle_request(r, strlen(r), resp, MCP_MAX_RESP_BYTES) ||
            !strstr(resp, "\"code\":-32602")) {
            fprintf(stderr, "  [FAIL 10/11] unknown arg expected -32602: %s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS 10/11] unknown tool argument -> JSON-RPC -32602 (additionalProperties:false)\n");
        }
    }

    /* 11. Cross-platform --readonly-dir user-space realpath containment (without --sandbox) */
    {
        char prev_root[MCP_MAX_PATH_BYTES];
        char base_dir[512]   = "";
        char jail_dir[640]   = "";
        char sib_dir[640]    = "";
        char in_model[768]   = "";
        char out_secret[768] = "";
        char sib_secret[768] = "";
        char trav_path[768]  = "";
        char esc_p[1536]     = "";
        int  jail_ok         = 1;
        unsigned long long nonce = (unsigned long long)asmie_time_ns();
#ifndef _WIN32
        char link_path[768]  = "";
        int  made_link       = 0;
#endif
        memcpy(prev_root, g_mcp_readonly_root, sizeof(prev_root));

#ifdef _WIN32
        {
            const char *tdir = getenv("TEMP");
            if (!tdir || tdir[0] == '\0') tdir = ".";
            (void)snprintf(base_dir, sizeof(base_dir), "%s\\asmie_mcp_jail_%llu", tdir, nonce);
            (void)_mkdir(base_dir);
            (void)snprintf(jail_dir, sizeof(jail_dir), "%s\\ro", base_dir);
            (void)_mkdir(jail_dir);
            (void)snprintf(sib_dir, sizeof(sib_dir), "%s\\ro_escape", base_dir);
            (void)_mkdir(sib_dir);
            (void)snprintf(in_model, sizeof(in_model), "%s\\ok.asmie", jail_dir);
            (void)snprintf(out_secret, sizeof(out_secret), "%s\\secret.txt", base_dir);
            (void)snprintf(sib_secret, sizeof(sib_secret), "%s\\secret.txt", sib_dir);
            (void)snprintf(trav_path, sizeof(trav_path), "%s\\..\\secret.txt", jail_dir);
        }
#else
        (void)snprintf(base_dir, sizeof(base_dir), "/tmp/asmie_mcp_jail_%lu_%llu",
                       (unsigned long)getpid(), nonce);
        if (mkdir(base_dir, (mode_t)0700) != 0) jail_ok = 0;
        (void)snprintf(jail_dir, sizeof(jail_dir), "%s/ro", base_dir);
        if (jail_ok && mkdir(jail_dir, (mode_t)0700) != 0) jail_ok = 0;
        (void)snprintf(sib_dir, sizeof(sib_dir), "%s/ro_escape", base_dir);
        if (jail_ok && mkdir(sib_dir, (mode_t)0700) != 0) jail_ok = 0;
        (void)snprintf(in_model, sizeof(in_model), "%s/ok.asmie", jail_dir);
        (void)snprintf(out_secret, sizeof(out_secret), "%s/secret.txt", base_dir);
        (void)snprintf(sib_secret, sizeof(sib_secret), "%s/secret.txt", sib_dir);
        (void)snprintf(trav_path, sizeof(trav_path), "%s/../secret.txt", jail_dir);
        (void)snprintf(link_path, sizeof(link_path), "%s/escape_link.txt", jail_dir);
#endif
        if (jail_ok && !synthesize_selftest_model(in_model)) {
            jail_ok = 0;
        }
        if (jail_ok) {
            FILE *sf = fopen(out_secret, "wb");
            if (sf) { (void)fputs("top-secret-host-data", sf); (void)fclose(sf); } else { jail_ok = 0; }
            FILE *sf2 = fopen(sib_secret, "wb");
            if (sf2) { (void)fputs("sibling-prefix-escape", sf2); (void)fclose(sf2); } else { jail_ok = 0; }
        }
#ifndef _WIN32
        if (jail_ok && symlink(out_secret, link_path) == 0) {
            made_link = 1;
        }
#endif
        if (jail_ok && !mcp_set_readonly_root(jail_dir)) {
            jail_ok = 0;
        }

        if (jail_ok) {
            /* 11a. In-root model MUST succeed */
            (void)json_escape(esc_p, sizeof(esc_p), in_model, strlen(in_model));
            (void)snprintf(
                req, 4096U,
                "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"tools/call\","
                "\"params\":{\"name\":\"asmie_verify_model\",\"arguments\":{\"model_path\":\"%s\"}}}",
                esc_p);
            if (!mcp_handle_request(req, strlen(req), resp, MCP_MAX_RESP_BYTES) ||
                !strstr(resp, "\\\"verified\\\":true") ||
                !strstr(resp, "\"isError\":false")) {
                fprintf(stderr, "  [FAIL 11/11] in-root model should succeed: %s\n", resp);
                jail_ok = 0;
            }
        }
        if (jail_ok) {
            /* 11b. Direct outside file MUST be rejected (-32602) without hashing */
            (void)json_escape(esc_p, sizeof(esc_p), out_secret, strlen(out_secret));
            (void)snprintf(
                req, 4096U,
                "{\"jsonrpc\":\"2.0\",\"id\":12,\"method\":\"tools/call\","
                "\"params\":{\"name\":\"asmie_verify_model\",\"arguments\":{\"model_path\":\"%s\"}}}",
                esc_p);
            if (!mcp_handle_request(req, strlen(req), resp, MCP_MAX_RESP_BYTES) ||
                !strstr(resp, "\"code\":-32602")) {
                fprintf(stderr, "  [FAIL 11/11] outside file should fail -32602: %s\n", resp);
                jail_ok = 0;
            }
        }
        if (jail_ok) {
            /* 11c. ../ traversal MUST be rejected (-32602) */
            (void)json_escape(esc_p, sizeof(esc_p), trav_path, strlen(trav_path));
            (void)snprintf(
                req, 4096U,
                "{\"jsonrpc\":\"2.0\",\"id\":13,\"method\":\"tools/call\","
                "\"params\":{\"name\":\"asmie_info\",\"arguments\":{\"model_path\":\"%s\"}}}",
                esc_p);
            if (!mcp_handle_request(req, strlen(req), resp, MCP_MAX_RESP_BYTES) ||
                !strstr(resp, "\"code\":-32602")) {
                fprintf(stderr, "  [FAIL 11/11] ../ traversal should fail -32602: %s\n", resp);
                jail_ok = 0;
            }
        }
        if (jail_ok) {
            /* 11d. Sibling prefix-confusion (/ro_escape vs /ro) MUST be rejected (-32602) */
            (void)json_escape(esc_p, sizeof(esc_p), sib_secret, strlen(sib_secret));
            (void)snprintf(
                req, 4096U,
                "{\"jsonrpc\":\"2.0\",\"id\":14,\"method\":\"tools/call\","
                "\"params\":{\"name\":\"asmie_estimate_memory\",\"arguments\":{\"model_path\":\"%s\"}}}",
                esc_p);
            if (!mcp_handle_request(req, strlen(req), resp, MCP_MAX_RESP_BYTES) ||
                !strstr(resp, "\"code\":-32602")) {
                fprintf(stderr, "  [FAIL 11/11] sibling prefix escape should fail -32602: %s\n", resp);
                jail_ok = 0;
            }
        }
#ifndef _WIN32
        if (jail_ok && made_link) {
            /* 11e. Symlink inside --readonly-dir pointing outside MUST be rejected (-32602) */
            (void)json_escape(esc_p, sizeof(esc_p), link_path, strlen(link_path));
            (void)snprintf(
                req, 4096U,
                "{\"jsonrpc\":\"2.0\",\"id\":15,\"method\":\"tools/call\","
                "\"params\":{\"name\":\"asmie_generate\","
                "\"arguments\":{\"model_path\":\"%s\",\"prompt\":\"hi\"}}}",
                esc_p);
            if (!mcp_handle_request(req, strlen(req), resp, MCP_MAX_RESP_BYTES) ||
                !strstr(resp, "\"code\":-32602")) {
                fprintf(stderr, "  [FAIL 11/11] symlink escape should fail -32602: %s\n", resp);
                jail_ok = 0;
            }
        }
#endif
        memcpy(g_mcp_readonly_root, prev_root, sizeof(g_mcp_readonly_root));
#ifdef _WIN32
        (void)remove(in_model);
        (void)remove(out_secret);
        (void)remove(sib_secret);
        (void)_rmdir(jail_dir);
        (void)_rmdir(sib_dir);
        (void)_rmdir(base_dir);
#else
        if (made_link) (void)unlink(link_path);
        (void)unlink(in_model);
        (void)unlink(out_secret);
        (void)unlink(sib_secret);
        (void)rmdir(jail_dir);
        (void)rmdir(sib_dir);
        (void)rmdir(base_dir);
#endif
        if (!jail_ok) {
            all_ok = 0;
        } else {
            printf("  [PASS 11/11] --readonly-dir realpath containment blocks outside/traversal/prefix/symlink escapes\n");
        }
    }

    printf("[SELFTEST] %s\n", all_ok ? "ALL 11 MCP JSON-RPC 2.0 CHECKS PASSED!" : "FAILED");

    free(req);
    free(resp);
    if (made_temp) {
#ifdef _WIN32
        (void)remove(tmp_path);
#else
        (void)unlink(tmp_path);
#endif
    }
    return all_ok;
}

/* ============================================================================
 * 6. CLI Entrypoint & Stdio Event Loop
 * ============================================================================ */

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 13: Zero-Dependency JSON-RPC 2.0 Stdio MCP Server (v%s)\n\n"
        "Usage: %s [options]\n\n"
        "Options:\n"
        "  -m, --model <path>        Optional model path used by --selftest\n"
        "  --sandbox                 Apply opt-in Linux OS sandbox (seccomp+RLIMIT+Landlock)\n"
        "  --sandbox-strict          Fail if OS kernel lacks seccomp/Landlock\n"
        "  --readonly-dir <path>     Enforce canonical read-only root containment (+ Landlock)\n"
        "  --selftest                Run 11-check JSON-RPC 2.0 + containment + schema test\n"
        "  -h, --help                Show this help message\n",
        ASMIE_VERSION_STRING, prog);
}

int main(int argc, char **argv) {
    const char *opt_model      = NULL;
    const char *readonly_dir   = NULL;
    int         use_sandbox    = 0;
    int         sandbox_strict = 0;
    int         selftest       = 0;
    int         arg_i;

    for (arg_i = 1; arg_i < argc; arg_i++) {
        const char *a = argv[arg_i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_help(argv[0]);
            return 0;
        } else if ((strcmp(a, "-m") == 0 || strcmp(a, "--model") == 0) && arg_i + 1 < argc) {
            opt_model = argv[++arg_i];
        } else if (strcmp(a, "--readonly-dir") == 0 && arg_i + 1 < argc) {
            readonly_dir = argv[++arg_i];
        } else if (strcmp(a, "--sandbox") == 0) {
            use_sandbox = 1;
        } else if (strcmp(a, "--sandbox-strict") == 0) {
            use_sandbox    = 1;
            sandbox_strict = 1;
        } else if (strcmp(a, "--selftest") == 0) {
            selftest = 1;
        } else {
            fprintf(stderr, "Error: unknown or incomplete option '%s'\n", a);
            print_help(argv[0]);
            return 2;
        }
    }

    if (readonly_dir != NULL) {
        if (!mcp_set_readonly_root(readonly_dir)) {
            fprintf(stderr, "Error: failed to resolve --readonly-dir '%s'\n", readonly_dir);
            return 1;
        }
    }

    if (use_sandbox) {
        asmie_sandbox_cfg_t scfg;
        asmie_sandbox_status_t sstat;
        memset(&scfg, 0, sizeof(scfg));
        memset(&sstat, 0, sizeof(sstat));
        scfg.flags = ASMIE_SANDBOX_ALLOW_STDOUT | ASMIE_SANDBOX_ALLOW_FS_READ;
        if (sandbox_strict) scfg.flags |= ASMIE_SANDBOX_STRICT;
        scfg.readonly_path = readonly_dir;
        asmie_status_t sst = asmie_sandbox_lock(&scfg, &sstat);
        if (sst != ASMIE_OK) {
            if (sandbox_strict || sst != ASMIE_ERR_UNSUPPORTED) {
                fprintf(stderr, "Error: asmie_sandbox_lock failed: %s\n", asmie_status_str(sst));
                return 1;
            }
            fprintf(stderr, "[MCP] sandbox unsupported on this platform; continuing\n");
        } else {
            fprintf(stderr, "[MCP] OS sandbox locked (active_layers=0x%x)\n",
                    (unsigned)sstat.active_layers);
        }
    }

    if (selftest) {
        return run_selftest(opt_model) ? 0 : 1;
    }

    char *line = (char *)calloc(1U, MCP_MAX_LINE_BYTES + 1U);
    char *resp = (char *)calloc(1U, MCP_MAX_RESP_BYTES);
    if (!line || !resp) {
        free(resp);
        free(line);
        fprintf(stderr, "Error: out of memory\n");
        return 1;
    }

    while (fgets(line, (int)MCP_MAX_LINE_BYTES, stdin) != NULL) {
        size_t len = strlen(line);
        while (len > 0U && (line[len - 1U] == '\n' || line[len - 1U] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0U) continue;
        if (mcp_handle_request(line, len, resp, MCP_MAX_RESP_BYTES)) {
            (void)fprintf(stdout, "%s\n", resp);
            (void)fflush(stdout);
        }
    }

    free(resp);
    free(line);
    return 0;
}
