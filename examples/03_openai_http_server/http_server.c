/*
 * ASMIE - Assembly Inference Engine
 * Example 03: Production-Hardened Zero-Dependency POSIX OpenAI HTTP/1.1 + SSE Server
 *
 * Pure POSIX sockets + pthreads (ZERO libcurl, ZERO OpenSSL, ZERO frameworks!):
 *   - GET  /health               -> engine health, active assembly backend, model info
 *   - GET  /v1/models            -> OpenAI-compatible model catalog JSON
 *   - POST /v1/completions       -> standard JSON + real SSE (`stream: true`) streaming
 *   - POST /v1/chat/completions  -> OpenAI `messages[]` + real SSE (`stream: true`) + `[DONE]`
 *
 * Built-in Security & Abuse-Prevention Countermeasures:
 *   1. Binds strictly to 127.0.0.1 by default (warns if exposed externally without API key)
 *   2. Optional Bearer token auth (--api-key / ASMIE_API_KEY) with constant-time compare -> 401
 *   3. Anti-Slowloris SO_RCVTIMEO/SO_SNDTIMEO timeouts, SIGPIPE ignore, strict 8 KiB header
 *      & 64 KiB body caps -> 413 Payload Too Large, strict CL/TE smuggling rejection -> 400
 *   4. Per-IP sliding-window rate limiter (--rate-limit req/min) -> 429 + Retry-After
 *   5. Hard --max-tokens-cap (default 512), security headers (nosniff, no-store, DENY),
 *      opt-in Linux OS sandbox (`--sandbox`), OpenAI `response_format: {"type":"json_object"}`
 *      constrained decoding (`asmie_grammar_init_json`), and safe JSON escaping
 *   6. Live loopback `--selftest` asserting 200 (all 4 endpoints + SSE + json_object),
 *      401, 400, 413 & 429!
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
 *       -Iinclude examples/03_openai_http_server/http_server.c build/native/libasmie.a \
 *       -lm -lpthread -o build/native/examples/http_server
 */

#ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
#endif

#include "asmie/asmie.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#define HTTP_MAX_HEADER_BYTES 8192U
#define HTTP_MAX_BODY_BYTES   65536U
#define HTTP_MAX_REQ_BYTES    (HTTP_MAX_HEADER_BYTES + HTTP_MAX_BODY_BYTES)
#define HTTP_MAX_RESP_BYTES   65536U

#define RL_MAX_IPS            64U
#define RL_MAX_WINDOW_SLOTS   256U
#define RL_WINDOW_NS          UINT64_C(60000000000) /* 60 seconds */

static volatile sig_atomic_t g_sig_stop = 0;

static void on_sigint(int signo) {
    ASMIE_UNUSED(signo);
    g_sig_stop = 1;
}

typedef struct rl_bucket_s {
    uint32_t ip_be;
    uint32_t in_use;
    uint64_t last_seen_ns;
    uint64_t stamps_ns[RL_MAX_WINDOW_SLOTS];
    uint32_t count;
} rl_bucket_t;

typedef struct srv_state_s {
    const asmie_model_t *model;
    asmie_ctx_t         *ctx;
    const char          *model_id;
    const char          *api_key;
    uint32_t             rate_limit_rpm;
    uint32_t             max_tokens_cap;
    int                  listen_fd;
    uint16_t             bound_port;
    pthread_mutex_t      infer_mu;
    pthread_mutex_t      stop_mu;
    pthread_mutex_t      rl_mu;
    rl_bucket_t          rl_buckets[RL_MAX_IPS];
    int                  stop_requested;
    uint64_t             req_counter;
} srv_state_t;

static int srv_should_stop(srv_state_t *srv) {
    int stop_now;
    pthread_mutex_lock(&srv->stop_mu);
    stop_now = srv->stop_requested;
    pthread_mutex_unlock(&srv->stop_mu);
    return stop_now || (g_sig_stop != 0);
}

static void srv_request_stop(srv_state_t *srv) {
    pthread_mutex_lock(&srv->stop_mu);
    srv->stop_requested = 1;
    pthread_mutex_unlock(&srv->stop_mu);
}

/* ============================================================================
 * 1. Constant-Time Auth, Per-IP Sliding-Window Rate Limiter & Socket Utilities
 * ============================================================================ */

/* Constant-time byte comparison to prevent Bearer token timing side channels. */
static int ct_streq(const char *a, size_t alen, const char *b, size_t blen) {
    size_t max_len = (alen > blen) ? alen : blen;
    volatile uint8_t diff = (uint8_t)((alen != blen) ? 1U : 0U);
    size_t idx;

    for (idx = 0U; idx < max_len; idx++) {
        uint8_t ca = (idx < alen) ? (uint8_t)a[idx] : 0U;
        uint8_t cb = (idx < blen) ? (uint8_t)b[idx] : 0U;
        diff = (uint8_t)(diff | (uint8_t)(ca ^ cb));
    }
    return (diff == 0U) ? 1 : 0;
}

/* Returns 1 if allowed, 0 if rate-limited (writing retry_after_sec_out >= 1). */
static int rate_limit_check(srv_state_t *srv, uint32_t client_ip_be,
                            uint32_t *retry_after_sec_out) {
    if (srv->rate_limit_rpm == 0U) {
        return 1;
    }

    uint64_t now_ns = asmie_time_ns();
    uint32_t limit  = srv->rate_limit_rpm;
    if (limit > RL_MAX_WINDOW_SLOTS) {
        limit = RL_MAX_WINDOW_SLOTS;
    }

    pthread_mutex_lock(&srv->rl_mu);

    size_t slot = RL_MAX_IPS;
    size_t oldest_slot = 0U;
    uint64_t oldest_seen = UINT64_MAX;
    size_t idx;

    for (idx = 0U; idx < RL_MAX_IPS; idx++) {
        if (srv->rl_buckets[idx].in_use && srv->rl_buckets[idx].ip_be == client_ip_be) {
            slot = idx;
            break;
        }
        if (!srv->rl_buckets[idx].in_use && slot == RL_MAX_IPS) {
            slot = idx;
        }
        if (srv->rl_buckets[idx].in_use && srv->rl_buckets[idx].last_seen_ns < oldest_seen) {
            oldest_seen = srv->rl_buckets[idx].last_seen_ns;
            oldest_slot = idx;
        }
    }

    if (slot == RL_MAX_IPS) {
        slot = oldest_slot;
        memset(&srv->rl_buckets[slot], 0, sizeof(srv->rl_buckets[slot]));
    }

    rl_bucket_t *b = &srv->rl_buckets[slot];
    if (!b->in_use || b->ip_be != client_ip_be) {
        memset(b, 0, sizeof(*b));
        b->in_use = 1U;
        b->ip_be  = client_ip_be;
    }
    b->last_seen_ns = now_ns;

    /* Evict timestamps older than 60s sliding window */
    uint32_t kept = 0U;
    uint32_t j;
    for (j = 0U; j < b->count; j++) {
        if (now_ns >= b->stamps_ns[j] && (now_ns - b->stamps_ns[j]) < RL_WINDOW_NS) {
            b->stamps_ns[kept++] = b->stamps_ns[j];
        }
    }
    b->count = kept;

    if (b->count >= limit) {
        uint64_t oldest_ts = b->stamps_ns[0];
        uint64_t elapsed   = (now_ns >= oldest_ts) ? (now_ns - oldest_ts) : 0U;
        uint64_t remain_ns = (RL_WINDOW_NS > elapsed) ? (RL_WINDOW_NS - elapsed) : UINT64_C(1000000000);
        uint32_t retry_s   = (uint32_t)((remain_ns + UINT64_C(999999999)) / UINT64_C(1000000000));
        if (retry_s == 0U) retry_s = 1U;
        if (retry_after_sec_out) *retry_after_sec_out = retry_s;
        pthread_mutex_unlock(&srv->rl_mu);
        return 0;
    }

    b->stamps_ns[b->count++] = now_ns;
    pthread_mutex_unlock(&srv->rl_mu);
    return 1;
}

static int send_all_bytes(int fd, const char *buf, size_t len) {
    size_t sent = 0U;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (n == 0) return 0;
        sent += (size_t)n;
    }
    return 1;
}

static int ascii_strncasecmp(const char *a, const char *b, size_t n) {
    size_t k;
    for (k = 0U; k < n; k++) {
        unsigned char ca = (unsigned char)a[k];
        unsigned char cb = (unsigned char)b[k];
        int la = tolower((int)ca);
        int lb = tolower((int)cb);
        if (la != lb || ca == '\0' || cb == '\0') {
            return la - lb;
        }
    }
    return 0;
}

/* ============================================================================
 * 2. Safe RFC 8259 JSON Escaping & Minimal Zero-Dependency Parser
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

static const char *json_parse_string(const char *p, char *out, size_t out_cap) {
    size_t n = 0U;
    if (!p || *p != '"') return NULL;
    p++;
    while (*p != '\0' && *p != '"') {
        char ch = *p++;
        if (ch == '\\' && *p != '\0') {
            char esc = *p++;
            switch (esc) {
                case 'n':  ch = '\n'; break;
                case 'r':  ch = '\r'; break;
                case 't':  ch = '\t'; break;
                case '"':  ch = '"';  break;
                case '\\': ch = '\\'; break;
                case '/':  ch = '/';  break;
                default:   ch = esc;  break;
            }
        }
        if (out && n + 1U < out_cap) {
            out[n++] = ch;
        }
    }
    if (*p != '"') return NULL;
    if (out && out_cap > 0U) out[n] = '\0';
    return p + 1;
}

static const char *json_find_key(const char *begin, const char *end, const char *key) {
    size_t key_len = strlen(key);
    const char *p = begin;
    while (p < end && *p != '\0') {
        if (*p == '"') {
            const char *kstart = p + 1;
            const char *q = json_parse_string(p, NULL, 0U);
            if (!q || q > end) return NULL;
            size_t found_len = (size_t)((q - 1) - kstart);
            const char *after = q;
            while (after < end && isspace((unsigned char)*after)) after++;
            if (after < end && *after == ':') {
                after++;
                while (after < end && isspace((unsigned char)*after)) after++;
                if (found_len == key_len && memcmp(kstart, key, key_len) == 0) {
                    return after;
                }
            }
            p = q;
        } else {
            p++;
        }
    }
    return NULL;
}

static int json_get_string(const char *body, const char *key, char *out, size_t out_cap) {
    const char *v = json_find_key(body, body + strlen(body), key);
    if (!v || *v != '"') return 0;
    return json_parse_string(v, out, out_cap) != NULL;
}

static int json_get_bool(const char *body, const char *key, int *out) {
    const char *v = json_find_key(body, body + strlen(body), key);
    if (!v) return 0;
    if (strncmp(v, "true", 4U) == 0)  { *out = 1; return 1; }
    if (strncmp(v, "false", 5U) == 0) { *out = 0; return 1; }
    return 0;
}

static int json_get_u32(const char *body, const char *key, uint32_t *out) {
    const char *v = json_find_key(body, body + strlen(body), key);
    char *end = NULL;
    unsigned long long val;
    if (!v || (*v != '+' && !isdigit((unsigned char)*v))) return 0;
    errno = 0;
    val = strtoull(v, &end, 10);
    if (errno == ERANGE || end == v || val > (unsigned long long)UINT32_MAX) return 0;
    *out = (uint32_t)val;
    return 1;
}

static int json_get_f32(const char *body, const char *key, float *out) {
    const char *v = json_find_key(body, body + strlen(body), key);
    char *end = NULL;
    double val;
    if (!v) return 0;
    errno = 0;
    val = strtod(v, &end);
    if (errno == ERANGE || end == v || !isfinite(val)) return 0;
    *out = (float)val;
    return 1;
}

static int json_extract_chat_prompt(const char *body, char *out, size_t out_cap) {
    const char *arr = json_find_key(body, body + strlen(body), "messages");
    size_t used = 0U;
    int count = 0;

    if (!arr || *arr != '[' || out_cap == 0U) return 0;
    out[0] = '\0';

    const char *p = arr + 1;
    while (*p != '\0' && *p != ']') {
        if (*p == '{') {
            const char *obj_start = p;
            int depth = 0;
            int in_str = 0;
            while (*p != '\0') {
                if (*p == '"' && (p == obj_start || p[-1] != '\\')) {
                    in_str = !in_str;
                } else if (!in_str) {
                    if (*p == '{') depth++;
                    else if (*p == '}') {
                        depth--;
                        if (depth == 0) { p++; break; }
                    }
                }
                p++;
            }
            const char *obj_end = p;
            char role[64] = "user";
            char content[1024] = "";
            const char *rv = json_find_key(obj_start, obj_end, "role");
            const char *cv = json_find_key(obj_start, obj_end, "content");
            if (rv && *rv == '"') (void)json_parse_string(rv, role, sizeof(role));
            if (cv && *cv == '"') {
                (void)json_parse_string(cv, content, sizeof(content));
                int w = snprintf(out + used, out_cap - used, "%s: %s\n", role, content);
                if (w > 0 && (size_t)w < out_cap - used) used += (size_t)w;
                count++;
            }
        } else {
            p++;
        }
    }
    if (count > 0) {
        int w = snprintf(out + used, out_cap - used, "assistant:");
        if (w > 0 && (size_t)w < out_cap - used) used += (size_t)w;
    }
    return count > 0;
}

/* ============================================================================
 * 3. Hardened HTTP Responses & SSE Token Streaming
 * ============================================================================ */

static void send_http_json_ex(int client_fd, int status_code, const char *status_text,
                              const char *extra_headers, const char *json_body) {
    char header[1024];
    size_t body_len = strlen(json_body);
    int hlen = snprintf(
        header, sizeof(header),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "Cache-Control: no-store\r\n"
        "X-Frame-Options: DENY\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "%s"
        "Connection: close\r\n\r\n",
        status_code, status_text, body_len,
        extra_headers ? extra_headers : "");
    if (hlen > 0) {
        (void)send_all_bytes(client_fd, header, (size_t)hlen);
        (void)send_all_bytes(client_fd, json_body, body_len);
    }
}

static void send_http_json(int client_fd, int status_code, const char *status_text,
                           const char *json_body) {
    send_http_json_ex(client_fd, status_code, status_text, "", json_body);
}

typedef struct gen_http_ctx_s {
    int         client_fd;
    int         is_stream;
    int         is_chat;
    uint64_t    req_id;
    const char *model_id;
    char       *accum_buf;
    size_t      accum_cap;
    size_t      accum_len;
    uint32_t    gen_tokens;
    int         io_failed;
} gen_http_ctx_t;

static int on_http_token(int32_t token_id, const char *piece,
                         size_t piece_len, void *user_ctx) {
    gen_http_ctx_t *hc = (gen_http_ctx_t *)user_ctx;
    ASMIE_UNUSED(token_id);
    hc->gen_tokens++;

    if (!piece) {
        piece     = "";
        piece_len = 0U;
    }

    if (hc->is_stream) {
        char esc_piece[512];
        char esc_model[256];
        char chunk[1024];
        int  clen;

        (void)json_escape(esc_piece, sizeof(esc_piece), piece, piece_len);
        (void)json_escape(esc_model, sizeof(esc_model), hc->model_id, strlen(hc->model_id));

        if (hc->is_chat) {
            clen = snprintf(
                chunk, sizeof(chunk),
                "data: {\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion.chunk\","
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},"
                "\"finish_reason\":null}]}\n\n",
                (unsigned long long)hc->req_id, esc_model, esc_piece);
        } else {
            clen = snprintf(
                chunk, sizeof(chunk),
                "data: {\"id\":\"cmpl-%llu\",\"object\":\"text_completion\","
                "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\","
                "\"finish_reason\":null}]}\n\n",
                (unsigned long long)hc->req_id, esc_model, esc_piece);
        }
        if (clen > 0 && !send_all_bytes(hc->client_fd, chunk, (size_t)clen)) {
            hc->io_failed = 1;
            return 1;
        }
    } else if (hc->accum_buf && hc->accum_len + piece_len < hc->accum_cap) {
        memcpy(hc->accum_buf + hc->accum_len, piece, piece_len);
        hc->accum_len += piece_len;
        hc->accum_buf[hc->accum_len] = '\0';
    }
    return 0;
}

/* Parse optional OpenAI `response_format: {"type": "json_object" | "text"}`.
 * Returns: 0 = not present or "text", 1 = "json_object", -1 = invalid/unsupported. */
static int json_get_response_format_json(const char *body) {
    const char *rf = json_find_key(body, body + strlen(body), "response_format");
    if (!rf) return 0;
    if (*rf != '{') return -1;
    const char *p = rf;
    int depth = 0;
    int in_str = 0;
    while (*p != '\0') {
        if (*p == '"' && (p == rf || p[-1] != '\\')) {
            in_str = !in_str;
        } else if (!in_str) {
            if (*p == '{') depth++;
            else if (*p == '}') {
                depth--;
                if (depth == 0) { p++; break; }
            }
        }
        p++;
    }
    if (depth != 0) return -1;
    const char *tv = json_find_key(rf, p, "type");
    if (!tv || *tv != '"') return -1;
    char tval[64] = "";
    if (!json_parse_string(tv, tval, sizeof(tval))) return -1;
    if (strcmp(tval, "json_object") == 0) return 1;
    if (strcmp(tval, "text") == 0) return 0;
    return -1;
}

static void handle_generation_route(srv_state_t *srv, int client_fd,
                                    const char *body, int is_chat) {
    char     prompt[2048] = "";
    uint32_t max_tokens   = 16U;
    float    temperature  = 0.0f;
    int      is_stream    = 0;
    int      rf_json      = json_get_response_format_json(body);

    if (rf_json < 0) {
        send_http_json(client_fd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"Unsupported response_format.type (expected text or json_object)\"}}");
        return;
    }

    if (is_chat) {
        if (!json_extract_chat_prompt(body, prompt, sizeof(prompt))) {
            send_http_json(client_fd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Missing or invalid 'messages' array\"}}");
            return;
        }
    } else {
        if (!json_get_string(body, "prompt", prompt, sizeof(prompt))) {
            send_http_json(client_fd, 400, "Bad Request",
                           "{\"error\":{\"message\":\"Missing 'prompt' string\"}}");
            return;
        }
    }

    (void)json_get_u32(body, "max_tokens", &max_tokens);
    (void)json_get_f32(body, "temperature", &temperature);
    (void)json_get_bool(body, "stream", &is_stream);
    if (max_tokens == 0U) max_tokens = 1U;
    if (max_tokens > srv->max_tokens_cap) max_tokens = srv->max_tokens_cap;
    if (temperature < 0.0f) temperature = 0.0f;

    char *accum = NULL;
    if (!is_stream) {
        accum = (char *)calloc(1U, 16384U);
        if (!accum) {
            send_http_json(client_fd, 500, "Internal Server Error",
                           "{\"error\":{\"message\":\"Out of memory\"}}");
            return;
        }
    } else {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-store\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "X-Frame-Options: DENY\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (!send_all_bytes(client_fd, sse_hdr, strlen(sse_hdr))) {
            return;
        }
    }

    pthread_mutex_lock(&srv->infer_mu);
    uint64_t req_id = ++srv->req_counter;
    asmie_ctx_reset_kv(srv->ctx);

    gen_http_ctx_t hc;
    memset(&hc, 0, sizeof(hc));
    hc.client_fd = client_fd;
    hc.is_stream = is_stream;
    hc.is_chat   = is_chat;
    hc.req_id    = req_id;
    hc.model_id  = srv->model_id;
    hc.accum_buf = accum;
    hc.accum_cap = is_stream ? 0U : 16384U;

    asmie_grammar_t json_gram;
    memset(&json_gram, 0, sizeof(json_gram));

    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens      = max_tokens;
    gp.sampler.temperature = temperature;
    gp.sampler.seed        = UINT64_C(42);
    gp.on_token            = on_http_token;
    gp.user_ctx            = &hc;
    if (rf_json == 1) {
        (void)asmie_grammar_init_json(&json_gram);
        gp.sampler.grammar     = &json_gram;
        gp.sampler.grammar_tok = &srv->model->tokenizer;
    }

    size_t prompt_len = strlen(prompt);
    if (srv->ctx->kv.sink_len == 0U && srv->ctx->kv.max_seq_len > 8U &&
        prompt_len > (size_t)(srv->ctx->kv.max_seq_len / 2U)) {
        prompt_len = (size_t)(srv->ctx->kv.max_seq_len / 2U);
    }

    asmie_status_t st = asmie_generate_text(srv->ctx, prompt, prompt_len, &gp);
    pthread_mutex_unlock(&srv->infer_mu);

    char esc_model[256];
    (void)json_escape(esc_model, sizeof(esc_model), srv->model_id, strlen(srv->model_id));

    if (is_stream) {
        if (!hc.io_failed) {
            char tail[512];
            int  tlen;
            const char *finish = (hc.gen_tokens >= max_tokens) ? "length" : "stop";
            if (is_chat) {
                tlen = snprintf(
                    tail, sizeof(tail),
                    "data: {\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion.chunk\","
                    "\"model\":\"%s\",\"choices\":[{\"index\":0,\"delta\":{},"
                    "\"finish_reason\":\"%s\"}]}\n\n"
                    "data: [DONE]\n\n",
                    (unsigned long long)req_id, esc_model, finish);
            } else {
                tlen = snprintf(
                    tail, sizeof(tail),
                    "data: {\"id\":\"cmpl-%llu\",\"object\":\"text_completion\","
                    "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"\","
                    "\"finish_reason\":\"%s\"}]}\n\n"
                    "data: [DONE]\n\n",
                    (unsigned long long)req_id, esc_model, finish);
            }
            if (tlen > 0) (void)send_all_bytes(client_fd, tail, (size_t)tlen);
        }
        return;
    }

    if (st != ASMIE_OK) {
        free(accum);
        send_http_json(client_fd, 500, "Internal Server Error",
                       "{\"error\":{\"message\":\"ASMIE inference failed\"}}");
        return;
    }

    char *esc_text = (char *)calloc(1U, 32768U);
    char *resp_buf = (char *)calloc(1U, 40960U);
    if (esc_text && resp_buf) {
        const char *finish = (hc.gen_tokens >= max_tokens) ? "length" : "stop";
        (void)json_escape(esc_text, 32768U, accum, hc.accum_len);
        if (is_chat) {
            (void)snprintf(
                resp_buf, 40960U,
                "{\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion\",\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                "\"finish_reason\":\"%s\"}],\"usage\":{\"completion_tokens\":%u}}",
                (unsigned long long)req_id, esc_model, esc_text, finish,
                (unsigned)hc.gen_tokens);
        } else {
            (void)snprintf(
                resp_buf, 40960U,
                "{\"id\":\"cmpl-%llu\",\"object\":\"text_completion\",\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"completion_tokens\":%u}}",
                (unsigned long long)req_id, esc_model, esc_text, finish,
                (unsigned)hc.gen_tokens);
        }
        send_http_json(client_fd, 200, "OK", resp_buf);
    } else {
        send_http_json(client_fd, 500, "Internal Server Error",
                       "{\"error\":{\"message\":\"Out of memory\"}}");
    }
    free(resp_buf);
    free(esc_text);
    free(accum);
}

/* ============================================================================
 * 4. Hardened HTTP/1.1 Parser, Anti-Smuggling, Auth & Rate-Limited Router
 * ============================================================================ */

static void handle_client(srv_state_t *srv, int client_fd, uint32_t client_ip_be) {
    /* Anti-Slowloris recv & send timeouts */
    struct timeval tv_rcv;
    tv_rcv.tv_sec  = 5;
    tv_rcv.tv_usec = 0;
    (void)setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv_rcv, sizeof(tv_rcv));

    struct timeval tv_snd;
    tv_snd.tv_sec  = 10;
    tv_snd.tv_usec = 0;
    (void)setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv_snd, sizeof(tv_snd));

    /* Per-IP sliding-window rate limit check */
    uint32_t retry_s = 1U;
    if (!rate_limit_check(srv, client_ip_be, &retry_s)) {
        char extra[64];
        (void)snprintf(extra, sizeof(extra), "Retry-After: %u\r\n", (unsigned)retry_s);
        send_http_json_ex(client_fd, 429, "Too Many Requests", extra,
                          "{\"error\":{\"message\":\"Rate limit exceeded\"}}");
        return;
    }

    char  *buf = (char *)calloc(1U, HTTP_MAX_REQ_BYTES + 1U);
    size_t used = 0U;
    char  *hdr_end = NULL;

    if (!buf) return;

    /* Read request headers bounded strictly to HTTP_MAX_HEADER_BYTES (8 KiB) */
    while (used < HTTP_MAX_REQ_BYTES) {
        size_t chunk_cap = HTTP_MAX_REQ_BYTES - used;
        if (chunk_cap > 4096U) chunk_cap = 4096U;
        ssize_t n = recv(client_fd, buf + used, chunk_cap, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        used += (size_t)n;
        buf[used] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
        if (hdr_end) break;
        if (used > HTTP_MAX_HEADER_BYTES) {
            send_http_json(client_fd, 413, "Payload Too Large",
                           "{\"error\":{\"message\":\"HTTP headers exceed 8 KiB limit\"}}");
            free(buf);
            return;
        }
    }

    if (!hdr_end) {
        free(buf);
        return;
    }

    size_t header_len = (size_t)(hdr_end - buf);
    if (header_len > HTTP_MAX_HEADER_BYTES) {
        send_http_json(client_fd, 413, "Payload Too Large",
                       "{\"error\":{\"message\":\"HTTP headers exceed 8 KiB limit\"}}");
        free(buf);
        return;
    }

    /* Inspect headers: reject Transfer-Encoding / duplicate/invalid Content-Length smuggling */
    size_t      content_len   = 0U;
    int         seen_cl       = 0;
    const char *auth_tok_ptr  = NULL;
    size_t      auth_tok_len  = 0U;

    {
        const char *line_start = strstr(buf, "\r\n");
        if (line_start && line_start < hdr_end) {
            line_start += 2;
        } else {
            line_start = hdr_end;
        }
        while (line_start < hdr_end) {
            const char *eol = strstr(line_start, "\r\n");
            if (!eol || eol > hdr_end) eol = hdr_end;
            size_t llen = (size_t)(eol - line_start);

            if (llen >= 18U && ascii_strncasecmp(line_start, "Transfer-Encoding:", 18U) == 0) {
                send_http_json(client_fd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"Transfer-Encoding is not permitted\"}}");
                free(buf);
                return;
            }
            if (llen >= 15U && ascii_strncasecmp(line_start, "Content-Length:", 15U) == 0) {
                if (seen_cl) {
                    send_http_json(client_fd, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"Duplicate Content-Length header\"}}");
                    free(buf);
                    return;
                }
                seen_cl = 1;
                const char *v = line_start + 15U;
                while (v < eol && (*v == ' ' || *v == '\t')) v++;
                const char *vend = eol;
                while (vend > v && (vend[-1] == ' ' || vend[-1] == '\t')) vend--;
                if (v >= vend) {
                    send_http_json(client_fd, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"Empty Content-Length header\"}}");
                    free(buf);
                    return;
                }
                const char *d;
                unsigned long long parsed_cl = 0U;
                for (d = v; d < vend; d++) {
                    if (!isdigit((unsigned char)*d)) {
                        send_http_json(client_fd, 400, "Bad Request",
                                       "{\"error\":{\"message\":\"Invalid Content-Length value\"}}");
                        free(buf);
                        return;
                    }
                    if (parsed_cl > (unsigned long long)(HTTP_MAX_BODY_BYTES + 1U)) {
                        continue; /* Trigger 413 cleanly below without overflow */
                    }
                    parsed_cl = parsed_cl * 10U + (unsigned long long)(*d - '0');
                }
                if (parsed_cl > (unsigned long long)HTTP_MAX_BODY_BYTES) {
                    send_http_json(client_fd, 413, "Payload Too Large",
                                   "{\"error\":{\"message\":\"Request body exceeds 64 KiB limit\"}}");
                    free(buf);
                    return;
                }
                content_len = (size_t)parsed_cl;
            } else if (llen >= 14U && ascii_strncasecmp(line_start, "Authorization:", 14U) == 0) {
                const char *v = line_start + 14U;
                while (v < eol && (*v == ' ' || *v == '\t')) v++;
                if ((size_t)(eol - v) >= 7U && ascii_strncasecmp(v, "Bearer ", 7U) == 0) {
                    v += 7U;
                    while (v < eol && (*v == ' ' || *v == '\t')) v++;
                    const char *vend = eol;
                    while (vend > v && (vend[-1] == ' ' || vend[-1] == '\t')) vend--;
                    auth_tok_ptr = v;
                    auth_tok_len = (size_t)(vend - v);
                }
            }
            if (eol == hdr_end) break;
            line_start = eol + 2;
        }
    }

    size_t body_off   = header_len + 4U;
    size_t total_need = body_off + content_len;
    if (total_need > HTTP_MAX_REQ_BYTES) {
        send_http_json(client_fd, 413, "Payload Too Large",
                       "{\"error\":{\"message\":\"Request exceeds maximum allowed size\"}}");
        free(buf);
        return;
    }

    while (used < total_need) {
        ssize_t n = recv(client_fd, buf + used, total_need - used, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        used += (size_t)n;
    }
    buf[used] = '\0';

    /* Parse request line */
    char method[16]  = "";
    char path[256]   = "";
    char version[16] = "";
    if (sscanf(buf, "%15s %255s %15s", method, path, version) != 3 ||
        strncmp(version, "HTTP/1.", 7U) != 0) {
        send_http_json(client_fd, 400, "Bad Request",
                       "{\"error\":{\"message\":\"Malformed HTTP/1.x request line\"}}");
        free(buf);
        return;
    }

    if (strcmp(method, "OPTIONS") == 0) {
        const char *cors =
            "HTTP/1.1 204 No Content\r\n"
            "X-Content-Type-Options: nosniff\r\n"
            "X-Frame-Options: DENY\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        (void)send_all_bytes(client_fd, cors, strlen(cors));
        free(buf);
        return;
    }

    if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        char resp[1024];
        char esc_model[256];
        const char *backend = srv->ctx->kops.backend_name
                                  ? srv->ctx->kops.backend_name
                                  : "portable-c99";
        (void)json_escape(esc_model, sizeof(esc_model), srv->model_id, strlen(srv->model_id));
        (void)snprintf(
            resp, sizeof(resp),
            "{\"status\":\"ok\",\"engine\":\"asmie\",\"version\":\"%s\","
            "\"backend\":\"%s\",\"model\":\"%s\",\"auth_enabled\":%s}",
            ASMIE_VERSION_STRING, backend, esc_model,
            (srv->api_key && srv->api_key[0] != '\0') ? "true" : "false");
        send_http_json(client_fd, 200, "OK", resp);
        free(buf);
        return;
    }

    /* Enforce constant-time Bearer token auth on all /v1/ API routes when configured */
    if (srv->api_key && srv->api_key[0] != '\0') {
        size_t expected_len = strlen(srv->api_key);
        int authed = (auth_tok_ptr != NULL) &&
                     ct_streq(auth_tok_ptr, auth_tok_len, srv->api_key, expected_len);
        if (!authed) {
            send_http_json_ex(client_fd, 401, "Unauthorized",
                              "WWW-Authenticate: Bearer realm=\"asmie\"\r\n",
                              "{\"error\":{\"message\":\"Invalid or missing Bearer token\"}}");
            free(buf);
            return;
        }
    }

    const char *body = buf + body_off;
    if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        char resp[1024];
        char esc_model[256];
        (void)json_escape(esc_model, sizeof(esc_model), srv->model_id, strlen(srv->model_id));
        (void)snprintf(
            resp, sizeof(resp),
            "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
            "\"owned_by\":\"asmie\",\"format\":\"%s\",\"vocab_size\":%u,\"n_layers\":%u}]}",
            esc_model,
            asmie_format_name((asmie_format_t)srv->model->format_id),
            (unsigned)srv->model->cfg.vocab_size,
            (unsigned)srv->model->cfg.n_layers);
        send_http_json(client_fd, 200, "OK", resp);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/completions") == 0) {
        handle_generation_route(srv, client_fd, body, 0);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/chat/completions") == 0) {
        handle_generation_route(srv, client_fd, body, 1);
    } else {
        send_http_json(client_fd, 404, "Not Found",
                       "{\"error\":{\"message\":\"Route not found\"}}");
    }

    free(buf);
}

static void *server_loop_thread(void *arg) {
    srv_state_t *srv = (srv_state_t *)arg;
    int lfd = srv->listen_fd;
    while (!srv_should_stop(srv)) {
        fd_set rfds;
        struct timeval tv;
        FD_ZERO(&rfds);
        FD_SET(lfd, &rfds);
        tv.tv_sec  = 0;
        tv.tv_usec = 50000;

        int ready = select(lfd + 1, &rfds, NULL, NULL, &tv);
        if (ready < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (ready == 0) continue;

        struct sockaddr_in peer;
        socklen_t peer_len = (socklen_t)sizeof(peer);
        memset(&peer, 0, sizeof(peer));
        int cfd = accept(lfd, (struct sockaddr *)&peer, &peer_len);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        handle_client(srv, cfd, peer.sin_addr.s_addr);
        (void)close(cfd);
    }
    if (lfd >= 0) {
        (void)close(lfd);
        srv->listen_fd = -1;
    }
    return NULL;
}

/* ============================================================================
 * 5. Live Loopback Security & OpenAI API `--selftest` (10 Full Checks!)
 * ============================================================================ */

static int http_client_exchange(uint16_t port, const char *raw_req,
                                char *resp_out, size_t resp_cap) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 0;

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    if (inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1 ||
        connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
        !send_all_bytes(fd, raw_req, strlen(raw_req))) {
        (void)close(fd);
        return 0;
    }

    size_t got = 0U;
    while (got + 1U < resp_cap) {
        ssize_t n = recv(fd, resp_out + got, resp_cap - 1U - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        got += (size_t)n;
    }
    resp_out[got] = '\0';
    (void)close(fd);
    return got > 0U;
}

static int run_selftest(srv_state_t *srv) {
    char *resp = (char *)calloc(1U, HTTP_MAX_RESP_BYTES);
    int   all_ok = 1;
    pthread_t th;

    if (!resp) return 0;

    /* Configure deterministic auth key & tight 10-req/min rate limit so check 11 proves 429! */
    const char *test_key = (srv->api_key && srv->api_key[0] != '\0')
                               ? srv->api_key
                               : "asmie-selftest-secret-key";
    srv->api_key        = test_key;
    srv->rate_limit_rpm = 10U;

    if (pthread_create(&th, NULL, server_loop_thread, srv) != 0) {
        free(resp);
        return 0;
    }

    printf("[SELFTEST] Hardened OpenAI HTTP/1.1 + SSE server on 127.0.0.1:%u\n",
           (unsigned)srv->bound_port);

    /* 1. GET /health -> 200 OK + security headers */
    if (!http_client_exchange(srv->bound_port,
                              "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                              resp, HTTP_MAX_RESP_BYTES) ||
        !strstr(resp, "HTTP/1.1 200 OK") ||
        !strstr(resp, "\"status\":\"ok\"") ||
        !strstr(resp, "X-Content-Type-Options: nosniff") ||
        !strstr(resp, "X-Frame-Options: DENY")) {
        fprintf(stderr, "  [FAIL 1/11] GET /health failed:\n%s\n", resp);
        all_ok = 0;
    } else {
        printf("  [PASS  1/11] GET  /health -> HTTP 200 OK + security headers\n");
    }

    /* 2. GET /v1/models with wrong Bearer token -> 401 Unauthorized */
    if (!http_client_exchange(srv->bound_port,
                              "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                              "Authorization: Bearer wrong-token\r\nConnection: close\r\n\r\n",
                              resp, HTTP_MAX_RESP_BYTES) ||
        !strstr(resp, "HTTP/1.1 401 Unauthorized")) {
        fprintf(stderr, "  [FAIL 2/11] Bad Bearer auth expected 401:\n%s\n", resp);
        all_ok = 0;
    } else {
        printf("  [PASS  2/11] GET  /v1/models (bad Bearer) -> HTTP 401 Unauthorized\n");
    }

    /* 3. GET /v1/models with valid Bearer token -> 200 OK */
    {
        char req[512];
        (void)snprintf(req, sizeof(req),
                       "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n"
                       "Authorization: Bearer %s\r\nConnection: close\r\n\r\n",
                       test_key);
        if (!http_client_exchange(srv->bound_port, req, resp, HTTP_MAX_RESP_BYTES) ||
            !strstr(resp, "HTTP/1.1 200 OK") ||
            !strstr(resp, "\"object\":\"list\"")) {
            fprintf(stderr, "  [FAIL 3/11] GET /v1/models (valid auth) failed:\n%s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  3/11] GET  /v1/models (valid Bearer) -> HTTP 200 OK\n");
        }
    }

    /* 4. Smuggled duplicate Content-Length / malformed CL -> 400 Bad Request */
    {
        const char *smug =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Length: 5\r\nContent-Length: 10\r\nConnection: close\r\n\r\nhello";
        if (!http_client_exchange(srv->bound_port, smug, resp, HTTP_MAX_RESP_BYTES) ||
            !strstr(resp, "HTTP/1.1 400 Bad Request")) {
            fprintf(stderr, "  [FAIL 4/11] Duplicate Content-Length expected 400:\n%s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  4/11] POST (duplicate Content-Length smuggling) -> HTTP 400 Bad Request\n");
        }
    }

    /* 5. Oversized Content-Length > 64 KiB -> 413 Payload Too Large */
    {
        const char *big =
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Length: 999999\r\nConnection: close\r\n\r\n";
        if (!http_client_exchange(srv->bound_port, big, resp, HTTP_MAX_RESP_BYTES) ||
            !strstr(resp, "HTTP/1.1 413 Payload Too Large")) {
            fprintf(stderr, "  [FAIL 5/11] Oversized body expected 413:\n%s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  5/11] POST (Content-Length 999999 > 64 KiB) -> HTTP 413 Payload Too Large\n");
        }
    }

    /* 6. POST /v1/completions (JSON) -> 200 OK */
    {
        const char *body = "{\"prompt\":\"Hello ASMIE\",\"max_tokens\":8,\"temperature\":0,\"stream\":false}";
        char req[1024];
        (void)snprintf(req, sizeof(req),
                       "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Authorization: Bearer %s\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n"
                       "Connection: close\r\n\r\n%s",
                       test_key, strlen(body), body);
        if (!http_client_exchange(srv->bound_port, req, resp, HTTP_MAX_RESP_BYTES) ||
            !strstr(resp, "HTTP/1.1 200 OK") ||
            !strstr(resp, "\"object\":\"text_completion\"")) {
            fprintf(stderr, "  [FAIL 6/11] POST /v1/completions (JSON) failed:\n%s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  6/11] POST /v1/completions (JSON) -> HTTP 200 OK\n");
        }
    }

    /* 7. POST /v1/completions (SSE stream: true) -> 200 + [DONE] */
    {
        const char *body = "{\"prompt\":\"Hello ASMIE\",\"max_tokens\":8,\"temperature\":0,\"stream\":true}";
        char req[1024];
        (void)snprintf(req, sizeof(req),
                       "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Authorization: Bearer %s\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n"
                       "Connection: close\r\n\r\n%s",
                       test_key, strlen(body), body);
        if (!http_client_exchange(srv->bound_port, req, resp, HTTP_MAX_RESP_BYTES) ||
            !strstr(resp, "HTTP/1.1 200 OK") ||
            !strstr(resp, "text/event-stream") ||
            !strstr(resp, "data: {\"id\":\"cmpl-") ||
            !strstr(resp, "data: [DONE]")) {
            fprintf(stderr, "  [FAIL 7/11] POST /v1/completions (SSE) failed:\n%s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  7/11] POST /v1/completions (SSE stream:true) -> HTTP 200 + [DONE]\n");
        }
    }

    /* 8. POST /v1/chat/completions (JSON) -> 200 OK */
    {
        const char *body =
            "{\"messages\":[{\"role\":\"system\",\"content\":\"Be concise.\"},"
            "{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":8,\"temperature\":0,\"stream\":false}";
        char req[1024];
        (void)snprintf(req, sizeof(req),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Authorization: Bearer %s\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n"
                       "Connection: close\r\n\r\n%s",
                       test_key, strlen(body), body);
        if (!http_client_exchange(srv->bound_port, req, resp, HTTP_MAX_RESP_BYTES) ||
            !strstr(resp, "HTTP/1.1 200 OK") ||
            !strstr(resp, "\"object\":\"chat.completion\"") ||
            !strstr(resp, "\"role\":\"assistant\"")) {
            fprintf(stderr, "  [FAIL 8/11] POST /v1/chat/completions (JSON) failed:\n%s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  8/11] POST /v1/chat/completions (JSON) -> HTTP 200 OK\n");
        }
    }

    /* 9. POST /v1/chat/completions (SSE stream: true) -> 200 + [DONE] */
    {
        const char *body =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello ASMIE\"}],"
            "\"max_tokens\":8,\"temperature\":0,\"stream\":true}";
        char req[1024];
        (void)snprintf(req, sizeof(req),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Authorization: Bearer %s\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n"
                       "Connection: close\r\n\r\n%s",
                       test_key, strlen(body), body);
        if (!http_client_exchange(srv->bound_port, req, resp, HTTP_MAX_RESP_BYTES) ||
            !strstr(resp, "HTTP/1.1 200 OK") ||
            !strstr(resp, "text/event-stream") ||
            !strstr(resp, "\"object\":\"chat.completion.chunk\"") ||
            !strstr(resp, "data: [DONE]")) {
            fprintf(stderr, "  [FAIL 9/11] POST /v1/chat/completions (SSE) failed:\n%s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS  9/11] POST /v1/chat/completions (SSE stream:true) -> HTTP 200 + [DONE]\n");
        }
    }

    /* 10. POST /v1/chat/completions with response_format={"type":"json_object"} -> 200 OK */
    {
        const char *body =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"Return JSON:\"}],"
            "\"response_format\":{\"type\":\"json_object\"},"
            "\"max_tokens\":8,\"temperature\":0,\"stream\":false}";
        char req[1024];
        (void)snprintf(req, sizeof(req),
                       "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                       "Authorization: Bearer %s\r\n"
                       "Content-Type: application/json\r\nContent-Length: %zu\r\n"
                       "Connection: close\r\n\r\n%s",
                       test_key, strlen(body), body);
        if (!http_client_exchange(srv->bound_port, req, resp, HTTP_MAX_RESP_BYTES) ||
            !strstr(resp, "HTTP/1.1 200 OK") ||
            !strstr(resp, "\"object\":\"chat.completion\"")) {
            fprintf(stderr, "  [FAIL 10/11] POST /v1/chat/completions (json_object) failed:\n%s\n", resp);
            all_ok = 0;
        } else {
            printf("  [PASS 10/11] POST /v1/chat/completions (response_format:json_object) -> HTTP 200 OK\n");
        }
    }

    /* 11. 11th request in <60s (rate_limit=10) -> 429 Too Many Requests + Retry-After */
    if (!http_client_exchange(srv->bound_port,
                              "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
                              resp, HTTP_MAX_RESP_BYTES) ||
        !strstr(resp, "HTTP/1.1 429 Too Many Requests") ||
        !strstr(resp, "Retry-After:")) {
        fprintf(stderr, "  [FAIL 11/11] Per-IP rate limit expected 429 + Retry-After:\n%s\n", resp);
        all_ok = 0;
    } else {
        printf("  [PASS 11/11] Per-IP sliding-window limit -> HTTP 429 Too Many Requests + Retry-After\n");
    }

    srv_request_stop(srv);
    (void)pthread_join(th, NULL);
    free(resp);
    return all_ok;
}

/* ============================================================================
 * 6. CLI Entrypoint
 * ============================================================================ */

static int parse_u32(const char *s, uint32_t *out) {
    char *end = NULL;
    unsigned long long val;
    if (!s || s[0] == '\0' || s[0] == '-') return 0;
    errno = 0;
    val = strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0' || val > (unsigned long long)UINT32_MAX) return 0;
    *out = (uint32_t)val;
    return 1;
}

static const char *basename_ptr(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? (slash + 1) : path;
}

static void print_help(const char *prog) {
    fprintf(stderr,
        "ASMIE Example 03: Hardened Zero-Dependency POSIX OpenAI HTTP/1.1 + SSE Server\n\n"
        "Usage: %s --model <path> [options]\n\n"
        "Options:\n"
        "  -m, --model <path>        Model path (.asmie, .gguf, .safetensors, .onnx, .bin)\n"
        "  --host <ipv4>             Bind address (default: 127.0.0.1; explicit 0.0.0.0 for LAN)\n"
        "  --port <N>                TCP port; 0 = ephemeral OS port (default: 8080)\n"
        "  --api-key <secret>        Bearer token auth (or set ASMIE_API_KEY env var)\n"
        "  --rate-limit <N>          Max requests/min per IP; 0 = disabled (default: 60)\n"
        "  --max-tokens-cap <N>      Hard ceiling on max_tokens per request (default: 512)\n"
        "  --sandbox                 Apply opt-in Linux OS sandbox after model load & bind()\n"
        "  --sandbox-strict          Fail if OS kernel lacks seccomp/Landlock\n"
        "  -t, --threads <N>         Worker threads; 0 = auto (default: 0)\n"
        "  --selftest                Run live loopback security, JSON-mode & SSE self-test\n"
        "  -h, --help                Show this help message\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path     = NULL;
    const char *host_addr      = "127.0.0.1";
    const char *api_key        = getenv("ASMIE_API_KEY");
    uint32_t    port_u32       = 8080U;
    uint32_t    rate_limit_rpm = 60U;
    uint32_t    max_tokens_cap = 512U;
    uint32_t    n_threads      = 0U;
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
            model_path = argv[++arg_i];
        } else if (strcmp(a, "--host") == 0 && arg_i + 1 < argc) {
            host_addr = argv[++arg_i];
        } else if (strcmp(a, "--port") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &port_u32) || port_u32 > 65535U) {
                fprintf(stderr, "Error: invalid --port (0..65535)\n");
                return 2;
            }
        } else if (strcmp(a, "--api-key") == 0 && arg_i + 1 < argc) {
            api_key = argv[++arg_i];
        } else if (strcmp(a, "--rate-limit") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &rate_limit_rpm)) {
                fprintf(stderr, "Error: invalid --rate-limit\n");
                return 2;
            }
        } else if (strcmp(a, "--max-tokens-cap") == 0 && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &max_tokens_cap) || max_tokens_cap == 0U) {
                fprintf(stderr, "Error: invalid --max-tokens-cap\n");
                return 2;
            }
        } else if ((strcmp(a, "-t") == 0 || strcmp(a, "--threads") == 0) && arg_i + 1 < argc) {
            if (!parse_u32(argv[++arg_i], &n_threads)) {
                fprintf(stderr, "Error: invalid --threads\n");
                return 2;
            }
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

    if (!model_path) {
        fprintf(stderr, "Error: --model <path> is required\n");
        print_help(argv[0]);
        return 2;
    }

    if (selftest) {
        host_addr = "127.0.0.1";
        port_u32  = 0U;
    } else if (strcmp(host_addr, "127.0.0.1") != 0 && (!api_key || api_key[0] == '\0')) {
        fprintf(stderr,
                "[SECURITY WARNING] Binding externally on %s WITHOUT --api-key / ASMIE_API_KEY!\n"
                "                   Set --api-key <secret> or place behind a TLS reverse proxy.\n",
                host_addr);
    }

    {
        struct sigaction sa_ign;
        memset(&sa_ign, 0, sizeof(sa_ign));
        sa_ign.sa_handler = SIG_IGN;
        (void)sigaction(SIGPIPE, &sa_ign, NULL);

        if (!selftest) {
            struct sigaction sa_int;
            memset(&sa_int, 0, sizeof(sa_int));
            sa_int.sa_handler = on_sigint;
            (void)sigaction(SIGINT, &sa_int, NULL);
            (void)sigaction(SIGTERM, &sa_int, NULL);
        }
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
    cparams.n_threads = n_threads;
    cparams.kv_dtype  = ASMIE_DTYPE_F16;
    if (model.cfg.max_seq_len >= 16U) {
        cparams.kv_sink_len = 4U;
    }

    asmie_ctx_t *ctx = NULL;
    st = asmie_ctx_create(&ctx, &model, &cparams);
    if (st != ASMIE_OK) {
        fprintf(stderr, "Error: asmie_ctx_create failed: %s\n", asmie_status_str(st));
        asmie_model_free(&model);
        return 1;
    }

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        perror("socket");
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    int reuse = 1;
    (void)setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    struct sockaddr_in bind_addr;
    memset(&bind_addr, 0, sizeof(bind_addr));
    bind_addr.sin_family = AF_INET;
    bind_addr.sin_port   = htons((uint16_t)port_u32);
    if (inet_pton(AF_INET, host_addr, &bind_addr.sin_addr) != 1) {
        fprintf(stderr, "Error: invalid IPv4 bind address '%s'\n", host_addr);
        (void)close(sfd);
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 2;
    }

    if (bind(sfd, (struct sockaddr *)&bind_addr, sizeof(bind_addr)) != 0 ||
        listen(sfd, 16) != 0) {
        perror("bind/listen");
        (void)close(sfd);
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    struct sockaddr_in actual_addr;
    socklen_t actual_len = (socklen_t)sizeof(actual_addr);
    if (getsockname(sfd, (struct sockaddr *)&actual_addr, &actual_len) != 0) {
        perror("getsockname");
        (void)close(sfd);
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }

    if (use_sandbox) {
        asmie_sandbox_cfg_t scfg;
        asmie_sandbox_status_t sstat;
        memset(&scfg, 0, sizeof(scfg));
        memset(&sstat, 0, sizeof(sstat));
        scfg.flags = ASMIE_SANDBOX_ALLOW_STDOUT | ASMIE_SANDBOX_ALLOW_NET_SERVER;
        if (selftest) scfg.flags |= ASMIE_SANDBOX_ALLOW_NET_CLIENT;
        if (sandbox_strict) scfg.flags |= ASMIE_SANDBOX_STRICT;
        asmie_status_t sst = asmie_sandbox_lock(&scfg, &sstat);
        if (sst != ASMIE_OK) {
            if (sandbox_strict || sst != ASMIE_ERR_UNSUPPORTED) {
                fprintf(stderr, "Error: asmie_sandbox_lock failed: %s\n", asmie_status_str(sst));
                (void)close(sfd);
                asmie_ctx_destroy(ctx);
                asmie_model_free(&model);
                return 1;
            }
            fprintf(stderr, "[SANDBOX] unsupported on this platform; continuing\n");
        } else {
            printf("[SANDBOX] OS confinement active (layers=0x%x)\n",
                   (unsigned)sstat.active_layers);
        }
    }

    srv_state_t *srv = (srv_state_t *)calloc(1U, sizeof(*srv));
    if (!srv) {
        fprintf(stderr, "Error: out of memory allocating server state\n");
        (void)close(sfd);
        asmie_ctx_destroy(ctx);
        asmie_model_free(&model);
        return 1;
    }
    srv->model          = &model;
    srv->ctx            = ctx;
    srv->model_id       = basename_ptr(model_path);
    srv->api_key        = api_key;
    srv->rate_limit_rpm = rate_limit_rpm;
    srv->max_tokens_cap = max_tokens_cap;
    srv->listen_fd      = sfd;
    srv->bound_port     = ntohs(actual_addr.sin_port);
    (void)pthread_mutex_init(&srv->infer_mu, NULL);
    (void)pthread_mutex_init(&srv->stop_mu, NULL);
    (void)pthread_mutex_init(&srv->rl_mu, NULL);

    int rc = 0;
    if (selftest) {
        rc = run_selftest(srv) ? 0 : 1;
        printf("[SELFTEST] %s\n",
               (rc == 0) ? "ALL 11 SECURITY, JSON-MODE & OPENAI SSE CHECKS PASSED!" : "FAILED");
    } else {
        printf("ASMIE Hardened OpenAI HTTP/1.1 Server on http://%s:%u\n",
               host_addr, (unsigned)srv->bound_port);
        printf("  Backend    : %s | Model: %s\n",
               ctx->kops.backend_name ? ctx->kops.backend_name : "portable-c99",
               srv->model_id);
        printf("  Security   : auth=%s | rate_limit=%u req/min | max_tokens_cap=%u\n",
               (srv->api_key && srv->api_key[0] != '\0') ? "Bearer (CT)" : "off (loopback)",
               (unsigned)srv->rate_limit_rpm,
               (unsigned)srv->max_tokens_cap);
        printf("  Routes     : GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions\n");
        (void)fflush(stdout);
        (void)server_loop_thread(srv);
    }

    if (srv->listen_fd >= 0) {
        (void)close(srv->listen_fd);
        srv->listen_fd = -1;
    }
    (void)pthread_mutex_destroy(&srv->rl_mu);
    (void)pthread_mutex_destroy(&srv->stop_mu);
    (void)pthread_mutex_destroy(&srv->infer_mu);
    free(srv);
    asmie_ctx_destroy(ctx);
    asmie_model_free(&model);
    return rc;
}
