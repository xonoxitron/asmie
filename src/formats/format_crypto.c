/*
 * ASMIE - Assembly Inference Engine
 * format_crypto.c - Zero-Dependency Freestanding SHA-256 & HMAC-SHA256
 *
 * Implements FIPS 180-4 SHA-256, RFC 2104 HMAC-SHA256, streaming asmie_io_t
 * digest computation, and lowercase hex encoding with zero libc/heap usage.
 * Compiled as its own TU so bare-metal MCUs pay 0 B when unused.
 */

#include "formats_internal.h"

/* FIPS 180-4 Section 4.2.2: First 32 bits of fractional parts of cube roots of first 64 primes */
static const uint32_t FMT_SHA256_K[64] = {
    UINT32_C(0x428a2f98), UINT32_C(0x71374491), UINT32_C(0xb5c0fbcf), UINT32_C(0xe9b5dba5),
    UINT32_C(0x3956c25b), UINT32_C(0x59f111f1), UINT32_C(0x923f82a4), UINT32_C(0xab1c5ed5),
    UINT32_C(0xd807aa98), UINT32_C(0x12835b01), UINT32_C(0x243185be), UINT32_C(0x550c7dc3),
    UINT32_C(0x72be5d74), UINT32_C(0x80deb1fe), UINT32_C(0x9bdc06a7), UINT32_C(0xc19bf174),
    UINT32_C(0xe49b69c1), UINT32_C(0xefbe4786), UINT32_C(0x0fc19dc6), UINT32_C(0x240ca1cc),
    UINT32_C(0x2de92c6f), UINT32_C(0x4a7484aa), UINT32_C(0x5cb0a9dc), UINT32_C(0x76f988da),
    UINT32_C(0x983e5152), UINT32_C(0xa831c66d), UINT32_C(0xb00327c8), UINT32_C(0xbf597fc7),
    UINT32_C(0xc6e00bf3), UINT32_C(0xd5a79147), UINT32_C(0x06ca6351), UINT32_C(0x14292967),
    UINT32_C(0x27b70a85), UINT32_C(0x2e1b2138), UINT32_C(0x4d2c6dfc), UINT32_C(0x53380d13),
    UINT32_C(0x650a7354), UINT32_C(0x766a0abb), UINT32_C(0x81c2c92e), UINT32_C(0x92722c85),
    UINT32_C(0xa2bfe8a1), UINT32_C(0xa81a664b), UINT32_C(0xc24b8b70), UINT32_C(0xc76c51a3),
    UINT32_C(0xd192e819), UINT32_C(0xd6990624), UINT32_C(0xf40e3585), UINT32_C(0x106aa070),
    UINT32_C(0x19a4c116), UINT32_C(0x1e376c08), UINT32_C(0x2748774c), UINT32_C(0x34b0bcb5),
    UINT32_C(0x391c0cb3), UINT32_C(0x4ed8aa4a), UINT32_C(0x5b9cca4f), UINT32_C(0x682e6ff3),
    UINT32_C(0x748f82ee), UINT32_C(0x78a5636f), UINT32_C(0x84c87814), UINT32_C(0x8cc70208),
    UINT32_C(0x90befffa), UINT32_C(0xa4506ceb), UINT32_C(0xbef9a3f7), UINT32_C(0xc67178f2)
};

ASMIE_INLINE uint32_t sha256_rotr(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32U - n));
}

ASMIE_INLINE uint32_t sha256_read_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) |
           ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |
           (uint32_t)p[3];
}

ASMIE_INLINE void sha256_write_u32_be(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFU);
    p[1] = (uint8_t)((v >> 16) & 0xFFU);
    p[2] = (uint8_t)((v >> 8) & 0xFFU);
    p[3] = (uint8_t)(v & 0xFFU);
}

static void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[16];
    uint32_t a, b, c, d, e, f, g, h;
    unsigned i;

    w[0]  = sha256_read_u32_be(block +  0U);
    w[1]  = sha256_read_u32_be(block +  4U);
    w[2]  = sha256_read_u32_be(block +  8U);
    w[3]  = sha256_read_u32_be(block + 12U);
    w[4]  = sha256_read_u32_be(block + 16U);
    w[5]  = sha256_read_u32_be(block + 20U);
    w[6]  = sha256_read_u32_be(block + 24U);
    w[7]  = sha256_read_u32_be(block + 28U);
    w[8]  = sha256_read_u32_be(block + 32U);
    w[9]  = sha256_read_u32_be(block + 36U);
    w[10] = sha256_read_u32_be(block + 40U);
    w[11] = sha256_read_u32_be(block + 44U);
    w[12] = sha256_read_u32_be(block + 48U);
    w[13] = sha256_read_u32_be(block + 52U);
    w[14] = sha256_read_u32_be(block + 56U);
    w[15] = sha256_read_u32_be(block + 60U);

    a = state[0];
    b = state[1];
    c = state[2];
    d = state[3];
    e = state[4];
    f = state[5];
    g = state[6];
    h = state[7];

    for (i = 0U; i < 64U; ++i) {
        unsigned idx = i & 15U;
        uint32_t wi;
        uint32_t S1, ch, temp1, S0, maj, temp2;

        if (i < 16U) {
            wi = w[idx];
        } else {
            uint32_t w15 = w[(idx + 1U) & 15U];
            uint32_t w2  = w[(idx + 14U) & 15U];
            uint32_t s0  = sha256_rotr(w15, 7U) ^ sha256_rotr(w15, 18U) ^ (w15 >> 3);
            uint32_t s1  = sha256_rotr(w2, 17U) ^ sha256_rotr(w2, 19U) ^ (w2 >> 10);
            wi = w[idx] + s0 + w[(idx + 9U) & 15U] + s1;
            w[idx] = wi;
        }

        S1 = sha256_rotr(e, 6U) ^ sha256_rotr(e, 11U) ^ sha256_rotr(e, 25U);
        ch = (e & f) ^ ((~e) & g);
        temp1 = h + S1 + ch + FMT_SHA256_K[i] + wi;
        S0 = sha256_rotr(a, 2U) ^ sha256_rotr(a, 13U) ^ sha256_rotr(a, 22U);
        maj = (a & b) ^ (a & c) ^ (b & c);
        temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;

    asmie_secure_zero(w, sizeof(w));
}

void fmt_sha256_init(fmt_sha256_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
    ctx->state[0] = UINT32_C(0x6a09e667);
    ctx->state[1] = UINT32_C(0xbb67ae85);
    ctx->state[2] = UINT32_C(0x3c6ef372);
    ctx->state[3] = UINT32_C(0xa54ff53a);
    ctx->state[4] = UINT32_C(0x510e527f);
    ctx->state[5] = UINT32_C(0x9b05688c);
    ctx->state[6] = UINT32_C(0x1f83d9ab);
    ctx->state[7] = UINT32_C(0x5be0cd19);
    ctx->total_bytes = 0U;
    ctx->buf_len = 0U;
}

ASMIE_NOINLINE void fmt_sha256_update(fmt_sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    size_t pos = 0U;
    size_t blen;
    if (!ctx || !data || len == 0U) {
        return;
    }
    ctx->total_bytes += (uint64_t)len;

    blen = ctx->buf_len;
    if (blen >= 64U) {
        blen = 0U;
    }
    if (blen > 0U) {
        size_t need = 64U - blen;
        size_t take = (len < need) ? len : need;
        size_t i;
        for (i = 0U; i < take && blen < 64U; ++i, ++blen) {
            ctx->buf[blen] = data[i];
        }
        pos += take;
        if (blen == 64U) {
            sha256_compress(ctx->state, ctx->buf);
            blen = 0U;
        }
        ctx->buf_len = blen;
    }

    while (len - pos >= 64U) {
        sha256_compress(ctx->state, data + pos);
        pos += 64U;
    }

    if (pos < len) {
        size_t rem = len - pos;
        if (rem < 64U) {
            size_t i;
            for (i = 0U; i < rem; ++i) {
                ctx->buf[i] = data[pos + i];
            }
            ctx->buf_len = rem;
        }
    }
}

void fmt_sha256_final(fmt_sha256_ctx_t *ctx, uint8_t out_digest[32]) {
    uint64_t bit_len;
    size_t blen;
    unsigned i;
    if (!ctx || !out_digest) {
        return;
    }

    bit_len = ctx->total_bytes << 3;
    blen = ctx->buf_len;
    if (blen >= 64U) {
        blen = 0U;
    }
    ctx->buf[blen++] = 0x80U;
    if (blen > 56U) {
        while (blen < 64U) {
            ctx->buf[blen++] = 0U;
        }
        sha256_compress(ctx->state, ctx->buf);
        blen = 0U;
    }
    while (blen < 56U) {
        ctx->buf[blen++] = 0U;
    }

    sha256_write_u32_be(ctx->buf + 56, (uint32_t)(bit_len >> 32));
    sha256_write_u32_be(ctx->buf + 60, (uint32_t)(bit_len & UINT64_C(0xFFFFFFFF)));
    sha256_compress(ctx->state, ctx->buf);

    for (i = 0U; i < 8U; ++i) {
        sha256_write_u32_be(out_digest + (size_t)i * 4U, ctx->state[i]);
    }
    asmie_secure_zero(ctx, sizeof(*ctx));
}

ASMIE_API void asmie_sha256(const void *data, size_t len, uint8_t out_digest[32]) {
    fmt_sha256_ctx_t ctx;
    if (!out_digest) {
        return;
    }
    fmt_sha256_init(&ctx);
    if (data != NULL && len > 0U) {
        fmt_sha256_update(&ctx, (const uint8_t *)data, len);
    }
    fmt_sha256_final(&ctx, out_digest);
}

ASMIE_API void asmie_hmac_sha256(const void *key, size_t key_len,
                                 const void *data, size_t data_len,
                                 uint8_t out_mac[32]) {
    uint8_t k_block[64];
    uint8_t ipad[64];
    uint8_t opad[64];
    uint8_t inner_digest[32];
    fmt_sha256_ctx_t ctx;
    size_t i;

    if (!out_mac) {
        return;
    }

    fmt_memset(k_block, 0U, sizeof(k_block));
    if (key != NULL && key_len > 0U) {
        if (key_len > 64U) {
            asmie_sha256(key, key_len, k_block);
        } else {
            const uint8_t *kp = (const uint8_t *)key;
            for (i = 0U; i < key_len && i < 64U; ++i) {
                k_block[i] = kp[i];
            }
        }
    }

    for (i = 0U; i < 64U; ++i) {
        ipad[i] = (uint8_t)(k_block[i] ^ 0x36U);
        opad[i] = (uint8_t)(k_block[i] ^ 0x5CU);
    }

    /* Inner hash: SHA256(ipad || data) */
    fmt_sha256_init(&ctx);
    sha256_compress(ctx.state, ipad);
    ctx.total_bytes = 64U;
    if (data != NULL && data_len > 0U) {
        fmt_sha256_update(&ctx, (const uint8_t *)data, data_len);
    }
    fmt_sha256_final(&ctx, inner_digest);

    /* Outer hash: SHA256(opad || inner_digest) */
    fmt_sha256_init(&ctx);
    sha256_compress(ctx.state, opad);
    for (i = 0U; i < 32U; ++i) {
        ctx.buf[i] = inner_digest[i];
    }
    ctx.buf_len = 32U;
    ctx.total_bytes = 96U;
    fmt_sha256_final(&ctx, out_mac);

    /* Scrub all secret key material and intermediate states */
    asmie_secure_zero(k_block, sizeof(k_block));
    asmie_secure_zero(ipad, sizeof(ipad));
    asmie_secure_zero(opad, sizeof(opad));
    asmie_secure_zero(inner_digest, sizeof(inner_digest));
}

ASMIE_API asmie_status_t asmie_io_sha256(const asmie_io_t *io,
                                         uint64_t offset, uint64_t len,
                                         uint8_t out_digest[32]) {
    fmt_sha256_ctx_t ctx;
    if (!io || !out_digest) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (offset > io->size || len > io->size - offset) {
        return ASMIE_ERR_BOUNDS;
    }

    fmt_sha256_init(&ctx);
    if (len == 0U) {
        fmt_sha256_final(&ctx, out_digest);
        return ASMIE_OK;
    }

    if (io->map_ptr != NULL && len <= (uint64_t)SIZE_MAX) {
        const void *p = io->map_ptr(io->ctx, offset, (size_t)len);
        if (p != NULL) {
            fmt_sha256_update(&ctx, (const uint8_t *)p, (size_t)len);
            fmt_sha256_final(&ctx, out_digest);
            return ASMIE_OK;
        }
    }

    {
#if ASMIE_MCU
        uint8_t chunk[256];
#else
        uint8_t chunk[4096];
#endif
        uint64_t cur = offset;
        uint64_t rem = len;
        while (rem > 0U) {
            size_t step = (rem > (uint64_t)sizeof(chunk)) ? sizeof(chunk) : (size_t)rem;
            asmie_status_t st = fmt_io_read_exact(io, cur, chunk, step);
            if (st != ASMIE_OK) {
                asmie_secure_zero(&ctx, sizeof(ctx));
                asmie_secure_zero(chunk, sizeof(chunk));
                return st;
            }
            fmt_sha256_update(&ctx, chunk, step);
            cur += (uint64_t)step;
            rem -= (uint64_t)step;
        }
        asmie_secure_zero(chunk, sizeof(chunk));
    }

    fmt_sha256_final(&ctx, out_digest);
    return ASMIE_OK;
}

ASMIE_API void asmie_sha256_hex(const uint8_t digest[32], char out_hex[65]) {
    static const char HEX[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    size_t i;
    if (!digest || !out_hex) {
        return;
    }
    for (i = 0U; i < 32U; ++i) {
        out_hex[i * 2U]      = HEX[(digest[i] >> 4) & 0x0FU];
        out_hex[i * 2U + 1U] = HEX[digest[i] & 0x0FU];
    }
    out_hex[64] = '\0';
}
