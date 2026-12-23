/*
 * ASMIE-NANO - Pure Fixed-Point Zero-Float Tiny-LLM Engine
 * src/nano/asmie_nano.c
 *
 * Strictly freestanding ISO C99:
 *   - ZERO float or double types anywhere (0 soft-float libgcc overhead!)
 *   - ZERO libc, libm, or malloc dependencies
 *   - Harvard Flash XIP safe via ASMIE_NANO_FLASH_READ_U8 (AVR PROGMEM ready)
 *   - Dispatches to hand-tuned ARM Cortex-M0+/M3 Thumb-1 (arm_cm0plus_nano.S)
 *     and Cortex-M4/M4F Thumb-2 DSP (arm_cm4_nano.S) integer microkernels
 *   - Fits in < 3 KB Flash .text and < 2 KB total static SRAM
 */

#include "asmie/asmie_nano.h"

/* ============================================================================
 * 1. Architecture Assembly Dispatch Configuration
 * ============================================================================ */

#ifndef ASMIE_USE_ASM
#  define ASMIE_USE_ASM 0
#endif

#ifndef ASMIE_NANO_USE_CM0PLUS_ASM
#  if ASMIE_USE_ASM && (defined(__arm__) || defined(__thumb__)) && !defined(__ARM_FEATURE_DSP)
#    define ASMIE_NANO_USE_CM0PLUS_ASM 1
#  else
#    define ASMIE_NANO_USE_CM0PLUS_ASM 0
#  endif
#endif

#ifndef ASMIE_NANO_USE_CM4_ASM
#  if ASMIE_USE_ASM && defined(__ARM_FEATURE_DSP) && !defined(__ARM_ARCH_6M__)
#    define ASMIE_NANO_USE_CM4_ASM 1
#  else
#    define ASMIE_NANO_USE_CM4_ASM 0
#  endif
#endif

#ifndef ASMIE_NANO_TQ2_ONLY
#  define ASMIE_NANO_TQ2_ONLY 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#  define NANO_NOINLINE __attribute__((noinline))
#else
#  define NANO_NOINLINE
#endif

#if ASMIE_NANO_USE_CM0PLUS_ASM
extern void     asmie_nano_gemv_tq2_cm0plus(int32_t *y, const uint8_t *w_tq2,
                                            const int8_t *x, uint32_t rows,
                                            uint32_t cols);
extern int32_t  asmie_nano_dot_i8_cm0plus(const int8_t *a, const int8_t *b,
                                          uint32_t n);
extern uint32_t asmie_nano_isqrt32_cm0plus(uint32_t x);
#elif ASMIE_NANO_USE_CM4_ASM
extern void    asmie_nano_gemv_tq2_cm4(int32_t *y, const uint8_t *w_tq2,
                                       const int8_t *x, uint32_t rows,
                                       uint32_t cols);
extern int32_t asmie_nano_dot_i8_cm4(const int8_t *a, const int8_t *b,
                                     uint32_t n);
#endif

/* ============================================================================
 * 2. Compact Integer Lookups (65B Quarter-Wave Sin Q7 + 16B Exp2 LUT)
 * ============================================================================ */

/* Quarter-wave sine table: round(127 * sin(i * pi / 128)), i = 0..64 */
static const uint8_t g_nano_sin_q7[65] ASMIE_NANO_PROGMEM = {
      0U,   3U,   6U,   9U,  12U,  16U,  19U,  22U,
     25U,  28U,  31U,  34U,  37U,  40U,  43U,  46U,
     49U,  51U,  54U,  57U,  60U,  63U,  65U,  68U,
     71U,  73U,  76U,  78U,  81U,  83U,  85U,  88U,
     90U,  92U,  94U,  96U,  98U, 100U, 102U, 104U,
    106U, 107U, 109U, 111U, 112U, 113U, 115U, 116U,
    117U, 118U, 120U, 121U, 122U, 122U, 123U, 124U,
    125U, 125U, 126U, 126U, 126U, 127U, 127U, 127U,
    127U
};

/* 16-entry fractional exp2(-i/16) LUT scaled to [133..255] */
static const uint8_t g_nano_exp2_lut[16] ASMIE_NANO_PROGMEM = {
    255U, 244U, 234U, 224U, 214U, 205U, 197U, 188U,
    180U, 173U, 165U, 158U, 152U, 145U, 139U, 133U
};

/* ============================================================================
 * 3. Tiny Freestanding Integer Math, Memory & Endian Helpers (Zero libgcc div)
 * ============================================================================ */

static NANO_NOINLINE void nano_wipe_bytes(void *dst, uint32_t n) {
    volatile uint8_t *p = (volatile uint8_t *)dst;
    while (n != UINT32_C(0)) {
        *p++ = UINT8_C(0);
        n--;
    }
}

#if !(defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
      (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
static uint16_t nano_rd_u16(const uint8_t *p) {
    uint16_t b0 = (uint16_t)ASMIE_NANO_FLASH_READ_U8(p);
    uint16_t b1 = (uint16_t)ASMIE_NANO_FLASH_READ_U8(p + 1U);
    return (uint16_t)(b0 | (uint16_t)(b1 << 8U));
}

static uint32_t nano_rd_u32(const uint8_t *p) {
    return (uint32_t)nano_rd_u16(p) | ((uint32_t)nano_rd_u16(p + 2U) << 16U);
}
#endif

static void nano_wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & UINT16_C(0xFF));
    p[1] = (uint8_t)((v >> 8U) & UINT16_C(0xFF));
}

static void nano_wr_u32(uint8_t *p, uint32_t v) {
    nano_wr_u16(p, (uint16_t)(v & UINT32_C(0xFFFF)));
    nano_wr_u16(p + 2U, (uint16_t)((v >> 16U) & UINT32_C(0xFFFF)));
}

static NANO_NOINLINE int8_t nano_clamp_i8(int32_t v) {
    if (v > INT32_C(127)) {
        return (int8_t)127;
    }
    if (v < INT32_C(-127)) {
        return (int8_t)-127;
    }
    return (int8_t)v;
}

static NANO_NOINLINE int32_t nano_asr(int32_t v, uint8_t sh) {
    if (sh == UINT8_C(0)) {
        return v;
    }
    if (sh >= UINT8_C(31)) {
        return (v < INT32_C(0)) ? INT32_C(-1) : INT32_C(0);
    }
    if (v >= INT32_C(0)) {
        return (int32_t)((uint32_t)v >> sh);
    }
    return -(int32_t)(((uint32_t)(-(v + INT32_C(1))) + UINT32_C(1)) >> sh);
}

static NANO_NOINLINE int8_t nano_shr_clamp_i8(int32_t v, uint8_t sh) {
    return nano_clamp_i8(nano_asr(v, sh));
}

static uint32_t nano_row_bytes(uint16_t k, uint8_t weight_fmt) {
#if ASMIE_NANO_TQ2_ONLY
    (void)weight_fmt;
    return ((uint32_t)k + UINT32_C(3)) >> 2U;
#else
    return asmie_nano_row_bytes(k, weight_fmt);
#endif
}

static uint32_t nano_exp2_weight(int32_t diff) {
    uint32_t ud;
    uint8_t  base_w;
    if (diff <= INT32_C(0)) {
        return UINT32_C(255);
    }
    if (diff >= INT32_C(64)) {
        return UINT32_C(0);
    }
    ud     = (uint32_t)diff;
    base_w = ASMIE_NANO_FLASH_READ_U8(g_nano_exp2_lut + (ud & UINT32_C(15)));
    return (uint32_t)base_w >> (ud >> 4U);
}

/*
 * Compact 32-bit unsigned division (~46 B on Thumb-1, avoids pulling in
 * ~276 B libgcc __aeabi_uidiv on ARMv6-M Cortex-M0+!).
 */
static NANO_NOINLINE uint32_t nano_udiv32(uint32_t num, uint32_t den) {
#if defined(__ARM_ARCH_6M__)
    uint32_t q = UINT32_C(0);
    uint32_t r = UINT32_C(0);
    uint32_t bit = UINT32_C(32);
    if (den == UINT32_C(0)) {
        return UINT32_C(0);
    }
    while (bit != UINT32_C(0)) {
        bit--;
        r = (r << 1U) | ((num >> bit) & UINT32_C(1));
        if (r >= den) {
            r -= den;
            q |= (UINT32_C(1) << bit);
        }
    }
    return q;
#else
    if (den == UINT32_C(0)) {
        return UINT32_C(0);
    }
    return num / den;
#endif
}

static uint32_t nano_isqrt32(uint32_t x) {
#if ASMIE_NANO_USE_CM0PLUS_ASM
    return asmie_nano_isqrt32_cm0plus(x);
#else
    uint32_t res = UINT32_C(0);
    uint32_t bit = UINT32_C(1) << 30U;
    while (bit > x) {
        bit >>= 2U;
    }
    while (bit != UINT32_C(0)) {
        if (x >= res + bit) {
            x -= res + bit;
            res = (res >> 1U) + bit;
        } else {
            res >>= 1U;
        }
        bit >>= 2U;
    }
    return res;
#endif
}

/* Compact bitwise IEEE 802.3 CRC32 (0 B lookup table, Harvard-Flash safe). */
static uint32_t nano_crc32_flash(const uint8_t *p, uint32_t len) {
    uint32_t crc = UINT32_C(0xFFFFFFFF);
    uint32_t i;
    for (i = UINT32_C(0); i < len; i++) {
        uint8_t b;
        crc ^= (uint32_t)ASMIE_NANO_FLASH_READ_U8(p + i);
        for (b = UINT8_C(0); b < UINT8_C(8); b++) {
            uint32_t mask = (UINT32_C(0) - (crc & UINT32_C(1))) & UINT32_C(0xEDB88320);
            crc = (crc >> 1U) ^ mask;
        }
    }
    return ~crc;
}

static NANO_NOINLINE uint32_t nano_add_sat(uint32_t a, uint32_t b) {
    return (b > (UINT32_MAX - a)) ? UINT32_MAX : (a + b);
}

static NANO_NOINLINE uint32_t nano_mul_sat(uint32_t a, uint32_t b) {
    if (a != UINT32_C(0) && b > nano_udiv32(UINT32_MAX, a)) {
        return UINT32_MAX;
    }
    return a * b;
}

static NANO_NOINLINE uint32_t nano_kv_dim(const asmie_nano_hdr_t *h) {
    return (uint32_t)h->n_kv_heads * nano_udiv32((uint32_t)h->dim, (uint32_t)h->n_heads);
}

/* ============================================================================
 * 4. Header & Geometry Validation + Layout Calculation
 * ============================================================================ */

static int nano_validate_hdr(const asmie_nano_hdr_t *h) {
    uint32_t q_hd, q_gp;
    if (!h) {
        return ASMIE_NANO_ERR_INVALID_ARG;
    }
    if (h->magic != ASMIE_NANO_MAGIC) {
        return ASMIE_NANO_ERR_FORMAT;
    }
    if (h->version != ASMIE_NANO_VERSION || h->reserved != UINT16_C(0) ||
#if ASMIE_NANO_TQ2_ONLY
        h->weight_fmt != ASMIE_NANO_FMT_TQ2
#else
        (h->weight_fmt != ASMIE_NANO_FMT_TQ2 && h->weight_fmt != ASMIE_NANO_FMT_Q4)
#endif
        ) {
        return ASMIE_NANO_ERR_UNSUPPORTED;
    }
    if (h->dim < UINT16_C(4) || h->hidden < UINT16_C(4) ||
        ((h->dim | h->hidden) & UINT16_C(3)) != UINT16_C(0) ||
        h->vocab < UINT16_C(2) || !h->ctx_len ||
        !h->n_layers || !h->n_heads ||
        !h->n_kv_heads || h->n_kv_heads > h->n_heads) {
        return ASMIE_NANO_ERR_FORMAT;
    }
    q_hd = nano_udiv32((uint32_t)h->dim, (uint32_t)h->n_heads);
    q_gp = nano_udiv32((uint32_t)h->n_heads, (uint32_t)h->n_kv_heads);
    if (q_hd * (uint32_t)h->n_heads != (uint32_t)h->dim ||
        q_gp * (uint32_t)h->n_kv_heads != (uint32_t)h->n_heads ||
        q_hd < UINT32_C(2) || (q_hd & UINT32_C(1)) != UINT32_C(0)) {
        return ASMIE_NANO_ERR_FORMAT;
    }
    return ASMIE_NANO_OK;
}

/* Returns exact payload byte count, or 0 on uint32 overflow. */
static uint32_t nano_compute_layout(asmie_nano_model_t *m) {
    const asmie_nano_hdr_t *h = &m->hdr;
    uint32_t dim      = (uint32_t)h->dim;
    uint32_t hidden   = (uint32_t)h->hidden;
    uint32_t vocab    = (uint32_t)h->vocab;
    uint32_t kv_dim   = nano_kv_dim(h);
    uint32_t rb_dim   = nano_row_bytes(h->dim, h->weight_fmt);
    uint32_t rb_hid   = nano_row_bytes(h->hidden, h->weight_fmt);
    uint32_t l_stride;
    uint32_t cur      = UINT32_C(32);

    l_stride = nano_add_sat(dim * UINT32_C(2),
                            nano_mul_sat((dim + kv_dim + hidden) * UINT32_C(2), rb_dim));
    l_stride = nano_add_sat(l_stride, dim * rb_hid);

    m->off_tok_emb = cur;
    cur = nano_add_sat(cur, vocab * dim);

    m->off_layers   = cur;
    m->layer_stride = l_stride;
    cur = nano_add_sat(cur, nano_mul_sat((uint32_t)h->n_layers, l_stride));

    m->off_final_norm = cur;
    cur = nano_add_sat(cur, dim);

    if ((h->flags & ASMIE_NANO_FLAG_TIE_EMB) != UINT16_C(0)) {
        m->off_lm_head = m->off_tok_emb;
    } else {
        m->off_lm_head = cur;
        cur = nano_add_sat(cur, vocab * rb_dim);
    }

    return (cur == UINT32_MAX) ? UINT32_C(0) : (cur - UINT32_C(32));
}

/* Shared SRAM layout calculator & zero-malloc binder.
 * When ctx == NULL: returns exact required SRAM bytes (or 0 on overflow).
 * When ctx != NULL: validates sram_bytes, wipes ctx+sram, binds all slices,
 *                   and returns required bytes (or 0 on OOM/overflow). */
static uint32_t nano_sram_bind(asmie_nano_ctx_t *ctx,
                                             const asmie_nano_hdr_t *h,
                                             uint8_t *sram,
                                             uint32_t sram_bytes) {
    uint32_t dim, hidden, vocab, ctx_len, kv_plane, base, scr, total;

    dim      = (uint32_t)h->dim;
    hidden   = (uint32_t)h->hidden;
    vocab    = (uint32_t)h->vocab;
    ctx_len  = (uint32_t)h->ctx_len;
    kv_plane = nano_mul_sat((uint32_t)h->n_layers * ctx_len, nano_kv_dim(h));

    base = nano_add_sat(dim * UINT32_C(4) + hidden * UINT32_C(2),
                        nano_mul_sat(kv_plane, UINT32_C(2)));
    if (base >= (UINT32_MAX - UINT32_C(3))) {
        return UINT32_C(0);
    }
    base = (base + UINT32_C(3)) & ~UINT32_C(3);

    scr = vocab;
    if (ctx_len > scr) { scr = ctx_len; }
    if (dim > scr)     { scr = dim;     }
    if (hidden > scr)  { scr = hidden;  }
    total = nano_add_sat(base, scr * UINT32_C(4));
    if (total == UINT32_MAX) {
        return UINT32_C(0);
    }
    if (ctx) {
        uint32_t align_pad = (UINT32_C(0) - (uint32_t)(uintptr_t)sram) & UINT32_C(3);
        uint8_t *p;
        if (sram_bytes < align_pad || (sram_bytes - align_pad) < total) {
            return UINT32_C(0);
        }
        nano_wipe_bytes(ctx, (uint32_t)sizeof(*ctx));
        nano_wipe_bytes(sram, sram_bytes);
        ctx->sram       = sram;
        ctx->sram_bytes = sram_bytes;
        p = sram + align_pad;
        ctx->scratch32 = (int32_t *)(void *)(p + base);
        ctx->x    = (int8_t *)p; p += dim;
        ctx->xb   = (int8_t *)p; p += dim;
        ctx->xb2  = (int8_t *)p; p += dim;
        ctx->q    = (int8_t *)p; p += dim;
        ctx->hb   = (int8_t *)p; p += hidden;
        ctx->hb2  = (int8_t *)p; p += hidden;
        ctx->kv_k = (int8_t *)p; p += kv_plane;
        ctx->kv_v = (int8_t *)p;
    }
    return total;
}

/* ============================================================================
 * 5. Integer Microkernels (Zero-Multiply TQ2, Q4, Dot-I8, RMSNorm, RoPE, Attn)
 * ============================================================================ */

static int32_t nano_dot_i8(const int8_t *a, const int8_t *b, uint32_t n) {
#if ASMIE_NANO_USE_CM0PLUS_ASM
    return asmie_nano_dot_i8_cm0plus(a, b, n);
#elif ASMIE_NANO_USE_CM4_ASM
    return asmie_nano_dot_i8_cm4(a, b, n);
#else
    int32_t  acc = INT32_C(0);
    uint32_t i;
    for (i = UINT32_C(0); i < n; i++) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
#endif
}

static int32_t nano_dot_i8_flash(const uint8_t *w_flash, const int8_t *x, uint32_t n) {
#if defined(__AVR__)
    int32_t  acc = INT32_C(0);
    uint32_t i;
    for (i = UINT32_C(0); i < n; i++) {
        int8_t wi = (int8_t)ASMIE_NANO_FLASH_READ_U8(w_flash + i);
        acc += (int32_t)wi * (int32_t)x[i];
    }
    return acc;
#else
    return nano_dot_i8((const int8_t *)w_flash, x, n);
#endif
}

#if !(ASMIE_NANO_TQ2_ONLY && (ASMIE_NANO_USE_CM0PLUS_ASM || ASMIE_NANO_USE_CM4_ASM))
static NANO_NOINLINE void nano_gemv_raw(uint8_t fmt, int32_t *y,
                                        const uint8_t *wp, const int8_t *x,
                                        uint32_t rows, uint32_t cols) {
#if ASMIE_NANO_TQ2_ONLY
    (void)fmt;
#else
    if (fmt == ASMIE_NANO_FMT_TQ2)
#endif
    {
#if ASMIE_NANO_USE_CM0PLUS_ASM
        asmie_nano_gemv_tq2_cm0plus(y, wp, x, rows, cols);
#elif ASMIE_NANO_USE_CM4_ASM
        asmie_nano_gemv_tq2_cm4(y, wp, x, rows, cols);
#else
        uint32_t r;
        uint32_t rb = (cols + UINT32_C(3)) >> 2U;
        for (r = UINT32_C(0); r < rows; r++) {
            const uint8_t *row_p = wp + r * rb;
            int32_t acc = INT32_C(0);
            uint32_t j;
            for (j = UINT32_C(0); j < cols; j += UINT32_C(4)) {
                uint8_t packed = ASMIE_NANO_FLASH_READ_U8(row_p + (j >> 2U));
                uint32_t t;
                for (t = UINT32_C(0); t < UINT32_C(4) && (j + t) < cols; t++) {
                    uint8_t code = (uint8_t)((packed >> (t * 2U)) & UINT8_C(3));
                    if (code == UINT8_C(1)) {
                        acc += (int32_t)x[j + t];
                    } else if (code == UINT8_C(2)) {
                        acc -= (int32_t)x[j + t];
                    }
                }
            }
            y[r] = acc;
        }
#endif
    }
#if !ASMIE_NANO_TQ2_ONLY
    else {
        uint32_t r;
        uint32_t rb = (cols + UINT32_C(1)) >> 1U;
        for (r = UINT32_C(0); r < rows; r++) {
            const uint8_t *row_p = wp + r * rb;
            int32_t acc = INT32_C(0);
            uint32_t j;
            for (j = UINT32_C(0); j < cols; j++) {
                uint8_t packed = ASMIE_NANO_FLASH_READ_U8(row_p + (j >> 1U));
                int32_t nib = (int32_t)(((j & UINT32_C(1)) != UINT32_C(0))
                                            ? (packed >> 4U)
                                            : (packed & UINT8_C(0x0F)));
                if (nib >= INT32_C(8)) {
                    nib -= INT32_C(16);
                }
                acc += nib * (int32_t)x[j];
            }
            y[r] = acc;
        }
    }
#endif
}
#endif /* !(ASMIE_NANO_TQ2_ONLY && ASM) */

/*
 * 4-register-only GEMV step helper (r0-r3 on ARM, zero stack args!):
 *   mode 0 -> rows=dim,    cols=dim,    x=ctx->xb
 *   mode 1 -> rows=kv_dim, cols=dim,    x=ctx->xb
 *   mode 2 -> rows=hidden, cols=dim,    x=ctx->xb
 *   mode 3 -> rows=dim,    cols=hidden, x=ctx->hb
 *   When out == NULL: residual accumulate directly into ctx->x!
 */
static NANO_NOINLINE const uint8_t *nano_gemv_step(asmie_nano_ctx_t *ctx,
                                                   int8_t *out,
                                                   const uint8_t *wp,
                                                   uint32_t mode) {
    const asmie_nano_hdr_t *h = &ctx->model->hdr;
    const int8_t *x = (mode == UINT32_C(3)) ? ctx->hb : ctx->xb;
    uint16_t cols   = (mode == UINT32_C(3)) ? h->hidden : h->dim;
    uint16_t rows;
    uint8_t  fmt    = h->weight_fmt;
    uint8_t  shift  = h->act_shift;
    uint32_t r;

    if (mode == UINT32_C(1)) {
        rows = (uint16_t)nano_kv_dim(h);
    } else if (mode == UINT32_C(2)) {
        rows = h->hidden;
    } else {
        rows = h->dim;
    }

    if (shift == UINT8_C(0)) {
#if ASMIE_NANO_TQ2_ONLY
        shift = UINT8_C(2);
#else
        shift = (fmt == ASMIE_NANO_FMT_TQ2) ? UINT8_C(2) : UINT8_C(5);
#endif
    }
#if ASMIE_NANO_TQ2_ONLY && ASMIE_NANO_USE_CM0PLUS_ASM
    asmie_nano_gemv_tq2_cm0plus(ctx->scratch32, wp, x, (uint32_t)rows, (uint32_t)cols);
#elif ASMIE_NANO_TQ2_ONLY && ASMIE_NANO_USE_CM4_ASM
    asmie_nano_gemv_tq2_cm4(ctx->scratch32, wp, x, (uint32_t)rows, (uint32_t)cols);
#else
    nano_gemv_raw(fmt, ctx->scratch32, wp, x, (uint32_t)rows, (uint32_t)cols);
#endif
    ctx->gemv_calls++;
    for (r = UINT32_C(0); r < (uint32_t)rows; r++) {
        int8_t v = nano_shr_clamp_i8(ctx->scratch32[r], shift);
        if (!out) {
            ctx->x[r] = nano_clamp_i8((int32_t)ctx->x[r] + (int32_t)v);
        } else {
            out[r] = v;
        }
    }
    return wp + (uint32_t)rows * nano_row_bytes(cols, fmt);
}

static NANO_NOINLINE const uint8_t *nano_rmsnorm_x(asmie_nano_ctx_t *ctx,
                                                   const uint8_t *w_flash) {
    uint16_t dim    = ctx->model->hdr.dim;
    uint32_t sum_sq = UINT32_C(0);
    uint32_t inv_q14;
    uint16_t i;

    for (i = UINT16_C(0); i < dim; i++) {
        int32_t v = (int32_t)ctx->x[i];
        sum_sq += (uint32_t)(v * v);
    }
    inv_q14 = nano_udiv32(UINT32_C(16384),
                          nano_isqrt32(nano_udiv32(sum_sq, (uint32_t)dim) + UINT32_C(1)));

    for (i = UINT16_C(0); i < dim; i++) {
        int32_t w    = (int32_t)ASMIE_NANO_FLASH_READ_U8(w_flash + i);
        int32_t prod = nano_asr((int32_t)ctx->x[i] * w, UINT8_C(7));
        ctx->xb[i]   = nano_shr_clamp_i8(prod * (int32_t)inv_q14, UINT8_C(8));
    }
    return w_flash + dim;
}

static NANO_NOINLINE int32_t nano_sin_q7(uint32_t ang) {
    uint32_t a   = ang & UINT32_C(255);
    uint32_t idx = a & UINT32_C(127);
    int32_t  val;
    if (idx > UINT32_C(64)) {
        idx = UINT32_C(128) - idx;
    }
    val = (int32_t)ASMIE_NANO_FLASH_READ_U8(g_nano_sin_q7 + idx);
    return (a >= UINT32_C(128)) ? -val : val;
}

static NANO_NOINLINE void nano_rope_inplace(const asmie_nano_ctx_t *ctx,
                                            int8_t *vec,
                                            uint8_t n_heads,
                                            uint16_t head_dim) {
    uint8_t  sh  = ctx->model->hdr.rope_base_shift & UINT8_C(7);
    uint32_t pos = (uint32_t)ctx->cur_pos;
    uint8_t  h;
    uint16_t p;

    for (h = UINT8_C(0); h < n_heads; h++) {
        for (p = UINT16_C(0); p < head_dim; p = (uint16_t)(p + UINT16_C(2))) {
            uint32_t freq = UINT32_C(32) >> ((uint32_t)(p >> 1U) & UINT32_C(3));
            uint32_t ang  = (pos * freq) >> sh;
            int32_t  s    = nano_sin_q7(ang);
            int32_t  c    = nano_sin_q7(ang + UINT32_C(64));
            int32_t  v0   = (int32_t)vec[p];
            int32_t  v1   = (int32_t)vec[p + UINT16_C(1)];
            vec[p]               = nano_shr_clamp_i8(v0 * c - v1 * s, UINT8_C(7));
            vec[p + UINT16_C(1)] = nano_shr_clamp_i8(v0 * s + v1 * c, UINT8_C(7));
        }
        vec += head_dim;
    }
}

static NANO_NOINLINE void nano_attn_layer(asmie_nano_ctx_t *ctx,
                                          int8_t *k_layer,
                                          const int8_t *v_layer,
                                          uint32_t seq_len) {
    const asmie_nano_hdr_t *h = &ctx->model->hdr;
    uint16_t head_dim      = (uint16_t)nano_udiv32((uint32_t)h->dim, (uint32_t)h->n_heads);
    uint32_t kv_dim        = (uint32_t)h->n_kv_heads * (uint32_t)head_dim;
    uint8_t  kv_group_size = (uint8_t)nano_udiv32((uint32_t)h->n_heads, (uint32_t)h->n_kv_heads);
    uint8_t  head_idx;
    uint32_t kv_off  = UINT32_C(0);
    uint8_t  grp_cnt = UINT8_C(0);
    const int8_t *qh = ctx->q;
    int8_t       *outh = ctx->xb;

    nano_rope_inplace(ctx, ctx->q, h->n_heads, head_dim);
    nano_rope_inplace(ctx, k_layer + (uint32_t)ctx->cur_pos * kv_dim, h->n_kv_heads, head_dim);

    for (head_idx = UINT8_C(0); head_idx < h->n_heads; head_idx++) {
        const int8_t *kp = k_layer + kv_off;
        uint32_t t;
        int32_t  max_s = INT32_MIN;
        uint32_t sum_w = UINT32_C(0);
        uint32_t inv_sum;
        uint16_t d;

        for (t = UINT32_C(0); t < seq_len; t++) {
            int32_t sc = nano_asr(nano_dot_i8(qh, kp, head_dim), UINT8_C(6));
            kp += kv_dim;
            ctx->scratch32[t] = sc;
            if (sc > max_s) {
                max_s = sc;
            }
        }
        for (t = UINT32_C(0); t < seq_len; t++) {
            uint32_t w = nano_exp2_weight(max_s - ctx->scratch32[t]);
            ctx->scratch32[t] = (int32_t)w;
            sum_w += w;
        }
        inv_sum = nano_udiv32(UINT32_C(65536), sum_w);

        for (d = UINT16_C(0); d < head_dim; d++) {
            const int8_t *vp = v_layer + kv_off + d;
            int32_t acc = INT32_C(0);
            for (t = UINT32_C(0); t < seq_len; t++) {
                acc += ctx->scratch32[t] * (int32_t)(*vp);
                vp += kv_dim;
            }
            outh[d] = nano_shr_clamp_i8(acc * (int32_t)inv_sum, UINT8_C(16));
        }

        qh   += head_dim;
        outh += head_dim;
        if (++grp_cnt >= kv_group_size) {
            grp_cnt = UINT8_C(0);
            kv_off += head_dim;
        }
    }
}

/* ============================================================================
 * 6. Public ASMIE-NANO API Implementation (10 Frozen Functions)
 * ============================================================================ */

uint32_t asmie_nano_sram_required(const asmie_nano_hdr_t *hdr) {
    if (nano_validate_hdr(hdr) != ASMIE_NANO_OK) {
        return UINT32_C(0);
    }
    return nano_sram_bind(NULL, hdr, NULL, UINT32_C(0));
}

int asmie_nano_model_init(asmie_nano_model_t *model,
                          const uint8_t *blob,
                          uint32_t blob_bytes) {
    uint32_t expected_data;
    uint32_t expected_total;
    int      st;

    if (!model || !blob) {
        return ASMIE_NANO_ERR_INVALID_ARG;
    }
    nano_wipe_bytes(model, (uint32_t)sizeof(*model));
    if (blob_bytes < UINT32_C(32)) {
        return ASMIE_NANO_ERR_FORMAT;
    }

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    {
        uint8_t *dst = (uint8_t *)&model->hdr;
        uint32_t i;
        for (i = UINT32_C(0); i < UINT32_C(32); i++) {
            dst[i] = ASMIE_NANO_FLASH_READ_U8(blob + i);
        }
    }
#else
    model->hdr.magic           = nano_rd_u32(blob + 0U);
    model->hdr.version         = nano_rd_u16(blob + 4U);
    model->hdr.flags           = nano_rd_u16(blob + 6U);
    model->hdr.dim             = nano_rd_u16(blob + 8U);
    model->hdr.hidden          = nano_rd_u16(blob + 10U);
    model->hdr.vocab           = nano_rd_u16(blob + 12U);
    model->hdr.ctx_len         = nano_rd_u16(blob + 14U);
    model->hdr.n_layers        = ASMIE_NANO_FLASH_READ_U8(blob + 16U);
    model->hdr.n_heads         = ASMIE_NANO_FLASH_READ_U8(blob + 17U);
    model->hdr.n_kv_heads      = ASMIE_NANO_FLASH_READ_U8(blob + 18U);
    model->hdr.weight_fmt      = ASMIE_NANO_FLASH_READ_U8(blob + 19U);
    model->hdr.act_shift       = ASMIE_NANO_FLASH_READ_U8(blob + 20U);
    model->hdr.rope_base_shift = ASMIE_NANO_FLASH_READ_U8(blob + 21U);
    model->hdr.reserved        = nano_rd_u16(blob + 22U);
    model->hdr.data_bytes      = nano_rd_u32(blob + 24U);
    model->hdr.crc32           = nano_rd_u32(blob + 28U);
#endif

    st = nano_validate_hdr(&model->hdr);
    if (st != ASMIE_NANO_OK) {
        return st;
    }
    expected_data = nano_compute_layout(model);
    if (expected_data == UINT32_C(0)) {
        return ASMIE_NANO_ERR_OVERFLOW;
    }
    if (model->hdr.data_bytes != expected_data) {
        return ASMIE_NANO_ERR_FORMAT;
    }
    expected_total = nano_add_sat(UINT32_C(32), model->hdr.data_bytes);
    if (expected_total == UINT32_MAX || blob_bytes < expected_total) {
        return ASMIE_NANO_ERR_BOUNDS;
    }
    if ((model->hdr.flags & ASMIE_NANO_FLAG_HAS_CRC32) != UINT16_C(0)) {
        if (nano_crc32_flash(blob + 32U, model->hdr.data_bytes) != model->hdr.crc32) {
            return ASMIE_NANO_ERR_CORRUPT;
        }
    }

    model->blob       = blob;
    model->blob_bytes = expected_total;
    return ASMIE_NANO_OK;
}

int asmie_nano_ctx_init(asmie_nano_ctx_t *ctx,
                        const asmie_nano_model_t *model,
                        uint8_t *sram,
                        uint32_t sram_bytes) {
    if (!ctx || !model || !model->blob || !sram) {
        return ASMIE_NANO_ERR_INVALID_ARG;
    }
    if (nano_sram_bind(ctx, &model->hdr, sram, sram_bytes) == UINT32_C(0)) {
        return ASMIE_NANO_ERR_OOM;
    }
    ctx->model = model;
    return ASMIE_NANO_OK;
}

void asmie_nano_ctx_zeroize(asmie_nano_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->sram && ctx->sram_bytes != UINT32_C(0)) {
        nano_wipe_bytes(ctx->sram, ctx->sram_bytes);
    }
    ctx->cur_pos     = UINT16_C(0);
    ctx->tokens_done = UINT32_C(0);
    ctx->gemv_calls  = UINT32_C(0);
}

void asmie_nano_ctx_reset(asmie_nano_ctx_t *ctx) {
    asmie_nano_ctx_zeroize(ctx);
}

int asmie_nano_forward(asmie_nano_ctx_t *ctx,
                       uint16_t token_id,
                       int32_t *logits_out) {
    const asmie_nano_model_t *m;
    const asmie_nano_hdr_t   *h;
    const uint8_t            *wp;
    uint16_t i;
    uint32_t kv_dim, kv_layer_stride, pos, seq_len;
    uint8_t  l;
    int32_t *logits_dst;

    if (!ctx || !ctx->model || !ctx->model->blob || !ctx->x) {
        return ASMIE_NANO_ERR_INVALID_ARG;
    }
    m = ctx->model;
    h = &m->hdr;
    if (token_id >= h->vocab) {
        return ASMIE_NANO_ERR_BOUNDS;
    }

    kv_dim          = nano_kv_dim(h);
    kv_layer_stride = (uint32_t)h->ctx_len * kv_dim;
    pos             = (uint32_t)ctx->cur_pos;
    seq_len         = ctx->tokens_done + UINT32_C(1);
    if (seq_len > (uint32_t)h->ctx_len) {
        seq_len = (uint32_t)h->ctx_len;
    }

    /* 1. XIP Flash token embedding lookup into x[0..dim-1] */
    wp = m->blob + m->off_tok_emb + (uint32_t)token_id * (uint32_t)h->dim;
    for (i = UINT16_C(0); i < h->dim; i++) {
        ctx->x[i] = (int8_t)ASMIE_NANO_FLASH_READ_U8(wp + i);
    }

    /* 2. Transformer layer stack (single running Flash pointer wp) */
    {
        int8_t *k_layer = ctx->kv_k;
        int8_t *v_layer = ctx->kv_v;
        uint32_t pos_off = pos * kv_dim;
        wp = m->blob + m->off_layers;
        for (l = UINT8_C(0); l < h->n_layers; l++) {
            wp = nano_rmsnorm_x(ctx, wp);
            wp = nano_gemv_step(ctx, ctx->q, wp, UINT32_C(0));
            wp = nano_gemv_step(ctx, k_layer + pos_off, wp, UINT32_C(1));
            wp = nano_gemv_step(ctx, v_layer + pos_off, wp, UINT32_C(1));
            nano_attn_layer(ctx, k_layer, v_layer, seq_len);

            wp = nano_gemv_step(ctx, NULL, wp, UINT32_C(0));

            wp = nano_rmsnorm_x(ctx, wp);
            wp = nano_gemv_step(ctx, ctx->hb,  wp, UINT32_C(2));
            wp = nano_gemv_step(ctx, ctx->hb2, wp, UINT32_C(2));
            for (i = UINT16_C(0); i < h->hidden; i++) {
                int32_t g = (int32_t)ctx->hb[i];
                if (g <= INT32_C(0)) {
                    ctx->hb[i] = (int8_t)0;
                } else {
                    int32_t r2 = (int32_t)(((uint32_t)(g * g)) >> 7U);
                    ctx->hb[i] = nano_shr_clamp_i8(r2 * (int32_t)ctx->hb2[i], UINT8_C(7));
                }
            }
            wp = nano_gemv_step(ctx, NULL, wp, UINT32_C(3));
            k_layer += kv_layer_stride;
            v_layer += kv_layer_stride;
        }
    }

    /* 3. Final RMSNorm + LM Head integer logits */
    (void)nano_rmsnorm_x(ctx, m->blob + m->off_final_norm);
    logits_dst = logits_out ? logits_out : ctx->scratch32;

    if ((h->flags & ASMIE_NANO_FLAG_TIE_EMB) != UINT16_C(0)) {
        const uint8_t *emb = m->blob + m->off_tok_emb;
        for (i = UINT16_C(0); i < h->vocab; i++) {
            logits_dst[i] = nano_dot_i8_flash(emb, ctx->xb, h->dim);
            emb += h->dim;
        }
    } else {
#if ASMIE_NANO_TQ2_ONLY && ASMIE_NANO_USE_CM0PLUS_ASM
        asmie_nano_gemv_tq2_cm0plus(logits_dst, m->blob + m->off_lm_head,
                                    ctx->xb, h->vocab, h->dim);
#elif ASMIE_NANO_TQ2_ONLY && ASMIE_NANO_USE_CM4_ASM
        asmie_nano_gemv_tq2_cm4(logits_dst, m->blob + m->off_lm_head,
                                ctx->xb, h->vocab, h->dim);
#else
        nano_gemv_raw(h->weight_fmt, logits_dst, m->blob + m->off_lm_head,
                      ctx->xb, h->vocab, h->dim);
#endif
    }
    ctx->gemv_calls++;

    pos++;
    ctx->cur_pos = (pos >= (uint32_t)h->ctx_len) ? UINT16_C(0) : (uint16_t)pos;
    ctx->tokens_done++;
    return ASMIE_NANO_OK;
}

uint16_t asmie_nano_argmax(const int32_t *logits, uint16_t vocab) {
    uint16_t best = UINT16_C(0);
    int32_t  best_val;
    uint16_t i;
    if (!logits || vocab == UINT16_C(0)) {
        return UINT16_C(0);
    }
    best_val = logits[0];
    for (i = UINT16_C(1); i < vocab; i++) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best     = i;
        }
    }
    return best;
}

static uint32_t nano_xorshift32(uint32_t *st) {
    uint32_t x = *st;
    if (x == UINT32_C(0)) {
        x = UINT32_C(0xA51E0001);
    }
    x ^= x << 13U;
    x ^= x >> 17U;
    x ^= x << 5U;
    *st = x;
    return x;
}

uint16_t asmie_nano_sample(const int32_t *logits,
                           uint16_t vocab,
                           uint16_t top_k,
                           uint32_t *rng_state) {
    uint16_t cand_idx[16];
    int32_t  cand_val[16];
    uint16_t k, i, j;
    int32_t  max_v;
    uint32_t sum_w = UINT32_C(0);
    uint32_t r_val;
    uint32_t dummy_rng = UINT32_C(0xA51E0001);
    uint32_t *rng = rng_state ? rng_state : &dummy_rng;

    if (!logits || vocab == UINT16_C(0)) {
        return UINT16_C(0);
    }
    if (top_k <= UINT16_C(1) || vocab == UINT16_C(1)) {
        return asmie_nano_argmax(logits, vocab);
    }
    k = (top_k > UINT16_C(16)) ? UINT16_C(16) : top_k;
    if (k > vocab) {
        k = vocab;
    }

    for (i = UINT16_C(0); i < k; i++) {
        cand_idx[i] = UINT16_C(0);
        cand_val[i] = INT32_MIN;
    }
    for (i = UINT16_C(0); i < vocab; i++) {
        int32_t v = logits[i];
        if (v > cand_val[k - UINT16_C(1)]) {
            j = (uint16_t)(k - UINT16_C(1));
            while (j > UINT16_C(0) && v > cand_val[j - UINT16_C(1)]) {
                cand_val[j] = cand_val[j - UINT16_C(1)];
                cand_idx[j] = cand_idx[j - UINT16_C(1)];
                j--;
            }
            cand_val[j] = v;
            cand_idx[j] = i;
        }
    }

    max_v = cand_val[0];
    for (i = UINT16_C(0); i < k; i++) {
        uint32_t w = nano_exp2_weight(nano_asr(max_v - cand_val[i], UINT8_C(3))) + UINT32_C(1);
        cand_val[i] = (int32_t)w;
        sum_w += w;
    }
    if (sum_w == UINT32_C(0)) {
        return cand_idx[0];
    }
    {
        uint32_t rnd = nano_xorshift32(rng);
        r_val = rnd - nano_udiv32(rnd, sum_w) * sum_w;
    }
    {
        uint32_t acc = UINT32_C(0);
        for (i = UINT16_C(0); i < k; i++) {
            acc += (uint32_t)cand_val[i];
            if (r_val < acc) {
                return cand_idx[i];
            }
        }
    }
    return cand_idx[0];
}

static void nano_fill_weights(uint8_t *dst, uint32_t rows, uint32_t cols,
                              uint8_t weight_fmt, uint32_t *rng) {
    uint32_t rb = asmie_nano_row_bytes((uint16_t)cols, weight_fmt);
    uint32_t r, j;
    for (r = UINT32_C(0); r < rows; r++) {
        uint8_t *rp = dst + r * rb;
        if (weight_fmt == ASMIE_NANO_FMT_TQ2) {
            for (j = UINT32_C(0); j < rb; j++) {
                uint8_t byte_v = UINT8_C(0);
                uint32_t t;
                for (t = UINT32_C(0); t < UINT32_C(4); t++) {
                    uint32_t rv = nano_xorshift32(rng) & UINT32_C(3);
                    uint8_t code = (rv == UINT32_C(3)) ? UINT8_C(0) : (uint8_t)rv;
                    byte_v = (uint8_t)(byte_v | (uint8_t)(code << (t * 2U)));
                }
                rp[j] = byte_v;
            }
        } else {
            for (j = UINT32_C(0); j < rb; j++) {
                uint32_t rv = nano_xorshift32(rng);
                int32_t lo = (int32_t)(rv & UINT32_C(7)) - INT32_C(3);
                int32_t hi = (int32_t)((rv >> 4U) & UINT32_C(7)) - INT32_C(3);
                rp[j] = (uint8_t)(((uint32_t)lo & UINT32_C(0x0F)) |
                                  (((uint32_t)hi & UINT32_C(0x0F)) << 4U));
            }
        }
    }
}

uint32_t asmie_nano_build_demo_blob(uint8_t *out_buf,
                                    uint32_t out_cap,
                                    const asmie_nano_hdr_t *cfg,
                                    uint32_t seed) {
    asmie_nano_model_t tmp;
    uint32_t data_bytes;
    uint32_t total_bytes;
    uint32_t rng, i;
    uint8_t  l;

    nano_wipe_bytes(&tmp, (uint32_t)sizeof(tmp));
    if (cfg) {
        tmp.hdr          = *cfg;
        tmp.hdr.magic    = ASMIE_NANO_MAGIC;
        tmp.hdr.version  = ASMIE_NANO_VERSION;
        tmp.hdr.reserved = UINT16_C(0);
    } else {
        tmp.hdr.magic           = ASMIE_NANO_MAGIC;
        tmp.hdr.version         = ASMIE_NANO_VERSION;
        tmp.hdr.flags           = (uint16_t)(ASMIE_NANO_FLAG_HAS_CRC32 |
                                             ASMIE_NANO_FLAG_TIE_EMB |
                                             ASMIE_NANO_FLAG_XIP_FLASH);
        tmp.hdr.dim             = UINT16_C(16);
        tmp.hdr.hidden          = UINT16_C(32);
        tmp.hdr.vocab           = UINT16_C(64);
        tmp.hdr.ctx_len         = UINT16_C(16);
        tmp.hdr.n_layers        = UINT8_C(2);
        tmp.hdr.n_heads         = UINT8_C(2);
        tmp.hdr.n_kv_heads      = UINT8_C(2);
        tmp.hdr.weight_fmt      = ASMIE_NANO_FMT_TQ2;
    }

    if (nano_validate_hdr(&tmp.hdr) != ASMIE_NANO_OK) {
        return UINT32_C(0);
    }
    data_bytes = nano_compute_layout(&tmp);
    if (data_bytes == UINT32_C(0)) {
        return UINT32_C(0);
    }
    total_bytes = nano_add_sat(UINT32_C(32), data_bytes);
    if (total_bytes == UINT32_MAX) {
        return UINT32_C(0);
    }
    if (!out_buf) {
        return total_bytes;
    }
    if (out_cap < total_bytes) {
        return UINT32_C(0);
    }

    tmp.hdr.data_bytes = data_bytes;
    tmp.hdr.crc32      = UINT32_C(0);
    rng = (seed != UINT32_C(0)) ? seed : UINT32_C(0xA51E0300);

    {
        uint32_t n_emb = (uint32_t)tmp.hdr.vocab * (uint32_t)tmp.hdr.dim;
        for (i = UINT32_C(0); i < n_emb; i++) {
            int32_t v = (int32_t)(nano_xorshift32(&rng) & UINT32_C(127)) - INT32_C(64);
            out_buf[tmp.off_tok_emb + i] = (uint8_t)(int8_t)v;
        }
    }

    {
        uint32_t kv_dim    = nano_kv_dim(&tmp.hdr);
        uint32_t rb_dim    = asmie_nano_row_bytes(tmp.hdr.dim, tmp.hdr.weight_fmt);
        uint32_t wq_bytes  = (uint32_t)tmp.hdr.dim * rb_dim;
        uint32_t wkv_bytes = kv_dim * rb_dim;
        uint32_t wff_bytes = (uint32_t)tmp.hdr.hidden * rb_dim;

        for (l = UINT8_C(0); l < tmp.hdr.n_layers; l++) {
            uint8_t *p = out_buf + tmp.off_layers + (uint32_t)l * tmp.layer_stride;
            for (i = UINT32_C(0); i < (uint32_t)tmp.hdr.dim; i++) {
                p[i] = UINT8_C(128);
            }
            p += tmp.hdr.dim;
            nano_fill_weights(p, tmp.hdr.dim, tmp.hdr.dim, tmp.hdr.weight_fmt, &rng);       p += wq_bytes;
            nano_fill_weights(p, kv_dim, tmp.hdr.dim, tmp.hdr.weight_fmt, &rng);            p += wkv_bytes;
            nano_fill_weights(p, kv_dim, tmp.hdr.dim, tmp.hdr.weight_fmt, &rng);            p += wkv_bytes;
            nano_fill_weights(p, tmp.hdr.dim, tmp.hdr.dim, tmp.hdr.weight_fmt, &rng);       p += wq_bytes;
            for (i = UINT32_C(0); i < (uint32_t)tmp.hdr.dim; i++) {
                p[i] = UINT8_C(128);
            }
            p += tmp.hdr.dim;
            nano_fill_weights(p, tmp.hdr.hidden, tmp.hdr.dim, tmp.hdr.weight_fmt, &rng);    p += wff_bytes;
            nano_fill_weights(p, tmp.hdr.hidden, tmp.hdr.dim, tmp.hdr.weight_fmt, &rng);    p += wff_bytes;
            nano_fill_weights(p, tmp.hdr.dim, tmp.hdr.hidden, tmp.hdr.weight_fmt, &rng);
        }
    }

    for (i = UINT32_C(0); i < (uint32_t)tmp.hdr.dim; i++) {
        out_buf[tmp.off_final_norm + i] = UINT8_C(128);
    }
    if ((tmp.hdr.flags & ASMIE_NANO_FLAG_TIE_EMB) == UINT16_C(0)) {
        nano_fill_weights(out_buf + tmp.off_lm_head, tmp.hdr.vocab, tmp.hdr.dim,
                          tmp.hdr.weight_fmt, &rng);
    }
    if ((tmp.hdr.flags & ASMIE_NANO_FLAG_HAS_CRC32) != UINT16_C(0)) {
        tmp.hdr.crc32 = nano_crc32_flash(out_buf + 32U, data_bytes);
    }

    nano_wr_u32(out_buf + 0U,  tmp.hdr.magic);
    nano_wr_u16(out_buf + 4U,  tmp.hdr.version);
    nano_wr_u16(out_buf + 6U,  tmp.hdr.flags);
    nano_wr_u16(out_buf + 8U,  tmp.hdr.dim);
    nano_wr_u16(out_buf + 10U, tmp.hdr.hidden);
    nano_wr_u16(out_buf + 12U, tmp.hdr.vocab);
    nano_wr_u16(out_buf + 14U, tmp.hdr.ctx_len);
    out_buf[16] = tmp.hdr.n_layers;
    out_buf[17] = tmp.hdr.n_heads;
    out_buf[18] = tmp.hdr.n_kv_heads;
    out_buf[19] = tmp.hdr.weight_fmt;
    out_buf[20] = tmp.hdr.act_shift;
    out_buf[21] = tmp.hdr.rope_base_shift;
    nano_wr_u16(out_buf + 22U, tmp.hdr.reserved);
    nano_wr_u32(out_buf + 24U, tmp.hdr.data_bytes);
    nano_wr_u32(out_buf + 28U, tmp.hdr.crc32);
    return total_bytes;
}

const char *asmie_nano_backend_name(void) {
#if ASMIE_NANO_USE_CM0PLUS_ASM
#  if defined(__ARM_ARCH_6M__)
    return "nano-cm0plus-thumb1-tq2";
#  else
    return "nano-cm3-thumb1-tq2";
#  endif
#elif ASMIE_NANO_USE_CM4_ASM
    return "nano-cm4-dsp-tq2";
#elif defined(__AVR__)
    return "nano-avr8-progmem-tq2";
#elif defined(__riscv)
    return "nano-riscv-int8-tq2";
#else
    return "nano-c99-int8-tq2";
#endif
}
