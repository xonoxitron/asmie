/*
 * ASMIE - Assembly Inference Engine
 * asmie_types.h - Tensor Dtypes, Packed Quantization Blocks & Exact ABI Layouts
 *
 * All quantization block structs are 100% naturally aligned with ZERO hidden
 * padding across 32-bit and 64-bit targets, and compile-time asserted with
 * ASMIE_STATIC_ASSERT for byte-exact synchronization with assembly microkernels
 * and zero-copy GGUF / .asmie Flash-XIP mmap execution.
 */

#ifndef ASMIE_TYPES_H
#define ASMIE_TYPES_H

#include "asmie_platform.h"

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * 1. Scalar Half-Precision Types & Freestanding C99 Bit-Exact Conversions
 * ============================================================================ */

typedef uint16_t asmie_f16_t;  /* IEEE 754 binary16 */
typedef uint16_t asmie_bf16_t; /* Brain Float 16 (top 16 bits of IEEE binary32) */

ASMIE_INLINE float asmie_bits_to_f32(uint32_t u) {
    union {
        uint32_t u;
        float    f;
    } cvt;
    cvt.u = u;
    return cvt.f;
}

ASMIE_INLINE uint32_t asmie_f32_to_bits(float f) {
    union {
        uint32_t u;
        float    f;
    } cvt;
    cvt.f = f;
    return cvt.u;
}

/* Freestanding IEEE 754 binary16 -> binary32 conversion (zero libc/math.h). */
ASMIE_INLINE float asmie_f16_to_f32(asmie_f16_t h) {
    uint32_t sign = (uint32_t)(h & UINT16_C(0x8000)) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & UINT32_C(0x1F);
    uint32_t mant = (uint32_t)(h & UINT16_C(0x03FF));

    if (exp == 0U) {
        if (mant == 0U) {
            return asmie_bits_to_f32(sign);
        }
        /* Normalize subnormal binary16 */
        exp = 1U;
        while ((mant & UINT32_C(0x0400)) == 0U) {
            mant <<= 1;
            exp--;
        }
        mant &= UINT32_C(0x03FF);
        return asmie_bits_to_f32(sign | ((exp + 112U) << 23) | (mant << 13));
    }
    if (exp == 31U) {
        /* Inf or NaN */
        return asmie_bits_to_f32(sign | UINT32_C(0x7F800000) | (mant << 13));
    }
    return asmie_bits_to_f32(sign | ((exp + 112U) << 23) | (mant << 13));
}

/* Freestanding IEEE 754 binary32 -> binary16 conversion (round-to-nearest-even). */
ASMIE_INLINE asmie_f16_t asmie_f32_to_f16(float f) {
    uint32_t bits = asmie_f32_to_bits(f);
    uint32_t sign = (bits >> 16) & UINT32_C(0x8000);
    uint32_t exp  = (bits >> 23) & UINT32_C(0xFF);
    uint32_t mant = bits & UINT32_C(0x007FFFFF);

    if (exp == 0xFFU) {
        /* Inf or NaN */
        uint32_t nan_mant = (mant != 0U) ? ((mant >> 13) | UINT32_C(0x0200)) : 0U;
        return (asmie_f16_t)(sign | UINT32_C(0x7C00) | nan_mant);
    }

    int32_t new_exp = (int32_t)exp - 112;
    if (new_exp >= 31) {
        return (asmie_f16_t)(sign | UINT32_C(0x7C00)); /* Overflow -> Inf */
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return (asmie_f16_t)sign; /* Underflow -> signed zero */
        }
        mant |= UINT32_C(0x00800000);
        uint32_t shift = (uint32_t)(14 - new_exp);
        uint32_t half  = UINT32_C(1) << (shift - 1U);
        uint32_t round_tie = (mant >> shift) & 1U;
        uint32_t sub   = (mant + (half - 1U) + round_tie) >> shift;
        return (asmie_f16_t)(sign | sub);
    }

    /* Round-to-nearest-even for normal values */
    uint32_t rounded = mant + UINT32_C(0x00000FFF) + ((mant >> 13) & 1U);
    if ((rounded & UINT32_C(0x00800000)) != 0U) {
        rounded = 0U;
        new_exp++;
        if (new_exp >= 31) {
            return (asmie_f16_t)(sign | UINT32_C(0x7C00));
        }
    }
    return (asmie_f16_t)(sign | ((uint32_t)new_exp << 10) | (rounded >> 13));
}

ASMIE_INLINE float asmie_bf16_to_f32(asmie_bf16_t b) {
    return asmie_bits_to_f32((uint32_t)b << 16);
}

ASMIE_INLINE asmie_bf16_t asmie_f32_to_bf16(float f) {
    uint32_t u = asmie_f32_to_bits(f);
    if ((u & UINT32_C(0x7FFFFFFF)) > UINT32_C(0x7F800000)) {
        return (asmie_bf16_t)((u >> 16) | UINT32_C(0x0040)); /* Quiet NaN */
    }
    /* Round-to-nearest-even */
    uint32_t rounding_bias = UINT32_C(0x00007FFF) + ((u >> 16) & 1U);
    return (asmie_bf16_t)((u + rounding_bias) >> 16);
}

/* Freestanding OCP MX v1.0 E8M0 unsigned exponent -> IEEE binary32: 2^(e - 127). */
ASMIE_INLINE float asmie_e8m0_to_f32(uint8_t e) {
    if (e == UINT8_C(0)) {
        return asmie_bits_to_f32(UINT32_C(0x00400000)); /* 2^-127 binary32 subnormal */
    }
    if (e == UINT8_C(0xFF)) {
        return asmie_bits_to_f32(UINT32_C(0x7FC00000)); /* OCP MX v1.0 NaN */
    }
    return asmie_bits_to_f32((uint32_t)e << 23);
}

/* Freestanding OCP MX v1.0 FP4 E2M1 nibble (1 sign, 2 exp, 1 mant) -> IEEE binary32. */
ASMIE_INLINE float asmie_fp4_e2m1_to_f32(uint8_t nib) {
    static const float k_e2m1_lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return k_e2m1_lut[nib & UINT8_C(0x0F)];
}

/* ============================================================================
 * 2. Tensor Element / Quantization Dtype Enumeration
 * ============================================================================ */

typedef enum asmie_dtype_e {
    ASMIE_DTYPE_F32         = 0,  /* 32-bit IEEE float (1 elem = 4B) */
    ASMIE_DTYPE_F16         = 1,  /* 16-bit IEEE binary16 (1 elem = 2B) */
    ASMIE_DTYPE_BF16        = 2,  /* 16-bit bfloat16 (1 elem = 2B) */
    ASMIE_DTYPE_Q8_0        = 3,  /* GGML Q8_0 (32 elem = 34B) */
    ASMIE_DTYPE_Q4_0        = 4,  /* GGML Q4_0 (32 elem = 18B) */
    ASMIE_DTYPE_Q4_1        = 5,  /* GGML Q4_1 (32 elem = 20B) */
    ASMIE_DTYPE_Q4_K        = 6,  /* GGML Q4_K super-block (256 elem = 144B) */
    ASMIE_DTYPE_Q6_K        = 7,  /* GGML Q6_K super-block (256 elem = 210B) */
    ASMIE_DTYPE_Q8_K        = 8,  /* GGML Q8_K activation super-block (256 elem = 292B) */
    ASMIE_DTYPE_TQ1_58      = 9,  /* ASMIE T-MAC/BitNet row-major ternary (128 elem = 34B) */
    ASMIE_DTYPE_TQ1_58_TILE = 10, /* ASMIE T-MAC 16x128 LUT compute tile (2048 elem = 544B) */
    ASMIE_DTYPE_TQ1_0       = 11, /* GGUF TQ1_0 base-3 ternary storage (256 elem = 54B) */
    ASMIE_DTYPE_TQ2_0       = 12, /* GGUF TQ2_0 2-bit ternary storage (256 elem = 66B) */
    ASMIE_DTYPE_I8          = 13, /* Raw signed int8 (per-token KV cache / embeddings) */
    ASMIE_DTYPE_I16         = 14,
    ASMIE_DTYPE_I32         = 15,
    ASMIE_DTYPE_U8          = 16,
    ASMIE_DTYPE_MXFP4       = 17, /* OCP MX v1.0 FP4 E2M1 + E8M0 scale (32 elem = 17B) */
    ASMIE_DTYPE_COUNT       = 18
} asmie_dtype_t;

/* ============================================================================
 * 3. Quantization Block Constants & Exact Assembly-Matched Layouts
 * ============================================================================ */

#define ASMIE_QK_Q8_0         32U
#define ASMIE_QK_Q4_0         32U
#define ASMIE_QK_Q4_1         32U
#define ASMIE_QK_K            256U
#define ASMIE_QK_Q4_K         ASMIE_QK_K
#define ASMIE_QK_Q6_K         ASMIE_QK_K
#define ASMIE_QK_Q8_K         ASMIE_QK_K
#define ASMIE_QK_TQ1_58       128U
#define ASMIE_TILE_M_TQ1_58   16U
#define ASMIE_QK_TQ1_0        256U
#define ASMIE_QK_TQ2_0        256U
#define ASMIE_QK_MXFP4        32U

/*
 * Q8_0 (GGML-exact, 32 weights, 34 bytes):
 *   x[i] = f16_to_f32(d) * qs[i],  i in 0..31
 */
typedef struct asmie_block_q8_0_s {
    asmie_f16_t d;      /* +0  : FP16 delta scale */
    int8_t      qs[32]; /* +2  : 32 signed 8-bit quants */
} asmie_block_q8_0_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_q8_0_t) == 34, block_q8_0_size_34);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q8_0_t, d) == 0, block_q8_0_d_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q8_0_t, qs) == 2, block_q8_0_qs_off);

/*
 * Q4_0 (GGML-exact, 32 weights, 18 bytes):
 *   Split-half nibble layout:
 *     w[j]      = ((int)(qs[j] & 0x0F) - 8) * f16_to_f32(d),  j in 0..15
 *     w[j + 16] = ((int)(qs[j] >> 4)   - 8) * f16_to_f32(d),  j in 0..15
 */
typedef struct asmie_block_q4_0_s {
    asmie_f16_t d;      /* +0  : FP16 delta scale */
    uint8_t     qs[16]; /* +2  : 32 4-bit unsigned nibbles (bias -8) */
} asmie_block_q4_0_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_q4_0_t) == 18, block_q4_0_size_18);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q4_0_t, d) == 0, block_q4_0_d_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q4_0_t, qs) == 2, block_q4_0_qs_off);

/*
 * Q4_1 (GGML-exact, 32 weights, 20 bytes):
 *   w[j]      = (qs[j] & 0x0F) * f16_to_f32(d) + f16_to_f32(m),  j in 0..15
 *   w[j + 16] = (qs[j] >> 4)   * f16_to_f32(d) + f16_to_f32(m),  j in 0..15
 */
typedef struct asmie_block_q4_1_s {
    asmie_f16_t d;      /* +0  : FP16 delta scale */
    asmie_f16_t m;      /* +2  : FP16 min offset */
    uint8_t     qs[16]; /* +4  : 32 4-bit unsigned nibbles */
} asmie_block_q4_1_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_q4_1_t) == 20, block_q4_1_size_20);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q4_1_t, m) == 2, block_q4_1_m_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q4_1_t, qs) == 4, block_q4_1_qs_off);

/*
 * Q4_K (GGML-exact super-block, 256 weights = 8 sub-blocks of 32, 144 bytes):
 *   6-bit packed scales & mins for 8 sub-blocks in `scales[12]`.
 */
typedef struct asmie_block_q4_k_s {
    asmie_f16_t d;          /* +0  : Super-block scale for quantized scales */
    asmie_f16_t dmin;       /* +2  : Super-block scale for quantized mins */
    uint8_t     scales[12]; /* +4  : 8x 6-bit scales + 8x 6-bit mins */
    uint8_t     qs[128];    /* +16 : 256x 4-bit quants */
} asmie_block_q4_k_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_q4_k_t) == 144, block_q4_k_size_144);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q4_k_t, dmin) == 2, block_q4_k_dmin_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q4_k_t, scales) == 4, block_q4_k_scales_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q4_k_t, qs) == 16, block_q4_k_qs_off);

/*
 * Q6_K (GGML-exact super-block, 256 weights = 16 sub-blocks of 16, 210 bytes):
 *   6-bit signed quants split into `ql[128]` (low 4 bits) and `qh[64]` (high 2 bits).
 */
typedef struct asmie_block_q6_k_s {
    uint8_t     ql[128];    /* +0   : Lower 4 bits of 256 quants */
    uint8_t     qh[64];     /* +128 : Upper 2 bits of 256 quants */
    int8_t      scales[16]; /* +192 : Signed 8-bit scales for 16 sub-blocks */
    asmie_f16_t d;          /* +208 : Super-block FP16 scale */
} asmie_block_q6_k_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_q6_k_t) == 210, block_q6_k_size_210);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q6_k_t, qh) == 128, block_q6_k_qh_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q6_k_t, scales) == 192, block_q6_k_scales_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q6_k_t, d) == 208, block_q6_k_d_off);

/*
 * Q8_K (GGML-exact super-block for Q4_K/Q6_K fast dot products, 256 elems, 292 bytes):
 *   `bsums[j]` stores sum of `qs[16*j .. 16*j+15]` for fast K-quant min-term dots.
 */
typedef struct asmie_block_q8_k_s {
    float   d;          /* +0   : FP32 delta scale */
    int8_t  qs[256];    /* +4   : 256 signed 8-bit quants */
    int16_t bsums[16];  /* +260 : Sub-block sums of 16 elements */
} asmie_block_q8_k_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_q8_k_t) == 292, block_q8_k_size_292);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q8_k_t, qs) == 4, block_q8_k_qs_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_q8_k_t, bsums) == 260, block_q8_k_bsums_off);

/*
 * TQ1_58 Row-Major Block (ASMIE T-MAC / BitNet b1.58 TL1 Pair-Ternary, 128 weights, 34 bytes):
 *   Ternary weight w in {-1, 0, +1} -> t = w + 1 in {0, 1, 2}.
 *   Pair (w0, w1) -> 4-bit nibble index idx = 3*t0 + t1 in [0..8].
 *   Split-half nibble layout (matching Q4_0):
 *     qs[j] & 0x0F -> pair j      covering weights (2j,    2j+1)   for j in 0..31
 *     qs[j] >> 4   -> pair j + 32 covering weights (2j+64, 2j+65)  for j in 0..31
 *   2.125 bits/weight; divides all power-of-2 LLM dimensions cleanly (128 | K).
 */
typedef struct asmie_block_tq1_58_s {
    asmie_f16_t d;      /* +0  : FP16 weight scale */
    uint8_t     qs[32]; /* +2  : 64 pair-ternary nibbles (128 ternary weights) */
} asmie_block_tq1_58_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_tq1_58_t) == 34, block_tq1_58_size_34);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_tq1_58_t, d) == 0, block_tq1_58_d_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_tq1_58_t, qs) == 2, block_tq1_58_qs_off);

/*
 * TQ1_58 Compute Tile (16 rows x 128 cols = 2048 weights, 544 bytes, 32B multiple):
 *   Pre-interleaved for single-instruction vpshufb (AVX2) / tbl (NEON) /
 *   i8x16.swizzle (WASM) / vrgather.vv (RVV) / scalar LUT (Cortex-M) execution!
 *
 *   For group g in 0..15 (covering activation pairs 4g, 4g+1, 4g+2, 4g+3):
 *     qs[g][r]      (r=0..15): lo nibble = row r pair (4g),   hi nibble = row r pair (4g+2)
 *     qs[g][16 + r] (r=0..15): lo nibble = row r pair (4g+1), hi nibble = row r pair (4g+3)
 *
 *   Every 16-row tile is 544 bytes = 17 * 32B (naturally 32B-aligned in arrays).
 */
typedef struct asmie_tile_tq1_58_s {
    asmie_f16_t d[16];      /* +0  : 16 FP16 row scales (32 bytes) */
    uint8_t     qs[16][32]; /* +32 : 16 pair-groups x 32 bytes (512 bytes) */
} asmie_tile_tq1_58_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_tile_tq1_58_t) == 544, tile_tq1_58_size_544);
ASMIE_STATIC_ASSERT(offsetof(asmie_tile_tq1_58_t, d) == 0, tile_tq1_58_d_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_tile_tq1_58_t, qs) == 32, tile_tq1_58_qs_off);

/*
 * TQ1_58 Dynamic Activation LUT Block (produced by lut_build_tq1_58 for 128 inputs,
 * 1056 bytes = 33 * 32B):
 *   Activations x[0..127] quantized to 7-bit signed q[i] in [-63, +63] with scale d = absmax / 63.0f.
 *   Guarantees |q_a +/- q_b| <= 126 <= 127 (zero int8 LUT overflow) and
 *   sum of 64 pairs <= 8064 < 32767 (zero int16 accumulator overflow).
 *   For pair p in 0..63 with (a = q[2p], b = q[2p+1]):
 *     lut[p][0..8]  = {-a-b, -a, -a+b, -b, 0, +b, +a-b, +a, +a+b}
 *     lut[p][9..15] = {0, 0, 0, 0, 0, 0, 0}
 */
typedef struct asmie_lut_block_tq1_58_s {
    int8_t  lut[64][16]; /* +0    : 64x 16-byte SIMD LUTs (1024 bytes) */
    float   d;           /* +1024 : Activation dequant scale (absmax / 63.0f) */
    float   sum_x;       /* +1028 : Reserved / sum of quantized activations */
    uint8_t pad[24];     /* +1032 : Pad to exact 32-byte multiple (1056B) */
} asmie_lut_block_tq1_58_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_lut_block_tq1_58_t) == 1056, lut_tq1_58_size_1056);
ASMIE_STATIC_ASSERT(offsetof(asmie_lut_block_tq1_58_t, lut) == 0, lut_tq1_58_lut_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_lut_block_tq1_58_t, d) == 1024, lut_tq1_58_d_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_lut_block_tq1_58_t, sum_x) == 1028, lut_tq1_58_sum_off);

/*
 * GGUF Ternary Storage Interop Blocks (TQ1_0 & TQ2_0, 256 weights each):
 */
typedef struct asmie_block_tq1_0_s {
    uint8_t     qs[48]; /* +0  : Base-3 packed 5 weights/byte (240 weights) */
    uint8_t     qh[4];  /* +48 : Base-3 packed remaining 16 weights */
    asmie_f16_t d;      /* +52 : FP16 scale */
} asmie_block_tq1_0_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_tq1_0_t) == 54, block_tq1_0_size_54);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_tq1_0_t, qh) == 48, block_tq1_0_qh_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_tq1_0_t, d) == 52, block_tq1_0_d_off);

typedef struct asmie_block_tq2_0_s {
    uint8_t     qs[64]; /* +0  : 2-bit packed ternary (4 weights/byte) */
    asmie_f16_t d;      /* +64 : FP16 scale */
} asmie_block_tq2_0_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_tq2_0_t) == 66, block_tq2_0_size_66);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_tq2_0_t, d) == 64, block_tq2_0_d_off);

/*
 * OCP MXFP4 Microscaling Block (OCP MX v1.0 / GGUF-exact, 32 weights, 17 bytes):
 *   Split-half nibble layout (matching Q4_0 and GGUF GGML_TYPE_MXFP4):
 *     w[j]      = asmie_fp4_e2m1_to_f32(qs[j] & 0x0F) * asmie_e8m0_to_f32(e),  j in 0..15
 *     w[j + 16] = asmie_fp4_e2m1_to_f32(qs[j] >> 4)   * asmie_e8m0_to_f32(e),  j in 0..15
 */
typedef struct asmie_block_mxfp4_s {
    uint8_t e;      /* +0 : E8M0 shared exponent (scale = 2^(e - 127)) */
    uint8_t qs[16]; /* +1 : 32 packed FP4 E2M1 nibbles (lo=qs[j]&0xF, hi=qs[j]>>4) */
} asmie_block_mxfp4_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_block_mxfp4_t) == 17, block_mxfp4_size_17);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_mxfp4_t, e) == 0, block_mxfp4_e_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_block_mxfp4_t, qs) == 1, block_mxfp4_qs_off);

/* ============================================================================
 * 4. Dtype Metadata Queries
 * ============================================================================ */

ASMIE_INLINE uint32_t asmie_dtype_block_size(asmie_dtype_t dtype) {
    switch (dtype) {
        case ASMIE_DTYPE_F32:         return 1U;
        case ASMIE_DTYPE_F16:         return 1U;
        case ASMIE_DTYPE_BF16:        return 1U;
        case ASMIE_DTYPE_Q8_0:        return ASMIE_QK_Q8_0;
        case ASMIE_DTYPE_Q4_0:        return ASMIE_QK_Q4_0;
        case ASMIE_DTYPE_Q4_1:        return ASMIE_QK_Q4_1;
        case ASMIE_DTYPE_Q4_K:        return ASMIE_QK_Q4_K;
        case ASMIE_DTYPE_Q6_K:        return ASMIE_QK_Q6_K;
        case ASMIE_DTYPE_Q8_K:        return ASMIE_QK_Q8_K;
        case ASMIE_DTYPE_TQ1_58:      return ASMIE_QK_TQ1_58;
        case ASMIE_DTYPE_TQ1_58_TILE: return ASMIE_TILE_M_TQ1_58 * ASMIE_QK_TQ1_58;
        case ASMIE_DTYPE_TQ1_0:       return ASMIE_QK_TQ1_0;
        case ASMIE_DTYPE_TQ2_0:       return ASMIE_QK_TQ2_0;
        case ASMIE_DTYPE_I8:          return 1U;
        case ASMIE_DTYPE_I16:         return 1U;
        case ASMIE_DTYPE_I32:         return 1U;
        case ASMIE_DTYPE_U8:          return 1U;
        case ASMIE_DTYPE_MXFP4:       return ASMIE_QK_MXFP4;
        case ASMIE_DTYPE_COUNT:
        default:                      return 1U;
    }
}

ASMIE_INLINE uint32_t asmie_dtype_block_bytes(asmie_dtype_t dtype) {
    switch (dtype) {
        case ASMIE_DTYPE_F32:         return 4U;
        case ASMIE_DTYPE_F16:         return 2U;
        case ASMIE_DTYPE_BF16:        return 2U;
        case ASMIE_DTYPE_Q8_0:        return 34U;
        case ASMIE_DTYPE_Q4_0:        return 18U;
        case ASMIE_DTYPE_Q4_1:        return 20U;
        case ASMIE_DTYPE_Q4_K:        return 144U;
        case ASMIE_DTYPE_Q6_K:        return 210U;
        case ASMIE_DTYPE_Q8_K:        return 292U;
        case ASMIE_DTYPE_TQ1_58:      return 34U;
        case ASMIE_DTYPE_TQ1_58_TILE: return 544U;
        case ASMIE_DTYPE_TQ1_0:       return 54U;
        case ASMIE_DTYPE_TQ2_0:       return 66U;
        case ASMIE_DTYPE_I8:          return 1U;
        case ASMIE_DTYPE_I16:         return 2U;
        case ASMIE_DTYPE_I32:         return 4U;
        case ASMIE_DTYPE_U8:          return 1U;
        case ASMIE_DTYPE_MXFP4:       return 17U;
        case ASMIE_DTYPE_COUNT:
        default:                      return 0U;
    }
}

typedef struct asmie_dtype_info_s {
    const char *name;
    uint32_t    block_size; /* Logical elements per block (1 for scalar dtypes) */
    uint32_t    type_size;  /* Byte size per block */
    uint32_t    is_quant;   /* 1 if block-quantized, 0 if scalar */
} asmie_dtype_info_t;

ASMIE_API const asmie_dtype_info_t *asmie_dtype_info(asmie_dtype_t dtype);
ASMIE_API const char               *asmie_dtype_name(asmie_dtype_t dtype);
ASMIE_API size_t                    asmie_dtype_row_bytes(asmie_dtype_t dtype, size_t n_elems);

/* ============================================================================
 * 5. Tensor Descriptor (Zero-Copy XIP / Mmap / Out-of-Core Streamable)
 * ============================================================================ */

#define ASMIE_TENSOR_FLAG_XIP        (UINT32_C(1) << 0) /* Direct ROM/Flash pointer */
#define ASMIE_TENSOR_FLAG_STREAM     (UINT32_C(1) << 1) /* Load on-demand via io_offset */
#define ASMIE_TENSOR_FLAG_LUT_TILED  (UINT32_C(1) << 2) /* Pre-packed 16x128 TQ1_58 tiles */
#define ASMIE_TENSOR_FLAG_TRANSPOSED (UINT32_C(1) << 3) /* Logical transpose view */
#define ASMIE_TENSOR_FLAG_VIEW       (UINT32_C(1) << 4) /* Aliases another tensor's storage */

typedef struct asmie_tensor_s {
    asmie_dtype_t dtype;
    uint32_t      n_dims;    /* 0 = uninitialized/absent, 1..4 = active */
    uint32_t      ne[4];     /* Element counts (ne[0] innermost / K dim) */
    size_t        nb[4];     /* Byte strides (nb[1] = row stride in bytes) */
    uint32_t      flags;     /* ASMIE_TENSOR_FLAG_* */
    uint32_t      reserved;
    void         *data;      /* Direct pointer (RAM/mmap/Flash XIP) or NULL if stream-only */
    uint64_t      io_offset; /* Byte offset in model's asmie_io_t for streaming */
    uint64_t      io_bytes;  /* Total byte footprint of payload */
} asmie_tensor_t;

ASMIE_INLINE int asmie_tensor_is_valid(const asmie_tensor_t *t) {
    return (t != NULL) && (t->n_dims > 0U) &&
           ((t->data != NULL) || ((t->flags & ASMIE_TENSOR_FLAG_STREAM) != 0U));
}

ASMIE_EXTERN_C_END

#endif /* ASMIE_TYPES_H */
