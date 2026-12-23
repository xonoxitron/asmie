/*
 * ASMIE - Assembly Inference Engine
 * dtype.c - Tensor Dtype Metadata & Row Stride Calculations
 *
 * Strictly freestanding ISO C99 (zero libc dependencies).
 */

#include "asmie/asmie_types.h"

static const asmie_dtype_info_t g_dtype_table[ASMIE_DTYPE_COUNT] = {
    /* ASMIE_DTYPE_F32 */         { "f32",         1U,                   4U,   0U },
    /* ASMIE_DTYPE_F16 */         { "f16",         1U,                   2U,   0U },
    /* ASMIE_DTYPE_BF16 */        { "bf16",        1U,                   2U,   0U },
    /* ASMIE_DTYPE_Q8_0 */        { "q8_0",        ASMIE_QK_Q8_0,       34U,   1U },
    /* ASMIE_DTYPE_Q4_0 */        { "q4_0",        ASMIE_QK_Q4_0,       18U,   1U },
    /* ASMIE_DTYPE_Q4_1 */        { "q4_1",        ASMIE_QK_Q4_1,       20U,   1U },
    /* ASMIE_DTYPE_Q4_K */        { "q4_k",        ASMIE_QK_Q4_K,      144U,   1U },
    /* ASMIE_DTYPE_Q6_K */        { "q6_k",        ASMIE_QK_Q6_K,      210U,   1U },
    /* ASMIE_DTYPE_Q8_K */        { "q8_k",        ASMIE_QK_Q8_K,      292U,   1U },
    /* ASMIE_DTYPE_TQ1_58 */      { "tq1_58",      ASMIE_QK_TQ1_58,     34U,   1U },
    /* ASMIE_DTYPE_TQ1_58_TILE */ { "tq1_58_tile", ASMIE_TILE_M_TQ1_58 * ASMIE_QK_TQ1_58, 544U, 1U },
    /* ASMIE_DTYPE_TQ1_0 */       { "tq1_0",       ASMIE_QK_TQ1_0,      54U,   1U },
    /* ASMIE_DTYPE_TQ2_0 */       { "tq2_0",       ASMIE_QK_TQ2_0,      66U,   1U },
    /* ASMIE_DTYPE_I8 */          { "i8",          1U,                   1U,   0U },
    /* ASMIE_DTYPE_I16 */         { "i16",         1U,                   2U,   0U },
    /* ASMIE_DTYPE_I32 */         { "i32",         1U,                   4U,   0U },
    /* ASMIE_DTYPE_U8 */          { "u8",          1U,                   1U,   0U },
    /* ASMIE_DTYPE_MXFP4 */       { "mxfp4",       ASMIE_QK_MXFP4,      17U,   1U }
};

static const asmie_dtype_info_t g_dtype_unknown = { "unknown", 1U, 0U, 0U };

const asmie_dtype_info_t *asmie_dtype_info(asmie_dtype_t dtype) {
    if ((uint32_t)dtype >= (uint32_t)ASMIE_DTYPE_COUNT) {
        return &g_dtype_unknown;
    }
    return &g_dtype_table[(uint32_t)dtype];
}

const char *asmie_dtype_name(asmie_dtype_t dtype) {
    return asmie_dtype_info(dtype)->name;
}

size_t asmie_dtype_row_bytes(asmie_dtype_t dtype, size_t n_elems) {
    const asmie_dtype_info_t *info = asmie_dtype_info(dtype);
    if (info->type_size == 0U || n_elems == 0U) {
        return 0U;
    }
    size_t ts = (size_t)info->type_size;
    if (info->block_size <= 1U) {
        if (n_elems > (~(size_t)0U) / ts) {
            return 0U;
        }
        return n_elems * ts;
    }
    size_t blk = (size_t)info->block_size;
    size_t n_blocks = (n_elems / blk) + ((n_elems % blk) != 0U ? 1U : 0U);
    if (n_blocks > (~(size_t)0U) / ts) {
        return 0U;
    }
    return n_blocks * ts;
}
