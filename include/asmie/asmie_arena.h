/*
 * ASMIE - Assembly Inference Engine
 * asmie_arena.h - Zero-Malloc Deterministic Arena & Static-Liveness Memory Planner
 *
 * Designed for deterministic, zero-heap-fragmentation execution across both:
 *   - Bare-metal MCUs (<32KB static SRAM buffers, zero malloc/free)
 *   - High-throughput server inference (64B-aligned cacheline/SIMD workspaces)
 */

#ifndef ASMIE_ARENA_H
#define ASMIE_ARENA_H

#include "asmie_platform.h"

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * 1. Alignment Utilities
 * ============================================================================ */

ASMIE_INLINE int asmie_is_pow2(size_t value) {
    return (value != 0U) && ((value & (value - 1U)) == 0U);
}

/*
 * Overflow-safe upward alignment.
 * Saturates to ~(size_t)0U instead of wrapping around if value + align - 1
 * would exceed SIZE_MAX. Handles both power-of-2 (fast bitmask) and arbitrary
 * positive alignments safely.
 */
ASMIE_INLINE size_t asmie_align_up(size_t value, size_t align) {
    size_t mask;
    size_t rem;
    if (align <= 1U) {
        return value;
    }
    if ((align & (align - 1U)) == 0U) {
        mask = align - 1U;
        if (value > (~(size_t)0U) - mask) {
            return ~(size_t)0U;
        }
        return (value + mask) & ~mask;
    }
    rem = value % align;
    if (rem == 0U) {
        return value;
    }
    mask = align - rem;
    if (value > (~(size_t)0U) - mask) {
        return ~(size_t)0U;
    }
    return value + mask;
}

/* ============================================================================
 * 2. Zero-Malloc Bump Arena Allocator
 * ============================================================================ */

#define ASMIE_ARENA_FLAG_OWNS_MEMORY (UINT32_C(1) << 0)
#define ASMIE_ARENA_FLAG_ZERO_ON_RESET (UINT32_C(1) << 1)

typedef struct asmie_arena_s {
    uint8_t *base;       /* Backing buffer base pointer */
    size_t   capacity;   /* Total backing capacity in bytes */
    size_t   offset;     /* Current bump offset in bytes */
    size_t   high_water; /* Peak offset observed since init */
    uint32_t flags;      /* ASMIE_ARENA_FLAG_* */
    uint32_t reserved;
} asmie_arena_t;

typedef struct asmie_arena_mark_s {
    size_t offset;
} asmie_arena_mark_t;

/*
 * Initialize an arena over a caller-owned backing buffer (stack, static SRAM,
 * or heap/mmap allocation). Performs zero dynamic allocations.
 */
ASMIE_API asmie_status_t asmie_arena_init(asmie_arena_t *arena, void *buffer,
                                          size_t capacity_bytes);

/*
 * Allocate `size_bytes` aligned to `align` (must be power of 2, or 0 for
 * default alignment). Returns NULL if insufficient space remains.
 */
ASMIE_API void *asmie_arena_alloc(asmie_arena_t *arena, size_t size_bytes, size_t align);

/* Same as asmie_arena_alloc(), but zero-initializes the returned region. */
ASMIE_API void *asmie_arena_calloc(asmie_arena_t *arena, size_t size_bytes, size_t align);

/* Save and restore scoped scratchpad regions in O(1). */
ASMIE_API asmie_arena_mark_t asmie_arena_mark(const asmie_arena_t *arena);
ASMIE_API void               asmie_arena_rewind(asmie_arena_t *arena,
                                                asmie_arena_mark_t mark);

/* Reset arena offset to 0 (preserves `high_water` statistics). */
ASMIE_API void asmie_arena_reset(asmie_arena_t *arena);

ASMIE_INLINE size_t asmie_arena_used(const asmie_arena_t *arena) {
    return arena ? arena->offset : 0U;
}

ASMIE_INLINE size_t asmie_arena_remaining(const asmie_arena_t *arena) {
    return (arena && arena->capacity >= arena->offset)
               ? (arena->capacity - arena->offset)
               : 0U;
}

ASMIE_INLINE size_t asmie_arena_peak(const asmie_arena_t *arena) {
    return arena ? arena->high_water : 0U;
}

/* ============================================================================
 * 3. Static-Liveness Tensor Memory Aliasing Planner
 * ============================================================================ */

/*
 * Describes a single logical activation or scratch tensor within a forward-pass
 * execution graph, with its lifetime interval [first_op, last_op] (inclusive).
 *
 * Buffers whose lifetimes do NOT overlap may be safely aliased to overlapping
 * byte ranges inside a single static SRAM/RAM arena, minimizing peak RAM.
 */
typedef struct asmie_liveness_buf_s {
    uint32_t id;          /* Caller-defined logical buffer identifier */
    uint32_t first_op;    /* First graph op index where buffer is written/live */
    uint32_t last_op;     /* Last graph op index where buffer is read/live */
    uint32_t align;       /* Required byte alignment (power of 2, >= 1) */
    size_t   size_bytes;  /* Required size in bytes */
    size_t   offset_out;  /* Assigned byte offset within arena (output) */
} asmie_liveness_buf_t;

#define ASMIE_LIVENESS_OFFSET_INVALID (~(size_t)0U)

/*
 * Deterministic, zero-malloc greedy interval-packing planner.
 * Computes non-overlapping aligned `offset_out` for every buffer in `bufs[0..n_bufs-1]`
 * and stores total required arena size in `*peak_bytes_out`.
 */
ASMIE_API asmie_status_t asmie_liveness_plan(asmie_liveness_buf_t *bufs,
                                             size_t n_bufs,
                                             size_t *peak_bytes_out);

/*
 * Formally verify a computed plan: checks alignment, bounds against `arena_cap`,
 * and zero byte-range overlap between any two buffers with overlapping lifetimes.
 */
ASMIE_API asmie_status_t asmie_liveness_verify(const asmie_liveness_buf_t *bufs,
                                               size_t n_bufs,
                                               size_t arena_cap);

/* Bind a planned buffer's pointer from an arena base pointer. */
ASMIE_INLINE void *asmie_liveness_ptr(void *arena_base,
                                      const asmie_liveness_buf_t *buf) {
    if (!arena_base || !buf || buf->offset_out == ASMIE_LIVENESS_OFFSET_INVALID) {
        return NULL;
    }
    return (void *)((uint8_t *)arena_base + buf->offset_out);
}

/* ============================================================================
 * 4. Deterministic Peak-RAM Budget Report
 * ============================================================================ */

typedef struct asmie_memory_budget_s {
    size_t activation_peak_bytes; /* Aliased forward-pass activation peak */
    size_t kv_cache_bytes;        /* Quantized / sink-ring KV cache RAM */
    size_t lut_scratch_bytes;     /* T-MAC LUT & Q8 activation quant scratch */
    size_t stream_buf_bytes;      /* Out-of-core / Flash double-buffer staging */
    size_t sampler_bytes;         /* Logit/candidate sorting scratch (0 for greedy) */
    size_t total_ram_bytes;       /* Exact deterministic total RAM footprint */
} asmie_memory_budget_t;

ASMIE_EXTERN_C_END

#endif /* ASMIE_ARENA_H */
