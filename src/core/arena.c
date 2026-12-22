/*
 * ASMIE - Assembly Inference Engine
 * arena.c - Zero-Malloc Deterministic Bump Arena & Static-Liveness Interval Planner
 *
 * Strictly freestanding ISO C99 (zero malloc/free, zero libc headers).
 */

#include "core_internal.h"

/* ============================================================================
 * 1. Zero-Malloc Bump Arena Allocator
 * ============================================================================ */

asmie_status_t asmie_arena_init(asmie_arena_t *arena, void *buffer,
                                size_t capacity_bytes) {
    if (!arena) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (capacity_bytes > 0U && !buffer) {
        return ASMIE_ERR_INVALID_ARG;
    }

    arena->base       = (uint8_t *)buffer;
    arena->capacity   = capacity_bytes;
    arena->offset     = 0U;
    arena->high_water = 0U;
    arena->flags      = 0U;
    arena->reserved   = 0U;
    return ASMIE_OK;
}

void *asmie_arena_alloc(asmie_arena_t *arena, size_t size_bytes, size_t align) {
    if (!arena || !arena->base) {
        return NULL;
    }

    if (align == 0U) {
        align = (ASMIE_MCU) ? 8U : 16U;
    }
    if (!asmie_is_pow2(align)) {
        return NULL;
    }
    if (arena->offset > arena->capacity) {
        return NULL;
    }

    uintptr_t base_addr    = (uintptr_t)arena->base;
    uintptr_t cur_addr     = base_addr + (uintptr_t)arena->offset;
    if (cur_addr < base_addr) {
        return NULL; /* Offset address wrap overflow */
    }
    uintptr_t aligned_addr = (cur_addr + (uintptr_t)(align - 1U)) & ~(uintptr_t)(align - 1U);
    if (aligned_addr < cur_addr) {
        return NULL; /* Alignment address wrap overflow */
    }

    size_t pad = (size_t)(aligned_addr - cur_addr);
    size_t rem = arena->capacity - arena->offset;
    if (pad > rem || size_bytes > (rem - pad)) {
        return NULL;
    }

    size_t start_off = arena->offset + pad;
    arena->offset    = start_off + size_bytes;
    if (arena->offset > arena->high_water) {
        arena->high_water = arena->offset;
    }

    return (void *)(arena->base + start_off);
}

void *asmie_arena_calloc(asmie_arena_t *arena, size_t size_bytes, size_t align) {
    void *ptr = asmie_arena_alloc(arena, size_bytes, align);
    if (ptr && size_bytes > 0U) {
        asmie_fs_memzero(ptr, size_bytes);
    }
    return ptr;
}

asmie_arena_mark_t asmie_arena_mark(const asmie_arena_t *arena) {
    asmie_arena_mark_t m;
    m.offset = arena ? arena->offset : 0U;
    return m;
}

void asmie_arena_rewind(asmie_arena_t *arena, asmie_arena_mark_t mark) {
    if (!arena) {
        return;
    }
    if (mark.offset <= arena->offset && mark.offset <= arena->capacity) {
        if ((arena->flags & ASMIE_ARENA_FLAG_ZERO_ON_RESET) != 0U &&
            arena->base && arena->offset > mark.offset) {
            asmie_fs_memzero(arena->base + mark.offset, arena->offset - mark.offset);
        }
        arena->offset = mark.offset;
    }
}

void asmie_arena_reset(asmie_arena_t *arena) {
    if (!arena) {
        return;
    }
    if ((arena->flags & ASMIE_ARENA_FLAG_ZERO_ON_RESET) != 0U &&
        arena->base && arena->offset > 0U) {
        asmie_fs_memzero(arena->base, arena->offset);
    }
    arena->offset = 0U;
}

/* ============================================================================
 * 2. Static-Liveness Tensor Memory Aliasing Planner (Zero-Malloc)
 *
 * Uses greedy largest-first interval packing (MCUNet / TFLite-Micro style)
 * directly in-place on `bufs[0..n_bufs-1]` with O(1) auxiliary stack memory!
 * ============================================================================ */

ASMIE_INLINE int liveness_intervals_overlap(const asmie_liveness_buf_t *a,
                                            const asmie_liveness_buf_t *b) {
    return !(a->last_op < b->first_op || b->last_op < a->first_op);
}

ASMIE_INLINE int liveness_ranges_overlap(size_t off_a, size_t sz_a,
                                         size_t off_b, size_t sz_b) {
    if (sz_a == 0U || sz_b == 0U) {
        return 0;
    }
    return !(off_a + sz_a <= off_b || off_b + sz_b <= off_a);
}

ASMIE_INLINE int liveness_better_candidate(const asmie_liveness_buf_t *cand,
                                           const asmie_liveness_buf_t *best) {
    if (cand->size_bytes != best->size_bytes) {
        return cand->size_bytes > best->size_bytes;
    }
    uint32_t span_c = cand->last_op - cand->first_op;
    uint32_t span_b = best->last_op - best->first_op;
    if (span_c != span_b) {
        return span_c > span_b;
    }
    return cand->first_op < best->first_op;
}

asmie_status_t asmie_liveness_plan(asmie_liveness_buf_t *bufs,
                                   size_t n_bufs,
                                   size_t *peak_bytes_out) {
    if (n_bufs > 0U && !bufs) {
        return ASMIE_ERR_INVALID_ARG;
    }

    size_t i;
    size_t remaining = 0U;

    /* Validate all inputs and reset output offsets */
    for (i = 0U; i < n_bufs; i++) {
        if (bufs[i].first_op > bufs[i].last_op) {
            return ASMIE_ERR_INVALID_ARG;
        }
        if (bufs[i].align != 0U && !asmie_is_pow2((size_t)bufs[i].align)) {
            return ASMIE_ERR_ALIGN;
        }
        if (bufs[i].size_bytes == 0U) {
            bufs[i].offset_out = 0U;
        } else {
            bufs[i].offset_out = ASMIE_LIVENESS_OFFSET_INVALID;
            remaining++;
        }
    }

    size_t peak = 0U;
    size_t step;

    for (step = 0U; step < remaining; step++) {
        /* Pick the unplaced buffer with largest size (tie-break: widest lifetime) */
        size_t best_idx = n_bufs;
        for (i = 0U; i < n_bufs; i++) {
            if (bufs[i].offset_out != ASMIE_LIVENESS_OFFSET_INVALID) {
                continue;
            }
            if (best_idx == n_bufs ||
                liveness_better_candidate(&bufs[i], &bufs[best_idx])) {
                best_idx = i;
            }
        }
        if (best_idx == n_bufs) {
            break;
        }

        asmie_liveness_buf_t *cur   = &bufs[best_idx];
        size_t                align = (cur->align > 0U) ? (size_t)cur->align : 1U;
        size_t                cand  = 0U;

        /* Find lowest aligned offset not conflicting with any live placed buffer */
        for (;;) {
            int    conflict = 0;
            size_t next_off = cand;

            for (i = 0U; i < n_bufs; i++) {
                if (i == best_idx ||
                    bufs[i].offset_out == ASMIE_LIVENESS_OFFSET_INVALID ||
                    bufs[i].size_bytes == 0U) {
                    continue;
                }
                if (!liveness_intervals_overlap(cur, &bufs[i])) {
                    continue;
                }
                if (cand > (~(size_t)0U) - cur->size_bytes) {
                    return ASMIE_ERR_OVERFLOW;
                }
                if (liveness_ranges_overlap(cand, cur->size_bytes,
                                            bufs[i].offset_out, bufs[i].size_bytes)) {
                    size_t end_i = bufs[i].offset_out + bufs[i].size_bytes;
                    if (end_i > (~(size_t)0U) - (align - 1U)) {
                        return ASMIE_ERR_OVERFLOW;
                    }
                    size_t aligned_end = asmie_align_up(end_i, align);
                    if (aligned_end < end_i || (aligned_end & (align - 1U)) != 0U) {
                        return ASMIE_ERR_OVERFLOW;
                    }
                    if (!conflict || aligned_end > next_off) {
                        next_off = aligned_end;
                    }
                    conflict = 1;
                }
            }

            if (!conflict) {
                break;
            }
            cand = next_off;
        }

        if (cand > (~(size_t)0U) - cur->size_bytes) {
            return ASMIE_ERR_OVERFLOW;
        }

        cur->offset_out = cand;
        size_t end_pos  = cand + cur->size_bytes;
        if (end_pos > peak) {
            peak = end_pos;
        }
    }

    if (peak_bytes_out) {
        *peak_bytes_out = peak;
    }
    return ASMIE_OK;
}

asmie_status_t asmie_liveness_verify(const asmie_liveness_buf_t *bufs,
                                     size_t n_bufs,
                                     size_t arena_cap) {
    if (n_bufs > 0U && !bufs) {
        return ASMIE_ERR_INVALID_ARG;
    }

    size_t i, j;
    for (i = 0U; i < n_bufs; i++) {
        if (bufs[i].first_op > bufs[i].last_op) {
            return ASMIE_ERR_INVALID_ARG;
        }
        size_t align = (bufs[i].align > 0U) ? (size_t)bufs[i].align : 1U;
        if (!asmie_is_pow2(align)) {
            return ASMIE_ERR_ALIGN;
        }
        if (bufs[i].offset_out == ASMIE_LIVENESS_OFFSET_INVALID) {
            return ASMIE_ERR_STATE;
        }
        if ((bufs[i].offset_out & (align - 1U)) != 0U) {
            return ASMIE_ERR_ALIGN;
        }
        if (bufs[i].offset_out > arena_cap ||
            bufs[i].size_bytes > (arena_cap - bufs[i].offset_out)) {
            return ASMIE_ERR_BOUNDS;
        }
    }

    for (i = 0U; i < n_bufs; i++) {
        if (bufs[i].size_bytes == 0U) {
            continue;
        }
        for (j = i + 1U; j < n_bufs; j++) {
            if (bufs[j].size_bytes == 0U) {
                continue;
            }
            if (liveness_intervals_overlap(&bufs[i], &bufs[j])) {
                if (liveness_ranges_overlap(bufs[i].offset_out, bufs[i].size_bytes,
                                            bufs[j].offset_out, bufs[j].size_bytes)) {
                    return ASMIE_ERR_CORRUPT;
                }
            }
        }
    }

    return ASMIE_OK;
}
