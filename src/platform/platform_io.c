/*
 * ASMIE - Assembly Inference Engine
 * src/platform/platform_io.c - Zero-Alloc XIP Memory IO & Hosted Mmap/File IO
 *
 * `asmie_io_from_memory` and `asmie_io_close` are 100% freestanding ISO C99
 * with zero dynamic allocations and zero libc dependencies (safe on bare-metal
 * Cortex-M0+/M4/M7/M55 MCUs for direct XIP Flash execution).
 */

#if !defined(ASMIE_FREESTANDING) || (ASMIE_FREESTANDING == 0)
#  ifndef _DEFAULT_SOURCE
#    define _DEFAULT_SOURCE
#  endif
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#  if !defined(_WIN32) && !defined(_FILE_OFFSET_BITS)
#    define _FILE_OFFSET_BITS 64
#  endif
#  if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#    define _DARWIN_C_SOURCE
#  endif
#endif

#include "asmie/asmie_platform.h"

#if !ASMIE_FREESTANDING
#  if ASMIE_OS_WINDOWS
#    ifndef WIN32_LEAN_AND_MEAN
#      define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <stdio.h>
#    include <stdlib.h>
#    include <string.h>
#  else
#    include <errno.h>
#    include <fcntl.h>
#    include <stdlib.h>
#    include <string.h>
#    include <sys/stat.h>
#    include <unistd.h>
#    if !ASMIE_NO_MMAP
#      include <sys/mman.h>
#    endif
#  endif
#endif

/* ============================================================================
 * 1. Freestanding Zero-Alloc XIP / Memory-Buffer IO
 * ============================================================================ */

static void asmie_io_memcpy(uint8_t *dst, const uint8_t *src, size_t len) {
    size_t i;
    for (i = 0U; i < len; ++i) {
        dst[i] = src[i];
    }
}

static uint32_t asmie_ptr_alignment(const void *p) {
    uintptr_t addr = (uintptr_t)p;
    if (addr == 0U) {
        return 1U;
    }
    if ((addr & UINT32_C(63)) == 0U) {
        return 64U;
    }
    if ((addr & UINT32_C(31)) == 0U) {
        return 32U;
    }
    if ((addr & UINT32_C(15)) == 0U) {
        return 16U;
    }
    if ((addr & UINT32_C(7)) == 0U) {
        return 8U;
    }
    if ((addr & UINT32_C(3)) == 0U) {
        return 4U;
    }
    if ((addr & UINT32_C(1)) == 0U) {
        return 2U;
    }
    return 1U;
}

static int64_t asmie_mem_read_at(void *ctx, uint64_t offset, void *dst, size_t len) {
    const uint8_t *base = (const uint8_t *)ctx;
    uintptr_t base_addr;
    size_t off_sz;

    if (len == 0U) {
        return 0;
    }
    if (base == NULL || dst == NULL) {
        return (int64_t)ASMIE_ERR_INVALID_ARG;
    }
    if (offset > (uint64_t)(~(size_t)0U)) {
        return (int64_t)ASMIE_ERR_BOUNDS;
    }
#if ASMIE_PTR_SIZE >= 8
    if ((uint64_t)len > (uint64_t)INT64_MAX) {
        return (int64_t)ASMIE_ERR_BOUNDS;
    }
#endif
    off_sz = (size_t)offset;
    base_addr = (uintptr_t)base;
    if (off_sz > (~(size_t)0U) - len ||
        (uintptr_t)off_sz > (~(uintptr_t)0U) - base_addr ||
        (uintptr_t)len > (~(uintptr_t)0U) - (base_addr + (uintptr_t)off_sz)) {
        return (int64_t)ASMIE_ERR_BOUNDS;
    }
    asmie_io_memcpy((uint8_t *)dst, base + off_sz, len);
    return (int64_t)len;
}

static const void *asmie_mem_map_ptr(void *ctx, uint64_t offset, size_t len) {
    const uint8_t *base = (const uint8_t *)ctx;
    uintptr_t base_addr;
    size_t off_sz;

    if (base == NULL) {
        return NULL;
    }
    if (offset > (uint64_t)(~(size_t)0U)) {
        return NULL;
    }
    off_sz = (size_t)offset;
    base_addr = (uintptr_t)base;
    if (off_sz > (~(size_t)0U) - len ||
        (uintptr_t)off_sz > (~(uintptr_t)0U) - base_addr ||
        (uintptr_t)len > (~(uintptr_t)0U) - (base_addr + (uintptr_t)off_sz)) {
        return NULL;
    }
    return (const void *)(base + off_sz);
}

static asmie_status_t asmie_mem_advise(void *ctx, uint64_t offset, size_t len,
                                       asmie_io_advice_t advice) {
    ASMIE_UNUSED(ctx);
    ASMIE_UNUSED(offset);
    ASMIE_UNUSED(len);
    ASMIE_UNUSED(advice);
    return ASMIE_OK;
}

static void asmie_io_reset_fields(asmie_io_t *io) {
    io->ctx             = NULL;
    io->size            = 0U;
    io->flags           = 0U;
    io->align_guarantee = 0U;
    io->read_at         = NULL;
    io->map_ptr         = NULL;
    io->advise          = NULL;
    io->close           = NULL;
}

asmie_status_t asmie_io_from_memory(asmie_io_t *io, const void *base,
                                    size_t size, uint32_t flags) {
    if (io == NULL) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (base == NULL && size > 0U) {
        asmie_io_reset_fields(io);
        return ASMIE_ERR_INVALID_ARG;
    }
    /* ctx stores base pointer directly so shallow struct copies remain valid. */
    io->ctx             = (void *)(uintptr_t)base;
    io->size            = (uint64_t)size;
    io->flags           = flags | ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP;
    io->align_guarantee = asmie_ptr_alignment(base);
    io->read_at         = asmie_mem_read_at;
    io->map_ptr         = asmie_mem_map_ptr;
    io->advise          = asmie_mem_advise;
    io->close           = NULL;
    return ASMIE_OK;
}

void asmie_io_close(asmie_io_t *io) {
    if (io == NULL) {
        return;
    }
    if (io->close != NULL) {
        io->close(io->ctx);
    }
    asmie_io_reset_fields(io);
}

/* ============================================================================
 * 2. Hosted OS File & Mmap Backends
 * ============================================================================ */

#if !ASMIE_FREESTANDING

#if ASMIE_OS_WINDOWS

typedef struct asmie_win_io_ctx_s {
    HANDLE   file_handle;
    HANDLE   map_handle;
    void    *map_base;
    uint64_t size;
} asmie_win_io_ctx_t;

static int64_t asmie_win_read_at(void *ctx, uint64_t offset, void *dst, size_t len) {
    asmie_win_io_ctx_t *wctx = (asmie_win_io_ctx_t *)ctx;
    size_t to_read;
    if (wctx == NULL || (dst == NULL && len > 0U)) {
        return (int64_t)ASMIE_ERR_INVALID_ARG;
    }
    if (offset > wctx->size) {
        return (int64_t)ASMIE_ERR_BOUNDS;
    }
    to_read = len;
    if ((uint64_t)to_read > wctx->size - offset) {
        to_read = (size_t)(wctx->size - offset);
    }
#if ASMIE_PTR_SIZE >= 8
    if ((uint64_t)to_read > (uint64_t)INT64_MAX) {
        to_read = (size_t)INT64_MAX;
    }
#endif
    if (to_read == 0U) {
        return 0;
    }
    if (wctx->map_base != NULL && offset <= (uint64_t)(~(size_t)0U) &&
        (size_t)offset <= (~(size_t)0U) - to_read) {
        memcpy(dst, (const uint8_t *)wctx->map_base + (size_t)offset, to_read);
        return (int64_t)to_read;
    }
    {
        size_t total = 0U;
        uint8_t *out = (uint8_t *)dst;
        while (total < to_read) {
            OVERLAPPED ov;
            DWORD chunk = (to_read - total > 0x40000000U)
                              ? (DWORD)0x40000000U
                              : (DWORD)(to_read - total);
            DWORD got = 0;
            uint64_t cur = offset + (uint64_t)total;
            memset(&ov, 0, sizeof(ov));
            ov.Offset     = (DWORD)(cur & UINT64_C(0xFFFFFFFF));
            ov.OffsetHigh = (DWORD)(cur >> 32);
            if (!ReadFile(wctx->file_handle, out + total, chunk, &got, &ov)) {
                return (int64_t)ASMIE_ERR_IO;
            }
            if (got == 0) {
                break;
            }
            total += (size_t)got;
        }
        return (int64_t)total;
    }
}

static const void *asmie_win_map_ptr(void *ctx, uint64_t offset, size_t len) {
    asmie_win_io_ctx_t *wctx = (asmie_win_io_ctx_t *)ctx;
    if (wctx == NULL || wctx->map_base == NULL) {
        return NULL;
    }
    if (offset > wctx->size || (uint64_t)len > wctx->size - offset) {
        return NULL;
    }
    return (const void *)((const uint8_t *)wctx->map_base + (size_t)offset);
}

static asmie_status_t asmie_win_advise(void *ctx, uint64_t offset, size_t len,
                                       asmie_io_advice_t advice) {
    ASMIE_UNUSED(ctx);
    ASMIE_UNUSED(offset);
    ASMIE_UNUSED(len);
    ASMIE_UNUSED(advice);
    return ASMIE_OK;
}

static void asmie_win_close(void *ctx) {
    asmie_win_io_ctx_t *wctx = (asmie_win_io_ctx_t *)ctx;
    if (wctx == NULL) {
        return;
    }
    if (wctx->map_base != NULL) {
        UnmapViewOfFile(wctx->map_base);
    }
    if (wctx->map_handle != NULL) {
        CloseHandle(wctx->map_handle);
    }
    if (wctx->file_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(wctx->file_handle);
    }
    free(wctx);
}

asmie_status_t asmie_io_open_file(asmie_io_t *io, const char *path) {
    HANDLE fh;
    LARGE_INTEGER fsz;
    asmie_win_io_ctx_t *wctx;

    if (io == NULL) {
        return ASMIE_ERR_INVALID_ARG;
    }
    asmie_io_reset_fields(io);
    if (path == NULL) {
        return ASMIE_ERR_INVALID_ARG;
    }
    fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) {
        return ASMIE_ERR_IO;
    }
    if (!GetFileSizeEx(fh, &fsz) || fsz.QuadPart < 0) {
        CloseHandle(fh);
        return ASMIE_ERR_IO;
    }
    wctx = (asmie_win_io_ctx_t *)malloc(sizeof(*wctx));
    if (wctx == NULL) {
        CloseHandle(fh);
        return ASMIE_ERR_OOM;
    }
    wctx->file_handle = fh;
    wctx->map_handle  = NULL;
    wctx->map_base    = NULL;
    wctx->size        = (uint64_t)fsz.QuadPart;

    io->ctx             = wctx;
    io->size            = wctx->size;
    io->flags           = ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_STREAM;
    io->align_guarantee = 1U;
    io->read_at         = asmie_win_read_at;
    io->map_ptr         = NULL;
    io->advise          = asmie_win_advise;
    io->close           = asmie_win_close;
    return ASMIE_OK;
}

asmie_status_t asmie_io_open_mmap(asmie_io_t *io, const char *path) {
    asmie_status_t st = asmie_io_open_file(io, path);
    asmie_win_io_ctx_t *wctx;
    HANDLE mh;
    void *view;

    if (st != ASMIE_OK) {
        return st;
    }
    wctx = (asmie_win_io_ctx_t *)io->ctx;
    if (wctx->size == 0U) {
        return ASMIE_OK;
    }
    mh = CreateFileMappingA(wctx->file_handle, NULL, PAGE_READONLY, 0, 0, NULL);
    if (mh == NULL) {
        return ASMIE_OK; /* Graceful fallback to file IO */
    }
    view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (view == NULL) {
        CloseHandle(mh);
        return ASMIE_OK;
    }
    wctx->map_handle    = mh;
    wctx->map_base      = view;
    io->flags           = ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_MMAP;
    io->align_guarantee = 4096U;
    io->map_ptr         = asmie_win_map_ptr;
    return ASMIE_OK;
}

#else /* POSIX (Linux / macOS / BSD) */

typedef struct asmie_posix_io_ctx_s {
    int      fd;
    uint64_t size;
    void    *map_base;
    size_t   map_len;
    size_t   page_size;
} asmie_posix_io_ctx_t;

static int64_t asmie_posix_read_at(void *ctx, uint64_t offset, void *dst, size_t len) {
    asmie_posix_io_ctx_t *pctx = (asmie_posix_io_ctx_t *)ctx;
    size_t to_read;
    size_t total = 0U;
    uint8_t *out = (uint8_t *)dst;

    if (pctx == NULL || (dst == NULL && len > 0U)) {
        return (int64_t)ASMIE_ERR_INVALID_ARG;
    }
    if (offset > pctx->size) {
        return (int64_t)ASMIE_ERR_BOUNDS;
    }
    to_read = len;
    if ((uint64_t)to_read > pctx->size - offset) {
        to_read = (size_t)(pctx->size - offset);
    }
#if ASMIE_PTR_SIZE >= 8
    if ((uint64_t)to_read > (uint64_t)INT64_MAX) {
        to_read = (size_t)INT64_MAX;
    }
#endif
    if (to_read == 0U) {
        return 0;
    }
    if (pctx->map_base != NULL &&
        offset <= (uint64_t)pctx->map_len &&
        (uint64_t)to_read <= (uint64_t)pctx->map_len - offset) {
        memcpy(dst, (const uint8_t *)pctx->map_base + (size_t)offset, to_read);
        return (int64_t)to_read;
    }

    while (total < to_read) {
        ssize_t n = pread(pctx->fd, out + total, to_read - total,
                          (off_t)(offset + (uint64_t)total));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return (int64_t)ASMIE_ERR_IO;
        }
        if (n == 0) {
            break;
        }
        total += (size_t)n;
    }
    return (int64_t)total;
}

static const void *asmie_posix_map_ptr(void *ctx, uint64_t offset, size_t len) {
    asmie_posix_io_ctx_t *pctx = (asmie_posix_io_ctx_t *)ctx;
    if (pctx == NULL || pctx->map_base == NULL) {
        return NULL;
    }
    if (offset > (uint64_t)pctx->map_len ||
        (uint64_t)len > (uint64_t)pctx->map_len - offset) {
        return NULL;
    }
    return (const void *)((const uint8_t *)pctx->map_base + (size_t)offset);
}

static asmie_status_t asmie_posix_advise(void *ctx, uint64_t offset, size_t len,
                                         asmie_io_advice_t advice) {
    asmie_posix_io_ctx_t *pctx = (asmie_posix_io_ctx_t *)ctx;
    if (pctx == NULL) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (len == 0U || offset >= pctx->size) {
        return ASMIE_OK;
    }
    if ((uint64_t)len > pctx->size - offset) {
        len = (size_t)(pctx->size - offset);
    }

#if !ASMIE_NO_MMAP
    if (pctx->map_base != NULL &&
        offset <= (uint64_t)pctx->map_len &&
        (uint64_t)len <= (uint64_t)pctx->map_len - offset) {
        int mad = MADV_NORMAL;
        size_t ps = (pctx->page_size != 0U) ? pctx->page_size : 4096U;
        size_t off_sz = (size_t)offset;
        size_t off_aligned = (off_sz / ps) * ps;
        size_t adv_len = (off_sz - off_aligned) + len;

        switch (advice) {
            case ASMIE_IO_ADVICE_SEQUENTIAL: mad = MADV_SEQUENTIAL; break;
            case ASMIE_IO_ADVICE_RANDOM:     mad = MADV_RANDOM;     break;
            case ASMIE_IO_ADVICE_WILLNEED:   mad = MADV_WILLNEED;   break;
            case ASMIE_IO_ADVICE_DONTNEED:   mad = MADV_DONTNEED;   break;
            case ASMIE_IO_ADVICE_NORMAL:
            default:                         mad = MADV_NORMAL;     break;
        }
        (void)madvise((uint8_t *)pctx->map_base + off_aligned, adv_len, mad);
        return ASMIE_OK;
    }
#endif

#if ASMIE_OS_LINUX && defined(POSIX_FADV_NORMAL)
    {
        int fad = POSIX_FADV_NORMAL;
        switch (advice) {
            case ASMIE_IO_ADVICE_SEQUENTIAL: fad = POSIX_FADV_SEQUENTIAL; break;
            case ASMIE_IO_ADVICE_RANDOM:     fad = POSIX_FADV_RANDOM;     break;
            case ASMIE_IO_ADVICE_WILLNEED:   fad = POSIX_FADV_WILLNEED;   break;
            case ASMIE_IO_ADVICE_DONTNEED:   fad = POSIX_FADV_DONTNEED;   break;
            case ASMIE_IO_ADVICE_NORMAL:
            default:                         fad = POSIX_FADV_NORMAL;     break;
        }
        (void)posix_fadvise(pctx->fd, (off_t)offset, (off_t)len, fad);
    }
#else
    ASMIE_UNUSED(advice);
#endif
    return ASMIE_OK;
}

static void asmie_posix_close(void *ctx) {
    asmie_posix_io_ctx_t *pctx = (asmie_posix_io_ctx_t *)ctx;
    if (pctx == NULL) {
        return;
    }
#if !ASMIE_NO_MMAP
    if (pctx->map_base != NULL && pctx->map_len > 0U) {
        (void)munmap(pctx->map_base, pctx->map_len);
    }
#endif
    if (pctx->fd >= 0) {
        (void)close(pctx->fd);
    }
    free(pctx);
}

asmie_status_t asmie_io_open_file(asmie_io_t *io, const char *path) {
    int fd;
    struct stat st;
    asmie_posix_io_ctx_t *pctx;
    long ps;

    if (io == NULL) {
        return ASMIE_ERR_INVALID_ARG;
    }
    asmie_io_reset_fields(io);
    if (path == NULL) {
        return ASMIE_ERR_INVALID_ARG;
    }
#ifdef O_CLOEXEC
    fd = open(path, O_RDONLY | O_CLOEXEC);
#else
    fd = open(path, O_RDONLY);
#endif
    if (fd < 0) {
        return ASMIE_ERR_IO;
    }
    if (fstat(fd, &st) != 0 || st.st_size < 0 ||
        S_ISDIR(st.st_mode) || S_ISFIFO(st.st_mode) || S_ISSOCK(st.st_mode)) {
        (void)close(fd);
        return ASMIE_ERR_IO;
    }

    pctx = (asmie_posix_io_ctx_t *)malloc(sizeof(*pctx));
    if (pctx == NULL) {
        (void)close(fd);
        return ASMIE_ERR_OOM;
    }
    ps = sysconf(_SC_PAGESIZE);
    pctx->fd        = fd;
    pctx->size      = (uint64_t)st.st_size;
    pctx->map_base  = NULL;
    pctx->map_len   = 0U;
    pctx->page_size = (ps > 0L) ? (size_t)ps : 4096U;

    io->ctx             = pctx;
    io->size            = pctx->size;
    io->flags           = ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_STREAM;
    io->align_guarantee = 1U;
    io->read_at         = asmie_posix_read_at;
    io->map_ptr         = NULL;
    io->advise          = asmie_posix_advise;
    io->close           = asmie_posix_close;
    return ASMIE_OK;
}

asmie_status_t asmie_io_open_mmap(asmie_io_t *io, const char *path) {
    asmie_status_t st = asmie_io_open_file(io, path);
    if (st != ASMIE_OK) {
        return st;
    }
#if !ASMIE_NO_MMAP
    {
        asmie_posix_io_ctx_t *pctx = (asmie_posix_io_ctx_t *)io->ctx;
        if (pctx->size > 0U && pctx->size <= (uint64_t)(~(size_t)0U)) {
            void *mapped = mmap(NULL, (size_t)pctx->size, PROT_READ,
                                MAP_PRIVATE, pctx->fd, 0);
            if (mapped != MAP_FAILED) {
                pctx->map_base      = mapped;
                pctx->map_len       = (size_t)pctx->size;
                io->flags           = ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_MMAP;
                io->align_guarantee = (uint32_t)pctx->page_size;
                io->map_ptr         = asmie_posix_map_ptr;
            }
        }
    }
#endif
    return ASMIE_OK;
}

#endif /* ASMIE_OS_WINDOWS */

#endif /* !ASMIE_FREESTANDING */
