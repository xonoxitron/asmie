/*
 * ASMIE - Assembly Inference Engine
 * src/frontier/frontier_runtime.c - 2026 Frontier Runtime Primitives
 *
 * Implements the 11 ASMIE_0.4 runtime symbols declared in asmie_frontier.h:
 *   1. Zero-malloc runtime hot-swappable LoRA (.asml container + SHA-256)
 *   2. Radix prefix KV + SSM + DeltaNet state snapshot / restore (ASPX + CRC32)
 *   3. Training-free N-gram / suffix lossless speculative decoding
 *   4. External FP32 multimodal embedding injection (asmie_eval_embedding)
 *
 * Core logic is 100% freestanding ISO C99 with zero mutable static globals.
 * Hosted file I/O (asmie_lora_export_file / asmie_lora_load_file) is guarded
 * under #if !ASMIE_FREESTANDING.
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

#include "../core/core_internal.h"
#include "../accel/accel_internal.h"

#if !ASMIE_ARCH_ARM_CORTEX_M
extern asmie_status_t asmie_v5_eval_batch_layers(asmie_ctx_t *ctx,
                                                 const int32_t *tokens,
                                                 const uint32_t *depths,
                                                 const uint32_t *tree_mask,
                                                 uint32_t n_tokens,
                                                 uint32_t pos0);
extern asmie_status_t asmie_v5_eval_lm_head_from_batch(asmie_ctx_t *ctx,
                                                       uint32_t batch_idx,
                                                       float **logits_out);
#endif

#if !ASMIE_FREESTANDING
#  include "../formats/formats_internal.h"
#  include <errno.h>
#  include <stdio.h>
#  include <stdlib.h>
#  if ASMIE_OS_WINDOWS
#    ifndef WIN32_LEAN_AND_MEAN
#      define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <fcntl.h>
#    include <io.h>
#    include <process.h>
#    include <sys/stat.h>
#  else
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#  endif
#endif

/* ============================================================================
 * 1. Freestanding Little-Endian Wire Codecs, Overflow Checks & IEEE CRC32
 * ============================================================================ */

#if !ASMIE_ARCH_ARM_CORTEX_M
static void fr_put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & UINT16_C(0xFF));
    p[1] = (uint8_t)((v >> 8) & UINT16_C(0xFF));
}

static void fr_put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & UINT32_C(0xFF));
    p[1] = (uint8_t)((v >> 8) & UINT32_C(0xFF));
    p[2] = (uint8_t)((v >> 16) & UINT32_C(0xFF));
    p[3] = (uint8_t)((v >> 24) & UINT32_C(0xFF));
}

static void fr_put_u64_le(uint8_t *p, uint64_t v) {
    fr_put_u32_le(p, (uint32_t)(v & UINT64_C(0xFFFFFFFF)));
    fr_put_u32_le(p + 4, (uint32_t)(v >> 32));
}

static uint16_t fr_get_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t fr_get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t fr_get_u64_le(const uint8_t *p) {
    return (uint64_t)fr_get_u32_le(p) |
           ((uint64_t)fr_get_u32_le(p + 4) << 32);
}

#if !ASMIE_FREESTANDING
static int fr_mul_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0U && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int fr_add_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}
#endif

static int fr_mul_sz_checked(size_t a, size_t b, size_t *out) {
    if (a != 0U && b > (~(size_t)0U) / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int fr_add_sz_checked(size_t a, size_t b, size_t *out) {
    if (b > (~(size_t)0U) - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}
#endif /* !ASMIE_ARCH_ARM_CORTEX_M */

/* ============================================================================
 * 2. Zero-Malloc Hot-Swappable LoRA Adapters (.asml Binary Container)
 * ============================================================================ */

#if !ASMIE_FREESTANDING
#define ASMIE_LORA_ALL_TARGETS_MASK UINT32_C(0x7F)
#define ASMIE_LORA_MAX_LAYERS       UINT32_C(1024)
#define ASMIE_LORA_MAX_RANK         UINT32_C(4096)
#define ASMIE_LORA_MAX_PAYLOAD      (UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024))

static void lora_target_dims(uint32_t bit_idx,
                             uint32_t hidden_size,
                             uint32_t kv_dim,
                             uint32_t ffn_dim,
                             uint32_t *in_dim_out,
                             uint32_t *out_dim_out) {
    switch (bit_idx) {
        case 0U: /* WQ */
        case 3U: /* WO */
            *in_dim_out  = hidden_size;
            *out_dim_out = hidden_size;
            break;
        case 1U: /* WK */
        case 2U: /* WV */
            *in_dim_out  = hidden_size;
            *out_dim_out = kv_dim;
            break;
        case 4U: /* WGATE */
        case 5U: /* WUP */
            *in_dim_out  = hidden_size;
            *out_dim_out = ffn_dim;
            break;
        case 6U: /* WDOWN */
            *in_dim_out  = ffn_dim;
            *out_dim_out = hidden_size;
            break;
        default:
            *in_dim_out  = 0U;
            *out_dim_out = 0U;
            break;
    }
}

static void lora_layer_get_ptrs(const asmie_lora_layer_t *ll,
                                uint32_t bit_idx,
                                const float **a_out,
                                const float **b_out) {
    switch (bit_idx) {
        case 0U: *a_out = ll->wq_a;     *b_out = ll->wq_b;     break;
        case 1U: *a_out = ll->wk_a;     *b_out = ll->wk_b;     break;
        case 2U: *a_out = ll->wv_a;     *b_out = ll->wv_b;     break;
        case 3U: *a_out = ll->wo_a;     *b_out = ll->wo_b;     break;
        case 4U: *a_out = ll->w_gate_a; *b_out = ll->w_gate_b; break;
        case 5U: *a_out = ll->w_up_a;   *b_out = ll->w_up_b;   break;
        case 6U: *a_out = ll->w_down_a; *b_out = ll->w_down_b; break;
        default: *a_out = NULL;         *b_out = NULL;         break;
    }
}

static void lora_layer_set_ptrs(asmie_lora_layer_t *ll,
                                uint32_t bit_idx,
                                const float *a_ptr,
                                const float *b_ptr) {
    switch (bit_idx) {
        case 0U: ll->wq_a     = a_ptr; ll->wq_b     = b_ptr; break;
        case 1U: ll->wk_a     = a_ptr; ll->wk_b     = b_ptr; break;
        case 2U: ll->wv_a     = a_ptr; ll->wv_b     = b_ptr; break;
        case 3U: ll->wo_a     = a_ptr; ll->wo_b     = b_ptr; break;
        case 4U: ll->w_gate_a = a_ptr; ll->w_gate_b = b_ptr; break;
        case 5U: ll->w_up_a   = a_ptr; ll->w_up_b   = b_ptr; break;
        case 6U: ll->w_down_a = a_ptr; ll->w_down_b = b_ptr; break;
        default: break;
    }
}

static asmie_status_t lora_calc_payload_bytes(uint32_t n_layers,
                                              uint32_t rank,
                                              uint32_t hidden_size,
                                              uint32_t kv_dim,
                                              uint32_t ffn_dim,
                                              uint32_t target_mask,
                                              uint64_t *bytes_out) {
    if (n_layers == 0U || n_layers > ASMIE_LORA_MAX_LAYERS ||
        rank == 0U || rank > ASMIE_LORA_MAX_RANK ||
        hidden_size == 0U || target_mask == 0U ||
        (target_mask & ~ASMIE_LORA_ALL_TARGETS_MASK) != 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

    uint64_t per_layer_elems = 0U;
    uint32_t bit;
    for (bit = 0U; bit < 7U; bit++) {
        if ((target_mask & (UINT32_C(1) << bit)) == 0U) {
            continue;
        }
        uint32_t in_d = 0U, out_d = 0U;
        lora_target_dims(bit, hidden_size, kv_dim, ffn_dim, &in_d, &out_d);
        if (in_d == 0U || out_d == 0U) {
            return ASMIE_ERR_INVALID_ARG;
        }
        uint64_t a_elems = 0U, b_elems = 0U, ab = 0U;
        if (!fr_mul_u64_checked((uint64_t)rank, (uint64_t)in_d, &a_elems) ||
            !fr_mul_u64_checked((uint64_t)out_d, (uint64_t)rank, &b_elems) ||
            !fr_add_u64_checked(a_elems, b_elems, &ab) ||
            !fr_add_u64_checked(per_layer_elems, ab, &per_layer_elems)) {
            return ASMIE_ERR_OVERFLOW;
        }
    }

    uint64_t total_elems = 0U;
    uint64_t total_bytes = 0U;
    if (!fr_mul_u64_checked(per_layer_elems, (uint64_t)n_layers, &total_elems) ||
        !fr_mul_u64_checked(total_elems, (uint64_t)sizeof(float), &total_bytes) ||
        total_bytes > ASMIE_LORA_MAX_PAYLOAD) {
        return ASMIE_ERR_OVERFLOW;
    }
    *bytes_out = total_bytes;
    return ASMIE_OK;
}

static asmie_status_t fr_open_atomic_tmp(const char *out_path,
                                         FILE **fp_out,
                                         char **tmp_path_out) {
    size_t plen = asmie_fs_strlen(out_path);
    if (plen == 0U || plen > 4096U) {
        return ASMIE_ERR_INVALID_ARG;
    }
    size_t cap = plen + 48U;
    char  *tmp_path = (char *)malloc(cap);
    if (!tmp_path) {
        return ASMIE_ERR_OOM;
    }

    uint32_t attempt;
    uint64_t t_seed = asmie_time_ns();
    for (attempt = 0U; attempt < 16U; attempt++) {
        uint32_t tag = (uint32_t)((t_seed ^ ((uint64_t)attempt * UINT64_C(2654435761))) &
                                  UINT64_C(0xFFFFFFFF));
        int fd = -1;
        int nw = 0;
#if ASMIE_OS_WINDOWS
        unsigned long pid_u = (unsigned long)_getpid();
        nw = snprintf(tmp_path, cap, "%s.tmp.%lu.%08x", out_path, pid_u, (unsigned)tag);
        if (nw < 0 || (size_t)nw >= cap) {
            free(tmp_path);
            return ASMIE_ERR_OVERFLOW;
        }
        fd = _open(tmp_path, _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
        if (fd < 0) {
            if (errno == EEXIST) continue;
            free(tmp_path);
            return ASMIE_ERR_IO;
        }
        *fp_out = _fdopen(fd, "wb");
        if (!*fp_out) {
            (void)_close(fd);
            (void)remove(tmp_path);
            free(tmp_path);
            return ASMIE_ERR_IO;
        }
#else
        int oflags = O_CREAT | O_EXCL | O_WRONLY;
#ifdef O_NOFOLLOW
        oflags |= O_NOFOLLOW;
#endif
#ifdef O_CLOEXEC
        oflags |= O_CLOEXEC;
#endif
        unsigned long pid_u = (unsigned long)getpid();
        nw = snprintf(tmp_path, cap, "%s.tmp.%lu.%08x", out_path, pid_u, (unsigned)tag);
        if (nw < 0 || (size_t)nw >= cap) {
            free(tmp_path);
            return ASMIE_ERR_OVERFLOW;
        }
        fd = open(tmp_path, oflags, (mode_t)0600);
        if (fd < 0) {
            if (errno == EEXIST) continue;
            free(tmp_path);
            return ASMIE_ERR_IO;
        }
        *fp_out = fdopen(fd, "wb");
        if (!*fp_out) {
            (void)close(fd);
            (void)unlink(tmp_path);
            free(tmp_path);
            return ASMIE_ERR_IO;
        }
#endif
        *tmp_path_out = tmp_path;
        return ASMIE_OK;
    }

    free(tmp_path);
    return ASMIE_ERR_IO;
}

static asmie_status_t fr_write_f32_le_arr(FILE *fp,
                                          const float *src,
                                          size_t n,
                                          fmt_sha256_ctx_t *sha) {
    uint8_t chunk[1024]; /* 256 floats per fwrite */
    size_t  i = 0U;
    while (i < n) {
        size_t take = n - i;
        if (take > 256U) {
            take = 256U;
        }
        size_t j;
        if (src) {
            for (j = 0U; j < take; j++) {
                fr_put_u32_le(chunk + j * 4U, asmie_f32_to_bits(src[i + j]));
            }
        } else {
            asmie_fs_memzero(chunk, take * 4U);
        }
        if (fwrite(chunk, 1U, take * 4U, fp) != take * 4U) {
            return ASMIE_ERR_IO;
        }
        if (sha != NULL) {
            fmt_sha256_update(sha, chunk, take * 4U);
        }
        i += take;
    }
    return ASMIE_OK;
}
#endif /* !ASMIE_FREESTANDING */

asmie_status_t asmie_lora_init(asmie_lora_t *lora,
                               uint32_t n_layers,
                               uint32_t rank,
                               float alpha,
                               uint32_t hidden_size,
                               uint32_t kv_dim,
                               uint32_t ffn_dim,
                               asmie_lora_layer_t *layers) {
    if (!lora || !layers || n_layers == 0U || rank == 0U || hidden_size == 0U ||
        !asmie_fs_isfinitef(alpha)) {
        return ASMIE_ERR_INVALID_ARG;
    }

    asmie_fs_memzero(lora, sizeof(*lora));
    lora->n_layers    = n_layers;
    lora->rank        = rank;
    lora->alpha       = alpha;
    lora->scale       = alpha / (float)rank;
    lora->hidden_size = hidden_size;
    lora->kv_dim      = kv_dim;
    lora->ffn_dim     = ffn_dim;
    lora->layers      = layers;
    lora->blob_alloc  = NULL;
    lora->blob_bytes  = 0U;
    return ASMIE_OK;
}

#if !ASMIE_FREESTANDING
asmie_status_t asmie_lora_export_file(const asmie_lora_t *lora,
                                      const char *path,
                                      uint32_t flags) {
    if (!lora || !path || path[0] == '\0' || !lora->layers ||
        lora->n_layers == 0U || lora->rank == 0U || lora->hidden_size == 0U ||
        !asmie_fs_isfinitef(lora->alpha)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if ((flags & ~ASMIE_LORA_FLAG_HAS_SHA256) != 0U) {
        return ASMIE_ERR_UNSUPPORTED;
    }

    /* Compute union target mask and verify every layer has matched (A, B) pairs */
    uint32_t target_mask = 0U;
    uint32_t l, bit;
    for (l = 0U; l < lora->n_layers; l++) {
        for (bit = 0U; bit < 7U; bit++) {
            const float *ap = NULL;
            const float *bp = NULL;
            lora_layer_get_ptrs(&lora->layers[l], bit, &ap, &bp);
            if ((ap == NULL) != (bp == NULL)) {
                return ASMIE_ERR_INVALID_ARG;
            }
            if (ap != NULL) {
                target_mask |= (UINT32_C(1) << bit);
            }
        }
    }
    if (target_mask == 0U) {
        return ASMIE_ERR_INVALID_ARG;
    }

    uint64_t payload_bytes = 0U;
    asmie_status_t st = lora_calc_payload_bytes(lora->n_layers, lora->rank,
                                                lora->hidden_size, lora->kv_dim,
                                                lora->ffn_dim, target_mask,
                                                &payload_bytes);
    if (st != ASMIE_OK) {
        return st;
    }

    /* Encode canonical 48-byte little-endian header */
    uint8_t hdr_raw[48];
    asmie_fs_memzero(hdr_raw, sizeof(hdr_raw));
    fr_put_u32_le(hdr_raw + 0,  ASMIE_LORA_MAGIC);
    fr_put_u16_le(hdr_raw + 4,  ASMIE_LORA_VERSION);
    fr_put_u16_le(hdr_raw + 6,  0U);
    fr_put_u32_le(hdr_raw + 8,  flags);
    fr_put_u32_le(hdr_raw + 12, lora->n_layers);
    fr_put_u32_le(hdr_raw + 16, lora->rank);
    fr_put_u32_le(hdr_raw + 20, asmie_f32_to_bits(lora->alpha));
    fr_put_u32_le(hdr_raw + 24, lora->hidden_size);
    fr_put_u32_le(hdr_raw + 28, lora->kv_dim);
    fr_put_u32_le(hdr_raw + 32, lora->ffn_dim);
    fr_put_u32_le(hdr_raw + 36, target_mask);
    fr_put_u64_le(hdr_raw + 40, payload_bytes);

    FILE *fp       = NULL;
    char *tmp_path = NULL;
    int   committed = 0;
    int   want_sha  = ((flags & ASMIE_LORA_FLAG_HAS_SHA256) != 0U) ? 1 : 0;
    fmt_sha256_ctx_t sha;

    if (want_sha) {
        fmt_sha256_init(&sha);
    }

    st = fr_open_atomic_tmp(path, &fp, &tmp_path);
    if (st != ASMIE_OK) {
        return st;
    }

    if (fwrite(hdr_raw, 1U, sizeof(hdr_raw), fp) != sizeof(hdr_raw)) {
        st = ASMIE_ERR_IO;
        goto cleanup;
    }
    if (want_sha) {
        fmt_sha256_update(&sha, hdr_raw, sizeof(hdr_raw));
    }

    for (l = 0U; l < lora->n_layers; l++) {
        for (bit = 0U; bit < 7U; bit++) {
            if ((target_mask & (UINT32_C(1) << bit)) == 0U) {
                continue;
            }
            uint32_t in_d = 0U, out_d = 0U;
            lora_target_dims(bit, lora->hidden_size, lora->kv_dim, lora->ffn_dim,
                             &in_d, &out_d);
            const float *ap = NULL;
            const float *bp = NULL;
            lora_layer_get_ptrs(&lora->layers[l], bit, &ap, &bp);
            st = fr_write_f32_le_arr(fp, ap, (size_t)lora->rank * (size_t)in_d,
                                     want_sha ? &sha : NULL);
            if (st != ASMIE_OK) goto cleanup;
            st = fr_write_f32_le_arr(fp, bp, (size_t)out_d * (size_t)lora->rank,
                                     want_sha ? &sha : NULL);
            if (st != ASMIE_OK) goto cleanup;
        }
    }

    if (want_sha) {
        uint8_t digest[32];
        fmt_sha256_final(&sha, digest);
        asmie_secure_zero(&sha, sizeof(sha));
        if (fwrite(digest, 1U, 32U, fp) != 32U) {
            st = ASMIE_ERR_IO;
            goto cleanup;
        }
    }

    if (fflush(fp) != 0) {
        st = ASMIE_ERR_IO;
        goto cleanup;
    }

#if ASMIE_OS_WINDOWS
    (void)_commit(_fileno(fp));
#else
    if (fsync(fileno(fp)) != 0 && errno != EINVAL && errno != EROFS) {
        st = ASMIE_ERR_IO;
        goto cleanup;
    }
#endif
    if (fclose(fp) != 0) {
        fp = NULL;
        st = ASMIE_ERR_IO;
        goto cleanup;
    }
    fp = NULL;

#if ASMIE_OS_WINDOWS
    if (!MoveFileExA(tmp_path, path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        st = ASMIE_ERR_IO;
        goto cleanup;
    }
#else
    if (rename(tmp_path, path) != 0) {
        st = ASMIE_ERR_IO;
        goto cleanup;
    }
#endif
    committed = 1;

cleanup:
    if (fp != NULL) {
        if (fclose(fp) != 0 && st == ASMIE_OK) {
            st = ASMIE_ERR_IO;
        }
    }
    if (tmp_path != NULL) {
        if (!committed) {
#if ASMIE_OS_WINDOWS
            (void)remove(tmp_path);
#else
            (void)unlink(tmp_path);
#endif
        }
        free(tmp_path);
    }
    return st;
}

asmie_status_t asmie_lora_load_file(asmie_lora_t *lora,
                                    const char *path,
                                    const uint8_t *expected_sha256) {
    if (!lora || !path || path[0] == '\0') {
        return ASMIE_ERR_INVALID_ARG;
    }
    asmie_fs_memzero(lora, sizeof(*lora));

    asmie_io_t io;
    asmie_fs_memzero(&io, sizeof(io));
    asmie_status_t st = asmie_io_open_file(&io, path);
    if (st != ASMIE_OK) {
        return st;
    }

    if (io.size < 48U) {
        asmie_io_close(&io);
        return ASMIE_ERR_FORMAT;
    }

    uint8_t hdr_raw[48];
    if (io.read_at(io.ctx, 0U, hdr_raw, 48U) != 48) {
        asmie_io_close(&io);
        return ASMIE_ERR_IO;
    }

    asmie_lora_file_hdr_t hdr;
    hdr.magic         = fr_get_u32_le(hdr_raw + 0);
    hdr.version       = fr_get_u16_le(hdr_raw + 4);
    hdr.reserved0     = fr_get_u16_le(hdr_raw + 6);
    hdr.flags         = fr_get_u32_le(hdr_raw + 8);
    hdr.n_layers      = fr_get_u32_le(hdr_raw + 12);
    hdr.rank          = fr_get_u32_le(hdr_raw + 16);
    hdr.alpha         = asmie_bits_to_f32(fr_get_u32_le(hdr_raw + 20));
    hdr.hidden_size   = fr_get_u32_le(hdr_raw + 24);
    hdr.kv_dim        = fr_get_u32_le(hdr_raw + 28);
    hdr.ffn_dim       = fr_get_u32_le(hdr_raw + 32);
    hdr.target_mask   = fr_get_u32_le(hdr_raw + 36);
    hdr.payload_bytes = fr_get_u64_le(hdr_raw + 40);

    if (hdr.magic != ASMIE_LORA_MAGIC) {
        asmie_io_close(&io);
        return ASMIE_ERR_FORMAT;
    }
    if (hdr.version != ASMIE_LORA_VERSION ||
        (hdr.flags & ~ASMIE_LORA_FLAG_HAS_SHA256) != 0U) {
        asmie_io_close(&io);
        return ASMIE_ERR_UNSUPPORTED;
    }
    if (hdr.reserved0 != 0U || !asmie_fs_isfinitef(hdr.alpha)) {
        asmie_io_close(&io);
        return ASMIE_ERR_FORMAT;
    }

    uint64_t expected_payload = 0U;
    st = lora_calc_payload_bytes(hdr.n_layers, hdr.rank,
                                 hdr.hidden_size, hdr.kv_dim, hdr.ffn_dim,
                                 hdr.target_mask, &expected_payload);
    if (st != ASMIE_OK || expected_payload != hdr.payload_bytes) {
        asmie_io_close(&io);
        return ASMIE_ERR_CORRUPT;
    }

    int      has_sha       = ((hdr.flags & ASMIE_LORA_FLAG_HAS_SHA256) != 0U) ? 1 : 0;
    uint64_t body_bytes    = UINT64_C(48) + hdr.payload_bytes;
    uint64_t expected_size = body_bytes + (has_sha ? UINT64_C(32) : UINT64_C(0));
    if (io.size != expected_size) {
        asmie_io_close(&io);
        return ASMIE_ERR_CORRUPT;
    }

    uint8_t body_sha[32];
    st = asmie_io_sha256(&io, 0U, body_bytes, body_sha);
    if (st != ASMIE_OK) {
        asmie_io_close(&io);
        return st;
    }

    if (has_sha) {
        uint8_t embedded_sha[32];
        if (io.read_at(io.ctx, body_bytes, embedded_sha, 32U) != 32) {
            asmie_io_close(&io);
            return ASMIE_ERR_IO;
        }
        if (!asmie_ct_memeq(body_sha, embedded_sha, 32U)) {
            asmie_io_close(&io);
            return ASMIE_ERR_CORRUPT;
        }
    }

    if (expected_sha256 != NULL) {
        uint8_t full_sha[32];
        if (has_sha) {
            st = asmie_io_sha256(&io, 0U, io.size, full_sha);
            if (st != ASMIE_OK) {
                asmie_io_close(&io);
                return st;
            }
        } else {
            asmie_fs_memcpy(full_sha, body_sha, 32U);
        }
        /* Accept either full-file SHA-256 (sha256sum) or verified embedded body SHA-256 */
        int match_full = asmie_ct_memeq(full_sha, expected_sha256, 32U);
        int match_body = has_sha ? asmie_ct_memeq(body_sha, expected_sha256, 32U) : 0;
        if (!match_full && !match_body) {
            asmie_io_close(&io);
            return ASMIE_ERR_CORRUPT;
        }
    }

    /* Single owned allocation for layer pointer array + FP32 weight payload */
    size_t layers_bytes = 0U;
    size_t total_alloc  = 0U;
    if (!fr_mul_sz_checked((size_t)hdr.n_layers, sizeof(asmie_lora_layer_t), &layers_bytes)) {
        asmie_io_close(&io);
        return ASMIE_ERR_OVERFLOW;
    }
    size_t layers_aligned = asmie_align_up(layers_bytes, 64U);
    if (layers_aligned < layers_bytes ||
        hdr.payload_bytes > (uint64_t)(~(size_t)0U) ||
        !fr_add_sz_checked(layers_aligned, (size_t)hdr.payload_bytes, &total_alloc)) {
        asmie_io_close(&io);
        return ASMIE_ERR_OVERFLOW;
    }

    uint8_t *blob = (uint8_t *)malloc(total_alloc);
    if (!blob) {
        asmie_io_close(&io);
        return ASMIE_ERR_OOM;
    }

    asmie_lora_layer_t *layers  = (asmie_lora_layer_t *)(void *)blob;
    uint8_t            *payload = blob + layers_aligned;
    asmie_fs_memzero(layers, layers_aligned);

    size_t pay_sz = (size_t)hdr.payload_bytes;
    size_t done   = 0U;
    while (done < pay_sz) {
        size_t chunk = pay_sz - done;
        if (chunk > (size_t)(16U * 1024U * 1024U)) {
            chunk = (size_t)(16U * 1024U * 1024U);
        }
        int64_t got = io.read_at(io.ctx, UINT64_C(48) + (uint64_t)done,
                                 payload + done, chunk);
        if (got != (int64_t)chunk) {
            asmie_secure_zero(blob, total_alloc);
            free(blob);
            asmie_io_close(&io);
            return ASMIE_ERR_IO;
        }
        done += chunk;
    }
    asmie_io_close(&io);

    /* Convert LE wire words to host-endian FP32 in place (no-op on little-endian CPUs) */
    {
        const uint16_t endian_probe = UINT16_C(0x0102);
        const uint8_t *ep = (const uint8_t *)&endian_probe;
        if (ep[0] == 0x01U) {
            size_t n_floats = pay_sz / 4U;
            size_t fi;
            float *pf = (float *)(void *)payload;
            for (fi = 0U; fi < n_floats; fi++) {
                pf[fi] = asmie_bits_to_f32(fr_get_u32_le(payload + fi * 4U));
            }
        }
    }

    /* Wire per-layer A/B pointers directly into payload */
    const float *cur = (const float *)(const void *)payload;
    uint32_t l, bit;
    for (l = 0U; l < hdr.n_layers; l++) {
        for (bit = 0U; bit < 7U; bit++) {
            if ((hdr.target_mask & (UINT32_C(1) << bit)) == 0U) {
                continue;
            }
            uint32_t in_d = 0U, out_d = 0U;
            lora_target_dims(bit, hdr.hidden_size, hdr.kv_dim, hdr.ffn_dim,
                             &in_d, &out_d);
            size_t a_n = (size_t)hdr.rank * (size_t)in_d;
            size_t b_n = (size_t)out_d * (size_t)hdr.rank;
            const float *ap = cur;
            const float *bp = cur + a_n;
            lora_layer_set_ptrs(&layers[l], bit, ap, bp);
            cur += a_n + b_n;
        }
    }

    lora->n_layers    = hdr.n_layers;
    lora->rank        = hdr.rank;
    lora->alpha       = hdr.alpha;
    lora->scale       = hdr.alpha / (float)hdr.rank;
    lora->hidden_size = hdr.hidden_size;
    lora->kv_dim      = hdr.kv_dim;
    lora->ffn_dim     = hdr.ffn_dim;
    lora->layers      = layers;
    lora->blob_alloc  = blob;
    lora->blob_bytes  = total_alloc;
    asmie_fs_memcpy(lora->sha256, body_sha, 32U);
    return ASMIE_OK;
}
#endif /* !ASMIE_FREESTANDING */

void asmie_lora_free(asmie_lora_t *lora) {
    if (!lora) {
        return;
    }
    if (lora->blob_alloc != NULL) {
        if (lora->blob_bytes > 0U) {
            asmie_secure_zero(lora->blob_alloc, lora->blob_bytes);
        }
#if !ASMIE_FREESTANDING
        free(lora->blob_alloc);
#endif
    }
    asmie_fs_memzero(lora, sizeof(*lora));
}

asmie_status_t asmie_ctx_attach_lora(asmie_ctx_t *ctx,
                                     const asmie_lora_t *lora) {
    if (!ctx || !ctx->model || !lora || !lora->layers) {
        return ASMIE_ERR_INVALID_ARG;
    }
#if ASMIE_ARCH_ARM_CORTEX_M
    return ASMIE_ERR_UNSUPPORTED;
#else
    const asmie_model_config_t *cfg = &ctx->model->cfg;
    if (lora->n_layers == 0U || lora->n_layers > cfg->n_layers ||
        lora->rank == 0U || !asmie_fs_isfinitef(lora->scale) ||
        lora->hidden_size != cfg->hidden_size) {
        return ASMIE_ERR_INVALID_ARG;
    }

    uint32_t n_heads    = (cfg->n_heads > 0U) ? cfg->n_heads : 1U;
    uint32_t n_kv_heads = (cfg->n_kv_heads > 0U) ? cfg->n_kv_heads : n_heads;
    uint32_t head_dim   = (cfg->head_dim > 0U) ? cfg->head_dim : (cfg->hidden_size / n_heads);
    uint32_t v_head_dim = (cfg->v_head_dim > 0U) ? cfg->v_head_dim : head_dim;
    uint32_t q_dim      = n_heads * head_dim;
    uint32_t kv_dim     = n_kv_heads * head_dim;
    uint32_t v_dim      = n_kv_heads * v_head_dim;
    uint32_t o_in_dim   = n_heads * v_head_dim;
    uint32_t ffn_dim    = (cfg->intermediate_size > 0U) ? cfg->intermediate_size : cfg->hidden_size;

    uint32_t l;
    for (l = 0U; l < lora->n_layers; l++) {
        const asmie_lora_layer_t *ll = &lora->layers[l];
        if (((ll->wq_a == NULL)     != (ll->wq_b == NULL)) ||
            ((ll->wk_a == NULL)     != (ll->wk_b == NULL)) ||
            ((ll->wv_a == NULL)     != (ll->wv_b == NULL)) ||
            ((ll->wo_a == NULL)     != (ll->wo_b == NULL)) ||
            ((ll->w_gate_a == NULL) != (ll->w_gate_b == NULL)) ||
            ((ll->w_up_a == NULL)   != (ll->w_up_b == NULL)) ||
            ((ll->w_down_a == NULL) != (ll->w_down_b == NULL))) {
            return ASMIE_ERR_INVALID_ARG;
        }
        if ((ll->wq_a && q_dim != lora->hidden_size) ||
            (ll->wo_a && o_in_dim != lora->hidden_size) ||
            (ll->wk_a && lora->kv_dim != kv_dim) ||
            (ll->wv_a && lora->kv_dim != v_dim) ||
            ((ll->w_gate_a || ll->w_up_a || ll->w_down_a) && lora->ffn_dim != ffn_dim)) {
            return ASMIE_ERR_INVALID_ARG;
        }
    }

    ctx->attached_lora = (const void *)lora;
    return ASMIE_OK;
#endif
}

void asmie_ctx_detach_lora(asmie_ctx_t *ctx) {
    if (!ctx) {
        return;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    ctx->attached_lora = NULL;
#endif
}

/* ============================================================================
 * 3. Radix Prefix KV & Recurrent State Snapshot / Restore (ASPX + CRC32)
 *
 * Wire layout (little-endian, 96-byte header + compact active payload):
 *   [0..3]   uint32 magic            (ASMIE_PREFIX_MAGIC = "ASPX")
 *   [4..5]   uint16 version          (ASMIE_PREFIX_VERSION = 1)
 *   [6..7]   uint16 reserved0        (0)
 *   [8..11]  uint32 crc32            (IEEE 802.3 CRC32 over bytes [12..total_bytes))
 *   [12..15] uint32 n_layers
 *   [16..19] uint32 hidden_size
 *   [20..23] uint32 vocab_size
 *   [24..27] uint32 n_kv_heads
 *   [28..31] uint32 head_dim
 *   [32..35] uint32 v_head_dim
 *   [36..39] uint32 kv_dtype
 *   [40..43] uint32 max_seq_len
 *   [44..47] uint32 sink_len
 *   [48..51] uint32 seq_len
 *   [52..55] uint32 ring_head
 *   [56..59] uint32 active_slots
 *   [60..63] uint32 ctx_state_flags  (bit 0: TURBOQUANT_KV, bit 1: HAS_EMBEDDING, bit 2: HAS_KV_PLANES, bit 3: HAS_I8_SCALES)
 *   [64..67] uint32 turboquant_seed
 *   [68..71] uint32 deltanet_floats
 *   [72..75] uint32 history_len
 *   [76..79] uint32 token_stride_k
 *   [80..87] uint64 total_seen
 *   [88..95] uint64 ssm_state_bytes
 *
 * Payload order immediately following header [96..total_bytes):
 *   1. Active K + V planes (layer-major, head-major, active_slots * token_stride_k each)
 *   2. Active I8 k_scales + v_scales (if HAS_I8_SCALES)
 *   3. SSM recurrent state (ssm_state_bytes if > 0)
 *   4. DeltaNet recurrent state (deltanet_floats * 4 if > 0)
 *   5. Persistent logits[vocab_size] (vocab_size * 4 if ctx->logits != NULL)
 *   6. Persistent last_embedding[hidden_size] (if HAS_EMBEDDING)
 *   7. Speculative rolling history_tokens[history_len] (history_len * 4 if > 0)
 * ============================================================================ */

#define ASMIE_PREFIX_HDR_BYTES      96U
#define ASMIE_PFLAG_TURBOQUANT      (UINT32_C(1) << 0)
#define ASMIE_PFLAG_HAS_EMBEDDING   (UINT32_C(1) << 1)
#define ASMIE_PFLAG_HAS_KV_PLANES   (UINT32_C(1) << 2)
#define ASMIE_PFLAG_HAS_I8_SCALES   (UINT32_C(1) << 3)
#define ASMIE_PFLAG_HAS_LOGITS      (UINT32_C(1) << 4)

#if !ASMIE_ARCH_ARM_CORTEX_M
typedef struct prefix_plan_s {
    uint32_t active_slots;
    uint32_t state_flags;
    uint32_t hist_len;
    size_t   kv_plane_bytes;
    size_t   scale_plane_bytes;
    size_t   ssm_bytes;
    size_t   dn_bytes;
    size_t   logits_bytes;
    size_t   emb_bytes;
    size_t   hist_bytes;
    size_t   total_bytes;
} prefix_plan_t;

static int prefix_build_plan(const asmie_ctx_t *ctx, prefix_plan_t *p) {
    if (!ctx || !ctx->model || !p) {
        return 0;
    }
    asmie_fs_memzero(p, sizeof(*p));

    const asmie_kv_cache_t *kv = &ctx->kv;
    const asmie_model_config_t *cfg = &ctx->model->cfg;

    if ((ctx->params.flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U) {
        p->state_flags |= ASMIE_PFLAG_TURBOQUANT;
    }

    int has_kv = (kv->k_data != NULL && kv->v_data != NULL &&
                  kv->n_layers > 0U && kv->n_kv_heads > 0U &&
                  kv->max_seq_len > 0U) ? 1 : 0;
    if (has_kv) {
        p->state_flags |= ASMIE_PFLAG_HAS_KV_PLANES;
        /* Save only active slots when ring has not wrapped yet */
        if (kv->ring_head == kv->sink_len && kv->seq_len <= kv->max_seq_len) {
            p->active_slots = kv->seq_len;
        } else {
            p->active_slots = kv->max_seq_len;
        }

        size_t lh = 0U, slot_b = 0U;
        if (!fr_mul_sz_checked((size_t)kv->n_layers, (size_t)kv->n_kv_heads, &lh) ||
            !fr_mul_sz_checked((size_t)p->active_slots, kv->token_stride_k, &slot_b) ||
            !fr_mul_sz_checked(lh, slot_b, &p->kv_plane_bytes)) {
            return 0;
        }

        if (kv->kv_dtype == ASMIE_DTYPE_I8 && kv->k_scales && kv->v_scales) {
            p->state_flags |= ASMIE_PFLAG_HAS_I8_SCALES;
            size_t sc_slots = 0U;
            if (!fr_mul_sz_checked(lh, (size_t)p->active_slots, &sc_slots) ||
                !fr_mul_sz_checked(sc_slots, sizeof(float), &p->scale_plane_bytes)) {
                return 0;
            }
        }
    }

    if (kv->ssm_conv_state && kv->ssm_state_bytes > 0U) {
        p->ssm_bytes = kv->ssm_state_bytes;
    }

    if (ctx->deltanet_state && ctx->deltanet_state_floats > 0U) {
        if (!fr_mul_sz_checked((size_t)ctx->deltanet_state_floats, sizeof(float), &p->dn_bytes)) {
            return 0;
        }
    }

    if (ctx->logits && cfg->vocab_size > 0U) {
        p->state_flags |= ASMIE_PFLAG_HAS_LOGITS;
        if (!fr_mul_sz_checked((size_t)cfg->vocab_size, sizeof(float), &p->logits_bytes)) {
            return 0;
        }
    }

    if (ctx->has_embedding != 0U && ctx->last_embedding && cfg->hidden_size > 0U) {
        p->state_flags |= ASMIE_PFLAG_HAS_EMBEDDING;
        if (!fr_mul_sz_checked((size_t)cfg->hidden_size, sizeof(float), &p->emb_bytes)) {
            return 0;
        }
    }

    if (ctx->spec.history_tokens && ctx->spec.history_len > 0U &&
        ctx->spec.history_len <= ctx->spec.history_cap) {
        p->hist_len = ctx->spec.history_len;
        if (!fr_mul_sz_checked((size_t)p->hist_len, sizeof(int32_t), &p->hist_bytes)) {
            return 0;
        }
    }

    size_t tot = ASMIE_PREFIX_HDR_BYTES;
    if (!fr_add_sz_checked(tot, p->kv_plane_bytes, &tot) ||
        !fr_add_sz_checked(tot, p->kv_plane_bytes, &tot) ||
        !fr_add_sz_checked(tot, p->scale_plane_bytes, &tot) ||
        !fr_add_sz_checked(tot, p->scale_plane_bytes, &tot) ||
        !fr_add_sz_checked(tot, p->ssm_bytes, &tot) ||
        !fr_add_sz_checked(tot, p->dn_bytes, &tot) ||
        !fr_add_sz_checked(tot, p->logits_bytes, &tot) ||
        !fr_add_sz_checked(tot, p->emb_bytes, &tot) ||
        !fr_add_sz_checked(tot, p->hist_bytes, &tot)) {
        return 0;
    }
    p->total_bytes = tot;
    return 1;
}
#endif

size_t asmie_ctx_prefix_size(const asmie_ctx_t *ctx) {
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(ctx);
    return 0U;
#else
    prefix_plan_t plan;
    if (!prefix_build_plan(ctx, &plan)) {
        return 0U;
    }
    return plan.total_bytes;
#endif
}

asmie_status_t asmie_ctx_prefix_save(const asmie_ctx_t *ctx,
                                     uint8_t *buf,
                                     size_t cap,
                                     size_t *out_bytes) {
    if (out_bytes) {
        *out_bytes = 0U;
    }
    if (!ctx || !ctx->model || !buf) {
        return ASMIE_ERR_INVALID_ARG;
    }
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(cap);
    return ASMIE_ERR_UNSUPPORTED;
#else
    prefix_plan_t plan;
    if (!prefix_build_plan(ctx, &plan)) {
        return ASMIE_ERR_STATE;
    }
    if (cap < plan.total_bytes) {
        return ASMIE_ERR_BOUNDS;
    }

    const asmie_kv_cache_t     *kv  = &ctx->kv;
    const asmie_model_config_t *cfg = &ctx->model->cfg;

    asmie_fs_memzero(buf, ASMIE_PREFIX_HDR_BYTES);
    fr_put_u32_le(buf + 0,  ASMIE_PREFIX_MAGIC);
    fr_put_u16_le(buf + 4,  ASMIE_PREFIX_VERSION);
    fr_put_u16_le(buf + 6,  0U);
    fr_put_u32_le(buf + 8,  0U); /* CRC32 filled after payload copy */
    fr_put_u32_le(buf + 12, cfg->n_layers);
    fr_put_u32_le(buf + 16, cfg->hidden_size);
    fr_put_u32_le(buf + 20, cfg->vocab_size);
    fr_put_u32_le(buf + 24, kv->n_kv_heads);
    fr_put_u32_le(buf + 28, kv->head_dim);
    fr_put_u32_le(buf + 32, kv->v_head_dim);
    fr_put_u32_le(buf + 36, (uint32_t)kv->kv_dtype);
    fr_put_u32_le(buf + 40, kv->max_seq_len);
    fr_put_u32_le(buf + 44, kv->sink_len);
    fr_put_u32_le(buf + 48, kv->seq_len);
    fr_put_u32_le(buf + 52, kv->ring_head);
    fr_put_u32_le(buf + 56, plan.active_slots);
    fr_put_u32_le(buf + 60, plan.state_flags);
    fr_put_u32_le(buf + 64, ctx->turboquant_seed);
    fr_put_u32_le(buf + 68, (ctx->deltanet_state != NULL) ? ctx->deltanet_state_floats : 0U);
    fr_put_u32_le(buf + 72, plan.hist_len);
    fr_put_u32_le(buf + 76, (uint32_t)kv->token_stride_k);
    fr_put_u64_le(buf + 80, kv->total_seen);
    fr_put_u64_le(buf + 88, (uint64_t)plan.ssm_bytes);

    size_t off = ASMIE_PREFIX_HDR_BYTES;

    /* 1. Active K and V planes */
    if ((plan.state_flags & ASMIE_PFLAG_HAS_KV_PLANES) != 0U && plan.active_slots > 0U) {
        size_t copy_bytes = (size_t)plan.active_slots * kv->token_stride_k;
        uint32_t l, h;
        for (l = 0U; l < kv->n_layers; l++) {
            const uint8_t *kl = (const uint8_t *)kv->k_data + (size_t)l * kv->layer_stride_k;
            for (h = 0U; h < kv->n_kv_heads; h++) {
                asmie_fs_memcpy(buf + off, kl + (size_t)h * kv->head_stride_k, copy_bytes);
                off += copy_bytes;
            }
        }
        for (l = 0U; l < kv->n_layers; l++) {
            const uint8_t *vl = (const uint8_t *)kv->v_data + (size_t)l * kv->layer_stride_v;
            for (h = 0U; h < kv->n_kv_heads; h++) {
                asmie_fs_memcpy(buf + off, vl + (size_t)h * kv->head_stride_v, copy_bytes);
                off += copy_bytes;
            }
        }
    }

    /* 2. Active I8 scales */
    if ((plan.state_flags & ASMIE_PFLAG_HAS_I8_SCALES) != 0U && plan.active_slots > 0U) {
        size_t sc_bytes = (size_t)plan.active_slots * sizeof(float);
        uint32_t l, h;
        for (l = 0U; l < kv->n_layers; l++) {
            for (h = 0U; h < kv->n_kv_heads; h++) {
                size_t sc_base = ((size_t)l * (size_t)kv->n_kv_heads + (size_t)h) *
                                 (size_t)kv->max_seq_len;
                asmie_fs_memcpy(buf + off, &kv->k_scales[sc_base], sc_bytes);
                off += sc_bytes;
            }
        }
        for (l = 0U; l < kv->n_layers; l++) {
            for (h = 0U; h < kv->n_kv_heads; h++) {
                size_t sc_base = ((size_t)l * (size_t)kv->n_kv_heads + (size_t)h) *
                                 (size_t)kv->max_seq_len;
                asmie_fs_memcpy(buf + off, &kv->v_scales[sc_base], sc_bytes);
                off += sc_bytes;
            }
        }
    }

    /* 3. SSM recurrent state */
    if (plan.ssm_bytes > 0U) {
        asmie_fs_memcpy(buf + off, kv->ssm_conv_state, plan.ssm_bytes);
        off += plan.ssm_bytes;
    }

    /* 4. Gated DeltaNet recurrent state */
    if (plan.dn_bytes > 0U) {
        asmie_fs_memcpy(buf + off, ctx->deltanet_state, plan.dn_bytes);
        off += plan.dn_bytes;
    }

    /* 5. Logits */
    if (plan.logits_bytes > 0U) {
        asmie_fs_memcpy(buf + off, ctx->logits, plan.logits_bytes);
        off += plan.logits_bytes;
    }

    /* 6. Last embedding */
    if (plan.emb_bytes > 0U) {
        asmie_fs_memcpy(buf + off, ctx->last_embedding, plan.emb_bytes);
        off += plan.emb_bytes;
    }

    /* 7. Speculative N-gram history */
    if (plan.hist_bytes > 0U) {
        asmie_fs_memcpy(buf + off, ctx->spec.history_tokens, plan.hist_bytes);
        off += plan.hist_bytes;
    }

    /* Stamp IEEE CRC32 over [12..total_bytes) using fast v0.5 slicing-by-8 / HW CRC32 */
    uint32_t crc = asmie_v5_crc32_ieee(0U, buf + 12U, off - 12U);
    fr_put_u32_le(buf + 8U, crc);

    if (out_bytes) {
        *out_bytes = off;
    }
    return ASMIE_OK;
#endif
}

asmie_status_t asmie_ctx_prefix_restore(asmie_ctx_t *ctx,
                                        const uint8_t *buf,
                                        size_t len) {
    if (!ctx || !ctx->model || !buf) {
        return ASMIE_ERR_INVALID_ARG;
    }
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(len);
    return ASMIE_ERR_UNSUPPORTED;
#else
    if (len < ASMIE_PREFIX_HDR_BYTES) {
        return ASMIE_ERR_FORMAT;
    }

    uint32_t magic      = fr_get_u32_le(buf + 0);
    uint16_t version    = fr_get_u16_le(buf + 4);
    uint16_t reserved0  = fr_get_u16_le(buf + 6);
    uint32_t stored_crc = fr_get_u32_le(buf + 8);
    if (magic != ASMIE_PREFIX_MAGIC) {
        return ASMIE_ERR_FORMAT;
    }
    if (version != ASMIE_PREFIX_VERSION) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    if (reserved0 != 0U) {
        return ASMIE_ERR_FORMAT;
    }

    /* Verify integrity BEFORE touching any destination state (fast v0.5 IEEE CRC32) */
    uint32_t calc_crc = asmie_v5_crc32_ieee(0U, buf + 12U, len - 12U);
    if (calc_crc != stored_crc) {
        return ASMIE_ERR_CORRUPT;
    }

    uint32_t n_layers     = fr_get_u32_le(buf + 12);
    uint32_t hidden_size  = fr_get_u32_le(buf + 16);
    uint32_t vocab_size   = fr_get_u32_le(buf + 20);
    uint32_t n_kv_heads   = fr_get_u32_le(buf + 24);
    uint32_t head_dim     = fr_get_u32_le(buf + 28);
    uint32_t v_head_dim   = fr_get_u32_le(buf + 32);
    uint32_t kv_dtype_u   = fr_get_u32_le(buf + 36);
    uint32_t max_seq_len  = fr_get_u32_le(buf + 40);
    uint32_t sink_len     = fr_get_u32_le(buf + 44);
    uint32_t seq_len      = fr_get_u32_le(buf + 48);
    uint32_t ring_head    = fr_get_u32_le(buf + 52);
    uint32_t active_slots = fr_get_u32_le(buf + 56);
    uint32_t state_flags  = fr_get_u32_le(buf + 60);
    uint32_t tq_seed      = fr_get_u32_le(buf + 64);
    uint32_t dn_floats    = fr_get_u32_le(buf + 68);
    uint32_t hist_len     = fr_get_u32_le(buf + 72);
    uint32_t tok_stride_k = fr_get_u32_le(buf + 76);
    uint64_t total_seen   = fr_get_u64_le(buf + 80);
    uint64_t ssm_bytes_u  = fr_get_u64_le(buf + 88);

    const asmie_model_config_t *cfg = &ctx->model->cfg;
    asmie_kv_cache_t           *kv  = &ctx->kv;

    /* Validate model & context compatibility strictly */
    if (n_layers != cfg->n_layers ||
        hidden_size != cfg->hidden_size ||
        vocab_size != cfg->vocab_size ||
        n_kv_heads != kv->n_kv_heads ||
        head_dim != kv->head_dim ||
        v_head_dim != kv->v_head_dim ||
        kv_dtype_u != (uint32_t)kv->kv_dtype ||
        sink_len != kv->sink_len) {
        return ASMIE_ERR_FORMAT;
    }

    int snap_tq = ((state_flags & ASMIE_PFLAG_TURBOQUANT) != 0U) ? 1 : 0;
    int ctx_tq  = ((ctx->params.flags & ASMIE_CTX_FLAG_TURBOQUANT_KV) != 0U) ? 1 : 0;
    if (snap_tq != ctx_tq) {
        return ASMIE_ERR_FORMAT;
    }

    int snap_has_kv = ((state_flags & ASMIE_PFLAG_HAS_KV_PLANES) != 0U) ? 1 : 0;
    int ctx_has_kv  = (kv->k_data != NULL && kv->v_data != NULL) ? 1 : 0;
    if (snap_has_kv != ctx_has_kv) {
        return ASMIE_ERR_FORMAT;
    }
    if (snap_has_kv) {
        if ((size_t)tok_stride_k != kv->token_stride_k) {
            return ASMIE_ERR_FORMAT;
        }
        if (active_slots > kv->max_seq_len || seq_len > kv->max_seq_len) {
            return ASMIE_ERR_BOUNDS;
        }
        /* Wrapped circular ring requires matching ring capacity */
        if (ring_head != sink_len && max_seq_len != kv->max_seq_len) {
            return ASMIE_ERR_BOUNDS;
        }
        if (sink_len > 0U && (ring_head < sink_len || ring_head >= kv->max_seq_len)) {
            return ASMIE_ERR_CORRUPT;
        }
    }

    int snap_has_sc = ((state_flags & ASMIE_PFLAG_HAS_I8_SCALES) != 0U) ? 1 : 0;
    int ctx_has_sc  = (kv->kv_dtype == ASMIE_DTYPE_I8 && kv->k_scales && kv->v_scales) ? 1 : 0;
    if (snap_has_sc != ctx_has_sc) {
        return ASMIE_ERR_FORMAT;
    }

    if (ssm_bytes_u != (uint64_t)kv->ssm_state_bytes) {
        return ASMIE_ERR_FORMAT;
    }
    if (dn_floats != ((ctx->deltanet_state != NULL) ? ctx->deltanet_state_floats : 0U)) {
        return ASMIE_ERR_FORMAT;
    }

    /* Validate exact payload byte length before copying anything */
    size_t kv_plane_bytes = 0U;
    size_t sc_plane_bytes = 0U;
    size_t ssm_bytes      = (size_t)ssm_bytes_u;
    size_t dn_bytes       = 0U;
    size_t logits_bytes   = 0U;
    size_t emb_bytes      = 0U;
    size_t hist_bytes     = 0U;

    if (snap_has_kv) {
        size_t lh = 0U, slot_b = 0U;
        if (!fr_mul_sz_checked((size_t)kv->n_layers, (size_t)kv->n_kv_heads, &lh) ||
            !fr_mul_sz_checked((size_t)active_slots, kv->token_stride_k, &slot_b) ||
            !fr_mul_sz_checked(lh, slot_b, &kv_plane_bytes)) {
            return ASMIE_ERR_OVERFLOW;
        }
        if (snap_has_sc) {
            size_t sc_slots = 0U;
            if (!fr_mul_sz_checked(lh, (size_t)active_slots, &sc_slots) ||
                !fr_mul_sz_checked(sc_slots, sizeof(float), &sc_plane_bytes)) {
                return ASMIE_ERR_OVERFLOW;
            }
        }
    }
    if (dn_floats > 0U &&
        !fr_mul_sz_checked((size_t)dn_floats, sizeof(float), &dn_bytes)) {
        return ASMIE_ERR_OVERFLOW;
    }
    if ((state_flags & ASMIE_PFLAG_HAS_LOGITS) != 0U) {
        if (!ctx->logits) {
            return ASMIE_ERR_STATE;
        }
        if (!fr_mul_sz_checked((size_t)vocab_size, sizeof(float), &logits_bytes)) {
            return ASMIE_ERR_OVERFLOW;
        }
    }
    if ((state_flags & ASMIE_PFLAG_HAS_EMBEDDING) != 0U) {
        if (!ctx->last_embedding) {
            return ASMIE_ERR_STATE;
        }
        if (!fr_mul_sz_checked((size_t)hidden_size, sizeof(float), &emb_bytes)) {
            return ASMIE_ERR_OVERFLOW;
        }
    }
    if (hist_len > 0U &&
        !fr_mul_sz_checked((size_t)hist_len, sizeof(int32_t), &hist_bytes)) {
        return ASMIE_ERR_OVERFLOW;
    }

    size_t expected_len = ASMIE_PREFIX_HDR_BYTES;
    if (!fr_add_sz_checked(expected_len, kv_plane_bytes, &expected_len) ||
        !fr_add_sz_checked(expected_len, kv_plane_bytes, &expected_len) ||
        !fr_add_sz_checked(expected_len, sc_plane_bytes, &expected_len) ||
        !fr_add_sz_checked(expected_len, sc_plane_bytes, &expected_len) ||
        !fr_add_sz_checked(expected_len, ssm_bytes, &expected_len) ||
        !fr_add_sz_checked(expected_len, dn_bytes, &expected_len) ||
        !fr_add_sz_checked(expected_len, logits_bytes, &expected_len) ||
        !fr_add_sz_checked(expected_len, emb_bytes, &expected_len) ||
        !fr_add_sz_checked(expected_len, hist_bytes, &expected_len)) {
        return ASMIE_ERR_OVERFLOW;
    }
    if (len != expected_len) {
        return ASMIE_ERR_CORRUPT;
    }

    /* All checks passed: restore full state atomically */
    size_t off = ASMIE_PREFIX_HDR_BYTES;

    if (snap_has_kv && active_slots > 0U) {
        size_t copy_bytes = (size_t)active_slots * kv->token_stride_k;
        uint32_t l, h;
        for (l = 0U; l < kv->n_layers; l++) {
            uint8_t *kl = (uint8_t *)kv->k_data + (size_t)l * kv->layer_stride_k;
            for (h = 0U; h < kv->n_kv_heads; h++) {
                asmie_fs_memcpy(kl + (size_t)h * kv->head_stride_k, buf + off, copy_bytes);
                off += copy_bytes;
            }
        }
        for (l = 0U; l < kv->n_layers; l++) {
            uint8_t *vl = (uint8_t *)kv->v_data + (size_t)l * kv->layer_stride_v;
            for (h = 0U; h < kv->n_kv_heads; h++) {
                asmie_fs_memcpy(vl + (size_t)h * kv->head_stride_v, buf + off, copy_bytes);
                off += copy_bytes;
            }
        }
    }

    if (snap_has_sc && active_slots > 0U) {
        size_t sc_bytes = (size_t)active_slots * sizeof(float);
        uint32_t l, h;
        for (l = 0U; l < kv->n_layers; l++) {
            for (h = 0U; h < kv->n_kv_heads; h++) {
                size_t sc_base = ((size_t)l * (size_t)kv->n_kv_heads + (size_t)h) *
                                 (size_t)kv->max_seq_len;
                asmie_fs_memcpy(&kv->k_scales[sc_base], buf + off, sc_bytes);
                off += sc_bytes;
            }
        }
        for (l = 0U; l < kv->n_layers; l++) {
            for (h = 0U; h < kv->n_kv_heads; h++) {
                size_t sc_base = ((size_t)l * (size_t)kv->n_kv_heads + (size_t)h) *
                                 (size_t)kv->max_seq_len;
                asmie_fs_memcpy(&kv->v_scales[sc_base], buf + off, sc_bytes);
                off += sc_bytes;
            }
        }
    }

    if (ssm_bytes > 0U && kv->ssm_conv_state) {
        asmie_fs_memcpy(kv->ssm_conv_state, buf + off, ssm_bytes);
        off += ssm_bytes;
    }

    if (dn_bytes > 0U && ctx->deltanet_state) {
        asmie_fs_memcpy(ctx->deltanet_state, buf + off, dn_bytes);
        off += dn_bytes;
    }

    if (logits_bytes > 0U && ctx->logits) {
        asmie_fs_memcpy(ctx->logits, buf + off, logits_bytes);
        off += logits_bytes;
    }

    if (emb_bytes > 0U && ctx->last_embedding) {
        asmie_fs_memcpy(ctx->last_embedding, buf + off, emb_bytes);
        ctx->has_embedding = 1U;
        off += emb_bytes;
    } else {
        ctx->has_embedding = 0U;
    }

    if (hist_bytes > 0U) {
        if (ctx->spec.history_tokens && ctx->spec.history_cap > 0U) {
            uint32_t take = hist_len;
            uint32_t skip = 0U;
            if (take > ctx->spec.history_cap) {
                skip = take - ctx->spec.history_cap;
                take = ctx->spec.history_cap;
            }
            asmie_fs_memcpy(ctx->spec.history_tokens,
                            buf + off + (size_t)skip * sizeof(int32_t),
                            (size_t)take * sizeof(int32_t));
            ctx->spec.history_len = take;
        }
        off += hist_bytes;
    } else {
        ctx->spec.history_len = 0U;
    }

    kv->seq_len          = seq_len;
    kv->ring_head        = ring_head;
    kv->total_seen       = total_seen;
    ctx->turboquant_seed = tq_seed;
    return ASMIE_OK;
#endif
}

/* ============================================================================
 * 4. Training-Free N-Gram / Suffix Speculative Decoding (Zero-Malloc Lossless)
 * ============================================================================ */

#define ASMIE_NGRAM_HIST_CAP 4096U
#define ASMIE_NGRAM_MAX_K    16U

static void ngram_hist_push(int32_t *hist, uint32_t *len, uint32_t cap, int32_t tok) {
    if (*len < cap) {
        hist[(*len)++] = tok;
    } else if (cap > 0U) {
        uint32_t j;
        for (j = 0U; j + 1U < cap; j++) {
            hist[j] = hist[j + 1U];
        }
        hist[cap - 1U] = tok;
    }
}

static uint32_t ngram_lookup_draft(const int32_t *hist,
                                   uint32_t hlen,
                                   uint32_t ngram_len,
                                   int32_t *drafts_out,
                                   uint32_t max_draft) {
    if (hlen < 2U || max_draft == 0U || ngram_len == 0U) {
        return 0U;
    }
    uint32_t n_hi = ngram_len;
    if (n_hi >= hlen) {
        n_hi = hlen - 1U;
    }
    uint32_t n_lo = (ngram_len >= 2U) ? 2U : 1U;
    if (n_lo > n_hi) {
        n_lo = n_hi;
    }

    uint32_t n;
    for (n = n_hi; n >= n_lo; n--) {
        const int32_t *suffix = hist + (hlen - n);
        uint32_t pos = hlen - n;
        while (pos > 0U) {
            pos--;
            uint32_t j;
            int      match = 1;
            for (j = 0U; j < n; j++) {
                if (hist[pos + j] != suffix[j]) {
                    match = 0;
                    break;
                }
            }
            if (match) {
                uint32_t cont = pos + n;
                uint32_t avail = hlen - cont;
                if (avail == 0U) {
                    continue;
                }
                uint32_t take = (avail < max_draft) ? avail : max_draft;
                for (j = 0U; j < take; j++) {
                    drafts_out[j] = hist[cont + j];
                }
                return take;
            }
        }
        if (n == n_lo) {
            break;
        }
    }
    return 0U;
}

static int ngram_emit_cb(const asmie_model_t *model,
                         asmie_token_cb cb,
                         void *user_ctx,
                         int32_t tok_id) {
    if (!cb) {
        return 0;
    }
    char   piece[256];
    size_t plen = 0U;
    asmie_status_t st = asmie_detokenize(&model->tokenizer, tok_id,
                                         piece, sizeof(piece) - 1U, &plen);
    if (st != ASMIE_OK) {
        piece[0] = '\0';
        plen     = 0U;
    } else if (plen < sizeof(piece)) {
        piece[plen] = '\0';
    }
    return cb(tok_id, piece, plen, user_ctx);
}

static int ngram_verify_candidate(asmie_sampler_state_t *sampler,
                                  float *t_logits,
                                  uint32_t vocab_size,
                                  asmie_arena_t *scratch,
                                  int32_t cand,
                                  int32_t *emitted_out) {
    if (asmie_fs_isnanf(sampler->cfg.temperature) ||
        sampler->cfg.temperature <= 1e-7f ||
        sampler->cfg.top_k == 1U) {
        /* Exact greedy parity with asmie_sampler_sample (penalties + grammar included!) */
        int32_t best = asmie_sampler_sample(sampler, t_logits, vocab_size, scratch);
        *emitted_out = best;
        return (best == cand) ? 1 : 0;
    }

    /* Exact Leviathan lossless stochastic verification */
    asmie_sampler_build_probs(sampler, t_logits, vocab_size, scratch);
    float p_cand = (cand >= 0 && (uint32_t)cand < vocab_size) ? t_logits[cand] : 0.0f;
    float u      = asmie_sampler_rand_f32(sampler);
    int   acc    = 0;
    int32_t tok  = cand;

    if (p_cand > 0.0f && u <= p_cand) {
        acc = 1;
    } else {
        if (cand >= 0 && (uint32_t)cand < vocab_size) {
            t_logits[cand] = 0.0f;
        }
        float    rem = 0.0f;
        uint32_t v;
        for (v = 0U; v < vocab_size; v++) {
            rem += t_logits[v];
        }
        if (rem <= 0.0f) {
            tok = cand;
            acc = 1;
        } else {
            float inv = 1.0f / rem;
            for (v = 0U; v < vocab_size; v++) {
                t_logits[v] *= inv;
            }
            tok = asmie_sampler_draw_from_probs(sampler, t_logits, vocab_size);
        }
    }

    asmie_sampler_record_token(sampler, tok);
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (sampler->cfg.grammar && sampler->cfg.grammar_tok &&
        sampler->cfg.grammar->mode != ASMIE_GRAMMAR_NONE) {
        (void)asmie_grammar_accept_token(sampler->cfg.grammar,
                                         sampler->cfg.grammar_tok,
                                         tok);
    }
#endif
    *emitted_out = tok;
    return acc;
}

asmie_status_t asmie_generate_speculative_ngram(
    asmie_ctx_t *ctx,
    const int32_t *prompt,
    size_t n_prompt,
    uint32_t max_new_tokens,
    uint32_t ngram_len,
    uint32_t draft_k,
    const asmie_sampler_config_t *scfg,
    asmie_token_cb cb,
    void *user_ctx,
    asmie_spec_stats_t *stats) {
    if (stats) {
        asmie_fs_memzero(stats, sizeof(*stats));
    }
    if (!ctx || !ctx->model || (n_prompt > 0U && !prompt)) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (n_prompt > (size_t)UINT32_MAX) {
        return ASMIE_ERR_OVERFLOW;
    }
    if (max_new_tokens == 0U) {
        return ASMIE_OK;
    }

    const asmie_model_t *model = ctx->model;
    uint32_t vocab_size = model->cfg.vocab_size;

    uint32_t eff_ngram = (ngram_len > 0U) ? ngram_len : 3U;
    if (eff_ngram > ASMIE_NGRAM_MAX_K) {
        eff_ngram = ASMIE_NGRAM_MAX_K;
    }
    uint32_t eff_draft = (draft_k > 0U) ? draft_k : 4U;
    if (eff_draft > ASMIE_NGRAM_MAX_K) {
        eff_draft = ASMIE_NGRAM_MAX_K;
    }

    asmie_sampler_config_t eff_scfg = scfg ? *scfg : asmie_sampler_default_config();
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (eff_scfg.grammar && !eff_scfg.grammar_tok) {
        eff_scfg.grammar_tok = &model->tokenizer;
    }
#endif
#if ASMIE_FREESTANDING
    int32_t recent_buf[256];
    asmie_fs_memzero(recent_buf, sizeof(recent_buf));
#else
    int32_t recent_buf[256] = { 0 };
#endif
    if (eff_scfg.repeat_last_n > 256U) {
        eff_scfg.repeat_last_n = 256U;
    }
    asmie_sampler_state_t sampler;
    asmie_sampler_init(&sampler, &eff_scfg,
                       (eff_scfg.repeat_last_n > 0U) ? recent_buf : NULL);

#if ASMIE_FREESTANDING
    int32_t  hist[ASMIE_NGRAM_HIST_CAP];
    asmie_fs_memzero(hist, sizeof(hist));
#else
    int32_t  hist[ASMIE_NGRAM_HIST_CAP] = { 0 };
#endif
    uint32_t hist_len = 0U;

    /* Seed rolling history from any existing ctx->spec history (e.g. restored prefix) */
    if (ctx->spec.history_tokens && ctx->spec.history_len > 0U) {
        uint32_t k;
        for (k = 0U; k < ctx->spec.history_len; k++) {
            ngram_hist_push(hist, &hist_len, ASMIE_NGRAM_HIST_CAP,
                            ctx->spec.history_tokens[k]);
        }
    }

    int32_t stop_id = -1;
    if (model->tokenizer.type != ASMIE_TOK_NONE &&
        model->tokenizer.vocab_size > 0U &&
        model->tokenizer.eos_id >= 0) {
        stop_id = model->tokenizer.eos_id;
    }

    uint64_t t0_ns           = asmie_time_ns();
    uint64_t total_drafted   = 0U;
    uint64_t total_accepted  = 0U;
    uint64_t verify_steps    = 0U;
    uint32_t generated       = 0U;
    uint32_t pos             = (uint32_t)ctx->kv.total_seen;
    float   *logits          = NULL;
    asmie_status_t st        = ASMIE_OK;

    /* 1. Prefill prompt tokens (or resume directly from restored prefix logits) */
    if (n_prompt > 0U) {
        size_t i;
        for (i = 0U; i < n_prompt; i++) {
            asmie_sampler_record_token(&sampler, prompt[i]);
            ngram_hist_push(hist, &hist_len, ASMIE_NGRAM_HIST_CAP, prompt[i]);
            asmie_spec_record_token(&ctx->spec, prompt[i]);
        }
        st = asmie_eval_batch(ctx, prompt, (uint32_t)n_prompt, pos, &logits);
        if (st != ASMIE_OK) {
            goto done;
        }
        pos += (uint32_t)n_prompt;
    } else if (ctx->kv.total_seen > 0U && ctx->logits != NULL) {
        logits = ctx->logits;
    } else {
        int32_t seed_tok = (model->tokenizer.type != ASMIE_TOK_NONE &&
                            model->tokenizer.vocab_size > 0U &&
                            model->tokenizer.bos_id >= 0 &&
                            (uint32_t)model->tokenizer.bos_id < vocab_size)
                               ? model->tokenizer.bos_id
                               : 0;
        asmie_sampler_record_token(&sampler, seed_tok);
        ngram_hist_push(hist, &hist_len, ASMIE_NGRAM_HIST_CAP, seed_tok);
        asmie_spec_record_token(&ctx->spec, seed_tok);
        st = asmie_eval_token(ctx, seed_tok, pos, &logits);
        if (st != ASMIE_OK) {
            goto done;
        }
        pos += 1U;
    }

    /* 2. Sample first token from prompt / prefix logits */
    int32_t next_tok = asmie_sampler_sample(&sampler, logits, vocab_size, &ctx->workspace);
    ngram_hist_push(hist, &hist_len, ASMIE_NGRAM_HIST_CAP, next_tok);
    asmie_spec_record_token(&ctx->spec, next_tok);

    if (stop_id >= 0 && next_tok == stop_id) {
        goto done;
    }
    generated++;
    if (ngram_emit_cb(model, cb, user_ctx, next_tok) != 0) {
        goto done;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (stop_id < 0 && eff_scfg.grammar && asmie_grammar_is_terminal(eff_scfg.grammar)) {
        goto done;
    }
#endif

    /* 3. Training-free suffix N-gram speculative generation loop */
    while (generated < max_new_tokens) {
        if (ctx->kv.sink_len == 0U && pos >= ctx->kv.max_seq_len) {
            break;
        }

        uint32_t rem_gen = max_new_tokens - generated;
        uint32_t gamma   = (rem_gen > 1U) ? eff_draft : 0U;
        if (gamma > rem_gen - 1U) {
            gamma = rem_gen - 1U;
        }
        if (ctx->kv.sink_len == 0U && ctx->kv.max_seq_len > 0U) {
            uint32_t room = ctx->kv.max_seq_len - pos - 1U;
            if (gamma > room) {
                gamma = room;
            }
        }

        int32_t  drafts[ASMIE_NGRAM_MAX_K];
        uint32_t n_draft = (gamma > 0U)
                               ? ngram_lookup_draft(hist, hist_len, eff_ngram, drafts, gamma)
                               : 0U;

        if (n_draft == 0U) {
            /* Standard 1-token step when no suffix match exists */
            st = asmie_eval_token(ctx, next_tok, pos, &logits);
            if (st != ASMIE_OK) {
                goto done;
            }
            pos++;
            verify_steps++;

            next_tok = asmie_sampler_sample(&sampler, logits, vocab_size, &ctx->workspace);
            ngram_hist_push(hist, &hist_len, ASMIE_NGRAM_HIST_CAP, next_tok);
            asmie_spec_record_token(&ctx->spec, next_tok);

            if (stop_id >= 0 && next_tok == stop_id) {
                break;
            }
            generated++;
            if (ngram_emit_cb(model, cb, user_ctx, next_tok) != 0) {
                break;
            }
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (stop_id < 0 && eff_scfg.grammar && asmie_grammar_is_terminal(eff_scfg.grammar)) {
                break;
            }
#endif
            continue;
        }

        /* Verify drafted candidates with ONE batched tiled-GEMM forward pass (weights read ONCE!) */
        verify_steps++;
        total_drafted += (uint64_t)n_draft;

        uint32_t n_acc    = 0U;
        int32_t  cur_in   = next_tok;
        uint32_t cur_pos  = pos;
        int      stopped  = 0;
        uint32_t i;

#if !ASMIE_ARCH_ARM_CORTEX_M
        {
            int      want_bonus = ((generated + n_draft) < max_new_tokens) &&
                                  (ctx->kv.sink_len > 0U || (pos + n_draft) < ctx->kv.max_seq_len);
            uint32_t n_eval     = want_bonus ? (n_draft + 1U) : n_draft;
            int      can_batch  = (n_eval >= 2U) &&
                                  (ctx->kv.ssm_h_state == NULL) &&
                                  (ctx->deltanet_state == NULL) &&
                                  !(ctx->kv.sink_len > 0U &&
                                    ctx->kv.seq_len + n_eval > ctx->kv.max_seq_len) &&
                                  (ctx->kv.sink_len > 0U ||
                                   (pos + n_eval) <= ctx->kv.max_seq_len);
            if (can_batch) {
                int32_t eval_toks[ASMIE_NGRAM_MAX_K + 1U];
                eval_toks[0] = next_tok;
                for (i = 0U; i < n_draft; i++) {
                    eval_toks[i + 1U] = drafts[i];
                }

                float              stack_logits[8192];
                float             *logits_mat  = NULL;
                asmie_arena_mark_t arena_mark  = asmie_arena_mark(&ctx->workspace);
                int                used_arena  = 0;
                int                used_layers = 0;
                size_t             mat_elems   = (size_t)n_eval * (size_t)vocab_size;
                asmie_status_t     bst         = ASMIE_ERR_UNSUPPORTED;

                if (vocab_size > 0U &&
                    (size_t)n_eval <= ((~(size_t)0U) / sizeof(float)) / (size_t)vocab_size) {
                    if (mat_elems <= 8192U) {
                        logits_mat = stack_logits;
                        bst = asmie_eval_batch_all_logits(ctx, eval_toks, n_eval, pos, logits_mat);
                    } else if (asmie_arena_remaining(&ctx->workspace) >=
                               mat_elems * sizeof(float) + 128U) {
                        logits_mat = (float *)asmie_arena_alloc(&ctx->workspace,
                                                                mat_elems * sizeof(float), 64U);
                        if (logits_mat) {
                            used_arena = 1;
                            bst = asmie_eval_batch_all_logits(ctx, eval_toks, n_eval, pos, logits_mat);
                        }
                    } else {
                        bst = asmie_v5_eval_batch_layers(ctx, eval_toks, NULL, NULL, n_eval, pos);
                        if (bst == ASMIE_OK) {
                            used_layers = 1;
                        }
                    }
                }

                if (bst == ASMIE_OK) {
                    uint32_t last_row_used = 0U;
                    for (i = 0U; i < n_draft; i++) {
                        float *t_logits = NULL;
                        if (used_layers) {
                            st = asmie_v5_eval_lm_head_from_batch(ctx, i, &t_logits);
                            if (st != ASMIE_OK) {
                                if (used_arena) asmie_arena_rewind(&ctx->workspace, arena_mark);
                                goto done;
                            }
                        } else {
                            t_logits = logits_mat + (size_t)i * (size_t)vocab_size;
                        }
                        last_row_used = i;
                        cur_pos++;

                        int32_t emitted  = 0;
                        int     accepted = ngram_verify_candidate(&sampler, t_logits, vocab_size,
                                                                  &ctx->workspace, drafts[i], &emitted);
                        ngram_hist_push(hist, &hist_len, ASMIE_NGRAM_HIST_CAP, emitted);
                        asmie_spec_record_token(&ctx->spec, emitted);

                        if (accepted) {
                            n_acc++;
                            total_accepted++;
                        }

                        if (stop_id >= 0 && emitted == stop_id) {
                            stopped  = 1;
                            next_tok = emitted;
                            break;
                        }
                        generated++;
                        next_tok = emitted;
                        if (ngram_emit_cb(model, cb, user_ctx, emitted) != 0) {
                            stopped = 1;
                            break;
                        }
                        if (stop_id < 0 && eff_scfg.grammar &&
                            asmie_grammar_is_terminal(eff_scfg.grammar)) {
                            stopped = 1;
                            break;
                        }
                        if (!accepted || generated >= max_new_tokens) {
                            break;
                        }
                    }

                    /* All drafts accepted -> free bonus token from row `n_draft` (0 extra GEMM!) */
                    if (!stopped && n_acc == n_draft && want_bonus && generated < max_new_tokens) {
                        float *b_logits = NULL;
                        if (used_layers) {
                            st = asmie_v5_eval_lm_head_from_batch(ctx, n_draft, &b_logits);
                            if (st != ASMIE_OK) {
                                if (used_arena) asmie_arena_rewind(&ctx->workspace, arena_mark);
                                goto done;
                            }
                        } else {
                            b_logits = logits_mat + (size_t)n_draft * (size_t)vocab_size;
                        }
                        last_row_used = n_draft;
                        cur_pos++;

                        int32_t bonus = asmie_sampler_sample(&sampler, b_logits, vocab_size, &ctx->workspace);
                        ngram_hist_push(hist, &hist_len, ASMIE_NGRAM_HIST_CAP, bonus);
                        asmie_spec_record_token(&ctx->spec, bonus);

                        next_tok = bonus;
                        if (stop_id >= 0 && bonus == stop_id) {
                            stopped = 1;
                        } else {
                            generated++;
                            if (ngram_emit_cb(model, cb, user_ctx, bonus) != 0) {
                                stopped = 1;
                            } else if (stop_id < 0 && eff_scfg.grammar &&
                                       asmie_grammar_is_terminal(eff_scfg.grammar)) {
                                stopped = 1;
                            }
                        }
                    }

                    /* O(1) KV rollback to exact surviving prefix length `cur_pos` */
                    if (cur_pos < ctx->kv.seq_len) {
                        (void)asmie_kv_rollback(&ctx->kv, cur_pos);
                    }
                    if (!used_layers && logits_mat && ctx->logits) {
                        asmie_fs_memcpy(ctx->logits,
                                        logits_mat + (size_t)last_row_used * (size_t)vocab_size,
                                        (size_t)vocab_size * sizeof(float));
                    }
                    if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
                        if (logits_mat == stack_logits) {
                            asmie_secure_zero(stack_logits, mat_elems * sizeof(float));
                        } else if (used_arena && logits_mat) {
                            asmie_secure_zero(logits_mat, mat_elems * sizeof(float));
                        }
                    }
                    if (used_arena) {
                        asmie_arena_rewind(&ctx->workspace, arena_mark);
                    }

                    pos = cur_pos;
                    if (stopped) {
                        break;
                    }
                    continue;
                }
                if (used_arena) {
                    asmie_arena_rewind(&ctx->workspace, arena_mark);
                }
            }
        }
#endif

        for (i = 0U; i < n_draft; i++) {
            float *t_logits = NULL;
            st = asmie_eval_token(ctx, cur_in, cur_pos, &t_logits);
            if (st != ASMIE_OK) {
                goto done;
            }
            cur_pos++;

            int32_t emitted  = 0;
            int     accepted = ngram_verify_candidate(&sampler, t_logits, vocab_size,
                                                      &ctx->workspace, drafts[i], &emitted);
            ngram_hist_push(hist, &hist_len, ASMIE_NGRAM_HIST_CAP, emitted);
            asmie_spec_record_token(&ctx->spec, emitted);

            if (accepted) {
                n_acc++;
                total_accepted++;
            }

            if (stop_id >= 0 && emitted == stop_id) {
                stopped = 1;
                next_tok = emitted;
                break;
            }
            generated++;
            next_tok = emitted;
            if (ngram_emit_cb(model, cb, user_ctx, emitted) != 0) {
                stopped = 1;
                break;
            }
#if !ASMIE_ARCH_ARM_CORTEX_M
            if (stop_id < 0 && eff_scfg.grammar && asmie_grammar_is_terminal(eff_scfg.grammar)) {
                stopped = 1;
                break;
            }
#endif
            if (!accepted || generated >= max_new_tokens) {
                break;
            }
            cur_in = drafts[i];
        }

        /* All drafts accepted -> evaluate last draft for bonus token */
        if (!stopped && n_acc == n_draft && generated < max_new_tokens &&
            (ctx->kv.sink_len > 0U || cur_pos < ctx->kv.max_seq_len)) {
            float *b_logits = NULL;
            st = asmie_eval_token(ctx, cur_in, cur_pos, &b_logits);
            if (st != ASMIE_OK) {
                goto done;
            }
            cur_pos++;

            int32_t bonus = asmie_sampler_sample(&sampler, b_logits, vocab_size, &ctx->workspace);
            ngram_hist_push(hist, &hist_len, ASMIE_NGRAM_HIST_CAP, bonus);
            asmie_spec_record_token(&ctx->spec, bonus);

            next_tok = bonus;
            if (stop_id >= 0 && bonus == stop_id) {
                stopped = 1;
            } else {
                generated++;
                if (ngram_emit_cb(model, cb, user_ctx, bonus) != 0) {
                    stopped = 1;
                }
#if !ASMIE_ARCH_ARM_CORTEX_M
                else if (stop_id < 0 && eff_scfg.grammar &&
                         asmie_grammar_is_terminal(eff_scfg.grammar)) {
                    stopped = 1;
                }
#endif
            }
        }

        pos = cur_pos;
        if (stopped) {
            break;
        }
    }

done:
    ctx->spec.total_drafted  += total_drafted;
    ctx->spec.total_accepted += total_accepted;
    ctx->spec.total_steps    += verify_steps;
    ctx->perf.spec_drafted    = ctx->spec.total_drafted;
    ctx->perf.spec_accepted   = ctx->spec.total_accepted;

    if (stats) {
        uint64_t t1_ns = asmie_time_ns();
        stats->total_drafted   = total_drafted;
        stats->total_accepted  = total_accepted;
        stats->verify_steps    = verify_steps;
        stats->total_generated = (uint64_t)generated;
        stats->elapsed_ns      = (t1_ns >= t0_ns) ? (t1_ns - t0_ns) : 0U;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if ((ctx->params.flags & ASMIE_CTX_FLAG_ZEROIZE_ON_FREE) != 0U) {
        asmie_secure_zero(recent_buf, sizeof(recent_buf));
        asmie_secure_zero(hist, sizeof(hist));
    }
#endif
    return st;
}

/* ============================================================================
 * 5. Multimodal External Embedding Injection (`asmie_eval_embedding`)
 * ============================================================================ */

asmie_status_t asmie_eval_embedding(asmie_ctx_t *ctx,
                                    const float *emb_vec,
                                    uint32_t dim,
                                    uint32_t pos,
                                    float *logits_out) {
    if (!ctx || !ctx->model || !emb_vec) {
        return ASMIE_ERR_INVALID_ARG;
    }
#if ASMIE_ARCH_ARM_CORTEX_M
    ASMIE_UNUSED(dim);
    ASMIE_UNUSED(pos);
    ASMIE_UNUSED(logits_out);
    return ASMIE_ERR_UNSUPPORTED;
#else
    if (dim == 0U || dim != ctx->model->cfg.hidden_size) {
        return ASMIE_ERR_INVALID_ARG;
    }

    uint64_t t0 = asmie_time_ns();
    float   *internal_logits = NULL;
    asmie_status_t st = asmie_forward_hidden_range(
        ctx, emb_vec, pos, ctx->model->cfg.n_layers, 1, &internal_logits);
    uint64_t t1 = asmie_time_ns();

    if (st == ASMIE_OK) {
        ctx->perf.eval_tokens++;
        if (t1 >= t0) {
            ctx->perf.eval_time_ns += (t1 - t0);
        }
        if (logits_out && internal_logits) {
            asmie_fs_memcpy(logits_out, internal_logits,
                            (size_t)ctx->model->cfg.vocab_size * sizeof(float));
        }
    }
    return st;
#endif
}
