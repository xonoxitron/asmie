/*
 * ASMIE - Assembly Inference Engine
 * format_native.c - Native `.asmie` v1 XIP-Capable Zero-Malloc Loader & Hosted Exporter
 *
 * Strictly freestanding ISO C99 compatible in asmie_load_native():
 *   - ZERO malloc(), ZERO libc calls when opts->meta_buf is supplied!
 *   - Zero-copy pointers directly into Flash ROM / mmap via io->map_ptr!
 *   - Verifies magic, version, alignment, bounds, and optional IEEE CRC32.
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

#include "formats_internal.h"

#if !ASMIE_FREESTANDING
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#if ASMIE_OS_WINDOWS
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <fcntl.h>
#  include <io.h>
#  include <process.h>
#  include <sys/stat.h>
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif
#endif

/* ============================================================================
 * 1. Endian-Safe Deserializers for `.asmie` v1 Fixed Structs
 * ============================================================================ */

static void unpack_file_header(const uint8_t buf[64], asmie_file_header_t *h) {
#if ASMIE_LITTLE_ENDIAN
    fmt_memcpy(h, buf, sizeof(*h));
#else
    h->magic[0]            = buf[0];
    h->magic[1]            = buf[1];
    h->magic[2]            = buf[2];
    h->magic[3]            = buf[3];
    h->version             = fmt_read_u16_le(buf + 4);
    h->header_size         = fmt_read_u16_le(buf + 6);
    h->flags               = fmt_read_u32_le(buf + 8);
    h->tensor_align        = fmt_read_u32_le(buf + 12);
    h->n_tensors           = fmt_read_u32_le(buf + 16);
    h->hparams_offset      = fmt_read_u32_le(buf + 20);
    h->tensor_table_offset = fmt_read_u32_le(buf + 24);
    h->crc32               = fmt_read_u32_le(buf + 28);
    h->vocab_offset        = fmt_read_u64_le(buf + 32);
    h->vocab_size          = fmt_read_u32_le(buf + 40);
    h->hparams_size        = fmt_read_u32_le(buf + 44);
    h->data_offset         = fmt_read_u64_le(buf + 48);
    h->total_file_size     = fmt_read_u64_le(buf + 56);
#endif
}

static void unpack_file_hparams(const uint8_t buf[128], asmie_model_config_t *c) {
    asmie_file_hparams_t fh;
#if ASMIE_LITTLE_ENDIAN
    fmt_memcpy(&fh, buf, sizeof(fh));
#else
    fh.arch                = fmt_read_u32_le(buf + 0);
    fh.norm_type           = fmt_read_u32_le(buf + 4);
    fh.act_type            = fmt_read_u32_le(buf + 8);
    fh.rope_mode           = fmt_read_u32_le(buf + 12);
    fh.weight_dtype        = fmt_read_u32_le(buf + 16);
    fh.model_flags         = fmt_read_u32_le(buf + 20);
    fh.vocab_size          = fmt_read_u32_le(buf + 24);
    fh.hidden_size         = fmt_read_u32_le(buf + 28);
    fh.intermediate_size   = fmt_read_u32_le(buf + 32);
    fh.n_layers            = fmt_read_u32_le(buf + 36);
    fh.n_heads             = fmt_read_u32_le(buf + 40);
    fh.n_kv_heads          = fmt_read_u32_le(buf + 44);
    fh.head_dim            = fmt_read_u32_le(buf + 48);
    fh.max_seq_len         = fmt_read_u32_le(buf + 52);
    fh.rope_dim            = fmt_read_u32_le(buf + 56);
    fh.rope_freq_base      = fmt_read_f32_le(buf + 60);
    fh.rope_freq_scale     = fmt_read_f32_le(buf + 64);
    fh.norm_eps            = fmt_read_f32_le(buf + 68);
    fh.attn_logit_softcap  = fmt_read_f32_le(buf + 72);
    fh.final_logit_softcap = fmt_read_f32_le(buf + 76);
    fh.sliding_window      = fmt_read_u32_le(buf + 80);
    fh.kv_lora_rank        = fmt_read_u32_le(buf + 84);
    fh.q_lora_rank         = fmt_read_u32_le(buf + 88);
    fh.qk_nope_head_dim    = fmt_read_u32_le(buf + 92);
    fh.qk_rope_head_dim    = fmt_read_u32_le(buf + 96);
    fh.v_head_dim          = fmt_read_u32_le(buf + 100);
    fh.n_experts           = fmt_read_u32_le(buf + 104);
    fh.n_experts_used      = fmt_read_u32_le(buf + 108);
    fh.expert_ffn_dim      = fmt_read_u32_le(buf + 112);
    fh.ssm_d_state         = fmt_read_u32_le(buf + 116);
    fh.ssm_d_conv          = fmt_read_u32_le(buf + 120);
    fh.ssm_dt_rank         = fmt_read_u32_le(buf + 124);
#endif
    c->arch                = (asmie_arch_type_t)fh.arch;
    c->norm_type           = (asmie_norm_type_t)fh.norm_type;
    c->act_type            = (asmie_act_type_t)fh.act_type;
    c->rope_mode           = (asmie_rope_mode_t)fh.rope_mode;
    c->weight_dtype        = (asmie_dtype_t)fh.weight_dtype;
    c->flags               = fh.model_flags;
    c->vocab_size          = fh.vocab_size;
    c->hidden_size         = fh.hidden_size;
    c->intermediate_size   = fh.intermediate_size;
    c->n_layers            = fh.n_layers;
    c->n_heads             = fh.n_heads;
    c->n_kv_heads          = fh.n_kv_heads;
    c->head_dim            = fh.head_dim;
    c->max_seq_len         = fh.max_seq_len;
    c->rope_dim            = fh.rope_dim;
    c->rope_freq_base      = fh.rope_freq_base;
    c->rope_freq_scale     = fh.rope_freq_scale;
    c->norm_eps            = fh.norm_eps;
#if !ASMIE_ARCH_ARM_CORTEX_M
    c->attn_logit_softcap  = fh.attn_logit_softcap;
    c->final_logit_softcap = fh.final_logit_softcap;
    c->sliding_window      = fh.sliding_window;
    c->kv_lora_rank        = fh.kv_lora_rank;
    c->q_lora_rank         = fh.q_lora_rank;
    c->qk_nope_head_dim    = fh.qk_nope_head_dim;
    c->qk_rope_head_dim    = fh.qk_rope_head_dim;
    c->v_head_dim          = fh.v_head_dim;
    c->n_experts           = fh.n_experts;
    c->n_experts_used      = fh.n_experts_used;
    c->expert_ffn_dim      = fh.expert_ffn_dim;
    c->ssm_d_state         = fh.ssm_d_state;
    c->ssm_d_conv          = fh.ssm_d_conv;
    c->ssm_dt_rank         = fh.ssm_dt_rank;
#endif
}

static void unpack_tensor_desc(const uint8_t buf[64], asmie_file_tensor_desc_t *d) {
#if ASMIE_LITTLE_ENDIAN
    fmt_memcpy(d, buf, sizeof(*d));
#else
    d->name_hash   = fmt_read_u64_le(buf + 0);
    d->role        = fmt_read_u16_le(buf + 8);
    d->layer_idx   = fmt_read_u16_le(buf + 10);
    d->expert_idx  = fmt_read_u16_le(buf + 12);
    d->dtype       = fmt_read_u16_le(buf + 14);
    d->flags       = fmt_read_u32_le(buf + 16);
    d->n_dims      = fmt_read_u32_le(buf + 20);
    d->ne[0]       = fmt_read_u32_le(buf + 24);
    d->ne[1]       = fmt_read_u32_le(buf + 28);
    d->ne[2]       = fmt_read_u32_le(buf + 32);
    d->ne[3]       = fmt_read_u32_le(buf + 36);
    d->data_offset = fmt_read_u64_le(buf + 40);
    d->data_size   = fmt_read_u64_le(buf + 48);
    d->reserved    = fmt_read_u64_le(buf + 56);
#endif
}

static void unpack_vocab_header(const uint8_t buf[32], asmie_file_vocab_header_t *v) {
#if ASMIE_LITTLE_ENDIAN
    fmt_memcpy(v, buf, sizeof(*v));
#else
    v->tok_type          = fmt_read_u32_le(buf + 0);
    v->vocab_size        = fmt_read_u32_le(buf + 4);
    v->bos_id            = fmt_read_i32_le(buf + 8);
    v->eos_id            = fmt_read_i32_le(buf + 12);
    v->pad_id            = fmt_read_i32_le(buf + 16);
    v->unk_id            = fmt_read_i32_le(buf + 20);
    v->n_merges          = fmt_read_u32_le(buf + 24);
    v->string_blob_bytes = fmt_read_u32_le(buf + 28);
#endif
}

static asmie_status_t verify_native_crc32(const asmie_io_t *io,
                                          uint64_t total_file_size,
                                          uint32_t expected_crc) {
#if ASMIE_ARCH_ARM_CORTEX_M
    size_t rem = (size_t)total_file_size - 64U;
    uint32_t crc = 0U;
    if (io->map_ptr != NULL) {
        const void *p = io->map_ptr(io->ctx, 64U, rem);
        if (p != NULL) {
            crc = fmt_crc32_compute((const uint8_t *)p, rem);
            return (crc == expected_crc) ? ASMIE_OK : ASMIE_ERR_CORRUPT;
        }
    }
    {
        uint8_t chunk[64];
        size_t off = 64U;
        while (rem > 0U) {
            size_t step = (rem > sizeof(chunk)) ? sizeof(chunk) : rem;
            asmie_status_t st = fmt_io_read_exact(io, (uint64_t)off, chunk, step);
            if (st != ASMIE_OK) {
                return st;
            }
            crc = fmt_crc32_update(crc, chunk, step);
            off += step;
            rem -= step;
        }
    }
    return (crc == expected_crc) ? ASMIE_OK : ASMIE_ERR_CORRUPT;
#else
    uint64_t rem = total_file_size - 64U;
    uint32_t crc = 0U;

    if (io->map_ptr != NULL && rem <= (uint64_t)SIZE_MAX) {
        const void *p = io->map_ptr(io->ctx, 64U, (size_t)rem);
        if (p != NULL) {
            crc = fmt_crc32_compute((const uint8_t *)p, (size_t)rem);
            return (crc == expected_crc) ? ASMIE_OK : ASMIE_ERR_CORRUPT;
        }
    }
    {
        uint8_t chunk[256];
        uint64_t off = 64U;
        while (rem > 0U) {
            size_t step = (rem > sizeof(chunk)) ? sizeof(chunk) : (size_t)rem;
            asmie_status_t st = fmt_io_read_exact(io, off, chunk, step);
            if (st != ASMIE_OK) {
                return st;
            }
            crc = fmt_crc32_update(crc, chunk, step);
            off += (uint64_t)step;
            rem -= (uint64_t)step;
        }
    }
    return (crc == expected_crc) ? ASMIE_OK : ASMIE_ERR_CORRUPT;
#endif
}

/* ============================================================================
 * 2. Freestanding Zero-Malloc Native `.asmie` v1 XIP Loader
 * ============================================================================ */

asmie_status_t asmie_load_native(asmie_model_t *model_out,
                                 const asmie_io_t *io,
                                 const asmie_load_options_t *opts) {
    uint8_t hdr_raw[64];
    uint8_t hp_raw[128];
    asmie_file_header_t hdr;
    asmie_status_t st;
    int can_xip;
    int stream_mode;
    int copy_payloads;
#if !ASMIE_ARCH_ARM_CORTEX_M
    uint64_t content_end;
#endif
#if !ASMIE_FREESTANDING
    size_t needed_arena;
#endif
    uint32_t i;

    if (!model_out || !io) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (io->size < 192U) {
        return ASMIE_ERR_FORMAT;
    }

#if !ASMIE_ARCH_ARM_CORTEX_M
    /* Direct-call caller-pinned SHA-256 verification */
    if (opts && opts->verify_sha256 != 0U &&
        fmt_has_non_zero_sha256(opts->expected_sha256)) {
        uint8_t actual_sha[32];
        st = asmie_io_sha256(io, 0U, io->size, actual_sha);
        if (st != ASMIE_OK) {
            return st;
        }
        if (!asmie_ct_memeq(actual_sha, opts->expected_sha256, 32U)) {
            return ASMIE_ERR_CORRUPT;
        }
    }
#endif

    fmt_memset(model_out, 0U, sizeof(*model_out));
    model_out->io = *io;
    model_out->format_id = (uint32_t)ASMIE_FMT_ASMIE;

    st = fmt_io_read_exact(io, 0U, hdr_raw, 64U);
    if (st != ASMIE_OK) {
        return st;
    }
    unpack_file_header(hdr_raw, &hdr);

    if (hdr.magic[0] != ASMIE_NATIVE_MAGIC_0 ||
        hdr.magic[1] != ASMIE_NATIVE_MAGIC_1 ||
        hdr.magic[2] != ASMIE_NATIVE_MAGIC_2 ||
        hdr.magic[3] != ASMIE_NATIVE_MAGIC_3) {
        return ASMIE_ERR_FORMAT;
    }
    if (hdr.version != ASMIE_NATIVE_VERSION || hdr.header_size < 64U || hdr.hparams_size < 128U) {
        return ASMIE_ERR_UNSUPPORTED;
    }
    if (hdr.tensor_align == 0U || !asmie_is_pow2((size_t)hdr.tensor_align)) {
        return ASMIE_ERR_ALIGN;
    }
    if (hdr.total_file_size < 192U || hdr.total_file_size > io->size) {
        return ASMIE_ERR_BOUNDS;
    }
#if ASMIE_ARCH_ARM_CORTEX_M
    if (hdr.total_file_size > (uint64_t)UINT32_MAX) {
        return ASMIE_ERR_BOUNDS;
    }
    if (hdr.hparams_offset > hdr.total_file_size - 128U) {
        return ASMIE_ERR_BOUNDS;
    }
    if (hdr.n_tensors == 0U || hdr.n_tensors > FMT_MAX_TENSORS ||
        (uint64_t)hdr.tensor_table_offset + (uint64_t)hdr.n_tensors * 64U > hdr.total_file_size) {
        return ASMIE_ERR_BOUNDS;
    }
    if (hdr.vocab_offset != 0U) {
        if (hdr.vocab_size < 32U ||
            (uint64_t)hdr.vocab_size > hdr.total_file_size ||
            hdr.vocab_offset > hdr.total_file_size - (uint64_t)hdr.vocab_size) {
            return ASMIE_ERR_BOUNDS;
        }
    }
    if (hdr.data_offset > hdr.total_file_size) {
        return ASMIE_ERR_BOUNDS;
    }

    /* Optional IEEE CRC32 check covering [64..total_file_size) */
    if ((!opts || opts->verify_crc != 0U) &&
        ((hdr.flags & ASMIE_FILE_FLAG_HAS_CRC32) != 0U)) {
        st = verify_native_crc32(io, hdr.total_file_size, hdr.crc32);
        if (st != ASMIE_OK) {
            return st;
        }
    }
#else
    content_end = hdr.total_file_size;
    if ((hdr.flags & ASMIE_FILE_FLAG_HAS_SHA256) != 0U) {
        if (hdr.total_file_size < 192U + 32U) {
            return ASMIE_ERR_BOUNDS;
        }
        content_end = hdr.total_file_size - 32U;
    } else if (opts && opts->verify_sha256 != 0U &&
               !fmt_has_non_zero_sha256(opts->expected_sha256)) {
        /* Embedded-only SHA-256 verification explicitly requested, but flag is absent */
        return ASMIE_ERR_CORRUPT;
    }

    if (hdr.hparams_offset > content_end - 128U) {
        return ASMIE_ERR_BOUNDS;
    }
    if (hdr.n_tensors == 0U || hdr.n_tensors > FMT_MAX_TENSORS ||
        (uint64_t)hdr.tensor_table_offset + (uint64_t)hdr.n_tensors * 64U > content_end) {
        return ASMIE_ERR_BOUNDS;
    }
    if (hdr.vocab_offset != 0U) {
        if (hdr.vocab_size < 32U ||
            (uint64_t)hdr.vocab_size > content_end ||
            hdr.vocab_offset > content_end - (uint64_t)hdr.vocab_size) {
            return ASMIE_ERR_BOUNDS;
        }
    }
    if (hdr.data_offset > content_end) {
        return ASMIE_ERR_BOUNDS;
    }

    /* Optional IEEE CRC32 check covering [64..content_end) */
    if ((!opts || opts->verify_crc != 0U) &&
        ((hdr.flags & ASMIE_FILE_FLAG_HAS_CRC32) != 0U)) {
        st = verify_native_crc32(io, content_end, hdr.crc32);
        if (st != ASMIE_OK) {
            return st;
        }
    }

    /* Optional embedded trailing 32B SHA-256 check covering [0..total_file_size-32) */
    if (((hdr.flags & ASMIE_FILE_FLAG_HAS_SHA256) != 0U) &&
        (!opts || opts->verify_crc != 0U || opts->verify_sha256 != 0U)) {
        uint8_t stored_sha[32];
        uint8_t actual_sha[32];
        st = fmt_io_read_exact(io, content_end, stored_sha, 32U);
        if (st != ASMIE_OK) {
            return st;
        }
        st = asmie_io_sha256(io, 0U, content_end, actual_sha);
        if (st != ASMIE_OK) {
            return st;
        }
        if (!asmie_ct_memeq(actual_sha, stored_sha, 32U)) {
            return ASMIE_ERR_CORRUPT;
        }
    }
#endif

    st = fmt_io_read_exact(io, (uint64_t)hdr.hparams_offset, hp_raw, 128U);
    if (st != ASMIE_OK) {
        return st;
    }
    unpack_file_hparams(hp_raw, &model_out->cfg);

    if (model_out->cfg.n_layers == 0U || model_out->cfg.n_layers > FMT_MAX_LAYERS
#if !ASMIE_ARCH_ARM_CORTEX_M
        || model_out->cfg.n_experts > FMT_MAX_EXPERTS ||
        model_out->cfg.hidden_size > FMT_MAX_HIDDEN_SIZE ||
        model_out->cfg.vocab_size > FMT_MAX_VOCAB_SIZE
#endif
    ) {
        return ASMIE_ERR_FORMAT;
    }

    can_xip = (io->map_ptr != NULL);
    stream_mode = (opts && opts->stream_layers != 0U) ? 1 : 0;
#if ASMIE_FREESTANDING
    copy_payloads = 0;
#else
    copy_payloads = (!can_xip && !stream_mode) ? 1 : 0;
#endif

    /* Bind static meta_buf (zero-malloc MCU) or allocate single hosted meta_arena */
    if (opts && opts->meta_buf != NULL) {
        fmt_arena_init(&model_out->meta_arena, opts->meta_buf, opts->meta_buf_bytes, 0U);
        model_out->owns_meta = 0U;
    } else {
#if ASMIE_FREESTANDING
        return ASMIE_ERR_INVALID_ARG;
#else
        /* Compute exact metadata arena footprint with overflow protection */
        {
            size_t lbytes = 0U;
            if (!fmt_size_mul_checked((size_t)model_out->cfg.n_layers, sizeof(asmie_layer_weights_t), &lbytes) ||
                lbytes > SIZE_MAX - 32U) {
                return ASMIE_ERR_OVERFLOW;
            }
            needed_arena = asmie_align_up(lbytes, 16U) + 16U;
            if (model_out->cfg.n_experts > 0U) {
                size_t ebytes = 0U, etot = 0U;
                if (!fmt_size_mul_checked((size_t)model_out->cfg.n_experts, sizeof(asmie_moe_expert_t), &ebytes) ||
                    ebytes > SIZE_MAX - 32U) {
                    return ASMIE_ERR_OVERFLOW;
                }
                ebytes = asmie_align_up(ebytes, 16U) + 16U;
                if (!fmt_size_mul_checked((size_t)model_out->cfg.n_layers, ebytes, &etot) ||
                    !fmt_size_add_checked(needed_arena, etot, &needed_arena)) {
                    return ASMIE_ERR_OVERFLOW;
                }
            }
        }
        if (!can_xip && hdr.vocab_offset != 0U && hdr.vocab_size >= 32U) {
            size_t vsz = 0U;
            if (!fmt_u64_to_size((uint64_t)hdr.vocab_size, &vsz) || vsz > SIZE_MAX - 32U ||
                !fmt_size_add_checked(needed_arena, asmie_align_up(vsz, 16U) + 16U, &needed_arena)) {
                return ASMIE_ERR_OVERFLOW;
            }
        }
        if (copy_payloads) {
            uint64_t payload_sum = 0U;
            for (i = 0U; i < hdr.n_tensors; ++i) {
                uint8_t d_raw[64];
                asmie_file_tensor_desc_t td;
                uint64_t aligned_sz = 0U;
                st = fmt_io_read_exact(io, (uint64_t)hdr.tensor_table_offset + (uint64_t)i * 64U, d_raw, 64U);
                if (st != ASMIE_OK) {
                    return st;
                }
                unpack_tensor_desc(d_raw, &td);
                if (td.data_size > content_end ||
                    td.data_offset > content_end - td.data_size) {
                    return ASMIE_ERR_BOUNDS;
                }
                if (!fmt_align_up_u64_checked(td.data_size, 64U, &aligned_sz) ||
                    !fmt_u64_add_checked(aligned_sz, 64U, &aligned_sz) ||
                    !fmt_u64_add_checked(payload_sum, aligned_sz, &payload_sum) ||
                    payload_sum > content_end + (uint64_t)hdr.n_tensors * 128U) {
                    return ASMIE_ERR_OVERFLOW;
                }
            }
            {
                size_t ps_sz = 0U;
                if (!fmt_u64_to_size(payload_sum, &ps_sz) ||
                    !fmt_size_add_checked(needed_arena, ps_sz, &needed_arena)) {
                    return ASMIE_ERR_OVERFLOW;
                }
            }
        }
        if (needed_arena > FMT_MAX_META_ARENA_BYTES) {
            return ASMIE_ERR_OOM;
        }
        {
            void *mem = malloc(needed_arena);
            if (!mem) {
                return ASMIE_ERR_OOM;
            }
            fmt_arena_init(&model_out->meta_arena, mem, needed_arena, ASMIE_ARENA_FLAG_OWNS_MEMORY);
            model_out->owns_meta = 1U;
        }
#endif
    }

    /* Allocate layer & expert descriptor arrays from meta_arena (n_layers >= 1 validated above) */
    model_out->layers = (asmie_layer_weights_t *)fmt_arena_calloc(
        &model_out->meta_arena,
        (size_t)model_out->cfg.n_layers * sizeof(asmie_layer_weights_t),
        16U);
    if (!model_out->layers) {
        st = ASMIE_ERR_OOM;
        goto fail;
    }
#if !ASMIE_ARCH_ARM_CORTEX_M
    if (model_out->cfg.n_experts > 0U) {
        uint32_t l;
        for (l = 0U; l < model_out->cfg.n_layers; ++l) {
            model_out->layers[l].experts = (asmie_moe_expert_t *)fmt_arena_calloc(
                &model_out->meta_arena,
                (size_t)model_out->cfg.n_experts * sizeof(asmie_moe_expert_t),
                16U);
            if (!model_out->layers[l].experts) {
                st = ASMIE_ERR_OOM;
                goto fail;
            }
        }
    }
#endif

    /* Bind Embedded XIP Vocabulary Section (zero copies when XIP/mmap!) */
    if (((hdr.flags & ASMIE_FILE_FLAG_HAS_VOCAB) != 0U) &&
        hdr.vocab_offset != 0U && hdr.vocab_size >= 32U) {
        const uint8_t *vbase = NULL;
        asmie_file_vocab_header_t vhdr;
        uint64_t v_min_bytes;

        if (can_xip) {
            vbase = (const uint8_t *)fmt_io_map_or_null(io, hdr.vocab_offset, (size_t)hdr.vocab_size);
        }
        if (!vbase) {
            uint8_t *vcopy = (uint8_t *)fmt_arena_alloc(&model_out->meta_arena, (size_t)hdr.vocab_size, 16U);
            if (!vcopy) {
                st = ASMIE_ERR_OOM;
                goto fail;
            }
            st = fmt_io_read_exact(io, hdr.vocab_offset, vcopy, (size_t)hdr.vocab_size);
            if (st != ASMIE_OK) {
                goto fail;
            }
            vbase = vcopy;
        }
        if (((uintptr_t)vbase & 3U) != 0U) {
            st = ASMIE_ERR_ALIGN;
            goto fail;
        }
        unpack_vocab_header(vbase, &vhdr);
        if (vhdr.tok_type > (uint32_t)ASMIE_TOK_RAW_BYTE ||
            vhdr.vocab_size > FMT_MAX_VOCAB_SIZE) {
            st = ASMIE_ERR_CORRUPT;
            goto fail;
        }
        v_min_bytes = 32U + (uint64_t)vhdr.vocab_size * 10U + (uint64_t)vhdr.string_blob_bytes;
        if (v_min_bytes > (uint64_t)hdr.vocab_size) {
            st = ASMIE_ERR_CORRUPT;
            goto fail;
        }

        model_out->tokenizer.type              = (asmie_tok_type_t)vhdr.tok_type;
        model_out->tokenizer.vocab_size        = vhdr.vocab_size;
        model_out->tokenizer.bos_id            = vhdr.bos_id;
        model_out->tokenizer.eos_id            = vhdr.eos_id;
        model_out->tokenizer.pad_id            = vhdr.pad_id;
        model_out->tokenizer.unk_id            = vhdr.unk_id;
        model_out->tokenizer.eot_id            = -1;
        model_out->tokenizer.token_offsets     = (const uint32_t *)(const void *)(vbase + 32U);
        model_out->tokenizer.token_scores      = (const float *)(const void *)(vbase + 32U + (size_t)vhdr.vocab_size * 4U);
        model_out->tokenizer.token_lens        = (const uint16_t *)(const void *)(vbase + 32U + (size_t)vhdr.vocab_size * 8U);
        model_out->tokenizer.string_blob       = (const char *)(vbase + 32U + (size_t)vhdr.vocab_size * 10U);
        model_out->tokenizer.string_blob_bytes = vhdr.string_blob_bytes;
        model_out->tokenizer.n_merges          = vhdr.n_merges;
        {
            /* Verify every token slice stays strictly within string_blob */
            uint32_t vi;
            for (vi = 0U; vi < vhdr.vocab_size; ++vi) {
                uint32_t off_v = model_out->tokenizer.token_offsets[vi];
                uint32_t len_v = (uint32_t)model_out->tokenizer.token_lens[vi];
                if (len_v > vhdr.string_blob_bytes ||
                    off_v > vhdr.string_blob_bytes - len_v) {
                    st = ASMIE_ERR_CORRUPT;
                    goto fail;
                }
            }
        }
        if (vhdr.n_merges > 0U && v_min_bytes < (uint64_t)hdr.vocab_size) {
            if (vbase[hdr.vocab_size - 1U] != 0U) {
                st = ASMIE_ERR_CORRUPT;
                goto fail;
            }
            model_out->tokenizer.merges_blob = (const char *)(vbase + (size_t)v_min_bytes);
        } else {
            model_out->tokenizer.merges_blob = NULL;
            model_out->tokenizer.n_merges = 0U;
        }
    }

    /* Bind all tensor descriptors directly to Flash XIP / mmap or streaming */
    for (i = 0U; i < hdr.n_tensors; ++i) {
        uint8_t d_raw[64];
        asmie_file_tensor_desc_t td;
        asmie_tensor_t tensor;
        uint64_t expected_bytes = 0U;
        uint32_t tflags;
        void *ptr = NULL;

        st = fmt_io_read_exact(io, (uint64_t)hdr.tensor_table_offset + (uint64_t)i * 64U, d_raw, 64U);
        if (st != ASMIE_OK) {
            goto fail;
        }
        unpack_tensor_desc(d_raw, &td);

        if (td.dtype >= (uint16_t)ASMIE_DTYPE_COUNT || td.n_dims == 0U || td.n_dims > 4U) {
            st = ASMIE_ERR_FORMAT;
            goto fail;
        }
        if (!fmt_tensor_nbytes_checked((asmie_dtype_t)td.dtype, td.n_dims, td.ne, &expected_bytes) ||
            td.data_size < expected_bytes) {
            st = ASMIE_ERR_CORRUPT;
            goto fail;
        }
#if ASMIE_ARCH_ARM_CORTEX_M
        {
            uint32_t total32 = (uint32_t)hdr.total_file_size;
            uint32_t off32 = (uint32_t)td.data_offset;
            uint32_t sz32 = (uint32_t)td.data_size;
            if ((td.data_offset >> 32) != 0U || (td.data_size >> 32) != 0U ||
                sz32 > total32 || off32 > total32 - sz32) {
                st = ASMIE_ERR_BOUNDS;
                goto fail;
            }
            if (hdr.tensor_align > 1U && (off32 & (hdr.tensor_align - 1U)) != 0U) {
                st = ASMIE_ERR_ALIGN;
                goto fail;
            }
        }
#else
        if (td.data_size > content_end ||
            td.data_offset > content_end - td.data_size) {
            st = ASMIE_ERR_BOUNDS;
            goto fail;
        }
        if (hdr.tensor_align > 1U && (td.data_offset & ((uint64_t)hdr.tensor_align - 1U)) != 0U) {
            st = ASMIE_ERR_ALIGN;
            goto fail;
        }
#endif

        tflags = td.flags;
        if (can_xip && !stream_mode) {
            size_t map_sz = 0U;
            const void *p;
            if (!fmt_u64_to_size(td.data_size, &map_sz)) {
                st = ASMIE_ERR_OVERFLOW;
                goto fail;
            }
            p = fmt_io_map_or_null(io, td.data_offset, map_sz);
            if (!p) {
                st = ASMIE_ERR_IO;
                goto fail;
            }
            ptr = (void *)(uintptr_t)p;
            if ((io->flags & ASMIE_IO_FLAG_XIP) != 0U) {
                tflags |= ASMIE_TENSOR_FLAG_XIP;
            }
        } else if (copy_payloads) {
            size_t cp_sz = 0U;
            if (!fmt_u64_to_size(td.data_size, &cp_sz)) {
                st = ASMIE_ERR_OVERFLOW;
                goto fail;
            }
            ptr = fmt_arena_alloc(&model_out->meta_arena, cp_sz, 64U);
            if (!ptr) {
                st = ASMIE_ERR_OOM;
                goto fail;
            }
            st = fmt_io_read_exact(io, td.data_offset, ptr, cp_sz);
            if (st != ASMIE_OK) {
                goto fail;
            }
        } else {
            ptr = NULL;
            tflags |= ASMIE_TENSOR_FLAG_STREAM;
        }

        fmt_tensor_setup(&tensor, (asmie_dtype_t)td.dtype, td.n_dims, td.ne,
                         tflags, ptr, td.data_offset, td.data_size);
        st = fmt_bind_tensor_role(model_out, (asmie_tensor_role_t)td.role,
                                  td.layer_idx, td.expert_idx, 0, &tensor);
        if (st != ASMIE_OK) {
            goto fail;
        }
    }

    if ((io->flags & ASMIE_IO_FLAG_XIP) != 0U) {
        model_out->cfg.flags |= ASMIE_MODEL_FLAG_XIP_WEIGHTS;
    }
    if (stream_mode) {
        model_out->cfg.flags |= ASMIE_MODEL_FLAG_STREAM_LAYERS;
    }
    fmt_finalize_model_config(model_out);
    st = fmt_validate_model_config(model_out);
    if (st != ASMIE_OK) {
        goto fail;
    }
    return ASMIE_OK;

fail:
#if !ASMIE_FREESTANDING
    if (model_out->owns_meta && model_out->meta_arena.base) {
        free(model_out->meta_arena.base);
        model_out->meta_arena.base = NULL;
        model_out->owns_meta = 0U;
    }
#endif
    return st;
}

/* ============================================================================
 * 3. Hosted `.asmie` v1 Pack / Export (`asmie_native_export_file`)
 * ============================================================================ */

#if !ASMIE_FREESTANDING

typedef struct export_item_s {
    asmie_tensor_role_t   role;
    uint16_t              layer_idx;
    uint16_t              expert_idx;
    uint64_t              name_hash;
    const asmie_tensor_t *tensor;
    uint64_t              data_offset;
    uint64_t              data_size;
} export_item_t;

typedef struct export_list_s {
    export_item_t *items;
    uint32_t       count;
    uint32_t       cap;
} export_list_t;

static asmie_status_t export_list_push(export_list_t *list,
                                       asmie_tensor_role_t role,
                                       uint16_t layer_idx,
                                       uint16_t expert_idx,
                                       const asmie_tensor_t *t) {
    char name_buf[64];
    int nlen;
    if (!asmie_tensor_is_valid(t)) {
        return ASMIE_OK;
    }
    if (list->count >= FMT_MAX_TENSORS) {
        return ASMIE_ERR_OVERFLOW;
    }
    if (list->count == list->cap) {
        uint32_t ncap = (list->cap == 0U) ? 64U : (list->cap * 2U);
        size_t alloc_b = 0U;
        export_item_t *ni;
        if (ncap < list->cap || !fmt_size_mul_checked((size_t)ncap, sizeof(export_item_t), &alloc_b)) {
            return ASMIE_ERR_OVERFLOW;
        }
        ni = (export_item_t *)realloc(list->items, alloc_b);
        if (!ni) {
            return ASMIE_ERR_OOM;
        }
        list->items = ni;
        list->cap = ncap;
    }
    nlen = snprintf(name_buf, sizeof(name_buf), "r%u_l%u_e%u",
                    (unsigned)role, (unsigned)layer_idx, (unsigned)expert_idx);
    if (nlen < 0) {
        nlen = 0;
    } else if ((size_t)nlen >= sizeof(name_buf)) {
        nlen = (int)(sizeof(name_buf) - 1U);
    }
    list->items[list->count].role        = role;
    list->items[list->count].layer_idx   = layer_idx;
    list->items[list->count].expert_idx  = expert_idx;
    list->items[list->count].name_hash   = fmt_fnv1a_64(name_buf, (size_t)nlen);
    list->items[list->count].tensor      = t;
    list->items[list->count].data_offset = 0U;
    list->items[list->count].data_size   = (t->io_bytes != 0U)
                                             ? t->io_bytes
                                             : fmt_tensor_nbytes(t->dtype, t->n_dims, t->ne);
    ++list->count;
    return ASMIE_OK;
}

static asmie_status_t write_and_hash(FILE *fp, const uint8_t *buf, size_t len,
                                     uint32_t *crc, fmt_sha256_ctx_t *sha) {
    if (len == 0U) {
        return ASMIE_OK;
    }
    if (fp != NULL && fwrite(buf, 1U, len, fp) != len) {
        return ASMIE_ERR_IO;
    }
    if (crc != NULL) {
        *crc = fmt_crc32_update(*crc, buf, len);
    }
    if (sha != NULL) {
        fmt_sha256_update(sha, buf, len);
    }
    return ASMIE_OK;
}

static asmie_status_t write_zeros_and_hash(FILE *fp, uint64_t count,
                                           uint32_t *crc, fmt_sha256_ctx_t *sha) {
    uint8_t zeros[256];
    fmt_memset(zeros, 0U, sizeof(zeros));
    while (count > 0U) {
        size_t step = (count > sizeof(zeros)) ? sizeof(zeros) : (size_t)count;
        asmie_status_t st = write_and_hash(fp, zeros, step, crc, sha);
        if (st != ASMIE_OK) {
            return st;
        }
        count -= (uint64_t)step;
    }
    return ASMIE_OK;
}

static void pack_file_header(uint8_t buf[64], const asmie_file_header_t *h) {
    fmt_memset(buf, 0U, 64U);
    buf[0] = h->magic[0];
    buf[1] = h->magic[1];
    buf[2] = h->magic[2];
    buf[3] = h->magic[3];
    fmt_write_u16_le(buf + 4,  h->version);
    fmt_write_u16_le(buf + 6,  h->header_size);
    fmt_write_u32_le(buf + 8,  h->flags);
    fmt_write_u32_le(buf + 12, h->tensor_align);
    fmt_write_u32_le(buf + 16, h->n_tensors);
    fmt_write_u32_le(buf + 20, h->hparams_offset);
    fmt_write_u32_le(buf + 24, h->tensor_table_offset);
    fmt_write_u32_le(buf + 28, h->crc32);
    fmt_write_u64_le(buf + 32, h->vocab_offset);
    fmt_write_u32_le(buf + 40, h->vocab_size);
    fmt_write_u32_le(buf + 44, h->hparams_size);
    fmt_write_u64_le(buf + 48, h->data_offset);
    fmt_write_u64_le(buf + 56, h->total_file_size);
}

static void pack_file_hparams(uint8_t buf[128], const asmie_model_config_t *c) {
    fmt_memset(buf, 0U, 128U);
    fmt_write_u32_le(buf + 0,   (uint32_t)c->arch);
    fmt_write_u32_le(buf + 4,   (uint32_t)c->norm_type);
    fmt_write_u32_le(buf + 8,   (uint32_t)c->act_type);
    fmt_write_u32_le(buf + 12,  (uint32_t)c->rope_mode);
    fmt_write_u32_le(buf + 16,  (uint32_t)c->weight_dtype);
    fmt_write_u32_le(buf + 20,  c->flags & ~(ASMIE_MODEL_FLAG_XIP_WEIGHTS | ASMIE_MODEL_FLAG_STREAM_LAYERS));
    fmt_write_u32_le(buf + 24,  c->vocab_size);
    fmt_write_u32_le(buf + 28,  c->hidden_size);
    fmt_write_u32_le(buf + 32,  c->intermediate_size);
    fmt_write_u32_le(buf + 36,  c->n_layers);
    fmt_write_u32_le(buf + 40,  c->n_heads);
    fmt_write_u32_le(buf + 44,  c->n_kv_heads);
    fmt_write_u32_le(buf + 48,  c->head_dim);
    fmt_write_u32_le(buf + 52,  c->max_seq_len);
    fmt_write_u32_le(buf + 56,  c->rope_dim);
    fmt_write_f32_le(buf + 60,  c->rope_freq_base);
    fmt_write_f32_le(buf + 64,  c->rope_freq_scale);
    fmt_write_f32_le(buf + 68,  c->norm_eps);
    fmt_write_f32_le(buf + 72,  c->attn_logit_softcap);
    fmt_write_f32_le(buf + 76,  c->final_logit_softcap);
    fmt_write_u32_le(buf + 80,  c->sliding_window);
    fmt_write_u32_le(buf + 84,  c->kv_lora_rank);
    fmt_write_u32_le(buf + 88,  c->q_lora_rank);
    fmt_write_u32_le(buf + 92,  c->qk_nope_head_dim);
    fmt_write_u32_le(buf + 96,  c->qk_rope_head_dim);
    fmt_write_u32_le(buf + 100, c->v_head_dim);
    fmt_write_u32_le(buf + 104, c->n_experts);
    fmt_write_u32_le(buf + 108, c->n_experts_used);
    fmt_write_u32_le(buf + 112, c->expert_ffn_dim);
    fmt_write_u32_le(buf + 116, c->ssm_d_state);
    fmt_write_u32_le(buf + 120, c->ssm_d_conv);
    fmt_write_u32_le(buf + 124, c->ssm_dt_rank);
}

static asmie_status_t emit_native_body(FILE *fp,
                                       const asmie_model_t *model,
                                       const asmie_file_header_t *hdr,
                                       const export_list_t *list,
                                       uint32_t has_vocab,
                                       uint32_t merges_bytes,
                                       uint32_t *crc,
                                       fmt_sha256_ctx_t *sha) {
    uint8_t hp_buf[128];
    uint64_t cursor;
    uint32_t i;
    asmie_status_t st;

    /* 128B hparams */
    pack_file_hparams(hp_buf, &model->cfg);
    if ((st = write_and_hash(fp, hp_buf, 128U, crc, sha)) != ASMIE_OK) {
        return st;
    }

    /* Tensor descriptor table (64B each) */
    for (i = 0U; i < list->count; ++i) {
        uint8_t d_buf[64];
        const asmie_tensor_t *t = list->items[i].tensor;
        uint32_t clean_flags = t->flags & ~(ASMIE_TENSOR_FLAG_XIP | ASMIE_TENSOR_FLAG_STREAM | ASMIE_TENSOR_FLAG_VIEW);
        fmt_memset(d_buf, 0U, sizeof(d_buf));
        fmt_write_u64_le(d_buf + 0,  list->items[i].name_hash);
        fmt_write_u16_le(d_buf + 8,  (uint16_t)list->items[i].role);
        fmt_write_u16_le(d_buf + 10, list->items[i].layer_idx);
        fmt_write_u16_le(d_buf + 12, list->items[i].expert_idx);
        fmt_write_u16_le(d_buf + 14, (uint16_t)t->dtype);
        fmt_write_u32_le(d_buf + 16, clean_flags);
        fmt_write_u32_le(d_buf + 20, t->n_dims);
        fmt_write_u32_le(d_buf + 24, t->ne[0]);
        fmt_write_u32_le(d_buf + 28, t->ne[1]);
        fmt_write_u32_le(d_buf + 32, t->ne[2]);
        fmt_write_u32_le(d_buf + 36, t->ne[3]);
        fmt_write_u64_le(d_buf + 40, list->items[i].data_offset);
        fmt_write_u64_le(d_buf + 48, list->items[i].data_size);
        if ((st = write_and_hash(fp, d_buf, 64U, crc, sha)) != ASMIE_OK) {
            return st;
        }
    }

    cursor = 192U + (uint64_t)list->count * 64U;

    /* Embedded XIP Vocabulary Section */
    if (has_vocab) {
        uint8_t vhdr_buf[32];
        uint32_t v;
        uint32_t V = model->tokenizer.vocab_size;
        fmt_write_u32_le(vhdr_buf + 0,  (uint32_t)model->tokenizer.type);
        fmt_write_u32_le(vhdr_buf + 4,  V);
        fmt_write_u32_le(vhdr_buf + 8,  (uint32_t)model->tokenizer.bos_id);
        fmt_write_u32_le(vhdr_buf + 12, (uint32_t)model->tokenizer.eos_id);
        fmt_write_u32_le(vhdr_buf + 16, (uint32_t)model->tokenizer.pad_id);
        fmt_write_u32_le(vhdr_buf + 20, (uint32_t)model->tokenizer.unk_id);
        fmt_write_u32_le(vhdr_buf + 24, model->tokenizer.n_merges);
        fmt_write_u32_le(vhdr_buf + 28, model->tokenizer.string_blob_bytes);
        if ((st = write_and_hash(fp, vhdr_buf, 32U, crc, sha)) != ASMIE_OK) {
            return st;
        }

        for (v = 0U; v < V; ++v) {
            uint8_t b[4];
            fmt_write_u32_le(b, model->tokenizer.token_offsets[v]);
            if ((st = write_and_hash(fp, b, 4U, crc, sha)) != ASMIE_OK) {
                return st;
            }
        }
        for (v = 0U; v < V; ++v) {
            uint8_t b[4];
            float sc = model->tokenizer.token_scores ? model->tokenizer.token_scores[v] : 0.0f;
            fmt_write_f32_le(b, sc);
            if ((st = write_and_hash(fp, b, 4U, crc, sha)) != ASMIE_OK) {
                return st;
            }
        }
        for (v = 0U; v < V; ++v) {
            uint8_t b[2];
            fmt_write_u16_le(b, model->tokenizer.token_lens[v]);
            if ((st = write_and_hash(fp, b, 2U, crc, sha)) != ASMIE_OK) {
                return st;
            }
        }
        if ((st = write_and_hash(fp, (const uint8_t *)model->tokenizer.string_blob,
                                 model->tokenizer.string_blob_bytes, crc, sha)) != ASMIE_OK) {
            return st;
        }
        if (merges_bytes > 0U) {
            if ((st = write_and_hash(fp, (const uint8_t *)model->tokenizer.merges_blob,
                                     merges_bytes, crc, sha)) != ASMIE_OK) {
                return st;
            }
        }
        cursor += (uint64_t)hdr->vocab_size;
    }

    /* Aligned Tensor Payloads */
    for (i = 0U; i < list->count; ++i) {
        const asmie_tensor_t *t = list->items[i].tensor;
        uint64_t pad = list->items[i].data_offset - cursor;
        if ((st = write_zeros_and_hash(fp, pad, crc, sha)) != ASMIE_OK) {
            return st;
        }
        cursor += pad;

        if (t->data != NULL) {
            size_t w_sz = 0U;
            if (!fmt_u64_to_size(list->items[i].data_size, &w_sz)) {
                return ASMIE_ERR_OVERFLOW;
            }
            if ((st = write_and_hash(fp, (const uint8_t *)t->data, w_sz, crc, sha)) != ASMIE_OK) {
                return st;
            }
        } else {
            uint8_t chunk[4096];
            uint64_t rem = list->items[i].data_size;
            uint64_t src_off = t->io_offset;
            while (rem > 0U) {
                size_t step = (rem > sizeof(chunk)) ? sizeof(chunk) : (size_t)rem;
                st = fmt_io_read_exact(&model->io, src_off, chunk, step);
                if (st != ASMIE_OK) {
                    return st;
                }
                st = write_and_hash(fp, chunk, step, crc, sha);
                if (st != ASMIE_OK) {
                    return st;
                }
                src_off += (uint64_t)step;
                rem -= (uint64_t)step;
            }
        }
        cursor += list->items[i].data_size;
    }

    return ASMIE_OK;
}

static asmie_status_t open_sibling_temp_file(const char *out_path,
                                             char **tmp_path_out,
                                             FILE **fp_out) {
    size_t olen = fmt_strlen(out_path);
    size_t cap;
    char *tmp_path;
    uint64_t seed;
    unsigned attempt;

    if (!fmt_size_add_checked(olen, 64U, &cap)) {
        return ASMIE_ERR_OVERFLOW;
    }
    tmp_path = (char *)malloc(cap);
    if (!tmp_path) {
        return ASMIE_ERR_OOM;
    }

    seed = asmie_time_ns() ^ (uint64_t)(uintptr_t)&seed;
    for (attempt = 0U; attempt < 64U; ++attempt) {
        int fd = -1;
        int nw;
        unsigned long pid_u;
        uint32_t tag = (uint32_t)((seed ^ ((uint64_t)attempt * UINT64_C(0x9e3779b9))) & UINT64_C(0xFFFFFFFF));
#if ASMIE_OS_WINDOWS
        pid_u = (unsigned long)_getpid();
        nw = snprintf(tmp_path, cap, "%s.tmp.%lu.%08x", out_path, pid_u, (unsigned)tag);
        if (nw < 0 || (size_t)nw >= cap) {
            free(tmp_path);
            return ASMIE_ERR_OVERFLOW;
        }
        fd = _open(tmp_path, _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
        if (fd < 0) {
            if (errno == EEXIST) {
                continue;
            }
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
        pid_u = (unsigned long)getpid();
        nw = snprintf(tmp_path, cap, "%s.tmp.%lu.%08x", out_path, pid_u, (unsigned)tag);
        if (nw < 0 || (size_t)nw >= cap) {
            free(tmp_path);
            return ASMIE_ERR_OVERFLOW;
        }
        fd = open(tmp_path, oflags, (mode_t)0600);
        if (fd < 0) {
            if (errno == EEXIST) {
                continue;
            }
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

asmie_status_t asmie_native_export_file(const asmie_model_t *model,
                                        const char *out_path,
                                        uint32_t tensor_align,
                                        uint32_t flags) {
    export_list_t list;
    asmie_file_header_t hdr;
    asmie_status_t st = ASMIE_OK;
    uint32_t l, e, i;
    uint64_t cursor;
    uint32_t has_vocab = 0U;
    uint32_t merges_bytes = 0U;
    uint32_t crc = 0U;
    int want_sha256 = ((flags & ASMIE_FILE_FLAG_HAS_SHA256) != 0U) ? 1 : 0;
    int committed = 0;
    FILE *fp = NULL;
    char *tmp_path = NULL;
    uint8_t hdr_buf[64];

    if (!model || !out_path || out_path[0] == '\0') {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (tensor_align == 0U) {
        tensor_align = 64U;
    }
    if (!asmie_is_pow2((size_t)tensor_align) || tensor_align < 4U) {
        return ASMIE_ERR_ALIGN;
    }

    fmt_memset(&list, 0U, sizeof(list));

    /* Collect all active tensors */
    if ((st = export_list_push(&list, ASMIE_ROLE_TOK_EMB, ASMIE_LAYER_NONE, ASMIE_EXPERT_NONE, &model->tok_emb)) != ASMIE_OK) goto cleanup;
    if ((st = export_list_push(&list, ASMIE_ROLE_POS_EMB, ASMIE_LAYER_NONE, ASMIE_EXPERT_NONE, &model->pos_emb)) != ASMIE_OK) goto cleanup;
    if ((st = export_list_push(&list, ASMIE_ROLE_OUT_NORM_W, ASMIE_LAYER_NONE, ASMIE_EXPERT_NONE, &model->out_norm_w)) != ASMIE_OK) goto cleanup;
    if ((st = export_list_push(&list, ASMIE_ROLE_OUT_NORM_B, ASMIE_LAYER_NONE, ASMIE_EXPERT_NONE, &model->out_norm_b)) != ASMIE_OK) goto cleanup;

    /* Avoid duplicating lm_head if tied to tok_emb */
    if (asmie_tensor_is_valid(&model->lm_head) &&
        ((model->cfg.flags & ASMIE_MODEL_FLAG_TIE_EMBEDDINGS) == 0U) &&
        ((model->lm_head.flags & ASMIE_TENSOR_FLAG_VIEW) == 0U) &&
        !(model->lm_head.data != NULL && model->lm_head.data == model->tok_emb.data)) {
        if ((st = export_list_push(&list, ASMIE_ROLE_LM_HEAD, ASMIE_LAYER_NONE, ASMIE_EXPERT_NONE, &model->lm_head)) != ASMIE_OK) goto cleanup;
    }

    for (l = 0U; l < model->cfg.n_layers && model->layers != NULL; ++l) {
        const asmie_layer_weights_t *L = &model->layers[l];
        uint16_t li = (uint16_t)l;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_NORM_W,     li, ASMIE_EXPERT_NONE, &L->attn_norm_w))     != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_NORM_B,     li, ASMIE_EXPERT_NONE, &L->attn_norm_b))     != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_WQ,         li, ASMIE_EXPERT_NONE, &L->wq))              != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_WK,         li, ASMIE_EXPERT_NONE, &L->wk))              != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_WV,         li, ASMIE_EXPERT_NONE, &L->wv))              != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_WO,         li, ASMIE_EXPERT_NONE, &L->wo))              != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_BQ,         li, ASMIE_EXPERT_NONE, &L->bq))              != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_BK,         li, ASMIE_EXPERT_NONE, &L->bk))              != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_BV,         li, ASMIE_EXPERT_NONE, &L->bv))              != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_BO,         li, ASMIE_EXPERT_NONE, &L->bo))              != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_WQKV,       li, ASMIE_EXPERT_NONE, &L->wqkv))            != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_BQKV,       li, ASMIE_EXPERT_NONE, &L->bqkv))            != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_ATTN_SUB_NORM_W, li, ASMIE_EXPERT_NONE, &L->attn_sub_norm_w)) != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_MLA_WQ_A,        li, ASMIE_EXPERT_NONE, &L->wq_a))            != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_MLA_Q_A_NORM,    li, ASMIE_EXPERT_NONE, &L->q_a_norm))        != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_MLA_WQ_B,        li, ASMIE_EXPERT_NONE, &L->wq_b))            != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_MLA_WKV_A,       li, ASMIE_EXPERT_NONE, &L->wkv_a))           != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_MLA_KV_A_NORM,   li, ASMIE_EXPERT_NONE, &L->kv_a_norm))       != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_MLA_WKV_B,       li, ASMIE_EXPERT_NONE, &L->wkv_b))           != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_FFN_NORM_W,      li, ASMIE_EXPERT_NONE, &L->ffn_norm_w))      != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_FFN_NORM_B,      li, ASMIE_EXPERT_NONE, &L->ffn_norm_b))      != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_FFN_SUB_NORM_W,  li, ASMIE_EXPERT_NONE, &L->ffn_sub_norm_w))  != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_FFN_W_GATE,      li, ASMIE_EXPERT_NONE, &L->w_gate))          != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_FFN_W_UP,        li, ASMIE_EXPERT_NONE, &L->w_up))            != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_FFN_W_DOWN,      li, ASMIE_EXPERT_NONE, &L->w_down))          != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_FFN_B_GATE,      li, ASMIE_EXPERT_NONE, &L->b_gate))          != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_FFN_B_UP,        li, ASMIE_EXPERT_NONE, &L->b_up))            != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_FFN_B_DOWN,      li, ASMIE_EXPERT_NONE, &L->b_down))          != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_MOE_ROUTER_W,    li, ASMIE_EXPERT_NONE, &L->moe_router_w))    != ASMIE_OK) goto cleanup;
        if (L->experts != NULL) {
            for (e = 0U; e < model->cfg.n_experts; ++e) {
                uint16_t ei = (uint16_t)e;
                if ((st = export_list_push(&list, ASMIE_ROLE_MOE_EXP_GATE, li, ei, &L->experts[e].w_gate)) != ASMIE_OK) goto cleanup;
                if ((st = export_list_push(&list, ASMIE_ROLE_MOE_EXP_UP,   li, ei, &L->experts[e].w_up))   != ASMIE_OK) goto cleanup;
                if ((st = export_list_push(&list, ASMIE_ROLE_MOE_EXP_DOWN, li, ei, &L->experts[e].w_down)) != ASMIE_OK) goto cleanup;
            }
        }
        if ((st = export_list_push(&list, ASMIE_ROLE_SSM_IN_PROJ,   li, ASMIE_EXPERT_NONE, &L->ssm_in_proj))   != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_SSM_CONV1D_W,  li, ASMIE_EXPERT_NONE, &L->ssm_conv1d_w))  != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_SSM_CONV1D_B,  li, ASMIE_EXPERT_NONE, &L->ssm_conv1d_b))  != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_SSM_X_PROJ,    li, ASMIE_EXPERT_NONE, &L->ssm_x_proj))    != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_SSM_DT_PROJ_W, li, ASMIE_EXPERT_NONE, &L->ssm_dt_proj_w)) != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_SSM_DT_PROJ_B, li, ASMIE_EXPERT_NONE, &L->ssm_dt_proj_b)) != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_SSM_A_LOG,     li, ASMIE_EXPERT_NONE, &L->ssm_a_log))     != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_SSM_D_SKIP,    li, ASMIE_EXPERT_NONE, &L->ssm_d_skip))    != ASMIE_OK) goto cleanup;
        if ((st = export_list_push(&list, ASMIE_ROLE_SSM_OUT_PROJ,  li, ASMIE_EXPERT_NONE, &L->ssm_out_proj))  != ASMIE_OK) goto cleanup;
    }

    /* Compute layout offsets */
    fmt_memset(&hdr, 0U, sizeof(hdr));
    hdr.magic[0]            = ASMIE_NATIVE_MAGIC_0;
    hdr.magic[1]            = ASMIE_NATIVE_MAGIC_1;
    hdr.magic[2]            = ASMIE_NATIVE_MAGIC_2;
    hdr.magic[3]            = ASMIE_NATIVE_MAGIC_3;
    hdr.version             = ASMIE_NATIVE_VERSION;
    hdr.header_size         = 64U;
    hdr.flags               = flags | ASMIE_FILE_FLAG_XIP_READY | ASMIE_FILE_FLAG_HAS_CRC32;
    hdr.tensor_align        = tensor_align;
    hdr.n_tensors           = list.count;
    hdr.hparams_offset      = 64U;
    hdr.hparams_size        = 128U;
    hdr.tensor_table_offset = 192U;

    cursor = 192U + (uint64_t)list.count * 64U;

    if (model->tokenizer.type != ASMIE_TOK_NONE &&
        model->tokenizer.vocab_size > 0U &&
        model->tokenizer.token_offsets != NULL &&
        model->tokenizer.token_lens != NULL &&
        model->tokenizer.string_blob != NULL) {
        uint64_t vsz64 = 0U;
        has_vocab = 1U;
        hdr.flags |= ASMIE_FILE_FLAG_HAS_VOCAB;
        hdr.vocab_offset = cursor;
        if (model->tokenizer.n_merges > 0U && model->tokenizer.merges_blob != NULL) {
            size_t mlen = fmt_strlen(model->tokenizer.merges_blob);
            if (mlen >= (size_t)UINT32_MAX) {
                st = ASMIE_ERR_OVERFLOW;
                goto cleanup;
            }
            merges_bytes = (uint32_t)(mlen + 1U);
        }
        vsz64 = 32U + (uint64_t)model->tokenizer.vocab_size * 10U +
                (uint64_t)model->tokenizer.string_blob_bytes + (uint64_t)merges_bytes;
        if (vsz64 > (uint64_t)UINT32_MAX || !fmt_u64_add_checked(cursor, vsz64, &cursor)) {
            st = ASMIE_ERR_OVERFLOW;
            goto cleanup;
        }
        hdr.vocab_size = (uint32_t)vsz64;
    }

    if (!fmt_align_up_u64_checked(cursor, (uint64_t)tensor_align, &cursor)) {
        st = ASMIE_ERR_OVERFLOW;
        goto cleanup;
    }
    hdr.data_offset = cursor;

    for (i = 0U; i < list.count; ++i) {
        if (!fmt_align_up_u64_checked(cursor, (uint64_t)tensor_align, &cursor)) {
            st = ASMIE_ERR_OVERFLOW;
            goto cleanup;
        }
        list.items[i].data_offset = cursor;
        if (!fmt_u64_add_checked(cursor, list.items[i].data_size, &cursor)) {
            st = ASMIE_ERR_OVERFLOW;
            goto cleanup;
        }
        if (list.items[i].tensor->dtype == ASMIE_DTYPE_TQ1_58_TILE) {
            hdr.flags |= ASMIE_FILE_FLAG_LUT_PACKED;
        }
    }
    if (want_sha256) {
        if (!fmt_u64_add_checked(cursor, 32U, &hdr.total_file_size)) {
            st = ASMIE_ERR_OVERFLOW;
            goto cleanup;
        }
    } else {
        hdr.total_file_size = cursor;
    }

    /* Open symlink-safe exclusive sibling temp file (0600 on POSIX) */
    if ((st = open_sibling_temp_file(out_path, &tmp_path, &fp)) != ASMIE_OK) {
        goto cleanup;
    }

    if (want_sha256) {
        fmt_sha256_ctx_t sha;
        uint8_t digest[32];

        /* Pass 1 (no disk write): compute CRC32 over [64..content_end) */
        if ((st = emit_native_body(NULL, model, &hdr, &list, has_vocab, merges_bytes, &crc, NULL)) != ASMIE_OK) {
            goto cleanup;
        }
        hdr.crc32 = crc;
        pack_file_header(hdr_buf, &hdr);

        /* Pass 2 (single sequential write): write [0..content_end) while hashing SHA-256 */
        fmt_sha256_init(&sha);
        if ((st = write_and_hash(fp, hdr_buf, 64U, NULL, &sha)) != ASMIE_OK) {
            goto cleanup;
        }
        if ((st = emit_native_body(fp, model, &hdr, &list, has_vocab, merges_bytes, NULL, &sha)) != ASMIE_OK) {
            goto cleanup;
        }
        fmt_sha256_final(&sha, digest);
        if (fwrite(digest, 1U, 32U, fp) != 32U) {
            st = ASMIE_ERR_IO;
            goto cleanup;
        }
    } else {
        /* Single write pass: placeholder 64B header -> body + CRC32 -> rewrite 64B header */
        pack_file_header(hdr_buf, &hdr);
        if (fwrite(hdr_buf, 1U, 64U, fp) != 64U) {
            st = ASMIE_ERR_IO;
            goto cleanup;
        }
        if ((st = emit_native_body(fp, model, &hdr, &list, has_vocab, merges_bytes, &crc, NULL)) != ASMIE_OK) {
            goto cleanup;
        }
        hdr.crc32 = crc;
        pack_file_header(hdr_buf, &hdr);
        if (fseek(fp, 0L, SEEK_SET) != 0 || fwrite(hdr_buf, 1U, 64U, fp) != 64U) {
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

    /* Atomically commit temp file into destination path */
#if ASMIE_OS_WINDOWS
    if (!MoveFileExA(tmp_path, out_path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        st = ASMIE_ERR_IO;
        goto cleanup;
    }
#else
    if (rename(tmp_path, out_path) != 0) {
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
    free(list.items);
    return st;
}
#endif /* !ASMIE_FREESTANDING */
