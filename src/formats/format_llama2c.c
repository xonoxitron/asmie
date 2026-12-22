/*
 * ASMIE - Assembly Inference Engine
 * format_llama2c.c - Karpathy llama2.c (.bin) Loader (v0 FP32, v1 FP32, v2 ak42 Q8_0)
 *
 * Supports:
 *   - Classic v0 (28-byte header, negative vocab_size = untied classifier,
 *     optional legacy freq_cis_real/imag before wcls), zero-copy mmap!
 *   - v1 `ak42` (256-byte header, FP32 weights, shared_classifier flag), zero-copy!
 *   - v2 `ak42` (256-byte header, Q8_0 split q/s arrays with group_size -> repacked
 *     into ASMIE/GGML 34-byte Q8_0 blocks inside model->meta_arena)!
 *   - Companion tokenizer.bin / tokenizer.json loader.
 */

#include "formats_internal.h"

#if ASMIE_FREESTANDING

asmie_status_t asmie_load_llama2c(asmie_model_t *model_out,
                                  const asmie_io_t *io,
                                  const asmie_load_options_t *opts) {
    ASMIE_UNUSED(model_out);
    ASMIE_UNUSED(io);
    ASMIE_UNUSED(opts);
    return ASMIE_ERR_UNSUPPORTED;
}

#else /* !ASMIE_FREESTANDING */

#include <stdlib.h>

static asmie_status_t bind_f32_slice(asmie_model_t *m, const asmie_io_t *io,
                                     int can_mmap, int stream_mode,
                                     uint64_t off, uint32_t n_dims,
                                     uint32_t ne0, uint32_t ne1,
                                     asmie_tensor_t *out) {
    uint32_t ne[4];
    uint64_t nbytes;
    void *ptr = NULL;
    uint32_t tflags = 0U;

    ne[0] = ne0;
    ne[1] = (n_dims >= 2U) ? ne1 : 1U;
    ne[2] = 1U;
    ne[3] = 1U;
    if (!fmt_tensor_nbytes_checked(ASMIE_DTYPE_F32, n_dims, ne, &nbytes)) {
        return ASMIE_ERR_OVERFLOW;
    }
    if (nbytes > io->size || off > io->size - nbytes) {
        return ASMIE_ERR_BOUNDS;
    }

    if (can_mmap && !stream_mode) {
        size_t map_sz = 0U;
        const void *p;
        if (!fmt_u64_to_size(nbytes, &map_sz)) return ASMIE_ERR_OVERFLOW;
        p = fmt_io_map_or_null(io, off, map_sz);
        if (!p) return ASMIE_ERR_IO;
        ptr = (void *)(uintptr_t)p;
    } else if (!stream_mode) {
        size_t cp_sz = 0U;
        if (!fmt_u64_to_size(nbytes, &cp_sz)) return ASMIE_ERR_OVERFLOW;
        ptr = fmt_arena_alloc(&m->meta_arena, cp_sz, 64U);
        if (!ptr) return ASMIE_ERR_OOM;
        {
            asmie_status_t st = fmt_io_read_exact(io, off, ptr, cp_sz);
            if (st != ASMIE_OK) return st;
        }
    } else {
        tflags |= ASMIE_TENSOR_FLAG_STREAM;
    }

    fmt_tensor_setup(out, ASMIE_DTYPE_F32, n_dims, ne, tflags, ptr, off, nbytes);
    return ASMIE_OK;
}

static int llama2c_v2_tensor_disk_bytes(uint32_t rows, uint32_t cols, uint32_t group_size,
                                        uint64_t *disk_bytes_out, uint64_t *q8_bytes_out) {
    uint64_t n_elems = 0U, n_groups = 0U, s_bytes = 0U;
    uint32_t ne[4];
    if (group_size == 0U || (cols % 32U) != 0U) {
        return 0;
    }
    if (!fmt_u64_mul_checked((uint64_t)rows, (uint64_t)cols, &n_elems)) {
        return 0;
    }
    if (n_elems == 0U || (n_elems % (uint64_t)group_size) != 0U) {
        return 0;
    }
    n_groups = n_elems / (uint64_t)group_size;
    if (!fmt_u64_mul_checked(n_groups, 4U, &s_bytes) ||
        !fmt_u64_add_checked(n_elems, s_bytes, disk_bytes_out)) {
        return 0;
    }
    ne[0] = cols;
    ne[1] = rows;
    ne[2] = 1U;
    ne[3] = 1U;
    return fmt_tensor_nbytes_checked(ASMIE_DTYPE_Q8_0, 2U, ne, q8_bytes_out);
}

static int arena_add_aligned64(size_t *acc, uint64_t bytes, uint32_t mult) {
    uint64_t aligned = 0U, per = 0U, total = 0U;
    size_t add_sz = 0U;
    if (!fmt_align_up_u64_checked(bytes, 64U, &aligned) ||
        !fmt_u64_add_checked(aligned, 64U, &per) ||
        !fmt_u64_mul_checked(per, (uint64_t)mult, &total) ||
        !fmt_u64_to_size(total, &add_sz) ||
        !fmt_size_add_checked(*acc, add_sz, acc)) {
        return 0;
    }
    return 1;
}

/*
 * Repack one llama2.c v2 quantized tensor (contiguous int8 q[M*K] followed by
 * float s[(M*K)/group_size]) into ASMIE/GGML Q8_0 (34B per 32 elems) in meta_arena.
 */
static asmie_status_t repack_llama2c_v2_q8(asmie_model_t *m, const asmie_io_t *io,
                                           uint64_t *cursor_io,
                                           uint32_t rows, uint32_t cols,
                                           uint32_t group_size,
                                           asmie_tensor_t *out) {
    uint64_t n_elems = 0U;
    uint64_t n_groups;
    uint64_t q_off, s_off = 0U, s_bytes = 0U;
    uint32_t ne[4];
    uint64_t dst_bytes = 0U;
    size_t q_sz = 0U, s_sz = 0U, dst_sz = 0U;
    uint8_t *dst;
    const uint8_t *q_map;
    const uint8_t *s_map;
    uint8_t *q_tmp = NULL;
    uint8_t *s_tmp = NULL;
    uint32_t r, c;
    asmie_status_t st = ASMIE_OK;

    if (group_size == 0U || (cols % 32U) != 0U ||
        !fmt_u64_mul_checked((uint64_t)rows, (uint64_t)cols, &n_elems) ||
        n_elems == 0U || (n_elems % (uint64_t)group_size) != 0U) {
        return ASMIE_ERR_FORMAT;
    }
    n_groups = n_elems / (uint64_t)group_size;
    q_off = *cursor_io;
    if (!fmt_u64_mul_checked(n_groups, 4U, &s_bytes) ||
        !fmt_u64_add_checked(q_off, n_elems, &s_off)) {
        return ASMIE_ERR_OVERFLOW;
    }

    if (n_elems > io->size || q_off > io->size - n_elems ||
        s_bytes > io->size || s_off > io->size - s_bytes) {
        return ASMIE_ERR_BOUNDS;
    }
    if (!fmt_u64_to_size(n_elems, &q_sz) || !fmt_u64_to_size(s_bytes, &s_sz)) {
        return ASMIE_ERR_OVERFLOW;
    }

    q_map = (const uint8_t *)fmt_io_map_or_null(io, q_off, q_sz);
    s_map = (const uint8_t *)fmt_io_map_or_null(io, s_off, s_sz);
    if (!q_map) {
        q_tmp = (uint8_t *)malloc(q_sz);
        if (!q_tmp) return ASMIE_ERR_OOM;
        st = fmt_io_read_exact(io, q_off, q_tmp, q_sz);
        if (st != ASMIE_OK) goto cleanup;
        q_map = q_tmp;
    }
    if (!s_map) {
        s_tmp = (uint8_t *)malloc(s_sz);
        if (!s_tmp) { st = ASMIE_ERR_OOM; goto cleanup; }
        st = fmt_io_read_exact(io, s_off, s_tmp, s_sz);
        if (st != ASMIE_OK) goto cleanup;
        s_map = s_tmp;
    }

    ne[0] = cols;
    ne[1] = rows;
    ne[2] = 1U;
    ne[3] = 1U;
    if (!fmt_tensor_nbytes_checked(ASMIE_DTYPE_Q8_0, 2U, ne, &dst_bytes) ||
        !fmt_u64_to_size(dst_bytes, &dst_sz)) {
        st = ASMIE_ERR_OVERFLOW;
        goto cleanup;
    }
    dst = (uint8_t *)fmt_arena_alloc(&m->meta_arena, dst_sz, 64U);
    if (!dst) {
        st = ASMIE_ERR_OOM;
        goto cleanup;
    }

    {
        uint32_t blocks_per_row = cols / 32U;
        for (r = 0U; r < rows; ++r) {
            uint64_t row_elem0 = (uint64_t)r * (uint64_t)cols;
            for (c = 0U; c < blocks_per_row; ++c) {
                uint64_t elem0 = row_elem0 + (uint64_t)c * 32U;
                uint8_t *blk = dst + ((size_t)r * (size_t)blocks_per_row + (size_t)c) * 34U;
                if ((group_size % 32U) == 0U && (elem0 % (uint64_t)group_size) / 32U < (group_size / 32U)) {
                    /* Exact zero-loss direct copy when group_size is multiple of 32 */
                    uint64_t gidx = elem0 / (uint64_t)group_size;
                    float scale = fmt_read_f32_le(s_map + (size_t)gidx * 4U);
                    if (!fmt_f32_is_finite(scale)) {
                        st = ASMIE_ERR_CORRUPT;
                        goto cleanup;
                    }
                    fmt_write_u16_le(blk, asmie_f32_to_f16(scale));
                    fmt_memcpy(blk + 2U, q_map + (size_t)elem0, 32U);
                } else {
                    /* General group_size: dequant 32 elems and requantize to Q8_0 */
                    float vals[32];
                    float amax = 0.0f;
                    uint32_t j;
                    for (j = 0U; j < 32U; ++j) {
                        uint64_t ei = elem0 + (uint64_t)j;
                        uint64_t gidx = ei / (uint64_t)group_size;
                        float scale = fmt_read_f32_le(s_map + (size_t)gidx * 4U);
                        float v, av;
                        if (!fmt_f32_is_finite(scale)) {
                            st = ASMIE_ERR_CORRUPT;
                            goto cleanup;
                        }
                        v = (float)(int8_t)q_map[ei] * scale;
                        if (!fmt_f32_is_finite(v)) {
                            st = ASMIE_ERR_CORRUPT;
                            goto cleanup;
                        }
                        av = (v < 0.0f) ? -v : v;
                        vals[j] = v;
                        if (av > amax) amax = av;
                    }
                    {
                        float d = amax / 127.0f;
                        float id = (d > 0.0f && fmt_f32_is_finite(1.0f / d)) ? (1.0f / d) : 0.0f;
                        fmt_write_u16_le(blk, asmie_f32_to_f16(d));
                        for (j = 0U; j < 32U; ++j) {
                            float qf = vals[j] * id;
                            int32_t qi;
                            if (!fmt_f32_is_finite(qf)) {
                                qi = 0;
                            } else if (qf >= 127.0f) {
                                qi = 127;
                            } else if (qf <= -127.0f) {
                                qi = -127;
                            } else {
                                qi = (qf >= 0.0f) ? (int32_t)(qf + 0.5f) : (int32_t)(qf - 0.5f);
                            }
                            blk[2U + j] = (uint8_t)(int8_t)qi;
                        }
                    }
                }
            }
        }
    }

    fmt_tensor_setup(out, ASMIE_DTYPE_Q8_0, 2U, ne, 0U, dst, q_off, dst_bytes);
    *cursor_io = s_off + s_bytes;

cleanup:
    free(q_tmp);
    free(s_tmp);
    return st;
}

asmie_status_t asmie_load_llama2c(asmie_model_t *model_out,
                                  const asmie_io_t *io,
                                  const asmie_load_options_t *opts) {
    uint8_t hdr[256];
    int version = 0;
    int shared_weights = 1;
    uint32_t group_size = 64U;
    uint32_t dim, hdim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
    uint32_t head_dim, kv_dim;
    uint64_t data_off;
    fmt_parsed_vocab_t pvocab;
    int can_mmap, stream_mode;
    size_t needed_arena;
    uint32_t l;
    asmie_status_t st = ASMIE_OK;

    if (!model_out || !io) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (io->size < 28U) {
        return ASMIE_ERR_FORMAT;
    }

    fmt_memset(model_out, 0U, sizeof(*model_out));
    fmt_memset(&pvocab, 0U, sizeof(pvocab));
    model_out->io = *io;
    model_out->format_id = (uint32_t)ASMIE_FMT_LLAMA2C;

    if ((st = fmt_io_read_exact(io, 0U, hdr, (io->size >= 256U) ? 256U : 28U)) != ASMIE_OK) {
        return st;
    }

    if (io->size >= 256U && fmt_read_u32_le(hdr) == UINT32_C(0x616B3432)) {
        int32_t d_i  = fmt_read_i32_le(hdr + 8);
        int32_t hd_i = fmt_read_i32_le(hdr + 12);
        int32_t nl_i = fmt_read_i32_le(hdr + 16);
        int32_t nh_i = fmt_read_i32_le(hdr + 20);
        int32_t nk_i = fmt_read_i32_le(hdr + 24);
        int32_t v_i  = fmt_read_i32_le(hdr + 28);
        int32_t sl_i = fmt_read_i32_le(hdr + 32);
        version = fmt_read_i32_le(hdr + 4);
        if (version != 1 && version != 2) {
            return ASMIE_ERR_UNSUPPORTED;
        }
        if (d_i <= 0 || hd_i <= 0 || nl_i <= 0 || nh_i <= 0 || nk_i <= 0 || v_i <= 0 || sl_i <= 0) {
            return ASMIE_ERR_FORMAT;
        }
        dim        = (uint32_t)d_i;
        hdim       = (uint32_t)hd_i;
        n_layers   = (uint32_t)nl_i;
        n_heads    = (uint32_t)nh_i;
        n_kv_heads = (uint32_t)nk_i;
        vocab_size = (uint32_t)v_i;
        seq_len    = (uint32_t)sl_i;
        shared_weights = (hdr[36] != 0U) ? 1 : 0;
        if (version == 2) {
            int32_t gs = fmt_read_i32_le(hdr + 37);
            if (gs <= 0) {
                return ASMIE_ERR_FORMAT;
            }
            group_size = (uint32_t)gs;
        }
        data_off = 256U;
    } else {
        int32_t d_i  = fmt_read_i32_le(hdr + 0);
        int32_t hd_i = fmt_read_i32_le(hdr + 4);
        int32_t nl_i = fmt_read_i32_le(hdr + 8);
        int32_t nh_i = fmt_read_i32_le(hdr + 12);
        int32_t nk_i = fmt_read_i32_le(hdr + 16);
        int32_t v_i  = fmt_read_i32_le(hdr + 20);
        int32_t sl_i = fmt_read_i32_le(hdr + 24);
        if (d_i <= 0 || hd_i <= 0 || nl_i <= 0 || nh_i <= 0 || nk_i <= 0 ||
            v_i == 0 || v_i == (-2147483647 - 1) || sl_i <= 0) {
            return ASMIE_ERR_FORMAT;
        }
        version = 0;
        shared_weights = (v_i > 0) ? 1 : 0;
        dim        = (uint32_t)d_i;
        hdim       = (uint32_t)hd_i;
        n_layers   = (uint32_t)nl_i;
        n_heads    = (uint32_t)nh_i;
        n_kv_heads = (uint32_t)nk_i;
        vocab_size = (v_i < 0) ? (uint32_t)(-v_i) : (uint32_t)v_i;
        seq_len    = (uint32_t)sl_i;
        data_off   = 28U;
    }

    if (dim == 0U || dim > 65536U || (dim & 1U) != 0U ||
        hdim == 0U || hdim > 262144U ||
        n_layers == 0U || n_layers > 256U ||
        n_heads == 0U || n_heads > 256U || (dim % n_heads) != 0U ||
        n_kv_heads == 0U || n_kv_heads > n_heads || (n_heads % n_kv_heads) != 0U ||
        vocab_size == 0U || vocab_size > 1000000U ||
        seq_len == 0U || seq_len > 1048576U) {
        return ASMIE_ERR_FORMAT;
    }
    head_dim = dim / n_heads;
    kv_dim = head_dim * n_kv_heads;
    if (version == 2 && (group_size == 0U || group_size > dim || (dim % 32U) != 0U || (hdim % 32U) != 0U)) {
        return ASMIE_ERR_FORMAT;
    }

    /* Pre-validate minimum required file payload BEFORE allocating meta_arena */
    {
        uint64_t avail = io->size - data_off;
        uint64_t req = 0U;
        uint64_t norm_b = (uint64_t)dim * 4U;
        if (version == 0 || version == 1) {
            uint64_t emb_b = 0U, wq_b = 0U, wk_b = 0U, w1_b = 0U, per_layer = 0U, all_layers = 0U;
            if (!fmt_u64_mul_checked((uint64_t)vocab_size, norm_b, &emb_b) ||
                !fmt_u64_mul_checked((uint64_t)dim, norm_b, &wq_b) ||
                !fmt_u64_mul_checked((uint64_t)kv_dim, norm_b, &wk_b) ||
                !fmt_u64_mul_checked((uint64_t)hdim, norm_b, &w1_b) ||
                !fmt_u64_add_checked(norm_b * 2U, wq_b * 2U, &per_layer) ||
                !fmt_u64_add_checked(per_layer, wk_b * 2U, &per_layer) ||
                !fmt_u64_add_checked(per_layer, w1_b * 3U, &per_layer) ||
                !fmt_u64_mul_checked(per_layer, (uint64_t)n_layers, &all_layers) ||
                !fmt_u64_add_checked(emb_b, all_layers, &req) ||
                !fmt_u64_add_checked(req, norm_b, &req) ||
                (!shared_weights && !fmt_u64_add_checked(req, emb_b, &req))) {
                return ASMIE_ERR_OVERFLOW;
            }
            if (req > avail) {
                return ASMIE_ERR_BOUNDS;
            }
        } else {
            uint64_t d_emb = 0U, q_emb = 0U, d_wq = 0U, q_wq = 0U, d_wk = 0U, q_wk = 0U;
            uint64_t d_w1 = 0U, q_w1 = 0U, d_w2 = 0U, q_w2 = 0U;
            uint64_t norms_all = 0U, per_l = 0U, all_l = 0U;
            if (!llama2c_v2_tensor_disk_bytes(vocab_size, dim, group_size, &d_emb, &q_emb) ||
                !llama2c_v2_tensor_disk_bytes(dim, dim, group_size, &d_wq, &q_wq) ||
                !llama2c_v2_tensor_disk_bytes(kv_dim, dim, group_size, &d_wk, &q_wk) ||
                !llama2c_v2_tensor_disk_bytes(hdim, dim, group_size, &d_w1, &q_w1) ||
                !llama2c_v2_tensor_disk_bytes(dim, hdim, group_size, &d_w2, &q_w2) ||
                !fmt_u64_mul_checked((uint64_t)(2U * n_layers + 1U), norm_b, &norms_all) ||
                !fmt_u64_add_checked(d_wq * 2U, d_wk * 2U, &per_l) ||
                !fmt_u64_add_checked(per_l, d_w1 * 2U, &per_l) ||
                !fmt_u64_add_checked(per_l, d_w2, &per_l) ||
                !fmt_u64_mul_checked(per_l, (uint64_t)n_layers, &all_l) ||
                !fmt_u64_add_checked(norms_all, d_emb, &req) ||
                !fmt_u64_add_checked(req, all_l, &req) ||
                (!shared_weights && !fmt_u64_add_checked(req, d_emb, &req))) {
                return ASMIE_ERR_FORMAT;
            }
            if (req > avail) {
                return ASMIE_ERR_BOUNDS;
            }
        }
    }

    fmt_apply_arch_defaults(&model_out->cfg, ASMIE_ARCH_LLAMA);
    model_out->cfg.weight_dtype      = (version == 2) ? ASMIE_DTYPE_Q8_0 : ASMIE_DTYPE_F32;
    model_out->cfg.vocab_size        = vocab_size;
    model_out->cfg.hidden_size       = dim;
    model_out->cfg.intermediate_size = hdim;
    model_out->cfg.n_layers          = n_layers;
    model_out->cfg.n_heads           = n_heads;
    model_out->cfg.n_kv_heads        = n_kv_heads;
    model_out->cfg.head_dim          = head_dim;
    model_out->cfg.v_head_dim        = head_dim;
    model_out->cfg.max_seq_len       = seq_len;
    model_out->cfg.rope_dim          = head_dim;
    model_out->cfg.rope_freq_base    = 10000.0f;
    model_out->cfg.rope_freq_scale   = 1.0f;
    model_out->cfg.norm_eps          = 1e-5f;
    if (shared_weights) {
        model_out->cfg.flags |= ASMIE_MODEL_FLAG_TIE_EMBEDDINGS;
    }

    /* Optional companion tokenizer.bin or tokenizer.json */
    if (opts && opts->tokenizer_path != NULL && opts->tokenizer_path[0] != '\0') {
        st = fmt_load_external_tokenizer_file(opts->tokenizer_path, vocab_size, &pvocab);
        if (st != ASMIE_OK) goto cleanup;
    }

    can_mmap = (io->map_ptr != NULL);
    stream_mode = (opts && opts->stream_layers != 0U) ? 1 : 0;

    if (!fmt_calc_layers_arena_bytes_checked(&model_out->cfg, &needed_arena) ||
        !fmt_size_add_checked(needed_arena, fmt_parsed_vocab_arena_bytes(&pvocab), &needed_arena) ||
        !fmt_size_add_checked(needed_arena, 512U, &needed_arena)) {
        st = ASMIE_ERR_OVERFLOW;
        goto cleanup;
    }
    if (version == 2) {
        /* Repacked Q8_0 matrices live inside meta_arena */
        uint64_t d_tmp = 0U, q_emb = 0U, q_wq = 0U, q_wk = 0U, q_w1 = 0U, q_w2 = 0U;
        if (!llama2c_v2_tensor_disk_bytes(vocab_size, dim, group_size, &d_tmp, &q_emb) ||
            !llama2c_v2_tensor_disk_bytes(dim, dim, group_size, &d_tmp, &q_wq) ||
            !llama2c_v2_tensor_disk_bytes(kv_dim, dim, group_size, &d_tmp, &q_wk) ||
            !llama2c_v2_tensor_disk_bytes(hdim, dim, group_size, &d_tmp, &q_w1) ||
            !llama2c_v2_tensor_disk_bytes(dim, hdim, group_size, &d_tmp, &q_w2) ||
            !arena_add_aligned64(&needed_arena, q_emb, shared_weights ? 1U : 2U) ||
            !arena_add_aligned64(&needed_arena, q_wq, n_layers * 2U) ||
            !arena_add_aligned64(&needed_arena, q_wk, n_layers * 2U) ||
            !arena_add_aligned64(&needed_arena, q_w1, n_layers * 2U) ||
            !arena_add_aligned64(&needed_arena, q_w2, n_layers)) {
            st = ASMIE_ERR_OVERFLOW;
            goto cleanup;
        }
        if (!can_mmap && !stream_mode) {
            if (!arena_add_aligned64(&needed_arena, (uint64_t)dim * 4U, 2U * n_layers + 1U)) {
                st = ASMIE_ERR_OVERFLOW;
                goto cleanup;
            }
        }
    } else if (!can_mmap && !stream_mode) {
        size_t pay_sz = 0U, pad_sz = 0U;
        if (!fmt_u64_to_size(io->size - data_off, &pay_sz) ||
            !fmt_size_mul_checked((size_t)n_layers * 10U + 4U, 64U, &pad_sz) ||
            !fmt_size_add_checked(needed_arena, pay_sz, &needed_arena) ||
            !fmt_size_add_checked(needed_arena, pad_sz, &needed_arena)) {
            st = ASMIE_ERR_OVERFLOW;
            goto cleanup;
        }
    }

    if (opts && opts->meta_buf != NULL) {
        fmt_arena_init(&model_out->meta_arena, opts->meta_buf, opts->meta_buf_bytes, 0U);
        model_out->owns_meta = 0U;
    } else {
        void *mem;
        if (needed_arena > FMT_MAX_META_ARENA_BYTES) {
            st = ASMIE_ERR_OOM;
            goto cleanup;
        }
        mem = malloc(needed_arena);
        if (!mem) {
            st = ASMIE_ERR_OOM;
            goto cleanup;
        }
        fmt_arena_init(&model_out->meta_arena, mem, needed_arena, ASMIE_ARENA_FLAG_OWNS_MEMORY);
        model_out->owns_meta = 1U;
    }

    if ((st = fmt_alloc_model_layers(model_out)) != ASMIE_OK) goto fail_model;
    if (pvocab.vocab_size > 0U) {
        if ((st = fmt_parsed_vocab_commit(&pvocab, &model_out->meta_arena,
                                          &model_out->tokenizer)) != ASMIE_OK) {
            goto fail_model;
        }
    }

    if (version == 0 || version == 1) {
        /* FP32 Layout (layer-major stacked per weight role) */
        uint64_t off = data_off;
        uint64_t emb_b  = (uint64_t)vocab_size * (uint64_t)dim * 4U;
        uint64_t norm_b = (uint64_t)dim * 4U;
        uint64_t wq_b   = (uint64_t)dim * (uint64_t)dim * 4U;
        uint64_t wk_b   = (uint64_t)kv_dim * (uint64_t)dim * 4U;
        uint64_t w1_b   = (uint64_t)hdim * (uint64_t)dim * 4U;

        if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 2U, dim, vocab_size, &model_out->tok_emb)) != ASMIE_OK) goto fail_model;
        off += emb_b;

        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 1U, dim, 1U, &model_out->layers[l].attn_norm_w)) != ASMIE_OK) goto fail_model;
            off += norm_b;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 2U, dim, dim, &model_out->layers[l].wq)) != ASMIE_OK) goto fail_model;
            off += wq_b;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 2U, dim, kv_dim, &model_out->layers[l].wk)) != ASMIE_OK) goto fail_model;
            off += wk_b;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 2U, dim, kv_dim, &model_out->layers[l].wv)) != ASMIE_OK) goto fail_model;
            off += wk_b;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 2U, dim, dim, &model_out->layers[l].wo)) != ASMIE_OK) goto fail_model;
            off += wq_b;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 1U, dim, 1U, &model_out->layers[l].ffn_norm_w)) != ASMIE_OK) goto fail_model;
            off += norm_b;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 2U, dim, hdim, &model_out->layers[l].w_gate)) != ASMIE_OK) goto fail_model;
            off += w1_b;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 2U, hdim, dim, &model_out->layers[l].w_down)) != ASMIE_OK) goto fail_model;
            off += w1_b;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 2U, dim, hdim, &model_out->layers[l].w_up)) != ASMIE_OK) goto fail_model;
            off += w1_b;
        }
        if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 1U, dim, 1U, &model_out->out_norm_w)) != ASMIE_OK) goto fail_model;
        off += norm_b;

        if (!shared_weights) {
            uint64_t freq_cis_bytes = 0U, freq_plus_emb = 0U;
            if (version == 0 &&
                fmt_u64_mul_checked((uint64_t)seq_len, (uint64_t)head_dim * 4U, &freq_cis_bytes) &&
                fmt_u64_add_checked(freq_cis_bytes, emb_b, &freq_plus_emb) &&
                off <= io->size && (io->size - off) >= freq_plus_emb) {
                off += freq_cis_bytes;
            }
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 2U, dim, vocab_size, &model_out->lm_head)) != ASMIE_OK) goto fail_model;
        }
    } else {
        /* Version 2 `ak42` Q8_0 Layout: all FP32 norms first, then split (q, s) quantized weights */
        uint64_t off = data_off;
        uint64_t norm_b = (uint64_t)dim * 4U;

        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 1U, dim, 1U, &model_out->layers[l].attn_norm_w)) != ASMIE_OK) goto fail_model;
            off += norm_b;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 1U, dim, 1U, &model_out->layers[l].ffn_norm_w)) != ASMIE_OK) goto fail_model;
            off += norm_b;
        }
        if ((st = bind_f32_slice(model_out, io, can_mmap, stream_mode, off, 1U, dim, 1U, &model_out->out_norm_w)) != ASMIE_OK) goto fail_model;
        off += norm_b;

        if ((st = repack_llama2c_v2_q8(model_out, io, &off, vocab_size, dim, group_size, &model_out->tok_emb)) != ASMIE_OK) goto fail_model;
        for (l = 0U; l < n_layers; ++l) {
            if ((st = repack_llama2c_v2_q8(model_out, io, &off, dim, dim, group_size, &model_out->layers[l].wq)) != ASMIE_OK) goto fail_model;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = repack_llama2c_v2_q8(model_out, io, &off, kv_dim, dim, group_size, &model_out->layers[l].wk)) != ASMIE_OK) goto fail_model;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = repack_llama2c_v2_q8(model_out, io, &off, kv_dim, dim, group_size, &model_out->layers[l].wv)) != ASMIE_OK) goto fail_model;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = repack_llama2c_v2_q8(model_out, io, &off, dim, dim, group_size, &model_out->layers[l].wo)) != ASMIE_OK) goto fail_model;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = repack_llama2c_v2_q8(model_out, io, &off, hdim, dim, group_size, &model_out->layers[l].w_gate)) != ASMIE_OK) goto fail_model;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = repack_llama2c_v2_q8(model_out, io, &off, dim, hdim, group_size, &model_out->layers[l].w_down)) != ASMIE_OK) goto fail_model;
        }
        for (l = 0U; l < n_layers; ++l) {
            if ((st = repack_llama2c_v2_q8(model_out, io, &off, hdim, dim, group_size, &model_out->layers[l].w_up)) != ASMIE_OK) goto fail_model;
        }
        if (!shared_weights) {
            if ((st = repack_llama2c_v2_q8(model_out, io, &off, vocab_size, dim, group_size, &model_out->lm_head)) != ASMIE_OK) goto fail_model;
        }
    }

    if (stream_mode) {
        model_out->cfg.flags |= ASMIE_MODEL_FLAG_STREAM_LAYERS;
    }
    fmt_finalize_model_config(model_out);
    if ((st = fmt_validate_model_config(model_out)) != ASMIE_OK) {
        goto fail_model;
    }
    fmt_parsed_vocab_free(&pvocab);
    return ASMIE_OK;

fail_model:
    if (model_out->owns_meta && model_out->meta_arena.base) {
        free(model_out->meta_arena.base);
        model_out->meta_arena.base = NULL;
        model_out->owns_meta = 0U;
    }
cleanup:
    fmt_parsed_vocab_free(&pvocab);
    return st;
}

#endif /* !ASMIE_FREESTANDING */
