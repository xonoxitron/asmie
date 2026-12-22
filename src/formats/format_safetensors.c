/*
 * ASMIE - Assembly Inference Engine
 * format_safetensors.c - Zero-Dependency HuggingFace SafeTensors Loader
 *
 * Parses the SafeTensors JSON header (<u64_le header_len> + UTF-8 JSON),
 * companion HuggingFace config.json, and optional tokenizer.json/tokenizer.bin,
 * mapping F32/F16/BF16/I8/U8/I16/I32 tensors zero-copy directly from mmap/XIP.
 */

#include "formats_internal.h"

#if ASMIE_FREESTANDING

asmie_status_t asmie_load_safetensors(asmie_model_t *model_out,
                                      const asmie_io_t *io,
                                      const asmie_load_options_t *opts) {
    ASMIE_UNUSED(model_out);
    ASMIE_UNUSED(io);
    ASMIE_UNUSED(opts);
    return ASMIE_ERR_UNSUPPORTED;
}

#else /* !ASMIE_FREESTANDING */

#include <stdlib.h>

typedef struct st_entry_s {
    char          name[256];
    asmie_dtype_t dtype;
    uint32_t      n_dims;
    uint32_t      ne[4];       /* Reversed to ASMIE/GGML order: ne[0]=innermost */
    uint64_t      start_off;
    uint64_t      end_off;
} st_entry_t;

static asmie_dtype_t st_dtype_from_str(const char *s) {
    if (fmt_strcmp(s, "F32") == 0)  return ASMIE_DTYPE_F32;
    if (fmt_strcmp(s, "F16") == 0)  return ASMIE_DTYPE_F16;
    if (fmt_strcmp(s, "BF16") == 0) return ASMIE_DTYPE_BF16;
    if (fmt_strcmp(s, "I8") == 0)   return ASMIE_DTYPE_I8;
    if (fmt_strcmp(s, "U8") == 0)   return ASMIE_DTYPE_U8;
    if (fmt_strcmp(s, "I16") == 0)  return ASMIE_DTYPE_I16;
    if (fmt_strcmp(s, "I32") == 0)  return ASMIE_DTYPE_I32;
    return ASMIE_DTYPE_COUNT;
}

static asmie_status_t parse_safetensors_header(const char *json, size_t json_len,
                                               st_entry_t **entries_out,
                                               size_t *count_out) {
    fmt_json_cursor_t c;
    st_entry_t *entries = NULL;
    size_t count = 0U, cap = 0U;

    if (!json) {
        return ASMIE_ERR_INVALID_ARG;
    }
    c.p = json;
    c.end = json + json_len;

    if (!fmt_json_expect_char(&c, '{')) {
        return ASMIE_ERR_FORMAT;
    }
    fmt_json_skip_ws(&c);
    while (c.p < c.end && *c.p != '}') {
        char tname[256];
        if (!fmt_json_read_string(&c, tname, sizeof(tname), NULL) ||
            !fmt_json_expect_char(&c, ':')) {
            free(entries);
            return ASMIE_ERR_FORMAT;
        }
        if (fmt_strcmp(tname, "__metadata__") == 0) {
            if (!fmt_json_skip_value(&c)) {
                free(entries);
                return ASMIE_ERR_FORMAT;
            }
        } else {
            st_entry_t rec;
            uint32_t raw_shape[4];
            uint32_t raw_nd = 0U;
            int has_dtype = 0, has_offsets = 0;

            fmt_memset(&rec, 0U, sizeof(rec));
            fmt_memcpy(rec.name, tname, fmt_strlen(tname) + 1U);
            rec.dtype = ASMIE_DTYPE_COUNT;

            if (!fmt_json_expect_char(&c, '{')) {
                free(entries);
                return ASMIE_ERR_FORMAT;
            }
            fmt_json_skip_ws(&c);
            while (c.p < c.end && *c.p != '}') {
                char fkey[64];
                if (!fmt_json_read_string(&c, fkey, sizeof(fkey), NULL) ||
                    !fmt_json_expect_char(&c, ':')) {
                    free(entries);
                    return ASMIE_ERR_FORMAT;
                }
                if (fmt_strcmp(fkey, "dtype") == 0) {
                    char dt[32];
                    if (!fmt_json_read_string(&c, dt, sizeof(dt), NULL)) {
                        free(entries);
                        return ASMIE_ERR_FORMAT;
                    }
                    rec.dtype = st_dtype_from_str(dt);
                    has_dtype = 1;
                } else if (fmt_strcmp(fkey, "shape") == 0) {
                    if (!fmt_json_expect_char(&c, '[')) {
                        free(entries);
                        return ASMIE_ERR_FORMAT;
                    }
                    fmt_json_skip_ws(&c);
                    while (c.p < c.end && *c.p != ']') {
                        int64_t dv = 0;
                        if (!fmt_json_read_i64(&c, &dv) || dv <= 0 ||
                            dv > (int64_t)UINT32_MAX || raw_nd >= 4U) {
                            free(entries);
                            return ASMIE_ERR_FORMAT;
                        }
                        raw_shape[raw_nd++] = (uint32_t)dv;
                        fmt_json_skip_ws(&c);
                        if (c.p < c.end && *c.p == ',') ++c.p;
                        fmt_json_skip_ws(&c);
                    }
                    if (!fmt_json_expect_char(&c, ']')) {
                        free(entries);
                        return ASMIE_ERR_FORMAT;
                    }
                } else if (fmt_strcmp(fkey, "data_offsets") == 0) {
                    int64_t s0 = 0, s1 = 0;
                    if (!fmt_json_expect_char(&c, '[') ||
                        !fmt_json_read_i64(&c, &s0) ||
                        !fmt_json_expect_char(&c, ',') ||
                        !fmt_json_read_i64(&c, &s1) ||
                        !fmt_json_expect_char(&c, ']') ||
                        s0 < 0 || s1 < s0) {
                        free(entries);
                        return ASMIE_ERR_FORMAT;
                    }
                    rec.start_off = (uint64_t)s0;
                    rec.end_off = (uint64_t)s1;
                    has_offsets = 1;
                } else {
                    if (!fmt_json_skip_value(&c)) {
                        free(entries);
                        return ASMIE_ERR_FORMAT;
                    }
                }
                fmt_json_skip_ws(&c);
                if (c.p < c.end && *c.p == ',') ++c.p;
                fmt_json_skip_ws(&c);
            }
            if (!fmt_json_expect_char(&c, '}')) {
                free(entries);
                return ASMIE_ERR_FORMAT;
            }

            if (has_dtype && has_offsets && rec.dtype != ASMIE_DTYPE_COUNT) {
                uint32_t d;
                if (raw_nd == 0U) {
                    rec.n_dims = 1U;
                    rec.ne[0] = 1U;
                } else {
                    rec.n_dims = raw_nd;
                    for (d = 0U; d < raw_nd; ++d) {
                        rec.ne[d] = raw_shape[raw_nd - 1U - d];
                    }
                }
                for (d = rec.n_dims; d < 4U; ++d) {
                    rec.ne[d] = 1U;
                }
                if (count >= (size_t)FMT_MAX_TENSORS) {
                    free(entries);
                    return ASMIE_ERR_FORMAT;
                }
                if (count == cap) {
                    size_t ncap = (cap == 0U) ? 64U : (cap * 2U);
                    size_t nbytes = 0U;
                    st_entry_t *ne;
                    if (ncap < cap || !fmt_size_mul_checked(ncap, sizeof(st_entry_t), &nbytes)) {
                        free(entries);
                        return ASMIE_ERR_OVERFLOW;
                    }
                    ne = (st_entry_t *)realloc(entries, nbytes);
                    if (!ne) {
                        free(entries);
                        return ASMIE_ERR_OOM;
                    }
                    entries = ne;
                    cap = ncap;
                }
                entries[count++] = rec;
            }
        }

        fmt_json_skip_ws(&c);
        if (c.p < c.end && *c.p == ',') ++c.p;
        fmt_json_skip_ws(&c);
    }

    if (!fmt_json_expect_char(&c, '}')) {
        free(entries);
        return ASMIE_ERR_FORMAT;
    }

    *entries_out = entries;
    *count_out = count;
    return ASMIE_OK;
}

asmie_status_t asmie_load_safetensors(asmie_model_t *model_out,
                                      const asmie_io_t *io,
                                      const asmie_load_options_t *opts) {
    uint8_t len_raw[8];
    uint64_t hdr_len, data_base;
    const char *json_ptr = NULL;
    char *json_heap = NULL;
    st_entry_t *entries = NULL;
    size_t n_entries = 0U, i;
    fmt_parsed_vocab_t pvocab;
    int32_t cfg_bos = -1, cfg_eos = -1, cfg_pad = -1;
    int can_mmap, stream_mode, copy_payloads;
    size_t needed_arena;
    asmie_status_t st = ASMIE_OK;

    if (!model_out || !io) {
        return ASMIE_ERR_INVALID_ARG;
    }
    if (io->size < 10U) {
        return ASMIE_ERR_FORMAT;
    }

    fmt_memset(model_out, 0U, sizeof(*model_out));
    fmt_memset(&pvocab, 0U, sizeof(pvocab));
    model_out->io = *io;
    model_out->format_id = (uint32_t)ASMIE_FMT_SAFETENSORS;

    if ((st = fmt_io_read_exact(io, 0U, len_raw, 8U)) != ASMIE_OK) {
        return st;
    }
    hdr_len = fmt_read_u64_le(len_raw);
    if (hdr_len < 2U || hdr_len >= (UINT64_C(1) << 28) || hdr_len > io->size - 8U) {
        return ASMIE_ERR_FORMAT;
    }
    data_base = 8U + hdr_len;

    {
        size_t hdr_sz = 0U;
        if (!fmt_u64_to_size(hdr_len, &hdr_sz) || hdr_sz == SIZE_MAX) {
            return ASMIE_ERR_OVERFLOW;
        }
        json_ptr = (const char *)fmt_io_map_or_null(io, 8U, hdr_sz);
        if (!json_ptr) {
            json_heap = (char *)malloc(hdr_sz + 1U);
            if (!json_heap) return ASMIE_ERR_OOM;
            st = fmt_io_read_exact(io, 8U, json_heap, hdr_sz);
            if (st != ASMIE_OK) goto cleanup;
            json_heap[hdr_sz] = '\0';
            json_ptr = json_heap;
        }
        st = parse_safetensors_header(json_ptr, hdr_sz, &entries, &n_entries);
        if (st != ASMIE_OK) goto cleanup;
    }
    if (n_entries == 0U) {
        st = ASMIE_ERR_FORMAT;
        goto cleanup;
    }

    /* Load companion HuggingFace config.json if provided */
    if (opts && opts->config_json_path != NULL && opts->config_json_path[0] != '\0') {
        st = fmt_load_config_json_file(opts->config_json_path, &model_out->cfg,
                                       &cfg_bos, &cfg_eos, &cfg_pad);
        if (st != ASMIE_OK) goto cleanup;
    }

    /* Validate every tensor's offsets & exact byte size and infer layer/expert dims */
    for (i = 0U; i < n_entries; ++i) {
        uint16_t lidx = ASMIE_LAYER_NONE, eidx = ASMIE_EXPERT_NONE;
        int is_sh = 0;
        uint64_t tbytes = entries[i].end_off - entries[i].start_off;
        uint64_t abs_off, expected_b = 0U;

        if (entries[i].start_off > io->size - data_base) {
            st = ASMIE_ERR_BOUNDS;
            goto cleanup;
        }
        abs_off = data_base + entries[i].start_off;
        if (tbytes > io->size - abs_off) {
            st = ASMIE_ERR_BOUNDS;
            goto cleanup;
        }
        if (!fmt_tensor_nbytes_checked(entries[i].dtype, entries[i].n_dims, entries[i].ne, &expected_b) ||
            tbytes != expected_b) {
            st = ASMIE_ERR_CORRUPT;
            goto cleanup;
        }

        fmt_map_tensor_name_to_role(entries[i].name, &lidx, &eidx, &is_sh);
        if (lidx != ASMIE_LAYER_NONE) {
            if ((uint32_t)lidx >= FMT_MAX_LAYERS) {
                st = ASMIE_ERR_FORMAT;
                goto cleanup;
            }
            if ((uint32_t)lidx + 1U > model_out->cfg.n_layers) {
                model_out->cfg.n_layers = (uint32_t)lidx + 1U;
            }
        }
        if (is_sh && model_out->cfg.n_shared_experts == 0U) {
            model_out->cfg.n_shared_experts = 1U;
        } else if (eidx != ASMIE_EXPERT_NONE) {
            if ((uint32_t)eidx >= FMT_MAX_EXPERTS) {
                st = ASMIE_ERR_FORMAT;
                goto cleanup;
            }
            if ((uint32_t)eidx + 1U > model_out->cfg.n_experts) {
                model_out->cfg.n_experts = (uint32_t)eidx + 1U;
            }
        }
    }

    /* Load optional external tokenizer.json or tokenizer.bin */
    if (opts && opts->tokenizer_path != NULL && opts->tokenizer_path[0] != '\0') {
        st = fmt_load_external_tokenizer_file(opts->tokenizer_path,
                                              model_out->cfg.vocab_size, &pvocab);
        if (st != ASMIE_OK) goto cleanup;
        if (cfg_bos >= 0) pvocab.bos_id = cfg_bos;
        if (cfg_eos >= 0) pvocab.eos_id = cfg_eos;
        if (cfg_pad >= 0) pvocab.pad_id = cfg_pad;
    }

    can_mmap = (io->map_ptr != NULL);
    stream_mode = (opts && opts->stream_layers != 0U) ? 1 : 0;
    copy_payloads = (!can_mmap && !stream_mode) ? 1 : 0;

    if (!fmt_calc_layers_arena_bytes_checked(&model_out->cfg, &needed_arena) ||
        !fmt_size_add_checked(needed_arena, fmt_parsed_vocab_arena_bytes(&pvocab), &needed_arena) ||
        !fmt_size_add_checked(needed_arena, 256U, &needed_arena)) {
        st = ASMIE_ERR_OVERFLOW;
        goto cleanup;
    }
    if (copy_payloads) {
        uint64_t payload_sum = 0U;
        for (i = 0U; i < n_entries; ++i) {
            uint64_t sz = entries[i].end_off - entries[i].start_off;
            uint64_t aligned_sz = 0U;
            size_t add_sz = 0U;
            if (!fmt_u64_add_checked(payload_sum, sz, &payload_sum) ||
                payload_sum > io->size ||
                !fmt_align_up_u64_checked(sz, 64U, &aligned_sz) ||
                !fmt_u64_add_checked(aligned_sz, 64U, &aligned_sz) ||
                !fmt_u64_to_size(aligned_sz, &add_sz) ||
                !fmt_size_add_checked(needed_arena, add_sz, &needed_arena)) {
                st = ASMIE_ERR_OVERFLOW;
                goto cleanup;
            }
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

    /* Bind every tensor zero-copy */
    for (i = 0U; i < n_entries; ++i) {
        uint64_t tbytes = entries[i].end_off - entries[i].start_off;
        uint64_t abs_off = data_base + entries[i].start_off;
        uint16_t lidx = ASMIE_LAYER_NONE, eidx = ASMIE_EXPERT_NONE;
        int is_sh = 0;
        asmie_tensor_role_t role;
        asmie_tensor_t t;
        uint32_t tflags = 0U;
        void *ptr = NULL;

        role = fmt_map_tensor_name_to_role(entries[i].name, &lidx, &eidx, &is_sh);
        if (role == ASMIE_ROLE_UNKNOWN) {
            continue;
        }

        if (can_mmap && !stream_mode) {
            size_t map_sz = 0U;
            const void *p;
            if (!fmt_u64_to_size(tbytes, &map_sz)) {
                st = ASMIE_ERR_OVERFLOW;
                goto fail_model;
            }
            p = fmt_io_map_or_null(io, abs_off, map_sz);
            if (!p) {
                st = ASMIE_ERR_IO;
                goto fail_model;
            }
            ptr = (void *)(uintptr_t)p;
        } else if (copy_payloads) {
            size_t cp_sz = 0U;
            if (!fmt_u64_to_size(tbytes, &cp_sz)) {
                st = ASMIE_ERR_OVERFLOW;
                goto fail_model;
            }
            ptr = fmt_arena_alloc(&model_out->meta_arena, cp_sz, 64U);
            if (!ptr) {
                st = ASMIE_ERR_OOM;
                goto fail_model;
            }
            if ((st = fmt_io_read_exact(io, abs_off, ptr, cp_sz)) != ASMIE_OK) {
                goto fail_model;
            }
        } else {
            ptr = NULL;
            tflags |= ASMIE_TENSOR_FLAG_STREAM;
        }

        fmt_tensor_setup(&t, entries[i].dtype, entries[i].n_dims, entries[i].ne,
                         tflags, ptr, abs_off, tbytes);
        if ((st = fmt_bind_tensor_role(model_out, role, lidx, eidx, is_sh, &t)) != ASMIE_OK) {
            goto fail_model;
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
    free(entries);
    free(json_heap);
    return ASMIE_OK;

fail_model:
    if (model_out->owns_meta && model_out->meta_arena.base) {
        free(model_out->meta_arena.base);
        model_out->meta_arena.base = NULL;
        model_out->owns_meta = 0U;
    }
cleanup:
    fmt_parsed_vocab_free(&pvocab);
    free(entries);
    free(json_heap);
    return st;
}

#endif /* !ASMIE_FREESTANDING */
