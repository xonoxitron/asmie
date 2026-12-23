/*
 * ASMIE - Assembly Inference Engine
 * asmie_formats.h - Unified Multi-Format Model Loader & Native .asmie v1 XIP Binary Spec
 *
 * Supported model formats:
 *   1. `.asmie` v1       - Zero-copy, Flash-XIP & LUT-ready binary micro-container
 *   2. GGUF v2 / v3      - llama.cpp universal quantized container (zero-copy mmap)
 *   3. SafeTensors       - HuggingFace zero-copy tensor container (+ config.json)
 *   4. ONNX (.onnx)      - Zero-dependency minimal protobuf parser & weight extractor
 *   5. llama2.c (.bin)   - Karpathy raw float32 / int8 checkpoint format
 */

#ifndef ASMIE_FORMATS_H
#define ASMIE_FORMATS_H

#include "asmie_model.h"
#include "asmie_platform.h"
#include "asmie_types.h"

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * 1. Format Enumeration & Loader Options
 * ============================================================================ */

typedef enum asmie_format_e {
    ASMIE_FMT_AUTO        = 0, /* Auto-detect by magic bytes / header inspection */
    ASMIE_FMT_ASMIE       = 1, /* Native .asmie v1 XIP binary container */
    ASMIE_FMT_GGUF        = 2, /* GGUF v2 / v3 */
    ASMIE_FMT_SAFETENSORS = 3, /* HuggingFace SafeTensors */
    ASMIE_FMT_ONNX        = 4, /* ONNX protobuf (.onnx) */
    ASMIE_FMT_LLAMA2C     = 5  /* Karpathy llama2.c (.bin) */
} asmie_format_t;

typedef struct asmie_load_options_s {
    asmie_format_t format;              /* ASMIE_FMT_AUTO to probe automatically */
    uint32_t       use_mmap;            /* 1 = prefer mmap/XIP zero-copy, 0 = stream */
    uint32_t       stream_layers;       /* 1 = out-of-core layer streaming (671B+ MoE) */
    uint32_t       verify_crc;          /* 1 = verify .asmie CRC32 checksum if present */
    const char    *config_json_path;    /* Optional companion config.json (SafeTensors/ONNX) */
    const char    *tokenizer_path;      /* Optional external tokenizer.bin / tokenizer.json */
    void          *meta_buf;            /* Optional static metadata buffer (zero-malloc MCU) */
    size_t         meta_buf_bytes;
    uint32_t       verify_sha256;       /* 1 = verify trailing .asmie SHA-256 / expected_sha256 */
    uint8_t        expected_sha256[32]; /* Optional caller-pinned SHA-256 (all-zero = embedded only) */
} asmie_load_options_t;

ASMIE_API asmie_load_options_t asmie_load_default_options(void);

/* ============================================================================
 * 2. Native `.asmie` v1 XIP-Capable Binary Container Specification
 *
 * File Layout (Little-Endian, strictly aligned for direct ROM/Flash XIP):
 *   [0 .. 63]                    asmie_file_header_t      (64 bytes)
 *   [hparams_offset .. +127]     asmie_file_hparams_t     (128 bytes)
 *   [tensor_table_offset .. ]    asmie_file_tensor_desc_t[n_tensors] (64B each)
 *   [vocab_offset .. ]           asmie_file_vocab_header_t + flat XIP tables
 *   [data_offset .. EOF]         Aligned tensor payloads (each aligned to tensor_align)
 *
 * Every tensor payload is directly castable from const uint8_t flash[] on MCUs
 * with ZERO heap allocation, ZERO JSON parsing, and ZERO data copies!
 * ============================================================================ */

#define ASMIE_NATIVE_MAGIC_0 'A'
#define ASMIE_NATIVE_MAGIC_1 'S'
#define ASMIE_NATIVE_MAGIC_2 'M'
#define ASMIE_NATIVE_MAGIC_3 'I'
#define ASMIE_NATIVE_MAGIC_U32 UINT32_C(0x494D5341) /* "ASMI" little-endian */
#define ASMIE_NATIVE_VERSION   UINT16_C(1)

#define ASMIE_FILE_FLAG_XIP_READY   (UINT32_C(1) << 0) /* Directly executable from Flash */
#define ASMIE_FILE_FLAG_LUT_PACKED  (UINT32_C(1) << 1) /* TQ1_58 weights pre-packed for LUT */
#define ASMIE_FILE_FLAG_HAS_VOCAB   (UINT32_C(1) << 2) /* Embedded XIP vocab table present */
#define ASMIE_FILE_FLAG_HAS_CRC32   (UINT32_C(1) << 3) /* header.crc32 covers file [64..EOF) */
#define ASMIE_FILE_FLAG_HAS_SHA256  (UINT32_C(1) << 4) /* Trailing 32B SHA-256 over [0..total_file_size-32) */

/* Canonical tensor role IDs (eliminates string parsing on MCU Flash XIP load) */
typedef enum asmie_tensor_role_e {
    ASMIE_ROLE_UNKNOWN          = 0,
    ASMIE_ROLE_TOK_EMB          = 1,
    ASMIE_ROLE_POS_EMB          = 2,
    ASMIE_ROLE_OUT_NORM_W       = 3,
    ASMIE_ROLE_OUT_NORM_B       = 4,
    ASMIE_ROLE_LM_HEAD          = 5,

    /* Per-layer Attention / Norm */
    ASMIE_ROLE_ATTN_NORM_W      = 10,
    ASMIE_ROLE_ATTN_NORM_B      = 11,
    ASMIE_ROLE_ATTN_WQ          = 12,
    ASMIE_ROLE_ATTN_WK          = 13,
    ASMIE_ROLE_ATTN_WV          = 14,
    ASMIE_ROLE_ATTN_WO          = 15,
    ASMIE_ROLE_ATTN_BQ          = 16,
    ASMIE_ROLE_ATTN_BK          = 17,
    ASMIE_ROLE_ATTN_BV          = 18,
    ASMIE_ROLE_ATTN_BO          = 19,
    ASMIE_ROLE_ATTN_WQKV        = 20,
    ASMIE_ROLE_ATTN_BQKV        = 21,
    ASMIE_ROLE_ATTN_SUB_NORM_W  = 22,

    /* Per-layer MLA (DeepSeek) */
    ASMIE_ROLE_MLA_WQ_A         = 30,
    ASMIE_ROLE_MLA_Q_A_NORM     = 31,
    ASMIE_ROLE_MLA_WQ_B         = 32,
    ASMIE_ROLE_MLA_WKV_A        = 33,
    ASMIE_ROLE_MLA_KV_A_NORM    = 34,
    ASMIE_ROLE_MLA_WKV_B        = 35,

    /* Per-layer FFN / MoE */
    ASMIE_ROLE_FFN_NORM_W       = 40,
    ASMIE_ROLE_FFN_NORM_B       = 41,
    ASMIE_ROLE_FFN_SUB_NORM_W   = 42,
    ASMIE_ROLE_FFN_W_GATE       = 43,
    ASMIE_ROLE_FFN_W_UP         = 44,
    ASMIE_ROLE_FFN_W_DOWN       = 45,
    ASMIE_ROLE_FFN_B_GATE       = 46,
    ASMIE_ROLE_FFN_B_UP         = 47,
    ASMIE_ROLE_FFN_B_DOWN       = 48,
    ASMIE_ROLE_MOE_ROUTER_W     = 49,
    ASMIE_ROLE_MOE_EXP_GATE     = 50,
    ASMIE_ROLE_MOE_EXP_UP       = 51,
    ASMIE_ROLE_MOE_EXP_DOWN     = 52,

    /* Per-layer SSM (Mamba / RWKV) */
    ASMIE_ROLE_SSM_IN_PROJ      = 60,
    ASMIE_ROLE_SSM_CONV1D_W     = 61,
    ASMIE_ROLE_SSM_CONV1D_B     = 62,
    ASMIE_ROLE_SSM_X_PROJ       = 63,
    ASMIE_ROLE_SSM_DT_PROJ_W    = 64,
    ASMIE_ROLE_SSM_DT_PROJ_B    = 65,
    ASMIE_ROLE_SSM_A_LOG        = 66,
    ASMIE_ROLE_SSM_D_SKIP       = 67,
    ASMIE_ROLE_SSM_OUT_PROJ     = 68
} asmie_tensor_role_t;

#define ASMIE_LAYER_NONE  UINT16_C(0xFFFF)
#define ASMIE_EXPERT_NONE UINT16_C(0xFFFF)

/* Fixed 64-byte file header */
typedef struct asmie_file_header_s {
    uint8_t  magic[4];            /* +0  : "ASMI" */
    uint16_t version;             /* +4  : 1 */
    uint16_t header_size;         /* +6  : 64 */
    uint32_t flags;               /* +8  : ASMIE_FILE_FLAG_* */
    uint32_t tensor_align;        /* +12 : Payload alignment (e.g. 64 or 16) */
    uint32_t n_tensors;           /* +16 : Number of entries in tensor table */
    uint32_t hparams_offset;      /* +20 : Byte offset to asmie_file_hparams_t */
    uint32_t tensor_table_offset; /* +24 : Byte offset to tensor descriptor table */
    uint32_t crc32;               /* +28 : Optional CRC32 over bytes [64..EOF) */
    uint64_t vocab_offset;        /* +32 : Byte offset to vocab header (0 = none) */
    uint32_t vocab_size;          /* +40 : Total bytes of embedded vocab section */
    uint32_t hparams_size;        /* +44 : 128 */
    uint64_t data_offset;         /* +48 : Start of aligned tensor data region */
    uint64_t total_file_size;     /* +56 : Total expected file size in bytes */
} asmie_file_header_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_file_header_t) == 64, file_header_size_64);
ASMIE_STATIC_ASSERT(offsetof(asmie_file_header_t, vocab_offset) == 32, file_header_vocab_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_file_header_t, data_offset) == 48, file_header_data_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_file_header_t, total_file_size) == 56, file_header_total_off);

/* Fixed 128-byte hyperparameter block */
typedef struct asmie_file_hparams_s {
    uint32_t arch;                /* +0   */
    uint32_t norm_type;           /* +4   */
    uint32_t act_type;            /* +8   */
    uint32_t rope_mode;           /* +12  */
    uint32_t weight_dtype;        /* +16  */
    uint32_t model_flags;         /* +20  */
    uint32_t vocab_size;          /* +24  */
    uint32_t hidden_size;         /* +28  */
    uint32_t intermediate_size;   /* +32  */
    uint32_t n_layers;            /* +36  */
    uint32_t n_heads;             /* +40  */
    uint32_t n_kv_heads;          /* +44  */
    uint32_t head_dim;            /* +48  */
    uint32_t max_seq_len;         /* +52  */
    uint32_t rope_dim;            /* +56  */
    float    rope_freq_base;      /* +60  */
    float    rope_freq_scale;     /* +64  */
    float    norm_eps;            /* +68  */
    float    attn_logit_softcap;  /* +72  */
    float    final_logit_softcap; /* +76  */
    uint32_t sliding_window;      /* +80  */
    uint32_t kv_lora_rank;        /* +84  */
    uint32_t q_lora_rank;         /* +88  */
    uint32_t qk_nope_head_dim;    /* +92  */
    uint32_t qk_rope_head_dim;    /* +96  */
    uint32_t v_head_dim;          /* +100 */
    uint32_t n_experts;           /* +104 */
    uint32_t n_experts_used;      /* +108 */
    uint32_t expert_ffn_dim;      /* +112 */
    uint32_t ssm_d_state;         /* +116 */
    uint32_t ssm_d_conv;          /* +120 */
    uint32_t ssm_dt_rank;         /* +124 */
} asmie_file_hparams_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_file_hparams_t) == 128, file_hparams_size_128);
ASMIE_STATIC_ASSERT(offsetof(asmie_file_hparams_t, rope_freq_base) == 60, file_hparams_rope_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_file_hparams_t, ssm_dt_rank) == 124, file_hparams_ssm_off);

/* Fixed 64-byte tensor directory entry */
typedef struct asmie_file_tensor_desc_s {
    uint64_t name_hash;           /* +0  : FNV-1a 64-bit hash of canonical name */
    uint16_t role;                /* +8  : asmie_tensor_role_t */
    uint16_t layer_idx;           /* +10 : Layer index or ASMIE_LAYER_NONE */
    uint16_t expert_idx;          /* +12 : Expert index or ASMIE_EXPERT_NONE */
    uint16_t dtype;               /* +14 : asmie_dtype_t */
    uint32_t flags;               /* +16 : ASMIE_TENSOR_FLAG_* */
    uint32_t n_dims;              /* +20 : 1..4 */
    uint32_t ne[4];               /* +24 : Shape (ne[0] innermost) */
    uint64_t data_offset;         /* +40 : File offset aligned to tensor_align */
    uint64_t data_size;           /* +48 : Exact byte size of tensor payload */
    uint64_t reserved;            /* +56 : Reserved (0) */
} asmie_file_tensor_desc_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_file_tensor_desc_t) == 64, file_tensor_desc_size_64);
ASMIE_STATIC_ASSERT(offsetof(asmie_file_tensor_desc_t, ne) == 24, file_tensor_desc_ne_off);
ASMIE_STATIC_ASSERT(offsetof(asmie_file_tensor_desc_t, data_offset) == 40, file_tensor_desc_data_off);

/* Fixed 32-byte embedded XIP vocabulary header */
typedef struct asmie_file_vocab_header_s {
    uint32_t tok_type;            /* +0  : asmie_tok_type_t */
    uint32_t vocab_size;          /* +4  */
    int32_t  bos_id;              /* +8  */
    int32_t  eos_id;              /* +12 */
    int32_t  pad_id;              /* +16 */
    int32_t  unk_id;              /* +20 */
    uint32_t n_merges;            /* +24 */
    uint32_t string_blob_bytes;   /* +28 */
} asmie_file_vocab_header_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_file_vocab_header_t) == 32, file_vocab_hdr_size_32);

/* ============================================================================
 * 3. Unified Loader & Format-Specific Parser APIs
 * ============================================================================ */

/* Inspect magic header bytes of an IO stream to identify model format. */
ASMIE_API asmie_format_t asmie_format_probe(const asmie_io_t *io);
ASMIE_API const char    *asmie_format_name(asmie_format_t fmt);

/*
 * Load a model from any asmie_io_t (Flash XIP, memory buffer, mmap, or stream).
 * Works in freestanding / MCU mode when `opts->meta_buf` is supplied!
 */
ASMIE_API asmie_status_t asmie_model_load_io(asmie_model_t *model_out,
                                             const asmie_io_t *io,
                                             const asmie_load_options_t *opts);

#if !ASMIE_FREESTANDING
/* Hosted convenience loader from filesystem path (auto-detects format). */
ASMIE_API asmie_status_t asmie_model_load_file(asmie_model_t *model_out,
                                               const char *path,
                                               const asmie_load_options_t *opts);

/* Export / pack an already-loaded model into a native XIP-ready `.asmie` v1 file. */
ASMIE_API asmie_status_t asmie_native_export_file(const asmie_model_t *model,
                                                  const char *out_path,
                                                  uint32_t tensor_align,
                                                  uint32_t flags);
#endif

/* Direct format-specific loader entrypoints (called by unified dispatcher) */
ASMIE_API asmie_status_t asmie_load_native(asmie_model_t *model_out,
                                           const asmie_io_t *io,
                                           const asmie_load_options_t *opts);
ASMIE_API asmie_status_t asmie_load_gguf(asmie_model_t *model_out,
                                         const asmie_io_t *io,
                                         const asmie_load_options_t *opts);
ASMIE_API asmie_status_t asmie_load_safetensors(asmie_model_t *model_out,
                                                const asmie_io_t *io,
                                                const asmie_load_options_t *opts);
ASMIE_API asmie_status_t asmie_load_onnx(asmie_model_t *model_out,
                                         const asmie_io_t *io,
                                         const asmie_load_options_t *opts);
ASMIE_API asmie_status_t asmie_load_llama2c(asmie_model_t *model_out,
                                            const asmie_io_t *io,
                                            const asmie_load_options_t *opts);

ASMIE_EXTERN_C_END

#endif /* ASMIE_FORMATS_H */
