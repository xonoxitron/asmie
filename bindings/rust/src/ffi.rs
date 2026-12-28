//! Raw `#[repr(C)]` FFI bindings mirroring the frozen C99 ABI in `include/asmie/*.h`.
//!
//! Strictly `#![no_std]` compatible (uses only `core::ffi`). Compile-time size
//! and offset assertions verify exact byte-for-byte parity with the C headers.

#![allow(non_camel_case_types)]
#![allow(dead_code)]

use core::ffi::{c_char, c_float, c_int, c_void};

// ============================================================================
// 1. Version, Status Codes, Dtypes, Formats & Flags
// ============================================================================

pub const ASMIE_VERSION_MAJOR: u32 = 0;
pub const ASMIE_VERSION_MINOR: u32 = 5;
pub const ASMIE_VERSION_PATCH: u32 = 0;
pub const ASMIE_VERSION_STRING: &str = "0.5.0";

pub type asmie_status_t = i32;
pub const ASMIE_OK: asmie_status_t = 0;
pub const ASMIE_ERR_INVALID_ARG: asmie_status_t = -1;
pub const ASMIE_ERR_OOM: asmie_status_t = -2;
pub const ASMIE_ERR_IO: asmie_status_t = -3;
pub const ASMIE_ERR_FORMAT: asmie_status_t = -4;
pub const ASMIE_ERR_UNSUPPORTED: asmie_status_t = -5;
pub const ASMIE_ERR_CORRUPT: asmie_status_t = -6;
pub const ASMIE_ERR_ALIGN: asmie_status_t = -7;
pub const ASMIE_ERR_BOUNDS: asmie_status_t = -8;
pub const ASMIE_ERR_NOT_FOUND: asmie_status_t = -9;
pub const ASMIE_ERR_STATE: asmie_status_t = -10;
pub const ASMIE_ERR_OVERFLOW: asmie_status_t = -11;
pub const ASMIE_ERR_INTERNAL: asmie_status_t = -12;

pub type asmie_dtype_t = u32;
pub const ASMIE_DTYPE_F32: asmie_dtype_t = 0;
pub const ASMIE_DTYPE_F16: asmie_dtype_t = 1;
pub const ASMIE_DTYPE_BF16: asmie_dtype_t = 2;
pub const ASMIE_DTYPE_Q8_0: asmie_dtype_t = 3;
pub const ASMIE_DTYPE_Q4_0: asmie_dtype_t = 4;
pub const ASMIE_DTYPE_Q4_1: asmie_dtype_t = 5;
pub const ASMIE_DTYPE_Q4_K: asmie_dtype_t = 6;
pub const ASMIE_DTYPE_Q6_K: asmie_dtype_t = 7;
pub const ASMIE_DTYPE_Q8_K: asmie_dtype_t = 8;
pub const ASMIE_DTYPE_TQ1_58: asmie_dtype_t = 9;
pub const ASMIE_DTYPE_TQ1_58_TILE: asmie_dtype_t = 10;
pub const ASMIE_DTYPE_TQ1_0: asmie_dtype_t = 11;
pub const ASMIE_DTYPE_TQ2_0: asmie_dtype_t = 12;
pub const ASMIE_DTYPE_I8: asmie_dtype_t = 13;
pub const ASMIE_DTYPE_I16: asmie_dtype_t = 14;
pub const ASMIE_DTYPE_I32: asmie_dtype_t = 15;
pub const ASMIE_DTYPE_U8: asmie_dtype_t = 16;
pub const ASMIE_DTYPE_MXFP4: asmie_dtype_t = 17;
pub const ASMIE_DTYPE_COUNT: asmie_dtype_t = 18;
pub const ASMIE_QK_MXFP4: usize = 32;

// Frontier architecture, layer, and KV quantization constants (v0.4.0)
pub const ASMIE_ARCH_QWEN3_NEXT: u32 = 12;
pub const ASMIE_ARCH_LLAMA4: u32 = 13;
pub const ASMIE_ARCH_GEMMA3: u32 = 14;

pub const ASMIE_LAYER_GATED_DELTANET: u32 = 5;

pub const ASMIE_LAYER_FLAG_NOPE: u32 = 1u32 << 0;
pub const ASMIE_LAYER_FLAG_QK_NORM: u32 = 1u32 << 1;
pub const ASMIE_LAYER_FLAG_ATTN_OUT_GATE: u32 = 1u32 << 2;
pub const ASMIE_LAYER_FLAG_SLIDING_WINDOW: u32 = 1u32 << 3;

pub const ASMIE_KV_TURBOQUANT: u32 = 5;

pub const ASMIE_LORA_MAGIC: u32 = 0x4C4D_5341; // "ASML"
pub const ASMIE_LORA_VERSION: u16 = 1;
pub const ASMIE_LORA_FLAG_HAS_SHA256: u32 = 1u32 << 0;

pub const ASMIE_LORA_TARGET_WQ: u32 = 1u32 << 0;
pub const ASMIE_LORA_TARGET_WK: u32 = 1u32 << 1;
pub const ASMIE_LORA_TARGET_WV: u32 = 1u32 << 2;
pub const ASMIE_LORA_TARGET_WO: u32 = 1u32 << 3;
pub const ASMIE_LORA_TARGET_WGATE: u32 = 1u32 << 4;
pub const ASMIE_LORA_TARGET_WUP: u32 = 1u32 << 5;
pub const ASMIE_LORA_TARGET_WDOWN: u32 = 1u32 << 6;

pub const ASMIE_PREFIX_MAGIC: u32 = 0x5850_5341; // "ASPX"
pub const ASMIE_PREFIX_VERSION: u16 = 1;

pub type asmie_format_t = u32;
pub const ASMIE_FMT_AUTO: asmie_format_t = 0;
pub const ASMIE_FMT_ASMIE: asmie_format_t = 1;
pub const ASMIE_FMT_GGUF: asmie_format_t = 2;
pub const ASMIE_FMT_SAFETENSORS: asmie_format_t = 3;
pub const ASMIE_FMT_ONNX: asmie_format_t = 4;
pub const ASMIE_FMT_LLAMA2C: asmie_format_t = 5;

pub type asmie_spec_mode_t = u32;
pub const ASMIE_SPEC_NONE: asmie_spec_mode_t = 0;
pub const ASMIE_SPEC_NGRAM: asmie_spec_mode_t = 1;
pub const ASMIE_SPEC_LAYERSKIP: asmie_spec_mode_t = 2;
pub const ASMIE_SPEC_DRAFT_MODEL: asmie_spec_mode_t = 3;

pub type asmie_grammar_mode_t = u32;
pub const ASMIE_GRAMMAR_NONE: asmie_grammar_mode_t = 0;
pub const ASMIE_GRAMMAR_JSON: asmie_grammar_mode_t = 1;
pub const ASMIE_GRAMMAR_ENUM: asmie_grammar_mode_t = 2;
pub const ASMIE_GRAMMAR_MAX_DEPTH: usize = 32;

// ISA capability bits
pub const ASMIE_ISA_NONE: u64 = 0;
pub const ASMIE_ISA_PORTABLE: u64 = 1u64 << 0;
pub const ASMIE_ISA_X86_SSE2: u64 = 1u64 << 1;
pub const ASMIE_ISA_X86_AVX2: u64 = 1u64 << 7;
pub const ASMIE_ISA_X86_AVX512F: u64 = 1u64 << 8;
pub const ASMIE_ISA_X86_AVX_VNNI: u64 = 1u64 << 15;
pub const ASMIE_ISA_ARM64_NEON: u64 = 1u64 << 16;
pub const ASMIE_ISA_ARM64_DOTPROD: u64 = 1u64 << 18;
pub const ASMIE_ISA_ARM64_I8MM: u64 = 1u64 << 19;
pub const ASMIE_ISA_ARM64_SVE2: u64 = 1u64 << 22;
pub const ASMIE_ISA_RV_RVV_1_0: u64 = 1u64 << 31;
pub const ASMIE_ISA_WASM_SIMD128: u64 = 1u64 << 36;

// IO & file export flags
pub const ASMIE_IO_FLAG_READONLY: u32 = 1u32 << 0;
pub const ASMIE_IO_FLAG_XIP: u32 = 1u32 << 1;
pub const ASMIE_IO_FLAG_MMAP: u32 = 1u32 << 2;
pub const ASMIE_IO_FLAG_STREAM: u32 = 1u32 << 3;

pub const ASMIE_FILE_FLAG_XIP_READY: u32 = 1u32 << 0;
pub const ASMIE_FILE_FLAG_LUT_PACKED: u32 = 1u32 << 1;
pub const ASMIE_FILE_FLAG_HAS_VOCAB: u32 = 1u32 << 2;
pub const ASMIE_FILE_FLAG_HAS_CRC32: u32 = 1u32 << 3;
pub const ASMIE_FILE_FLAG_HAS_SHA256: u32 = 1u32 << 4;

// Context flags
pub const ASMIE_CTX_FLAG_ZEROIZE_ON_FREE: u32 = 1u32 << 0;
pub const ASMIE_CTX_FLAG_PROFILE: u32 = 1u32 << 1;
pub const ASMIE_CTX_FLAG_TURBOQUANT_KV: u32 = 1u32 << 2;
pub const ASMIE_CTX_FLAG_ADAPTIVE_TURBOQUANT: u32 = 1u32 << 3;
pub const ASMIE_CTX_FLAG_REPACK_WEIGHTS: u32 = 1u32 << 4;
pub const ASMIE_CTX_FLAG_FAST_TOKENIZER: u32 = 1u32 << 5;
pub const ASMIE_CTX_FLAG_FLASH_ATTN_V2: u32 = 1u32 << 6;

// v0.5.0 Acceleration ABI constants (`include/asmie/asmie_accel.h`)
pub type asmie_grammar_v5_kind_t = u32;
pub const ASMIE_GRAMMAR_V5_JSON: asmie_grammar_v5_kind_t = 1;
pub const ASMIE_GRAMMAR_V5_ENUM: asmie_grammar_v5_kind_t = 2;
pub const ASMIE_GRAMMAR_V5_JSON_SCHEMA: asmie_grammar_v5_kind_t = 3;
pub const ASMIE_GRAMMAR_V5_GBNF: asmie_grammar_v5_kind_t = 4;

pub const ASMIE_SPEC_TREE_FLAG_USE_SAM: u32 = 1u32 << 0;
pub const ASMIE_SPEC_TREE_FLAG_USE_LAYERSKIP: u32 = 1u32 << 1;
pub const ASMIE_SPEC_TREE_FLAG_USE_TREE: u32 = 1u32 << 2;

pub const ASMIE_ADAPTIVE_KV_FLAG_QJL_RESIDUAL: u32 = 1u32 << 0;
pub const ASMIE_ADAPTIVE_KV_FLAG_H2O_EVICT: u32 = 1u32 << 1;

pub const ASMIE_SAMPLER_EXT_FLAG_TOP_NSIGMA: u32 = 1u32 << 0;
pub const ASMIE_SAMPLER_EXT_FLAG_DRY: u32 = 1u32 << 1;
pub const ASMIE_SAMPLER_EXT_FLAG_XTC: u32 = 1u32 << 2;
pub const ASMIE_SAMPLER_EXT_FLAG_DYNATEMP: u32 = 1u32 << 3;
pub const ASMIE_SAMPLER_EXT_FLAG_MIROSTAT_V2: u32 = 1u32 << 4;
pub const ASMIE_SAMPLER_EXT_FLAG_DOLA: u32 = 1u32 << 5;

pub type asmie_repack_layout_t = u32;
pub const ASMIE_REPACK_AUTO: asmie_repack_layout_t = 0;
pub const ASMIE_REPACK_Q4_0_R4: asmie_repack_layout_t = 1;
pub const ASMIE_REPACK_Q4_0_R8: asmie_repack_layout_t = 2;
pub const ASMIE_REPACK_Q4_K_R4: asmie_repack_layout_t = 3;
pub const ASMIE_REPACK_Q8_0_R8: asmie_repack_layout_t = 4;
pub const ASMIE_REPACK_Q4_K_R8: asmie_repack_layout_t = 5;

// Sandbox flags & layers
pub const ASMIE_SANDBOX_ALLOW_STDOUT: u32 = 1u32 << 0;
pub const ASMIE_SANDBOX_ALLOW_NET_CLIENT: u32 = 1u32 << 1;
pub const ASMIE_SANDBOX_ALLOW_NET_SERVER: u32 = 1u32 << 2;
pub const ASMIE_SANDBOX_ALLOW_FS_READ: u32 = 1u32 << 3;
pub const ASMIE_SANDBOX_STRICT: u32 = 1u32 << 4;

pub const ASMIE_SANDBOX_LAYER_NO_NEW_PRIVS: u32 = 1u32 << 0;
pub const ASMIE_SANDBOX_LAYER_RLIMIT: u32 = 1u32 << 1;
pub const ASMIE_SANDBOX_LAYER_SECCOMP: u32 = 1u32 << 2;
pub const ASMIE_SANDBOX_LAYER_LANDLOCK: u32 = 1u32 << 3;

// ============================================================================
// 2. ASMIE-NANO Frozen Zero-Float ABI (`include/asmie/asmie_nano.h`)
// ============================================================================

pub const ASMIE_NANO_MAGIC: u32 = 0x4E4D_5341; // "ASMN" little-endian
pub const ASMIE_NANO_VERSION: u16 = 1;

pub const ASMIE_NANO_FMT_TQ2: u8 = 1;
pub const ASMIE_NANO_FMT_Q4: u8 = 2;

pub const ASMIE_NANO_FLAG_HAS_CRC32: u16 = 1u16 << 0;
pub const ASMIE_NANO_FLAG_TIE_EMB: u16 = 1u16 << 1;
pub const ASMIE_NANO_FLAG_XIP_FLASH: u16 = 1u16 << 2;

pub const ASMIE_NANO_CTX_FLAG_ZEROIZE_ON_RESET: u16 = 1u16 << 0;

pub const ASMIE_NANO_OK: c_int = 0;
pub const ASMIE_NANO_ERR_INVALID_ARG: c_int = -1;
pub const ASMIE_NANO_ERR_OOM: c_int = -2;
pub const ASMIE_NANO_ERR_FORMAT: c_int = -4;
pub const ASMIE_NANO_ERR_UNSUPPORTED: c_int = -5;
pub const ASMIE_NANO_ERR_CORRUPT: c_int = -6;
pub const ASMIE_NANO_ERR_BOUNDS: c_int = -8;
pub const ASMIE_NANO_ERR_OVERFLOW: c_int = -11;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct asmie_nano_hdr_t {
    pub magic: u32,
    pub version: u16,
    pub flags: u16,
    pub dim: u16,
    pub hidden: u16,
    pub vocab: u16,
    pub ctx_len: u16,
    pub n_layers: u8,
    pub n_heads: u8,
    pub n_kv_heads: u8,
    pub weight_fmt: u8,
    pub act_shift: u8,
    pub rope_base_shift: u8,
    pub reserved: u16,
    pub data_bytes: u32,
    pub crc32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_nano_model_t {
    pub blob: *const u8,
    pub blob_bytes: u32,
    pub hdr: asmie_nano_hdr_t,
    pub off_tok_emb: u32,
    pub off_layers: u32,
    pub layer_stride: u32,
    pub off_final_norm: u32,
    pub off_lm_head: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_nano_ctx_t {
    pub model: *const asmie_nano_model_t,
    pub sram: *mut u8,
    pub sram_bytes: u32,
    pub x: *mut i8,
    pub xb: *mut i8,
    pub xb2: *mut i8,
    pub q: *mut i8,
    pub hb: *mut i8,
    pub hb2: *mut i8,
    pub kv_k: *mut i8,
    pub kv_v: *mut i8,
    pub scratch32: *mut i32,
    pub cur_pos: u16,
    pub flags: u16,
    pub tokens_done: u32,
    pub gemv_calls: u32,
}

// Compile-time ABI assertions for ASMIE-NANO (all architectures)
const _: () = assert!(core::mem::size_of::<asmie_nano_hdr_t>() == 32);
const _: () = assert!(core::mem::offset_of!(asmie_nano_hdr_t, dim) == 8);
const _: () = assert!(core::mem::offset_of!(asmie_nano_hdr_t, ctx_len) == 14);
const _: () = assert!(core::mem::offset_of!(asmie_nano_hdr_t, n_layers) == 16);
const _: () = assert!(core::mem::offset_of!(asmie_nano_hdr_t, weight_fmt) == 19);
const _: () = assert!(core::mem::offset_of!(asmie_nano_hdr_t, reserved) == 22);
const _: () = assert!(core::mem::offset_of!(asmie_nano_hdr_t, data_bytes) == 24);
const _: () = assert!(core::mem::offset_of!(asmie_nano_hdr_t, crc32) == 28);

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(core::mem::size_of::<asmie_nano_model_t>() == 64);
    assert!(core::mem::offset_of!(asmie_nano_model_t, hdr) == 12);
    assert!(core::mem::offset_of!(asmie_nano_model_t, off_lm_head) == 60);
    assert!(core::mem::size_of::<asmie_nano_ctx_t>() == 112);
    assert!(core::mem::offset_of!(asmie_nano_ctx_t, scratch32) == 88);
    assert!(core::mem::offset_of!(asmie_nano_ctx_t, cur_pos) == 96);
    assert!(core::mem::offset_of!(asmie_nano_ctx_t, gemv_calls) == 104);
};

// ============================================================================
// 3. Core ASMIE Frozen C Structs (`asmie_platform.h`, `asmie_model.h`, ...)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_cpu_info_t {
    pub isa_flags: u64,
    pub num_cores: u32,
    pub l1d_bytes: u32,
    pub l2_bytes: u32,
    pub l3_bytes: u32,
    pub cacheline_bytes: u32,
    pub vlen_bytes: u32,
    pub arch_name: [c_char; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_io_t {
    pub ctx: *mut c_void,
    pub size: u64,
    pub flags: u32,
    pub align_guarantee: u32,
    pub read_at: Option<unsafe extern "C" fn(*mut c_void, u64, *mut c_void, usize) -> i64>,
    pub map_ptr: Option<unsafe extern "C" fn(*mut c_void, u64, usize) -> *const c_void>,
    pub advise: Option<unsafe extern "C" fn(*mut c_void, u64, usize, u32) -> asmie_status_t>,
    pub close: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_barrier_t {
    pub count: u32,
    pub pad0: [u8; 60],
    pub gen: u32,
    pub pad1: [u8; 60],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_arena_t {
    pub base: *mut u8,
    pub capacity: usize,
    pub offset: usize,
    pub high_water: usize,
    pub flags: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_memory_budget_t {
    pub activation_peak_bytes: usize,
    pub kv_cache_bytes: usize,
    pub lut_scratch_bytes: usize,
    pub stream_buf_bytes: usize,
    pub sampler_bytes: usize,
    pub total_ram_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_tensor_t {
    pub dtype: asmie_dtype_t,
    pub n_dims: u32,
    pub ne: [u32; 4],
    pub nb: [usize; 4],
    pub flags: u32,
    pub reserved: u32,
    pub data: *mut c_void,
    pub io_offset: u64,
    pub io_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_model_config_t {
    pub arch: u32,
    pub norm_type: u32,
    pub act_type: u32,
    pub rope_mode: u32,
    pub weight_dtype: asmie_dtype_t,
    pub flags: u32,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub n_layers: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub max_seq_len: u32,
    pub rope_dim: u32,
    pub rope_freq_base: c_float,
    pub rope_freq_scale: c_float,
    pub norm_eps: c_float,
    pub attn_scale: c_float,
    pub attn_logit_softcap: c_float,
    pub final_logit_softcap: c_float,
    pub sliding_window: u32,
    pub kv_lora_rank: u32,
    pub q_lora_rank: u32,
    pub qk_nope_head_dim: u32,
    pub qk_rope_head_dim: u32,
    pub v_head_dim: u32,
    pub n_experts: u32,
    pub n_experts_used: u32,
    pub n_shared_experts: u32,
    pub expert_ffn_dim: u32,
    pub moe_layer_freq: u32,
    pub ssm_d_state: u32,
    pub ssm_d_conv: u32,
    pub ssm_dt_rank: u32,
    pub ssm_expand: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_tokenizer_t {
    pub tok_type: u32,
    pub vocab_size: u32,
    pub bos_id: i32,
    pub eos_id: i32,
    pub pad_id: i32,
    pub unk_id: i32,
    pub eot_id: i32,
    pub string_blob: *const c_char,
    pub string_blob_bytes: u32,
    pub token_offsets: *const u32,
    pub token_lens: *const u16,
    pub token_scores: *const c_float,
    pub merges_blob: *const c_char,
    pub n_merges: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct asmie_layer_weights_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_model_t {
    pub cfg: asmie_model_config_t,
    pub io: asmie_io_t,
    pub tokenizer: asmie_tokenizer_t,
    pub tok_emb: asmie_tensor_t,
    pub pos_emb: asmie_tensor_t,
    pub out_norm_w: asmie_tensor_t,
    pub out_norm_b: asmie_tensor_t,
    pub lm_head: asmie_tensor_t,
    pub layers: *mut asmie_layer_weights_t,
    pub meta_arena: asmie_arena_t,
    pub format_id: u32,
    pub owns_io: u32,
    pub owns_meta: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_load_options_t {
    pub format: asmie_format_t,
    pub use_mmap: u32,
    pub stream_layers: u32,
    pub verify_crc: u32,
    pub config_json_path: *const c_char,
    pub tokenizer_path: *const c_char,
    pub meta_buf: *mut c_void,
    pub meta_buf_bytes: usize,
    pub verify_sha256: u32,
    pub expected_sha256: [u8; 32],
}

pub type asmie_logit_proc_cb =
    Option<unsafe extern "C" fn(logits: *mut c_float, vocab_size: u32, user_ctx: *mut c_void)>;

pub type asmie_token_cb = Option<
    unsafe extern "C" fn(
        token_id: i32,
        piece: *const c_char,
        piece_len: usize,
        user_ctx: *mut c_void,
    ) -> c_int,
>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_grammar_t {
    pub mode: asmie_grammar_mode_t,
    pub stack: [u8; ASMIE_GRAMMAR_MAX_DEPTH],
    pub depth: u32,
    pub state: u32,
    pub substate: u32,
    pub json_flags: u32,
    pub enum_choices: *const *const c_char,
    pub n_choices: u32,
    pub matched_prefix_len: u32,
    pub matched_choice_idx: u32,
    pub failed: u32,
    pub complete: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_sampler_config_t {
    pub temperature: c_float,
    pub top_p: c_float,
    pub min_p: c_float,
    pub top_k: u32,
    pub repeat_penalty: c_float,
    pub freq_penalty: c_float,
    pub presence_penalty: c_float,
    pub repeat_last_n: u32,
    pub seed: u64,
    pub logit_proc: asmie_logit_proc_cb,
    pub logit_proc_ctx: *mut c_void,
    pub grammar: *mut asmie_grammar_t,
    pub grammar_tok: *const asmie_tokenizer_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_spec_config_t {
    pub mode: asmie_spec_mode_t,
    pub draft_k: u32,
    pub ngram_min: u32,
    pub ngram_max: u32,
    pub draft_exit_layer: u32,
    pub draft_model: *mut asmie_model_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_spec_state_t {
    pub cfg: asmie_spec_config_t,
    pub history_tokens: *mut i32,
    pub history_cap: u32,
    pub history_len: u32,
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub total_steps: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_ctx_params_t {
    pub max_seq_len: u32,
    pub max_batch_tokens: u32,
    pub n_threads: u32,
    pub kv_sink_len: u32,
    pub kv_dtype: asmie_dtype_t,
    pub isa_force_mask: u64,
    pub enable_fused_ops: u32,
    pub stream_buf_bytes: u32,
    pub spec: asmie_spec_config_t,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_perf_stats_t {
    pub prompt_tokens: u64,
    pub eval_tokens: u64,
    pub prompt_time_ns: u64,
    pub eval_time_ns: u64,
    pub bytes_streamed: u64,
    pub peak_ram_bytes: usize,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_op_profile_entry_t {
    pub calls: u64,
    pub ns: u64,
    pub cycles: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_op_profile_t {
    pub norm: asmie_op_profile_entry_t,
    pub qkv: asmie_op_profile_entry_t,
    pub rope: asmie_op_profile_entry_t,
    pub attn: asmie_op_profile_entry_t,
    pub ffn: asmie_op_profile_entry_t,
    pub lm_head: asmie_op_profile_entry_t,
    pub sample: asmie_op_profile_entry_t,
    pub other: asmie_op_profile_entry_t,
    pub tokens_profiled: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_kv_cache_t {
    pub kv_dtype: asmie_dtype_t,
    pub n_layers: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub v_head_dim: u32,
    pub max_seq_len: u32,
    pub sink_len: u32,
    pub seq_len: u32,
    pub ring_head: u32,
    pub total_seen: u64,
    pub k_data: *mut c_void,
    pub v_data: *mut c_void,
    pub k_scales: *mut c_float,
    pub v_scales: *mut c_float,
    pub layer_stride_k: usize,
    pub layer_stride_v: usize,
    pub head_stride_k: usize,
    pub head_stride_v: usize,
    pub token_stride_k: usize,
    pub token_stride_v: usize,
    pub page_size: u32,
    pub n_pages: u32,
    pub page_table: *mut i32,
    pub ssm_conv_state: *mut c_float,
    pub ssm_h_state: *mut c_float,
    pub ssm_state_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_kops_t {
    pub backend_name: *const c_char,
    pub active_isa: u64,
    pub fn_slots: [*const c_void; 57],
}

#[repr(C)]
pub struct asmie_threadpool_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_ctx_t {
    pub model: *const asmie_model_t,
    pub params: asmie_ctx_params_t,
    pub kops: asmie_kops_t,
    pub workspace: asmie_arena_t,
    pub kv: asmie_kv_cache_t,
    pub tp: *mut asmie_threadpool_t,
    pub spec: asmie_spec_state_t,
    pub perf: asmie_perf_stats_t,
    pub logits: *mut c_float,
    pub rope_cos: *mut c_float,
    pub rope_sin: *mut c_float,
    pub stream_staging: *mut c_void,
    pub stream_staging_bytes: usize,
    pub owns_backing_ram: u32,
    pub owns_tp: u32,
    pub op_profile: asmie_op_profile_t,
    pub last_embedding: *mut c_float,
    pub has_embedding: u32,
    pub turboquant_seed: u32,
    pub attached_lora: *const c_void,
    pub deltanet_state: *mut c_float,
    pub deltanet_state_floats: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct asmie_block_mxfp4_t {
    pub e: u8,
    pub qs: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_lora_file_hdr_t {
    pub magic: u32,
    pub version: u16,
    pub reserved0: u16,
    pub flags: u32,
    pub n_layers: u32,
    pub rank: u32,
    pub alpha: c_float,
    pub hidden_size: u32,
    pub kv_dim: u32,
    pub ffn_dim: u32,
    pub target_mask: u32,
    pub payload_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_lora_layer_t {
    pub wq_a: *const c_float,
    pub wq_b: *const c_float,
    pub wk_a: *const c_float,
    pub wk_b: *const c_float,
    pub wv_a: *const c_float,
    pub wv_b: *const c_float,
    pub wo_a: *const c_float,
    pub wo_b: *const c_float,
    pub w_gate_a: *const c_float,
    pub w_gate_b: *const c_float,
    pub w_up_a: *const c_float,
    pub w_up_b: *const c_float,
    pub w_down_a: *const c_float,
    pub w_down_b: *const c_float,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_lora_t {
    pub n_layers: u32,
    pub rank: u32,
    pub alpha: c_float,
    pub scale: c_float,
    pub hidden_size: u32,
    pub kv_dim: u32,
    pub ffn_dim: u32,
    pub layers: *mut asmie_lora_layer_t,
    pub blob_alloc: *mut c_void,
    pub blob_bytes: usize,
    pub sha256: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_spec_stats_t {
    pub total_drafted: u64,
    pub total_accepted: u64,
    pub verify_steps: u64,
    pub total_generated: u64,
    pub elapsed_ns: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_mel_config_t {
    pub sample_rate: u32,
    pub n_fft: u32,
    pub hop_length: u32,
    pub n_mels: u32,
    pub f_min: c_float,
    pub f_max: c_float,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_vision_config_t {
    pub width: u32,
    pub height: u32,
    pub patch_size: u32,
    pub embed_dim: u32,
    pub mean: [c_float; 3],
    pub std: [c_float; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct asmie_gen_params_t {
    pub max_new_tokens: u32,
    pub stop_token_id: i32,
    pub sampler: asmie_sampler_config_t,
    pub on_token: asmie_token_cb,
    pub user_ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_sandbox_cfg_t {
    pub flags: u32,
    pub rlimit_cpu_secs: u32,
    pub rlimit_as_bytes: u64,
    pub readonly_path: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_sandbox_status_t {
    pub active_layers: u32,
    pub reserved: u32,
}

// ============================================================================
// 3b. ASMIE v0.5.0 Opaque Handles & Size-Versioned Config Structs (`asmie_accel.h`)
// ============================================================================

#[repr(C)]
pub struct asmie_tok_index_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct asmie_grammar_cache_t {
    _private: [u8; 0],
}

#[repr(C)]
pub struct asmie_radix_cache_t {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_radix_cfg_t {
    pub struct_size: u32,
    pub max_entries: u32,
    pub max_bytes: usize,
    pub min_prefix_len: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_radix_stats_t {
    pub struct_size: u32,
    pub active_entries: u32,
    pub used_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub tokens_saved: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_spec_tree_cfg_t {
    pub struct_size: u32,
    pub flags: u32,
    pub max_draft_nodes: u32,
    pub max_branch_width: u32,
    pub min_match_len: u32,
    pub draft_exit_layer: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_adaptive_kv_cfg_t {
    pub struct_size: u32,
    pub flags: u32,
    pub sink_tokens: u32,
    pub recent_tokens: u32,
    pub heavy_hitter_k: u32,
    pub sink_bits: u8,
    pub mid_bits: u8,
    pub tail_bits: u8,
    pub reserved0: u8,
    pub h2o_decay: c_float,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_sampler_ext_t {
    pub struct_size: u32,
    pub flags: u32,
    pub top_nsigma: c_float,
    pub dry_multiplier: c_float,
    pub dry_base: c_float,
    pub dry_allowed_length: u32,
    pub dry_penalty_last_n: u32,
    pub xtc_probability: c_float,
    pub xtc_threshold: c_float,
    pub dynatemp_range: c_float,
    pub dynatemp_exponent: c_float,
    pub mirostat_tau: c_float,
    pub mirostat_eta: c_float,
    pub mirostat_mu: c_float,
    pub dola_early_layer: u32,
    pub dola_alpha: c_float,
    pub dola_beta: c_float,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_fa2_params_t {
    pub struct_size: u32,
    pub n_q_heads: u32,
    pub q_stride_floats: u32,
    pub tree_nodes: u32,
    pub tree_mask: [u32; 16],
    pub h2o_scores: *mut c_float,
    pub h2o_decay: c_float,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct asmie_gemm_params_t {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub flags: u32,
    pub ldc_bytes: u64,
    pub lda_bytes: u64,
    pub ldb_bytes: u64,
    pub dtype_a: u32,
    pub dtype_b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct asmie_attn_params_t {
    pub k_cache: *const c_void,
    pub v_cache: *const c_void,
    pub k_scales: *const c_float,
    pub v_scales: *const c_float,
    pub scratch: *mut c_float,
    pub kv_len: u32,
    pub head_dim: u32,
    pub v_head_dim: u32,
    pub kv_stride_bytes: u32,
    pub kv_dtype: u32,
    pub sink_len: u32,
    pub ring_start: u32,
    pub ring_cap: u32,
    pub scale: c_float,
    pub softcap: c_float,
}

const _: () = assert!(core::mem::size_of::<asmie_spec_tree_cfg_t>() == 24);
const _: () = assert!(core::mem::size_of::<asmie_adaptive_kv_cfg_t>() == 28);
const _: () = assert!(core::mem::size_of::<asmie_sampler_ext_t>() == 68);
const _: () = assert!(core::mem::size_of::<asmie_gemm_params_t>() == 48);

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(core::mem::size_of::<asmie_radix_cfg_t>() == 24);
    assert!(core::mem::size_of::<asmie_radix_stats_t>() == 48);
    assert!(core::mem::size_of::<asmie_fa2_params_t>() == 96);
    assert!(core::mem::size_of::<asmie_attn_params_t>() == 80);
};

// Compile-time layout assertions on 64-bit hosted targets matching GCC ABI
const _: () = assert!(core::mem::size_of::<asmie_barrier_t>() == 128);
const _: () = assert!(core::mem::size_of::<asmie_block_mxfp4_t>() == 17);
const _: () = assert!(core::mem::size_of::<asmie_lora_file_hdr_t>() == 48);
const _: () = assert!(core::mem::offset_of!(asmie_lora_file_hdr_t, payload_bytes) == 40);
const _: () = assert!(core::mem::size_of::<asmie_spec_stats_t>() == 40);
const _: () = assert!(core::mem::size_of::<asmie_mel_config_t>() == 24);
const _: () = assert!(core::mem::size_of::<asmie_vision_config_t>() == 40);
const _: () = assert!(core::mem::size_of::<asmie_model_config_t>() == 144);
const _: () = assert!(core::mem::size_of::<asmie_cpu_info_t>() == 64);
const _: () = assert!(core::mem::size_of::<asmie_op_profile_t>() == 200);
const _: () = assert!(core::mem::size_of::<asmie_sandbox_status_t>() == 8);

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(core::mem::size_of::<asmie_io_t>() == 56);
    assert!(core::mem::size_of::<asmie_arena_t>() == 40);
    assert!(core::mem::size_of::<asmie_memory_budget_t>() == 48);
    assert!(core::mem::size_of::<asmie_tensor_t>() == 88);
    assert!(core::mem::size_of::<asmie_tokenizer_t>() == 88);
    assert!(core::mem::size_of::<asmie_model_t>() == 792);
    assert!(core::mem::offset_of!(asmie_model_t, io) == 144);
    assert!(core::mem::offset_of!(asmie_model_t, tokenizer) == 200);
    assert!(core::mem::offset_of!(asmie_model_t, layers) == 728);
    assert!(core::mem::offset_of!(asmie_model_t, format_id) == 776);
    assert!(core::mem::size_of::<asmie_load_options_t>() == 88);
    assert!(core::mem::offset_of!(asmie_load_options_t, verify_sha256) == 48);
    assert!(core::mem::offset_of!(asmie_load_options_t, expected_sha256) == 52);
    assert!(core::mem::size_of::<asmie_grammar_t>() == 88);
    assert!(core::mem::size_of::<asmie_sampler_config_t>() == 72);
    assert!(core::mem::size_of::<asmie_ctx_params_t>() == 80);
    assert!(core::mem::size_of::<asmie_kops_t>() == 472);
    assert!(core::mem::size_of::<asmie_kv_cache_t>() == 168);
    assert!(core::mem::size_of::<asmie_ctx_t>() == 1200);
    assert!(core::mem::offset_of!(asmie_ctx_t, kops) == 88);
    assert!(core::mem::offset_of!(asmie_ctx_t, perf) == 848);
    assert!(core::mem::offset_of!(asmie_ctx_t, op_profile) == 960);
    assert!(core::mem::offset_of!(asmie_ctx_t, last_embedding) == 1160);
    assert!(core::mem::offset_of!(asmie_ctx_t, has_embedding) == 1168);
    assert!(core::mem::offset_of!(asmie_ctx_t, turboquant_seed) == 1172);
    assert!(core::mem::offset_of!(asmie_ctx_t, attached_lora) == 1176);
    assert!(core::mem::offset_of!(asmie_ctx_t, deltanet_state) == 1184);
    assert!(core::mem::offset_of!(asmie_ctx_t, deltanet_state_floats) == 1192);
    assert!(core::mem::size_of::<asmie_lora_layer_t>() == 112);
    assert!(core::mem::size_of::<asmie_lora_t>() == 88);
    assert!(core::mem::offset_of!(asmie_lora_t, layers) == 32);
    assert!(core::mem::offset_of!(asmie_lora_t, blob_alloc) == 40);
    assert!(core::mem::offset_of!(asmie_lora_t, blob_bytes) == 48);
    assert!(core::mem::offset_of!(asmie_lora_t, sha256) == 56);
    assert!(core::mem::size_of::<asmie_gen_params_t>() == 96);
    assert!(core::mem::size_of::<asmie_sandbox_cfg_t>() == 24);
};

// ============================================================================
// 4. External C ABI Function Declarations
// ============================================================================

extern "C" {
    // Platform, ISA & Crypto
    pub fn asmie_cpu_detect_isa() -> u64;
    pub fn asmie_cpu_check_isa(requested_isa: u64, missing_out: *mut u64) -> asmie_status_t;
    pub fn asmie_cpu_get_info(out: *mut asmie_cpu_info_t);
    pub fn asmie_isa_name(isa_bit: u64) -> *const c_char;
    pub fn asmie_status_str(status: asmie_status_t) -> *const c_char;
    pub fn asmie_dtype_name(dtype: asmie_dtype_t) -> *const c_char;
    pub fn asmie_format_name(fmt: asmie_format_t) -> *const c_char;
    pub fn asmie_secure_zero(ptr: *mut c_void, n: usize);
    pub fn asmie_ct_memeq(a: *const c_void, b: *const c_void, n: usize) -> bool;
    pub fn asmie_sha256(data: *const c_void, len: usize, out_digest: *mut u8);
    pub fn asmie_hmac_sha256(
        key: *const c_void,
        key_len: usize,
        data: *const c_void,
        data_len: usize,
        out_mac: *mut u8,
    );
    pub fn asmie_io_sha256(
        io: *const asmie_io_t,
        offset: u64,
        len: u64,
        out_digest: *mut u8,
    ) -> asmie_status_t;
    pub fn asmie_sha256_hex(digest: *const u8, out_hex: *mut c_char);
    pub fn asmie_sandbox_lock(
        cfg: *const asmie_sandbox_cfg_t,
        status_out: *mut asmie_sandbox_status_t,
    ) -> asmie_status_t;

    // IO & Model Load / Export
    pub fn asmie_io_from_memory(
        io: *mut asmie_io_t,
        base: *const c_void,
        size: usize,
        flags: u32,
    ) -> asmie_status_t;
    pub fn asmie_load_default_options() -> asmie_load_options_t;
    pub fn asmie_model_load_io(
        model_out: *mut asmie_model_t,
        io: *const asmie_io_t,
        opts: *const asmie_load_options_t,
    ) -> asmie_status_t;
    pub fn asmie_model_load_file(
        model_out: *mut asmie_model_t,
        path: *const c_char,
        opts: *const asmie_load_options_t,
    ) -> asmie_status_t;
    pub fn asmie_native_export_file(
        model: *const asmie_model_t,
        out_path: *const c_char,
        tensor_align: u32,
        flags: u32,
    ) -> asmie_status_t;
    pub fn asmie_model_free(model: *mut asmie_model_t);

    // Tokenizer
    pub fn asmie_tokenize(
        tok: *const asmie_tokenizer_t,
        text: *const c_char,
        text_len: usize,
        out_ids: *mut i32,
        max_ids: usize,
        out_count: *mut usize,
        add_bos: bool,
    ) -> asmie_status_t;
    pub fn asmie_detokenize(
        tok: *const asmie_tokenizer_t,
        token_id: i32,
        out_buf: *mut c_char,
        out_cap: usize,
        out_len: *mut usize,
    ) -> asmie_status_t;

    // Grammar FSM
    pub fn asmie_grammar_init_json(g: *mut asmie_grammar_t) -> asmie_status_t;
    pub fn asmie_grammar_init_enum(
        g: *mut asmie_grammar_t,
        choices: *const *const c_char,
        n_choices: u32,
    ) -> asmie_status_t;
    pub fn asmie_grammar_reset(g: *mut asmie_grammar_t);

    // Context, Evaluation, Embeddings, Profiler & Generation
    pub fn asmie_ctx_default_params() -> asmie_ctx_params_t;
    pub fn asmie_ctx_estimate_memory(
        model: *const asmie_model_t,
        params: *const asmie_ctx_params_t,
        budget_out: *mut asmie_memory_budget_t,
    ) -> asmie_status_t;
    pub fn asmie_ctx_create(
        ctx_out: *mut *mut asmie_ctx_t,
        model: *const asmie_model_t,
        params: *const asmie_ctx_params_t,
    ) -> asmie_status_t;
    pub fn asmie_ctx_destroy(ctx: *mut asmie_ctx_t);
    pub fn asmie_ctx_reset_kv(ctx: *mut asmie_ctx_t);
    pub fn asmie_ctx_zeroize(ctx: *mut asmie_ctx_t);
    pub fn asmie_ctx_get_profile(
        ctx: *const asmie_ctx_t,
        out: *mut asmie_op_profile_t,
    ) -> asmie_status_t;
    pub fn asmie_ctx_reset_profile(ctx: *mut asmie_ctx_t);
    pub fn asmie_ctx_get_embedding(
        ctx: *const asmie_ctx_t,
        out: *mut c_float,
        dim: u32,
        out_dim: *mut u32,
    ) -> asmie_status_t;
    pub fn asmie_eval_token(
        ctx: *mut asmie_ctx_t,
        token_id: i32,
        pos: u32,
        logits_out: *mut *mut c_float,
    ) -> asmie_status_t;
    pub fn asmie_eval_batch(
        ctx: *mut asmie_ctx_t,
        tokens: *const i32,
        n_tokens: u32,
        pos0: u32,
        logits_out: *mut *mut c_float,
    ) -> asmie_status_t;
    pub fn asmie_gen_default_params() -> asmie_gen_params_t;
    pub fn asmie_generate_tokens(
        ctx: *mut asmie_ctx_t,
        prompt_tokens: *const i32,
        n_prompt: u32,
        params: *const asmie_gen_params_t,
        out_tokens: *mut i32,
        n_generated_out: *mut u32,
    ) -> asmie_status_t;
    pub fn asmie_generate_text(
        ctx: *mut asmie_ctx_t,
        prompt: *const c_char,
        prompt_len: usize,
        params: *const asmie_gen_params_t,
    ) -> asmie_status_t;

    // ASMIE-NANO (v0.3.0 zero-float <2 KB SRAM API, 10 frozen functions)
    pub fn asmie_nano_sram_required(hdr: *const asmie_nano_hdr_t) -> u32;
    pub fn asmie_nano_model_init(
        model: *mut asmie_nano_model_t,
        blob: *const u8,
        blob_bytes: u32,
    ) -> c_int;
    pub fn asmie_nano_ctx_init(
        ctx: *mut asmie_nano_ctx_t,
        model: *const asmie_nano_model_t,
        sram: *mut u8,
        sram_bytes: u32,
    ) -> c_int;
    pub fn asmie_nano_ctx_reset(ctx: *mut asmie_nano_ctx_t);
    pub fn asmie_nano_ctx_zeroize(ctx: *mut asmie_nano_ctx_t);
    pub fn asmie_nano_forward(
        ctx: *mut asmie_nano_ctx_t,
        token_id: u16,
        logits_out: *mut i32,
    ) -> c_int;
    pub fn asmie_nano_argmax(logits: *const i32, vocab: u16) -> u16;
    pub fn asmie_nano_sample(
        logits: *const i32,
        vocab: u16,
        top_k: u16,
        rng_state: *mut u32,
    ) -> u16;
    pub fn asmie_nano_build_demo_blob(
        out_buf: *mut u8,
        out_cap: u32,
        cfg: *const asmie_nano_hdr_t,
        seed: u32,
    ) -> u32;
    pub fn asmie_nano_backend_name() -> *const c_char;

    // ASMIE v0.4.0 Frontier Primitives (`asmie_frontier.h`, 22 functions)
    pub fn asmie_fwht_f32(x: *mut c_float, n: u32, seed: u64) -> asmie_status_t;
    pub fn asmie_turboquant_packed_bytes(d: u32) -> u32;
    pub fn asmie_turboquant_pack_3bit(
        dst: *mut u8,
        src_rotated: *const c_float,
        d: u32,
    ) -> asmie_status_t;
    pub fn asmie_turboquant_dot_3bit(
        q_rotated: *const c_float,
        k_packed: *const u8,
        d: u32,
    ) -> c_float;
    pub fn asmie_turboquant_unpack_3bit(
        dst_rotated: *mut c_float,
        src_packed: *const u8,
        d: u32,
    ) -> asmie_status_t;
    pub fn asmie_quantize_row_mxfp4(dst_mxfp4: *mut c_void, src: *const c_float, n: usize);
    pub fn asmie_dequantize_row_mxfp4(dst: *mut c_float, src_mxfp4: *const c_void, n: usize);
    pub fn asmie_vec_dot_mxfp4_f32(
        w_mxfp4: *const c_void,
        x: *const c_float,
        k: usize,
    ) -> c_float;
    pub fn asmie_gemv_mxfp4_f32(
        y: *mut c_float,
        w_mxfp4: *const c_void,
        x: *const c_float,
        m: usize,
        k: usize,
    );
    pub fn asmie_deltanet_step_f32(
        out: *mut c_float,
        state: *mut c_float,
        q: *const c_float,
        k: *const c_float,
        v: *const c_float,
        gate: *const c_float,
        alpha: c_float,
        beta: c_float,
        d_k: u32,
        d_v: u32,
    ) -> asmie_status_t;
    pub fn asmie_lora_init(
        lora: *mut asmie_lora_t,
        n_layers: u32,
        rank: u32,
        alpha: c_float,
        hidden_size: u32,
        kv_dim: u32,
        ffn_dim: u32,
        layers: *mut asmie_lora_layer_t,
    ) -> asmie_status_t;
    pub fn asmie_lora_export_file(
        lora: *const asmie_lora_t,
        path: *const c_char,
        flags: u32,
    ) -> asmie_status_t;
    pub fn asmie_lora_load_file(
        lora: *mut asmie_lora_t,
        path: *const c_char,
        expected_sha256: *const u8,
    ) -> asmie_status_t;
    pub fn asmie_lora_free(lora: *mut asmie_lora_t);
    pub fn asmie_ctx_attach_lora(
        ctx: *mut asmie_ctx_t,
        lora: *const asmie_lora_t,
    ) -> asmie_status_t;
    pub fn asmie_ctx_detach_lora(ctx: *mut asmie_ctx_t);
    pub fn asmie_ctx_prefix_size(ctx: *const asmie_ctx_t) -> usize;
    pub fn asmie_ctx_prefix_save(
        ctx: *const asmie_ctx_t,
        buf: *mut u8,
        cap: usize,
        out_bytes: *mut usize,
    ) -> asmie_status_t;
    pub fn asmie_ctx_prefix_restore(
        ctx: *mut asmie_ctx_t,
        buf: *const u8,
        len: usize,
    ) -> asmie_status_t;
    pub fn asmie_generate_speculative_ngram(
        ctx: *mut asmie_ctx_t,
        prompt: *const i32,
        n_prompt: usize,
        max_new_tokens: u32,
        ngram_len: u32,
        draft_k: u32,
        scfg: *const asmie_sampler_config_t,
        cb: asmie_token_cb,
        user_ctx: *mut c_void,
        stats: *mut asmie_spec_stats_t,
    ) -> asmie_status_t;
    pub fn asmie_eval_embedding(
        ctx: *mut asmie_ctx_t,
        emb_vec: *const c_float,
        dim: u32,
        pos: u32,
        logits_out: *mut c_float,
    ) -> asmie_status_t;
    pub fn asmie_frontier_backend_name() -> *const c_char;

    // ASMIE v0.4.0 Multimodal Edge Preprocessing (`asmie_multimodal.h`, 5 functions)
    pub fn asmie_audio_mel_frames(n_samples: usize, cfg: *const asmie_mel_config_t) -> u32;
    pub fn asmie_audio_mel_spectrogram(
        out_mel: *mut c_float,
        out_floats: usize,
        pcm_f32: *const c_float,
        n_samples: usize,
        cfg: *const asmie_mel_config_t,
        out_frames: *mut u32,
    ) -> asmie_status_t;
    pub fn asmie_audio_mel_spectrogram_pcm16(
        out_mel: *mut c_float,
        out_floats: usize,
        pcm16: *const i16,
        n_samples: usize,
        cfg: *const asmie_mel_config_t,
        out_frames: *mut u32,
    ) -> asmie_status_t;
    pub fn asmie_vision_patch_embed(
        out_patches: *mut c_float,
        out_floats: usize,
        rgb888: *const u8,
        src_w: u32,
        src_h: u32,
        cfg: *const asmie_vision_config_t,
        proj_w: *const c_float,
        proj_b: *const c_float,
        out_n_patches: *mut u32,
    ) -> asmie_status_t;
    pub fn asmie_linear_project_f32(
        out: *mut c_float,
        input: *const c_float,
        weight: *const c_float,
        bias: *const c_float,
        n_tokens: u32,
        in_dim: u32,
        out_dim: u32,
    ) -> asmie_status_t;

    // ASMIE v0.5.0 Acceleration ABI (`asmie_accel.h`, 43 functions)
    pub fn asmie_tok_index_estimate_bytes(tok: *const asmie_tokenizer_t) -> usize;
    pub fn asmie_tok_index_init_static(
        out_idx: *mut *mut asmie_tok_index_t,
        tok: *const asmie_tokenizer_t,
        buf: *mut c_void,
        buf_bytes: usize,
    ) -> asmie_status_t;
    pub fn asmie_tok_index_create(
        out_idx: *mut *mut asmie_tok_index_t,
        tok: *const asmie_tokenizer_t,
    ) -> asmie_status_t;
    pub fn asmie_tok_index_destroy(idx: *mut asmie_tok_index_t);
    pub fn asmie_tokenize_indexed(
        idx: *const asmie_tok_index_t,
        text: *const c_char,
        text_len: usize,
        out_ids: *mut i32,
        max_ids: usize,
        out_count: *mut usize,
        add_bos: bool,
    ) -> asmie_status_t;
    pub fn asmie_detokenize_batch(
        idx: *const asmie_tok_index_t,
        token_ids: *const i32,
        n_tokens: usize,
        out_buf: *mut c_char,
        out_cap: usize,
        out_len: *mut usize,
    ) -> asmie_status_t;
    pub fn asmie_ctx_set_tok_index(
        ctx: *mut asmie_ctx_t,
        idx: *const asmie_tok_index_t,
    ) -> asmie_status_t;

    pub fn asmie_grammar_cache_estimate_bytes(
        tok: *const asmie_tokenizer_t,
        mode: asmie_grammar_mode_t,
    ) -> usize;
    pub fn asmie_grammar_cache_init_static(
        out_cache: *mut *mut asmie_grammar_cache_t,
        tok: *const asmie_tokenizer_t,
        mode: asmie_grammar_mode_t,
        enum_choices: *const *const c_char,
        n_choices: u32,
        buf: *mut c_void,
        buf_bytes: usize,
    ) -> asmie_status_t;
    pub fn asmie_grammar_cache_create(
        out_cache: *mut *mut asmie_grammar_cache_t,
        tok: *const asmie_tokenizer_t,
        mode: asmie_grammar_mode_t,
        enum_choices: *const *const c_char,
        n_choices: u32,
    ) -> asmie_status_t;
    pub fn asmie_grammar_cache_create_spec(
        out_cache: *mut *mut asmie_grammar_cache_t,
        tok: *const asmie_tokenizer_t,
        kind: asmie_grammar_v5_kind_t,
        spec_text: *const c_char,
        spec_len: usize,
    ) -> asmie_status_t;
    pub fn asmie_grammar_cache_destroy(cache: *mut asmie_grammar_cache_t);
    pub fn asmie_grammar_cache_save_file(
        cache: *const asmie_grammar_cache_t,
        path: *const c_char,
    ) -> asmie_status_t;
    pub fn asmie_grammar_cache_load_file(
        out_cache: *mut *mut asmie_grammar_cache_t,
        tok: *const asmie_tokenizer_t,
        path: *const c_char,
    ) -> asmie_status_t;
    pub fn asmie_grammar_filter_logits_fast(
        g: *const asmie_grammar_t,
        cache: *const asmie_grammar_cache_t,
        logits: *mut c_float,
        vocab_size: u32,
    ) -> asmie_status_t;
    pub fn asmie_grammar_ff_tokens(
        g: *const asmie_grammar_t,
        cache: *const asmie_grammar_cache_t,
        out_tokens: *mut i32,
        max_tokens: u32,
        out_count: *mut u32,
    ) -> asmie_status_t;
    pub fn asmie_ctx_set_grammar_cache(
        ctx: *mut asmie_ctx_t,
        cache: *const asmie_grammar_cache_t,
    ) -> asmie_status_t;

    pub fn asmie_radix_cfg_default() -> asmie_radix_cfg_t;
    pub fn asmie_radix_cache_create(
        out_cache: *mut *mut asmie_radix_cache_t,
        cfg: *const asmie_radix_cfg_t,
    ) -> asmie_status_t;
    pub fn asmie_radix_cache_destroy(cache: *mut asmie_radix_cache_t);
    pub fn asmie_radix_cache_clear(cache: *mut asmie_radix_cache_t);
    pub fn asmie_radix_cache_insert(
        cache: *mut asmie_radix_cache_t,
        ctx: *const asmie_ctx_t,
        tokens: *const i32,
        n_tokens: usize,
    ) -> asmie_status_t;
    pub fn asmie_radix_cache_longest_match(
        cache: *const asmie_radix_cache_t,
        tokens: *const i32,
        n_tokens: usize,
        match_id_out: *mut u64,
    ) -> usize;
    pub fn asmie_radix_cache_restore(
        cache: *mut asmie_radix_cache_t,
        ctx: *mut asmie_ctx_t,
        tokens: *const i32,
        n_tokens: usize,
        matched_tokens_out: *mut usize,
    ) -> asmie_status_t;
    pub fn asmie_radix_cache_stats(
        cache: *const asmie_radix_cache_t,
        out_stats: *mut asmie_radix_stats_t,
    ) -> asmie_status_t;

    pub fn asmie_spec_tree_cfg_default() -> asmie_spec_tree_cfg_t;
    pub fn asmie_generate_speculative_tree(
        ctx: *mut asmie_ctx_t,
        prompt: *const i32,
        n_prompt: usize,
        max_new_tokens: u32,
        tcfg: *const asmie_spec_tree_cfg_t,
        scfg: *const asmie_sampler_config_t,
        cb: asmie_token_cb,
        user_ctx: *mut c_void,
        stats: *mut asmie_spec_stats_t,
    ) -> asmie_status_t;

    pub fn asmie_adaptive_kv_cfg_default() -> asmie_adaptive_kv_cfg_t;
    pub fn asmie_ctx_set_adaptive_kv(
        ctx: *mut asmie_ctx_t,
        cfg: *const asmie_adaptive_kv_cfg_t,
    ) -> asmie_status_t;
    pub fn asmie_turboquant_packed_bytes_nbits(d: u32, bits: u32, flags: u32) -> u32;
    pub fn asmie_turboquant_pack_nbits(
        dst: *mut u8,
        src_rotated: *const c_float,
        d: u32,
        bits: u32,
        flags: u32,
    ) -> asmie_status_t;
    pub fn asmie_turboquant_dot_nbits(
        out: *mut c_float,
        q_rotated: *const c_float,
        k_packed: *const u8,
        d: u32,
        bits: u32,
        flags: u32,
    ) -> asmie_status_t;
    pub fn asmie_turboquant_unpack_nbits(
        dst_rotated: *mut c_float,
        src_packed: *const u8,
        d: u32,
        bits: u32,
        flags: u32,
    ) -> asmie_status_t;

    pub fn asmie_sampler_ext_default() -> asmie_sampler_ext_t;
    pub fn asmie_sampler_apply_ext(
        logits: *mut c_float,
        vocab_size: u32,
        recent_tokens: *const i32,
        recent_count: u32,
        ext: *mut asmie_sampler_ext_t,
        rng_state: *mut u64,
    ) -> asmie_status_t;
    pub fn asmie_ctx_set_sampler_ext(
        ctx: *mut asmie_ctx_t,
        ext: *const asmie_sampler_ext_t,
    ) -> asmie_status_t;

    pub fn asmie_repack_bytes_required(
        src_dtype: asmie_dtype_t,
        m: usize,
        k: usize,
        layout: asmie_repack_layout_t,
    ) -> usize;
    pub fn asmie_repack_weights(
        dst: *mut c_void,
        dst_bytes: usize,
        src: *const c_void,
        src_dtype: asmie_dtype_t,
        m: usize,
        k: usize,
        layout: asmie_repack_layout_t,
    ) -> asmie_status_t;
    pub fn asmie_gemv_repacked(
        y: *mut c_float,
        w_repacked: *const c_void,
        x_quant: *const c_void,
        m: usize,
        k: usize,
        layout: asmie_repack_layout_t,
    ) -> asmie_status_t;
    pub fn asmie_gemm_tiled_mxfp4_f32(
        c: *mut c_float,
        a: *const c_void,
        b_mxfp4: *const c_void,
        p: *const asmie_gemm_params_t,
    ) -> asmie_status_t;
    pub fn asmie_gemm_tiled_q4_k_q8_k(
        c: *mut c_float,
        a_q8k: *const c_void,
        b_q4k: *const c_void,
        p: *const asmie_gemm_params_t,
    ) -> asmie_status_t;
    pub fn asmie_flash_attn_v2_f32(
        out: *mut c_float,
        q: *const c_float,
        base: *const asmie_attn_params_t,
        v2: *const asmie_fa2_params_t,
    ) -> asmie_status_t;
    pub fn asmie_accel_backend_name() -> *const c_char;
}
