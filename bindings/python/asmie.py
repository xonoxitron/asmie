#!/usr/bin/env python3
"""
ASMIE (Assembly Inference Engine) v0.5.0 - Zero-Dependency Python 3 ctypes Binding.

Requires ZERO pip packages (100% Python 3 standard library). Loads `libasmie.so`
(Linux/BSD), `libasmie.dylib` (macOS), or `libasmie.dll` / `asmie.dll` (Windows).

Quickstart:
    import asmie

    print(asmie.cpu_info())
    with asmie.AsmieModel("model.gguf") as model:
        with asmie.AsmieContext(model, threads=4) as ctx:
            text = ctx.generate("Hello ASMIE", max_tokens=64, temperature=0.0)
            print(text)
"""

from __future__ import annotations

import ctypes
import ctypes.util
import dataclasses
import os
import platform
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

__version__ = "0.5.0"
__all__ = [
    "AsmieError",
    "CpuInfo",
    "ModelConfig",
    "MemoryBudget",
    "PerfStats",
    "OpProfileEntry",
    "OpProfile",
    "NanoHeader",
    "SpecStats",
    "MelConfig",
    "VisionConfig",
    "AsmieGrammar",
    "AsmieModel",
    "AsmieContext",
    "AsmieNanoModel",
    "AsmieNanoContext",
    "AsmieLora",
    "RadixStats",
    "SamplerExt",
    "AdaptiveKvConfig",
    "SpecTreeConfig",
    "AsmieTokIndex",
    "AsmieGrammarCache",
    "AsmieRadixCache",
    "load_library",
    "cpu_info",
    "detect_isa",
    "check_isa",
    "isa_names",
    "dtype_name",
    "format_name",
    "sha256",
    "sha256_hex",
    "hmac_sha256",
    "ct_memeq",
    "secure_zero",
    "sandbox_lock",
    "nano_backend_name",
    "nano_sram_required",
    "nano_build_demo_blob",
    "nano_argmax",
    "nano_sample",
    "frontier_backend_name",
    "fwht",
    "turboquant_packed_bytes",
    "turboquant_pack_3bit",
    "turboquant_dot_3bit",
    "turboquant_unpack_3bit",
    "quantize_row_mxfp4",
    "dequantize_row_mxfp4",
    "vec_dot_mxfp4_f32",
    "gemv_mxfp4_f32",
    "deltanet_step",
    "audio_mel_frames",
    "audio_mel_spectrogram",
    "audio_mel_spectrogram_pcm16",
    "vision_patch_embed",
    "linear_project",
    "accel_backend_name",
    "turboquant_packed_bytes_nbits",
    "turboquant_pack_nbits",
    "turboquant_dot_nbits",
    "turboquant_unpack_nbits",
    "repack_bytes_required",
    "repack_weights",
    "gemv_repacked",
    "sampler_apply_ext",
    "generate",
    # Status codes
    "OK",
    "ERR_INVALID_ARG",
    "ERR_OOM",
    "ERR_IO",
    "ERR_FORMAT",
    "ERR_UNSUPPORTED",
    "ERR_CORRUPT",
    "ERR_ALIGN",
    "ERR_BOUNDS",
    "ERR_NOT_FOUND",
    "ERR_STATE",
    "ERR_OVERFLOW",
    "ERR_INTERNAL",
    # Enums / Constants
    "FMT_AUTO",
    "FMT_ASMIE",
    "FMT_GGUF",
    "FMT_SAFETENSORS",
    "FMT_ONNX",
    "FMT_LLAMA2C",
    "DTYPE_F32",
    "DTYPE_F16",
    "DTYPE_BF16",
    "DTYPE_Q8_0",
    "DTYPE_Q4_0",
    "DTYPE_Q4_1",
    "DTYPE_Q4_K",
    "DTYPE_Q6_K",
    "DTYPE_Q8_K",
    "DTYPE_TQ1_58",
    "DTYPE_TQ1_58_TILE",
    "DTYPE_TQ1_0",
    "DTYPE_TQ2_0",
    "DTYPE_I8",
    "DTYPE_MXFP4",
    "SPEC_NONE",
    "SPEC_NGRAM",
    "SPEC_LAYERSKIP",
    "SPEC_DRAFT_MODEL",
    "FILE_FLAG_XIP_READY",
    "FILE_FLAG_LUT_PACKED",
    "FILE_FLAG_HAS_VOCAB",
    "FILE_FLAG_HAS_CRC32",
    "FILE_FLAG_HAS_SHA256",
    "CTX_FLAG_ZEROIZE_ON_FREE",
    "CTX_FLAG_PROFILE",
    "CTX_FLAG_TURBOQUANT_KV",
    "CTX_FLAG_ADAPTIVE_TURBOQUANT",
    "CTX_FLAG_REPACK_WEIGHTS",
    "CTX_FLAG_FAST_TOKENIZER",
    "CTX_FLAG_FLASH_ATTN_V2",
    "GRAMMAR_V5_JSON",
    "GRAMMAR_V5_ENUM",
    "GRAMMAR_V5_JSON_SCHEMA",
    "GRAMMAR_V5_GBNF",
    "SPEC_TREE_FLAG_USE_SAM",
    "SPEC_TREE_FLAG_USE_LAYERSKIP",
    "SPEC_TREE_FLAG_USE_TREE",
    "ADAPTIVE_KV_FLAG_QJL_RESIDUAL",
    "ADAPTIVE_KV_FLAG_H2O_EVICT",
    "SAMPLER_EXT_FLAG_TOP_NSIGMA",
    "SAMPLER_EXT_FLAG_DRY",
    "SAMPLER_EXT_FLAG_XTC",
    "SAMPLER_EXT_FLAG_DYNATEMP",
    "SAMPLER_EXT_FLAG_MIROSTAT_V2",
    "SAMPLER_EXT_FLAG_DOLA",
    "REPACK_AUTO",
    "REPACK_Q4_0_R4",
    "REPACK_Q4_0_R8",
    "REPACK_Q4_K_R4",
    "REPACK_Q8_0_R8",
    "REPACK_Q4_K_R8",
    "ISA_X86_AVX_VNNI",
    "KV_TURBOQUANT",
    "LORA_MAGIC",
    "LORA_FLAG_HAS_SHA256",
    "PREFIX_MAGIC",
    "GRAMMAR_NONE",
    "GRAMMAR_JSON",
    "GRAMMAR_ENUM",
    "GRAMMAR_MAX_DEPTH",
    "SANDBOX_ALLOW_STDOUT",
    "SANDBOX_ALLOW_NET_CLIENT",
    "SANDBOX_ALLOW_NET_SERVER",
    "SANDBOX_ALLOW_FS_READ",
    "SANDBOX_STRICT",
    "SANDBOX_LAYER_NO_NEW_PRIVS",
    "SANDBOX_LAYER_RLIMIT",
    "SANDBOX_LAYER_SECCOMP",
    "SANDBOX_LAYER_LANDLOCK",
    "NANO_MAGIC",
    "NANO_VERSION",
    "NANO_FMT_TQ2",
    "NANO_FMT_Q4",
    "NANO_FLAG_HAS_CRC32",
    "NANO_FLAG_TIE_EMB",
    "NANO_FLAG_XIP_FLASH",
    "NANO_CTX_FLAG_ZEROIZE_ON_RESET",
    "NANO_OK",
    "ISA_PORTABLE",
]

# ============================================================================
# 1. Frozen ABI Constants (Synced with include/asmie/*.h v0.4.0)
# ============================================================================

OK = 0
ERR_INVALID_ARG = -1
ERR_OOM = -2
ERR_IO = -3
ERR_FORMAT = -4
ERR_UNSUPPORTED = -5
ERR_CORRUPT = -6
ERR_ALIGN = -7
ERR_BOUNDS = -8
ERR_NOT_FOUND = -9
ERR_STATE = -10
ERR_OVERFLOW = -11
ERR_INTERNAL = -12

# asmie_format_t
FMT_AUTO = 0
FMT_ASMIE = 1
FMT_GGUF = 2
FMT_SAFETENSORS = 3
FMT_ONNX = 4
FMT_LLAMA2C = 5

# asmie_dtype_t
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_BF16 = 2
DTYPE_Q8_0 = 3
DTYPE_Q4_0 = 4
DTYPE_Q4_1 = 5
DTYPE_Q4_K = 6
DTYPE_Q6_K = 7
DTYPE_Q8_K = 8
DTYPE_TQ1_58 = 9
DTYPE_TQ1_58_TILE = 10
DTYPE_TQ1_0 = 11
DTYPE_TQ2_0 = 12
DTYPE_I8 = 13
DTYPE_I16 = 14
DTYPE_I32 = 15
DTYPE_U8 = 16
DTYPE_MXFP4 = 17
QK_MXFP4 = 32
MXFP4_BLOCK_BYTES = 17

# 2026 Frontier architectures, layer types & KV modes (v0.4.0)
ARCH_QWEN3_NEXT = 12
ARCH_LLAMA4 = 13
ARCH_GEMMA3 = 14
LAYER_GATED_DELTANET = 5
KV_TURBOQUANT = 5
LAYER_FLAG_NOPE = 1 << 0
LAYER_FLAG_QK_NORM = 1 << 1
LAYER_FLAG_ATTN_OUT_GATE = 1 << 2
LAYER_FLAG_SLIDING_WINDOW = 1 << 3

# LoRA (.asml) & Radix Prefix (ASPX) constants (v0.4.0)
LORA_MAGIC = 0x4C4D5341
LORA_VERSION = 1
LORA_FLAG_HAS_SHA256 = 1 << 0
LORA_TARGET_WQ = 1 << 0
LORA_TARGET_WK = 1 << 1
LORA_TARGET_WV = 1 << 2
LORA_TARGET_WO = 1 << 3
LORA_TARGET_WGATE = 1 << 4
LORA_TARGET_WUP = 1 << 5
LORA_TARGET_WDOWN = 1 << 6
PREFIX_MAGIC = 0x58505341
PREFIX_VERSION = 1

# asmie_spec_mode_t
SPEC_NONE = 0
SPEC_NGRAM = 1
SPEC_LAYERSKIP = 2
SPEC_DRAFT_MODEL = 3

# asmie_grammar_mode_t
GRAMMAR_NONE = 0
GRAMMAR_JSON = 1
GRAMMAR_ENUM = 2
GRAMMAR_MAX_DEPTH = 32

# asmie_ctx_params_t.flags
CTX_FLAG_ZEROIZE_ON_FREE = 1 << 0
CTX_FLAG_PROFILE = 1 << 1
CTX_FLAG_TURBOQUANT_KV = 1 << 2
CTX_FLAG_ADAPTIVE_TURBOQUANT = 1 << 3
CTX_FLAG_REPACK_WEIGHTS = 1 << 4
CTX_FLAG_FAST_TOKENIZER = 1 << 5
CTX_FLAG_FLASH_ATTN_V2 = 1 << 6

# v0.5.0 Acceleration ABI constants (include/asmie/asmie_accel.h)
GRAMMAR_V5_JSON = 1
GRAMMAR_V5_ENUM = 2
GRAMMAR_V5_JSON_SCHEMA = 3
GRAMMAR_V5_GBNF = 4

SPEC_TREE_FLAG_USE_SAM = 1 << 0
SPEC_TREE_FLAG_USE_LAYERSKIP = 1 << 1
SPEC_TREE_FLAG_USE_TREE = 1 << 2

ADAPTIVE_KV_FLAG_QJL_RESIDUAL = 1 << 0
ADAPTIVE_KV_FLAG_H2O_EVICT = 1 << 1

SAMPLER_EXT_FLAG_TOP_NSIGMA = 1 << 0
SAMPLER_EXT_FLAG_DRY = 1 << 1
SAMPLER_EXT_FLAG_XTC = 1 << 2
SAMPLER_EXT_FLAG_DYNATEMP = 1 << 3
SAMPLER_EXT_FLAG_MIROSTAT_V2 = 1 << 4
SAMPLER_EXT_FLAG_DOLA = 1 << 5

REPACK_AUTO = 0
REPACK_Q4_0_R4 = 1
REPACK_Q4_0_R8 = 2
REPACK_Q4_K_R4 = 3
REPACK_Q8_0_R8 = 4
REPACK_Q4_K_R8 = 5

# asmie_io_flags
IO_FLAG_READONLY = 1 << 0
IO_FLAG_XIP = 1 << 1

# asmie_file_flags
FILE_FLAG_XIP_READY = 1 << 0
FILE_FLAG_LUT_PACKED = 1 << 1
FILE_FLAG_HAS_VOCAB = 1 << 2
FILE_FLAG_HAS_CRC32 = 1 << 3
FILE_FLAG_HAS_SHA256 = 1 << 4

# asmie_sandbox_cfg_t.flags & asmie_sandbox_status_t.active_layers
SANDBOX_ALLOW_STDOUT = 1 << 0
SANDBOX_ALLOW_NET_CLIENT = 1 << 1
SANDBOX_ALLOW_NET_SERVER = 1 << 2
SANDBOX_ALLOW_FS_READ = 1 << 3
SANDBOX_STRICT = 1 << 4

SANDBOX_LAYER_NO_NEW_PRIVS = 1 << 0
SANDBOX_LAYER_RLIMIT = 1 << 1
SANDBOX_LAYER_SECCOMP = 1 << 2
SANDBOX_LAYER_LANDLOCK = 1 << 3

# ASMIE-NANO constants (include/asmie/asmie_nano.h v0.3.0)
NANO_MAGIC = 0x4E4D5341  # "ASMN" little-endian
NANO_VERSION = 1
NANO_FMT_TQ2 = 1
NANO_FMT_Q4 = 2
NANO_FLAG_HAS_CRC32 = 1 << 0
NANO_FLAG_TIE_EMB = 1 << 1
NANO_FLAG_XIP_FLASH = 1 << 2
NANO_CTX_FLAG_ZEROIZE_ON_RESET = 1 << 0
NANO_OK = 0
NANO_ERR_INVALID_ARG = -1
NANO_ERR_OOM = -2
NANO_ERR_FORMAT = -4
NANO_ERR_UNSUPPORTED = -5
NANO_ERR_CORRUPT = -6
NANO_ERR_BOUNDS = -8
NANO_ERR_OVERFLOW = -11

# ISA bitmask flags (include/asmie/asmie_platform.h)
ISA_NONE = 0
ISA_PORTABLE = 1 << 0
ISA_X86_SSE2 = 1 << 1
ISA_X86_SSSE3 = 1 << 2
ISA_X86_SSE4_1 = 1 << 3
ISA_X86_AVX = 1 << 4
ISA_X86_F16C = 1 << 5
ISA_X86_FMA = 1 << 6
ISA_X86_AVX2 = 1 << 7
ISA_X86_AVX512F = 1 << 8
ISA_X86_AVX512BW = 1 << 9
ISA_X86_AVX512VL = 1 << 10
ISA_X86_AVX512_VNNI = 1 << 11
ISA_X86_AVX512_BF16 = 1 << 12
ISA_X86_AVX512_FP16 = 1 << 13
ISA_X86_AMX_INT8 = 1 << 14
ISA_X86_AVX_VNNI = 1 << 15
ISA_ARM64_NEON = 1 << 16
ISA_ARM64_FP16 = 1 << 17
ISA_ARM64_DOTPROD = 1 << 18
ISA_ARM64_I8MM = 1 << 19
ISA_ARM64_BF16 = 1 << 20
ISA_ARM64_SVE = 1 << 21
ISA_ARM64_SVE2 = 1 << 22
ISA_ARM64_SME = 1 << 23
ISA_ARM_THUMB = 1 << 24
ISA_ARM_DSP = 1 << 25
ISA_ARM_VFP_F32 = 1 << 26
ISA_ARM_MVE = 1 << 27
ISA_ARM_NEON32 = 1 << 28
ISA_RV_GC = 1 << 30
ISA_RV_RVV_1_0 = 1 << 31
ISA_RV_ZFH = 1 << 32
ISA_RV_ZVFH = 1 << 33
ISA_RV_ZBB = 1 << 34
ISA_WASM_SIMD128 = 1 << 36
ISA_WASM_RELAXED = 1 << 37

_DTYPE_BY_NAME = {
    "f32": DTYPE_F32,
    "f16": DTYPE_F16,
    "bf16": DTYPE_BF16,
    "q8_0": DTYPE_Q8_0,
    "q4_0": DTYPE_Q4_0,
    "q4_1": DTYPE_Q4_1,
    "q4_k": DTYPE_Q4_K,
    "q6_k": DTYPE_Q6_K,
    "tq1_58": DTYPE_TQ1_58,
    "i8": DTYPE_I8,
    "mxfp4": DTYPE_MXFP4,
}

_SPEC_BY_NAME = {
    "none": SPEC_NONE,
    "off": SPEC_NONE,
    "ngram": SPEC_NGRAM,
    "layerskip": SPEC_LAYERSKIP,
    "draft": SPEC_DRAFT_MODEL,
}

# ============================================================================
# 2. Exact C Struct Mirrors (ABI-Verified Against include/asmie/*.h v0.4.0)
# ============================================================================

_ASMIE_TOKEN_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
)

_ASMIE_LOGIT_PROC_CB = ctypes.CFUNCTYPE(
    None,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_uint32,
    ctypes.c_void_p,
)


class _CAsmieCpuInfo(ctypes.Structure):
    _fields_ = [
        ("isa_flags", ctypes.c_uint64),
        ("num_cores", ctypes.c_uint32),
        ("l1d_bytes", ctypes.c_uint32),
        ("l2_bytes", ctypes.c_uint32),
        ("l3_bytes", ctypes.c_uint32),
        ("cacheline_bytes", ctypes.c_uint32),
        ("vlen_bytes", ctypes.c_uint32),
        ("arch_name", ctypes.c_char * 32),
    ]


class _CAsmieMemoryBudget(ctypes.Structure):
    _fields_ = [
        ("activation_peak_bytes", ctypes.c_size_t),
        ("kv_cache_bytes", ctypes.c_size_t),
        ("lut_scratch_bytes", ctypes.c_size_t),
        ("stream_buf_bytes", ctypes.c_size_t),
        ("sampler_bytes", ctypes.c_size_t),
        ("total_ram_bytes", ctypes.c_size_t),
    ]


class _CAsmieIo(ctypes.Structure):
    _fields_ = [
        ("ctx", ctypes.c_void_p),
        ("size", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("align_guarantee", ctypes.c_uint32),
        ("read_at", ctypes.c_void_p),
        ("map_ptr", ctypes.c_void_p),
        ("advise", ctypes.c_void_p),
        ("close", ctypes.c_void_p),
    ]


class _CAsmieSandboxCfg(ctypes.Structure):
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("rlimit_cpu_secs", ctypes.c_uint32),
        ("rlimit_as_bytes", ctypes.c_uint64),
        ("readonly_path", ctypes.c_char_p),
    ]


class _CAsmieSandboxStatus(ctypes.Structure):
    _fields_ = [
        ("active_layers", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _CAsmieArena(ctypes.Structure):
    _fields_ = [
        ("base", ctypes.c_void_p),
        ("capacity", ctypes.c_size_t),
        ("offset", ctypes.c_size_t),
        ("high_water", ctypes.c_size_t),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _CAsmieTensor(ctypes.Structure):
    _fields_ = [
        ("dtype", ctypes.c_int),
        ("n_dims", ctypes.c_uint32),
        ("ne", ctypes.c_uint32 * 4),
        ("nb", ctypes.c_size_t * 4),
        ("flags", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
        ("io_offset", ctypes.c_uint64),
        ("io_bytes", ctypes.c_uint64),
    ]


class _CAsmieLoadOptions(ctypes.Structure):
    _fields_ = [
        ("format", ctypes.c_int),
        ("use_mmap", ctypes.c_uint32),
        ("stream_layers", ctypes.c_uint32),
        ("verify_crc", ctypes.c_uint32),
        ("config_json_path", ctypes.c_char_p),
        ("tokenizer_path", ctypes.c_char_p),
        ("meta_buf", ctypes.c_void_p),
        ("meta_buf_bytes", ctypes.c_size_t),
        ("verify_sha256", ctypes.c_uint32),
        ("expected_sha256", ctypes.c_uint8 * 32),
    ]


class _CAsmieModelConfig(ctypes.Structure):
    _fields_ = [
        ("arch", ctypes.c_int),
        ("norm_type", ctypes.c_int),
        ("act_type", ctypes.c_int),
        ("rope_mode", ctypes.c_int),
        ("weight_dtype", ctypes.c_int),
        ("flags", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("intermediate_size", ctypes.c_uint32),
        ("n_layers", ctypes.c_uint32),
        ("n_heads", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("rope_dim", ctypes.c_uint32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("norm_eps", ctypes.c_float),
        ("attn_scale", ctypes.c_float),
        ("attn_logit_softcap", ctypes.c_float),
        ("final_logit_softcap", ctypes.c_float),
        ("sliding_window", ctypes.c_uint32),
        ("kv_lora_rank", ctypes.c_uint32),
        ("q_lora_rank", ctypes.c_uint32),
        ("qk_nope_head_dim", ctypes.c_uint32),
        ("qk_rope_head_dim", ctypes.c_uint32),
        ("v_head_dim", ctypes.c_uint32),
        ("n_experts", ctypes.c_uint32),
        ("n_experts_used", ctypes.c_uint32),
        ("n_shared_experts", ctypes.c_uint32),
        ("expert_ffn_dim", ctypes.c_uint32),
        ("moe_layer_freq", ctypes.c_uint32),
        ("ssm_d_state", ctypes.c_uint32),
        ("ssm_d_conv", ctypes.c_uint32),
        ("ssm_dt_rank", ctypes.c_uint32),
        ("ssm_expand", ctypes.c_uint32),
    ]


class _CAsmieTokenizer(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("vocab_size", ctypes.c_uint32),
        ("bos_id", ctypes.c_int32),
        ("eos_id", ctypes.c_int32),
        ("pad_id", ctypes.c_int32),
        ("unk_id", ctypes.c_int32),
        ("eot_id", ctypes.c_int32),
        ("string_blob", ctypes.c_void_p),
        ("string_blob_bytes", ctypes.c_uint32),
        ("token_offsets", ctypes.c_void_p),
        ("token_lens", ctypes.c_void_p),
        ("token_scores", ctypes.c_void_p),
        ("merges_blob", ctypes.c_void_p),
        ("n_merges", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class _CAsmieModel(ctypes.Structure):
    _fields_ = [
        ("cfg", _CAsmieModelConfig),
        ("io", _CAsmieIo),
        ("tokenizer", _CAsmieTokenizer),
        ("tok_emb", _CAsmieTensor),
        ("pos_emb", _CAsmieTensor),
        ("out_norm_w", _CAsmieTensor),
        ("out_norm_b", _CAsmieTensor),
        ("lm_head", _CAsmieTensor),
        ("layers", ctypes.c_void_p),
        ("meta_arena", _CAsmieArena),
        ("format_id", ctypes.c_uint32),
        ("owns_io", ctypes.c_uint32),
        ("owns_meta", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class _CAsmieGrammar(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("stack", ctypes.c_uint8 * GRAMMAR_MAX_DEPTH),
        ("depth", ctypes.c_uint32),
        ("state", ctypes.c_uint32),
        ("substate", ctypes.c_uint32),
        ("json_flags", ctypes.c_uint32),
        ("enum_choices", ctypes.POINTER(ctypes.c_char_p)),
        ("n_choices", ctypes.c_uint32),
        ("matched_prefix_len", ctypes.c_uint32),
        ("matched_choice_idx", ctypes.c_uint32),
        ("failed", ctypes.c_uint32),
        ("complete", ctypes.c_uint32),
    ]


class _CAsmieSamplerConfig(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("repeat_penalty", ctypes.c_float),
        ("freq_penalty", ctypes.c_float),
        ("presence_penalty", ctypes.c_float),
        ("repeat_last_n", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
        ("logit_proc", ctypes.c_void_p),
        ("logit_proc_ctx", ctypes.c_void_p),
        ("grammar", ctypes.POINTER(_CAsmieGrammar)),
        ("grammar_tok", ctypes.POINTER(_CAsmieTokenizer)),
    ]


class _CAsmieSpecConfig(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("draft_k", ctypes.c_uint32),
        ("ngram_min", ctypes.c_uint32),
        ("ngram_max", ctypes.c_uint32),
        ("draft_exit_layer", ctypes.c_uint32),
        ("draft_model", ctypes.c_void_p),
    ]


class _CAsmieCtxParams(ctypes.Structure):
    _fields_ = [
        ("max_seq_len", ctypes.c_uint32),
        ("max_batch_tokens", ctypes.c_uint32),
        ("n_threads", ctypes.c_uint32),
        ("kv_sink_len", ctypes.c_uint32),
        ("kv_dtype", ctypes.c_int),
        ("isa_force_mask", ctypes.c_uint64),
        ("enable_fused_ops", ctypes.c_uint32),
        ("stream_buf_bytes", ctypes.c_uint32),
        ("spec", _CAsmieSpecConfig),
        ("flags", ctypes.c_uint32),
    ]


class _CAsmieGenParams(ctypes.Structure):
    _fields_ = [
        ("max_new_tokens", ctypes.c_uint32),
        ("stop_token_id", ctypes.c_int32),
        ("sampler", _CAsmieSamplerConfig),
        ("on_token", _ASMIE_TOKEN_CB),
        ("user_ctx", ctypes.c_void_p),
    ]


class _CAsmiePerfStats(ctypes.Structure):
    _fields_ = [
        ("prompt_tokens", ctypes.c_uint64),
        ("eval_tokens", ctypes.c_uint64),
        ("prompt_time_ns", ctypes.c_uint64),
        ("eval_time_ns", ctypes.c_uint64),
        ("bytes_streamed", ctypes.c_uint64),
        ("peak_ram_bytes", ctypes.c_size_t),
        ("spec_drafted", ctypes.c_uint64),
        ("spec_accepted", ctypes.c_uint64),
    ]


class _CAsmieOpProfileEntry(ctypes.Structure):
    _fields_ = [
        ("calls", ctypes.c_uint64),
        ("ns", ctypes.c_uint64),
        ("cycles", ctypes.c_uint64),
    ]


class _CAsmieOpProfile(ctypes.Structure):
    _fields_ = [
        ("norm", _CAsmieOpProfileEntry),
        ("qkv", _CAsmieOpProfileEntry),
        ("rope", _CAsmieOpProfileEntry),
        ("attn", _CAsmieOpProfileEntry),
        ("ffn", _CAsmieOpProfileEntry),
        ("lm_head", _CAsmieOpProfileEntry),
        ("sample", _CAsmieOpProfileEntry),
        ("other", _CAsmieOpProfileEntry),
        ("tokens_profiled", ctypes.c_uint64),
    ]


class _CAsmieKops(ctypes.Structure):
    # Matches asmie_kops_t: backend_name + active_isa + 57 function pointers
    _fields_ = [
        ("backend_name", ctypes.c_char_p),
        ("active_isa", ctypes.c_uint64),
        ("_fn_ptrs", ctypes.c_void_p * 57),
    ]


class _CAsmieKvCache(ctypes.Structure):
    _fields_ = [
        ("kv_dtype", ctypes.c_int),
        ("n_layers", ctypes.c_uint32),
        ("n_kv_heads", ctypes.c_uint32),
        ("head_dim", ctypes.c_uint32),
        ("v_head_dim", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("sink_len", ctypes.c_uint32),
        ("seq_len", ctypes.c_uint32),
        ("ring_head", ctypes.c_uint32),
        ("total_seen", ctypes.c_uint64),
        ("k_data", ctypes.c_void_p),
        ("v_data", ctypes.c_void_p),
        ("k_scales", ctypes.c_void_p),
        ("v_scales", ctypes.c_void_p),
        ("layer_stride_k", ctypes.c_size_t),
        ("layer_stride_v", ctypes.c_size_t),
        ("head_stride_k", ctypes.c_size_t),
        ("head_stride_v", ctypes.c_size_t),
        ("token_stride_k", ctypes.c_size_t),
        ("token_stride_v", ctypes.c_size_t),
        ("page_size", ctypes.c_uint32),
        ("n_pages", ctypes.c_uint32),
        ("page_table", ctypes.c_void_p),
        ("ssm_conv_state", ctypes.c_void_p),
        ("ssm_h_state", ctypes.c_void_p),
        ("ssm_state_bytes", ctypes.c_size_t),
    ]


class _CAsmieSpecState(ctypes.Structure):
    _fields_ = [
        ("cfg", _CAsmieSpecConfig),
        ("history_tokens", ctypes.c_void_p),
        ("history_cap", ctypes.c_uint32),
        ("history_len", ctypes.c_uint32),
        ("total_drafted", ctypes.c_uint64),
        ("total_accepted", ctypes.c_uint64),
        ("total_steps", ctypes.c_uint64),
    ]


class _CAsmieCtx(ctypes.Structure):
    _fields_ = [
        ("model", ctypes.POINTER(_CAsmieModel)),
        ("params", _CAsmieCtxParams),
        ("kops", _CAsmieKops),
        ("workspace", _CAsmieArena),
        ("kv", _CAsmieKvCache),
        ("tp", ctypes.c_void_p),
        ("spec", _CAsmieSpecState),
        ("perf", _CAsmiePerfStats),
        ("logits", ctypes.POINTER(ctypes.c_float)),
        ("rope_cos", ctypes.c_void_p),
        ("rope_sin", ctypes.c_void_p),
        ("stream_staging", ctypes.c_void_p),
        ("stream_staging_bytes", ctypes.c_size_t),
        ("owns_backing_ram", ctypes.c_uint32),
        ("owns_tp", ctypes.c_uint32),
        ("op_profile", _CAsmieOpProfile),
        ("last_embedding", ctypes.POINTER(ctypes.c_float)),
        ("has_embedding", ctypes.c_uint32),
        ("turboquant_seed", ctypes.c_uint32),
        ("attached_lora", ctypes.c_void_p),
        ("deltanet_state", ctypes.POINTER(ctypes.c_float)),
        ("deltanet_state_floats", ctypes.c_uint32),
    ]


class _CAsmieLoraLayer(ctypes.Structure):
    _fields_ = [
        ("wq_a", ctypes.POINTER(ctypes.c_float)),
        ("wq_b", ctypes.POINTER(ctypes.c_float)),
        ("wk_a", ctypes.POINTER(ctypes.c_float)),
        ("wk_b", ctypes.POINTER(ctypes.c_float)),
        ("wv_a", ctypes.POINTER(ctypes.c_float)),
        ("wv_b", ctypes.POINTER(ctypes.c_float)),
        ("wo_a", ctypes.POINTER(ctypes.c_float)),
        ("wo_b", ctypes.POINTER(ctypes.c_float)),
        ("w_gate_a", ctypes.POINTER(ctypes.c_float)),
        ("w_gate_b", ctypes.POINTER(ctypes.c_float)),
        ("w_up_a", ctypes.POINTER(ctypes.c_float)),
        ("w_up_b", ctypes.POINTER(ctypes.c_float)),
        ("w_down_a", ctypes.POINTER(ctypes.c_float)),
        ("w_down_b", ctypes.POINTER(ctypes.c_float)),
    ]


class _CAsmieLora(ctypes.Structure):
    _fields_ = [
        ("n_layers", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("alpha", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("hidden_size", ctypes.c_uint32),
        ("kv_dim", ctypes.c_uint32),
        ("ffn_dim", ctypes.c_uint32),
        ("layers", ctypes.POINTER(_CAsmieLoraLayer)),
        ("blob_alloc", ctypes.c_void_p),
        ("blob_bytes", ctypes.c_size_t),
        ("sha256", ctypes.c_uint8 * 32),
    ]


class _CAsmieSpecStats(ctypes.Structure):
    _fields_ = [
        ("total_drafted", ctypes.c_uint64),
        ("total_accepted", ctypes.c_uint64),
        ("verify_steps", ctypes.c_uint64),
        ("total_generated", ctypes.c_uint64),
        ("elapsed_ns", ctypes.c_uint64),
    ]


class _CAsmieMelConfig(ctypes.Structure):
    _fields_ = [
        ("sample_rate", ctypes.c_uint32),
        ("n_fft", ctypes.c_uint32),
        ("hop_length", ctypes.c_uint32),
        ("n_mels", ctypes.c_uint32),
        ("f_min", ctypes.c_float),
        ("f_max", ctypes.c_float),
    ]


class _CAsmieVisionConfig(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("patch_size", ctypes.c_uint32),
        ("embed_dim", ctypes.c_uint32),
        ("mean", ctypes.c_float * 3),
        ("std", ctypes.c_float * 3),
    ]


class _CAsmieRadixCfg(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("max_entries", ctypes.c_uint32),
        ("max_bytes", ctypes.c_size_t),
        ("min_prefix_len", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class _CAsmieRadixStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("active_entries", ctypes.c_uint32),
        ("used_bytes", ctypes.c_size_t),
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("tokens_saved", ctypes.c_uint64),
    ]


class _CAsmieSpecTreeCfg(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("max_draft_nodes", ctypes.c_uint32),
        ("max_branch_width", ctypes.c_uint32),
        ("min_match_len", ctypes.c_uint32),
        ("draft_exit_layer", ctypes.c_uint32),
    ]


class _CAsmieAdaptiveKvCfg(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("sink_tokens", ctypes.c_uint32),
        ("recent_tokens", ctypes.c_uint32),
        ("heavy_hitter_k", ctypes.c_uint32),
        ("sink_bits", ctypes.c_uint8),
        ("mid_bits", ctypes.c_uint8),
        ("tail_bits", ctypes.c_uint8),
        ("reserved0", ctypes.c_uint8),
        ("h2o_decay", ctypes.c_float),
    ]


class _CAsmieSamplerExt(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("top_nsigma", ctypes.c_float),
        ("dry_multiplier", ctypes.c_float),
        ("dry_base", ctypes.c_float),
        ("dry_allowed_length", ctypes.c_uint32),
        ("dry_penalty_last_n", ctypes.c_uint32),
        ("xtc_probability", ctypes.c_float),
        ("xtc_threshold", ctypes.c_float),
        ("dynatemp_range", ctypes.c_float),
        ("dynatemp_exponent", ctypes.c_float),
        ("mirostat_tau", ctypes.c_float),
        ("mirostat_eta", ctypes.c_float),
        ("mirostat_mu", ctypes.c_float),
        ("dola_early_layer", ctypes.c_uint32),
        ("dola_alpha", ctypes.c_float),
        ("dola_beta", ctypes.c_float),
    ]


class _CAsmieFa2Params(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("n_q_heads", ctypes.c_uint32),
        ("q_stride_floats", ctypes.c_uint32),
        ("tree_nodes", ctypes.c_uint32),
        ("tree_mask", ctypes.c_uint32 * 16),
        ("h2o_scores", ctypes.POINTER(ctypes.c_float)),
        ("h2o_decay", ctypes.c_float),
        ("flags", ctypes.c_uint32),
    ]


class _CAsmieNanoHdr(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("dim", ctypes.c_uint16),
        ("hidden", ctypes.c_uint16),
        ("vocab", ctypes.c_uint16),
        ("ctx_len", ctypes.c_uint16),
        ("n_layers", ctypes.c_uint8),
        ("n_heads", ctypes.c_uint8),
        ("n_kv_heads", ctypes.c_uint8),
        ("weight_fmt", ctypes.c_uint8),
        ("act_shift", ctypes.c_uint8),
        ("rope_base_shift", ctypes.c_uint8),
        ("reserved", ctypes.c_uint16),
        ("data_bytes", ctypes.c_uint32),
        ("crc32", ctypes.c_uint32),
    ]


class _CAsmieNanoModel(ctypes.Structure):
    _fields_ = [
        ("blob", ctypes.POINTER(ctypes.c_uint8)),
        ("blob_bytes", ctypes.c_uint32),
        ("hdr", _CAsmieNanoHdr),
        ("off_tok_emb", ctypes.c_uint32),
        ("off_layers", ctypes.c_uint32),
        ("layer_stride", ctypes.c_uint32),
        ("off_final_norm", ctypes.c_uint32),
        ("off_lm_head", ctypes.c_uint32),
    ]


class _CAsmieNanoCtx(ctypes.Structure):
    _fields_ = [
        ("model", ctypes.POINTER(_CAsmieNanoModel)),
        ("sram", ctypes.POINTER(ctypes.c_uint8)),
        ("sram_bytes", ctypes.c_uint32),
        ("x", ctypes.POINTER(ctypes.c_int8)),
        ("xb", ctypes.POINTER(ctypes.c_int8)),
        ("xb2", ctypes.POINTER(ctypes.c_int8)),
        ("q", ctypes.POINTER(ctypes.c_int8)),
        ("hb", ctypes.POINTER(ctypes.c_int8)),
        ("hb2", ctypes.POINTER(ctypes.c_int8)),
        ("kv_k", ctypes.POINTER(ctypes.c_int8)),
        ("kv_v", ctypes.POINTER(ctypes.c_int8)),
        ("scratch32", ctypes.POINTER(ctypes.c_int32)),
        ("cur_pos", ctypes.c_uint16),
        ("flags", ctypes.c_uint16),
        ("tokens_done", ctypes.c_uint32),
        ("gemv_calls", ctypes.c_uint32),
    ]


# ============================================================================
# 3. Shared Library Discovery & Binding
# ============================================================================

_LIB_CACHE: Optional[ctypes.CDLL] = None


class AsmieError(RuntimeError):
    """Exception raised when an ASMIE C API call returns a non-OK status."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _candidate_lib_names() -> List[str]:
    sysname = platform.system().lower()
    if sysname == "darwin":
        return ["libasmie.dylib"]
    if sysname == "windows":
        return ["libasmie.dll", "asmie.dll"]
    return ["libasmie.so"]


def _bind_functions(lib: ctypes.CDLL) -> ctypes.CDLL:
    # Platform & ISA (v0.1.0 + v0.2.0)
    lib.asmie_cpu_detect_isa.argtypes = []
    lib.asmie_cpu_detect_isa.restype = ctypes.c_uint64

    lib.asmie_cpu_get_info.argtypes = [ctypes.POINTER(_CAsmieCpuInfo)]
    lib.asmie_cpu_get_info.restype = None

    lib.asmie_isa_name.argtypes = [ctypes.c_uint64]
    lib.asmie_isa_name.restype = ctypes.c_char_p

    lib.asmie_status_str.argtypes = [ctypes.c_int]
    lib.asmie_status_str.restype = ctypes.c_char_p

    lib.asmie_dtype_name.argtypes = [ctypes.c_int]
    lib.asmie_dtype_name.restype = ctypes.c_char_p

    lib.asmie_format_name.argtypes = [ctypes.c_int]
    lib.asmie_format_name.restype = ctypes.c_char_p

    if hasattr(lib, "asmie_cpu_check_isa"):
        lib.asmie_cpu_check_isa.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.asmie_cpu_check_isa.restype = ctypes.c_int

    if hasattr(lib, "asmie_kernels_init_checked"):
        lib.asmie_kernels_init_checked.argtypes = [
            ctypes.POINTER(_CAsmieKops),
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.asmie_kernels_init_checked.restype = ctypes.c_int

    # Crypto, Secret Zeroization & Sandboxing (v0.2.0)
    if hasattr(lib, "asmie_secure_zero"):
        lib.asmie_secure_zero.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.asmie_secure_zero.restype = None

    if hasattr(lib, "asmie_ct_memeq"):
        lib.asmie_ct_memeq.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.asmie_ct_memeq.restype = ctypes.c_bool

    if hasattr(lib, "asmie_sha256"):
        lib.asmie_sha256.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.asmie_sha256.restype = None

    if hasattr(lib, "asmie_hmac_sha256"):
        lib.asmie_hmac_sha256.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.asmie_hmac_sha256.restype = None

    if hasattr(lib, "asmie_io_sha256"):
        lib.asmie_io_sha256.argtypes = [
            ctypes.POINTER(_CAsmieIo),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.asmie_io_sha256.restype = ctypes.c_int

    if hasattr(lib, "asmie_sha256_hex"):
        lib.asmie_sha256_hex.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_char_p,
        ]
        lib.asmie_sha256_hex.restype = None

    if hasattr(lib, "asmie_sandbox_lock"):
        lib.asmie_sandbox_lock.argtypes = [
            ctypes.POINTER(_CAsmieSandboxCfg),
            ctypes.POINTER(_CAsmieSandboxStatus),
        ]
        lib.asmie_sandbox_lock.restype = ctypes.c_int

    # Constrained Decoding Grammar (v0.2.0)
    if hasattr(lib, "asmie_grammar_init_json"):
        lib.asmie_grammar_init_json.argtypes = [ctypes.POINTER(_CAsmieGrammar)]
        lib.asmie_grammar_init_json.restype = ctypes.c_int

    if hasattr(lib, "asmie_grammar_init_enum"):
        lib.asmie_grammar_init_enum.argtypes = [
            ctypes.POINTER(_CAsmieGrammar),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_uint32,
        ]
        lib.asmie_grammar_init_enum.restype = ctypes.c_int

    if hasattr(lib, "asmie_grammar_reset"):
        lib.asmie_grammar_reset.argtypes = [ctypes.POINTER(_CAsmieGrammar)]
        lib.asmie_grammar_reset.restype = None

    if hasattr(lib, "asmie_grammar_filter_logits"):
        lib.asmie_grammar_filter_logits.argtypes = [
            ctypes.POINTER(_CAsmieGrammar),
            ctypes.POINTER(_CAsmieTokenizer),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        lib.asmie_grammar_filter_logits.restype = ctypes.c_int

    if hasattr(lib, "asmie_grammar_accept_token"):
        lib.asmie_grammar_accept_token.argtypes = [
            ctypes.POINTER(_CAsmieGrammar),
            ctypes.POINTER(_CAsmieTokenizer),
            ctypes.c_int32,
        ]
        lib.asmie_grammar_accept_token.restype = ctypes.c_int

    # In-memory / XIP IO
    lib.asmie_io_from_memory.argtypes = [
        ctypes.POINTER(_CAsmieIo),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    lib.asmie_io_from_memory.restype = ctypes.c_int

    # Model loading / freeing / export
    lib.asmie_load_default_options.argtypes = []
    lib.asmie_load_default_options.restype = _CAsmieLoadOptions

    lib.asmie_model_load_file.argtypes = [
        ctypes.POINTER(_CAsmieModel),
        ctypes.c_char_p,
        ctypes.POINTER(_CAsmieLoadOptions),
    ]
    lib.asmie_model_load_file.restype = ctypes.c_int

    lib.asmie_model_load_io.argtypes = [
        ctypes.POINTER(_CAsmieModel),
        ctypes.POINTER(_CAsmieIo),
        ctypes.POINTER(_CAsmieLoadOptions),
    ]
    lib.asmie_model_load_io.restype = ctypes.c_int

    lib.asmie_model_free.argtypes = [ctypes.POINTER(_CAsmieModel)]
    lib.asmie_model_free.restype = None

    if hasattr(lib, "asmie_native_export_file"):
        lib.asmie_native_export_file.argtypes = [
            ctypes.POINTER(_CAsmieModel),
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.asmie_native_export_file.restype = ctypes.c_int

    # Tokenizer
    lib.asmie_tokenize.argtypes = [
        ctypes.POINTER(_CAsmieTokenizer),
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_bool,
    ]
    lib.asmie_tokenize.restype = ctypes.c_int

    lib.asmie_detokenize.argtypes = [
        ctypes.POINTER(_CAsmieTokenizer),
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.asmie_detokenize.restype = ctypes.c_int

    # Context, Memory Estimation, Zeroization & Profiler
    lib.asmie_ctx_default_params.argtypes = []
    lib.asmie_ctx_default_params.restype = _CAsmieCtxParams

    lib.asmie_ctx_estimate_memory.argtypes = [
        ctypes.POINTER(_CAsmieModel),
        ctypes.POINTER(_CAsmieCtxParams),
        ctypes.POINTER(_CAsmieMemoryBudget),
    ]
    lib.asmie_ctx_estimate_memory.restype = ctypes.c_int

    lib.asmie_ctx_create.argtypes = [
        ctypes.POINTER(ctypes.POINTER(_CAsmieCtx)),
        ctypes.POINTER(_CAsmieModel),
        ctypes.POINTER(_CAsmieCtxParams),
    ]
    lib.asmie_ctx_create.restype = ctypes.c_int

    lib.asmie_ctx_destroy.argtypes = [ctypes.POINTER(_CAsmieCtx)]
    lib.asmie_ctx_destroy.restype = None

    lib.asmie_ctx_reset_kv.argtypes = [ctypes.POINTER(_CAsmieCtx)]
    lib.asmie_ctx_reset_kv.restype = None

    if hasattr(lib, "asmie_ctx_zeroize"):
        lib.asmie_ctx_zeroize.argtypes = [ctypes.POINTER(_CAsmieCtx)]
        lib.asmie_ctx_zeroize.restype = None

    if hasattr(lib, "asmie_ctx_get_profile"):
        lib.asmie_ctx_get_profile.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(_CAsmieOpProfile),
        ]
        lib.asmie_ctx_get_profile.restype = ctypes.c_int

    if hasattr(lib, "asmie_ctx_reset_profile"):
        lib.asmie_ctx_reset_profile.argtypes = [ctypes.POINTER(_CAsmieCtx)]
        lib.asmie_ctx_reset_profile.restype = None

    if hasattr(lib, "asmie_ctx_get_embedding"):
        lib.asmie_ctx_get_embedding.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.asmie_ctx_get_embedding.restype = ctypes.c_int

    # ASMIE-NANO Pure Fixed-Point Zero-Float Tiny-LLM API (v0.3.0)
    if hasattr(lib, "asmie_nano_sram_required"):
        lib.asmie_nano_sram_required.argtypes = [ctypes.POINTER(_CAsmieNanoHdr)]
        lib.asmie_nano_sram_required.restype = ctypes.c_uint32

    if hasattr(lib, "asmie_nano_model_init"):
        lib.asmie_nano_model_init.argtypes = [
            ctypes.POINTER(_CAsmieNanoModel),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        lib.asmie_nano_model_init.restype = ctypes.c_int

    if hasattr(lib, "asmie_nano_ctx_init"):
        lib.asmie_nano_ctx_init.argtypes = [
            ctypes.POINTER(_CAsmieNanoCtx),
            ctypes.POINTER(_CAsmieNanoModel),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        lib.asmie_nano_ctx_init.restype = ctypes.c_int

    if hasattr(lib, "asmie_nano_ctx_reset"):
        lib.asmie_nano_ctx_reset.argtypes = [ctypes.POINTER(_CAsmieNanoCtx)]
        lib.asmie_nano_ctx_reset.restype = None

    if hasattr(lib, "asmie_nano_ctx_zeroize"):
        lib.asmie_nano_ctx_zeroize.argtypes = [ctypes.POINTER(_CAsmieNanoCtx)]
        lib.asmie_nano_ctx_zeroize.restype = None

    if hasattr(lib, "asmie_nano_forward"):
        lib.asmie_nano_forward.argtypes = [
            ctypes.POINTER(_CAsmieNanoCtx),
            ctypes.c_uint16,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.asmie_nano_forward.restype = ctypes.c_int

    if hasattr(lib, "asmie_nano_argmax"):
        lib.asmie_nano_argmax.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint16,
        ]
        lib.asmie_nano_argmax.restype = ctypes.c_uint16

    if hasattr(lib, "asmie_nano_sample"):
        lib.asmie_nano_sample.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint16,
            ctypes.c_uint16,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.asmie_nano_sample.restype = ctypes.c_uint16

    if hasattr(lib, "asmie_nano_build_demo_blob"):
        lib.asmie_nano_build_demo_blob.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.POINTER(_CAsmieNanoHdr),
            ctypes.c_uint32,
        ]
        lib.asmie_nano_build_demo_blob.restype = ctypes.c_uint32

    if hasattr(lib, "asmie_nano_backend_name"):
        lib.asmie_nano_backend_name.argtypes = []
        lib.asmie_nano_backend_name.restype = ctypes.c_char_p

    # ASMIE v0.4.0 Frontier & Multimodal APIs (27 symbols)
    if hasattr(lib, "asmie_fwht_f32"):
        lib.asmie_fwht_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint64,
        ]
        lib.asmie_fwht_f32.restype = ctypes.c_int

    if hasattr(lib, "asmie_turboquant_packed_bytes"):
        lib.asmie_turboquant_packed_bytes.argtypes = [ctypes.c_uint32]
        lib.asmie_turboquant_packed_bytes.restype = ctypes.c_uint32

    if hasattr(lib, "asmie_turboquant_pack_3bit"):
        lib.asmie_turboquant_pack_3bit.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        lib.asmie_turboquant_pack_3bit.restype = ctypes.c_int

    if hasattr(lib, "asmie_turboquant_dot_3bit"):
        lib.asmie_turboquant_dot_3bit.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        lib.asmie_turboquant_dot_3bit.restype = ctypes.c_float

    if hasattr(lib, "asmie_turboquant_unpack_3bit"):
        lib.asmie_turboquant_unpack_3bit.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        lib.asmie_turboquant_unpack_3bit.restype = ctypes.c_int

    if hasattr(lib, "asmie_quantize_row_mxfp4"):
        lib.asmie_quantize_row_mxfp4.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.asmie_quantize_row_mxfp4.restype = None

    if hasattr(lib, "asmie_dequantize_row_mxfp4"):
        lib.asmie_dequantize_row_mxfp4.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.asmie_dequantize_row_mxfp4.restype = None

    if hasattr(lib, "asmie_vec_dot_mxfp4_f32"):
        lib.asmie_vec_dot_mxfp4_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.asmie_vec_dot_mxfp4_f32.restype = ctypes.c_float

    if hasattr(lib, "asmie_gemv_mxfp4_f32"):
        lib.asmie_gemv_mxfp4_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.asmie_gemv_mxfp4_f32.restype = None

    if hasattr(lib, "asmie_deltanet_step_f32"):
        lib.asmie_deltanet_step_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.asmie_deltanet_step_f32.restype = ctypes.c_int

    if hasattr(lib, "asmie_lora_init"):
        lib.asmie_lora_init.argtypes = [
            ctypes.POINTER(_CAsmieLora),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CAsmieLoraLayer),
        ]
        lib.asmie_lora_init.restype = ctypes.c_int

    if hasattr(lib, "asmie_lora_export_file"):
        lib.asmie_lora_export_file.argtypes = [
            ctypes.POINTER(_CAsmieLora),
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        lib.asmie_lora_export_file.restype = ctypes.c_int

    if hasattr(lib, "asmie_lora_load_file"):
        lib.asmie_lora_load_file.argtypes = [
            ctypes.POINTER(_CAsmieLora),
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
        ]
        lib.asmie_lora_load_file.restype = ctypes.c_int

    if hasattr(lib, "asmie_lora_free"):
        lib.asmie_lora_free.argtypes = [ctypes.POINTER(_CAsmieLora)]
        lib.asmie_lora_free.restype = None

    if hasattr(lib, "asmie_ctx_attach_lora"):
        lib.asmie_ctx_attach_lora.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(_CAsmieLora),
        ]
        lib.asmie_ctx_attach_lora.restype = ctypes.c_int

    if hasattr(lib, "asmie_ctx_detach_lora"):
        lib.asmie_ctx_detach_lora.argtypes = [ctypes.POINTER(_CAsmieCtx)]
        lib.asmie_ctx_detach_lora.restype = None

    if hasattr(lib, "asmie_ctx_prefix_size"):
        lib.asmie_ctx_prefix_size.argtypes = [ctypes.POINTER(_CAsmieCtx)]
        lib.asmie_ctx_prefix_size.restype = ctypes.c_size_t

    if hasattr(lib, "asmie_ctx_prefix_save"):
        lib.asmie_ctx_prefix_save.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.asmie_ctx_prefix_save.restype = ctypes.c_int

    if hasattr(lib, "asmie_ctx_prefix_restore"):
        lib.asmie_ctx_prefix_restore.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
        ]
        lib.asmie_ctx_prefix_restore.restype = ctypes.c_int

    if hasattr(lib, "asmie_generate_speculative_ngram"):
        lib.asmie_generate_speculative_ngram.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CAsmieSamplerConfig),
            _ASMIE_TOKEN_CB,
            ctypes.c_void_p,
            ctypes.POINTER(_CAsmieSpecStats),
        ]
        lib.asmie_generate_speculative_ngram.restype = ctypes.c_int

    if hasattr(lib, "asmie_eval_embedding"):
        lib.asmie_eval_embedding.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.asmie_eval_embedding.restype = ctypes.c_int

    if hasattr(lib, "asmie_frontier_backend_name"):
        lib.asmie_frontier_backend_name.argtypes = []
        lib.asmie_frontier_backend_name.restype = ctypes.c_char_p

    if hasattr(lib, "asmie_audio_mel_frames"):
        lib.asmie_audio_mel_frames.argtypes = [
            ctypes.c_size_t,
            ctypes.POINTER(_CAsmieMelConfig),
        ]
        lib.asmie_audio_mel_frames.restype = ctypes.c_uint32

    if hasattr(lib, "asmie_audio_mel_spectrogram"):
        lib.asmie_audio_mel_spectrogram.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(_CAsmieMelConfig),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.asmie_audio_mel_spectrogram.restype = ctypes.c_int

    if hasattr(lib, "asmie_audio_mel_spectrogram_pcm16"):
        lib.asmie_audio_mel_spectrogram_pcm16.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int16),
            ctypes.c_size_t,
            ctypes.POINTER(_CAsmieMelConfig),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.asmie_audio_mel_spectrogram_pcm16.restype = ctypes.c_int

    if hasattr(lib, "asmie_vision_patch_embed"):
        lib.asmie_vision_patch_embed.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_CAsmieVisionConfig),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.asmie_vision_patch_embed.restype = ctypes.c_int

    if hasattr(lib, "asmie_linear_project_f32"):
        lib.asmie_linear_project_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.asmie_linear_project_f32.restype = ctypes.c_int

    # ASMIE v0.5.0 Acceleration APIs (43 symbols, lazily bound for v0.4.1 DSO compat)
    if hasattr(lib, "asmie_tok_index_estimate_bytes"):
        lib.asmie_tok_index_estimate_bytes.argtypes = [ctypes.POINTER(_CAsmieTokenizer)]
        lib.asmie_tok_index_estimate_bytes.restype = ctypes.c_size_t
    if hasattr(lib, "asmie_tok_index_init_static"):
        lib.asmie_tok_index_init_static.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_CAsmieTokenizer),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.asmie_tok_index_init_static.restype = ctypes.c_int
    if hasattr(lib, "asmie_tok_index_create"):
        lib.asmie_tok_index_create.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_CAsmieTokenizer),
        ]
        lib.asmie_tok_index_create.restype = ctypes.c_int
    if hasattr(lib, "asmie_tok_index_destroy"):
        lib.asmie_tok_index_destroy.argtypes = [ctypes.c_void_p]
        lib.asmie_tok_index_destroy.restype = None
    if hasattr(lib, "asmie_tokenize_indexed"):
        lib.asmie_tokenize_indexed.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_bool,
        ]
        lib.asmie_tokenize_indexed.restype = ctypes.c_int
    if hasattr(lib, "asmie_detokenize_batch"):
        lib.asmie_detokenize_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.asmie_detokenize_batch.restype = ctypes.c_int
    if hasattr(lib, "asmie_ctx_set_tok_index"):
        lib.asmie_ctx_set_tok_index.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.c_void_p,
        ]
        lib.asmie_ctx_set_tok_index.restype = ctypes.c_int

    if hasattr(lib, "asmie_grammar_cache_estimate_bytes"):
        lib.asmie_grammar_cache_estimate_bytes.argtypes = [
            ctypes.POINTER(_CAsmieTokenizer),
            ctypes.c_int,
        ]
        lib.asmie_grammar_cache_estimate_bytes.restype = ctypes.c_size_t
    if hasattr(lib, "asmie_grammar_cache_init_static"):
        lib.asmie_grammar_cache_init_static.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_CAsmieTokenizer),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        lib.asmie_grammar_cache_init_static.restype = ctypes.c_int
    if hasattr(lib, "asmie_grammar_cache_create"):
        lib.asmie_grammar_cache_create.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_CAsmieTokenizer),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_uint32,
        ]
        lib.asmie_grammar_cache_create.restype = ctypes.c_int
    if hasattr(lib, "asmie_grammar_cache_create_spec"):
        lib.asmie_grammar_cache_create_spec.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_CAsmieTokenizer),
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.asmie_grammar_cache_create_spec.restype = ctypes.c_int
    if hasattr(lib, "asmie_grammar_cache_destroy"):
        lib.asmie_grammar_cache_destroy.argtypes = [ctypes.c_void_p]
        lib.asmie_grammar_cache_destroy.restype = None
    if hasattr(lib, "asmie_grammar_cache_save_file"):
        lib.asmie_grammar_cache_save_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.asmie_grammar_cache_save_file.restype = ctypes.c_int
    if hasattr(lib, "asmie_grammar_cache_load_file"):
        lib.asmie_grammar_cache_load_file.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_CAsmieTokenizer),
            ctypes.c_char_p,
        ]
        lib.asmie_grammar_cache_load_file.restype = ctypes.c_int
    if hasattr(lib, "asmie_grammar_filter_logits_fast"):
        lib.asmie_grammar_filter_logits_fast.argtypes = [
            ctypes.POINTER(_CAsmieGrammar),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        lib.asmie_grammar_filter_logits_fast.restype = ctypes.c_int
    if hasattr(lib, "asmie_grammar_ff_tokens"):
        lib.asmie_grammar_ff_tokens.argtypes = [
            ctypes.POINTER(_CAsmieGrammar),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.asmie_grammar_ff_tokens.restype = ctypes.c_int
    if hasattr(lib, "asmie_ctx_set_grammar_cache"):
        lib.asmie_ctx_set_grammar_cache.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.c_void_p,
        ]
        lib.asmie_ctx_set_grammar_cache.restype = ctypes.c_int

    if hasattr(lib, "asmie_radix_cfg_default"):
        lib.asmie_radix_cfg_default.argtypes = []
        lib.asmie_radix_cfg_default.restype = _CAsmieRadixCfg
    if hasattr(lib, "asmie_radix_cache_create"):
        lib.asmie_radix_cache_create.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(_CAsmieRadixCfg),
        ]
        lib.asmie_radix_cache_create.restype = ctypes.c_int
    if hasattr(lib, "asmie_radix_cache_destroy"):
        lib.asmie_radix_cache_destroy.argtypes = [ctypes.c_void_p]
        lib.asmie_radix_cache_destroy.restype = None
    if hasattr(lib, "asmie_radix_cache_clear"):
        lib.asmie_radix_cache_clear.argtypes = [ctypes.c_void_p]
        lib.asmie_radix_cache_clear.restype = None
    if hasattr(lib, "asmie_radix_cache_insert"):
        lib.asmie_radix_cache_insert.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
        ]
        lib.asmie_radix_cache_insert.restype = ctypes.c_int
    if hasattr(lib, "asmie_radix_cache_longest_match"):
        lib.asmie_radix_cache_longest_match.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.asmie_radix_cache_longest_match.restype = ctypes.c_size_t
    if hasattr(lib, "asmie_radix_cache_restore"):
        lib.asmie_radix_cache_restore.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.asmie_radix_cache_restore.restype = ctypes.c_int
    if hasattr(lib, "asmie_radix_cache_stats"):
        lib.asmie_radix_cache_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_CAsmieRadixStats),
        ]
        lib.asmie_radix_cache_stats.restype = ctypes.c_int

    if hasattr(lib, "asmie_spec_tree_cfg_default"):
        lib.asmie_spec_tree_cfg_default.argtypes = []
        lib.asmie_spec_tree_cfg_default.restype = _CAsmieSpecTreeCfg
    if hasattr(lib, "asmie_generate_speculative_tree"):
        lib.asmie_generate_speculative_tree.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(_CAsmieSpecTreeCfg),
            ctypes.POINTER(_CAsmieSamplerConfig),
            _ASMIE_TOKEN_CB,
            ctypes.c_void_p,
            ctypes.POINTER(_CAsmieSpecStats),
        ]
        lib.asmie_generate_speculative_tree.restype = ctypes.c_int

    if hasattr(lib, "asmie_adaptive_kv_cfg_default"):
        lib.asmie_adaptive_kv_cfg_default.argtypes = []
        lib.asmie_adaptive_kv_cfg_default.restype = _CAsmieAdaptiveKvCfg
    if hasattr(lib, "asmie_ctx_set_adaptive_kv"):
        lib.asmie_ctx_set_adaptive_kv.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(_CAsmieAdaptiveKvCfg),
        ]
        lib.asmie_ctx_set_adaptive_kv.restype = ctypes.c_int
    if hasattr(lib, "asmie_turboquant_packed_bytes_nbits"):
        lib.asmie_turboquant_packed_bytes_nbits.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.asmie_turboquant_packed_bytes_nbits.restype = ctypes.c_uint32
    if hasattr(lib, "asmie_turboquant_pack_nbits"):
        lib.asmie_turboquant_pack_nbits.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.asmie_turboquant_pack_nbits.restype = ctypes.c_int
    if hasattr(lib, "asmie_turboquant_dot_nbits"):
        lib.asmie_turboquant_dot_nbits.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.asmie_turboquant_dot_nbits.restype = ctypes.c_int
    if hasattr(lib, "asmie_turboquant_unpack_nbits"):
        lib.asmie_turboquant_unpack_nbits.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.asmie_turboquant_unpack_nbits.restype = ctypes.c_int

    if hasattr(lib, "asmie_sampler_ext_default"):
        lib.asmie_sampler_ext_default.argtypes = []
        lib.asmie_sampler_ext_default.restype = _CAsmieSamplerExt
    if hasattr(lib, "asmie_sampler_apply_ext"):
        lib.asmie_sampler_apply_ext.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_uint32,
            ctypes.POINTER(_CAsmieSamplerExt),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.asmie_sampler_apply_ext.restype = ctypes.c_int
    if hasattr(lib, "asmie_ctx_set_sampler_ext"):
        lib.asmie_ctx_set_sampler_ext.argtypes = [
            ctypes.POINTER(_CAsmieCtx),
            ctypes.POINTER(_CAsmieSamplerExt),
        ]
        lib.asmie_ctx_set_sampler_ext.restype = ctypes.c_int

    if hasattr(lib, "asmie_repack_bytes_required"):
        lib.asmie_repack_bytes_required.argtypes = [
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.asmie_repack_bytes_required.restype = ctypes.c_size_t
    if hasattr(lib, "asmie_repack_weights"):
        lib.asmie_repack_weights.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.asmie_repack_weights.restype = ctypes.c_int
    if hasattr(lib, "asmie_gemv_repacked"):
        lib.asmie_gemv_repacked.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
        ]
        lib.asmie_gemv_repacked.restype = ctypes.c_int
    if hasattr(lib, "asmie_gemm_tiled_mxfp4_f32"):
        lib.asmie_gemm_tiled_mxfp4_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.asmie_gemm_tiled_mxfp4_f32.restype = ctypes.c_int
    if hasattr(lib, "asmie_gemm_tiled_q4_k_q8_k"):
        lib.asmie_gemm_tiled_q4_k_q8_k.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.asmie_gemm_tiled_q4_k_q8_k.restype = ctypes.c_int
    if hasattr(lib, "asmie_flash_attn_v2_f32"):
        lib.asmie_flash_attn_v2_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.POINTER(_CAsmieFa2Params),
        ]
        lib.asmie_flash_attn_v2_f32.restype = ctypes.c_int
    if hasattr(lib, "asmie_accel_backend_name"):
        lib.asmie_accel_backend_name.argtypes = []
        lib.asmie_accel_backend_name.restype = ctypes.c_char_p

    # Forward & Generation
    lib.asmie_eval_token.argtypes = [
        ctypes.POINTER(_CAsmieCtx),
        ctypes.c_int32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
    ]
    lib.asmie_eval_token.restype = ctypes.c_int

    lib.asmie_eval_batch.argtypes = [
        ctypes.POINTER(_CAsmieCtx),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
    ]
    lib.asmie_eval_batch.restype = ctypes.c_int

    lib.asmie_gen_default_params.argtypes = []
    lib.asmie_gen_default_params.restype = _CAsmieGenParams

    lib.asmie_generate_tokens.argtypes = [
        ctypes.POINTER(_CAsmieCtx),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_uint32,
        ctypes.POINTER(_CAsmieGenParams),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.asmie_generate_tokens.restype = ctypes.c_int

    lib.asmie_generate_text.argtypes = [
        ctypes.POINTER(_CAsmieCtx),
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(_CAsmieGenParams),
    ]
    lib.asmie_generate_text.restype = ctypes.c_int

    return lib


def load_library(lib_path: Optional[Union[str, os.PathLike]] = None) -> ctypes.CDLL:
    """Locate and load the ASMIE shared library (`libasmie.{so,dylib,dll}`)."""
    global _LIB_CACHE
    if _LIB_CACHE is not None and lib_path is None:
        return _LIB_CACHE

    if lib_path is not None:
        explicit = Path(lib_path)
        if not explicit.is_file():
            raise FileNotFoundError(f"Explicit ASMIE shared library not found: {explicit}")
        return _bind_functions(ctypes.CDLL(str(explicit)))

    candidates: List[Path] = []
    env_path = os.environ.get("ASMIE_LIB_PATH")
    if env_path:
        candidates.append(Path(env_path))

    names = _candidate_lib_names()
    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    search_dirs = [
        here,
        Path.cwd(),
        repo_root / "build" / "native",
        repo_root / "build" / "cmake",
        repo_root / "build" / "cmake" / "Release",
        repo_root / "build",
        Path.home() / ".local" / "lib",
        Path("/usr/local/lib"),
        Path("/usr/lib"),
    ]
    for d in search_dirs:
        for n in names:
            candidates.append(d / n)

    tried: List[str] = []
    for cand in candidates:
        tried.append(str(cand))
        if cand.is_file():
            lib = _bind_functions(ctypes.CDLL(str(cand)))
            if lib_path is None:
                _LIB_CACHE = lib
            return lib

    sys_found = ctypes.util.find_library("asmie")
    if sys_found:
        lib = _bind_functions(ctypes.CDLL(sys_found))
        if lib_path is None:
            _LIB_CACHE = lib
        return lib

    raise FileNotFoundError(
        "Could not locate ASMIE shared library (libasmie.so/.dylib/.dll). "
        "Build it with `make shared` (or `make install`), or set ASMIE_LIB_PATH.\n"
        f"Searched: {', '.join(tried[:8])}"
    )


def _check(lib: ctypes.CDLL, status: int, op: str) -> None:
    if status != OK:
        raw = lib.asmie_status_str(status)
        msg = raw.decode("utf-8", errors="replace") if raw else "unknown error"
        raise AsmieError(status, f"{op} failed: {msg} ({status})")


def _parse_sha256_digest(digest: Union[str, bytes, bytearray]) -> bytes:
    if isinstance(digest, str):
        raw = bytes.fromhex(digest.strip())
    else:
        raw = bytes(digest)
    if len(raw) != 32:
        raise ValueError("expected_sha256 must be 32 bytes or a 64-character hex string")
    return raw


# ============================================================================
# 4. Pythonic Data Containers & Global Introspection / Crypto Helpers
# ============================================================================


@dataclasses.dataclass(frozen=True)
class CpuInfo:
    arch_name: str
    isa_flags: int
    isa_features: Tuple[str, ...]
    num_cores: int
    l1d_bytes: int
    l2_bytes: int
    l3_bytes: int
    cacheline_bytes: int
    vlen_bytes: int


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    arch: int
    weight_dtype: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    max_seq_len: int
    n_experts: int
    n_experts_used: int
    kv_lora_rank: int


@dataclasses.dataclass(frozen=True)
class MemoryBudget:
    activation_peak_bytes: int
    kv_cache_bytes: int
    lut_scratch_bytes: int
    stream_buf_bytes: int
    sampler_bytes: int
    total_ram_bytes: int


@dataclasses.dataclass(frozen=True)
class PerfStats:
    prompt_tokens: int
    eval_tokens: int
    prompt_time_ns: int
    eval_time_ns: int
    bytes_streamed: int
    peak_ram_bytes: int
    spec_drafted: int
    spec_accepted: int

    @property
    def eval_tok_per_sec(self) -> float:
        if self.eval_time_ns <= 0:
            return 0.0
        return self.eval_tokens / (self.eval_time_ns * 1e-9)

    @property
    def prompt_tok_per_sec(self) -> float:
        if self.prompt_time_ns <= 0:
            return 0.0
        return self.prompt_tokens / (self.prompt_time_ns * 1e-9)


@dataclasses.dataclass(frozen=True)
class OpProfileEntry:
    calls: int
    ns: int
    cycles: int


@dataclasses.dataclass(frozen=True)
class OpProfile:
    norm: OpProfileEntry
    qkv: OpProfileEntry
    rope: OpProfileEntry
    attn: OpProfileEntry
    ffn: OpProfileEntry
    lm_head: OpProfileEntry
    sample: OpProfileEntry
    other: OpProfileEntry
    tokens_profiled: int


@dataclasses.dataclass(frozen=True)
class NanoHeader:
    magic: int
    version: int
    flags: int
    dim: int
    hidden: int
    vocab: int
    ctx_len: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    weight_fmt: int
    act_shift: int
    rope_base_shift: int
    reserved: int
    data_bytes: int
    crc32: int

    def to_c(self) -> _CAsmieNanoHdr:
        return _CAsmieNanoHdr(
            magic=int(self.magic),
            version=int(self.version),
            flags=int(self.flags),
            dim=int(self.dim),
            hidden=int(self.hidden),
            vocab=int(self.vocab),
            ctx_len=int(self.ctx_len),
            n_layers=int(self.n_layers),
            n_heads=int(self.n_heads),
            n_kv_heads=int(self.n_kv_heads),
            weight_fmt=int(self.weight_fmt),
            act_shift=int(self.act_shift),
            rope_base_shift=int(self.rope_base_shift),
            reserved=int(self.reserved),
            data_bytes=int(self.data_bytes),
            crc32=int(self.crc32),
        )

    @classmethod
    def from_c(cls, raw: _CAsmieNanoHdr) -> "NanoHeader":
        return cls(
            magic=int(raw.magic),
            version=int(raw.version),
            flags=int(raw.flags),
            dim=int(raw.dim),
            hidden=int(raw.hidden),
            vocab=int(raw.vocab),
            ctx_len=int(raw.ctx_len),
            n_layers=int(raw.n_layers),
            n_heads=int(raw.n_heads),
            n_kv_heads=int(raw.n_kv_heads),
            weight_fmt=int(raw.weight_fmt),
            act_shift=int(raw.act_shift),
            rope_base_shift=int(raw.rope_base_shift),
            reserved=int(raw.reserved),
            data_bytes=int(raw.data_bytes),
            crc32=int(raw.crc32),
        )


@dataclasses.dataclass(frozen=True)
class SpecStats:
    total_drafted: int
    total_accepted: int
    verify_steps: int
    total_generated: int
    elapsed_ns: int


@dataclasses.dataclass(frozen=True)
class MelConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 160
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 0.0

    def to_c(self) -> _CAsmieMelConfig:
        return _CAsmieMelConfig(
            sample_rate=int(self.sample_rate),
            n_fft=int(self.n_fft),
            hop_length=int(self.hop_length),
            n_mels=int(self.n_mels),
            f_min=float(self.f_min),
            f_max=float(self.f_max),
        )


@dataclasses.dataclass(frozen=True)
class VisionConfig:
    width: int
    height: int
    patch_size: int
    embed_dim: int
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5)

    def to_c(self) -> _CAsmieVisionConfig:
        return _CAsmieVisionConfig(
            width=int(self.width),
            height=int(self.height),
            patch_size=int(self.patch_size),
            embed_dim=int(self.embed_dim),
            mean=(ctypes.c_float * 3)(*self.mean),
            std=(ctypes.c_float * 3)(*self.std),
        )


def detect_isa(lib: Optional[ctypes.CDLL] = None) -> int:
    c = lib or load_library()
    return int(c.asmie_cpu_detect_isa())


def check_isa(
    requested_isa: int, lib: Optional[ctypes.CDLL] = None
) -> Tuple[bool, int]:
    """Fail-closed ISA validation against host CPU. Returns (supported, missing_mask)."""
    c = lib or load_library()
    missing = ctypes.c_uint64(0)
    st = int(c.asmie_cpu_check_isa(int(requested_isa), ctypes.byref(missing)))
    return (st == OK, int(missing.value))


def isa_names(isa_mask: int, lib: Optional[ctypes.CDLL] = None) -> Tuple[str, ...]:
    c = lib or load_library()
    names: List[str] = []
    for bit in range(64):
        flag = 1 << bit
        if isa_mask & flag:
            raw = c.asmie_isa_name(flag)
            if raw:
                names.append(raw.decode("utf-8", errors="replace"))
    return tuple(names)


def cpu_info(lib: Optional[ctypes.CDLL] = None) -> CpuInfo:
    c = lib or load_library()
    raw = _CAsmieCpuInfo()
    c.asmie_cpu_get_info(ctypes.byref(raw))
    return CpuInfo(
        arch_name=raw.arch_name.decode("utf-8", errors="replace"),
        isa_flags=int(raw.isa_flags),
        isa_features=isa_names(int(raw.isa_flags), c),
        num_cores=int(raw.num_cores),
        l1d_bytes=int(raw.l1d_bytes),
        l2_bytes=int(raw.l2_bytes),
        l3_bytes=int(raw.l3_bytes),
        cacheline_bytes=int(raw.cacheline_bytes),
        vlen_bytes=int(raw.vlen_bytes),
    )


def dtype_name(dtype: int, lib: Optional[ctypes.CDLL] = None) -> str:
    c = lib or load_library()
    raw = c.asmie_dtype_name(int(dtype))
    return raw.decode("utf-8", errors="replace") if raw else "unknown"


def format_name(fmt: int, lib: Optional[ctypes.CDLL] = None) -> str:
    c = lib or load_library()
    raw = c.asmie_format_name(int(fmt))
    return raw.decode("utf-8", errors="replace") if raw else "unknown"


def sha256(data: Union[bytes, bytearray, str], lib: Optional[ctypes.CDLL] = None) -> bytes:
    """Compute FIPS 180-4 SHA-256 via ASMIE's freestanding C99 implementation."""
    c = lib or load_library()
    raw = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    out = (ctypes.c_uint8 * 32)()
    c.asmie_sha256(raw, len(raw), out)
    return bytes(out)


def sha256_hex(data: Union[bytes, bytearray, str], lib: Optional[ctypes.CDLL] = None) -> str:
    """Compute lowercase 64-char SHA-256 hex digest via ASMIE."""
    c = lib or load_library()
    digest = sha256(data, c)
    arr = (ctypes.c_uint8 * 32)(*digest)
    out_hex = ctypes.create_string_buffer(65)
    c.asmie_sha256_hex(arr, out_hex)
    return out_hex.value.decode("ascii")


def hmac_sha256(
    key: Union[bytes, bytearray, str],
    data: Union[bytes, bytearray, str],
    lib: Optional[ctypes.CDLL] = None,
) -> bytes:
    """Compute RFC 2104 HMAC-SHA256 via ASMIE (with secure key wipe)."""
    c = lib or load_library()
    k = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    d = data.encode("utf-8") if isinstance(data, str) else bytes(data)
    out = (ctypes.c_uint8 * 32)()
    c.asmie_hmac_sha256(k, len(k), d, len(d), out)
    return bytes(out)


def ct_memeq(
    a: Union[bytes, bytearray],
    b: Union[bytes, bytearray],
    lib: Optional[ctypes.CDLL] = None,
) -> bool:
    """Constant-time byte comparison via ASMIE."""
    if len(a) != len(b):
        return False
    c = lib or load_library()
    ba = bytes(a)
    bb = bytes(b)
    return bool(c.asmie_ct_memeq(ba, bb, len(ba)))


def secure_zero(buf: Union[bytearray, ctypes.Array], lib: Optional[ctypes.CDLL] = None) -> None:
    """Zeroize a writable bytearray or ctypes buffer using ASMIE's volatile barrier."""
    c = lib or load_library()
    if isinstance(buf, bytearray):
        n = len(buf)
        if n > 0:
            raw = (ctypes.c_uint8 * n).from_buffer(buf)
            c.asmie_secure_zero(ctypes.byref(raw), n)
    else:
        c.asmie_secure_zero(ctypes.byref(buf), ctypes.sizeof(buf))


def sandbox_lock(
    *,
    flags: int = SANDBOX_ALLOW_STDOUT,
    rlimit_cpu_secs: int = 0,
    rlimit_as_bytes: int = 0,
    readonly_path: Optional[Union[str, os.PathLike]] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> int:
    """Apply irreversible Linux process sandbox (NO_NEW_PRIVS + RLIMIT + seccomp + Landlock)."""
    c = lib or load_library()
    cfg = _CAsmieSandboxCfg()
    cfg.flags = int(flags)
    cfg.rlimit_cpu_secs = int(rlimit_cpu_secs)
    cfg.rlimit_as_bytes = int(rlimit_as_bytes)
    ro_bytes = os.fsencode(str(readonly_path)) if readonly_path else None
    if ro_bytes is not None:
        cfg.readonly_path = ro_bytes
    status = _CAsmieSandboxStatus()
    st = c.asmie_sandbox_lock(ctypes.byref(cfg), ctypes.byref(status))
    _check(c, st, "asmie_sandbox_lock")
    return int(status.active_layers)


# ============================================================================
# 5. Constrained Decoding Grammar, Model & Execution Context Classes
# ============================================================================


class AsmieGrammar:
    """Zero-malloc constrained decoding FSM (RFC 8259 JSON or closed-set ENUM)."""

    def __init__(self, lib: Optional[ctypes.CDLL] = None) -> None:
        self._lib = lib or load_library()
        self._grammar = _CAsmieGrammar()
        self._choice_bytes: List[bytes] = []
        self._choice_arr = None

    @classmethod
    def json(cls, lib: Optional[ctypes.CDLL] = None) -> "AsmieGrammar":
        g = cls(lib=lib)
        st = g._lib.asmie_grammar_init_json(ctypes.byref(g._grammar))
        _check(g._lib, st, "asmie_grammar_init_json")
        return g

    @classmethod
    def enum(
        cls, choices: Sequence[str], lib: Optional[ctypes.CDLL] = None
    ) -> "AsmieGrammar":
        if not choices:
            raise ValueError("AsmieGrammar.enum() requires at least 1 choice")
        g = cls(lib=lib)
        g._choice_bytes = [s.encode("utf-8") for s in choices]
        g._choice_arr = (ctypes.c_char_p * len(g._choice_bytes))(*g._choice_bytes)
        st = g._lib.asmie_grammar_init_enum(
            ctypes.byref(g._grammar), g._choice_arr, len(g._choice_bytes)
        )
        _check(g._lib, st, "asmie_grammar_init_enum")
        return g

    def reset(self) -> None:
        self._lib.asmie_grammar_reset(ctypes.byref(self._grammar))

    @property
    def complete(self) -> bool:
        return bool(self._grammar.complete)

    @property
    def failed(self) -> bool:
        return bool(self._grammar.failed)


class AsmieModel:
    """Zero-copy ASMIE model handle supporting GGUF, SafeTensors, ONNX, llama2.c & .asmie."""

    def __init__(
        self,
        path: Optional[Union[str, os.PathLike]] = None,
        *,
        fmt: int = FMT_AUTO,
        use_mmap: bool = True,
        stream_layers: bool = False,
        verify_crc: bool = True,
        verify_sha256: bool = False,
        expected_sha256: Optional[Union[str, bytes, bytearray]] = None,
        config_json_path: Optional[Union[str, os.PathLike]] = None,
        tokenizer_path: Optional[Union[str, os.PathLike]] = None,
        lib_path: Optional[Union[str, os.PathLike]] = None,
        _skip_load: bool = False,
    ) -> None:
        self._lib = load_library(lib_path)
        self._model = _CAsmieModel()
        self._mem_buf = None
        self._closed = True

        if _skip_load:
            return
        if path is None:
            raise ValueError("AsmieModel requires `path` (or use AsmieModel.from_bytes(data))")

        opts = self._lib.asmie_load_default_options()
        opts.format = int(fmt)
        opts.use_mmap = 1 if use_mmap else 0
        opts.stream_layers = 1 if stream_layers else 0
        opts.verify_crc = 1 if verify_crc else 0
        if expected_sha256 is not None:
            digest = _parse_sha256_digest(expected_sha256)
            opts.verify_sha256 = 1
            for i in range(32):
                opts.expected_sha256[i] = digest[i]
        else:
            opts.verify_sha256 = 1 if verify_sha256 else 0

        # Keep byte strings alive across the C call
        cfg_bytes = os.fsencode(str(config_json_path)) if config_json_path else None
        tok_bytes = os.fsencode(str(tokenizer_path)) if tokenizer_path else None
        if cfg_bytes is not None:
            opts.config_json_path = cfg_bytes
        if tok_bytes is not None:
            opts.tokenizer_path = tok_bytes

        path_bytes = os.fsencode(str(path))
        st = self._lib.asmie_model_load_file(
            ctypes.byref(self._model), path_bytes, ctypes.byref(opts)
        )
        _check(self._lib, st, f"asmie_model_load_file({path})")
        self._closed = False

    @classmethod
    def from_bytes(
        cls,
        data: Union[bytes, bytearray, memoryview],
        *,
        fmt: int = FMT_AUTO,
        verify_crc: bool = True,
        verify_sha256: bool = False,
        expected_sha256: Optional[Union[str, bytes, bytearray]] = None,
        lib_path: Optional[Union[str, os.PathLike]] = None,
    ) -> "AsmieModel":
        """Load a model directly from an in-memory buffer (zero-copy XIP style)."""
        raw_bytes = bytes(data)
        if not raw_bytes:
            raise ValueError("from_bytes() requires non-empty model bytes")
        inst = cls(lib_path=lib_path, _skip_load=True)
        buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        io = _CAsmieIo()
        st = inst._lib.asmie_io_from_memory(
            ctypes.byref(io),
            ctypes.cast(buf, ctypes.c_void_p),
            len(raw_bytes),
            IO_FLAG_READONLY | IO_FLAG_XIP,
        )
        _check(inst._lib, st, "asmie_io_from_memory")

        opts = inst._lib.asmie_load_default_options()
        opts.format = int(fmt)
        opts.verify_crc = 1 if verify_crc else 0
        if expected_sha256 is not None:
            digest = _parse_sha256_digest(expected_sha256)
            opts.verify_sha256 = 1
            for i in range(32):
                opts.expected_sha256[i] = digest[i]
        else:
            opts.verify_sha256 = 1 if verify_sha256 else 0
        st = inst._lib.asmie_model_load_io(
            ctypes.byref(inst._model), ctypes.byref(io), ctypes.byref(opts)
        )
        _check(inst._lib, st, "asmie_model_load_io")
        inst._mem_buf = buf  # Pin memory for lifetime of model
        inst._closed = False
        return inst

    def __enter__(self) -> "AsmieModel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            self._lib.asmie_model_free(ctypes.byref(self._model))
            self._mem_buf = None
            self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieModel is closed")

    @property
    def config(self) -> ModelConfig:
        self._ensure_open()
        c = self._model.cfg
        return ModelConfig(
            arch=int(c.arch),
            weight_dtype=dtype_name(int(c.weight_dtype), self._lib),
            vocab_size=int(c.vocab_size),
            hidden_size=int(c.hidden_size),
            intermediate_size=int(c.intermediate_size),
            n_layers=int(c.n_layers),
            n_heads=int(c.n_heads),
            n_kv_heads=int(c.n_kv_heads),
            head_dim=int(c.head_dim),
            max_seq_len=int(c.max_seq_len),
            n_experts=int(c.n_experts),
            n_experts_used=int(c.n_experts_used),
            kv_lora_rank=int(c.kv_lora_rank),
        )

    @property
    def vocab_size(self) -> int:
        self._ensure_open()
        return int(self._model.cfg.vocab_size)

    @property
    def hidden_size(self) -> int:
        self._ensure_open()
        return int(self._model.cfg.hidden_size)

    @property
    def n_layers(self) -> int:
        self._ensure_open()
        return int(self._model.cfg.n_layers)

    @property
    def max_seq_len(self) -> int:
        self._ensure_open()
        return int(self._model.cfg.max_seq_len)

    @property
    def format_name(self) -> str:
        self._ensure_open()
        return format_name(int(self._model.format_id), self._lib)

    @property
    def weight_dtype(self) -> str:
        self._ensure_open()
        return dtype_name(int(self._model.cfg.weight_dtype), self._lib)

    def sha256(self) -> str:
        """Compute lowercase 64-char hex SHA-256 digest of the model IO stream."""
        self._ensure_open()
        out = (ctypes.c_uint8 * 32)()
        st = self._lib.asmie_io_sha256(
            ctypes.byref(self._model.io), 0, int(self._model.io.size), out
        )
        _check(self._lib, st, "asmie_io_sha256")
        out_hex = ctypes.create_string_buffer(65)
        self._lib.asmie_sha256_hex(out, out_hex)
        return out_hex.value.decode("ascii")

    def estimate_memory(
        self,
        *,
        max_seq_len: int = 0,
        max_batch_tokens: int = 1,
        kv_dtype: Union[int, str] = DTYPE_F16,
        kv_sink_len: int = 0,
    ) -> MemoryBudget:
        self._ensure_open()
        params = self._lib.asmie_ctx_default_params()
        params.max_seq_len = int(max_seq_len)
        params.max_batch_tokens = int(max_batch_tokens)
        params.kv_dtype = _resolve_dtype(kv_dtype)
        params.kv_sink_len = int(kv_sink_len)
        budget = _CAsmieMemoryBudget()
        st = self._lib.asmie_ctx_estimate_memory(
            ctypes.byref(self._model), ctypes.byref(params), ctypes.byref(budget)
        )
        _check(self._lib, st, "asmie_ctx_estimate_memory")
        return MemoryBudget(
            activation_peak_bytes=int(budget.activation_peak_bytes),
            kv_cache_bytes=int(budget.kv_cache_bytes),
            lut_scratch_bytes=int(budget.lut_scratch_bytes),
            stream_buf_bytes=int(budget.stream_buf_bytes),
            sampler_bytes=int(budget.sampler_bytes),
            total_ram_bytes=int(budget.total_ram_bytes),
        )

    def tokenize(self, text: str, *, add_bos: bool = True) -> List[int]:
        self._ensure_open()
        raw = text.encode("utf-8")
        cap = max(len(raw) + 16, 64)
        for _ in range(4):
            buf = (ctypes.c_int32 * cap)()
            out_count = ctypes.c_size_t(0)
            st = self._lib.asmie_tokenize(
                ctypes.byref(self._model.tokenizer),
                raw,
                len(raw),
                buf,
                cap,
                ctypes.byref(out_count),
                bool(add_bos),
            )
            if st == OK:
                return [int(buf[i]) for i in range(out_count.value)]
            if st not in (ERR_BOUNDS, ERR_OOM):
                _check(self._lib, st, "asmie_tokenize")
            cap = max(out_count.value + 16, cap * 2 + 32)
        raise AsmieError(ERR_BOUNDS, "asmie_tokenize: output buffer exceeded retry limit")

    def detokenize(self, token_id: int) -> str:
        self._ensure_open()
        cap = 256
        for _ in range(3):
            buf = ctypes.create_string_buffer(cap)
            out_len = ctypes.c_size_t(0)
            st = self._lib.asmie_detokenize(
                ctypes.byref(self._model.tokenizer),
                int(token_id),
                buf,
                cap,
                ctypes.byref(out_len),
            )
            if st == OK:
                return buf.raw[: out_len.value].decode("utf-8", errors="replace")
            if st != ERR_BOUNDS:
                _check(self._lib, st, "asmie_detokenize")
            cap = max(out_len.value + 16, cap * 2)
        raise AsmieError(ERR_BOUNDS, "asmie_detokenize: piece length exceeded buffer limit")

    def export_asmie(
        self,
        out_path: Union[str, os.PathLike],
        *,
        tensor_align: int = 64,
        flags: int = FILE_FLAG_XIP_READY | FILE_FLAG_HAS_VOCAB | FILE_FLAG_HAS_CRC32,
        with_sha256: bool = False,
    ) -> None:
        self._ensure_open()
        eff_flags = int(flags) | (FILE_FLAG_HAS_SHA256 if with_sha256 else 0)
        st = self._lib.asmie_native_export_file(
            ctypes.byref(self._model),
            os.fsencode(str(out_path)),
            int(tensor_align),
            eff_flags,
        )
        _check(self._lib, st, "asmie_native_export_file")


class AsmieContext:
    """Execution context holding static-liveness arena, KV cache & ISA microkernel vtable."""

    def __init__(
        self,
        model: AsmieModel,
        *,
        max_seq_len: int = 0,
        max_batch_tokens: int = 1,
        threads: int = 0,
        kv_dtype: Union[int, str] = DTYPE_F16,
        kv_sink_len: int = 0,
        isa_force_mask: int = 0,
        enable_fused_ops: bool = True,
        stream_buf_bytes: int = 0,
        zeroize_on_free: bool = False,
        profile: bool = False,
        turboquant_kv: bool = False,
        adaptive_turboquant: bool = False,
        repack_weights: bool = False,
        fast_tokenizer: bool = False,
        flash_attn_v2: bool = False,
        flags: int = 0,
        speculative: Union[int, str] = SPEC_NONE,
        spec_draft_k: int = 4,
        spec_exit_layer: int = 0,
        spec_draft_model: Optional[AsmieModel] = None,
    ) -> None:
        model._ensure_open()
        self._model = model
        self._draft_model = spec_draft_model
        self._lib = model._lib
        self._ctx_ptr = ctypes.POINTER(_CAsmieCtx)()
        self._closed = True

        params = self._lib.asmie_ctx_default_params()
        params.max_seq_len = int(max_seq_len)
        params.max_batch_tokens = int(max_batch_tokens)
        params.n_threads = int(threads)
        params.kv_dtype = _resolve_dtype(kv_dtype)
        params.kv_sink_len = int(kv_sink_len)
        params.isa_force_mask = int(isa_force_mask)
        params.enable_fused_ops = 1 if enable_fused_ops else 0
        params.stream_buf_bytes = int(stream_buf_bytes)
        ctx_flags = int(flags)
        if zeroize_on_free:
            ctx_flags |= CTX_FLAG_ZEROIZE_ON_FREE
        if profile:
            ctx_flags |= CTX_FLAG_PROFILE
        if turboquant_kv:
            ctx_flags |= CTX_FLAG_TURBOQUANT_KV
        if adaptive_turboquant:
            ctx_flags |= CTX_FLAG_ADAPTIVE_TURBOQUANT | CTX_FLAG_TURBOQUANT_KV
        if repack_weights:
            ctx_flags |= CTX_FLAG_REPACK_WEIGHTS
        if fast_tokenizer:
            ctx_flags |= CTX_FLAG_FAST_TOKENIZER
        if flash_attn_v2:
            ctx_flags |= CTX_FLAG_FLASH_ATTN_V2
        params.flags = ctx_flags
        params.spec.mode = _resolve_spec(speculative)
        params.spec.draft_k = int(spec_draft_k)
        params.spec.draft_exit_layer = int(spec_exit_layer)
        if spec_draft_model is not None:
            spec_draft_model._ensure_open()
            params.spec.mode = SPEC_DRAFT_MODEL
            params.spec.draft_model = ctypes.cast(
                ctypes.byref(spec_draft_model._model), ctypes.c_void_p
            )

        st = self._lib.asmie_ctx_create(
            ctypes.byref(self._ctx_ptr),
            ctypes.byref(model._model),
            ctypes.byref(params),
        )
        _check(self._lib, st, "asmie_ctx_create")
        self._closed = False

    def __enter__(self) -> "AsmieContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if not getattr(self, "_closed", True) and self._ctx_ptr:
            self._lib.asmie_ctx_destroy(self._ctx_ptr)
            self._ctx_ptr = ctypes.POINTER(_CAsmieCtx)()
            self._closed = True

    def _ensure_open(self) -> None:
        if self._closed or not self._ctx_ptr:
            raise AsmieError(ERR_STATE, "AsmieContext is closed")

    @property
    def backend_name(self) -> str:
        self._ensure_open()
        raw = self._ctx_ptr.contents.kops.backend_name
        return raw.decode("utf-8", errors="replace") if raw else "unknown"

    @property
    def active_isa(self) -> int:
        self._ensure_open()
        return int(self._ctx_ptr.contents.kops.active_isa)

    def reset_kv(self) -> None:
        self._ensure_open()
        self._lib.asmie_ctx_reset_kv(self._ctx_ptr)

    def zeroize(self) -> None:
        """Scrub workspace activations, KV cache, logits & sampler history with volatile barrier."""
        self._ensure_open()
        self._lib.asmie_ctx_zeroize(self._ctx_ptr)

    def op_profile(self) -> OpProfile:
        """Return per-op cycle/ns profiling counters (enable via profile=True)."""
        self._ensure_open()
        raw = _CAsmieOpProfile()
        st = self._lib.asmie_ctx_get_profile(self._ctx_ptr, ctypes.byref(raw))
        _check(self._lib, st, "asmie_ctx_get_profile")

        def _entry(e: _CAsmieOpProfileEntry) -> OpProfileEntry:
            return OpProfileEntry(calls=int(e.calls), ns=int(e.ns), cycles=int(e.cycles))

        return OpProfile(
            norm=_entry(raw.norm),
            qkv=_entry(raw.qkv),
            rope=_entry(raw.rope),
            attn=_entry(raw.attn),
            ffn=_entry(raw.ffn),
            lm_head=_entry(raw.lm_head),
            sample=_entry(raw.sample),
            other=_entry(raw.other),
            tokens_profiled=int(raw.tokens_profiled),
        )

    def reset_profile(self) -> None:
        self._ensure_open()
        self._lib.asmie_ctx_reset_profile(self._ctx_ptr)

    def get_embedding(self) -> List[float]:
        """Return L2-normalized final post-norm hidden state from the latest eval step."""
        self._ensure_open()
        dim = self._model.hidden_size
        out_arr = (ctypes.c_float * dim)()
        out_dim = ctypes.c_uint32(0)
        st = self._lib.asmie_ctx_get_embedding(
            self._ctx_ptr, out_arr, dim, ctypes.byref(out_dim)
        )
        _check(self._lib, st, "asmie_ctx_get_embedding")
        return [float(out_arr[i]) for i in range(out_dim.value)]

    def embed(self, text: str, *, add_bos: bool = True) -> List[float]:
        """Tokenize `text`, evaluate it from pos 0, and return its L2-normalized embedding."""
        self._ensure_open()
        self.reset_kv()
        ids = self._model.tokenize(text, add_bos=add_bos)
        if ids:
            self.eval_batch(ids, 0)
        else:
            self.eval_token(0, 0)
        return self.get_embedding()

    def perf(self) -> PerfStats:
        self._ensure_open()
        p = self._ctx_ptr.contents.perf
        return PerfStats(
            prompt_tokens=int(p.prompt_tokens),
            eval_tokens=int(p.eval_tokens),
            prompt_time_ns=int(p.prompt_time_ns),
            eval_time_ns=int(p.eval_time_ns),
            bytes_streamed=int(p.bytes_streamed),
            peak_ram_bytes=int(p.peak_ram_bytes),
            spec_drafted=int(p.spec_drafted),
            spec_accepted=int(p.spec_accepted),
        )

    def eval_token(self, token_id: int, pos: int) -> List[float]:
        self._ensure_open()
        logits_ptr = ctypes.POINTER(ctypes.c_float)()
        st = self._lib.asmie_eval_token(
            self._ctx_ptr, int(token_id), int(pos), ctypes.byref(logits_ptr)
        )
        _check(self._lib, st, "asmie_eval_token")
        v = self._model.vocab_size
        return [float(logits_ptr[i]) for i in range(v)]

    def eval_batch(self, tokens: Sequence[int], pos0: int) -> List[float]:
        self._ensure_open()
        n = len(tokens)
        if n == 0:
            raise ValueError("eval_batch() requires at least 1 token")
        arr = (ctypes.c_int32 * n)(*(int(t) for t in tokens))
        logits_ptr = ctypes.POINTER(ctypes.c_float)()
        st = self._lib.asmie_eval_batch(
            self._ctx_ptr, arr, n, int(pos0), ctypes.byref(logits_ptr)
        )
        _check(self._lib, st, "asmie_eval_batch")
        v = self._model.vocab_size
        return [float(logits_ptr[i]) for i in range(v)]

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        freq_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        repeat_last_n: int = 64,
        seed: int = 42,
        stop_token_id: int = -1,
        grammar: Optional[AsmieGrammar] = None,
        json_mode: bool = False,
        on_token: Optional[Callable[[int, str], Optional[bool]]] = None,
    ) -> str:
        """Generate text from `prompt`, optionally streaming each token piece via `on_token`."""
        self._ensure_open()
        if max_tokens <= 0:
            return ""
        chunks: List[str] = []
        cb_error: List[BaseException] = []

        @_ASMIE_TOKEN_CB
        def _cb(token_id: int, piece_ptr: int, piece_len: int, _uctx: int) -> int:
            try:
                raw_bytes = (
                    ctypes.string_at(piece_ptr, piece_len)
                    if piece_ptr and piece_len > 0
                    else b""
                )
                piece = raw_bytes.decode("utf-8", errors="replace")
                chunks.append(piece)
                if on_token is not None:
                    cont = on_token(int(token_id), piece)
                    if cont is False:
                        return 1
                return 0
            except BaseException as exc:
                cb_error.append(exc)
                return 1

        active_grammar = grammar
        if active_grammar is None and json_mode:
            active_grammar = AsmieGrammar.json(lib=self._lib)

        gp = self._lib.asmie_gen_default_params()
        gp.max_new_tokens = int(max_tokens)
        gp.stop_token_id = int(stop_token_id)
        gp.sampler.temperature = float(temperature)
        gp.sampler.top_k = int(top_k)
        gp.sampler.top_p = float(top_p)
        gp.sampler.min_p = float(min_p)
        gp.sampler.repeat_penalty = float(repeat_penalty)
        gp.sampler.freq_penalty = float(freq_penalty)
        gp.sampler.presence_penalty = float(presence_penalty)
        gp.sampler.repeat_last_n = int(repeat_last_n)
        gp.sampler.seed = int(seed)
        if active_grammar is not None:
            gp.sampler.grammar = ctypes.pointer(active_grammar._grammar)
            gp.sampler.grammar_tok = ctypes.pointer(self._model._model.tokenizer)
        gp.on_token = _cb
        gp.user_ctx = None

        prompt_bytes = prompt.encode("utf-8")
        st = self._lib.asmie_generate_text(
            self._ctx_ptr, prompt_bytes, len(prompt_bytes), ctypes.byref(gp)
        )
        if cb_error:
            raise cb_error[0]
        _check(self._lib, st, "asmie_generate_text")
        return "".join(chunks)

    def generate_tokens(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        freq_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        repeat_last_n: int = 64,
        seed: int = 42,
        stop_token_id: int = -1,
        grammar: Optional[AsmieGrammar] = None,
        json_mode: bool = False,
        on_token: Optional[Callable[[int, str], Optional[bool]]] = None,
    ) -> List[int]:
        """Generate raw token IDs from a sequence of prompt token IDs."""
        self._ensure_open()
        if max_tokens <= 0:
            return []
        n_prompt = len(prompt_tokens)
        in_arr = (
            (ctypes.c_int32 * n_prompt)(*(int(t) for t in prompt_tokens))
            if n_prompt > 0
            else (ctypes.c_int32 * 1)(0)
        )
        out_arr = (ctypes.c_int32 * max_tokens)()
        n_gen = ctypes.c_uint32(0)
        cb_error: List[BaseException] = []

        active_grammar = grammar
        if active_grammar is None and json_mode:
            active_grammar = AsmieGrammar.json(lib=self._lib)

        gp = self._lib.asmie_gen_default_params()
        gp.max_new_tokens = int(max_tokens)
        gp.stop_token_id = int(stop_token_id)
        gp.sampler.temperature = float(temperature)
        gp.sampler.top_k = int(top_k)
        gp.sampler.top_p = float(top_p)
        gp.sampler.min_p = float(min_p)
        gp.sampler.repeat_penalty = float(repeat_penalty)
        gp.sampler.freq_penalty = float(freq_penalty)
        gp.sampler.presence_penalty = float(presence_penalty)
        gp.sampler.repeat_last_n = int(repeat_last_n)
        gp.sampler.seed = int(seed)
        if active_grammar is not None:
            gp.sampler.grammar = ctypes.pointer(active_grammar._grammar)
            gp.sampler.grammar_tok = ctypes.pointer(self._model._model.tokenizer)

        _cb_ref = None
        if on_token is not None:
            @_ASMIE_TOKEN_CB
            def _cb(token_id: int, piece_ptr: int, piece_len: int, _uctx: int) -> int:
                try:
                    raw_bytes = (
                        ctypes.string_at(piece_ptr, piece_len)
                        if piece_ptr and piece_len > 0
                        else b""
                    )
                    piece = raw_bytes.decode("utf-8", errors="replace")
                    cont = on_token(int(token_id), piece)
                    if cont is False:
                        return 1
                    return 0
                except BaseException as exc:
                    cb_error.append(exc)
                    return 1

            _cb_ref = _cb
            gp.on_token = _cb_ref
            gp.user_ctx = None

        st = self._lib.asmie_generate_tokens(
            self._ctx_ptr, in_arr, n_prompt, ctypes.byref(gp), out_arr, ctypes.byref(n_gen)
        )
        if cb_error:
            raise cb_error[0]
        _check(self._lib, st, "asmie_generate_tokens")
        return [int(out_arr[i]) for i in range(n_gen.value)]

    def attach_lora(self, lora: "AsmieLora") -> None:
        self._ensure_open()
        lora._ensure_open()
        st = self._lib.asmie_ctx_attach_lora(self._ctx_ptr, ctypes.byref(lora._lora))
        _check(self._lib, st, "asmie_ctx_attach_lora")
        self._attached_lora = lora

    def detach_lora(self) -> None:
        self._ensure_open()
        self._lib.asmie_ctx_detach_lora(self._ctx_ptr)
        self._attached_lora = None

    def prefix_size(self) -> int:
        self._ensure_open()
        return int(self._lib.asmie_ctx_prefix_size(self._ctx_ptr))

    def prefix_save(self) -> bytes:
        self._ensure_open()
        cap = self.prefix_size()
        if cap == 0:
            raise AsmieError(ERR_STATE, "asmie_ctx_prefix_size returned 0")
        buf = (ctypes.c_uint8 * cap)()
        written = ctypes.c_size_t(0)
        st = self._lib.asmie_ctx_prefix_save(
            self._ctx_ptr, buf, cap, ctypes.byref(written)
        )
        _check(self._lib, st, "asmie_ctx_prefix_save")
        return bytes(buf[: written.value])

    def prefix_restore(self, blob: Union[bytes, bytearray, memoryview]) -> None:
        self._ensure_open()
        raw = bytes(blob)
        arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        st = self._lib.asmie_ctx_prefix_restore(self._ctx_ptr, arr, len(raw))
        _check(self._lib, st, "asmie_ctx_prefix_restore")

    def eval_embedding(self, emb_vec: Sequence[float], pos: int) -> List[float]:
        self._ensure_open()
        dim = len(emb_vec)
        arr = (ctypes.c_float * dim)(*(float(v) for v in emb_vec))
        vocab = self._model.vocab_size
        out = (ctypes.c_float * vocab)()
        st = self._lib.asmie_eval_embedding(self._ctx_ptr, arr, dim, int(pos), out)
        _check(self._lib, st, "asmie_eval_embedding")
        return [float(out[i]) for i in range(vocab)]

    def generate_speculative_ngram(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int = 64,
        ngram_len: int = 3,
        draft_k: int = 4,
        temperature: float = 0.0,
        seed: int = 42,
        on_token: Optional[Callable[[int, str], Optional[bool]]] = None,
    ) -> Tuple[List[int], SpecStats]:
        self._ensure_open()
        n_prompt = len(prompt_tokens)
        in_arr = (
            (ctypes.c_int32 * n_prompt)(*(int(t) for t in prompt_tokens))
            if n_prompt > 0
            else (ctypes.c_int32 * 1)(0)
        )
        emitted: List[int] = []
        cb_error: List[BaseException] = []

        @_ASMIE_TOKEN_CB
        def _cb(token_id: int, piece_ptr: int, piece_len: int, _uctx: int) -> int:
            try:
                emitted.append(int(token_id))
                if on_token is not None:
                    raw_b = (
                        ctypes.string_at(piece_ptr, piece_len)
                        if piece_ptr and piece_len > 0
                        else b""
                    )
                    if on_token(int(token_id), raw_b.decode("utf-8", errors="replace")) is False:
                        return 1
                return 0
            except BaseException as exc:
                cb_error.append(exc)
                return 1

        gp = self._lib.asmie_gen_default_params()
        gp.sampler.temperature = float(temperature)
        gp.sampler.seed = int(seed)
        c_stats = _CAsmieSpecStats()
        st = self._lib.asmie_generate_speculative_ngram(
            self._ctx_ptr,
            in_arr,
            n_prompt,
            int(max_tokens),
            int(ngram_len),
            int(draft_k),
            ctypes.byref(gp.sampler),
            _cb,
            None,
            ctypes.byref(c_stats),
        )
        if cb_error:
            raise cb_error[0]
        _check(self._lib, st, "asmie_generate_speculative_ngram")
        stats = SpecStats(
            total_drafted=int(c_stats.total_drafted),
            total_accepted=int(c_stats.total_accepted),
            verify_steps=int(c_stats.verify_steps),
            total_generated=int(c_stats.total_generated),
            elapsed_ns=int(c_stats.elapsed_ns),
        )
        return (emitted, stats)

    # ---- v0.5.0 Acceleration Context Attachments ----

    def set_tok_index(self, tok_index: Optional["AsmieTokIndex"]) -> None:
        self._ensure_open()
        ptr = tok_index._ptr if tok_index is not None else None
        st = self._lib.asmie_ctx_set_tok_index(self._ctx_ptr, ptr)
        _check(self._lib, st, "asmie_ctx_set_tok_index")
        self._attached_tok_index = tok_index

    def set_grammar_cache(self, cache: Optional["AsmieGrammarCache"]) -> None:
        self._ensure_open()
        ptr = cache._ptr if cache is not None else None
        st = self._lib.asmie_ctx_set_grammar_cache(self._ctx_ptr, ptr)
        _check(self._lib, st, "asmie_ctx_set_grammar_cache")
        self._attached_grammar_cache = cache

    def set_adaptive_kv(self, cfg: Optional["AdaptiveKvConfig"]) -> None:
        self._ensure_open()
        if cfg is None:
            st = self._lib.asmie_ctx_set_adaptive_kv(self._ctx_ptr, None)
        else:
            c_cfg = cfg.to_c()
            st = self._lib.asmie_ctx_set_adaptive_kv(self._ctx_ptr, ctypes.byref(c_cfg))
        _check(self._lib, st, "asmie_ctx_set_adaptive_kv")

    def set_sampler_ext(self, ext: Optional["SamplerExt"]) -> None:
        self._ensure_open()
        if ext is None:
            st = self._lib.asmie_ctx_set_sampler_ext(self._ctx_ptr, None)
        else:
            c_ext = ext.to_c()
            st = self._lib.asmie_ctx_set_sampler_ext(self._ctx_ptr, ctypes.byref(c_ext))
        _check(self._lib, st, "asmie_ctx_set_sampler_ext")

    def generate_speculative_tree(
        self,
        prompt_tokens: Sequence[int],
        *,
        max_tokens: int = 64,
        cfg: Optional["SpecTreeConfig"] = None,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        freq_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        repeat_last_n: int = 64,
        seed: int = 42,
        grammar: Optional[AsmieGrammar] = None,
        json_mode: bool = False,
        on_token: Optional[Callable[[int, str], Optional[bool]]] = None,
    ) -> Tuple[List[int], SpecStats]:
        self._ensure_open()
        n_prompt = len(prompt_tokens)
        in_arr = (
            (ctypes.c_int32 * n_prompt)(*(int(t) for t in prompt_tokens))
            if n_prompt > 0
            else (ctypes.c_int32 * 1)(0)
        )
        emitted: List[int] = []
        cb_error: List[BaseException] = []

        @_ASMIE_TOKEN_CB
        def _cb(token_id: int, piece_ptr: int, piece_len: int, _uctx: int) -> int:
            try:
                emitted.append(int(token_id))
                if on_token is not None:
                    raw_b = (
                        ctypes.string_at(piece_ptr, piece_len)
                        if piece_ptr and piece_len > 0
                        else b""
                    )
                    if on_token(int(token_id), raw_b.decode("utf-8", errors="replace")) is False:
                        return 1
                return 0
            except BaseException as exc:
                cb_error.append(exc)
                return 1

        active_grammar = grammar
        if active_grammar is None and json_mode:
            active_grammar = AsmieGrammar.json(lib=self._lib)

        tcfg = cfg.to_c() if cfg is not None else self._lib.asmie_spec_tree_cfg_default()
        gp = self._lib.asmie_gen_default_params()
        gp.sampler.temperature = float(temperature)
        gp.sampler.top_k = int(top_k)
        gp.sampler.top_p = float(top_p)
        gp.sampler.min_p = float(min_p)
        gp.sampler.repeat_penalty = float(repeat_penalty)
        gp.sampler.freq_penalty = float(freq_penalty)
        gp.sampler.presence_penalty = float(presence_penalty)
        gp.sampler.repeat_last_n = int(repeat_last_n)
        gp.sampler.seed = int(seed)
        if active_grammar is not None:
            gp.sampler.grammar = ctypes.pointer(active_grammar._grammar)
            gp.sampler.grammar_tok = ctypes.pointer(self._model._model.tokenizer)
        c_stats = _CAsmieSpecStats()
        st = self._lib.asmie_generate_speculative_tree(
            self._ctx_ptr,
            in_arr,
            n_prompt,
            int(max_tokens),
            ctypes.byref(tcfg),
            ctypes.byref(gp.sampler),
            _cb,
            None,
            ctypes.byref(c_stats),
        )
        if cb_error:
            raise cb_error[0]
        _check(self._lib, st, "asmie_generate_speculative_tree")
        stats = SpecStats(
            total_drafted=int(c_stats.total_drafted),
            total_accepted=int(c_stats.total_accepted),
            verify_steps=int(c_stats.verify_steps),
            total_generated=int(c_stats.total_generated),
            elapsed_ns=int(c_stats.elapsed_ns),
        )
        return (emitted, stats)


# ============================================================================
# 6. ASMIE-NANO Pure Fixed-Point Zero-Float Tiny-LLM Wrapper (v0.3.0)
# ============================================================================


def nano_backend_name(lib: Optional[ctypes.CDLL] = None) -> str:
    """Return active ASMIE-NANO integer GEMV backend name."""
    c = lib or load_library()
    raw = c.asmie_nano_backend_name()
    return raw.decode("utf-8", errors="replace") if raw else "unknown"


def nano_sram_required(
    hdr: Union[NanoHeader, _CAsmieNanoHdr], lib: Optional[ctypes.CDLL] = None
) -> int:
    """Return exact static SRAM bytes required for an ASMN nano header."""
    c = lib or load_library()
    c_hdr = hdr.to_c() if isinstance(hdr, NanoHeader) else hdr
    return int(c.asmie_nano_sram_required(ctypes.byref(c_hdr)))


def nano_build_demo_blob(
    *,
    cfg: Optional[Union[NanoHeader, _CAsmieNanoHdr]] = None,
    seed: int = 0x41534D4E,
    lib: Optional[ctypes.CDLL] = None,
) -> bytes:
    """Synthesize a deterministic valid ASMN binary blob (<3 KB Flash / <2 KB SRAM by default)."""
    c = lib or load_library()
    c_cfg = cfg.to_c() if isinstance(cfg, NanoHeader) else cfg
    cfg_ptr = ctypes.byref(c_cfg) if c_cfg is not None else None
    need = int(c.asmie_nano_build_demo_blob(None, 0, cfg_ptr, int(seed)))
    if need == 0:
        raise AsmieError(ERR_INVALID_ARG, "asmie_nano_build_demo_blob: invalid configuration")
    buf = (ctypes.c_uint8 * need)()
    written = int(c.asmie_nano_build_demo_blob(buf, need, cfg_ptr, int(seed)))
    if written != need:
        raise AsmieError(ERR_INTERNAL, "asmie_nano_build_demo_blob: unexpected output size")
    return bytes(buf)


def nano_argmax(logits: Sequence[int], lib: Optional[ctypes.CDLL] = None) -> int:
    """Deterministic greedy argmax over integer nano logits."""
    c = lib or load_library()
    n = len(logits)
    if n == 0 or n > 65535:
        raise ValueError("nano_argmax() requires 1..65535 logits")
    arr = (ctypes.c_int32 * n)(*(int(v) for v in logits))
    return int(c.asmie_nano_argmax(arr, n))


def nano_sample(
    logits: Sequence[int],
    top_k: int,
    rng_state: int,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[int, int]:
    """Deterministic integer top-K nano sampler. Returns (token_id, next_rng_state)."""
    c = lib or load_library()
    n = len(logits)
    if n == 0 or n > 65535:
        raise ValueError("nano_sample() requires 1..65535 logits")
    arr = (ctypes.c_int32 * n)(*(int(v) for v in logits))
    state = ctypes.c_uint32(int(rng_state) & 0xFFFFFFFF)
    tok = int(c.asmie_nano_sample(arr, n, int(top_k), ctypes.byref(state)))
    return (tok, int(state.value))


class AsmieNanoModel:
    """Zero-float XIP ASMN nano model handle (<3 KB Flash / <2 KB SRAM)."""

    def __init__(
        self,
        blob: Union[bytes, bytearray, memoryview],
        *,
        lib_path: Optional[Union[str, os.PathLike]] = None,
    ) -> None:
        raw_bytes = bytes(blob)
        if not raw_bytes:
            raise ValueError("AsmieNanoModel requires non-empty ASMN blob bytes")
        self._lib = load_library(lib_path)
        self._blob_buf = (ctypes.c_uint8 * len(raw_bytes)).from_buffer_copy(raw_bytes)
        self._model = _CAsmieNanoModel()
        st = int(
            self._lib.asmie_nano_model_init(
                ctypes.byref(self._model), self._blob_buf, len(raw_bytes)
            )
        )
        _check(self._lib, st, "asmie_nano_model_init")

    @classmethod
    def demo(
        cls,
        *,
        seed: int = 0x41534D4E,
        cfg: Optional[Union[NanoHeader, _CAsmieNanoHdr]] = None,
        lib_path: Optional[Union[str, os.PathLike]] = None,
    ) -> "AsmieNanoModel":
        lib = load_library(lib_path)
        blob = nano_build_demo_blob(cfg=cfg, seed=seed, lib=lib)
        return cls(blob, lib_path=lib_path)

    def __enter__(self) -> "AsmieNanoModel":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    @property
    def header(self) -> NanoHeader:
        return NanoHeader.from_c(self._model.hdr)

    @property
    def blob_bytes(self) -> int:
        return int(self._model.blob_bytes)

    @property
    def sram_required(self) -> int:
        return int(self._lib.asmie_nano_sram_required(ctypes.byref(self._model.hdr)))


class AsmieNanoContext:
    """Zero-float fixed-point static-SRAM execution context for AsmieNanoModel."""

    def __init__(
        self,
        model: AsmieNanoModel,
        *,
        sram_bytes: Optional[int] = None,
    ) -> None:
        self._model = model
        self._lib = model._lib
        need = model.sram_required
        cap = need if sram_bytes is None else int(sram_bytes)
        if cap <= 0:
            raise ValueError("sram_bytes must be positive")
        self._sram_buf = (ctypes.c_uint8 * cap)()
        self._ctx = _CAsmieNanoCtx()
        self._closed = False
        st = int(
            self._lib.asmie_nano_ctx_init(
                ctypes.byref(self._ctx),
                ctypes.byref(model._model),
                self._sram_buf,
                cap,
            )
        )
        _check(self._lib, st, "asmie_nano_ctx_init")

    def __enter__(self) -> "AsmieNanoContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            self._lib.asmie_nano_ctx_zeroize(ctypes.byref(self._ctx))
            self._closed = True

    def reset(self) -> None:
        self._lib.asmie_nano_ctx_reset(ctypes.byref(self._ctx))

    def zeroize(self) -> None:
        self._lib.asmie_nano_ctx_zeroize(ctypes.byref(self._ctx))

    def forward(self, token_id: int) -> List[int]:
        vocab = int(self._model._model.hdr.vocab)
        logits = (ctypes.c_int32 * vocab)()
        st = int(
            self._lib.asmie_nano_forward(
                ctypes.byref(self._ctx), int(token_id), logits
            )
        )
        _check(self._lib, st, "asmie_nano_forward")
        return [int(logits[i]) for i in range(vocab)]

    @property
    def cur_pos(self) -> int:
        return int(self._ctx.cur_pos)

    @property
    def tokens_done(self) -> int:
        return int(self._ctx.tokens_done)

    @property
    def gemv_calls(self) -> int:
        return int(self._ctx.gemv_calls)

    @property
    def sram_bytes(self) -> int:
        return int(self._ctx.sram_bytes)


# ============================================================================
# 7. ASMIE v0.4.0 Frontier (FWHT, TurboQuant, MXFP4, DeltaNet, LoRA) & Multimodal
# ============================================================================


def frontier_backend_name(lib: Optional[ctypes.CDLL] = None) -> str:
    """Return active v0.4.0 frontier SIMD acceleration tier label."""
    c = lib or load_library()
    raw = c.asmie_frontier_backend_name()
    return raw.decode("utf-8", errors="replace") if raw else "unknown"


def fwht(
    vec: Sequence[float], *, seed: int = 0, lib: Optional[ctypes.CDLL] = None
) -> List[float]:
    """Run in-place orthonormal randomized Fast Walsh-Hadamard Transform on a copy of `vec`."""
    c = lib or load_library()
    n = len(vec)
    arr = (ctypes.c_float * n)(*(float(v) for v in vec))
    st = c.asmie_fwht_f32(arr, n, int(seed))
    _check(c, st, "asmie_fwht_f32")
    return [float(arr[i]) for i in range(n)]


def turboquant_packed_bytes(d: int, lib: Optional[ctypes.CDLL] = None) -> int:
    c = lib or load_library()
    return int(c.asmie_turboquant_packed_bytes(int(d)))


def turboquant_pack_3bit(
    src_rotated: Sequence[float], lib: Optional[ctypes.CDLL] = None
) -> bytes:
    c = lib or load_library()
    d = len(src_rotated)
    nbytes = turboquant_packed_bytes(d, c)
    src = (ctypes.c_float * d)(*(float(v) for v in src_rotated))
    dst = (ctypes.c_uint8 * nbytes)()
    st = c.asmie_turboquant_pack_3bit(dst, src, d)
    _check(c, st, "asmie_turboquant_pack_3bit")
    return bytes(dst)


def turboquant_dot_3bit(
    q_rotated: Sequence[float],
    k_packed: Union[bytes, bytearray, memoryview],
    lib: Optional[ctypes.CDLL] = None,
) -> float:
    c = lib or load_library()
    d = len(q_rotated)
    q_arr = (ctypes.c_float * d)(*(float(v) for v in q_rotated))
    raw = bytes(k_packed)
    k_arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    return float(c.asmie_turboquant_dot_3bit(q_arr, k_arr, d))


def turboquant_unpack_3bit(
    packed: Union[bytes, bytearray, memoryview],
    d: int,
    lib: Optional[ctypes.CDLL] = None,
) -> List[float]:
    c = lib or load_library()
    raw = bytes(packed)
    src = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    dst = (ctypes.c_float * int(d))()
    st = c.asmie_turboquant_unpack_3bit(dst, src, int(d))
    _check(c, st, "asmie_turboquant_unpack_3bit")
    return [float(dst[i]) for i in range(int(d))]


def quantize_row_mxfp4(
    src: Sequence[float], lib: Optional[ctypes.CDLL] = None
) -> bytes:
    c = lib or load_library()
    n = len(src)
    n_blocks = (n + QK_MXFP4 - 1) // QK_MXFP4
    in_arr = (ctypes.c_float * n)(*(float(v) for v in src))
    out_buf = (ctypes.c_uint8 * (n_blocks * MXFP4_BLOCK_BYTES))()
    c.asmie_quantize_row_mxfp4(out_buf, in_arr, n)
    return bytes(out_buf)


def dequantize_row_mxfp4(
    src_mxfp4: Union[bytes, bytearray, memoryview],
    n: int,
    lib: Optional[ctypes.CDLL] = None,
) -> List[float]:
    c = lib or load_library()
    raw = bytes(src_mxfp4)
    in_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    out_arr = (ctypes.c_float * int(n))()
    c.asmie_dequantize_row_mxfp4(out_arr, in_buf, int(n))
    return [float(out_arr[i]) for i in range(int(n))]


def vec_dot_mxfp4_f32(
    w_mxfp4: Union[bytes, bytearray, memoryview],
    x: Sequence[float],
    lib: Optional[ctypes.CDLL] = None,
) -> float:
    c = lib or load_library()
    raw = bytes(w_mxfp4)
    w_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    k = len(x)
    x_arr = (ctypes.c_float * k)(*(float(v) for v in x))
    return float(c.asmie_vec_dot_mxfp4_f32(w_buf, x_arr, k))


def gemv_mxfp4_f32(
    w_mxfp4: Union[bytes, bytearray, memoryview],
    x: Sequence[float],
    m: int,
    lib: Optional[ctypes.CDLL] = None,
) -> List[float]:
    c = lib or load_library()
    raw = bytes(w_mxfp4)
    w_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    k = len(x)
    x_arr = (ctypes.c_float * k)(*(float(v) for v in x))
    y_arr = (ctypes.c_float * int(m))()
    c.asmie_gemv_mxfp4_f32(y_arr, w_buf, x_arr, int(m), k)
    return [float(y_arr[i]) for i in range(int(m))]


def deltanet_step(
    state: Sequence[float],
    q: Sequence[float],
    k: Sequence[float],
    v: Sequence[float],
    *,
    alpha: float,
    beta: float,
    d_k: int,
    d_v: int,
    gate: Optional[Sequence[float]] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[List[float], List[float]]:
    """Run one Gated DeltaNet recurrent step. Returns (out[d_v], updated_state[d_k*d_v])."""
    c = lib or load_library()
    s_arr = (ctypes.c_float * (int(d_k) * int(d_v)))(*(float(val) for val in state))
    q_arr = (ctypes.c_float * int(d_k))(*(float(val) for val in q))
    k_arr = (ctypes.c_float * int(d_k))(*(float(val) for val in k))
    v_arr = (ctypes.c_float * int(d_v))(*(float(val) for val in v))
    g_arr = (
        (ctypes.c_float * int(d_v))(*(float(val) for val in gate))
        if gate is not None
        else None
    )
    out_arr = (ctypes.c_float * int(d_v))()
    st = c.asmie_deltanet_step_f32(
        out_arr, s_arr, q_arr, k_arr, v_arr, g_arr, float(alpha), float(beta), int(d_k), int(d_v)
    )
    _check(c, st, "asmie_deltanet_step_f32")
    return ([float(out_arr[i]) for i in range(int(d_v))], [float(s_arr[i]) for i in range(int(d_k) * int(d_v))])


class AsmieLora:
    """Zero-malloc runtime hot-swappable LoRA (.asml) adapter handle."""

    def __init__(
        self,
        path: Union[str, os.PathLike],
        *,
        expected_sha256: Optional[Union[str, bytes, bytearray]] = None,
        lib_path: Optional[Union[str, os.PathLike]] = None,
    ) -> None:
        self._lib = load_library(lib_path)
        self._lora = _CAsmieLora()
        self._closed = True
        exp_ptr = None
        if expected_sha256 is not None:
            raw = _parse_sha256_digest(expected_sha256)
            exp_arr = (ctypes.c_uint8 * 32)(*raw)
            exp_ptr = exp_arr
        st = self._lib.asmie_lora_load_file(
            ctypes.byref(self._lora), os.fsencode(str(path)), exp_ptr
        )
        _check(self._lib, st, f"asmie_lora_load_file({path})")
        self._closed = False

    def __enter__(self) -> "AsmieLora":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            self._lib.asmie_lora_free(ctypes.byref(self._lora))
            self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieLora is closed")

    def export_file(
        self, path: Union[str, os.PathLike], *, flags: int = LORA_FLAG_HAS_SHA256
    ) -> None:
        self._ensure_open()
        st = self._lib.asmie_lora_export_file(
            ctypes.byref(self._lora), os.fsencode(str(path)), int(flags)
        )
        _check(self._lib, st, "asmie_lora_export_file")

    @property
    def rank(self) -> int:
        self._ensure_open()
        return int(self._lora.rank)

    @property
    def n_layers(self) -> int:
        self._ensure_open()
        return int(self._lora.n_layers)

    @property
    def sha256_hex(self) -> str:
        self._ensure_open()
        return bytes(self._lora.sha256).hex()


def audio_mel_frames(
    n_samples: int, cfg: MelConfig, lib: Optional[ctypes.CDLL] = None
) -> int:
    c = lib or load_library()
    c_cfg = cfg.to_c()
    return int(c.asmie_audio_mel_frames(int(n_samples), ctypes.byref(c_cfg)))


def audio_mel_spectrogram(
    pcm_f32: Sequence[float], cfg: MelConfig, lib: Optional[ctypes.CDLL] = None
) -> Tuple[List[float], int]:
    c = lib or load_library()
    c_cfg = cfg.to_c()
    n = len(pcm_f32)
    frames = int(c.asmie_audio_mel_frames(n, ctypes.byref(c_cfg)))
    if frames == 0:
        return ([], 0)
    out_len = frames * cfg.n_mels
    out_arr = (ctypes.c_float * out_len)()
    in_arr = (ctypes.c_float * n)(*(float(v) for v in pcm_f32))
    got_frames = ctypes.c_uint32(0)
    st = c.asmie_audio_mel_spectrogram(
        out_arr, out_len, in_arr, n, ctypes.byref(c_cfg), ctypes.byref(got_frames)
    )
    _check(c, st, "asmie_audio_mel_spectrogram")
    return ([float(out_arr[i]) for i in range(int(got_frames.value) * cfg.n_mels)], int(got_frames.value))


def audio_mel_spectrogram_pcm16(
    pcm16: Sequence[int], cfg: MelConfig, lib: Optional[ctypes.CDLL] = None
) -> Tuple[List[float], int]:
    c = lib or load_library()
    c_cfg = cfg.to_c()
    n = len(pcm16)
    frames = int(c.asmie_audio_mel_frames(n, ctypes.byref(c_cfg)))
    if frames == 0:
        return ([], 0)
    out_len = frames * cfg.n_mels
    out_arr = (ctypes.c_float * out_len)()
    in_arr = (ctypes.c_int16 * n)(*(int(v) for v in pcm16))
    got_frames = ctypes.c_uint32(0)
    st = c.asmie_audio_mel_spectrogram_pcm16(
        out_arr, out_len, in_arr, n, ctypes.byref(c_cfg), ctypes.byref(got_frames)
    )
    _check(c, st, "asmie_audio_mel_spectrogram_pcm16")
    return ([float(out_arr[i]) for i in range(int(got_frames.value) * cfg.n_mels)], int(got_frames.value))


def vision_patch_embed(
    rgb888: Union[bytes, bytearray, memoryview],
    src_w: int,
    src_h: int,
    cfg: VisionConfig,
    proj_w: Sequence[float],
    proj_b: Optional[Sequence[float]] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[List[float], int]:
    c = lib or load_library()
    c_cfg = cfg.to_c()
    n_patches = (cfg.width // cfg.patch_size) * (cfg.height // cfg.patch_size)
    out_len = n_patches * cfg.embed_dim
    out_arr = (ctypes.c_float * out_len)()
    raw = bytes(rgb888)
    rgb_arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    pw_arr = (ctypes.c_float * len(proj_w))(*(float(v) for v in proj_w))
    pb_arr = (
        (ctypes.c_float * len(proj_b))(*(float(v) for v in proj_b))
        if proj_b is not None
        else None
    )
    got_patches = ctypes.c_uint32(0)
    st = c.asmie_vision_patch_embed(
        out_arr,
        out_len,
        rgb_arr,
        int(src_w),
        int(src_h),
        ctypes.byref(c_cfg),
        pw_arr,
        pb_arr,
        ctypes.byref(got_patches),
    )
    _check(c, st, "asmie_vision_patch_embed")
    return ([float(out_arr[i]) for i in range(int(got_patches.value) * cfg.embed_dim)], int(got_patches.value))


def linear_project(
    inp: Sequence[float],
    weight: Sequence[float],
    *,
    n_tokens: int,
    in_dim: int,
    out_dim: int,
    bias: Optional[Sequence[float]] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> List[float]:
    c = lib or load_library()
    in_arr = (ctypes.c_float * (int(n_tokens) * int(in_dim)))(*(float(v) for v in inp))
    w_arr = (ctypes.c_float * (int(out_dim) * int(in_dim)))(*(float(v) for v in weight))
    b_arr = (
        (ctypes.c_float * int(out_dim))(*(float(v) for v in bias))
        if bias is not None
        else None
    )
    out_arr = (ctypes.c_float * (int(n_tokens) * int(out_dim)))()
    st = c.asmie_linear_project_f32(
        out_arr, in_arr, w_arr, b_arr, int(n_tokens), int(in_dim), int(out_dim)
    )
    _check(c, st, "asmie_linear_project_f32")
    return [float(out_arr[i]) for i in range(int(n_tokens) * int(out_dim))]


# ============================================================================
# 8. ASMIE v0.5.0 Acceleration SDK Wrappers (ASMIE_0.5)
# ============================================================================


@dataclasses.dataclass(frozen=True)
class RadixStats:
    active_entries: int
    used_bytes: int
    hits: int
    misses: int
    evictions: int
    tokens_saved: int


@dataclasses.dataclass
class SpecTreeConfig:
    flags: int = SPEC_TREE_FLAG_USE_SAM | SPEC_TREE_FLAG_USE_TREE
    max_draft_nodes: int = 8
    max_branch_width: int = 2
    min_match_len: int = 2
    draft_exit_layer: int = 0

    def to_c(self) -> _CAsmieSpecTreeCfg:
        c = _CAsmieSpecTreeCfg()
        c.struct_size = ctypes.sizeof(_CAsmieSpecTreeCfg)
        c.flags = int(self.flags)
        c.max_draft_nodes = int(self.max_draft_nodes)
        c.max_branch_width = int(self.max_branch_width)
        c.min_match_len = int(self.min_match_len)
        c.draft_exit_layer = int(self.draft_exit_layer)
        return c


@dataclasses.dataclass
class AdaptiveKvConfig:
    flags: int = ADAPTIVE_KV_FLAG_QJL_RESIDUAL | ADAPTIVE_KV_FLAG_H2O_EVICT
    sink_tokens: int = 4
    recent_tokens: int = 64
    heavy_hitter_k: int = 64
    sink_bits: int = 4
    mid_bits: int = 3
    tail_bits: int = 2
    h2o_decay: float = 0.99

    def to_c(self) -> _CAsmieAdaptiveKvCfg:
        c = _CAsmieAdaptiveKvCfg()
        c.struct_size = ctypes.sizeof(_CAsmieAdaptiveKvCfg)
        c.flags = int(self.flags)
        c.sink_tokens = int(self.sink_tokens)
        c.recent_tokens = int(self.recent_tokens)
        c.heavy_hitter_k = int(self.heavy_hitter_k)
        c.sink_bits = int(self.sink_bits)
        c.mid_bits = int(self.mid_bits)
        c.tail_bits = int(self.tail_bits)
        c.reserved0 = 0
        c.h2o_decay = float(self.h2o_decay)
        return c


@dataclasses.dataclass
class SamplerExt:
    flags: int = 0
    top_nsigma: float = 0.0
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    dry_penalty_last_n: int = 0
    xtc_probability: float = 0.0
    xtc_threshold: float = 0.1
    dynatemp_range: float = 0.0
    dynatemp_exponent: float = 1.0
    mirostat_tau: float = 5.0
    mirostat_eta: float = 0.1
    mirostat_mu: float = 10.0
    dola_early_layer: int = 0
    dola_alpha: float = 0.1
    dola_beta: float = 0.5

    def to_c(self) -> _CAsmieSamplerExt:
        c = _CAsmieSamplerExt()
        c.struct_size = ctypes.sizeof(_CAsmieSamplerExt)
        c.flags = int(self.flags)
        c.top_nsigma = float(self.top_nsigma)
        c.dry_multiplier = float(self.dry_multiplier)
        c.dry_base = float(self.dry_base)
        c.dry_allowed_length = int(self.dry_allowed_length)
        c.dry_penalty_last_n = int(self.dry_penalty_last_n)
        c.xtc_probability = float(self.xtc_probability)
        c.xtc_threshold = float(self.xtc_threshold)
        c.dynatemp_range = float(self.dynatemp_range)
        c.dynatemp_exponent = float(self.dynatemp_exponent)
        c.mirostat_tau = float(self.mirostat_tau)
        c.mirostat_eta = float(self.mirostat_eta)
        c.mirostat_mu = float(self.mirostat_mu)
        c.dola_early_layer = int(self.dola_early_layer)
        c.dola_alpha = float(self.dola_alpha)
        c.dola_beta = float(self.dola_beta)
        return c


def accel_backend_name(lib: Optional[ctypes.CDLL] = None) -> str:
    """Return active v0.5.0 acceleration backend label (e.g. 'x86_64-avx2-v5')."""
    c = lib or load_library()
    if not hasattr(c, "asmie_accel_backend_name"):
        return "v0.4-compat"
    raw = c.asmie_accel_backend_name()
    return raw.decode("utf-8", errors="replace") if raw else "unknown"


def turboquant_packed_bytes_nbits(
    d: int, bits: int = 3, flags: int = 0, lib: Optional[ctypes.CDLL] = None
) -> int:
    c = lib or load_library()
    return int(c.asmie_turboquant_packed_bytes_nbits(int(d), int(bits), int(flags)))


def turboquant_pack_nbits(
    src_rotated: Sequence[float],
    bits: int = 3,
    flags: int = 0,
    lib: Optional[ctypes.CDLL] = None,
) -> bytes:
    c = lib or load_library()
    d = len(src_rotated)
    need = int(c.asmie_turboquant_packed_bytes_nbits(d, int(bits), int(flags)))
    if need == 0:
        raise AsmieError(ERR_INVALID_ARG, "Invalid turboquant_pack_nbits parameters")
    src = (ctypes.c_float * d)(*(float(v) for v in src_rotated))
    dst = (ctypes.c_uint8 * need)()
    st = c.asmie_turboquant_pack_nbits(dst, src, d, int(bits), int(flags))
    _check(c, st, "asmie_turboquant_pack_nbits")
    return bytes(dst)


def turboquant_dot_nbits(
    q_rotated: Sequence[float],
    k_packed: Union[bytes, bytearray, memoryview],
    bits: int = 3,
    flags: int = 0,
    lib: Optional[ctypes.CDLL] = None,
) -> float:
    c = lib or load_library()
    d = len(q_rotated)
    raw = bytes(k_packed)
    q_arr = (ctypes.c_float * d)(*(float(v) for v in q_rotated))
    k_arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    out = ctypes.c_float(0.0)
    st = c.asmie_turboquant_dot_nbits(ctypes.byref(out), q_arr, k_arr, d, int(bits), int(flags))
    _check(c, st, "asmie_turboquant_dot_nbits")
    return float(out.value)


def turboquant_unpack_nbits(
    src_packed: Union[bytes, bytearray, memoryview],
    d: int,
    bits: int = 3,
    flags: int = 0,
    lib: Optional[ctypes.CDLL] = None,
) -> List[float]:
    c = lib or load_library()
    raw = bytes(src_packed)
    s_arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    dst = (ctypes.c_float * int(d))()
    st = c.asmie_turboquant_unpack_nbits(dst, s_arr, int(d), int(bits), int(flags))
    _check(c, st, "asmie_turboquant_unpack_nbits")
    return [float(dst[i]) for i in range(int(d))]


def repack_bytes_required(
    src_dtype: int, m: int, k: int, layout: int = REPACK_AUTO, lib: Optional[ctypes.CDLL] = None
) -> int:
    c = lib or load_library()
    return int(c.asmie_repack_bytes_required(int(src_dtype), int(m), int(k), int(layout)))


def repack_weights(
    src: Union[bytes, bytearray, memoryview],
    src_dtype: int,
    m: int,
    k: int,
    layout: int = REPACK_AUTO,
    lib: Optional[ctypes.CDLL] = None,
) -> bytes:
    c = lib or load_library()
    need = int(c.asmie_repack_bytes_required(int(src_dtype), int(m), int(k), int(layout)))
    if need == 0:
        raise AsmieError(ERR_UNSUPPORTED, "Unsupported repack layout/dtype")
    raw = bytes(src)
    s_arr = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
    dst = (ctypes.c_uint8 * need)()
    st = c.asmie_repack_weights(dst, need, s_arr, int(src_dtype), int(m), int(k), int(layout))
    _check(c, st, "asmie_repack_weights")
    return bytes(dst)


def gemv_repacked(
    w_repacked: Union[bytes, bytearray, memoryview],
    x_quant: Union[bytes, bytearray, memoryview],
    m: int,
    k: int,
    layout: int,
    lib: Optional[ctypes.CDLL] = None,
) -> List[float]:
    c = lib or load_library()
    wr = bytes(w_repacked)
    xq = bytes(x_quant)
    w_arr = (ctypes.c_uint8 * len(wr)).from_buffer_copy(wr)
    x_arr = (ctypes.c_uint8 * len(xq)).from_buffer_copy(xq)
    y_arr = (ctypes.c_float * int(m))()
    st = c.asmie_gemv_repacked(y_arr, w_arr, x_arr, int(m), int(k), int(layout))
    _check(c, st, "asmie_gemv_repacked")
    return [float(y_arr[i]) for i in range(int(m))]


def sampler_apply_ext(
    logits: Sequence[float],
    ext: SamplerExt,
    *,
    recent_tokens: Sequence[int] = (),
    rng_state: int = 0x517CC1B727220A95,
    lib: Optional[ctypes.CDLL] = None,
) -> Tuple[List[float], int]:
    c = lib or load_library()
    v = len(logits)
    l_arr = (ctypes.c_float * v)(*(float(x) for x in logits))
    n_rec = len(recent_tokens)
    r_arr = (ctypes.c_int32 * n_rec)(*(int(t) for t in recent_tokens)) if n_rec > 0 else None
    c_ext = ext.to_c()
    c_rng = ctypes.c_uint64(int(rng_state) & 0xFFFFFFFFFFFFFFFF)
    st = c.asmie_sampler_apply_ext(l_arr, v, r_arr, n_rec, ctypes.byref(c_ext), ctypes.byref(c_rng))
    _check(c, st, "asmie_sampler_apply_ext")
    ext.mirostat_mu = float(c_ext.mirostat_mu)
    return ([float(l_arr[i]) for i in range(v)], int(c_rng.value))


class AsmieTokIndex:
    """O(1) Hash/Trie 151K-vocab fast tokenizer index (zero hot-path malloc)."""

    def __init__(self, model: AsmieModel) -> None:
        self._model = model
        self._lib = model._lib
        self._ptr = ctypes.c_void_p()
        self._closed = True
        st = self._lib.asmie_tok_index_create(
            ctypes.byref(self._ptr), ctypes.byref(model._model.tokenizer)
        )
        _check(self._lib, st, "asmie_tok_index_create")
        self._closed = False

    def __enter__(self) -> "AsmieTokIndex":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            if self._ptr:
                self._lib.asmie_tok_index_destroy(self._ptr)
                self._ptr = ctypes.c_void_p()
            self._closed = True

    def tokenize(self, text: str, *, add_bos: bool = True) -> List[int]:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieTokIndex is closed")
        raw = text.encode("utf-8")
        cap = max(64, len(raw) + 16)
        for _ in range(4):
            out = (ctypes.c_int32 * cap)()
            cnt = ctypes.c_size_t(0)
            st = self._lib.asmie_tokenize_indexed(
                self._ptr, raw, len(raw), out, cap, ctypes.byref(cnt), bool(add_bos)
            )
            if st == OK:
                return [int(out[i]) for i in range(cnt.value)]
            if st not in (ERR_BOUNDS, ERR_OOM):
                _check(self._lib, st, "asmie_tokenize_indexed")
            cap = max(cap * 2, int(cnt.value) + 16)
        raise AsmieError(ERR_BOUNDS, "asmie_tokenize_indexed exceeded output capacity")

    def detokenize_batch(self, token_ids: Sequence[int]) -> str:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieTokIndex is closed")
        n = len(token_ids)
        if n == 0:
            return ""
        arr = (ctypes.c_int32 * n)(*(int(t) for t in token_ids))
        cap = max(256, n * 16)
        for _ in range(4):
            buf = ctypes.create_string_buffer(cap)
            out_len = ctypes.c_size_t(0)
            st = self._lib.asmie_detokenize_batch(
                self._ptr, arr, n, buf, cap, ctypes.byref(out_len)
            )
            if st == OK:
                return buf.raw[: out_len.value].decode("utf-8", errors="replace")
            if st != ERR_BOUNDS:
                _check(self._lib, st, "asmie_detokenize_batch")
            cap = max(cap * 2, int(out_len.value) + 64)
        raise AsmieError(ERR_BOUNDS, "asmie_detokenize_batch exceeded buffer capacity")


class AsmieGrammarCache:
    """Precomputed 151K-vocab bitset grammar cache (JSON, ENUM, JSON Schema, GBNF)."""

    def __init__(
        self,
        model: AsmieModel,
        *,
        mode: int = GRAMMAR_JSON,
        enum_choices: Optional[Sequence[str]] = None,
        _raw_ptr: Optional[ctypes.c_void_p] = None,
    ) -> None:
        self._model = model
        self._lib = model._lib
        self._ptr = ctypes.c_void_p()
        self._closed = True
        if _raw_ptr is not None:
            self._ptr = _raw_ptr
            self._closed = False
            return
        if enum_choices is not None:
            enc = [s.encode("utf-8") for s in enum_choices]
            arr = (ctypes.c_char_p * len(enc))(*enc)
            st = self._lib.asmie_grammar_cache_create(
                ctypes.byref(self._ptr),
                ctypes.byref(model._model.tokenizer),
                int(mode),
                arr,
                len(enc),
            )
        else:
            st = self._lib.asmie_grammar_cache_create(
                ctypes.byref(self._ptr),
                ctypes.byref(model._model.tokenizer),
                int(mode),
                None,
                0,
            )
        _check(self._lib, st, "asmie_grammar_cache_create")
        self._closed = False

    @classmethod
    def from_spec(cls, model: AsmieModel, kind: int, spec_text: str) -> "AsmieGrammarCache":
        raw = spec_text.encode("utf-8")
        ptr = ctypes.c_void_p()
        st = model._lib.asmie_grammar_cache_create_spec(
            ctypes.byref(ptr),
            ctypes.byref(model._model.tokenizer),
            int(kind),
            raw,
            len(raw),
        )
        _check(model._lib, st, "asmie_grammar_cache_create_spec")
        return cls(model, _raw_ptr=ptr)

    @classmethod
    def load_file(cls, model: AsmieModel, path: Union[str, os.PathLike]) -> "AsmieGrammarCache":
        ptr = ctypes.c_void_p()
        st = model._lib.asmie_grammar_cache_load_file(
            ctypes.byref(ptr),
            ctypes.byref(model._model.tokenizer),
            os.fsencode(str(path)),
        )
        _check(model._lib, st, "asmie_grammar_cache_load_file")
        return cls(model, _raw_ptr=ptr)

    def __enter__(self) -> "AsmieGrammarCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            if self._ptr:
                self._lib.asmie_grammar_cache_destroy(self._ptr)
                self._ptr = ctypes.c_void_p()
            self._closed = True

    def save_file(self, path: Union[str, os.PathLike]) -> None:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieGrammarCache is closed")
        st = self._lib.asmie_grammar_cache_save_file(self._ptr, os.fsencode(str(path)))
        _check(self._lib, st, "asmie_grammar_cache_save_file")

    def ff_tokens(self, grammar: AsmieGrammar, max_tokens: int = 16) -> List[int]:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieGrammarCache is closed")
        out = (ctypes.c_int32 * int(max_tokens))()
        cnt = ctypes.c_uint32(0)
        st = self._lib.asmie_grammar_ff_tokens(
            ctypes.byref(grammar._grammar), self._ptr, out, int(max_tokens), ctypes.byref(cnt)
        )
        _check(self._lib, st, "asmie_grammar_ff_tokens")
        return [int(out[i]) for i in range(cnt.value)]


class AsmieRadixCache:
    """Native Token-ID Radix Prefix Cache (zero Python copy, LRU + byte cap)."""

    def __init__(
        self,
        *,
        max_entries: int = 64,
        max_bytes: int = 256 * 1024 * 1024,
        min_prefix_len: int = 16,
        lib_path: Optional[Union[str, os.PathLike]] = None,
    ) -> None:
        self._lib = load_library(lib_path)
        self._ptr = ctypes.c_void_p()
        self._closed = True
        cfg = self._lib.asmie_radix_cfg_default()
        cfg.max_entries = int(max_entries)
        cfg.max_bytes = int(max_bytes)
        cfg.min_prefix_len = int(min_prefix_len)
        st = self._lib.asmie_radix_cache_create(ctypes.byref(self._ptr), ctypes.byref(cfg))
        _check(self._lib, st, "asmie_radix_cache_create")
        self._closed = False

    def __enter__(self) -> "AsmieRadixCache":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def close(self) -> None:
        if not getattr(self, "_closed", True):
            if self._ptr:
                self._lib.asmie_radix_cache_destroy(self._ptr)
                self._ptr = ctypes.c_void_p()
            self._closed = True

    def clear(self) -> None:
        if not self._closed:
            self._lib.asmie_radix_cache_clear(self._ptr)

    def insert(self, ctx: AsmieContext, tokens: Sequence[int]) -> None:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieRadixCache is closed")
        ctx._ensure_open()
        arr = (ctypes.c_int32 * len(tokens))(*(int(t) for t in tokens))
        st = self._lib.asmie_radix_cache_insert(self._ptr, ctx._ctx_ptr, arr, len(tokens))
        _check(self._lib, st, "asmie_radix_cache_insert")

    def longest_match(self, tokens: Sequence[int]) -> Tuple[int, int]:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieRadixCache is closed")
        arr = (ctypes.c_int32 * len(tokens))(*(int(t) for t in tokens))
        mid = ctypes.c_uint64(0)
        n = int(self._lib.asmie_radix_cache_longest_match(self._ptr, arr, len(tokens), ctypes.byref(mid)))
        return (n, int(mid.value))

    def restore(self, ctx: AsmieContext, tokens: Sequence[int]) -> int:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieRadixCache is closed")
        ctx._ensure_open()
        arr = (ctypes.c_int32 * len(tokens))(*(int(t) for t in tokens))
        matched = ctypes.c_size_t(0)
        st = self._lib.asmie_radix_cache_restore(
            self._ptr, ctx._ctx_ptr, arr, len(tokens), ctypes.byref(matched)
        )
        _check(self._lib, st, "asmie_radix_cache_restore")
        return int(matched.value)

    def stats(self) -> RadixStats:
        if self._closed:
            raise AsmieError(ERR_STATE, "AsmieRadixCache is closed")
        c_st = _CAsmieRadixStats()
        c_st.struct_size = ctypes.sizeof(_CAsmieRadixStats)
        st = self._lib.asmie_radix_cache_stats(self._ptr, ctypes.byref(c_st))
        _check(self._lib, st, "asmie_radix_cache_stats")
        return RadixStats(
            active_entries=int(c_st.active_entries),
            used_bytes=int(c_st.used_bytes),
            hits=int(c_st.hits),
            misses=int(c_st.misses),
            evictions=int(c_st.evictions),
            tokens_saved=int(c_st.tokens_saved),
        )


def generate(
    model_path: Union[str, os.PathLike],
    prompt: str,
    *,
    max_tokens: int = 64,
    temperature: float = 0.0,
    threads: int = 0,
    kv_dtype: Union[int, str] = DTYPE_F16,
    speculative: Union[int, str] = SPEC_NONE,
    json_mode: bool = False,
    on_token: Optional[Callable[[int, str], Optional[bool]]] = None,
) -> str:
    """One-liner convenience helper to load a model and generate text."""
    with AsmieModel(model_path) as model:
        with AsmieContext(
            model, threads=threads, kv_dtype=kv_dtype, speculative=speculative
        ) as ctx:
            return ctx.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=json_mode,
                on_token=on_token,
            )


def _resolve_dtype(v: Union[int, str]) -> int:
    if isinstance(v, int):
        return v
    key = v.strip().lower()
    if key not in _DTYPE_BY_NAME:
        raise ValueError(f"Unknown kv_dtype '{v}'; expected one of {sorted(_DTYPE_BY_NAME)}")
    return _DTYPE_BY_NAME[key]


def _resolve_spec(v: Union[int, str]) -> int:
    if isinstance(v, int):
        return v
    key = v.strip().lower()
    if key not in _SPEC_BY_NAME:
        raise ValueError(f"Unknown speculative mode '{v}'; expected one of {sorted(_SPEC_BY_NAME)}")
    return _SPEC_BY_NAME[key]


def _cli_main(argv: Sequence[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(
        prog="asmie.py",
        description="ASMIE zero-dependency Python ctypes binding CLI",
    )
    p.add_argument("--info", action="store_true", help="Print detected CPU & ISA capabilities")
    p.add_argument("--model", help="Path to GGUF / SafeTensors / ONNX / llama2.c / .asmie model")
    p.add_argument("--prompt", default="Hello ASMIE", help="Prompt text")
    p.add_argument("--max-tokens", type=int, default=32, help="Maximum tokens to generate")
    p.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    p.add_argument("--threads", type=int, default=0, help="Worker thread count (0 = auto)")
    p.add_argument("--kv-dtype", default="f16", help="KV cache dtype (f32|f16|i8|q8_0|q4_0)")
    p.add_argument("--speculative", default="off", help="Speculative decoding (off|ngram|layerskip)")
    p.add_argument("--json-mode", action="store_true", help="Enable RFC 8259 JSON constrained decoding")
    p.add_argument("--verify-sha256", action="store_true", help="Verify embedded .asmie SHA-256")
    args = p.parse_args(argv)

    info = cpu_info()
    if args.info or not args.model:
        print(f"ASMIE Python binding v{__version__}")
        print(f"  Arch    : {info.arch_name} ({info.num_cores} cores, vlen={info.vlen_bytes}B)")
        print(f"  ISA     : {', '.join(info.isa_features) or 'portable'}")
        if not args.model:
            return 0

    with AsmieModel(args.model, verify_sha256=args.verify_sha256) as model:
        print(
            f"Model: {args.model} ({model.format_name}, {model.weight_dtype}, "
            f"{model.n_layers}L x {model.hidden_size}D, vocab={model.vocab_size})"
        )
        with AsmieContext(
            model,
            threads=args.threads,
            kv_dtype=args.kv_dtype,
            speculative=args.speculative,
        ) as ctx:
            print(f"Backend: {ctx.backend_name}")
            ctx.generate(
                args.prompt,
                max_tokens=args.max_tokens,
                temperature=args.temp,
                json_mode=args.json_mode,
                on_token=lambda _tid, s: (sys.stdout.write(s), sys.stdout.flush(), True)[-1],
            )
            print()
            stats = ctx.perf()
            if stats.eval_tokens > 0:
                print(
                    f"[perf] eval={stats.eval_tokens} tok @ {stats.eval_tok_per_sec:.1f} tok/s | "
                    f"peak_ram={stats.peak_ram_bytes / 1024.0:.1f} KiB"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main(sys.argv[1:]))
