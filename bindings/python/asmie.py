#!/usr/bin/env python3
"""
ASMIE (Assembly Inference Engine) — Zero-Dependency Python 3 ctypes Binding.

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

__version__ = "0.1.0"
__all__ = [
    "AsmieError",
    "CpuInfo",
    "ModelConfig",
    "MemoryBudget",
    "PerfStats",
    "AsmieModel",
    "AsmieContext",
    "load_library",
    "cpu_info",
    "detect_isa",
    "isa_names",
    "dtype_name",
    "format_name",
    "generate",
    # Enums / Constants
    "OK",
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
    "SPEC_NONE",
    "SPEC_NGRAM",
    "SPEC_LAYERSKIP",
    "SPEC_DRAFT_MODEL",
    "ISA_PORTABLE",
]

# ============================================================================
# 1. Frozen ABI Constants (Synced with include/asmie/*.h)
# ============================================================================

OK = 0
ERR_OOM = -2
ERR_BOUNDS = -8
ERR_STATE = -10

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

# asmie_spec_mode_t
SPEC_NONE = 0
SPEC_NGRAM = 1
SPEC_LAYERSKIP = 2
SPEC_DRAFT_MODEL = 3

# asmie_io_flags
IO_FLAG_READONLY = 1 << 0
IO_FLAG_XIP = 1 << 1

# asmie_file_flags
FILE_FLAG_XIP_READY = 1 << 0
FILE_FLAG_LUT_PACKED = 1 << 1
FILE_FLAG_HAS_VOCAB = 1 << 2
FILE_FLAG_HAS_CRC32 = 1 << 3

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
ISA_WASM_SIMD128 = 1 << 36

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
}

_SPEC_BY_NAME = {
    "none": SPEC_NONE,
    "off": SPEC_NONE,
    "ngram": SPEC_NGRAM,
    "layerskip": SPEC_LAYERSKIP,
    "draft": SPEC_DRAFT_MODEL,
}

# ============================================================================
# 2. Exact C Struct Mirrors (ABI-Verified Against include/asmie/*.h)
# ============================================================================

_ASMIE_TOKEN_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_size_t,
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
    # Platform & ISA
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

    # Context & Memory Estimation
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


# ============================================================================
# 4. Pythonic Data Containers & Global Introspection Helpers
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


def detect_isa(lib: Optional[ctypes.CDLL] = None) -> int:
    c = lib or load_library()
    return int(c.asmie_cpu_detect_isa())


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


# ============================================================================
# 5. High-Level Model & Execution Context Classes
# ============================================================================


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
    ) -> None:
        self._ensure_open()
        st = self._lib.asmie_native_export_file(
            ctypes.byref(self._model),
            os.fsencode(str(out_path)),
            int(tensor_align),
            int(flags),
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


def generate(
    model_path: Union[str, os.PathLike],
    prompt: str,
    *,
    max_tokens: int = 64,
    temperature: float = 0.0,
    threads: int = 0,
    kv_dtype: Union[int, str] = DTYPE_F16,
    speculative: Union[int, str] = SPEC_NONE,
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
    args = p.parse_args(argv)

    info = cpu_info()
    if args.info or not args.model:
        print(f"ASMIE Python binding v{__version__}")
        print(f"  Arch    : {info.arch_name} ({info.num_cores} cores, vlen={info.vlen_bytes}B)")
        print(f"  ISA     : {', '.join(info.isa_features) or 'portable'}")
        if not args.model:
            return 0

    with AsmieModel(args.model) as model:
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
