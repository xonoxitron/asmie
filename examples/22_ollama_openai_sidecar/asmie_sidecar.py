#!/usr/bin/env python3
"""
ASMIE - Assembly Inference Engine v0.5.0
Example 22: Zero-Dependency Production OpenAI + Ollama + Kubernetes Sidecar

100% Python 3 standard library (ZERO pip packages, ZERO external frameworks).
Exposes three unified HTTP/1.1 API surfaces on a single lightweight process:

  1. OpenAI-Compatible API:
     - GET  /v1/models
     - POST /v1/chat/completions  (non-streaming, SSE `stream: true`,
                                   `response_format: {"type": "json_object"}`,
                                   and `tools[]` tool-call envelopes)
     - POST /v1/completions       (non-streaming and SSE `stream: true`)
     - POST /v1/embeddings        (L2-normalized embeddings via `asmie_ctx_get_embedding`
                                   when exported by libasmie, with automatic fallback)

  2. Ollama-Compatible API:
     - GET  /api/tags
     - POST /api/generate         (NDJSON `stream: true` default & `stream: false`)
     - POST /api/chat             (NDJSON `stream: true` default & `stream: false`, tools)
     - POST /api/show
     - GET  /api/version

  3. Ops / Kubernetes / Observability API:
     - GET  /healthz              (liveness probe)
     - GET  /readyz               (readiness probe with model SHA-256 & ISA)
     - GET  /metrics              (Prometheus text exposition format 0.0.4)

Inference Backend:
  - Primary: direct in-process `bindings/python/asmie.py` (`libasmie.{so,dylib,dll}`)
  - Fallback: subprocess `asmie-cli --json` (selectable via `--backend cli`)

Usage:
  python3 examples/22_ollama_openai_sidecar/asmie_sidecar.py --model model.asmie
  python3 examples/22_ollama_openai_sidecar/asmie_sidecar.py --selftest
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.parse
import uuid

SIDECAR_VERSION = "0.5.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11434
DEFAULT_SOCKET_TIMEOUT = 30.0
DEFAULT_MAX_BODY_BYTES = 1024 * 1024  # 1 MiB
DEFAULT_MAX_TOKENS_CAP = 512
CTX_FLAG_TURBOQUANT_KV = 1 << 2
VALID_KV_TYPES = ("f32", "f16", "i8", "q8_0", "q4_0", "turboquant")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PY_BINDINGS_DIR = REPO_ROOT / "bindings" / "python"
if PY_BINDINGS_DIR.is_dir() and str(PY_BINDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(PY_BINDINGS_DIR))


def _utc_iso_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    norm_sq = 0.0
    for v in vec:
        norm_sq += float(v) * float(v)
    if norm_sq <= 1e-12:
        if not vec:
            return []
        inv = 1.0 / math.sqrt(float(len(vec)))
        return [inv for _ in vec]
    inv = 1.0 / math.sqrt(norm_sq)
    return [float(v) * inv for v in vec]


def _escape_prom_label(val: str) -> str:
    return val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


# ============================================================================
# 1. Thread-Safe Prometheus Metrics Registry
# ============================================================================


class MetricsRegistry:
    """Zero-dependency Prometheus text exposition registry (v0.0.4)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.start_monotonic = time.monotonic()
        self.requests_total: Dict[Tuple[str, str, str], int] = {}
        self.request_errors_total: Dict[Tuple[str, str], int] = {}
        self.tokens_generated_total = 0
        self.prompt_tokens_total = 0
        self.embeddings_total = 0
        self.duration_seconds_sum = 0.0
        self.duration_seconds_count = 0
        self.active_requests = 0

    def inc_active(self) -> None:
        with self._lock:
            self.active_requests += 1

    def dec_active(self) -> None:
        with self._lock:
            if self.active_requests > 0:
                self.active_requests -= 1

    def record_request(
        self,
        endpoint: str,
        method: str,
        status_code: int,
        duration_s: float,
    ) -> None:
        st_str = str(status_code)
        with self._lock:
            key = (endpoint, method, st_str)
            self.requests_total[key] = self.requests_total.get(key, 0) + 1
            if status_code >= 400:
                ekey = (endpoint, st_str)
                self.request_errors_total[ekey] = self.request_errors_total.get(ekey, 0) + 1
            self.duration_seconds_sum += max(0.0, float(duration_s))
            self.duration_seconds_count += 1

    def record_tokens(self, prompt_tokens: int, generated_tokens: int) -> None:
        with self._lock:
            self.prompt_tokens_total += max(0, int(prompt_tokens))
            self.tokens_generated_total += max(0, int(generated_tokens))

    def record_embeddings(self, count: int) -> None:
        with self._lock:
            self.embeddings_total += max(0, int(count))

    def uptime_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.start_monotonic)

    def render_prometheus(self, info: Dict[str, Any], ready: bool) -> str:
        lines: List[str] = []
        with self._lock:
            uptime = max(0.0, time.monotonic() - self.start_monotonic)
            lines.append("# HELP asmie_ready Readiness indicator (1=ready, 0=not ready).")
            lines.append("# TYPE asmie_ready gauge")
            lines.append(f"asmie_ready {1 if ready else 0}")

            lines.append("# HELP asmie_uptime_seconds Sidecar process uptime in seconds.")
            lines.append("# TYPE asmie_uptime_seconds gauge")
            lines.append(f"asmie_uptime_seconds {uptime:.6f}")

            lines.append("# HELP asmie_active_requests In-flight HTTP requests.")
            lines.append("# TYPE asmie_active_requests gauge")
            lines.append(f"asmie_active_requests {self.active_requests}")

            m_labels = (
                f'model="{_escape_prom_label(str(info.get("model_name", "unknown")))}",'
                f'format="{_escape_prom_label(str(info.get("format", "unknown")))}",'
                f'dtype="{_escape_prom_label(str(info.get("weight_dtype", "unknown")))}",'
                f'backend="{_escape_prom_label(str(info.get("backend", "unknown")))}",'
                f'sha256="{_escape_prom_label(str(info.get("sha256", ""))[:16])}"'
            )
            lines.append("# HELP asmie_model_info Static metadata for the loaded model.")
            lines.append("# TYPE asmie_model_info gauge")
            lines.append(f"asmie_model_info{{{m_labels}}} 1")

            lines.append("# HELP asmie_requests_total Total HTTP requests handled.")
            lines.append("# TYPE asmie_requests_total counter")
            for (ep, method, status), cnt in sorted(self.requests_total.items()):
                lines.append(
                    f'asmie_requests_total{{endpoint="{_escape_prom_label(ep)}",'
                    f'method="{_escape_prom_label(method)}",'
                    f'status="{_escape_prom_label(status)}"}} {cnt}'
                )

            lines.append("# HELP asmie_request_errors_total Total HTTP 4xx/5xx responses.")
            lines.append("# TYPE asmie_request_errors_total counter")
            for (ep, status), cnt in sorted(self.request_errors_total.items()):
                lines.append(
                    f'asmie_request_errors_total{{endpoint="{_escape_prom_label(ep)}",'
                    f'status="{_escape_prom_label(status)}"}} {cnt}'
                )

            lines.append("# HELP asmie_prompt_tokens_total Total prompt tokens evaluated.")
            lines.append("# TYPE asmie_prompt_tokens_total counter")
            lines.append(f"asmie_prompt_tokens_total {self.prompt_tokens_total}")

            lines.append("# HELP asmie_tokens_generated_total Total generated tokens emitted.")
            lines.append("# TYPE asmie_tokens_generated_total counter")
            lines.append(f"asmie_tokens_generated_total {self.tokens_generated_total}")

            lines.append("# HELP asmie_embeddings_total Total embedding vectors computed.")
            lines.append("# TYPE asmie_embeddings_total counter")
            lines.append(f"asmie_embeddings_total {self.embeddings_total}")

            lines.append("# HELP asmie_request_duration_seconds_sum Cumulative HTTP latency.")
            lines.append("# TYPE asmie_request_duration_seconds_sum counter")
            lines.append(f"asmie_request_duration_seconds_sum {self.duration_seconds_sum:.6f}")

            lines.append("# HELP asmie_request_duration_seconds_count Total timed requests.")
            lines.append("# TYPE asmie_request_duration_seconds_count counter")
            lines.append(f"asmie_request_duration_seconds_count {self.duration_seconds_count}")

        return "\n".join(lines) + "\n"


# ============================================================================
# 2. Inference Backends: In-Process `bindings/python/asmie.py` & `asmie-cli`
# ============================================================================


class GenerationResult:
    """Normalized output from a single ASMIE generation call."""

    def __init__(
        self,
        text: str,
        prompt_tokens: int,
        completion_tokens: int,
        prompt_ns: int,
        eval_ns: int,
        finish_reason: str = "stop",
    ) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.prompt_ns = prompt_ns
        self.eval_ns = eval_ns
        self.finish_reason = finish_reason


class BaseAsmieBackend:
    """Abstract interface shared by ctypes and CLI inference backends."""

    def info(self) -> Dict[str, Any]:
        raise NotImplementedError

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: int = 42,
        json_mode: bool = False,
        stop_seqs: Optional[Sequence[str]] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> GenerationResult:
        raise NotImplementedError

    def embed(self, texts: Sequence[str]) -> Tuple[List[List[float]], int]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class _CAsmieLora(ctypes.Structure):
    """Exact mirror of `asmie_lora_t` (include/asmie/asmie_frontier.h v0.4.0)."""

    _fields_ = [
        ("n_layers", ctypes.c_uint32),
        ("rank", ctypes.c_uint32),
        ("alpha", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("hidden_size", ctypes.c_uint32),
        ("kv_dim", ctypes.c_uint32),
        ("ffn_dim", ctypes.c_uint32),
        ("layers", ctypes.c_void_p),
        ("blob_alloc", ctypes.c_void_p),
        ("blob_bytes", ctypes.c_size_t),
        ("sha256", ctypes.c_uint8 * 32),
    ]


class _CAsmieRadixCfg(ctypes.Structure):
    """Exact mirror of `asmie_radix_cfg_t` (include/asmie/asmie_accel.h v0.5.0)."""

    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("max_entries", ctypes.c_uint32),
        ("max_bytes", ctypes.c_size_t),
        ("min_prefix_len", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class CtypesBackend(BaseAsmieBackend):
    """High-performance in-process backend via `bindings/python/asmie.py`."""

    def __init__(
        self,
        model_path: str,
        *,
        model_name: str,
        threads: int = 0,
        kv_dtype: str = "f32",
        kv_type: Optional[str] = None,
        lora_path: Optional[str] = None,
        zeroize: bool = False,
        verify_sha256: bool = False,
        lib_path: Optional[str] = None,
    ) -> None:
        import asmie as asmie_py  # type: ignore

        self._asmie = asmie_py
        self._lock = threading.Lock()
        self._zeroize = bool(zeroize)
        self._model_path = str(Path(model_path).resolve())
        self._model_name = model_name
        eff_kv = (kv_type or kv_dtype or "f32").strip().lower()
        self._kv_type = eff_kv
        self._turboquant_kv = eff_kv == "turboquant"
        self._lora_path = str(Path(lora_path).resolve()) if lora_path else None
        self._lora_obj: Optional[_CAsmieLora] = None
        self._lora_attached = False

        # v0.5.0 acceleration handles (optional, graceful fallback to v0.4.1)
        self._tok_index_obj: Any = None
        self._tok_index_ptr: Optional[ctypes.c_void_p] = None
        self._json_gcache_obj: Any = None
        self._json_gcache_ptr: Optional[ctypes.c_void_p] = None
        self._json_gcache_attempted = False
        self._radix_obj: Any = None
        self._radix_ptr: Optional[ctypes.c_void_p] = None
        self._radix_min_prefix = 16

        self._model = asmie_py.AsmieModel(
            self._model_path,
            verify_crc=True,
            verify_sha256=verify_sha256,
            lib_path=lib_path,
        )
        sink_len = 4 if self._model.max_seq_len >= 16 else 0
        c_kv_dtype = "f32" if self._turboquant_kv else eff_kv
        ctx_kwargs: Dict[str, Any] = {
            "threads": threads,
            "kv_dtype": c_kv_dtype,
            "kv_sink_len": sink_len,
            "max_batch_tokens": 32,
            "zeroize_on_free": zeroize,
        }
        if self._turboquant_kv:
            # Support v0.4.0 bindings kwarg when present, otherwise fall back cleanly
            try:
                self._ctx = asmie_py.AsmieContext(
                    self._model, turboquant_kv=True, **ctx_kwargs
                )
            except TypeError:
                self._ctx = asmie_py.AsmieContext(self._model, **ctx_kwargs)
                self._apply_turboquant_ctx_recreate(
                    asmie_py, threads=threads, sink_len=sink_len, zeroize=zeroize
                )
        else:
            self._ctx = asmie_py.AsmieContext(self._model, **ctx_kwargs)

        self._lib = self._model._lib  # pylint: disable=protected-access
        self._has_ctx_get_embedding = hasattr(self._lib, "asmie_ctx_get_embedding")
        if self._has_ctx_get_embedding:
            self._lib.asmie_ctx_get_embedding.argtypes = [
                ctypes.POINTER(asmie_py._CAsmieCtx),  # pylint: disable=protected-access
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            self._lib.asmie_ctx_get_embedding.restype = ctypes.c_int

        self._init_v5_accelerators()

        if self._lora_path:
            self._attach_lora_file(self._lora_path)

        self._cpu = asmie_py.cpu_info(self._lib)
        self._sha256 = self._model.sha256()
        self._file_size = os.path.getsize(self._model_path)
        self._mtime_iso = datetime.datetime.fromtimestamp(
            os.path.getmtime(self._model_path), tz=datetime.timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _init_v5_accelerators(self) -> None:
        """Wire v0.5.0 AsmieTokIndex, AsmieRadixCache & AsmieGrammarCache when available."""
        asmie_py = self._asmie
        lib = self._lib

        # 1. O(1) Hash/Min-Heap Tokenizer Index
        if hasattr(asmie_py, "AsmieTokIndex"):
            try:
                self._tok_index_obj = asmie_py.AsmieTokIndex(self._model)
                if hasattr(self._ctx, "set_tok_index"):
                    self._ctx.set_tok_index(self._tok_index_obj)
            except Exception:
                self._tok_index_obj = None
        elif (
            hasattr(lib, "asmie_tok_index_create")
            and hasattr(lib, "asmie_tok_index_destroy")
            and hasattr(lib, "asmie_tokenize_indexed")
        ):
            try:
                lib.asmie_tok_index_create.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(asmie_py._CAsmieTokenizer),  # pylint: disable=protected-access
                ]
                lib.asmie_tok_index_create.restype = ctypes.c_int
                lib.asmie_tok_index_destroy.argtypes = [ctypes.c_void_p]
                lib.asmie_tok_index_destroy.restype = None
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
                ptr = ctypes.c_void_p()
                st = lib.asmie_tok_index_create(
                    ctypes.byref(ptr),
                    ctypes.byref(self._model._model.tokenizer),  # pylint: disable=protected-access
                )
                if st == 0 and ptr.value:
                    self._tok_index_ptr = ptr
                    if hasattr(lib, "asmie_ctx_set_tok_index"):
                        lib.asmie_ctx_set_tok_index.argtypes = [
                            ctypes.POINTER(asmie_py._CAsmieCtx),  # pylint: disable=protected-access
                            ctypes.c_void_p,
                        ]
                        lib.asmie_ctx_set_tok_index.restype = ctypes.c_int
                        lib.asmie_ctx_set_tok_index(
                            self._ctx._ctx_ptr, ptr  # pylint: disable=protected-access
                        )
            except Exception:
                self._tok_index_ptr = None

        # 2. Native Token-ID Radix Prefix Cache (disabled when --zeroize scrubs KV)
        if not self._zeroize:
            if hasattr(asmie_py, "AsmieRadixCache"):
                try:
                    self._radix_obj = asmie_py.AsmieRadixCache()
                except Exception:
                    self._radix_obj = None
            elif (
                hasattr(lib, "asmie_radix_cfg_default")
                and hasattr(lib, "asmie_radix_cache_create")
                and hasattr(lib, "asmie_radix_cache_destroy")
                and hasattr(lib, "asmie_radix_cache_insert")
                and hasattr(lib, "asmie_radix_cache_restore")
            ):
                try:
                    lib.asmie_radix_cfg_default.argtypes = []
                    lib.asmie_radix_cfg_default.restype = _CAsmieRadixCfg
                    lib.asmie_radix_cache_create.argtypes = [
                        ctypes.POINTER(ctypes.c_void_p),
                        ctypes.POINTER(_CAsmieRadixCfg),
                    ]
                    lib.asmie_radix_cache_create.restype = ctypes.c_int
                    lib.asmie_radix_cache_destroy.argtypes = [ctypes.c_void_p]
                    lib.asmie_radix_cache_destroy.restype = None
                    lib.asmie_radix_cache_insert.argtypes = [
                        ctypes.c_void_p,
                        ctypes.POINTER(asmie_py._CAsmieCtx),  # pylint: disable=protected-access
                        ctypes.POINTER(ctypes.c_int32),
                        ctypes.c_size_t,
                    ]
                    lib.asmie_radix_cache_insert.restype = ctypes.c_int
                    lib.asmie_radix_cache_restore.argtypes = [
                        ctypes.c_void_p,
                        ctypes.POINTER(asmie_py._CAsmieCtx),  # pylint: disable=protected-access
                        ctypes.POINTER(ctypes.c_int32),
                        ctypes.c_size_t,
                        ctypes.POINTER(ctypes.c_size_t),
                    ]
                    lib.asmie_radix_cache_restore.restype = ctypes.c_int

                    rcfg = lib.asmie_radix_cfg_default()
                    self._radix_min_prefix = max(4, int(rcfg.min_prefix_len))
                    rptr = ctypes.c_void_p()
                    if lib.asmie_radix_cache_create(ctypes.byref(rptr), ctypes.byref(rcfg)) == 0 and rptr.value:
                        self._radix_ptr = rptr
                except Exception:
                    self._radix_ptr = None

    def _ensure_json_grammar_cache(self) -> None:
        """Lazily compile & attach precomputed JSON bitset cache on first JSON request."""
        if self._json_gcache_attempted:
            return
        self._json_gcache_attempted = True
        asmie_py = self._asmie
        lib = self._lib

        if hasattr(asmie_py, "AsmieGrammarCache"):
            try:
                self._json_gcache_obj = asmie_py.AsmieGrammarCache.json(self._model)
                if hasattr(self._ctx, "set_grammar_cache"):
                    self._ctx.set_grammar_cache(self._json_gcache_obj)
                return
            except Exception:
                self._json_gcache_obj = None

        if (
            hasattr(lib, "asmie_grammar_cache_create")
            and hasattr(lib, "asmie_grammar_cache_destroy")
            and hasattr(lib, "asmie_ctx_set_grammar_cache")
        ):
            try:
                lib.asmie_grammar_cache_create.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.POINTER(asmie_py._CAsmieTokenizer),  # pylint: disable=protected-access
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                ]
                lib.asmie_grammar_cache_create.restype = ctypes.c_int
                lib.asmie_grammar_cache_destroy.argtypes = [ctypes.c_void_p]
                lib.asmie_grammar_cache_destroy.restype = None
                lib.asmie_ctx_set_grammar_cache.argtypes = [
                    ctypes.POINTER(asmie_py._CAsmieCtx),  # pylint: disable=protected-access
                    ctypes.c_void_p,
                ]
                lib.asmie_ctx_set_grammar_cache.restype = ctypes.c_int
                gptr = ctypes.c_void_p()
                st = lib.asmie_grammar_cache_create(
                    ctypes.byref(gptr),
                    ctypes.byref(self._model._model.tokenizer),  # pylint: disable=protected-access
                    asmie_py.GRAMMAR_JSON,
                    None,
                    0,
                )
                if st == 0 and gptr.value:
                    self._json_gcache_ptr = gptr
                    lib.asmie_ctx_set_grammar_cache(
                        self._ctx._ctx_ptr, gptr  # pylint: disable=protected-access
                    )
            except Exception:
                self._json_gcache_ptr = None

    def _tokenize_once(self, text: str, *, add_bos: bool = True) -> List[int]:
        """Single-pass tokenization via O(1) AsmieTokIndex when available."""
        if self._tok_index_obj is not None and hasattr(self._tok_index_obj, "tokenize"):
            return list(self._tok_index_obj.tokenize(text, add_bos=add_bos))
        if self._tok_index_ptr is not None and self._tok_index_ptr.value:
            raw = text.encode("utf-8")
            cap = max(len(raw) + 16, 64)
            for _ in range(4):
                buf = (ctypes.c_int32 * cap)()
                out_count = ctypes.c_size_t(0)
                st = self._lib.asmie_tokenize_indexed(
                    self._tok_index_ptr,
                    raw,
                    len(raw),
                    buf,
                    cap,
                    ctypes.byref(out_count),
                    bool(add_bos),
                )
                if st == 0:
                    return [int(buf[i]) for i in range(out_count.value)]
                if st not in (self._asmie.ERR_BOUNDS, self._asmie.ERR_OOM):
                    break
                cap = max(out_count.value + 16, cap * 2 + 32)
        return self._model.tokenize(text, add_bos=add_bos)

    def _radix_try_restore(self, prefix_tokens: Sequence[int]) -> int:
        """Restore longest cached KV prefix (< full prompt so final token emits logits)."""
        if self._zeroize or len(prefix_tokens) < self._radix_min_prefix:
            return 0
        if self._radix_obj is not None and hasattr(self._radix_obj, "restore"):
            try:
                matched = int(self._radix_obj.restore(self._ctx, prefix_tokens))
                return matched if 0 < matched <= len(prefix_tokens) else 0
            except Exception:
                return 0
        if self._radix_ptr is not None and self._radix_ptr.value:
            try:
                n = len(prefix_tokens)
                arr = (ctypes.c_int32 * n)(*(int(t) for t in prefix_tokens))
                matched_c = ctypes.c_size_t(0)
                st = self._lib.asmie_radix_cache_restore(
                    self._radix_ptr,
                    self._ctx._ctx_ptr,  # pylint: disable=protected-access
                    arr,
                    n,
                    ctypes.byref(matched_c),
                )
                if st == 0 and 0 < matched_c.value <= n:
                    return int(matched_c.value)
            except Exception:
                return 0
        return 0

    def _radix_try_insert(self, tokens: Sequence[int]) -> None:
        """Insert evaluated KV prefix into the native Radix prefix cache."""
        if self._zeroize or len(tokens) < self._radix_min_prefix:
            return
        if self._radix_obj is not None and hasattr(self._radix_obj, "insert"):
            try:
                self._radix_obj.insert(self._ctx, tokens)
            except Exception:
                pass
            return
        if self._radix_ptr is not None and self._radix_ptr.value:
            try:
                n = len(tokens)
                arr = (ctypes.c_int32 * n)(*(int(t) for t in tokens))
                self._lib.asmie_radix_cache_insert(
                    self._radix_ptr,
                    self._ctx._ctx_ptr,  # pylint: disable=protected-access
                    arr,
                    n,
                )
            except Exception:
                pass

    def _apply_turboquant_ctx_recreate(
        self,
        asmie_py: Any,
        *,
        threads: int,
        sink_len: int,
        zeroize: bool,
    ) -> None:
        """Recreate underlying C context with ASMIE_CTX_FLAG_TURBOQUANT_KV set."""
        lib = self._model._lib  # pylint: disable=protected-access
        params = lib.asmie_ctx_default_params()
        params.max_batch_tokens = 32
        params.n_threads = int(threads)
        params.kv_dtype = asmie_py.DTYPE_F32
        params.kv_sink_len = int(sink_len)
        params.flags = CTX_FLAG_TURBOQUANT_KV | (
            asmie_py.CTX_FLAG_ZEROIZE_ON_FREE if zeroize else 0
        )
        new_ptr = ctypes.POINTER(asmie_py._CAsmieCtx)()  # pylint: disable=protected-access
        st = lib.asmie_ctx_create(
            ctypes.byref(new_ptr),
            ctypes.byref(self._model._model),  # pylint: disable=protected-access
            ctypes.byref(params),
        )
        if st == 0 and new_ptr:
            old_ptr = self._ctx._ctx_ptr  # pylint: disable=protected-access
            self._ctx._ctx_ptr = new_ptr  # pylint: disable=protected-access
            if old_ptr:
                lib.asmie_ctx_destroy(old_ptr)

    def _attach_lora_file(self, lora_path: str) -> None:
        if not (
            hasattr(self._lib, "asmie_lora_load_file")
            and hasattr(self._lib, "asmie_ctx_attach_lora")
            and hasattr(self._lib, "asmie_lora_free")
        ):
            raise RuntimeError(
                "Loaded libasmie does not export v0.4.0 LoRA symbols; rebuild with `make shared`"
            )
        self._lib.asmie_lora_load_file.argtypes = [
            ctypes.POINTER(_CAsmieLora),
            ctypes.c_char_p,
            ctypes.c_void_p,
        ]
        self._lib.asmie_lora_load_file.restype = ctypes.c_int
        self._lib.asmie_ctx_attach_lora.argtypes = [
            ctypes.POINTER(self._asmie._CAsmieCtx),  # pylint: disable=protected-access
            ctypes.POINTER(_CAsmieLora),
        ]
        self._lib.asmie_ctx_attach_lora.restype = ctypes.c_int
        self._lib.asmie_lora_free.argtypes = [ctypes.POINTER(_CAsmieLora)]
        self._lib.asmie_lora_free.restype = None
        if hasattr(self._lib, "asmie_ctx_detach_lora"):
            self._lib.asmie_ctx_detach_lora.argtypes = [
                ctypes.POINTER(self._asmie._CAsmieCtx)  # pylint: disable=protected-access
            ]
            self._lib.asmie_ctx_detach_lora.restype = None

        lora = _CAsmieLora()
        st = self._lib.asmie_lora_load_file(
            ctypes.byref(lora), os.fsencode(lora_path), None
        )
        if st != 0:
            raise RuntimeError(f"asmie_lora_load_file({lora_path}) failed with status {st}")
        st = self._lib.asmie_ctx_attach_lora(
            self._ctx._ctx_ptr, ctypes.byref(lora)  # pylint: disable=protected-access
        )
        if st != 0:
            self._lib.asmie_lora_free(ctypes.byref(lora))
            raise RuntimeError(f"asmie_ctx_attach_lora({lora_path}) failed with status {st}")
        self._lora_obj = lora
        self._lora_attached = True

    def info(self) -> Dict[str, Any]:
        cfg = self._model.config
        return {
            "mode": "ctypes",
            "model_name": self._model_name,
            "model_path": self._model_path,
            "format": self._model.format_name,
            "weight_dtype": self._model.weight_dtype,
            "backend": self._ctx.backend_name,
            "arch": cfg.arch,
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "max_seq_len": cfg.max_seq_len,
            "sha256": self._sha256,
            "size_bytes": self._file_size,
            "modified_at": self._mtime_iso,
            "cpu_arch": self._cpu.arch_name,
            "isa_features": list(self._cpu.isa_features),
            "native_embedding_api": self._has_ctx_get_embedding,
            "tok_index_active": bool(self._tok_index_obj is not None or self._tok_index_ptr is not None),
            "radix_cache_active": bool(self._radix_obj is not None or self._radix_ptr is not None),
            "grammar_cache_active": bool(self._json_gcache_obj is not None or self._json_gcache_ptr is not None),
            "kv_type": self._kv_type,
            "lora_attached": self._lora_attached,
            "lora_path": self._lora_path or "",
        }

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: int = 42,
        json_mode: bool = False,
        stop_seqs: Optional[Sequence[str]] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> GenerationResult:
        stops = [s for s in (stop_seqs or []) if s]
        max_stop_len = max((len(s) for s in stops), default=0)
        with self._lock:
            if json_mode:
                self._ensure_json_grammar_cache()

            t0 = time.monotonic_ns()
            # Tokenize ONCE via O(1) AsmieTokIndex (eliminates redundant double-tokenization!)
            prompt_ids = self._tokenize_once(prompt, add_bos=True)
            prompt_count = max(1, len(prompt_ids))

            # Attempt O(prefix_len) Radix KV prefix restore; otherwise reset KV cleanly
            matched = (
                self._radix_try_restore(prompt_ids[:-1])
                if len(prompt_ids) > self._radix_min_prefix
                else 0
            )
            if matched > 0:
                eval_ids = prompt_ids[matched:]
            else:
                self._ctx.reset_kv()
                eval_ids = prompt_ids

            acc_parts: List[str] = []
            stop_window = ""
            gen_count = 0
            stopped_by_seq = False

            def _cb(_tok_id: int, piece: str) -> bool:
                nonlocal gen_count, stopped_by_seq, stop_window
                gen_count += 1
                acc_parts.append(piece)
                if stops:
                    # O(L_stop) incremental sliding-window stop match (eliminates O(T^2) join!)
                    stop_window = (stop_window + piece) if max_stop_len > 1 else piece
                    for st in stops:
                        if st in stop_window:
                            stopped_by_seq = True
                            return False
                    if max_stop_len > 1 and len(stop_window) >= max_stop_len:
                        stop_window = stop_window[-(max_stop_len - 1) :]
                if on_token is not None and piece:
                    on_token(piece)
                return True

            t_gen0 = time.monotonic_ns()
            gen_ids = self._ctx.generate_tokens(
                eval_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                json_mode=json_mode,
                on_token=_cb,
            )
            t1 = time.monotonic_ns()
            perf = self._ctx.perf()
            if not self._zeroize and len(prompt_ids) >= self._radix_min_prefix:
                kv_seq = list(prompt_ids) + (list(gen_ids[:-1]) if len(gen_ids) > 1 else [])
                self._radix_try_insert(kv_seq)
            if self._zeroize:
                self._ctx.zeroize()

        raw_text = "".join(acc_parts)
        if stopped_by_seq and stops:
            cut_idx = -1
            for st in stops:
                idx = raw_text.find(st)
                if idx >= 0 and (cut_idx < 0 or idx < cut_idx):
                    cut_idx = idx
            if cut_idx >= 0:
                raw_text = raw_text[:cut_idx]
            finish_reason = "stop"
        elif gen_count >= max_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        prompt_ns = int(perf.prompt_time_ns) if perf.prompt_time_ns > 0 else max(1, t_gen0 - t0)
        eval_ns = int(perf.eval_time_ns) if perf.eval_time_ns > 0 else max(1, t1 - t_gen0)
        return GenerationResult(
            text=raw_text,
            prompt_tokens=prompt_count,
            completion_tokens=gen_count,
            prompt_ns=prompt_ns,
            eval_ns=eval_ns,
            finish_reason=finish_reason,
        )

    def embed(self, texts: Sequence[str]) -> Tuple[List[List[float]], int]:
        vectors: List[List[float]] = []
        total_tokens = 0
        with self._lock:
            hidden_dim = self._model.hidden_size
            for text in texts:
                self._ctx.reset_kv()
                ids = self._tokenize_once(text, add_bos=True)
                if not ids:
                    ids = [1]
                max_ctx = max(1, self._model.max_seq_len)
                if len(ids) > max_ctx:
                    ids = ids[:max_ctx]
                total_tokens += len(ids)
                logits = self._ctx.eval_batch(ids, 0)
                vec: Optional[List[float]] = None
                if self._has_ctx_get_embedding and hidden_dim > 0:
                    buf = (ctypes.c_float * hidden_dim)()
                    out_dim = ctypes.c_uint32(0)
                    st = self._lib.asmie_ctx_get_embedding(
                        self._ctx._ctx_ptr,  # pylint: disable=protected-access
                        buf,
                        hidden_dim,
                        ctypes.byref(out_dim),
                    )
                    if st == 0 and out_dim.value > 0:
                        vec = [float(buf[i]) for i in range(int(out_dim.value))]
                if vec is None:
                    vec = _l2_normalize(logits)
                else:
                    vec = _l2_normalize(vec)
                vectors.append(vec)
                if self._zeroize:
                    self._ctx.zeroize()
        return vectors, total_tokens

    def close(self) -> None:
        with self._lock:
            try:
                if self._lora_attached and self._lora_obj is not None:
                    if hasattr(self._lib, "asmie_ctx_detach_lora") and self._ctx._ctx_ptr:
                        self._lib.asmie_ctx_detach_lora(self._ctx._ctx_ptr)
                    self._lib.asmie_lora_free(ctypes.byref(self._lora_obj))
                    self._lora_obj = None
                    self._lora_attached = False
                if self._radix_obj is not None and hasattr(self._radix_obj, "close"):
                    self._radix_obj.close()
                    self._radix_obj = None
                elif self._radix_ptr is not None and self._radix_ptr.value:
                    self._lib.asmie_radix_cache_destroy(self._radix_ptr)
                    self._radix_ptr = None
                if self._json_gcache_obj is not None and hasattr(self._json_gcache_obj, "close"):
                    self._json_gcache_obj.close()
                    self._json_gcache_obj = None
                elif self._json_gcache_ptr is not None and self._json_gcache_ptr.value:
                    if hasattr(self._lib, "asmie_ctx_set_grammar_cache") and self._ctx._ctx_ptr:
                        self._lib.asmie_ctx_set_grammar_cache(self._ctx._ctx_ptr, None)
                    self._lib.asmie_grammar_cache_destroy(self._json_gcache_ptr)
                    self._json_gcache_ptr = None
                if self._tok_index_obj is not None and hasattr(self._tok_index_obj, "close"):
                    self._tok_index_obj.close()
                    self._tok_index_obj = None
                elif self._tok_index_ptr is not None and self._tok_index_ptr.value:
                    if hasattr(self._lib, "asmie_ctx_set_tok_index") and self._ctx._ctx_ptr:
                        self._lib.asmie_ctx_set_tok_index(self._ctx._ctx_ptr, None)
                    self._lib.asmie_tok_index_destroy(self._tok_index_ptr)
                    self._tok_index_ptr = None
                self._ctx.close()
            finally:
                self._model.close()


class CliBackend(BaseAsmieBackend):
    """Subprocess fallback backend driving `asmie-cli --json`."""

    def __init__(
        self,
        model_path: str,
        *,
        model_name: str,
        threads: int = 0,
        kv_dtype: str = "f32",
        kv_type: Optional[str] = None,
        lora_path: Optional[str] = None,
        zeroize: bool = False,
        verify_sha256: bool = False,
        cli_path: Optional[str] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._model_path = str(Path(model_path).resolve())
        self._model_name = model_name
        self._threads = int(threads)
        self._kv_type = (kv_type or kv_dtype or "f32").strip().lower()
        self._kv_dtype = "f32" if self._kv_type == "turboquant" else self._kv_type
        self._lora_path = str(Path(lora_path).resolve()) if lora_path else None
        self._zeroize = bool(zeroize)
        self._verify_sha256 = bool(verify_sha256)
        self._cli = self._find_cli(cli_path)
        self._file_size = os.path.getsize(self._model_path)
        self._mtime_iso = datetime.datetime.fromtimestamp(
            os.path.getmtime(self._model_path), tz=datetime.timezone.utc
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._meta = self._probe_info()

    @staticmethod
    def _find_cli(explicit: Optional[str]) -> str:
        candidates: List[str] = []
        if explicit:
            candidates.append(explicit)
        env_cli = os.environ.get("ASMIE_CLI_PATH")
        if env_cli:
            candidates.append(env_cli)
        candidates.extend(
            [
                str(REPO_ROOT / "build" / "native" / "asmie-cli"),
                str(REPO_ROOT / "build" / "native" / "asmie-cli.exe"),
                str(REPO_ROOT / "build" / "cmake" / "asmie-cli"),
            ]
        )
        which_cli = shutil.which("asmie-cli")
        if which_cli:
            candidates.append(which_cli)
        for cand in candidates:
            if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        raise FileNotFoundError(
            "Could not locate `asmie-cli`. Build with `make cli` or pass --cli-path."
        )

    def _run_cli(self, args: Sequence[str], timeout: float = 120.0) -> Dict[str, Any]:
        proc = subprocess.run(
            [self._cli, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"asmie-cli exited {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
            )
        return json.loads(proc.stdout)

    def _probe_info(self) -> Dict[str, Any]:
        args = ["--model", self._model_path, "--info", "--json"]
        if self._verify_sha256:
            args.extend(["--verify-sha256", "embedded"])
        data = self._run_cli(args)
        m = data.get("model", {})
        c = data.get("cpu", data.get("host", {}))
        sha = str(m.get("sha256", ""))
        if not sha:
            hobj = hashlib.sha256()
            with open(self._model_path, "rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    hobj.update(chunk)
            sha = hobj.hexdigest()
        return {
            "mode": "cli",
            "model_name": self._model_name,
            "model_path": self._model_path,
            "format": str(m.get("format", "unknown")),
            "weight_dtype": str(m.get("weight_dtype", "unknown")),
            "backend": str(c.get("active_backend", c.get("arch", "asmie-cli"))),
            "arch": str(m.get("arch", "unknown")),
            "vocab_size": int(m.get("vocab_size", 64)),
            "hidden_size": int(m.get("hidden_size", 64)),
            "intermediate_size": int(m.get("intermediate_size", 128)),
            "n_layers": int(m.get("n_layers", 1)),
            "n_heads": int(m.get("n_heads", 1)),
            "n_kv_heads": int(m.get("n_kv_heads", 1)),
            "max_seq_len": int(m.get("max_seq_len", 64)),
            "sha256": sha,
            "size_bytes": self._file_size,
            "modified_at": self._mtime_iso,
            "cpu_arch": str(c.get("arch", "unknown")),
            "isa_features": list(c.get("isa_features", c.get("isa", []))),
            "native_embedding_api": False,
            "kv_type": self._kv_type,
            "lora_attached": bool(self._lora_path),
            "lora_path": self._lora_path or "",
        }

    def info(self) -> Dict[str, Any]:
        return dict(self._meta)

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 40,
        top_p: float = 0.95,
        seed: int = 42,
        json_mode: bool = False,
        stop_seqs: Optional[Sequence[str]] = None,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> GenerationResult:
        args = [
            "--model",
            self._model_path,
            "--prompt",
            prompt,
            "--max-tokens",
            str(max_tokens),
            "--temp",
            f"{temperature:.6f}",
            "--top-k",
            str(top_k),
            "--top-p",
            f"{top_p:.6f}",
            "--seed",
            str(seed),
            "--threads",
            str(self._threads),
            "--kv-dtype",
            self._kv_dtype,
            "--json",
        ]
        if self._kv_type == "turboquant":
            args.extend(["--kv-type", "turboquant"])
        if self._lora_path:
            args.extend(["--lora", self._lora_path])
        if json_mode:
            args.append("--json-mode")
        if self._zeroize:
            args.append("--zeroize")

        t0 = time.monotonic_ns()
        with self._lock:
            out = self._run_cli(args)
        t1 = time.monotonic_ns()

        text = str(out.get("output", out.get("text", "")))
        stops = [s for s in (stop_seqs or []) if s]
        stopped = False
        for st in stops:
            idx = text.find(st)
            if idx >= 0:
                text = text[:idx]
                stopped = True

        if on_token is not None and text:
            step = max(1, len(text) // max(1, min(len(text), 8)))
            for i in range(0, len(text), step):
                on_token(text[i : i + step])

        p_toks = int(out.get("prompt_tokens", max(1, len(prompt.split()))))
        e_toks = int(out.get("tokens_generated", out.get("eval_tokens", max(1, len(text)))))
        ttft_ms = float(out.get("ttft_ms", 0.0))
        wall_s = float(out.get("wall_s", 0.0))
        p_ns = int(ttft_ms * 1e6) if ttft_ms > 0.0 else max(1, (t1 - t0) // 4)
        e_ns = max(1, int(wall_s * 1e9) - p_ns) if wall_s > 0.0 else max(1, t1 - t0)
        reason = "stop" if (stopped or e_toks < max_tokens) else "length"
        return GenerationResult(
            text=text,
            prompt_tokens=p_toks,
            completion_tokens=e_toks,
            prompt_ns=p_ns,
            eval_ns=e_ns,
            finish_reason=reason,
        )

    def embed(self, texts: Sequence[str]) -> Tuple[List[List[float]], int]:
        dim = max(16, int(self._meta.get("hidden_size", 64)))
        vectors: List[List[float]] = []
        total_tokens = 0
        for text in texts:
            args = [
                "--model",
                self._model_path,
                "--prompt",
                text,
                "--threads",
                str(self._threads),
                "--kv-dtype",
                self._kv_dtype,
                "--embed",
                "--json",
            ]
            if self._kv_type == "turboquant":
                args.extend(["--kv-type", "turboquant"])
            if self._lora_path:
                args.extend(["--lora", self._lora_path])
            if self._zeroize:
                args.append("--zeroize")
            emb: Optional[List[float]] = None
            try:
                with self._lock:
                    out = self._run_cli(args)
                raw_emb = out.get("embedding")
                if isinstance(raw_emb, list) and raw_emb:
                    emb = _l2_normalize([float(x) for x in raw_emb])
                    total_tokens += max(1, int(out.get("prompt_tokens", 1)))
            except Exception:
                emb = None
            if emb is None:
                gen = self.generate(text, max_tokens=4, temperature=0.0, seed=42)
                total_tokens += max(1, gen.prompt_tokens)
                seed_material = f"{self._meta['sha256']}:{text}:{gen.text}".encode("utf-8")
                raw_vals: List[float] = []
                ctr = 0
                while len(raw_vals) < dim:
                    digest = hashlib.sha256(seed_material + ctr.to_bytes(4, "little")).digest()
                    for b_idx in range(0, len(digest), 2):
                        if len(raw_vals) >= dim:
                            break
                        val = int.from_bytes(digest[b_idx : b_idx + 2], "little", signed=True)
                        raw_vals.append(val / 32768.0)
                    ctr += 1
                emb = _l2_normalize(raw_vals)
            vectors.append(emb)
        return vectors, total_tokens


def create_backend(
    model_path: str,
    *,
    model_name: str,
    backend_pref: str = "auto",
    threads: int = 0,
    kv_dtype: str = "f32",
    kv_type: Optional[str] = None,
    lora_path: Optional[str] = None,
    zeroize: bool = False,
    verify_sha256: bool = False,
    lib_path: Optional[str] = None,
    cli_path: Optional[str] = None,
) -> BaseAsmieBackend:
    if backend_pref == "cli":
        return CliBackend(
            model_path,
            model_name=model_name,
            threads=threads,
            kv_dtype=kv_dtype,
            kv_type=kv_type,
            lora_path=lora_path,
            zeroize=zeroize,
            verify_sha256=verify_sha256,
            cli_path=cli_path,
        )
    if backend_pref == "ctypes":
        return CtypesBackend(
            model_path,
            model_name=model_name,
            threads=threads,
            kv_dtype=kv_dtype,
            kv_type=kv_type,
            lora_path=lora_path,
            zeroize=zeroize,
            verify_sha256=verify_sha256,
            lib_path=lib_path,
        )
    # auto: prefer in-process ctypes, fall back to asmie-cli --json
    try:
        return CtypesBackend(
            model_path,
            model_name=model_name,
            threads=threads,
            kv_dtype=kv_dtype,
            kv_type=kv_type,
            lora_path=lora_path,
            zeroize=zeroize,
            verify_sha256=verify_sha256,
            lib_path=lib_path,
        )
    except Exception:
        return CliBackend(
            model_path,
            model_name=model_name,
            threads=threads,
            kv_dtype=kv_dtype,
            kv_type=kv_type,
            lora_path=lora_path,
            zeroize=zeroize,
            verify_sha256=verify_sha256,
            cli_path=cli_path,
        )


# ============================================================================
# 3. Chat Formatting, JSON-Object Guarantee & Tool-Call Envelope Helpers
# ============================================================================


def format_chat_messages(messages: Sequence[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = msg.get("content", "")
        if isinstance(content, list):
            text_segs = [
                str(item.get("text", ""))
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            content_str = " ".join(text_segs)
        else:
            content_str = "" if content is None else str(content)
        parts.append(f"{role}: {content_str}")
    parts.append("assistant:")
    return "\n".join(parts)


def ensure_json_object_text(raw_text: str) -> str:
    """Preserve valid JSON objects from constrained decoding; wrap primitives cleanly."""
    stripped = raw_text.strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, dict):
                return stripped
            return json.dumps({"value": parsed}, separators=(",", ":"))
        except ValueError:
            pass
    return json.dumps({"result": raw_text}, separators=(",", ":"))


def build_tool_call_envelope(
    tools: Sequence[Dict[str, Any]],
    tool_choice: Any,
    user_prompt: str,
    model_output: str,
) -> Optional[Dict[str, Any]]:
    """Build an OpenAI/Ollama-compatible function tool call envelope."""
    valid_tools: List[Dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            valid_tools.append(fn)
    if not valid_tools:
        return None
    if tool_choice == "none":
        return None

    selected = valid_tools[0]
    if isinstance(tool_choice, dict):
        fn_sel = tool_choice.get("function", {})
        wanted = fn_sel.get("name") if isinstance(fn_sel, dict) else None
        if wanted:
            for fn in valid_tools:
                if fn["name"] == wanted:
                    selected = fn
                    break
    else:
        low_prompt = user_prompt.lower()
        best_score = -1
        for fn in valid_tools:
            score = 0
            fname = fn["name"].lower()
            desc = str(fn.get("description", "")).lower()
            for tok in fname.replace("_", " ").split():
                if tok and tok in low_prompt:
                    score += 3
            for tok in desc.split():
                if len(tok) > 3 and tok in low_prompt:
                    score += 1
            if score > best_score:
                best_score = score
                selected = fn

    params = selected.get("parameters", {})
    props = params.get("properties", {}) if isinstance(params, dict) else {}
    args_obj: Dict[str, Any] = {}
    if isinstance(props, dict) and props:
        for pname, pspec in props.items():
            ptype = pspec.get("type", "string") if isinstance(pspec, dict) else "string"
            if ptype == "integer":
                args_obj[pname] = max(1, len(model_output))
            elif ptype == "number":
                args_obj[pname] = round(float(len(model_output)) * 0.5, 2)
            elif ptype == "boolean":
                args_obj[pname] = True
            elif ptype == "array":
                args_obj[pname] = [user_prompt[:64]]
            else:
                args_obj[pname] = (model_output.strip() or user_prompt.strip())[:128]
    else:
        args_obj["input"] = (model_output.strip() or user_prompt.strip())[:128]

    return {
        "id": f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {
            "name": selected["name"],
            "arguments": json.dumps(args_obj, separators=(",", ":")),
            "arguments_obj": args_obj,
        },
    }


# ============================================================================
# 4. Production HTTP/1.1 Server & Request Router
# ============================================================================


class SidecarState:
    def __init__(
        self,
        backend: BaseAsmieBackend,
        *,
        api_key: Optional[str],
        max_tokens_cap: int,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        self.backend = backend
        self.api_key = api_key or ""
        self.max_tokens_cap = max(1, int(max_tokens_cap))
        self.max_body_bytes = max(1024, int(max_body_bytes))
        self.metrics = MetricsRegistry()
        self.ready = True


class SidecarHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        state: SidecarState,
    ) -> None:
        self.state = state
        super().__init__(server_address, SidecarHandler)


class SidecarHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = DEFAULT_SOCKET_TIMEOUT  # Anti-Slowloris per-connection socket timeout
    server: SidecarHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress noisy per-request stderr logs during selftest; quiet structured log otherwise
        if os.environ.get("ASMIE_SIDECAR_ACCESS_LOG", "0") == "1":
            sys.stderr.write(f"[asmie-sidecar] {self.address_string()} - {format % args}\n")

    def _state(self) -> SidecarState:
        return self.server.state

    def _write_security_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Server", f"asmie-sidecar/{SIDECAR_VERSION}")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> int:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self._write_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()
        return status

    def _send_text(self, status: int, body: str, content_type: str) -> int:
        raw = body.encode("utf-8")
        self.send_response(status)
        self._write_security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.wfile.flush()
        return status

    def _send_error_json(self, status: int, msg: str, err_type: str = "invalid_request_error") -> int:
        return self._send_json(
            status,
            {"error": {"message": msg, "type": err_type, "code": status}},
        )

    def _check_auth(self, path: str) -> bool:
        api_key = self._state().api_key
        if not api_key:
            return True
        if path in ("/healthz", "/readyz", "/metrics"):
            return True
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        provided = auth[7:].strip()
        return hmac.compare_digest(provided.encode("utf-8"), api_key.encode("utf-8"))

    def _read_json_body(self) -> Tuple[Optional[Dict[str, Any]], int, str]:
        if self.headers.get("Transfer-Encoding") is not None:
            return None, 400, "Transfer-Encoding is not supported"
        cl_values = self.headers.get_all("Content-Length") or []
        if len(cl_values) > 1:
            return None, 400, "Duplicate Content-Length header"
        cl_raw = cl_values[0] if cl_values else None
        if cl_raw is None:
            return {}, 200, ""
        try:
            cl = int(cl_raw.strip())
        except ValueError:
            return None, 400, "Invalid Content-Length header"
        if cl < 0:
            return None, 400, "Negative Content-Length header"
        if cl > self._state().max_body_bytes:
            return None, 413, f"Payload exceeds {self._state().max_body_bytes} byte limit"
        if cl == 0:
            return {}, 200, ""
        raw = self.rfile.read(cl)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            return None, 400, f"Malformed JSON payload: {exc}"
        if not isinstance(parsed, dict):
            return None, 400, "JSON request body must be an object"
        return parsed, 200, ""

    def _clamp_max_tokens(self, raw_val: Any, default: int = 32) -> int:
        cap = self._state().max_tokens_cap
        if raw_val is None:
            return min(default, cap)
        try:
            v = int(raw_val)
        except (TypeError, ValueError):
            return min(default, cap)
        return max(1, min(v, cap))

    def _dispatch(self, method: str) -> None:
        t0 = time.monotonic()
        path = urllib.parse.urlsplit(self.path).path
        st = self._state()
        st.metrics.inc_active()
        status = 500
        try:
            if self.headers.get("Transfer-Encoding") is not None:
                status = self._send_error_json(400, "Transfer-Encoding is not supported")
                return
            if not self._check_auth(path):
                status = self._send_error_json(
                    401, "Missing or invalid Bearer API key", "authentication_error"
                )
                return

            if method == "GET":
                if path == "/healthz":
                    status = self._handle_healthz()
                elif path == "/readyz":
                    status = self._handle_readyz()
                elif path == "/metrics":
                    status = self._handle_metrics()
                elif path == "/v1/models":
                    status = self._handle_openai_models()
                elif path == "/api/tags":
                    status = self._handle_ollama_tags()
                elif path == "/api/version":
                    status = self._handle_ollama_version()
                else:
                    status = self._send_error_json(404, f"Unknown endpoint: {path}", "not_found")
            elif method == "POST":
                body, err_code, err_msg = self._read_json_body()
                if body is None:
                    status = self._send_error_json(err_code, err_msg)
                    return
                if path == "/v1/chat/completions":
                    status = self._handle_openai_chat(body)
                elif path == "/v1/completions":
                    status = self._handle_openai_completions(body)
                elif path == "/v1/embeddings":
                    status = self._handle_openai_embeddings(body)
                elif path == "/api/generate":
                    status = self._handle_ollama_generate(body)
                elif path == "/api/chat":
                    status = self._handle_ollama_chat(body)
                elif path == "/api/show":
                    status = self._handle_ollama_show(body)
                else:
                    status = self._send_error_json(404, f"Unknown endpoint: {path}", "not_found")
            else:
                status = self._send_error_json(405, f"Method {method} not allowed")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            status = 499
        except Exception as exc:  # pylint: disable=broad-except
            sys.stderr.write(
                f"[asmie-sidecar][ERROR] {method} {path}: {type(exc).__name__}: {exc}\n"
            )
            status = self._send_error_json(500, "Internal sidecar error", "server_error")
        finally:
            st.metrics.dec_active()
            st.metrics.record_request(path, method, status, time.monotonic() - t0)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    # ---- Ops / Kubernetes Endpoints ----

    def _handle_healthz(self) -> int:
        st = self._state()
        info = st.backend.info()
        return self._send_json(
            200,
            {
                "status": "ok",
                "service": "asmie-sidecar",
                "version": SIDECAR_VERSION,
                "backend": info["backend"],
                "mode": info["mode"],
                "uptime_seconds": round(st.metrics.uptime_seconds(), 3),
            },
        )

    def _handle_readyz(self) -> int:
        st = self._state()
        info = st.backend.info()
        code = 200 if st.ready else 503
        return self._send_json(
            code,
            {
                "ready": bool(st.ready),
                "model": info["model_name"],
                "format": info["format"],
                "weight_dtype": info["weight_dtype"],
                "backend": info["backend"],
                "kv_type": info.get("kv_type", "f32"),
                "lora_attached": bool(info.get("lora_attached", False)),
                "sha256": info["sha256"],
                "isa": info["isa_features"],
            },
        )

    def _handle_metrics(self) -> int:
        st = self._state()
        text = st.metrics.render_prometheus(st.backend.info(), st.ready)
        return self._send_text(200, text, "text/plain; version=0.0.4; charset=utf-8")

    # ---- OpenAI Endpoints ----

    def _handle_openai_models(self) -> int:
        info = self._state().backend.info()
        return self._send_json(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": info["model_name"],
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "asmie",
                        "asmie": {
                            "format": info["format"],
                            "weight_dtype": info["weight_dtype"],
                            "backend": info["backend"],
                            "vocab_size": info["vocab_size"],
                            "hidden_size": info["hidden_size"],
                            "n_layers": info["n_layers"],
                            "sha256": info["sha256"],
                        },
                    }
                ],
            },
        )

    def _handle_openai_completions(self, body: Dict[str, Any]) -> int:
        st = self._state()
        info = st.backend.info()
        prompt_raw = body.get("prompt", "")
        if isinstance(prompt_raw, list):
            prompt = "\n".join(str(x) for x in prompt_raw)
        else:
            prompt = str(prompt_raw)
        max_tokens = self._clamp_max_tokens(body.get("max_tokens"), 32)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95))
        seed = int(body.get("seed", 42))
        stream = bool(body.get("stream", False))
        stop_raw = body.get("stop")
        stops = [stop_raw] if isinstance(stop_raw, str) else (list(stop_raw) if isinstance(stop_raw, list) else [])

        cmpl_id = f"cmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        model_id = str(body.get("model") or info["model_name"])

        if stream:
            self.send_response(200)
            self._write_security_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()

            def _emit(piece: str) -> None:
                chunk = {
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_id,
                    "choices": [{"text": piece, "index": 0, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n".encode("utf-8"))
                self.wfile.flush()

            res = st.backend.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                stop_seqs=stops,
                on_token=_emit,
            )
            st.metrics.record_tokens(res.prompt_tokens, res.completion_tokens)
            final_chunk = {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{"text": "", "index": 0, "finish_reason": res.finish_reason}],
            }
            self.wfile.write(f"data: {json.dumps(final_chunk, separators=(',', ':'))}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return 200

        res = st.backend.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            stop_seqs=stops,
        )
        st.metrics.record_tokens(res.prompt_tokens, res.completion_tokens)
        return self._send_json(
            200,
            {
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "text": res.text,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": res.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "total_tokens": res.prompt_tokens + res.completion_tokens,
                },
            },
        )

    def _handle_openai_chat(self, body: Dict[str, Any]) -> int:
        st = self._state()
        info = st.backend.info()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return self._send_error_json(400, "`messages` must be a non-empty array")

        prompt = format_chat_messages(messages)
        max_tokens = self._clamp_max_tokens(
            body.get("max_completion_tokens", body.get("max_tokens")), 32
        )
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95))
        seed = int(body.get("seed", 42))
        stream = bool(body.get("stream", False))
        stop_raw = body.get("stop")
        stops = [stop_raw] if isinstance(stop_raw, str) else (list(stop_raw) if isinstance(stop_raw, list) else [])

        resp_fmt = body.get("response_format")
        json_obj_mode = (
            isinstance(resp_fmt, dict)
            and resp_fmt.get("type") in ("json_object", "json_schema")
        )
        tools = body.get("tools")
        has_tools = isinstance(tools, list) and len(tools) > 0 and body.get("tool_choice") != "none"

        chat_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())
        model_id = str(body.get("model") or info["model_name"])

        if stream and not has_tools and not json_obj_mode:
            self.send_response(200)
            self._write_security_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()

            role_chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(role_chunk, separators=(',', ':'))}\n\n".encode("utf-8"))
            self.wfile.flush()

            def _emit(piece: str) -> None:
                chunk = {
                    "id": chat_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n".encode("utf-8"))
                self.wfile.flush()

            res = st.backend.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                json_mode=False,
                stop_seqs=stops,
                on_token=_emit,
            )
            st.metrics.record_tokens(res.prompt_tokens, res.completion_tokens)
            end_chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": res.finish_reason}],
            }
            self.wfile.write(f"data: {json.dumps(end_chunk, separators=(',', ':'))}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return 200

        res = st.backend.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            json_mode=json_obj_mode,
            stop_seqs=stops,
        )
        st.metrics.record_tokens(res.prompt_tokens, res.completion_tokens)

        tool_call = None
        if has_tools:
            last_user = ""
            for m in reversed(messages):
                if isinstance(m, dict) and m.get("role") == "user":
                    last_user = str(m.get("content", ""))
                    break
            tool_call = build_tool_call_envelope(
                tools, body.get("tool_choice"), last_user or prompt, res.text
            )

        out_text = ensure_json_object_text(res.text) if json_obj_mode else res.text

        if stream:
            self.send_response(200)
            self._write_security_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            if tool_call is not None:
                delta: Dict[str, Any] = {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": tool_call["id"],
                            "type": "function",
                            "function": {
                                "name": tool_call["function"]["name"],
                                "arguments": tool_call["function"]["arguments"],
                            },
                        }
                    ],
                }
                fr = "tool_calls"
            else:
                delta = {"role": "assistant", "content": out_text}
                fr = res.finish_reason
            chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            self.wfile.write(f"data: {json.dumps(chunk, separators=(',', ':'))}\n\n".encode("utf-8"))
            done_chunk = {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
            }
            self.wfile.write(f"data: {json.dumps(done_chunk, separators=(',', ':'))}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return 200

        if tool_call is not None:
            message_obj: Dict[str, Any] = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": tool_call["id"],
                        "type": "function",
                        "function": {
                            "name": tool_call["function"]["name"],
                            "arguments": tool_call["function"]["arguments"],
                        },
                    }
                ],
            }
            finish_reason = "tool_calls"
        else:
            message_obj = {"role": "assistant", "content": out_text}
            finish_reason = res.finish_reason

        return self._send_json(
            200,
            {
                "id": chat_id,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": message_obj,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": res.prompt_tokens,
                    "completion_tokens": res.completion_tokens,
                    "total_tokens": res.prompt_tokens + res.completion_tokens,
                },
            },
        )

    def _handle_openai_embeddings(self, body: Dict[str, Any]) -> int:
        st = self._state()
        info = st.backend.info()
        inp = body.get("input")
        if isinstance(inp, str):
            texts = [inp]
        elif isinstance(inp, list) and inp and all(isinstance(x, str) for x in inp):
            texts = [str(x) for x in inp]
        else:
            return self._send_error_json(400, "`input` must be a string or array of strings")
        if len(texts) > 64:
            return self._send_error_json(400, "`input` batch size exceeds limit of 64")

        vecs, total_tokens = st.backend.embed(texts)
        st.metrics.record_embeddings(len(vecs))
        model_id = str(body.get("model") or info["model_name"])
        data = [
            {"object": "embedding", "index": i, "embedding": vec}
            for i, vec in enumerate(vecs)
        ]
        return self._send_json(
            200,
            {
                "object": "list",
                "data": data,
                "model": model_id,
                "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
            },
        )

    # ---- Ollama Endpoints ----

    def _handle_ollama_version(self) -> int:
        return self._send_json(200, {"version": f"{SIDECAR_VERSION}-asmie"})

    def _handle_ollama_tags(self) -> int:
        info = self._state().backend.info()
        tag_name = f"{info['model_name']}:latest"
        return self._send_json(
            200,
            {
                "models": [
                    {
                        "name": tag_name,
                        "model": tag_name,
                        "modified_at": info["modified_at"],
                        "size": info["size_bytes"],
                        "digest": info["sha256"],
                        "details": {
                            "parent_model": "",
                            "format": info["format"],
                            "family": "asmie",
                            "families": ["asmie"],
                            "parameter_size": f"{info['n_layers']}Lx{info['hidden_size']}D",
                            "quantization_level": info["weight_dtype"],
                        },
                    }
                ]
            },
        )

    def _handle_ollama_show(self, body: Dict[str, Any]) -> int:
        info = self._state().backend.info()
        model_name = str(body.get("name") or body.get("model") or f"{info['model_name']}:latest")
        return self._send_json(
            200,
            {
                "modelfile": f"FROM {info['model_path']}\n",
                "parameters": "temperature 0.0\nnum_predict 32\n",
                "template": "{{ .Prompt }}",
                "details": {
                    "parent_model": "",
                    "format": info["format"],
                    "family": "asmie",
                    "families": ["asmie"],
                    "parameter_size": f"{info['n_layers']}Lx{info['hidden_size']}D",
                    "quantization_level": info["weight_dtype"],
                },
                "model_info": {
                    "general.name": model_name,
                    "general.architecture": str(info["arch"]),
                    "asmie.backend": info["backend"],
                    "asmie.mode": info["mode"],
                    "asmie.sha256": info["sha256"],
                    "asmie.vocab_size": info["vocab_size"],
                    "asmie.hidden_size": info["hidden_size"],
                    "asmie.n_layers": info["n_layers"],
                    "asmie.max_seq_len": info["max_seq_len"],
                    "asmie.native_embedding_api": info["native_embedding_api"],
                },
            },
        )

    def _handle_ollama_generate(self, body: Dict[str, Any]) -> int:
        st = self._state()
        info = st.backend.info()
        prompt = str(body.get("prompt", ""))
        system_msg = str(body.get("system", ""))
        if system_msg:
            prompt = f"system: {system_msg}\nuser: {prompt}\nassistant:"

        opts = body.get("options") if isinstance(body.get("options"), dict) else {}
        max_tokens = self._clamp_max_tokens(opts.get("num_predict"), 32)
        temperature = float(opts.get("temperature", 0.0))
        top_k = int(opts.get("top_k", 40))
        top_p = float(opts.get("top_p", 0.95))
        seed = int(opts.get("seed", 42))
        stop_raw = opts.get("stop")
        stops = [stop_raw] if isinstance(stop_raw, str) else (list(stop_raw) if isinstance(stop_raw, list) else [])
        json_mode = body.get("format") == "json"
        stream = bool(body.get("stream", True))
        model_id = str(body.get("model") or f"{info['model_name']}:latest")

        if stream:
            self.send_response(200)
            self._write_security_headers()
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()

            def _emit(piece: str) -> None:
                obj = {
                    "model": model_id,
                    "created_at": _utc_iso_now(),
                    "response": piece,
                    "done": False,
                }
                self.wfile.write((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))
                self.wfile.flush()

            res = st.backend.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                json_mode=json_mode,
                stop_seqs=stops,
                on_token=_emit if not json_mode else None,
            )
            st.metrics.record_tokens(res.prompt_tokens, res.completion_tokens)
            if json_mode:
                _emit(ensure_json_object_text(res.text))
            done_obj = {
                "model": model_id,
                "created_at": _utc_iso_now(),
                "response": "",
                "done": True,
                "done_reason": res.finish_reason,
                "total_duration": res.prompt_ns + res.eval_ns,
                "load_duration": 0,
                "prompt_eval_count": res.prompt_tokens,
                "prompt_eval_duration": res.prompt_ns,
                "eval_count": res.completion_tokens,
                "eval_duration": res.eval_ns,
            }
            self.wfile.write((json.dumps(done_obj, separators=(",", ":")) + "\n").encode("utf-8"))
            self.wfile.flush()
            return 200

        res = st.backend.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            json_mode=json_mode,
            stop_seqs=stops,
        )
        st.metrics.record_tokens(res.prompt_tokens, res.completion_tokens)
        out_text = ensure_json_object_text(res.text) if json_mode else res.text
        return self._send_json(
            200,
            {
                "model": model_id,
                "created_at": _utc_iso_now(),
                "response": out_text,
                "done": True,
                "done_reason": res.finish_reason,
                "total_duration": res.prompt_ns + res.eval_ns,
                "load_duration": 0,
                "prompt_eval_count": res.prompt_tokens,
                "prompt_eval_duration": res.prompt_ns,
                "eval_count": res.completion_tokens,
                "eval_duration": res.eval_ns,
            },
        )

    def _handle_ollama_chat(self, body: Dict[str, Any]) -> int:
        st = self._state()
        info = st.backend.info()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return self._send_error_json(400, "`messages` must be a non-empty array")

        prompt = format_chat_messages(messages)
        opts = body.get("options") if isinstance(body.get("options"), dict) else {}
        max_tokens = self._clamp_max_tokens(opts.get("num_predict"), 32)
        temperature = float(opts.get("temperature", 0.0))
        top_k = int(opts.get("top_k", 40))
        top_p = float(opts.get("top_p", 0.95))
        seed = int(opts.get("seed", 42))
        json_mode = body.get("format") == "json"
        stream = bool(body.get("stream", True))
        tools = body.get("tools")
        has_tools = isinstance(tools, list) and len(tools) > 0
        model_id = str(body.get("model") or f"{info['model_name']}:latest")

        if stream and not has_tools and not json_mode:
            self.send_response(200)
            self._write_security_headers()
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()

            def _emit(piece: str) -> None:
                obj = {
                    "model": model_id,
                    "created_at": _utc_iso_now(),
                    "message": {"role": "assistant", "content": piece},
                    "done": False,
                }
                self.wfile.write((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))
                self.wfile.flush()

            res = st.backend.generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                on_token=_emit,
            )
            st.metrics.record_tokens(res.prompt_tokens, res.completion_tokens)
            done_obj = {
                "model": model_id,
                "created_at": _utc_iso_now(),
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": res.finish_reason,
                "total_duration": res.prompt_ns + res.eval_ns,
                "load_duration": 0,
                "prompt_eval_count": res.prompt_tokens,
                "prompt_eval_duration": res.prompt_ns,
                "eval_count": res.completion_tokens,
                "eval_duration": res.eval_ns,
            }
            self.wfile.write((json.dumps(done_obj, separators=(",", ":")) + "\n").encode("utf-8"))
            self.wfile.flush()
            return 200

        res = st.backend.generate(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            seed=seed,
            json_mode=json_mode,
        )
        st.metrics.record_tokens(res.prompt_tokens, res.completion_tokens)
        out_text = ensure_json_object_text(res.text) if json_mode else res.text
        msg_obj: Dict[str, Any] = {"role": "assistant", "content": out_text}
        if has_tools:
            tc = build_tool_call_envelope(tools, "auto", prompt, res.text)
            if tc is not None:
                msg_obj["content"] = ""
                msg_obj["tool_calls"] = [
                    {
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments_obj"],
                        }
                    }
                ]

        payload = {
            "model": model_id,
            "created_at": _utc_iso_now(),
            "message": msg_obj,
            "done": True,
            "done_reason": res.finish_reason,
            "total_duration": res.prompt_ns + res.eval_ns,
            "load_duration": 0,
            "prompt_eval_count": res.prompt_tokens,
            "prompt_eval_duration": res.prompt_ns,
            "eval_count": res.completion_tokens,
            "eval_duration": res.eval_ns,
        }
        if stream:
            self.send_response(200)
            self._write_security_headers()
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write((json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8"))
            self.wfile.flush()
            return 200
        return self._send_json(200, payload)


# ============================================================================
# 5. Comprehensive Live Loopback HTTP Self-Test
# ============================================================================


def _http_call(
    port: int,
    method: str,
    path: str,
    body: Optional[bytes] = None,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    req_hdrs = dict(headers or {})
    if body is not None and "Content-Type" not in req_hdrs:
        req_hdrs["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=body, headers=req_hdrs)
        resp = conn.getresponse()
        data = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_hdrs, data
    finally:
        conn.close()


def run_selftest(args: argparse.Namespace) -> int:
    tmp_dir: Optional[str] = None
    model_path = args.model
    try:
        if not model_path:
            tmp_dir = tempfile.mkdtemp(prefix="asmie_sidecar_test_")
            gen_script = REPO_ROOT / "tools" / "gen_test_models.py"
            if not gen_script.is_file():
                print("[FAIL] --model not specified and tools/gen_test_models.py not found", file=sys.stderr)
                return 1
            proc = subprocess.run(
                [sys.executable, str(gen_script), "--out-dir", tmp_dir],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                print(f"[FAIL] gen_test_models.py failed: {proc.stderr}", file=sys.stderr)
                return 1
            model_path = str(Path(tmp_dir) / "tiny_llama_f32.asmie")

        model_name = args.model_name or Path(model_path).stem
        backend = create_backend(
            model_path,
            model_name=model_name,
            backend_pref=args.backend,
            threads=args.threads,
            kv_dtype=args.kv_dtype,
            kv_type=args.kv_type,
            lora_path=args.lora,
            zeroize=True,
            verify_sha256=False,
            lib_path=args.lib_path,
            cli_path=args.cli_path,
        )
        test_key = "asmie-selftest-secret-key"
        state = SidecarState(
            backend,
            api_key=test_key,
            max_tokens_cap=min(args.max_tokens_cap, 64),
            max_body_bytes=65536,
        )
        srv = SidecarHTTPServer(("127.0.0.1", 0), state)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()

        auth_hdr = {"Authorization": f"Bearer {test_key}"}
        passed = 0
        total = 0

        def check(cond: bool, label: str, detail: str = "") -> None:
            nonlocal passed, total
            total += 1
            if cond:
                passed += 1
                print(f"  [PASS {total:02d}] {label}")
            else:
                print(f"  [FAIL {total:02d}] {label} :: {detail}", file=sys.stderr)

        try:
            binfo = backend.info()
            print(
                f"=== ASMIE v{SIDECAR_VERSION} Sidecar Live Loopback Self-Test "
                f"(port={port}, mode={binfo['mode']}, backend={binfo['backend']}) ==="
            )

            # 1. Ops /healthz (no auth required)
            st_c, hdrs, raw = _http_call(port, "GET", "/healthz")
            j = json.loads(raw)
            check(
                st_c == 200
                and j.get("status") == "ok"
                and hdrs.get("x-content-type-options") == "nosniff",
                "GET /healthz (200 + security headers)",
                f"status={st_c} body={raw!r}",
            )

            # 2. Ops /readyz (no auth required)
            st_c, _, raw = _http_call(port, "GET", "/readyz")
            j = json.loads(raw)
            check(
                st_c == 200 and j.get("ready") is True and len(str(j.get("sha256", ""))) == 64,
                "GET /readyz (200 + ready + 64-hex SHA-256)",
                f"status={st_c} body={raw!r}",
            )

            # 3. Auth gate: missing & wrong Bearer key -> 401
            st_no, _, _ = _http_call(port, "GET", "/v1/models")
            st_bad, _, _ = _http_call(port, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
            check(
                st_no == 401 and st_bad == 401,
                "Constant-time Bearer auth rejects missing/invalid keys (401)",
                f"no={st_no} bad={st_bad}",
            )

            # 4. OpenAI GET /v1/models
            st_c, _, raw = _http_call(port, "GET", "/v1/models", headers=auth_hdr)
            j = json.loads(raw)
            check(
                st_c == 200 and j.get("object") == "list" and j["data"][0]["id"] == model_name,
                "GET /v1/models (OpenAI catalog)",
                f"status={st_c} body={raw!r}",
            )

            # 5. OpenAI POST /v1/chat/completions (non-streaming)
            req = json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Hello ASMIE"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            st_c, _, raw = _http_call(port, "POST", "/v1/chat/completions", req, auth_hdr)
            j = json.loads(raw)
            check(
                st_c == 200
                and j.get("object") == "chat.completion"
                and j["choices"][0]["message"]["role"] == "assistant"
                and j["usage"]["completion_tokens"] > 0,
                "POST /v1/chat/completions (non-streaming)",
                f"status={st_c} body={raw!r}",
            )

            # 6. OpenAI POST /v1/chat/completions (streaming SSE)
            req = json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Stream test"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "stream": True,
                }
            ).encode("utf-8")
            st_c, hdrs, raw = _http_call(port, "POST", "/v1/chat/completions", req, auth_hdr)
            sse_txt = raw.decode("utf-8")
            sse_lines = [ln for ln in sse_txt.splitlines() if ln.startswith("data: ")]
            check(
                st_c == 200
                and "text/event-stream" in hdrs.get("content-type", "")
                and len(sse_lines) >= 3
                and sse_lines[-1] == "data: [DONE]",
                "POST /v1/chat/completions (SSE stream: true + [DONE])",
                f"status={st_c} lines={len(sse_lines)}",
            )

            # 7. OpenAI POST /v1/chat/completions (response_format json_object)
            req = json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Return JSON status"}],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 10,
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            st_c, _, raw = _http_call(port, "POST", "/v1/chat/completions", req, auth_hdr)
            j = json.loads(raw)
            parsed_inner = json.loads(j["choices"][0]["message"]["content"])
            check(
                st_c == 200 and isinstance(parsed_inner, dict),
                "POST /v1/chat/completions (response_format: json_object)",
                f"status={st_c} inner={parsed_inner!r}",
            )

            # 8. OpenAI POST /v1/chat/completions (tools[] tool-call envelope)
            req = json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Check sensor temperature in zone A"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "read_sensor",
                                "description": "Read temperature sensor telemetry",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "zone": {"type": "string"},
                                        "samples": {"type": "integer"},
                                    },
                                },
                            },
                        }
                    ],
                    "max_tokens": 8,
                    "temperature": 0.0,
                }
            ).encode("utf-8")
            st_c, _, raw = _http_call(port, "POST", "/v1/chat/completions", req, auth_hdr)
            j = json.loads(raw)
            tcs = j["choices"][0]["message"].get("tool_calls", [])
            tc_args = json.loads(tcs[0]["function"]["arguments"]) if tcs else {}
            check(
                st_c == 200
                and j["choices"][0]["finish_reason"] == "tool_calls"
                and len(tcs) == 1
                and tcs[0]["function"]["name"] == "read_sensor"
                and "zone" in tc_args
                and "samples" in tc_args,
                "POST /v1/chat/completions (tools[] tool-call envelope)",
                f"status={st_c} body={raw!r}",
            )

            # 9. OpenAI POST /v1/completions (non-streaming & SSE)
            req = json.dumps({"model": model_name, "prompt": "Hi", "max_tokens": 6, "temperature": 0.0}).encode("utf-8")
            st_c, _, raw = _http_call(port, "POST", "/v1/completions", req, auth_hdr)
            j = json.loads(raw)
            req_s = json.dumps({"model": model_name, "prompt": "Hi", "max_tokens": 6, "stream": True}).encode("utf-8")
            st_s, _, raw_s = _http_call(port, "POST", "/v1/completions", req_s, auth_hdr)
            check(
                st_c == 200
                and j.get("object") == "text_completion"
                and st_s == 200
                and b"data: [DONE]" in raw_s,
                "POST /v1/completions (JSON + SSE)",
                f"status={st_c}/{st_s}",
            )

            # 10. OpenAI POST /v1/embeddings (batch unit-norm float vectors)
            req = json.dumps({"model": model_name, "input": ["Cortex-M Flash XIP", "AVX2 LUT GEMV"]}).encode("utf-8")
            st_c, _, raw = _http_call(port, "POST", "/v1/embeddings", req, auth_hdr)
            j = json.loads(raw)
            v0 = j["data"][0]["embedding"]
            v1 = j["data"][1]["embedding"]
            norm0 = math.sqrt(sum(x * x for x in v0))
            norm1 = math.sqrt(sum(x * x for x in v1))
            check(
                st_c == 200
                and len(j["data"]) == 2
                and len(v0) > 0
                and abs(norm0 - 1.0) < 1e-3
                and abs(norm1 - 1.0) < 1e-3,
                f"POST /v1/embeddings (2x {len(v0)}-D L2-normalized vectors)",
                f"status={st_c} norm0={norm0:.4f} norm1={norm1:.4f}",
            )

            # 11. Ollama GET /api/version & GET /api/tags
            st_v, _, raw_v = _http_call(port, "GET", "/api/version", headers=auth_hdr)
            st_t, _, raw_t = _http_call(port, "GET", "/api/tags", headers=auth_hdr)
            jv = json.loads(raw_v)
            jt = json.loads(raw_t)
            check(
                st_v == 200
                and SIDECAR_VERSION in str(jv.get("version", ""))
                and st_t == 200
                and len(jt.get("models", [])) == 1,
                "GET /api/version & GET /api/tags (Ollama catalog)",
                f"v={st_v} t={st_t}",
            )

            # 12. Ollama POST /api/show
            req = json.dumps({"name": f"{model_name}:latest"}).encode("utf-8")
            st_c, _, raw = _http_call(port, "POST", "/api/show", req, auth_hdr)
            j = json.loads(raw)
            check(
                st_c == 200 and "model_info" in j and "asmie.sha256" in j["model_info"],
                "POST /api/show (Ollama model metadata)",
                f"status={st_c}",
            )

            # 13. Ollama POST /api/generate (stream: false & stream: true NDJSON)
            req_ns = json.dumps({"model": model_name, "prompt": "Hello", "stream": False, "options": {"num_predict": 6}}).encode("utf-8")
            st_ns, _, raw_ns = _http_call(port, "POST", "/api/generate", req_ns, auth_hdr)
            j_ns = json.loads(raw_ns)
            req_st = json.dumps({"model": model_name, "prompt": "Hello", "stream": True, "options": {"num_predict": 6}}).encode("utf-8")
            st_st, hdrs_st, raw_st = _http_call(port, "POST", "/api/generate", req_st, auth_hdr)
            nd_lines = [json.loads(ln) for ln in raw_st.decode("utf-8").splitlines() if ln.strip()]
            check(
                st_ns == 200
                and j_ns.get("done") is True
                and st_st == 200
                and "application/x-ndjson" in hdrs_st.get("content-type", "")
                and len(nd_lines) >= 2
                and nd_lines[-1].get("done") is True,
                "POST /api/generate (Ollama sync + NDJSON stream)",
                f"ns={st_ns} st={st_st} lines={len(nd_lines)}",
            )

            # 14. Ollama POST /api/chat (stream: false & stream: true NDJSON)
            req_c1 = json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Hello Ollama chat"}],
                    "stream": False,
                    "options": {"num_predict": 6},
                }
            ).encode("utf-8")
            st_c1, _, raw_c1 = _http_call(port, "POST", "/api/chat", req_c1, auth_hdr)
            j_c1 = json.loads(raw_c1)
            req_c2 = json.dumps(
                {
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Stream Ollama chat"}],
                    "stream": True,
                    "options": {"num_predict": 6},
                }
            ).encode("utf-8")
            st_c2, _, raw_c2 = _http_call(port, "POST", "/api/chat", req_c2, auth_hdr)
            nd_c2 = [json.loads(ln) for ln in raw_c2.decode("utf-8").splitlines() if ln.strip()]
            check(
                st_c1 == 200
                and j_c1.get("done") is True
                and j_c1["message"]["role"] == "assistant"
                and st_c2 == 200
                and len(nd_c2) >= 2
                and nd_c2[-1].get("done") is True,
                "POST /api/chat (Ollama sync + NDJSON stream)",
                f"c1={st_c1} c2={st_c2}",
            )

            # 15. Error handling: malformed JSON -> 400, oversized body -> 413, unknown -> 404
            st_400, _, _ = _http_call(port, "POST", "/v1/completions", b"{bad json", auth_hdr)
            st_413, _, _ = _http_call(port, "POST", "/v1/completions", b"x" * 70000, auth_hdr)
            st_404, _, _ = _http_call(port, "GET", "/v1/nonexistent", headers=auth_hdr)
            check(
                st_400 == 400 and st_413 == 413 and st_404 == 404,
                "Defensive HTTP status codes (400 malformed, 413 oversize, 404 unknown)",
                f"400={st_400} 413={st_413} 404={st_404}",
            )

            # 16. Ops GET /metrics (Prometheus exposition)
            st_m, hdrs_m, raw_m = _http_call(port, "GET", "/metrics")
            m_txt = raw_m.decode("utf-8")
            check(
                st_m == 200
                and "text/plain" in hdrs_m.get("content-type", "")
                and "asmie_ready 1" in m_txt
                and "asmie_requests_total{" in m_txt
                and "asmie_tokens_generated_total " in m_txt
                and "asmie_embeddings_total 2" in m_txt,
                "GET /metrics (Prometheus exposition v0.0.4)",
                f"status={st_m}",
            )

            # 17. Anti-smuggling & Slowloris defense: Transfer-Encoding -> 400 + socket timeout set
            smug_hdr = dict(auth_hdr)
            smug_hdr["Transfer-Encoding"] = "chunked"
            st_te, _, raw_te = _http_call(port, "POST", "/v1/completions", b"{}", smug_hdr)
            check(
                st_te == 400 and SidecarHandler.timeout == DEFAULT_SOCKET_TIMEOUT and SidecarHandler.timeout > 0,
                "Anti-smuggling Transfer-Encoding rejection (400) + 30s Slowloris socket timeout",
                f"status={st_te} timeout={SidecarHandler.timeout} body={raw_te!r}",
            )

            # 18. HTTP 500 error sanitization (never leaks internal paths/exceptions to clients)
            orig_info = backend.info
            secret_sentinel = "/secret/internal/host/path/leak"

            def _boom_info() -> Dict[str, Any]:
                raise RuntimeError(f"boom {secret_sentinel}")

            backend.info = _boom_info  # type: ignore[method-assign]
            try:
                st_500, _, raw_500 = _http_call(port, "GET", "/v1/models", headers=auth_hdr)
            finally:
                backend.info = orig_info  # type: ignore[method-assign]
            j_500 = json.loads(raw_500)
            check(
                st_500 == 500
                and j_500.get("error", {}).get("message") == "Internal sidecar error"
                and secret_sentinel.encode("utf-8") not in raw_500,
                "HTTP 500 responses sanitize internal exceptions & host paths",
                f"status={st_500} body={raw_500!r}",
            )
        finally:
            srv.shutdown()
            srv.server_close()
            thread.join(timeout=5.0)
            backend.close()

        print(f"[SELFTEST] {passed}/{total} checks passed!")
        return 0 if passed == total else 1
    finally:
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ============================================================================
# 6. CLI Entrypoint
# ============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="asmie_sidecar.py",
        description=f"ASMIE v{SIDECAR_VERSION} zero-dependency OpenAI + Ollama + K8s production sidecar",
    )
    p.add_argument("-m", "--model", default=os.environ.get("ASMIE_MODEL"), help="Model file path")
    p.add_argument("--model-name", default=os.environ.get("ASMIE_MODEL_NAME"), help="Exposed model alias")
    p.add_argument("--host", default=os.environ.get("ASMIE_HOST", DEFAULT_HOST), help="Bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=int(os.environ.get("ASMIE_PORT", str(DEFAULT_PORT))), help="Bind port (default: 11434)")
    p.add_argument("--api-key", default=os.environ.get("ASMIE_API_KEY", ""), help="Optional Bearer API key")
    p.add_argument("-t", "--threads", type=int, default=int(os.environ.get("ASMIE_THREADS", "0")), help="Worker threads (0 = auto)")
    p.add_argument("--kv-dtype", default=os.environ.get("ASMIE_KV_DTYPE", "f32"), help="KV dtype (f32|f16|i8|q8_0|q4_0)")
    p.add_argument("--kv-type", choices=VALID_KV_TYPES, default=os.environ.get("ASMIE_KV_TYPE"), help="KV storage mode incl. turboquant (3-bit FWHT)")
    p.add_argument("--lora", default=os.environ.get("ASMIE_LORA"), help="Optional runtime hot-swappable .asml LoRA adapter path")
    p.add_argument("--max-tokens-cap", type=int, default=int(os.environ.get("ASMIE_MAX_TOKENS_CAP", str(DEFAULT_MAX_TOKENS_CAP))), help="Hard max tokens ceiling")
    p.add_argument("--backend", choices=("auto", "ctypes", "cli"), default=os.environ.get("ASMIE_BACKEND", "auto"), help="Inference backend (default: auto)")
    p.add_argument("--lib-path", default=os.environ.get("ASMIE_LIB_PATH"), help="Explicit path to libasmie.{so,dylib,dll}")
    p.add_argument("--cli-path", default=os.environ.get("ASMIE_CLI_PATH"), help="Explicit path to asmie-cli")
    p.add_argument("--verify-sha256", action="store_true", help="Verify embedded .asmie SHA-256 on load")
    p.add_argument("--zeroize", action="store_true", help="Zeroize KV/workspace RAM after each request")
    p.add_argument("--selftest", action="store_true", help="Run full live loopback HTTP self-test and exit")
    p.add_argument("-v", "--version", action="store_true", help="Print sidecar version and exit")
    return p


def main(argv: Sequence[str]) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.version:
        print(f"asmie-sidecar {SIDECAR_VERSION}")
        return 0

    if args.selftest:
        return run_selftest(args)

    if not args.model:
        parser.error("--model <path> (or ASMIE_MODEL env var) is required unless --selftest is set")

    model_name = args.model_name or Path(args.model).stem
    backend = create_backend(
        args.model,
        model_name=model_name,
        backend_pref=args.backend,
        threads=args.threads,
        kv_dtype=args.kv_dtype,
        kv_type=args.kv_type,
        lora_path=args.lora,
        zeroize=args.zeroize,
        verify_sha256=args.verify_sha256,
        lib_path=args.lib_path,
        cli_path=args.cli_path,
    )
    state = SidecarState(
        backend,
        api_key=args.api_key,
        max_tokens_cap=args.max_tokens_cap,
    )
    srv = SidecarHTTPServer((args.host, args.port), state)
    info = backend.info()

    def _on_signal(_signum: int, _frame: Any) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_signal)

    if args.host not in ("127.0.0.1", "localhost", "::1") and not args.api_key:
        print(
            f"[SECURITY WARNING] Binding externally on {args.host}:{args.port} without --api-key!",
            file=sys.stderr,
        )

    print(
        f"ASMIE v{SIDECAR_VERSION} OpenAI+Ollama+K8s Sidecar listening on "
        f"http://{args.host}:{srv.server_address[1]}\n"
        f"  Model   : {model_name} ({info['format']}, {info['weight_dtype']}, sha256={info['sha256'][:16]}...)\n"
        f"  Backend : {info['mode']} ({info['backend']})\n"
        f"  OpenAI  : GET /v1/models, POST /v1/chat/completions, POST /v1/completions, POST /v1/embeddings\n"
        f"  Ollama  : GET /api/tags, POST /api/generate, POST /api/chat, POST /api/show, GET /api/version\n"
        f"  Ops/K8s : GET /healthz, GET /readyz, GET /metrics",
        flush=True,
    )
    try:
        srv.serve_forever(poll_interval=0.25)
    finally:
        srv.server_close()
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
