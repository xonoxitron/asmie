#!/usr/bin/env python3
"""
ASMIE - Assembly Inference Engine
tools/convert_to_asmie.py - Zero-Dependency Universal Model Converter -> .asmie v1

Pure Python 3 standard-library converter (ZERO numpy/torch/onnx dependencies).
Converts GGUF v2/v3, HuggingFace SafeTensors (+ config.json), ONNX (.onnx protobuf),
Karpathy llama2.c (.bin v0/v1/v2), or existing .asmie v1 checkpoints into 64B-aligned,
CRC32-verified, Flash-XIP & T-MAC LUT-ready `.asmie` v1 binaries and/or C headers!

Supported target weight dtypes: f32, f16, q8_0, q4_0, tq1_58 (16x128 T-MAC LUT tiles).
"""

import argparse
import array
import hashlib
import json
import math
import os
import re
import struct
import sys
import zlib

# ============================================================================
# Frozen ABI Constants (Synchronized with include/asmie/*.h)
# ============================================================================

DTYPE_F32         = 0
DTYPE_F16         = 1
DTYPE_BF16        = 2
DTYPE_Q8_0        = 3
DTYPE_Q4_0        = 4
DTYPE_Q4_1        = 5
DTYPE_Q4_K        = 6
DTYPE_Q6_K        = 7
DTYPE_Q8_K        = 8
DTYPE_TQ1_58      = 9
DTYPE_TQ1_58_TILE = 10
DTYPE_TQ1_0       = 11
DTYPE_TQ2_0       = 12
DTYPE_I8          = 13
DTYPE_I16         = 14
DTYPE_I32         = 15
DTYPE_U8          = 16
DTYPE_MXFP4       = 17

ARCH_UNKNOWN      = 0
ARCH_LLAMA        = 1
ARCH_QWEN2        = 2
ARCH_GEMMA        = 3
ARCH_PHI3         = 4
ARCH_GPT2         = 5
ARCH_BITNET       = 6
ARCH_DEEPSEEK_MLA = 7
ARCH_MIXTRAL_MOE  = 8
ARCH_MAMBA        = 9
ARCH_RWKV         = 10
ARCH_HYBRID       = 11
ARCH_QWEN3_NEXT   = 12
ARCH_LLAMA4       = 13
ARCH_GEMMA3       = 14

LORA_MAGIC           = 0x4C4D5341  # "ASML" little-endian
LORA_VERSION         = 1
LORA_FLAG_HAS_SHA256 = 1 << 0
LORA_TARGET_WQ       = 1 << 0
LORA_TARGET_WK       = 1 << 1
LORA_TARGET_WV       = 1 << 2
LORA_TARGET_WO       = 1 << 3
LORA_TARGET_WGATE    = 1 << 4
LORA_TARGET_WUP      = 1 << 5
LORA_TARGET_WDOWN    = 1 << 6

NORM_RMS       = 0
NORM_RMS_GEMMA = 1
NORM_LAYER     = 2
NORM_SUBLN     = 3

ACT_SWIGLU = 0
ACT_GEGLU  = 1
ACT_SILU   = 2
ACT_GELU   = 3
ACT_RELU2  = 4

ROPE_LLAMA = 0
ROPE_NEOX  = 1
ROPE_NONE  = 2

TOK_NONE      = 0
TOK_SPM       = 1
TOK_BPE       = 2
TOK_WORDPIECE = 3
TOK_RAW_BYTE  = 4

MODEL_FLAG_TIE_EMBEDDINGS = 1 << 0
MODEL_FLAG_HAS_QKV_BIAS   = 1 << 1
MODEL_FLAG_HAS_FFN_BIAS   = 1 << 2
MODEL_FLAG_HAS_POS_EMB    = 1 << 3
MODEL_FLAG_XIP_WEIGHTS    = 1 << 4
MODEL_FLAG_STREAM_LAYERS  = 1 << 5
MODEL_FLAG_SCALE_EMB      = 1 << 6

FILE_FLAG_XIP_READY  = 1 << 0
FILE_FLAG_LUT_PACKED = 1 << 1
FILE_FLAG_HAS_VOCAB  = 1 << 2
FILE_FLAG_HAS_CRC32  = 1 << 3
FILE_FLAG_HAS_SHA256 = 1 << 4

TENSOR_FLAG_XIP        = 1 << 0
TENSOR_FLAG_STREAM     = 1 << 1
TENSOR_FLAG_LUT_TILED  = 1 << 2
TENSOR_FLAG_TRANSPOSED = 1 << 3
TENSOR_FLAG_VIEW       = 1 << 4

ROLE_UNKNOWN          = 0
ROLE_TOK_EMB          = 1
ROLE_POS_EMB          = 2
ROLE_OUT_NORM_W       = 3
ROLE_OUT_NORM_B       = 4
ROLE_LM_HEAD          = 5
ROLE_ATTN_NORM_W      = 10
ROLE_ATTN_NORM_B      = 11
ROLE_ATTN_WQ          = 12
ROLE_ATTN_WK          = 13
ROLE_ATTN_WV          = 14
ROLE_ATTN_WO          = 15
ROLE_ATTN_BQ          = 16
ROLE_ATTN_BK          = 17
ROLE_ATTN_BV          = 18
ROLE_ATTN_BO          = 19
ROLE_ATTN_WQKV        = 20
ROLE_ATTN_BQKV        = 21
ROLE_ATTN_SUB_NORM_W  = 22
ROLE_MLA_WQ_A         = 30
ROLE_MLA_Q_A_NORM     = 31
ROLE_MLA_WQ_B         = 32
ROLE_MLA_WKV_A        = 33
ROLE_MLA_KV_A_NORM    = 34
ROLE_MLA_WKV_B        = 35
ROLE_FFN_NORM_W       = 40
ROLE_FFN_NORM_B       = 41
ROLE_FFN_SUB_NORM_W   = 42
ROLE_FFN_W_GATE       = 43
ROLE_FFN_W_UP         = 44
ROLE_FFN_W_DOWN       = 45
ROLE_FFN_B_GATE       = 46
ROLE_FFN_B_UP         = 47
ROLE_FFN_B_DOWN       = 48
ROLE_MOE_ROUTER_W     = 49
ROLE_MOE_EXP_GATE     = 50
ROLE_MOE_EXP_UP       = 51
ROLE_MOE_EXP_DOWN     = 52
ROLE_SSM_IN_PROJ      = 60
ROLE_SSM_CONV1D_W     = 61
ROLE_SSM_CONV1D_B     = 62
ROLE_SSM_X_PROJ       = 63
ROLE_SSM_DT_PROJ_W    = 64
ROLE_SSM_DT_PROJ_B    = 65
ROLE_SSM_A_LOG        = 66
ROLE_SSM_D_SKIP       = 67
ROLE_SSM_OUT_PROJ     = 68

LAYER_NONE  = 0xFFFF
EXPERT_NONE = 0xFFFF

NORM_OR_BIAS_ROLES = {
    ROLE_OUT_NORM_W, ROLE_OUT_NORM_B,
    ROLE_ATTN_NORM_W, ROLE_ATTN_NORM_B, ROLE_ATTN_SUB_NORM_W,
    ROLE_ATTN_BQ, ROLE_ATTN_BK, ROLE_ATTN_BV, ROLE_ATTN_BO, ROLE_ATTN_BQKV,
    ROLE_MLA_Q_A_NORM, ROLE_MLA_KV_A_NORM,
    ROLE_FFN_NORM_W, ROLE_FFN_NORM_B, ROLE_FFN_SUB_NORM_W,
    ROLE_FFN_B_GATE, ROLE_FFN_B_UP, ROLE_FFN_B_DOWN,
    ROLE_SSM_CONV1D_W, ROLE_SSM_CONV1D_B, ROLE_SSM_DT_PROJ_B,
    ROLE_SSM_A_LOG, ROLE_SSM_D_SKIP,
}

# ============================================================================
# Utility Helpers (FNV-1a, Alignment, FP16/BF16, Quantizers & Dequantizers)
# ============================================================================

def align_up(val, align):
    if align <= 1:
        return val
    return (val + align - 1) & ~(align - 1)

def fnv1a_64(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h

def f32_to_f16_bits(val):
    if math.isnan(val):
        return 0x7E00
    if val >= 65520.0:
        return 0x7C00
    if val <= -65520.0:
        return 0xFC00
    return struct.unpack("<H", struct.pack("<e", val))[0]

def f16_bits_to_f32(bits):
    return struct.unpack("<e", struct.pack("<H", bits))[0]

def bf16_bits_to_f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]

def quantize_f32_bytes(vals):
    arr = array.array("f", vals)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()

def quantize_f16_bytes(vals):
    out = bytearray(len(vals) * 2)
    pack_into = struct.pack_into
    for i, v in enumerate(vals):
        pack_into("<H", out, i * 2, f32_to_f16_bits(v))
    return bytes(out)

def quantize_q8_0(vals, ne0):
    """Quantize row-major floats (ne0 innermost, multiple of 32) -> GGML Q8_0 (34B/32)."""
    if ne0 <= 0 or (ne0 % 32) != 0:
        raise ValueError(f"Q8_0 requires ne0 % 32 == 0, got {ne0}")
    n = len(vals)
    if (n % 32) != 0:
        raise ValueError(f"Q8_0 requires element count % 32 == 0, got {n}")
    nb = n // 32
    out = bytearray(nb * 34)
    pack_into = struct.pack_into
    for b in range(nb):
        base = b * 32
        amax = 0.0
        for i in range(32):
            v = vals[base + i]
            if not math.isfinite(v):
                raise ValueError("Non-finite float (NaN/Inf) encountered during Q8_0 quantization")
            av = abs(v)
            if av > amax:
                amax = av
        d = amax / 127.0
        inv_d = (127.0 / amax) if amax > 0.0 else 0.0
        d_bits = f32_to_f16_bits(d)
        off = b * 34
        pack_into("<H", out, off, d_bits)
        for i in range(32):
            q = int(math.floor(vals[base + i] * inv_d + 0.5))
            if q > 127:
                q = 127
            elif q < -127:
                q = -127
            out[off + 2 + i] = q & 0xFF
    return bytes(out)

def quantize_q4_0(vals, ne0):
    """Quantize row-major floats (ne0 multiple of 32) -> GGML Q4_0 split-half (18B/32)."""
    if ne0 <= 0 or (ne0 % 32) != 0:
        raise ValueError(f"Q4_0 requires ne0 % 32 == 0, got {ne0}")
    n = len(vals)
    if (n % 32) != 0:
        raise ValueError(f"Q4_0 requires element count % 32 == 0, got {n}")
    nb = n // 32
    out = bytearray(nb * 18)
    pack_into = struct.pack_into
    for b in range(nb):
        base = b * 32
        amax = 0.0
        for i in range(32):
            v = vals[base + i]
            if not math.isfinite(v):
                raise ValueError("Non-finite float (NaN/Inf) encountered during Q4_0 quantization")
            av = abs(v)
            if av > amax:
                amax = av
        d = amax / 7.0
        inv_d = (7.0 / amax) if amax > 0.0 else 0.0
        d_bits = f32_to_f16_bits(d)
        off = b * 18
        pack_into("<H", out, off, d_bits)
        for j in range(16):
            q0 = int(math.floor(vals[base + j] * inv_d + 8.5))
            q1 = int(math.floor(vals[base + j + 16] * inv_d + 8.5))
            if q0 < 0: q0 = 0
            elif q0 > 15: q0 = 15
            if q1 < 0: q1 = 0
            elif q1 > 15: q1 = 15
            out[off + 2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
    return bytes(out)

def _quant_ternary_128(blk_vals):
    """Absmean BitNet b1.58 ternary quantization of 128 floats -> (d_f16_bits, 64 pair nibbles)."""
    s = 0.0
    for v in blk_vals:
        if not math.isfinite(v):
            raise ValueError("Non-finite float (NaN/Inf) encountered during TQ1_58 quantization")
        s += abs(v)
    mean_abs = s / 128.0
    if mean_abs < 1e-12:
        return 0, [4] * 64  # pair (0, 0) -> 3*1 + 1 = 4
    inv_s = 1.0 / mean_abs
    d_bits = f32_to_f16_bits(mean_abs)
    pairs = [0] * 64
    for p in range(64):
        v0 = blk_vals[2 * p] * inv_s
        v1 = blk_vals[2 * p + 1] * inv_s
        t0 = 2 if v0 >= 0.5 else (0 if v0 <= -0.5 else 1)
        t1 = 2 if v1 >= 0.5 else (0 if v1 <= -0.5 else 1)
        pairs[p] = 3 * t0 + t1
    return d_bits, pairs

def quantize_tq1_58_rowmajor(vals, ne0):
    """Quantize row-major floats (ne0 multiple of 128) -> asmie_block_tq1_58_t (34B/128)."""
    if ne0 <= 0 or (ne0 % 128) != 0:
        raise ValueError(f"TQ1_58 requires ne0 % 128 == 0, got {ne0}")
    n = len(vals)
    if (n % 128) != 0:
        raise ValueError(f"TQ1_58 requires element count % 128 == 0, got {n}")
    nb = n // 128
    out = bytearray(nb * 34)
    pack_into = struct.pack_into
    for b in range(nb):
        d_bits, pairs = _quant_ternary_128(vals[b * 128 : (b + 1) * 128])
        off = b * 34
        pack_into("<H", out, off, d_bits)
        for j in range(32):
            out[off + 2 + j] = (pairs[j] & 0x0F) | ((pairs[j + 32] & 0x0F) << 4)
    return bytes(out)

def quantize_tq1_58_tiles(vals, m_rows, k_cols):
    """
    Pack 2D matrix [M, K] (row-major, K % 128 == 0) into 16x128 T-MAC compute tiles
    (asmie_tile_tq1_58_t, 544B each, exact match to include/asmie/asmie_types.h).
    """
    if k_cols <= 0 or (k_cols % 128) != 0:
        raise ValueError(f"TQ1_58_TILE requires K % 128 == 0, got {k_cols}")
    k_blocks = k_cols // 128
    m_tiles = (m_rows + 15) // 16
    out = bytearray(m_tiles * k_blocks * 544)
    pack_into = struct.pack_into
    zero_pairs = [4] * 64

    tile_idx = 0
    for tm in range(m_tiles):
        r0 = tm * 16
        for tk in range(k_blocks):
            c0 = tk * 128
            tile_off = tile_idx * 544
            row_pairs = []
            for r in range(16):
                row_i = r0 + r
                if row_i < m_rows:
                    base = row_i * k_cols + c0
                    d_bits, pairs = _quant_ternary_128(vals[base : base + 128])
                else:
                    d_bits, pairs = 0, zero_pairs
                pack_into("<H", out, tile_off + r * 2, d_bits)
                row_pairs.append(pairs)

            qs_base = tile_off + 32
            for g in range(16):
                g_off = qs_base + g * 32
                p0 = 4 * g
                p1 = p0 + 1
                p2 = p0 + 2
                p3 = p0 + 3
                for r in range(16):
                    pr = row_pairs[r]
                    out[g_off + r]      = (pr[p0] & 0x0F) | ((pr[p2] & 0x0F) << 4)
                    out[g_off + 16 + r] = (pr[p1] & 0x0F) | ((pr[p3] & 0x0F) << 4)
            tile_idx += 1
    return bytes(out)

def dequantize_to_f32(raw, dtype, ne):
    """Dequantize common tensor formats back to a Python list of float32 values."""
    total = 1
    for d in ne:
        total *= d
    if dtype == DTYPE_F32:
        arr = array.array("f")
        arr.frombytes(raw[: total * 4])
        if sys.byteorder != "little":
            arr.byteswap()
        return list(arr)
    if dtype == DTYPE_F16:
        return [struct.unpack_from("<e", raw, i * 2)[0] for i in range(total)]
    if dtype == DTYPE_BF16:
        return [bf16_bits_to_f32(struct.unpack_from("<H", raw, i * 2)[0]) for i in range(total)]
    if dtype == DTYPE_Q8_0:
        nb = total // 32
        out = [0.0] * total
        for b in range(nb):
            off = b * 34
            d = struct.unpack_from("<e", raw, off)[0]
            for i in range(32):
                q = raw[off + 2 + i]
                if q >= 128:
                    q -= 256
                out[b * 32 + i] = d * q
        return out
    if dtype == DTYPE_Q4_0:
        nb = total // 32
        out = [0.0] * total
        for b in range(nb):
            off = b * 18
            d = struct.unpack_from("<e", raw, off)[0]
            for j in range(16):
                byte = raw[off + 2 + j]
                out[b * 32 + j]      = d * ((byte & 0x0F) - 8)
                out[b * 32 + j + 16] = d * ((byte >> 4) - 8)
        return out
    if dtype == DTYPE_Q4_1:
        nb = total // 32
        out = [0.0] * total
        for b in range(nb):
            off = b * 20
            d, m = struct.unpack_from("<ee", raw, off)
            for j in range(16):
                byte = raw[off + 4 + j]
                out[b * 32 + j]      = d * (byte & 0x0F) + m
                out[b * 32 + j + 16] = d * (byte >> 4) + m
        return out
    if dtype == DTYPE_Q4_K:
        nb = total // 256
        out = [0.0] * total
        for b in range(nb):
            off = b * 144
            d, dmin = struct.unpack_from("<ee", raw, off)
            sc = raw[off + 4 : off + 16]
            qs = raw[off + 16 : off + 144]
            is_idx = 0
            q_pos = 0
            out_pos = b * 256
            for _ in range(4):
                def _get_sm(j, sc=sc):
                    if j < 4:
                        return sc[j] & 63, sc[j + 4] & 63
                    return ((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
                            (sc[j + 4] >> 4)  | ((sc[j] >> 6) << 4))
                s1, m1 = _get_sm(is_idx)
                s2, m2 = _get_sm(is_idx + 1)
                d1, mn1 = d * s1, dmin * m1
                d2, mn2 = d * s2, dmin * m2
                for l in range(32):
                    out[out_pos + l]      = d1 * (qs[q_pos + l] & 0x0F) - mn1
                    out[out_pos + 32 + l] = d2 * (qs[q_pos + l] >> 4)   - mn2
                out_pos += 64
                q_pos += 32
                is_idx += 2
        return out
    if dtype == DTYPE_Q6_K:
        nb = total // 256
        out = [0.0] * total
        for b in range(nb):
            off = b * 210
            ql = raw[off : off + 128]
            qh = raw[off + 128 : off + 192]
            sc = raw[off + 192 : off + 208]
            d = struct.unpack_from("<e", raw, off + 208)[0]
            for n_half in range(2):
                ql_off = n_half * 64
                qh_off = n_half * 32
                sc_off = n_half * 8
                y_off = b * 256 + n_half * 128
                for l in range(32):
                    is_i = l // 16
                    q1 = ((ql[ql_off + l] & 0xF)      | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
                    q2 = ((ql[ql_off + l + 32] & 0xF) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
                    q3 = ((ql[ql_off + l] >> 4)       | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
                    q4 = ((ql[ql_off + l + 32] >> 4)  | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32
                    s0 = sc[sc_off + is_i + 0] - (256 if sc[sc_off + is_i + 0] >= 128 else 0)
                    s2 = sc[sc_off + is_i + 2] - (256 if sc[sc_off + is_i + 2] >= 128 else 0)
                    s4 = sc[sc_off + is_i + 4] - (256 if sc[sc_off + is_i + 4] >= 128 else 0)
                    s6 = sc[sc_off + is_i + 6] - (256 if sc[sc_off + is_i + 6] >= 128 else 0)
                    out[y_off + l + 0]  = d * s0 * q1
                    out[y_off + l + 32] = d * s2 * q2
                    out[y_off + l + 64] = d * s4 * q3
                    out[y_off + l + 96] = d * s6 * q4
        return out
    if dtype == DTYPE_TQ1_58:
        dec = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1))
        nb = total // 128
        out = [0.0] * total
        for b in range(nb):
            off = b * 34
            d = struct.unpack_from("<e", raw, off)[0]
            for j in range(32):
                byte = raw[off + 2 + j]
                w0, w1 = dec[min(byte & 0x0F, 8)]
                w2, w3 = dec[min(byte >> 4, 8)]
                out[b * 128 + 2 * j]          = d * w0
                out[b * 128 + 2 * j + 1]      = d * w1
                out[b * 128 + 64 + 2 * j]     = d * w2
                out[b * 128 + 64 + 2 * j + 1] = d * w3
        return out
    if dtype == DTYPE_TQ1_58_TILE:
        dec = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1))
        k_cols = ne[0]
        m_rows = ne[1] if len(ne) >= 2 else 1
        k_blocks = k_cols // 128
        m_tiles = (m_rows + 15) // 16
        out = [0.0] * (m_rows * k_cols)
        tidx = 0
        for tm in range(m_tiles):
            r0 = tm * 16
            for tk in range(k_blocks):
                c0 = tk * 128
                toff = tidx * 544
                scales = [struct.unpack_from("<e", raw, toff + r * 2)[0] for r in range(16)]
                qs_base = toff + 32
                for g in range(16):
                    goff = qs_base + g * 32
                    for r in range(16):
                        row_i = r0 + r
                        if row_i >= m_rows:
                            continue
                        sc = scales[r]
                        b0 = raw[goff + r]
                        b1 = raw[goff + 16 + r]
                        pairs = (b0 & 0x0F, b1 & 0x0F, b0 >> 4, b1 >> 4)
                        for pi, nib in enumerate(pairs):
                            w0, w1 = dec[min(nib, 8)]
                            col = c0 + 2 * (4 * g + pi)
                            out[row_i * k_cols + col]     = sc * w0
                            out[row_i * k_cols + col + 1] = sc * w1
                tidx += 1
        return out
    if dtype == DTYPE_I8:
        return [float(struct.unpack_from("<b", raw, i)[0]) for i in range(total)]
    if dtype == DTYPE_U8:
        return [float(raw[i]) for i in range(total)]
    if dtype == DTYPE_MXFP4:
        return dequantize_mxfp4(raw, total)
    raise ValueError(f"Unsupported dequantization dtype id {dtype}")

_MXFP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_MXFP4_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

def _e8m0_to_f32(e):
    if e == 0:
        return math.ldexp(1.0, -127)
    if e == 255:
        return float("nan")
    return math.ldexp(1.0, e - 127)

def _quant_e2m1_nib(val):
    sign = 8 if math.copysign(1.0, val) < 0.0 and val != 0.0 else 0
    mag = abs(val)
    best_i = 0
    best_d = abs(mag - _MXFP4_E2M1_POS[0])
    for idx in range(1, 8):
        d = abs(mag - _MXFP4_E2M1_POS[idx])
        if d < best_d:
            best_d = d
            best_i = idx
    return sign | best_i

def quantize_mxfp4(vals, k_cols):
    """Quantize FP32 weights into OCP MX v1.0 MXFP4 (17B/32-elem split-half E8M0+E2M1)."""
    if k_cols % 32 != 0:
        raise ValueError(f"MXFP4 requires k_cols % 32 == 0, got {k_cols}")
    total = len(vals)
    nb = total // 32
    out = bytearray(nb * 17)
    for b in range(nb):
        base = b * 32
        amax = 0.0
        for i in range(32):
            av = abs(vals[base + i])
            if av > amax:
                amax = av
        ooff = b * 17
        if amax == 0.0 or not math.isfinite(amax):
            out[ooff] = 0
            continue
        # Tightest power-of-2 shared exponent so amax / 2^(e-127) <= 6.0
        exp_val = math.ceil(math.log2(amax / 6.0))
        e = max(1, min(254, int(exp_val) + 127))
        inv_scale = math.ldexp(1.0, -(e - 127))
        out[ooff] = e
        for j in range(16):
            q_lo = _quant_e2m1_nib(vals[base + j] * inv_scale)
            q_hi = _quant_e2m1_nib(vals[base + j + 16] * inv_scale)
            out[ooff + 1 + j] = (q_lo & 0x0F) | ((q_hi & 0x0F) << 4)
    return bytes(out)

def dequantize_mxfp4(raw, total):
    """Dequantize OCP MX v1.0 MXFP4 (17B/32-elem split-half E8M0+E2M1) to FP32 list."""
    nb = (total + 31) // 32
    out = [0.0] * total
    for b in range(nb):
        off = b * 17
        scale = _e8m0_to_f32(raw[off])
        base = b * 32
        for j in range(16):
            byte = raw[off + 1 + j]
            if base + j < total:
                out[base + j] = _MXFP4_E2M1_LUT[byte & 0x0F] * scale
            if base + j + 16 < total:
                out[base + j + 16] = _MXFP4_E2M1_LUT[byte >> 4] * scale
    return out

def _splitmix64_next(state):
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

def build_asml_lora_bytes(hp, rank=4, alpha=8.0, targets="wq,wv", seed=42,
                          init_scale=0.02, include_sha256=True,
                          peft_safetensors_path=None):
    """Build a valid ASMIE LoRA ('.asml') container matching include/asmie/asmie_frontier.h."""
    target_specs = (
        ("wq",     LORA_TARGET_WQ,    "H",   "H"),
        ("wk",     LORA_TARGET_WK,    "H",   "KV"),
        ("wv",     LORA_TARGET_WV,    "H",   "KV"),
        ("wo",     LORA_TARGET_WO,    "H",   "H"),
        ("w_gate", LORA_TARGET_WGATE, "H",   "FFN"),
        ("w_up",   LORA_TARGET_WUP,   "H",   "FFN"),
        ("w_down", LORA_TARGET_WDOWN, "FFN", "H"),
    )
    alias_to_name = {
        "wq": "wq", "q": "wq", "q_proj": "wq",
        "wk": "wk", "k": "wk", "k_proj": "wk",
        "wv": "wv", "v": "wv", "v_proj": "wv",
        "wo": "wo", "o": "wo", "o_proj": "wo",
        "w_gate": "w_gate", "gate": "w_gate", "gate_proj": "w_gate",
        "w_up": "w_up", "up": "w_up", "up_proj": "w_up",
        "w_down": "w_down", "down": "w_down", "down_proj": "w_down",
    }

    n_layers = int(hp.get("n_layers", 0))
    hidden_size = int(hp.get("hidden_size", 0))
    n_heads = int(hp.get("n_heads", 0))
    n_kv_heads = int(hp.get("n_kv_heads", n_heads))
    head_dim = int(hp.get("head_dim", (hidden_size // n_heads) if n_heads > 0 else 0))
    kv_dim = n_kv_heads * head_dim
    ffn_dim = int(hp.get("intermediate_size", 0))

    if n_layers < 1 or hidden_size < 1 or kv_dim < 1 or ffn_dim < 1:
        raise ValueError("Invalid base model geometry for .asml LoRA export")
    if rank < 1 or rank > 1024:
        raise ValueError(f"--lora-rank must be in [1, 1024], got {rank}")
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"--lora-alpha must be finite > 0, got {alpha}")

    dim_lookup = {"H": hidden_size, "KV": kv_dim, "FFN": ffn_dim}

    # Optional PEFT SafeTensors adapter import
    peft_mats = {}
    if peft_safetensors_path:
        with open(peft_safetensors_path, "rb") as f:
            sraw = f.read()
        if len(sraw) < 16:
            raise ValueError("PEFT SafeTensors file too small")
        shdr_len = struct.unpack_from("<Q", sraw, 0)[0]
        if shdr_len < 2 or shdr_len > len(sraw) - 8:
            raise ValueError("Invalid PEFT SafeTensors header length")
        shdr = json.loads(sraw[8 : 8 + shdr_len].decode("utf-8"))
        sbase = 8 + shdr_len
        sdmap = {"F32": DTYPE_F32, "F16": DTYPE_F16, "BF16": DTYPE_BF16}
        proj_pat = re.compile(
            r"(?:layers|blk|h)\.(\d+)\.(?:self_attn|attention|mlp|feed_forward)?\.?"
            r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|wq|wk|wv|wo|w1|w2|w3)\."
            r"(lora_A|lora_B)(?:\.[^.]+)?\.weight$"
        )
        for name, info in shdr.items():
            if name == "__metadata__":
                continue
            m = proj_pat.search(name)
            if not m:
                continue
            lidx = int(m.group(1))
            pname = m.group(2)
            ab = m.group(3)
            canon = alias_to_name.get(pname)
            if not canon:
                if pname == "w1":
                    canon = "w_gate"
                elif pname == "w3":
                    canon = "w_up"
                elif pname == "w2":
                    canon = "w_down"
                else:
                    continue
            dt = sdmap.get(info.get("dtype"))
            if dt is None:
                raise ValueError(f"Unsupported PEFT tensor dtype {info.get('dtype')!r} for {name!r}")
            s0, s1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            shape = [int(x) for x in info["shape"]]
            vals = dequantize_to_f32(sraw[sbase + s0 : sbase + s1], dt, list(reversed(shape)))
            peft_mats[(lidx, canon, ab)] = (shape, vals)

    # Determine target_mask
    target_mask = 0
    if peft_mats and targets == "auto":
        for (_, canon, _) in peft_mats:
            for tname, tbit, _, _ in target_specs:
                if tname == canon:
                    target_mask |= tbit
    else:
        for tok in str(targets).split(","):
            tok_s = tok.strip().lower()
            if not tok_s:
                continue
            canon = alias_to_name.get(tok_s)
            if not canon:
                raise ValueError(f"Unknown --lora-targets entry {tok!r}")
            for tname, tbit, _, _ in target_specs:
                if tname == canon:
                    target_mask |= tbit
    if target_mask == 0:
        raise ValueError("LoRA target_mask is empty; specify e.g. --lora-targets wq,wv")

    rng_state = (int(seed) ^ 0xA51E10CA2026) & 0xFFFFFFFFFFFFFFFF
    payload = bytearray()

    for lidx in range(n_layers):
        for tname, tbit, in_key, out_key in target_specs:
            if (target_mask & tbit) == 0:
                continue
            in_d = dim_lookup[in_key]
            out_d = dim_lookup[out_key]
            n_a = rank * in_d
            n_b = out_d * rank

            if (lidx, tname, "lora_A") in peft_mats:
                _, a_vals = peft_mats[(lidx, tname, "lora_A")]
                if len(a_vals) != n_a:
                    raise ValueError(f"PEFT layer {lidx} {tname} lora_A size mismatch ({len(a_vals)} vs {n_a})")
            else:
                a_vals = []
                for _ in range(n_a):
                    rng_state, u = _splitmix64_next(rng_state)
                    v = ((u >> 11) * (1.0 / (1 << 53)) * 2.0 - 1.0) * float(init_scale)
                    a_vals.append(v)

            if (lidx, tname, "lora_B") in peft_mats:
                _, b_vals = peft_mats[(lidx, tname, "lora_B")]
                if len(b_vals) != n_b:
                    raise ValueError(f"PEFT layer {lidx} {tname} lora_B size mismatch ({len(b_vals)} vs {n_b})")
            else:
                b_vals = []
                for _ in range(n_b):
                    rng_state, u = _splitmix64_next(rng_state)
                    v = ((u >> 11) * (1.0 / (1 << 53)) * 2.0 - 1.0) * float(init_scale)
                    b_vals.append(v)

            payload.extend(struct.pack(f"<{n_a}f", *a_vals))
            payload.extend(struct.pack(f"<{n_b}f", *b_vals))

    flags = LORA_FLAG_HAS_SHA256 if include_sha256 else 0
    hdr = struct.pack(
        "<IHHIIIfIIIIQ",
        LORA_MAGIC,
        LORA_VERSION,
        0,
        flags,
        n_layers,
        rank,
        float(alpha),
        hidden_size,
        kv_dim,
        ffn_dim,
        target_mask,
        len(payload),
    )
    assert len(hdr) == 48
    prefix = hdr + bytes(payload)
    if include_sha256:
        digest = hashlib.sha256(prefix).digest()
        blob = prefix + digest
    else:
        blob = prefix
    return blob, {
        "n_layers": n_layers,
        "rank": rank,
        "alpha": float(alpha),
        "hidden_size": hidden_size,
        "kv_dim": kv_dim,
        "ffn_dim": ffn_dim,
        "target_mask": target_mask,
        "payload_bytes": len(payload),
    }

# ============================================================================
# Canonical Tensor Name Mapper (Matches src/formats/format_dispatch.c)
# ============================================================================

def map_tensor_name_to_role(name):
    s = name[1:] if name.startswith("/") else name
    global_map = {
        "token_embd.weight": ROLE_TOK_EMB,
        "model.embed_tokens.weight": ROLE_TOK_EMB,
        "embed_tokens.weight": ROLE_TOK_EMB,
        "tok_embeddings.weight": ROLE_TOK_EMB,
        "transformer.wte.weight": ROLE_TOK_EMB,
        "wte.weight": ROLE_TOK_EMB,
        "tok_emb": ROLE_TOK_EMB,
        "position_embd.weight": ROLE_POS_EMB,
        "transformer.wpe.weight": ROLE_POS_EMB,
        "wpe.weight": ROLE_POS_EMB,
        "output_norm.weight": ROLE_OUT_NORM_W,
        "model.norm.weight": ROLE_OUT_NORM_W,
        "norm.weight": ROLE_OUT_NORM_W,
        "transformer.ln_f.weight": ROLE_OUT_NORM_W,
        "output_norm.bias": ROLE_OUT_NORM_B,
        "model.norm.bias": ROLE_OUT_NORM_B,
        "transformer.ln_f.bias": ROLE_OUT_NORM_B,
        "output.weight": ROLE_LM_HEAD,
        "lm_head.weight": ROLE_LM_HEAD,
        "lm_head": ROLE_LM_HEAD,
    }
    if s in global_map:
        return global_map[s], LAYER_NONE, EXPERT_NONE

    prefixes = (
        "blk.", "model.layers.", "layers.", "transformer.h.", "h.",
        "backbone.layers.", "rwkv.blocks.", "blocks.", "layer.", "layer_"
    )
    layer_idx = LAYER_NONE
    sub = None
    for p in prefixes:
        if s.startswith(p):
            rest = s[len(p):]
            j = 0
            while j < len(rest) and rest[j].isdigit():
                j += 1
            if j > 0 and j < len(rest) and rest[j] in (".", "_"):
                layer_idx = int(rest[:j])
                sub = rest[j + 1:]
                break
    if sub is None:
        return ROLE_UNKNOWN, LAYER_NONE, EXPERT_NONE

    layer_map = {
        "attn_norm.weight": ROLE_ATTN_NORM_W,
        "input_layernorm.weight": ROLE_ATTN_NORM_W,
        "attention_norm.weight": ROLE_ATTN_NORM_W,
        "ln_1.weight": ROLE_ATTN_NORM_W,
        "attn_norm.bias": ROLE_ATTN_NORM_B,
        "input_layernorm.bias": ROLE_ATTN_NORM_B,
        "attn_sub_norm.weight": ROLE_ATTN_SUB_NORM_W,
        "self_attn.attn_sub_norm.weight": ROLE_ATTN_SUB_NORM_W,
        "attn_q.weight": ROLE_ATTN_WQ,
        "self_attn.q_proj.weight": ROLE_ATTN_WQ,
        "attention.wq.weight": ROLE_ATTN_WQ,
        "attn_k.weight": ROLE_ATTN_WK,
        "self_attn.k_proj.weight": ROLE_ATTN_WK,
        "attention.wk.weight": ROLE_ATTN_WK,
        "attn_v.weight": ROLE_ATTN_WV,
        "self_attn.v_proj.weight": ROLE_ATTN_WV,
        "attention.wv.weight": ROLE_ATTN_WV,
        "attn_output.weight": ROLE_ATTN_WO,
        "self_attn.o_proj.weight": ROLE_ATTN_WO,
        "attention.wo.weight": ROLE_ATTN_WO,
        "attn_q.bias": ROLE_ATTN_BQ,
        "self_attn.q_proj.bias": ROLE_ATTN_BQ,
        "attn_k.bias": ROLE_ATTN_BK,
        "self_attn.k_proj.bias": ROLE_ATTN_BK,
        "attn_v.bias": ROLE_ATTN_BV,
        "self_attn.v_proj.bias": ROLE_ATTN_BV,
        "attn_output.bias": ROLE_ATTN_BO,
        "self_attn.o_proj.bias": ROLE_ATTN_BO,
        "attn_qkv.weight": ROLE_ATTN_WQKV,
        "self_attn.qkv_proj.weight": ROLE_ATTN_WQKV,
        "attn_qkv.bias": ROLE_ATTN_BQKV,
        "ffn_norm.weight": ROLE_FFN_NORM_W,
        "post_attention_layernorm.weight": ROLE_FFN_NORM_W,
        "ln_2.weight": ROLE_FFN_NORM_W,
        "ffn_norm.bias": ROLE_FFN_NORM_B,
        "post_attention_layernorm.bias": ROLE_FFN_NORM_B,
        "ffn_sub_norm.weight": ROLE_FFN_SUB_NORM_W,
        "mlp.ffn_sub_norm.weight": ROLE_FFN_SUB_NORM_W,
        "ffn_gate.weight": ROLE_FFN_W_GATE,
        "mlp.gate_proj.weight": ROLE_FFN_W_GATE,
        "feed_forward.w1.weight": ROLE_FFN_W_GATE,
        "ffn_up.weight": ROLE_FFN_W_UP,
        "mlp.up_proj.weight": ROLE_FFN_W_UP,
        "feed_forward.w3.weight": ROLE_FFN_W_UP,
        "ffn_down.weight": ROLE_FFN_W_DOWN,
        "mlp.down_proj.weight": ROLE_FFN_W_DOWN,
        "feed_forward.w2.weight": ROLE_FFN_W_DOWN,
        "ffn_gate_inp.weight": ROLE_MOE_ROUTER_W,
        "block_sparse_moe.gate.weight": ROLE_MOE_ROUTER_W,
        "mlp.gate.weight": ROLE_MOE_ROUTER_W,
        "attn_q_a.weight": ROLE_MLA_WQ_A,
        "attn_q_a_norm.weight": ROLE_MLA_Q_A_NORM,
        "attn_q_b.weight": ROLE_MLA_WQ_B,
        "attn_kv_a_mqa.weight": ROLE_MLA_WKV_A,
        "attn_kv_a_norm.weight": ROLE_MLA_KV_A_NORM,
        "attn_kv_b.weight": ROLE_MLA_WKV_B,
        "ssm_in.weight": ROLE_SSM_IN_PROJ,
        "ssm_conv1d.weight": ROLE_SSM_CONV1D_W,
        "ssm_conv1d.bias": ROLE_SSM_CONV1D_B,
        "ssm_x.weight": ROLE_SSM_X_PROJ,
        "ssm_dt.weight": ROLE_SSM_DT_PROJ_W,
        "ssm_dt.bias": ROLE_SSM_DT_PROJ_B,
        "ssm_a.weight": ROLE_SSM_A_LOG,
        "ssm_d.weight": ROLE_SSM_D_SKIP,
        "ssm_out.weight": ROLE_SSM_OUT_PROJ,
    }
    if sub in layer_map:
        return layer_map[sub], layer_idx, EXPERT_NONE

    # MoE expert weights (Mixtral / Qwen-MoE / DeepSeek-MoE / GGUF)
    for eprefix in ("block_sparse_moe.experts.", "mlp.experts.", "experts."):
        if sub.startswith(eprefix):
            erest = sub[len(eprefix):]
            j = 0
            while j < len(erest) and erest[j].isdigit():
                j += 1
            if j > 0 and j < len(erest) and erest[j] == ".":
                eidx = int(erest[:j])
                esub = erest[j + 1:]
                if esub in ("w1.weight", "gate_proj.weight"):
                    return ROLE_MOE_EXP_GATE, layer_idx, eidx
                if esub in ("w3.weight", "up_proj.weight"):
                    return ROLE_MOE_EXP_UP, layer_idx, eidx
                if esub in ("w2.weight", "down_proj.weight"):
                    return ROLE_MOE_EXP_DOWN, layer_idx, eidx
    for gg_ep, role in (("ffn_gate.", ROLE_MOE_EXP_GATE),
                        ("ffn_up.", ROLE_MOE_EXP_UP),
                        ("ffn_down.", ROLE_MOE_EXP_DOWN)):
        if sub.startswith(gg_ep) and sub.endswith(".weight"):
            mid = sub[len(gg_ep) : -len(".weight")]
            if mid.isdigit():
                return role, layer_idx, int(mid)

    return ROLE_UNKNOWN, layer_idx, EXPERT_NONE

# ============================================================================
# Native `.asmie` v1 Writer & C Header Emitter
# ============================================================================

def pack_vocab_section(vocab):
    """
    Pack embedded XIP vocab section matching src/formats/format_native.c:
      +0  (32B): asmie_file_vocab_header_t
      +32 (4V) : uint32_t token_offsets[V]
      +32+4V   : float    token_scores[V]
      +32+8V   : uint16_t token_lens[V]
      +32+10V  : char     string_blob[string_blob_bytes] (each piece NUL-terminated)
      optional : char     merges_blob (newline-delimited + NUL) if n_merges > 0
    """
    if not vocab or not vocab.get("tokens"):
        return b""
    tokens = vocab["tokens"]
    vsize = len(tokens)
    scores = vocab.get("scores") or [0.0] * vsize
    merges = vocab.get("merges") or []
    tok_type = vocab.get("type", TOK_SPM)
    bos_id = vocab.get("bos_id", 1 if vsize > 1 else 0)
    eos_id = vocab.get("eos_id", 2 if vsize > 2 else 0)
    pad_id = vocab.get("pad_id", -1)
    unk_id = vocab.get("unk_id", 0)

    offsets = []
    lens = []
    sblob = bytearray()
    for t in tokens:
        tb = t.encode("utf-8") if isinstance(t, str) else bytes(t)
        if len(tb) > 65535:
            raise ValueError(f"Vocabulary token length {len(tb)} exceeds 65535-byte uint16 limit")
        offsets.append(len(sblob))
        lens.append(len(tb))
        sblob.extend(tb)
        sblob.append(0)

    mblob = bytearray()
    for m in merges:
        mb = m.encode("utf-8") if isinstance(m, str) else bytes(m)
        mblob.extend(mb)
        mblob.append(ord("\n"))
    if merges:
        mblob.append(0)

    vhdr = struct.pack(
        "<IIiiiiII",
        tok_type, vsize, bos_id, eos_id, pad_id, unk_id, len(merges), len(sblob)
    )
    out = bytearray(vhdr)
    out.extend(struct.pack(f"<{vsize}I", *offsets))
    out.extend(struct.pack(f"<{vsize}f", *[float(s) for s in scores[:vsize]]))
    out.extend(struct.pack(f"<{vsize}H", *lens))
    out.extend(sblob)
    out.extend(mblob)
    return bytes(out)

def build_asmie_v1_bytes(hparams, tensors, vocab=None, tensor_align=64, include_sha256=False):
    """
    Build a complete, 64B-aligned, CRC32-verified `.asmie` v1 binary buffer.
    Each tensor dict has: role, layer_idx, expert_idx, dtype, flags, ne (list 1..4),
    data (bytes), and optional name (str).
    When include_sha256=True, sets ASMIE_FILE_FLAG_HAS_SHA256 and appends a trailing
    32-byte SHA-256 digest over bytes [0..total_file_size-32).
    """
    n_tensors = len(tensors)
    vocab_bytes = pack_vocab_section(vocab) if vocab else b""

    file_flags = FILE_FLAG_XIP_READY | FILE_FLAG_HAS_CRC32
    if vocab_bytes:
        file_flags |= FILE_FLAG_HAS_VOCAB
    if any(t["dtype"] == DTYPE_TQ1_58_TILE for t in tensors):
        file_flags |= FILE_FLAG_LUT_PACKED
    if include_sha256:
        file_flags |= FILE_FLAG_HAS_SHA256

    cursor = 192 + n_tensors * 64
    vocab_offset = cursor if vocab_bytes else 0
    cursor += len(vocab_bytes)

    cursor = align_up(cursor, tensor_align)
    data_offset = cursor

    placed = []
    for t in tensors:
        cursor = align_up(cursor, tensor_align)
        t_off = cursor
        t_data = t["data"]
        cursor += len(t_data)
        placed.append((t, t_off, len(t_data)))
    content_end = cursor
    total_file_size = content_end + (32 if include_sha256 else 0)

    hp = struct.pack(
        "<15I5f12I",
        hparams.get("arch", ARCH_LLAMA),
        hparams.get("norm_type", NORM_RMS),
        hparams.get("act_type", ACT_SWIGLU),
        hparams.get("rope_mode", ROPE_LLAMA),
        hparams.get("weight_dtype", DTYPE_F32),
        hparams.get("model_flags", 0),
        hparams.get("vocab_size", 0),
        hparams.get("hidden_size", 0),
        hparams.get("intermediate_size", 0),
        hparams.get("n_layers", 0),
        hparams.get("n_heads", 0),
        hparams.get("n_kv_heads", hparams.get("n_heads", 0)),
        hparams.get("head_dim", 0),
        hparams.get("max_seq_len", 256),
        hparams.get("rope_dim", hparams.get("head_dim", 0)),
        float(hparams.get("rope_freq_base", 10000.0)),
        float(hparams.get("rope_freq_scale", 1.0)),
        float(hparams.get("norm_eps", 1e-5)),
        float(hparams.get("attn_logit_softcap", 0.0)),
        float(hparams.get("final_logit_softcap", 0.0)),
        hparams.get("sliding_window", 0),
        hparams.get("kv_lora_rank", 0),
        hparams.get("q_lora_rank", 0),
        hparams.get("qk_nope_head_dim", 0),
        hparams.get("qk_rope_head_dim", 0),
        hparams.get("v_head_dim", hparams.get("head_dim", 0)),
        hparams.get("n_experts", 0),
        hparams.get("n_experts_used", 0),
        hparams.get("expert_ffn_dim", 0),
        hparams.get("ssm_d_state", 0),
        hparams.get("ssm_d_conv", 0),
        hparams.get("ssm_dt_rank", 0),
    )

    body = bytearray()
    body.extend(hp)

    for t, t_off, t_sz in placed:
        ne = list(t["ne"])
        n_dims = len(ne)
        while len(ne) < 4:
            ne.append(1)
        tname = t.get("name") or f"r{t['role']}_l{t['layer_idx']}_e{t['expert_idx']}"
        tflags = t.get("flags", 0)
        if t["dtype"] == DTYPE_TQ1_58_TILE:
            tflags |= TENSOR_FLAG_LUT_TILED
        desc = struct.pack(
            "<QHHHH6I3Q",
            fnv1a_64(tname),
            t["role"],
            t["layer_idx"],
            t["expert_idx"],
            t["dtype"],
            tflags,
            n_dims,
            ne[0], ne[1], ne[2], ne[3],
            t_off,
            t_sz,
            0,
        )
        body.extend(desc)

    if vocab_bytes:
        body.extend(vocab_bytes)

    for t, t_off, _ in placed:
        cur_file_off = 64 + len(body)
        if t_off > cur_file_off:
            body.extend(b"\x00" * (t_off - cur_file_off))
        body.extend(t["data"])

    crc32 = zlib.crc32(body) & 0xFFFFFFFF
    hdr = struct.pack(
        "<4sHHIIIIIIQIIQQ",
        b"ASMI",
        1,
        64,
        file_flags,
        tensor_align,
        n_tensors,
        64,
        192,
        crc32,
        vocab_offset,
        len(vocab_bytes),
        128,
        data_offset,
        total_file_size,
    )
    assert len(hdr) == 64 and len(hdr) + len(body) == content_end
    prefix = bytes(hdr) + bytes(body)
    if include_sha256:
        digest = hashlib.sha256(prefix).digest()
        blob = prefix + digest
        assert len(blob) == total_file_size
        return blob
    return prefix

def emit_c_header(blob, out_path, symbol="asmie_micro_llm_blob", align=16):
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", symbol):
        raise ValueError(f"Invalid C identifier for --c-symbol: {symbol!r}")
    guard = re.sub(r"[^A-Za-z0-9_]", "_", os.path.basename(out_path).upper())
    if not guard or guard[0].isdigit():
        guard = "ASMIE_" + guard
    lines = [
        "/* Auto-generated by ASMIE tools/convert_to_asmie.py - XIP Flash Model Blob */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f"#define {symbol.upper()}_SIZE ((size_t){len(blob)}U)",
        "",
        "#if defined(__GNUC__) || defined(__clang__)",
        f"static const uint8_t {symbol}[{len(blob)}] __attribute__((aligned({align}))) = {{",
        "#else",
        f"static const uint8_t {symbol}[{len(blob)}] = {{",
        "#endif",
    ]
    for i in range(0, len(blob), 16):
        chunk = blob[i : i + 16]
        hex_str = ", ".join(f"0x{b:02X}U" for b in chunk)
        comma = "," if (i + 16 < len(blob)) else ""
        lines.append(f"    {hex_str}{comma}")
    lines.extend([
        "};",
        "",
        f"#endif /* {guard} */",
        "",
    ])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ============================================================================
# ASMIE-NANO ("ASMN") Binary Exporter & Harvard PROGMEM C Header Emitter
# Exact layout match for include/asmie/asmie_nano.h (v0.3.0 frozen ABI)
# ============================================================================

NANO_MAGIC          = 0x4E4D5341  # "ASMN" little-endian
NANO_VERSION        = 1
NANO_FMT_TQ2        = 1           # 2-bit ternary, 4 trits/byte: 00=0, 01=+1, 10=-1, 11=0
NANO_FMT_Q4         = 2           # 4-bit signed symmetric, 2 nibbles/byte: lo=[3:0], hi=[7:4]
NANO_FLAG_HAS_CRC32 = 1 << 0
NANO_FLAG_TIE_EMB   = 1 << 1
NANO_FLAG_XIP_FLASH = 1 << 2

def _quantize_nano_q7_i8(vals):
    """Quantize FP32 embedding tensor to signed Q7 int8_t in [-127, 127]."""
    amax = 0.0
    for v in vals:
        av = abs(v)
        if av > amax:
            amax = av
    out = bytearray(len(vals))
    if amax == 0.0:
        return bytes(out)
    inv = 127.0 / amax
    for i, v in enumerate(vals):
        q = int(math.floor(v * inv + 0.5)) if v >= 0.0 else -int(math.floor(-v * inv + 0.5))
        if q > 127:
            q = 127
        elif q < -127:
            q = -127
        out[i] = q & 0xFF
    return bytes(out)

def _quantize_nano_q17_norm(vals, dim):
    """Quantize FP32 norm weights to uint8_t Q1.7 (128 = 1.0)."""
    if vals is None:
        return bytes([128] * dim)
    if len(vals) < dim:
        vals = list(vals) + [1.0] * (dim - len(vals))
    out = bytearray(dim)
    for i in range(dim):
        q = int(math.floor(vals[i] * 128.0 + 0.5))
        if q < 0:
            q = 0
        elif q > 255:
            q = 255
        out[i] = q
    return bytes(out)

def _quantize_nano_tq2_matrix(vals, rows, cols):
    """Pack [rows, cols] FP32 weights into ASMIE_NANO_FMT_TQ2 (4 trits/byte)."""
    row_bytes = (cols + 3) >> 2
    out = bytearray(rows * row_bytes)
    for r in range(rows):
        base = r * cols
        mean_abs = 0.0
        for c in range(cols):
            mean_abs += abs(vals[base + c])
        mean_abs /= float(cols)
        if mean_abs == 0.0:
            continue
        inv = 1.0 / mean_abs
        rb = r * row_bytes
        for c in range(0, cols, 4):
            b = 0
            for j in range(4):
                idx = c + j
                if idx >= cols:
                    break
                v = vals[base + idx] * inv
                q = int(math.floor(v + 0.5)) if v >= 0.0 else -int(math.floor(-v + 0.5))
                if q > 0:
                    code = 1  # 01 = +1
                elif q < 0:
                    code = 2  # 10 = -1
                else:
                    code = 0  # 00 = 0
                b |= (code << (2 * j))
            out[rb + (c >> 2)] = b
    return bytes(out)

def _quantize_nano_q4_matrix(vals, rows, cols):
    """Pack [rows, cols] FP32 weights into ASMIE_NANO_FMT_Q4 (2 signed nibbles/byte)."""
    row_bytes = (cols + 1) >> 1
    out = bytearray(rows * row_bytes)
    for r in range(rows):
        base = r * cols
        amax = 0.0
        for c in range(cols):
            av = abs(vals[base + c])
            if av > amax:
                amax = av
        if amax == 0.0:
            continue
        inv = 7.0 / amax
        rb = r * row_bytes
        for c in range(0, cols, 2):
            v0 = vals[base + c] * inv
            q0 = int(math.floor(v0 + 0.5)) if v0 >= 0.0 else -int(math.floor(-v0 + 0.5))
            q0 = max(-7, min(7, q0))
            if c + 1 < cols:
                v1 = vals[base + c + 1] * inv
                q1 = int(math.floor(v1 + 0.5)) if v1 >= 0.0 else -int(math.floor(-v1 + 0.5))
                q1 = max(-7, min(7, q1))
            else:
                q1 = 0
            out[rb + (c >> 1)] = (q0 & 0x0F) | ((q1 & 0x0F) << 4)
    return bytes(out)

def _pack_nano_matrix(vals, rows, cols, wfmt_id):
    expected = rows * cols
    if vals is None:
        vals = [0.0] * expected
    elif len(vals) < expected:
        raise ValueError(f"Tensor payload too short for [{rows}, {cols}] (got {len(vals)} values)")
    if wfmt_id == NANO_FMT_TQ2:
        return _quantize_nano_tq2_matrix(vals, rows, cols)
    if wfmt_id == NANO_FMT_Q4:
        return _quantize_nano_q4_matrix(vals, rows, cols)
    raise ValueError(f"Unsupported ASMIE-NANO weight_fmt: {wfmt_id}")

def build_asmn_nano_bytes(hp, tensors, weight_fmt="tq2", ctx_len=None, force_tie_emb=False):
    """Build a valid ASMIE-NANO ('ASMN') binary blob matching include/asmie/asmie_nano.h."""
    wfmt_map = {"tq2": NANO_FMT_TQ2, "q4": NANO_FMT_Q4}
    if weight_fmt not in wfmt_map:
        raise ValueError(f"Unsupported --nano-fmt {weight_fmt!r} (expected 'tq2' or 'q4')")
    wfmt_id = wfmt_map[weight_fmt]

    dim = int(hp.get("hidden_size", 0))
    hidden = int(hp.get("intermediate_size", 0))
    vocab = int(hp.get("vocab_size", 0))
    n_layers = int(hp.get("n_layers", 0))
    n_heads = int(hp.get("n_heads", 0))
    n_kv_heads = int(hp.get("n_kv_heads", 0))
    eff_ctx = int(ctx_len if ctx_len is not None else min(int(hp.get("max_seq_len", 64) or 64), 65535))

    if dim < 4 or (dim % 4) != 0 or dim > 65535:
        raise ValueError(f"ASMIE-NANO requires dim multiple of 4 in [4, 65535], got {dim}")
    if hidden < 4 or (hidden % 4) != 0 or hidden > 65535:
        raise ValueError(f"ASMIE-NANO requires hidden multiple of 4 in [4, 65535], got {hidden}")
    if vocab < 2 or vocab > 65535:
        raise ValueError(f"ASMIE-NANO requires vocab in [2, 65535], got {vocab}")
    if n_layers < 1 or n_layers > 255:
        raise ValueError(f"ASMIE-NANO requires n_layers in [1, 255], got {n_layers}")
    if n_heads < 1 or n_heads > 255 or (dim % n_heads) != 0:
        raise ValueError(f"ASMIE-NANO requires n_heads in [1, 255] dividing dim ({dim}), got {n_heads}")
    if n_kv_heads < 1 or n_kv_heads > n_heads or (n_heads % n_kv_heads) != 0:
        raise ValueError(f"ASMIE-NANO requires n_kv_heads in [1, n_heads] dividing n_heads ({n_heads}), got {n_kv_heads}")
    if eff_ctx < 1 or eff_ctx > 65535:
        raise ValueError(f"ASMIE-NANO requires ctx_len in [1, 65535], got {eff_ctx}")

    kv_dim = (dim // n_heads) * n_kv_heads

    tmap = {}
    for t in tensors:
        tmap[(t["role"], t["layer_idx"])] = t

    def get_f32(role, layer_idx=LAYER_NONE, required=True):
        t = tmap.get((role, layer_idx))
        if t is None:
            if required:
                raise ValueError(f"Missing required tensor role={role} layer={layer_idx} for ASMN export")
            return None
        return dequantize_to_f32(t["data"], t["dtype"], t["ne"])

    tok_emb_vals = get_f32(ROLE_TOK_EMB, LAYER_NONE, required=True)
    if len(tok_emb_vals) < vocab * dim:
        raise ValueError(f"tok_emb too short for [{vocab}, {dim}]")

    lm_head_t = tmap.get((ROLE_LM_HEAD, LAYER_NONE))
    tied = bool(force_tie_emb or (lm_head_t is None) or ((int(hp.get("flags", 0)) & MODEL_FLAG_TIE_EMBEDDINGS) != 0))

    payload = bytearray()
    # [off_tok_emb] int8_t tok_emb[vocab * dim]
    payload.extend(_quantize_nano_q7_i8(tok_emb_vals[: vocab * dim]))

    # [off_layers] n_layers consecutive layer blocks
    for l in range(n_layers):
        attn_norm = get_f32(ROLE_ATTN_NORM_W, l, required=False)
        ffn_norm = get_f32(ROLE_FFN_NORM_W, l, required=False)

        wq = get_f32(ROLE_ATTN_WQ, l, required=False)
        wk = get_f32(ROLE_ATTN_WK, l, required=False)
        wv = get_f32(ROLE_ATTN_WV, l, required=False)
        if wq is None or wk is None or wv is None:
            wqkv = get_f32(ROLE_ATTN_WQKV, l, required=True)
            q_n = dim * dim
            k_n = kv_dim * dim
            v_n = kv_dim * dim
            if len(wqkv) < q_n + k_n + v_n:
                raise ValueError(f"Layer {l} fused wqkv too short")
            wq = wqkv[0 : q_n]
            wk = wqkv[q_n : q_n + k_n]
            wv = wqkv[q_n + k_n : q_n + k_n + v_n]

        wo = get_f32(ROLE_ATTN_WO, l, required=True)
        w_gate = get_f32(ROLE_FFN_W_GATE, l, required=False)
        w_up = get_f32(ROLE_FFN_W_UP, l, required=True)
        w_down = get_f32(ROLE_FFN_W_DOWN, l, required=True)
        if w_gate is None:
            w_gate = w_up

        payload.extend(_quantize_nano_q17_norm(attn_norm, dim))
        payload.extend(_pack_nano_matrix(wq, dim, dim, wfmt_id))
        payload.extend(_pack_nano_matrix(wk, kv_dim, dim, wfmt_id))
        payload.extend(_pack_nano_matrix(wv, kv_dim, dim, wfmt_id))
        payload.extend(_pack_nano_matrix(wo, dim, dim, wfmt_id))
        payload.extend(_quantize_nano_q17_norm(ffn_norm, dim))
        payload.extend(_pack_nano_matrix(w_gate, hidden, dim, wfmt_id))
        payload.extend(_pack_nano_matrix(w_up, hidden, dim, wfmt_id))
        payload.extend(_pack_nano_matrix(w_down, dim, hidden, wfmt_id))

    # [off_final_norm] uint8_t final_norm[dim]
    final_norm = get_f32(ROLE_OUT_NORM_W, LAYER_NONE, required=False)
    payload.extend(_quantize_nano_q17_norm(final_norm, dim))

    # [off_lm_head] packed lm_head[vocab, dim] if untied
    if not tied:
        lm_head_vals = get_f32(ROLE_LM_HEAD, LAYER_NONE, required=True)
        payload.extend(_pack_nano_matrix(lm_head_vals, vocab, dim, wfmt_id))

    data_bytes = len(payload)
    crc32 = zlib.crc32(payload) & 0xFFFFFFFF
    flags = NANO_FLAG_HAS_CRC32 | NANO_FLAG_XIP_FLASH | (NANO_FLAG_TIE_EMB if tied else 0)

    hdr = struct.pack(
        "<IHHHHHHBBBBBBHII",
        NANO_MAGIC,
        NANO_VERSION,
        flags,
        dim,
        hidden,
        vocab,
        eff_ctx,
        n_layers,
        n_heads,
        n_kv_heads,
        wfmt_id,
        0,
        0,
        0,
        data_bytes,
        crc32,
    )
    assert len(hdr) == 32
    return hdr + bytes(payload), {
        "dim": dim,
        "hidden": hidden,
        "vocab": vocab,
        "ctx_len": eff_ctx,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "weight_fmt": weight_fmt,
        "tied": tied,
        "data_bytes": data_bytes,
        "crc32": crc32,
    }

def emit_nano_c_header(blob, out_path, symbol="asmie_nano_model_blob", meta=None):
    """Emit a Harvard-Flash / PROGMEM-ready C99 header for an ASMN blob."""
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", symbol):
        raise ValueError(f"Invalid C identifier for --c-symbol: {symbol!r}")
    guard = re.sub(r"[^A-Za-z0-9_]", "_", os.path.basename(out_path).upper())
    if not guard or guard[0].isdigit():
        guard = "ASMIE_NANO_" + guard
    meta_comment = ""
    if meta:
        meta_comment = (
            f" * Geometry: dim={meta['dim']} hidden={meta['hidden']} vocab={meta['vocab']} "
            f"layers={meta['n_layers']} heads={meta['n_heads']}/{meta['n_kv_heads']} "
            f"ctx={meta['ctx_len']} fmt={meta['weight_fmt']} tied={int(meta['tied'])} "
            f"crc32=0x{meta['crc32']:08X}\n"
        )
    lines = [
        "/*",
        " * Auto-generated by ASMIE tools/convert_to_asmie.py (--export-nano / --emit-nano-header)",
        " * ASMIE-NANO ('ASMN') Zero-Float XIP Flash / Harvard PROGMEM Model Blob",
        meta_comment.rstrip("\n") if meta_comment else " * Format: ASMN v1",
        " */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#ifndef ASMIE_NANO_PROGMEM",
        "#  if defined(__AVR__)",
        "#    include <avr/pgmspace.h>",
        "#    define ASMIE_NANO_PROGMEM PROGMEM",
        "#  else",
        "#    define ASMIE_NANO_PROGMEM",
        "#  endif",
        "#endif",
        "",
        f"#define {symbol.upper()}_SIZE ((uint32_t){len(blob)}U)",
        "",
        f"static const uint8_t {symbol}[{len(blob)}] ASMIE_NANO_PROGMEM = {{",
    ]
    for i in range(0, len(blob), 16):
        chunk = blob[i : i + 16]
        hex_str = ", ".join(f"0x{b:02X}U" for b in chunk)
        comma = "," if (i + 16 < len(blob)) else ""
        lines.append(f"    {hex_str}{comma}")
    lines.extend([
        "};",
        "",
        f"#endif /* {guard} */",
        "",
    ])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ============================================================================
# Input Format Readers (GGUF, SafeTensors, ONNX, llama2.c, .asmie)
# ============================================================================

def _read_tokenizer_file(path, expected_vocab=0):
    with open(path, "rb") as f:
        raw = f.read()
    stripped = raw.lstrip()
    if stripped.startswith(b"{"):
        obj = json.loads(raw.decode("utf-8"))
        model = obj.get("model", {})
        vmap = model.get("vocab", {})
        max_id = max(vmap.values()) + 1 if vmap else 0
        tokens = [""] * max_id
        scores = [0.0] * max_id
        for piece, tid in vmap.items():
            tokens[tid] = piece
            scores[tid] = -float(tid)
        merges_raw = model.get("merges", [])
        merges = [" ".join(m) if isinstance(m, list) else str(m) for m in merges_raw]
        mtype = model.get("type", "BPE").lower()
        ttype = TOK_WORDPIECE if mtype == "wordpiece" else (TOK_SPM if mtype == "unigram" else TOK_BPE)
        return {
            "type": ttype,
            "tokens": tokens,
            "scores": scores,
            "merges": merges,
            "bos_id": 1 if max_id > 1 else 0,
            "eos_id": 2 if max_id > 2 else 0,
            "pad_id": -1,
            "unk_id": 0,
        }
    # Karpathy tokenizer.bin
    if len(raw) < 4:
        raise ValueError(f"Truncated tokenizer.bin: {path}")
    pos = 4
    tokens = []
    scores = []
    while pos < len(raw):
        if expected_vocab > 0 and len(tokens) >= expected_vocab:
            break
        if pos + 8 > len(raw):
            raise ValueError(f"Truncated tokenizer.bin entry at offset {pos}")
        score, tlen = struct.unpack_from("<fi", raw, pos)
        pos += 8
        if tlen < 0 or pos + tlen > len(raw):
            raise ValueError(f"Invalid token length {tlen} in tokenizer.bin at offset {pos}")
        piece = raw[pos : pos + tlen]
        pos += tlen
        tokens.append(piece)
        scores.append(score)
    return {
        "type": TOK_SPM,
        "tokens": tokens,
        "scores": scores,
        "merges": [],
        "bos_id": 1 if len(tokens) > 1 else 0,
        "eos_id": 2 if len(tokens) > 2 else 0,
        "pad_id": -1,
        "unk_id": 0,
    }

def _read_config_json(path):
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(f)
    arch_map = {
        "llama": ARCH_LLAMA, "mistral": ARCH_LLAMA, "qwen2": ARCH_QWEN2,
        "qwen3": ARCH_QWEN3_NEXT, "qwen3_moe": ARCH_QWEN3_NEXT, "qwen3_next": ARCH_QWEN3_NEXT,
        "llama4": ARCH_LLAMA4, "gemma": ARCH_GEMMA, "gemma2": ARCH_GEMMA,
        "gemma3": ARCH_GEMMA3, "phi3": ARCH_PHI3, "gpt2": ARCH_GPT2,
        "bitnet": ARCH_BITNET, "deepseek_v2": ARCH_DEEPSEEK_MLA,
        "deepseek_v3": ARCH_DEEPSEEK_MLA, "mixtral": ARCH_MIXTRAL_MOE,
        "gpt_oss": ARCH_MIXTRAL_MOE, "mamba": ARCH_MAMBA, "rwkv": ARCH_RWKV,
    }
    hp = {
        "arch": arch_map.get(str(j.get("model_type", "llama")).lower(), ARCH_LLAMA),
        "norm_type": NORM_RMS,
        "act_type": ACT_SWIGLU,
        "rope_mode": ROPE_LLAMA,
        "model_flags": MODEL_FLAG_TIE_EMBEDDINGS if j.get("tie_word_embeddings", False) else 0,
        "vocab_size": int(j.get("vocab_size", 0)),
        "hidden_size": int(j.get("hidden_size", j.get("n_embd", 0))),
        "intermediate_size": int(j.get("intermediate_size", j.get("n_inner", 0))),
        "n_layers": int(j.get("num_hidden_layers", j.get("n_layer", 0))),
        "n_heads": int(j.get("num_attention_heads", j.get("n_head", 0))),
        "n_kv_heads": int(j.get("num_key_value_heads", j.get("num_attention_heads", 0))),
        "head_dim": int(j.get("head_dim", 0)),
        "max_seq_len": int(j.get("max_position_embeddings", j.get("n_positions", 2048))),
        "rope_freq_base": float(j.get("rope_theta", 10000.0)),
        "norm_eps": float(j.get("rms_norm_eps", j.get("layer_norm_epsilon", 1e-5))),
    }
    if hp["head_dim"] == 0 and hp["n_heads"] > 0:
        hp["head_dim"] = hp["hidden_size"] // hp["n_heads"]
    hp["rope_dim"] = hp["head_dim"]
    hp["v_head_dim"] = hp["head_dim"]
    return hp

def load_asmie_input(path):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 64:
        raise ValueError(f"File too small to be a valid .asmie v1 model ({len(raw)} bytes)")
    hdr = struct.unpack_from("<4sHHIIIIIIQIIQQ", raw, 0)
    if hdr[0] != b"ASMI":
        raise ValueError("Invalid .asmie magic")
    _, version, _, flags, _, n_tensors, hp_off, tt_off, _, v_off, v_sz, _, _, _ = hdr
    if version != 1:
        raise ValueError(f"Unsupported .asmie version {version}")
    if hp_off + 128 > len(raw) or tt_off + n_tensors * 64 > len(raw):
        raise ValueError("Truncated .asmie header/tensor table")
    hp_vals = struct.unpack_from("<15I5f12I", raw, hp_off)
    hp = {
        "arch": hp_vals[0], "norm_type": hp_vals[1], "act_type": hp_vals[2],
        "rope_mode": hp_vals[3], "weight_dtype": hp_vals[4], "model_flags": hp_vals[5],
        "vocab_size": hp_vals[6], "hidden_size": hp_vals[7], "intermediate_size": hp_vals[8],
        "n_layers": hp_vals[9], "n_heads": hp_vals[10], "n_kv_heads": hp_vals[11],
        "head_dim": hp_vals[12], "max_seq_len": hp_vals[13], "rope_dim": hp_vals[14],
        "rope_freq_base": hp_vals[15], "rope_freq_scale": hp_vals[16], "norm_eps": hp_vals[17],
        "attn_logit_softcap": hp_vals[18], "final_logit_softcap": hp_vals[19],
        "sliding_window": hp_vals[20], "kv_lora_rank": hp_vals[21], "q_lora_rank": hp_vals[22],
        "qk_nope_head_dim": hp_vals[23], "qk_rope_head_dim": hp_vals[24], "v_head_dim": hp_vals[25],
        "n_experts": hp_vals[26], "n_experts_used": hp_vals[27], "expert_ffn_dim": hp_vals[28],
        "ssm_d_state": hp_vals[29], "ssm_d_conv": hp_vals[30], "ssm_dt_rank": hp_vals[31],
    }
    vocab = None
    if (flags & FILE_FLAG_HAS_VOCAB) and v_off > 0 and v_sz >= 32:
        if v_off + v_sz > len(raw):
            raise ValueError("Truncated .asmie vocab section")
        vh = struct.unpack_from("<IIiiiiII", raw, v_off)
        ttype, vsize, bos_id, eos_id, pad_id, unk_id, n_merges, sblob_sz = vh
        if 32 + 10 * vsize + sblob_sz > v_sz:
            raise ValueError("Corrupt .asmie vocab section bounds")
        offs = struct.unpack_from(f"<{vsize}I", raw, v_off + 32)
        scores = list(struct.unpack_from(f"<{vsize}f", raw, v_off + 32 + 4 * vsize))
        lens = struct.unpack_from(f"<{vsize}H", raw, v_off + 32 + 8 * vsize)
        sbase = v_off + 32 + 10 * vsize
        tokens = []
        for i in range(vsize):
            if offs[i] + lens[i] > sblob_sz:
                raise ValueError(f"Corrupt .asmie vocab token slice at index {i}")
            tokens.append(raw[sbase + offs[i] : sbase + offs[i] + lens[i]])
        merges = []
        if n_merges > 0 and sbase + sblob_sz < v_off + v_sz:
            mraw = raw[sbase + sblob_sz : v_off + v_sz].rstrip(b"\x00").decode("utf-8", errors="ignore")
            merges = [ln for ln in mraw.split("\n") if ln]
        vocab = {
            "type": ttype, "tokens": tokens, "scores": scores, "merges": merges,
            "bos_id": bos_id, "eos_id": eos_id, "pad_id": pad_id, "unk_id": unk_id,
        }
    tensors = []
    for i in range(n_tensors):
        td = struct.unpack_from("<QHHHH6I3Q", raw, tt_off + i * 64)
        _, role, lidx, eidx, dtype, tflags, nd, ne0, ne1, ne2, ne3, doff, dsz, _ = td
        if nd == 0 or nd > 4 or doff + dsz > len(raw):
            raise ValueError(f"Corrupt .asmie tensor descriptor {i}")
        ne = [ne0, ne1, ne2, ne3][:nd]
        tensors.append({
            "role": role, "layer_idx": lidx, "expert_idx": eidx,
            "dtype": dtype, "flags": tflags, "ne": ne,
            "data": raw[doff : doff + dsz],
        })
    return hp, tensors, vocab

def load_gguf_input(path):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 24 or raw[:4] != b"GGUF":
        raise ValueError("Not a valid GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version}")
    if n_tensors == 0 or n_tensors > 1_000_000 or n_kv > 1_000_000:
        raise ValueError(f"Invalid GGUF header counts (n_tensors={n_tensors}, n_kv={n_kv})")
    pos = 24

    def rd_str():
        nonlocal pos
        if pos + 8 > len(raw):
            raise ValueError("Truncated GGUF string length")
        slen = struct.unpack_from("<Q", raw, pos)[0]
        pos += 8
        if slen > len(raw) - pos:
            raise ValueError("Truncated GGUF string payload")
        b = raw[pos : pos + slen]
        pos += slen
        return b

    scalar_fmt = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d",
    }

    def rd_val(vt, depth=0):
        nonlocal pos
        if depth > 16:
            raise ValueError("Excessive GGUF nested array depth")
        if vt in scalar_fmt:
            fmt = scalar_fmt[vt]
            sz = struct.calcsize(fmt)
            if pos + sz > len(raw):
                raise ValueError("Truncated GGUF scalar value")
            v = struct.unpack_from(fmt, raw, pos)[0]
            pos += sz
            return v
        if vt == 8:
            return rd_str()
        if vt == 9:
            if pos + 12 > len(raw):
                raise ValueError("Truncated GGUF array header")
            et, cnt = struct.unpack_from("<IQ", raw, pos)
            pos += 12
            if cnt > len(raw) - pos:
                raise ValueError(f"GGUF array count {cnt} exceeds remaining file size")
            return [rd_val(et, depth + 1) for _ in range(cnt)]
        raise ValueError(f"Unknown GGUF value type {vt}")

    kv = {}
    for _ in range(n_kv):
        k = rd_str().decode("utf-8")
        if pos + 4 > len(raw):
            raise ValueError("Truncated GGUF KV value type")
        vt = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        kv[k] = rd_val(vt)

    alignment = int(kv.get("general.alignment", 32))
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"Invalid GGUF alignment {alignment}")
    arch_raw = kv.get("general.architecture", b"llama")
    if not isinstance(arch_raw, (bytes, bytearray)):
        raise ValueError("GGUF general.architecture must be a string")
    arch_name = arch_raw.decode("utf-8")
    arch_map = {
        "llama": ARCH_LLAMA, "qwen2": ARCH_QWEN2,
        "qwen3": ARCH_QWEN3_NEXT, "qwen3moe": ARCH_QWEN3_NEXT,
        "qwen3next": ARCH_QWEN3_NEXT, "qwen3_next": ARCH_QWEN3_NEXT,
        "llama4": ARCH_LLAMA4, "gemma": ARCH_GEMMA, "gemma2": ARCH_GEMMA,
        "gemma3": ARCH_GEMMA3, "phi3": ARCH_PHI3, "gpt2": ARCH_GPT2,
        "bitnet": ARCH_BITNET, "deepseek2": ARCH_DEEPSEEK_MLA,
        "mixtral": ARCH_MIXTRAL_MOE, "gpt_oss": ARCH_MIXTRAL_MOE,
        "mamba": ARCH_MAMBA, "rwkv": ARCH_RWKV,
    }
    hp = {
        "arch": arch_map.get(arch_name, ARCH_LLAMA),
        "norm_type": NORM_RMS,
        "act_type": ACT_SWIGLU,
        "rope_mode": ROPE_LLAMA,
        "model_flags": 0,
        "n_layers": int(kv.get(f"{arch_name}.block_count", 0)),
        "hidden_size": int(kv.get(f"{arch_name}.embedding_length", 0)),
        "intermediate_size": int(kv.get(f"{arch_name}.feed_forward_length", 0)),
        "n_heads": int(kv.get(f"{arch_name}.attention.head_count", 0)),
        "n_kv_heads": int(kv.get(f"{arch_name}.attention.head_count_kv",
                                 kv.get(f"{arch_name}.attention.head_count", 0))),
        "max_seq_len": int(kv.get(f"{arch_name}.context_length", 2048)),
        "rope_freq_base": float(kv.get(f"{arch_name}.rope.freq_base", 10000.0)),
        "norm_eps": float(kv.get(f"{arch_name}.attention.layer_norm_rms_epsilon", 1e-5)),
        "vocab_size": int(kv.get(f"{arch_name}.vocab_size", 0)),
    }
    if hp["n_heads"] > 0:
        hp["head_dim"] = int(kv.get(f"{arch_name}.attention.key_length",
                                    hp["hidden_size"] // hp["n_heads"]))
    hp["rope_dim"] = int(kv.get(f"{arch_name}.rope.dimension_count", hp.get("head_dim", 0)))
    hp["v_head_dim"] = int(kv.get(f"{arch_name}.attention.value_length", hp.get("head_dim", 0)))

    vocab = None
    if "tokenizer.ggml.tokens" in kv:
        toks = kv["tokenizer.ggml.tokens"]
        if not isinstance(toks, list):
            raise ValueError("GGUF tokenizer.ggml.tokens must be a string array")
        tmod_raw = kv.get("tokenizer.ggml.model", b"llama")
        if not isinstance(tmod_raw, (bytes, bytearray)):
            raise ValueError("GGUF tokenizer.ggml.model must be a string")
        tmod = tmod_raw.decode("utf-8").lower()
        ttype = TOK_BPE if tmod == "gpt2" else (TOK_WORDPIECE if tmod == "bert" else TOK_SPM)
        scores_raw = kv.get("tokenizer.ggml.scores", [0.0] * len(toks))
        merges_raw = kv.get("tokenizer.ggml.merges", [])
        if not isinstance(scores_raw, list) or not isinstance(merges_raw, list):
            raise ValueError("GGUF tokenizer scores/merges must be arrays")
        vocab = {
            "type": ttype,
            "tokens": toks,
            "scores": scores_raw,
            "merges": merges_raw,
            "bos_id": int(kv.get("tokenizer.ggml.bos_token_id", 1)),
            "eos_id": int(kv.get("tokenizer.ggml.eos_token_id", 2)),
            "pad_id": int(kv.get("tokenizer.ggml.padding_token_id", -1)),
            "unk_id": int(kv.get("tokenizer.ggml.unknown_token_id", 0)),
        }
        if hp["vocab_size"] == 0:
            hp["vocab_size"] = len(toks)

    ggml_to_asmie = {
        0: (DTYPE_F32, 1, 4), 1: (DTYPE_F16, 1, 2), 2: (DTYPE_Q4_0, 32, 18),
        3: (DTYPE_Q4_1, 32, 20), 8: (DTYPE_Q8_0, 32, 34), 12: (DTYPE_Q4_K, 256, 144),
        14: (DTYPE_Q6_K, 256, 210), 24: (DTYPE_I8, 1, 1), 25: (DTYPE_I16, 1, 2),
        26: (DTYPE_I32, 1, 4), 30: (DTYPE_BF16, 1, 2),
        34: (DTYPE_TQ1_0, 256, 54), 35: (DTYPE_TQ2_0, 256, 66),
        36: (DTYPE_TQ1_58, 128, 34), 39: (DTYPE_MXFP4, 32, 17),
        158: (DTYPE_TQ1_58, 128, 34),
    }

    tinfos = []
    for _ in range(n_tensors):
        tname = rd_str().decode("utf-8")
        if pos + 4 > len(raw):
            raise ValueError("Truncated GGUF tensor ndims")
        nd = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        if nd == 0 or nd > 4 or pos + 8 * nd + 12 > len(raw):
            raise ValueError(f"Corrupt GGUF tensor info for {tname!r}")
        ne = list(struct.unpack_from(f"<{nd}Q", raw, pos))
        pos += 8 * nd
        gtype, rel_off = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        tinfos.append((tname, ne, gtype, rel_off))

    data_start = align_up(pos, alignment)
    tensors = []
    has_lm_head = False
    for tname, ne, gtype, rel_off in tinfos:
        role, lidx, eidx = map_tensor_name_to_role(tname)
        if role == ROLE_UNKNOWN:
            continue
        if role == ROLE_LM_HEAD:
            has_lm_head = True
        if gtype not in ggml_to_asmie:
            raise ValueError(f"Unsupported GGUF dtype id {gtype} for tensor {tname!r}")
        dt, be, bb = ggml_to_asmie[gtype]
        if any(d <= 0 for d in ne):
            raise ValueError(f"Invalid zero dimension in GGUF tensor {tname!r}")
        row_b = ((ne[0] + be - 1) // be) * bb
        n_rows = 1
        for d in ne[1:]:
            n_rows *= d
        nbytes = row_b * n_rows
        abs_off = data_start + rel_off
        if abs_off + nbytes > len(raw):
            raise ValueError(f"GGUF tensor {tname!r} payload out of file bounds")
        tensors.append({
            "name": tname, "role": role, "layer_idx": lidx, "expert_idx": eidx,
            "dtype": dt, "flags": 0, "ne": [int(x) for x in ne],
            "data": raw[abs_off : abs_off + nbytes],
        })
    if not has_lm_head:
        hp["model_flags"] |= MODEL_FLAG_TIE_EMBEDDINGS
    return hp, tensors, vocab

def load_safetensors_input(path, config_path=None, tokenizer_path=None):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 10:
        raise ValueError("File too small to be a valid SafeTensors checkpoint")
    hdr_len = struct.unpack_from("<Q", raw, 0)[0]
    if hdr_len < 2 or hdr_len > len(raw) - 8 or hdr_len >= (1 << 28):
        raise ValueError(f"Invalid SafeTensors header length {hdr_len}")
    hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError("SafeTensors header must be a JSON object")
    data_base = 8 + hdr_len
    dmap = {
        "F32": DTYPE_F32, "F16": DTYPE_F16, "BF16": DTYPE_BF16,
        "I8": DTYPE_I8, "U8": DTYPE_U8, "I16": DTYPE_I16, "I32": DTYPE_I32,
    }
    base_dir = os.path.dirname(os.path.abspath(path))
    if not config_path:
        cand = os.path.join(base_dir, "config.json")
        if os.path.exists(cand):
            config_path = cand
    hp = _read_config_json(config_path) if config_path else {"arch": ARCH_LLAMA}
    tensors = []
    has_lm_head = False
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict) or "dtype" not in info or "data_offsets" not in info:
            raise ValueError(f"Malformed SafeTensors entry {name!r}")
        role, lidx, eidx = map_tensor_name_to_role(name)
        if role == ROLE_UNKNOWN:
            continue
        if role == ROLE_LM_HEAD:
            has_lm_head = True
        if info["dtype"] not in dmap:
            raise ValueError(f"Unsupported SafeTensors dtype {info['dtype']!r} for {name!r}")
        dt = dmap[info["dtype"]]
        shape = info.get("shape", [])
        if any(int(d) <= 0 for d in shape):
            raise ValueError(f"Invalid SafeTensors shape {shape} for {name!r}")
        ne = list(reversed([int(d) for d in shape])) if shape else [1]
        s0, s1 = info["data_offsets"]
        if s0 < 0 or s1 < s0 or data_base + s1 > len(raw):
            raise ValueError(f"SafeTensors offsets out of bounds for {name!r}")
        tensors.append({
            "name": name, "role": role, "layer_idx": lidx, "expert_idx": eidx,
            "dtype": dt, "flags": 0, "ne": ne,
            "data": raw[data_base + s0 : data_base + s1],
        })
    if not has_lm_head:
        hp["model_flags"] = hp.get("model_flags", 0) | MODEL_FLAG_TIE_EMBEDDINGS

    vocab = None
    if not tokenizer_path:
        for cand_name in ("tokenizer.json", "tokenizer.bin"):
            cand = os.path.join(base_dir, cand_name)
            if os.path.exists(cand):
                tokenizer_path = cand
                break
    if tokenizer_path:
        vocab = _read_tokenizer_file(tokenizer_path, hp.get("vocab_size", 0))
    return hp, tensors, vocab

def _pb_read_varint(buf, pos, end=None):
    val = 0
    shift = 0
    limit = len(buf) if end is None else end
    while pos < limit and shift < 64:
        b = buf[pos]
        pos += 1
        if shift == 63 and b > 1:
            raise ValueError("Corrupt protobuf varint overflow")
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
    raise ValueError("Truncated or overlong protobuf varint")

def _pb_skip(buf, pos, wt, end=None):
    limit = len(buf) if end is None else end
    if wt == 0:
        _, pos = _pb_read_varint(buf, pos, limit)
        return pos
    if wt == 1:
        if pos + 8 > limit:
            raise ValueError("Truncated protobuf fixed64")
        return pos + 8
    if wt == 2:
        ln, pos = _pb_read_varint(buf, pos, limit)
        if ln > limit - pos:
            raise ValueError("Truncated protobuf length-delimited field")
        return pos + ln
    if wt == 5:
        if pos + 4 > limit:
            raise ValueError("Truncated protobuf fixed32")
        return pos + 4
    raise ValueError(f"Bad protobuf wire type {wt}")

def load_onnx_input(path, config_path=None, tokenizer_path=None):
    with open(path, "rb") as f:
        raw = f.read()
    pos, end = 0, len(raw)
    onnx_dmap = {
        1: (DTYPE_F32, 4), 2: (DTYPE_U8, 1), 3: (DTYPE_I8, 1),
        5: (DTYPE_I16, 2), 6: (DTYPE_I32, 4), 10: (DTYPE_F16, 2), 16: (DTYPE_BF16, 2),
    }
    meta = {}
    tensors = []
    has_lm_head = False
    saw_graph = False

    def parse_kv(s, e):
        k = v = ""
        while s < e:
            tag, s = _pb_read_varint(raw, s, e)
            fn, wt = tag >> 3, tag & 7
            if wt == 2 and fn in (1, 2):
                ln, s = _pb_read_varint(raw, s, e)
                if ln > e - s:
                    raise ValueError("Truncated ONNX metadata KV string")
                txt = raw[s : s + ln].decode("utf-8", errors="ignore")
                s += ln
                if fn == 1: k = txt
                else: v = txt
            else:
                s = _pb_skip(raw, s, wt, e)
        return k, v

    def parse_tensor(s, e):
        dims = []
        dt = 0
        name = ""
        rdata = None
        fdata = []
        while s < e:
            tag, s = _pb_read_varint(raw, s, e)
            fn, wt = tag >> 3, tag & 7
            if fn == 1 and wt == 0:
                dv, s = _pb_read_varint(raw, s, e)
                dims.append(int(dv))
            elif fn == 1 and wt == 2:
                ln, s = _pb_read_varint(raw, s, e)
                if ln > e - s:
                    raise ValueError("Truncated ONNX packed dims")
                pe = s + ln
                while s < pe:
                    dv, s = _pb_read_varint(raw, s, pe)
                    dims.append(int(dv))
            elif fn == 2 and wt == 0:
                dt, s = _pb_read_varint(raw, s, e)
            elif fn == 4 and wt == 2:
                ln, s = _pb_read_varint(raw, s, e)
                if ln > e - s or (ln & 3) != 0:
                    raise ValueError("Truncated or misaligned ONNX packed float_data")
                rdata = raw[s : s + ln]
                s += ln
            elif fn == 4 and wt == 5:
                if s + 4 > e:
                    raise ValueError("Truncated ONNX float_data element")
                fdata.append(struct.unpack_from("<f", raw, s)[0])
                s += 4
            elif fn == 8 and wt == 2:
                ln, s = _pb_read_varint(raw, s, e)
                if ln > e - s:
                    raise ValueError("Truncated ONNX tensor name")
                name = raw[s : s + ln].decode("utf-8")
                s += ln
            elif fn == 9 and wt == 2:
                ln, s = _pb_read_varint(raw, s, e)
                if ln > e - s:
                    raise ValueError("Truncated ONNX raw_data")
                rdata = raw[s : s + ln]
                s += ln
            else:
                s = _pb_skip(raw, s, wt, e)
        if rdata is None and fdata:
            rdata = quantize_f32_bytes(fdata)
        return name, dims, dt, rdata

    while pos < end:
        tag, pos = _pb_read_varint(raw, pos, end)
        fn, wt = tag >> 3, tag & 7
        if fn == 7 and wt == 2:
            glen, pos = _pb_read_varint(raw, pos, end)
            if glen > end - pos:
                raise ValueError("Truncated ONNX GraphProto")
            saw_graph = True
            ge = pos + glen
            gp = pos
            while gp < ge:
                gtag, gp = _pb_read_varint(raw, gp, ge)
                gfn, gwt = gtag >> 3, gtag & 7
                if gfn == 5 and gwt == 2:
                    tlen, gp = _pb_read_varint(raw, gp, ge)
                    if tlen > ge - gp:
                        raise ValueError("Truncated ONNX TensorProto")
                    tname, dims, odt, rdata = parse_tensor(gp, gp + tlen)
                    gp += tlen
                    role, lidx, eidx = map_tensor_name_to_role(tname)
                    if role != ROLE_UNKNOWN and odt in onnx_dmap and rdata is not None:
                        if len(dims) > 4 or any(d <= 0 or d > 0xFFFFFFFF for d in dims):
                            raise ValueError(f"Invalid ONNX dims {dims} for {tname!r}")
                        dt_id, elem_b = onnx_dmap[odt]
                        ne = list(reversed(dims)) if dims else [1]
                        n_elems = 1
                        for d in ne:
                            n_elems *= d
                        if len(rdata) < n_elems * elem_b:
                            raise ValueError(f"ONNX tensor {tname!r} data truncated ({len(rdata)} < {n_elems * elem_b})")
                        if role == ROLE_LM_HEAD:
                            has_lm_head = True
                        tensors.append({
                            "name": tname, "role": role, "layer_idx": lidx, "expert_idx": eidx,
                            "dtype": dt_id, "flags": 0,
                            "ne": ne,
                            "data": rdata[: n_elems * elem_b],
                        })
                else:
                    gp = _pb_skip(raw, gp, gwt, ge)
            pos = ge
        elif fn == 14 and wt == 2:
            mlen, pos = _pb_read_varint(raw, pos, end)
            if mlen > end - pos:
                raise ValueError("Truncated ONNX metadata_props")
            k, v = parse_kv(pos, pos + mlen)
            meta[k] = v
            pos += mlen
        else:
            pos = _pb_skip(raw, pos, wt, end)
    if not saw_graph:
        raise ValueError("ONNX file missing GraphProto")

    base_dir = os.path.dirname(os.path.abspath(path))
    if not config_path:
        cand = os.path.join(base_dir, "config.json")
        if os.path.exists(cand):
            config_path = cand
    hp = _read_config_json(config_path) if config_path else {"arch": ARCH_LLAMA}
    for k_src, k_dst in (("hidden_size", "hidden_size"), ("intermediate_size", "intermediate_size"),
                         ("num_hidden_layers", "n_layers"), ("num_attention_heads", "n_heads"),
                         ("num_key_value_heads", "n_kv_heads"), ("vocab_size", "vocab_size"),
                         ("max_seq_len", "max_seq_len")):
        if k_src in meta and hp.get(k_dst, 0) == 0:
            hp[k_dst] = int(meta[k_src])
    if hp.get("head_dim", 0) == 0 and hp.get("n_heads", 0) > 0:
        hp["head_dim"] = hp["hidden_size"] // hp["n_heads"]
        hp["rope_dim"] = hp["head_dim"]
        hp["v_head_dim"] = hp["head_dim"]
    if not has_lm_head:
        hp["model_flags"] = hp.get("model_flags", 0) | MODEL_FLAG_TIE_EMBEDDINGS

    vocab = None
    if not tokenizer_path:
        for cand_name in ("tokenizer.json", "tokenizer.bin"):
            cand = os.path.join(base_dir, cand_name)
            if os.path.exists(cand):
                tokenizer_path = cand
                break
    if tokenizer_path:
        vocab = _read_tokenizer_file(tokenizer_path, hp.get("vocab_size", 0))
    return hp, tensors, vocab

def load_llama2c_input(path, tokenizer_path=None):
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 28:
        raise ValueError(f"File too small to be a valid llama2.c checkpoint ({len(raw)} bytes)")
    magic = struct.unpack_from("<I", raw, 0)[0]
    if len(raw) >= 256 and magic == 0x616B3432:
        version, dim, hdim, n_layers, n_heads, n_kv, vocab_size, seq_len = struct.unpack_from("<8i", raw, 4)
        if version not in (1, 2):
            raise ValueError(f"Unsupported llama2.c ak42 version {version}")
        shared = raw[36] != 0
        group_size = struct.unpack_from("<i", raw, 37)[0] if version == 2 else 64
        off = 256
    else:
        version = 0
        dim, hdim, n_layers, n_heads, n_kv, vraw, seq_len = struct.unpack_from("<7i", raw, 0)
        if vraw == 0:
            raise ValueError("Invalid llama2.c vocab_size 0")
        shared = vraw > 0
        vocab_size = abs(vraw)
        group_size = 64
        off = 28

    if (dim <= 0 or hdim <= 0 or n_layers <= 0 or n_heads <= 0 or n_kv <= 0 or
            vocab_size <= 0 or seq_len <= 0 or (dim % n_heads) != 0 or
            n_kv > n_heads or (n_heads % n_kv) != 0):
        raise ValueError("Invalid llama2.c header hyperparameters")
    if version == 2 and (group_size <= 0 or (dim % 32) != 0 or (hdim % 32) != 0):
        raise ValueError(f"Invalid llama2.c v2 group_size/dims (group_size={group_size})")

    head_dim = dim // n_heads
    kv_dim = head_dim * n_kv
    hp = {
        "arch": ARCH_LLAMA, "norm_type": NORM_RMS, "act_type": ACT_SWIGLU, "rope_mode": ROPE_LLAMA,
        "weight_dtype": DTYPE_Q8_0 if version == 2 else DTYPE_F32,
        "model_flags": MODEL_FLAG_TIE_EMBEDDINGS if shared else 0,
        "vocab_size": vocab_size, "hidden_size": dim, "intermediate_size": hdim,
        "n_layers": n_layers, "n_heads": n_heads, "n_kv_heads": n_kv,
        "head_dim": head_dim, "v_head_dim": head_dim, "rope_dim": head_dim,
        "max_seq_len": seq_len, "rope_freq_base": 10000.0, "rope_freq_scale": 1.0, "norm_eps": 1e-5,
    }
    tensors = []
    if version in (0, 1):
        def take_f32(role, lidx, ne):
            nonlocal off
            n = 1
            for d in ne:
                n *= d
            nb = n * 4
            if off + nb > len(raw):
                raise ValueError(f"Truncated llama2.c payload at offset {off} (need {nb}B)")
            tensors.append({"role": role, "layer_idx": lidx, "expert_idx": EXPERT_NONE,
                            "dtype": DTYPE_F32, "flags": 0, "ne": ne, "data": raw[off : off + nb]})
            off += nb

        take_f32(ROLE_TOK_EMB, LAYER_NONE, [dim, vocab_size])
        for l in range(n_layers): take_f32(ROLE_ATTN_NORM_W, l, [dim])
        for l in range(n_layers): take_f32(ROLE_ATTN_WQ, l, [dim, dim])
        for l in range(n_layers): take_f32(ROLE_ATTN_WK, l, [dim, kv_dim])
        for l in range(n_layers): take_f32(ROLE_ATTN_WV, l, [dim, kv_dim])
        for l in range(n_layers): take_f32(ROLE_ATTN_WO, l, [dim, dim])
        for l in range(n_layers): take_f32(ROLE_FFN_NORM_W, l, [dim])
        for l in range(n_layers): take_f32(ROLE_FFN_W_GATE, l, [dim, hdim])
        for l in range(n_layers): take_f32(ROLE_FFN_W_DOWN, l, [hdim, dim])
        for l in range(n_layers): take_f32(ROLE_FFN_W_UP, l, [dim, hdim])
        take_f32(ROLE_OUT_NORM_W, LAYER_NONE, [dim])
        if not shared:
            fc_bytes = seq_len * head_dim * 4
            emb_bytes = vocab_size * dim * 4
            if version == 0 and len(raw) >= off + fc_bytes + emb_bytes:
                off += fc_bytes
            take_f32(ROLE_LM_HEAD, LAYER_NONE, [dim, vocab_size])
    else:
        # v2 Q8_0 -> dequantize to F32 intermediate for uniform conversion
        def take_f32(role, lidx, ne):
            nonlocal off
            nb = ne[0] * 4
            if off + nb > len(raw):
                raise ValueError(f"Truncated llama2.c v2 norm payload at offset {off}")
            tensors.append({"role": role, "layer_idx": lidx, "expert_idx": EXPERT_NONE,
                            "dtype": DTYPE_F32, "flags": 0, "ne": ne, "data": raw[off : off + nb]})
            off += nb

        def take_v2_q8(role, lidx, cols, rows):
            nonlocal off
            n = rows * cols
            if (n % group_size) != 0:
                raise ValueError(f"llama2.c v2 tensor size {n} not divisible by group_size {group_size}")
            ng = n // group_size
            if off + n + ng * 4 > len(raw):
                raise ValueError(f"Truncated llama2.c v2 Q8_0 payload at offset {off}")
            q_bytes = raw[off : off + n]
            off += n
            scales = struct.unpack_from(f"<{ng}f", raw, off)
            off += ng * 4
            vals = [((q_bytes[i] - 256 if q_bytes[i] >= 128 else q_bytes[i]) * scales[i // group_size])
                    for i in range(n)]
            tensors.append({"role": role, "layer_idx": lidx, "expert_idx": EXPERT_NONE,
                            "dtype": DTYPE_F32, "flags": 0, "ne": [cols, rows],
                            "data": quantize_f32_bytes(vals)})

        for l in range(n_layers): take_f32(ROLE_ATTN_NORM_W, l, [dim])
        for l in range(n_layers): take_f32(ROLE_FFN_NORM_W, l, [dim])
        take_f32(ROLE_OUT_NORM_W, LAYER_NONE, [dim])
        take_v2_q8(ROLE_TOK_EMB, LAYER_NONE, dim, vocab_size)
        for l in range(n_layers): take_v2_q8(ROLE_ATTN_WQ, l, dim, dim)
        for l in range(n_layers): take_v2_q8(ROLE_ATTN_WK, l, dim, kv_dim)
        for l in range(n_layers): take_v2_q8(ROLE_ATTN_WV, l, dim, kv_dim)
        for l in range(n_layers): take_v2_q8(ROLE_ATTN_WO, l, dim, dim)
        for l in range(n_layers): take_v2_q8(ROLE_FFN_W_GATE, l, dim, hdim)
        for l in range(n_layers): take_v2_q8(ROLE_FFN_W_DOWN, l, hdim, dim)
        for l in range(n_layers): take_v2_q8(ROLE_FFN_W_UP, l, dim, hdim)
        if not shared:
            take_v2_q8(ROLE_LM_HEAD, LAYER_NONE, dim, vocab_size)

    vocab = None
    base_dir = os.path.dirname(os.path.abspath(path))
    if not tokenizer_path:
        for cand_name in ("tokenizer.bin", "tokenizer.json"):
            cand = os.path.join(base_dir, cand_name)
            if os.path.exists(cand):
                tokenizer_path = cand
                break
    if tokenizer_path:
        vocab = _read_tokenizer_file(tokenizer_path, vocab_size)
    return hp, tensors, vocab

def detect_format(path):
    with open(path, "rb") as f:
        hdr = f.read(64)
    if hdr[:4] == b"ASMI":
        return "asmie"
    if hdr[:4] == b"GGUF":
        return "gguf"
    if len(hdr) >= 4 and struct.unpack_from("<I", hdr, 0)[0] == 0x616B3432:
        return "llama2c"
    if len(hdr) >= 10:
        st_len = struct.unpack_from("<Q", hdr, 0)[0]
        if 2 <= st_len < (1 << 28) and hdr[8:9].lstrip().startswith(b"{"):
            return "safetensors"
    ext = os.path.splitext(path)[1].lower()
    if ext == ".onnx":
        return "onnx"
    if ext == ".bin":
        return "llama2c"
    if ext == ".safetensors":
        return "safetensors"
    if ext == ".gguf":
        return "gguf"
    if ext == ".asmie":
        return "asmie"
    return "onnx"

# ============================================================================
# Conversion Pipeline
# ============================================================================

def convert_tensors(tensors, target_dtype, emb_dtype=None, tile_tq1_58=True):
    dt_map = {
        "f32": DTYPE_F32, "f16": DTYPE_F16, "q8_0": DTYPE_Q8_0,
        "q4_0": DTYPE_Q4_0, "tq1_58": DTYPE_TQ1_58_TILE if tile_tq1_58 else DTYPE_TQ1_58,
        "mxfp4": DTYPE_MXFP4,
    }
    want_dt = dt_map[target_dtype]
    want_emb_dt = dt_map[emb_dtype] if emb_dtype else (
        DTYPE_Q8_0 if want_dt in (DTYPE_TQ1_58_TILE, DTYPE_TQ1_58) else want_dt
    )
    out = []
    for t in tensors:
        role = t["role"]
        ne = t["ne"]
        # Always preserve 1D norms & biases in FP32
        if role in NORM_OR_BIAS_ROLES or len(ne) == 1:
            if t["dtype"] == DTYPE_F32:
                out.append(dict(t))
            else:
                vals = dequantize_to_f32(t["data"], t["dtype"], ne)
                nt = dict(t)
                nt["dtype"] = DTYPE_F32
                nt["flags"] = 0
                nt["data"] = quantize_f32_bytes(vals)
                out.append(nt)
            continue

        dst_dt = want_emb_dt if role in (ROLE_TOK_EMB, ROLE_LM_HEAD) else want_dt
        # Fallback if K dimension doesn't divide block size cleanly
        k_dim = ne[0]
        m_dim = ne[1] if len(ne) >= 2 else 1
        if dst_dt in (DTYPE_TQ1_58_TILE, DTYPE_TQ1_58) and (k_dim % 128 != 0):
            dst_dt = DTYPE_Q4_0 if (k_dim % 32 == 0) else DTYPE_F16
        elif dst_dt in (DTYPE_Q8_0, DTYPE_Q4_0, DTYPE_MXFP4) and (k_dim % 32 != 0):
            dst_dt = DTYPE_F16

        if t["dtype"] == dst_dt:
            out.append(dict(t))
            continue

        vals = dequantize_to_f32(t["data"], t["dtype"], ne)
        nt = dict(t)
        nt["dtype"] = dst_dt
        nt["flags"] = TENSOR_FLAG_LUT_TILED if dst_dt == DTYPE_TQ1_58_TILE else 0
        if dst_dt == DTYPE_F32:
            nt["data"] = quantize_f32_bytes(vals)
        elif dst_dt == DTYPE_F16:
            nt["data"] = quantize_f16_bytes(vals)
        elif dst_dt == DTYPE_Q8_0:
            nt["data"] = quantize_q8_0(vals, k_dim)
        elif dst_dt == DTYPE_Q4_0:
            nt["data"] = quantize_q4_0(vals, k_dim)
        elif dst_dt == DTYPE_MXFP4:
            nt["data"] = quantize_mxfp4(vals, k_dim)
        elif dst_dt == DTYPE_TQ1_58:
            nt["data"] = quantize_tq1_58_rowmajor(vals, k_dim)
        elif dst_dt == DTYPE_TQ1_58_TILE:
            nt["data"] = quantize_tq1_58_tiles(vals, m_dim, k_dim)
        out.append(nt)
    return out

def infer_missing_hparams(hp, tensors, vocab=None):
    """Fill missing structural hyperparameters from tensor shapes (e.g. standalone SafeTensors/ONNX)."""
    max_layer = -1
    max_expert = -1
    wk_ne1 = 0
    for t in tensors:
        lidx = t["layer_idx"]
        eidx = t["expert_idx"]
        role = t["role"]
        ne = t["ne"]
        if lidx != LAYER_NONE and lidx > max_layer:
            max_layer = lidx
        if eidx != EXPERT_NONE and eidx > max_expert:
            max_expert = eidx
        if role == ROLE_TOK_EMB and len(ne) >= 2:
            if hp.get("hidden_size", 0) == 0:
                hp["hidden_size"] = ne[0]
            if hp.get("vocab_size", 0) == 0:
                hp["vocab_size"] = ne[1]
        elif role in (ROLE_OUT_NORM_W, ROLE_ATTN_NORM_W) and len(ne) >= 1:
            if hp.get("hidden_size", 0) == 0:
                hp["hidden_size"] = ne[0]
        elif role in (ROLE_FFN_W_GATE, ROLE_FFN_W_UP) and len(ne) >= 2:
            if hp.get("intermediate_size", 0) == 0:
                hp["intermediate_size"] = ne[1]
        elif role == ROLE_FFN_W_DOWN and len(ne) >= 1:
            if hp.get("intermediate_size", 0) == 0:
                hp["intermediate_size"] = ne[0]
        elif role == ROLE_ATTN_WK and len(ne) >= 2 and wk_ne1 == 0:
            wk_ne1 = ne[1]

    if hp.get("n_layers", 0) == 0 and max_layer >= 0:
        hp["n_layers"] = max_layer + 1
    if hp.get("n_experts", 0) == 0 and max_expert >= 0:
        hp["n_experts"] = max_expert + 1
    if hp.get("vocab_size", 0) == 0 and vocab and vocab.get("tokens"):
        hp["vocab_size"] = len(vocab["tokens"])

    dim = hp.get("hidden_size", 0)
    if hp.get("n_heads", 0) == 0 and dim > 0:
        if hp.get("head_dim", 0) > 0 and (dim % hp["head_dim"]) == 0:
            hp["n_heads"] = dim // hp["head_dim"]
        else:
            for cand_hd in (128, 64, 32, 16, 8, dim):
                if cand_hd > 0 and (dim % cand_hd) == 0:
                    hp["head_dim"] = cand_hd
                    hp["n_heads"] = dim // cand_hd
                    break
    if hp.get("head_dim", 0) == 0 and hp.get("n_heads", 0) > 0 and dim > 0:
        hp["head_dim"] = dim // hp["n_heads"]
    if hp.get("n_kv_heads", 0) == 0:
        hd = hp.get("head_dim", 0)
        if wk_ne1 > 0 and hd > 0 and (wk_ne1 % hd) == 0:
            hp["n_kv_heads"] = wk_ne1 // hd
        else:
            hp["n_kv_heads"] = hp.get("n_heads", 0)
    if hp.get("rope_dim", 0) == 0:
        hp["rope_dim"] = hp.get("head_dim", 0)
    if hp.get("v_head_dim", 0) == 0:
        hp["v_head_dim"] = hp.get("head_dim", 0)
    if hp.get("max_seq_len", 0) == 0:
        hp["max_seq_len"] = 2048
    return hp

def main():
    ap = argparse.ArgumentParser(description="ASMIE Zero-Dependency Universal Model Converter -> .asmie v1")
    ap.add_argument("input", help="Input model file (.gguf, .safetensors, .onnx, .bin, .asmie)")
    ap.add_argument("-o", "--output", default=None, help="Output .asmie (or .asmn with --export-nano) file path")
    ap.add_argument("--dtype", default="f32", choices=["f32", "f16", "q8_0", "q4_0", "tq1_58", "mxfp4"],
                    help="Target linear weight dtype (default: f32)")
    ap.add_argument("--emb-dtype", default=None, choices=["f32", "f16", "q8_0", "q4_0", "mxfp4"],
                    help="Optional override dtype for embeddings / lm_head")
    ap.add_argument("--no-tile", action="store_true",
                    help="Store TQ1_58 row-major (34B/128) instead of 16x128 LUT tiles (544B)")
    ap.add_argument("--align", type=int, default=64, help="Tensor payload alignment in bytes (default: 64)")
    ap.add_argument("--config", default=None, help="Companion config.json (SafeTensors/ONNX)")
    ap.add_argument("--tokenizer", default=None, help="Companion tokenizer.bin / tokenizer.json")
    ap.add_argument("--input-format", default="auto",
                    choices=["auto", "asmie", "gguf", "safetensors", "onnx", "llama2c"])
    ap.add_argument("--emit-c-header", default=None,
                    help="Also emit an XIP Flash C header (const uint8_t ...[]) to this path")
    ap.add_argument("--c-symbol", default="asmie_micro_llm_blob",
                    help="C array symbol name for --emit-c-header / --emit-nano-header")
    ap.add_argument("--sha256", action="store_true",
                    help="Emit ASMIE_FILE_FLAG_HAS_SHA256 + trailing 32B SHA-256 digest and print hex digest")
    ap.add_argument("--export-nano", action="store_true",
                    help="Export pure-integer zero-float ASMIE-NANO ('ASMN') binary blob instead of .asmie v1")
    ap.add_argument("--nano-fmt", default="tq2", choices=["tq2", "q4"],
                    help="ASMIE-NANO weight format: tq2 (2-bit ternary) or q4 (4-bit signed) (default: tq2)")
    ap.add_argument("--nano-ctx-len", type=int, default=None,
                    help="Override ctx_len in exported ASMN header (default: model max_seq_len)")
    ap.add_argument("--nano-tie-emb", action="store_true",
                    help="Force tied lm_head/tok_emb in exported ASMN blob to save Flash")
    ap.add_argument("--emit-nano-header", default=None,
                    help="Emit a Harvard PROGMEM C99 header for the exported ASMN blob")
    ap.add_argument("--export-lora", default=None,
                    help="Export a hot-swappable ASMIE LoRA ('.asml') adapter matching the input model geometry")
    ap.add_argument("--lora-rank", type=int, default=4,
                    help="LoRA rank r for --export-lora (default: 4)")
    ap.add_argument("--lora-alpha", type=float, default=8.0,
                    help="LoRA alpha scaling for --export-lora (default: 8.0)")
    ap.add_argument("--lora-targets", default="wq,wv",
                    help="Comma-separated LoRA projections (wq,wk,wv,wo,w_gate,w_up,w_down or 'auto')")
    ap.add_argument("--lora-seed", type=int, default=42,
                    help="Deterministic PRNG seed for synthesized --export-lora weights")
    ap.add_argument("--lora-scale", type=float, default=0.02,
                    help="Weight magnitude scale for synthesized --export-lora weights")
    ap.add_argument("--lora-safetensors", default=None,
                    help="Optional PEFT adapter_model.safetensors to pack into --export-lora .asml")
    args = ap.parse_args()

    try:
        if not args.output and not args.emit_nano_header and not args.export_lora:
            raise ValueError("-o/--output is required unless emitting only --emit-nano-header or --export-lora")
        if args.export_nano and not args.output:
            raise ValueError("-o/--output is required when using --export-nano")
        if args.align < 4 or (args.align & (args.align - 1)) != 0 or args.align > 65536:
            raise ValueError(f"--align must be a power of 2 in [4, 65536], got {args.align}")
        if not os.path.isfile(args.input):
            raise FileNotFoundError(f"Input model file not found: {args.input}")

        fmt = detect_format(args.input) if args.input_format == "auto" else args.input_format
        if fmt == "asmie":
            hp, tensors, vocab = load_asmie_input(args.input)
        elif fmt == "gguf":
            hp, tensors, vocab = load_gguf_input(args.input)
        elif fmt == "safetensors":
            hp, tensors, vocab = load_safetensors_input(args.input, args.config, args.tokenizer)
        elif fmt == "onnx":
            hp, tensors, vocab = load_onnx_input(args.input, args.config, args.tokenizer)
        elif fmt == "llama2c":
            hp, tensors, vocab = load_llama2c_input(args.input, args.tokenizer)
        else:
            raise ValueError(f"Unsupported input format: {fmt}")

        if not tensors:
            raise ValueError(f"No recognized model tensors found in {args.input}")

        infer_missing_hparams(hp, tensors, vocab)

        if args.export_lora:
            lora_blob, lora_meta = build_asml_lora_bytes(
                hp,
                rank=args.lora_rank,
                alpha=args.lora_alpha,
                targets=args.lora_targets,
                seed=args.lora_seed,
                init_scale=args.lora_scale,
                include_sha256=True,
                peft_safetensors_path=args.lora_safetensors,
            )
            os.makedirs(os.path.dirname(os.path.abspath(args.export_lora)), exist_ok=True)
            with open(args.export_lora, "wb") as f:
                f.write(lora_blob)
            lora_hex = lora_blob[-32:].hex()
            print(
                f"[asmie-convert] {args.input} ({fmt}) -> {args.export_lora} "
                f"(ASML v1, {len(lora_blob)} bytes, layers={lora_meta['n_layers']}, "
                f"rank={lora_meta['rank']}, alpha={lora_meta['alpha']}, "
                f"target_mask=0x{lora_meta['target_mask']:02X}, sha256={lora_hex})"
            )
            if not args.output and not args.export_nano and not args.emit_nano_header:
                return

        if args.export_nano or args.emit_nano_header:
            nano_blob, nano_meta = build_asmn_nano_bytes(
                hp,
                tensors,
                weight_fmt=args.nano_fmt,
                ctx_len=args.nano_ctx_len,
                force_tie_emb=args.nano_tie_emb,
            )
            if args.export_nano:
                os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
                with open(args.output, "wb") as f:
                    f.write(nano_blob)
            if args.emit_nano_header:
                os.makedirs(os.path.dirname(os.path.abspath(args.emit_nano_header)), exist_ok=True)
                sym = args.c_symbol if args.c_symbol != "asmie_micro_llm_blob" else "asmie_nano_model_blob"
                emit_nano_c_header(nano_blob, args.emit_nano_header, symbol=sym, meta=nano_meta)
            if args.export_nano or (args.emit_nano_header and not args.output):
                nano_hex = hashlib.sha256(nano_blob).hexdigest()
                dst_label = args.output if args.export_nano else args.emit_nano_header
                print(
                    f"[asmie-convert] {args.input} ({fmt}) -> {dst_label} "
                    f"(ASMN v1, {len(nano_blob)} bytes, fmt={args.nano_fmt}, "
                    f"dim={nano_meta['dim']}, hidden={nano_meta['hidden']}, "
                    f"vocab={nano_meta['vocab']}, layers={nano_meta['n_layers']}, "
                    f"tied={int(nano_meta['tied'])}, crc32=0x{nano_meta['crc32']:08X}, "
                    f"sha256={nano_hex})"
                )
                return

        conv_tensors = convert_tensors(tensors, args.dtype, args.emb_dtype, tile_tq1_58=not args.no_tile)
        dt_ids = {
            "f32": DTYPE_F32, "f16": DTYPE_F16, "q8_0": DTYPE_Q8_0,
            "q4_0": DTYPE_Q4_0, "mxfp4": DTYPE_MXFP4,
            "tq1_58": DTYPE_TQ1_58 if args.no_tile else DTYPE_TQ1_58_TILE,
        }
        hp["weight_dtype"] = dt_ids[args.dtype]

        blob = build_asmie_v1_bytes(hp, conv_tensors, vocab=vocab, tensor_align=args.align,
                                    include_sha256=args.sha256)
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "wb") as f:
            f.write(blob)

        if args.emit_c_header:
            os.makedirs(os.path.dirname(os.path.abspath(args.emit_c_header)), exist_ok=True)
            emit_c_header(blob, args.emit_c_header, symbol=args.c_symbol, align=min(args.align, 64))

        if args.sha256:
            file_hex = hashlib.sha256(blob).hexdigest()
            emb_hex = blob[-32:].hex()
            print(f"[asmie-convert] {args.input} ({fmt}) -> {args.output} "
                  f"({len(blob)} bytes, {len(conv_tensors)} tensors, dtype={args.dtype}, "
                  f"align={args.align}B, sha256={file_hex}, embedded_sha256={emb_hex})")
        else:
            print(f"[asmie-convert] {args.input} ({fmt}) -> {args.output} "
                  f"({len(blob)} bytes, {len(conv_tensors)} tensors, dtype={args.dtype}, align={args.align}B)")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError,
            OverflowError, struct.error, json.JSONDecodeError, UnicodeDecodeError) as exc:
        print(f"[asmie-convert] error: {exc}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
