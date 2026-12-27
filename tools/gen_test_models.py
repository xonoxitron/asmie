#!/usr/bin/env python3
"""
ASMIE - Assembly Inference Engine
tools/gen_test_models.py - Deterministic Multi-Format Test & Micro-LLM Generator

Pure Python 3 standard-library generator (ZERO external packages).
Generates mathematically valid, deterministic, identical-weight micro-LLMs across
ALL 5 supported formats so cross-format inference equivalence can be audited bit-for-bit:
  1. `.asmie` v1       (F32, Q8_0, Q4_0, BitNet TQ1_58_TILE 16x128 LUT, MCU <48KB XIP)
  2. `.gguf` v3        (full GGUF v3 KV metadata + embedded vocab + 32B-aligned tensors)
  3. `.safetensors`    (+ HuggingFace config.json, tokenizer.json, tokenizer.bin)
  4. `.onnx`           (genuine ONNX protobuf ModelProto + GraphProto + NodeProto + TensorProto)
  5. `.bin` llama2.c   (classic v0 FP32 + v2 `ak42` Q8_0 + tokenizer.bin)
"""

import argparse
import json
import math
import os
import struct
import sys

# Ensure sibling convert_to_asmie module is importable regardless of cwd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convert_to_asmie as conv

# ============================================================================
# Deterministic PRNG (SplitMix64 / Xorshift) & Printable 64-Token ASCII Vocab
# ============================================================================

class DetRng:
    def __init__(self, seed=0xA51E2026):
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def uniform(self, lo=-1.0, hi=1.0):
        u = (self.next_u64() >> 11) * (1.0 / (1 << 53))
        return lo + (hi - lo) * u

def build_ascii_vocab(vocab_size=64):
    """64-token deterministic printable ASCII char-level vocab (BOS=1, EOS=2, UNK=0)."""
    base = [
        "<unk>", "<s>", "</s>", " ",
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        ".", ",", "!", "?", ":", ";", "-", "_", "/", "\n",
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "S",
    ]
    tokens = base[:vocab_size]
    while len(tokens) < vocab_size:
        tokens.append(f"<t{len(tokens)}>")
    scores = [0.0 if i < 3 else -float(i) * 0.1 for i in range(vocab_size)]
    return {
        "type": conv.TOK_SPM,
        "tokens": tokens,
        "scores": scores,
        "merges": [],
        "bos_id": 1,
        "eos_id": 2,
        "pad_id": -1,
        "unk_id": 0,
    }

# ============================================================================
# Deterministic Transformer Weight Synthesis (Well-Conditioned, Non-Degenerate)
# ============================================================================

def gen_matrix(rng, rows, cols, scale, shift=0):
    n = rows * cols
    vals = [rng.uniform(-scale, scale) for _ in range(n)]
    dmin = min(rows, cols)
    for i in range(dmin):
        r = (i + shift) % rows
        vals[r * cols + i] += scale * 1.4
    return vals

def gen_ternary_friendly_matrix(rng, rows, cols, scale, shift=0):
    """Generate clean ternary-distributed weights {-scale, 0, +scale} for BitNet TQ1_58."""
    vals = []
    for r in range(rows):
        row_scale = scale * (0.75 + 0.5 * ((r * 7) % 11) / 10.0)
        for _c in range(cols):
            u = rng.uniform(0.0, 1.0)
            if u < 0.28:
                vals.append(-row_scale)
            elif u > 0.72:
                vals.append(row_scale)
            else:
                vals.append(0.0)
    dmin = min(rows, cols)
    for i in range(dmin):
        r = (i + shift) % rows
        vals[r * cols + i] = scale * 1.15
    return vals

def synth_llama_weights(dim, hdim, n_layers, n_heads, n_kv_heads, vocab_size,
                        max_seq_len=64, seed=42, ternary=False, arch=conv.ARCH_LLAMA):
    rng = DetRng(seed)
    head_dim = dim // n_heads
    kv_dim = head_dim * n_kv_heads
    wfn = gen_ternary_friendly_matrix if ternary else gen_matrix

    # Equal-norm pseudo-orthogonal embeddings for printable ASCII tokens (3..V-1)
    # so autoregressive generation produces diverse non-collapsing token sequences!
    tok_emb = [0.0] * (vocab_size * dim)
    for t in range(vocab_size):
        row = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(v * v for v in row)) or 1.0
        amp = 0.15 if t < 3 else 1.0
        for c in range(dim):
            tok_emb[t * dim + c] = (row[c] / norm) * amp

    layers = []
    scale_attn = 1.0 / math.sqrt(dim) * 1.15
    scale_ffn = 1.0 / math.sqrt(hdim) * 1.35
    for li in range(n_layers):
        layers.append({
            "attn_norm_w": [0.95 + rng.uniform(-0.05, 0.05) for _ in range(dim)],
            "wq":          wfn(rng, dim, dim, scale_attn, shift=3 + li),
            "wk":          wfn(rng, kv_dim, dim, scale_attn, shift=5 + li),
            "wv":          wfn(rng, kv_dim, dim, scale_attn, shift=7 + li),
            "wo":          wfn(rng, dim, dim, scale_attn * 1.4, shift=11 + li * 3),
            "ffn_norm_w":  [0.95 + rng.uniform(-0.05, 0.05) for _ in range(dim)],
            "w_gate":      wfn(rng, hdim, dim, scale_attn, shift=13 + li),
            "w_up":        wfn(rng, hdim, dim, scale_attn, shift=17 + li),
            "w_down":      wfn(rng, dim, hdim, scale_ffn * 1.4, shift=19 + li * 5),
        })
    out_norm_w = [1.0 + rng.uniform(-0.03, 0.03) for _ in range(dim)]

    hp = {
        "arch": arch,
        "norm_type": conv.NORM_RMS,
        "act_type": conv.ACT_SWIGLU,
        "rope_mode": conv.ROPE_LLAMA,
        "weight_dtype": conv.DTYPE_F32,
        "model_flags": conv.MODEL_FLAG_TIE_EMBEDDINGS,
        "vocab_size": vocab_size,
        "hidden_size": dim,
        "intermediate_size": hdim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "head_dim": head_dim,
        "v_head_dim": head_dim,
        "rope_dim": head_dim,
        "max_seq_len": max_seq_len,
        "rope_freq_base": 10000.0,
        "rope_freq_scale": 1.0,
        "norm_eps": 1e-5,
    }
    return hp, tok_emb, layers, out_norm_w

def weights_to_asmie_tensors(hp, tok_emb, layers, out_norm_w):
    dim = hp["hidden_size"]
    hdim = hp["intermediate_size"]
    kv_dim = hp["head_dim"] * hp["n_kv_heads"]
    vsize = hp["vocab_size"]
    tensors = [
        {"name": "token_embd.weight", "role": conv.ROLE_TOK_EMB,
         "layer_idx": conv.LAYER_NONE, "expert_idx": conv.EXPERT_NONE,
         "dtype": conv.DTYPE_F32, "flags": 0, "ne": [dim, vsize],
         "data": conv.quantize_f32_bytes(tok_emb)},
        {"name": "output_norm.weight", "role": conv.ROLE_OUT_NORM_W,
         "layer_idx": conv.LAYER_NONE, "expert_idx": conv.EXPERT_NONE,
         "dtype": conv.DTYPE_F32, "flags": 0, "ne": [dim],
         "data": conv.quantize_f32_bytes(out_norm_w)},
    ]
    for l, L in enumerate(layers):
        tensors.extend([
            {"name": f"blk.{l}.attn_norm.weight", "role": conv.ROLE_ATTN_NORM_W,
             "layer_idx": l, "expert_idx": conv.EXPERT_NONE, "dtype": conv.DTYPE_F32,
             "flags": 0, "ne": [dim], "data": conv.quantize_f32_bytes(L["attn_norm_w"])},
            {"name": f"blk.{l}.attn_q.weight", "role": conv.ROLE_ATTN_WQ,
             "layer_idx": l, "expert_idx": conv.EXPERT_NONE, "dtype": conv.DTYPE_F32,
             "flags": 0, "ne": [dim, dim], "data": conv.quantize_f32_bytes(L["wq"])},
            {"name": f"blk.{l}.attn_k.weight", "role": conv.ROLE_ATTN_WK,
             "layer_idx": l, "expert_idx": conv.EXPERT_NONE, "dtype": conv.DTYPE_F32,
             "flags": 0, "ne": [dim, kv_dim], "data": conv.quantize_f32_bytes(L["wk"])},
            {"name": f"blk.{l}.attn_v.weight", "role": conv.ROLE_ATTN_WV,
             "layer_idx": l, "expert_idx": conv.EXPERT_NONE, "dtype": conv.DTYPE_F32,
             "flags": 0, "ne": [dim, kv_dim], "data": conv.quantize_f32_bytes(L["wv"])},
            {"name": f"blk.{l}.attn_output.weight", "role": conv.ROLE_ATTN_WO,
             "layer_idx": l, "expert_idx": conv.EXPERT_NONE, "dtype": conv.DTYPE_F32,
             "flags": 0, "ne": [dim, dim], "data": conv.quantize_f32_bytes(L["wo"])},
            {"name": f"blk.{l}.ffn_norm.weight", "role": conv.ROLE_FFN_NORM_W,
             "layer_idx": l, "expert_idx": conv.EXPERT_NONE, "dtype": conv.DTYPE_F32,
             "flags": 0, "ne": [dim], "data": conv.quantize_f32_bytes(L["ffn_norm_w"])},
            {"name": f"blk.{l}.ffn_gate.weight", "role": conv.ROLE_FFN_W_GATE,
             "layer_idx": l, "expert_idx": conv.EXPERT_NONE, "dtype": conv.DTYPE_F32,
             "flags": 0, "ne": [dim, hdim], "data": conv.quantize_f32_bytes(L["w_gate"])},
            {"name": f"blk.{l}.ffn_up.weight", "role": conv.ROLE_FFN_W_UP,
             "layer_idx": l, "expert_idx": conv.EXPERT_NONE, "dtype": conv.DTYPE_F32,
             "flags": 0, "ne": [dim, hdim], "data": conv.quantize_f32_bytes(L["w_up"])},
            {"name": f"blk.{l}.ffn_down.weight", "role": conv.ROLE_FFN_W_DOWN,
             "layer_idx": l, "expert_idx": conv.EXPERT_NONE, "dtype": conv.DTYPE_F32,
             "flags": 0, "ne": [hdim, dim], "data": conv.quantize_f32_bytes(L["w_down"])},
        ])
    return tensors

# ============================================================================
# Format Writers (GGUF v3, SafeTensors, ONNX Protobuf, llama2.c v0 & v2)
# ============================================================================

def write_tokenizer_files(out_dir, vocab):
    # 1. Karpathy tokenizer.bin
    tokens = vocab["tokens"]
    scores = vocab["scores"]
    max_len = max(len(t.encode("utf-8")) for t in tokens)
    buf = bytearray(struct.pack("<i", max_len))
    for piece, sc in zip(tokens, scores):
        pb = piece.encode("utf-8")
        buf.extend(struct.pack("<fi", float(sc), len(pb)))
        buf.extend(pb)
    with open(os.path.join(out_dir, "tokenizer.bin"), "wb") as f:
        f.write(buf)

    # 2. HuggingFace tokenizer.json
    tj = {
        "version": "1.0",
        "added_tokens": [
            {"id": vocab["unk_id"], "content": "<unk>", "special": True},
            {"id": vocab["bos_id"], "content": "<s>", "special": True},
            {"id": vocab["eos_id"], "content": "</s>", "special": True},
        ],
        "model": {
            "type": "Unigram",
            "vocab": {piece: i for i, piece in enumerate(tokens)},
            "merges": vocab.get("merges", []),
        },
    }
    with open(os.path.join(out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tj, f, indent=2)

def write_gguf_v3(out_path, hp, tensors, vocab):
    """Write a genuine, spec-exact GGUF v3 file with embedded tokenizer & 32B alignment."""
    alignment = 32

    def gguf_str(s):
        b = s.encode("utf-8") if isinstance(s, str) else bytes(s)
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, gguf_str("llama")),
        ("general.alignment", 4, struct.pack("<I", alignment)),
        ("llama.block_count", 4, struct.pack("<I", hp["n_layers"])),
        ("llama.embedding_length", 4, struct.pack("<I", hp["hidden_size"])),
        ("llama.feed_forward_length", 4, struct.pack("<I", hp["intermediate_size"])),
        ("llama.context_length", 4, struct.pack("<I", hp["max_seq_len"])),
        ("llama.attention.head_count", 4, struct.pack("<I", hp["n_heads"])),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", hp["n_kv_heads"])),
        ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", hp["norm_eps"])),
        ("llama.rope.dimension_count", 4, struct.pack("<I", hp["rope_dim"])),
        ("llama.rope.freq_base", 6, struct.pack("<f", hp["rope_freq_base"])),
        ("tokenizer.ggml.model", 8, gguf_str("llama")),
        ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", vocab["bos_id"])),
        ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", vocab["eos_id"])),
        ("tokenizer.ggml.unknown_token_id", 4, struct.pack("<I", vocab["unk_id"])),
    ]
    # String array: tokenizer.ggml.tokens
    tok_arr = bytearray(struct.pack("<IQ", 8, len(vocab["tokens"])))
    for t in vocab["tokens"]:
        tok_arr.extend(gguf_str(t))
    kvs.append(("tokenizer.ggml.tokens", 9, bytes(tok_arr)))

    # Float32 array: tokenizer.ggml.scores
    sc_arr = struct.pack(f"<IQ{len(vocab['scores'])}f", 6, len(vocab["scores"]), *vocab["scores"])
    kvs.append(("tokenizer.ggml.scores", 9, sc_arr))

    out = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
    for k, vt, vbytes in kvs:
        out.extend(gguf_str(k))
        out.extend(struct.pack("<I", vt))
        out.extend(vbytes)

    rel_off = 0
    tensor_blobs = []
    for t in tensors:
        rel_off = conv.align_up(rel_off, alignment)
        out.extend(gguf_str(t["name"]))
        ne = t["ne"]
        out.extend(struct.pack("<I", len(ne)))
        for d in ne:
            out.extend(struct.pack("<Q", d))
        out.extend(struct.pack("<IQ", 0, rel_off))  # GGML_TYPE_F32 = 0
        tensor_blobs.append((rel_off, t["data"]))
        rel_off += len(t["data"])

    data_start = conv.align_up(len(out), alignment)
    out.extend(b"\x00" * (data_start - len(out)))
    for r_off, blob in tensor_blobs:
        target = data_start + r_off
        if target > len(out):
            out.extend(b"\x00" * (target - len(out)))
        out.extend(blob)

    with open(out_path, "wb") as f:
        f.write(out)

def write_safetensors_and_config(out_dir, filename, hp, tensors):
    """Write genuine HuggingFace SafeTensors + companion config.json."""
    hf_names = {
        conv.ROLE_TOK_EMB: "model.embed_tokens.weight",
        conv.ROLE_OUT_NORM_W: "model.norm.weight",
    }
    layer_suffix = {
        conv.ROLE_ATTN_NORM_W: "input_layernorm.weight",
        conv.ROLE_ATTN_WQ: "self_attn.q_proj.weight",
        conv.ROLE_ATTN_WK: "self_attn.k_proj.weight",
        conv.ROLE_ATTN_WV: "self_attn.v_proj.weight",
        conv.ROLE_ATTN_WO: "self_attn.o_proj.weight",
        conv.ROLE_FFN_NORM_W: "post_attention_layernorm.weight",
        conv.ROLE_FFN_W_GATE: "mlp.gate_proj.weight",
        conv.ROLE_FFN_W_UP: "mlp.up_proj.weight",
        conv.ROLE_FFN_W_DOWN: "mlp.down_proj.weight",
    }
    hdr = {"__metadata__": {"format": "pt", "generator": "asmie"}}
    payload = bytearray()
    for t in tensors:
        if t["role"] in hf_names:
            name = hf_names[t["role"]]
        else:
            name = f"model.layers.{t['layer_idx']}.{layer_suffix[t['role']]}"
        start = len(payload)
        payload.extend(t["data"])
        end = len(payload)
        hdr[name] = {
            "dtype": "F32",
            "shape": list(reversed(t["ne"])),  # PyTorch outermost-first [M, K]
            "data_offsets": [start, end],
        }
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(os.path.join(out_dir, filename), "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)

    cfg = {
        "model_type": "llama",
        "architectures": ["LlamaForCausalLM"],
        "hidden_size": hp["hidden_size"],
        "intermediate_size": hp["intermediate_size"],
        "num_hidden_layers": hp["n_layers"],
        "num_attention_heads": hp["n_heads"],
        "num_key_value_heads": hp["n_kv_heads"],
        "vocab_size": hp["vocab_size"],
        "max_position_embeddings": hp["max_seq_len"],
        "rms_norm_eps": hp["norm_eps"],
        "rope_theta": hp["rope_freq_base"],
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

def _pb_varint(v):
    out = bytearray()
    v &= 0xFFFFFFFFFFFFFFFF
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)

def _pb_field_varint(fn, v):
    return _pb_varint((fn << 3) | 0) + _pb_varint(v)

def _pb_field_bytes(fn, data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return _pb_varint((fn << 3) | 2) + _pb_varint(len(data)) + data

def write_onnx_protobuf(out_path, hp, tensors):
    """Write a genuine, spec-valid ONNX ModelProto protobuf without the onnx pip package."""
    hf_names = {
        conv.ROLE_TOK_EMB: "model.embed_tokens.weight",
        conv.ROLE_OUT_NORM_W: "model.norm.weight",
    }
    layer_suffix = {
        conv.ROLE_ATTN_NORM_W: "input_layernorm.weight",
        conv.ROLE_ATTN_WQ: "self_attn.q_proj.weight",
        conv.ROLE_ATTN_WK: "self_attn.k_proj.weight",
        conv.ROLE_ATTN_WV: "self_attn.v_proj.weight",
        conv.ROLE_ATTN_WO: "self_attn.o_proj.weight",
        conv.ROLE_FFN_NORM_W: "post_attention_layernorm.weight",
        conv.ROLE_FFN_W_GATE: "mlp.gate_proj.weight",
        conv.ROLE_FFN_W_UP: "mlp.up_proj.weight",
        conv.ROLE_FFN_W_DOWN: "mlp.down_proj.weight",
    }

    graph = bytearray()
    # Add representative NodeProto nodes (RMSNormalization, RotaryEmbedding, Silu, GroupQueryAttention)
    def make_attr_int(name, val):
        return _pb_field_bytes(1, name) + _pb_field_varint(3, val) + _pb_field_varint(20, 2)

    node_rms = _pb_field_bytes(3, "rms_0") + _pb_field_bytes(4, "RMSNormalization")
    node_rope = _pb_field_bytes(3, "rope_0") + _pb_field_bytes(4, "RotaryEmbedding")
    node_gqa = (
        _pb_field_bytes(3, "gqa_0")
        + _pb_field_bytes(4, "GroupQueryAttention")
        + _pb_field_bytes(5, make_attr_int("num_heads", hp["n_heads"]))
        + _pb_field_bytes(5, make_attr_int("kv_num_heads", hp["n_kv_heads"]))
    )
    node_silu = _pb_field_bytes(3, "silu_0") + _pb_field_bytes(4, "Silu")
    for nd in (node_rms, node_rope, node_gqa, node_silu):
        graph.extend(_pb_field_bytes(1, nd))

    graph.extend(_pb_field_bytes(2, "asmie_tiny_llama"))

    # Add TensorProto initializers (field 5 of GraphProto)
    for t in tensors:
        if t["role"] in hf_names:
            name = hf_names[t["role"]]
        else:
            name = f"model.layers.{t['layer_idx']}.{layer_suffix[t['role']]}"
        tp = bytearray()
        for d in reversed(t["ne"]):  # PyTorch/ONNX [M, K]
            tp.extend(_pb_field_varint(1, d))
        tp.extend(_pb_field_varint(2, 1))        # FLOAT = 1
        tp.extend(_pb_field_bytes(8, name))      # name
        tp.extend(_pb_field_bytes(9, t["data"])) # raw_data
        graph.extend(_pb_field_bytes(5, bytes(tp)))

    opset = _pb_field_bytes(1, "") + _pb_field_varint(2, 17)
    model = bytearray()
    model.extend(_pb_field_varint(1, 9))                 # ir_version = 9
    model.extend(_pb_field_bytes(2, "asmie-gen"))        # producer_name
    model.extend(_pb_field_bytes(3, "0.1.0"))            # producer_version
    model.extend(_pb_field_bytes(7, bytes(graph)))       # graph
    model.extend(_pb_field_bytes(8, opset))              # opset_import

    # Embed architecture metadata_props (field 14) so ONNX loads even without config.json
    props = {
        "arch": "llama",
        "hidden_size": str(hp["hidden_size"]),
        "intermediate_size": str(hp["intermediate_size"]),
        "num_hidden_layers": str(hp["n_layers"]),
        "num_attention_heads": str(hp["n_heads"]),
        "num_key_value_heads": str(hp["n_kv_heads"]),
        "vocab_size": str(hp["vocab_size"]),
        "max_seq_len": str(hp["max_seq_len"]),
        "rms_norm_eps": str(hp["norm_eps"]),
        "rope_theta": str(hp["rope_freq_base"]),
        "tie_word_embeddings": "true",
    }
    for k, v in props.items():
        kv_msg = _pb_field_bytes(1, k) + _pb_field_bytes(2, v)
        model.extend(_pb_field_bytes(14, kv_msg))

    with open(out_path, "wb") as f:
        f.write(model)

def write_llama2c_v0(out_path, hp, tok_emb, layers, out_norm_w):
    """Write classic Karpathy llama2.c v0 FP32 checkpoint (28B header, tied vocab)."""
    hdr = struct.pack(
        "<7i",
        hp["hidden_size"],
        hp["intermediate_size"],
        hp["n_layers"],
        hp["n_heads"],
        hp["n_kv_heads"],
        hp["vocab_size"],  # > 0 => shared_weights = True
        hp["max_seq_len"],
    )
    out = bytearray(hdr)
    out.extend(conv.quantize_f32_bytes(tok_emb))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["attn_norm_w"]))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["wq"]))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["wk"]))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["wv"]))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["wo"]))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["ffn_norm_w"]))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["w_gate"]))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["w_down"]))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["w_up"]))
    out.extend(conv.quantize_f32_bytes(out_norm_w))
    with open(out_path, "wb") as f:
        f.write(out)

def write_llama2c_v2_q80(out_path, hp, tok_emb, layers, out_norm_w, group_size=32):
    """Write Karpathy llama2.c v2 `ak42` Q8_0 checkpoint (256B header)."""
    hdr = bytearray(256)
    struct.pack_into(
        "<I8iBi",
        hdr, 0,
        0x616B3432, 2,
        hp["hidden_size"], hp["intermediate_size"], hp["n_layers"],
        hp["n_heads"], hp["n_kv_heads"], hp["vocab_size"], hp["max_seq_len"],
        1, group_size,
    )
    out = bytearray(hdr)
    for L in layers: out.extend(conv.quantize_f32_bytes(L["attn_norm_w"]))
    for L in layers: out.extend(conv.quantize_f32_bytes(L["ffn_norm_w"]))
    out.extend(conv.quantize_f32_bytes(out_norm_w))

    def pack_q8_gs(vals):
        n = len(vals)
        ng = n // group_size
        q = bytearray(n)
        scales = []
        for g in range(ng):
            seg = vals[g * group_size : (g + 1) * group_size]
            amax = max(abs(x) for x in seg)
            sc = amax / 127.0
            inv = (127.0 / amax) if amax > 0.0 else 0.0
            scales.append(sc)
            for i, x in enumerate(seg):
                qi = int(math.floor(x * inv + 0.5))
                if qi > 127: qi = 127
                elif qi < -127: qi = -127
                q[g * group_size + i] = qi & 0xFF
        return bytes(q) + conv.quantize_f32_bytes(scales)

    out.extend(pack_q8_gs(tok_emb))
    for L in layers: out.extend(pack_q8_gs(L["wq"]))
    for L in layers: out.extend(pack_q8_gs(L["wk"]))
    for L in layers: out.extend(pack_q8_gs(L["wv"]))
    for L in layers: out.extend(pack_q8_gs(L["wo"]))
    for L in layers: out.extend(pack_q8_gs(L["w_gate"]))
    for L in layers: out.extend(pack_q8_gs(L["w_down"]))
    for L in layers: out.extend(pack_q8_gs(L["w_up"]))
    with open(out_path, "wb") as f:
        f.write(out)

# ============================================================================
# CLI Entrypoint
# ============================================================================

def generate_all(out_dir, emit_mcu_header=None):
    os.makedirs(out_dir, exist_ok=True)
    vocab = build_ascii_vocab(64)

    # 1. Cross-Format Validation Model: 2-layer GQA LLaMA (dim=64, hdim=128, H=4, Hkv=2, V=64)
    hp, tok_emb, layers, out_norm_w = synth_llama_weights(
        dim=64, hdim=128, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=64, max_seq_len=64, seed=202601, ternary=False, arch=conv.ARCH_LLAMA
    )
    f32_tensors = weights_to_asmie_tensors(hp, tok_emb, layers, out_norm_w)

    # Write IDENTICAL weights across ALL 5 formats!
    write_tokenizer_files(out_dir, vocab)

    # Format 1: Native .asmie v1 (F32, Q8_0, Q4_0)
    for dt_name, dt_id in (("f32", conv.DTYPE_F32), ("q8_0", conv.DTYPE_Q8_0), ("q4_0", conv.DTYPE_Q4_0)):
        hp_dt = dict(hp)
        hp_dt["weight_dtype"] = dt_id
        ct = conv.convert_tensors(f32_tensors, dt_name)
        blob = conv.build_asmie_v1_bytes(hp_dt, ct, vocab=vocab, tensor_align=64)
        with open(os.path.join(out_dir, f"tiny_llama_{dt_name}.asmie"), "wb") as f:
            f.write(blob)

    # Format 2: GGUF v3
    write_gguf_v3(os.path.join(out_dir, "tiny_llama.gguf"), hp, f32_tensors, vocab)

    # Format 3: SafeTensors + config.json
    write_safetensors_and_config(out_dir, "tiny_llama.safetensors", hp, f32_tensors)

    # Format 4: ONNX Protobuf
    write_onnx_protobuf(os.path.join(out_dir, "tiny_llama.onnx"), hp, f32_tensors)

    # Format 5: Karpathy llama2.c v0 (FP32) + v2 (`ak42` Q8_0)
    write_llama2c_v0(os.path.join(out_dir, "tiny_llama.bin"), hp, tok_emb, layers, out_norm_w)
    write_llama2c_v2_q80(os.path.join(out_dir, "tiny_llama_q80.bin"), hp, tok_emb, layers, out_norm_w, group_size=32)

    # 2. BitNet b1.58 TQ1_58_TILE (16x128 T-MAC LUT) Model (dim=128, hdim=256, L=2, H=4, Hkv=2)
    hp_bn, emb_bn, layers_bn, norm_bn = synth_llama_weights(
        dim=128, hdim=256, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=64, max_seq_len=64, seed=202602, ternary=True, arch=conv.ARCH_BITNET
    )
    bn_f32 = weights_to_asmie_tensors(hp_bn, emb_bn, layers_bn, norm_bn)
    bn_tq = conv.convert_tensors(bn_f32, "tq1_58", emb_dtype="q8_0", tile_tq1_58=True)
    hp_bn["weight_dtype"] = conv.DTYPE_TQ1_58_TILE
    bn_blob = conv.build_asmie_v1_bytes(hp_bn, bn_tq, vocab=vocab, tensor_align=64)
    with open(os.path.join(out_dir, "bitnet_tq1_58.asmie"), "wb") as f:
        f.write(bn_blob)

    # 3. Ultra-Tiny Bare-Metal MCU Flash Micro-LLM (<48 KB Flash, <16 KB SRAM!)
    # 2-layer GQA Q4_0 micro-LLM: dim=64, hdim=96, L=2, H=4, Hkv=2, V=64, max_seq=64 (~43 KB)
    hp_mcu, emb_mcu, layers_mcu, norm_mcu = synth_llama_weights(
        dim=64, hdim=96, n_layers=2, n_heads=4, n_kv_heads=2,
        vocab_size=64, max_seq_len=64, seed=202603, ternary=False, arch=conv.ARCH_LLAMA
    )
    mcu_f32 = weights_to_asmie_tensors(hp_mcu, emb_mcu, layers_mcu, norm_mcu)
    mcu_q4 = conv.convert_tensors(mcu_f32, "q4_0", emb_dtype="q8_0")
    hp_mcu["weight_dtype"] = conv.DTYPE_Q4_0
    mcu_blob = conv.build_asmie_v1_bytes(hp_mcu, mcu_q4, vocab=vocab, tensor_align=16)
    mcu_path = os.path.join(out_dir, "mcu_micro_llm.asmie")
    with open(mcu_path, "wb") as f:
        f.write(mcu_blob)

    if emit_mcu_header:
        conv.emit_c_header(mcu_blob, emit_mcu_header, symbol="asmie_micro_llm_blob", align=16)

    print(f"[asmie-gen] Generated complete 5-format test suite in {out_dir}:")
    for fname in sorted(os.listdir(out_dir)):
        fpath = os.path.join(out_dir, fname)
        if os.path.isfile(fpath):
            print(f"  {fname:26s} {os.path.getsize(fpath):8d} bytes")

def main():
    ap = argparse.ArgumentParser(description="Generate ASMIE multi-format deterministic test & MCU models")
    ap.add_argument("--out-dir", required=True, help="Output directory (e.g. /tmp/asmie_models)")
    ap.add_argument("--emit-mcu-header", default=None,
                    help="Optional path to also write mcu_micro_llm as C XIP header")
    args = ap.parse_args()
    try:
        generate_all(args.out_dir, emit_mcu_header=args.emit_mcu_header)
    except (OSError, ValueError) as exc:
        print(f"[asmie-gen] error: {exc}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
