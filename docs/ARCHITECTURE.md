# ASMIE: System Architecture & Frozen ABI Specification

> **ASMIE (Assembly Inference Engine)** is a pure, zero-dependency, ultra-high-performance LLM inference engine built around hand-written cross-platform assembly microkernels and a freestanding ISO C99 runtime. It scales seamlessly from **<32 KB SRAM / <24 KB Flash bare-metal microcontrollers** running micro-LLMs out of XIP Flash up to **671B+ Sparse MoE frontier models** streamed over NVMe/mmap on multi-core servers.

---

## 1. Core Architectural Principles

1. **Pure Assembly Compute, Universal Freestanding Fallback**: Every hot numerical primitive is dispatched through the `asmie_kops_t` vtable (`include/asmie/asmie_kernels.h`). At startup, `asmie_kernels_init()` seeds every slot with exact freestanding ISO C99 reference implementations (`src/kernels/portable/`) and overlays the highest-tier assembly microkernels supported by the detected CPU ISA (`x86_64`, `aarch64`, `arm_mcu`, `riscv`, `wasm`).
2. **Deterministic Zero-`malloc` Execution**: Core runtime execution never calls `malloc()` or `free()` on the hot path. All forward-pass activations, quantized scratch buffers, and LUT workspaces are packed into a single caller-supplied or pre-sized arena (`asmie_arena_t`) using a **static-liveness tensor aliasing planner** (`asmie_liveness_plan()`). Peak RAM is computed and formally verified *before* execution starts.
3. **Zero-Copy Storage Abstraction (`asmie_io_t`)**: A single 8-field vtable abstracts Flash Execute-In-Place (XIP), OS `mmap`, and out-of-core page-cache-advised streaming (`WILLNEED`/`DONTNEED`). Weights in GGUF v2/v3, SafeTensors, and native `.asmie` v1 containers map directly into memory with zero parsing copies.
4. **Strict Cross-ABI Kernel Contract**: Every assembly-backed function obeys a strict `<= 6` argument limit (preferring `<= 4` pure pointer/integer registers on hot loops) and avoids `float` return values to eliminate SysV AMD64 vs. Win64 vs. AAPCS64 vs. AAPCS32 soft/hard-float ABI divergence.
5. **Research-Driven Kernel Fusion**: Six arXiv-grounded algorithmic optimizations (detailed in `docs/RESEARCH.md`) are first-class citizens of the ABI rather than afterthoughts:
   - Dual-path **T-MAC / BitNet b1.58 `TQ1_58` register-LUT** (`vpshufb`/`tbl`/`i8x16.swizzle`/`vrgather.vv`) + fused integer-dot (`Q8_0`/`Q4_0`/`Q4_1`/`Q4_K`/`Q6_K`) microkernels, plus SWAR/scalar LUT paths for MCUs.
   - **Fused RMSNorm + On-the-Fly Dynamic `Q8_0` Activation Quantization** (`rmsnorm_quant_q8_0`), eliminating a full activation memory round-trip per sub-layer.
   - **Fused Dual-Projection Gate+Up SwiGLU** (`fused_gate_up_swiglu_*`), reading the normalized input vector from L1 cache once for both FFN projections.
   - **Online-Tiled FlashAttention** (`flash_attn_head_f32`) with **O(head_dim) working SRAM** and **Quantized Attention-Sink Ring KV Cache** (StreamingLLM + INT8/Q8_0/Q4_0 KV + Gemma-2 softcap + DeepSeek MLA).
   - **Static-Liveness Zero-Alloc Arena + XIP Flash / Streaming Execution**.
   - **Built-in Zero-Weight Speculative Decoding** (N-gram prompt-lookup and LayerSkip self-speculation, plus external draft-model support).

---

## 2. System Layers & Repository Module Boundaries

```
┌───────────────────────────────────────────────────────────────────────────┐
│  Applications & Frontends                                                 │
│    src/cli/ (Host CLI)     mcu/ (Bare-metal Cortex-M firmware)   tools/   │
├───────────────────────────────────────────────────────────────────────────┤
│  Public & Internal Frozen ABI Headers (`include/asmie/`)                  │
│    asmie.h ──► asmie_formats.h ──► asmie_model.h ──► asmie_kernels.h      │
│                                        │                    │             │
│                                        ├──► asmie_arena.h   ├──► asmie_types.h
│                                        └──────────────┬─────┘             │
│                                                       ▼                   │
│                                               asmie_platform.h            │
├─────────────────────────────┬─────────────────────────────────────────────┤
│  Model Formats              │  Inference Runtime (`src/runtime/`)         │
│  (`src/formats/`)           │    • Forward Graph (Dense/GQA/MLA/MoE/SSM)  │
│    • .asmie v1 XIP native   │    • Quantized Sink-Ring KV Cache           │
│    • GGUF v2 / v3           │    • Zero-Malloc BPE/SPM/Byte Tokenizer     │
│    • SafeTensors            │    • Deterministic Sampler (xorshift64*)    │
│    • ONNX (zero-dep pb)     │    • Speculative Decoder (N-gram/LayerSkip) │
│    • llama2.c (.bin)        │                                             │
├─────────────────────────────┴─────────────────────────────────────────────┤
│  Core Memory & Math (`src/core/`)                                         │
│    • Bump Arena & Static-Liveness Interval Planner (`asmie_arena.h`)      │
│    • Dtype Tables, Row Stride Math, Deterministic RAM Estimator           │
├───────────────────────────────────────────────────────────────────────────┤
│  Kernel Dispatch & Assembly Microkernels (`src/kernels/`)                 │
│    • common/asm_macros.inc (ELF/Mach-O/PE-COFF, SysV/Win64/AAPCS/RV64)    │
│    • portable/ (100% freestanding ISO C99 reference & numerical oracle)   │
│    • x86_64/   (SSE2, AVX2+FMA+F16C, AVX-512F/BW/VL/VNNI/BF16)            │
│    • aarch64/  (NEON, FP16, DotProd/SDOT, I8MM/SMMLA, SVE2)               │
│    • arm_mcu/  (Cortex-M0+ Thumb-1, M4/M7 Thumb-2 DSP smlad, M55 MVE)     │
│    • riscv/    (RV64GC + RVV 1.0 vector-length-agnostic vsetvli)          │
│    • wasm/     (WASM SIMD128 v128 / i8x16.swizzle / f32x4)                │
├───────────────────────────────────────────────────────────────────────────┤
│  Platform & Hardware Abstraction (`src/platform/`)                        │
│    • CPUID / HWCAP / compile-time ISA probing (`asmie_cpu_detect_isa`)    │
│    • Zero-dep IO / mmap / Flash-XIP / madvise (`asmie_io_t`)              │
│    • Cacheline-isolated assembly spin-barrier threadpool (`asmie_barrier`)│
│    • High-resolution monotonic clock & cycle counter hooks                │
└───────────────────────────────────────────────────────────────────────────┘
```

### Header Include DAG (Strictly Acyclic, 100% Freestanding C99)

Every header in `include/asmie/` includes ONLY ISO C99 freestanding standard headers (`<stdint.h>`, `<stddef.h>`, `<stdbool.h>`, `<limits.h>`), never `<stdio.h>`, `<stdlib.h>`, `<string.h>`, or `<math.h>`.

| Header | Responsibility | Direct Internal Includes |
| :--- | :--- | :--- |
| `asmie_platform.h` | Arch/OS/compiler detection, `ASMIE_FREESTANDING`/`ASMIE_MCU` profiles, `ASMIE_ISA_*` flags, CPU probe, `asmie_status_t`, `asmie_io_t`, `asmie_barrier_t`, threadpool & timers | *(none)* |
| `asmie_arena.h` | Alignment helpers, zero-malloc bump arena, static-liveness interval aliasing planner & verifier, deterministic RAM budget report | `asmie_platform.h` |
| `asmie_types.h` | Freestanding FP16/BF16 bit-exact conversions, `asmie_dtype_t`, all 11 packed quantization/LUT structs with compile-time `sizeof`/`offsetof` assertions, `asmie_tensor_t` | `asmie_platform.h` |
| `asmie_kernels.h` | Fixed-offset parameter structs (`gemm`, `rope`, `attn`, `ssm`), `asmie_kops_t` dispatch vtable, `asmie_kernels_init()` & per-ISA registration hooks | `asmie_platform.h`, `asmie_types.h` |
| `asmie_model.h` | Universal `asmie_model_config_t` (Dense/GQA/MLA/MoE/Mamba/RWKV), layer weights, quantized sink-ring KV cache, zero-malloc tokenizer, sampler, speculative decoder, `asmie_ctx_t` | `asmie_platform.h`, `asmie_types.h`, `asmie_arena.h`, `asmie_kernels.h` |
| `asmie_formats.h` | Format probe & unified loader (`GGUF`, `SafeTensors`, `ONNX`, `llama2.c`, `.asmie`), exact `.asmie` v1 XIP binary container structs & exporter | `asmie_platform.h`, `asmie_types.h`, `asmie_model.h` |
| `asmie_nano.h` | Standalone zero-float pure-integer tiny-LLM engine ABI (`ASMN` 32B header, `TQ2`/`Q4` XIP Flash weights, `< 2 KB` SRAM, 8/16/32/64-bit AVR/RV32EC/Cortex-M0+ portable) | *(none; standalone `<stdint.h>/<stddef.h>/<stdbool.h>` only)* |
| `asmie_frontier.h` | 2026 frontier primitives: FWHT & TurboQuant 3-bit KV, OCP MXFP4 quant/GEMV, Gated DeltaNet step, zero-malloc hot-swappable `.asml` LoRA, `ASPX` radix prefix snapshot/restore, N-gram speculative decode & embedding eval | `asmie_model.h` |
| `asmie_multimodal.h` | Zero-dependency multimodal edge preprocessing: Whisper log-Mel spectrogram (FP32 & PCM16 radix-2 FFT), SigLIP/ViT RGB888 patch embedding, and cross-modal linear projector | `asmie_platform.h`, `asmie_types.h` |
| `asmie.h` | Single-header user-facing umbrella & high-level streaming generation API | All headers above |

---

## 3. Memory Hierarchy & Token Inference Dataflow

### 3.1 Single-Token Decode Dataflow (Bandwidth-Bound, `T = 1`)

During autoregressive decoding, arithmetic intensity is low (~1-2 FLOPs/byte) and performance is governed by DRAM/Flash memory bandwidth and eliminating intermediate activation round-trips:

```
  token_id ──► Embedding Lookup (dequant row from XIP / mmap) ──► x[H] (L1 resident)
                                                                       │
        ┌──────────────────────────────────────────────────────────────┘
        ▼   (Repeated for layer l = 0 .. n_layers - 1)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 1. FUSED NORM + QUANT (1 read of x, 0 extra round-trips)                │
  │    • Quantized weights (Q8/Q4/Q4K/Q6K): rmsnorm_quant_q8_0(x_q8, x, w)  │
  │    • Ternary BitNet (TQ1_58):           rmsnorm_f32 + lut_build_tq1_58  │
  │                                                                         │
  │ 2. ATTENTION PROJECTIONS (GEMV / T-MAC Register-LUT)                    │
  │    • Q[H_q], K[H_kv], V[H_kv] via gemv_* (parallelized over output rows)│
  │    • Optional DeepSeek MLA latent down/up projections (wq_a/b, wkv_a/b) │
  │    • In-place RoPE: rope_f32(Q/K, &rope_params) (LLaMA or NeoX mode)    │
  │                                                                         │
  │ 3. QUANTIZED ATTENTION-SINK RING KV CACHE APPEND                        │
  │    • Slot = pos if pos < max_seq_len else sink_len + ring_head          │
  │    • Store K, V in F32 / F16 / I8 (per-token scale) / Q8_0 / Q4_0       │
  │                                                                         │
  │ 4. ONLINE-TILED FLASHATTENTION (O(head_dim) working SRAM!)              │
  │    • flash_attn_head_f32(out_h, q_h, &attn_params) per query head       │
  │    • Online softmax (running max m_i, denom l_i, rescaled acc o_i)      │
  │    • Zero O(seq_len) score buffer allocation: works in 32KB MCU SRAM!   │
  │    • Output proj Wo + residual vec_add_f32(x, x, attn_out)              │
  │                                                                         │
  │ 5. FFN / SPARSE MoE / SSM SUB-LAYER                                     │
  │    • Fused rmsnorm_quant_q8_0 (or lut_build_tq1_58)                     │
  │    • Dense: fused_gate_up_swiglu_* (loads x ONCE for Gate & Up!)        │
  │    • MoE:   router_w GEMV -> Top-K softmax -> only K active experts     │
  │    • SSM:   conv1d + ssm_scan_step_f32 (O(1) recurrent hidden state)    │
  │    • Down proj W_down + residual vec_add_f32(x, x, ffn_out)             │
  └─────────────────────────────────────────────────────────────────────────┘
        │
        ▼
  Final rmsnorm_f32 ──► lm_head GEMV ──► logits[V] ──► Sampler / Spec Verify
```

### 3.2 Multi-Token Prefill & Speculative Verification Dataflow (`T > 1`)

During prompt prefill or speculative draft verification (`T` tokens evaluated together), weights are amortized across `T` activations using **BLIS/GotoBLAS-style register-blocked tiled GEMM** (`gemm_tiled_f32`, `gemm_tiled_q4_0_q8_0`, `gemm_tiled_q8_0_q8_0`):
- **AVX2**: `6 × 16` micro-tile (`12` YMM accumulators + `4` YMM operand/broadcast registers, zero register spills).
- **AArch64 NEON**: `8 × 12` micro-tile (`24` V-register accumulators + `8` V-register operands).
- **L1/L2 Cache Blocking**: Weight panels stream sequentially through L2 while the `MC × KC` activation panel stays hot in L1d (32 KB).
- On bare-metal MCUs (`max_batch_tokens = 1`), prefill gracefully falls back to single-token `gemv_*` with zero extra scratch RAM.

### 3.3 Static-Liveness Tensor Aliasing Arena

Instead of allocating separate permanent buffers for `q`, `k`, `v`, `attn_out`, `gate`, `up`, `x_q8`, and `lut_buf`, the runtime defines each logical buffer's op-index lifetime `[first_op, last_op]` and passes the table to `asmie_liveness_plan()`:

```
Op Timeline:   [0:Norm] [1:QKV] [2:Attn] [3:Wo] [4:Norm2] [5:GateUp] [6:Down]
───────────────────────────────────────────────────────────────────────────────
x (residual)   ██████████████████████████████████████████████████████████████  (Offset 0)
xb (normed)    ████████████████                 ████████████████               (Offset A)
x_q8 / lut     ████████████████                 ████████████████               (Offset B)
q / k / v              ████████████████                                        (Offset C)
attn_out                       ████████████████                                (Offset D)
ffn_hidden                                              ████████████████████   (Aliases C+D!)
```

Because `q/k/v` and `attn_out` are dead before op 4 (`Norm2`), `ffn_hidden` (and T-MAC `lut_buf`) safely reuse the exact same SRAM bytes, cutting activation RAM by **40%-65%** while `asmie_liveness_verify()` mathematically proves zero overlap.

---

## 4. Frozen ABI Contract & Quantization Block Layouts

All struct sizes and field offsets below are compile-time verified via `ASMIE_STATIC_ASSERT` across 32-bit and 64-bit targets (`include/asmie/asmie_types.h` and `include/asmie/asmie_kernels.h`) and directly match `src/kernels/common/asm_macros.inc` and `docs/ISA_MICROKERNELS.md`.

### 4.1 Quantization & Ternary LUT Block Layouts

Every block struct is **naturally aligned with zero compiler padding** (safe even on strict-alignment ARMv6-M Cortex-M0+):

| Dtype | C Struct | Elements/Block | Exact Size | Bits/Weight | Exact Field Offsets | Purpose / Compatibility |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `Q8_0` | `asmie_block_q8_0_t` | 32 | **34 B** | 8.50 | `f16 d` @+0, `i8 qs[32]` @+2 | GGUF zero-copy weights & fused `rmsnorm_quant_q8_0` activations |
| `Q4_0` | `asmie_block_q4_0_t` | 32 | **18 B** | 4.50 | `f16 d` @+0, `u8 qs[16]` @+2 | GGUF zero-copy 4-bit symmetric (split-half nibbles, bias -8) |
| `Q4_1` | `asmie_block_q4_1_t` | 32 | **20 B** | 5.00 | `f16 d` @+0, `f16 m` @+2, `u8 qs[16]` @+4 | GGUF zero-copy 4-bit asymmetric (scale + min) |
| `Q4_K` | `asmie_block_q4_k_t` | 256 | **144 B** | 4.50 | `f16 d` @+0, `f16 dmin` @+2, `u8 scales[12]` @+4, `u8 qs[128]` @+16 | GGUF K-quant 4-bit super-block (8 sub-blocks of 32) |
| `Q6_K` | `asmie_block_q6_k_t` | 256 | **210 B** | 6.56 | `u8 ql[128]` @+0, `u8 qh[64]` @+128, `i8 scales[16]` @+192, `f16 d` @+208 | GGUF K-quant 6-bit high-precision super-block |
| `Q8_K` | `asmie_block_q8_k_t` | 256 | **292 B** | 9.125 | `f32 d` @+0, `i8 qs[256]` @+4, `i16 bsums[16]` @+260 | GGML super-block activations for accelerated K-quant dots |
| `TQ1_58` | `asmie_block_tq1_58_t` | 128 | **34 B** | 2.125 | `f16 d` @+0, `u8 qs[32]` @+2 | Row-major pair-ternary (`idx = 3*(w0+1)+(w1+1) in [0..8]`) |
| `TQ1_58_TILE` | `asmie_tile_tq1_58_t` | 16×128 | **544 B** | 2.125 | `f16 d[16]` @+0, `u8 qs[16][32]` @+32 | 32B-aligned 16-row T-MAC register-LUT tile (`vpshufb`/`tbl`) |
| *(LUT)* | `asmie_lut_block_tq1_58_t` | 128 acts | **1056 B** | N/A | `i8 lut[64][16]` @+0, `f32 d` @+1024, `f32 sum_x` @+1028, `u8 pad[24]` @+1032 | 7-bit quant `[-63,+63]` guarantees zero `int8` LUT & `int16` acc overflow |
| `TQ1_0` | `asmie_block_tq1_0_t` | 256 | **54 B** | 1.6875 | `u8 qs[48]` @+0, `u8 qh[4]` @+48, `f16 d` @+52 | GGUF base-3 ternary interop (5 weights/byte) |
| `TQ2_0` | `asmie_block_tq2_0_t` | 256 | **66 B** | 2.0625 | `u8 qs[64]` @+0, `f16 d` @+64 | GGUF 2-bit ternary interop (4 weights/byte) |

### 4.2 Fixed-Offset Kernel Parameter Structs

| Struct | 64-bit Size | 32-bit Size | Key Field Byte Offsets (64b / 32b) |
| :--- | :---: | :---: | :--- |
| `asmie_gemm_params_t` | **48 B** | **48 B** | `m` +0, `n` +4, `k` +8, `flags` +12, `ldc` +16, `lda` +24, `ldb` +32, `dtype_a` +40, `dtype_b` +44 |
| `asmie_rope_params_t` | **48 B** | **40 B** | `cos_row` +0/+0, `sin_row` +8/+4, `n_heads` +16/+8, `head_dim` +20/+12, `rot_dim` +24/+16, `head_stride` +28/+20, `mode` +32/+24, `pos` +36/+28, `freq_base` +40/+32, `freq_scale` +44/+36 |
| `asmie_attn_params_t` | **80 B** | **60 B** | `k_cache` +0/+0, `v_cache` +8/+4, `k_scales` +16/+8, `v_scales` +24/+12, `scratch` +32/+16, `kv_len` +40/+20, `head_dim` +44/+24, `v_head_dim` +48/+28, `kv_stride_bytes` +52/+32, `kv_dtype` +56/+36, `sink_len` +60/+40, `ring_start` +64/+44, `ring_cap` +68/+48, `scale` +72/+52, `softcap` +76/+56 |
| `asmie_barrier_t` | **128 B** | **128 B** | `volatile u32 count` +0, `volatile u32 gen` +64 (two isolated 64B cache lines) |

### 4.3 Cross-ABI Calling Convention Guarantee

- **Argument Count**: Every assembly kernel in `asmie_kops_t` takes `<= 6` arguments; all inner-loop dot products (`vec_dot_*`), `gemm_tiled_*`, `swiglu_f32`, `flash_attn_head_f32`, `rope_f32`, `lut_build_tq1_58`, and `spin_barrier_wait` take `<= 4` pure pointer/integer arguments, requiring **zero stack argument loads** on Win64 (`rcx, rdx, r8, r9`) and ARM AAPCS32 (`r0-r3`).
- **No Float Return Registers**: `vec_dot_*` writes its scalar result to `float *out` (arg 1), avoiding the ARM32 `-mfloat-abi=soft` (`r0`) vs. `-mfloat-abi=hard` (`s0`) return-register split.
- **5th Float Argument (`eps`)**: `rmsnorm_f32` and `rmsnorm_quant_q8_0` pass `float eps` as arg 5, abstracted cleanly by `ASMIE_LOAD_F32_ARG5` in `src/kernels/common/asm_macros.inc` across SysV (`xmm0`), Win64 (`[rsp+40]`), AAPCS64 (`s0`), AAPCS32 hard-float (`s0`) vs. soft-float (`[sp]`), and RV64F (`fa0`) vs. soft (`a4`).

### 4.4 Hardware CFI, Security Primitives & v0.2.0 Chained ABI Extensions

- **ELF Hardware CFI (`PT_GNU_PROPERTY`)**: `src/kernels/common/asm_macros.inc` emits `endbr64` (x86-64 ELF) and `hint #34` / `bti c` (AArch64 ELF) at every assembly function entry alongside 8-byte aligned `.note.gnu.property` notes (`IBT | SHSTK` on x86-64, `BTI` on AArch64), paired with `-fcf-protection=full` / `-mbranch-protection=bti` on hosted ELF builds.
- **Fail-Closed ISA Dispatch**: `asmie_cpu_check_isa()` and `asmie_kernels_init_checked()` validate requested ISA override masks against host CPUID/HWCAP before installing assembly kernels, rejecting unsupported bits with `ASMIE_ERR_UNSUPPORTED` rather than risking `SIGILL`.
- **Cryptographic Integrity, Zeroization & Sandboxing**: Freestanding FIPS 180-4 SHA-256 (`asmie_sha256`, `asmie_io_sha256`, `asmie_sha256_hex`), RFC 2104 HMAC-SHA256 (`asmie_hmac_sha256`), constant-time compare (`asmie_ct_memeq`), compiler-barrier memory erasure (`asmie_secure_zero`, `asmie_ctx_zeroize`, `ASMIE_CTX_FLAG_ZEROIZE_ON_FREE`), and opt-in Linux `PR_SET_NO_NEW_PRIVS` + `RLIMIT_*` + `seccomp-bpf` + `Landlock` confinement (`asmie_sandbox_lock`).
- **Zero-Malloc Constrained Decoding & Per-Op Profiling**: Fixed-size freestanding RFC 8259 JSON / closed-set ENUM grammar FSM (`asmie_grammar_t`) + pre-sampling `asmie_logit_proc_cb` hook, plus opt-in `ASMIE_CTX_FLAG_PROFILE` per-op cycle/latency telemetry (`asmie_op_profile_t`, compiled out on Cortex-M for `0 B` MCU overhead).
- **Chained ELF & Windows Symbol Versioning**: `pkg/libasmie.map` keeps `ASMIE_0.1..0.4` frozen and chains `ASMIE_0.5` (`} ASMIE_0.4;`) across all **161** public `ASMIE_API` entrypoints, kept in automated 1:1 parity with `include/asmie/*.h` and Windows DLL exports in `pkg/libasmie.def` via `scripts/check_version_parity.py`.

### 4.5 ASMIE-NANO Zero-Float Engine & Local Embeddings (`v0.3.0`)

- **ASMIE-NANO (`include/asmie/asmie_nano.h`, `src/nano/asmie_nano.c`, `src/kernels/arm_mcu/arm_{cm0plus,cm4}_nano.S`)**: 100% pure integer fixed-point tiny-LLM engine with zero `float`/`double` types, zero `libgcc`/`libc`/`malloc`, Harvard Flash XIP reads (`ASMIE_NANO_FLASH_READ_U8`), 2-bit zero-multiply ternary weights (`TQ2`: 4 trits/byte) and 4-bit symmetric weights (`Q4`), running in **2,896-2,956 B Flash `.text` (< 3 KB)** and **1,528 B static SRAM (< 2 KB)** across ARM Cortex-M0+, Cortex-M3 (8 KB SRAM), Cortex-M4 DSP, AVR ATmega328P, WCH CH32V003 RV32EC, Nordic nRF9160 cellular modems, and ESP32-C3.
- **Zero-Malloc Embeddings (`asmie_ctx_get_embedding`)**: Extracts the L2-normalized post-final-norm hidden state from `ctx->last_embedding` inside the static workspace arena (`0 B` added on Cortex-M via `#if !ASMIE_ARCH_ARM_CORTEX_M`) for local hybrid RAG vector search and OpenAI `/v1/embeddings` sidecars.

### 4.6 2026 Frontier Layers, TurboQuant KV, OCP MXFP4, LoRA & Multimodal Edge (`v0.4.0`)

- **OCP `MXFP4` Microscaling (`ASMIE_DTYPE_MXFP4 = 17`)**: 17-byte `asmie_block_mxfp4_t` (E8M0 shared exponent + 32 GGUF split-half E2M1 nibbles), accelerated by AVX2 `vpshufb` (`x86_64_frontier.S`) and AArch64 NEON `tbl` (`aarch64_frontier.S`), zero-copy GGUF `GGML_TYPE_MXFP4 (39)` compatible.
- **TurboQuant 3-Bit KV Compression (`ASMIE_KV_TURBOQUANT = 5`, `ASMIE_CTX_FLAG_TURBOQUANT_KV`)**: Orthonormal randomized FWHT involution (`asmie_fwht_f32`) paired with 3-bit unit-Gaussian Lloyd-Max quantization (`2 + ((d*3 + 7)/8)` bytes, `10.24x` RAM compression vs FP32 at `d=128`).
- **2026 Frontier Layer Primitives**: Qwen3-Next 3:1 Gated DeltaNet (`ASMIE_LAYER_GATED_DELTANET`, O(1) static-arena recurrent state via AVX2/NEON `asmie_deltanet_step_f32`), QK-Norm (`ASMIE_LAYER_FLAG_QK_NORM`), attention output sigmoid gating (`ASMIE_LAYER_FLAG_ATTN_OUT_GATE`), Llama-4 iRoPE/NoPE (`ASMIE_LAYER_FLAG_NOPE`), and Gemma-3 per-layer sliding window / local RoPE base, all guarded under `#if !ASMIE_ARCH_ARM_CORTEX_M` (`0 B` MCU delta).
- **Hot-Swappable `.asml` LoRA, Radix Prefix `ASPX` & N-Gram Speculative**: Zero-malloc runtime adapter attach/detach across all 7 projections (`asmie_lora_*`, SHA-256 pinned), CRC32-verified KV+recurrent state snapshots (`asmie_ctx_prefix_*`), lossless training-free N-gram speculative generation (`asmie_generate_speculative_ngram`), and multimodal embedding injection (`asmie_eval_embedding`).
- **Zero-Dep Multimodal Edge (`include/asmie/asmie_multimodal.h`)**: Self-contained freestanding C99 radix-2 FFT Whisper log-Mel spectrograms (FP32 & PCM16), SigLIP/ViT RGB888 patch embeddings, and cross-modal linear projection (`0` external libc/libm symbols in `PROFILE=portable`).

### 4.7 SOTA CPU Acceleration ABI (`v0.5.0`, `include/asmie/asmie_accel.h`)

To deliver full `v0.5.0` acceleration with **0 bytes of ABI breakage** to `v0.1..v0.4` structs (`sizeof(asmie_ctx_t) == 1200`, `sizeof(asmie_kops_t) == 472`, `sizeof(asmie_model_t) == 792`), `v0.5.0` introduces an 11th strictly acyclic freestanding header (`include/asmie/asmie_accel.h`, 43 `ASMIE_0.5` APIs) backed by two private extension mechanisms:

- **Private Extended Kernel Vtable (`asmie_kops_v5_t`)**: Internal dispatch table populated alongside `asmie_kops_t` for `ASMIE_ISA_X86_AVX_VNNI` (`CPUID 7.1 EAX bit 4`), AVX-512 VNNI/BF16, AArch64 KleidiAI-style `smmla`/`sdot`, online weight repacking (`Q4_0_R4/R8`, `Q8_0_R8`, `Q4_K_R4/R8`), arbitrary-`M` tiled quantized GEMMs (`Q4_K`, `Q6_K`, `MXFP4`, `TQ1_58`), FlashAttention-2 GQA/tree kernels, and 1-bit QJL inner products.
- **Private Context Extension Sidecar (`asmie_v5_ctx_ext_t`)**: Attached outside the frozen `asmie_ctx_t` struct for repacked weight tables, adaptive 2/3/4-bit TurboQuant+QJL KV configuration, `asmie_tok_index_t` (151K BPE/SPM O(1) index), `asmie_grammar_cache_t` (XGrammar bitset / JSON Schema / GBNF / `ff_tokens`), `asmie_radix_cache_t` (thread-safe Token-ID LRU prefix cache), and `asmie_sampler_ext_t` (Top-NSigma, DRY, XTC, DynaTemp, Mirostat v2, DoLa), all compiled out under `ASMIE_MCU=1` for exact `+0 B` Cortex-M Flash & SRAM delta.
- **Explicit Zero-Malloc Hot-Path Guarantee**: `tests/test_zero_malloc_hotpath.c` links against `libasmie.a` with `-DASMIE_WRAP_MALLOC -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc -Wl,--wrap=free` (plus cross-platform 64B `0xA5` static-arena guard canaries) to assert **EXACTLY `0` dynamic allocations or frees** across the entire decode hot path.

---

## 5. Native `.asmie` v1 XIP-Capable Binary Container

While ASMIE directly loads **GGUF v2/v3**, **SafeTensors**, **ONNX protobuf**, and **llama2.c `.bin`**, the native `.asmie` v1 format is engineered specifically for **zero-copy, zero-parsing, Flash-XIP execution** on both microcontrollers and servers:

```
Offset          Size                Section
───────────────────────────────────────────────────────────────────────────────
0x0000          64 B                asmie_file_header_t   (magic="ASMI", v1, align, offsets, CRC32)
0x0040          128 B               asmie_file_hparams_t  (fixed u32/f32 hyperparams, zero JSON!)
0x00C0          64 B × n_tensors    asmie_file_tensor_desc_t[] (role ID, layer, expert, dtype, offset)
vocab_offset    32 B + flat tables  asmie_file_vocab_header_t + XIP string blob & offset table
data_offset     aligned payloads    Tensor payloads (each aligned to header.tensor_align: 64B or 16B)
EOF - 32        32 B (optional)     Trailing SHA-256 over [0..total_file_size-32) when HAS_SHA256 set
```

Key properties:
- **Zero-String MCU Binding**: Each tensor carries an integer `asmie_tensor_role_t` + `(layer_idx, expert_idx)` tuple so bare-metal firmware binds all model tensors in a single O(N) `switch` with zero string hashing or heap allocations.
- **Pre-Tiled LUT Weights**: Setting `ASMIE_FILE_FLAG_LUT_PACKED` stores `TQ1_58` matrices directly as 32B-aligned `asmie_tile_tq1_58_t` (544B) blocks ready for immediate `vpshufb`/`tbl` execution straight out of ROM/mmap.

---

## 6. Scaling Profiles: Bare-Metal MCU to 671B+ MoE Server

| Dimension | Bare-Metal MCU Profile | Edge / Desktop Profile | Frontier Server / 671B+ MoE Profile |
| :--- | :--- | :--- | :--- |
| **Compile Profile** | `PROFILE=cortex-m4` / `cortex-m0plus` (`ASMIE_MCU=1`, `ASMIE_FREESTANDING=1`) | `PROFILE=native` / `aarch64` (`ASMIE_USE_ASM=1`) | `PROFILE=native` (`AVX-512`/`SVE2`, multi-socket) |
| **Target Hardware** | Cortex-M0+ / M4F / M7 / M55, RV32IM | Laptop/Desktop x86_64 AVX2, Apple Silicon / ARM64 NEON+DotProd, WASM | Multi-core EPYC/Xeon AVX-512 VNNI/BF16, Neoverse SVE2/I8MM |
| **Code Footprint** | **< 24 KB Flash** (`-Os --gc-sections`, only needed kernels linked) | ~120-250 KB binary | ~250 KB binary |
| **Model Storage** | `.asmie` XIP in on-chip Flash (`const uint8_t[]`) or QSPI Flash stream | Zero-copy `mmap` (GGUF / `.asmie` / SafeTensors) | `mmap` + `ASMIE_TENSOR_FLAG_STREAM` with per-layer `madvise(WILLNEED/DONTNEED)` |
| **Memory Allocation** | **100% Static SRAM** (`asmie_ctx_init_static`, zero `malloc`) | Static-liveness arena (single aligned allocation) | Static-liveness arena + double-buffered layer staging buffer |
| **KV Cache** | `I8` / `Q4_0` Attention-Sink Ring (`sink_len=4`, e.g. 128-256 window) | `F16` / `I8` Attention-Sink Ring or linear KV | Paged `F16`/`I8` KV or DeepSeek MLA compressed latent KV |
| **Threading** | Single-threaded inline (`ASMIE_NO_THREADS=1`, zero sync overhead) | Cacheline-isolated assembly spin-barrier pool (`N` cores) | NUMA-aware worker pool + Top-K sparse MoE expert fan-out |
| **Decoding Accel** | `TQ1_58` scalar/DSP LUT + optional N-gram lookback | Fused Norm+Q8, Gate+Up SwiGLU, N-gram / LayerSkip speculation | Tiled prefill GEMM, sparse active-expert streaming, speculative batch verify |

### Worked MCU SRAM Budget Example (< 20 KB Total SRAM!)

Consider a 4-layer `TQ1_58` micro-LLM (`hidden_size=128`, `intermediate_size=256`, `n_heads=4`, `n_kv_heads=2`, `head_dim=32`, `vocab_size=256` byte-level, `max_seq_len=128`, `I8` sink-ring KV cache, weights XIP in ~60 KB Flash):
- **Static-liveness aliased activations** (`x`, `xb`, `q/k/v` aliased with `ffn_hidden`, `logits[256]`): `~3.5 KB`
- **Tiled `TQ1_58` activation LUT** (1 block of 128 inputs = `1056 B`, 2 blocks for FFN down = `2112 B`): `~2.1 KB`
- **Online FlashAttention scratch** (`O(head_dim)` = 32 floats): `128 B`
- **INT8 Sink-Ring KV Cache** (`4 layers × 2 kv_heads × 128 tokens × 32 dim × 1B × 2 (K+V)` + scales): `~8.2 KB` (or `~4.1 KB` at `max_seq_len=64`)
- **Model metadata & runtime structs**: `~1.5 KB`
- **Total SRAM**: **~15.4 KB**, comfortably fitting inside a **32 KB SRAM Cortex-M0+ / STM32 / RP2040 / nRF52** with room to spare for RTOS/application stack!

### Worked 671B+ MoE Streaming Execution Model

For a 671B MoE model (e.g., DeepSeek-V3 Q4_K ~380 GB on NVMe) running on a 32-64 GB RAM workstation:
1. Shared dense weights (`tok_emb`, norms, MLA projections, MoE routers, shared experts) are pinned or `mmap`'d.
2. Routed experts carry `ASMIE_TENSOR_FLAG_STREAM` with exact `(io_offset, io_bytes)`.
3. After computing `moe_router_w` and selecting the `Top-K` active experts (`K=8` of `256`, only **3.1%** of expert weights!), the runtime issues `io.advise(WILLNEED)` or asynchronous pread into `ctx->stream_staging` for ONLY those 8 experts while issuing `io.advise(DONTNEED)` on the completed previous layer, keeping resident RSS strictly bounded while achieving full NVMe-to-L2 streaming bandwidth!

---

## 7. Extension Guide

### Adding a New ISA Backend (e.g., LoongArch LSX / PowerPC VSX)
1. Add feature bit(s) to `ASMIE_ISA_*` in `include/asmie/asmie_platform.h` and probe them in `src/platform/cpu_detect.c`.
2. Add calling-convention macros to `src/kernels/common/asm_macros.inc`.
3. Create `src/kernels/<arch>/` containing `.S` microkernels (matching the exact `asmie_kops_t` signatures and `<= 6` arg contract) and a registration file implementing `asmie_kernels_register_<arch>(asmie_kops_t *, uint64_t)`.
4. Wire the registration call into `asmie_kernels_init()` and add the architecture directory to `Makefile` and `CMakeLists.txt`.
5. Run the numerical oracle test suite (`make test`) verifying every new assembly kernel against `ASMIE_ISA_PORTABLE` within `< 1e-5` relative error.

### Adding a New Model Format
1. Add an enum value to `asmie_format_t` and implement `asmie_load_<fmt>()` in `src/formats/`.
2. Register its magic-byte signature in `asmie_format_probe()` and dispatch table in `asmie_model_load_io()`.
3. Populate `asmie_model_config_t` and bind `asmie_tensor_t` descriptors (preferring `io->map_ptr()` for zero-copy, falling back to `ASMIE_TENSOR_FLAG_STREAM`).

### Adding a New LLM Architecture
1. Add the variant to `asmie_arch_type_t` (and `asmie_layer_type_t` if introducing a new layer topology) in `include/asmie/asmie_model.h`.
2. Map its tensor names in the format loaders and add any unique sub-layer wiring in `src/runtime/forward.c` using existing `asmie_kops_t` primitives.
