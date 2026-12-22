# Changelog

All notable changes to **ASMIE (Assembly Inference Engine)** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] — Initial Flagship Release

### Added

#### Architecture & Frozen Freestanding C99 ABI
- Complete strictly-acyclic, 100% freestanding ISO C99 header suite (`include/asmie/*.h`) compiling cleanly with `-std=c99 -Wall -Wextra -Werror -pedantic` across x86_64 host, pure `-ffreestanding`, AArch64, ARM Cortex-M4, and ARM Cortex-M0+.
- Research specification ([`docs/RESEARCH.md`](docs/RESEARCH.md)), architecture & ABI spec ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)), universal ISA microkernel blueprint ([`docs/ISA_MICROKERNELS.md`](docs/ISA_MICROKERNELS.md)), and porting guide ([`docs/PORTING.md`](docs/PORTING.md)).

#### Multi-ISA Pure Assembly Microkernels (`src/kernels/`)
- Unified cross-platform assembly macro layer (`src/kernels/common/asm_macros.inc`) targeting ELF, Mach-O, and PE-COFF across SysV AMD64, Win64, AAPCS64, AAPCS32, and RISC-V psABI.
- **x86_64**: Hand-tuned SSE2, AVX2+FMA+F16C, and AVX-512F/BW/VL/VNNI microkernels including 16-row `TQ1_58` register-LUT (`vpshufb`), offset-free `Q4_0`/`Q4_K` integer dots, fused `rmsnorm_quant_q8_0`, fused `gate_up_swiglu`, 6×16 register-blocked tiled prefill GEMM, online-tiled `flash_attn_head_f32`, `CPUID`/`XGETBV` runtime ISA probing, and cacheline-isolated assembly spin barrier.
- **AArch64**: Hand-tuned NEON, FP16, DotProd (`sdot`), I8MM (`smmla`), and SVE2 VLA assembly microkernels including `tbl` + `saddw`/`saddw2` `TQ1_58` register-LUT execution.
- **ARM Cortex-M Bare-Metal**: ARMv7E-M DSP (`smlad`/`sxtb16`) microkernels for Cortex-M4/M7, zero-multiply Thumb-1 LUT microkernels for Cortex-M0+, and ARMv8.1-M MVE (Helium) support.
- **RISC-V & WebAssembly**: Vector-length-agnostic RVV 1.0 assembly (`vrgather.vv`/`vfmacc`) and WebAssembly SIMD128 (`.wat` + C bridge via `i8x16.swizzle`).
- **Universal Freestanding Portable Oracle**: Complete zero-libc, zero-`<math.h>` ISO C99 reference implementation of every `asmie_kops_t` kernel slot.

#### Core Runtime & Algorithmic Breakthroughs (`src/core/`, `src/runtime/`)
- Zero-`malloc` bump arena (`asmie_arena_t`) and greedy static-liveness interval-aliasing memory planner (`asmie_liveness_plan()` / `asmie_liveness_verify()`).
- Online-tiled FlashAttention with `O(head_dim)` working SRAM and StreamingLLM Attention-Sink Ring KV Cache supporting `F32`, `F16`, `I8`, `Q8_0`, and `Q4_0` storage.
- Universal forward graph supporting Dense Transformers (LLaMA/Mistral/Qwen2/Gemma/Phi-3/GPT-2), BitNet b1.58 (`TQ1_58`), DeepSeek MLA, Sparse Top-K MoE, and Mamba/RWKV SSM layers, plus out-of-core layer streaming for 671B+ models.
- Zero-`malloc` BPE / SentencePiece / WordPiece / Byte tokenizer and deterministic `xorshift64*` sampler (greedy, temperature, top-k, top-p, min-p, repetition/frequency/presence penalties).
- Mathematically lossless hybrid N-Gram Prompt-Lookup + LayerSkip self-speculative decoding with exact KV cache rollback.

#### Universal Zero-Dependency Model Formats & Conversion Tools (`src/formats/`, `tools/`)
- Native zero-copy loaders for **`.asmie` v1** (Flash-XIP & LUT-ready), **GGUF v2/v3**, **SafeTensors**, **ONNX protobuf** (pure C99 wire decoder), and **llama2.c `.bin`**, plus `.asmie` exporter with IEEE 802.3 CRC32 verification.
- Zero-dependency Python 3 conversion CLI (`tools/convert_to_asmie.py`, including `--emit-c-header` for MCU XIP Flash) and cross-format test model generator (`tools/gen_test_models.py`).

#### Bare-Metal MCU Firmware, CLI, Bindings & Developer Experience
- Complete bare-metal ARM Cortex-M4 and Cortex-M0+ firmware with XIP Flash micro-LLM, linker scripts, startup assembly, and host simulation (`mcu/`).
- Native CLI (`asmie-cli`), shared library (`libasmie.so`/`.dylib`/`.dll`), `pkg-config` manifest (`asmie.pc`), zero-dependency Python 3 `ctypes` binding (`bindings/python/asmie.py`), header-only C++17 RAII binding (`bindings/cpp/asmie.hpp`), and one-command cross-platform installers (`scripts/install.sh`, `scripts/install.ps1`).
- Brand visual identity (`assets/`), SEO/SEM launch guide (`docs/BRAND_AND_SEO.md`), GitHub templates, and multi-OS/multi-arch CI workflow (`.github/workflows/ci.yml`).
