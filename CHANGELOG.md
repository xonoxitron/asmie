# Changelog

All notable changes to **ASMIE (Assembly Inference Engine)** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.2.0] - Security, Hardware CFI, Agent-Native DX & Multi-ISA Closure Release

### Added

#### Hardware CFI, Fail-Closed ISA Gating & Chained ABI Versioning (`include/asmie/`, `pkg/libasmie.map`)
- **ELF Hardware Control-Flow Integrity**: Automated `endbr64` + `GNU_PROPERTY_X86_FEATURE_1_AND (IBT | SHSTK)` across hosted x86-64 ELF objects (`-fcf-protection=full`) and `bti c` (`hint #34`) + `GNU_PROPERTY_AARCH64_FEATURE_1_AND (BTI)` across hosted AArch64 ELF objects (`-mbranch-protection=bti`), verified via `readelf -n` in `make audit` and `.github/workflows/security.yml` with zero leakage into Win64, Mach-O, or MCU profiles.
- **Fail-Closed Host ISA Validation**: Added `asmie_cpu_check_isa()` and `asmie_kernels_init_checked()` preventing `SIGILL` on unsupported `--isa` overrides while supporting safe host-subset downgrades.
- **Chained Symbol Versioning**: Preserved frozen `ASMIE_0.1` ABI and appended chained `ASMIE_0.2` in `pkg/libasmie.map` exporting 17 new `v0.2.0` public `ASMIE_API` functions.

#### Cryptographic Integrity, Secret Zeroization & Linux Kernel Sandboxing (`src/formats/`, `src/platform/`)
- **Freestanding SHA-256 & HMAC-SHA256 (`src/formats/format_crypto.c`)**: Zero-dependency FIPS 180-4 `asmie_sha256()`, RFC 2104 `asmie_hmac_sha256()`, chunked `asmie_io_sha256()`, and `asmie_sha256_hex()`, plus model digest pinning (`verify_sha256`/`expected_sha256`) and optional trailing 32B `.asmie` SHA-256 verification (`ASMIE_FILE_FLAG_HAS_SHA256`, `tools/convert_to_asmie.py --sha256`).
- **Atomic Symlink-Safe Export**: Hardened `asmie_native_export_file()` with `O_CREAT | O_EXCL | O_NOFOLLOW` (`0600`) + `fsync()` + atomic `rename()` on POSIX (and Win32 atomic replacement).
- **Secret Zeroization & Constant-Time Compare (`src/platform/platform_sec.c`)**: Added compiler-barrier-protected `asmie_secure_zero()`, `asmie_ct_memeq()`, `asmie_ctx_zeroize()`, and `ASMIE_CTX_FLAG_ZEROIZE_ON_FREE`.
- **Opt-In Linux Process Sandbox (`src/platform/platform_sandbox.c`)**: Added `asmie_sandbox_lock()` enforcing `PR_SET_NO_NEW_PRIVS`, `RLIMIT_*`, optional Landlock read-only FS, and `seccomp-bpf` syscall filtering (`0 B` MCU impact).

#### Zero-Malloc Constrained Decoding, Per-Op Profiler & Agent-Native DX (`src/core/`, `src/runtime/`, `src/cli/`, `examples/`)
- **Constrained Decoding (`src/core/grammar.c`)**: Added fixed-size zero-malloc RFC 8259 JSON FSM (`asmie_grammar_init_json`), closed-set ENUM FSM (`asmie_grammar_init_enum`), and pre-sampling `asmie_logit_proc_cb` hook.
- **Per-Op Cycle & Latency Profiler**: Added opt-in `ASMIE_CTX_FLAG_PROFILE`, `asmie_ctx_get_profile()`, and `asmie_ctx_reset_profile()` (`norm`, `qkv`, `rope`, `attn`, `ffn`, `lm_head`, `sample`, `other`; `0 B` on Cortex-M).
- **Agent-Native `asmie-cli`**: Added strict exit codes (`0` ok, `1` runtime/verify error, `2` usage error), `--host-features`, strict `--json` output, `--verify-sha256`, `--export-sha256`, HMAC-authenticated `--receipt` / `--receipt-key`, `--json-mode`, `--profile`, `--zeroize`, and `--sandbox`.
- **New Examples 13 & 14 + Hardened HTTP/SSE Server**: Added pure C99 stdio MCP server (`examples/13_mcp_stdio_server/mcp_server.c`), structured JSON/enum agent workflow (`examples/14_structured_json_agent/structured_json.c`), and `response_format: {"type":"json_object"}` + `--sandbox` in `examples/03_openai_http_server/http_server.c`.
- **Agent Manifests & Bindings Sync**: Added `llms.txt`, `AGENTS.md`, and `skills/asmie/SKILL.md`; synced all 17 new `v0.2.0` APIs and struct fields into `bindings/python/asmie.py` (48/48 `sizeof`/`offsetof` ABI checks) and `bindings/cpp/asmie.hpp`.

#### Multi-ISA Kernel Closure & Statistical Benchmarking (`src/kernels/`, `tests/`, `benchmarks/`)
- **x86-64 AVX-512 Closure**: Added `asmie_gemv_q4_0_q8_0_avx512_vnni`, `asmie_gemv_q8_0_q8_0_avx512_vnni`, `asmie_rmsnorm_f32_avx512`, and `asmie_fused_gate_up_swiglu_tq1_58_avx512`.
- **AArch64 NEON / DotProd Closure**: Added NEON `flash_attn_head_f32`, NEON `fused_gate_up_swiglu_tq1_58`, NEON `quantize_row_q8_k`, and DotProd `Q4_K`/`Q6_K` × `Q8_K` vector dot and GEMV kernels (all live-verified across QEMU AArch64 tiers).
- **WASM64 (Memory64) & RISC-V RVV 1.0 Closure**: Added explicit bounded memory `(memory 1 65536)` + `vec_dot_q4_0_q8_0_wasm` in `wasm_simd128.wat`, new Memory64 `src/kernels/wasm/wasm64_simd128.wat` verified live in Node.js V8, and RVV `gemv_q4_0_q8_0_rvv` + `fused_gate_up_swiglu_tq1_58_rvv`.
- **ISA Parity Suite, 14-Gate Verification & Statistical Benchmark Gating**: Added `tests/test_isa_parity.c` (`1,164` x86_64 / `1,482` AArch64 / `513` ARMv7-A checks), deterministic parser fuzz crash-shrinking in `tests/test_fuzz_security.c` (`579` checks), and `--json` / `--runs` / bootstrap 95% CI / `--baseline` regression gating in `benchmarks/bench_asmie.c`. Verified 14/14 gates PASS: **6,845/6,845** native/ASan+UBSan+LSan/TSan/Valgrind Memcheck checks (0 errors, 0 leaks, 0 races), **76** chained `ASMIE_0.1` + `ASMIE_0.2` exported symbols (0 leaks), **5,087/5,087** live QEMU AArch64, **4,118/4,118** live QEMU ARMv7-A, **14/14** examples, **14/14** live Node.js V8 WASM32+WASM64 exports, **115/115** out-of-tree CMake targets (`6/6` CTest), **7/7** E2E DX gates, and bare-metal MCU zero-regression (`cm4f 19,264 B`, `cm4 20,996 B`, `cm0plus 24,404 B < 24 KB`, `SRAM 14,576 B < 16 KB`, `hash=0x055A04D5`).

---

## [0.1.0] - Initial Flagship Release

### Added

#### Architecture & Frozen Freestanding C99 ABI
- Complete strictly-acyclic, 100% freestanding ISO C99 header suite (`include/asmie/*.h`) compiling cleanly with `-std=c99 -Wall -Wextra -Werror -pedantic` across 9 profiles (`c99`, `c11`, `c++17`, pure `-ffreestanding`, `aarch64`, `armv7`, `cortex-m4`, `cortex-m4f`, and `cortex-m0plus`).
- Research specification ([`docs/RESEARCH.md`](docs/RESEARCH.md)), architecture & ABI spec ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)), universal ISA microkernel blueprint ([`docs/ISA_MICROKERNELS.md`](docs/ISA_MICROKERNELS.md)), and porting guide ([`docs/PORTING.md`](docs/PORTING.md)).

#### Multi-ISA Pure Assembly Microkernels (`src/kernels/`)
- Unified cross-platform assembly macro layer (`src/kernels/common/asm_macros.inc`) targeting ELF, Mach-O, and PE-COFF across SysV AMD64, Win64, AAPCS64, AAPCS32, and RISC-V psABI.
- **x86_64**: Hand-tuned SSE2, AVX2+FMA+F16C, and AVX-512F/BW/VL/VNNI microkernels including 16-row `TQ1_58` register-LUT (`vpshufb`), offset-free `Q4_0`/`Q4_K` integer dots, fused `rmsnorm_quant_q8_0`, fused `gate_up_swiglu`, 6×16 register-blocked tiled prefill GEMM, online-tiled `flash_attn_head_f32`, `CPUID`/`XGETBV` runtime ISA probing, and cacheline-isolated assembly spin barrier.
- **AArch64**: Hand-tuned NEON, FP16, DotProd (`sdot`), I8MM (`smmla`), and SVE2 VLA assembly microkernels including `tbl` + `saddw`/`saddw2` `TQ1_58` register-LUT execution.
- **ARM32 & Cortex-M**: 32-bit ARMv7-A hard-float NEON (`armv7a-neon-dsp`), ARMv7E-M DSP (`smlad`/`sxtb16` + hard-float `vfma.f32`) microkernels for Cortex-M4/M4F/M7, zero-multiply Thumb-1 LUT microkernels for Cortex-M0+, and ARMv8.1-M MVE (Helium) support.
- **RISC-V & WebAssembly**: Vector-length-agnostic RVV 1.0 assembly (`vrgather.vv`/`vfmacc`) and WebAssembly SIMD128 (`.wat` + C bridge via `i8x16.swizzle`).
- **Universal Freestanding Portable Oracle**: Complete zero-libc, zero-`<math.h>` ISO C99 reference implementation of every `asmie_kops_t` kernel slot.

#### Core Runtime & Algorithmic Breakthroughs (`src/core/`, `src/runtime/`)
- Zero-`malloc` bump arena (`asmie_arena_t`) and greedy static-liveness interval-aliasing memory planner (`asmie_liveness_plan()` / `asmie_liveness_verify()`).
- Online-tiled FlashAttention with `O(head_dim)` working SRAM and StreamingLLM Attention-Sink Ring KV Cache supporting `F32`, `F16`, `I8`, `Q8_0`, and `Q4_0` storage.
- Universal forward graph supporting Dense Transformers (LLaMA/Mistral/Qwen2/Gemma/Phi-3/GPT-2), BitNet b1.58 (`TQ1_58`), DeepSeek MLA, Sparse Top-K MoE, and Mamba/RWKV SSM layers, plus out-of-core layer streaming for 671B+ models.
- Zero-`malloc` BPE / SentencePiece / WordPiece / Byte tokenizer and deterministic `xorshift64*` sampler (greedy, temperature, top-k, top-p, min-p, repetition/frequency/presence penalties).
- Mathematically lossless hybrid N-Gram Prompt-Lookup + LayerSkip + External Draft Model speculative decoding with exact KV cache rollback.

#### Universal Zero-Dependency Model Formats & Conversion Tools (`src/formats/`, `tools/`)
- Native zero-copy loaders for **`.asmie` v1** (Flash-XIP & LUT-ready), **GGUF v2/v3**, **SafeTensors**, **ONNX protobuf** (pure C99 wire decoder), and **llama2.c `.bin`**, plus `.asmie` exporter with IEEE 802.3 CRC32 verification.
- Zero-dependency Python 3 conversion CLI (`tools/convert_to_asmie.py`, including `--emit-c-header` for MCU XIP Flash) and cross-format test model generator (`tools/gen_test_models.py`).

#### Bare-Metal MCU Firmware, CLI, Bindings & Developer Experience
- Complete bare-metal ARM Cortex-M4F, Cortex-M4, and Cortex-M0+ firmware (`<24 KB` `.text`, `<16 KB` SRAM, `hash=0x055A04D5`) with XIP Flash micro-LLM, linker scripts, startup assembly, host simulation, and live QEMU verification (`mcu/`).
- Production security hardening (`FULL RELRO`, `BIND_NOW`, `PIE`, `GNU_STACK RW`, `0 TEXTREL`, parser recursion/DoS caps, tokenizer complexity caps, and `O_CLOEXEC`).
- 12 mainstream production examples (`examples/`), native CLI (`asmie-cli`), shared library (`libasmie.so`/`.dylib`/`.dll`), `pkg-config` manifest (`asmie.pc`), zero-dependency Python 3 `ctypes` binding (`bindings/python/asmie.py`), header-only C++17/C++20 RAII binding (`bindings/cpp/asmie.hpp`), and 1-line cross-platform remote/local installers (`scripts/install.sh`, `scripts/install.ps1`).
- Swiss Architectural Silicon brand identity (`assets/`), SEO/SEM launch guide (`docs/BRAND_AND_SEO.md`), GitHub templates/Dependabot/CODEOWNERS, multi-OS/multi-arch CI (`.github/workflows/ci.yml`), and dedicated Security & ELF Hardening workflow (`.github/workflows/security.yml`).
