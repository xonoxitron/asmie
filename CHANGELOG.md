# Changelog

All notable changes to **ASMIE (Assembly Inference Engine)** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.5.0] - 2026-12-28 - SOTA CPU Acceleration, Zero-Malloc Gate, 151K Tokenizer/Bitset Grammar, Lossless Tree Speculation & Cross-OS Parity

Strictly ABI-compatible minor release freezing **`ASMIE_0.1..0.4` (`114` symbols)** and appending **43 new `ASMIE_0.5` APIs** in `include/asmie/asmie_accel.h` (**`161` total declared `ASMIE_API` symbols with automated 1:1 parity across `include/asmie/*.h` <-> `pkg/libasmie.map` <-> `pkg/libasmie.def`**, `11` strictly acyclic freestanding ISO C99 headers, **`0` hot-path `malloc()`/`calloc()`/`realloc()`/`free()` calls** enforced by GNU `-Wl,--wrap=malloc`, and **exact `+0 B` bare-metal Cortex-M Flash & SRAM delta** across all 6 QEMU ELFs).

### Added

#### 1. Frozen-Struct Extended ABI & 43 Chained `ASMIE_0.5` Entrypoints (`include/asmie/asmie_accel.h`, `pkg/libasmie.map`, `pkg/libasmie.def`)
- **Zero-Breakage Extension**: Preserved every `v0.1..v0.4` public struct size (`asmie_ctx_t`, `asmie_kops_t`, `asmie_model_t`, `asmie_ctx_params_t`, `asmie_gen_params_t`) by storing v0.5 runtime extensions in a private sidecar (`asmie_v5_ctx_ext_t`) and extended kernel vtable (`asmie_kops_v5_t`), with 1:1 Windows DLL export parity in `pkg/libasmie.def`.
- **Canonical Online Weight Repacking (`ASMIE_REPACK_*`)**: Added `asmie_repack_bytes_required()`, `asmie_repack_weights()`, `asmie_gemv_repacked()`, and `ASMIE_CTX_FLAG_REPACK_WEIGHTS` supporting `Q4_0_R4`/`Q4_0_R8`, `Q8_0_R8`, and `Q4_K_R4`/`Q4_K_R8` interleaved SIMD layouts (`--repack`), plus `asmie_accel_backend_name()`.
- **M=5 Prefill/Speculation Cliff Fix & Quantized Tiled GEMMs**: Added `asmie_gemm_tiled_q4_k_q8_k()` and `asmie_gemm_tiled_mxfp4_f32()` plus runtime tiled GEMM dispatch across `Q4_0`, `Q4_K`, `Q6_K`, `MXFP4`, and `TQ1_58` supporting arbitrary small batch sizes (`M = 1..16`, `ASMIE_GEMM_FLAG_ACCUM`), plus `ASMIE_ISA_X86_AVX_VNNI` (`CPUID 7.1 EAX bit 4`), AVX-512 VNNI/BF16 kernels, and AArch64 KleidiAI-style `smmla` / `sdot` repacked microkernels.

#### 2. FlashAttention-2 GQA/Tree, Adaptive TurboQuant + QJL + H2O & Token-ID Radix Prefix Cache (`src/accel/`)
- **FlashAttention-2 GQA & Tree-Mask Verification (`asmie_flash_attn_v2_f32`)**: Online softmax with shared-KV GQA batching (`n_q_heads` per KV head), speculative tree attention bitmask (`tree_mask`), and H2O attention-score accumulation (`attn_scores_out`).
- **Adaptive 2/3/4-Bit TurboQuant + 1-Bit QJL Error Correction**: Added `asmie_adaptive_kv_cfg_default()`, `asmie_ctx_set_adaptive_kv()`, `asmie_turboquant_packed_bytes_nbits()`, `asmie_turboquant_pack_nbits()`, `asmie_turboquant_dot_nbits()`, and `asmie_turboquant_unpack_nbits()` (`--adaptive-kv`) with 2-bit+QJL (`~12.8x` KV RAM cut), 3-bit, and 4-bit tiering plus attention-sink precision protection and H2O eviction.
- **Native Token-ID Radix Prefix Cache & Accelerated `ASPX` CRC32**: Added thread-safe `asmie_radix_cfg_default()` and `asmie_radix_cache_{create,destroy,clear,insert,longest_match,restore,stats}()` with LRU eviction, exact token-sequence prefix matching across multi-turn chats, and hardware-accelerated CRC32 (`x86_64` SSE4.2 `crc32q` / `AArch64` `crc32x` / Slicing-by-8 fallback).

#### 3. O(1) 151K Tokenizer, XGrammar Bitset/TokTrie/GBNF & Frontier Samplers (`src/accel/`, `src/core/`)
- **O(1) 151K BPE/SPM Tokenizer Index & Parallel Batch Detok**: Added `asmie_tok_index_{estimate_bytes,init_static,create,destroy}()`, `asmie_ctx_set_tok_index()`, `asmie_tokenize_indexed()` (hash-table + priority-queue BPE merge + `O(1)` fast paths), and `asmie_detokenize_batch()`.
- **XGrammar Bitset Grammar Cache, JSON Schema, GBNF & Fast-Forward Tokens**: Added `asmie_grammar_cache_{estimate_bytes,init_static,create,create_spec,destroy,save_file,load_file}()`, `asmie_ctx_set_grammar_cache()`, `asmie_grammar_filter_logits_fast()`, and `asmie_grammar_ff_tokens()` supporting `JSON`, `ENUM`, `JSON_SCHEMA`, and `GBNF` specs with bitset vocabulary masking and deterministic single-path token fast-forwarding.
- **Log-Space Numerically Stable Sampler & Modern Sampling Suite**: Added `asmie_sampler_ext_default()`, `asmie_sampler_apply_ext()`, and `asmie_ctx_set_sampler_ext()` implementing **Top-NSigma**, **DRY** (Don't Repeat Yourself), **XTC** (Exclude Top Choices), **DynaTemp**, **Mirostat v2**, and **DoLa** contrasting-layer decoding (`--dry-mult`, `--xtc-prob`, `--top-nsigma`).

#### 4. Lossless SAM / 16-Node Tree Speculation, MLA Absorption, Single-Quant MoE & `asmie-cli bench --json`
- **Batched Tiled-GEMM Lossless Tree Speculation (`asmie_generate_speculative_tree`)**: Supports SAM suffix-automaton drafting, 16-node speculative tree drafting (`--spec-tree`), batched single-pass verification, and mathematically lossless rejection sampling with exact KV rollback.
- **DeepSeek MLA Matrix Absorption & Single-Quant MoE**: Optimized MLA latent projections and single-pass `Q8_0`/`Q8_K` input quantization shared across all Top-K routed MoE experts.
- **Built-In CLI Micro-Benchmark (`asmie-cli bench --json`)**: Emits deterministic machine-readable `bench` JSON straight from `asmie-cli`.

#### 5. Explicit Zero-Malloc Gate, Win64 XMM6-15 Canary, 13-Workload Head-to-Head Harness & 6-SDK v0.5 Sync
- **Explicit `0`-Allocation Hot-Path Gate (`tests/test_zero_malloc_hotpath.c`)**: Compiled with GNU `-DASMIE_WRAP_MALLOC -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc -Wl,--wrap=free` on Linux ELF (plus cross-platform 64B `0xA5` static-arena guard canaries), proving **EXACTLY `0` `malloc`/`calloc`/`realloc`/`free` calls** across the entire decode, KV, grammar, sampler, LoRA, prefix, speculation, and `ASMIE-NANO` hot path.
- **Comprehensive `ASMIE_0.5` Suite & Win64 ABI Canary (`tests/test_v5_accel.c`, `tests/test_isa_parity.c`)**: Covers all 43 `ASMIE_0.5` APIs, frozen struct `_Static_assert`s, numerical parity, 4-thread Radix concurrency, and Win64 `XMM6..XMM15` callee-saved register canary verification.
- **Reproducible Zero-Regression Benchmark Comparator (`bench/run_head_to_head.py`, `bench/compare_json.py`, `bench/README.md`)**: Interleaved A/B physical-core-pinned (`taskset -c 0-5`) harness comparing `v0.5.0` against pinned `v0.4.1` baselines (`--v041-build-dir` / `--baseline-json` / `--compare-git-ref`) with 95% bootstrap CIs (`seed=0x517CC1B727220A95`), `output_hash` verification, Markdown + JSON (`asmie-bench-v2`) output, and a hard `--max-regression 5.0` CI gate.
- **All 6 Zero-Dep SDKs Synced to `v0.5.0` (`bindings/*`)**: Updated Python (`ctypes`, 100% `v0.4.1` & `Boresight` drop-in compatible across all 114 frozen symbols), C++17/20 (`asmie.hpp`), Node/Bun/Deno (`asmie.mjs`, `asmie.d.ts`, `15/15`), Go (`accel.go`, `-race` `6/6`), and Rust (`ffi.rs`, `accel.rs`, `#![no_std]` + `std`, `clippy -D warnings`, `6/6`), plus upgraded CI/Security/Release workflows (1:1 `.map`/`.def` parity in `scripts/check_version_parity.py`, exact `<= v0.4.1` Cortex-M byte locks, x86-64 QEMU `Haswell`/`qemu64` + ZMM disassembly audit, 4-CPU AArch64 QEMU sweep, and `--wrap=malloc` zero-malloc gate).

#### 6. Verified `v0.4.1 -> v0.5.0` Interleaved A/B Speedups & 20-Gate Audit (Intel Core i7-8850H, Pinned Cores `0-5`, `0 / 192` Regressions)
- **Zero-Regression Interleaved A/B Proof (`bench/run_head_to_head.py --runs 5 --max-regression 5.0`)**: **PASS (`0 / 192` regressions, `0` hash mismatches, `72` improved `>= 1.05x`, `1.42x` geomean SIMD speedup across all 192 matched workloads)**.
- **Measured Breakthrough Speedups vs `v0.4.1`**:
  - **151K BPE Tokenizer (`512 B`)**: `4,167.06 ms -> 0.054 ms` (**`77,599x`**); **151K Detok**: `142.153 -> 0.013 us/tok` (**`10,688x`**).
  - **151K XGrammar JSON Bitset Mask**: `18.067 -> 0.053 ms/tok` (**`339.0x`**).
  - **16.5 MiB `ASPX` Save / Restore**: `238.89 -> 4.57 ms` (**`52.3x`**) / `236.70 -> 4.48 ms` (**`52.8x`**; raw PCLMULQDQ CRC32 `1.96 ms`, `8.81 GB/s`).
  - **151K Log-Space Full Sampler / Greedy**: `3.701 -> 0.093 ms` (**`39.7x`**) / `0.465 -> 0.032 ms` (**`14.7x`**).
  - **Quantized KV FlashAttention (`hd=128, kv=2048`)**: `Q4_0` `973.7 -> 77.4 us` (**`12.59x`**), `Q8_0` `510.4 -> 72.0 us` (**`7.09x`**), `TQ3` `571.8 -> 94.0 us` (**`6.08x`**).
  - **FWHT (`d=64/128/256`)**: `5.85x` / `3.76x` / `2.28x` (`6.68 / 8.96 / 10.26 GF/s`); **TurboQuant 3-bit Dot (`kv=2048/8192`)**: `4.41x` / `4.81x` (`8.80 / 9.49 GF/s`); **Gated DeltaNet (`d=64/128`)**: `2.70x` / `1.49x` (`52.19 / 34.78 GF/s`).
  - **`M=5` Speculative GEMM Cliff (6T `5x1024x1024`)**: `Q4_0` `63.05 -> 170.27 GF/s` (**`2.70x`**), `Q8_0` `79.43 -> 168.46 GF/s` (**`2.12x`**), `F32` `92.35 -> 167.80 GF/s` (**`1.82x`**); new 6T `64x1024x1024` tiled GEMMs: `Q4_K` **`205.23 GF/s`**, `Q6_K` **`190.34 GF/s`**, `MXFP4` **`96.18 GF/s`**.
  - **LLM-7B Synthetic 6T Prefill / Decode**: `Q4_K` prefill `7.00 -> 16.55 tok/s` (**`2.37x`**), `TQ1_58` prefill `17.48 -> 34.45 tok/s` (**`1.97x`**), `MXFP4` prefill `4.80 -> 8.97 tok/s` (**`1.87x`**), `Q4_0` decode `4.28 -> 6.39 tok/s` (**`1.49x`**), `MXFP4` decode `4.89 -> 6.95 tok/s` (**`1.42x`**).
  - **Live Roofline vs OpenBLAS & GCC AutoVec (`make bench-prove`, 6T)**: FP32 GEMM **`212.50 GF/s`** (**`2.69x`** OpenBLAS `79.08 GF/s`), BitNet `TQ1_58` LUT **`728.23 GF/s`** (**`26.25x`** GCC AutoVec), `Q4_0` **`151.41 GF/s`** (**`18.51x`**), `MXFP4` **`101.01 GF/s`** (**`18.20x`**).
- **20-Gate Production Audit**: **8,301/8,301** native/ASan+UBSan+LSan/TSan/Valgrind checks across 10 C suites (**48/48** wrapped `-Wl,--wrap=malloc` zero-malloc gate), **6,543/6,543** live QEMU AArch64 (`-cpu max` + 3 extra CPU tiers, 45/45 BTI), **5,574/5,574** live QEMU ARMv7-A, **0 B** delta across all 6 bare-metal Cortex-M QEMU ELFs, **28/28** examples, **173/173** CMake+Ninja targets (`10/10` CTest), **10/10** E2E DX gates, and **0** `U+2014` em-dashes.

---

## [0.4.1] - 2026-12-27 - Security Hardening, Automated Releases, SONAME & Unified 7-Tool Suite Harmonization

Strictly ABI-frozen patch release preserving **100% of `ASMIE_0.1..0.4` (`114` exported `ASMIE_API` symbols, `0` leaks)** and **`0 B` bare-metal `ASMIE-NANO` / Full MCU Flash & SRAM regression**.

### Added
- **Automated Cross-Platform Release Workflow (`.github/workflows/release.yml`)**: Triggered on `v*` tag push; verifies tag/version parity, builds and tests Linux x86_64, Linux AArch64 (BTI cross), macOS arm64 (`macos-15`), and Bare-Metal Cortex-M (6 Full + Nano ELFs/BINs/HEXs) archives, emits `SHA256SUMS.txt`, signs SLSA build provenance (`actions/attest-build-provenance`), and publishes assets to GitHub Releases. All Actions pinned to 40-char Node-24 commit SHAs.
- **Automated Parity & Hygiene Gate (`scripts/check_version_parity.py`)**: Zero-dependency Python 3 stdlib gate run in CI & Release verifying single-source-of-truth version parity against `include/asmie/asmie_platform.h`, immutable 40-char Action SHA pins across all `.github/workflows/*.yml`, and zero `U+2014` em-dashes.
- **Unified 7-Tool `xonoxitron` Suite Positioning (`README.md`, `llms.txt`, `docs/BRAND_AND_SEO.md`)**: Added Release version badge, `llms.txt` hero link, and the canonical 7-tool suite matrix and Mermaid integration diagram spanning `ASMIE` (`v0.4.1`), `BORESIGHT` (`v0.6.0`), `METAMORPH` (`v3.2.0`), `IRONFORGE` (`v0.4.0`), `CAISSON` (`v0.1.0`), `CAPLOCK` (`v0.4.0`), and `BULKHEAD` (`v0.4.0`).

### Fixed
- **Kubernetes Sidecar Probe & Service Binding (`deploy/k8s-sidecar.yaml`)**: Switched container args from `--host 127.0.0.1` to `--host 0.0.0.0` (protected by `NetworkPolicy asmie-sidecar-default-deny`) so kubelet `httpGet` probes and the `asmie-sidecar-metrics` ClusterIP Service reach PodIP:11434 without CrashLoopBackOff; synchronized all 4 `deploy/*` manifests to `0.4.1`.
- **Systemd Sidecar Installation Path (`Makefile`, `CMakeLists.txt`, `scripts/install.sh`, `deploy/asmie-sidecar.service`)**: `make install` and `cmake --install` now install `asmie_sidecar.py` and `bindings/python/asmie.py` into `$(PREFIX)/share/asmie/` (cleaned cleanly on `uninstall`), and `deploy/asmie-sidecar.service` sets `Environment=PYTHONPATH=/usr/local/share/asmie`.
- **MCP `--readonly-dir` Cross-Platform Containment & Protocol `2025-06-18` (`examples/13_mcp_stdio_server/mcp_server.c`)**: Added cross-OS user-space canonical `realpath()`/`_fullpath()` containment across all 4 file-accepting MCP tools (closing arbitrary host file SHA-256 oracle outside Linux Landlock, rejecting outside paths, `..`, sibling-prefix confusion, symlinks escaping root, and JSON `\u0000` NUL bytes with `-32602`), upgraded `initialize` protocol advertisement to **`2025-06-18`** (preserving `2024-11-05` backward-compatible negotiation), and added containment regression test #11 to `--selftest`.
- **Linux `SONAME` Alignment (`Makefile`, `deploy/Dockerfile`)**: Aligned `Makefile` Linux shared library linkage (`-Wl,-soname,libasmie.so.0` + `libasmie.so.0.4.1` -> `libasmie.so.0` -> `libasmie.so` symlinks) with `CMakeLists.txt` (`SOVERSION 0`).
- **Node/Bun SDK `ASMIE_CLI_PATH` Contract (`bindings/node/asmie.mjs`, `bindings/node/test_node.mjs`)**: Updated `resolveCliPath()` to check `process.env.ASMIE_CLI_PATH || process.env.ASMIE_CLI` (aligning with `asmie-up`, sidecar, Docker, and systemd) with a dedicated regression test.
- **Sidecar & Downloader Hardening (`examples/22_ollama_openai_sidecar/asmie_sidecar.py`, `tools/asmie_up.py`)**: Added 30s per-connection Slowloris socket timeout, `Transfer-Encoding` and duplicate `Content-Length` smuggling rejection (`400`), sanitized HTTP `500` error bodies (logging details only to `stderr`), and `_HttpsOnlyRedirectHandler` rejecting non-HTTPS redirect downgrades in `tools/asmie_up.py`, all covered by `--selftest` regression checks.
- **CLI Safe File Creation & Seccomp Hardening (`src/cli/main.c`, `src/platform/platform_sandbox.c`)**: Switched `--prefix-save` and `--receipt` opens to `O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC` (`0600`) preventing symlink clobber and world-readable receipts/snapshots, and extended the Linux `seccomp-bpf` denylist (`init_module`, `finit_module`, `delete_module`, `pivot_root`, `unshare`, `setns`, `process_vm_writev`, `userfaultfd`, `io_uring_setup`).
- **Supply-Chain, Version Parity & Lint Hygiene**: Pinned all GitHub Actions in `.github/workflows/{ci,security,release}.yml` to 40-char Node-24 commit SHAs; fixed `.github/dependabot.yml` (removed non-existent labels, added `docker` `/deploy` ecosystem); synced `SECURITY.md`, `CONTRIBUTING.md` (`28` examples), `.github/ISSUE_TEMPLATE/bug_report.md`, and all SDK/test manifests (`ci.yml`, `test_e2e_dx.sh`, `integration.rs` now resolve version dynamically); resolved `ruff` (`F401`/`B023`/`B007`) and Rust `clippy::pedantic` findings.

---

## [0.4.0] - 2026 Frontier Architectures, ICLR 2026 TurboQuant KV, OCP MXFP4, Hot-Swap LoRA, Edge Multimodal & Live Roofline Proof

### Added

#### 2026 Frontier Architectures, Quantization & Zero-Malloc Runtime (`include/asmie/asmie_frontier.h`, `src/frontier/`, `src/kernels/`)
- **10 Strictly Acyclic Freestanding C99 Headers & 114 Chained Symbols**: Added standalone freestanding headers `include/asmie/asmie_frontier.h` and `include/asmie/asmie_multimodal.h` (all 10 headers PASS 9/9 `make check-headers`) and appended 27 new `ASMIE_API` functions under chained `ASMIE_0.4` in `pkg/libasmie.map` (`114` total exported symbols: `59 + 17 + 11 + 27`, `0` leaks; `ASMIE_0.1..0.3` 100% ABI-frozen).
- **ICLR 2026 TurboQuant / PolarQuant 3-Bit FWHT KV Cache**: Orthonormal Fast Walsh-Hadamard Transform (`asmie_fwht_f32` with hand-written AVX2/NEON kernels: `410 ns` / `2.19 GF/s` at `d=128`, `490 ns` / `4.18 GF/s` / `4.00x` at `d=256`) + 3-bit Lloyd-Max packing (`50 B` vs `512 B` FP32 at `d=128` = **`10.24x` KV RAM compression**, `0.9816-0.9858` score cosine on 6x outlier keys, `0.9961` live context cosine) wired into `forward.c` (`ASMIE_CTX_FLAG_TURBOQUANT_KV`, `--kv-type turboquant`).
- **Qwen3-Next Gated DeltaNet (`O(1)` State) + Llama-4 iRoPE / Gemma-3 QK-Norm**: Hand-written AVX2+FMA (`x86_64_frontier.S`) & AArch64 NEON (`aarch64_frontier.S`) Gated DeltaNet recurrent step (**`17.43 GF/s` / `5.50x` vs GCC AutoVec** at `64x64` `16 KB` state; **`21.70 GF/s` / `15.3x` vs C99** at `128x128` `64 KB` state), plus `ASMIE_ARCH_QWEN3_NEXT`, `ASMIE_ARCH_LLAMA4`, `ASMIE_ARCH_GEMMA3`, `ASMIE_LAYER_GATED_DELTANET`, per-layer QK-Norm, NoPE, output gating, and sliding-window attention.
- **OCP Microscaling `MXFP4` (`E2M1` + Shared `E8M0`)**: Native `ASMIE_DTYPE_MXFP4` (`17 B / 32 weights`, `7.53x` vs FP32) with AVX2 `vpshufb` LUT & AArch64 NEON `vtbl` kernels (**`14.75 GF/s` 1T / `8.31x` vs GCC**; **`49.89 GF/s` 6T / `5.58x` vs GCC**), GGUF/SafeTensors/ONNX/`.asmie` v1 integration, and `tools/convert_to_asmie.py --dtype mxfp4`.
- **Zero-Malloc Hot-Swappable `.asml` LoRA Adapters**: Immutable base model sharing with `0.339 us/swap` attachment (`asmie_lora_load_file`, `asmie_ctx_attach_lora`/`detach_lora`), SHA-256 verification (`--lora`, `--lora-sha256`), `0.000e+00` bit-exact detached baseline recovery, and `tools/convert_to_asmie.py --export-lora`.
- **Radix Prefix KV + Recurrent State Snapshots (`ASPX`) & Training-Free N-Gram Speculative Decoding**: CRC32-protected `asmie_ctx_prefix_save`/`restore` (`--prefix-save`/`--prefix-load`, **`3.87x` TTFT speedup**, `0.0e+00` bit-exact continuation) and single-pass `asmie_generate_speculative_ngram()` (`--spec-ngram`, `17/17` 100% accept, 0 extra KV RAM).

#### 100% Offline Edge Multimodal (`include/asmie/asmie_multimodal.h`, `src/multimodal/asmie_multimodal.c`)
- **Whisper 80-Bin Log-Mel Audio Frontend & SigLIP/ViT Vision Patch Embedder**: Zero-dependency freestanding radix-2 FFT / Hann window / Slaney Mel filterbank (`asmie_audio_mel_spectrogram_pcm16`), bilinear resize + patchify + 2D pos-embed + LayerNorm (`asmie_vision_patch_embed`), cross-modal linear projector (`asmie_linear_project_f32`), and direct embedding injection (`asmie_eval_embedding`).

#### Live Physical Roofline Proof (`make bench-prove`), 6 New Examples (28 Total) & Full Polyglot `0.4.0` Sync
- **Reproducible Roofline & Head-to-Head Proof (`benchmarks/bench_prove.py`, `make bench-prove`)**: Live STREAM Triad + Peak FMA calibration and 5-run median comparison against GCC `-O3 -march=native -ffast-math` and NumPy 2.0.2 / OpenBLAS: **`1.61x` (1T) / `2.39x` (6T) faster than OpenBLAS** on FP32 GEMM (`64.19 / 198.42 GF/s`, `84.0%` 1T Peak FMA), **`8.07x-10.07x` faster than GCC AutoVec** on BitNet `TQ1_58` (`331.03 GF/s`, cool peak **`692.46 GF/s`**), **`5.58x-8.91x`** on `MXFP4`/`Q4_0`/`DeltaNet`, plus synthetic **LLM-3B & LLM-7B** E2E benchmarks.
- **Examples `23`..`28` (28 Total) & 18-Model 2026 Catalog**: Added Gated DeltaNet Hybrid (`23`), TurboQuant 3-Bit KV (`24`), Hot-Swap `.asml` LoRA (`25`), Radix Prefix + N-Gram Spec (`26`), Offline Voice Whisper Mel (`27`), Edge Vision SigLIP VLM (`28`), upgraded Sidecar (`22`) with `--kv-type turboquant` & `--lora`, and expanded `tools/model_catalog.json` to **18 curated 2026 models** (`--selftest` `98/98` PASS).
- **All 6 Zero-Dep SDKs Synced to `v0.4.0` & 18-Gate Verification**: Synced Python (`0.4.0`), C++17/20 (`asmie.hpp`), Node/Bun (`13/13` incl. WASM32+WASM64), Go (`-race` `5/5`), and Rust (`#![no_std]`+`std` `5/5`). Verified **18/18 gates**: **7,893/7,893** native/ASan+UBSan+LSan/TSan/Valgrind checks across 8 C suites (`test_frontier` `923/923`), **6,135/6,135** live QEMU AArch64, **5,166/5,166** live QEMU ARMv7-A, **0 B** bare-metal MCU regression across all 6 QEMU ELFs (`Nano 2,896-2,956 B / 1,528 B SRAM`; `Full 19,304-24,388 B / 14,576 B SRAM`), **28/28** examples, **155/155** out-of-tree CMake targets (`8/8` CTest), and **10/10** E2E DX gates.

---

## [0.3.0] - ASMIE-NANO (<3 KB Flash / <2 KB SRAM), Model Bootstrapper, OpenAI/Ollama Sidecar & Polyglot SDK Release

### Added

#### ASMIE-NANO Pure Fixed-Point Zero-Float Tiny-LLM Engine (`include/asmie/asmie_nano.h`, `src/nano/`, `src/kernels/arm_mcu/`, `mcu/`)
- **Standalone Zero-Float ABI (`include/asmie/asmie_nano.h`)**: Strictly freestanding ISO C99 header (`<stdint.h>`, `<stddef.h>`, `<stdbool.h>` only; 0 `float`/`double`), Harvard `PROGMEM` XIP Flash macros, frozen 32 B `ASMN` header, 2-bit packed ternary `TQ2` (4 trits/byte) & `Q4` weights, CRC32 integrity, and 10 `ASMIE_API` functions chained under `ASMIE_0.3` in `pkg/libasmie.map` (87 total public symbols, 0 leaks).
- **Hand-Written ARM Thumb-1 & Thumb-2 DSP Nano Assembly**: Added `src/kernels/arm_mcu/arm_cm0plus_nano.S` (`268 B` pure 16-bit Thumb-1, 0 `muls` in `TQ2` GEMV & `isqrt32`) and `src/kernels/arm_mcu/arm_cm4_nano.S` (`296 B` Thumb-2 DSP `sxtb16`+`smlad` 2 MACs/cycle, 0 VFP/float), verified live across 5 QEMU targets.
- **3 New Bare-Metal Nano ELFs + Live QEMU `-icount shift=0` Parity (`make mcu-nano`)**: Verified **<3 KB `.text`**, **<2 KB SRAM**, 0 `libgcc`/`libc`/`float`/`malloc`, and bit-exact `hash=0x3031887E` vs host sim: `asmie_nano_cm3_8k.elf` (`lm3s811evb` 8 KB SRAM, `2,896 B` `.text`, `1,528 B` SRAM, `84,745 cyc/tok` / `755 tok/s @ 64 MHz`), `asmie_nano_cm4.elf` (`mps2-an386`, `2,952 B`, `1,528 B`, `77,562 cyc/tok` / `825 tok/s @ 64 MHz`), and `asmie_nano_cm0plus.elf` (`microbit`, `2,956 B`, `1,528 B`, `98,039 cyc/tok` / `652 tok/s @ 64 MHz`). Full-float MCUs stay zero-regression (`cm4f 19,304 B`, `cm4 21,032 B`, `cm0plus 24,388 B < 24 KB`, `SRAM 14,576 B < 16 KB`).
- **4 Ready-to-Flash Board Reference Targets (`mcu/targets/`)**: `arduino_atmega328p_2kb.ino` (AVR 2 KB SRAM `PROGMEM`), `ch32v003_rv32ec_2kb.c` ($0.10 RV32EC 2 KB SRAM), `nrf9160_cellular_modem_zephyr.c` (LTE-M/NB-IoT PSM Zephyr), and `esp32c3_riscv_idf.c` (ESP-IDF).

#### One-Command Model Bootstrapper, Embeddings API & 8 New Production Examples (22 Total)
- **Model Picker & Catalog (`tools/model_catalog.json`, `tools/asmie_up.py`, `scripts/asmie-up{,.ps1}`)**: Zero-pip 14-model catalog across 5 hardware tiers and 7 use-cases with `doctor`, `catalog`, `recommend`, `pull`, `run`, `serve`, `wizard`, and `--selftest` (`76/76` PASS), plus `make doctor`, `make recommend`, and `make serve`.
- **ASMN Nano Exporter (`tools/convert_to_asmie.py`)**: Added `--export-nano`, `--nano-fmt {tq2,q4}`, and `--emit-nano-header` with 5-format bit-exact `ASMN` parity and 0-warning `PROGMEM` header output.
- **Zero-Malloc Embeddings API & CLI (`asmie_ctx_get_embedding`, `--embed`, `--nano-bench`)**: Static-arena L2-normalized post-final-norm embeddings (`0 B` MCU impact, zeroized on `asmie_ctx_zeroize()`) + CLI `--embed` and `--nano-bench` (`--json` supported).
- **Examples `15`..`22` & Production Deployment Stack (`deploy/`)**: Cellular IoT Modem AT-command coprocessor (`15`), Sub-2 KB SRAM Nano-MCU edge engine (`16`), Industrial RTOS CAN-FD/BLE/Modbus node (`17`), Agentic ReAct tool-calling with hash-chained HMAC receipts (`18`), Local Int8+BM25+RRF Hybrid RAG (`19`), Multi-Tenant Zeroize Router (`20`), Edge-Cloud Hybrid Speculative Inference (`21`), Drop-In **OpenAI + Ollama + Prometheus Production Sidecar** (`22`, 16/16 loopback PASS), and hardened `deploy/{Dockerfile,docker-compose.yml,k8s-sidecar.yaml,asmie-sidecar.service}`.

#### Zero-Dependency Polyglot SDKs & 16-Gate Verification
- **New Node.js/Bun/Deno, Go & Rust Bindings + Python/C++ v0.3.0 Sync**: Added `bindings/node/` (ESM + TypeScript + direct WASM32/WASM64 SIMD128 bridge, `10/10` Node v25 & Bun 1.2.6), `bindings/go/` (race-free `cgo`, `3/3`), and `bindings/rust/` (`#![no_std]` nano + `std` auto-zeroize RAII `Drop`, `3/3`, Valgrind 0 leaks); synced `bindings/python/asmie.py` (`47/47` ABI parity) & `bindings/cpp/asmie.hpp` (C++17/C++20 Valgrind 0 leaks) to `v0.3.0`.
- **16-Gate Multi-Platform Verification (`tests/test_nano.c`, `tests/test_e2e_dx.sh`)**: Verified **6,966/6,966** native/ASan+UBSan+LSan/TSan/Valgrind checks across 7 C suites (`test_nano` 121/121), **5,208/5,208** live QEMU AArch64, **4,239/4,239** live QEMU ARMv7-A, **22/22** examples, **10/10** E2E DX gates, **133/133** out-of-tree CMake targets (`7/7` CTest), and **6/6** bare-metal QEMU MCU ELFs.

### Fixed
- **Node 22 V8 Memory64 `memory.grow` Compatibility (`examples/12_wasm_browser_node/run_wasm_simd.mjs`)**: Added BigInt-to-Number fallback and minimal Memory64 feature probe so WASM32+WASM64 runs cleanly across Node 22, Node 25, and Bun 1.2.6.
- **MinGW GCC 14 `-O3 -Werror=array-bounds` (`src/formats/format_crypto.c`)**: Replaced offset-pointer buffer writes with explicitly bounded loops verified warning-free across GCC 13/14 and all cross-targets.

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
