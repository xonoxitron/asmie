<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/asmie-banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/asmie-banner-light.svg">
  <img alt="ASMIE: Bare-metal LLM inference on every chip on Earth" src="assets/asmie-banner-dark.svg" width="100%">
</picture>

<br/><br/>

[![CI](https://img.shields.io/github/actions/workflow/status/xonoxitron/asmie/ci.yml?branch=main&style=flat-square&label=CI&labelColor=18181B&color=27272A)](https://github.com/xonoxitron/asmie/actions/workflows/ci.yml)
[![Security](https://img.shields.io/github/actions/workflow/status/xonoxitron/asmie/security.yml?branch=main&style=flat-square&label=Security&labelColor=18181B&color=27272A)](https://github.com/xonoxitron/asmie/actions/workflows/security.yml)
[![Release](https://img.shields.io/badge/Release-v0.5.0-FF541F?style=flat-square&labelColor=18181B)](https://github.com/xonoxitron/asmie/releases/tag/v0.5.0)
[![Core](https://img.shields.io/badge/Core-Pure%20ASM%20%2B%20C99-FF541F?style=flat-square&labelColor=18181B)](docs/ARCHITECTURE.md)
[![Dependencies](https://img.shields.io/badge/Dependencies-Zero%20Freestanding-27272A?style=flat-square&labelColor=18181B)](docs/ARCHITECTURE.md)
[![Bare-Metal MCU](https://img.shields.io/badge/Nano--MCU-2.9KB%20Flash%20%C2%B7%201.5KB%20SRAM-FF541F?style=flat-square&labelColor=18181B)](mcu/README.md)
[![Formats](https://img.shields.io/badge/Formats-GGUF%20%C2%B7%20SafeTensors%20%C2%B7%20ONNX%20%C2%B7%20.asmie%20%C2%B7%20ASMN-27272A?style=flat-square&labelColor=18181B)](include/asmie/asmie_formats.h)
[![License: MIT](https://img.shields.io/badge/License-MIT-27272A?style=flat-square&labelColor=18181B)](LICENSE)

<p>
  <strong>Zero external dependencies.</strong> <strong>Zero <code>malloc()</code> on the inference hot path.</strong><br/>
  Pure hand-tuned assembly microkernels &amp; a freestanding ISO C99 runtime (<code>895 KB</code> <code>.so</code>, <code>1.78 ms</code> cold start) spanning <strong>2.9 KB Flash / 1.5 KB SRAM Nano-MCUs</strong> to <strong>671B+ Sparse MoE servers</strong> (<strong>2.69x OpenBLAS</strong>, <strong>728.2 GFLOP/s</strong> BitNet LUT, <strong>10.24x-12.8x</strong> Adaptive TurboQuant KV, <strong>0/192</strong> regressions vs <code>v0.4.1</code>).
</p>

<p>
  <a href="#pick-your-best-model-in-10-seconds"><strong>10-Second Model Picker</strong></a> ·
  <a href="#30-second-quickstart"><strong>Quickstart</strong></a> ·
  <a href="#whats-new-in-v050"><strong>v0.5.0</strong></a> ·
  <a href="#28-production-examples"><strong>28 Examples</strong></a> ·
  <a href="#asmie-nano-sub-3-kb-flash--sub-2-kb-sram-mcus--cellular-iot"><strong>Nano-MCU &amp; IoT</strong></a> ·
  <a href="#verified-benchmarks-roofline-proof--bare-metal-footprint"><strong>Benchmarks &amp; Roofline Proof</strong></a> ·
  <a href="#unified-8-pillar-xonoxitron-cybersecurity-suite"><strong>8-Pillar Suite</strong></a> ·
  <a href="https://github.com/xonoxitron/shearwall/blob/main/docs/DREAM_TEAM_PLAYBOOKS.md"><strong>Dream Team Playbooks</strong></a> ·
  <a href="llms.txt"><strong>llms.txt</strong></a> ·
  <a href="#documentation"><strong>Docs</strong></a>
</p>

</div>

---

## Why ASMIE?

Modern LLM inference stacks force an artificial choice: bloated multi-gigabyte C++/Python runtimes on servers, or stripped-down single-format toy engines on edge hardware.

**ASMIE (Assembly Inference Engine)** breaks that trade-off with a single, strictly freestanding ISO C99 ABI (`include/asmie/*.h`) backed by hand-written assembly microkernels across **6 CPU architectures and 13 ISA dispatch tiers**:

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/asmie-arch-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/asmie-arch-light.svg">
  <img alt="ASMIE Layered System Architecture" src="assets/asmie-arch-dark.svg" width="100%">
</picture>
</div>

- **Zero Dependencies, Zero Bloat**: Compiles in seconds with a plain C99 compiler (`gcc`, `clang`, `arm-none-eabi-gcc`, `aarch64-linux-gnu-gcc`, `arm-linux-gnueabihf-gcc`, or MSVC) into an **`895 KB` `libasmie.so` / `969 KB` `asmie-cli`** (`1.78 ms` cold start). Zero external libraries: even the ONNX protobuf decoder, SafeTensors JSON parser, GGUF v2/v3 loader, OCP `MXFP4` / Adaptive TurboQuant+QJL KV / Gated DeltaNet / `.asml` LoRA / Radix `ASPX` Prefix / Whisper Mel audio / SigLIP vision frontends, FIPS 180-4 SHA-256 / HMAC-SHA256 engine, O(1) 151K BPE/SentencePiece tokenizer, XGrammar bitset/GBNF engine, OpenAI + Ollama HTTP/SSE sidecar, stdio MCP server, model picker (`asmie-up`), and all 6 language SDKs (C99, C++17/20, Python, Node/Bun/Deno, Go, Rust) have **zero external dependencies**.
- **Deterministic Zero-`malloc` Execution**: Peak activation RAM, KV cache, constrained-decoding FSMs, embeddings, and LUT scratchpads are computed *before* execution starts via a formally verified **static-liveness interval-aliasing arena** (`asmie_liveness_plan()` / `asmie_liveness_verify()`).
- **One Engine, Seven Orders of Magnitude**: Executes a zero-float ternary Transformer in **2,896 B Flash `.text` and 1,528 B SRAM** (`ASMIE-NANO` on Cortex-M0+/M3/M4, ATmega328P, $0.10 CH32V003, nRF9160 cellular modems, ESP32-C3), runs full-float micro-LLMs in **19.3 KB Flash / 14.2 KB SRAM**, *and* streams **671B+ DeepSeek-V3 / Mixtral Sparse MoE** models over `mmap` + `madvise(WILLNEED/DONTNEED)` on multi-core AVX-512/SVE2 servers.
- **Universal Model Compatibility**: Native zero-copy support for **GGUF v2/v3**, **SafeTensors**, **ONNX (`.onnx`)**, **llama2.c (`.bin`)**, Flash-XIP pre-tiled **`.asmie` v1** (CRC32 + SHA-256), and ultra-compact **`ASMN` (`ASMIE-NANO`)** 2-bit ternary Flash blobs (`<3 KB`).

---

## Pick Your Best Model in 10 Seconds

Don't guess which model or quantization fits your chip. **`asmie-up`** (`scripts/asmie-up` / `scripts/asmie-up.ps1`, zero `pip` deps) probes your exact CPU ISA, RAM, and target tier against ASMIE's curated **18-model 2026 catalog** (`tools/model_catalog.json`, incl. Qwen3-Next, Gemma-3, Llama-4, DeepSeek-R1, BitNet 1.58b & `ASMIE-NANO`) and launches local inference or a drop-in OpenAI + Ollama API sidecar in one command:

```bash
# 1. Inspect your host silicon, ISA tier, RAM & ready toolchains
make doctor                     # or: ./scripts/asmie-up doctor

# 2. Get the exact best-fit model + quantization for your hardware & use case
make recommend                  # or: ./scripts/asmie-up recommend --use-case code
./scripts/asmie-up recommend --target nano-mcu --json
./scripts/asmie-up recommend --target cellular-iot-modem

# 3. Run zero-download demos immediately (micro-LLM or <2 KB SRAM Nano-MCU)
./scripts/asmie-up run demo-micro --prompt "Explain bare-metal AI:"
./scripts/asmie-up run nano-mcu

# 4. Pull, verify SHA-256 & convert any catalog or HuggingFace model
./scripts/asmie-up pull bitnet-b1.58-2b-4t --convert-asmie --sha256

# 5. Launch a drop-in OpenAI (/v1/*) + Ollama (/api/*) + Prometheus (/metrics) sidecar on :11434
make serve                      # or: ./scripts/asmie-up serve demo-micro --port 11434
```

PowerShell on Windows: `.\scripts\asmie-up.ps1 doctor`, `.\scripts\asmie-up.ps1 recommend`, `.\scripts\asmie-up.ps1 serve demo-micro`.

---

## What's New in v0.5.0

`v0.5.0` keeps **`ASMIE_0.1..0.4` (`114` symbols) and every public `v0.4` struct 100% ABI-frozen**, appends **43 new SOTA CPU acceleration APIs under `ASMIE_0.5`** (`include/asmie/asmie_accel.h`, **`161` declared `ASMIE_API` symbols** with automated 1:1 `include/asmie/*.h <-> pkg/libasmie.map <-> pkg/libasmie.def` parity, **11 strictly freestanding headers**), enforces an explicit **`0` hot-path `malloc`/`free` gate** via GNU `-Wl,--wrap=malloc`, and maintains **exact `+0 B` bare-metal Cortex-M Flash & SRAM delta** across all 6 QEMU ELFs:

- **Online Weight Repacking, M=5 Cliff Fix & Multi-ISA Tiled GEMMs (`include/asmie/asmie_accel.h`)**: Canonical interleaved SIMD weight layouts (`Q4_0_R4/R8`, `Q8_0_R8`, `Q4_K_R4/R8`, `--repack`), arbitrary-`M` tiled quantized GEMMs (`asmie_gemm_tiled_q4_k_q8_k`, `asmie_gemm_tiled_mxfp4_f32`, plus runtime tiled dispatch across `Q4_0`/`Q4_K`/`Q6_K`/`MXFP4`/`TQ1_58` lifting 6T `M=5` speculative GEMMs **`1.82x-2.70x`** to **`167.8-170.3 GF/s`** and 7B prefill **`1.87x-2.37x`**), `ASMIE_ISA_X86_AVX_VNNI` detection, true 512-bit ZMM AVX-512 VNNI/BF16 kernels (`98` `vpdpbusd` + `118` `vfmadd231ps`), physical-core threadpool pinning, and AArch64 KleidiAI-style `smmla`/`sdot` microkernels.
- **FlashAttention-2 GQA/Tree, Adaptive 2/3/4-Bit TurboQuant+QJL+H2O & Native Radix Prefix Cache**: Shared-KV GQA + speculative tree-mask `asmie_flash_attn_v2_f32` with SIMD quantized KV (**`12.59x`** on `Q4_0` KV `973.7 -> 77.4 us`, **`7.09x`** on `Q8_0` KV `510.4 -> 72.0 us`, **`6.08x`** on TurboQuant 3-bit KV `571.8 -> 94.0 us`), adaptive 2/3/4-bit TurboQuant+QJL (`~12.8x` KV RAM cut at 2-bit+QJL, **`4.41x-4.81x`** faster 3-bit dot, `--adaptive-kv`), thread-safe Token-ID `asmie_radix_cache_t` (**`7.49x`** cached TTFT), and PCLMULQDQ hardware CRC32 `ASPX` snapshots (**`52.3x-52.8x`** faster 16.5 MiB save/restore: `238.9 -> 4.57 ms` / `236.7 -> 4.48 ms`).
- **O(1) 151K BPE/SPM Tokenizer Index, XGrammar Bitset/JSON-Schema/GBNF & Frontier Samplers**: Static/hosted `asmie_tok_index_t` (**`77,599x`** faster 151K BPE 512B: `4,167.1 -> 0.054 ms`) + `asmie_detokenize_batch()` (**`10,688x`** faster: `142.15 -> 0.013 us/tok`), XGrammar bitset `asmie_grammar_cache_t` (`JSON`/`ENUM`/`JSON_SCHEMA`/`GBNF` + `ff_tokens`, **`339.0x`** faster 151K JSON mask: `18.07 -> 0.053 ms/tok`), and log-space **Top-NSigma**, **DRY**, **XTC**, **DynaTemp**, **Mirostat v2**, and **DoLa** samplers (**`39.7x`** faster 151K full sampler `3.70 -> 0.093 ms`, **`14.7x`** faster greedy `0.465 -> 0.032 ms`).
- **Lossless SAM / 16-Node Tree Speculation, Explicit Zero-Malloc Gate & Zero-Regression A/B Proof**: Batched tiled-GEMM `asmie_generate_speculative_tree()` (`--spec-tree`, **`1.19x`** lossless 100%-accept speedup), MLA absorption, single-quant MoE, `asmie-cli bench --json`, GNU `-Wl,--wrap=malloc` `tests/test_zero_malloc_hotpath.c` proving **`48/48` PASS (`0` decode-path allocs/frees)**, Win64 `XMM6..XMM15` callee-saved canary, and authoritative 5-run interleaved A/B proof (`bench/run_head_to_head.py --max-regression 5.0`) confirming **`0/192` regressions**, **`72` improved**, **`1.42x` geomean SIMD speedup**, and **exact `+0 B` Cortex-M delta across all 6 ELFs**.

<details>
<summary><strong>v0.4.1 Patch &amp; Security Hardening Highlights (Preserved)</strong></summary>

- **MCP `2025-06-18` & Cross-OS `--readonly-dir` Containment (`examples/13_mcp_stdio_server/mcp_server.c`)**: Enforces cross-platform canonical `realpath()`/`_fullpath()` root containment across all 4 file-accepting MCP tools even without Linux Landlock (blocking outside files, `..`, sibling-prefix, and symlink escapes with `-32602` plus JSON `\u0000` rejection), and upgrades protocol negotiation to **`2025-06-18`** (preserving `2024-11-05` backward compatibility).
- **Production Deployment, SONAME & Installer Parity (`deploy/`, `Makefile`, `CMakeLists.txt`)**: Fixed Kubernetes sidecar kubelet probe / Service binding (`--host 0.0.0.0` under `NetworkPolicy`), aligned Linux `SONAME` (`libasmie.so.0` + symlinks) between `Makefile` and `CMakeLists.txt`, installed `asmie_sidecar.py` + `asmie.py` to `$(PREFIX)/share/asmie/` with `PYTHONPATH=/usr/local/share/asmie` in `deploy/asmie-sidecar.service`, and bumped all 4 `deploy/*` manifests.
- **Sidecar, Downloader, CLI & Sandbox Hardening**: Added 30s Slowloris socket timeout, `Transfer-Encoding` / duplicate `Content-Length` smuggling rejection (`400`), and HTTP `500` error sanitization to `asmie_sidecar.py`; added `_HttpsOnlyRedirectHandler` to `tools/asmie_up.py`; hardened `--prefix-save`/`--receipt` in `src/cli/main.c` with `O_CREAT | O_EXCL | O_NOFOLLOW` (`0600`); expanded Linux `seccomp-bpf` denylist; and fixed `bindings/node/asmie.mjs` to honor `ASMIE_CLI_PATH || ASMIE_CLI`.
- **Automated Tagged Release Pipeline & Pinned Node-24 Supply Chain (`.github/workflows/release.yml`)**: Automated `v*` release workflow publishing Linux x86_64, Linux AArch64, macOS arm64 (`macos-15`), and Bare-Metal Cortex-M (6 ELFs) tarballs + `SHA256SUMS.txt` + SLSA `actions/attest-build-provenance`, with 100% 40-char Node-24 Action SHA pins and `scripts/check_version_parity.py`.

</details>

### v0.4.0 Frontier Platform Highlights (Preserved & Verified)

`v0.4.0` keeps `ASMIE_0.1`, `ASMIE_0.2`, and `ASMIE_0.3` 100% ABI-frozen (chained `ASMIE_0.4` in `pkg/libasmie.map` with **114 exported `ASMIE_API` symbols**, `0` leaks, **10 freestanding C99 headers**, and **`0 B` bare-metal MCU regression**) while delivering 2026 frontier model architectures, live physical roofline proofs against OpenBLAS & GCC AutoVec, and 100% offline edge multimodal frontends:

- **Reproducible Live Roofline & Head-to-Head Proof (`make bench-prove`, `benchmarks/bench_prove.py`)**: Calibrates real STREAM Triad DRAM bandwidth and Peak FP32 FMA compute directly on your CPU, then proves ASMIE head-to-head against GCC `-O3 -march=native -ffast-math` and NumPy 2.0.2 / OpenBLAS: **`1.61x` (1T) / `2.39x` (6T) faster than OpenBLAS** on FP32 GEMM (`64.19 / 198.42 GFLOP/s`, **`84.0%` 1T Peak FMA**), **`8.07x-10.07x` faster than GCC AutoVec** on BitNet `TQ1_58` (`331.03 GFLOP/s`, cool peak **`692.46 GFLOP/s`**), **`8.31x`** on OCP `MXFP4`, and **`5.50x`** on Qwen3-Next Gated DeltaNet, plus synthetic **LLM-3B & LLM-7B** E2E scaling (`3.27 MB` static arena).
- **ICLR 2026 TurboQuant 3-Bit FWHT KV Cache (`include/asmie/asmie_frontier.h`, `--kv-type turboquant`)**: Hand-written AVX2+FMA & AArch64 NEON orthonormal Fast Walsh-Hadamard Transform (`410 ns` at `d=128`, `490 ns` / `4.00x` at `d=256`) + 3-bit Lloyd-Max KV packing delivering **`10.24x` KV RAM compression** (`50 B` vs `512 B` at `d=128`; `400 KB` vs `4,096 KB` at `kv=8192`) with **`0.9816-0.9858`** score cosine on 6x outlier keys.
- **Qwen3-Next Gated DeltaNet (`O(1)` State), OCP `MXFP4` & Llama-4 / Gemma-3**: Hand-written AVX2 & AArch64 NEON Gated DeltaNet recurrent step (**`17.43 GF/s`** at `64x64` `16 KB` state, **`21.70 GF/s`** at `128x128` `64 KB` state), native OCP **`MXFP4`** (`17 B / 32 weights`, **`49.89 GF/s` 6T**, `convert_to_asmie.py --dtype mxfp4`), plus per-layer QK-Norm, NoPE (iRoPE), output gating, and sliding-window attention.
- **Zero-Malloc Hot-Swappable `.asml` LoRA, Radix Prefix `ASPX` Snapshots & Training-Free N-Gram Spec**: Sub-microsecond multi-tenant LoRA switching (**`0.339 us/swap`**, `--lora`, `--lora-sha256`, `0.000e+00` detached parity), CRC32-protected KV + recurrent state `ASPX` snapshots (`--prefix-save`/`--prefix-load`, **`3.87x` TTFT speedup**, `0.0e+00` bit-exact), and zero-extra-RAM `--spec-ngram` (`17/17` 100% accept).
- **100% Offline Edge Multimodal (`include/asmie/asmie_multimodal.h`)**: Zero-dependency freestanding **Whisper 80-bin Log-Mel PCM16 audio** frontend (`asmie_audio_mel_spectrogram_pcm16`), **SigLIP/ViT RGB888 patch embedder** (`asmie_vision_patch_embed`), cross-modal linear projector, and direct `asmie_eval_embedding()` injection (zero FFmpeg/OpenCV/librosa).
- **6 New Frontier Examples (28 Total), 18-Model 2026 Catalog & Full `0.4.0` Polyglot SDK Sync**: Examples `23`..`28` + Sidecar `--kv-type turboquant --lora`, 18-model `asmie-up` (`98/98` PASS), and all 6 zero-dep SDKs (C99, C++17/20, Python `0.4.0`, Node/Bun `13/13`, Go `-race` `5/5`, Rust `#![no_std]` `5/5`) verified across **18/18 gates (`7,893/7,893` checks)**.

<details>
<summary><strong>v0.3.0 Highlights (ASMIE-NANO &lt;3 KB Flash / &lt;2 KB SRAM, Model Bootstrapper, OpenAI/Ollama Sidecar &amp; 6 SDKs)</strong></summary>

- **ASMIE-NANO Sub-3 KB Flash / Sub-2 KB SRAM Zero-Float Engine (`include/asmie/asmie_nano.h`)**: Pure fixed-point `int8`/`int32` Transformer with 2-bit packed ternary `TQ2` (`arm_cm0plus_nano.S` `268 B` & `arm_cm4_nano.S` `296 B`) and `Q4` weights, Harvard `PROGMEM` XIP Flash support, live QEMU `-icount` verification across Cortex-M0+ (`2,956 B`), 8 KB SRAM Cortex-M3 (`2,896 B`), and Cortex-M4 (`2,952 B`, `1,528 B` SRAM, up to **825 tok/s @ 64 MHz**), plus board targets (`mcu/targets/`) for ATmega328P, $0.10 CH32V003, nRF9160, and ESP32-C3.
- **One-Command Model Bootstrapper (`asmie-up`), Embeddings & Production Stack (`deploy/`)**: Zero-pip `tools/asmie_up.py`, `asmie_ctx_get_embedding()` (`--embed`), `--nano-bench`, OpenAI + Ollama + Prometheus Sidecar (`deploy/` Docker/Compose/K8s/systemd), and zero-dep Node/Bun/Deno, Go (`-race`), and Rust (`#![no_std]`) SDKs.

</details>

<details>
<summary><strong>v0.2.0 Highlights (Hardware CFI, SHA-256 Receipts, Sandbox, Constrained JSON & MCP)</strong></summary>

- **Hardware Control-Flow Integrity**: Automatic x86-64 CET (`endbr64`, `IBT | SHSTK`) and AArch64 `BTI` (`bti c`), verified via `readelf -n`.
- **Fail-Closed Host ISA Validation**: `asmie_cpu_check_isa()` & `asmie_kernels_init_checked()` (`ASMIE_ERR_UNSUPPORTED`, never `SIGILL`) + `asmie-cli --host-features --json`.
- **Freestanding SHA-256 / HMAC-SHA256, Secret Zeroization & Linux Sandbox**: Model pinning (`--verify-sha256`), HMAC execution receipts (`--receipt`), symlink-safe atomic export, `asmie_ctx_zeroize()` (`--zeroize`), and `asmie_sandbox_lock()` (`--sandbox`: `NO_NEW_PRIVS` + `RLIMIT` + Landlock + `seccomp-bpf`).
- **Zero-Malloc Constrained Decoding, Profiler & Stdio MCP**: RFC 8259 JSON & ENUM FSMs (`--json-mode`), per-op cycle profiler (`--profile`), pure C99 stdio MCP server (`examples/13_mcp_stdio_server/`), and WASM64 Memory64 SIMD128.

</details>

---

## 30-Second Quickstart

### Linux & macOS (Apple Silicon & Intel): 1-Line Install or Live Demo

```bash
# 1-line zero-stress install (auto-detects OS/CPU/compiler, builds, self-tests & installs to ~/.local)
curl -fsSL https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.sh | bash
```

Or clone and run the 1-command live micro-LLM showcase:

```bash
git clone https://github.com/xonoxitron/asmie.git
cd asmie

# Build optimized native libasmie + asmie-cli & run a live micro-LLM showcase!
make demo
```

Install `asmie-cli`, `libasmie.a`, `libasmie.{so,dylib}`, headers, and `pkg-config` (`asmie.pc`) from a local checkout:

```bash
./scripts/install.sh

# Or via Make directly (respects PREFIX & DESTDIR)
make && make test && make install
```

Run any **GGUF**, **SafeTensors**, **ONNX**, **llama2.c**, or **`.asmie`** model immediately:

```bash
# Inspect detected host CPU ISA matrix & active assembly backend (human or strict JSON)
asmie-cli --host-features --json

# Run inference with 10.24x TurboQuant 3-bit KV cache, hot-swap LoRA, Radix Prefix & N-Gram spec
asmie-cli --model path/to/model.gguf \
          --prompt "Explain assembly microkernels in one sentence:" \
          --max-tokens 128 --temp 0.7 --top-p 0.9 \
          --kv-type turboquant --lora adapter.asml --spec-ngram --prefix-save sys.aspx

# Verify SHA-256, enforce JSON output, scrub RAM, lock Linux sandbox & emit HMAC receipt
asmie-cli --model path/to/model.asmie --verify-sha256 <64-hex> \
          --prompt "Return status JSON:" --max-tokens 64 --temp 0 \
          --json-mode --profile --zeroize --sandbox \
          --receipt receipt.json --receipt-key "$ASMIE_RECEIPT_KEY" --json

# Prove ASMIE's live hardware roofline vs OpenBLAS & GCC AutoVec on your own CPU
make bench-prove

# Extract L2-normalized embeddings or run the built-in <2 KB SRAM ASMIE-NANO benchmark
asmie-cli --model path/to/model.gguf --prompt "bare-metal assembly" --embed --json
asmie-cli --nano-bench --json

# Atomically export any loaded model into a 64B-aligned XIP-ready .asmie container with SHA-256
asmie-cli --model path/to/model.gguf --export-asmie model.asmie --export-sha256
```

### Drop-In OpenAI & Ollama Production Sidecar (Docker / Compose / Kubernetes / systemd)

```bash
# Run locally with zero pip packages (exposes /v1/chat/completions, /v1/embeddings, /api/chat, /metrics)
make serve

# Or launch via Docker Compose / hardened Kubernetes Pod sidecar / systemd
docker compose -f deploy/docker-compose.yml up --build
kubectl apply -f deploy/k8s-sidecar.yaml
```

### Windows (PowerShell: MinGW-w64 Win64 Assembly or MSVC)

```powershell
# 1-line zero-stress Windows install (auto-detects MinGW-w64 Win64 ASM, Clang, or MSVC)
irm https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.ps1 | iex
```

Or clone and build directly:

```powershell
git clone https://github.com/xonoxitron/asmie.git
cd asmie

# Auto-detects MinGW-w64 (enables hand-written Win64 AVX2/SSE2 assembly!) or MSVC/Clang
.\scripts\install.ps1

# Or build directly with CMake + Ninja
cmake -B build\win -G Ninja -DASMIE_BUILD_SHARED=ON -DASMIE_BUILD_EXAMPLES=ON
cmake --build build\win --parallel
ctest --test-dir build\win --output-on-failure
```

### Raspberry Pi / ARM64 / ARMv7 (Native & Cross-Compile)

```bash
# Native on Raspberry Pi 4/5, Apple Silicon, Graviton, or Android/Termux
make && make demo

# Cross-compile & live-test AArch64 (BTI + NEON + DotProd + I8MM + FP16 + SVE2) via QEMU
make PROFILE=aarch64 all shared
make PROFILE=aarch64 QEMU="qemu-aarch64-static -cpu max" test

# Cross-compile & live-test 32-bit ARMv7-A hard-float Linux (Raspberry Pi 2/3, BeagleBone)
make PROFILE=armv7 all shared
make PROFILE=armv7 QEMU=qemu-arm-static test
```

### ASMIE-NANO: Sub-3 KB Flash / Sub-2 KB SRAM MCUs & Cellular IoT

ASMIE now ships **two bare-metal MCU profiles** (6 live QEMU-verified ELFs, zero OS, zero `libc`, zero `malloc`):

- **ASMIE-NANO (`include/asmie/asmie_nano.h`, `make mcu-nano`)**: Pure fixed-point zero-float `TQ2` ternary engine fitting in **`2,896-2,956 B` `.text` (<3 KB Flash) and `1,528 B` static SRAM (<2 KB SRAM)**, with hand-written Thumb-1 (`268 B`, zero `muls`) & Thumb-2 DSP (`296 B`, `sxtb16`/`smlad`) kernels. Built for **8-bit AVR ATmega328P**, **$0.10 WCH CH32V003 RV32EC**, **Cortex-M0+/M3/M4**, **Nordic nRF9160 LTE-M/NB-IoT cellular modems**, **ESP32-C3**, and **AT-command OpenCPU edge modules** (`mcu/targets/` + `examples/15_cellular_iot_modem_at/`).
- **Full-Float MCU (`make mcu`)**: Full LLaMA/GQA `Q4_0` micro-LLM with `I8` StreamingLLM sink-ring KV cache in **`19.3 KB` (CM4F) / `21.0 KB` (CM4) / `24.4 KB` (CM0+) Flash and `14.2 KB` SRAM**.

```bash
# Build & live-verify all 3 ASMIE-NANO ELFs (<3 KB Flash, <2 KB SRAM) on real QEMU boards
# (microbit Cortex-M0, 8 KB SRAM lm3s811evb Cortex-M3, mps2-an386 Cortex-M4 with DWT cycles):
make mcu-nano && make -C mcu verify-nano-isa verify-nano-qemu run-nano-sim

# Build & live-verify all 3 Full-Float Cortex-M4F / M4 / M0+ ELFs (<24 KB Flash, <16 KB SRAM):
make mcu && make -C mcu verify-isa verify-qemu run-sim

# Export any GGUF/SafeTensors/ONNX/.asmie model directly to an ASMN blob & AVR/MCU PROGMEM header:
python3 tools/convert_to_asmie.py tiny.gguf --export-nano tiny_nano.asmn \
  --nano-fmt tq2 --emit-nano-header nano_model_flash.h
```

### Pure Freestanding ISO C99, ThreadSanitizer & WebAssembly (WASM32 + WASM64)

```bash
# Pure freestanding C99 build (zero libc, zero assembly, runs on any CPU architecture)
make PROFILE=portable lib

# Full sanitizer & static-analysis verification (ASan+UBSan+LSan, TSan, -fanalyzer, cppcheck, ELF CFI)
make PROFILE=sanitize test
setarch x86_64 -R make PROFILE=tsan test
make audit

# Live Node.js V8 verification of WASM32 + WASM64 (Memory64) SIMD128 microkernels:
node examples/12_wasm_browser_node/run_wasm_simd.mjs
```

### Zero-Dependency Polyglot SDKs (Python, C++, Node/Bun/Deno, Go & Rust)

All 6 language bindings (C99 + 5 polyglot SDKs, synced to `v0.5.0`) ship with **zero external package dependencies** (`0 pip`, `0 npm`, `0 go.sum`, `0 crates.io`):

- **Python 3 (`bindings/python/asmie.py`, `0.5.0`)**: Pure stdlib `ctypes` covering all **161 `ASMIE_0.1..0.5` APIs** (`AsmieModel`, `AsmieContext`, `AsmieTokIndex`, `AsmieGrammarCache`, `AsmieRadixCache`, `SamplerExt`, `AdaptiveKvConfig`, `SpecTreeConfig`, `AsmieLora`, TurboQuant 2/3/4-bit+QJL KV, OCP `MXFP4`, Gated DeltaNet, `ASPX` Prefix, Whisper Mel & SigLIP Vision, `embed()`, `AsmieGrammar`, `AsmieNanoModel`/`AsmieNanoContext`, SHA-256/HMAC, profiler, sandbox; 100% backward compatible with `v0.4.1` and `Boresight`).
- **C++17 / C++20 (`bindings/cpp/asmie.hpp`, `0.5.0`)**: Header-only move-only RAII (`Model`, `Context`, `TokIndex`, `GrammarCache`, `RadixCache`, `Lora`, adaptive TurboQuant/repacking/spec-tree/MXFP4/DeltaNet/Prefix/Multimodal, `get_embedding()`, `Grammar`, `NanoModel`/`NanoContext`).
- **Node.js / Bun / Deno (`bindings/node/`)**: Zero-npm ESM + TypeScript (`asmie.mjs`, `asmie.d.ts`) wrapping `asmie-cli --json` (`generate`, `stream`, `embed`, `nanoBench`, `bench`, `--repack`/`--adaptive-kv`/`--spec-tree`/DRY/XTC/Top-NSigma, TurboQuant/LoRA/Prefix) **plus** a direct WASM32/WASM64 SIMD128 kernel bridge.
- **Go (`bindings/go/`)**: Zero-dep `cgo` binding directly linking `libasmie` (`asmie.go` + `accel.go`: `TokIndex`, `GrammarCache`, `RadixCache`, `SamplerExt`, streaming callbacks, embeddings, JSON/enum grammar, `ASMIE-NANO`, `v0.4`/`v0.5` accel, race-free under `go test -race`).
- **Rust (`bindings/rust/`)**: Zero-crate safe RAII wrapper with `Drop` auto-zeroization, `v0.4`/`v0.5` `accel.rs` APIs, and **`#![no_std]`** support for `ffi` + `nano`.

```python
import sys
sys.path.insert(0, "bindings/python")
import asmie

print(asmie.cpu_info())  # Live CPUID/HWCAP ISA telemetry
ok, missing = asmie.check_isa(asmie.ISA_PORTABLE)

# 1. Full model: SHA-256 verification, embeddings & constrained streaming
with asmie.AsmieModel("model.gguf") as model:
    digest = model.sha256()
    budget = model.estimate_memory(kv_dtype="i8")
    print(f"SHA-256={digest[:16]}... RAM={budget.total_ram_bytes / 1024:.1f} KiB")

    with asmie.AsmieContext(
        model, threads=4, kv_dtype="i8", speculative="ngram",
        zeroize_on_free=True, profile=True
    ) as ctx:
        vec = ctx.embed("ASMIE bare-metal inference")  # L2-normalized embedding
        ctx.generate(
            "Hello ASMIE!",
            max_tokens=64,
            temperature=0.0,
            on_token=lambda _id, piece: print(piece, end="", flush=True),
        )
        print("\nProfile:", ctx.op_profile())

# 2. ASMIE-NANO: zero-float <2 KB SRAM / <3 KB Flash integer engine
with asmie.AsmieNanoModel.demo() as nm:
    with asmie.AsmieNanoContext(nm) as nctx:
        logits = nctx.forward(1)
        print("Nano next token:", asmie.nano_argmax(logits), f"(SRAM={nctx.sram_bytes} B)")
```

Or directly from the shell: `python3 bindings/python/asmie.py --info`

### C99 & C++17/C++20 Zero-Overhead Embedding

<details>
<summary><strong>C++17 / C++20 Header-Only RAII Wrapper (<code>bindings/cpp/asmie.hpp</code>)</strong></summary>

```cpp
#include <iostream>
#include "asmie.hpp"

int main() {
    auto model = asmie::Model::load_file("model.gguf");
    auto ctx   = asmie::Context::create(
        model,
        asmie::ContextParams()
            .n_threads(4)
            .kv_dtype(ASMIE_DTYPE_I8)
            .zeroize_on_free(true)
            .profile(true)
    );

    auto gram = asmie::Grammar::json();
    ctx.generate_text(
        "Bare-metal AI status JSON:",
        asmie::GenParams().max_new_tokens(64).temperature(0.0f).grammar(gram, model),
        [](int32_t, std::string_view piece) {
            std::cout << piece << std::flush;
            return true;
        }
    );
    ctx.zeroize();
}
```

Compile with:

```bash
g++ -std=c++20 -O3 -Iinclude -Ibindings/cpp app.cpp build/native/libasmie.a -lm -lpthread
```

</details>

<details>
<summary><strong>Freestanding ISO C99 API (<code>include/asmie/asmie.h</code> + <code>pkg-config</code>)</strong></summary>

```c
#include <stdio.h>
#include "asmie/asmie.h"

static int on_tok(int32_t id, const char *piece, size_t len, void *u) {
    (void)id; (void)u;
    fwrite(piece, 1, len, stdout);
    fflush(stdout);
    return 0;
}

int main(void) {
    asmie_model_t model = {0};
    asmie_load_options_t lopts = asmie_load_default_options();
    if (asmie_model_load_file(&model, "model.gguf", &lopts) != ASMIE_OK) return 1;

    asmie_ctx_t *ctx = NULL;
    asmie_ctx_params_t cp = asmie_ctx_default_params();
    cp.flags = ASMIE_CTX_FLAG_ZEROIZE_ON_FREE;
    asmie_ctx_create(&ctx, &model, &cp);

    asmie_gen_params_t gp = asmie_gen_default_params();
    gp.max_new_tokens = 64;
    gp.on_token = on_tok;
    asmie_generate_text(ctx, "Hello ASMIE", 11, &gp);

    asmie_ctx_destroy(ctx);
    asmie_model_free(&model);
    return 0;
}
```

Compile with `pkg-config` after `make install`:

```bash
cc -std=c99 -O3 app.c $(pkg-config --cflags --libs ~/.local/lib/pkgconfig/asmie.pc) -o app
```

</details>

---

## 28 Production Examples

ASMIE ships a **100% auto-testable**, zero-external-dependency suite of **28 mainstream & 2026 frontier production examples** spanning 2 KB SRAM microcontrollers, cellular IoT modems, industrial RTOS buses, Qwen3-Next Gated DeltaNet hybrids, TurboQuant 3-bit KV, hot-swap `.asml` LoRA serving, `ASPX` Radix Prefix caching, offline Whisper Mel audio + SigLIP vision edge inspectors, local hybrid RAG, multi-tenant confidentiality, edge-cloud hybrid speculation, and a drop-in OpenAI + Ollama sidecar. Build and live-test all 28 in one command:

```bash
make examples && make test-examples
```

| # | Mainstream Use Case | Path | Key ASMIE Capabilities |
| :-: | :--- | :--- | :--- |
| **01** | **Quickstart C99 Streaming** | [`examples/01_quickstart_c/quickstart.c`](examples/01_quickstart_c/quickstart.c) | 5-format auto-load, CPU ISA report, token streaming, TTFT & tok/s |
| **02** | **Multi-Turn Chat REPL** | [`examples/02_interactive_chat/chat_repl.c`](examples/02_interactive_chat/chat_repl.c) | Rolling KV reuse + StreamingLLM attention-sink infinite context (`--script` testable) |
| **03** | **Hardened OpenAI HTTP/1.1 + SSE Server** | [`examples/03_openai_http_server/http_server.c`](examples/03_openai_http_server/http_server.c) | Zero-dep `/v1/chat/completions` & `/v1/completions` SSE (`stream: true`), `response_format: json_object`, loopback default, constant-time Bearer auth, anti-Slowloris timeouts, anti-smuggling, per-IP rate limiting, `--sandbox` (`--selftest`) |
| **04** | **RAG Embeddings & Batch Prefill** | [`examples/04_batch_and_rag_embeddings/batch_rag.c`](examples/04_batch_and_rag_embeddings/batch_rag.c) | Assembly `kops.vec_dot_f32` cosine top-k retrieval + tiled `asmie_eval_batch()` prefill |
| **05** | **Speculative Decoding (All 3 Modes)** | [`examples/05_speculative_decoding/speculative_demo.c`](examples/05_speculative_decoding/speculative_demo.c) | Live N-Gram, LayerSkip & External Draft (`Q4_0` -> `F32`) bit-exact greedy parity & speedup |
| **06** | **Universal 5-Format & XIP Export** | [`examples/06_universal_format_pipeline/format_pipeline.c`](examples/06_universal_format_pipeline/format_pipeline.c) | Magic probing, cross-format parity, atomic 64B-aligned `.asmie` v1 export & CRC32 verification |
| **07** | **Zero-`malloc` Embedded / RTOS XIP** | [`examples/07_zero_malloc_embedded/zero_malloc_static.c`](examples/07_zero_malloc_embedded/zero_malloc_static.c) | Zero heap: `asmie_liveness_plan()`, `asmie_io_from_memory()`, `asmie_ctx_init_static()`, `I8` ring KV |
| **08** | **Out-of-Core Streaming (70B-671B+)** | [`examples/08_out_of_core_streaming/out_of_core_streaming.c`](examples/08_out_of_core_streaming/out_of_core_streaming.c) | `use_mmap=0, stream_layers=1` RAM-bounded layer streaming with `<1e-6` `mmap` parity |
| **09** | **Standalone Assembly Math Engine** | [`examples/09_custom_assembly_kernels/direct_kernels.c`](examples/09_custom_assembly_kernels/direct_kernels.c) | Direct `asmie_kops_t` dispatch (zero LLM): `TQ1_58` LUT, `Q4_K`, tiled GEMM, FlashAttention |
| **10** | **C++17/20 RAII Concurrent Pool** | [`examples/10_cpp_raii_concurrent/concurrent_workers.cpp`](examples/10_cpp_raii_concurrent/concurrent_workers.cpp) | Shared `asmie::Model` + multi-threaded `asmie::Context` workers (ASan & TSan race-free) |
| **11** | **Zero-Pip Python Agent Pipeline** | [`examples/11_python_agent_pipeline/`](examples/11_python_agent_pipeline/) | `quickstart.py`, `streaming_chat.py`, `batch_eval_and_export.py` over pure stdlib `ctypes` |
| **12** | **WASM32 + WASM64 SIMD128 (Node.js & Browser)** | [`examples/12_wasm_browser_node/`](examples/12_wasm_browser_node/) | Live Node.js V8 & Bun `wasm_simd128.wat` + `wasm64_simd128.wat` (Memory64) verifier + browser playground |
| **13** | **Zero-Dep Stdio MCP Server** | [`examples/13_mcp_stdio_server/mcp_server.c`](examples/13_mcp_stdio_server/mcp_server.c) | Pure C99 JSON-RPC 2.0 MCP server exposing 5 strict read-only tools (`asmie_info`, `asmie_host_features`, `asmie_estimate_memory`, `asmie_verify_model`, `asmie_generate`), schema rejection & `--sandbox` (`--selftest`) |
| **14** | **Structured JSON Agent & Profiler** | [`examples/14_structured_json_agent/structured_json.c`](examples/14_structured_json_agent/structured_json.c) | Zero-malloc `asmie_grammar_init_json()` & `asmie_grammar_init_enum()`, custom `asmie_logit_proc_cb`, `asmie_ctx_get_profile()`, `asmie_ctx_zeroize()`, and `asmie_io_sha256()` |
| **15** | **Cellular IoT Modem AT-Command Coprocessor** | [`examples/15_cellular_iot_modem_at/modem_at_llm.c`](examples/15_cellular_iot_modem_at/modem_at_llm.c) | NB-IoT / LTE-M / 5G RedCap / Satellite NTN Hayes `AT+ASMIE*` parser, PSM/eDRX deep-sleep state retention, `<2 KB` `asmie_nano` mode, 10 B CBOR-style alerts saving 99% RF airtime (`--selftest`) |
| **16** | **Sub-2 KB SRAM / Sub-3 KB Flash Nano-MCU Edge** | [`examples/16_nano_mcu_2kb_sram/nano_mcu_edge.c`](examples/16_nano_mcu_2kb_sram/nano_mcu_edge.c) | Hard 2,048 B SRAM & 3,072 B Flash cap, `TQ2`/`Q4` zero-float inference, 1-bit Flash SEU CRC32 tamper detection, LoRaWAN/BLE/Smart-Meter/CubeSat profiles (`--selftest`) |
| **17** | **Industrial RTOS (CAN-FD / BLE GATT / Modbus)** | [`examples/17_industrial_rtos_can_ble/rtos_edge_node.c`](examples/17_industrial_rtos_can_ble/rtos_edge_node.c) | Lock-free SPSC ISR ring -> static-arena `asmie_nano` task with WCET deadline checks -> wire-level CAN-FD, BLE GATT, and CRC-16 Modbus RTU emitters (`--selftest`) |
| **18** | **Multi-Turn Agentic ReAct Tool-Calling Loop** | [`examples/18_agentic_tool_calling/agent_tool_calling.c`](examples/18_agentic_tool_calling/agent_tool_calling.c) | `ASMIE_GRAMMAR_ENUM` + `ASMIE_GRAMMAR_JSON` constrained tool calls, strict schema tool registry, hash-chained SHA-256 + HMAC-SHA256 receipts, `--sandbox` (`--selftest`) |
| **19** | **Local Hybrid RAG (Int8 Embeddings + BM25 + RRF)** | [`examples/19_local_rag_hybrid_search/local_rag.c`](examples/19_local_rag_hybrid_search/local_rag.c) | Real `asmie_ctx_get_embedding()` Int8 vector search (3.7x RAM compression) + zero-malloc Okapi BM25 + Reciprocal Rank Fusion + cited generation (`--selftest`) |
| **20** | **Multi-Tenant Adapter Router & Zeroize Barrier** | [`examples/20_multi_tenant_router/multi_tenant_router.c`](examples/20_multi_tenant_router/multi_tenant_router.c) | Zero-copy shared immutable `asmie_model_t` across 4 domains (`code`/`legal`/`medical`/`iot`), `asmie_logit_proc_cb` steering & forensic-audited `asmie_ctx_zeroize()` barrier (`--selftest`) |
| **21** | **Edge-Cloud Hybrid Speculative Inference** | [`examples/21_edge_cloud_hybrid/edge_cloud_hybrid.c`](examples/21_edge_cloud_hybrid/edge_cloud_hybrid.c) | Local Shannon-entropy triage handling routine prompts `<1 ms` offline, escalating high-uncertainty queries with draft tokens + HMAC-SHA256 receipts for lossless verification (`--selftest`) |
| **22** | **OpenAI + Ollama + Prometheus Production Sidecar** | [`examples/22_ollama_openai_sidecar/asmie_sidecar.py`](examples/22_ollama_openai_sidecar/asmie_sidecar.py) | Zero-pip Python 3 stdlib server exposing `/v1/*` (chat SSE, JSON mode, tool envelopes, `/v1/embeddings`), `/api/*` (Ollama NDJSON), `/healthz`, `/readyz`, `/metrics`, `--kv-type turboquant` & `--lora` + `deploy/` (`--selftest` 16/16) |
| **23** | **Qwen3-Next 3:1 Gated DeltaNet & OCP MXFP4** | [`examples/23_gated_deltanet_hybrid/deltanet_hybrid.c`](examples/23_gated_deltanet_hybrid/deltanet_hybrid.c) | Live 3:1 Gated DeltaNet (`O(1)` state) + QK-Norm/NoPE/Output-Gate hybrid (`ASMIE_ARCH_QWEN3_NEXT`), OCP `MXFP4` GEMV & AVX2/NEON parity (`--selftest`) |
| **24** | **ICLR 2026 TurboQuant 3-Bit KV Cache** | [`examples/24_turboquant_kv_longctx/turboquant_kv.c`](examples/24_turboquant_kv_longctx/turboquant_kv.c) | Orthonormal FWHT audit, 3-bit Lloyd-Max packing (`10.24x` RAM cut at `d=128`) & live FP32 vs I8 vs TurboQuant cosine/speed comparison (`--selftest`) |
| **25** | **Hot-Swappable `.asml` LoRA Serving** | [`examples/25_hot_swap_lora_serving/lora_hotswap.c`](examples/25_hot_swap_lora_serving/lora_hotswap.c) | Zero-malloc `.asml` LoRA export/load, SHA-256 tamper rejection, `0.339 us/swap` across 3 tenants on 1 frozen base model & `0.000e+00` detached parity (`--selftest`) |
| **26** | **Radix Prefix Cache (`ASPX`) & N-Gram Spec** | [`examples/26_radix_prefix_cache_ngram/prefix_ngram_fast.c`](examples/26_radix_prefix_cache_ngram/prefix_ngram_fast.c) | Zero-malloc CRC32 `ASPX` KV + recurrent state snapshot/restore (`3.87x` TTFT speedup, `0.0e+00` drift) + lossless `asmie_generate_speculative_ngram()` (`--selftest`) |
| **27** | **Offline Voice / Whisper Mel Audio-to-LLM** | [`examples/27_offline_voice_whisper_edge/voice_mel_edge.c`](examples/27_offline_voice_whisper_edge/voice_mel_edge.c) | 100% offline 16 kHz PCM16 -> 80-bin Whisper Log-Mel spectrogram, linear projection, `asmie_eval_embedding()` & constrained JSON/ENUM voice intent (`--selftest`) |
| **28** | **Offline Edge Vision Inspector (SigLIP VLM)** | [`examples/28_edge_vision_siglip_vlm/vision_vlm_edge.c`](examples/28_edge_vision_siglip_vlm/vision_vlm_edge.c) | 100% offline RGB888 -> SigLIP/ViT patch embedding, linear projection, `asmie_eval_embedding()` & constrained JSON/ENUM industrial PCB verdict (`--selftest`) |

See [`examples/README.md`](examples/README.md) for exact build, `curl` SSE, Ollama, MCP stdio, Python, and CMake commands.

---

## Six arXiv-Backed Breakthroughs

Every optimization in ASMIE is derived mathematically in [`docs/RESEARCH.md`](docs/RESEARCH.md), designed down to exact SIMD register allocations in [`docs/ISA_MICROKERNELS.md`](docs/ISA_MICROKERNELS.md), and verified against an FP64 oracle in `tests/test_kernels.c`:

| # | ASMIE Breakthrough | Research Lineage | Kernel / Runtime Mechanism |
| :-: | :--- | :--- | :--- |
| **1** | **Dual-Path Register-LUT (`TQ1_58`) + Offset-Free Integer-Dot (`Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`)** | BitNet b1.58 (`2402.17764`), T-MAC (`2407.00088`), `bitnet.cpp` (`2410.16144`), CMSIS-NN (`1801.06601`), BLIS (`1511.06649`) | `gemv_tq1_58_lut` evaluates **128 ternary MACs in 14 AVX2 instructions** via 1-cycle `vpshufb`/`tbl`/`vrgather.vv`/`i8x16.swizzle` with **zero multiplications** and mathematically zero `int8`/`int16` overflow (`544 B` 16×128 tile). Standard GGUF `Q4_0`/`Q4_K`/`Q6_K` use unsigned-nibble `vpmaddubsw`/`vpdpbusd`/`sdot` with zero `vpsignb` overhead; Cortex-M4/M0+ use `smlad` DSP & zero-mul Thumb-1 LUT. |
| **2** | **Fused RMSNorm + On-the-Fly `Q8_0` Quantization** | RMSNorm (`1910.07467`), SmoothQuant (`2211.10438`) | `rmsnorm_quant_q8_0` normalizes and quantizes activations directly inside live SIMD registers without writing an intermediate `float[H]` buffer, cutting per-sub-layer activation memory traffic and SRAM footprint. |
| **3** | **Fused Dual-Projection Gate+Up SwiGLU** | SwiGLU (`2002.05202`), Cody-Waite Minimax `expf` | `fused_gate_up_swiglu_*` streams the quantized input vector (or LUT) from L1d **once** across both `W_gate` and `W_up` and evaluates vectorized degree-6 minimax `SiLU` in registers (AVX-512, AVX2, AArch64 NEON, RVV 1.0), eliminating separate `gate[d_ff]` and `up[d_ff]` buffers. |
| **4** | **Online-Tiled FlashAttention + Quantized Attention-Sink Ring KV Cache** | Online Softmax (`1805.02867`), FlashAttention-2 (`2307.08691`), StreamingLLM (`2309.17453`), KIVI/KVQuant (`2402.02750`), DeepSeek MLA (`2405.04434`) | `flash_attn_head_f32` executes exact attention in **`O(head_dim)` working SRAM** (zero `O(seq_len)` score array!), supports `F32`/`F16`/`I8`/`Q8_0`/`Q4_0` KV storage across x86-64 AVX2 and AArch64 NEON, Gemma-2 softcap, DeepSeek MLA (`head_dim != v_head_dim`), and pinned attention sinks + ring buffer for infinite bounded-memory generation. |
| **5** | **Static-Liveness Zero-`malloc` Arena + XIP Flash / `mmap` Streaming** | MCUNet (`2007.10319`, `2110.15352`), TFLite Micro (`2010.08678`), LLM in a flash (`2312.11514`) | `asmie_liveness_plan()` aliases non-overlapping tensor lifetimes (`q/k/v` <-> `ffn_hidden` <-> LUT), cutting activation SRAM by **40%-65%** while `asmie_liveness_verify()` proves zero overlap. Out-of-core `madvise(WILLNEED/DONTNEED)` streams only active Top-K experts on 671B+ MoE models. |
| **6** | **Lossless Hybrid N-Gram + LayerSkip + Draft Speculative Decoding** | Speculative Decoding (`2211.17192`), REST (`2311.08252`), LayerSkip (`2404.16710`) | Zero-extra-weight prompt-lookup N-gram suffix matching, early-exit LayerSkip drafting, and heterogeneous external draft models verified with exact rejection sampling and clean KV cache rollback: mathematically identical output distribution. |

---

## Universal Hardware & ISA Dispatch Matrix

ASMIE compiles multi-tier assembly microkernels into a **single portable binary** with hardware CFI and fail-closed runtime dispatch via `CPUID`/`XGETBV`, `getauxval(AT_HWCAP)`, `sysctlbyname`, or compile-time bare-metal profile flags:

| Architecture | Runtime / Build Dispatch Tiers | Key Microkernel Instructions & CFI | Target Hardware |
| :--- | :--- | :--- | :--- |
| **x86_64** *(Linux, macOS, Windows Win64)* | `AVX-512F/BW/VL/VNNI` -> `AVX2+FMA+F16C` -> `SSE2` | `vpshufb`, `vpdpbusd`, `vpmaddubsw`, `vfmadd231ps`, `vcvtph2ps`, ELF CET (`endbr64`, `IBT|SHSTK`) | Xeon, EPYC, Zen4+, Core Desktop/Laptop |
| **AArch64** *(Linux, Apple Silicon)* | `SVE2` -> `NEON+DotProd+I8MM+FP16` -> `NEON+DotProd` -> `NEON` | `tbl`, `saddw`/`saddw2`, `sdot`, `smmla`, `fmla`, ELF `BTI` (`bti c`) | Apple M1-M4, Graviton, Neoverse, Raspberry Pi 4/5 |
| **ARM32 & Cortex-M** *(ARMv7-A Linux & Bare-Metal `-nostdlib`)* | `ARMv7-A NEON` · `ARMv8.1-M MVE` · `Cortex-M4F/M4 DSP` · `Cortex-M0+ Thumb-1` | `vmladava.s8`, `vfma.f32`, `smlad`, `sxtb16`, 0-mul `ldrsb` LUT | Raspberry Pi 2/3, STM32F4/H7, nRF52/53, RP2040, Cortex-M0+/M4F/M7/M55 |
| **RISC-V** | `RV64GC + RVV 1.0` (VLA `vsetvli`) -> `RV64GC` / `RV32IM` | `vrgather.vv`, `vfmacc.vf`, `vwadd.wv`, RVV `Q4_0` & fused SwiGLU | SpacemiT, SiFive, Xuantie, ESP32-C3/C6 |
| **WebAssembly** | `WASM32` (bounded) & `WASM64` (Memory64) `SIMD128` | `i8x16.swizzle`, `i32x4.dot_i16x8_s`, `f32x4`, `Q4_0` SIMD128 | Browsers, Node.js V8, Wasmtime, Edge Workers |
| **Universal Fallback** | `ISO C99 Freestanding` (`-ffreestanding -fno-builtin`) | Bit-exact scalar reference oracle | Any C99 CPU on Earth |

---

## Universal Model Formats

ASMIE loads **6 model formats natively** (5 full-precision/quantized + `ASMN` Nano) with zero external libraries, auto-detected via `asmie_format_probe()`:

| Format | Extension | Zero-Copy `mmap` / XIP | Supported Architectures & Quantizations |
| :--- | :---: | :---: | :--- |
| **Native `.asmie` v1** | `.asmie` | Direct ROM/Flash XIP + `mmap` | Zero-JSON, CRC32 + optional trailing SHA-256 verified, pre-tiled `TQ1_58_TILE` (`544 B`) & embedded XIP vocab |
| **`ASMIE-NANO` (`ASMN`)** | `.asmn` / `.h` | Direct Harvard/Von Neumann XIP Flash | Zero-float 32 B header, 2-bit ternary `TQ2` (4 trits/byte) & `Q4`, optional CRC32 + `PROGMEM` header export (`<3 KB` Flash / `<2 KB` SRAM) |
| **GGUF v2 / v3** | `.gguf` | Zero-copy `mmap` | LLaMA 1/2/3, Mistral, Qwen2, Gemma, Phi-3, BitNet, DeepSeek MLA, Mixtral MoE (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, `TQ1_0`, `TQ2_0`) |
| **SafeTensors** | `.safetensors` | Zero-copy `mmap` | HuggingFace weights + companion `config.json` & `tokenizer.json`/`tokenizer.bin` (`F32`, `F16`, `BF16`, `I8`, `U8`) |
| **ONNX** | `.onnx` | Pure C99 wire decoder | Zero-dependency protobuf parser (`ModelProto` -> `GraphProto` -> `TensorProto` initializers + path-validated external data) |
| **llama2.c** | `.bin` | Zero-copy `mmap` | Classic v0 FP32 & v1/v2 `ak42` Q8_0 checkpoints + `tokenizer.bin` |

### Zero-Dependency Converter & MCU Flash Header Generator (`tools/`)

```bash
# Convert GGUF / SafeTensors / ONNX / llama2.c into pre-tiled 1.58-bit TQ1_58 or OCP MXFP4 .asmie with SHA-256
python3 tools/convert_to_asmie.py model.gguf -o model_tq158.asmie --dtype tq1_58 --sha256
python3 tools/convert_to_asmie.py model.gguf -o model_mxfp4.asmie --dtype mxfp4 --sha256

# Export a hot-swappable zero-malloc .asml LoRA adapter with SHA-256
python3 tools/convert_to_asmie.py lora.safetensors --export-lora adapter.asml --sha256

# Emit a 16-byte-aligned XIP Flash C header ready to #include in bare-metal Cortex-M firmware
python3 tools/convert_to_asmie.py tiny.gguf -o tiny_tq158.asmie --dtype tq1_58 --align 16 --emit-c-header micro_llm_flash.h

# Export an ASMN zero-float Nano blob + Harvard PROGMEM C header (<3 KB Flash / <2 KB SRAM)
python3 tools/convert_to_asmie.py tiny.gguf --export-nano tiny_nano.asmn --nano-fmt tq2 --emit-nano-header nano_model_flash.h
```

---

## Comparison

An honest, engineering-grounded comparison against leading open-source inference engines:

| Capability | **ASMIE (`v0.5.0`)** | `llama.cpp` | `ONNX Runtime` | `TFLite Micro` | `bitnet.cpp` | `llama2.c` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Core Language** | **Pure ASM + Freestanding C99** | C++17 / C | C++17 | C++17 | C++17 (fork) | Single-file C |
| **External Dependencies** | **Zero** | Low (CMake/stdlib) | Heavy (Protobuf, Eigen, etc.) | Low (FlatBuffers) | Moderate (Python codegen) | Zero (`libc`/`libm`) |
| **Host Binary Size / Cold Start** | **`895 KB` `.so` / `1.78 ms`** | ~4-15 MB+ / ~15-50 ms | ~30-150 MB+ / ~80-300 ms | Embedded lib | ~5-12 MB+ | ~50 KB (toy F32) |
| **Bare-Metal Sub-3 KB Nano-MCU (`<2 KB` SRAM) & Full MCU (`<24 KB`)** | **Yes (6 live QEMU ELFs verified)** | No | No | Yes (non-LLM focus) | No | Partial (no XIP/KV/quant) |
| **Native 1.58-bit `TQ1_58` LUT + OCP `MXFP4` (`17 B / 32w`)** | **Yes (`728.2 GF/s` LUT, `18.2x` MXFP4)** | Partial (TQ/MXFP4) | No | No | Ternary only | No |
| **2026 Frontier (TurboQuant 3-bit KV `10.2x`, Gated DeltaNet `O(1)`, `.asml` LoRA, `ASPX` Prefix, Audio Mel + SigLIP)** | **Yes (built-in, zero-dep)** | Partial (Q4 KV, LoRA) | Static graph only | No | No | No |
| **Universal 6-Format Native Loader** | **GGUF, SafeTensors, ONNX, llama2.c, `.asmie`, `ASMN`** | GGUF only | ONNX only | `.tflite` only | GGUF only | `.bin` only |
| **Hardware CFI (CET/BTI) + SHA-256 Receipts + Linux Sandbox** | **Yes (built-in)** | No | No | No | No | No |
| **Zero-Malloc JSON/ENUM Grammar + Stdio MCP + OpenAI/Ollama Sidecar** | **Yes (built-in)** | GBNF + HTTP | No | No | Inherited | No |
| **O(`head_dim`) FlashAttention + Sink-Ring / TurboQuant KV** | **Yes (built-in)** | Yes (FlashAttn + Q-KV) | Partial | No | Inherited | No |
| **Lossless Speculative Decoding (N-Gram + LayerSkip + Draft)** | **Yes (built-in)** | Draft / Prompt-lookup | No | No | No | No |
| **Multi-GPU / CUDA / Metal Backends** | CPU / Edge / MCU focus *(v0.5)* | **Yes (CUDA/Metal/Vulkan/SYCL)** | **Yes (CUDA/TRT/DML)** | NPU delegates | CPU focus | No |
| **Zero-Dep Polyglot SDKs (C99/C++/Python/Node/Go/Rust)** | **Yes (all 6 included)** | Third-party wrappers | Heavy wheels | C++ only | Python scripts | No |

> **When to choose ASMIE**: You want maximum CPU/edge/microcontroller efficiency (down to `2.9 KB` Flash / `1.5 KB` SRAM, `2.69x` OpenBLAS on FP32 GEMM, `728.2 GF/s` BitNet LUT, `10.24x-12.8x` Adaptive TurboQuant KV, `0.054 ms` 151K BPE), deterministic zero-`malloc` memory budgets (`-Wl,--wrap=malloc` proven), universal multi-format ingestion, 2026 frontier models (Qwen3-Next Gated DeltaNet, OCP `MXFP4`, offline Whisper Mel + SigLIP vision), drop-in OpenAI/Ollama/MCP serving, hardware CFI + SHA-256 verification + OS sandboxing, or zero-dep polyglot SDKs.
> **When to choose `llama.cpp` / vLLM**: You need CUDA/ROCm/Vulkan GPU multi-node serving today (ASMIE v0.5 focuses exclusively on bare-metal CPU, edge SoC, cellular IoT, WASM32/64, and MCU silicon).

---

## Verified Benchmarks, Roofline Proof & Bare-Metal Footprint

All numbers below are **100% real hardware measurements** on an **Intel Core i7-8850H** (6C/12T Coffee Lake @ 2.60 GHz, `AVX2 + FMA + F16C`, `gcc 13.3.0 -O3`, pinned physical cores `0-5` via `taskset -c 0-5`) and **`arm-none-eabi-gcc 13.2.1` (`-Os -nostdlib --gc-sections`)** with live QEMU execution. Full methodology, 95% bootstrap CIs (`seed=0x517CC1B727220A95`, 200 resamples), and complete tables live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`mcu/README.md`](mcu/README.md).

### Authoritative Interleaved A/B `v0.4.1 -> v0.5.0` Zero-Regression Proof (`bench/run_head_to_head.py`, 5-run median)

Executed live via `bench/run_head_to_head.py --v041-build-dir /tmp/asmie-v041-ref-build --v05-build-dir build/native --runs 5 --max-regression 5.0` (interleaved `A,B / B,A` on physical cores `0-5`): **PASS (`0 / 192` regressions, `0` hash mismatches, `72` improved `>=1.05x`, `1.42x` geomean SIMD speedup across all 192 matched workloads)**:

| `v0.5.0` Breakthrough Workload | Config / Shape | Thrds | `v0.4.1` Baseline | **`v0.5.0` Measured** | **Speedup** |
| :--- | :--- | :---: | ---: | ---: | ---: |
| **151K BPE Tokenizer (`asmie_tokenize_indexed`)** | `V=151,936`, `512 B` | 1T | `4,167.06 ms` | **`0.054 ms`** | **`77,599x`** |
| **151K Detokenizer (`asmie_detokenize_batch`)** | `V=151,936` | 1T | `142.153 us/tok` | **`0.013 us/tok`** | **`10,688x`** |
| **151K XGrammar JSON Bitset Mask** | `V=151,936`, JSON | 1T | `18.067 ms/tok` | **`0.053 ms/tok`** | **`339.0x`** |
| **16.5 MiB `ASPX` Prefix Save / Restore** | `32L x 8KVH x 128 x 256 I8` | 1T | `238.89` / `236.70 ms` | **`4.57`** / **`4.48 ms`** | **`52.3x` / `52.8x`** |
| **151K Log-Space Full Sampler / Greedy** | `V=151,936`, `k=40,p=0.9` | 1T | `3.701` / `0.465 ms` | **`0.093`** / **`0.032 ms`** | **`39.7x` / `14.7x`** |
| **FlashAttention-2 Quantized KV (`Q4_0` / `Q8_0` / `TQ3`)** | `hd=128, kv=2048` | 1T | `973.7` / `510.4` / `571.8 us` | **`77.4`** / **`72.0`** / **`94.0 us`** | **`12.6x` / `7.1x` / `6.1x`** |
| **Orthonormal FWHT (`d=64` / `d=128` / `d=256`)** | AVX2 in-register | 1T | `1.14` / `2.38` / `4.50 GF/s` | **`6.68`** / **`8.96`** / **`10.26 GF/s`** | **`5.85x` / `3.76x` / `2.28x`** |
| **TurboQuant 3-Bit Dot (`kv=2048` / `kv=8192`)** | `hd=128`, `vpermps` | 1T | `1.99` / `1.97 GF/s` | **`8.80`** / **`9.49 GF/s`** | **`4.41x` / `4.81x`** |
| **Qwen3-Next Gated DeltaNet (`d=64` / `d=128`)** | Constant `O(1)` state | 1T | `19.35` / `23.38 GF/s` | **`52.19`** / **`34.78 GF/s`** | **`2.70x` / `1.49x`** |
| **Speculative `M=5` GEMM (`Q4_0` / `Q8_0` / `F32`)** | `5 x 1024 x 1024` | 6T | `63.05` / `79.43` / `92.35 GF/s` | **`170.27`** / **`168.46`** / **`167.80 GF/s`** | **`2.70x` / `2.12x` / `1.82x`** |
| **New Quantized Prefill GEMMs (`Q4_K` / `Q6_K` / `MXFP4`)** | `64 x 1024 x 1024` | 6T | Unfused GEMV fallback | **`205.23`** / **`190.34`** / **`96.18 GF/s`** | **New v0.5 Tiled** |
| **LLM-7B Prefill (`Q4_K` / `TQ1_58` / `MXFP4`)** | `32L*`, 16-tok, `I8` KV | 6T | `7.00` / `17.48` / `4.80 tok/s` | **`16.55`** / **`34.45`** / **`8.97 tok/s`** | **`2.37x` / `1.97x` / `1.87x`** |
| **LLM-7B Decode (`Q4_0` / `MXFP4` / `Q4_K`)** | `32L*`, `I8` KV | 6T | `4.28` / `4.89` / `6.51 tok/s` | **`6.39`** / **`6.95`** / **`7.50 tok/s`** | **`1.49x` / `1.42x` / `1.15x`** |
| **Radix Prefix `ASPX` TTFT / Lossless Tree Spec** | `128+16` tok / 16-node | 1T | `3.78x` / `1.00x` | **`7.49x`** / **`1.19x`** (100% acc) | **`1.98x` / `1.19x`** |

### Live Physical Roofline & Head-to-Head Proof (`make bench-prove`, 5-run median, `v0.5.0`)

Calibrated live on the same machine (`STREAM Triad DRAM`: `16.83 GB/s` 1T / `22.49 GB/s` 6T; `Peak FP32 FMA`: `79.7 GFLOP/s` 1T / `413.3 GFLOP/s` 6T) head-to-head against live-compiled GCC `-O3 -march=native -ffast-math` and NumPy 2.0.2 / OpenBLAS:

| Kernel (`M=K=4096`, `GEMM 64x1024x1024`) | Thrds | **ASMIE v0.5.0 ASM** | GCC AutoVec | NumPy (OpenBLAS) | % Physical Roofline | **vs GCC AutoVec** | **vs OpenBLAS** |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`gemm_tiled_f32`** (6x16 FMA) | 1T | **`63.70 GFLOP/s`** | 10.24 GF/s | 46.05 GF/s | **79.9% Peak FMA** | **6.22x** | **1.38x** |
| **`gemm_tiled_f32`** (6x16 FMA) | 6T | **`212.50 GFLOP/s`** | 34.95 GF/s | 79.08 GF/s | **51.4% Peak FMA** | **6.08x** | **2.69x** |
| **`gemv_f32`** (FP32 DRAM-bound) | 6T | **`15.46 GFLOP/s`** | 11.13 GF/s | 13.65 GF/s | **137.5% STREAM** | **1.39x** | **1.13x** |
| **`gemv_tq1_58_lut`** (T-MAC 2.125 bpw) | 1T | **`127.26 GFLOP/s`** | 13.70 GF/s | n/a | **100.8% STREAM** | **9.29x** | n/a |
| **`gemv_tq1_58_lut`** (T-MAC 2.125 bpw) | 6T | **`728.23 GFLOP/s`** | 27.74 GF/s | n/a | **431.7% STREAM** | **26.25x** | n/a |
| **`gemv_q4_0_q8_0`** (4.50 bpw) | 6T | **`151.41 GFLOP/s`** | 8.18 GF/s | n/a | **189.7% STREAM** | **18.51x** | n/a |
| **`gemv_q4_k_q8_k`** / **`q6_k_q8_k`** | 6T | **`128.88`** / **`96.59 GFLOP/s`** | n/a | n/a | **161.5% / 176.4% STREAM** | 20.5x / 24.2x vs C99 | n/a |
| **`gemv_mxfp4_f32`** (OCP 4.25 bpw) | 1T / 6T | **`26.12`** / **`101.01 GFLOP/s`** | 1.94 / 5.55 | n/a | **119.5% STREAM** | **13.47x / 18.20x** | n/a |
| **`deltanet_step_f32_d64`** (DeltaNet) | 1T | **`52.95 GFLOP/s`** *(d128: **34.78**)* | 3.29 GF/s | n/a | Constant `O(1)` 16 KB | **16.10x** | n/a |
| **`fwht_f32_d128`** (TurboQuant FWHT) | 1T | **`8.08 GFLOP/s`** *(d256: **10.26**)* | 1.50 GF/s | n/a | `1.30 GF` C99 | **5.39x** | n/a |

### `v0.5.0` End-to-End LLM Scaling (Micro-LLM through LLM-7B, `I8` KV, Pinned 6C Interleaved Median)

| Model Scale | Weight Formats | 1T AVX2 (tok/s) | **6T AVX2 Decode (tok/s)** | **6T AVX2 16-Tok Prefill (tok/s)** | Deterministic Arena |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Micro-LLM (`L=4, H=128`)** | `tq1_58_tile` / `q4_0` | `34,667` / `14,852` | n/a (1T) | `42,528` / `25,103` (1T) | `164-166 KB` |
| **Small-15M (`L=6, H=256`)** | `tq1_58_tile` / `q4_0` | `7,858` / `2,444` | **`14,432`** / **`6,972`** | **`20,484`** / **`13,748`** | `434-439 KB` |
| **Medium-110M\* (`12L, H=768`)** | `tq1_58_tile` / `q4_k` / `q4_0` | `477.4` / `135.8` / `142.6` | **`1,533.1`** / **`491.8`** / **`486.9`** | **`2,164.0`** / **`940.5`** / **`1,084.0`** | `1.12-1.13 MB` |
| **LLM-1B\* (`22L, H=2048`)** | `tq1_58_tile` / `q4_k` / `mxfp4` | `38.5` / `13.3` / `9.8` | **`91.2`** / **`40.6`** / **`34.6`** | **`200.2`** / **`92.5`** / **`52.0`** | `1.99-2.03 MB` |
| **LLM-3B\* (`28L, H=3072`)** | `tq1_58_tile` / `q4_k` / `mxfp4` | `13.5` / `5.0` / `3.7` | **`32.8`** / **`12.2`** / **`11.2`** | **`67.0`** / **`32.3`** / **`16.6`** | `2.64-2.70 MB` |
| **LLM-7B\* (`32L, H=4096`)** | `tq1_58_tile` / `q4_k` / `mxfp4` | `6.6` / `2.6` / `2.0` | **`16.7`** / **`7.5`** / **`7.0`** | **`34.4`** / **`16.5`** / **`9.0`** | `3.27-3.34 MB` |

*\* Layer-bench timed on representative layers with real weights and scaled linearly to full depth (`docs/BENCHMARKS.md`). Host binaries: `libasmie.so.0.5.0` `895 KB`, `asmie-cli` `969 KB`, cold start `1.78 ms` median (`1.72 ms` min).*

### Bare-Metal ARM Cortex-M Verified Footprint (Exact `+0 B` `v0.5.0` Delta Lock, Live QEMU)

Zero OS, zero `libc`, zero `libgcc` (Nano), zero `malloc`/`free` symbols across **6 live QEMU-verified ELFs**: 3 **ASMIE-NANO** zero-float ELFs (`<3 KB` `.text`, `<2 KB` SRAM, bit-exact `hash=0x3031887E` across `microbit`, 8 KB SRAM `lm3s811evb`, `mps2-an386`, and host sim) and 3 **Full-Float** ELFs (`<24 KB` `.text`, `<16 KB` SRAM, bit-exact `hash=0x055A04D5`):

| Target MCU ELF | Active ASM Backend | Engine `.text` (Flash) | XIP Model Flash | Static SRAM (`.data+.bss`) | QEMU Cycles / Speed (@ 64 MHz) | Gate |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`asmie_nano_cm3_8k.elf`** (8 KB `lm3s811evb` M3) | `nano-cm3-thumb1-tq2` | **2,896 B** (`2.83 KB`) | `2,416 B` | **1,528 B** (`1.49 KB`) | `84,745 cyc/tok` (**755 tok/s**) | **PASS** (`<3 KB` / `<2 KB`) |
| **`asmie_nano_cm4.elf`** (`mps2-an386` M4 DSP) | `nano-cm4-dsp-tq2` | **2,952 B** (`2.88 KB`) | `2,416 B` | **1,528 B** (`1.49 KB`) | `77,562 cyc/tok` (**825 tok/s**) | **PASS** (`<3 KB` / `<2 KB`) |
| **`asmie_nano_cm0plus.elf`** (`microbit` M0+) | `nano-cm0plus-thumb1-tq2` | **2,956 B** (`2.89 KB`) | `2,416 B` | **1,528 B** (`1.49 KB`) | `98,039 cyc/tok` (**652 tok/s**) | **PASS** (`<3 KB` / `<2 KB`) |
| **`asmie_cm4f.elf`** (Cortex-M4F Hard-Float) | `arm-cortex-m4f-dsp` | **19,304 B** (`18.85 KB`) | `42,480 B` | **14,576 B** (`14.23 KB`) | `1,223,570 cyc` (3.73x FPU) | **PASS** (`<24 KB` / `<16 KB`) |
| **`asmie_cm4.elf`** (Cortex-M4 Thumb-2+DSP) | `arm-cortex-m4-dsp` | **21,032 B** (`20.54 KB`) | `42,480 B` | **14,576 B** (`14.23 KB`) | `4,563,970 cyc` (soft-float) | **PASS** (`<24 KB` / `<16 KB`) |
| **`asmie_cm0plus.elf`** (Cortex-M0+ Thumb-1) | `arm-cortex-m0plus-thumb1` | **24,388 B** (`23.82 KB`) | `42,480 B` | **14,576 B** (`14.23 KB`) | `hash=0x055A04D5` bit-exact | **PASS** (`<24 KB` / `<16 KB`) |

### 20-Gate `v0.5.0` Production Verification & Security Audit Summary

- **Sanitizers, Explicit Zero-Malloc Gate & Valgrind Memcheck**: **8,301 / 8,301** checks across all **10 C test suites** (`test_kernels` 4,216 + `test_isa_parity` 1,174 + `test_frontier` 923 + `test_fuzz_security` 579 + `test_runtime` 562 + `test_v5_accel` 350 + `test_formats` 201 + `test_diff_fuzz` 127 + `test_nano` 121 + `test_zero_malloc_hotpath` 48) pass under `native`, GNU `-DASMIE_WRAP_MALLOC -Wl,--wrap=malloc/calloc/realloc/free` (**48/48 PASS, exact `0` hot-path allocs/frees**), ASan+UBSan+LSan (**0 errors, 0 leaks**), ThreadSanitizer (**0 data races**), and **Valgrind Memcheck** (**0 memory errors, 0 bytes leaked**).
- **Hardware CFI, Static Analysis & Binary Hardening (`make audit`)**: **9/9** `check-headers` (**11** freestanding headers), **0 warnings/errors** under GCC `-fanalyzer`, `cppcheck`, and `shellcheck`; **x86-64 CET (`IBT, SHSTK`)** on `libasmie.so` & `asmie-cli`, **AArch64 `BTI`** (45/45 PIC objects), **FULL RELRO (`GNU_RELRO` + `BIND_NOW`), `GNU_STACK RW` (NX), PIE (`DYN`), 0 `TEXTREL`, 161 1:1 declared `ASMIE_API <-> libasmie.map <-> libasmie.def`, and 157 live x86-64 `T asmie_*` chained across `ASMIE_0.1..0.5` (0 leaks, 114/114 frozen `v0.4.1` Boresight drop-in compatible)**.
- **Multi-Architecture Live Emulation**: Live QEMU **x86-64** (`Haswell` AVX2 + `qemu64` SSE2 + `objdump` ZMM `98` `vpdpbusd` / `118` `vfmadd231ps`), live QEMU **AArch64** **6,543 / 6,543** (`-cpu max` SVE2 + `cortex-a53` NEON + `neoverse-n1` DotProd + `max,sve=off` I8MM), live QEMU **ARMv7-A** **5,574 / 5,574**, pure freestanding `PROFILE=portable` (`499` internal symbols, `0` external libc/libm imports), **6/6 live QEMU Cortex-M ELFs** (`3` Nano + `3` Full-Float, exact **`+0 B` delta**), and **Node.js v25 + Bun 1.2.6 WASM32+WASM64 SIMD128**.
- **Interleaved A/B Zero-Regression Proof, 28/28 Examples, 6 Polyglot SDKs & E2E DX**: `bench/run_head_to_head.py --max-regression 5.0` (**PASS, `0/192` regressions, `72` improved, `1.42x` geomean SIMD speedup**), `make bench-prove` (**2.69x OpenBLAS, 728.2 GF/s BitNet LUT**), `make test-examples` (**28/28 PASS**), `tests/test_e2e_dx.sh` (**10/10 gates PASS**), **6 zero-dep language SDKs** (C99, C++17/20, Python `0.5.0`, Node/Bun `15/15`, Go `-race` `6/6`, Rust `#![no_std]`+`std` `clippy -D warnings` `6/6`), and out-of-tree CMake+Ninja+CTest (**173/173 targets, 10/10 CTest PASS**). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for the complete 20-gate matrix.

Reproduce every measurement on your own machine:

```bash
python3 bench/run_head_to_head.py --v05-build-dir build/native --baseline-json baseline.json --max-regression 5.0
make bench-prove            # Live STREAM/FMA roofline + head-to-head proof vs OpenBLAS & GCC AutoVec
make bench                  # Microkernel, frontier, v0.5 accel & LLM-7B GFLOP/s + bootstrap 95% CI (--json / --baseline)
asmie-cli bench --json      # Quick built-in CLI benchmark JSON
make mcu && make mcu-nano   # All 6 bare-metal Cortex-M ELFs (Full + <3 KB Nano, exact <= v0.4.1 byte locks)
make PROFILE=sanitize test  # Full ASan + UBSan + LSan audit across all 10 C suites (incl. test_v5_accel & zero-malloc)
make audit                  # 9-target header ABI (11 headers), GCC -fanalyzer, cppcheck, shellcheck & ELF CET/BTI
```

---

## CLI Reference (`asmie-cli`)

Exit codes: `0` = success, `1` = runtime / integrity / unsupported-ISA error (fail-closed, never `SIGILL`), `2` = CLI usage / argument error.

| Flag | Description | Default |
| :--- | :--- | :--- |
| `-m, --model <path>` | Model path (auto-detects `.asmie`, `.gguf`, `.safetensors`, `.onnx`, `.bin`) | *(required unless `--info` / `--host-features`)* |
| `-p, --prompt <text>` | Input prompt text | `""` |
| `-n, --max-tokens <N>` | Maximum new tokens to generate (`<= 65536`) | `64` |
| `--temp <f>` | Sampling temperature (`0.0` = deterministic greedy argmax) | `0.7` |
| `--top-k <N>`, `--top-p <f>`, `--min-p <f>` | Top-K, nucleus Top-P, and Min-P filtering thresholds | `40`, `0.9`, `0.05` |
| `--repeat-penalty <f>`, `--seed <u64>` | Repetition penalty & deterministic `xorshift64*` PRNG seed | `1.1`, `42` |
| `-t, --threads <N>` | Worker thread count (`0` = auto-detect logical cores, `<= 256`) | `0` |
| `--isa <tier>` | Fail-closed kernel tier: `auto`, `portable`, `sse2`, `avx2`, `avx512`, `neon`, `i8mm`, `sve2`, `armv7`, `rvv`, `wasm` | `auto` |
| `--kv-type <type>` | KV cache format: `f32`, `f16`, `i8`, `q8_0`, `q4_0`, `turboquant` (alias: `--kv-dtype`) | `f32` |
| `--sink-len <N>`, `--ring-cap <N>` | StreamingLLM attention-sink count & total KV cache capacity | `0` (linear), model max |
| `--lora <path>`, `--lora-sha256 <hex>` | Attach zero-malloc runtime `.asml` LoRA adapter (optional 64-hex SHA-256 verification) | *(off)* |
| `--prefix-save <path>`, `--prefix-load <path>` | Save or restore CRC32-protected Radix Prefix `ASPX` KV + recurrent state snapshot | *(off)* |
| `--spec-ngram`, `--speculative <mode>` | Training-free N-Gram speculation or `off`, `ngram`, `layerskip`, `draft` | `off` |
| `--draft-model <path>` | External draft model path (for `--speculative draft`) | *(off)* |
| `--draft-k <N>`, `--draft-layer <N>` | Speculative draft length & LayerSkip early-exit layer | `4`, `auto` |
| `--json` | Emit strict machine-readable JSON for `--info`, `--host-features`, generation, export, or `--profile` | *(off)* |
| `--json-mode` | Enforce valid RFC 8259 JSON output via zero-malloc `asmie_grammar_t` FSM | *(off)* |
| `--verify-sha256 <64-hex>` | Verify model SHA-256 digest (constant-time) before loading; fail closed on mismatch | *(off)* |
| `--receipt <path>`, `--receipt-key <secret>` | Write canonical `asmie-receipt-v1` JSON receipt (optional HMAC-SHA256 via flag or `ASMIE_RECEIPT_KEY`) | *(off)* |
| `--profile`, `--zeroize`, `--sandbox` | Collect per-op cycle/ns profile, scrub sensitive RAM on exit, or lock Linux seccomp+Landlock sandbox | *(off)* |
| `--embed`, `--nano-bench` | Emit L2-normalized prompt embedding (`--json` supported) or run built-in `<2 KB` SRAM `ASMIE-NANO` benchmark | *(off)* |
| `--export-asmie <out.asmie>`, `--export-sha256` | Atomically pack loaded model into XIP-ready `.asmie` v1 (with optional trailing SHA-256) | *(off)* |
| `--no-mmap`, `--stream`, `--no-fused` | Disable `mmap`, enable out-of-core layer streaming, or disable fused ops | *(off)* |
| `--config <json>`, `--tokenizer <path>` | Optional companion `config.json` / `tokenizer.{json,bin}` | *(auto-discovered)* |
| `--repack`, `--adaptive-kv`, `--spec-tree` | Enable `v0.5.0` online SIMD weight repacking, adaptive 2/3/4-bit TurboQuant+QJL KV, or lossless SAM/16-node tree speculation | *(off)* |
| `--dry-mult <f>`, `--xtc-prob <f>`, `--top-nsigma <f>` | `v0.5.0` DRY repetition multiplier, XTC probability, and Top-NSigma cutoff | `0.0` (off) |
| `bench --json` *(subcommand)* | Run built-in CLI micro-benchmark and emit machine-readable JSON | - |
| `--host-features`, `--info`, `-v/--version`, `-h/--help` | Print host CPU ISA feature matrix, model RAM budget, version, or usage | - |

---

## Repository Map

```text
asmie/
├── include/asmie/          # 11 strictly acyclic, freestanding ISO C99 public headers (incl. asmie_accel, asmie_nano, asmie_frontier, asmie_multimodal)
├── src/
│   ├── accel/              # v0.5.0 SOTA CPU accel (repacking, FA-2 GQA/tree/H2O, adaptive TQ+QJL, Radix cache, 151K TokIndex, XGrammar bitset, DRY/XTC/DoLa)
│   ├── kernels/
│   │   ├── common/         # Unified ELF/Mach-O/PE-COFF + CET/BTI asm_macros.inc & fail-closed dispatcher
│   │   ├── portable/       # Zero-libc ISO C99 reference & numerical oracle (every kops slot)
│   │   ├── x86_64/         # SSE2, AVX2+FMA+F16C, AVX-VNNI, AVX-512F/BW/VL/VNNI/BF16, frontier & v5 accel .S (CET)
│   │   ├── aarch64/        # NEON, FP16, DotProd (sdot), I8MM (smmla), SVE2, frontier & v5 accel .S (BTI)
│   │   ├── arm_mcu/        # ARMv7-A NEON, Cortex-M4/M4F/M7 DSP, M0+ Thumb-1 & Nano Thumb-1/2 (268 B / 296 B)
│   │   ├── riscv/          # RV64GC + RVV 1.0 vector-length-agnostic assembly
│   │   └── wasm/           # WebAssembly WASM32 & WASM64 (Memory64) SIMD128 (.wat + C bridge)
│   ├── frontier/           # TurboQuant 3-bit FWHT KV, OCP MXFP4, Gated DeltaNet, .asml LoRA, ASPX Prefix & N-Gram spec
│   ├── multimodal/         # 100% offline Whisper 80-bin Log-Mel audio, SigLIP/ViT patch embed & cross-modal projector
│   ├── nano/               # ASMIE-NANO pure fixed-point zero-float engine (<3 KB Flash / <2 KB SRAM)
│   ├── platform/           # CPU probe, XIP/mmap IO, threadpool, secure_zero/ct_memeq, Linux sandbox
│   ├── core/               # Static-liveness arena, sink-ring + TurboQuant KV, tokenizer, sampler, zero-malloc grammar
│   ├── formats/            # Zero-dep loaders (.asmie/GGUF/SafeTensors/ONNX/llama2.c incl. MXFP4) & SHA-256/HMAC
│   ├── runtime/            # Universal forward graph (DeltaNet/iRoPE/QK-Norm, MLA, MoE, eval_embedding), L2 embeddings, profiler & tree/N-gram speculation
│   └── cli/                # Agent-native asmie-cli (bench --json, --repack, --adaptive-kv, --spec-tree, --kv-type turboquant, --lora, --prefix-*, --embed, --nano-bench)
├── bench/                  # Reproducible interleaved A/B head-to-head harness (run_head_to_head.py, compare_json.py, --max-regression 5.0 gate)
├── mcu/                    # 6 live QEMU Cortex-M ELFs (3 Nano + 3 Full) & 4 board targets (AVR/CH32V003/nRF9160/ESP32)
├── examples/               # 28 auto-testable production examples (DeltaNet, TurboQuant, LoRA, Prefix, Voice/Vision, Sidecar, MCP, RAG, IoT)
├── deploy/                 # Production Dockerfile, docker-compose.yml, hardened Kubernetes Pod sidecar & systemd unit
├── bindings/
│   ├── python/asmie.py     # Zero-pip Python 3 stdlib ctypes binding (v0.5.0, all 161 ASMIE_0.1..0.5 APIs)
│   ├── cpp/asmie.hpp       # Header-only C++17/C++20 RAII binding (v0.5.0, accel + frontier + multimodal + Nano)
│   ├── node/               # Zero-npm Node.js / Bun / Deno ESM + TypeScript SDK (v0.5.0, bench()) + WASM32/WASM64 bridge
│   ├── go/                 # Zero-dep race-free Go cgo binding (v0.5.0: full + Nano + frontier + accel.go)
│   └── rust/               # Zero-crate Rust RAII binding (v0.5.0: #![no_std] nano + std auto-zeroize Drop + accel.rs)
├── pkg/                    # pkg-config manifest (asmie.pc.in), ELF version script (libasmie.map) & Win64 DLL exports (libasmie.def), 161 symbols 1:1
├── tools/ & scripts/       # model_catalog.json (18 models), asmie_up.py, scripts/asmie-up{,.ps1}, check_version_parity.py, convert_to_asmie.py, installers
├── tests/ & benchmarks/    # 10 C suites (incl. test_v5_accel & --wrap=malloc test_zero_malloc_hotpath), 10-gate E2E DX, bench_asmie & bench_prove.py
├── assets/                 # Swiss Architectural Silicon dark/light SVGs & lossless studio PNGs
├── docs/                   # Architecture, arXiv Research (2015-2026), ISA Spec, Benchmarks, Porting & Brand
└── llms.txt, AGENTS.md, skills/asmie/SKILL.md  # Agent-native discovery & operational manifests
```

---

## Unified 8-Pillar `xonoxitron` Cybersecurity Suite

**`⚡ ASMIE`** is **Pillar 0A (Bare-Metal Local AI Substrate)** of Matteo Pisani's (`@xonoxitron`) **Unified 8-Pillar Cybersecurity Suite**. All eight repositories run **100% standalone on Day 1** (offline-capable, zero mandatory SaaS, air-gap ready) with strict cryptographic trust-boundary separation: `ASMIE`, `BORESIGHT`, and `METAMORPH` operate strictly **outside** the deterministic zero-LLM Rust security TCB (`IRONFORGE`, `CAISSON`, `CAPLOCK`, `BULKHEAD`, `SHEARWALL`).

| Pillar | Repository | Emoji | Tag / Release | Role |
| :---: | :--- | :---: | :---: | :--- |
| `0A` | [**`ASMIE`**](https://github.com/xonoxitron/asmie) *(this repository)* | `⚡` | `v0.5.0` | Bare-metal Assembly/C99 LLM inference engine (2.9 KB MCU to 671B MoE, `2.69x` OpenBLAS, `ASMIE_0.5` accel, explicit `0`-malloc gate) |
| `0B` | [`BORESIGHT`](https://github.com/xonoxitron/boresight) | `🎯` | `v0.7.0` | Offline threat intelligence, int8 vector search & SARIF/SBOM/OCSF enricher powered natively by `ASMIE` |
| `0C` | [`METAMORPH`](https://github.com/xonoxitron/metamorph) | `💀` | `v3.4.0` | Autonomous zero-day research & PoV factory consuming air-gapped local `ASMIE` (`:11434`) & `BORESIGHT` prior-art |
| `1` | [`IRONFORGE`](https://github.com/xonoxitron/ironforge) | `🔥` | `v0.5.0` | Pre-deploy build, TR39/MCP `context.lock`, Datalog `SBM/v1` & ProofLock foundry (`BuildTrustBundle/v1`) |
| `2` | [`CAISSON`](https://github.com/xonoxitron/caisson) | `🏗️` | `v0.2.0` | Watertight LangSec parser & Wasm sandbox foundry (`.bee` shields & C7 zero-import WASI declassifiers) |
| `3` | [`CAPLOCK`](https://github.com/xonoxitron/caplock) | `🔐` | `v0.5.0` | Cross-OS L7 Biscuit capability proxy, `FIDES` `(C,I)` taint & keyless LLM/MCP broker wrapping `ASMIE`/`BORESIGHT` |
| `4` | [`BULKHEAD`](https://github.com/xonoxitron/bulkhead) | `⚓` | `v0.5.0` | Linux eBPF CO-RE flight recorder, Dinic min-cut containment, RAM-KEV & EU CRA forensics |
| `5` | [`SHEARWALL`](https://github.com/xonoxitron/shearwall) | `🧱` | `v0.2.0` | Silicon-to-Supercluster dynamic hardening engine, live probe & 55-regulation compliance oracle |

> **Ready-to-Run Cross-Repo Configurations:** See the [8-Pillar Dream Team Synergy Playbooks](https://github.com/xonoxitron/shearwall/blob/main/docs/DREAM_TEAM_PLAYBOOKS.md) for 6 copy-paste-ready recipes combining all 8 pillars or high-ROI subsets (AI/MCP workstations, Tier 0 MCU shipping, Red-Team pipelines, K8s/Frontier GPU farms, and continuous compliance loops).

Related standalone companion projects by [`@xonoxitron`](https://github.com/xonoxitron): 🛡️ [`bounty-report-studio`](https://github.com/xonoxitron/bounty-report-studio) · [`ebpf-sentinel`](https://github.com/xonoxitron/ebpf-sentinel)

```mermaid
flowchart TB
    AS["⚡ ASMIE (v0.5.0, MIT) - Bare-Metal Local AI Substrate (2.9KB MCU to 671B MoE, ASMIE_0.5 Accel, 0-Malloc Gate, OpenAI/Ollama Sidecar, MCP 2025-06-18, SHA-256 Receipts, Sandbox)"]
    BS["🎯 BORESIGHT (v0.7.0, MIT) - Offline Threat Intel & Enricher (15.3K H1, 6.3K CVEs/KEV, 11 Feeds, SARIF/SBOM/OCSF)"]
    MM["💀 METAMORPH (v3.4.0, Apache-2.0) - Autonomous Zero-Day Research & PoV Factory (9-Stage Differential Loop, CVE 5.1, Agent-Trap Bypass)"]

    subgraph DEF["Deterministic Zero-LLM Security Planes (0 Runtime LLMs in Any Blocking Path)"]
        IF["🔥 IRONFORGE (v0.5.0, Apache-2.0) - Pre-Deploy Build & Merge Control Plane (context.lock, N-PR Datalog Ledger, ProofLock, BuildTrustBundle/v1)"]
        CS["🏗️ CAISSON (v0.2.0, Apache-2.0) - Watertight LangSec Foundry (.bee Shields & C7 Zero-Import WASI Declassifiers)"]
        CL["🔐 CAPLOCK (v0.5.0, Apache-2.0) - L7 Capability, FIDES (C,I) Taint & Keyless LLM/MCP Broker (<50ms Epoch Kill)"]
        BH["⚓ BULKHEAD (v0.5.0, Apache-2.0) - Linux eBPF CO-RE, Airlock Min-Cut, RAM-KEV & EU CRA Forensics"]
        SW["🧱 SHEARWALL (v0.2.0, Apache-2.0) - Silicon-to-Supercluster Dynamic Hardening, Live Probe & 55-Reg Compliance"]
    end

    AS -->|"Embedded libasmie Submodule (ASPX Prefix, LoRA, Sandbox)"| BS
    AS -->|"Air-Gapped Local OpenAI/Ollama Sidecar (:11434)"| MM
    BS -->|"Prior-Art Exports & CVE/KEV Enrich"| MM
    BS -->|"Curated CTI Packs, PoV Seeds & KEV Catalogs"| DEF
    SW -->|"SARIF 2.1.0 Posture Findings"| BS
    AS -.->|"SHA-256 Model Pins & HMAC Receipts (AI-BOM)"| IF
    CL -.->|"Zero-Trust L7 Broker & FIDES Taint Gate over Sidecar/MCP"| AS
    BH -.->|"Pinned ELF Build-ID Allowlist & Kernel Containment"| AS
    SW -.->|"Tier-0 MCU & Host Hardening Profiles"| AS
```

---

## Documentation

| Document | Contents |
| :--- | :--- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Frozen 11-header ABI (`ASMIE_0.1..0.5`), memory hierarchy, `.asmie` v1 XIP, `ASMIE-NANO`, `.asml` LoRA, `ASPX` Prefix & MCU/671B scaling |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Verified 2015-2026 arXiv literature review (incl. TurboQuant, PolarQuant, Gated DeltaNet, MXFP4, Whisper Mel, SigLIP) & proofs |
| [`docs/ISA_MICROKERNELS.md`](docs/ISA_MICROKERNELS.md) | Cross-ABI register maps, `<= 6`-arg contract & instruction blueprints across all 6 ISAs (incl. `v0.5.0` repacked/accel AVX2/AVX-512/NEON) |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Interleaved A/B `v0.4.1 -> v0.5.0` zero-regression proof (`0/192`), live STREAM/FMA roofline vs OpenBLAS & GCC AutoVec, LLM-7B throughput & 20-gate verification matrix |
| [`docs/PORTING.md`](docs/PORTING.md) | Port ASMIE (Full, Frontier & `<3 KB` Nano) to a new CPU ISA, OS, or microcontroller in under an hour |
| [`mcu/README.md`](mcu/README.md) | 6 live QEMU Cortex-M ELFs (ASMIE-NANO `<3 KB` & Full-Float `<24 KB`) & 4 board reference targets (`mcu/targets/`) |
| [`examples/README.md`](examples/README.md) | 28 mainstream & 2026 frontier production examples (DeltaNet, TurboQuant, LoRA, Prefix, Voice/Vision, Sidecar, MCP, RAG, IoT, RTOS, WASM64) |
| [`llms.txt`](llms.txt) / [`AGENTS.md`](AGENTS.md) / [`skills/asmie/SKILL.md`](skills/asmie/SKILL.md) | Agent-native index, engineering contract & operational skill reference |
| [`docs/BRAND_AND_SEO.md`](docs/BRAND_AND_SEO.md) | Visual identity, palette, GitHub metadata & launch playbook |
| [`SECURITY.md`](SECURITY.md) | Threat model, hardware CFI, SHA-256 integrity, Linux sandbox, HTTP/MCP security & private disclosure |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Contribution workflow, verification checklist & coding invariants |

---

## Contributing & License

Contributions of new ISA microkernels, architecture support, MCU optimizations, examples, and benchmarks are warmly welcomed. See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`AGENTS.md`](AGENTS.md), and [`docs/PORTING.md`](docs/PORTING.md) to get started.

Security issues should be reported privately via [GitHub Private Vulnerability Reporting](https://github.com/xonoxitron/asmie/security/advisories/new) per [`SECURITY.md`](SECURITY.md). Community interactions follow our [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

**ASMIE** is released under the **[MIT License](LICENSE)**.
