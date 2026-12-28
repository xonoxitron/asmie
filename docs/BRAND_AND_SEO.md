# ASMIE: Brand Identity, Visual System & SEO/SEM Launch Playbook

This guide codifies the visual identity, messaging architecture, GitHub discoverability metadata, and launch copy for **ASMIE (Assembly Inference Engine)** (`v0.5.0`) so every touchpoint (GitHub, docs, social previews, conference talks, and release announcements) is unmistakable, high-signal, and 100% grounded in verified engineering reality.

---

## 1. Brand Positioning & Manifesto

- **Full Name**: **ASMIE** (*Assembly Inference Engine*)
- **Core Promise**: *Unlock & Unleash Bare-Metal AI on Every Chip on Earth.*
- **Category Creation**: The first **pure-assembly, zero-dependency, freestanding universal LLM inference engine** spanning seven orders of magnitude in hardware: from **2.9 KB Flash / 1.5 KB SRAM zero-float Nano-MCUs & cellular IoT modems** (ATmega328P, $0.10 CH32V003, Cortex-M0+/M3/M4, nRF9160, ESP32-C3) up to **671B+ Sparse MoE frontier models** streamed on multi-core servers (beating OpenBLAS by **2.69x** on 6T FP32 GEMM and reaching **728.2 GFLOP/s** 6T BitNet LUT peak, **`0/192` regressions** vs `v0.4.1`), with O(1) 151K BPE tokenizer (`77,599x`), XGrammar bitset/JSON-Schema/GBNF (`339x`), FlashAttention-2 quantized KV (`12.59x` Q4_0), Adaptive 2/3/4-bit TurboQuant+QJL KV (`10.24x-12.8x` compression), OCP `MXFP4`, Qwen3-Next Gated DeltaNet (`O(1)` state), sub-microsecond `.asml` LoRA hot-swapping, `ASPX` Radix Prefix caching (`52.8x` restore), offline Whisper Mel audio + SigLIP vision frontends, one-command `asmie-up` onboarding, drop-in OpenAI + Ollama sidecar serving, hardware CFI (`IBT`/`SHSTK`/`BTI`), SHA-256/HMAC receipts, Linux sandboxing, and 6 zero-dep language SDKs.
- **Voice & Tone**:
  - **Technical & Verifiable**: Lead with instructions (`vpshufb`, `tbl`, `sdot`, `smlad`, `vrgather.vv`, `endbr64`, `bti c`), exact byte counts, and reproducible benchmarks; zero AI hype or vaporware.
  - **Liberating & Empowering**: Frame ASMIE as removing every bloated dependency wall (Python runtimes, CUDA stacks, C++ mega-frameworks, `malloc` heaps) so developers own their silicon down to the last clock cycle.
  - **Zero-Stress DX**: "Clone, `make demo`, ship on anything": bare-metal engineering power with 30-second developer ergonomics.

---

## 2. Visual Identity & Asset Inventory (`assets/`)

ASMIE uses the **Swiss Architectural Silicon** brand system: disciplined neutral carbon/alabaster surfaces paired with **one signature precision accent (Silicon Vermilion)**, zero rainbow bars, zero 3D bevels, and a pure flat 2-polygon geometric monogram (**ASMIE Swiss Slice "A"**) constructed on a `64 × 64` mathematical grid with a uniform `4.5u` perpendicular kerf:

- **Arch Polygon** (`#F4F4F6` dark / `#09090B` light): `26.50,9.00 37.50,9.00 49.57,38.50 38.57,38.50 32.00,22.44 19.50,53.00 8.50,53.00`
- **Register Execution Bar** (`#FF541F` dark / `#D9380A` light): `28.45,43.00 51.41,43.00 55.50,53.00 24.36,53.00`

| Asset File | Dimensions | Format | Primary Usage |
| :--- | :---: | :---: | :--- |
| [`assets/asmie-logo.svg`](../assets/asmie-logo.svg) | `512 × 512` | Vector SVG | Flat 2-polygon Swiss Slice "A" monolith emblem, favicon, 1-color print/docs mark |
| [`assets/asmie-banner-dark.svg`](../assets/asmie-banner-dark.svg) | `1280 × 320` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: dark`, `v0.5.0`, `728 GFLOP/s`) |
| [`assets/asmie-banner-light.svg`](../assets/asmie-banner-light.svg) | `1280 × 320` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: light`, `v0.5.0`, `728 GFLOP/s`) |
| [`assets/asmie-arch-dark.svg`](../assets/asmie-arch-dark.svg) | `1280 × 580` | Vector SVG | GitHub README `<picture>` 4-tier Swiss architecture schematic (`dark`) |
| [`assets/asmie-arch-light.svg`](../assets/asmie-arch-light.svg) | `1280 × 580` | Vector SVG | GitHub README `<picture>` 4-tier Swiss architecture schematic (`light`) |
| [`assets/asmie-social-preview.png`](../assets/asmie-social-preview.png) | `1280 × 640` | Lossless PNG | **GitHub Repository Social Preview** (*Settings -> General -> Social preview*, exact 2:1 OpenGraph, `v0.4.0`), 2× HiDPI Chrome render |
| [`assets/asmie-icon.png`](../assets/asmie-icon.png) | `512 × 512` | Lossless PNG | GitHub Organization avatar, Discord/Slack icon, package/app icon (2× HiDPI Chrome render) |

### WCAG-Verified Color Palette (Monochrome + Single Signature Accent)

| Token | Role | Dark Mode | Light Mode | Contrast / Usage |
| :--- | :--- | :---: | :---: | :--- |
| `surface-0` | Canvas Substrate | `#09090B` | `#FAFAFA` | Outer card, primary backdrop |
| `surface-1` | Elevated Tier / Card | `#111114` | `#FFFFFF` | Architecture cells, docked footer strip |
| `surface-2` | Secondary Pill / Cell | `#18181C` | `#F4F4F6` | Version chip, frontend/oracle accent cell |
| `border-subtle` | Architectural Hairline | `#26262B` | `#E4E4E7` | `1px` crisp structural dividers & frames |
| `border-strong` | Secondary Emphasis | `#3A3A42` | `#D1D1D6` | Elevated secondary cells & neutral bus lines |
| `text-primary` | Headline / Primary Copy | `#F4F4F6` | `#09090B` | 18.1:1 (dark) / 19.1:1 (light) WCAG AAA |
| `text-secondary` | Body / Sub-copy | `#A1A1AA` | `#52525B` | 7.4:1 (dark) / 7.7:1 (light) WCAG AAA |
| `text-muted` | Eyebrows / Spec Labels | `#82828E` | `#686873` | 5.0:1 (dark) / 5.5:1 (light) WCAG AA |
| `accent-primary` | **Silicon Vermilion** | `#FF541F` | `#D9380A` (mark) / `#C83208` (text) | Single focal accent (6.2:1 dark / 5.3:1 light AA+) |
| `accent-tint` | Focal Tier Surface | `rgba(255,84,31,0.08)` | `#FFF5F2` | Kernel ABI focal band + vermilion hairline |

### Typography & Punctuation System

- **Display / UI Grotesque**: `'Inter', 'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Nimbus Sans', 'Helvetica Neue', 'Lato', sans-serif` (crisp Swiss grotesque proportions).
- **Technical Monospace**: `'Noto Sans Mono', 'JetBrains Mono', 'SFMono-Regular', 'Menlo', 'Consolas', 'Liberation Mono', 'DejaVu Sans Mono', monospace` for register telemetry, ISA targets, and byte specs (pixel-identical across Chromium/WebKit and `cairosvg`).
- **Punctuation Standard**: Use crisp technical punctuation (`→`, `×`, `·`, `≤`, `:`, `|`, `-`) and avoid em-dashes or en-dashes across code, docs, and release notes.

---

## 3. Tagline Bank

- **Hero README / Banner Tagline**:
  > **Bare-metal LLM inference on every chip on Earth.**
- **Above-the-Fold Mission Statement**:
  > *Unlock & unleash bare-metal AI on every chip on Earth: zero dependencies, pure hand-tuned assembly, universal model formats, 2.9 KB Flash Nano-MCU to 671B MoE server.*
- **Short Social / Bio Hook**:
  > *Pure hand-tuned assembly LLM inference. Zero dependencies. Zero `malloc`. 2.9 KB Flash / 1.5 KB SRAM Nano-MCU to 671B MoE. GGUF, SafeTensors, ONNX, llama2.c, `.asmie` & `ASMN`.*
- **Technical / Systems Pitch**:
  > *One freestanding C99 ABI. Six architectures (`x86_64`, `AArch64`, `Cortex-M`, `RISC-V`, `WASM32/64`, `C99`). Register-LUT 1.58-bit BitNet (`vpshufb`/`tbl`), `<3 KB` zero-float Nano-MCU, CET/BTI CFI, SHA-256 receipts, Linux sandbox, OpenAI/Ollama sidecar, MCP server & 6 zero-dep SDKs.*

---

## 4. GitHub Repository Metadata (Copy-Paste Ready)

### GitHub "About" Description (232 characters, strictly <= 350 chars)

```text
⚡ Pure hand-tuned Assembly LLM inference engine with zero dependencies. Runs GGUF, ONNX, SafeTensors, MXFP4, Gated DeltaNet, TurboQuant KV & BitNet 1.58-bit from 2.9 KB Flash / 1.5 KB SRAM MCUs to 671B+ MoE servers (2.69x OpenBLAS).
```

### Exact 20 High-Intent GitHub Topics

Apply these exact 20 topics in **Repository Settings -> Topics** (GitHub's maximum):

1. `llm`
2. `inference-engine`
3. `assembly`
4. `gguf`
5. `onnx`
6. `safetensors`
7. `bitnet`
8. `quantization`
9. `simd`
10. `avx2`
11. `avx512`
12. `arm64`
13. `neon`
14. `riscv`
15. `webassembly`
16. `microcontroller`
17. `cortex-m`
18. `edge-ai`
19. `tinyml`
20. `zero-dependencies`

### Apply Instantly via GitHub CLI (`gh repo edit xonoxitron/asmie`)

```bash
gh repo edit xonoxitron/asmie \
  --description "⚡ Pure hand-tuned Assembly LLM inference engine with zero dependencies. Runs GGUF, ONNX, SafeTensors, MXFP4, Gated DeltaNet, TurboQuant KV & BitNet 1.58-bit from 2.9 KB Flash / 1.5 KB SRAM MCUs to 671B+ MoE servers (2.69x OpenBLAS)." \
  --add-topic llm --add-topic inference-engine --add-topic assembly \
  --add-topic gguf --add-topic onnx --add-topic safetensors \
  --add-topic bitnet --add-topic quantization --add-topic simd \
  --add-topic avx2 --add-topic avx512 --add-topic arm64 \
  --add-topic neon --add-topic riscv --add-topic webassembly \
  --add-topic microcontroller --add-topic cortex-m --add-topic edge-ai \
  --add-topic tinyml --add-topic zero-dependencies
```

### GitHub Social Preview Checklist

1. Go to **https://github.com/xonoxitron/asmie/settings** -> **Social preview -> Edit -> Upload an image**.
2. Upload [`assets/asmie-social-preview.png`](../assets/asmie-social-preview.png) (exact `1280 × 640` lossless 2:1 PNG).
3. Enable **Releases**, **Discussions**, **Dependabot alerts**, and **Private Vulnerability Reporting** under **Security** to maximize developer trust and search indexing.

---

## 5. SEO / SEM Keyword Clusters

| Cluster | High-Intent Search Queries | Primary Landing Sections in `README.md` / Docs |
| :--- | :--- | :--- |
| **Core Engine** | *assembly llm inference engine*, *pure c99 llm runtime*, *zero dependency llm inference*, *fastest cpu llm inference*, *llama.cpp alternative* | Hero Banner, Capability Comparison Table, Benchmarks |
| **BitNet / 1.58-bit & LUT** | *bitnet 1.58 bit cpu inference*, *t-mac vpshufb lookup table gemv*, *ternary llm inference avx2 neon*, *multiplier free neural network* | Six arXiv Breakthroughs (`TQ1_58` Register-LUT) |
| **Embedded / Bare-Metal MCU** | *run llm on cortex-m4*, *llm on microcontroller 16kb ram*, *bare metal transformer c99*, *zero malloc llm inference*, *xip flash llm* | MCU Quickstart, `mcu/README.md`, `docs/PORTING.md` |
| **Security & Agent DX** | *llm inference seccomp sandbox*, *mcp server in pure c*, *zero malloc json grammar decoding*, *sha256 verified gguf model*, *cet bti assembly* | `v0.2.0` Security & Agent-Native DX, `SECURITY.md`, `llms.txt` |
| **Multi-Format Universal** | *gguf c99 parser zero dependency*, *onnx protobuf loader in c*, *safetensors c inference*, *llama2.c converter* | Supported Formats & Conversion Toolkit |
| **Cross-ISA & Portability** | *avx2 avx512 gemv assembly*, *aarch64 neon sdot smmla llm*, *risc-v rvv 1.0 llm inference*, *wasm64 memory64 simd128 llm* | Supported Hardware Matrix, `docs/ISA_MICROKERNELS.md` |

---

## 6. Launch Copy Kit (HN, Reddit, X, GitHub Releases)

*(All numbers below stay synced verbatim to verified measurements in [`docs/BENCHMARKS.md`](BENCHMARKS.md) and [`mcu/README.md`](../mcu/README.md).)*

### Verified Headline Proof Points (Safe to Cite Anywhere; `v0.5.0` Live Verified Hardware Measurements)

- **`v0.5.0` ABI, Zero-Malloc Gate & Interleaved A/B Zero-Regression Proof (`include/asmie/asmie_accel.h`, `bench/run_head_to_head.py`)**: **11** strictly acyclic freestanding headers, **161** chained `ASMIE_0.1..0.5` `ASMIE_API` symbols with automated 1:1 `include/asmie/*.h <-> pkg/libasmie.map <-> pkg/libasmie.def` parity, explicit GNU `-Wl,--wrap=malloc` gate proving **EXACTLY `0` hot-path allocations/frees (`48/48` PASS)**, **PASS (`0/192` regressions, `72` improved, `1.42x` geomean SIMD speedup)** across interleaved A/B `v0.4.1 -> v0.5.0`, **`77,599x`** 151K BPE tokenizer (`0.054 ms`), **`10,688x`** 151K detok (`0.013 us/tok`), **`339.0x`** XGrammar JSON bitset (`0.053 ms/tok`), **`52.8x`** 16.5 MiB `ASPX` restore (`4.48 ms`), **`39.7x`** 151K full sampler (`0.093 ms`), **`12.59x`** FlashAttention-2 `Q4_0` KV (`77.4 us`), **`2.37x`** 7B `Q4_K` prefill, **`1.49x`** 7B `Q4_0` decode, and **exact `+0 B` Cortex-M delta** across all 6 QEMU ELFs.

- **Live Roofline & Head-to-Head (`make bench-prove`, 6-core Intel i7-8850H, 5-run median, `v0.5.0`)**:
  - **FP32 Tiled GEMM (`64x1024x1024`)**: **`63.70 GFLOP/s` (1T = `79.9%` Peak FMA, `1.38x` vs OpenBLAS `46.05`, `6.22x` vs GCC AutoVec `10.24`)** | **`212.50 GFLOP/s` (6T, `2.69x` vs OpenBLAS `79.08`, `6.08x` vs GCC AutoVec `34.95`)**.
  - **T-MAC `TQ1_58` Register-LUT (`vpshufb`)**: **`127.26 GFLOP/s` (1T, `9.29x` vs GCC)** | **`728.23 GFLOP/s` (6T, `26.25x` vs GCC AutoVec)**.
  - **Quantized GEMV (`4096x4096`)**: `gemv_q4_0_q8_0` **`151.41 GF/s` (6T, `18.51x` vs GCC)**, `gemv_q4_k_q8_k` **`128.88 GF/s`**, `gemv_q6_k_q8_k` **`96.59 GF/s`**, **OCP `MXFP4` (`17 B / 32 weights`)** **`26.12 GF/s` (1T, `13.47x` vs GCC) / `101.01 GF/s` (6T, `18.20x` vs GCC)**.
- **2026 Frontier & `v0.5.0` Primitives (`x86_64-avx2-fma` & `aarch64-neon-frontier`)**:
  - **Adaptive 2/3/4-Bit TurboQuant+QJL FWHT KV**: **`10.24x-12.8x` KV RAM compression**, score cosine **`0.9816-0.9858`** on 6x outlier keys; AVX2 FWHT **`8.96 GF/s`** (`d=128`, `3.76x` vs `v0.4.1`) / **`10.26 GF/s`** (`d=256`, `2.28x`); TurboQuant 3-bit dot **`4.41x-4.81x`** faster.
  - **Qwen3-Next Gated DeltaNet (`O(1)` State)**: **`52.19 GF/s` (`2.70x` vs `v0.4.1`, `16.10x` vs GCC, `16 KB` state)** at `64x64` and **`34.78 GF/s` (`1.49x` vs `v0.4.1`, `64 KB` state)** at `128x128`.
  - **Radix Prefix `ASPX` + Hot-Swap `.asml` LoRA**: **`7.49x` TTFT speedup** (`1.98x` vs `v0.4.1`), **`52.3x/52.8x`** 16.5 MiB save/restore, and **`0.339 us/swap`** zero-malloc multi-tenant LoRA switching.
- **Host Footprint & Cold Start**: `libasmie.so.0.5.0` **`895 KB`**, `asmie-cli` **`969 KB`**, CLI cold-start median **`1.78 ms`** (`min 1.72 ms`), synthetic **LLM-7B** (`32L*`) in **`3.27-3.34 MB` static arena** (`16.7 tok/s` `TQ1_58` / `7.5 tok/s` `Q4_K` / `7.0 tok/s` `MXFP4` decode; `34.4 / 16.5 / 9.0 tok/s` prefill on 6T laptop).
- **Bare-Metal `ASMIE-NANO` + Full-Float MCU Proof (`arm-none-eabi-size`, Exact `+0 B` `v0.5.0` Lock)**:
  - **ASMIE-NANO (3 ELFs, 0 `float`/`libgcc`/`libc`/`malloc`, live QEMU `hash=0x3031887E`)**: Cortex-M3 8 KB `lm3s811evb` `2,896 B` (`755 tok/s @ 64 MHz`), Cortex-M4 `mps2-an386` `2,952 B` (`825 tok/s @ 64 MHz`), Cortex-M0+ `microbit` `2,956 B` (`652 tok/s @ 64 MHz`), static SRAM `1,528 B < 2 KB`, plus board targets for ATmega328P, $0.10 CH32V003, nRF9160 cellular modem, and ESP32-C3.
  - **Full-Float MCU (3 ELFs, `hash=0x055A04D5`)**: Cortex-M4F `19,304 B`, Cortex-M4 `21,032 B`, Cortex-M0+ `24,388 B < 24 KB`, static SRAM `14,576 B < 16 KB`.
- **20-Gate Verification, Security & Polyglot DX (`v0.5.0`)**: **8,301 / 8,301** native, ASan+UBSan+LSan, TSan & Valgrind Memcheck checks PASS (0 errors/leaks/races), **48/48** explicit `-Wl,--wrap=malloc` zero-malloc gate, **6,543 / 6,543** live QEMU AArch64 (`45/45` BTI), **5,574 / 5,574** live QEMU ARMv7-A, **28 / 28** production examples, **10 / 10** E2E DX gates, **161** 1:1 declared `ASMIE_API <-> libasmie.map <-> libasmie.def` chained `ASMIE_0.1..0.5` symbols (`0` leaks), **11** strictly freestanding headers (`9/9`), **173/173** out-of-tree CMake targets (`10/10` CTest), **6 zero-dep SDKs** (C99, C++17/20, Python `0.5.0`, Node/Bun `15/15`, Go `-race` `6/6`, Rust `#![no_std]` `6/6`), and `asmie-up` **18-model** 2026 catalog (`98/98`).

---

## 7. Unified 8-Pillar `xonoxitron` Cybersecurity Suite Positioning

`⚡ ASMIE` is **Pillar 0A** of the canonical **8-Pillar `xonoxitron` Cybersecurity Suite** (every tool 100% standalone on Day 1; keep standalone companion tools like `🛡️ bounty-report-studio` outside the 8-pillar table):

| Pillar | Repository | Emoji | Tag / Release | Role |
| :---: | :--- | :---: | :---: | :--- |
| `0A` | [**`ASMIE`**](https://github.com/xonoxitron/asmie) | `⚡` | `v0.5.0` | Bare-metal Assembly/C99 LLM inference engine (2.9 KB MCU to 671B MoE) |
| `0B` | [`BORESIGHT`](https://github.com/xonoxitron/boresight) | `🎯` | `v0.7.0` | Offline threat intelligence, int8 vector search & SARIF enricher |
| `0C` | [`METAMORPH`](https://github.com/xonoxitron/metamorph) | `💀` | `v3.4.0` | Autonomous zero-day research & PoV factory |
| `1` | [`IRONFORGE`](https://github.com/xonoxitron/ironforge) | `🔥` | `v0.5.0` | Pre-deploy build, TR39/MCP context.lock, Datalog SBM & ProofLock foundry |
| `2` | [`CAISSON`](https://github.com/xonoxitron/caisson) | `🏗️` | `v0.2.0` | Watertight LangSec parser & Wasm sandbox foundry (`.bee` & C7 WASI) |
| `3` | [`CAPLOCK`](https://github.com/xonoxitron/caplock) | `🔐` | `v0.5.0` | Cross-OS L7 Biscuit capability proxy, FIDES taint & keyless LLM/MCP broker |
| `4` | [`BULKHEAD`](https://github.com/xonoxitron/bulkhead) | `⚓` | `v0.5.0` | Linux eBPF CO-RE flight recorder, Dinic min-cut containment & RAM-KEV |
| `5` | [`SHEARWALL`](https://github.com/xonoxitron/shearwall) | `🧱` | `v0.2.0` | Silicon-to-Supercluster dynamic hardening engine, live probe & global compliance |

> Cross-pillar playbooks: [8-Pillar Dream Team Synergy Playbooks](https://github.com/xonoxitron/shearwall/blob/main/docs/DREAM_TEAM_PLAYBOOKS.md)

### Hacker News: "Show HN"

> **Title**: `Show HN: ASMIE v0.5 - Pure-assembly LLM engine (2.9 KB MCU to 671B MoE, 2.69x OpenBLAS, 0-malloc hot path)`
>
> **Body**:
> We built **ASMIE (Assembly Inference Engine)**, a pure hand-tuned assembly + freestanding ISO C99 LLM inference engine with zero external dependencies across C99, C++, Python, Node/Bun, Go, and Rust.
>
> In `v0.5.0`, we shipped 43 new `ASMIE_0.5` SOTA CPU acceleration APIs, an explicit GNU `-Wl,--wrap=malloc` zero-malloc decode-path gate (`48/48` PASS), and an interleaved A/B head-to-head zero-regression harness (`0/192` regressions vs `v0.4.1`) alongside hand-written AVX2/AVX-512 and AArch64 NEON assembly:
> - **Live Roofline & Head-to-Head Proof (`make bench-prove`)**: On a 6-core Coffee Lake laptop, ASMIE's 6x16 tiled FP32 GEMM hits **79.9% of physical Peak FMA (`63.70 GFLOP/s` 1T, `1.38x` vs OpenBLAS)** and **`212.50 GFLOP/s` 6T (`2.69x` vs OpenBLAS)**, while T-MAC 1.58-bit `TQ1_58` register-LUT hits **`728.23 GFLOP/s` 6T (`26.25x` vs GCC AutoVec)** in an **`895 KB` `.so`** with **`1.78 ms` cold start**.
> - **2026 Frontier & `v0.5.0` Acceleration Built-In**: O(1) 151K BPE tokenizer (`77,599x`), XGrammar JSON bitset (`339x`), FlashAttention-2 `Q4_0` KV (`12.59x`), Adaptive 2/3/4-bit **TurboQuant+QJL FWHT KV** (**`10.24x-12.8x` RAM compression**), **OCP `MXFP4`** (`18.20x` vs GCC 6T), **Qwen3-Next Gated DeltaNet** (`52.19 GF/s`, `O(1)` state), **`0.339 us`** hot-swappable `.asml` LoRA, **`7.49x` TTFT** `ASPX` Radix Prefix snapshots (`52.8x` restore), lossless SAM/tree speculation, and **100% offline Whisper 80-bin Log-Mel audio + SigLIP vision** frontends.
> - **Zero-Regression Bare-Metal MCUs (`+0 B` Lock)**: `ASMIE-NANO` stays at **`2,896-2,956 B` Flash `.text` / `1,528 B` SRAM** (0 `float`/`libgcc`/`malloc`, up to `825 tok/s @ 64 MHz` on live QEMU Cortex-M4) alongside Full-Float MCUs (`19.3-24.4 KB` Flash / `14.6 KB` SRAM).
>
> Verified across **20/20 gates** (`8,301/8,301` native/ASan/TSan/Valgrind, 6/6 bare-metal QEMU MCU ELFs, 28/28 examples, 18-model `asmie-up` catalog, 6 zero-dep SDKs, 161 chained `ASMIE_0.1..0.5` symbols). Repo: https://github.com/xonoxitron/asmie (MIT). Feedback welcome!

### Reddit (`r/LocalLLaMA` / `r/C_Programming` / `r/embedded`)

> **Title**: `ASMIE v0.5: Pure-assembly, zero-dep LLM engine (2.69x OpenBLAS, 728 GF/s 1.58-bit LUT, 10.2x-12.8x Adaptive TurboQuant KV, XGrammar 339x, 2.9 KB MCU, 28 examples)`
>
> Sharing **ASMIE v0.5.0 (Assembly Inference Engine)**, an MIT-licensed pure-assembly + freestanding C99 LLM engine (`895 KB` `.so`, `1.78 ms` cold start, `0`-malloc hot-path gate) with zero external dependencies across C99, C++, Python, Node/Bun, Go, and Rust.
>
> - **Reproducible Roofline Proof (`make bench-prove`)**: Calibrates live STREAM Triad + Peak FMA on your own CPU and benchmarks ASMIE head-to-head against GCC `-O3 -march=native -ffast-math` and NumPy/OpenBLAS: **`1.38x` (1T) / `2.69x` (6T) faster than OpenBLAS** on FP32 GEMM (`79.9%` 1T FMA peak), **`26.25x` faster than GCC AutoVec** on BitNet `TQ1_58` (`728.23 GF/s` 6T), **`18.20x`** on OCP `MXFP4`, **`16.10x`** on Qwen3-Next Gated DeltaNet (`52.19 GF/s`).
> - **`v0.5.0` SOTA CPU Acceleration & 2026 Frontier**: O(1) 151K BPE (`77,599x`), XGrammar bitset (`339x`), FlashAttention-2 `Q4_0` KV (`12.59x`), Adaptive 2/3/4-bit **TurboQuant+QJL KV** (**`10.24x-12.8x` RAM savings**), **OCP `MXFP4`**, **Qwen3-Next Gated DeltaNet**, **`0.339 us` zero-malloc `.asml` LoRA hot-swap**, **`7.49x` TTFT** `ASPX` Radix Prefix caching (`52.8x` restore), and **100% offline Whisper Mel audio + SigLIP vision** frontends (0 OpenCV/FFmpeg/librosa).
> - **Zero-Regression Bare-Metal MCUs (`+0 B` Lock)**: 6/6 live QEMU ELFs (`ASMIE-NANO` `2,896-2,956 B` `.text` / `1,528 B` SRAM, up to `825 tok/s @ 64 MHz`; Full-Float `19.3-24.4 KB` / `14.6 KB` SRAM).
> - **20/20 verified gates**: **8,301/8,301** native/ASan/TSan/Valgrind checks, **0/192** interleaved A/B regressions, **28/28** production examples, **18-model** `asmie-up` picker, and **6 zero-dep SDKs**!

### X / Twitter Launch Thread (4 Posts)

1. **Hook** *(attach `assets/asmie-social-preview.png`)*:
   > Meet **ASMIE v0.5.0**: pure hand-tuned assembly LLM inference with **zero dependencies** (`895 KB` `.so`, `1.78 ms` cold start, explicit `0`-malloc hot-path gate).
   >
   > • **2.69x faster than OpenBLAS** on 6T FP32 GEMM (`212.5 GF/s`)
   > • **728.2 GFLOP/s** 1.58-bit `TQ1_58` LUT (`26.25x` vs GCC AutoVec)
   > • **77,599x** 151K BPE, **339x** XGrammar bitset, **10.24x-12.8x** Adaptive TurboQuant KV & **2.9 KB Flash** Nano-MCUs. MIT!
2. **`v0.5.0` Acceleration & 2026 Frontier (Zero Deps)**:
   > One freestanding C99 ABI (`11` headers, `161` symbols) + hand-written `.S` microkernels (`x86_64`, `AArch64`, `Cortex-M`, `RVV 1.0`, `WASM64`):
   > • **Adaptive 2/3/4-bit TurboQuant+QJL KV**: `10.24x-12.8x` RAM cut, `12.59x` FA-2 `Q4_0` KV
   > • **Qwen3-Next Gated DeltaNet**: `52.19 GF/s`, constant `O(1)` state
   > • **OCP `MXFP4`** (`18.20x` vs GCC 6T), **`7.49x` TTFT** `ASPX` Prefix Cache & **offline Whisper Mel + SigLIP Vision**
3. **20-Gate Verified & Zero MCU Regression**:
   > Every single claim proven live via `make bench-prove`, interleaved A/B (`0/192` regressions), sanitizers, Valgrind & QEMU:
   > • **8,301/8,301** native, ASan+UBSan+LSan, TSan & Valgrind Memcheck PASS (0 errors/leaks/races)
   > • **6/6** live QEMU bare-metal Cortex-M ELFs (`+0 B` lock: `2,896 B` Nano `<3 KB` + Full `<24 KB`), AArch64 (`6,543/6,543`), ARMv7-A (`5,574/5,574`)
   > • x86-64 CET, AArch64 BTI, **161** chained `ASMIE_0.1..0.5` symbols, **28/28** examples
4. **10-second try**:
   > Prove it on your own CPU in one command:
   > ```
   > git clone https://github.com/xonoxitron/asmie.git && cd asmie
   > make bench-prove  # live STREAM/FMA roofline + head-to-head vs OpenBLAS & GCC
   > make demo         # live bare-metal micro-LLM showcase
   > make serve        # OpenAI + Ollama sidecar (--kv-type turboquant --lora)
   > ```
   > Zero-dep SDKs for C99, C++17/20, Python, Node/Bun/Deno, Go (`-race`), and Rust (`#![no_std]`)!
