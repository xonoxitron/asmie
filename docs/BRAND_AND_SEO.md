# ASMIE: Brand Identity, Visual System & SEO/SEM Launch Playbook

This guide codifies the visual identity, messaging architecture, GitHub discoverability metadata, and launch copy for **ASMIE (Assembly Inference Engine)** (`v0.3.0`) so every touchpoint (GitHub, docs, social previews, conference talks, and release announcements) is unmistakable, high-signal, and 100% grounded in verified engineering reality.

---

## 1. Brand Positioning & Manifesto

- **Full Name**: **ASMIE** (*Assembly Inference Engine*)
- **Core Promise**: *Unlock & Unleash Bare-Metal AI on Every Chip on Earth.*
- **Category Creation**: The first **pure-assembly, zero-dependency, freestanding universal LLM inference engine** spanning seven orders of magnitude in hardware: from **2.9 KB Flash / 1.5 KB SRAM zero-float Nano-MCUs & cellular IoT modems** (ATmega328P, $0.10 CH32V003, Cortex-M0+/M3/M4, nRF9160, ESP32-C3) up to **671B+ Sparse MoE frontier models** streamed on multi-core servers, with one-command `asmie-up` onboarding, drop-in OpenAI + Ollama sidecar serving, hardware CFI (`IBT`/`SHSTK`/`BTI`), SHA-256/HMAC receipts, Linux sandboxing, constrained JSON/enum decoding, and 6 zero-dep language SDKs.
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
| [`assets/asmie-banner-dark.svg`](../assets/asmie-banner-dark.svg) | `1280 × 320` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: dark`, `v0.3.0`) |
| [`assets/asmie-banner-light.svg`](../assets/asmie-banner-light.svg) | `1280 × 320` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: light`, `v0.3.0`) |
| [`assets/asmie-arch-dark.svg`](../assets/asmie-arch-dark.svg) | `1280 × 580` | Vector SVG | GitHub README `<picture>` 4-tier Swiss architecture schematic (`dark`) |
| [`assets/asmie-arch-light.svg`](../assets/asmie-arch-light.svg) | `1280 × 580` | Vector SVG | GitHub README `<picture>` 4-tier Swiss architecture schematic (`light`) |
| [`assets/asmie-social-preview.png`](../assets/asmie-social-preview.png) | `1280 × 640` | Lossless PNG | **GitHub Repository Social Preview** (*Settings -> General -> Social preview*, exact 2:1 OpenGraph, `v0.3.0`), 2× HiDPI Chrome render |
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

### GitHub "About" Description (244 characters, strictly <= 350 chars)

```text
💠 Pure hand-tuned Assembly LLM inference engine with zero dependencies. Runs GGUF, ONNX, SafeTensors, and BitNet 1.58-bit from 2.9 KB Flash / 1.5 KB SRAM MCUs & cellular modems to 671B+ MoE servers across x86-64, ARM64, ARMv7, RISC-V, and WASM.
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
  --description "💠 Pure hand-tuned Assembly LLM inference engine with zero dependencies. Runs GGUF, ONNX, SafeTensors, and BitNet 1.58-bit from 2.9 KB Flash / 1.5 KB SRAM MCUs & cellular modems to 671B+ MoE servers across x86-64, ARM64, ARMv7, RISC-V, and WASM." \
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

### Verified Headline Proof Points (Safe to Cite Anywhere)

- **T-MAC `TQ1_58` Register-LUT (`vpshufb`)**: **96.71 GFLOP/s (1T, 1.16× above 2.60 GHz FP32 FMA peak!)** / **522.19 GFLOP/s (6T, `69.61 GB/s`; peak `574.75 GFLOP/s` / `76.62 GB/s`)** on a 6-core Intel i7-8850H laptop CPU (**84.6×** over portable C99 and **35-39×** faster than 6T AVX2 FP32 GEMV).
- **K-Quant `Q4_K × Q8_K` & Offset-Free `Q4_0 × Q8_0`**: `gemv_q4_k_q8_k` **191.62 GFLOP/s (6T, `53.99 GB/s`)**, `gemv_q6_k_q8_k` **104.08 GFLOP/s (6T, `42.74 GB/s`)**, `gemv_q4_0_q8_0` **161.42 GFLOP/s (6T, `45.48 GB/s`)**.
- **Prefill Tiled GEMM (`64×1024×1024`)**: `gemm_tiled_f32` **65.40 GFLOP/s (1T = 78.6% FMA ceiling) / 343.09 GFLOP/s (6T, 263.9×)**; `gemm_tiled_q8_0_q8_0` **209.57 GFLOP/s (6T)**; `gemm_tiled_q4_0_q8_0` **146.66 GFLOP/s (6T)**.
- **Online FlashAttention `I8 KV` (`hd=128, kv=2048`)**: **45.86 µs** (**11.4×** vs portable, **25% faster than F32 KV** at `60.91 µs` while using **4× less KV RAM**!).
- **End-to-End Synthetic LLM (`TQ1_58`, `I8` KV, i7-8850H, `--runs 5`)**: Micro-LLM **34,170 tok/s** (1T), Small-15M **7,525 / 13,079 tok/s** (1T/6T), Medium-110M\* **510 / 1,899 tok/s** (1T/6T), LLM-1B\* **34.6 / 110.2 tok/s** decode / **179.9 tok/s** prefill (6T).
- **Bare-Metal `ASMIE-NANO` + Full-Float MCU Proof (`arm-none-eabi-size`, `-Os -nostdlib`)**:
  - **ASMIE-NANO (3 ELFs, 0 `float`/`libgcc`/`libc`/`malloc`, live QEMU `-icount shift=0` `hash=0x3031887E`)**: Cortex-M3 8 KB `lm3s811evb` `2,896 B` (`2.83 KB`, `755 tok/s @ 64 MHz`), Cortex-M4 `mps2-an386` `2,952 B` (`2.88 KB`, `825 tok/s @ 64 MHz`), Cortex-M0+ `microbit` `2,956 B` (`2.89 KB`, `652 tok/s @ 64 MHz`), static SRAM `1,528 B` (`1.49 KB < 2 KB`), XIP `ASMN` model `2,416 B`, plus board targets for ATmega328P, $0.10 CH32V003, nRF9160 cellular modem, and ESP32-C3.
  - **Full-Float MCU (3 ELFs, `hash=0x055A04D5`)**: Cortex-M4F `19,304 B`, Cortex-M4 `21,032 B`, Cortex-M0+ `24,388 B` (`<24 KB`) `.text`, static SRAM `14,576 B` (`14.23 KB < 16 KB`).
- **16-Gate Verification, Security & Polyglot DX (`v0.3.0`)**: **6,966 / 6,966** native, ASan+UBSan+LSan, TSan & Valgrind Memcheck checks PASS (0 errors/leaks/races), **5,208 / 5,208** live QEMU AArch64, **4,239 / 4,239** live QEMU ARMv7-A, **22 / 22** production examples (incl. OpenAI+Ollama sidecar, Cellular IoT AT modem, Local Hybrid RAG, Multi-Tenant Zeroize Router, Edge-Cloud Hybrid, ReAct tool-calling), **10 / 10** E2E DX gates, **87** chained `ASMIE_0.1`+`0.2`+`0.3` symbols, **6 zero-dep SDKs** (C99, C++17/20, Python `ctypes`, Node/Bun/Deno ESM+TS+WASM64, Go `cgo` `-race`, Rust `#![no_std]`+RAII), and `asmie-up` 14-model bootstrapper (`76/76`).

### Hacker News: "Show HN"

> **Title**: `Show HN: ASMIE v0.3 - Pure-assembly LLM engine (2.9 KB Flash / 1.5 KB SRAM Nano-MCU to 671B MoE)`
>
> **Body**:
> We built **ASMIE (Assembly Inference Engine)**, a pure, zero-dependency LLM inference engine centered on hand-tuned cross-platform assembly microkernels and a 100% freestanding ISO C99 core.
>
> In `v0.3.0`, we pushed ASMIE all the way down to **2,896 B Flash `.text` and 1,528 B SRAM** (`ASMIE-NANO`, zero float, zero `libgcc`, zero `malloc`) with 268 B Thumb-1 & 296 B Thumb-2 DSP assembly kernels running live on QEMU Cortex-M0+, an 8 KB SRAM Cortex-M3 (`lm3s811evb`), and Cortex-M4 (up to 825 tok/s @ 64 MHz), alongside ready-to-flash targets for ATmega328P, $0.10 CH32V003 RV32EC, Nordic nRF9160 LTE-M/NB-IoT modems, and ESP32-C3.
>
> At the high end, the same zero-dependency repository scales up to multi-core AVX2/AVX-512 (**522-575 GFLOP/s** 1.58-bit `TQ1_58` register-LUT on a 6-core laptop CPU), Apple Silicon/ARM64 SVE2/I8MM/DotProd/NEON, RISC-V RVV 1.0, and WASM32/WASM64 Memory64:
> - **10-second onboarding**: `make doctor`, `make recommend`, `./scripts/asmie-up` (14-model catalog across 5 tiers), and `make serve` launching a zero-pip drop-in **OpenAI + Ollama + Prometheus** sidecar (`deploy/` Docker, Compose, K8s Pod sidecar & systemd).
> - **Security & Agent-Native DX**: x86-64 CET (`IBT`/`SHSTK`), AArch64 `BTI`, SHA-256/HMAC receipts, Linux `seccomp-bpf` + Landlock sandbox, zero-malloc JSON/ENUM grammar, L2-normalized static-arena embeddings, and 22 auto-testable examples (incl. stdio MCP, local Int8+BM25+RRF RAG, multi-tenant zeroize router, and cellular IoT AT coprocessor).
> - **Zero-dep SDKs in 6 languages**: C99, C++17/20, Python `ctypes`, Node.js/Bun/Deno ESM+TS+WASM64, Go `cgo` (`-race` clean), and Rust (`#![no_std]` nano + auto-zeroize `Drop`).
>
> Verified across 16 gates (`6,966/6,966` native/ASan/TSan/Valgrind, 6/6 bare-metal QEMU MCU ELFs, 22/22 examples). Repo: https://github.com/xonoxitron/asmie (MIT). Feedback welcome!

### Reddit (`r/LocalLLaMA` / `r/C_Programming` / `r/embedded`)

> **Title**: `ASMIE v0.3: Pure-assembly, zero-dep LLM engine (2.9 KB Flash / 1.5 KB SRAM Nano-MCU, 522 GFLOP/s 1.58-bit AVX2 LUT, drop-in OpenAI/Ollama sidecar, 22 examples & 6 zero-dep SDKs)`
>
> Sharing **ASMIE v0.3.0 (Assembly Inference Engine)**, an MIT-licensed pure-assembly + freestanding C99 LLM engine with zero external dependencies across C99, C++, Python, Node/Bun, Go, and Rust.
>
> - **10-second try**: `git clone https://github.com/xonoxitron/asmie.git && cd asmie && make demo && make doctor` (or `make serve` for a drop-in OpenAI `/v1/*` + Ollama `/api/*` sidecar on `:11434`).
> - **New ASMIE-NANO (<3 KB Flash / <2 KB SRAM)**: Pure fixed-point zero-float `TQ2` engine (`2,896-2,956 B` `.text`, `1,528 B` SRAM, 0 `libgcc`/`malloc`) live-verified on QEMU `microbit` (M0+), 8 KB `lm3s811evb` (M3), and `mps2-an386` (M4: `77,562 cyc/tok` = `825 tok/s @ 64 MHz`, bit-exact `hash=0x3031887E`), plus board targets for ATmega328P, $0.10 CH32V003, nRF9160 cellular modem, and ESP32-C3.
> - **Real CPU benchmarks (6C i7-8850H @ 2.60 GHz AVX2)**: `TQ1_58` T-MAC register-LUT **522-575 GFLOP/s** (6T), `Q4_K × Q8_K` **191.6 GFLOP/s**, `I8` FlashAttention **45.86 µs** (**11.4×** vs portable, 25% faster than F32 KV), synthetic 1B\* `TQ1_58` **110.2 tok/s** (6T).
> - **16/16 verified gates**: **6,966/6,966** native/ASan/TSan/Valgrind checks (0 errors/leaks/races), **87** chained `ASMIE_0.1`/`0.2`/`0.3` symbols, **22/22** production examples (Cellular IoT AT, Hybrid RAG, Multi-Tenant Zeroize Router, Edge-Cloud Hybrid, ReAct Tools, MCP stdio, OpenAI+Ollama sidecar + Docker/K8s/systemd), and 6 zero-dep language SDKs!

### X / Twitter Launch Thread (4 Posts)

1. **Hook** *(attach `assets/asmie-social-preview.png`)*:
   > Meet **ASMIE v0.3.0**: the pure-assembly, zero-dependency LLM engine built for **every chip on Earth**.
   >
   > • **2.9 KB Flash / 1.5 KB SRAM** zero-float Nano-MCU (`825 tok/s @ 64 MHz` M4, ATmega328P, $0.10 CH32V003, nRF9160)
   > • **522-575 GFLOP/s** 1.58-bit `vpshufb` LUT on a 6-core laptop CPU
   > • Drop-in OpenAI/Ollama sidecar, `asmie-up` picker, CET/BTI, sandbox & 6 zero-dep SDKs. MIT licensed.
2. **How it scales 7 orders of magnitude**:
   > One freestanding C99 ABI + hand-tuned `.S` microkernels:
   > • `ASMIE-NANO`: `268 B` Thumb-1 (0 `muls`) & `296 B` Thumb-2 DSP (`smlad`) zero-float ternary engine
   > • `TQ1_58` T-MAC register-LUT (`vpshufb`/`tbl` = 84.6× vs portable) + AVX-512 VNNI `Q4_K`/`Q4_0`
   > • `O(head_dim)` FlashAttention `I8 KV` (`45.9 µs`: 25% faster than F32 KV w/ 4× less RAM)
   > • Static-liveness zero-alloc arena (`-48.7%` peak RAM) + L2-normalized static-arena embeddings
3. **Hardened & 16-gate verified**:
   > Every single claim verified live across sanitizers, Valgrind, QEMU & polyglot toolchains:
   > • **6,966/6,966** native, ASan+UBSan+LSan, TSan & Valgrind Memcheck PASS (0 errors/leaks/races)
   > • **6/6** live QEMU bare-metal Cortex-M ELFs (3 Nano `<3 KB` + 3 Full `<24 KB`), AArch64 (`5,208/5,208`), ARMv7-A (`4,239/4,239`), Node+Bun WASM32/WASM64
   > • x86-64 CET (`IBT`/`SHSTK`), AArch64 `BTI`, **87** chained `ASMIE_0.1`/`0.2`/`0.3` symbols, **22/22** examples
4. **10-second try**:
   > Zero-stress setup on Linux, macOS, Windows, Pi, Docker/K8s, or MCU:
   > ```
   > git clone https://github.com/xonoxitron/asmie.git && cd asmie
   > make demo        # live micro-LLM showcase
   > make doctor      # probe silicon & pick best model
   > make serve       # drop-in OpenAI + Ollama sidecar on :11434
   > ```
   > Zero-dep SDKs for C99, C++17/20, Python, Node/Bun/Deno, Go (`-race`), and Rust (`#![no_std]`)!
