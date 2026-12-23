# ASMIE: Brand Identity, Visual System & SEO/SEM Launch Playbook

This guide codifies the visual identity, messaging architecture, GitHub discoverability metadata, and launch copy for **ASMIE (Assembly Inference Engine)** (`v0.2.0`) so every touchpoint (GitHub, docs, social previews, conference talks, and release announcements) is unmistakable, high-signal, and 100% grounded in verified engineering reality.

---

## 1. Brand Positioning & Manifesto

- **Full Name**: **ASMIE** (*Assembly Inference Engine*)
- **Core Promise**: *Unlock & Unleash Bare-Metal AI on Every Chip on Earth.*
- **Category Creation**: The first **pure-assembly, zero-dependency, freestanding universal LLM inference engine** spanning six orders of magnitude in hardware: from **<24 KB Flash / <16 KB SRAM bare-metal microcontrollers** running micro-LLMs out of XIP Flash up to **671B+ Sparse MoE frontier models** streamed on multi-core servers, with hardware CFI (`IBT`/`SHSTK`/`BTI`), SHA-256/HMAC receipts, opt-in Linux sandboxing, constrained JSON/enum decoding, and agent-native `--json` CLI + stdio MCP server.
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
| [`assets/asmie-banner-dark.svg`](../assets/asmie-banner-dark.svg) | `1280 × 320` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: dark`, `v0.2.0`) |
| [`assets/asmie-banner-light.svg`](../assets/asmie-banner-light.svg) | `1280 × 320` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: light`, `v0.2.0`) |
| [`assets/asmie-arch-dark.svg`](../assets/asmie-arch-dark.svg) | `1280 × 580` | Vector SVG | GitHub README `<picture>` 4-tier Swiss architecture schematic (`dark`) |
| [`assets/asmie-arch-light.svg`](../assets/asmie-arch-light.svg) | `1280 × 580` | Vector SVG | GitHub README `<picture>` 4-tier Swiss architecture schematic (`light`) |
| [`assets/asmie-social-preview.png`](../assets/asmie-social-preview.png) | `1280 × 640` | Lossless PNG | **GitHub Repository Social Preview** (*Settings -> General -> Social preview*, exact 2:1 OpenGraph, `v0.2.0`), 2× HiDPI Chrome render |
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
  > *Unlock & unleash bare-metal AI on every chip on Earth: zero dependencies, pure hand-tuned assembly, universal model formats, 19 KB microcontroller to 671B MoE server.*
- **Short Social / Bio Hook**:
  > *Pure hand-tuned assembly LLM inference. Zero dependencies. Zero `malloc`. <24 KB MCU Flash to 671B MoE. GGUF, SafeTensors, ONNX, llama2.c & XIP `.asmie`.*
- **Technical / Systems Pitch**:
  > *One freestanding C99 ABI. Six architectures (`x86_64`, `AArch64`, `Cortex-M`, `RISC-V`, `WASM32/64`, `C99`). Register-LUT 1.58-bit BitNet (`vpshufb`/`tbl`), CET/BTI CFI, SHA-256 receipts, Linux sandbox, zero-malloc JSON decoding, and stdio MCP server.*

---

## 4. GitHub Repository Metadata (Copy-Paste Ready)

### GitHub "About" Description (220 characters, strictly <= 350 chars)

```text
💠 Pure hand-tuned Assembly LLM inference engine with zero dependencies. Runs GGUF, ONNX, SafeTensors, and BitNet 1.58-bit from 19 KB Flash Cortex-M MCUs to 671B+ MoE servers across x86-64, ARM64, ARMv7, RISC-V, and WASM.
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
  --description "💠 Pure hand-tuned Assembly LLM inference engine with zero dependencies. Runs GGUF, ONNX, SafeTensors, and BitNet 1.58-bit from 19 KB Flash Cortex-M MCUs to 671B+ MoE servers across x86-64, ARM64, ARMv7, RISC-V, and WASM." \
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
- **Bare-Metal MCU Proof (`arm-none-eabi-size`, `-Os -nostdlib`)**: Cortex-M4F `19,264 B` (`18.81 KB`), Cortex-M4 `20,996 B` (`20.50 KB`), Cortex-M0+ `24,404 B` (`23.83 KB < 24 KB`) `.text`, total static SRAM `14,576 B` (`14.23 KB < 16 KB`, arena peak `7,152 B`), live-verified bit-exact (`hash=0x055A04D5`) on QEMU Cortex-M4F/M4 (`mps2-an386`), 16 KB `microbit` Cortex-M0+, host sim, and x86-64 AVX2.
- **14-Gate Verification, Security & Agent DX (`v0.2.0`)**: **6,845 / 6,845** native, ASan+UBSan+LSan, TSan & Valgrind Memcheck checks PASS (0 errors/leaks/races), **5,087 / 5,087** live QEMU AArch64, **4,118 / 4,118** live QEMU ARMv7-A, **14 / 14** mainstream examples, **14 / 14** live Node.js V8 WASM32+WASM64 exports, **76** chained `ASMIE_0.1` + `ASMIE_0.2` symbols, x86-64 CET (`IBT`/`SHSTK`) & AArch64 `BTI` hardware CFI, SHA-256/HMAC receipts, Linux `seccomp-bpf` + Landlock sandbox, zero-malloc JSON/ENUM decoding, per-op cycle profiler, `make demo` **54,311 tok/s**, plus `llms.txt` / `AGENTS.md` / `SKILL.md`.

### Hacker News: "Show HN"

> **Title**: `Show HN: ASMIE v0.2 - Pure-assembly, zero-dep LLM engine (19 KB MCU to 671B MoE, CET/BTI, MCP)`
>
> **Body**:
> We built **ASMIE (Assembly Inference Engine)**, a pure, zero-dependency LLM inference engine centered on hand-tuned cross-platform assembly microkernels and a 100% freestanding ISO C99 core.
>
> Why build another inference engine? Most stacks either drag in massive C++/Python build graphs or split into incompatible silos for microcontrollers vs. desktop vs. server. We wanted one clean, auditable engine that compiles in seconds with `make`, uses zero `malloc()` on the forward pass, runs straight out of Flash on a 16 KB SRAM Cortex-M0+/M4/M4F (`-nostdlib`, zero libc), and scales up to multi-core AVX2/AVX-512, Apple Silicon/ARM64 NEON+DotProd+I8MM+SVE2, ARMv7-A, RISC-V RVV 1.0, and WASM32/WASM64 SIMD128.
>
> Highlights in `v0.2.0` (ASan/UBSan/LSan, TSan, Valgrind Memcheck 0 leaks/0 errors, `-fanalyzer` + `cppcheck` clean, bit-exact across 5 formats):
> - **Dual-path microkernels**: 1.58-bit BitNet/T-MAC `TQ1_58` register-LUT (`vpshufb`/`tbl`/`vrgather.vv`/`i8x16.swizzle`, zero multiplications: **522-575 GFLOP/s** on a 6-core i7-8850H laptop!) alongside AVX-512 VNNI & AVX2 `Q4_K × Q8_K` (**191.6 GFLOP/s**), `Q4_0` (**161.4 GFLOP/s**), AArch64 NEON FlashAttention & DotProd K-Quants, RVV 1.0, and WASM64 Memory64.
> - **Hardware CFI & Security**: x86-64 CET (`endbr64`, `IBT`/`SHSTK`), AArch64 `BTI`, FULL RELRO/`BIND_NOW`/PIE, fail-closed ISA validation, freestanding SHA-256/HMAC-SHA256 model pinning & receipts, atomic symlink-safe export, secret zeroization, and opt-in Linux `seccomp-bpf` + Landlock sandboxing.
> - **Agent-Native DX**: Zero-malloc RFC 8259 JSON & ENUM constrained decoding, per-op cycle profiler, strict `--json` CLI with `0/1/2` exit codes, pure C99 stdio MCP server (`examples/13_mcp_stdio_server/`), hardened OpenAI HTTP/SSE server, plus `llms.txt`, `AGENTS.md`, and `skills/asmie/SKILL.md`.
> - **5 native formats with zero external libraries**: `.asmie` v1 (XIP + CRC32 + SHA-256), GGUF v2/v3, SafeTensors, ONNX pure-C99 protobuf wire decoder, and `llama2.c` (`0.000e+00` identical logits).
>
> Repo: https://github.com/xonoxitron/asmie (MIT licensed). Technical feedback from systems, assembly, security, and embedded folks is very welcome!

### Reddit (`r/LocalLLaMA` / `r/C_Programming` / `r/embedded`)

> **Title**: `ASMIE v0.2: Pure-assembly, zero-dependency LLM engine (522+ GFLOP/s 1.58-bit AVX2 LUT, 19 KB Cortex-M4F Flash / 14.2 KB SRAM, CET/BTI, SHA-256 receipts, Linux sandbox, pure-C MCP & OpenAI SSE)`
>
> Sharing **ASMIE v0.2.0 (Assembly Inference Engine)**, an MIT-licensed pure-assembly + freestanding C99 LLM engine designed to eliminate runtime bloat and unlock bare-metal performance on every CPU architecture.
>
> - **1-command live demo**: `git clone https://github.com/xonoxitron/asmie.git && cd asmie && make demo`
> - **Real hardware benchmarks (6C i7-8850H @ 2.60 GHz AVX2, `--runs 5`)**: `TQ1_58` T-MAC register-LUT hits **94.26 GFLOP/s (1T, peak 96.71)** / **347.90 GFLOP/s sustained (574.75 cool peak, 6T)**; `Q4_K × Q8_K` hits **191.62 GFLOP/s cool peak (6T)**; `I8` FlashAttention runs in **45.86 µs** (**11.4×** vs portable, 25% faster than F32 KV); synthetic 1B\* `TQ1_58` decodes at **110.2 tok/s** (6T).
> - **Real bare-metal MCU proof**: Links with `-Os -nostdlib` (0 libc, 0 `malloc`) at `19,264 B` (`18.81 KB`) `.text` on Cortex-M4F, `20,996 B` (`20.50 KB`) on Cortex-M4, `24,404 B` (`23.83 KB < 24 KB`) on 16 KB `microbit` Cortex-M0+, and `14,576 B` (`14.23 KB < 16 KB`) SRAM, live-verified bit-exact (`hash=0x055A04D5`) on QEMU and x86-64 AVX2!
> - **New in v0.2.0 (14/14 gates, 6,845/6,845 checks)**: Hardware CFI (x86-64 CET `IBT`/`SHSTK`, AArch64 `BTI`), 76 chained `ASMIE_0.1`+`0.2` symbols, fail-closed ISA checks, freestanding SHA-256/HMAC receipts & atomic export, secret zeroization, opt-in Linux `seccomp-bpf` + Landlock sandbox, zero-malloc JSON/ENUM grammar decoding, per-op cycle profiler, WASM64 Memory64 (14/14 V8 exports), and 14 auto-testable examples (incl. stdio MCP server & hardened OpenAI HTTP/SSE server).
> - **Zero-pip Python & C++17/20 bindings**: `bindings/python/asmie.py` uses pure stdlib `ctypes`; `bindings/cpp/asmie.hpp` is header-only.

### X / Twitter Launch Thread (4 Posts)

1. **Hook** *(attach `assets/asmie-social-preview.png`)*:
   > Meet **ASMIE v0.2.0**: the pure-assembly, zero-dependency LLM inference engine built to run on **every chip on Earth**.
   >
   > • **522-575 GFLOP/s** 1.58-bit `vpshufb` LUT & **192 GFLOP/s** `Q4_K` on a 6-core laptop CPU
   > • **18.81 KB** Flash `.text` & **14.23 KB** SRAM on bare-metal ARM Cortex-M4F (`-nostdlib`, 0 `malloc`)
   > • Hardware CFI (CET/BTI), SHA-256 receipts, Linux sandbox, zero-malloc JSON grammar & pure-C MCP server. MIT licensed.
2. **How it's fast**:
   > Under the hood, ASMIE fuses 6 arXiv breakthroughs directly into hand-tuned `.S` microkernels:
   > • `TQ1_58` T-MAC register-LUT (`vpshufb`/`tbl` = 84.6× vs portable, 0 multiplies!)
   > • AVX-512 VNNI + AVX2 `Q4_K × Q8_K` (`191.6 GFLOP/s`) & AArch64 NEON FlashAttention + DotProd K-Quants
   > • Fused `RMSNorm+Q8_0` & `Gate+Up SwiGLU` (`120.2 GFLOP/s` 1T, `1.37×`)
   > • `O(head_dim)` FlashAttention `I8 KV` (`45.9 µs`: 25% faster than F32 KV w/ 4× less RAM!)
   > • Static-liveness zero-alloc arena (`-48.7%` peak RAM) + 271 ns latch + WASM64 Memory64
3. **Hardened & verified**:
   > 14/14 production gates verified across sanitizers, Valgrind, QEMU & ELF hardening:
   > • 6,845/6,845 native, ASan/UBSan/LSan, TSan & Valgrind Memcheck checks PASS (0 errors/leaks/races)
   > • FULL RELRO + `BIND_NOW` + PIE + x86-64 CET (`IBT`/`SHSTK`) + AArch64 `BTI` + 76 chained `ASMIE_0.1`/`0.2` symbols
   > • Live QEMU AArch64 (5,087/5,087), ARMv7-A (4,118/4,118), Cortex-M4F/M4/M0+ (16 KB `microbit`), and Node.js V8 WASM32+WASM64 (14/14)
4. **30-second try**:
   > Zero-stress setup on Linux, macOS, Windows, Pi, or MCU:
   > ```
   > curl -fsSL https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.sh | bash
   > # or clone & run the 1-command showcase:
   > git clone https://github.com/xonoxitron/asmie.git
   > cd asmie && make demo
   > ```
   > Plus 14 examples (`make test-examples`), zero-pip Python `ctypes`, header-only C++17/20, `llms.txt` & `SKILL.md`!
