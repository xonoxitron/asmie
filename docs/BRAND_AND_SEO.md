# ASMIE — Brand Identity, Visual System & SEO/SEM Launch Playbook

This guide codifies the visual identity, messaging architecture, GitHub discoverability metadata, and launch copy for **ASMIE (Assembly Inference Engine)** so every touchpoint — GitHub, docs, social previews, conference talks, and release announcements — is unmistakable, high-signal, and 100% grounded in verified engineering reality.

---

## 1. Brand Positioning & Manifesto

- **Full Name**: **ASMIE** — *Assembly Inference Engine*
- **Core Promise**: *Unlock & Unleash Bare-Metal AI on Every Chip on Earth.*
- **Category Creation**: The first **pure-assembly, zero-dependency, freestanding universal LLM inference engine** spanning six orders of magnitude in hardware — from **<24 KB Flash / <32 KB SRAM bare-metal microcontrollers** running micro-LLMs out of XIP Flash up to **671B+ Sparse MoE frontier models** streamed on multi-core servers.
- **Voice & Tone**:
  - **Technical & Verifiable**: Lead with instructions (`vpshufb`, `tbl`, `sdot`, `smlad`, `vrgather.vv`), exact byte counts, and reproducible benchmarks — zero AI hype or vaporware.
  - **Liberating & Empowering**: Frame ASMIE as removing every bloated dependency wall (Python runtimes, CUDA stacks, C++ mega-frameworks, `malloc` heaps) so developers own their silicon down to the last clock cycle.
  - **Zero-Stress DX**: "Clone, `make demo`, ship on anything" — bare-metal engineering power with 30-second developer ergonomics.

---

## 2. Visual Identity & Asset Inventory (`assets/`)

ASMIE uses the **Swiss Architectural Silicon** brand system — disciplined neutral carbon/alabaster surfaces paired with **one signature precision accent (Silicon Vermilion)**, zero rainbow bars, zero 3D bevels, and a pure flat 2-polygon geometric monogram (**ASMIE Swiss Slice "A"**) constructed on a `64 × 64` mathematical grid with a uniform `4.5u` perpendicular kerf:

- **Arch Polygon** (`#F4F4F6` dark / `#09090B` light): `26.50,9.00 37.50,9.00 49.57,38.50 38.57,38.50 32.00,22.44 19.50,53.00 8.50,53.00`
- **Register Execution Bar** (`#FF541F` dark / `#D9380A` light): `28.45,43.00 51.41,43.00 55.50,53.00 24.36,53.00`

| Asset File | Dimensions | Format | Primary Usage |
| :--- | :---: | :---: | :--- |
| [`assets/asmie-logo.svg`](../assets/asmie-logo.svg) | `512 × 512` | Vector SVG | Flat 2-polygon Swiss Slice "A" monolith emblem, favicon, 1-color print/docs mark |
| [`assets/asmie-banner-dark.svg`](../assets/asmie-banner-dark.svg) | `1280 × 320` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: dark`) |
| [`assets/asmie-banner-light.svg`](../assets/asmie-banner-light.svg) | `1280 × 320` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: light`) |
| [`assets/asmie-arch-dark.svg`](../assets/asmie-arch-dark.svg) | `1280 × 580` | Vector SVG | GitHub README `<picture>` 4-tier Swiss architecture schematic (`dark`) |
| [`assets/asmie-arch-light.svg`](../assets/asmie-arch-light.svg) | `1280 × 580` | Vector SVG | GitHub README `<picture>` 4-tier Swiss architecture schematic (`light`) |
| [`assets/asmie-social-preview.png`](../assets/asmie-social-preview.png) | `1280 × 640` | Lossless PNG | **GitHub Repository Social Preview** (*Settings -> General -> Social preview*, exact 2:1 OpenGraph), 2× HiDPI Chrome render |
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

### Typography System

- **Display / UI Grotesque**: `'Inter', 'SF Pro Display', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Nimbus Sans', 'Helvetica Neue', 'Lato', sans-serif` (crisp Swiss grotesque proportions).
- **Technical Monospace**: `'Noto Sans Mono', 'JetBrains Mono', 'SFMono-Regular', 'Menlo', 'Consolas', 'Liberation Mono', 'DejaVu Sans Mono', monospace` for register telemetry, ISA targets, and byte specs (ensures pixel-identical monospace + native `→`/`≤` glyphs across both Chromium/WebKit and `cairosvg`/librsvg).
- **Punctuation Standard**: Always use true typographic characters: `→`, `×`, `·`, `—`, `≤`.

---

## 3. Tagline Bank

- **Hero README / Banner Tagline**:
  > **Bare-metal LLM inference on every chip on Earth.**
- **Above-the-Fold Mission Statement**:
  > *Unlock & unleash bare-metal AI on every chip on Earth — zero dependencies, pure hand-tuned assembly, universal model formats, 32 KB microcontroller to 671B MoE server.*
- **Short Social / Bio Hook**:
  > *Pure hand-tuned assembly LLM inference. Zero dependencies. Zero `malloc`. <24 KB MCU Flash to 671B MoE. GGUF, SafeTensors, ONNX, llama2.c & XIP `.asmie`.*
- **Technical / Systems Pitch**:
  > *One freestanding C99 ABI. Six architectures (`x86_64`, `AArch64`, `Cortex-M`, `RISC-V`, `WASM`, `C99`). Register-LUT 1.58-bit BitNet (`vpshufb`/`tbl`), fused Norm+Q8, O(head_dim) FlashAttention, and lossless speculative decoding.*

---

## 4. GitHub Repository Metadata (Copy-Paste Ready)

### GitHub "About" Description (246 characters — strictly <= 350 chars)

```text
ASMIE: Pure bare-metal assembly LLM inference engine with zero dependencies & zero malloc. Runs GGUF, SafeTensors, ONNX, llama2.c & XIP .asmie from <24KB Flash Cortex-M MCUs to 671B MoE servers on x86_64 AVX2/AVX-512, ARM64 NEON/SVE2, RVV & WASM.
```

### Exact 20 High-Intent GitHub Topics

Apply these exact 20 topics in **Repository Settings -> Topics** (GitHub's maximum):

1. `llm-inference`
2. `assembly`
3. `bare-metal`
4. `tinyml`
5. `edge-ai`
6. `gguf`
7. `bitnet`
8. `simd`
9. `avx2`
10. `avx512`
11. `arm-neon`
12. `cortex-m`
13. `riscv`
14. `webassembly`
15. `zero-dependencies`
16. `c99`
17. `quantization`
18. `flash-attention`
19. `speculative-decoding`
20. `safetensors`

### Apply Instantly via GitHub CLI (`gh repo edit xonoxitron/asmie`)

```bash
gh repo edit xonoxitron/asmie \
  --description "ASMIE: Pure bare-metal assembly LLM inference engine with zero dependencies & zero malloc. Runs GGUF, SafeTensors, ONNX, llama2.c & XIP .asmie from <24KB Flash Cortex-M MCUs to 671B MoE servers on x86_64 AVX2/AVX-512, ARM64 NEON/SVE2, RVV & WASM." \
  --add-topic llm-inference --add-topic assembly --add-topic bare-metal \
  --add-topic tinyml --add-topic edge-ai --add-topic gguf \
  --add-topic bitnet --add-topic simd --add-topic avx2 \
  --add-topic avx512 --add-topic arm-neon --add-topic cortex-m \
  --add-topic riscv --add-topic webassembly --add-topic zero-dependencies \
  --add-topic c99 --add-topic quantization --add-topic flash-attention \
  --add-topic speculative-decoding --add-topic safetensors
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
| **Embedded / Bare-Metal MCU** | *run llm on cortex-m4*, *llm on microcontroller 32kb ram*, *bare metal transformer c99*, *zero malloc llm inference*, *xip flash llm* | MCU Quickstart, `mcu/README.md`, `docs/PORTING.md` |
| **Multi-Format Universal** | *gguf c99 parser zero dependency*, *onnx protobuf loader in c*, *safetensors c inference*, *llama2.c converter* | Supported Formats & Conversion Toolkit |
| **Cross-ISA & Portability** | *avx2 avx512 gemv assembly*, *aarch64 neon sdot smmla llm*, *risc-v rvv 1.0 llm inference*, *wasm simd128 llm* | Supported Hardware Matrix, `docs/ISA_MICROKERNELS.md` |

---

## 6. Launch Copy Kit (HN, Reddit, X, GitHub Releases)

*(All numbers below are synced verbatim to verified measurements in [`docs/BENCHMARKS.md`](BENCHMARKS.md) and [`mcu/README.md`](../mcu/README.md).)*

### Verified Headline Proof Points (Safe to Cite Anywhere)

- **T-MAC `TQ1_58` Register-LUT (`vpshufb`)**: **96.71 GFLOP/s (1T — 1.16× above 2.60 GHz FP32 FMA peak!)** / **522.19 GFLOP/s (6T, `69.61 GB/s`; peak `574.75 GFLOP/s` / `76.62 GB/s`)** on a 6-core Intel i7-8850H laptop CPU — **84.6×** over portable C99 and **35×–39×** faster than 6T AVX2 FP32 GEMV.
- **K-Quant `Q4_K × Q8_K` & Offset-Free `Q4_0 × Q8_0`**: `gemv_q4_k_q8_k` **191.62 GFLOP/s (6T, `53.99 GB/s`)**, `gemv_q6_k_q8_k` **104.08 GFLOP/s (6T, `42.74 GB/s`)**, `gemv_q4_0_q8_0` **161.42 GFLOP/s (6T, `45.48 GB/s`)**.
- **Prefill Tiled GEMM (`64×1024×1024`)**: `gemm_tiled_f32` **65.40 GFLOP/s (1T = 78.6% FMA ceiling) / 343.09 GFLOP/s (6T, 263.9×)**; `gemm_tiled_q8_0_q8_0` **209.57 GFLOP/s (6T)**; `gemm_tiled_q4_0_q8_0` **146.66 GFLOP/s (6T)**.
- **Online FlashAttention `I8 KV` (`hd=128, kv=2048`)**: **46.94 µs** (**11.0×** vs portable — **24% faster than F32 KV** at `62.14 µs` while using **4× less KV RAM**!).
- **End-to-End Synthetic LLM (`TQ1_58`, `I8` KV, i7-8850H)**: Micro-LLM **31,262 tok/s** (1T), Small-15M **15,456 tok/s** (6T), Medium-110M\* **1,909 tok/s** (6T), LLM-1B\* **109.1 tok/s** decode / **196.3 tok/s** prefill (6T; `Q4_0` **49.3 dec / 113.7 pre**; `Q4_K` **42.0 dec**).
- **Bare-Metal MCU Proof (`arm-none-eabi-size`, `-Os -nostdlib`)**: Cortex-M4F `.text = 19,332 B` (`18.88 KB`), Cortex-M4 `.text = 21,052 B` (`20.56 KB`), Cortex-M0+ `.text = 24,384 B` (`23.81 KB`), total static SRAM = **`14,560 B` (`14.22 KB < 16 KB`)**, actual runtime arena peak = **`7,152 B`** — live-verified bit-exact (`hash=0x055A04D5`) on QEMU Cortex-M4F/M4 (`mps2-an386`), 16 KB `microbit` Cortex-M0+, host sim, and x86-64 AVX2.
- **13-Gate Production Verification & Security Hardening**: **5,677 / 5,677** native, ASan/UBSan/LSan (`0` leaks, incl. **1,575** security/differential/mutation fuzz payloads), TSan (`0` data races), and **Valgrind Memcheck** (`0` memory errors, `0` leaks) checks PASS; **FULL RELRO + `BIND_NOW` + PIE + 0 `TEXTREL` + 59 `ASMIE_API` exports**; **3,601 / 3,601** live QEMU AArch64 (all 6 tiers) & ARMv7-A checks PASS; **475 / 475** live Node.js V8 WASM SIMD128 checks PASS; **12 / 12** mainstream examples PASS; `make demo` **51,731 tok/s**.

### Hacker News — "Show HN"

> **Title**: `Show HN: ASMIE – Pure-assembly, zero-dependency LLM engine (19 KB Cortex-M to 671B MoE)`
>
> **Body**:
> We built **ASMIE (Assembly Inference Engine)** — a pure, zero-dependency LLM inference engine centered on hand-tuned cross-platform assembly microkernels and a 100% freestanding ISO C99 core.
>
> Why build another inference engine? Most stacks either drag in massive C++/Python build graphs or split into incompatible silos for microcontrollers vs. desktop vs. server. We wanted one clean, auditable engine that compiles in seconds with `make`, uses zero `malloc()` on the forward pass, and runs straight out of Flash on a Cortex-M0+/M4/M4F (`18.88 KB` engine `.text` on M4F, `20.56 KB` on M4, `23.81 KB` on M0+, `14.22 KB` static SRAM — fits inside a 16 KB `microbit`!, `-nostdlib`, zero libc) *and* scales up to multi-core AVX2/AVX-512, Apple Silicon/ARM64 NEON+DotProd+I8MM+SVE2, ARMv7-A, RISC-V RVV 1.0, and WASM SIMD128.
>
> Verified highlights (13/13 production gates passing: 5,677/5,677 ASan/UBSan/LSan, TSan & Valgrind Memcheck checks incl. 1,575 adversarial/differential/mutation fuzz payloads, FULL RELRO/BIND_NOW/PIE/59 exports, 0 leaks, 0 data races, 12/12 mainstream examples incl. hardened OpenAI HTTP/SSE server):
> - **Dual-path microkernels**: 1.58-bit BitNet/T-MAC `TQ1_58` register-LUT (`vpshufb`/`tbl`/`vrgather.vv`/`i8x16.swizzle`, zero multiplications — **522–575 GFLOP/s** on a 6-core i7-8850H laptop!) alongside K-quant `Q4_K × Q8_K` (**191.6 GFLOP/s**) and offset-free `Q4_0` (**161.4 GFLOP/s**).
> - **Fused operators & prefill GEMM**: single-pass `rmsnorm_quant_q8_0` (`2.32 µs` @ 4096), fused `gate_up_swiglu_tq1_58` (`120.15 GFLOP/s` 1T, `1.37×`), and 6×16 tiled `gemm_tiled_f32` (`65.4 GFLOP/s` 1T = 78.6% FMA ceiling / `343.1 GFLOP/s` 6T).
> - **O(head_dim) FlashAttention + StreamingLLM sink-ring KV cache** (`F32`/`F16`/`I8`/`Q8_0`/`Q4_0` — `I8` KV hits **46.94 µs**, 24% faster than `F32` KV with 4× less RAM!) + DeepSeek MLA + Sparse MoE + Mamba/RWKV SSM.
> - **Static-liveness interval-aliasing arena** cutting Transformer activation RAM by **48.7%** with formal zero-overlap verification.
> - **Native loaders for 5 formats** with zero external libraries (`0.000e+00` identical logits across `.asmie`, GGUF v3, SafeTensors, ONNX pure-C99 protobuf wire decoder, and `llama2.c`).
> - **Zero-stress DX**: `make demo` builds and runs a live micro-LLM in seconds (`51,243 tok/s`, `0.28 ms` TTFT), plus zero-pip Python `ctypes` and header-only C++17 bindings.
>
> Repo: https://github.com/xonoxitron/asmie — would love technical feedback from systems, assembly, and embedded folks!

### Reddit (`r/LocalLLaMA` / `r/C_Programming` / `r/embedded`)

> **Title**: `ASMIE v0.1: Pure-assembly, zero-dependency LLM engine — 522+ GFLOP/s 1.58-bit AVX2 LUT, 192 GFLOP/s Q4_K, 19 KB Cortex-M4F Flash / 14.2 KB SRAM, loads GGUF/SafeTensors/ONNX/llama2.c/.asmie`
>
> Sharing **ASMIE (Assembly Inference Engine)**, an MIT-licensed pure-assembly + freestanding C99 LLM engine designed to eliminate runtime bloat and unlock bare-metal performance on every CPU architecture.
>
> - **1-command live demo**: `git clone ... && cd asmie && make demo`
> - **Real hardware benchmarks (6C i7-8850H @ 2.60 GHz AVX2)**: `TQ1_58` T-MAC register-LUT hits **96.71 GFLOP/s (1T)** / **522.19 GFLOP/s (6T, peak 574.75)** (**84.6×** vs portable C99); `Q4_K × Q8_K` hits **191.62 GFLOP/s (6T)**; `Q4_0` hits **161.42 GFLOP/s (6T)**; `gemm_tiled_f32` hits **343.09 GFLOP/s (6T)**; `I8` FlashAttention runs in **46.94 µs** (**11.0×** vs portable, 24% faster than F32 KV); synthetic 1B\* `TQ1_58` decodes at **109.1 tok/s** (6T).
> - **Real bare-metal MCU proof**: Links with `-Os -nostdlib` (0 libc, 0 `malloc`) at **`19,332 B` (`18.88 KB`) `.text`** on Cortex-M4F, **`21,052 B` (`20.56 KB`) `.text`** on Cortex-M4, **`24,384 B` (`23.81 KB`) `.text`** on Cortex-M0+, and **`14,560 B` (`14.22 KB`) static SRAM** (`7,152 B` arena peak) — live-verified bit-exact (`hash=0x055A04D5`) on QEMU Cortex-M4F/M4, 16 KB `microbit` Cortex-M0+, and x86-64 AVX2!
> - **5 model formats out of the box**: GGUF v2/v3, SafeTensors, ONNX protobuf (zero protobuf deps!), `llama2.c`, and XIP `.asmie` v1 (`0.000e+00` bit-identical logits across all 5).
> - **Zero-pip Python & C++17 bindings**: `bindings/python/asmie.py` uses pure stdlib `ctypes`; `bindings/cpp/asmie.hpp` is header-only.

### X / Twitter Launch Thread (4 Posts)

1. **Hook** *(attach `assets/asmie-social-preview.png`)*:
   > Meet **ASMIE** — the pure-assembly, zero-dependency LLM inference engine built to run on **every chip on Earth**.
   >
   > • **522–575 GFLOP/s** 1.58-bit `vpshufb` LUT & **192 GFLOP/s** `Q4_K` on a 6-core laptop CPU
   > • **18.88 KB** Flash `.text` & **14.22 KB** SRAM on bare-metal ARM Cortex-M4F (`-nostdlib`, 0 `malloc`)
   > • 5 native formats: GGUF, SafeTensors, ONNX, llama2.c & XIP `.asmie`. MIT licensed.
2. **How it's fast**:
   > Under the hood, ASMIE fuses 6 arXiv breakthroughs directly into hand-tuned `.S` microkernels:
   > • `TQ1_58` T-MAC register-LUT (`vpshufb`/`tbl` — 84.6× vs portable, 0 multiplies!)
   > • Branchless `Q4_K × Q8_K` (`191.6 GFLOP/s`) & `Q4_0` (`161.4 GFLOP/s`)
   > • Fused `RMSNorm+Q8_0` & `Gate+Up SwiGLU` (`120.2 GFLOP/s` 1T, `1.37×`)
   > • `O(head_dim)` FlashAttention `I8 KV` (`46.9 µs` — 24% faster than F32 KV w/ 4× less RAM!)
   > • Static-liveness zero-alloc arena (`-48.7%` peak RAM) + 271 ns single-latch threadpool
   > • Lossless N-Gram + LayerSkip + Draft Model speculation
3. **Bare-metal & cross-ISA proof**:
   > 13/13 production gates verified across the board:
   > • 5,677/5,677 native, ASan/UBSan/LSan, TSan & Valgrind Memcheck checks PASS (0 leaks, 0 races, FULL RELRO/PIE)
   > • 3,601/3,601 live QEMU AArch64 (all 6 tiers) & ARMv7-A + 475/475 live Node.js V8 WASM SIMD128 + 12/12 examples PASS
   > • Live QEMU Cortex-M4F/M4 & 16 KB `microbit` M0+ (`-nostdlib`, `7.1 KB` arena peak) match x86-64 AVX2 bit-for-bit (`hash=0x055A04D5`)
4. **30-second try**:
   > Zero-stress setup on Linux, macOS, Windows, Pi, or MCU:
   > ```
   > curl -fsSL https://raw.githubusercontent.com/xonoxitron/asmie/main/scripts/install.sh | bash
   > # or clone & run the 1-command showcase:
   > git clone https://github.com/xonoxitron/asmie.git
   > cd asmie && make demo
   > ```
   > Plus zero-pip Python `ctypes` (`bindings/python/asmie.py`) and header-only C++17 (`bindings/cpp/asmie.hpp`). Star & fork!

### GitHub Release Notes (`v0.1.0` Copy-Paste Ready)

```markdown
## ASMIE v0.1.0 — Bare-Metal Assembly LLM Inference Everywhere

First flagship release of **ASMIE (Assembly Inference Engine)** — a pure-assembly, zero-dependency, freestanding ISO C99 LLM inference engine scaling from **19 KB Flash / 14.2 KB SRAM Cortex-M microcontrollers** to **671B+ Sparse MoE servers**.

### Verified Highlights
- **6 CPU Architectures / 13 ISA Tiers**: x86_64 (SSE2 / AVX2+FMA+F16C / AVX-512F/BW/VL/VNNI), AArch64 (NEON / FP16 / DotProd / I8MM / SVE2), ARM32 & Cortex-M (ARMv7-A NEON, M4F/M4/M7 DSP `smlad`, M0+ Thumb-1, M55 MVE), RISC-V RVV 1.0, WebAssembly SIMD128, and universal freestanding ISO C99.
- **5 Native Zero-Dependency Model Formats**: `.asmie` v1 (Flash-XIP + CRC32), GGUF v2/v3, SafeTensors, ONNX protobuf (pure C99 wire decoder), and `llama2.c` (bit-identical `0.000e+00` logits across all 5 formats).
- **Verified Hardware Performance (Intel i7-8850H @ 2.60 GHz 6C/12T)**: `gemv_tq1_58_lut` **96.71 / 522.19 GFLOP/s** (1T/6T, peak **574.75**, **84.6×** vs portable), `gemv_q4_k_q8_k` **191.62 GFLOP/s** (6T), `gemv_q4_0_q8_0` **161.42 GFLOP/s** (6T), `gemm_tiled_f32` **65.40 / 343.09 GFLOP/s** (1T/6T, **263.9×**), `flash_attn` `I8 KV` **46.94 µs** (**11.0×**), synthetic 1B\* `TQ1_58` **109.1 tok/s** decode (6T).
- **Verified Bare-Metal MCU Footprint (`-Os -nostdlib`)**: Cortex-M4F `.text = 19,332 B` (`18.88 KB`), Cortex-M4 `.text = 21,052 B` (`20.56 KB`), Cortex-M0+ `.text = 24,384 B` (`23.81 KB`), total SRAM = `14,560 B` (`14.22 KB < 16 KB`), live-verified bit-exact (`hash=0x055A04D5`).
- **13-Gate Verification & Security Hardening**: **5,677 / 5,677** native, ASan/UBSan/LSan, TSan & Valgrind Memcheck checks PASS (incl. 1,575 adversarial/differential/mutation fuzz payloads), **FULL RELRO / `BIND_NOW` / PIE / 59 `ASMIE_API` exports**, **3,601 / 3,601** live QEMU AArch64 (6 tiers) & ARMv7-A PASS, **475 / 475** live Node.js V8 WASM SIMD128 PASS, **12 / 12** mainstream examples PASS.
- **Zero-Stress DX**: 1-command `make demo` (**51,731 tok/s**), 1-line `curl`/`irm` remote installers (`scripts/install.sh`, `scripts/install.ps1`), `pkg-config` (`asmie.pc`), zero-pip Python 3 `ctypes` (`bindings/python/asmie.py`), and header-only C++17/C++20 (`bindings/cpp/asmie.hpp`).
```
