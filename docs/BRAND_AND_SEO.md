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

| Asset File | Dimensions | Format | Primary Usage |
| :--- | :---: | :---: | :--- |
| [`assets/asmie-logo.svg`](../assets/asmie-logo.svg) | `256 × 256` | Vector SVG | Docs header mark, favicon, badges, light/dark scalable emblem |
| [`assets/asmie-banner-dark.svg`](../assets/asmie-banner-dark.svg) | `1280 × 340` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: dark`) |
| [`assets/asmie-banner-light.svg`](../assets/asmie-banner-light.svg) | `1280 × 340` | Vector SVG | GitHub README `<picture>` hero banner (`prefers-color-scheme: light`) |
| [`assets/asmie-social-preview.jpg`](../assets/asmie-social-preview.jpg) | `16:9` HD | Raster JPEG | **GitHub Repository Social Preview** (*Settings -> General -> Social preview*), OpenGraph cards, X/LinkedIn/Blog hero |
| [`assets/asmie-icon.jpg`](../assets/asmie-icon.jpg) | `1:1` Square | Raster JPEG | GitHub Organization avatar, Discord/Slack icon, PyPI/package icon |

### Color Palette

| Role | Name | Dark Mode Hex | Light Mode Hex | Usage |
| :--- | :--- | :---: | :---: | :--- |
| **Primary Accent** | Electric Silicon Cyan | `#00E5FF` | `#0284C7` | SIMD lanes, register traces, primary links, emblem glow |
| **Secondary Accent** | Bare-Metal Amber | `#FFB800` | `#D97706` | Unlock lightning bolt, MCU-to-MoE scale highlights, version chips |
| **Deep Surface** | Obsidian Die | `#070B14` / `#0D1424` | `#0F172A` | Dark banners, icon substrate, code cards |
| **Light Surface** | Porcelain Wafer | — | `#FFFFFF` / `#F8FAFC` | Light README banner, documentation callouts |
| **Signal Green** | XIP Verified Emerald | `#34D399` | `#047857` | Passing size gates, zero-alloc guarantees, XIP Flash tags |
| **Neutral Text** | Slate Silver | `#F8FAFC` / `#94A3B8` | `#0F172A` / `#475569` | Wordmarks, taglines, technical descriptions |

### Typography System

- **Display / Wordmark**: Geometric Sans (`Inter`, `SF Pro Display`, `-apple-system`, `Segoe UI`), ExtraBold/Black (`800–900`), wide letter-spacing (`+0.08em`–`+0.10em`) on `ASMIE`.
- **Technical / ISA Telemetry**: Monospace (`JetBrains Mono`, `SFMono-Regular`, `Consolas`, `Liberation Mono`), SemiBold (`600–700`) for instruction mnemonics, byte counts, and ISA tags.

---

## 3. Tagline Bank

- **Hero README / Banner Tagline**:
  > **ASMIE — Bare-Metal Assembly LLM Inference Everywhere**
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

### GitHub Social Preview Checklist

1. Go to **Settings -> General -> Social preview -> Edit -> Upload an image**.
2. Upload [`assets/asmie-social-preview.jpg`](../assets/asmie-social-preview.jpg).
3. Enable **Releases**, **Discussions**, and **Security Advisories** to maximize organic developer trust and search indexing.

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
- **Bare-Metal MCU Proof (`arm-none-eabi-size`, `-Os -nostdlib`)**: Cortex-M4 `.text = 21,448 B` (`20.95 KB`), Cortex-M0+ `.text = 24,408 B` (`23.84 KB`), total static SRAM = **`16,320 B` (`15.94 KB`)**, actual runtime arena peak = **`7,456 B`** — live-verified bit-exact (`hash=0x055A04D5`) on QEMU Cortex-M4, QEMU Cortex-M0+, host sim, and x86-64 AVX2.
- **Verification**: **4,219 / 4,219** native & ASan/UBSan/LSan checks PASS (`0` leaks), **0 TSan data races**, **1,820 / 1,820** live QEMU `aarch64-sve2` kernel checks PASS, **`0.000e+00`** bit-identical logits across all 5 model formats.

### Hacker News — "Show HN"

> **Title**: `Show HN: ASMIE – Pure-assembly, zero-dependency LLM engine (21 KB Cortex-M to 671B MoE)`
>
> **Body**:
> We built **ASMIE (Assembly Inference Engine)** — a pure, zero-dependency LLM inference engine centered on hand-tuned cross-platform assembly microkernels and a 100% freestanding ISO C99 core.
>
> Why build another inference engine? Most stacks either drag in massive C++/Python build graphs or split into incompatible silos for microcontrollers vs. desktop vs. server. We wanted one clean, auditable engine that compiles in seconds with `make`, uses zero `malloc()` on the forward pass, and runs straight out of Flash on a Cortex-M0+/M4 (`20.95 KB` engine `.text` on M4, `23.84 KB` on M0+, `15.94 KB` static SRAM, `-nostdlib`, zero libc) *and* scales up to multi-core AVX2/AVX-512, Apple Silicon/ARM64 NEON+DotProd+I8MM+SVE2, RISC-V RVV 1.0, and WASM SIMD128.
>
> Verified highlights (4,219/4,219 ASan/UBSan checks passing, 0 leaks, 0 TSan data races, bit-exact across 5 formats):
> - **Dual-path microkernels**: 1.58-bit BitNet/T-MAC `TQ1_58` register-LUT (`vpshufb`/`tbl`/`vrgather.vv`/`i8x16.swizzle`, zero multiplications — **522–575 GFLOP/s** on a 6-core i7-8850H laptop!) alongside K-quant `Q4_K × Q8_K` (**191.6 GFLOP/s**) and offset-free `Q4_0` (**161.4 GFLOP/s**).
> - **Fused operators & prefill GEMM**: single-pass `rmsnorm_quant_q8_0` (`2.32 µs` @ 4096), fused `gate_up_swiglu_tq1_58` (`120.15 GFLOP/s` 1T, `1.37×`), and 6×16 tiled `gemm_tiled_f32` (`65.4 GFLOP/s` 1T = 78.6% FMA ceiling / `343.1 GFLOP/s` 6T).
> - **O(head_dim) FlashAttention + StreamingLLM sink-ring KV cache** (`F32`/`F16`/`I8`/`Q8_0`/`Q4_0` — `I8` KV hits **46.94 µs**, 24% faster than `F32` KV with 4× less RAM!) + DeepSeek MLA + Sparse MoE + Mamba/RWKV SSM.
> - **Static-liveness interval-aliasing arena** cutting Transformer activation RAM by **48.7%** with formal zero-overlap verification.
> - **Native loaders for 5 formats** with zero external libraries (`0.000e+00` identical logits across `.asmie`, GGUF v3, SafeTensors, ONNX pure-C99 protobuf wire decoder, and `llama2.c`).
> - **Zero-stress DX**: `make demo` builds and runs a live micro-LLM in seconds (`48,889 tok/s`, `0.27 ms` TTFT), plus zero-pip Python `ctypes` and header-only C++17 bindings.
>
> Repo: https://github.com/asmie-ai/asmie — would love technical feedback from systems, assembly, and embedded folks!

### Reddit (`r/LocalLLaMA` / `r/C_Programming` / `r/embedded`)

> **Title**: `ASMIE v0.1: Pure-assembly, zero-dependency LLM engine — 522+ GFLOP/s 1.58-bit AVX2 LUT, 192 GFLOP/s Q4_K, 21 KB Cortex-M4 Flash / 16 KB SRAM, loads GGUF/SafeTensors/ONNX/llama2.c/.asmie`
>
> Sharing **ASMIE (Assembly Inference Engine)**, an MIT-licensed pure-assembly + freestanding C99 LLM engine designed to eliminate runtime bloat and unlock bare-metal performance on every CPU architecture.
>
> - **1-command live demo**: `git clone ... && cd asmie && make demo`
> - **Real hardware benchmarks (6C i7-8850H @ 2.60 GHz AVX2)**: `TQ1_58` T-MAC register-LUT hits **96.71 GFLOP/s (1T)** / **522.19 GFLOP/s (6T, peak 574.75)** (**84.6×** vs portable C99); `Q4_K × Q8_K` hits **191.62 GFLOP/s (6T)**; `Q4_0` hits **161.42 GFLOP/s (6T)**; `gemm_tiled_f32` hits **343.09 GFLOP/s (6T)**; `I8` FlashAttention runs in **46.94 µs** (**11.0×** vs portable, 24% faster than F32 KV); synthetic 1B\* `TQ1_58` decodes at **109.1 tok/s** (6T).
> - **Real bare-metal MCU proof**: Links with `-Os -nostdlib` (0 libc, 0 `malloc`) at **`21,448 B` (`20.95 KB`) `.text`** on Cortex-M4, **`24,408 B` (`23.84 KB`) `.text`** on Cortex-M0+, and **`16,320 B` (`15.94 KB`) static SRAM** (`7,456 B` arena peak) — live-verified bit-exact (`hash=0x055A04D5`) on QEMU Cortex-M4, Cortex-M0+, and x86-64 AVX2!
> - **5 model formats out of the box**: GGUF v2/v3, SafeTensors, ONNX protobuf (zero protobuf deps!), `llama2.c`, and XIP `.asmie` v1 (`0.000e+00` bit-identical logits across all 5).
> - **Zero-pip Python & C++17 bindings**: `bindings/python/asmie.py` uses pure stdlib `ctypes`; `bindings/cpp/asmie.hpp` is header-only.

### X / Twitter Launch Thread (4 Posts)

1. **Hook** *(attach `assets/asmie-social-preview.jpg`)*:
   > Meet **ASMIE** — the pure-assembly, zero-dependency LLM inference engine built to run on **every chip on Earth**.
   >
   > • **522–575 GFLOP/s** 1.58-bit `vpshufb` LUT & **192 GFLOP/s** `Q4_K` on a 6-core laptop CPU
   > • **20.95 KB** Flash `.text` & **15.94 KB** SRAM on bare-metal ARM Cortex-M4 (`-nostdlib`, 0 `malloc`)
   > • 5 native formats: GGUF, SafeTensors, ONNX, llama2.c & XIP `.asmie`. MIT licensed.
2. **How it's fast**:
   > Under the hood, ASMIE fuses 6 arXiv breakthroughs directly into hand-tuned `.S` microkernels:
   > • `TQ1_58` T-MAC register-LUT (`vpshufb`/`tbl` — 84.6× vs portable, 0 multiplies!)
   > • Branchless `Q4_K × Q8_K` (`191.6 GFLOP/s`) & `Q4_0` (`161.4 GFLOP/s`)
   > • Fused `RMSNorm+Q8_0` & `Gate+Up SwiGLU` (`120.2 GFLOP/s` 1T, `1.37×`)
   > • `O(head_dim)` FlashAttention `I8 KV` (`46.9 µs` — 24% faster than F32 KV w/ 4× less RAM!)
   > • Static-liveness zero-alloc arena (`-48.7%` peak RAM) + 271 ns single-latch threadpool
   > • Lossless N-Gram + LayerSkip speculation
3. **Bare-metal & cross-ISA proof**:
   > Verified across the board:
   > • 4,219/4,219 native & ASan/UBSan/LSan checks PASS (0 leaks, 0 TSan data races)
   > • 1,820/1,820 live QEMU `aarch64-sve2` kernel checks PASS
   > • Live QEMU Cortex-M4 & Cortex-M0+ (`-nostdlib`, `7.4 KB` arena peak) match x86-64 AVX2 bit-for-bit (`hash=0x055A04D5`)
4. **30-second try**:
   > Zero-stress setup on Linux, macOS, Windows, Pi, or MCU:
   > ```
   > git clone https://github.com/asmie-ai/asmie.git
   > cd asmie && make demo
   > ```
   > Plus zero-pip Python `ctypes` (`bindings/python/asmie.py`) and header-only C++17 (`bindings/cpp/asmie.hpp`). Star & fork!

### GitHub Release Notes (`v0.1.0` Copy-Paste Ready)

```markdown
## ASMIE v0.1.0 — Bare-Metal Assembly LLM Inference Everywhere

First flagship release of **ASMIE (Assembly Inference Engine)** — a pure-assembly, zero-dependency, freestanding ISO C99 LLM inference engine scaling from **<24 KB Flash Cortex-M microcontrollers** to **671B+ Sparse MoE servers**.

### Verified Highlights
- **6 CPU Architectures / 13 ISA Tiers**: x86_64 (SSE2 / AVX2+FMA+F16C / AVX-512F/BW/VL/VNNI), AArch64 (NEON / FP16 / DotProd / I8MM / SVE2), ARM Cortex-M (M4/M7 DSP `smlad`, M0+ Thumb-1, M55 MVE), RISC-V RVV 1.0, WebAssembly SIMD128, and universal freestanding ISO C99.
- **5 Native Zero-Dependency Model Formats**: `.asmie` v1 (Flash-XIP + CRC32), GGUF v2/v3, SafeTensors, ONNX protobuf (pure C99 wire decoder), and `llama2.c` (bit-identical `0.000e+00` logits across all 5 formats).
- **Verified Hardware Performance (Intel i7-8850H @ 2.60 GHz 6C/12T)**: `gemv_tq1_58_lut` **96.71 / 522.19 GFLOP/s** (1T/6T, peak **574.75**, **84.6×** vs portable), `gemv_q4_k_q8_k` **191.62 GFLOP/s** (6T), `gemv_q4_0_q8_0` **161.42 GFLOP/s** (6T), `gemm_tiled_f32` **65.40 / 343.09 GFLOP/s** (1T/6T, **263.9×**), `flash_attn` `I8 KV` **46.94 µs** (**11.0×**), synthetic 1B\* `TQ1_58` **109.1 tok/s** decode (6T).
- **Verified Bare-Metal MCU Footprint (`-Os -nostdlib`)**: Cortex-M4 `.text = 21,448 B` (`20.95 KB`), Cortex-M0+ `.text = 24,408 B` (`23.84 KB`), total SRAM = `16,320 B` (`15.94 KB`), live-verified bit-exact (`hash=0x055A04D5`).
- **Verification**: **4,219 / 4,219** native & ASan/UBSan/LSan checks PASS, 0 TSan data races, **1,820 / 1,820** live QEMU `aarch64-sve2` kernel checks PASS.
- **Zero-Stress DX**: 1-command `make demo` (**48,889 tok/s**, `0.27 ms` TTFT), `./scripts/install.sh`, `.\scripts\install.ps1`, `pkg-config` (`asmie.pc`), zero-pip Python 3 `ctypes` (`bindings/python/asmie.py`), and header-only C++17 (`bindings/cpp/asmie.hpp`).
```
