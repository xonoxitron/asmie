<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/asmie-banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/asmie-banner-light.svg">
  <img alt="ASMIE: Bare-metal LLM inference on every chip on Earth" src="assets/asmie-banner-dark.svg" width="100%">
</picture>

<br/><br/>

[![CI](https://img.shields.io/github/actions/workflow/status/xonoxitron/asmie/ci.yml?branch=main&style=flat-square&label=CI&labelColor=18181B&color=27272A)](https://github.com/xonoxitron/asmie/actions/workflows/ci.yml)
[![Security](https://img.shields.io/github/actions/workflow/status/xonoxitron/asmie/security.yml?branch=main&style=flat-square&label=Security&labelColor=18181B&color=27272A)](https://github.com/xonoxitron/asmie/actions/workflows/security.yml)
[![Core](https://img.shields.io/badge/Core-Pure%20ASM%20%2B%20C99-FF541F?style=flat-square&labelColor=18181B)](docs/ARCHITECTURE.md)
[![Dependencies](https://img.shields.io/badge/Dependencies-Zero%20Freestanding-27272A?style=flat-square&labelColor=18181B)](docs/ARCHITECTURE.md)
[![Bare-Metal MCU](https://img.shields.io/badge/MCU-%3C24KB%20Flash%20%C2%B7%2014KB%20SRAM-27272A?style=flat-square&labelColor=18181B)](mcu/README.md)
[![Formats](https://img.shields.io/badge/Formats-GGUF%20%C2%B7%20SafeTensors%20%C2%B7%20ONNX%20%C2%B7%20.asmie-27272A?style=flat-square&labelColor=18181B)](include/asmie/asmie_formats.h)
[![License: MIT](https://img.shields.io/badge/License-MIT-27272A?style=flat-square&labelColor=18181B)](LICENSE)

<p>
  <strong>Zero external dependencies.</strong> <strong>Zero <code>malloc()</code> on the inference hot path.</strong><br/>
  Pure hand-tuned assembly microkernels &amp; a freestanding ISO C99 runtime spanning <strong>19 KB Cortex-M4F microcontrollers</strong> to <strong>671B+ Sparse MoE servers</strong>.
</p>

<p>
  <a href="#30-second-quickstart"><strong>30-Second Quickstart</strong></a> ·
  <a href="#14-production-examples"><strong>Examples</strong></a> ·
  <a href="#whats-new-in-v020"><strong>v0.2.0</strong></a> ·
  <a href="#six-arxiv-backed-breakthroughs"><strong>6 Breakthroughs</strong></a> ·
  <a href="#verified-benchmarks--bare-metal-footprint"><strong>Benchmarks</strong></a> ·
  <a href="#universal-model-formats"><strong>Formats</strong></a> ·
  <a href="#comparison"><strong>Comparison</strong></a> ·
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

- **Zero Dependencies, Zero Bloat**: Compiles in seconds with a plain C99 compiler (`gcc`, `clang`, `arm-none-eabi-gcc`, `aarch64-linux-gnu-gcc`, `arm-linux-gnueabihf-gcc`, or MSVC). Zero external libraries: even the ONNX protobuf decoder, SafeTensors JSON parser, GGUF v2/v3 loader, FIPS 180-4 SHA-256 / HMAC-SHA256 engine, BPE/SentencePiece tokenizer, HTTP/SSE & stdio MCP servers, and Python `ctypes` bindings have **zero external dependencies**.
- **Deterministic Zero-`malloc` Execution**: Peak activation RAM, KV cache, constrained-decoding FSMs, and LUT scratchpads are computed *before* execution starts via a formally verified **static-liveness interval-aliasing arena** (`asmie_liveness_plan()` / `asmie_liveness_verify()`).
- **One Engine, Six Orders of Magnitude**: Executes a quantized micro-LLM straight out of **XIP Flash on a 16 KB SRAM ARM Cortex-M0+/M4/M4F** (`-nostdlib`, zero OS, zero libc) *and* streams **671B+ DeepSeek-V3 / Mixtral Sparse MoE** models over `mmap` + `madvise(WILLNEED/DONTNEED)` on multi-core AVX-512/SVE2 servers.
- **Universal Model Compatibility**: Native zero-copy support for **GGUF v2/v3**, **SafeTensors**, **ONNX (`.onnx`)**, **llama2.c (`.bin`)**, and ASMIE's own Flash-XIP, pre-tiled **`.asmie` v1** micro-container (CRC32 + optional SHA-256).

---

## What's New in v0.2.0

`v0.2.0` keeps the `ASMIE_0.1` ABI 100% frozen (via chained `ASMIE_0.2` ELF symbol versioning in `pkg/libasmie.map`) while adding production hardware security, agent-native automation, and full multi-ISA kernel closure with **zero Cortex-M0+ Flash budget regression**:

- **Hardware Control-Flow Integrity (x86-64 CET & AArch64 BTI)**: Automatic `endbr64` + `GNU_PROPERTY_X86_FEATURE_1_AND (IBT | SHSTK)` on hosted x86-64 ELF (`-fcf-protection=full`) and `bti c` + `GNU_PROPERTY_AARCH64_FEATURE_1_AND (BTI)` on hosted AArch64 ELF (`-mbranch-protection=bti`), gated via `readelf -n`.
- **Fail-Closed Host ISA Validation**: `asmie_cpu_check_isa()` and `asmie_kernels_init_checked()` verify requested ISA masks before dispatch (failing closed with `ASMIE_ERR_UNSUPPORTED` + exact missing bits; zero `SIGILL` crashes) alongside `asmie-cli --host-features --json`.
- **Freestanding SHA-256, HMAC-SHA256 Receipts & Atomic Export**: FIPS 180-4 SHA-256 and RFC 2104 HMAC-SHA256 (`src/formats/format_crypto.c`) for model digest pinning (`--verify-sha256`), trailing `.asmie` digests (`ASMIE_FILE_FLAG_HAS_SHA256`), authenticated execution receipts (`--receipt` + `--receipt-key`), and symlink-safe atomic export (`O_CREAT | O_EXCL | O_NOFOLLOW` + `fsync` + `rename`).
- **Confidential Secret Zeroization & Opt-In Linux Sandbox**: Compiler-barrier `asmie_secure_zero()`, `asmie_ct_memeq()`, `asmie_ctx_zeroize()` (`--zeroize`), and irreversible Linux `asmie_sandbox_lock()` (`--sandbox`: `PR_SET_NO_NEW_PRIVS` + `RLIMIT_*` + Landlock read-only FS + `seccomp-bpf`).
- **Zero-Malloc Structured Decoding & Per-Op Cycle Profiler**: Freestanding RFC 8259 JSON FSM (`asmie_grammar_init_json`, `--json-mode`), closed-set ENUM FSM (`asmie_grammar_init_enum`), `asmie_logit_proc_cb`, and opt-in per-op cycle/ns profiling (`asmie_ctx_get_profile()`, `--profile`).
- **Agent-Native DX & Stdio MCP Server**: Strict `--json` CLI output, deterministic `0 / 1 / 2` exit codes, pure C99 JSON-RPC 2.0 stdio MCP server (`examples/13_mcp_stdio_server/`), structured JSON agent (`examples/14_structured_json_agent/`), plus [`llms.txt`](llms.txt), [`AGENTS.md`](AGENTS.md), and [`skills/asmie/SKILL.md`](skills/asmie/SKILL.md).
- **Multi-ISA Kernel Closure & Statistical Benchmark Gating**: New AVX-512 VNNI `Q4_0`/`Q8_0` GEMV + RMSNorm + fused `TQ1_58` SwiGLU; AArch64 NEON FlashAttention + fused `TQ1_58` SwiGLU + DotProd `Q4_K`/`Q6_K`×`Q8_K`; RVV 1.0 `Q4_0` & fused SwiGLU; bounded WASM32 + **WASM64 (Memory64)** SIMD128; `tests/test_isa_parity.c` + `bench_asmie --json --runs N --baseline`.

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

# Run inference with zero-copy mmap, quantized KV cache & lossless N-Gram speculation
asmie-cli --model path/to/model.gguf \
          --prompt "Explain assembly microkernels in one sentence:" \
          --max-tokens 128 --temp 0.7 --top-p 0.9 --kv-dtype i8 --speculative ngram

# Verify SHA-256, enforce JSON output, scrub RAM, lock Linux sandbox & emit HMAC receipt
asmie-cli --model path/to/model.asmie --verify-sha256 <64-hex> \
          --prompt "Return status JSON:" --max-tokens 64 --temp 0 \
          --json-mode --profile --zeroize --sandbox \
          --receipt receipt.json --receipt-key "$ASMIE_RECEIPT_KEY" --json

# Atomically export any loaded model into a 64B-aligned XIP-ready .asmie container with SHA-256
asmie-cli --model path/to/model.gguf --export-asmie model.asmie --export-sha256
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

### Bare-Metal ARM Cortex-M4F, Cortex-M4 & Cortex-M0+ Microcontrollers

```bash
# Build Cortex-M4 (Thumb-2+DSP), Cortex-M4F (hard-float FPv4-SP), & Cortex-M0+ (Thumb-1) ELFs
# and print exact Flash (.text vs XIP model .rodata) & SRAM (.data + .bss) breakdown:
make mcu

# Build standalone static libraries per MCU profile:
make PROFILE=cortex-m4 lib      # Soft-float ARMv7E-M DSP
make PROFILE=cortex-m4f lib     # Hard-float ARMv7E-M FPv4-SP + DSP
make PROFILE=cortex-m0plus lib  # Pure 16-bit ARMv6-M Thumb-1

# Live-execute the exact zero-malloc freestanding MCU firmware on host and real QEMU Cortex-M:
make -C mcu run-sim verify-qemu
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

### Python (`ctypes`, Zero `pip` Dependencies!)

`bindings/python/asmie.py` uses **100% Python 3 standard library `ctypes`** over `libasmie.{so,dylib,dll}`: no `pip install`, no Cython, no NumPy required:

```python
import sys
sys.path.insert(0, "bindings/python")
import asmie

print(asmie.cpu_info())  # Live CPUID/HWCAP ISA telemetry
ok, missing = asmie.check_isa(asmie.ISA_PORTABLE)

with asmie.AsmieModel("model.gguf") as model:
    digest = model.sha256()
    budget = model.estimate_memory(kv_dtype="i8")
    print(f"SHA-256={digest[:16]}... RAM={budget.total_ram_bytes / 1024:.1f} KiB")

    with asmie.AsmieContext(
        model, threads=4, kv_dtype="i8", speculative="ngram",
        zeroize_on_free=True, profile=True
    ) as ctx:
        ctx.generate(
            "Hello ASMIE!",
            max_tokens=64,
            temperature=0.0,
            on_token=lambda _id, piece: print(piece, end="", flush=True),
        )
        print("\nProfile:", ctx.op_profile())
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

## 14 Production Examples

ASMIE ships a **100% auto-testable**, zero-external-dependency suite of **14 mainstream examples** covering every major deployment pattern. Build and live-test all 14 in one command:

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
| **12** | **WASM32 + WASM64 SIMD128 (Node.js & Browser)** | [`examples/12_wasm_browser_node/`](examples/12_wasm_browser_node/) | Live Node.js V8 `wasm_simd128.wat` + `wasm64_simd128.wat` (Memory64) verifier + zero-CDN browser playground |
| **13** | **Zero-Dep Stdio MCP Server** | [`examples/13_mcp_stdio_server/mcp_server.c`](examples/13_mcp_stdio_server/mcp_server.c) | Pure C99 JSON-RPC 2.0 MCP server exposing 5 strict read-only tools (`asmie_info`, `asmie_host_features`, `asmie_estimate_memory`, `asmie_verify_model`, `asmie_generate`), schema rejection & `--sandbox` (`--selftest`) |
| **14** | **Structured JSON Agent & Profiler** | [`examples/14_structured_json_agent/structured_json.c`](examples/14_structured_json_agent/structured_json.c) | Zero-malloc `asmie_grammar_init_json()` & `asmie_grammar_init_enum()`, custom `asmie_logit_proc_cb`, `asmie_ctx_get_profile()`, `asmie_ctx_zeroize()`, and `asmie_io_sha256()` |

See [`examples/README.md`](examples/README.md) for exact build, `curl` SSE, MCP stdio, Python, and CMake commands.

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

ASMIE loads **5 model formats natively** with zero external libraries, auto-detected via `asmie_format_probe()`:

| Format | Extension | Zero-Copy `mmap` / XIP | Supported Architectures & Quantizations |
| :--- | :---: | :---: | :--- |
| **Native `.asmie` v1** | `.asmie` | Direct ROM/Flash XIP + `mmap` | Zero-JSON, CRC32 + optional trailing SHA-256 verified, pre-tiled `TQ1_58_TILE` (`544 B`) & embedded XIP vocab |
| **GGUF v2 / v3** | `.gguf` | Zero-copy `mmap` | LLaMA 1/2/3, Mistral, Qwen2, Gemma, Phi-3, BitNet, DeepSeek MLA, Mixtral MoE (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q4_K`, `Q6_K`, `TQ1_0`, `TQ2_0`) |
| **SafeTensors** | `.safetensors` | Zero-copy `mmap` | HuggingFace weights + companion `config.json` & `tokenizer.json`/`tokenizer.bin` (`F32`, `F16`, `BF16`, `I8`, `U8`) |
| **ONNX** | `.onnx` | Pure C99 wire decoder | Zero-dependency protobuf parser (`ModelProto` -> `GraphProto` -> `TensorProto` initializers + path-validated external data) |
| **llama2.c** | `.bin` | Zero-copy `mmap` | Classic v0 FP32 & v1/v2 `ak42` Q8_0 checkpoints + `tokenizer.bin` |

### Zero-Dependency Converter & MCU Flash Header Generator (`tools/`)

```bash
# Convert GGUF / SafeTensors / ONNX / llama2.c into pre-tiled 1.58-bit TQ1_58 .asmie with SHA-256
python3 tools/convert_to_asmie.py model.gguf -o model_tq158.asmie --dtype tq1_58 --sha256

# Emit a 16-byte-aligned XIP Flash C header ready to #include in bare-metal Cortex-M firmware!
python3 tools/convert_to_asmie.py tiny.gguf -o tiny_tq158.asmie --dtype tq1_58 --align 16 --emit-c-header micro_llm_flash.h
```

---

## Comparison

An honest, engineering-grounded comparison against leading open-source inference engines:

| Capability | **ASMIE (`v0.2`)** | `llama.cpp` | `ONNX Runtime` | `TFLite Micro` | `bitnet.cpp` | `llama2.c` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Core Language** | **Pure ASM + Freestanding C99** | C++17 / C | C++17 | C++17 | C++17 (fork) | Single-file C |
| **External Dependencies** | **Zero** | Low (CMake/stdlib) | Heavy (Protobuf, Eigen, etc.) | Low (FlatBuffers) | Moderate (Python codegen) | Zero (`libc`/`libm`) |
| **Bare-Metal `<24 KB` MCU Flash (`<16 KB` SRAM, `-nostdlib`)** | **Yes (Cortex-M4F, M4 & M0+ verified)** | No | No | Yes (non-LLM focus) | No | Partial (no XIP/KV/quant) |
| **Native 1.58-bit `TQ1_58` Register-LUT (`vpshufb`/`tbl`)** | **Yes (AVX-512/AVX2/NEON/RVV/WASM64/MCU)** | Partial (TQ1/TQ2) | No | No | Yes (x86/ARM) | No |
| **Universal 5-Format Native Loader** | **GGUF, SafeTensors, ONNX, llama2.c, `.asmie`** | GGUF only | ONNX only | `.tflite` only | GGUF only | `.bin` only |
| **Hardware CFI (CET/BTI) + SHA-256 Receipts + Linux Sandbox** | **Yes (built-in)** | No | No | No | No | No |
| **Zero-Malloc JSON/ENUM Grammar + Stdio MCP Server** | **Yes (built-in)** | GBNF (heap) | No | No | Inherited | No |
| **O(`head_dim`) FlashAttention + Sink-Ring Quantized KV** | **Yes (built-in)** | Yes (FlashAttn + Q-KV) | Partial | No | Inherited | No |
| **Lossless Speculative Decoding (N-Gram + LayerSkip + Draft)** | **Yes (built-in)** | Draft / Prompt-lookup | No | No | No | No |
| **Multi-GPU / CUDA / Metal Backends** | CPU / Edge / MCU focus *(v0.2)* | **Yes (CUDA/Metal/Vulkan/SYCL)** | **Yes (CUDA/TRT/DML)** | NPU delegates | CPU focus | No |
| **Zero-`pip` Python `ctypes` + Header-Only C++17/20 Bindings** | **Yes (included)** | Third-party wheels | Heavy wheel | C++ only | Python scripts | No |

> **When to choose ASMIE**: You want maximum CPU/edge/microcontroller efficiency, deterministic zero-`malloc` memory budgets, universal multi-format ingestion without conversion pipelines, sub-24 KB bare-metal deployment, hardware CFI + SHA-256 verification + OS sandboxing, or an auditable assembly microkernel codebase with zero dependency friction.
> **When to choose `llama.cpp` / vLLM**: You need CUDA/ROCm/Vulkan GPU multi-node serving today (ASMIE v0.2 focuses exclusively on bare-metal CPU, edge SoC, WASM32/64, and MCU silicon).

---

## Verified Benchmarks & Bare-Metal Footprint

All numbers below are **100% real hardware measurements** on an **Intel Core i7-8850H** (6C/12T Coffee Lake @ 2.60 GHz, `AVX2 + FMA + F16C`, `gcc 13.3.0 -O3`) and **`arm-none-eabi-gcc 13.2.1` (`-Os -nostdlib --gc-sections`)** with live QEMU execution. Full methodology, statistical CIs, and complete tables live in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) and [`mcu/README.md`](mcu/README.md).

### Decode GEMV Microkernels (`4096 × 4096`)

| Kernel | Weight Format | `portable-c99` (1T) | `x86_64-avx2-fma` (1T) | `x86_64-avx2-fma` (6T) | 6T Eff. BW | AVX2 Speedup (1T / 6T) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`gemv_tq1_58_lut`** | **T-MAC TQ1_58 (2.125 bpw)** | 6.17 GFLOP/s | **96.71 GFLOP/s** | **522.19 GFLOP/s** *(peak 574.75)* | **69.61 GB/s** *(peak 76.62)* | **15.7× / 84.6×** |
| **`gemv_q4_k_q8_k`** | **Q4_K × Q8_K (4.50 bpw)** | 6.44 GFLOP/s | **33.71 GFLOP/s** | **191.62 GFLOP/s** | **53.99 GB/s** | **5.2× / 29.8×** |
| **`gemv_q4_0_q8_0`** | **Q4_0 (4.50 bpw, 0-`vpsignb`)** | 2.51 GFLOP/s | **28.90 GFLOP/s** | **161.42 GFLOP/s** | **45.48 GB/s** | **11.5× / 64.3×** |
| `gemv_q4_k_q8_0` | Q4_K × Q8_0 (4.50 bpw) | 3.89 GFLOP/s | 27.19 GFLOP/s | 136.76 GFLOP/s | 38.53 GB/s | **7.0× / 35.2×** |
| **`gemv_q6_k_q8_k`** | **Q6_K × Q8_K (6.56 bpw)** | 4.02 GFLOP/s | **25.28 GFLOP/s** | **104.08 GFLOP/s** | **42.74 GB/s** | **6.3× / 25.9×** |
| `gemv_q8_0_q8_0` | Q8_0 (8.50 bpw) | 5.10 GFLOP/s | 24.30 GFLOP/s | 70.46 GFLOP/s | 37.47 GB/s | **4.8× / 13.8×** |
| `gemv_f32` | FP32 (32 bpw) | 1.24 GFLOP/s | 9.53 GFLOP/s | 14.79 GFLOP/s | 29.59 GB/s | **7.7× / 11.9×** |

### Prefill Tiled GEMM (`64 × 1024 × 1024`), Fused Ops & Online FlashAttention

| Kernel / Primitive | Baseline (`portable-c99` / Unfused) | ASMIE AVX2 Assembly (1T) | ASMIE AVX2 (6T) | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **`gemm_tiled_f32`** (6×16 FMA + A/B pack) | 1.30 GFLOP/s | **65.40 GFLOP/s** *(78.6% FMA peak)* | **343.09 GFLOP/s** (`0.391 ms`) | **50.3× / 263.9×** |
| **`gemm_tiled_q8_0_q8_0`** (4×3 L1 A-pack) | 5.33 GFLOP/s | **49.41 GFLOP/s** | **209.57 GFLOP/s** (`0.640 ms`) | **9.3× / 39.3×** |
| **`gemm_tiled_q4_0_q8_0`** (4×3 0-`vpsignb`) | 2.48 GFLOP/s | **44.38 GFLOP/s** | **146.66 GFLOP/s** (`0.915 ms`) | **17.9× / 59.1×** |
| **`fused_gate_up_swiglu_tq1_58`** (`2048×4096`) | 87.76 GFLOP/s (unfused AVX2) | **120.15 GFLOP/s** (`0.279 ms`) | - | **1.37×** *(0 temp SRAM)* |
| **`rmsnorm_quant_q8_0`** (`N = 4096`) | 2.628 µs (unfused AVX2) | **2.321 µs** (`15.99 GB/s`) | - | **1.13×** *(24.1× vs port.)* |
| **`flash_attn_head_f32` `I8 KV`** (`hd=128, kv=2048`) | 524.24 µs (portable) | **45.86 µs** *(25% faster than F32 KV!)* | - | **11.4×** *(4× less KV RAM)* |
| **`flash_attn_head_f32` `F32 KV`** (`hd=128, kv=2048`) | 418.66 µs (portable) | **60.91 µs** (`34.43 GB/s`) | - | **6.87×** *(O(`head_dim`) SRAM)* |

### End-to-End LLM Throughput (`x86_64-avx2-fma`, `I8` KV Cache, `bench_asmie --runs 5`)

| Model Scale | Dtype | Decode 1T / 6T (`tok/s`) | Prefill 1T / 6T (`tok/s`) | Deterministic Arena RAM |
| :--- | :--- | ---: | ---: | ---: |
| **Micro-LLM** (`L=4, H=128, V=256`) | `tq1_58_tile` | **34,169.6** (1T) | **39,546.6** (1T) | `164.9 KB` |
| **Small-15M** (`L=6, H=256, V=2048`) | `tq1_58_tile` | **7,524.6 / 13,078.8** | **8,478.6 / 12,392.2** | `435.3 KB` |
| **Small-15M** (`L=6, H=256, V=2048`) | `q4_0` | **2,152.0 / 6,283.2** | **4,053.9 / 10,270.1** | `429.9 KB` |
| **Medium-110M\*** (`12L, H=768`) | `tq1_58_tile` | **510.3 / 1,898.8** | **586.9 / 2,050.5** | `1,123.9 KB` |
| **Medium-110M\*** (`12L, H=768`) | `q4_0` / `q4_k` | **402.0** / **351.9** (6T) | **775.1** / **566.7** (6T) | `1,110-1,118 KB` |
| **LLM-1B\*** (`22L, H=2048`) | `tq1_58_tile` | **34.6 / 110.2** | **43.9 / 179.9** | `1,996.2 KB` |
| **LLM-1B\*** (`22L, H=2048`) | `q4_0` / `q4_k` | **42.7** / **33.4** (6T) | **99.7** / **64.5** (6T) | `1,957-1,979 KB` |

*\* Layer-bench timed on representative layers with real weights and scaled linearly to full depth (`docs/BENCHMARKS.md`). Static-liveness arena aliasing cuts Transformer peak activation RAM by **48.7%** (`40,064 B -> 20,544 B`, formally verified zero overlap). Single-latch 6T threadpool dispatch latency: **271.4 ns** empty / **619.4 ns** short (**2.51×** faster, 0 TSan data races).*

### Bare-Metal ARM Cortex-M4F, M4 & M0+ Verified Footprint (`arm-none-eabi-size`)

Zero OS, zero `libc`, zero `malloc`/`free` symbols: executing a real 2-layer LLaMA/GQA `Q4_0` micro-LLM (`42,480 B` `.asmie` v1) directly out of XIP Flash with an `I8` StreamingLLM sink-ring KV cache (`max_seq=32, sink=4`, bit-exact `hash=0x055A04D5` across host sim, live QEMU Cortex-M4F/M4 `mps2-an386`, live QEMU 16 KB `microbit` Cortex-M0+, and x86-64 AVX2 `asmie-cli`):

| Target MCU ELF | Active ASM Backend | Engine `.text` (Flash) | XIP Model Flash | Total Static SRAM (`.data+.bss`) | Runtime Arena Peak | Gate |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`asmie_cm4f.elf`** (Cortex-M4F, Hard-Float FPv4-SP) | `arm-cortex-m4f-dsp` | **19,264 B** (`18.81 KB`) | `42,480 B` | **14,576 B** (`14.23 KB`) | **7,152 B** | **PASS** (`<24 KB` / `<16 KB`) |
| **`asmie_cm4.elf`** (Cortex-M4, Thumb-2+DSP) | `arm-cortex-m4-dsp` | **20,996 B** (`20.50 KB`) | `42,480 B` | **14,576 B** (`14.23 KB`) | **7,152 B** | **PASS** (`<24 KB` / `<16 KB`) |
| **`asmie_cm0plus.elf`** (Cortex-M0+, Thumb-1) | `arm-cortex-m0plus-thumb1` | **24,404 B** (`23.83 KB`) | `42,480 B` | **14,576 B** (`14.23 KB`) | **7,152 B** | **PASS** (`<24 KB` / `<16 KB`) |

### 14-Gate `v0.2.0` Production Verification & Security Audit Summary

- **Sanitizers & Valgrind Memcheck**: **6,845 / 6,845** checks across all 6 C suites (`test_kernels` 4,212 + `test_runtime` 562 + `test_formats` 201 + `test_fuzz_security` 579 + `test_diff_fuzz` 127 + `test_isa_parity` 1,164) pass under `native`, ASan+UBSan+LSan (**0 errors, 0 leaks**), ThreadSanitizer (**0 data races** across 6T shared-model torture), and **Valgrind Memcheck** (**0 memory errors, 0 bytes leaked** across all 6 test binaries, `asmie-cli`, `http_server`, `mcp_server`, and `structured_json`).
- **Hardware CFI, Static Analysis & Binary Hardening (`make audit`)**: **0 warnings/errors** under GCC `-fanalyzer`, `cppcheck`, and `shellcheck`; **x86-64 CET (`IBT, SHSTK`)** on `libasmie.so` & `asmie-cli`, **AArch64 `BTI`** on **33/33** ASMIE `.c`/`.S` objects, **FULL RELRO (`GNU_RELRO` + `BIND_NOW`), `GNU_STACK RW` (NX), PIE (`DYN`), 0 `TEXTREL`, and strictly 76 chained `ASMIE_0.1` + `ASMIE_0.2` public symbols (0 leaks)**.
- **Multi-Architecture Live Emulation**: Live QEMU **AArch64** **5,087 / 5,087** (`-cpu max` + `cortex-a53` 825/825 + `neoverse-n1` 1,152/1,152, 0 SIGILL), live QEMU **ARMv7-A** **4,118 / 4,118** (`armv7a-neon-dsp`), pure freestanding `PROFILE=portable` (`0` unresolved libc/libm symbols), live QEMU **Cortex-M4F/M4/M0+** (incl. 16 KB `microbit`, `hash=0x055A04D5`), and live **Node.js V8 WASM32 + WASM64 (Memory64) SIMD128** (**14 / 14 exports PASS**).
- **14/14 Mainstream Examples, Statistical Benchmarks & E2E DX**: `make test-examples` (**14/14 PASS**), `bash tests/test_e2e_dx.sh` (**7/7 gates PASS**), out-of-tree CMake+Ninja+CTest (**115/115 targets, 6/6 suites PASS**), statistical `bench_asmie --runs 5 --json --baseline`, and 1-command `make demo` (**54,311.3 tok/s** decode, `0.28 ms` TTFT). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for the complete 14-gate table.

Reproduce every measurement on your own machine:

```bash
make bench                  # Microkernel GFLOP/s, GB/s & statistical bootstrap CI (--json / --baseline)
make mcu                    # Bare-metal Cortex-M4F, M4 & M0+ ELFs + arm-none-eabi-size report
make PROFILE=sanitize test  # Full ASan + UBSan + LSan numerical, format, parity & fuzz audit
make audit                  # 9-target header ABI, GCC -fanalyzer, cppcheck, shellcheck & ELF CET/BTI hardening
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
| `--kv-dtype <dtype>` | KV cache precision: `f32`, `f16`, `i8`, `q8_0`, `q4_0` | `f32` |
| `--sink-len <N>`, `--ring-cap <N>` | StreamingLLM attention-sink count & total KV cache capacity | `0` (linear), model max |
| `--speculative <mode>` | Lossless speculative decoding: `off`, `ngram`, `layerskip`, `draft` | `off` |
| `--draft-model <path>` | External draft model path (for `--speculative draft`) | *(off)* |
| `--draft-k <N>`, `--draft-layer <N>` | Speculative draft length & LayerSkip early-exit layer | `4`, `auto` |
| `--json` | Emit strict machine-readable JSON for `--info`, `--host-features`, generation, export, or `--profile` | *(off)* |
| `--json-mode` | Enforce valid RFC 8259 JSON output via zero-malloc `asmie_grammar_t` FSM | *(off)* |
| `--verify-sha256 <64-hex>` | Verify model SHA-256 digest (constant-time) before loading; fail closed on mismatch | *(off)* |
| `--receipt <path>`, `--receipt-key <secret>` | Write canonical `asmie-receipt-v1` JSON receipt (optional HMAC-SHA256 via flag or `ASMIE_RECEIPT_KEY`) | *(off)* |
| `--profile`, `--zeroize`, `--sandbox` | Collect per-op cycle/ns profile, scrub sensitive RAM on exit, or lock Linux seccomp+Landlock sandbox | *(off)* |
| `--export-asmie <out.asmie>`, `--export-sha256` | Atomically pack loaded model into XIP-ready `.asmie` v1 (with optional trailing SHA-256) | *(off)* |
| `--no-mmap`, `--stream`, `--no-fused` | Disable `mmap`, enable out-of-core layer streaming, or disable fused ops | *(off)* |
| `--config <json>`, `--tokenizer <path>` | Optional companion `config.json` / `tokenizer.{json,bin}` | *(auto-discovered)* |
| `--host-features`, `--info`, `-v/--version`, `-h/--help` | Print host CPU ISA feature matrix, model RAM budget, version, or usage | - |

---

## Repository Map

```text
asmie/
├── include/asmie/          # 7 strictly acyclic, 100% freestanding ISO C99 public headers (v0.2.0)
├── src/
│   ├── kernels/
│   │   ├── common/         # Unified ELF/Mach-O/PE-COFF + CET/BTI asm_macros.inc & fail-closed dispatcher
│   │   ├── portable/       # Zero-libc ISO C99 reference & numerical oracle (every kops slot)
│   │   ├── x86_64/         # SSE2, AVX2+FMA+F16C, AVX-512F/BW/VL/VNNI, CPUID & spin barrier (CET)
│   │   ├── aarch64/        # NEON, FP16, DotProd (sdot), I8MM (smmla) & SVE2 VLA assembly (BTI)
│   │   ├── arm_mcu/        # ARMv7-A NEON, Cortex-M4/M4F/M7 DSP (smlad), M0+ Thumb-1 & M55 Helium
│   │   ├── riscv/          # RV64GC + RVV 1.0 vector-length-agnostic assembly
│   │   └── wasm/           # WebAssembly WASM32 & WASM64 (Memory64) SIMD128 (.wat + C bridge)
│   ├── platform/           # CPU probe, XIP/mmap IO, threadpool, secure_zero/ct_memeq, Linux sandbox
│   ├── core/               # Static-liveness arena, sink-ring KV, tokenizer, sampler, zero-malloc grammar
│   ├── formats/            # Zero-dep loaders (.asmie/GGUF/SafeTensors/ONNX/llama2.c) & SHA-256/HMAC
│   ├── runtime/            # Universal forward graph, per-op profiler & speculative decoding engine
│   └── cli/                # Agent-native asmie-cli (--json, receipts, sandbox, exit codes 0/1/2)
├── mcu/                    # Bare-metal Cortex-M4F, M4 & M0+ firmware, linker scripts & QEMU harness
├── examples/               # 14 mainstream production examples (HTTP/SSE, MCP, JSON Agent, Chat, RAG, RTOS, Py/C++/WASM64)
├── bindings/
│   ├── python/asmie.py     # Zero-pip Python 3 stdlib ctypes binding (v0.2.0, 48/48 ABI checks)
│   └── cpp/asmie.hpp       # Header-only C++17/C++20 RAII binding (v0.2.0)
├── pkg/                    # pkg-config manifest (asmie.pc.in) & chained ELF version script (libasmie.map)
├── tools/ & scripts/       # Zero-dep convert_to_asmie.py (--sha256/--emit-c-header) & 1-line installers
├── tests/ & benchmarks/    # 6 verification/fuzz/parity suites & statistical CI hardware benchmarks
├── assets/                 # Swiss Architectural Silicon dark/light SVGs & lossless studio PNGs
├── docs/                   # Architecture, arXiv Research, ISA Spec, Benchmarks, Porting & Brand
└── llms.txt, AGENTS.md, skills/asmie/SKILL.md  # Agent-native discovery & operational manifests
```

---

## Documentation

| Document | Contents |
| :--- | :--- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Frozen ABI, header DAG, memory hierarchy, `.asmie` v1 XIP spec, v0.2.0 security & MCU/671B scaling |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Verified 2015-2026 arXiv literature review, overflow proofs & exact math for all 6 breakthroughs |
| [`docs/ISA_MICROKERNELS.md`](docs/ISA_MICROKERNELS.md) | Cross-ABI register maps, `<= 6`-arg contract & instruction blueprints across all 6 ISAs |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Reproducible hardware microkernel, statistical CI & multi-platform verification benchmarks |
| [`docs/PORTING.md`](docs/PORTING.md) | Port ASMIE to a new CPU ISA, OS, or microcontroller in under an hour |
| [`mcu/README.md`](mcu/README.md) | Bare-metal Cortex-M4F, Cortex-M4 & Cortex-M0+ Flash/SRAM tables & QEMU flashing guide |
| [`examples/README.md`](examples/README.md) | 14 mainstream production examples (OpenAI HTTP/SSE, MCP stdio, Structured JSON, Chat, RAG, RTOS, Python, C++, WASM64) |
| [`llms.txt`](llms.txt) / [`AGENTS.md`](AGENTS.md) / [`skills/asmie/SKILL.md`](skills/asmie/SKILL.md) | Agent-native index, engineering contract & operational skill reference |
| [`docs/BRAND_AND_SEO.md`](docs/BRAND_AND_SEO.md) | Visual identity, palette, GitHub metadata & launch playbook |
| [`SECURITY.md`](SECURITY.md) | Threat model, hardware CFI, SHA-256 integrity, Linux sandbox, HTTP/MCP security & private disclosure |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Contribution workflow, verification checklist & coding invariants |

---

## Contributing & License

Contributions of new ISA microkernels, architecture support, MCU optimizations, examples, and benchmarks are warmly welcomed. See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`AGENTS.md`](AGENTS.md), and [`docs/PORTING.md`](docs/PORTING.md) to get started.

Security issues should be reported privately via [GitHub Private Vulnerability Reporting](https://github.com/xonoxitron/asmie/security/advisories/new) per [`SECURITY.md`](SECURITY.md). Community interactions follow our [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

**ASMIE** is released under the **[MIT License](LICENSE)**.
