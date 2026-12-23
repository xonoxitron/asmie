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
[![Bare-Metal MCU](https://img.shields.io/badge/Nano--MCU-2.9KB%20Flash%20%C2%B7%201.5KB%20SRAM-FF541F?style=flat-square&labelColor=18181B)](mcu/README.md)
[![Formats](https://img.shields.io/badge/Formats-GGUF%20%C2%B7%20SafeTensors%20%C2%B7%20ONNX%20%C2%B7%20.asmie%20%C2%B7%20ASMN-27272A?style=flat-square&labelColor=18181B)](include/asmie/asmie_formats.h)
[![License: MIT](https://img.shields.io/badge/License-MIT-27272A?style=flat-square&labelColor=18181B)](LICENSE)

<p>
  <strong>Zero external dependencies.</strong> <strong>Zero <code>malloc()</code> on the inference hot path.</strong><br/>
  Pure hand-tuned assembly microkernels &amp; a freestanding ISO C99 runtime spanning <strong>2.9 KB Flash / 1.5 KB SRAM Nano-MCUs</strong> to <strong>671B+ Sparse MoE servers</strong>.
</p>

<p>
  <a href="#pick-your-best-model-in-10-seconds"><strong>10-Second Model Picker</strong></a> ·
  <a href="#30-second-quickstart"><strong>Quickstart</strong></a> ·
  <a href="#whats-new-in-v030"><strong>v0.3.0</strong></a> ·
  <a href="#22-production-examples"><strong>22 Examples</strong></a> ·
  <a href="#asmie-nano-sub-3-kb-flash--sub-2-kb-sram-mcus--cellular-iot"><strong>Nano-MCU &amp; IoT</strong></a> ·
  <a href="#verified-benchmarks--bare-metal-footprint"><strong>Benchmarks</strong></a> ·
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

- **Zero Dependencies, Zero Bloat**: Compiles in seconds with a plain C99 compiler (`gcc`, `clang`, `arm-none-eabi-gcc`, `aarch64-linux-gnu-gcc`, `arm-linux-gnueabihf-gcc`, or MSVC). Zero external libraries: even the ONNX protobuf decoder, SafeTensors JSON parser, GGUF v2/v3 loader, FIPS 180-4 SHA-256 / HMAC-SHA256 engine, BPE/SentencePiece tokenizer, OpenAI + Ollama HTTP/SSE sidecar, stdio MCP server, model picker (`asmie-up`), and all 5 language SDKs (Python, C++, Node/Bun/Deno, Go, Rust) have **zero external dependencies**.
- **Deterministic Zero-`malloc` Execution**: Peak activation RAM, KV cache, constrained-decoding FSMs, embeddings, and LUT scratchpads are computed *before* execution starts via a formally verified **static-liveness interval-aliasing arena** (`asmie_liveness_plan()` / `asmie_liveness_verify()`).
- **One Engine, Seven Orders of Magnitude**: Executes a zero-float ternary Transformer in **2,896 B Flash `.text` and 1,528 B SRAM** (`ASMIE-NANO` on Cortex-M0+/M3/M4, ATmega328P, $0.10 CH32V003, nRF9160 cellular modems, ESP32-C3), runs full-float micro-LLMs in **19.3 KB Flash / 14.2 KB SRAM**, *and* streams **671B+ DeepSeek-V3 / Mixtral Sparse MoE** models over `mmap` + `madvise(WILLNEED/DONTNEED)` on multi-core AVX-512/SVE2 servers.
- **Universal Model Compatibility**: Native zero-copy support for **GGUF v2/v3**, **SafeTensors**, **ONNX (`.onnx`)**, **llama2.c (`.bin`)**, Flash-XIP pre-tiled **`.asmie` v1** (CRC32 + SHA-256), and ultra-compact **`ASMN` (`ASMIE-NANO`)** 2-bit ternary Flash blobs (`<3 KB`).

---

## Pick Your Best Model in 10 Seconds

Don't guess which model or quantization fits your chip. **`asmie-up`** (`scripts/asmie-up` / `scripts/asmie-up.ps1`, zero `pip` deps) probes your exact CPU ISA, RAM, and target tier against ASMIE's curated 14-model catalog (`tools/model_catalog.json`) and launches local inference or a drop-in OpenAI + Ollama API sidecar in one command:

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

## What's New in v0.3.0

`v0.3.0` keeps `ASMIE_0.1` and `ASMIE_0.2` 100% ABI-frozen (chained `ASMIE_0.3` in `pkg/libasmie.map` with **87 exported `ASMIE_API` symbols**) while unlocking sub-3 KB microcontrollers, cellular IoT modems, one-command model onboarding, production OpenAI/Ollama deployment, native embeddings, and 5 zero-dependency language SDKs:

- **ASMIE-NANO Sub-3 KB Flash / Sub-2 KB SRAM Zero-Float Engine (`include/asmie/asmie_nano.h`, `src/nano/asmie_nano.c`)**: Pure fixed-point `int8`/`int32` Transformer with 2-bit packed ternary `TQ2` (4 trits/byte, zero-multiply Thumb-1 `arm_cm0plus_nano.S` `268 B` & Thumb-2 DSP `arm_cm4_nano.S` `296 B`) and `Q4` weights, Harvard `PROGMEM` XIP Flash support, CRC32 integrity, and live QEMU `-icount` verification across Cortex-M0+ (`2,956 B`), 8 KB SRAM Cortex-M3 (`2,896 B`), and Cortex-M4 (`2,952 B`, `1,528 B` SRAM, up to **825 tok/s @ 64 MHz**). Includes ready-to-flash board targets (`mcu/targets/`) for **ATmega328P**, **$0.10 CH32V003 RV32EC**, **nRF9160 Cellular Modem (Zephyr)**, and **ESP32-C3 (ESP-IDF)**.
- **One-Command Model Bootstrapper (`asmie-up`) & 14-Model Curated Catalog**: Zero-pip `tools/asmie_up.py` + `tools/model_catalog.json` (`doctor`, `catalog`, `recommend`, `pull`, `run`, `serve`, `wizard`, `--selftest` 76/76) plus `tools/convert_to_asmie.py --export-nano --emit-nano-header` emitting bit-exact `ASMN` blobs and `PROGMEM` C headers across all 5 input formats.
- **Zero-Malloc Embeddings API & CLI (`asmie_ctx_get_embedding`, `--embed`, `--nano-bench`)**: Static-arena L2-normalized post-final-norm embeddings (`0 B` MCU delta, securely zeroized via `asmie_ctx_zeroize()`), powering local Int8 hybrid RAG and OpenAI `/v1/embeddings`.
- **8 New Trending Examples (22 Total) & Production Deployment Stack (`deploy/`)**: Cellular IoT Modem AT-command coprocessor (`15`), 2 KB SRAM Nano-MCU edge anomaly engine (`16`), Industrial RTOS CAN-FD/BLE/Modbus node (`17`), Agentic ReAct tool-calling with hash-chained HMAC receipts (`18`), Local Int8+BM25+RRF Hybrid RAG (`19`), Multi-Tenant Zeroize Adapter Router (`20`), Edge-Cloud Hybrid Speculative Inference (`21`), and Drop-In **OpenAI + Ollama + Prometheus Sidecar** (`22`) with hardened `deploy/{Dockerfile,docker-compose.yml,k8s-sidecar.yaml,asmie-sidecar.service}`.
- **Zero-Dependency Polyglot SDK Ecosystem (6 Languages)**: Upgraded `bindings/python/asmie.py` (`0.3.0`) & `bindings/cpp/asmie.hpp` (`0.3.0`), plus brand-new zero-dep SDKs for **Node.js / Bun / Deno** (`bindings/node/`, ESM + TypeScript + direct WASM32/WASM64 SIMD128 bridge), **Go** (`bindings/go/`, race-free `cgo`), and **Rust** (`bindings/rust/`, `#![no_std]` nano + RAII auto-zeroize `Drop`).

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

# Run inference with zero-copy mmap, quantized KV cache & lossless N-Gram speculation
asmie-cli --model path/to/model.gguf \
          --prompt "Explain assembly microkernels in one sentence:" \
          --max-tokens 128 --temp 0.7 --top-p 0.9 --kv-dtype i8 --speculative ngram

# Verify SHA-256, enforce JSON output, scrub RAM, lock Linux sandbox & emit HMAC receipt
asmie-cli --model path/to/model.asmie --verify-sha256 <64-hex> \
          --prompt "Return status JSON:" --max-tokens 64 --temp 0 \
          --json-mode --profile --zeroize --sandbox \
          --receipt receipt.json --receipt-key "$ASMIE_RECEIPT_KEY" --json

# Extract L2-normalized embeddings for local RAG or /v1/embeddings
asmie-cli --model path/to/model.gguf --prompt "bare-metal assembly" --embed --json

# Run the built-in <2 KB SRAM / <3 KB Flash ASMIE-NANO benchmark (zero model download)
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

All 5 language bindings ship with **zero external package dependencies** (`0 pip`, `0 npm`, `0 go.sum`, `0 crates.io`):

- **Python 3 (`bindings/python/asmie.py`)**: Pure stdlib `ctypes` (`AsmieModel`, `AsmieContext`, `embed()`, `AsmieGrammar`, `AsmieNanoModel`/`AsmieNanoContext`, SHA-256/HMAC, profiler, sandbox).
- **C++17 / C++20 (`bindings/cpp/asmie.hpp`)**: Header-only move-only RAII (`Model`, `Context`, `get_embedding()`, `Grammar`, `NanoModel`/`NanoContext`, Valgrind 0 leaks).
- **Node.js / Bun / Deno (`bindings/node/`)**: Zero-npm ESM + TypeScript (`asmie.mjs`, `asmie.d.ts`) wrapping `asmie-cli --json` (`generate`, `stream`, `embed`, `nanoBench`) **plus** a direct WASM32/WASM64 SIMD128 kernel bridge (`node bindings/node/test_node.mjs` 10/10, `bun bindings/node/test_node.mjs` 10/10).
- **Go (`bindings/go/`)**: Zero-dep `cgo` binding directly linking `libasmie` (streaming callbacks, embeddings, JSON/enum grammar, `ASMIE-NANO`, `go test -race` 0 data races).
- **Rust (`bindings/rust/`)**: Zero-crate safe RAII wrapper with `Drop` auto-zeroization and **`#![no_std]`** support for `ffi` + `nano` (`cargo clippy --no-default-features -- -D warnings` 0 warnings, Valgrind 0 leaks).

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

## 22 Production Examples

ASMIE ships a **100% auto-testable**, zero-external-dependency suite of **22 mainstream production examples** spanning 2 KB SRAM microcontrollers, cellular IoT modems, industrial RTOS buses, local hybrid RAG, multi-tenant confidentiality, edge-cloud hybrid speculation, and a drop-in OpenAI + Ollama sidecar. Build and live-test all 22 in one command:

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
| **22** | **OpenAI + Ollama + Prometheus Production Sidecar** | [`examples/22_ollama_openai_sidecar/asmie_sidecar.py`](examples/22_ollama_openai_sidecar/asmie_sidecar.py) | Zero-pip Python 3 stdlib server exposing `/v1/*` (chat SSE, JSON mode, tool envelopes, `/v1/embeddings`), `/api/*` (Ollama NDJSON), `/healthz`, `/readyz`, `/metrics` + `deploy/` (`--selftest` 16/16) |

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
# Convert GGUF / SafeTensors / ONNX / llama2.c into pre-tiled 1.58-bit TQ1_58 .asmie with SHA-256
python3 tools/convert_to_asmie.py model.gguf -o model_tq158.asmie --dtype tq1_58 --sha256

# Emit a 16-byte-aligned XIP Flash C header ready to #include in bare-metal Cortex-M firmware
python3 tools/convert_to_asmie.py tiny.gguf -o tiny_tq158.asmie --dtype tq1_58 --align 16 --emit-c-header micro_llm_flash.h

# Export an ASMN zero-float Nano blob + Harvard PROGMEM C header (<3 KB Flash / <2 KB SRAM)
python3 tools/convert_to_asmie.py tiny.gguf --export-nano tiny_nano.asmn --nano-fmt tq2 --emit-nano-header nano_model_flash.h
```

---

## Comparison

An honest, engineering-grounded comparison against leading open-source inference engines:

| Capability | **ASMIE (`v0.3`)** | `llama.cpp` | `ONNX Runtime` | `TFLite Micro` | `bitnet.cpp` | `llama2.c` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Core Language** | **Pure ASM + Freestanding C99** | C++17 / C | C++17 | C++17 | C++17 (fork) | Single-file C |
| **External Dependencies** | **Zero** | Low (CMake/stdlib) | Heavy (Protobuf, Eigen, etc.) | Low (FlatBuffers) | Moderate (Python codegen) | Zero (`libc`/`libm`) |
| **Bare-Metal Sub-3 KB Nano-MCU (`<2 KB` SRAM) & Full MCU (`<24 KB`)** | **Yes (6 live QEMU ELFs verified)** | No | No | Yes (non-LLM focus) | No | Partial (no XIP/KV/quant) |
| **Native 1.58-bit `TQ1_58` Register-LUT (`vpshufb`/`tbl`)** | **Yes (AVX-512/AVX2/NEON/RVV/WASM64/MCU)** | Partial (TQ1/TQ2) | No | No | Yes (x86/ARM) | No |
| **Universal 6-Format Native Loader** | **GGUF, SafeTensors, ONNX, llama2.c, `.asmie`, `ASMN`** | GGUF only | ONNX only | `.tflite` only | GGUF only | `.bin` only |
| **Hardware CFI (CET/BTI) + SHA-256 Receipts + Linux Sandbox** | **Yes (built-in)** | No | No | No | No | No |
| **Zero-Malloc JSON/ENUM Grammar + Stdio MCP + OpenAI/Ollama Sidecar** | **Yes (built-in)** | GBNF + HTTP | No | No | Inherited | No |
| **O(`head_dim`) FlashAttention + Sink-Ring Quantized KV** | **Yes (built-in)** | Yes (FlashAttn + Q-KV) | Partial | No | Inherited | No |
| **Lossless Speculative Decoding (N-Gram + LayerSkip + Draft)** | **Yes (built-in)** | Draft / Prompt-lookup | No | No | No | No |
| **Multi-GPU / CUDA / Metal Backends** | CPU / Edge / MCU focus *(v0.3)* | **Yes (CUDA/Metal/Vulkan/SYCL)** | **Yes (CUDA/TRT/DML)** | NPU delegates | CPU focus | No |
| **Zero-Dep Polyglot SDKs (C99/C++/Python/Node/Go/Rust)** | **Yes (all 6 included)** | Third-party wrappers | Heavy wheels | C++ only | Python scripts | No |

> **When to choose ASMIE**: You want maximum CPU/edge/microcontroller efficiency (down to 2.9 KB Flash / 1.5 KB SRAM), deterministic zero-`malloc` memory budgets, universal multi-format ingestion, drop-in OpenAI/Ollama/MCP serving, hardware CFI + SHA-256 verification + OS sandboxing, or zero-dep polyglot SDKs.
> **When to choose `llama.cpp` / vLLM**: You need CUDA/ROCm/Vulkan GPU multi-node serving today (ASMIE v0.3 focuses exclusively on bare-metal CPU, edge SoC, cellular IoT, WASM32/64, and MCU silicon).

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

### Bare-Metal ARM Cortex-M Verified Footprint (`arm-none-eabi-size` + Live QEMU)

Zero OS, zero `libc`, zero `libgcc` (Nano), zero `malloc`/`free` symbols across **6 live QEMU-verified ELFs**: 3 **ASMIE-NANO** zero-float ELFs (`<3 KB` `.text`, `<2 KB` SRAM, bit-exact `hash=0x3031887E` across `microbit`, 8 KB SRAM `lm3s811evb`, `mps2-an386`, and host sim) and 3 **Full-Float** ELFs (`<24 KB` `.text`, `<16 KB` SRAM, bit-exact `hash=0x055A04D5`):

| Target MCU ELF | Active ASM Backend | Engine `.text` (Flash) | XIP Model Flash | Static SRAM (`.data+.bss`) | QEMU Cycles / Speed (@ 64 MHz) | Gate |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **`asmie_nano_cm3_8k.elf`** (8 KB `lm3s811evb` M3) | `nano-cm3-thumb1-tq2` | **2,896 B** (`2.83 KB`) | `2,416 B` | **1,528 B** (`1.49 KB`) | `84,745 cyc/tok` (**755 tok/s**) | **PASS** (`<3 KB` / `<2 KB`) |
| **`asmie_nano_cm4.elf`** (`mps2-an386` M4 DSP) | `nano-cm4-dsp-tq2` | **2,952 B** (`2.88 KB`) | `2,416 B` | **1,528 B** (`1.49 KB`) | `77,562 cyc/tok` (**825 tok/s**) | **PASS** (`<3 KB` / `<2 KB`) |
| **`asmie_nano_cm0plus.elf`** (`microbit` M0+) | `nano-cm0plus-thumb1-tq2` | **2,956 B** (`2.89 KB`) | `2,416 B` | **1,528 B** (`1.49 KB`) | `98,039 cyc/tok` (**652 tok/s**) | **PASS** (`<3 KB` / `<2 KB`) |
| **`asmie_cm4f.elf`** (Cortex-M4F Hard-Float) | `arm-cortex-m4f-dsp` | **19,304 B** (`18.85 KB`) | `42,480 B` | **14,576 B** (`14.23 KB`) | `1,223,570 cyc` (3.73× FPU) | **PASS** (`<24 KB` / `<16 KB`) |
| **`asmie_cm4.elf`** (Cortex-M4 Thumb-2+DSP) | `arm-cortex-m4-dsp` | **21,032 B** (`20.54 KB`) | `42,480 B` | **14,576 B** (`14.23 KB`) | `4,563,970 cyc` (soft-float) | **PASS** (`<24 KB` / `<16 KB`) |
| **`asmie_cm0plus.elf`** (Cortex-M0+ Thumb-1) | `arm-cortex-m0plus-thumb1` | **24,388 B** (`23.82 KB`) | `42,480 B` | **14,576 B** (`14.23 KB`) | `hash=0x055A04D5` bit-exact | **PASS** (`<24 KB` / `<16 KB`) |

### 16-Gate `v0.3.0` Production Verification & Security Audit Summary

- **Sanitizers & Valgrind Memcheck**: **6,966 / 6,966** checks across all **7 C test suites** (`test_kernels` 4,212 + `test_runtime` 562 + `test_formats` 201 + `test_fuzz_security` 579 + `test_diff_fuzz` 127 + `test_isa_parity` 1,164 + `test_nano` 121) pass under `native`, ASan+UBSan+LSan (**0 errors, 0 leaks**), ThreadSanitizer (**0 data races**), and **Valgrind Memcheck** (**0 memory errors, 0 bytes leaked** across all 7 test binaries, `asmie-cli`, and C/C++ examples).
- **Hardware CFI, Static Analysis & Binary Hardening (`make audit`)**: **9/9** `check-headers` (8 headers incl. `asmie_nano.h`), **0 warnings/errors** under GCC `-fanalyzer`, `cppcheck`, and `shellcheck`; **x86-64 CET (`IBT, SHSTK`)** on `libasmie.so` & `asmie-cli`, **AArch64 `BTI`**, **FULL RELRO (`GNU_RELRO` + `BIND_NOW`), `GNU_STACK RW` (NX), PIE (`DYN`), 0 `TEXTREL`, and strictly 87 chained `ASMIE_0.1` + `ASMIE_0.2` + `ASMIE_0.3` public symbols (0 leaks)**.
- **Multi-Architecture Live Emulation**: Live QEMU **AArch64** **5,208 / 5,208** (`-cpu max` + `cortex-a53` 825/825 + `neoverse-n1` 1,152/1,152), live QEMU **ARMv7-A** **4,239 / 4,239** (incl. `arm_cm4_nano.S`), pure freestanding `PROFILE=portable` (`315` internal symbols, `0` unresolved libc/libm symbols), **6/6 live QEMU Cortex-M ELFs** (`3` Nano + `3` Full-Float), and **Node.js v25 (`14/14`) + Bun (`7/7`) WASM32+WASM64 SIMD128**.
- **22/22 Examples, 5 Polyglot SDKs & E2E DX**: `make test-examples` (**22/22 PASS**), `tests/test_e2e_dx.sh` (**10/10 gates PASS**), `./scripts/asmie-up --selftest` (**76/76 PASS**), **5 zero-dep language SDKs** (Python `0.3.0`, C++17/20, Node/Bun `10/10`, Go `-race` `3/3`, Rust `#![no_std]`+`std` `3/3`), out-of-tree CMake+Ninja+CTest (**133/133 targets, 7/7 CTest PASS**), and `make demo` (**52,739.7 tok/s** decode, `0.30 ms` TTFT). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for the complete 16-gate matrix.

Reproduce every measurement on your own machine:

```bash
make bench                  # Microkernel GFLOP/s, GB/s & statistical bootstrap CI (--json / --baseline)
make mcu && make mcu-nano   # All 6 bare-metal Cortex-M ELFs (Full + <3 KB Nano) + arm-none-eabi-size
make PROFILE=sanitize test  # Full ASan + UBSan + LSan numerical, format, parity, nano & fuzz audit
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
| `--embed`, `--nano-bench` | Emit L2-normalized prompt embedding (`--json` supported) or run built-in `<2 KB` SRAM `ASMIE-NANO` benchmark | *(off)* |
| `--export-asmie <out.asmie>`, `--export-sha256` | Atomically pack loaded model into XIP-ready `.asmie` v1 (with optional trailing SHA-256) | *(off)* |
| `--no-mmap`, `--stream`, `--no-fused` | Disable `mmap`, enable out-of-core layer streaming, or disable fused ops | *(off)* |
| `--config <json>`, `--tokenizer <path>` | Optional companion `config.json` / `tokenizer.{json,bin}` | *(auto-discovered)* |
| `--host-features`, `--info`, `-v/--version`, `-h/--help` | Print host CPU ISA feature matrix, model RAM budget, version, or usage | - |

---

## Repository Map

```text
asmie/
├── include/asmie/          # 8 strictly acyclic, freestanding ISO C99 public headers (incl. asmie_nano.h, v0.3.0)
├── src/
│   ├── kernels/
│   │   ├── common/         # Unified ELF/Mach-O/PE-COFF + CET/BTI asm_macros.inc & fail-closed dispatcher
│   │   ├── portable/       # Zero-libc ISO C99 reference & numerical oracle (every kops slot)
│   │   ├── x86_64/         # SSE2, AVX2+FMA+F16C, AVX-512F/BW/VL/VNNI, CPUID & spin barrier (CET)
│   │   ├── aarch64/        # NEON, FP16, DotProd (sdot), I8MM (smmla) & SVE2 VLA assembly (BTI)
│   │   ├── arm_mcu/        # ARMv7-A NEON, Cortex-M4/M4F/M7 DSP, M0+ Thumb-1 & Nano Thumb-1/2 (268 B / 296 B)
│   │   ├── riscv/          # RV64GC + RVV 1.0 vector-length-agnostic assembly
│   │   └── wasm/           # WebAssembly WASM32 & WASM64 (Memory64) SIMD128 (.wat + C bridge)
│   ├── nano/               # ASMIE-NANO pure fixed-point zero-float engine (<3 KB Flash / <2 KB SRAM)
│   ├── platform/           # CPU probe, XIP/mmap IO, threadpool, secure_zero/ct_memeq, Linux sandbox
│   ├── core/               # Static-liveness arena, sink-ring KV, tokenizer, sampler, zero-malloc grammar
│   ├── formats/            # Zero-dep loaders (.asmie/GGUF/SafeTensors/ONNX/llama2.c) & SHA-256/HMAC
│   ├── runtime/            # Universal forward graph, L2 embeddings, per-op profiler & speculative decoding
│   └── cli/                # Agent-native asmie-cli (--json, --embed, --nano-bench, receipts, sandbox, 0/1/2)
├── mcu/                    # 6 live QEMU Cortex-M ELFs (3 Nano + 3 Full) & 4 board targets (AVR/CH32V003/nRF9160/ESP32)
├── examples/               # 22 auto-testable production examples (OpenAI/Ollama Sidecar, MCP, RAG, IoT AT, Nano-MCU, RTOS)
├── deploy/                 # Production Dockerfile, docker-compose.yml, hardened Kubernetes Pod sidecar & systemd unit
├── bindings/
│   ├── python/asmie.py     # Zero-pip Python 3 stdlib ctypes binding (v0.3.0, embeddings + Nano)
│   ├── cpp/asmie.hpp       # Header-only C++17/C++20 RAII binding (v0.3.0, embeddings + Nano)
│   ├── node/               # Zero-npm Node.js / Bun / Deno ESM + TypeScript SDK + direct WASM32/WASM64 bridge
│   ├── go/                 # Zero-dep race-free Go cgo binding (full + ASMIE-NANO)
│   └── rust/               # Zero-crate Rust RAII binding (#![no_std] nano + std auto-zeroize Drop)
├── pkg/                    # pkg-config manifest (asmie.pc.in) & chained ELF version script (ASMIE_0.1..0.3)
├── tools/ & scripts/       # model_catalog.json, asmie_up.py, scripts/asmie-up{,.ps1}, convert_to_asmie.py, installers
├── tests/ & benchmarks/    # 7 verification/fuzz/parity/nano suites, 10-gate E2E DX & statistical bench_asmie
├── assets/                 # Swiss Architectural Silicon dark/light SVGs & lossless studio PNGs
├── docs/                   # Architecture, arXiv Research, ISA Spec, Benchmarks, Porting & Brand
└── llms.txt, AGENTS.md, skills/asmie/SKILL.md  # Agent-native discovery & operational manifests
```

---

## Documentation

| Document | Contents |
| :--- | :--- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Frozen ABI, header DAG, memory hierarchy, `.asmie` v1 XIP & `ASMIE-NANO`, security & MCU/671B scaling |
| [`docs/RESEARCH.md`](docs/RESEARCH.md) | Verified 2015-2026 arXiv literature review, overflow proofs & exact math for all 6 breakthroughs |
| [`docs/ISA_MICROKERNELS.md`](docs/ISA_MICROKERNELS.md) | Cross-ABI register maps, `<= 6`-arg contract & instruction blueprints across all 6 ISAs |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Reproducible hardware microkernel, statistical CI & 16-gate multi-platform verification matrix |
| [`docs/PORTING.md`](docs/PORTING.md) | Port ASMIE (Full & `<3 KB` Nano) to a new CPU ISA, OS, or microcontroller in under an hour |
| [`mcu/README.md`](mcu/README.md) | 6 live QEMU Cortex-M ELFs (ASMIE-NANO `<3 KB` & Full-Float `<24 KB`) & 4 board reference targets (`mcu/targets/`) |
| [`examples/README.md`](examples/README.md) | 22 mainstream production examples (OpenAI/Ollama Sidecar, MCP, Hybrid RAG, Cellular IoT AT, Nano-MCU, RTOS, Python, C++, WASM64) |
| [`llms.txt`](llms.txt) / [`AGENTS.md`](AGENTS.md) / [`skills/asmie/SKILL.md`](skills/asmie/SKILL.md) | Agent-native index, engineering contract & operational skill reference |
| [`docs/BRAND_AND_SEO.md`](docs/BRAND_AND_SEO.md) | Visual identity, palette, GitHub metadata & launch playbook |
| [`SECURITY.md`](SECURITY.md) | Threat model, hardware CFI, SHA-256 integrity, Linux sandbox, HTTP/MCP security & private disclosure |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Contribution workflow, verification checklist & coding invariants |

---

## Contributing & License

Contributions of new ISA microkernels, architecture support, MCU optimizations, examples, and benchmarks are warmly welcomed. See [`CONTRIBUTING.md`](CONTRIBUTING.md), [`AGENTS.md`](AGENTS.md), and [`docs/PORTING.md`](docs/PORTING.md) to get started.

Security issues should be reported privately via [GitHub Private Vulnerability Reporting](https://github.com/xonoxitron/asmie/security/advisories/new) per [`SECURITY.md`](SECURITY.md). Community interactions follow our [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

**ASMIE** is released under the **[MIT License](LICENSE)**.
