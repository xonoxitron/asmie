---
name: asmie
description: Build, pick models, serve, verify, benchmark, and integrate ASMIE (Assembly Inference Engine v0.3.0) via asmie-up, its agent-native --json CLI, OpenAI+Ollama sidecar, stdio MCP server, <3 KB Nano-MCU engine, 6 zero-dep SDKs, embeddings, structured JSON decoding, SHA-256 receipts, and Linux sandbox.
---

# ASMIE: Agent Skill Reference (`v0.3.0`)

Use this skill when picking models, building, invoking, serving, automating, benchmarking, or embedding **ASMIE (Assembly Inference Engine)** in AI agent pipelines, CI/CD gates, edge deployments, cellular IoT modems, or bare-metal microcontroller targets.

---

## 1. Quick Build, Model Picker (`asmie-up`) & Verification

```bash
# Build native library, shared lib, CLI & all 22 examples
make PROFILE=native all shared examples

# Probe silicon, pick best-fit model from 14-model catalog, or launch OpenAI+Ollama sidecar
make doctor
make recommend
./scripts/asmie-up recommend --target nano-mcu --json
./scripts/asmie-up run demo-micro --prompt "Explain ASMIE:"
make serve    # Drop-in OpenAI (/v1/*) + Ollama (/api/*) + Prometheus (/metrics) on :11434

# Run live showcase or full 22-example verification
make demo
make test-examples
```

---

## 2. Agent-Native CLI Contract (`asmie-cli`)

`asmie-cli` follows a strict machine-automation contract:
- **Exit Code `0`**: Success.
- **Exit Code `1`**: Runtime, model-verification (CRC32 / SHA-256 mismatch), sandbox, or unsupported-ISA failure (always fails closed; never crashes with `SIGILL`).
- **Exit Code `2`**: Invalid CLI usage, unknown flag, or out-of-range argument.
- **`--json`**: Emits strict, parseable JSON to `stdout` (diagnostic warnings go to `stderr`).

### Common Agent Workflows

```bash
# 1. Inspect host CPU features, ISA matrix & active assembly backend as JSON
./build/native/asmie-cli --host-features --json

# 2. Extract L2-normalized prompt embeddings (for local RAG or /v1/embeddings)
./build/native/asmie-cli --model model.asmie --prompt "bare-metal assembly" --embed --json

# 3. Run the built-in <2 KB SRAM / <3 KB Flash ASMIE-NANO benchmark
./build/native/asmie-cli --nano-bench --json

# 4. Verify model SHA-256 before loading, enforce RFC 8259 JSON output,
#    scrub sensitive RAM on exit, lock Linux sandbox, profile per-op cycles,
#    and write an HMAC-SHA256 authenticated execution receipt
./build/native/asmie-cli \
  --model model.asmie \
  --verify-sha256 <64-hex-sha256> \
  --prompt "Return status JSON:" \
  --max-tokens 64 --temp 0 \
  --json-mode --profile --zeroize --sandbox \
  --receipt /tmp/receipt.json --receipt-key "$ASMIE_RECEIPT_KEY" \
  --json

# 5. Export any GGUF/SafeTensors/ONNX/llama2.c model to atomic, symlink-safe
#    64B-aligned XIP .asmie v1 with trailing SHA-256 digest
./build/native/asmie-cli \
  --model model.gguf \
  --export-asmie model.asmie --export-sha256 --json
```

---

## 3. Stdio MCP Server (`Example 13`) & OpenAI/Ollama Sidecar (`Example 22`)

```bash
# Pure C99 JSON-RPC 2.0 stdio MCP server (5 strict read-only tools + --sandbox)
./build/native/examples/mcp_server --model model.asmie --selftest
./build/native/examples/mcp_server --model model.asmie --sandbox

# Zero-pip Python 3 stdlib OpenAI + Ollama + Prometheus sidecar
python3 examples/22_ollama_openai_sidecar/asmie_sidecar.py --model model.asmie --selftest
python3 examples/22_ollama_openai_sidecar/asmie_sidecar.py --model model.asmie --port 11434
```

MCP tools (rejecting unknown fields with `-32602`): `asmie_info`, `asmie_host_features`, `asmie_estimate_memory`, `asmie_verify_model`, `asmie_generate`.
Sidecar endpoints: `/v1/models`, `/v1/chat/completions` (SSE + `json_object` + tool envelopes), `/v1/completions`, `/v1/embeddings`, `/api/tags`, `/api/generate`, `/api/chat`, `/api/show`, `/api/version`, `/healthz`, `/readyz`, `/metrics`.

---

## 4. Zero-Dependency Embedding Quick Reference (6 SDKs)

### Python 3 (`bindings/python/asmie.py`, Zero `pip`)

```python
import sys
sys.path.insert(0, "bindings/python")
import asmie

ok, missing = asmie.check_isa(asmie.ISA_PORTABLE)
with asmie.AsmieModel("model.asmie", verify_sha256=True) as model:
    digest_hex = model.sha256()
    with asmie.AsmieContext(model, threads=4, kv_dtype="i8",
                            zeroize_on_free=True, profile=True) as ctx:
        vec = ctx.embed("Status check")
        out = ctx.generate("Status:", max_tokens=32, temperature=0.0, json_mode=True)
        prof = ctx.op_profile()

with asmie.AsmieNanoModel.demo() as nm:
    with asmie.AsmieNanoContext(nm) as nctx:
        tok = asmie.nano_argmax(nctx.forward(1))
```

### C++17 / C++20 Header-Only RAII (`bindings/cpp/asmie.hpp`)

```cpp
#include "asmie.hpp"

auto model = asmie::Model::load_file("model.asmie",
                 asmie::LoadOptions().verify_sha256(true));
auto ctx   = asmie::Context::create(model,
                 asmie::ContextParams().n_threads(4).zeroize_on_free(true).profile(true));
ctx.eval_batch(model.tokenize("Status check"), 0U);
auto emb   = ctx.get_embedding();
auto gram  = asmie::Grammar::json();
auto out   = ctx.generate_text("Status:",
                 asmie::GenParams().max_new_tokens(32).temperature(0.0f).grammar(gram, model));
ctx.zeroize();

auto nm   = asmie::NanoModel::demo();
auto nctx = asmie::NanoContext::create(nm);
auto tok  = asmie::nano_argmax(nctx.forward(1U));
```

### Node.js / Bun / Deno, Go & Rust (Zero External Packages)

- **Node / Bun / Deno (`bindings/node/`)**: `node bindings/node/test_node.mjs` / `bun bindings/node/test_node.mjs` (ESM + `asmie.d.ts` + direct WASM32/WASM64 SIMD128 kernel bridge).
- **Go (`bindings/go/`)**: `CGO_LDFLAGS="-L$(pwd)/build/native -lasmie -lm -lpthread" LD_LIBRARY_PATH="$(pwd)/build/native" go test -race -v ./...`
- **Rust (`bindings/rust/`)**: `cargo test` (`#![no_std]` nano + `std` RAII auto-zeroize `Drop`).

---

## 5. Statistical Benchmarking & Regression Gating

```bash
# Run hardware microkernel benchmarks with bootstrap 95% CIs & JSON output
./build/native/benchmarks/bench_asmie --runs 5 --json > baseline.json

# Gate a PR against a saved baseline (exits 1 on >15% statistically significant regression)
./build/native/benchmarks/bench_asmie --runs 5 --baseline baseline.json
```

---

## 6. Cross-Compilation & Bare-Metal MCU Quick Reference

- **Pure Freestanding C99**: `make PROFILE=portable lib` (`315` defined internal symbols, `0` unresolved libc/libm symbols)
- **AArch64 (BTI + SVE2/I8MM/DotProd/NEON)**: `make PROFILE=aarch64 all test QEMU="qemu-aarch64-static -cpu max"` (`5,208/5,208`)
- **ARMv7-A (Hard-Float NEON)**: `make PROFILE=armv7 all test QEMU="qemu-arm-static"` (`4,239/4,239`)
- **Bare-Metal `ASMIE-NANO` (`<3 KB` Flash / `<2 KB` SRAM)**: `make mcu-nano && make -C mcu verify-nano-isa verify-nano-qemu run-nano-sim` (`2,956 / 2,896 / 2,952 B` `.text`, `1,528 B` SRAM, `hash=0x3031887E`)
- **Bare-Metal Full-Float Cortex-M4F / M4 / M0+**: `make -C mcu clean all size verify-isa verify-qemu run-sim` (`19,304 / 21,032 / 24,388 B` `.text < 24 KB`, `14,576 B` SRAM `< 16 KB`, `hash=0x055A04D5`)
- **WebAssembly (WASM32 + WASM64 Memory64 SIMD128)**: `node examples/12_wasm_browser_node/run_wasm_simd.mjs` (`14/14` exports)
- **Full 16-Gate Security & Quality Audit**: `make audit && make PROFILE=sanitize test && setarch x86_64 -R make PROFILE=tsan test` (`6,966/6,966` checks, `87` chained `ASMIE_0.1`/`0.2`/`0.3` symbols)
