---
name: asmie
description: Build, run, verify, benchmark, and integrate ASMIE (Assembly Inference Engine v0.2.0) via its agent-native --json CLI, zero-dependency stdio MCP server, C99/C++17/Python bindings, structured JSON/enum decoding, SHA-256 receipts, and Linux sandbox.
---

# ASMIE: Agent Skill Reference (`v0.2.0`)

Use this skill when building, invoking, automating, benchmarking, or embedding **ASMIE (Assembly Inference Engine)** in AI agent pipelines, CI/CD gates, edge deployments, or bare-metal microcontroller targets.

---

## 1. Quick Build & 1-Command Verification

```bash
# Build native library, shared lib, CLI & all 14 examples
make PROFILE=native all shared examples

# Run live showcase or full 14-example verification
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

# 2. Verify model SHA-256 before loading, enforce RFC 8259 JSON output,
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

# 3. Export any GGUF/SafeTensors/ONNX/llama2.c model to atomic, symlink-safe
#    64B-aligned XIP .asmie v1 with trailing SHA-256 digest
./build/native/asmie-cli \
  --model model.gguf \
  --export-asmie model.asmie --export-sha256 --json
```

---

## 3. Zero-Dependency Stdio MCP Server (`Example 13`)

Build and run ASMIE's pure C99 JSON-RPC 2.0 stdio MCP server:

```bash
# Self-test all 5 tools + schema validation
./build/native/examples/mcp_server --model model.asmie --selftest

# Launch as an MCP stdio tool provider (optional --sandbox locks syscalls after model load)
./build/native/examples/mcp_server --model model.asmie --sandbox
```

Exposed strict read-only tools (rejecting unknown fields with `-32602`):
1. `asmie_info`: Engine version, active backend, model format & architecture metadata
2. `asmie_host_features`: Host CPU ISA mask, feature list, cache & vector width
3. `asmie_estimate_memory`: Exact deterministic activation/KV/arena RAM budget
4. `asmie_verify_model`: Streaming SHA-256 digest verification of loaded model
5. `asmie_generate`: Bounded deterministic or constrained (`json_mode`) token generation

---

## 4. Embedding Quick Reference

### Python 3 (`ctypes`, Zero `pip` Dependencies)

```python
import sys
sys.path.insert(0, "bindings/python")
import asmie

ok, missing = asmie.check_isa(asmie.ISA_PORTABLE)
with asmie.AsmieModel("model.asmie", verify_sha256=True) as model:
    digest_hex = model.sha256()
    with asmie.AsmieContext(model, threads=4, kv_dtype="i8",
                            zeroize_on_free=True, profile=True) as ctx:
        out = ctx.generate("Status:", max_tokens=32, temperature=0.0, json_mode=True)
        prof = ctx.op_profile()
```

### C++17 / C++20 Header-Only RAII (`bindings/cpp/asmie.hpp`)

```cpp
#include "asmie.hpp"

auto model = asmie::Model::load_file("model.asmie",
                 asmie::LoadOptions().verify_sha256(true));
auto ctx   = asmie::Context::create(model,
                 asmie::ContextParams().n_threads(4).zeroize_on_free(true).profile(true));
auto gram  = asmie::Grammar::json();
auto out   = ctx.generate_text("Status:",
                 asmie::GenParams().max_new_tokens(32).temperature(0.0f).grammar(gram, model));
auto prof  = ctx.op_profile();
ctx.zeroize();
```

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

- **Pure Freestanding C99**: `make PROFILE=portable lib` (`0` external libc/libm symbols)
- **AArch64 (BTI + SVE2/I8MM/DotProd/NEON)**: `make PROFILE=aarch64 all test QEMU="qemu-aarch64-static -cpu max"`
- **ARMv7-A (Hard-Float NEON)**: `make PROFILE=armv7 all test QEMU="qemu-arm-static"`
- **Bare-Metal Cortex-M4F / M4 / M0+**: `make -C mcu clean all size verify-isa verify-qemu run-sim` (`19,264 / 20,996 / 24,404 B` `.text < 24 KB`, `14,576 B` SRAM `< 16 KB`)
- **WebAssembly (WASM32 + WASM64 Memory64 SIMD128)**: `node examples/12_wasm_browser_node/run_wasm_simd.mjs` (`14/14` exports)
- **Full 14-Gate Security & Quality Audit**: `make audit && make PROFILE=sanitize test && setarch x86_64 -R make PROFILE=tsan test` (`6,845/6,845` checks, `76` `ASMIE_API` symbols)
