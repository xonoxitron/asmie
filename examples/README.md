# ASMIE Examples Suite — Mainstream & Production Use Cases

A comprehensive, **100% auto-testable**, zero-external-dependency suite of **12 production-grade examples** covering every mainstream LLM & tensor deployment scenario — from bare-metal zero-`malloc` RTOS microcontrollers and standalone assembly kernels to OpenAI-compatible HTTP/SSE servers, RAG pipelines, speculative decoding, 671B+ out-of-core streaming, concurrent C++17/20 workers, zero-pip Python agents, and browser/Node.js WebAssembly SIMD128.

Every C99 and C++17/20 example compiles cleanly with `-Wall -Wextra -Werror -pedantic -Wshadow`, runs leak-free under Valgrind + ASan + UBSan + TSan, and supports `--help` plus non-interactive / self-test flags.

---

## Quick Build & Run All 12 Examples

```bash
# 1. Build libasmie.a, libasmie.so, and all C/C++ examples (01-10)
make examples

# 2. Generate temporary 5-format micro-LLM test suite & run ALL 12 examples automatically
make test-examples
```

To generate local test models manually (pure Python stdlib, zero pip packages):

```bash
python3 tools/gen_test_models.py --out-dir /tmp/asmie_models
```

---

## Complete Examples Catalog

| # | Use Case | Directory & File | Language | Key ASMIE Features Demonstrated | Quick Run Command |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **01** | **Quickstart C99 Streaming** | [`01_quickstart_c/quickstart.c`](01_quickstart_c/quickstart.c) | C99 | Auto-format load (`.asmie`/GGUF/SafeTensors/ONNX/llama2.c), CPU ISA query, streaming token callback, TTFT & tok/s | `./build/native/examples/quickstart --model /tmp/asmie_models/tiny_llama.gguf --prompt "Hello ASMIE" --max-tokens 24 --temp 0` |
| **02** | **Multi-Turn Chat REPL** | [`02_interactive_chat/chat_repl.c`](02_interactive_chat/chat_repl.c) | C99 | Rolling KV-cache reuse (zero prompt recompute), StreamingLLM attention-sink infinite context (`--sink-len`, `--ring-cap`), `/reset`, `/stats`, `/quit`, `--script` | `./build/native/examples/chat_repl --model /tmp/asmie_models/tiny_llama_f32.asmie --sink-len 4 --ring-cap 32 --script "Hello|/stats|Tell me more|/reset|Hi"` |
| **03** | **OpenAI HTTP/1.1 + SSE Server** | [`03_openai_http_server/http_server.c`](03_openai_http_server/http_server.c) | C99 (POSIX) | Hardened zero-dep POSIX sockets server: `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, SSE `stream: true`, constant-time Bearer auth (`--api-key`), per-IP rate limiting (`--rate-limit`), anti-Slowloris/smuggling & 10-check `--selftest` (`200/401/400/413/429`) | `./build/native/examples/http_server --model /tmp/asmie_models/tiny_llama_f32.asmie --selftest` |
| **04** | **RAG Embeddings & Batch Prefill** | [`04_batch_and_rag_embeddings/batch_rag.c`](04_batch_and_rag_embeddings/batch_rag.c) | C99 | Document embedding store, assembly `kops.vec_dot_f32` L2 norm & cosine similarity top-k retrieval, single-call `asmie_eval_batch()` tiled-GEMM prefill & grounded streaming | `./build/native/examples/batch_rag --model /tmp/asmie_models/tiny_llama_f32.asmie --query "microcontrollers Flash SRAM" --top-k 2 --max-tokens 16` |
| **05** | **Speculative Decoding (All 3 Modes)** | [`05_speculative_decoding/speculative_demo.c`](05_speculative_decoding/speculative_demo.c) | C99 | Side-by-side Suffix N-Gram, LayerSkip early-exit, and External Draft Model (`Q4_0` -> `F32`) vs baseline — proves 100% bit-identical greedy tokens + acceptance & speedup table | `./build/native/examples/speculative_demo --model /tmp/asmie_models/tiny_llama_f32.asmie --draft-model /tmp/asmie_models/tiny_llama_q4_0.asmie --max-tokens 20` |
| **06** | **Universal 5-Format & XIP Export** | [`06_universal_format_pipeline/format_pipeline.c`](06_universal_format_pipeline/format_pipeline.c) | C99 | Magic probing (`asmie_format_probe`), cross-format `--compare` parity audit, `asmie_native_export_file()` 64B-aligned XIP `.asmie` v1 export, CRC32 tamper rejection & `0.000e+00` bit-exact reload | `./build/native/examples/format_pipeline --model /tmp/asmie_models/tiny_llama.gguf --compare /tmp/asmie_models/tiny_llama_f32.asmie` |
| **07** | **Zero-`malloc` Embedded / RTOS XIP** | [`07_zero_malloc_embedded/zero_malloc_static.c`](07_zero_malloc_embedded/zero_malloc_static.c) | C99 | **Zero `malloc`/`free`**: `asmie_liveness_plan()` + `asmie_liveness_verify()`, Flash-XIP `asmie_io_from_memory()`, static `meta_buf`, `asmie_ctx_estimate_memory()`, `asmie_ctx_init_static()`, `I8` KV sink-ring wrap | `./build/native/examples/zero_malloc_static --model /tmp/asmie_models/mcu_micro_llm.asmie --max-tokens 40 --ring-cap 32 --sink-len 4` |
| **08** | **Out-of-Core Streaming (70B–671B+)** | [`08_out_of_core_streaming/out_of_core_streaming.c`](08_out_of_core_streaming/out_of_core_streaming.c) | C99 | `use_mmap=0, stream_layers=1` on-demand layer streaming for RAM-constrained hosts, RAM budget vs model size, `bytes_streamed` telemetry & `< 1e-6` exact logit parity vs `mmap` | `./build/native/examples/out_of_core_streaming --model /tmp/asmie_models/tiny_llama_f32.asmie --max-tokens 16` |
| **09** | **Standalone Assembly Math Engine** | [`09_custom_assembly_kernels/direct_kernels.c`](09_custom_assembly_kernels/direct_kernels.c) | C99 | Zero LLM required: direct `asmie_kops_t` dispatch comparing `ASMIE_ISA_PORTABLE` vs native assembly across `gemv_tq1_58_lut`, `gemv_q4_k_q8_k`, `gemm_tiled_f32`, `rmsnorm_quant_q8_0`, `fused_gate_up_swiglu_f32`, `flash_attn_head_f32` | `./build/native/examples/direct_kernels --iters 200` |
| **10** | **C++17/20 RAII Concurrent Pool** | [`10_cpp_raii_concurrent/concurrent_workers.cpp`](10_cpp_raii_concurrent/concurrent_workers.cpp) | C++17 / C++20 | Header-only `bindings/cpp/asmie.hpp`: ONE shared read-only `asmie::Model` + N `std::thread` workers with isolated `asmie::Context`s, lambda streaming & 100% deterministic race-free parity | `./build/native/examples/concurrent_workers --model /tmp/asmie_models/tiny_llama_f32.asmie --workers 4 --max-tokens 16` |
| **11** | **Zero-Pip Python Agent Pipeline** | [`11_python_agent_pipeline/`](11_python_agent_pipeline/) (`quickstart.py`, `streaming_chat.py`, `batch_eval_and_export.py`) | Python 3 (`ctypes`) | Pure stdlib Python (`bindings/python/asmie.py`): CPU/ISA inspection, streaming CLI, XIP `from_bytes()`, multi-turn KV-reuse speculative chat, cross-format `eval_batch()` parity & `.asmie` export | `python3 examples/11_python_agent_pipeline/quickstart.py --model /tmp/asmie_models/tiny_llama.gguf` |
| **12** | **WASM SIMD128 (Node.js & Browser)** | [`12_wasm_browser_node/run_wasm_simd.mjs`](12_wasm_browser_node/run_wasm_simd.mjs), [`12_wasm_browser_node/index.html`](12_wasm_browser_node/index.html) | JS / WAT / HTML | Live Node.js V8 assembler + verifier of `src/kernels/wasm/wasm_simd128.wat` (`f32x4`, `i32x4.dot_i16x8_s`, `i8x16.swizzle` T-MAC LUT, Cody-Waite `expf`) + zero-CDN browser benchmark playground | `node examples/12_wasm_browser_node/run_wasm_simd.mjs` (or open `index.html` in any modern browser) |

---

## Manual Compilation Reference

### C99 Example (Static `libasmie.a`)

```bash
gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
    -Iinclude examples/01_quickstart_c/quickstart.c build/native/libasmie.a \
    -lm -lpthread -o quickstart
```

### C++17 / C++20 Example (`bindings/cpp/asmie.hpp`)

```bash
g++ -std=c++20 -O3 -Wall -Wextra -Werror -pedantic -Wshadow \
    -Iinclude -Ibindings/cpp examples/10_cpp_raii_concurrent/concurrent_workers.cpp \
    build/native/libasmie.a -lm -lpthread -o concurrent_workers
```

### OpenAI HTTP/1.1 Server Live `curl` Usage (`Example 03`)

```bash
# Terminal 1: start the zero-dependency OpenAI server
./build/native/examples/http_server --model /tmp/asmie_models/tiny_llama.gguf --port 8080

# Terminal 2: test health, models, and live SSE token streaming
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello ASMIE"}],"max_tokens":24,"temperature":0,"stream":true}'
```

### Python 3 Zero-Pip Scripts (`Example 11`)

```bash
# Requires libasmie.so built via `make shared`
python3 examples/11_python_agent_pipeline/quickstart.py \
    --model /tmp/asmie_models/tiny_llama.gguf
python3 examples/11_python_agent_pipeline/streaming_chat.py \
    --model /tmp/asmie_models/tiny_llama_f32.asmie --speculative ngram --script "Hello|/stats|Tell me more"
python3 examples/11_python_agent_pipeline/batch_eval_and_export.py \
    --model /tmp/asmie_models/tiny_llama.gguf --compare /tmp/asmie_models/tiny_llama_f32.asmie
```

### CMake Integration

```bash
cmake -B build/cmake -DASMIE_BUILD_EXAMPLES=ON
cmake --build build/cmake -j
```
