# ASMIE v0.4.0 Examples Suite: Mainstream & Frontier Production Use Cases

A comprehensive, **100% auto-testable**, zero-external-dependency suite of **28 production-grade examples** spanning the entire compute and 2026 frontier spectrum: **sub-2 KB SRAM / sub-3 KB Flash Nano-MCUs** (`ASMIE-NANO`), **Cellular IoT NB-IoT/LTE-M/RedCap AT-command modems**, **deterministic FreeRTOS/Zephyr CAN-FD/BLE/Modbus industrial edge nodes**, **Qwen3-Next 3:1 Gated DeltaNet hybrids & OCP MXFP4**, **ICLR 2026 TurboQuant / PolarQuant 3-bit FWHT KV compression**, **zero-malloc hot-swappable `.asml` LoRA serving**, **Radix prefix `ASPX` caching + training-free N-gram speculative decoding**, **100% offline Whisper Mel audio-to-LLM & SigLIP/ViT vision-language edge inspectors**, **multi-turn agentic ReAct tool-calling**, **offline hybrid RAG (Int8 vectors + BM25 + RRF)**, **multi-tenant adapter routing**, **edge-to-cloud hybrid speculative escalation**, **drop-in OpenAI + Ollama + Kubernetes sidecar**, standalone assembly tensor kernels, hardened OpenAI HTTP/SSE & MCP stdio servers, 671B+ out-of-core streaming, concurrent C++17/20 workers, zero-pip Python agents, and browser/Node.js WebAssembly SIMD128 (WASM32 + WASM64 Memory64).

Every C99 and C++17/20 example compiles cleanly with `-Wall -Wextra -Werror -pedantic -Wshadow` (and brutal GCC `-fanalyzer` + `cppcheck --max-configs=1`), runs leak-free under Valgrind, ASan, UBSan, and TSan, and supports `--help` plus non-interactive / `--selftest` flags.

---

## Quick Build & Run All 28 Examples

```bash
# 1. Build libasmie.a, libasmie.so, and all C/C++ examples (01-10, 13-21, 23-28)
make examples

# 2. Generate temporary 5-format micro-LLM test suite & run ALL 28 examples automatically
make test-examples
```

To generate local test models manually (pure Python stdlib, zero pip packages):

```bash
python3 tools/gen_test_models.py --out-dir /tmp/asmie_models
```

---

## Complete Examples Catalog (28 Use Cases)

| # | Use Case | Directory & File | Language | Key ASMIE Features Demonstrated | Quick Run Command |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **01** | **Quickstart C99 Streaming** | [`01_quickstart_c/quickstart.c`](01_quickstart_c/quickstart.c) | C99 | Auto-format load (`.asmie`/GGUF/SafeTensors/ONNX/llama2.c), CPU ISA query, streaming token callback, TTFT & tok/s | `./build/native/examples/quickstart --model /tmp/asmie_models/tiny_llama.gguf --prompt "Hello ASMIE" --max-tokens 24 --temp 0` |
| **02** | **Multi-Turn Chat REPL** | [`02_interactive_chat/chat_repl.c`](02_interactive_chat/chat_repl.c) | C99 | Rolling KV-cache reuse (zero prompt recompute), StreamingLLM attention-sink infinite context (`--sink-len`, `--ring-cap`), `/reset`, `/stats`, `/quit`, `--script` | `./build/native/examples/chat_repl --model /tmp/asmie_models/tiny_llama_f32.asmie --sink-len 4 --ring-cap 32 --script "Hello|/stats|Tell me more|/reset|Hi"` |
| **03** | **OpenAI HTTP/1.1 + SSE Server** | [`03_openai_http_server/http_server.c`](03_openai_http_server/http_server.c) | C99 (POSIX) | Hardened zero-dep POSIX server: `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, SSE `stream: true`, `response_format: {"type":"json_object"}`, opt-in `--sandbox`, constant-time Bearer auth (`--api-key`), per-IP rate limiting (`--rate-limit`), anti-Slowloris/smuggling & 11-check `--selftest` (`200/401/400/413/429`) | `./build/native/examples/http_server --model /tmp/asmie_models/tiny_llama_f32.asmie --selftest` |
| **04** | **RAG Embeddings & Batch Prefill** | [`04_batch_and_rag_embeddings/batch_rag.c`](04_batch_and_rag_embeddings/batch_rag.c) | C99 | Document embedding store, assembly `kops.vec_dot_f32` L2 norm & cosine similarity top-k retrieval, single-call `asmie_eval_batch()` tiled-GEMM prefill & grounded streaming | `./build/native/examples/batch_rag --model /tmp/asmie_models/tiny_llama_f32.asmie --query "microcontrollers Flash SRAM" --top-k 2 --max-tokens 16` |
| **05** | **Speculative Decoding (All 3 Modes)** | [`05_speculative_decoding/speculative_demo.c`](05_speculative_decoding/speculative_demo.c) | C99 | Side-by-side Suffix N-Gram, LayerSkip early-exit, and External Draft Model (`Q4_0` -> `F32`) vs baseline: proves 100% bit-identical greedy tokens + acceptance & speedup table | `./build/native/examples/speculative_demo --model /tmp/asmie_models/tiny_llama_f32.asmie --draft-model /tmp/asmie_models/tiny_llama_q4_0.asmie --max-tokens 20` |
| **06** | **Universal 5-Format & XIP Export** | [`06_universal_format_pipeline/format_pipeline.c`](06_universal_format_pipeline/format_pipeline.c) | C99 | Magic probing (`asmie_format_probe`), cross-format `--compare` parity audit, `asmie_native_export_file()` 64B-aligned XIP `.asmie` v1 export, CRC32 tamper rejection & `0.000e+00` bit-exact reload | `./build/native/examples/format_pipeline --model /tmp/asmie_models/tiny_llama.gguf --compare /tmp/asmie_models/tiny_llama_f32.asmie` |
| **07** | **Zero-`malloc` Embedded / RTOS XIP** | [`07_zero_malloc_embedded/zero_malloc_static.c`](07_zero_malloc_embedded/zero_malloc_static.c) | C99 | **Zero `malloc`/`free`**: `asmie_liveness_plan()` + `asmie_liveness_verify()`, Flash-XIP `asmie_io_from_memory()`, static `meta_buf`, `asmie_ctx_estimate_memory()`, `asmie_ctx_init_static()`, `I8` KV sink-ring wrap | `./build/native/examples/zero_malloc_static --model /tmp/asmie_models/mcu_micro_llm.asmie --max-tokens 40 --ring-cap 32 --sink-len 4` |
| **08** | **Out-of-Core Streaming (70B-671B+)** | [`08_out_of_core_streaming/out_of_core_streaming.c`](08_out_of_core_streaming/out_of_core_streaming.c) | C99 | `use_mmap=0, stream_layers=1` on-demand layer streaming for RAM-constrained hosts, RAM budget vs model size, `bytes_streamed` telemetry & `< 1e-6` exact logit parity vs `mmap` | `./build/native/examples/out_of_core_streaming --model /tmp/asmie_models/tiny_llama_f32.asmie --max-tokens 16` |
| **09** | **Standalone Assembly Math Engine** | [`09_custom_assembly_kernels/direct_kernels.c`](09_custom_assembly_kernels/direct_kernels.c) | C99 | Zero LLM required: direct `asmie_kops_t` dispatch comparing `ASMIE_ISA_PORTABLE` vs native assembly across `gemv_tq1_58_lut`, `gemv_q4_k_q8_k`, `gemm_tiled_f32`, `rmsnorm_quant_q8_0`, `fused_gate_up_swiglu_f32`, `flash_attn_head_f32` | `./build/native/examples/direct_kernels --iters 200` |
| **10** | **C++17/20 RAII Concurrent Pool** | [`10_cpp_raii_concurrent/concurrent_workers.cpp`](10_cpp_raii_concurrent/concurrent_workers.cpp) | C++17 / C++20 | Header-only `bindings/cpp/asmie.hpp`: ONE shared read-only `asmie::Model` + N `std::thread` workers with isolated `asmie::Context`s, lambda streaming & 100% deterministic race-free parity | `./build/native/examples/concurrent_workers --model /tmp/asmie_models/tiny_llama_f32.asmie --workers 4 --max-tokens 16` |
| **11** | **Zero-Pip Python Agent Pipeline** | [`11_python_agent_pipeline/`](11_python_agent_pipeline/) (`quickstart.py`, `streaming_chat.py`, `batch_eval_and_export.py`) | Python 3 (`ctypes`) | Pure stdlib Python (`bindings/python/asmie.py`): CPU/ISA inspection, streaming CLI, XIP `from_bytes()`, multi-turn KV-reuse speculative chat, cross-format `eval_batch()` parity & `.asmie` export | `python3 examples/11_python_agent_pipeline/quickstart.py --model /tmp/asmie_models/tiny_llama.gguf` |
| **12** | **WASM32 & WASM64 SIMD128 (Node/Browser)** | [`12_wasm_browser_node/run_wasm_simd.mjs`](12_wasm_browser_node/run_wasm_simd.mjs), [`12_wasm_browser_node/index.html`](12_wasm_browser_node/index.html) | JS / WAT / HTML | Live Node.js/Bun assembler + verifier of `src/kernels/wasm/wasm_simd128.wat` (`f32x4`, `i32x4.dot_i16x8_s`, `vec_dot_q4_0_q8_0_wasm`, `i8x16.swizzle` T-MAC LUT, Cody-Waite `expf`) + `wasm64_simd128.wat` (Memory64 `i64` addressing) + zero-CDN browser playground | `node examples/12_wasm_browser_node/run_wasm_simd.mjs` (or open `index.html` in any modern browser) |
| **13** | **JSON-RPC 2.0 Stdio MCP Server** | [`13_mcp_stdio_server/mcp_server.c`](13_mcp_stdio_server/mcp_server.c) | C99 | Zero-dependency Model Context Protocol stdio server exposing 5 strict read-only tools (`asmie_info`, `asmie_host_features`, `asmie_estimate_memory`, `asmie_verify_model`, `asmie_generate`) with `additionalProperties: false` validation, opt-in `--sandbox`, and 10-check `--selftest` | `./build/native/examples/mcp_server --selftest` |
| **14** | **Structured JSON/Enum Agent & Profiler** | [`14_structured_json_agent/structured_json.c`](14_structured_json_agent/structured_json.c) | C99 | Production agent workflow: `asmie_io_sha256()` provenance, zero-malloc `asmie_grammar_init_json()` & `asmie_grammar_init_enum()`, custom `asmie_logit_proc_cb`, per-op cycle/ns profiler (`asmie_ctx_get_profile()`), and confidential memory scrubbing (`asmie_ctx_zeroize()`, `asmie_secure_zero()`) | `./build/native/examples/structured_json --model /tmp/asmie_models/tiny_llama_f32.asmie --max-tokens 24` |
| **15** | **Cellular IoT Modem AT Coprocessor** | [`15_cellular_iot_modem_at/modem_at_llm.c`](15_cellular_iot_modem_at/modem_at_llm.c) | C99 | NB-IoT / LTE-M / 5G RedCap / Satellite NTN OpenCPU coprocessor (`asmie_nano`, `< 3 KB` Flash, `< 2 KB` SRAM): full Hayes AT parser (`AT`, `AT+ASMIEINFO`, `AT+ASMIEBENCH`, `AT+ASMIETRIG=<hex>`, `AT+ASMIEGEN=`, `AT+ASMIESLEEP`, `AT+ASMIEWDOG`), PSM/eDRX retention + SRAM zeroization, 10 B CBOR alerts saving 99% RF airtime | `./build/native/examples/modem_at_llm --selftest` |
| **16** | **Sub-2 KB SRAM Nano-MCU Edge Engine** | [`16_nano_mcu_2kb_sram/nano_mcu_edge.c`](16_nano_mcu_2kb_sram/nano_mcu_edge.c) | C99 | Hard compile-time & runtime `<= 2,048 B` SRAM / `<= 3,072 B` Flash `ASMIE-NANO` zero-float engine (`TQ2` zero-mul ternary & `Q4`), CRC32 SEU tamper rejection, 4 edge profiles (LoRaWAN, BLE Wearable, Smart Meter, CubeSat), integer top-k sampler & MCU clock projections | `./build/native/examples/nano_mcu_edge --selftest` |
| **17** | **Industrial RTOS Node (CAN-FD / BLE / Modbus)** | [`17_industrial_rtos_can_ble/rtos_edge_node.c`](17_industrial_rtos_can_ble/rtos_edge_node.c) | C99 | Deterministic FreeRTOS/Zephyr/ThreadX pattern (0 `malloc`): lock-free SPSC ISR telemetry ring, static-arena `asmie_nano` task with p50/p99/WCET deadline checks, live CAN-FD (8 B), BLE GATT (`<= 20 B` MTU) & Modbus RTU (verified CRC-16/MODBUS) wire encoders | `./build/native/examples/rtos_edge_node --selftest` |
| **18** | **Multi-Turn Agentic ReAct Tool-Calling** | [`18_agentic_tool_calling/agent_tool_calling.c`](18_agentic_tool_calling/agent_tool_calling.c) | C99 | Multi-turn ReAct function-calling loop: zero-malloc `ASMIE_GRAMMAR_ENUM` tool selection (`calc`, `lookup`, `verify`, `finish`) + `ASMIE_GRAMMAR_JSON` argument synthesis, strict registry allowlist, hash-chained SHA-256 + HMAC-SHA256 step receipts, `--sandbox` & `asmie_ctx_zeroize()` | `./build/native/examples/agent_tool_calling --selftest` |
| **19** | **Local Hybrid RAG (Int8 Vec + BM25 + RRF)** | [`19_local_rag_hybrid_search/local_rag.c`](19_local_rag_hybrid_search/local_rag.c) | C99 | 100% offline hybrid search & generation: real L2-normalized dense embeddings via `asmie_ctx_get_embedding()`, symmetric Int8 vector quantization (4x RAM compression), Okapi BM25 lexical scoring, Reciprocal Rank Fusion (k=60), and grounded cited generation | `./build/native/examples/local_rag --model /tmp/asmie_models/tiny_llama_f32.asmie --selftest` |
| **20** | **Multi-Tenant Adapter Router & Zeroization** | [`20_multi_tenant_router/multi_tenant_router.c`](20_multi_tenant_router/multi_tenant_router.c) | C99 | Zero-copy shared immutable `const asmie_model_t *` across 4 domains (`code`, `legal`, `medical`, `iot`), per-tenant KV isolation, custom `asmie_logit_proc_cb` domain adapters, and forensic `asmie_ctx_zeroize()` barrier proving 0 leaked bytes across tenants | `./build/native/examples/multi_tenant_router --model /tmp/asmie_models/tiny_llama_f32.asmie --selftest` |
| **21** | **Edge-to-Cloud Hybrid Speculative + HMAC** | [`21_edge_cloud_hybrid/edge_cloud_hybrid.c`](21_edge_cloud_hybrid/edge_cloud_hybrid.c) | C99 | Shannon entropy & logit-margin local triage handling routine queries 100% offline in `< 5 ms`, escalating uncertain queries with speculative draft tokens + constant-time verified HMAC-SHA256 receipts & lossless cloud batch verification | `./build/native/examples/edge_cloud_hybrid --model /tmp/asmie_models/tiny_llama_f32.asmie --selftest` |
| **22** | **OpenAI + Ollama + Kubernetes Sidecar** | [`22_ollama_openai_sidecar/asmie_sidecar.py`](22_ollama_openai_sidecar/asmie_sidecar.py) | Python 3 (stdlib) | Zero-pip unified HTTP/1.1 production sidecar serving OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`), Ollama (`/api/tags`, `/api/generate`, `/api/chat`, `/api/show`, `/api/version`), and K8s/Ops (`/healthz`, `/readyz`, `/metrics` Prometheus) with `--kv-type turboquant` & `--lora` support | `python3 examples/22_ollama_openai_sidecar/asmie_sidecar.py --model /tmp/asmie_models/tiny_llama_f32.asmie --selftest` |
| **23** | **Qwen3-Next 3:1 Gated DeltaNet & MXFP4** | [`23_gated_deltanet_hybrid/deltanet_hybrid.c`](23_gated_deltanet_hybrid/deltanet_hybrid.c) | C99 | Live 3:1 Gated DeltaNet (`ASMIE_LAYER_GATED_DELTANET`) + QK-Norm/NoPE/Output-Gate/Sliding-Window Attention hybrid (`ASMIE_ARCH_QWEN3_NEXT`), OCP MXFP4 (17 B / 32 weights) GEMV verification, O(1) recurrent state memory audit, AVX2/NEON vs portable parity & zeroization | `./build/native/examples/deltanet_hybrid --selftest` |
| **24** | **ICLR 2026 TurboQuant 3-Bit KV Cache** | [`24_turboquant_kv_longctx/turboquant_kv.c`](24_turboquant_kv_longctx/turboquant_kv.c) | C99 | Orthonormal FWHT (`asmie_fwht_f32`) norm/inner-product/involution audit, 3-bit Lloyd-Max KV packing (`10.24x` compression at `d=128`), and end-to-end FP32 vs I8 vs TurboQuant 3-bit (`ASMIE_CTX_FLAG_TURBOQUANT_KV`) memory, cosine fidelity & throughput table | `./build/native/examples/turboquant_kv --selftest` |
| **25** | **Hot-Swappable `.asml` LoRA Serving** | [`25_hot_swap_lora_serving/lora_hotswap.c`](25_hot_swap_lora_serving/lora_hotswap.c) | C99 | Zero-malloc runtime `.asml` LoRA adapter export/load with SHA-256 pinning & 1-byte tamper rejection, sub-microsecond hot-swapping across 3 tenants on ONE frozen base model, `0.000e+00` bit-identical detached baseline recovery & dimension guards | `./build/native/examples/lora_hotswap --selftest` |
| **26** | **Radix Prefix Cache (`ASPX`) & N-Gram Spec** | [`26_radix_prefix_cache_ngram/prefix_ngram_fast.c`](26_radix_prefix_cache_ngram/prefix_ngram_fast.c) | C99 | Zero-malloc `ASPX` KV + recurrent state snapshot/restore (`asmie_ctx_prefix_save`/`restore`) with CRC32 tamper rejection & `0.000e+00` bit-exact prefill skip, paired with training-free `asmie_generate_speculative_ngram()` lossless speculative decoding | `./build/native/examples/prefix_ngram_fast --selftest` |
| **27** | **Offline Voice / Whisper Mel Audio-to-LLM** | [`27_offline_voice_whisper_edge/voice_mel_edge.c`](27_offline_voice_whisper_edge/voice_mel_edge.c) | C99 | 100% offline audio pipeline (0 external DSP libs): 16 kHz PCM16 -> 80-bin Whisper Log-Mel spectrogram (`asmie_audio_mel_spectrogram_pcm16`), cross-modal projector (`asmie_linear_project_f32`), direct `asmie_eval_embedding()`, and constrained JSON/ENUM voice intent | `./build/native/examples/voice_mel_edge --selftest` |
| **28** | **Offline Edge Vision Inspector (SigLIP VLM)** | [`28_edge_vision_siglip_vlm/vision_vlm_edge.c`](28_edge_vision_siglip_vlm/vision_vlm_edge.c) | C99 | 100% offline VLM industrial PCB inspector (0 OpenCV/PNG deps): RGB888 -> `asmie_vision_patch_embed()` (bilinear resize, SigLIP norm, patchify, 2D pos-embed, LayerNorm), `asmie_linear_project_f32()`, direct `asmie_eval_embedding()`, and constrained JSON/ENUM inspection verdict | `./build/native/examples/vision_vlm_edge --selftest` |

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

### Frontier 2026 Examples (`Examples 23-28`)

```bash
# Qwen3-Next 3:1 Gated DeltaNet Hybrid + OCP MXFP4
./build/native/examples/deltanet_hybrid --selftest

# ICLR 2026 TurboQuant 3-Bit FWHT KV-Cache Compression (FP32 vs I8 vs 3-bit)
./build/native/examples/turboquant_kv --selftest

# Zero-Malloc Runtime Hot-Swappable .asml LoRA Serving (3 tenants on 1 base model)
./build/native/examples/lora_hotswap --selftest

# Radix Prefix ASPX Snapshot/Restore + Training-Free N-Gram Speculative Decoding
./build/native/examples/prefix_ngram_fast --selftest

# 100% Offline Audio-to-LLM (Whisper Mel) & Vision-Language (SigLIP) Edge Pipelines
./build/native/examples/voice_mel_edge --selftest
./build/native/examples/vision_vlm_edge --selftest
```

### Cellular IoT Modem AT-Command Interactive Session (`Example 15`)

```bash
# Run full automated 9-step AT / PSM / CBOR / WDOG self-test
./build/native/examples/modem_at_llm --selftest

# Pipe live Hayes AT commands over UART / stdin
printf 'AT\r\nAT+ASMIEINFO\r\nAT+ASMIETRIG=96640A02\r\nAT+ASMIESLEEP\r\nAT+ASMIEWDOG\r\n' \
  | ./build/native/examples/modem_at_llm --interactive
```

### OpenAI HTTP/1.1 Server Live `curl` Usage (`Example 03`)

```bash
# Terminal 1: start the hardened OpenAI server with optional OS sandbox & API key
./build/native/examples/http_server --model /tmp/asmie_models/tiny_llama.gguf --port 8080 --sandbox

# Terminal 2: test health, models, structured JSON mode, and live SSE token streaming
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello ASMIE"}],"response_format":{"type":"json_object"},"max_tokens":24,"temperature":0,"stream":true}'
```

### Unified OpenAI + Ollama + K8s Sidecar (`Example 22`)

```bash
# Run full loopback HTTP self-test (OpenAI + Ollama + /healthz + /readyz + /metrics)
python3 examples/22_ollama_openai_sidecar/asmie_sidecar.py --selftest

# Or launch via the one-command ASMIE model bootstrapper:
./scripts/asmie-up serve demo-micro --port 11434
```

### Stdio MCP Server Usage (`Example 13`)

```bash
# Self-test all 5 tools + strict schema rejection (-32700/-32600/-32602)
./build/native/examples/mcp_server --selftest

# Pipe JSON-RPC 2.0 requests directly over stdio (optionally confined with --sandbox)
printf '{"jsonrpc":"2.0","id":1,"method":"tools/list"}\n' | ./build/native/examples/mcp_server --sandbox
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
