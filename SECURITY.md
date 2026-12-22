# Security Policy

**ASMIE (Assembly Inference Engine)** parses untrusted binary model containers (`.asmie`, GGUF, SafeTensors, ONNX protobuf, `llama2.c`), executes hand-written assembly microkernels directly against raw memory buffers, `mmap` regions, and microcontroller Flash, and includes a zero-dependency OpenAI-compatible HTTP/SSE server example. We treat memory safety, parser DoS resilience, ELF binary hardening, and API abuse prevention as first-class security requirements.

## Supported Versions

| Version | Supported | Notes |
| :--- | :---: | :--- |
| `0.1.x` / `main` | Yes | Active development; automated CI + Security & Hardening Gate |

---

## Threat Model & Built-In Security Countermeasures

### 1. Untrusted Model Container Parsing (`src/formats/`)
- **Strict Bounds & Overflow Validation**: Every loader (`.asmie` v1, GGUF v2/v3, SafeTensors, ONNX protobuf, `llama2.c`) validates magic headers, versions, power-of-two alignments, tensor dimensions, file offsets, and checked 64-bit multiplication/addition overflows prior to dereferencing `mmap` or Flash-XIP pointers.
- **Anti-Path-Traversal**: ONNX `external_data` locations are strictly validated against directory traversal (`..`), absolute paths, and null-byte injection (verified by adversarial payloads in `tests/test_fuzz_security.c`).
- **Anti-DoS Recursion & Complexity Caps**: Nested JSON/GGUF/protobuf structures enforce hard recursion-depth and metadata-arena allocation caps to prevent stack-exhaustion and memory-exhaustion DoS.
- **Integrity Verification**: Native `.asmie` v1 containers support optional IEEE 802.3 CRC32 verification (`ASMIE_FILE_FLAG_HAS_CRC32`) rejecting corrupted or tampered weights prior to inference.
- **Tokenizer Algorithmic-DoS Cap**: `src/core/tokenizer.c` caps maximum input byte length and BPE merge passes to eliminate `O(N^2)` CPU-exhaustion attacks on hostile giant inputs.

### 2. Zero-Allocation Inference Hot Path & Concurrency Safety (`src/core/`, `src/runtime/`)
- **Zero `malloc()` Forward Pass**: Runtime execution operates inside a statically bounded `asmie_arena_t` formally verified for zero tensor overlap by `asmie_liveness_verify()`, eliminating heap-use-after-free and runtime OOM allocation classes on the forward path.
- **Descriptor Hygiene**: Opened model file descriptors set `O_CLOEXEC` (when supported) so weight files never leak across `fork()`/`exec()`.
- **Race-Free Shared Models**: Immutable `const asmie_model_t` weights are verified race-free across concurrent `asmie_ctx_t` worker threads under ThreadSanitizer (`make PROFILE=tsan test`).

### 3. Binary, Linker & Symbol-Visibility Hardening (`Makefile`, `CMakeLists.txt`, `src/kernels/`)
Hosted Linux/macOS/Windows builds enforce defense-in-depth binary hardening while keeping freestanding/MCU profiles zero-libc clean:
- **Non-Executable Stack (`GNU_STACK RW`)**: Every assembly file emits `.section .note.GNU-stack,"",%progbits` via `ASMIE_FILE_FOOTER`, paired with `-Wl,-z,noexecstack`.
- **Full RELRO + Immediate Binding + PIE**: Hosted Linux `libasmie.so` and `asmie-cli` link with `-Wl,-z,relro,-z,now,-z,noexecstack`, `-fPIE -pie`, and **zero `TEXTREL`**.
- **Stack Canaries & Fortification**: Hosted builds enable `-fstack-protector-strong` and `-D_FORTIFY_SOURCE=2` (at `-O2`/`-O3`).
- **Minimal Dynamic Export Surface**: Hosted builds compile with `-fvisibility=hidden` and internal assembly microkernels use `ASMIE_FUNC_HIDDEN` (`.hidden` on ELF, `.private_extern` on Mach-O) so `libasmie.{so,dylib,dll}` exports **only** public `ASMIE_API` `asmie_*` symbols.

### 4. CLI & OpenAI HTTP/SSE Server Abuse Countermeasures (`src/cli/`, `examples/03_openai_http_server/`)
- **CLI Caps**: `asmie-cli` enforces sane bounds on `--max-tokens`, `--threads`, and prompt size, plus clean `SIGINT` cancellation during token streaming.
- **HTTP/SSE Server Hardening (`http_server.c`)**:
  - Binds strictly to loopback **`127.0.0.1`** by default (explicit `--host 0.0.0.0` required for network exposure, warning if unauthenticated).
  - Optional Bearer token authentication (`--api-key` / `ASMIE_API_KEY`) using **constant-time byte comparison** (`401 Unauthorized`).
  - Anti-Slowloris socket timeouts (`SO_RCVTIMEO` / `SO_SNDTIMEO`), `SIGPIPE` suppression, hard `8 KB` header and `64 KB` body caps (`413 Payload Too Large`), and strict `Content-Length` / `Transfer-Encoding` request-smuggling rejection (`400 Bad Request`).
  - Per-IP sliding-window rate limiter (`--rate-limit`, `429 Too Many Requests` + `Retry-After`), hard `--max-tokens-cap` preventing CPU starvation, and defensive HTTP headers (`X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, `X-Frame-Options: DENY`).

### 5. Continuous Security & Fuzz Verification (`.github/workflows/security.yml`)
Every commit and weekly scheduled run executes:
- **Static Analysis**: GCC `-fanalyzer` ultra-strict warning wall, `cppcheck`, and `shellcheck`.
- **Sanitizers & Fuzzers**: Full ASan + UBSan + LSan suite (`tests/test_fuzz_security.c` 575+ adversarial payloads + `tests/test_diff_fuzz.c` randomized kernel & mutation fuzzer) and ThreadSanitizer (TSan) concurrency race suite.
- **Valgrind Memcheck**: Full instruction-level memory checking across x86-64 assembly microkernels, runtime, format loaders, fuzzers, and CLI.
- **ELF Hardening & HTTP Countermeasure Gates**: Automated `readelf`/`nm -D` verification and live `http_server --selftest` (`401`, `413`, `400`, `429`, `200`).

---

## Reporting a Vulnerability

**Please do NOT open a public GitHub issue for suspected security vulnerabilities** (including out-of-bounds reads/writes in model parsers, integer overflows, malformed GGUF/ONNX/SafeTensors/asmie crashes, HTTP server bypasses, or assembly register corruption).

Instead, report vulnerabilities privately via:

1. **GitHub Private Vulnerability Reporting** *(preferred)*:
   **[https://github.com/xonoxitron/asmie/security/advisories/new](https://github.com/xonoxitron/asmie/security/advisories/new)**
2. **Direct Maintainer Contact**: If Private Vulnerability Reporting is unavailable on a fork or mirror, contact `@xonoxitron` privately via GitHub.

### What to Include in Your Report

- Affected component (e.g., `src/formats/format_gguf.c`, `src/kernels/x86_64/...`, `examples/03_openai_http_server/http_server.c`, `bindings/python/asmie.py`)
- Commit hash or release version (`asmie-cli --info` output if applicable)
- Target platform, OS, CPU ISA, and compiler version
- Minimal proof-of-concept input or reproduction command (e.g., `make PROFILE=sanitize test`)
- Impact assessment (crash/DoS, OOB read/write, info leak, auth bypass, or code execution)

### Response Timeline

- **Acknowledgment**: Within 48 hours of report receipt
- **Triage & Root Cause**: Within 5 business days
- **Fix & Coordinated Disclosure**: Security patches are prioritized and accompanied by regression tests under `make PROFILE=sanitize test` and `.github/workflows/security.yml` prior to public advisory disclosure.
