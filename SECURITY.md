# Security Policy

**ASMIE (Assembly Inference Engine)** parses untrusted binary model containers (`.asmie`, GGUF, SafeTensors, ONNX protobuf, `llama2.c`), executes hand-written assembly microkernels directly against raw memory buffers, `mmap` regions, and microcontroller Flash, and ships zero-dependency OpenAI HTTP/SSE and stdio MCP servers. We treat memory safety, hardware CFI, cryptographic artifact integrity, OS sandboxing, and API abuse prevention as first-class security requirements.

## Supported Versions

| Version | Supported | Notes |
| :--- | :---: | :--- |
| `0.2.x` / `main` | Yes | Active flagship release; full CI + Security & Hardening Gate |
| `0.1.x` | Security fixes | Superseded by `0.2.0` (ABI-compatible via chained `ASMIE_0.1` -> `ASMIE_0.2`) |

---

## Threat Model & Built-In Security Countermeasures

### 1. Untrusted Model Container Parsing & Cryptographic Integrity (`src/formats/`)
- **Strict Bounds & Overflow Validation**: Every loader (`.asmie` v1, GGUF v2/v3, SafeTensors, ONNX protobuf, `llama2.c`) validates magic headers, versions, power-of-two alignments, tensor dimensions, file offsets, and checked 64-bit multiplication/addition overflows prior to dereferencing `mmap` or Flash-XIP pointers.
- **Cryptographic SHA-256 Digest Pinning & HMAC-SHA256 Receipts**: Freestanding FIPS 180-4 SHA-256 and RFC 2104 HMAC-SHA256 (`src/formats/format_crypto.c`) support caller-pinned model digests (`--verify-sha256` / `asmie_load_options_t.expected_sha256`), optional trailing 32B `.asmie` SHA-256 digests (`ASMIE_FILE_FLAG_HAS_SHA256`), constant-time digest/MAC verification (`asmie_ct_memeq()`), and authenticated execution receipts (`--receipt` + `--receipt-key` / `ASMIE_RECEIPT_KEY`).
- **Atomic Symlink-Safe Export**: `asmie_native_export_file()` writes to a sibling temporary file with `O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY` (`0600`) + `fsync()` on POSIX (and `_O_CREAT | _O_EXCL | _O_BINARY` + `MoveFileExA` on Windows) before atomic `rename()`, preventing symlink-following and partial-write corruption.
- **Anti-Path-Traversal**: ONNX `external_data` locations are strictly validated against directory traversal (`..`), absolute paths, and null-byte injection (verified by adversarial payloads in `tests/test_fuzz_security.c`).
- **Anti-DoS Recursion & Complexity Caps**: Nested JSON/GGUF/protobuf structures enforce hard recursion-depth (`FMT_MAX_JSON_DEPTH`, `FMT_MAX_GGUF_DEPTH`, `FMT_MAX_ONNX_DEPTH`) and metadata-arena allocation caps to prevent stack-exhaustion and memory-exhaustion DoS.
- **Tokenizer Algorithmic-DoS Cap**: `src/core/tokenizer.c` caps maximum input byte length and BPE merge passes to eliminate `O(N^2)` CPU-exhaustion attacks on hostile giant inputs.

### 2. Fail-Closed ISA Validation, Secret Zeroization & Concurrency Safety (`src/platform/`, `src/core/`, `src/runtime/`)
- **Fail-Closed Host ISA Gating**: `asmie_cpu_check_isa()` and `asmie_kernels_init_checked()` validate requested ISA override masks against probed CPUID/XGETBV/HWCAP capabilities before installing assembly kernels, failing closed with `ASMIE_ERR_UNSUPPORTED` and exact missing bits instead of crashing with `SIGILL`.
- **Zero-Allocation Hot Path & Secret Zeroization**: Runtime execution operates inside a statically bounded `asmie_arena_t` verified by `asmie_liveness_verify()`. Sensitive activations, KV caches, logits, sampler history, and HMAC keys are scrubbable via compiler-barrier-protected `asmie_secure_zero()` and `asmie_ctx_zeroize()` (auto-triggered on context teardown via `ASMIE_CTX_FLAG_ZEROIZE_ON_FREE` / `--zeroize`).
- **Opt-In Linux Process Sandboxing (`src/platform/platform_sandbox.c`)**: `asmie_sandbox_lock()` (and `--sandbox` in `asmie-cli`, `http_server`, and `mcp_server`) applies irreversible kernel confinement after model load: `PR_SET_NO_NEW_PRIVS`, `RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_CORE(0)`, optional Landlock read-only filesystem rules, and `seccomp-bpf` syscall filtering blocking `execve`/`execveat`/`fork`/`vfork`/`ptrace`/`mount`/`bpf`/`kexec_load`/`chroot`/`setuid`/`setgid` (plus network syscalls unless explicitly permitted).
- **Descriptor Hygiene & Race-Free Concurrency**: Opened model FDs set `O_CLOEXEC` (when supported). Immutable `const asmie_model_t` weights are verified race-free across concurrent `asmie_ctx_t` worker threads under ThreadSanitizer (`make PROFILE=tsan test`).

### 3. Hardware CFI, Binary Hardening & Symbol-Visibility Hygiene (`Makefile`, `CMakeLists.txt`, `src/kernels/`)
Hosted Linux/macOS/Windows builds enforce defense-in-depth binary hardening while keeping freestanding/MCU profiles zero-libc clean:
- **Hardware Control-Flow Integrity (x86-64 CET & AArch64 BTI)**: Hosted x86-64 ELF objects compile with `-fcf-protection=full` and emit `endbr64` + `.note.gnu.property` (`GNU_PROPERTY_X86_FEATURE_1_AND = IBT | SHSTK`). Hosted AArch64 ELF objects compile with `-mbranch-protection=bti` and emit `bti c` (`hint #34`) + `GNU_PROPERTY_AARCH64_FEATURE_1_AND = BTI`.
- **Non-Executable Stack (`GNU_STACK RW`)**: Every assembly unit emits `.section .note.GNU-stack,"",%progbits` via `ASMIE_FILE_FOOTER`, paired with `-Wl,-z,noexecstack`.
- **Full RELRO + Immediate Binding + PIE**: Hosted Linux `libasmie.so`, `asmie-cli`, and C/C++ examples link with `-Wl,-z,relro,-z,now,-z,noexecstack`, `-fPIE -pie`, and **zero `TEXTREL`**.
- **Stack Canaries & Fortification**: Hosted builds enable `-fstack-protector-strong` and `-D_FORTIFY_SOURCE=2` (at `-O2`/`-O3`).
- **Chained Versioned Dynamic Export Surface**: Hosted builds compile with `-fvisibility=hidden` and internal assembly microkernels use `ASMIE_FUNC_HIDDEN` (`.hidden` on ELF, `.private_extern` on Mach-O), paired with chained ELF version tags `ASMIE_0.1` -> `ASMIE_0.2` in `pkg/libasmie.map` exporting strictly public `ASMIE_API` `asmie_*` symbols.

### 4. CLI, OpenAI HTTP/SSE Server & Stdio MCP Server Countermeasures (`src/cli/`, `examples/`)
- **CLI Caps & Machine Exit Codes**: `asmie-cli` enforces strict exit codes (`0` ok, `1` runtime/verify error, `2` usage error), caps `--max-tokens`, `--threads`, `--ring-cap`, and prompt length, and supports clean `SIGINT` cancellation during streaming.
- **HTTP/SSE Server Hardening (`examples/03_openai_http_server/http_server.c`)**:
  - Binds strictly to loopback **`127.0.0.1`** by default (explicit `--host 0.0.0.0` required for network exposure, warning if unauthenticated).
  - Optional Bearer token authentication (`--api-key` / `ASMIE_API_KEY`) using **constant-time byte comparison** (`401 Unauthorized`).
  - Anti-Slowloris socket timeouts (`SO_RCVTIMEO` / `SO_SNDTIMEO`), `SIGPIPE` suppression, hard `8 KB` header and `64 KB` body caps (`413 Payload Too Large`), and strict `Content-Length` / `Transfer-Encoding` request-smuggling rejection (`400 Bad Request`).
  - Per-IP sliding-window rate limiter (`--rate-limit`, `429 Too Many Requests` + `Retry-After`), hard `--max-tokens-cap`, optional `--sandbox` post-bind confinement, constrained `response_format: {"type":"json_object"}` decoding, and defensive HTTP headers (`X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, `X-Frame-Options: DENY`).
- **Stdio MCP Server Hardening (`examples/13_mcp_stdio_server/mcp_server.c`)**: Exposes strictly read-only tools with closed-schema unknown-field rejection (`-32600`/`-32602`) and opt-in `--sandbox`.

### 5. Continuous Security & Fuzz Verification (`.github/workflows/security.yml`)
Every push, PR, and weekly scheduled run executes:
- **Static Analysis**: GCC `-fanalyzer` ultra-strict warning wall, `cppcheck`, and `shellcheck`.
- **Sanitizers, Differential Lockstep & Fuzzers**: Full ASan + UBSan + LSan suite (`tests/test_fuzz_security.c`, `tests/test_diff_fuzz.c`, `tests/test_isa_parity.c`) and ThreadSanitizer (TSan) concurrency race suite.
- **Valgrind Memcheck**: Full instruction-level memory checking across x86-64 assembly microkernels, runtime, format loaders, fuzzers, parity tests, CLI, and security-critical examples (`http_server`, `mcp_server`, `structured_json`).
- **ELF CFI & Hardening Gate**: Automated `readelf -n/-lW/-dW/-h` and `nm -D` verification asserting `IBT`/`SHSTK`, `GNU_RELRO`, `BIND_NOW`, `GNU_STACK RW`, `0 TEXTREL`, `PIE`, and chained `ASMIE_0.1`/`ASMIE_0.2` zero-leak symbol exports.

---

## Reporting a Vulnerability

**Please do NOT open a public GitHub issue for suspected security vulnerabilities** (including out-of-bounds reads/writes in model parsers, integer overflows, malformed GGUF/ONNX/SafeTensors/asmie crashes, sandbox or HTTP/MCP server bypasses, cryptographic defects, or assembly register corruption).

Instead, report vulnerabilities privately via:

1. **GitHub Private Vulnerability Reporting** *(preferred)*:
   **[https://github.com/xonoxitron/asmie/security/advisories/new](https://github.com/xonoxitron/asmie/security/advisories/new)**
2. **Direct Maintainer Contact**: If Private Vulnerability Reporting is unavailable on a fork or mirror, contact `@xonoxitron` privately via GitHub.

### What to Include in Your Report

- Affected component (e.g., `src/formats/format_gguf.c`, `src/platform/platform_sandbox.c`, `src/kernels/x86_64/...`, `examples/03_openai_http_server/http_server.c`, `bindings/python/asmie.py`)
- Commit hash or release version (`asmie-cli --host-features --json` output if applicable)
- Target platform, OS, CPU ISA, and compiler version
- Minimal proof-of-concept input or reproduction command (e.g., `make PROFILE=sanitize test`)
- Impact assessment (crash/DoS, OOB read/write, info leak, auth/sandbox bypass, or code execution)

### Response Timeline

- **Acknowledgment**: Within 48 hours of report receipt
- **Triage & Root Cause**: Within 5 business days
- **Fix & Coordinated Disclosure**: Security patches are prioritized and accompanied by regression tests under `make PROFILE=sanitize test` and `.github/workflows/security.yml` prior to public advisory disclosure.
