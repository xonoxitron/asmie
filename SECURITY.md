# Security Policy

**ASMIE (Assembly Inference Engine)** parses untrusted binary model containers (`.asmie`, `ASMN`, `.asml`, `ASPX`, GGUF, SafeTensors, ONNX protobuf, `llama2.c`), executes hand-written assembly microkernels directly against raw memory buffers, `mmap` regions, and microcontroller Flash, and ships zero-dependency OpenAI/Ollama HTTP/SSE and stdio MCP servers. We treat memory safety, hardware CFI, cryptographic artifact integrity, OS sandboxing, and API abuse prevention as first-class security requirements.

## Supported Versions

| Version | Supported | Notes |
| :--- | :---: | :--- |
| `0.5.x` / `main` | Yes | Active flagship release (`v0.5.0`); full CI + Security & Hardening Gate (`ASMIE_0.1..0.5`, 161 declared / 157 live symbols, explicit `0`-malloc gate) |
| `0.4.x` | Security fixes | Previous release (`v0.4.1`; 100% ABI-compatible via chained `ASMIE_0.1..0.5`) |
| `0.1.x` - `0.3.x` | End of life | Upgrade to `0.5.0` (frozen `ASMIE_0.1..0.3` ABI preserved) |

---

## Threat Model & Built-In Security Countermeasures

### 1. Untrusted Model Container Parsing & Cryptographic Integrity (`src/formats/`, `src/frontier/`, `src/nano/`)
- **Strict Bounds & Overflow Validation**: Every loader (`.asmie` v1, `ASMN` Nano, `.asml` LoRA, `ASPX` Radix Prefix, GGUF v2/v3, SafeTensors, ONNX protobuf, `llama2.c`) validates magic headers, versions, power-of-two alignments, tensor dimensions, file offsets, CRC32 checksums, and checked 64-bit multiplication/addition overflows prior to dereferencing `mmap` or Flash-XIP pointers.
- **Cryptographic SHA-256 Digest Pinning & HMAC-SHA256 Receipts**: Freestanding FIPS 180-4 SHA-256 and RFC 2104 HMAC-SHA256 (`src/formats/format_crypto.c`) support caller-pinned model and LoRA digests (`--verify-sha256`, `--lora-sha256`, `asmie_load_options_t.expected_sha256`), optional trailing 32B `.asmie` / `.asml` SHA-256 digests (`ASMIE_FILE_FLAG_HAS_SHA256`, `ASMIE_LORA_FLAG_HAS_SHA256`), constant-time digest/MAC verification (`asmie_ct_memeq()`), and authenticated execution receipts (`--receipt` + `--receipt-key` / `ASMIE_RECEIPT_KEY`).
- **Atomic Symlink-Safe Export & `0600` CLI Output Hygiene**: `asmie_native_export_file()` and `asmie_lora_export_file()` write to a sibling temporary file with `O_CREAT | O_EXCL | O_NOFOLLOW | O_WRONLY` (`0600`) + `fsync()` on POSIX (and `_O_CREAT | _O_EXCL | _O_BINARY` + `MoveFileExA` on Windows) before atomic `rename()`. CLI `--prefix-save` and `--receipt` outputs likewise open files with `O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC` (`0600`), preventing symlink clobber and world-readable receipts or KV cache snapshots.
- **Anti-Path-Traversal**: ONNX `external_data` locations are strictly validated against directory traversal (`..`), absolute paths, and null-byte injection (verified by adversarial payloads in `tests/test_fuzz_security.c`).
- **Anti-DoS Recursion & Complexity Caps**: Nested JSON/GGUF/protobuf structures enforce hard recursion-depth (`FMT_MAX_JSON_DEPTH`, `FMT_MAX_GGUF_DEPTH`, `FMT_MAX_ONNX_DEPTH`) and metadata-arena allocation caps to prevent stack-exhaustion and memory-exhaustion DoS.
- **Tokenizer Algorithmic-DoS Cap**: `src/core/tokenizer.c` caps maximum input byte length and BPE merge passes to eliminate `O(N^2)` CPU-exhaustion attacks on hostile giant inputs.

### 2. Fail-Closed ISA Validation, Secret Zeroization & Concurrency Safety (`src/platform/`, `src/core/`, `src/runtime/`)
- **Fail-Closed Host ISA Gating**: `asmie_cpu_check_isa()` and `asmie_kernels_init_checked()` validate requested ISA override masks against probed CPUID/XGETBV/HWCAP capabilities before installing assembly kernels, failing closed with `ASMIE_ERR_UNSUPPORTED` and exact missing bits instead of crashing with `SIGILL`.
- **Zero-Allocation Hot Path & Secret Zeroization**: Runtime execution operates inside a statically bounded `asmie_arena_t` verified by `asmie_liveness_verify()`. Sensitive activations, KV caches, TurboQuant KV state, logits, embeddings, sampler history, and HMAC keys are scrubbable via compiler-barrier-protected `asmie_secure_zero()`, `asmie_ctx_zeroize()`, and `asmie_nano_ctx_zeroize()` (auto-triggered on context teardown via `ASMIE_CTX_FLAG_ZEROIZE_ON_FREE` / `--zeroize`).
- **Opt-In Linux Process Sandboxing (`src/platform/platform_sandbox.c`)**: `asmie_sandbox_lock()` (and `--sandbox` in `asmie-cli`, `http_server`, and `mcp_server`) applies irreversible kernel confinement after model load: `PR_SET_NO_NEW_PRIVS`, `RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_CORE(0)`, optional Landlock read-only filesystem rules, and `seccomp-bpf` syscall filtering blocking `execve`/`execveat`/`fork`/`vfork`/`ptrace`/`mount`/`mount_setattr`/`bpf`/`kexec_load`/`kexec_file_load`/`chroot`/`setuid`/`setgid`/`init_module`/`finit_module`/`delete_module`/`pivot_root`/`unshare`/`setns`/`process_vm_writev`/`userfaultfd`/`io_uring_setup` (plus network syscalls unless explicitly permitted).
- **Descriptor Hygiene & Race-Free Concurrency**: Opened model FDs set `O_CLOEXEC` (when supported). Immutable `const asmie_model_t` weights are verified race-free across concurrent `asmie_ctx_t` worker threads under ThreadSanitizer (`make PROFILE=tsan test`).

### 3. Hardware CFI, Binary Hardening & Symbol-Visibility Hygiene (`Makefile`, `CMakeLists.txt`, `src/kernels/`)
Hosted Linux/macOS/Windows builds enforce defense-in-depth binary hardening while keeping freestanding/MCU profiles zero-libc clean:
- **Hardware Control-Flow Integrity (x86-64 CET & AArch64 BTI)**: Hosted x86-64 ELF objects compile with `-fcf-protection=full` and emit `endbr64` + `.note.gnu.property` (`GNU_PROPERTY_X86_FEATURE_1_AND = IBT | SHSTK`). Hosted AArch64 ELF objects compile with `-mbranch-protection=bti` and emit `bti c` (`hint #34`) + `GNU_PROPERTY_AARCH64_FEATURE_1_AND = BTI`.
- **Non-Executable Stack (`GNU_STACK RW`)**: Every assembly unit emits `.section .note.GNU-stack,"",%progbits` via `ASMIE_FILE_FOOTER`, paired with `-Wl,-z,noexecstack`.
- **Full RELRO + Immediate Binding + PIE**: Hosted Linux `libasmie.so.0` (`SONAME = libasmie.so.0`), `asmie-cli`, and C/C++ examples link with `-Wl,-z,relro,-z,now,-z,noexecstack`, `-fPIE -pie`, and **zero `TEXTREL`**.
- **Stack Canaries & Fortification**: Hosted builds enable `-fstack-protector-strong` and `-D_FORTIFY_SOURCE=2` (at `-O2`/`-O3`).
- **Chained Versioned Dynamic Export Surface**: Hosted builds compile with `-fvisibility=hidden` and internal assembly microkernels use `ASMIE_FUNC_HIDDEN` (`.hidden` on ELF, `.private_extern` on Mach-O), paired with chained ELF version tags `ASMIE_0.1` -> `ASMIE_0.2` -> `ASMIE_0.3` -> `ASMIE_0.4` -> `ASMIE_0.5` in `pkg/libasmie.map` exporting strictly **161** declared (`157` live hosted) public `ASMIE_API` `asmie_*` symbols (`0` leaks).

### 4. CLI, OpenAI/Ollama Sidecar, HTTP/SSE Server, Downloader & Stdio MCP Server Countermeasures (`src/cli/`, `examples/`, `tools/`)
- **CLI Caps & Machine Exit Codes**: `asmie-cli` enforces strict exit codes (`0` ok, `1` runtime/verify error, `2` usage error), caps `--max-tokens`, `--threads`, `--ring-cap`, and prompt length, and supports clean `SIGINT` cancellation during streaming.
- **HTTP/SSE Server Hardening (`examples/03_openai_http_server/http_server.c`)**:
  - Binds strictly to loopback **`127.0.0.1`** by default (explicit `--host 0.0.0.0` required for network exposure, warning if unauthenticated).
  - Optional Bearer token authentication (`--api-key` / `ASMIE_API_KEY`) using **constant-time byte comparison** (`401 Unauthorized`).
  - Anti-Slowloris socket timeouts (`SO_RCVTIMEO` / `SO_SNDTIMEO`), `SIGPIPE` suppression, hard `8 KB` header and `64 KB` body caps (`413 Payload Too Large`), and strict `Content-Length` / `Transfer-Encoding` request-smuggling rejection (`400 Bad Request`).
  - Per-IP sliding-window rate limiter (`--rate-limit`, `429 Too Many Requests` + `Retry-After`), hard `--max-tokens-cap`, optional `--sandbox` post-bind confinement, constrained `response_format: {"type":"json_object"}` decoding, and defensive HTTP headers (`X-Content-Type-Options: nosniff`, `Cache-Control: no-store`, `X-Frame-Options: DENY`).
- **OpenAI + Ollama Production Sidecar Hardening (`examples/22_ollama_openai_sidecar/asmie_sidecar.py`)**: Enforces 30s per-connection socket timeouts (Slowloris defense), rejects `Transfer-Encoding` and duplicate `Content-Length` request smuggling (`400`), enforces constant-time Bearer auth (`hmac.compare_digest`), caps body size (`413`) and tokens, sanitizes HTTP `500` error bodies (logging details to `stderr` only), and pairs with hardened `deploy/{Dockerfile,docker-compose.yml,k8s-sidecar.yaml,asmie-sidecar.service}`.
- **Model Bootstrapper Download Security (`tools/asmie_up.py`)**: Rejects non-HTTPS schemes, path traversal, and HTTPS-to-HTTP/file redirect downgrades (`_HttpsOnlyRedirectHandler`), using atomic temp-file writes and SHA-256 checksum reporting.
- **Stdio MCP Server Hardening (`examples/13_mcp_stdio_server/mcp_server.c`)**: Implements MCP `2025-06-18` (with backward-compatible `2024-11-05` negotiation), exposes strictly read-only tools with closed-schema unknown-field rejection (`-32600`/`-32602`), enforces cross-platform user-space canonical `realpath()`/`_fullpath()` containment for `--readonly-dir` (closing symlink, `..`, and sibling-prefix escapes even without Linux Landlock), rejects JSON `\u0000` NUL smuggling, and supports opt-in `--sandbox`.

### 5. Continuous Security, Supply-Chain & Fuzz Verification (`.github/workflows/`)
Every push, PR, and weekly scheduled run executes:
- **Pinned Node-24 Supply Chain**: All GitHub Actions across `ci.yml`, `security.yml`, and `release.yml` are pinned to immutable 40-char commit SHAs (enforced by `scripts/check_version_parity.py`), with SLSA build provenance attestations (`actions/attest-build-provenance`) and `SHA256SUMS.txt` on tagged releases.
- **Static Analysis**: GCC `-fanalyzer` ultra-strict warning wall, `cppcheck`, `shellcheck`, and `ruff`.
- **Sanitizers, Differential Lockstep & Fuzzers**: Full ASan + UBSan + LSan suite across all 10 C test suites (`tests/test_accel.c`, `tests/test_zero_malloc.c`, `tests/test_fuzz_security.c`, `tests/test_diff_fuzz.c`, `tests/test_isa_parity.c`, `tests/test_nano.c`, `tests/test_frontier.c`) and ThreadSanitizer (TSan) concurrency race suite.
- **Valgrind Memcheck**: Full instruction-level memory checking across x86-64 assembly microkernels, runtime, format loaders, Nano, frontier, accel, fuzzers, parity tests, CLI, and security-critical examples (`http_server`, `mcp_server`, `structured_json`, frontier & multimodal examples).
- **ELF CFI & Hardening Gate**: Automated `readelf -n/-lW/-dW/-h` and `nm -D` verification asserting `IBT`/`SHSTK`, `GNU_RELRO`, `BIND_NOW`, `GNU_STACK RW`, `0 TEXTREL`, `PIE`, and chained `ASMIE_0.1..0.5` zero-leak symbol exports (`161` declared / `157` live symbols).

---

## Reporting a Vulnerability

**Please do NOT open a public GitHub issue for suspected security vulnerabilities** (including out-of-bounds reads/writes in model parsers, integer overflows, malformed GGUF/ONNX/SafeTensors/asmie/ASMN/ASML crashes, sandbox or HTTP/sidecar/MCP server bypasses, cryptographic defects, or assembly register corruption).

Instead, report vulnerabilities privately via:

1. **GitHub Private Vulnerability Reporting** *(preferred)*:
   **[https://github.com/xonoxitron/asmie/security/advisories/new](https://github.com/xonoxitron/asmie/security/advisories/new)**
2. **Direct Maintainer Contact**: If Private Vulnerability Reporting is unavailable on a fork or mirror, contact `@xonoxitron` privately via GitHub.

### What to Include in Your Report

- Affected component (e.g., `src/formats/format_gguf.c`, `src/platform/platform_sandbox.c`, `src/kernels/x86_64/...`, `examples/03_openai_http_server/http_server.c`, `examples/13_mcp_stdio_server/mcp_server.c`, `examples/22_ollama_openai_sidecar/asmie_sidecar.py`, `bindings/python/asmie.py`)
- Commit hash or release version (`asmie-cli --host-features --json` output if applicable)
- Target platform, OS, CPU ISA, and compiler version
- Minimal proof-of-concept input or reproduction command (e.g., `make PROFILE=sanitize test`)
- Impact assessment (crash/DoS, OOB read/write, info leak, auth/sandbox bypass, or code execution)

### Response Timeline

- **Acknowledgment**: Within 48 hours of report receipt
- **Triage & Root Cause**: Within 5 business days
- **Fix & Coordinated Disclosure**: Security patches are prioritized and accompanied by regression tests under `make PROFILE=sanitize test` and `.github/workflows/security.yml` prior to public advisory disclosure.
