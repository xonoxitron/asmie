# Security Policy

**ASMIE (Assembly Inference Engine)** parses untrusted binary model containers (`.asmie`, GGUF, SafeTensors, ONNX protobuf, `llama2.c`) and executes hand-written assembly microkernels directly against raw memory buffers, `mmap` regions, and microcontroller Flash. We treat memory safety, integer overflow resistance, and bounds verification as first-class security requirements.

## Supported Versions

| Version | Supported | Notes |
| :--- | :---: | :--- |
| `0.1.x` / `main` | Yes | Active development; full ASan/UBSan CI coverage |

## Security Properties & Threat Model

1. **Zero-Allocation Hot Path**: Runtime execution operates inside a statically bounded `asmie_arena_t` verified by `asmie_liveness_verify()`, eliminating heap-use-after-free and runtime `malloc()` failure classes on the forward path.
2. **Untrusted Model Parsing**: All binary format loaders (`src/formats/`) validate header magic, version, alignment, tensor bounds, file offsets, and integer multiplication overflow prior to dereferencing `mmap` or Flash-XIP pointers. Native `.asmie` v1 files support optional IEEE 802.3 CRC32 verification (`ASMIE_FILE_FLAG_HAS_CRC32`).
3. **Non-Executable Stack**: Every assembly unit emits `.section .note.GNU-stack,"",%progbits` via `ASMIE_FILE_FOOTER` so ELF binaries never request an executable stack.
4. **Sanitizer Verification**: The full unit, format-parser, and runtime test suite is continuously verified under AddressSanitizer and UndefinedBehaviorSanitizer (`make PROFILE=sanitize test`).

## Reporting a Vulnerability

**Please do NOT open a public GitHub issue for suspected security vulnerabilities** (including out-of-bounds reads/writes in model parsers, integer overflows, malformed GGUF/ONNX/SafeTensors/asmie crashes, or assembly register corruption).

Instead, please report vulnerabilities privately using one of:

1. **GitHub Private Vulnerability Reporting** (preferred): Navigate to the repository's **Security -> Advisories -> Report a vulnerability** page.
2. **Direct Maintainer Contact**: If Private Vulnerability Reporting is unavailable on a fork or mirror, contact the repository owner privately via their GitHub profile contact information.

### What to Include in Your Report

- Affected component (e.g., `src/formats/format_gguf.c`, `src/kernels/x86_64/...`, `bindings/python/asmie.py`)
- Commit hash or release version (`asmie-cli --info` output if applicable)
- Target platform, OS, CPU ISA, and compiler version
- Minimal proof-of-concept input or reproduction command (e.g., `make PROFILE=sanitize test`)
- Impact assessment (crash/DoS, OOB read, OOB write, or potential code execution)

### Response Timeline

- **Acknowledgment**: Within 48 hours of report receipt
- **Triage & Root Cause**: Within 5 business days
- **Fix & Coordinated Disclosure**: Security patches are prioritized and accompanied by regression tests under `make PROFILE=sanitize test` prior to public advisory disclosure.
