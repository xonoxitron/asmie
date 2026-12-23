# AGENTS.md: ASMIE Engineering & Verification Contract

This file defines the architectural invariants, directory map, strict constraints, and verification commands for autonomous coding agents and contributors working on **ASMIE (Assembly Inference Engine)** (`v0.2.0`).

---

## 1. Non-Negotiable Engineering Invariants

1. **Zero External Dependencies**:
   - Core C99/Assembly (`include/asmie/`, `src/`, `mcu/`), CLI (`src/cli/`), all 14 examples (`examples/`), Python bindings/tools (`bindings/python/`, `tools/`), and Node.js WASM verifiers MUST use **only** ISO C99 / C++17 / Python 3 stdlib / standard Node.js V8 APIs. Never add external libraries, submodules, or `pip`/`npm` dependencies.
2. **Strictly Acyclic Freestanding C99 Headers (`include/asmie/*.h`)**:
   - Public headers may ONLY `#include` ISO C99 freestanding headers (`<stdint.h>`, `<stddef.h>`, `<stdbool.h>`, `<limits.h>`).
   - Must compile cleanly with `-std=c99 -Wall -Wextra -Werror -pedantic` across all 9 `make check-headers` targets (`c99`, `c11`, `c++17`, `freestanding`, `aarch64`, `armv7`, `cortex-m4`, `cortex-m4f`, `cortex-m0plus`).
   - Guard all OS-hosted APIs behind `#if !ASMIE_FREESTANDING` (and Linux-only sandbox APIs behind `#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING`).
3. **Zero-`malloc` Inference Hot Path & Frozen ABI**:
   - Never call `malloc()`/`free()` during token generation or forward-pass execution.
   - Never reorder or grow assembly-read structs (`asmie_gemm_params_t`, `asmie_rope_params_t`, `asmie_attn_params_t`, `asmie_ssm_params_t`, `asmie_barrier_t`, `asmie_kops_t`, `.asmie` v1 binary headers).
   - Preserve chained ELF symbol versioning in `pkg/libasmie.map` (`ASMIE_0.1` frozen; append new symbols in `ASMIE_0.2` or newer).
   - Keep `bindings/python/asmie.py` `ctypes.Structure` layouts 100% byte-for-byte identical (`sizeof`/`offsetof`) to `include/asmie/*.h`.
4. **Razor-Thin Bare-Metal Cortex-M0+ Flash & SRAM Budget**:
   - `build/mcu/asmie_cm0plus.elf` MUST stay strictly `< 24,576 B` (24 KB) `.text` (currently `24,404 B`, `cm4 20,996 B`, `cm4f 19,264 B`) and `< 16,384 B` (16 KB) static SRAM (currently `14,576 B`) (`make -C mcu clean all size verify-isa verify-qemu`).
   - Place non-MCU host features in separate `.c` translation units (stripped by `--gc-sections`) or guard them with `#if !ASMIE_ARCH_ARM_CORTEX_M`.
5. **Cross-ABI Assembly & Hardware CFI**:
   - Every microkernel in `asmie_kops_t` takes `<= 6` arguments and uses `src/kernels/common/asm_macros.inc` (`ASMIE_FUNC_HIDDEN` for internal kernels, `ASMIE_FILE_FOOTER` at EOF).
   - `ASMIE_FUNC_HIDDEN` automatically emits `endbr64` (x86-64 ELF CET) and `hint #34` / `bti c` (AArch64 ELF BTI), and `ASMIE_FILE_FOOTER` emits `.note.gnu.property` + non-executable `.note.GNU-stack`. Never leak ELF notes into Win64 PE-COFF or Mach-O builds.
   - Never touch `x18`/`w18` in AArch64 assembly (platform register on macOS/Windows).
   - Always call `asmie_kernels_init_checked()` or `asmie_cpu_check_isa()` before dispatching overridden ISA tiers; fail closed with `ASMIE_ERR_UNSUPPORTED`, never `SIGILL`.
6. **Zero Data Races & Zero Memory Errors**:
   - Never introduce mutable static globals in kernel dispatchers or forward passes (multiple concurrent `asmie_ctx_t` instances share one immutable `const asmie_model_t`).
   - Every change must pass ASan+UBSan+LSan, ThreadSanitizer (TSan), Valgrind Memcheck (`0` errors, `0` leaks), GCC `-fanalyzer`, `cppcheck`, and `shellcheck`.

---

## 2. Repository Map & Module Boundaries

| Path | Responsibility |
| :--- | :--- |
| `include/asmie/` | 7 strictly acyclic freestanding ISO C99 public headers (frozen ABI) |
| `src/kernels/common/` | `asm_macros.inc` (ELF/Mach-O/PE-COFF + CET/BTI) and `kernel_dispatch.c` |
| `src/kernels/portable/` | Zero-libc ISO C99 scalar oracle implementing all 57 `asmie_kops_t` slots |
| `src/kernels/x86_64/` | SSE2, AVX2+FMA+F16C, AVX-512F/BW/VL/VNNI assembly, CPUID, spin barrier |
| `src/kernels/aarch64/` | NEON, FP16, DotProd, I8MM, SVE2 assembly and dispatcher |
| `src/kernels/arm_mcu/` | ARMv7-A NEON, Cortex-M4/M4F DSP, Cortex-M0+ Thumb-1 assembly |
| `src/kernels/riscv/` | RV64GC + RVV 1.0 VLA assembly and dispatcher |
| `src/kernels/wasm/` | `wasm_simd128.wat` (WASM32 bounded) & `wasm64_simd128.wat` (Memory64) + C bridge |
| `src/platform/` | CPU probe, XIP/mmap/stream IO, threadpool, `platform_sec.c`, `platform_sandbox.c` |
| `src/core/` | Static-liveness arena, sink-ring KV cache, tokenizer, sampler, `grammar.c` |
| `src/formats/` | `.asmie` v1, GGUF, SafeTensors, ONNX protobuf, llama2.c loaders + `format_crypto.c` |
| `src/runtime/` | Universal forward graph (`forward.c`), high-level API (`api.c`), speculative decoding |
| `src/cli/` | Agent-native `asmie-cli` (`--json`, exit codes `0/1/2`, receipts, sandbox, profiler) |
| `mcu/` | Bare-metal Cortex-M4F, M4, and M0+ firmware, linker scripts, and QEMU harness |
| `examples/` | 14 auto-testable mainstream production examples (`examples/README.md`) |
| `bindings/` | Zero-pip Python 3 `ctypes` (`bindings/python/asmie.py`) & C++17/20 RAII (`bindings/cpp/asmie.hpp`) |
| `tests/` & `benchmarks/` | 6 test suites (incl. `test_fuzz_security`, `test_diff_fuzz`, `test_isa_parity`, `test_e2e_dx.sh`) & statistical `bench_asmie` |
| `tools/` & `scripts/` | Zero-dep `convert_to_asmie.py`, `gen_test_models.py`, POSIX/PowerShell installers |
| `assets/` & `docs/` | Swiss Architectural Silicon SVGs/PNGs, specs, benchmarks, porting, brand guide |

---

## 3. Required Verification Commands

Run the relevant subset during iteration and the full battery before any release commit:

```bash
# 1. Strict 9-target header ABI check
make check-headers

# 2. Native build, full test suite (all C suites), and all 14 examples
make PROFILE=native all shared test examples test-examples

# 3. Sanitizers (ASan+UBSan+LSan & ThreadSanitizer)
make PROFILE=sanitize all test
setarch x86_64 -R make PROFILE=tsan all test

# 4. Static analysis, shellcheck & ELF CET/BTI/RELRO/PIE/symbol-visibility audit
make audit

# 5. Pure freestanding C99 build (0 external libc/libm symbols)
make PROFILE=portable lib

# 6. Live QEMU cross-architecture verification (AArch64 6 tiers & ARMv7-A)
make PROFILE=aarch64 all test QEMU="qemu-aarch64-static -cpu max"
make PROFILE=armv7   all test QEMU="qemu-arm-static"

# 7. Bare-metal Cortex-M4F / M4 / M0+ strict <24 KB Flash & <16 KB SRAM gate
make -C mcu clean all size verify-isa verify-qemu run-sim

# 8. Out-of-tree CMake + Ninja + CTest + E2E DX suite
cmake -B /tmp/asmie_build -G Ninja -DASMIE_BUILD_SHARED=ON -DASMIE_BUILD_EXAMPLES=ON
cmake --build /tmp/asmie_build && ctest --test-dir /tmp/asmie_build --output-on-failure
rm -rf /tmp/asmie_build
bash tests/test_e2e_dx.sh
```
