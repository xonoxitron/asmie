# AGENTS.md: ASMIE Engineering & Verification Contract

This file defines the architectural invariants, directory map, strict constraints, and verification commands for autonomous coding agents and contributors working on **ASMIE (Assembly Inference Engine)** (`v0.5.0`).

---

## 1. Non-Negotiable Engineering Invariants

1. **Zero External Dependencies**:
   - Core C99/Assembly (`include/asmie/`, `src/`, `mcu/`), CLI (`src/cli/`), all 28 examples (`examples/`), all 5 polyglot bindings (`bindings/{python,cpp,node,go,rust}/`), tools (`tools/`), and Node.js/Bun WASM verifiers MUST use **only** ISO C99 / C++17 / Python 3 stdlib / standard Node.js V8 / Go stdlib / Rust `core`/`std` APIs. Never add external libraries, submodules, or `pip`/`npm`/`go.sum`/`crates.io` dependencies.
2. **Strictly Acyclic Freestanding C99 Headers (`include/asmie/*.h`)**:
   - Public headers (11 total, incl. standalone `asmie_accel.h`, `asmie_nano.h`, `asmie_frontier.h`, and `asmie_multimodal.h`) may ONLY `#include` ISO C99 freestanding headers (`<stdint.h>`, `<stddef.h>`, `<stdbool.h>`, `<limits.h>`).
   - Must compile cleanly with `-std=c99 -Wall -Wextra -Werror -pedantic` across all 9 `make check-headers` targets (`c99`, `c11`, `c++17`, `freestanding`, `aarch64`, `armv7`, `cortex-m4`, `cortex-m4f`, `cortex-m0plus`).
   - Guard all OS-hosted APIs behind `#if !ASMIE_FREESTANDING` (and Linux-only sandbox APIs behind `#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING`).
3. **Zero-`malloc` Inference Hot Path & Frozen ABI**:
   - Never call `malloc()`/`free()` during token generation, forward-pass execution, TurboQuant KV compression, `.asml` LoRA hot-swapping, or `ASPX` prefix restore.
   - Never reorder or grow assembly-read structs (`asmie_gemm_params_t`, `asmie_rope_params_t`, `asmie_attn_params_t`, `asmie_ssm_params_t`, `asmie_barrier_t`, `asmie_kops_t`, `.asmie` v1, `ASMN` Nano, `.asml` LoRA, & `ASPX` Prefix binary headers).
   - Preserve chained ELF symbol versioning in `pkg/libasmie.map` (`ASMIE_0.1`..`ASMIE_0.5` frozen; append future symbols in `ASMIE_0.6+`; currently **161** declared `ASMIE_API` symbols with 1:1 `include/asmie/*.h <-> pkg/libasmie.map <-> pkg/libasmie.def` parity, `0` leaks).
   - Keep `bindings/python/asmie.py` `ctypes.Structure` and `bindings/rust/src/ffi.rs` layouts 100% byte-for-byte identical (`sizeof`/`offsetof`) to `include/asmie/*.h`.
4. **Razor-Thin Bare-Metal MCU Flash & SRAM Budgets**:
   - **Full-Float MCUs** (`make -C mcu clean all size verify-isa verify-qemu run-sim`): `asmie_cm0plus.elf` MUST stay strictly `< 24,576 B` (24 KB) `.text` (currently `24,388 B`, `cm4 21,032 B`, `cm4f 19,304 B`) and `< 16,384 B` (16 KB) static SRAM (currently `14,576 B`).
   - **ASMIE-NANO Zero-Float MCUs** (`make mcu-nano && make -C mcu verify-nano-isa verify-nano-qemu run-nano-sim`): `asmie_nano_cm0plus.elf` (`2,956 B`), `asmie_nano_cm3_8k.elf` (`2,896 B`), and `asmie_nano_cm4.elf` (`2,952 B`) MUST stay strictly `< 3,072 B` (3 KB) `.text`, `< 2,048 B` (2 KB) static SRAM (currently `1,528 B`), with 0 `float`/`libgcc`/`libc`/`malloc` symbols.
   - Place non-MCU host & frontier features in separate `.c` translation units (stripped by `--gc-sections`) or guard them with `#if !ASMIE_ARCH_ARM_CORTEX_M`.
5. **Cross-ABI Assembly & Hardware CFI**:
   - Every microkernel in `asmie_kops_t` (and `src/kernels/*/x86_64_frontier.S`, `aarch64_frontier.S`) takes `<= 6` arguments and uses `src/kernels/common/asm_macros.inc` (`ASMIE_FUNC_HIDDEN` for internal kernels, `ASMIE_FILE_FOOTER` at EOF).
   - `ASMIE_FUNC_HIDDEN` automatically emits `endbr64` (x86-64 ELF CET) and `hint #34` / `bti c` (AArch64 ELF BTI), and `ASMIE_FILE_FOOTER` emits `.note.gnu.property` + non-executable `.note.GNU-stack`. Never leak ELF notes into Win64 PE-COFF or Mach-O builds.
   - Never touch `x18`/`w18` in AArch64 assembly (platform register on macOS/Windows).
   - Always call `asmie_kernels_init_checked()` or `asmie_cpu_check_isa()` before dispatching overridden ISA tiers; fail closed with `ASMIE_ERR_UNSUPPORTED`, never `SIGILL`.
6. **Zero Data Races & Zero Memory Errors**:
   - Never introduce mutable static globals in kernel dispatchers or forward passes (multiple concurrent `asmie_ctx_t` instances share one immutable `const asmie_model_t`).
   - Every change must pass ASan+UBSan+LSan, ThreadSanitizer (TSan), Valgrind Memcheck (`0` errors, `0` leaks), GCC `-fanalyzer`, `cppcheck --max-configs=1`, and `shellcheck`.

---

## 2. Repository Map & Module Boundaries

| Path | Responsibility |
| :--- | :--- |
| `include/asmie/` | 11 strictly acyclic freestanding ISO C99 public headers (incl. `asmie_accel.h`, `asmie_nano.h`, `asmie_frontier.h`, `asmie_multimodal.h`) |
| `src/kernels/common/` | `asm_macros.inc` (ELF/Mach-O/PE-COFF + CET/BTI) and `kernel_dispatch.c` |
| `src/kernels/portable/` | Zero-libc ISO C99 scalar oracle implementing all 57 `asmie_kops_t` slots |
| `src/kernels/x86_64/` | SSE2, AVX2+FMA+F16C, AVX-512F/BW/VL/VNNI, `x86_64_frontier.S` (FWHT/MXFP4/DeltaNet), CPUID, spin barrier |
| `src/kernels/aarch64/` | NEON, FP16, DotProd, I8MM, SVE2, `aarch64_frontier.S` (FWHT/MXFP4/DeltaNet) assembly & dispatcher |
| `src/kernels/arm_mcu/` | ARMv7-A NEON, Cortex-M4/M4F DSP, M0+ Thumb-1, Nano Thumb-1 (`268 B`) & Thumb-2 (`296 B`) |
| `src/kernels/riscv/` | RV64GC + RVV 1.0 VLA assembly and dispatcher |
| `src/kernels/wasm/` | `wasm_simd128.wat` (WASM32 bounded) & `wasm64_simd128.wat` (Memory64) + C bridge |
| `src/frontier/` | `frontier_kernels.c` & `frontier_runtime.c`: TurboQuant 3-bit FWHT KV, OCP `MXFP4`, Gated DeltaNet, `.asml` LoRA, `ASPX` Prefix & N-Gram spec |
| `src/multimodal/` | `asmie_multimodal.c`: 100% offline Whisper 80-bin Log-Mel audio, SigLIP/ViT patch embedder & cross-modal projector |
| `src/nano/` | `asmie_nano.c`: pure fixed-point zero-float `<3 KB` Flash / `<2 KB` SRAM engine |
| `src/platform/` | CPU probe, XIP/mmap/stream IO, threadpool, `platform_sec.c`, `platform_sandbox.c` |
| `src/core/` | Static-liveness arena, sink-ring + TurboQuant KV cache, tokenizer, sampler, `grammar.c` |
| `src/formats/` | `.asmie` v1, GGUF, SafeTensors, ONNX protobuf, llama2.c loaders (incl. `MXFP4`) + `format_crypto.c` |
| `src/runtime/` | Universal forward graph (`forward.c`, DeltaNet/iRoPE/QK-Norm, `asmie_eval_embedding`), `api.c`, speculation |
| `src/cli/` | Agent-native `asmie-cli` (`--json`, `--kv-type turboquant`, `--lora`, `--prefix-*`, `--spec-ngram`, `--embed`, `--nano-bench`, `0/1/2`) |
| `mcu/` | 6 bare-metal Cortex-M ELFs (3 Nano + 3 Full), QEMU harnesses & 4 board targets (`mcu/targets/`) |
| `examples/` & `deploy/` | 28 auto-testable production examples (`examples/README.md`) & Docker/Compose/K8s/systemd stack |
| `bindings/` | Zero-dep SDKs (`0.5.0`): `python/asmie.py`, `cpp/asmie.hpp`, `node/`, `go/`, `rust/` (`#![no_std]` + `std`) |
| `tests/` & `benchmarks/` | 10 C suites (incl. `test_accel`, `test_zero_malloc`, `test_frontier`, `test_nano`, `test_fuzz_security`, `test_diff_fuzz`, `test_isa_parity`, `test_e2e_dx.sh`), `bench_asmie`, `bench_prove.py` & `bench/run_head_to_head.py` |
| `tools/` & `scripts/` | `model_catalog.json` (18 models), `asmie_up.py`, `asmie-up{,.ps1}`, `convert_to_asmie.py`, `gen_test_models.py`, installers |
| `assets/` & `docs/` | Swiss Architectural Silicon SVGs/PNGs, specs, benchmarks, porting, brand guide |

---

## 3. Required Verification Commands

Run the relevant subset during iteration and the full battery before any release commit:

```bash
# 1. Strict 9-target header ABI check (all 11 headers incl. asmie_accel, asmie_nano, asmie_frontier, asmie_multimodal)
make check-headers

# 2. Native build, all 10 C test suites (8,301 checks), and all 28 examples
make PROFILE=native all shared test examples test-examples

# 3. Sanitizers (ASan+UBSan+LSan & ThreadSanitizer)
make PROFILE=sanitize all test
setarch x86_64 -R make PROFILE=tsan all test

# 4. Static analysis, shellcheck & ELF CET/BTI/RELRO/PIE/symbol-visibility audit (161 declared / 157 live symbols)
make audit

# 5. Pure freestanding C99 build (0 external libc/libm symbols)
make PROFILE=portable lib

# 6. Live QEMU cross-architecture verification (AArch64 6,543 checks & ARMv7-A 5,574 checks)
make PROFILE=aarch64 all test QEMU="qemu-aarch64-static -cpu max"
make PROFILE=armv7   all test QEMU="qemu-arm-static"

# 7. Bare-metal Full (<24 KB / <16 KB) & ASMIE-NANO (<3 KB / <2 KB) QEMU gates
make -C mcu clean all size verify-isa verify-qemu run-sim
make mcu-nano && make -C mcu verify-nano-isa verify-nano-qemu run-nano-sim

# 8. Out-of-tree CMake + Ninja + CTest, model picker, roofline proof & 10-gate E2E DX suite (incl. 6 SDKs)
cmake -B /tmp/asmie_build -G Ninja -DASMIE_BUILD_SHARED=ON -DASMIE_BUILD_EXAMPLES=ON
cmake --build /tmp/asmie_build && ctest --test-dir /tmp/asmie_build --output-on-failure
rm -rf /tmp/asmie_build
./scripts/asmie-up --selftest
make bench-prove
bash tests/test_e2e_dx.sh
```
