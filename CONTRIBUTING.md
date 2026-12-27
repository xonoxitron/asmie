# Contributing to ASMIE

Thank you for your interest in contributing to **ASMIE (Assembly Inference Engine)**! Whether you are hand-tuning an AVX-512/SVE2/RVV/Helium assembly microkernel, adding a new model architecture or quantization format, shrinking bare-metal MCU Flash bytes, or improving documentation and bindings, we welcome high-craft contributions.

---

## Core Engineering Principles

Before opening a pull request, please keep ASMIE's non-negotiable architectural pillars in mind:

1. **Zero External Dependencies**: Core C99/Assembly code (`include/asmie/`, `src/`) and Python tools/bindings (`tools/`, `bindings/python/`) MUST remain 100% dependency-free (ISO C99 / Python 3 stdlib only).
2. **100% Freestanding Headers & Core**:
   - Every header in `include/asmie/` may ONLY include ISO C99 freestanding headers (`<stdint.h>`, `<stddef.h>`, `<stdbool.h>`, `<limits.h>`).
   - Every `.c` file in `src/core/`, `src/runtime/`, `src/platform/`, `src/formats/`, and `src/kernels/portable/` MUST compile cleanly across **all 9 build targets** (`c99`, `c11`, `c++17`, `portable` freestanding, `aarch64`, `armv7`, `cortex-m4`, `cortex-m4f`, `cortex-m0plus`) with `-std=c99 -Wall -Wextra -Werror -pedantic`.
   - Guard OS-hosted features (`<stdio.h>`, `<stdlib.h>`, `<pthread.h>`, `<sys/mman.h>`) strictly behind `#if !ASMIE_FREESTANDING`.
3. **Zero-`malloc` Inference Hot Path**: Never call `malloc()` or `free()` during token generation or forward-pass execution. All scratch memory belongs inside `asmie_arena_t` and the static-liveness planner (`asmie_liveness_plan()`).
4. **Strict Cross-ABI Kernel Contract**:
   - Every assembly kernel in `asmie_kops_t` takes `<= 6` arguments (prefer `<= 4` pointer/integer args on hot loops) and never returns `float` by value.
   - Always use `src/kernels/common/asm_macros.inc` so ELF, Mach-O, PE-COFF (Win64 XMM6-XMM15 preservation!), AAPCS64, AAPCS32, and RISC-V psABI stay unified.
   - Every x86_64 AVX2/AVX-512 kernel MUST end with `vzeroupper` (handled automatically by `ASMIE_X64_EPILOGUE` when `use_avx=1`).
5. **Numerical Oracle Equivalence**: Every assembly microkernel MUST match the freestanding `ASMIE_ISA_PORTABLE` C99 oracle (and FP64 reference in `tests/test_kernels.c`) within the normative tolerances documented in [`docs/RESEARCH.md`](docs/RESEARCH.md) (exact integer match on `TQ1_58` LUT; `< 1e-5` relative error on float/quantized kernels).

---

## Development Setup & Verification Checklist

Clone and build locally:

```bash
git clone https://github.com/xonoxitron/asmie.git
cd asmie
make
```

Before submitting a PR, run the full local verification matrix:

```bash
# 1. Verify headers compile cleanly across all 9 targets
make check-headers

# 2. Native optimized build + full unit/runtime/format/fuzz test suite
make PROFILE=native test

# 3. AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (zero leaks, zero UB!)
make PROFILE=sanitize test

# 4. ThreadSanitizer concurrency race check (zero data races!)
setarch x86_64 -R make PROFILE=tsan test

# 5. Pure freestanding C99 build (zero libc, zero asm)
make PROFILE=portable lib

# 6. Build & live-test all 28 production examples + static security & parity audits
make test-examples
make audit
python3 scripts/check_version_parity.py

# 7. Cross-compilation checks (if cross-toolchains are installed)
make PROFILE=aarch64 all
make PROFILE=armv7 all
make mcu

# 8. C++17/C++20 & Python bindings + shellcheck verification
g++ -std=c++20 -Wall -Wextra -Werror -pedantic -Wshadow -Iinclude -Ibindings/cpp \
    -x c++ -c -o /dev/null - <<< '#include "asmie.hpp"'
python3 -m py_compile bindings/python/asmie.py
shellcheck -S style -s sh scripts/install.sh
```

---

## Where to Start

- **Adding a new CPU ISA or MCU target?** Read [`docs/PORTING.md`](docs/PORTING.md) and [`docs/ISA_MICROKERNELS.md`](docs/ISA_MICROKERNELS.md).
- **Optimizing a microkernel?** Check [`docs/RESEARCH.md`](docs/RESEARCH.md) and run `make bench` before and after; include exact before/after GFLOP/s, GB/s, or tok/s numbers and hardware details in your PR description.
- **Adding a model format or LLM architecture?** Read [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and add a cross-format equivalence test in `tests/test_formats.c` or `tests/test_runtime.c`.

---

## Pull Request Workflow

1. Fork the repository and create a focused feature branch (`git checkout -b feat/avx512-tq158` or `fix/gguf-alignment`).
2. Keep commits atomic and descriptive; explain *why* as well as *what*.
3. Do not commit generated build artifacts (`build/`), temporary model binaries, or unrelated formatting churn.
4. Fill out the [Pull Request Template](.github/PULL_REQUEST_TEMPLATE.md) with test & benchmark results.
5. By submitting a contribution, you agree that your work will be licensed under the repository's [MIT License](LICENSE).
