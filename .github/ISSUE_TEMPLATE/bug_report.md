---
name: Bug Report
about: Report a crash, numerical mismatch, build failure, or format parsing bug in ASMIE
title: "[bug]: "
labels: ["bug", "triage"]
assignees: []
---

## Summary

A clear and concise description of the bug.

## Environment

Please paste the output of `asmie-cli --info` (if available) or fill in manually:

- **ASMIE Version / Commit**: (e.g., `v0.1.0` / `git rev-parse --short HEAD`)
- **OS & Kernel**: (e.g., Ubuntu 24.04 x86_64, macOS 15 arm64, Windows 11 x64, STM32F4 bare-metal)
- **CPU / MCU & Active ISA**: (e.g., Intel AVX2+FMA, Apple M3 NEON+DotProd, Cortex-M4F, RV64GC+RVV)
- **Compiler & Version**: (e.g., `gcc 13.3.0`, `clang 18`, `arm-none-eabi-gcc 13.2.1`, `MSVC 19.40`)
- **Build Profile / Command**: (e.g., `make PROFILE=native`, `make PROFILE=sanitize`, `cmake ...`)
- **Model Format & Architecture**: (e.g., GGUF v3 Q4_K LLaMA-3, `.asmie` TQ1_58, SafeTensors, ONNX, `llama2.c`)

## Reproduction Steps

1. Run `...`
2. Pass flags `...`
3. Observe `...`

## Expected Behavior vs. Actual Behavior

- **Expected**:
- **Actual**:

## Diagnostics & Sanitizer Output

- Does the bug also reproduce with `--isa portable` (or `PROFILE=portable`)? `[ ] Yes  [ ] No  [ ] Untested`
- Does `make PROFILE=sanitize test` report an ASan/UBSan error? If so, please paste the trace below:

```text
Paste logs, error messages, or ASan/UBSan stack traces here
```
