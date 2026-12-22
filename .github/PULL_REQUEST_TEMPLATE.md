## Summary

Briefly explain what this PR changes and why.

Closes #(issue)

## Type of Change

- [ ] Assembly microkernel optimization / new ISA tier
- [ ] Core runtime, KV cache, arena planner, or speculative decoding
- [ ] Model format loader / converter (`src/formats/`, `tools/`)
- [ ] Bare-metal MCU firmware / footprint optimization (`mcu/`)
- [ ] Language bindings / CLI / installer / documentation

## Verification Checklist

Please check every item verified locally before requesting review:

- [ ] `make check-headers` passes across all 5 targets with zero warnings
- [ ] `make PROFILE=native test` passes
- [ ] `make PROFILE=sanitize test` passes with **zero** ASan/UBSan errors or memory leaks
- [ ] `make PROFILE=portable` compiles cleanly in pure `-ffreestanding` C99 mode
- [ ] Cross-compilation checks pass (`make PROFILE=aarch64`, `make mcu`) where applicable
- [ ] Zero external dependencies added; zero `malloc()`/`free()` on the inference hot path
- [ ] Assembly microkernels follow the `<= 6`-arg ABI contract in `docs/ISA_MICROKERNELS.md` and match `ASMIE_ISA_PORTABLE` oracle within normative tolerances (`docs/RESEARCH.md`)
- [ ] Documentation / bindings updated if public headers or CLI flags changed

## Benchmark / Footprint Impact (if applicable)

Paste before/after `make bench` or `make -C mcu size` numbers and CPU/MCU hardware details:

```text
Hardware:
Before:
After:
```
