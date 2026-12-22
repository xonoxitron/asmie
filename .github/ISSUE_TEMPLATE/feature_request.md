---
name: Feature Request
about: Propose a new ISA microkernel, quantization format, LLM architecture, or DX improvement
title: "[feat]: "
labels: ["enhancement"]
assignees: []
---

## Motivation / Problem Statement

Describe the capability you want to unlock in ASMIE (e.g., a new CPU/MCU ISA microkernel, a new quantization block format, a new model architecture or container format, or a binding/tooling improvement).

## Proposed Design

Describe the proposed API, ABI, or microkernel approach:

- **Target Component**: `[ ] Assembly Microkernel  [ ] Runtime / Speculative  [ ] Format Loader  [ ] Bare-Metal MCU  [ ] Bindings / CLI / DX`
- **Zero-Dependency & Freestanding Impact**: Does this preserve zero external dependencies and `ASMIE_FREESTANDING=1` compatibility?
- **Memory / Footprint Impact**: Estimated RAM/SRAM or Flash delta (especially for `<24 KB` MCU profile).

## References

Link relevant arXiv papers, ISA architecture manuals, or model specifications.

## Willingness to Contribute

- [ ] I am willing to submit a PR implementing this feature (see `CONTRIBUTING.md` and `docs/PORTING.md`).
