# ASMIE: Universal Cross-Platform ISA & Assembly Microkernel Specification

> **Document Owner**: Principal ISA & Assembly Microkernel Designer (`isa-designer`)
> **Companion Artifacts**:
> - Universal macro header: [`src/kernels/common/asm_macros.inc`](../src/kernels/common/asm_macros.inc)
> - Public C ABI & vtable: [`include/asmie/asmie_kernels.h`](../include/asmie/asmie_kernels.h), [`include/asmie/asmie_types.h`](../include/asmie/asmie_types.h)
> - Research & math foundations: [`docs/RESEARCH.md`](./RESEARCH.md)

---

## 1. Target Platforms, Host Profile & ISA Dispatch Hierarchy

### 1.1 Verified Development Host & Cross-Toolchain Matrix

| Property | Verified Host Value |
| :--- | :--- |
| **Host CPU** | Intel Core i7-8850H @ 2.60 GHz (Coffee Lake, Family 6 Model 158, 6 Cores / 12 Threads) |
| **Host Cache Hierarchy** | L1d: 32 KiB/core (6×), L1i: 32 KiB/core (6×), L2: 256 KiB/core (6×), L3: 9 MiB shared |
| **Host x86_64 ISA Flags** | `sse2`, `ssse3`, `sse4_1`, `sse4_2`, `avx`, `avx2`, `fma`, `f16c`, `bmi1`, `bmi2`, `popcnt`, `movbe`, `adx`, `3dnowprefetch`, `erms`, `clflushopt`, `rdtscp` (no AVX-512 on host; AVX-512 kernels assembled & verified statically and runtime-dispatched via `CPUID`) |
| **x86_64 Toolchain** | `gcc` 13.3.0 (Ubuntu 24.04), GNU `as` / `ld` 2.42 |
| **AArch64 Cross-Toolchain** | `aarch64-linux-gnu-gcc` 13.3.0, GNU `as` 2.42 (`+dotprod`, `+i8mm`, `+fp16`, `+sve2`, BTI) |
| **ARM MCU Cross-Toolchain** | `arm-none-eabi-gcc` 13.2.1, GNU `as` 2.42 (`cortex-m0plus`, `cortex-m4`, `cortex-m7`, `cortex-m55`) |

### 1.2 Universal 6-Architecture, 13-Tier Runtime & Build Dispatch Hierarchy

Every platform selects the highest supported microkernel tier via `asmie_kernels_init()` (runtime `CPUID`/`XGETBV` on x86_64, `getauxval(AT_HWCAP)` / `sysctlbyname` on AArch64, `hwprobe` on RISC-V, feature probe on WASM, and compile-time `-mcpu=` profile selection on bare-metal Cortex-M):

| Arch | Priority Tier | Required ISA Extensions | Vector Width | Primary Hot Instructions | Target Footprint / Class |
| :--- | :---: | :--- | :---: | :--- | :--- |
| **x86_64** | 1 | `AVX-512F + BW + VL + VNNI (+BF16/+FP16)` | 512-bit (`zmm0..31`) | `vfmadd231ps`, `vpdpbusd`, `vdpbf16ps`, `vpshufb zmm` | Xeon / EPYC / Zen4+ |
| **x86_64** | 2 | `AVX2 + FMA + F16C (+AVX-VNNI)` *(Host Native)* | 256-bit (`ymm0..15`) | `vfmadd231ps`, `{vex} vpdpbusd`, `vpmaddubsw`, `vpshufb`, `vcvtph2ps` | Desktop / Laptop / Cloud (Alder Lake+ AVX-VNNI) |
| **x86_64** | 3 | `SSE2 (+SSSE3)` *(Baseline)* | 128-bit (`xmm0..15`) | `mulps`, `addps`, `pmaddubsw`, `pshufb` | Any x86_64 since 2003 |
| **AArch64** | 1 | `SVE2` | VLA 128-2048b (`z0..31`) | `fmla z`, `sdot z`, `tbl z` | Neoverse V2 / Graviton4 / ARMv9 |
| **AArch64** | 2 | `NEON + DotProd + I8MM + FP16` | 128-bit (`v0..31`) | `smmla`, `sdot`, `fmla v.8h`, `tbl` | Apple M2-M4 / Graviton3 / Cortex-X2+ |
| **AArch64** | 3 | `NEON + DotProd + FP16` | 128-bit (`v0..31`) | `sdot`, `fmla`, `tbl`, `saddw`/`saddw2` | Apple M1 / Graviton2 / Pi 5 / Phones |
| **AArch64** | 4 | `NEON` *(ARMv8.0 Baseline)* | 128-bit (`v0..31`) | `fmla v.4s`, `smull`/`smlal2`, `tbl` | Pi 3/4 / Any 64-bit ARM |
| **ARM MCU** | 1 | `ARMv8.1-M MVE (Helium)` | 128-bit (`q0..7`) | `vmladava.s8`, `vfma.f32`, `dls`/`le`, `vpt` | Cortex-M55 / M85 AI MCUs |
| **ARM MCU** | 2 | `ARMv7E-M DSP (+FPv4/5)` | 32-bit SWAR + VFP | `smlad`, `sxtb16`, `uxtb16`, `vfma.f32`, `ssat` | Cortex-M4 / M7 / M33 (<24KB Flash) |
| **ARM MCU** | 3 | `ARMv6-M Thumb-1` | 32-bit Scalar/SWAR | `ldrsb` 1-cycle LUT, SWAR bit-parallel, 0-mul TQ1_58 | Cortex-M0 / M0+ (<16KB Flash, <32KB SRAM) |
| **RISC-V** | 1 | `RV64GC + RVV 1.0` | VLA (`v0..31`, `vsetvli`) | `vfmacc.vf`, `vwmacc.vv`, `vrgather.vv` | SpacemiT / Xuantie / SiFive P670 |
| **RISC-V** | 2 | `RV64GC` / `RV32IM` | Scalar / SWAR | `fmadd.s`, `mul`, LUT/SWAR | General RISC-V / ESP32-C3/C6 |
| **WASM** | 1 | `SIMD128 (.wat)` | 128-bit (`v128`) | `f32x4.mul/add`, `i32x4.dot_i16x8_s`, `i8x16.swizzle` | Browsers / Wasmtime / Cloudflare Edge |
| **Portable** | ∞ | ISO C99 Freestanding (`-ffreestanding`) | Scalar | Exact bit-reference fallback | Any CPU on Earth |

### 1.3 Single-Binary Multi-ISA Compilation Discipline

1. **x86_64**: GNU `as` and Clang-IAS assemble SSE2, AVX2, FMA, F16C, and AVX-512F/BW/VL/VNNI instructions in `.S` files **without** passing `-mavx2` or `-mavx512f` globally to C compilation units. Thus C code remains SSE2-portable while `src/kernels/x86_64/*_{sse2,avx2,avx512}.S` compile into one universal binary. Every AVX/AVX2/AVX-512 kernel **must** execute `vzeroupper` before returning.
2. **AArch64**: `.S` files for extended tiers invoke `ASMIE_A64_EXT_DOTPROD`, `ASMIE_A64_EXT_I8MM`, `ASMIE_A64_EXT_FP16`, or `ASMIE_A64_EXT_SVE2` (expanding to `.arch_extension ...`), enabling a single universal AArch64 binary without per-file `-march=` overrides.
3. **ARM Cortex-M**: Bare-metal firmware targets a fixed MCU at compile time (`-mcpu=cortex-m0plus`, `-mcpu=cortex-m4`, `-mcpu=cortex-m55`), linking ONLY the single chosen tier to keep total engine Flash under **24 KB**.

---

## 2. Calling Conventions, Binary Format Portability & Strict <=6-Arg ABI

### 2.1 Cross-Platform Calling Convention & Binary Format Matrix

| ABI / Platform | Int/Ptr Args (1..6) | Float Arg 5 (`eps`) | Callee-Saved GPRs | Callee-Saved SIMD/FP | Stack Align | Obj Format / Symbol / Stack Note |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **x86_64 SysV** (Linux/BSD/macOS) | `rdi, rsi, rdx, rcx, r8, r9` | `xmm0` | `rbx, rbp, r12-r15` | *None* | 16B (call: 8 mod 16) | ELF: `sym`, `%function`, `.note.GNU-stack,"",%progbits`<br>Mach-O: `_sym`, `.private_extern`, `L_` local labels |
| **x86_64 Win64** (Windows PE-COFF) | `rcx, rdx, r8, r9`, `[rsp+40]`, `[rsp+48]` | `dword [rsp+40]` | `rbx, rbp, rdi, rsi, r12-r15` | **`xmm6-xmm15`** (160B, low 128b) | 16B (+32B shadow) | PE-COFF: `sym`, `.def/.endef`, `.section .rdata,"dr"` |
| **AArch64 AAPCS64** (Linux & Apple Silicon) | `x0-x5` | `s0` | `x19-x28, x29(fp), x30(lr)` *(**`x18` FORBIDDEN!**)* | `d8-d15` (low 64b of `v8-v15`) | 16B (hardware enforced) | ELF: `adrp`+`:lo12:`, `.p2align 6`, optional `bti c`<br>Mach-O: `_sym`, `adrp`+`@PAGE`/`@PAGEOFF`, `.p2align 6` |
| **ARM32 AAPCS32** (Cortex-M0+/M4/M7/M55) | `r0-r3`, `[sp+0]`, `[sp+4]` | HardFP: `s0`<br>SoftFP/M0+: `[sp+0]` | `r4-r11, lr` *(M0+ `push` low regs `r4-r7` only!)* | `s16-s31` / `d8-d15` (`q4-q7` MVE) | 8B (public boundary) | ELF: `.syntax unified`, `.thumb`, `.thumb_func` BEFORE label, `%function`, `%progbits` (NEVER `@`: comment char!) |
| **RISC-V psABI** (RV64GC / RV32IM + RVV) | `a0-a5` | HardFP: `fa0`<br>SoftFP: `a4` | `s0-s11, ra` | `fs0-fs11` *(ALL RVV `v0-v31` volatile!)* | 16B | ELF: `ld`/`sd` (RV64) vs `lw`/`sw` (RV32), `%function` |
| **WASM SIMD128** (`.wat`) | `i32`/`i64` params (`local.get 0..5`) | `f32` param | N/A (virtual locals) | N/A (virtual `v128` locals) | Linear memory | `(import "env" "memory" (memory 1))` |

### 2.2 Strict <=6-Argument & Zero-Float-Return ABI Contract

To guarantee zero-overhead assembly wrappers across SysV, Win64, AAPCS64, AAPCS32 (both hardfp and soft-float M0+), and RISC-V:

1. **Hard Ceiling of 6 Arguments**: Every function pointer in `asmie_kops_t` takes **at most 6 scalar/pointer parameters**. Any kernel needing >6 parameters (`gemm_tiled_*`, `rope_f32`, `flash_attn_head_f32`) packs extra dimensions/strides into a compact, fixed-layout `const asmie_*_params_t *p` struct passed in a single pointer register.
2. **Zero `float` Return Values**: Functions such as `vec_dot_*` write their scalar result through `float *out` (`ARG1`) and return `void`. This eliminates the ARM32 soft-float (`r0`) vs hard-float (`s0`) and RV32I vs RV64F return-register split completely.
3. **Single Float-By-Value Trailing Arguments**: Only `vec_fma_scale_f32` (3 ptr/int + arg 4 `float scale`), `rmsnorm_f32` / `rmsnorm_quant_q8_0` (4 ptr/int + arg 5 `float eps`), and `layernorm_f32` (5 ptr/int + arg 6 `float eps`) accept a trailing scalar `float`. Every architecture has dedicated macros (`ASMIE_X64_PROLOGUE_{3P_1F,4P_1F,5P_1F}`, handling Win64 `xmm3` for slot 4 and `[rsp+40]`/`[rsp+48]` for slots 5-6, plus `ASMIE_ARM32_LOAD_F32_ARG{4,5,6}`, and `ASMIE_RV_LOAD_F32_ARG{4,5,6}`; on AArch64 it always arrives in `s0`).
4. **Canonical x86_64 Internal Register Model**: All x86_64 `.S` files use `.intel_syntax noprefix` and write kernel bodies once against canonical SysV registers (`ARG1=rdi .. ARG6=r9`). On Linux/macOS, `ASMIE_X64_PROLOGUE` emits **zero** register moves and **zero** XMM spills; on Windows (`ASMIE_ABI_WIN64`), it automatically preserves `rdi`, `rsi`, requested GPRs, and `xmm6..xmm(5+n_xmm)` using 16B-aligned `vmovaps` (restored *before* `vzeroupper` to avoid AVX-SSE stalls!), shuffles `rcx,rdx,r8,r9 -> rdi,rsi,rdx,rcx`, and loads stack arguments 5 & 6 from `[rsp_entry + 40]` and `[rsp_entry + 48]`.

### 2.3 Complete `asmie_kops_t` Assembly Kernel Signature Table

| Kernel Slot in `asmie_kops_t` | C ABI Signature | Arg Count & Class |
| :--- | :--- | :---: |
| `gemv_f32` | `void (*)(float *y, const void *w, const void *x, size_t m, size_t k)` | 5 int/ptr |
| `gemv_f16` | `void (*)(float *y, const void *w, const void *x, size_t m, size_t k)` | 5 int/ptr |
| `gemv_q8_0_q8_0` | `void (*)(float *y, const void *w, const void *x, size_t m, size_t k)` | 5 int/ptr |
| `gemv_q4_0_q8_0` | `void (*)(float *y, const void *w, const void *x, size_t m, size_t k)` | 5 int/ptr |
| `gemv_q4_k_q8_0` | `void (*)(float *y, const void *w, const void *x, size_t m, size_t k)` | 5 int/ptr |
| `gemv_q6_k_q8_0` | `void (*)(float *y, const void *w, const void *x, size_t m, size_t k)` | 5 int/ptr |
| `lut_build_tq1_58` | `void (*)(void *lut_out, const float *x, size_t k)` | 3 int/ptr |
| `gemv_tq1_58_lut` | `void (*)(float *y, const void *w_tile, const void *lut, size_t m, size_t k)` | 5 int/ptr |
| `gemm_tiled_f32` | `void (*)(float *c, const void *a, const void *b, const asmie_gemm_params_t *p)` | 4 ptr |
| `gemm_tiled_q4_0_q8_0` | `void (*)(float *c, const void *a_q8, const void *b_q4, const asmie_gemm_params_t *p)` | 4 ptr |
| `gemm_tiled_q8_0_q8_0` | `void (*)(float *c, const void *a_q8, const void *b_q8, const asmie_gemm_params_t *p)` | 4 ptr |
| `rmsnorm_f32` | `void (*)(float *out, const float *x, const float *w, size_t n, float eps)` | 4 int/ptr + 1 f32 |
| `rmsnorm_quant_q8_0` | `void (*)(void *out_q8, const float *x, const float *w, size_t n, float eps)` | 4 int/ptr + 1 f32 |
| `layernorm_f32` | `void (*)(float *out, const float *x, const float *w, const float *bias, size_t n, float eps)` | 5 int/ptr + 1 f32 |
| `swiglu_f32` | `void (*)(float *out, const float *gate, const float *up, size_t n)` | 4 int/ptr |
| `fused_gate_up_swiglu_{f32,q8_0,q4_0,tq1_58}` | `void (*)(float *out, const void *w_gate, const void *w_up, const void *x, size_t m, size_t k)` | 6 int/ptr |
| `rope_f32` | `void (*)(float *x, const asmie_rope_params_t *p)` | 2 ptr |
| `softmax_f32` | `void (*)(float *out, const float *x, size_t n)` | 3 int/ptr |
| `flash_attn_head_f32` | `void (*)(float *out, const float *q, const asmie_attn_params_t *p)` | 3 ptr |
| `ssm_scan_step_f32` | `void (*)(float *out, const asmie_ssm_params_t *p)` | 2 ptr |
| `vec_dot_*` | `void (*)(float *out, const void *w, const void *x, size_t n)` | 4 int/ptr |
| `quantize_row_{q8_0,q8_k}` / `dequantize_row_*` | `void (*)(void *dst, const void *src, size_t n)` | 3 int/ptr |
| `vec_add_f32` / `vec_fma_scale_f32` | `4 ptr/int` (`vec_add_f32`), `3 ptr/int + 1 f32` (`vec_fma_scale_f32`) | 4 args |
| `spin_barrier_wait` | `void (*)(asmie_barrier_t *b, uint32_t n_threads)` | 2 int/ptr |

### 2.4 Frozen Binary Struct Offsets (`asm_macros.inc` ↔ `asmie_types.h`)

All constants are defined in [`src/kernels/common/asm_macros.inc`](../src/kernels/common/asm_macros.inc) (`ASMIE_OFF_*` / `ASMIE_SIZEOF_*`) and verified with C99 `_Static_assert` in `include/asmie/asmie_types.h`:

| Struct | Size (64b / 32b) | Exact Field Offsets |
| :--- | :---: | :--- |
| `asmie_block_q8_0_t` | 34B / 34B | `d(f16): +0`, `qs[32](i8): +2` (`QK=32`) |
| `asmie_block_q4_0_t` | 18B / 18B | `d(f16): +0`, `qs[16](u8): +2` (`QK=32`, split-half nibbles) |
| `asmie_block_q4_1_t` | 20B / 20B | `d(f16): +0`, `m(f16): +2`, `qs[16](u8): +4` (`QK=32`) |
| `asmie_block_q4_k_t` | 144B / 144B | `d(f16): +0`, `dmin(f16): +2`, `scales[12]: +4`, `qs[128]: +16` (`QK=256`) |
| `asmie_block_q6_k_t` | 210B / 210B | `ql[128]: +0`, `qh[64]: +128`, `scales[16](i8): +192`, `d(f16): +208` (`QK=256`) |
| `asmie_block_q8_k_t` | 292B / 292B | `d(f32): +0`, `qs[256](i8): +4`, `bsums[16](i16): +260` (`QK=256`) |
| `asmie_block_tq1_58_t` | 34B / 34B | `d(f16): +0`, `qs[32](u8): +2` (`QK=128`, row-major pair-ternary) |
| `asmie_tile_tq1_58_t` | 544B / 544B | `d[16](f16): +0`, `qs[16][32](u8): +32` (`16×128` T-MAC compute tile, 32B-aligned) |
| `asmie_lut_block_tq1_58_t` | 1056B / 1056B | `lut[64][16](i8): +0`, `d(f32): +1024`, `sum_x(f32): +1028`, `_pad[24]: +1032` |
| `asmie_gemm_params_t` | 48B / 48B | `m:+0, n:+4, k:+8, flags:+12, ldc_bytes:+16(u64), lda_bytes:+24(u64), ldb_bytes:+32(u64), dtype_a:+40, dtype_b:+44` |
| `asmie_rope_params_t` | 48B / 40B | `cos_row:+0, sin_row:+P, n_heads:+2P, head_dim:+2P+4, rot_dim:+2P+8, head_stride:+2P+12, mode:+2P+16, pos:+2P+20, freq_base:+2P+24, freq_scale:+2P+28` |
| `asmie_attn_params_t` | 80B / 60B | `k_cache:+0, v_cache:+P, k_scales:+2P, v_scales:+3P, scratch:+4P, kv_len:+5P, head_dim:+5P+4, v_head_dim:+5P+8, kv_stride_bytes:+5P+12, kv_dtype:+5P+16, sink_len:+5P+20, ring_start:+5P+24, ring_cap:+5P+28, scale:+5P+32, softcap:+5P+36` |
| `asmie_ssm_params_t` | 72B / 44B | `state:+0, x:+P, dt:+2P, a_param:+3P, b_param:+4P, c_param:+5P, d_skip:+6P, d_inner:+7P, d_state:+7P+4, mode:+7P+8` |
| `asmie_barrier_t` | 128B / 128B | `count(u32): +0` (cacheline 0), `gen(u32): +64` (cacheline 1) |

*(Above, `P = ASMIE_PTR_SIZE` = 8 on 64-bit targets and 4 on 32-bit targets.)*

---

## 3. GEMV Microkernel Blueprints (Memory-Bandwidth-Bound Decode Path)

Autoregressive token decode (`batch = 1`) is strictly memory-bandwidth bound (arithmetic intensity $\le 2\text{ FLOP/B}$ for F32, $\approx 3.5\text{-}7.5\text{ ops/B}$ for Q4/TQ1_58). Every GEMV kernel enforces three invariants:
1. **Multi-Row Unrolling ($M_r = 4$ or $16$)**: Load activation vector $x$ (or LUT) **once** from L1d and reuse it across $M_r$ weight rows simultaneously, amortizing activation loads by $M_r\times$ and hiding FMA / `vpmaddubsw` / `sdot` latency across independent accumulator chains.
2. **Thread-Slice Independence**: Multithreading partitions `m` into contiguous row ranges `[r0, r1)` and passes `(y + r0, w + r0 * row_bytes, x, r1 - r0, k)`, with zero locks and zero false sharing when `r0` is a multiple of 16 floats (64B cacheline).
3. **Software Prefetching**: Issue `prefetcht0` / `prfm pldl1keep` 256-512 bytes ahead on weight streams (`w0..w3`) to keep L1d/L2 fill buffers saturated without polluting L1 with far-future rows.

### 3.1 `gemv_f32`: 4-Row Unrolled Vectorized GEMV

**Signature**: `void gemv_f32(float *y, const void *w, const void *x, size_t m, size_t k)`

#### x86_64 AVX2 + FMA Register Map (`M_r = 4`, `K_u = 16` floats = 64B/iter = 1 cacheline)

| Register | Role |
| :--- | :--- |
| `rdi` (`ARG1`), `rsi` (`ARG2`), `rdx` (`ARG3`) | `y`, `w_row0`, `x` base pointer |
| `rcx` (`ARG4`), `r8` (`ARG5`) | `m` (remaining rows), `k` (total elements) |
| `r9` = `k * 4` (row stride bytes) | `r10 = w_row0 + r9`, `r11 = w_row0 + 2*r9`, `rbx = w_row0 + 3*r9` |
| `rax` = inner byte offset `j` (`0, 64, 128, ...`), `r12` = `k_vec_bytes = (k & ~15) * 4` | Loop counter & bound (`ASMIE_X64_PROLOGUE 5, 3, 10, 1, 0`) |
| `ymm0..ymm3` | Accumulators `acc0_a..acc3_a` (even 8 floats of rows 0..3) |
| `ymm4..ymm7` | Accumulators `acc0_b..acc3_b` (odd 8 floats of rows 0..3; 2 independent FMA chains/row!) |
| `ymm8`, `ymm9` | `x[j..j+7]`, `x[j+8..j+15]` (loaded ONCE, reused 4×!) |
| `ymm10..ymm13` | Scratch loads for `w` rows (or direct memory operand `vfmadd231ps ymm, ymm8, [row + rax]`) |

**AVX2+FMA Inner Loop (16 elements × 4 rows = 64 FMAs = 128 FLOPs per iteration)**:
```asm
ASMIE_ALIGN_LOOP
.L_k16_loop:
    vmovups     ymm8,  ymmword ptr [rdx + rax]         ; x[0..7]
    vmovups     ymm9,  ymmword ptr [rdx + rax + 32]    ; x[8..15]
    prefetcht0  [rsi + rax + 256]                      ; Row 0 prefetch (+4 cachelines)
    prefetcht0  [r10 + rax + 256]                      ; Row 1 prefetch
    vfmadd231ps ymm0, ymm8, ymmword ptr [rsi + rax]
    vfmadd231ps ymm4, ymm9, ymmword ptr [rsi + rax + 32]
    vfmadd231ps ymm1, ymm8, ymmword ptr [r10 + rax]
    vfmadd231ps ymm5, ymm9, ymmword ptr [r10 + rax + 32]
    prefetcht0  [r11 + rax + 256]                      ; Row 2 prefetch
    prefetcht0  [rbx + rax + 256]                      ; Row 3 prefetch
    vfmadd231ps ymm2, ymm8, ymmword ptr [r11 + rax]
    vfmadd231ps ymm6, ymm9, ymmword ptr [r11 + rax + 32]
    vfmadd231ps ymm3, ymm8, ymmword ptr [rbx + rax]
    vfmadd231ps ymm7, ymm9, ymmword ptr [rbx + rax + 32]
    add         rax, 64
    cmp         rax, r12
    jb          .L_k16_loop
```
*Horizontal 4-row epilogue*: `vaddps ymm0..3, ymm0..3, ymm4..7`, then transpose-reduce 4 `ymm` vectors into **one** `xmm0 = [sum0, sum1, sum2, sum3]` using `vhaddps` + `vextractf128` + `vaddps`, and emit a single 16B `vmovups [rdi], xmm0` store! Tail rows (`m & 3`) fall through to a 1-row `K_u = 8` + scalar `vfmadd231ss` cleanup.

- **x86_64 AVX-512F**: `M_r = 8` rows (`zmm0..zmm7`), `K_u = 16` floats (1 `zmm` load `x` reused 8×, 8 `vfmadd231ps zmm, zmm8, [row + rax]`), masked `k1` tail eliminating scalar loop!
- **AArch64 NEON**: `M_r = 4` rows × 2 accumulators (`v0..v7`), `ldp q8, q9, [x2, x_off]` loads 8 floats of `x`, 4× `ldp`+`fmla v.4s` per row; horizontal reduce via `faddp v.4s` × 2 -> 1 `str q0, [x0], #16`.
- **Cortex-M4F (ARMv7E-M VFP)**: `M_r = 2` rows (`s0, s1`), unroll `K_u = 4`: `vldmia r_x!, {s4-s7}`, `vldmia r_w0!, {s8-s11}`, 4× `vfma.f32 s0, s4..7, s8..11`, repeat for row 1 reusing `s4..s7`.
- **RISC-V RVV 1.0**: `M_r = 4`, `vsetvli t0, a4, e32, m4, ta, ma`, load `v16` (`x`), 4× (`vle32.v v20, (w_r); vfmacc.vv v0..v12, v16, v20`), finish with `vfredusum.vs`.

---

### 3.2 `gemv_f16`: Fused F16→F32 Dequantization + FMA GEMV

**Signature**: `void gemv_f16(float *y, const void *w_f16, const void *x_f32, size_t m, size_t k)`

- **x86_64 AVX2 + FMA + F16C** (`M_r = 4`, `K_u = 16` half-floats = 32B/row/iter):
  - Load `x`: `vmovups ymm8, [rdx + rax*2]` and `vmovups ymm9, [rdx + rax*2 + 32]` (note byte offset for `w_f16` is `rax`, for `x_f32` is `rax * 2`).
  - For each row `r = 0..3`:
    ```asm
    vcvtph2ps   ymm10, xmmword ptr [row_r + rax]       ; 8× FP16 -> 8× FP32 (16B load!)
    vfmadd231ps ymm_a_r, ymm8, ymm10
    vcvtph2ps   ymm11, xmmword ptr [row_r + rax + 16]  ; next 8× FP16 -> 8× FP32
    vfmadd231ps ymm_b_r, ymm9, ymm11
    ```
  - Halves weight DRAM traffic vs `gemv_f32` while keeping full FP32 accumulation precision.
- **AArch64 NEON + FP16** (`M_r = 4`, `K_u = 8` half-floats):
  - `ldr q10, [x_w_r], #16` -> `fcvtl v11.4s, v10.4h` + `fcvtl2 v12.4s, v10.8h` -> `fmla v_a.4s, v8.4s, v11.4s` + `fmla v_b.4s, v9.4s, v12.4s` (zero FP16 overflow on long K=8192+ reductions!).
  - Optional pure-FP16 fast path when `ASMIE_FLAG_FAST_FP16`: `fmla v_h.8h, v_x.8h, v_w.8h` (2× ALU throughput on Apple Silicon / Neoverse).

---

### 3.3 `gemv_q8_0_q8_0`: Integer Dot-Product GEMV (`QK = 32`, 34B/block)

**Signature**: `void gemv_q8_0_q8_0(float *y, const void *w_q8, const void *x_q8, size_t m, size_t k)` (`k % 32 == 0`, `nb = k >> 5`, `row_bytes = nb * 34`).

#### x86_64 AVX2 + FMA + F16C (`M_r = 4` rows, 1 block = 32 elements per inner step)

**Critical Signedness & Zero-Saturation Invariant**:
AVX2 `vpmaddubsw dst, src1, src2` computes pairwise `u8(src1) * s8(src2) -> saturated s16`. Because `quantize_row_q8_0` clamps activations $x_i \in [-127, +127]$ (never $-128$), applying the `vpsignb` identity:
$$w_{\text{abs}} = \text{vpsignb}(w, w), \qquad x_{\text{adj}} = \text{vpsignb}(x, w)$$
guarantees:
- If $w_i \ge 0$: $w_{\text{abs},i} = w_i \in [0, 127]$, $x_{\text{adj},i} = x_i$ (or $0$ if $w_i = 0$).
- If $w_i \in [-127, -1]$: $w_{\text{abs},i} = -w_i \in [1, 127]$, $x_{\text{adj},i} = -x_i \in [-127, +127]$.
- If $w_i = -128$ (legacy GGUF weight): `vpsignb(-128, -128)` yields `0x80` (`+128` as `uint8_t`!) and `vpsignb(x, -128)` yields `-x` (exact since $|x| \le 127$).
- Pairwise product bound: $|w_{\text{abs},2i} x_{\text{adj},2i} + w_{\text{abs},2i+1} x_{\text{adj},2i+1}| \le 2 \times 128 \times 127 = 32512 < 32767$ → **mathematically zero `s16` saturation!**

**Register Map (`ASMIE_X64_PROLOGUE 5, 4, 10, 1, 0`)**:
- `ymm0..ymm3`: FP32 accumulators for rows `0..3` (zeroed at row-group start)
- `ymm4`: constant `ones_i16` (`0x0001` × 16, loaded once before loop)
- `ymm5`: `x_qs[0..31]` (32B load from `[x_ptr + 2]`, reused across all 4 rows!)
- `ymm6`: `broadcast_f32(f16_to_f32(x.d))` (converted once via `vmovd` + `vcvtph2ps` + `vbroadcastss`!)
- `ymm7..ymm14`: per-row scratch (`w_qs`, `w_abs`, `x_adj`, `prod_i16`, `dot_i32`, `scale_f32`)

**AVX2 Inner Block Sequence (per row `r` inside 4-row unroll)**:
```asm
; Once per block (shared by all 4 rows):
    movzx       eax, word ptr [r_x + ASMIE_OFF_Q8_0_D]
    vmovd       xmm6, eax
    vcvtph2ps   xmm6, xmm6                             ; d_x (f32 in xmm6[0])
    vbroadcastss ymm6, xmm6
    vmovdqu     ymm5, ymmword ptr [r_x + ASMIE_OFF_Q8_0_QS] ; 32 × int8 activation

; Repeated for r = 0..3 (interleaved to hide vpmaddubsw/vpmaddwd 5-cycle latency):
    movzx       eax, word ptr [r_w0 + ASMIE_OFF_Q8_0_D]
    vmovd       xmm7, eax
    vcvtph2ps   xmm7, xmm7
    vbroadcastss ymm7, xmm7
    vmulps      ymm7, ymm7, ymm6                       ; d_w0 * d_x
    vmovdqu     ymm8, ymmword ptr [r_w0 + ASMIE_OFF_Q8_0_QS]
    vpsignb     ymm9, ymm8, ymm8                       ; |w| as u8 (exact even for -128!)
    vpsignb     ymm10, ymm5, ymm8                      ; sign(w) * x as s8
    vpmaddubsw  ymm9, ymm9, ymm10                      ; 16 × s16 exact pairwise dots
    vpmaddwd    ymm9, ymm9, ymm4                       ; 8 × s32 partial sums
    vcvtdq2ps   ymm9, ymm9                             ; 8 × f32
    vfmadd231ps ymm0, ymm9, ymm7                       ; acc0 += dot * (d_w0 * d_x)
```
Advance `r_x += 34`, `r_w0..3 += 34` (`ASMIE_SIZEOF_BLOCK_Q8_0`).

- **x86_64 AVX-512 VNNI**: Processes **2 blocks (64 elements)** or 1 block with `vpdpbusd` (replaces `vpmaddubsw + vpmaddwd` with a single `vpdpbusd` instruction after `vpsignb`, and packs 4 rows' scales into one `vcvtph2ps`!).
- **AArch64 NEON + DotProd** (`M_r = 4` rows, 1 block = 32B):
  ```asm
  ldp     q4, q5, [x_x, #ASMIE_OFF_Q8_0_QS]            // 32 × int8 activations (reused 4×)
  ldr     h6, [x_x, #ASMIE_OFF_Q8_0_D]
  fcvt    s6, h6
  ; Per row r:
  movi    v16.4s, #0
  ldp     q8, q9, [x_w0, #ASMIE_OFF_Q8_0_QS]
  ldr     h10, [x_w0, #ASMIE_OFF_Q8_0_D]
  sdot    v16.4s, v8.16b, v4.16b                       // 16 exact s8×s8 MACs in 1 cycle!
  sdot    v16.4s, v9.16b, v5.16b                       // next 16 exact s8×s8 MACs!
  fcvt    s10, h10
  fmul    s10, s10, s6                                 // d_w * d_x
  scvtf   v16.4s, v16.4s
  fmla    v0.4s, v16.4s, v10.s[0]                      // acc0 += dot * scale
  ```
- **ARM Cortex-M4 / M7 DSP (`ARMv7E-M`)**: Unroll 4 bytes/step (8 iterations per Q8_0 block):
  ```asm
  ldr     r6, [r_w0], #4                               @ w0, w1, w2, w3 (unaligned OK on M4/M7!)
  ldr     r7, [r_x],  #4                               @ x0, x1, x2, x3
  sxtb16  r8, r6                                       @ [w2, w0] as dual s16
  sxtb16  r9, r7                                       @ [x2, x0] as dual s16
  smlad   r4, r8, r9, r4                               @ acc += w0*x0 + w2*x2 (1 cycle!)
  sxtb16  r8, r6, ror #8                               @ [w3, w1] as dual s16
  sxtb16  r9, r7, ror #8                               @ [x3, x1] as dual s16
  smlad   r4, r8, r9, r4                               @ acc += w1*x1 + w3*x3 (1 cycle!)
  ```
  **4 signed int8 MACs in 6 cycles** on a 168 MHz STM32F4 / 480 MHz STM32H7!
- **ARM Cortex-M55 MVE (Helium)**:
  ```asm
  mov     r4, #0
  vldrb.s8 q0, [r_w0], #16
  vldrb.s8 q1, [r_x],  #16
  vmladava.s8 r4, q0, q1                               @ 16 int8 MACs in 1 vector op!
  vldrb.s8 q0, [r_w0], #16
  vldrb.s8 q1, [r_x],  #16
  vmladava.s8 r4, q0, q1                               @ complete 32-elem Q8_0 dot in 4 insns!
  ```

---

### 3.4 `gemv_q4_0_q8_0`: Zero-`vpsignb` Affine-Identity 4-Bit GEMV (`QK = 32`, 18B/block)

**Signature**: `void gemv_q4_0_q8_0(float *y, const void *w_q4, const void *x_q8, size_t m, size_t k)` (`row_bytes = (k >> 5) * 18`).

#### Exact Zero-`vpsignb` Algebraic Identity (AVX2 & AVX-512 VNNI Breakthrough!)
In GGML `Q4_0`, each weight nibble $q_i \in [0, 15]$ encodes signed weight $w_i = q_i - 8 \in [-8, +7]$ (split-half: `qs[0..15] & 0xF` = elements `0..15`, `qs[0..15] >> 4` = elements `16..31`).
Instead of subtracting 8 and paying **two `vpsignb` instructions per row**, we exploit:
$$\sum_{i=0}^{31} (q_i - 8)\,x_i = \underbrace{\sum_{i=0}^{31} q_i\,x_i}_{\text{unsigned } u8 \times \text{signed } s8} - 8 \underbrace{\sum_{i=0}^{31} x_i}_{\text{computed ONCE for all } M_r \text{ rows!}}$$
- `q_i` is **already unsigned `[0..15]`** and `x_i` is **signed `[-127..+127]`** → feeds **directly** into `vpmaddubsw ymm_p, ymm_q4, ymm_x` (and `vpdpbusd` on AVX-512 VNNI!) with **ZERO `vpsignb`**, **ZERO subtraction of 8 per nibble**, and **ZERO saturation** ($|15 \cdot 127 + 15 \cdot 127| = 3810 \ll 32767$)!
- Computing `bias_i32 = 8 * sum(x_i)` ONCE per block using `vpmaddubsw(ymm_eight_u8, ymm_x)` + `vpmaddwd(..., ymm_ones_16)` yields an 8-lane `int32` vector `ymm_xbias` whose lane sum equals $8 \sum x_i$. Subtracting `vpsubd ymm_dot, ymm_dot, ymm_xbias` before `vcvtdq2ps` is **bit-exact** to $\sum (q_i - 8) x_i$!

**AVX2 Register Map (`M_r = 4` rows, 18B weight block × 4 rows)**:
- `ymm0..ymm3`: FP32 accumulators (rows `0..3`)
- `ymm4`: `ones_i16` (`0x0001` × 16)
- `ymm5`: `mask_0f` (`0x0F` × 32)
- `ymm6`: `eight_u8` (`0x08` × 32)
- `ymm7`: `x_qs[0..31]` (`int8` × 32, loaded once!)
- `ymm8`: `xbias_i32` = `vpmaddwd(vpmaddubsw(eight_u8, x_qs), ones_i16)` (computed ONCE, reused 4×!)
- `ymm9`: `d_x` broadcast (`float32` × 8)
- `ymm10..ymm15`: per-row unpack & dot scratch

**AVX2 Inner Block Sequence (split-half nibble unpack + direct `vpmaddubsw`)**:
```asm
; Once per block (shared by all 4 rows):
    vmovdqu     ymm7,  ymmword ptr [r_x + ASMIE_OFF_Q8_0_QS]
    vpmaddubsw  ymm8,  ymm6, ymm7                      ; 16 × (8*x_{2i} + 8*x_{2i+1})
    vpmaddwd    ymm8,  ymm8, ymm4                      ; 8 × i32 exact 8*sum(x) per 4-elem group
    movzx       eax,   word ptr [r_x + ASMIE_OFF_Q8_0_D]
    vmovd       xmm9,  eax
    vcvtph2ps   xmm9,  xmm9
    vbroadcastss ymm9, xmm9                            ; d_x

; Per row r (0..3):
    vmovdqu     xmm10, xmmword ptr [r_w0 + ASMIE_OFF_Q4_0_QS] ; 16 packed bytes = 32 nibbles
    vpsrlw      xmm11, xmm10, 4
    vinserti128 ymm10, ymm10, xmm11, 1                 ; lo128 = raw lo-nibs, hi128 = raw hi-nibs
    vpand       ymm10, ymm10, ymm5                     ; 32 × u8 nibbles in [0..15] exact split-half order!
    vpmaddubsw  ymm10, ymm10, ymm7                     ; DIRECT u8(q4) * s8(x8) -> 16 × s16 (NO vpsignb!)
    vpmaddwd    ymm10, ymm10, ymm4                     ; 8 × s32
    vpsubd      ymm10, ymm10, ymm8                     ; EXACT dot = sum(q4*x) - 8*sum(x)
    movzx       eax,   word ptr [r_w0 + ASMIE_OFF_Q4_0_D]
    vmovd       xmm11, eax
    vcvtph2ps   xmm11, xmm11
    vbroadcastss ymm11, xmm11
    vmulps      ymm11, ymm11, ymm9                     ; d_w0 * d_x
    vcvtdq2ps   ymm10, ymm10
    vfmadd231ps ymm0,  ymm10, ymm11
```
**10 instructions per row per 32 weights** (3.2 MACs/instruction including FP16 scale decode and FP32 FMA)!

- **AArch64 NEON + DotProd**: `ldr q10, [x_w0, #2]` -> `and v11.16b, v10.16b, v_0f.16b` + `ushr v12.16b, v10.16b, #4` -> `sub v11.16b, v11.16b, v_8.16b` + `sub v12.16b, v12.16b, v_8.16b` -> `sdot v16.4s, v11.16b, v4.16b` + `sdot v16.4s, v12.16b, v5.16b`.
- **Cortex-M4/M7 DSP**: Unpack 4 low nibbles (`and r_lo, r_raw, #0x0F0F0F0F`) & 4 high nibbles (`lsr + and #0x0F0F0F0F`), use `uxtb16` (unsigned byte unpack!) + `sxtb16` (signed `x`) + `smlad`, and subtract `8 * sum_x` once per 32-elem block!

---

### 3.5 `gemv_q4_k_q8_0`: Super-Block 256-Element K-Quant GEMV (144B/block)

**Signature**: `void gemv_q4_k_q8_0(float *y, const void *w_q4k, const void *x_q8, size_t m, size_t k)` (`k % 256 == 0`; 1 `Q4_K` super-block pairs with 8 consecutive `Q8_0` blocks).

**Exact GGML `Q4_K` Decoding & Zero-`vpsignb` Formula**:
Each 144B `Q4_K` block contains 8 sub-blocks $j \in \{0..7\}$ of 32 elements:
- `scales[12]` encodes 8 × 6-bit scales `sc[0..7]` and 8 × 6-bit mins `mn[0..7]`:
  - For $j \in \{0..3\}$: `sc[j] = scales[j] & 63`, `mn[j] = scales[j + 4] & 63`.
  - For $j \in \{4..7\}$: `sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)`, `mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)`.
- `qs[128]` holds 4 chunks of 32 bytes (`chunk = 0..3`):
  - Low nibbles of `qs[32*chunk .. 32*chunk + 31]` = sub-block `2*chunk` (32 unsigned 4-bit weights `q in [0..15]`)!
  - High nibbles of `qs[32*chunk .. 32*chunk + 31]` = sub-block `2*chunk + 1` (32 unsigned 4-bit weights `q in [0..15]`)!
- Exact dot product for sub-block $j$:
  $$\text{dot}_j = (d \cdot \text{sc}_j \cdot d_{x,j}) \sum_{i=0}^{31} q_{j,i} x_{j,i} \;-\; (d_{\min} \cdot \text{mn}_j \cdot d_{x,j}) \sum_{i=0}^{31} x_{j,i}$$
- **AVX2 Microkernel (`M_r = 2` or `4`)**:
  - Precompute the 8 scalar `sum_x[j]` (`vpmaddubsw(ones_u8, x_j)` + `vpmaddwd(ones_16)` + hsum) and `d_x[j]` for the 8 `Q8_0` blocks ONCE into stack/registers before stepping rows (when `Q8_K` is used via optional `gemv_q4_k_q8_k`, `bsums[16]` already provides `sum_x[j]` with zero work!).
  - Notice `qs` nibbles are **already contiguous 32-byte chunks** (NO `vinserti128` needed!):
    ```asm
    vmovdqu     ymm10, ymmword ptr [r_qs + chunk*32]
    vpand       ymm11, ymm10, ymm_0f                   ; sub-block 2*chunk (32 × u8 in [0..15])
    vpsrlw      ymm10, ymm10, 4
    vpand       ymm10, ymm10, ymm_0f                   ; sub-block 2*chunk+1 (32 × u8 in [0..15])
    vpmaddubsw  ymm11, ymm11, ymm_x_even               ; DIRECT u8 * s8 -> 16 × s16!
    vpmaddwd    ymm11, ymm11, ymm_ones16               ; 8 × s32
    vpmaddubsw  ymm10, ymm10, ymm_x_odd                ; DIRECT u8 * s8 -> 16 × s16!
    vpmaddwd    ymm10, ymm10, ymm_ones16               ; 8 × s32
    ```
  - Multiply by `d * sc[j] * d_x[j]` and accumulate, subtracting `dmin * mn[j] * d_x[j] * sum_x[j]` via a single FMA per sub-block!

---

### 3.6 `lut_build_tq1_58` & `gemv_tq1_58_lut`: T-MAC / BitNet 1.58-Bit Dual-Path Microkernel

This is ASMIE's flagship sub-4-bit breakthrough (see `docs/RESEARCH.md` for full derivation):
- Ternary weights $w \in \{-1, 0, +1\} \mapsto t = w + 1 \in \{0, 1, 2\}$.
- Pair encoding: 2 weights $\mapsto$ 4-bit nibble $\text{idx} = 3 t_0 + t_1 \in [0..8]$.
- 7-bit activation quantization: $q_i = \text{clamp}(\text{round}(x_i / d_x), -63, +63)$ with $d_x = \max|x| / 63.0$.
- **Exact Zero-Overflow Guarantee**:
  - Every LUT entry $L[p][\text{idx}] \in [-126, +126]$ fits strictly inside `int8_t` ($[-128, +127]$)!
  - Every 64-pair (128-element) sum satisfies $|\sum_{p=0}^{63} L[p][\text{idx}_p]| \le 64 \times 126 = 8064 < 32767$ → fits strictly inside `int16_t` with **zero overflow**!

#### 3.6.1 `lut_build_tq1_58(void *lut_out, const float *x, size_t k)`
For each 128-element block ($k / 128$ blocks, each producing one 1056B `asmie_lut_block_tq1_58_t`):
1. Compute `absmax` over 128 floats (16 AVX2 `vmaxps` ops), `d = absmax / 63.0f`, `inv_d = (absmax > 0) ? (63.0f / absmax) : 0.0f`. Store `d` at `+1024`.
2. Quantize pairs $(a, b) = (q_{2p}, q_{2p+1}) \in [-63, +63]^2$ and build the 16-byte table for pair $p \in [0..63]$:
   $$\text{lut}[p][0..15] = \big[-a-b,\; -a,\; -a+b,\; -b,\; 0,\; +b,\; +a-b,\; +a,\; +a+b,\; 0,0,0,0,0,0,0\big]$$
   Vectorized construction in AVX2: compute `a_vec`, `b_vec` (8 pairs at a time), broadcast `(a, b)` into 16B `xmm` using two constant `vpshufb` templates (`c_a = [-1,-1,-1,0,0,0,+1,+1,+1,0..]` and `c_b = [-1,0,+1,-1,0,+1,-1,0,+1,0..]`) + `vpaddb`: **4 instructions per pair** (~16 ns per 128 activations, amortized over all $M \ge 2048$ rows of a weight matrix!).

#### 3.6.2 Path A: SIMD Register-LUT Microkernel (`asmie_tile_tq1_58_t`, 16×128 Tile = 544B)

**Tile Memory Layout (`asmie_tile_tq1_58_t`)**:
- `+0..+31`: `uint16_t d[16]` (FP16 scales for rows `0..15`).
- `+32..+543`: `uint8_t qs[16][32]`: for group `g = 0..15` (covering 4 pairs = 8 columns `8g..8g+7`):
  - Bytes `0..15` (low 128b lane): row `r = 0..15`, `lo-nib = pair 4g`, `hi-nib = pair 4g+2`.
  - Bytes `16..31` (high 128b lane): row `r = 0..15`, `lo-nib = pair 4g+1`, `hi-nib = pair 4g+3`.

**x86_64 AVX2 Register Map (16 output rows processed simultaneously!)**:
| Register | Role |
| :--- | :--- |
| `ymm0`, `ymm1` | FP32 output accumulators for rows `0..7` and rows `8..15` |
| `ymm2`, `ymm3` | `int16` tile accumulators `acc07` (rows `0..7`, lo=even/hi=odd) and `acc815` (rows `8..15`) |
| `ymm4` | `mask_0f` (`0x0F` × 32) |
| `ymm5` | **`ones_u8` (`0x01` × 32)** (**MUST be `src1` (unsigned!) in `vpmaddubsw`!**) |
| `ymm6..ymm13` | `w`, `lo`, `hi`, `lut01`, `lut23`, `v01`, `v23`, `p0`, `p1` |

**AVX2 Inner Loop (`g = 0..15`: 14 instructions = 128 ternary MACs, ZERO `vextracti128` in loop!)**:
```asm
; Inside k-block loop (one 544B tile × one 1056B LUT block = 2,048 ternary MACs):
    vpxor       ymm2, ymm2, ymm2                       ; acc07  = 0
    vpxor       ymm3, ymm3, ymm3                       ; acc815 = 0
    xor         r10d, r10d                             ; g_w_off = 0 (step 32, limit 512)
    xor         r11d, r11d                             ; g_l_off = 0 (step 64, limit 1024)
ASMIE_ALIGN_LOOP
.L_tq_g16:
    vmovdqu     ymm6,  ymmword ptr [r_tile + ASMIE_OFF_TQ1_58_TILE_QS + r10]
    vpand       ymm7,  ymm6, ymm4                      ; lo nibs: lo128=pair 4g,   hi128=pair 4g+1
    vpsrlw      ymm8,  ymm6, 4
    vpand       ymm8,  ymm8, ymm4                      ; hi nibs: lo128=pair 4g+2, hi128=pair 4g+3
    vmovdqu     ymm9,  ymmword ptr [r_lut + r11]       ; lo128=lut[4g],   hi128=lut[4g+1]
    vmovdqu     ymm10, ymmword ptr [r_lut + r11 + 32]  ; lo128=lut[4g+2], hi128=lut[4g+3]
    vpshufb     ymm9,  ymm9,  ymm7                     ; 32 signed i8 lookups (pairs 4g, 4g+1)
    vpshufb     ymm10, ymm10, ymm8                     ; 32 signed i8 lookups (pairs 4g+2, 4g+3)
    vpunpcklbw  ymm11, ymm9,  ymm10                    ; interleave rows 0..7  pairs
    vpunpckhbw  ymm12, ymm9,  ymm10                    ; interleave rows 8..15 pairs
    vpmaddubsw  ymm11, ymm5,  ymm11                    ; src1=u8(1), src2=s8(lut) -> EXACT s16 sum!
    vpmaddubsw  ymm12, ymm5,  ymm12                    ; src1=u8(1), src2=s8(lut) -> EXACT s16 sum!
    vpaddw      ymm2,  ymm2,  ymm11                    ; acc07  += (max 4032 << 32767)
    vpaddw      ymm3,  ymm3,  ymm12                    ; acc815 += (max 4032 << 32767)
    add         r10, 32
    add         r11, 64
    cmp         r10, 512
    jb          .L_tq_g16

; Once per 128-col block: collapse lo/hi 128b lanes, scale by lut.d * tile.d[0..15] -> FP32 FMA:
    vbroadcastss ymm13, dword ptr [r_lut + ASMIE_OFF_TQ1_58_LUT_D]
    vextracti128 xmm11, ymm2, 1
    vpaddw       xmm11, xmm2, xmm11                    ; 8 × s16 exact dots (rows 0..7, <= 8064)
    vpmovsxwd    ymm11, xmm11                          ; 8 × s32
    vcvtdq2ps    ymm11, ymm11                          ; 8 × f32
    vcvtph2ps    ymm12, xmmword ptr [r_tile + 0]       ; tile.d[0..7]
    vmulps       ymm12, ymm12, ymm13
    vfmadd231ps  ymm0,  ymm11, ymm12

    vextracti128 xmm11, ymm3, 1
    vpaddw       xmm11, xmm3, xmm11                    ; 8 × s16 exact dots (rows 8..15)
    vpmovsxwd    ymm11, ymm11
    vcvtdq2ps    ymm11, ymm11
    vcvtph2ps    ymm12, xmmword ptr [r_tile + 16]      ; tile.d[8..15]
    vmulps       ymm12, ymm12, ymm13
    vfmadd231ps  ymm1,  ymm11, ymm12
```
*Note on operand safety*: Notice `vpmaddubsw ymm11, ymm5, ymm11` places `ymm5` (`0x01` unsigned) in `src1` and signed LUT bytes in `src2`. Reversing operand order would corrupt negative LUT entries!

- **x86_64 AVX-512BW**: Processes **2 tiles (32 rows × 128 cols)** per `zmm` register pair via `vpshufb zmm` + `vpmaddubsw zmm`!
- **AArch64 NEON (`tbl` + `saddw`/`saddw2`, Zero Unpacks!)**:
  ```asm
  ldp     q6, q7,   [x_tile], #32                      // q6: rows 0..15 (4g,4g+2); q7: (4g+1,4g+3)
  ldp     q8, q9,   [x_lut],  #32                      // q8=lut[4g], q9=lut[4g+1]
  ldp     q10, q11, [x_lut],  #32                      // q10=lut[4g+2], q11=lut[4g+3]
  and     v12.16b, v6.16b, v4.16b                      // lo nibs (4g)
  ushr    v13.16b, v6.16b, #4                          // hi nibs (4g+2)
  and     v14.16b, v7.16b, v4.16b                      // lo nibs (4g+1)
  ushr    v15.16b, v7.16b, #4                          // hi nibs (4g+3)
  tbl     v12.16b, {v8.16b},  v12.16b                  // 16 signed i8 lookups
  tbl     v13.16b, {v10.16b}, v13.16b
  tbl     v14.16b, {v9.16b},  v14.16b
  tbl     v15.16b, {v11.16b}, v15.16b
  saddw   v2.8h,   v2.8h,  v12.8b                      // rows 0..7  += pair 4g   (1 op, zero unpack!)
  saddw2  v3.8h,   v3.8h,  v12.16b                     // rows 8..15 += pair 4g
  saddw   v2.8h,   v2.8h,  v13.8b                      // rows 0..7  += pair 4g+2
  saddw2  v3.8h,   v3.8h,  v13.16b                     // rows 8..15 += pair 4g+2
  saddw   v2.8h,   v2.8h,  v14.8b                      // rows 0..7  += pair 4g+1
  saddw2  v3.8h,   v3.8h,  v14.16b                     // rows 8..15 += pair 4g+1
  saddw   v2.8h,   v2.8h,  v15.8b                      // rows 0..7  += pair 4g+3
  saddw2  v3.8h,   v3.8h,  v15.16b                     // rows 8..15 += pair 4g+3
  ```
- **RISC-V RVV 1.0**: `vrgather.vv` on `LMUL=1` (16-byte LUT when `VLEN=128`) + `vwadd.wv` widening accumulate!

#### 3.6.3 Path B: Cortex-M0+ / M4 MCU Zero-Multiply LUT & Zero-LUT SWAR Path
On tiny microcontrollers (`<32KB SRAM`, `<24KB Flash`):
1. **Zero-Multiply Byte-LUT (`asmie_block_tq1_58_t` 34B, works on Cortex-M0+ ARMv6-M!)**:
   Uses a K-tiled 1056B LUT buffer in SRAM (one 128-element block at a time, fitting easily in 32KB SRAM!). Inner loop (`j = 0..31`, 4 ternary MACs/iter, **ZERO hardware multiplies**, a huge win on small-multiplier Cortex-M0 where `muls` takes 32 cycles!):
   ```asm
   ; Pure 16-bit Thumb-1 (ARMv6-M Cortex-M0+):
   ; r0=qs_ptr, r1=lut_lo (lut[0]), r2=lut_hi (lut[32]), r3=acc_i32, r4=loop_cnt(32), r5=0x0F
   .L_m0_tq_loop:
       ldrb    r6, [r0]                                @ load packed byte (pair j, pair j+32)
       adds    r0, r0, #1
       movs    r7, r6
       ands    r7, r7, r5                              @ lo nibble = pair j
       lsrs    r6, r6, #4                              @ hi nibble = pair j+32
       ldrsb   r7, [r1, r7]                            @ 1-cycle signed LUT lookup (pair j)
       ldrsb   r6, [r2, r6]                            @ 1-cycle signed LUT lookup (pair j+32)
       adds    r3, r3, r7                              @ acc += lut[j][lo]
       adds    r3, r3, r6                              @ acc += lut[j+32][hi]
       adds    r1, r1, #16
       adds    r2, r2, #16
       subs    r4, r4, #1
       bne     .L_m0_tq_loop
   ```
   **13 Thumb-16 instructions (26 bytes of Flash!) for 4 ternary MACs with ZERO multiplies!**
2. **Zero-LUT SWAR Bit-Parallel Path (for ultra-low-SRAM <4KB MCUs / `TQ2_0` 2-bit weights)**:
   Decodes 4 packed 2-bit ternary weights `(00=-1, 01=0, 10=+1)` directly against 4 packed `int8_t` activations in a 32-bit GPR using branchless bit-masks (`pos_mask`, `neg_mask`), accumulating `sxtb16` + `sadd16` / `ssub16` on Cortex-M4 (or byte-unpacked adds on M0+) with **0 bytes of LUT SRAM**!

---

## 4. Register-Blocked GEMM Microkernels (Compute-Bound Prefill Path)

During prompt prefill ($N > 1$ tokens), GEMM becomes compute-bound ($O(MNK)$ FLOPs vs $O(MK + NK)$ bytes). ASMIE follows the **BLIS / GotoBLAS** 5-loop cache-blocking framework:
- **L3/L2/L1 Blocking Parameters**:
  - Host Intel Coffee Lake (`L1d=32KB`, `L2=256KB`, `L3=9MB`): `MC = 96`, `KC = 256`, `NC = 512` (packed $A_p$ slice $96 \times 256 \times 4\text{B} = 96\text{ KB}$ fits in L2; $B_p$ micropanel $256 \times 16 \times 4\text{B} = 16\text{ KB}$ stays resident in L1d!).
  - Apple Silicon (`L1d=128KB`, `L2=4-16MB`): `MC = 128`, `KC = 512`, `NC = 1024`.
  - Cortex-M4/M7 SRAM: `MC = 16`, `KC = 64`, `NC = 16` (4 KB working set).

### 4.1 `gemm_tiled_f32`: Register-Blocked Microkernels

**Signature**: `void gemm_tiled_f32(float *c, const void *a, const void *b, const asmie_gemm_params_t *p)`

#### x86_64 AVX2 + FMA `6 × 16` Microkernel (12 Accumulators = 96 Floats in Registers!)
| Registers | Count | Assignment |
| :--- | :---: | :--- |
| `ymm0..ymm11` | 12 | `C[0..5, 0..7]` (`ymm0,2,4,6,8,10`) and `C[0..5, 8..15]` (`ymm1,3,5,7,9,11`) |
| `ymm12`, `ymm13` | 2 | `B[k, 0..7]` and `B[k, 8..15]` (2 × 32B contiguous loads from packed $B_p$) |
| `ymm14`, `ymm15` | 2 | Ping-pong `vbroadcastss` of `A[0..5, k]` (hides broadcast latency!) |

**K-loop Core (12 FMAs = 192 FLOPs per K-step, 6 cycles on dual-FMA Coffee Lake = 100% FMA port saturation!)**:
```asm
; Packed Ap stride = 6 floats (24B per k-step), Packed Bp stride = 16 floats (64B per k-step):
.L_gemm_k:
    vmovaps      ymm12, ymmword ptr [r_bp]             ; B[k, 0..7]
    vmovaps      ymm13, ymmword ptr [r_bp + 32]        ; B[k, 8..15]
    vbroadcastss ymm14, dword ptr [r_ap +  0]          ; A[0, k]
    vbroadcastss ymm15, dword ptr [r_ap +  4]          ; A[1, k]
    vfmadd231ps  ymm0,  ymm14, ymm12
    vfmadd231ps  ymm1,  ymm14, ymm13
    vbroadcastss ymm14, dword ptr [r_ap +  8]          ; A[2, k]
    vfmadd231ps  ymm2,  ymm15, ymm12
    vfmadd231ps  ymm3,  ymm15, ymm13
    vbroadcastss ymm15, dword ptr [r_ap + 12]          ; A[3, k]
    vfmadd231ps  ymm4,  ymm14, ymm12
    vfmadd231ps  ymm5,  ymm14, ymm13
    vbroadcastss ymm14, dword ptr [r_ap + 16]          ; A[4, k]
    vfmadd231ps  ymm6,  ymm15, ymm12
    vfmadd231ps  ymm7,  ymm15, ymm13
    vbroadcastss ymm15, dword ptr [r_ap + 20]          ; A[5, k]
    vfmadd231ps  ymm8,  ymm14, ymm12
    vfmadd231ps  ymm9,  ymm14, ymm13
    vfmadd231ps  ymm10, ymm15, ymm12
    vfmadd231ps  ymm11, ymm15, ymm13
    add          r_ap, 24
    add          r_bp, 64
    dec          r_k
    jnz          .L_gemm_k
```
- **x86_64 AVX-512F `14 × 32` Microkernel**: `zmm0..zmm27` = 28 accumulators (448 floats!), `zmm28..zmm29` = `B[k, 0..31]`, `zmm30..zmm31` = ping-pong `vbroadcastss A[r, k]` (or embedded memory broadcast `{1to16}` directly inside `vfmadd231ps`!).
- **AArch64 NEON `8 × 12` Microkernel (24 Accumulators = 96 Floats, ZERO Broadcasts!)**:
  - `v8..v31`: 24 accumulators (`8 rows × 3×4 cols`).
  - `v0, v1`: `ldp q0, q1, [x_ap], #32` (`A[0..3, k]` and `A[4..7, k]`).
  - `v4, v5, v6`: `ld1 {v4.4s, v5.4s, v6.4s}, [x_bp], #48` (`B[k, 0..11]`).
  - 24 indexed FMAs `fmla v_acc.4s, v4.4s, v0.s[0..3]`, with zero extra broadcast registers!
- **ARM Cortex-M4F `4 × 4` Microkernel**: `s16..s31` = 16 accumulators, `s0..s3` = `A[0..3, k]`, `s4..s7` = `B[k, 0..3]`, 16 `vfma.f32`.
- **RISC-V RVV 1.0 VLA `6 × (2*VLEN/32)`**: `v0..v11` = 12 `LMUL=1` accumulators, `v16, v17` = 2 `vle32.v` loads of `B`, 6 `flw` + 12 `vfmacc.vf`.

### 4.2 `gemm_tiled_q4_0_q8_0`: Multi-Token Prefill Quantized GEMM (`4 × 2` / `4 × 4` Tile)

**Signature**: `void gemm_tiled_q4_0_q8_0(float *c, const void *a_q8, const void *b_q4, const asmie_gemm_params_t *p)` (`C[m_tokens, n_out] = A_q8[m, k] * B_q4^T[n, k]`)

- Processes **4 weight rows (`m0..m3`) × 4 prompt tokens (`n0..n3`)** simultaneously per `K` block (`32` elements):
  - **Key Speedup**: Unpacks each `Q4_0` weight row's 32 nibbles **ONCE** into `ymm_w` and computes `vpmaddubsw` + `vpmaddwd` against all 4 tokens `x_tok0..x_tok3`: **4× fewer weight loads and 4× fewer nibble unpacks** vs calling `gemv_q4_0_q8_0` 4 times!
  - Register map on AVX2 (`16 YMMs` tight fit, or `4 × 2` with `8 accumulators` in `ymm0..ymm7` for zero spills!):
    - **`4 × 2` AVX2 microkernel (zero register spills)**: `ymm0..ymm7` = 8 FP32 accumulators (4 rows × 2 tokens), `ymm8, ymm9` = `x_tok0, x_tok1` (`int8 × 32`), `ymm10, ymm11` = `xbias0, xbias1`, `ymm12` = `mask_0f`, `ymm13` = `ones_i16`, `ymm14, ymm15` = scratch weight unpack + scale! (Unrolls `2×` over tokens inside L1d-resident weights; AVX-512 uses `4 × 6` = 24 accumulators in `zmm0..zmm23`!).
  - **AArch64 I8MM (`smmla`)**: Packs 2 weight rows × 8 cols and 2 tokens × 8 cols into 128-bit `v` regs; a single `smmla v_acc.4s, v_w.16b, v_x.16b` performs a `2×8 × 8×2` int8 matrix multiply (**32 MACs in 1 instruction**!).

---

## 5. Normalization, Activation, RoPE & Softmax Microkernels

### 5.1 `rmsnorm_f32` & Fused `rmsnorm_quant_q8_0`

**Signatures**:
- `void rmsnorm_f32(float *out, const float *x, const float *w, size_t n, float eps)`
- `void rmsnorm_quant_q8_0(void *out_q8, const float *x, const float *w, size_t n, float eps)` (`n % 32 == 0`)

Both use `ASMIE_X64_PROLOGUE_4P_1F` (x86_64), direct `s0` (AArch64), `ASMIE_ARM32_LOAD_F32_ARG5` (ARM32), or `ASMIE_RV_LOAD_F32_ARG5` (RISC-V).

#### Pass 1: Sum of Squares + Fast `rsqrtf` (Shared by Both)
1. 4-way unrolled sum-of-squares (`ymm0..ymm3`, 32 floats/iter): `vfmadd231ps ymm_i, ymm_x, ymm_x` → horizontal sum `ss`.
2. Compute `mean_sq = ss / (float)n + eps`.
3. **Architecture-Specific Full-Precision `inv_rms = rsqrtf(mean_sq)` (< 1 ULP)**:
   - **x86_64**: `vrsqrtss` (~12-bit) + **1 Newton-Raphson step** (`y = y * (1.5 - 0.5 * x * y * y)` → 23-24 bits, 4 cycles vs 24 cycles for `sqrt+div`!).
   - **AArch64**: `frsqrte` (~8-bit) + **2 `frsqrts` steps** (`frsqrts s2, s0, s2` computes `(3 - x*y^2)/2` in 1 op! Two steps are **mandatory** on AArch64 to reach full 24-bit FP32 accuracy!).
   - **Cortex-M4F**: `vsqrt.f32` + `vdiv.f32` (14+14 cycles once per token, negligible vs $O(N)$ pass!).
   - **Cortex-M0+**: Quake `0x5F375A86` + 2 NR iterations (`4.6e-6` rel err; 3 NR < 1 ULP).

#### Pass 2: Fused `rmsnorm_quant_q8_0` (Eliminates 100% of Intermediate F32 RAM Traffic!)
Processes **32 floats (1 `Q8_0` block) entirely in registers** (`ymm0..ymm3`):
```asm
; ymm7 = broadcast(inv_rms), ymm8 = sign_mask (0x7FFFFFFF), ymm9 = broadcast(127.0f)
.L_rmsq_blk32:
    ; 1. Normalize & apply RMSNorm weight in registers (zero F32 store!):
    vmulps      ymm0, ymm7, ymmword ptr [r_x +  0]
    vmulps      ymm1, ymm7, ymmword ptr [r_x + 32]
    vmulps      ymm2, ymm7, ymmword ptr [r_x + 64]
    vmulps      ymm3, ymm7, ymmword ptr [r_x + 96]
    vmulps      ymm0, ymm0, ymmword ptr [r_w +  0]
    vmulps      ymm1, ymm1, ymmword ptr [r_w + 32]
    vmulps      ymm2, ymm2, ymmword ptr [r_w + 64]
    vmulps      ymm3, ymm3, ymmword ptr [r_w + 96]

    ; 2. Block absmax across all 32 normalized floats:
    vandps      ymm4, ymm0, ymm8
    vandps      ymm5, ymm1, ymm8
    vmaxps      ymm4, ymm4, ymm5
    vandps      ymm5, ymm2, ymm8
    vandps      ymm6, ymm3, ymm8
    vmaxps      ymm5, ymm5, ymm6
    vmaxps      ymm4, ymm4, ymm5                       ; 8-lane max
    vextractf128 xmm5, ymm4, 1
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0x4E
    vmaxps      xmm4, xmm4, xmm5
    vshufps     xmm5, xmm4, xmm4, 0xB1
    vmaxps      xmm4, xmm4, xmm5                       ; xmm4[0] = absmax

    ; 3. Compute d = absmax / 127.0f (FP16 -> [out_q8+0]) and id = 127.0f / absmax (0 if absmax==0):
    vdivss      xmm5, xmm4, xmm9                       ; d = absmax / 127.0f
    vcvtps2ph   xmm5, xmm5, 0                          ; round-to-nearest-even FP16
    vmovd       eax,  xmm5
    mov         word ptr [r_out + ASMIE_OFF_Q8_0_D], ax
    vxorps      xmm6, xmm6, xmm6
    vucomiss    xmm4, xmm6
    je          .L_zero_id
    vdivss      xmm6, xmm9, xmm4                       ; id = 127.0f / absmax
.L_zero_id:
    vbroadcastss ymm6, xmm6

    ; 4. Scale, round to int32, saturate-pack to int8 WITH AVX2 lane-order fix!
    vmulps      ymm0, ymm0, ymm6
    vmulps      ymm1, ymm1, ymm6
    vmulps      ymm2, ymm2, ymm6
    vmulps      ymm3, ymm3, ymm6
    vcvtps2dq   ymm0, ymm0                             ; [0..3  | 4..7 ]
    vcvtps2dq   ymm1, ymm1                             ; [8..11 | 12..15]
    vcvtps2dq   ymm2, ymm2                             ; [16..19| 20..23]
    vcvtps2dq   ymm3, ymm3                             ; [24..27| 28..31]
    ; CRITICAL AVX2 PACK ORDERING: vpackssdw/vpacksswb operate IN-LANE (128b)!
    ;   vpackssdw(ymm0, ymm1) -> lo128:[0..3, 8..11],   hi128:[4..7, 12..15]
    ;   vpackssdw(ymm2, ymm3) -> lo128:[16..19, 24..27],hi128:[20..23, 28..31]
    ;   vpacksswb(p01, p23)   -> qwords: [0..3, 8..11 | 16..19, 24..27 | 4..7, 12..15 | 20..23, 28..31]
    ; Even cleaner: permute BEFORE or use vpackssdw(0,2)/(1,3) or vpermd!
    ; Cleanest 2-op order:
    ;   vpackssdw ymm0, ymm0, ymm1 -> [0..3, 8..11 | 4..7, 12..15]
    ;   vpermq    ymm0, ymm0, 0xD8 -> [0..3, 4..7  | 8..11, 12..15]  (IN ORDER!)
    ;   vpackssdw ymm2, ymm2, ymm3 -> [16..19,24..27| 20..23,28..31]
    ;   vpermq    ymm2, ymm2, 0xD8 -> [16..19,20..23| 24..27,28..31] (IN ORDER!)
    ;   vpacksswb ymm0, ymm0, ymm2 -> [0..7, 16..23 | 8..15, 24..31]
    ;   vpermq    ymm0, ymm0, 0xD8 -> [0..7, 8..15  | 16..23, 24..31] (EXACT 0..31!)
    vpackssdw   ymm0, ymm0, ymm1
    vpermq      ymm0, ymm0, 0xD8
    vpackssdw   ymm2, ymm2, ymm3
    vpermq      ymm2, ymm2, 0xD8
    vpacksswb   ymm0, ymm0, ymm2
    vpermq      ymm0, ymm0, 0xD8                       ; EXACT contiguous int8[0..31] in [-127,+127]!
    vmovdqu     ymmword ptr [r_out + ASMIE_OFF_Q8_0_QS], ymm0
```
*Note*: Because `|y_i * id| <= 127.0f`, `vcvtps2dq` (round-to-nearest-even) produces values strictly in `[-127, +127]`, guaranteeing our `Q8_0` zero-saturation invariant for every downstream `gemv_*_q8_0` kernel!

---

### 5.2 Fast Vectorized Minimax `expf(x)` Macro & `swiglu_f32` / `fused_gate_up_swiglu_*`

#### Verified Degree-6 Cody-Waite SIMD `expf(x)` (Max $\le 2$ ULP / $1.7 \times 10^{-7}$ Rel Err, Zero Branches!)
Constants (identical to `ASMIE_EXPF_*` in `asm_macros.inc` and `docs/RESEARCH.md`):
- `LO = 0xC2AEAC50` (`-87.33654475f`), `HI = 0x42B0C0A5` (`+88.37626266f`)
- `LOG2E = 0x3FB8AA3B` (`1.442695022f`), `MAGIC = 0x4B400000` (`1.5 * 2^23 = 12582912.0f`)
- `LN2_HI = 0x3F317200` (`0.693145752f`, 15 exact bits), `LN2_LO = 0x35BFBE8E` (`1.428606765e-6f`)
- `c6 = 0x3AB60B61`, `c5 = 0x3C088889`, `c4 = 0x3D2AAAAB`, `c3 = 0x3E2AAAAB`, `c2 = 0x3F000000`, `c1 = c0 = 0x3F800000` (`1.0f`)

**AVX2+FMA 8-Wide `expf(ymm_x)`: 15 Vector Instructions (~0.6 cycles/element!)**:
```asm
    vmaxps      ymm_x, ymm_x, ymm_lo                   ; clamp >= -87.33654f (no subnormals)
    vminps      ymm_x, ymm_x, ymm_hi                   ; clamp <= +88.37626f (no +inf)
    vmovaps     ymm_z, ymm_magic
    vfmadd231ps ymm_z, ymm_x, ymm_log2e                ; z = round(x * log2(e)) + 1.5*2^23
    vsubps      ymm_k, ymm_z, ymm_magic                ; kf = (float)k
    vpaddd      ymm_z, ymm_z, ymm_bias127              ; low 9 bits = (k + 127)
    vpslld      ymm_z, ymm_z, 23                       ; pow2k = 2^k (NO vcvtps2dq needed!)
    vfnmadd231ps ymm_x, ymm_k, ymm_ln2_hi              ; r = x - kf * LN2_HI (exact!)
    vfnmadd231ps ymm_x, ymm_k, ymm_ln2_lo              ; r = r - kf * LN2_LO (|r| <= ln2/2)
    vmovaps     ymm_p, ymm_c6
    vfmadd213ps ymm_p, ymm_x, ymm_c5                   ; Horner: c6*r + c5
    vfmadd213ps ymm_p, ymm_x, ymm_c4
    vfmadd213ps ymm_p, ymm_x, ymm_c3
    vfmadd213ps ymm_p, ymm_x, ymm_c2
    vfmadd213ps ymm_p, ymm_x, ymm_one                  ; *r + 1.0
    vfmadd213ps ymm_p, ymm_x, ymm_one                  ; *r + 1.0  (exp(0) == 1.0f exact!)
    vmulps      ymm_p, ymm_p, ymm_z                    ; exp(x) = p(r) * 2^k
```
*(Why `vpaddd + vpslld` works without masking: `0x4B400000` has all 9 low bits zero, and `<< 23` shifts out bits 9..31 automatically! Verified bit-exact across $[-87.3, +88.3]$.)*

#### `swiglu_f32(float *out, const float *gate, const float *up, size_t n)`
Computes $\text{out}[i] = \frac{g_i \cdot u_i}{1 + \exp(-g_i)}$ in-place-safe (`out == gate` allowed):
- Negate `g` via `vxorps ymm_ng, ymm_g, ymm_signbit`, compute `num = g * u` in parallel with `e = expf(-g)`, then `denom = 1.0f + e`, `out = num / denom` (`vdivps` or `vrcpps`+1 NR).

#### Fused `fused_gate_up_swiglu_*(float *out, const void *w_gate, const void *w_up, const void *x, size_t m, size_t k)`
- **6 pure pointer/int arguments**, processes 2 rows of `W_gate` + 2 rows of `W_up` simultaneously in a single `x` pass (4 active accumulators: `g0, g1, u0, u1`, loading `x` **once** from L1d instead of twice!).
- Applies `silu(g0)*u0` and `silu(g1)*u1` immediately in registers and stores directly to `out[r..r+1]`, eliminating **two full `hidden_ffn` float buffers** (saving 44-112 KB of RAM on desktop and 2-4 KB of precious SRAM on MCUs!) and cutting activation L1 traffic by 50%.

---

### 5.3 `rope_f32`: Rotary Positional Embedding (NeoX Split-Half & LLaMA Interleaved)

**Signature**: `void rope_f32(float *x, const asmie_rope_params_t *p)`

Reads `cos_row`, `sin_row`, `n_heads`, `head_dim`, `rot_dim`, `head_stride`, `mode` from `p` (`ASMIE_OFF_ROPE_*`). Because `cos_row[rot_dim/2]` and `sin_row[rot_dim/2]` fit in 128-512 bytes (either precomputed table slice on server or on-the-fly stack buffer on MCU), the assembly kernel executes zero `sinf`/`cosf` calls:

1. **LLaMA Interleaved Pairs (`mode == ASMIE_ROPE_MODE_LLAMA == 0`)**: Pairs `(x[2i], x[2i+1])`:
   - **AVX2 (`4 pairs = 8 floats/iter` using `vfmaddsub231ps`!)**:
     First duplicate 4 `cos` values into `[c0,c0,c1,c1,c2,c2,c3,c3]` (`vmovups xmm2, [r_cos + r_i]` → `vunpcklps xmm4, xmm2, xmm2` + `vunpckhps xmm5, xmm2, xmm2` + `vinsertf128 ymm2, ymm4, xmm5, 1`) and identically for `sin` → `ymm3`. Then:
     ```asm
     vmovups        ymm0, ymmword ptr [r_x + r_2i]       ; [x0, x1, x2, x3, ...]
     vpermilps      ymm1, ymm0, 0xB1                     ; [x1, x0, x3, x2, ...]
     vmulps         ymm4, ymm1, ymm3                     ; [x1*s0, x0*s0, x3*s1, x2*s1, ...]
     vfmaddsub231ps ymm4, ymm0, ymm2                     ; even: x0*c - x1*s; odd: x1*c + x0*s!!
     vmovups        ymmword ptr [r_x + r_2i], ymm4
     ```
     **ONE `vfmaddsub231ps` computes 4 complete LLaMA rotations!**
   - **AArch64 NEON (`ld2` / `st2` hardware de-interleave!)**:
     ```asm
     ld2     {v0.4s, v1.4s}, [x_x]                       // v0=[x0,x2,x4,x6], v1=[x1,x3,x5,x7]!
     ldr     q2, [x_cos], #16
     ldr     q3, [x_sin], #16
     fmul    v4.4s, v0.4s, v2.4s
     fmls    v4.4s, v1.4s, v3.4s                         // out_even = x0*c - x1*s
     fmul    v5.4s, v0.4s, v3.4s
     fmla    v5.4s, v1.4s, v2.4s                         // out_odd  = x0*s + x1*c
     st2     {v4.4s, v5.4s}, [x_x], #32
     ```

2. **NeoX Split-Half (`mode == ASMIE_ROPE_MODE_NEOX == 1`)**: Pairs `(x[i], x[i + half])` for `i = 0 .. half-1` (`half = rot_dim >> 1`):
   - **AVX2 (`8 pairs/iter`)**:
     ```asm
     vmovups      ymm0, ymmword ptr [r_x + r_i]          ; x0 = x[i..i+7]
     vmovups      ymm1, ymmword ptr [r_x + r_half + r_i] ; x1 = x[i+half..i+half+7]
     vmovups      ymm2, ymmword ptr [r_cos + r_i]        ; c  = cos[i..i+7]
     vmovups      ymm3, ymmword ptr [r_sin + r_i]        ; s  = sin[i..i+7]
     vmulps       ymm4, ymm0, ymm2                       ; x0 * c
     vfnmadd231ps ymm4, ymm1, ymm3                       ; out0 = x0*c - x1*s
     vmulps       ymm5, ymm0, ymm3                       ; x0 * s
     vfmadd231ps  ymm5, ymm1, ymm2                       ; out1 = x0*s + x1*c
     vmovups      ymmword ptr [r_x + r_i],          ymm4
     vmovups      ymmword ptr [r_x + r_half + r_i], ymm5
     ```

---

### 5.4 `softmax_f32`: Safe 3-Pass SIMD Softmax

**Signature**: `void softmax_f32(float *out, const float *x, size_t n)` (`out == x` supported)

1. **Pass 1 (Vector Max)**: 4-way unrolled `vmaxps` (32 floats/iter, initialized to `-FLT_MAX = 0xFF7FFFFF`) + scalar tail → `m_max`.
2. **Pass 2 (Vector Exp + Sum)**: Broadcast `m_max`, compute `e = expf(x[i] - m_max)` using §5.2's 15-insn degree-6 `expf`, store `out[i] = e`, accumulate `sum += e` across 4 `ymm` accumulators → `inv_sum = 1.0f / sum`.
3. **Pass 3 (Vector Scale)**: 4-way unrolled `vmulps out[i], out[i], inv_sum`.
- On L1d-sized vectors (`n <= 4096`), `out` stays hot in L1d between Pass 2 and Pass 3, achieving **>10 GB/s single-core throughput**.

---

## 6. Online-Tiled FlashAttention Microkernel (`flash_attn_head_f32`)

**Signature**: `void flash_attn_head_f32(float *out, const float *q, const asmie_attn_params_t *p)`

### 6.1 $O(\text{head\_dim})$ Working Memory Online Softmax Algorithm

Unlike naive attention which allocates an $O(\text{seq\_len})$ score array (impossible on 32KB SRAM MCUs and cache-thrashing at 32K-128K context!), ASMIE implements the **Milakov-Gimelshein / FlashAttention-2 single-head online recurrence**:

- State per head: scalar running max $m = -\infty$, scalar running denominator $l = 0$, and output accumulator vector $O[0 \dots d_v - 1] = 0$: **strictly $O(d_v)$ bytes** (256B for $d_v=64$, 512B for $d_v=128$)!
- **Register-Resident Output Accumulator**:
  - For `v_head_dim == 64`: $O[0..63]$ lives **entirely in `ymm0..ymm7`** (AVX2) or **`v16..v31`** (AArch64 NEON) for the entire KV scan!
  - For `v_head_dim == 128`: $O[0..127]$ lives in **`zmm0..zmm7`** (AVX-512) or **`ymm0..ymm7` + 256B L1d stack** (AVX2) or **`v0..v15` (tile 0) + `v16..v31` (tile 1)** (2-pass register-tiled NEON)!
- **StreamingLLM Sink-Ring Split (Zero Modulo in Inner Loop!)**:
  Instead of computing `idx = sink + ((ring_start + t - sink) % ring_cap)` per token, the kernel splits `kv_len` into up to **3 contiguous linear pointer segments**:
  1. **Sink segment**: physical tokens `[0, min(kv_len, sink_len))`
  2. **Ring tail segment**: physical tokens `[sink_len + ring_start, min(sink_len + ring_cap, ...))`
  3. **Ring wrap segment**: physical tokens `[sink_len, ...)`
  Every segment runs the **exact same zero-branch contiguous inner loop**!
- **Per-Token Online Update (Tiled $B_c = 4$ Tokens to Amortize `expf` & Rescales!)**:
  For each block of 4 KV tokens $t_0..t_3$:
  1. Compute 4 dot scores $s_0..s_3 = \text{scale} \cdot \langle Q, K[t_j] \rangle$ (dispatching `F32`, `F16`, or **per-token symmetric INT8 `Q8_KV`** using `k_scales[t_j]`, loading `Q` once!).
  2. If `softcap > 0.0f` (Gemma-2): apply $s_j \leftarrow \text{softcap} \cdot \tanh(s_j / \text{softcap})$ via $\tanh(u) = \frac{e^{2u} - 1}{e^{2u} + 1}$ using our SIMD `expf`.
  3. Block max: $m_{\text{blk}} = \max(s_0, s_1, s_2, s_3)$, new max $m_{\text{new}} = \max(m, m_{\text{blk}})$.
  4. **Single SIMD `expf` call** computes **5 exponentials at once**:
     $$[\alpha,\; p_0,\; p_1,\; p_2,\; p_3] = \exp\!\big([m - m_{\text{new}},\; s_0 - m_{\text{new}},\; s_1 - m_{\text{new}},\; s_2 - m_{\text{new}},\; s_3 - m_{\text{new}}]\big)$$
  5. Rescale & accumulate **once per 4 tokens** (4× fewer $O$ rescales!):
     $$l \leftarrow \alpha l + (p_0 + p_1 + p_2 + p_3), \qquad O \leftarrow \alpha O + \sum_{j=0}^{3} p_j\, V[t_j]$$
     *(For INT8 `Q8_KV`, fold `v_scales[t_j]` into $p'_j = p_j \cdot v_{\text{scale}}[t_j]$ BEFORE accumulating $O \mathrel{+}= p'_j \cdot \text{i8\_to\_f32}(V[t_j])$ with zero extra vector multiplies!)*
  6. Final epilogue: $O \leftarrow O \cdot (1.0 / l)$ and store to `out[0 .. v_head_dim - 1]`.

---

## 7. Vector Dot, Quantization, Dequantization & Atomic Spin Barrier

### 7.1 `vec_dot_*` and `quantize_row_q8_0` / `dequantize_row_*`
- **`vec_dot_{f32,q8_0_q8_0,q4_0_q8_0,q4_k_q8_0,tq1_58_lut}`**: Identical inner loops to the 1-row path of §3, writing `*out = acc` (`ARG1`).
- **`quantize_row_q8_0(void *dst_q8, const float *src, size_t n)`**: Identical to Pass 2 of §5.1 without the `x * inv_rms * w` multiply (using the exact `vpackssdw + vpermq(0xD8)` → `vpacksswb + vpermq(0xD8)` lane-order fix on AVX2; `vcvtnsq` + `sqxtn`/`sqxtn2` on AArch64 NEON; `vcvtr.s32.f32` + `ssat #8` on Cortex-M4F!).
- **`dequantize_row_{q4_0,q8_0,q4_k,f16}`**: Unpacks 32 elements per iteration (`vpmovsxbd` + `vcvtdq2ps` + `vmulps` on AVX2; `sxtl`/`sxtl2` + `scvtf` + `fmul` on NEON; `vcvtph2ps` for F16).

### 7.2 `spin_barrier_wait`: Cacheline-Padded Sense-Reversing Atomic Barrier

**Signature**: `void spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads)`
**Memory Layout (`ASMIE_SIZEOF_BARRIER = 128`)**:
- `b->count` (`uint32_t`, offset `+0`, Cacheline 0)
- `b->gen` (`uint32_t`, offset `+64`, Cacheline 1, isolated to prevent store-forwarding / MESI invalidation ping-pong between arriving threads incrementing `count` and spinning threads polling `gen`!).

#### x86_64 Assembly Blueprint (TSO + `lock xadd` + `pause`)
```asm
ASMIE_FUNC_BEGIN asmie_spin_barrier_wait_x64
    ASMIE_X64_PROLOGUE 2, 0, 0, 0, 0                   ; ARG1=rdi(b), ARG2D=esi(n_threads)
    cmp         esi, 1
    jbe         .L_bar_done                            ; 1-thread fast-path (2 cycles!)
    mov         edx, dword ptr [rdi + ASMIE_OFF_BARRIER_GEN] ; snap old generation BEFORE xadd
    mov         eax, 1
    lock xadd   dword ptr [rdi + ASMIE_OFF_BARRIER_COUNT], eax ; atomic fetch_add(1), full barrier
    inc         eax                                    ; eax = new arrival count
    cmp         eax, esi
    je          .L_bar_last
ASMIE_ALIGN_LOOP
.L_bar_spin:
    pause                                              ; release pipeline / HT sibling, cut power
    cmp         dword ptr [rdi + ASMIE_OFF_BARRIER_GEN], edx
    je          .L_bar_spin
    jmp         .L_bar_done
.L_bar_last:
    mov         dword ptr [rdi + ASMIE_OFF_BARRIER_COUNT], 0
    sfence                                             ; ensure count=0 globally visible before gen++
    lea         eax, [edx + 1]
    mov         dword ptr [rdi + ASMIE_OFF_BARRIER_GEN], eax ; release all spinning threads!
.L_bar_done:
    ASMIE_X64_EPILOGUE 0, 0, 0, 0
ASMIE_FUNC_END asmie_spin_barrier_wait_x64
```

#### AArch64 Assembly Blueprint (LL/SC ARMv8.0 + `wfe`/`sev` Low-Power Wait)
```asm
ASMIE_FUNC_BEGIN asmie_spin_barrier_wait_a64
    cmp     w1, #1
    b.ls    .L_a64_bar_done
    add     x2, x0, #ASMIE_OFF_BARRIER_GEN
    ldar    w3, [x2]                                   // acquire old gen BEFORE count++
.L_a64_retry:
    ldaxr   w4, [x0]                                   // load-acquire exclusive count
    add     w5, w4, #1
    stlxr   w6, w5, [x0]                               // store-release exclusive
    cbnz    w6, .L_a64_retry
    cmp     w5, w1
    b.eq    .L_a64_bar_last
    sevl                                               // prime local event register
.L_a64_bar_spin:
    wfe                                                // low-power wait until sev / cacheline invalidation!
    ldaxr   w4, [x2]                                   // arm global monitor on gen cacheline
    clrex
    cmp     w4, w3
    b.eq    .L_a64_bar_spin
    dmb     ish
    ret
.L_a64_bar_last:
    str     wzr, [x0]                                  // reset count = 0
    dmb     ishst
    add     w3, w3, #1
    stlr    w3, [x2]                                   // release-store gen + 1
    dsb     ish
    sev                                                // wake all WFE-parked cores!
.L_a64_bar_done:
    ret
ASMIE_FUNC_END asmie_spin_barrier_wait_a64
```
- **RISC-V**: `amoadd.w.aqrl` + `ASMIE_RV_PAUSE` + `fence rw, rw`.
- **Single-Core Cortex-M MCU**: Immediate `bx lr` (2 bytes Flash).

---

## 8. WebAssembly SIMD128 (`.wat`) Module Specification

WebAssembly kernels live in `src/kernels/wasm/*.wat` (compiled via `wat2wasm` or embedded via C/JS loader) and follow the exact `asmie_kops_t` C ABI over shared linear memory:

```wat
(module
  (import "env" "memory" (memory 1))

  ;; 1. gemv_q8_0_q8_0(y: i32, w: i32, x: i32, m: i32, k: i32)
  ;;    Inner 16-element dot using i32x4.dot_i16x8_s (zero sign-trick needed!)
  ;;      v_w = v128.load(w_ptr + 2)
  ;;      v_x = v128.load(x_ptr + 2)
  ;;      acc = i32x4.add(acc, i32x4.dot_i16x8_s(i16x8.extend_low_i8x16_s(v_w),
  ;;                                             i16x8.extend_low_i8x16_s(v_x)))
  ;;      acc = i32x4.add(acc, i32x4.dot_i16x8_s(i16x8.extend_high_i8x16_s(v_w),
  ;;                                             i16x8.extend_high_i8x16_s(v_x)))

  ;; 2. gemv_tq1_58_lut(y: i32, w_tile: i32, lut: i32, m: i32, k: i32)
  ;;    Exact T-MAC register lookup using i8x16.swizzle (16 rows per 128b v128!):
  ;;      v_lo  = v128.and(v_w, v_0f)
  ;;      v_hi  = u8x16.shr_u(v_w, 4)
  ;;      v_v0  = i8x16.swizzle(v_lut0, v_lo)            ;; 16 signed i8 LUT lookups!
  ;;      v_v2  = i8x16.swizzle(v_lut2, v_hi)            ;; 16 signed i8 LUT lookups!
  ;;      acc07 = i16x8.add(acc07, i16x8.add(i16x8.extend_low_i8x16_s(v_v0),
  ;;                                         i16x8.extend_low_i8x16_s(v_v2)))
  ;;      acc815= i16x8.add(acc815,i16x8.add(i16x8.extend_high_i8x16_s(v_v0),
  ;;                                         i16x8.extend_high_i8x16_s(v_v2)))
  (export "asmie_gemv_f32_wasm"        (func $gemv_f32))
  (export "asmie_gemv_q8_0_q8_0_wasm"  (func $gemv_q8_0_q8_0))
  (export "asmie_gemv_tq1_58_lut_wasm" (func $gemv_tq1_58_lut))
  (export "asmie_rmsnorm_f32_wasm"     (func $rmsnorm_f32))
  (export "asmie_swiglu_f32_wasm"      (func $swiglu_f32))
)
```
*WASM SIMD128 Advantage*: `i8x16.swizzle` maps directly to hardware `pshufb` on x86_64 and `tbl` on AArch64 inside V8/SpiderMonkey/Wasmtime JITs, delivering near-native T-MAC ternary LLM speed inside any web browser!

---

## 9. Analytical Performance Roofline & Verification Standards

### 9.1 Expected Kernel Throughput Targets

| Target CPU | Peak Compute / BW | `gemv_q4_0_q8_0` | `gemv_tq1_58_lut` | `gemm_tiled_f32` (Prefill) | Flash / SRAM Footprint |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Host Intel i7-8850H** (6C AVX2, ~38 GB/s DDR4) | ~500 GFLOP/s, 38 GB/s | ~65 GB/s eff. (~95% BW) | ~140+ GOPS (~2.125 bpw) | >280 GFLOP/s (6×16 FMA) | ~32 KB code |
| **Apple M2 / M3** (8P NEON+DotProd+I8MM, 100-150 GB/s) | ~1.5 TFLOP/s, 100+ GB/s | ~95% DRAM BW | ~350+ GOPS (`tbl`+`saddw`) | >85% Peak FP32 (8×12) | ~28 KB code |
| **STM32H7 Cortex-M7** (480 MHz, DSP `smlad`) | 480-960 MMAC/s | ~200 MMAC/s | ~320 MMAC/s (0-mul LUT) | ~150 MFLOP/s (4×4 VFP) | **<18 KB Flash, <24 KB SRAM** |
| **RP2040 / STM32G0 Cortex-M0+** (133 MHz, Thumb-1) | ~133 MIPS | ~15 MMAC/s | **~45 MMAC/s** (0-mul LUT!) | N/A (decode focus) | **<14 KB Flash, <16 KB SRAM** |
| **Cortex-M55** (400 MHz, MVE Helium) | ~1.6 GMAC/s | ~900 MMAC/s (`vmladava`) | ~1.1 GMAC/s | ~400 MFLOP/s | **<20 KB Flash, <28 KB SRAM** |

### 9.2 Kernel Correctness & Cross-Assembler Verification Gate

Every Phase 2 assembly kernel MUST pass:
1. **Cross-Assembler Cleanliness**: Zero warnings under `gcc`, `aarch64-linux-gnu-gcc`, and `arm-none-eabi-gcc` (`-mcpu=cortex-m0plus`, `-mcpu=cortex-m4`, `-mcpu=cortex-m55`), non-executable `.note.GNU-stack`, `.thumb_func` bit-0 verified via `readelf -s`.
2. **ABI & Stack-Canary Compliance**: Verified calling-convention harness (`tests/test_isa_parity.c`, including the `v0.5.0` explicit Win64 `XMM6..XMM15` callee-saved register canary) confirming all callee-saved GPRs (`rbx, rbp, r12-r15`, plus `rdi, rsi, xmm6-xmm15` on Win64; `x19-x28, d8-d15` on AArch64; `r4-r11, s16-s31` on ARM32) are bit-identically preserved and stack alignment (`16B` / `8B`) holds across edge sizes (`n = 0, 1, 7, 15, 31, 32, 33, 128, 256, 4096`).
3. **Numerical Parity vs Freestanding C99 Reference**:
   - Integer dot products (`Q8_0`, `Q4_0`, `Q4_K`, `TQ1_58`): **exact bit-for-bit integer sum parity**, final FP32 relative error `< 1e-5`.
   - Transcendentals (`expf`, `rmsnorm`, `swiglu`, `softmax`, `flash_attn_head_f32`): max relative error `< 1e-5` (and `<= 3 ULP` for `expf` across `[-87.3, +88.3]`).

### 9.3 `v0.5.0` Canonical Repacked Weight Layouts & Extended Microkernels (`asmie_kops_v5_t`)

`v0.5.0` adds online SIMD weight repacking (`include/asmie/asmie_accel.h`, `src/accel/asmie_repack.c`) with fixed canonical byte layouts shared across x86-64 (`AVX2`/`AVX-VNNI`/`AVX-512`) and AArch64 (`NEON`/`DotProd`/`I8MM` KleidiAI-style `smmla`):

| Repack Layout | Group Rows (`R`) | Block Elements (`QK`) | Bytes / Tile | Packing Layout |
| :--- | :---: | :---: | :---: | :--- |
| `ASMIE_REPACK_Q4_0_R4` | 4 | 32 | **72 B** | `f16 d[4]` (+0), row-contiguous `qs[4][16]` (+8) |
| `ASMIE_REPACK_Q4_0_R8` | 8 | 32 | **144 B** | `f16 d[8]` (+0), row-contiguous `qs[8][16]` (+16) |
| `ASMIE_REPACK_Q8_0_R8` | 8 | 32 | **272 B** | `f16 d[8]` (+0), row-contiguous `qs[8][32]` (+16) |
| `ASMIE_REPACK_Q4_K_R4` | 4 | 256 | **608 B** | 4-row interleaved `Q4_K` super-block header + `qs` |
| `ASMIE_REPACK_Q4_K_R8` | 8 | 256 | **1,216 B** | 8-row interleaved `Q4_K` super-block header + `qs` |

All `v0.5.0` kernels (repacked GEMV, arbitrary-`M` tiled `Q4_K`/`Q6_K`/`MXFP4`/`TQ1_58` GEMM, FA-2 GQA/tree attention, 1-bit QJL inner product, and hardware CRC32) are registered via private `asmie_kops_v5_t` without changing `sizeof(asmie_kops_t) == 472`.
