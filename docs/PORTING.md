# Porting ASMIE to Any CPU ISA, OS, or Microcontroller

**ASMIE (Assembly Inference Engine)** is architected so that bringing up a **new CPU instruction set, embedded RTOS/bare-metal microcontroller, or operating system** takes **under an hour**, without touching a single line of the inference graph, model loaders, tokenizer, KV cache, or speculative decoder.

Every numerical primitive in ASMIE is routed through a single flat vtable (`asmie_kops_t` in [`include/asmie/asmie_kernels.h`](../include/asmie/asmie_kernels.h)), initialized first with 100% freestanding ISO C99 reference kernels (`ASMIE_ISA_PORTABLE`). You can implement **one single hot microkernel** (e.g., `gemv_q4_0_q8_0` or `gemv_tq1_58_lut`), verify it immediately against the built-in numerical oracle, and incrementally overlay additional kernels at your own pace.

---

## Table of Contents

1. [Porting a New CPU ISA (e.g., LoongArch LSX/LASX, PowerPC VSX, MIPS MSA, s390x)](#1-porting-a-new-cpu-isa)
2. [Porting to a New Bare-Metal Microcontroller or RTOS](#2-porting-to-a-new-bare-metal-microcontroller-or-rtos)
3. [Porting to a New Host Operating System (FreeBSD, QNX, Solaris, Custom OS)](#3-porting-to-a-new-host-operating-system)
4. [Priority Order for Maximum Real-World Speedup](#4-priority-order-for-maximum-real-world-speedup)
5. [ABI & Verification Checklist](#5-abi--verification-checklist)

---

## 1. Porting a New CPU ISA

Because ASMIE's core compiles out-of-the-box with `PROFILE=portable` (`-ffreestanding -DASMIE_USE_ASM=0`), your target already runs every model format immediately. Follow these **6 crisp steps** to unlock hand-tuned assembly performance:

### Step 1: Declare Architecture & ISA Capability Bits (`include/asmie/asmie_platform.h`)

1. Add a compile-time architecture detection macro (e.g., `ASMIE_ARCH_LOONGARCH64`) alongside `ASMIE_ARCH_X86_64`, `ASMIE_ARCH_AARCH64`, `ASMIE_ARCH_RISCV64`, etc., and include it in `ASMIE_PTR_SIZE` and `ASMIE_ARCH_GENERIC`.
2. Reserve unused bits in the `uint64_t` ISA capability mask (bits `40..63` are open):

```c
/* LoongArch (bits 40..43) */
#define ASMIE_ISA_LA_LSX   (UINT64_C(1) << 40)
#define ASMIE_ISA_LA_LASX  (UINT64_C(1) << 41)
```

3. Add the matching `asmie_kernels_register_<arch>(asmie_kops_t *kops, uint64_t isa_flags)` declaration in `include/asmie/asmie_kernels.h`.

### Step 2: Probe Hardware ISA Capabilities (`src/platform/`)

In `src/platform/platform_cpu.c`:
- Add runtime capability detection (e.g., `getauxval(AT_HWCAP)` on Linux ELF, `cpucfg` on LoongArch, or compile-time `#ifdef` guards on freestanding/bare-metal targets).
- Always keep `ASMIE_ISA_PORTABLE` set in the returned bitmask so fail-closed validation (`asmie_cpu_check_isa()`) works automatically.
- Update `asmie_isa_name()` and `asmie_cpu_get_info()` (`vlen_bytes`, `arch_name`, cache sizes).

### Step 3: Add Cross-Platform Assembly Macros (`src/kernels/common/asm_macros.inc`)

Follow the pattern established in [`src/kernels/common/asm_macros.inc`](../src/kernels/common/asm_macros.inc) and [`docs/ISA_MICROKERNELS.md`](ISA_MICROKERNELS.md):
- Define `ASMIE_ARCH_<NEW>` and `ASMIE_PTR_SIZE`.
- Ensure `ASMIE_FUNC_HIDDEN` / `ASMIE_FUNC_BEGIN` / `ASMIE_FUNC_END` emit proper `.hidden` (or `.private_extern` on Mach-O), `.type sym,%function`, `.size`, `.p2align`, and any architecture CFI landing pad (`ASMIE_ENTRY_HOOK`) directives.
- Ensure `ASMIE_FILE_FOOTER` emits `.section .note.GNU-stack,"",%progbits` (and any hardware CFI `.note.gnu.property` note) on ELF targets.
- Note that all frozen quantization block offsets (`ASMIE_OFF_Q8_0_*`, `ASMIE_OFF_Q4_0_*`, `ASMIE_OFF_TQ1_58_TILE_*`, `ASMIE_OFF_ATTN_*`, `ASMIE_OFF_BARRIER_*`) are **already defined** and shared automatically!

### Step 4: Write Your Assembly Microkernels (`src/kernels/<arch>/`)

Create a new directory `src/kernels/<arch>/` containing:
- `<arch>_<tier>.S`: Hand-tuned assembly microkernels using `ASMIE_FUNC_HIDDEN` and obeying the **strict `<= 6`-argument & zero-float-return ABI contract** (see `include/asmie/asmie_kernels.h`).
- `<arch>_dispatch.c`: Implements `asmie_kernels_register_<arch>(asmie_kops_t *kops, uint64_t isa_flags)`, overlaying ONLY the kernels you have implemented on top of the already-populated portable C99 vtable:

```c
#include "asmie/asmie_kernels.h"

extern void asmie_gemv_f32_lsx(float *y, const float *w, const float *x, size_t m, size_t k);
extern void asmie_gemv_tq1_58_lut_lsx(float *y, const void *w_tiles, const void *lut, size_t m, size_t k);

void asmie_kernels_register_loongarch(asmie_kops_t *kops, uint64_t isa_flags) {
    if ((isa_flags & ASMIE_ISA_LA_LSX) != 0U) {
        kops->backend_name    = "loongarch64-lsx";
        kops->active_isa     |= ASMIE_ISA_LA_LSX;
        kops->gemv_f32        = asmie_gemv_f32_lsx;
        kops->gemv_tq1_58_lut = asmie_gemv_tq1_58_lut_lsx;
    }
}
```

### Step 5: Wire Dispatch & Build Rules

1. Add an `#elif ASMIE_ARCH_<NEW>` branch in `src/kernels/common/kernel_dispatch.c` calling `asmie_kernels_register_<arch>(kops, isa)`.
2. Add the architecture source glob to `Makefile` (`ASM_ARCH`) and `CMakeLists.txt` (`ASMIE_ARCH_DIR`).

### Step 6: Validate Against the Numerical Oracle & Benchmark

```bash
make check-headers                  # 9-target strict ABI check (11 public headers incl. asmie_accel, asmie_nano, asmie_frontier, asmie_multimodal)
make PROFILE=native test
make PROFILE=sanitize test          # ASan + UBSan + LSan (all 10 C suites incl. test_v5_accel & test_zero_malloc_hotpath)
setarch x86_64 -R make PROFILE=tsan test  # ThreadSanitizer
make audit                          # GCC -fanalyzer, cppcheck, shellcheck, ELF CFI & 1:1 .map/.def symbol hygiene
make PROFILE=aarch64 QEMU="qemu-aarch64-static -cpu max" test
make PROFILE=armv7   QEMU=qemu-arm-static test
make bench-prove                    # Live physical roofline + head-to-head proof
```

`tests/test_kernels.c`, `tests/test_isa_parity.c`, `tests/test_frontier.c`, and `tests/test_v5_accel.c` automatically compare every overridden slot (including `v0.4.0` frontier primitives and `v0.5.0` `asmie_kops_v5_t` repacked GEMV, arbitrary-`M` tiled GEMM, FA-2 GQA/tree, and QJL 1-bit dot kernels) against both `ASMIE_ISA_PORTABLE` and the FP64 reference across edge dimensions (`m = 1, 3, 4, 5, 13, 15, 16, 17, 64`, `k = 1, 7, 15, 31, 32, 33, 64, 128, 256, 512`), unaligned offsets, Win64 `XMM6..XMM15` register preservation, and adversarial NaN/Inf/subnormal values. When exporting new public `ASMIE_API` functions, update `include/asmie/*.h`, `pkg/libasmie.map`, and `pkg/libasmie.def` in lockstep (`python3 scripts/check_version_parity.py` enforces 1:1 parity).

---

## 2. Porting to a New Bare-Metal Microcontroller or RTOS

ASMIE supports **two bare-metal MCU profiles** with **zero OS, zero libc, and zero `malloc()`**:

1. **ASMIE-NANO (`include/asmie/asmie_nano.h`, `src/nano/asmie_nano.c`)**: Pure fixed-point zero-float `TQ2` / `Q4` engine fitting in **`< 3 KB` Flash `.text` (`2,896-2,956 B`) and `< 2 KB` static SRAM (`1,528 B`)**, zero `libgcc`, Harvard `PROGMEM` Flash safe (`ASMIE_NANO_FLASH_READ_U8`), verified live on QEMU Cortex-M0+, 8 KB SRAM Cortex-M3 (`lm3s811evb`), and Cortex-M4 (`mps2-an386`). Ready-to-flash board reference files live in [`mcu/targets/`](../mcu/README.md):
   - `mcu/targets/arduino_atmega328p_2kb.ino` (8-bit AVR ATmega328P, 2 KB SRAM / 32 KB Flash `PROGMEM`)
   - `mcu/targets/ch32v003_rv32ec_2kb.c` ($0.10 WCH CH32V003 RV32EC, 2 KB SRAM / 16 KB Flash)
   - `mcu/targets/nrf9160_cellular_modem_zephyr.c` (Nordic nRF9160 LTE-M/NB-IoT Cortex-M33 Zephyr modem)
   - `mcu/targets/esp32c3_riscv_idf.c` (ESP32-C3 / ESP32-S3 ESP-IDF)
2. **Full-Float MCU (`include/asmie/asmie.h`)**: Full LLaMA/GQA `Q4_0` micro-LLM with `I8` StreamingLLM sink-ring KV cache verified inside **`< 24 KB` Flash (`19,304-24,388 B`) and `< 16 KB` SRAM (`14,576 B`)** on Cortex-M4F, Cortex-M4, and Cortex-M0+.

### Fast Bring-Up for Sub-2 KB SRAM / 8-Bit / 16-Bit / 32-Bit MCUs (`ASMIE-NANO`)

Compile only ONE single C file (`src/nano/asmie_nano.c`, optionally `-DASMIE_NANO_TQ2_ONLY=1` for minimum Flash, plus `src/kernels/arm_mcu/arm_cm0plus_nano.S` `268 B` or `arm_cm4_nano.S` `296 B` on ARM):

```bash
# Export any GGUF/SafeTensors/ONNX/.asmie model to an ASMN blob & Harvard PROGMEM header
python3 tools/convert_to_asmie.py tiny.gguf --export-nano tiny.asmn \
  --nano-fmt tq2 --emit-nano-header nano_model_flash.h
```

```c
#include "asmie/asmie_nano.h"
#include "nano_model_flash.h"

static uint8_t g_nano_sram[2048]; /* Canonical demo needs only 1,408 B */

void run_nano_mcu(void) {
    asmie_nano_model_t model;
    asmie_nano_ctx_t   ctx;
    asmie_nano_model_init(&model, asmie_nano_model_blob, sizeof(asmie_nano_model_blob));
    asmie_nano_ctx_init(&ctx, &model, g_nano_sram, sizeof(g_nano_sram));
    uint16_t tok = 1U;
    for (uint16_t step = 0U; step < 16U; ++step) {
        asmie_nano_forward(&ctx, tok, NULL); /* logits live in ctx.scratch32 */
        tok = asmie_nano_argmax(ctx.scratch32, model.hdr.vocab);
    }
    asmie_nano_ctx_zeroize(&ctx);
}
```

To read from external SPI/QSPI Flash on Harvard/non-XIP boards, `#define ASMIE_NANO_FLASH_READ_U8(ptr) my_spi_read_u8(ptr)` before `#include "asmie/asmie_nano.h"`.

### Full-Float Bare-Metal Microcontroller or RTOS Bring-Up

To bring the full-float ASMIE engine onto **ESP32 / ESP32-C3 (RV32IM) / ESP32-S3 (Xtensa)**, **STM32 (F4/H7/G0/U5)**, **RP2040 / RP2350**, **nRF52840 / nRF5340**, **Zephyr RTOS**, or **FreeRTOS**:

### Step 1: Compile `libasmie.a` in Freestanding MCU Mode

Compile all files in `src/core/`, `src/runtime/`, `src/platform/`, `src/formats/format_dispatch.c`, `src/formats/format_native.c`, `src/kernels/common/`, `src/kernels/portable/` (plus your optional arch assembly under `src/kernels/arm_mcu/` or `src/kernels/riscv/`) with:

```text
-std=c99 -Os -ffreestanding -ffunction-sections -fdata-sections \
-DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_NO_THREADS=1 -DASMIE_NO_MMAP=1
```

Link with `-Wl,--gc-sections` so unused kernels and non-`.asmie` format stubs are garbage-collected completely out of Flash.

### Step 2: Convert & Embed Your Micro-LLM as an XIP C Header

Use ASMIE's zero-dependency converter to pack any GGUF / SafeTensors / ONNX / `llama2.c` checkpoint into a 16-byte-aligned XIP Flash C header (quantizing to `TQ1_58` ternary LUT tiles or `Q4_0` / `Q8_0`):

```bash
python3 tools/convert_to_asmie.py \
    my_tiny_llm.gguf \
    -o my_tiny_llm.asmie \
    --dtype tq1_58 \
    --align 16 \
    --emit-c-header my_model_flash.h
```

Place the array in `.rodata` (Flash): ASMIE reads weights directly in-place via `asmie_io_from_memory()` without ever copying weights into SRAM.

### Step 3: Initialize Statically with Zero `malloc()`

```c
#include "asmie/asmie.h"
#include "my_model_flash.h"

/* 100% static SRAM (exact size known at compile/boot time) */
static ASMIE_ALIGN(16) uint8_t g_meta_buf[2048];
static ASMIE_ALIGN(16) uint8_t g_sram_arena[20480];

void run_baremetal_llm(void) {
    asmie_io_t io;
    asmie_model_t model;
    asmie_ctx_t ctx;

    /* 1. Map Flash weights zero-copy (XIP) */
    asmie_io_from_memory(&io, asmie_micro_llm_blob,
                         sizeof(asmie_micro_llm_blob),
                         ASMIE_IO_FLAG_READONLY | ASMIE_IO_FLAG_XIP);

    /* 2. Parse .asmie v1 header into static metadata buffer */
    asmie_load_options_t lopts = asmie_load_default_options();
    lopts.format         = ASMIE_FMT_ASMIE;
    lopts.meta_buf       = g_meta_buf;
    lopts.meta_buf_bytes = sizeof(g_meta_buf);
    asmie_model_load_io(&model, &io, &lopts);

    /* 3. Verify exact SRAM budget before initializing */
    asmie_ctx_params_t cparams = asmie_ctx_default_params();
    cparams.max_seq_len      = 32;
    cparams.max_batch_tokens = 1;
    cparams.n_threads        = 1;
    cparams.kv_dtype         = ASMIE_DTYPE_I8;   /* 4x smaller KV cache */
    cparams.kv_sink_len      = 4;                /* Infinite-context sink ring */

    asmie_memory_budget_t budget;
    asmie_ctx_estimate_memory(&model, &cparams, &budget);
    /* Assert budget.total_ram_bytes <= sizeof(g_sram_arena) */

    /* 4. Bind static-liveness aliased arena & run! */
    asmie_ctx_init_static(&ctx, &model, &cparams, g_sram_arena, sizeof(g_sram_arena));

    float *logits = NULL;
    int32_t tok = model.tokenizer.bos_id;
    for (uint32_t pos = 0; pos < 32; ++pos) {
        asmie_eval_token(&ctx, tok, pos, &logits);
        tok = asmie_sampler_greedy(logits, model.cfg.vocab_size);
        /* Emit detokenized bytes to UART / SPI / BLE / display */
    }
}
```

### Step 4: Optional Custom Storage (`asmie_io_t` for QSPI Flash / SD Card)

If your model lives on external SPI/QSPI Flash or an SD card instead of memory-mapped internal Flash, simply populate an 8-field `asmie_io_t` with your own `read_at(ctx, offset, dst, len)` callback and set `map_ptr = NULL` with `ASMIE_IO_FLAG_STREAM`. ASMIE automatically streams layer weights into `ctx.stream_staging`.

---

## 3. Porting to a New Host Operating System

All OS interactions live strictly inside **four small files** under `src/platform/`:

| File | Hooks to Implement for a New OS |
| :--- | :--- |
| `src/platform/platform_cpu.c` | Logical core count (`sysconf`/`sysctl`), cache sizes, ISA probing (`getauxval`/`sysctlbyname`/CPUID), and `asmie_cpu_check_isa()` |
| `src/platform/platform_io.c` | `asmie_io_open_mmap()` (`mmap`/`madvise` or equivalent) and `asmie_io_open_file()` (`pread`/`fseek` with `O_CLOEXEC`) |
| `src/platform/platform_thread.c` | Worker thread spawn/join (`pthread_create` or OS threads) + `asmie_time_ns()` monotonic clock |
| `src/platform/platform_sandbox.c` | Optional OS process confinement (returns `ASMIE_ERR_UNSUPPORTED` on non-Linux unless implemented) |

For a quick bring-up on any POSIX-like or minimalist OS, compile with `-DASMIE_NO_THREADS=1 -DASMIE_NO_MMAP=1` first; ASMIE immediately runs single-threaded via standard C `fread` / memory IO while you add native `mmap` and threading.

---

## 4. Priority Order for Maximum Real-World Speedup

When authoring assembly for a new ISA, implement microkernels in this exact impact order. The top 5 slots account for **>92%** of end-to-end LLM decode latency:

| Priority | Kernel Slot(s) | Typical End-to-End Share | Key Hardware Primitive |
| :---: | :--- | :---: | :--- |
| **1** | `gemv_tq1_58_lut` + `lut_build_tq1_58` | 70-85% (BitNet 1.58-bit) | 16-byte SIMD register shuffle (`vpshufb` / `tbl` / `vrgather` / `swizzle`) |
| **2** | `gemv_q4_0_q8_0` & `gemv_q4_k_q8_k` | 70-85% (4-bit GGUF) | Fused u8×s8 or s8×s8 dot (`vpmaddubsw` / `vpdpbusd` / `sdot` / `smlad`) |
| **3** | `gemv_q8_0_q8_0` & `gemv_f16` / `gemv_f32` | 65-80% (8-bit / FP models) | Multi-row FMA / `sdot` unrolled `M_r = 4` |
| **4** | `rmsnorm_quant_q8_0` & `fused_gate_up_swiglu_*` | 8-15% (saves 2-3× RAM traffic) | Single-pass norm+quant + SIMD minimax `expf` |
| **5** | `flash_attn_head_f32` & `rope_f32` | 5-20% (grows with context length) | Online softmax in `O(head_dim)` registers |
| **6** | `gemm_tiled_f32` / `gemm_tiled_q4_0_q8_0` | Prefill & speculative verify | BLIS `M_R × N_R` register-blocked outer-product tile |
| **7** | `spin_barrier_wait` | Multi-core threadpool sync | Atomic fetch-add + low-power `pause` / `yield`+`wfe` |
| **8** | `v0.4.0` Frontier (`fwht`, `mxfp4`, `deltanet_step`) | TurboQuant KV, MXFP4 & Qwen3-Next hybrids | In-register AVX2/NEON butterflies, `vpshufb`/`vtbl` E2M1 LUT, fused rank-1 state update |
| **9** | `v0.5.0` Accel (`asmie_kops_v5_t`: repacked GEMV, `M=5` tiled GEMM, FA-2 GQA, QJL, CRC32) | Prefill/speculation, long-context GQA & Radix `ASPX` | Interleaved `R4`/`R8` packing, `AVX-VNNI`/`AVX-512`/AArch64 `smmla`, 1-bit sign dot, HW CRC32 |

---

## 5. ABI & Verification Checklist

Before opening a PR for a new port, confirm every invariant:

- [ ] **Zero warnings** under `-std=c99 -Wall -Wextra -Werror -pedantic`
- [ ] **Callee-saved registers preserved** across your platform ABI (including Win64 `xmm6..xmm15`, AAPCS64 `d8..d15`, and NEVER touching reserved platform register `x18` on AArch64!)
- [ ] **Stack alignment preserved** (16B on x86_64/AArch64/RV64, 8B on ARM32 Cortex-M)
- [ ] **`vzeroupper` executed** before returning from x86_64 AVX2/AVX-512 functions
- [ ] **Hidden visibility & CFI notes**: internal microkernels use `ASMIE_FUNC_HIDDEN`, and `ASMIE_FILE_FOOTER` emits `.note.GNU-stack` + ELF `.note.gnu.property` (CET/BTI) without leaking into PE-COFF or Mach-O
- [ ] **Bit/tolerance verified**: `make PROFILE=native test`, `make PROFILE=sanitize test`, and `make audit` pass 100% with zero leaks and zero numerical drift beyond `docs/RESEARCH.md` limits
