# ASMIE Bare-Metal Microcontroller (MCU) & ASMIE-NANO Firmware

> **Zero OS. Zero libc. Zero `malloc`. Real multi-layer Transformer LLM inference straight out of Flash XIP across two bare-metal tiers (`ASMIE v0.4.0`, verified `0 B` `.text` and SRAM regression across all 6 ELFs):**
> - **ASMIE-NANO (Zero-Float Integer Engine, `v0.4.0`)**: **`2,896-2,956 B` (`< 3 KB`) Flash `.text`**, **`1,528 B` (`< 2 KB`) total SRAM**, **`0 B` `libgcc`**, **`0` floats**, **`2,416 B` XIP `ASMN` model**, live-verified bit-exact (`hash=0x3031887E`) across QEMU **Cortex-M0+ (`microbit`)**, **8 KB SRAM Cortex-M3 (`lm3s811evb`)**, **Cortex-M4 DSP (`mps2-an386`)**, and x86-64 host simulation!
> - **ASMIE Full-Float MCU Engine (`v0.4.0`)**: **`19,304 B` (`18.85 KB`) Cortex-M4F** / **`24,388 B` (`23.82 KB`) Cortex-M0+** Flash `.text`, **`14,576 B` (`< 16 KB`) total SRAM**, **`42,480 B` XIP `.asmie` v1 model** with StreamingLLM sink-ring INT8 KV cache, live-verified bit-exact (`hash=0x055A04D5`) on QEMU Cortex-M4, Cortex-M4F, and 16 KB SRAM BBC `microbit`!

---

## 1. ASMIE-NANO Verified Footprint & Live QEMU Benchmarks (`< 3 KB .text`, `< 2 KB SRAM`)

Measured on `build/mcu/asmie_nano_cm0plus.elf`, `build/mcu/asmie_nano_cm3_8k.elf`, and `build/mcu/asmie_nano_cm4.elf` (`arm-none-eabi-gcc 13.2.1`, `-Os -flto -nostdlib --gc-sections`, **zero** `libgcc.a`, **zero** `libc`, **zero** `float`/`double`, **zero** `malloc`):

| Metric / ELF Section | Cortex-M0+ (`asmie_nano_cm0plus.elf`) | Cortex-M3 8 KB (`asmie_nano_cm3_8k.elf`) | Cortex-M4 DSP (`asmie_nano_cm4.elf`) | Budget Gate |
| :--- | :---: | :---: | :---: | :---: |
| **Target Architecture** | ARMv6-M pure Thumb-1 | ARMv7-M (TI LM3S811 64K/8K) | ARMv7E-M Thumb-2 + DSP (`smlad`) | `readelf -A` verified |
| **Active Nano Backend** | `nano-cm0plus-thumb1-tq2` | `nano-cm3-thumb1-tq2` | `nano-cm4-dsp-tq2` | Hand-tuned ASM |
| **`.isr_vector` (Flash)** | `64 B` | `64 B` | `64 B` | Vector table |
| **Total ELF `.text` (Flash)** | **`2,956 B` (`2.89 KB`)** | **`2,896 B` (`2.83 KB`)** | **`2,952 B` (`2.88 KB`)** | **`< 3,072 B` PASS** |
| **Engine `.rodata` (Flash)** | `232 B` | `184 B` | `180 B` | 65B sin + 16B exp2 LUT |
| **XIP Model (`.rodata.asmie_model`)** | `2,416 B` (`2.36 KB`) | `2,416 B` (`2.36 KB`) | `2,416 B` (`2.36 KB`) | **0 B weight RAM (XIP)** |
| **Total Flash Image (`.bin`)** | **`5,672 B` (`5.54 KB`)** | **`5,560 B` (`5.43 KB`)** | **`5,620 B` (`5.49 KB`)** | Fits in 8-16 KB Flash! |
| **Static SRAM `.data`** | **`0 B`** | **`0 B`** | **`0 B`** | Zero init copy |
| **Static SRAM `.bss`** | **`1,528 B` (`1.49 KB`)** | **`1,528 B` (`1.49 KB`)** | **`1,528 B` (`1.49 KB`)** | **`< 2,048 B` PASS** |
| **Free SRAM Headroom (on 2 KB MCU)** | `520 B` (of 2 KB) | `6,664 B` (of 8 KB LM3S811) | `64,008 B` (of 64 KB) | Link-time `ASSERT` |
| **Float / `libgcc` / Heap / Libc** | **0 B (0 symbols)** | **0 B (0 symbols)** | **0 B (0 symbols)** | `verify-nano-isa` PASS |

### Live QEMU `-icount shift=0` Instruction-Accurate Cycle Counts & Throughput

Executed live via `make -C mcu verify-nano-qemu` on `qemu-system-arm -icount shift=0` (deterministic instruction-calibrated SysTick ratio: `microbit` 16 MHz = 62.5 insns/tick, `lm3s811evb` 12.5 MHz = 80 insns/tick, `mps2-an386` 25 MHz = 40 insns/tick) verifying **bit-exact parity across all 16 generated tokens and all 1,024 integer logits** (`hash=0x3031887E`):

| Target & Live QEMU Board | Active ASM Kernel | Measured `cycles/tok` | Projected @ 16 MHz | Projected @ 48 MHz | Projected @ 64 MHz | Bit-Exact Logit Hash |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cortex-M0+** (`microbit`, 16 KB SRAM) | `arm_cm0plus_nano.S` (0 `muls` TQ2) | **`98,039`** | **`163 tok/s`** | **`489 tok/s`** | **`652 tok/s`** | `0x3031887E` PASS |
| **Cortex-M3** (`lm3s811evb`, **8 KB SRAM**) | `arm_cm0plus_nano.S` + HW `udiv` | **`84,745`** | **`188 tok/s`** | **`566 tok/s`** | **`755 tok/s`** | `0x3031887E` PASS |
| **Cortex-M4** (`mps2-an386`, DSP) | `arm_cm4_nano.S` (IT TQ2 + `smlad`) | **`77,562`** | **`206 tok/s`** | **`618 tok/s`** | **`825 tok/s`** | `0x3031887E` PASS |
| **Host Oracle** (`asmie_nano_host_sim`) | Portable ISO C99 int8 | `~119,077` (x86 TSC) | - | - | - | `0x3031887E` PASS |

*(Nano SRAM breakdown: `g_nano.model` = `60 B`, `g_nano.ctx` = `60 B`, `g_nano.sram` = `1,408 B` (`4*16` activations + `2*32` FFN + `2*2*16*16` Int8 KV cache + `64*4` int32 scratch/logits) = exact **`1,528 B`** total static SRAM.)*

---

## 2. Full-Float Micro-LLM Verified Footprint (`< 24 KB .text`, `< 16 KB SRAM`)

Measured on `build/mcu/asmie_cm4f.elf`, `build/mcu/asmie_cm4.elf`, and `build/mcu/asmie_cm0plus.elf` (`arm-none-eabi-gcc 13.2.1`, `-Os -nostdlib --gc-sections`, **zero** `malloc`/`free`/`printf`/libc symbols):

| Metric / ELF Section | Cortex-M4F Hard-Float (`asmie_cm4f.elf`) | Cortex-M4 Soft-Float (`asmie_cm4.elf`) | Cortex-M0+ Thumb-1 (`asmie_cm0plus.elf`) | Budget Gate |
| :--- | :---: | :---: | :---: | :---: |
| **Target ISA** | ARMv7E-M Thumb-2 + DSP + FPv4-SP | ARMv7E-M Thumb-2 + DSP (`smlad`) | ARMv6-M pure Thumb-1 (0 DSP, 0 FPU) | `readelf -A` verified |
| **Active ASMIE Backend** | `arm-cortex-m4f-dsp` (`0x07000000`) | `arm-cortex-m4-dsp` (`0x03000000`) | `arm-cortex-m0plus-thumb1` (`0x01000000`) | Auto-detected |
| **`.isr_vector` (Flash)** | `64 B` | `64 B` | `64 B` | Vector table @ `0x08000000` |
| **Engine `.text` (Flash)** | **`19,304 B` (`18.85 KB`)** | **`21,032 B` (`20.54 KB`)** | **`24,388 B` (`23.82 KB`)** *(incl. 4.0 KB `libgcc` soft-float)* | **`< 24 KB` PASS** |
| **Engine `.rodata` (Flash)** | `744 B` | `740 B` | `916 B` | Constants & UART strings |
| **XIP Model (`.rodata.asmie_model`)** | `42,480 B` (`41.48 KB`) | `42,480 B` (`41.48 KB`) | `42,480 B` (`41.48 KB`) | **0 B weight RAM (Flash XIP)** |
| **Total Flash Image (`.bin`)** | `62,600 B` (`61.13 KB`) | `64,324 B` (`62.82 KB`) | `67,860 B` (`66.27 KB`) | Fits in 128-256 KB Flash |
| **Static SRAM `.data` / `.bss`** | **`0 B` / `14,576 B` (`14.23 KB`)** | **`0 B` / `14,576 B` (`14.23 KB`)** | **`0 B` / `14,576 B` (`14.23 KB`)** | **`< 16 KB` PASS** |
| **Runtime Arena Peak (32-bit MCU)** | **`7,152 B` (`6.98 KB`)** / `7,680 B` | **`7,152 B` (`6.98 KB`)** / `7,680 B` | **`7,152 B` (`6.98 KB`)** / `7,680 B` | Static-liveness aliased |
| **Live QEMU Bit-Exact Hash** | `0x055A04D5` (`mps2-an386`) | `0x055A04D5` (`mps2-an386`) | `0x055A04D5` (`microbit` 16 KB) | **3/3 PASS** |

### Full-Float Deterministic SRAM Breakdown (`14,576 B` Total)
Embedded micro-LLM in [`micro_llm_flash.h`](./micro_llm_flash.h): 2-layer LLaMA/GQA Transformer (`dim=64`, `intermediate=96`, `n_layers=2`, `n_heads=4`, `n_kv_heads=2`, `vocab_size=64`, `Q4_0` projections + `Q8_0` embeddings = `42,480 B` XIP `.asmie` v1 with CRC32) + INT8 StreamingLLM Attention-Sink Ring (`max_seq_len=32`, `sink_len=4`, verified wrapping cleanly across 41 total positions):

| Static SRAM Object (`.bss`) | Size (32-bit Cortex-M) | Purpose |
| :--- | :---: | :--- |
| `g_sram_arena` | `7,680 B` (`7,152 B` peak used) | Static-liveness activations (`1,446 B`) + INT8 Sink-Ring KV cache (`5,120 B`) + Q8_0 scratch (`102 B`) |
| `g_meta_buf` | `5,568 B` | Static `asmie_layer_weights_t[2]` descriptor table (zero `malloc`) |
| `g_model` + `g_ctx` + `g_io` | `648 B + 632 B + 40 B` | Handles, `asmie_kops_t` vtable & XIP descriptor |
| **Total Static SRAM (`.data + .bss`)** | **`14,576 B` (`14.23 KB`)** | **Fits in 16 KB SRAM BBC micro:bit with 1,808 B free stack** |

---

## 3. Ready-to-Flash Board Reference Targets (`mcu/targets/`)

| Reference Target | Target Silicon & Specs | Integration Highlights |
| :--- | :--- | :--- |
| [`targets/arduino_atmega328p_2kb.ino`](./targets/arduino_atmega328p_2kb.ino) | **Arduino Uno / Nano** (8-bit AVR ATmega328P, 32 KB Flash, **2 KB SRAM**, 16 MHz) | Reads `2,416 B` `ASMN` blob straight from Harvard `PROGMEM` via `pgm_read_byte()`; `~1,504 B` static SRAM; interactive 115200-baud Serial decode, KV reset (`r`), and SRAM wipe (`z`). |
| [`targets/ch32v003_rv32ec_2kb.c`](./targets/ch32v003_rv32ec_2kb.c) | **$0.10 WCH CH32V003** (32-bit RISC-V `RV32EC`, 16 KB Flash, **2 KB SRAM**, 48 MHz) | Direct register-level RCC/GPIOD/USART1/QingKe SysTick bare-metal firmware (`0` vendor SDK, `1,528 B` SRAM, `< 6 KB` total Flash incl. weights, `wfi` sleep). |
| [`targets/nrf9160_cellular_modem_zephyr.c`](./targets/nrf9160_cellular_modem_zephyr.c) | **Nordic nRF9160 SiP** (64 MHz Cortex-M33 + LTE-M / NB-IoT modem, Zephyr RTOS) | Local zero-heap anomaly inference in `1,528 B` SRAM before waking LTE-M RF (`AT#XSEND` only on alert -> >99% airtime reduction) + `asmie_nano_ctx_zeroize()` before `AT+CPSMS=1` (~2.7 uA PSM sleep). |
| [`targets/esp32c3_riscv_idf.c`](./targets/esp32c3_riscv_idf.c) | **Espressif ESP32-C3 / ESP32-S3** (160 MHz RV32IMC / 240 MHz Xtensa, ESP-IDF) | XIP QSPI DROM execution, `esp_timer_get_time()` microsecond telemetry, deterministic logit hash verification, and SRAM zeroization before `esp_deep_sleep_start()`. |

---

## 4. Files in `mcu/`

| File | Description |
| :--- | :--- |
| [`cortex_m4.ld`](./cortex_m4.ld) | Linker script for STM32F4 / nRF52840 class (256 KB Flash @ `0x08000000`, 64 KB SRAM @ `0x20000000`, `.rodata.asmie_model`). |
| [`cortex_m0plus.ld`](./cortex_m0plus.ld) | Linker script for STM32G0 / RP2040-slice / LPC class (256 KB Flash @ `0x08000000`, 32 KB SRAM @ `0x20000000`). |
| [`linker_lm3s811_8k.ld`](./linker_lm3s811_8k.ld) | Linker script for TI Stellaris LM3S811EVB Cortex-M3 (64 KB Flash @ `0x00000000`, **strict 8 KB SRAM** @ `0x20000000`). |
| [`startup_cm4.S`](./startup_cm4.S) | ARMv7-M / ARMv7E-M assembly vector table & `Reset_Handler` (supports Cortex-M3 and Cortex-M4/M4F with `SCB->CPACR` FPU enable). |
| [`startup_cm0plus.S`](./startup_cm0plus.S) | Pure 16-bit ARMv6-M Thumb-1 vector table & `Reset_Handler`. |
| [`mcu_hal.h`](./mcu_hal.h) & [`mcu_runtime_shims.c`](./mcu_runtime_shims.c) | Zero-libc memory shims, div-free Thumb-1 decimal/hex UART/ITM/Semihosting drivers, and DWT `CYCCNT` with SysTick fallback. |
| [`nano_model_flash.h`](./nano_model_flash.h) & [`nano_main.c`](./nano_main.c) | Canonical `2,416 B` `ASMN` XIP demo model (`PROGMEM` / `.rodata.asmie_model`) and `< 3 KB` / `< 2 KB` ASMIE-NANO firmware. |
| [`micro_llm_flash.h`](./micro_llm_flash.h) & [`main_mcu.c`](./main_mcu.c) | Embedded `42,480 B` `.asmie` v1 XIP micro-LLM and full-float StreamingLLM MCU firmware. |
| [`Makefile`](./Makefile) | Builds all 6 bare-metal ELFs, both host simulations, `.bin`/`.hex` images, strict budget gates, ISA checks, and 6 live QEMU runs. |

---

## 5. Building, Verifying & Flashing

### Build & Verify ASMIE-NANO (`< 3 KB .text`, `< 2 KB SRAM`, 3 Live QEMU Boards)
```bash
# From repo root (builds CM0+, CM3 8KB, CM4 DSP, Host Sim & enforces <3KB/<2KB gate)
make mcu-nano

# Full Nano verification (ISA + zero-float/libgcc audit + 3 live QEMU boards + host-sim + .bin/.hex)
make -C mcu nano verify-nano-isa verify-nano-qemu run-nano-sim nano-bin
```

### Build & Verify Full-Float MCU Firmware (`< 24 KB .text`, `< 16 KB SRAM`, 3 Live QEMU Boards)
```bash
# From repo root
make mcu

# Full verification suite
make -C mcu all size bin verify-isa verify-qemu run-sim
```

### Selecting a UART / Debug Output Driver
```bash
# STM32F4 / STM32G0 USART2 polling TX (default, 0x40004400)
make -C mcu nano MCU_OUT_FLAG=-DASMIE_MCU_OUT_UART_STM32=1

# ARM Cortex-M4 SWO / ITM Stimulus Port 0 (0xE0000000)
make -C mcu nano-cm4 MCU_OUT_FLAG=-DASMIE_MCU_OUT_ITM=1

# ARM MPS2 / CMSDK APB UART0 (0x40004000)
make -C mcu nano-cm4 MCU_OUT_FLAG=-DASMIE_MCU_OUT_UART_CMSDK=1

# ARM Semihosting (OpenOCD / J-Link / QEMU)
make -C mcu nano-cm4 MCU_OUT_FLAG=-DASMIE_MCU_OUT_SEMIHOST=1
```

### Exporting Custom Models to XIP Flash C Headers
```bash
# Export any GGUF / SafeTensors / ONNX / llama2.c model to an ASMIE-NANO PROGMEM header
python3 tools/convert_to_asmie.py \
  --input my_tiny_model.gguf \
  --export-nano --nano-fmt tq2 --nano-ctx-len 16 --nano-tie-emb \
  --emit-nano-header mcu/nano_model_flash.h

# Export a full-float .asmie v1 XIP header
python3 tools/convert_to_asmie.py \
  --input my_tiny_model.gguf --output /tmp/my_model.asmie \
  --dtype q4_0 --align 16 --emit-c-header mcu/micro_llm_flash.h
```
