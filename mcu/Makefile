# ASMIE - Assembly Inference Engine
# Bare-Metal ARM Cortex-M4 / Cortex-M4F / Cortex-M3 / Cortex-M0+ Firmware & QEMU Makefile
#
# Full-Float Micro-LLM Targets (< 24 KB .text, < 16 KB SRAM, 42 KB XIP .asmie):
#   make -C mcu                  Build CM4, CM4F (hardfp), CM0+, and Host Sim
#   make -C mcu cm4              Build ../build/mcu/asmie_cm4.elf (Cortex-M4 Thumb-2+DSP)
#   make -C mcu cm4f             Build ../build/mcu/asmie_cm4f.elf (Cortex-M4F FPv4-SP hardfp)
#   make -C mcu cm0plus          Build ../build/mcu/asmie_cm0plus.elf (Cortex-M0+ Thumb-1)
#   make -C mcu host-sim         Build ../build/mcu/asmie_mcu_host_sim
#   make -C mcu run-sim          Build & execute asmie_mcu_host_sim
#   make -C mcu size             Full-float Flash (.text vs XIP model) & SRAM gate (<24KB/<16KB)
#   make -C mcu verify-isa       Verify full-float ARM arch tags & zero heap/libc symbols
#   make -C mcu verify-qemu      Live-run CM4, CM4F (mps2-an386) & CM0+ (16KB microbit) on QEMU
#   make -C mcu bin              Export raw .bin and Intel .hex images (full-float)
#
# ASMIE-NANO Zero-Float Targets (< 3 KB .text, < 2 KB SRAM, 2.4 KB XIP ASMN):
#   make -C mcu nano             Build all 3 Nano ELFs + host-sim + strict <3KB/<2KB gate
#   make -C mcu nano-cm0plus     Build ../build/mcu/asmie_nano_cm0plus.elf (Thumb-1 TQ2 ASM)
#   make -C mcu nano-cm3         Build ../build/mcu/asmie_nano_cm3_8k.elf (8KB SRAM LM3S811)
#   make -C mcu nano-cm4         Build ../build/mcu/asmie_nano_cm4.elf (Thumb-2 DSP smlad ASM)
#   make -C mcu nano-host-sim    Build ../build/mcu/asmie_nano_host_sim
#   make -C mcu run-nano-sim     Build & execute asmie_nano_host_sim
#   make -C mcu nano-size        Strict Nano gate (< 3,072 B .text, < 2,048 B SRAM)
#   make -C mcu verify-nano-isa  Verify Nano ARM arch tags, ASM symbols, zero libc/libgcc/float
#   make -C mcu verify-nano-qemu Live-run CM0+ (microbit), CM3 (8KB lm3s811), CM4 (mps2-an386)
#                                on qemu-system-arm -icount shift=0 asserting bit-exact hash
#                                parity with host-sim & real cycle/tok throughput!
#   make -C mcu nano-bin         Export raw .bin and Intel .hex images (Nano)
#   make -C mcu clean            Remove ../build/mcu artifacts

ROOT_DIR  := ..
OUT_DIR   := $(ROOT_DIR)/build/mcu

ARM_CC      ?= arm-none-eabi-gcc
ARM_OBJCOPY ?= arm-none-eabi-objcopy
ARM_OBJDUMP ?= arm-none-eabi-objdump
ARM_READELF ?= arm-none-eabi-readelf
ARM_SIZE    ?= arm-none-eabi-size
ARM_NM      ?= arm-none-eabi-nm
HOST_CC     ?= gcc
QEMU_ARM    ?= qemu-system-arm

# Optional output driver override for bare-metal UART/ITM/Semihosting:
#   MCU_OUT_FLAG=-DASMIE_MCU_OUT_UART_STM32=1 (default)
#   MCU_OUT_FLAG=-DASMIE_MCU_OUT_UART_CMSDK=1
#   MCU_OUT_FLAG=-DASMIE_MCU_OUT_ITM=1
#   MCU_OUT_FLAG=-DASMIE_MCU_OUT_SEMIHOST=1
MCU_OUT_FLAG ?= -DASMIE_MCU_OUT_UART_STM32=1

LIB_CM4      := $(ROOT_DIR)/build/cortex-m4/libasmie.a
LIB_CM4F     := $(ROOT_DIR)/build/cortex-m4f/libasmie.a
LIB_CM0      := $(ROOT_DIR)/build/cortex-m0plus/libasmie.a
LIB_PORTABLE := $(ROOT_DIR)/build/portable/libasmie.a

ELF_CM4      := $(OUT_DIR)/asmie_cm4.elf
ELF_CM4F     := $(OUT_DIR)/asmie_cm4f.elf
ELF_CM0      := $(OUT_DIR)/asmie_cm0plus.elf
BIN_HOST_SIM := $(OUT_DIR)/asmie_mcu_host_sim

ELF_CM4_QEMU  := $(OUT_DIR)/qemu/asmie_cm4_qemu.elf
ELF_CM4F_QEMU := $(OUT_DIR)/qemu/asmie_cm4f_qemu.elf
ELF_CM0_QEMU  := $(OUT_DIR)/qemu/asmie_cm0plus_qemu.elf

# ASMIE-NANO targets (ZERO float, ZERO libc, ZERO libgcc, <3KB .text, <2KB SRAM)
ELF_NANO_CM0       := $(OUT_DIR)/asmie_nano_cm0plus.elf
ELF_NANO_CM3       := $(OUT_DIR)/asmie_nano_cm3_8k.elf
ELF_NANO_CM4       := $(OUT_DIR)/asmie_nano_cm4.elf
BIN_NANO_HOST_SIM  := $(OUT_DIR)/asmie_nano_host_sim

ELF_NANO_CM0_QEMU  := $(OUT_DIR)/qemu/asmie_nano_cm0plus_qemu.elf
ELF_NANO_CM3_QEMU  := $(OUT_DIR)/qemu/asmie_nano_cm3_8k_qemu.elf
ELF_NANO_CM4_QEMU  := $(OUT_DIR)/qemu/asmie_nano_cm4_qemu.elf

NANO_SRC           := $(ROOT_DIR)/src/nano/asmie_nano.c
NANO_ASM_CM0       := $(ROOT_DIR)/src/kernels/arm_mcu/arm_cm0plus_nano.S
NANO_ASM_CM4       := $(ROOT_DIR)/src/kernels/arm_mcu/arm_cm4_nano.S
ASM_COMMON_INC     := -I$(ROOT_DIR)/src/kernels/common

COMMON_CPPFLAGS := -I$(ROOT_DIR)/include -I.
STRICT_WARN     := -std=c99 -Wall -Wextra -Werror -pedantic

# Bare-metal Cortex-M4 soft-float (matches root Makefile PROFILE=cortex-m4 ABI)
CM4_CPU_FLAGS := -mcpu=cortex-m4 -mthumb
CM4_CFLAGS    := $(STRICT_WARN) -Os $(CM4_CPU_FLAGS) -ffunction-sections -fdata-sections \
                 -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 $(MCU_OUT_FLAG)
CM4_ASFLAGS   := $(CM4_CPU_FLAGS) -DASMIE_FREESTANDING=1 -DASMIE_MCU=1
CM4_LIBGCC    := $(shell $(ARM_CC) $(CM4_CPU_FLAGS) -print-libgcc-file-name)
CM4_LDFLAGS   := $(CM4_CPU_FLAGS) -T cortex_m4.ld -nostdlib -Wl,--gc-sections \
                 -Wl,-z,noexecstack -Wl,--strip-debug -Wl,-Map=$(OUT_DIR)/asmie_cm4.map

# Bare-metal Cortex-M4F hard-float FPv4-SP (matches root Makefile PROFILE=cortex-m4f ABI)
CM4F_CPU_FLAGS := -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
CM4F_CFLAGS    := $(STRICT_WARN) -Os $(CM4F_CPU_FLAGS) -ffunction-sections -fdata-sections \
                  -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 $(MCU_OUT_FLAG)
CM4F_ASFLAGS   := $(CM4F_CPU_FLAGS) -DASMIE_FREESTANDING=1 -DASMIE_MCU=1
CM4F_LIBGCC    := $(shell $(ARM_CC) $(CM4F_CPU_FLAGS) -print-libgcc-file-name)
CM4F_LDFLAGS   := $(CM4F_CPU_FLAGS) -T cortex_m4.ld -nostdlib -Wl,--gc-sections \
                  -Wl,-z,noexecstack -Wl,--strip-debug -Wl,-Map=$(OUT_DIR)/asmie_cm4f.map

# Bare-metal Cortex-M3 (TI Stellaris LM3S811EVB: 64 KB Flash, 8 KB SRAM)
CM3_CPU_FLAGS := -mcpu=cortex-m3 -mthumb
CM3_ASFLAGS   := $(CM3_CPU_FLAGS) -DASMIE_FREESTANDING=1 -DASMIE_MCU=1

# Bare-metal Cortex-M0+ pure ARMv6-M Thumb-1 (matches root Makefile PROFILE=cortex-m0plus ABI)
CM0_CPU_FLAGS := -mcpu=cortex-m0plus -mthumb
CM0_CFLAGS    := $(STRICT_WARN) -Os $(CM0_CPU_FLAGS) -ffunction-sections -fdata-sections \
                 -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 $(MCU_OUT_FLAG)
CM0_ASFLAGS   := $(CM0_CPU_FLAGS) -DASMIE_FREESTANDING=1 -DASMIE_MCU=1
CM0_LIBGCC    := $(shell $(ARM_CC) $(CM0_CPU_FLAGS) -print-libgcc-file-name)
CM0_LDFLAGS   := $(CM0_CPU_FLAGS) -T cortex_m0plus.ld -nostdlib -Wl,--gc-sections \
                 -Wl,-z,noexecstack -Wl,--strip-debug -Wl,-Map=$(OUT_DIR)/asmie_cm0plus.map

# ASMIE-NANO bare-metal flags (-Os -flto, ZERO libgcc, ZERO float, TQ2 XIP)
NANO_BASE_CFLAGS := $(STRICT_WARN) -Os -flto -ffunction-sections -fdata-sections \
                    -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 \
                    -DASMIE_USE_ASM=1 -DASMIE_NANO_TQ2_ONLY=1
NANO_BASE_LD     := -Os -flto -nostdlib -Wl,--gc-sections -Wl,-z,noexecstack -Wl,--strip-debug

# Prevent GCC from optimizing memcpy/memset loops into recursive libcalls
SHIM_EXTRA_FLAGS := -fno-builtin -fno-tree-loop-distribute-patterns

# Linux host simulation (links exact freestanding ASMIE_FREESTANDING=1 / ASMIE_MCU=1 paths)
HOST_CFLAGS  := $(STRICT_WARN) -O2 -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 \
                -DASMIE_USE_ASM=0 -DASMIE_MCU_HOST_SIM=1

CM4_OBJS := $(OUT_DIR)/cm4/startup_cm4.o \
            $(OUT_DIR)/cm4/mcu_runtime_shims.o \
            $(OUT_DIR)/cm4/main_mcu.o

CM4F_OBJS := $(OUT_DIR)/cm4f/startup_cm4.o \
             $(OUT_DIR)/cm4f/mcu_runtime_shims.o \
             $(OUT_DIR)/cm4f/main_mcu.o

CM0_OBJS := $(OUT_DIR)/cm0/startup_cm0plus.o \
            $(OUT_DIR)/cm0/mcu_runtime_shims.o \
            $(OUT_DIR)/cm0/main_mcu.o

HOST_OBJS := $(OUT_DIR)/host/mcu_runtime_shims.o \
             $(OUT_DIR)/host/main_mcu.o

.PHONY: all cm4 cm4f cm0plus host-sim run-sim size bin verify-isa verify-qemu clean \
        build-lib-cm4 build-lib-cm4f build-lib-cm0 build-lib-portable \
        nano nano-cm0plus nano-cm3 nano-cm4 nano-host-sim run-nano-sim \
        nano-size nano-bin verify-nano-isa verify-nano-qemu

all: cm4 cm4f cm0plus host-sim

cm4: $(ELF_CM4)
cm4f: $(ELF_CM4F)
cm0plus: $(ELF_CM0)
host-sim: $(BIN_HOST_SIM)

nano: nano-cm0plus nano-cm3 nano-cm4 nano-host-sim nano-size

nano-cm0plus: $(ELF_NANO_CM0)
nano-cm3: $(ELF_NANO_CM3)
nano-cm4: $(ELF_NANO_CM4)
nano-host-sim: $(BIN_NANO_HOST_SIM)

# Automatically ensure upstream libasmie.a libraries are built & up-to-date
build-lib-cm4:
	@$(MAKE) -C $(ROOT_DIR) PROFILE=cortex-m4 lib

build-lib-cm4f:
	@$(MAKE) -C $(ROOT_DIR) PROFILE=cortex-m4f lib

build-lib-cm0:
	@$(MAKE) -C $(ROOT_DIR) PROFILE=cortex-m0plus lib

build-lib-portable:
	@$(MAKE) -C $(ROOT_DIR) PROFILE=portable lib

# ============================================================================
# Full-Float Micro-LLM Build Rules (< 24 KB .text, < 16 KB SRAM)
# ============================================================================

# ---- Cortex-M4 (soft-float) ----
$(OUT_DIR)/cm4/startup_cm4.o: startup_cm4.S
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM4_ASFLAGS) -c $< -o $@

$(OUT_DIR)/cm4/mcu_runtime_shims.o: mcu_runtime_shims.c mcu_hal.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4_CFLAGS) $(SHIM_EXTRA_FLAGS) -c $< -o $@

$(OUT_DIR)/cm4/main_mcu.o: main_mcu.c mcu_hal.h micro_llm_flash.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4_CFLAGS) -c $< -o $@

$(ELF_CM4): $(CM4_OBJS) build-lib-cm4 cortex_m4.ld
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM4_LDFLAGS) $(CM4_OBJS) -Wl,--start-group $(LIB_CM4) $(CM4_LIBGCC) -Wl,--end-group -o $@
	@echo "[LD]  $@"

# ---- Cortex-M4F (hard-float FPv4-SP + CPACR enable) ----
$(OUT_DIR)/cm4f/startup_cm4.o: startup_cm4.S
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM4F_ASFLAGS) -c $< -o $@

$(OUT_DIR)/cm4f/mcu_runtime_shims.o: mcu_runtime_shims.c mcu_hal.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4F_CFLAGS) $(SHIM_EXTRA_FLAGS) -c $< -o $@

$(OUT_DIR)/cm4f/main_mcu.o: main_mcu.c mcu_hal.h micro_llm_flash.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4F_CFLAGS) -c $< -o $@

$(ELF_CM4F): $(CM4F_OBJS) build-lib-cm4f cortex_m4.ld
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM4F_LDFLAGS) $(CM4F_OBJS) -Wl,--start-group $(LIB_CM4F) $(CM4F_LIBGCC) -Wl,--end-group -o $@
	@echo "[LD]  $@"

# ---- Cortex-M0+ (pure Thumb-1) ----
$(OUT_DIR)/cm0/startup_cm0plus.o: startup_cm0plus.S
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM0_ASFLAGS) -c $< -o $@

$(OUT_DIR)/cm0/mcu_runtime_shims.o: mcu_runtime_shims.c mcu_hal.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM0_CFLAGS) $(SHIM_EXTRA_FLAGS) -c $< -o $@

$(OUT_DIR)/cm0/main_mcu.o: main_mcu.c mcu_hal.h micro_llm_flash.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM0_CFLAGS) -c $< -o $@

$(ELF_CM0): $(CM0_OBJS) build-lib-cm0 cortex_m0plus.ld
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM0_LDFLAGS) $(CM0_OBJS) -Wl,--start-group $(LIB_CM0) $(CM0_LIBGCC) -Wl,--end-group -o $@
	@echo "[LD]  $@"

# ---- Full-Float Host Simulation ----
$(OUT_DIR)/host/mcu_runtime_shims.o: mcu_runtime_shims.c mcu_hal.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(COMMON_CPPFLAGS) $(HOST_CFLAGS) -c $< -o $@

$(OUT_DIR)/host/main_mcu.o: main_mcu.c mcu_hal.h micro_llm_flash.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(COMMON_CPPFLAGS) $(HOST_CFLAGS) -c $< -o $@

$(BIN_HOST_SIM): $(HOST_OBJS) build-lib-portable
	@mkdir -p $(dir $@)
	$(HOST_CC) $(HOST_OBJS) $(LIB_PORTABLE) -o $@
	@echo "[LD]  $@"

run-sim: $(BIN_HOST_SIM)
	@echo "=== Running ASMIE Zero-Malloc MCU Host Simulation ==="
	$(BIN_HOST_SIM)

# ============================================================================
# ASMIE-NANO Zero-Float Build Rules (< 3 KB .text, < 2 KB SRAM, ZERO libgcc!)
# ============================================================================

# ---- Nano Cortex-M0+ (pure ARMv6-M Thumb-1 TQ2 ASM) ----
$(OUT_DIR)/nano_cm0/startup_cm0plus.o: startup_cm0plus.S
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM0_ASFLAGS) -c $< -o $@

$(OUT_DIR)/nano_cm0/arm_cm0plus_nano.o: $(NANO_ASM_CM0)
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM0_ASFLAGS) $(ASM_COMMON_INC) -c $< -o $@

$(OUT_DIR)/nano_cm0/asmie_nano.o: $(NANO_SRC) $(ROOT_DIR)/include/asmie/asmie_nano.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM0_CPU_FLAGS) $(NANO_BASE_CFLAGS) $(MCU_OUT_FLAG) -c $< -o $@

$(OUT_DIR)/nano_cm0/mcu_runtime_shims.o: mcu_runtime_shims.c mcu_hal.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM0_CPU_FLAGS) $(NANO_BASE_CFLAGS) $(MCU_OUT_FLAG) $(SHIM_EXTRA_FLAGS) -c $< -o $@

$(OUT_DIR)/nano_cm0/nano_main.o: nano_main.c mcu_hal.h nano_model_flash.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM0_CPU_FLAGS) $(NANO_BASE_CFLAGS) $(MCU_OUT_FLAG) -c $< -o $@

$(ELF_NANO_CM0): $(OUT_DIR)/nano_cm0/startup_cm0plus.o $(OUT_DIR)/nano_cm0/arm_cm0plus_nano.o \
                 $(OUT_DIR)/nano_cm0/asmie_nano.o $(OUT_DIR)/nano_cm0/mcu_runtime_shims.o \
                 $(OUT_DIR)/nano_cm0/nano_main.o cortex_m0plus.ld
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM0_CPU_FLAGS) $(NANO_BASE_LD) -T cortex_m0plus.ld \
		-Wl,-Map=$(OUT_DIR)/asmie_nano_cm0plus.map $(filter %.o,$^) -o $@
	@echo "[LD]  $@"

# ---- Nano Cortex-M3 8 KB SRAM (Stellaris LM3S811EVB, Thumb-1 TQ2 ASM) ----
$(OUT_DIR)/nano_cm3/startup_cm4.o: startup_cm4.S
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM3_ASFLAGS) -c $< -o $@

$(OUT_DIR)/nano_cm3/arm_cm0plus_nano.o: $(NANO_ASM_CM0)
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM3_ASFLAGS) $(ASM_COMMON_INC) -c $< -o $@

$(OUT_DIR)/nano_cm3/asmie_nano.o: $(NANO_SRC) $(ROOT_DIR)/include/asmie/asmie_nano.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM3_CPU_FLAGS) $(NANO_BASE_CFLAGS) $(MCU_OUT_FLAG) -c $< -o $@

$(OUT_DIR)/nano_cm3/mcu_runtime_shims.o: mcu_runtime_shims.c mcu_hal.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM3_CPU_FLAGS) $(NANO_BASE_CFLAGS) $(MCU_OUT_FLAG) $(SHIM_EXTRA_FLAGS) -c $< -o $@

$(OUT_DIR)/nano_cm3/nano_main.o: nano_main.c mcu_hal.h nano_model_flash.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM3_CPU_FLAGS) $(NANO_BASE_CFLAGS) $(MCU_OUT_FLAG) -c $< -o $@

$(ELF_NANO_CM3): $(OUT_DIR)/nano_cm3/startup_cm4.o $(OUT_DIR)/nano_cm3/arm_cm0plus_nano.o \
                 $(OUT_DIR)/nano_cm3/asmie_nano.o $(OUT_DIR)/nano_cm3/mcu_runtime_shims.o \
                 $(OUT_DIR)/nano_cm3/nano_main.o linker_lm3s811_8k.ld
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM3_CPU_FLAGS) $(NANO_BASE_LD) -T linker_lm3s811_8k.ld \
		-Wl,-Map=$(OUT_DIR)/asmie_nano_cm3_8k.map $(filter %.o,$^) -o $@
	@echo "[LD]  $@"

# ---- Nano Cortex-M4 (Thumb-2 IT TQ2 + sxtb16/smlad DSP ASM) ----
$(OUT_DIR)/nano_cm4/startup_cm4.o: startup_cm4.S
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM4_ASFLAGS) -c $< -o $@

$(OUT_DIR)/nano_cm4/arm_cm4_nano.o: $(NANO_ASM_CM4)
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM4_ASFLAGS) $(ASM_COMMON_INC) -c $< -o $@

$(OUT_DIR)/nano_cm4/asmie_nano.o: $(NANO_SRC) $(ROOT_DIR)/include/asmie/asmie_nano.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4_CPU_FLAGS) $(NANO_BASE_CFLAGS) $(MCU_OUT_FLAG) -c $< -o $@

$(OUT_DIR)/nano_cm4/mcu_runtime_shims.o: mcu_runtime_shims.c mcu_hal.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4_CPU_FLAGS) $(NANO_BASE_CFLAGS) $(MCU_OUT_FLAG) $(SHIM_EXTRA_FLAGS) -c $< -o $@

$(OUT_DIR)/nano_cm4/nano_main.o: nano_main.c mcu_hal.h nano_model_flash.h
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4_CPU_FLAGS) $(NANO_BASE_CFLAGS) $(MCU_OUT_FLAG) -c $< -o $@

$(ELF_NANO_CM4): $(OUT_DIR)/nano_cm4/startup_cm4.o $(OUT_DIR)/nano_cm4/arm_cm4_nano.o \
                 $(OUT_DIR)/nano_cm4/asmie_nano.o $(OUT_DIR)/nano_cm4/mcu_runtime_shims.o \
                 $(OUT_DIR)/nano_cm4/nano_main.o cortex_m4.ld
	@mkdir -p $(dir $@)
	$(ARM_CC) $(CM4_CPU_FLAGS) $(NANO_BASE_LD) -T cortex_m4.ld \
		-Wl,-Map=$(OUT_DIR)/asmie_nano_cm4.map $(filter %.o,$^) -o $@
	@echo "[LD]  $@"

# ---- Nano Host Simulation (100% standalone, supports BOTH TQ2 & Q4) ----
$(OUT_DIR)/nano_host/asmie_nano.o: $(NANO_SRC) $(ROOT_DIR)/include/asmie/asmie_nano.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(COMMON_CPPFLAGS) $(HOST_CFLAGS) -c $< -o $@

$(OUT_DIR)/nano_host/mcu_runtime_shims.o: mcu_runtime_shims.c mcu_hal.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(COMMON_CPPFLAGS) $(HOST_CFLAGS) -c $< -o $@

$(OUT_DIR)/nano_host/nano_main.o: nano_main.c mcu_hal.h nano_model_flash.h
	@mkdir -p $(dir $@)
	$(HOST_CC) $(COMMON_CPPFLAGS) $(HOST_CFLAGS) -c $< -o $@

$(BIN_NANO_HOST_SIM): $(OUT_DIR)/nano_host/asmie_nano.o \
                      $(OUT_DIR)/nano_host/mcu_runtime_shims.o \
                      $(OUT_DIR)/nano_host/nano_main.o
	@mkdir -p $(dir $@)
	$(HOST_CC) $^ -o $@
	@echo "[LD]  $@"

run-nano-sim: $(BIN_NANO_HOST_SIM)
	@echo "=== Running ASMIE-NANO Zero-Float Host Simulation ==="
	$(BIN_NANO_HOST_SIM)

# ============================================================================
# Full-Float Size, Image Export & Verification
# ============================================================================

size: $(ELF_CM4) $(ELF_CM4F) $(ELF_CM0)
	@echo "========================================================================"
	@echo " ASMIE Bare-Metal MCU Footprint Summary (Berkeley format)"
	@echo "========================================================================"
	$(ARM_SIZE) $(ELF_CM4) $(ELF_CM4F) $(ELF_CM0)
	@echo ""
	@echo "========================================================================"
	@echo " Cortex-M4 Section Breakdown (Engine .text vs XIP Model .rodata)"
	@echo "========================================================================"
	$(ARM_SIZE) -A $(ELF_CM4)
	@echo ""
	@echo " Top 15 largest symbols in asmie_cm4.elf (bytes):"
	@$(ARM_NM) --size-sort --reverse-sort --radix=d $(ELF_CM4) | head -n 15
	@echo ""
	@echo "========================================================================"
	@echo " Cortex-M4F Hard-Float Section Breakdown (FPv4-SP + DSP)"
	@echo "========================================================================"
	$(ARM_SIZE) -A $(ELF_CM4F)
	@echo ""
	@echo "========================================================================"
	@echo " Cortex-M0+ Section Breakdown (Pure ARMv6-M Thumb-1)"
	@echo "========================================================================"
	$(ARM_SIZE) -A $(ELF_CM0)
	@echo ""
	@echo " Top 15 largest symbols in asmie_cm0plus.elf (bytes):"
	@$(ARM_NM) --size-sort --reverse-sort --radix=d $(ELF_CM0) | head -n 15
	@echo ""
	@echo "========================================================================"
	@echo " Footprint Budget Assertions (Engine .text < 24 KB, SRAM < 16 KB)"
	@echo "========================================================================"
	@for elf in $(ELF_CM4) $(ELF_CM4F) $(ELF_CM0); do \
		TEXT_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".text" {print $$2}'); \
		MODEL_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".rodata.asmie_model" {print $$2}'); \
		RODATA_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".rodata" {print $$2}'); \
		DATA_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".data" {print $$2}'); \
		BSS_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".bss" {print $$2}'); \
		SRAM_B=$$((DATA_B + BSS_B)); \
		STATUS="PASS"; \
		if [ "$$TEXT_B" -ge 24576 ] || [ "$$SRAM_B" -ge 16384 ]; then STATUS="OVER"; fi; \
		printf "  [%-4s] %-22s | .text=%5d B (<24KB) | .rodata=%4d B | XIP_model=%5d B | SRAM=%5d B (<16KB)\n" \
			"$$STATUS" "$$(basename $$elf)" "$$TEXT_B" "$$RODATA_B" "$$MODEL_B" "$$SRAM_B"; \
		if [ "$$STATUS" != "PASS" ]; then exit 1; fi; \
	done

bin: $(ELF_CM4) $(ELF_CM4F) $(ELF_CM0)
	$(ARM_OBJCOPY) -O binary $(ELF_CM4)  $(OUT_DIR)/asmie_cm4.bin
	$(ARM_OBJCOPY) -O ihex   $(ELF_CM4)  $(OUT_DIR)/asmie_cm4.hex
	$(ARM_OBJCOPY) -O binary $(ELF_CM4F) $(OUT_DIR)/asmie_cm4f.bin
	$(ARM_OBJCOPY) -O ihex   $(ELF_CM4F) $(OUT_DIR)/asmie_cm4f.hex
	$(ARM_OBJCOPY) -O binary $(ELF_CM0)  $(OUT_DIR)/asmie_cm0plus.bin
	$(ARM_OBJCOPY) -O ihex   $(ELF_CM0)  $(OUT_DIR)/asmie_cm0plus.hex
	@ls -lh $(OUT_DIR)/*.bin $(OUT_DIR)/*.hex

verify-isa: $(ELF_CM4) $(ELF_CM4F) $(ELF_CM0)
	@echo "=== Verifying ARM Architecture Attributes, Linker Symbols & Zero Heap/Libc ==="
	@for elf in $(ELF_CM4) $(ELF_CM4F) $(ELF_CM0); do \
		echo "--- $$elf ---"; \
		$(ARM_READELF) -A $$elf | grep -E "Tag_CPU_name|Tag_CPU_arch|Tag_THUMB_ISA_use|Tag_FP_arch|Tag_ABI_VFP_args"; \
		$(ARM_NM) $$elf | grep -E " (Reset_Handler|__flash_end|__sram_used)$$"; \
		if $(ARM_NM) $$elf | grep -qE " (malloc|calloc|realloc|free|printf|fprintf|fopen)$$"; then \
			echo "ERROR: Forbidden heap/libc symbol linked into $$elf!"; exit 1; \
		fi; \
		echo "  [PASS] Zero malloc/free/printf/libc symbols in $$elf"; \
	done

# ============================================================================
# ASMIE-NANO Strict < 3 KB .text & < 2 KB SRAM Gate + ISA & Image Verification
# ============================================================================

nano-size: $(ELF_NANO_CM0) $(ELF_NANO_CM3) $(ELF_NANO_CM4)
	@echo "========================================================================"
	@echo " ASMIE-NANO Bare-Metal Footprint Summary (Berkeley format)"
	@echo "========================================================================"
	$(ARM_SIZE) $(ELF_NANO_CM0) $(ELF_NANO_CM3) $(ELF_NANO_CM4)
	@echo ""
	@echo "========================================================================"
	@echo " ASMIE-NANO Strict Budget Gate (Engine .text < 3,072 B, SRAM < 2,048 B)"
	@echo "========================================================================"
	@for elf in $(ELF_NANO_CM0) $(ELF_NANO_CM3) $(ELF_NANO_CM4); do \
		TEXT_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".text" {print $$2}'); \
		MODEL_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".rodata.asmie_model" {print $$2}'); \
		RODATA_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".rodata" {print $$2}'); \
		DATA_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".data" {print $$2}'); \
		BSS_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".bss" {print $$2}'); \
		SRAM_B=$$((DATA_B + BSS_B)); \
		STATUS="PASS"; \
		if [ "$$TEXT_B" -ge 3072 ] || [ "$$SRAM_B" -ge 2048 ]; then STATUS="OVER"; fi; \
		printf "  [%-4s] %-24s | .text=%4d B (<3KB) | .rodata=%3d B | XIP_model=%4d B | SRAM=%4d B (<2KB)\n" \
			"$$STATUS" "$$(basename $$elf)" "$$TEXT_B" "$$RODATA_B" "$$MODEL_B" "$$SRAM_B"; \
		if [ "$$STATUS" != "PASS" ]; then exit 1; fi; \
	done

nano-bin: $(ELF_NANO_CM0) $(ELF_NANO_CM3) $(ELF_NANO_CM4)
	$(ARM_OBJCOPY) -O binary $(ELF_NANO_CM0) $(OUT_DIR)/asmie_nano_cm0plus.bin
	$(ARM_OBJCOPY) -O ihex   $(ELF_NANO_CM0) $(OUT_DIR)/asmie_nano_cm0plus.hex
	$(ARM_OBJCOPY) -O binary $(ELF_NANO_CM3) $(OUT_DIR)/asmie_nano_cm3_8k.bin
	$(ARM_OBJCOPY) -O ihex   $(ELF_NANO_CM3) $(OUT_DIR)/asmie_nano_cm3_8k.hex
	$(ARM_OBJCOPY) -O binary $(ELF_NANO_CM4) $(OUT_DIR)/asmie_nano_cm4.bin
	$(ARM_OBJCOPY) -O ihex   $(ELF_NANO_CM4) $(OUT_DIR)/asmie_nano_cm4.hex
	@ls -lh $(OUT_DIR)/asmie_nano_*.bin $(OUT_DIR)/asmie_nano_*.hex

verify-nano-isa: $(ELF_NANO_CM0) $(ELF_NANO_CM3) $(ELF_NANO_CM4)
	@echo "=== Verifying ASMIE-NANO ARM Tags, ASM Kernels, Zero Float/Libgcc/Libc ==="
	@for elf in $(ELF_NANO_CM0) $(ELF_NANO_CM3) $(ELF_NANO_CM4); do \
		echo "--- $$elf ---"; \
		$(ARM_READELF) -A $$elf | grep -E "Tag_CPU_name|Tag_CPU_arch|Tag_THUMB_ISA_use"; \
		$(ARM_NM) $$elf | grep -E " (Reset_Handler|__flash_end|__sram_used|asmie_nano_(gemv_tq2|dot_i8|isqrt32)_cm(0plus|4))$$"; \
		$(ARM_NM) $$elf | grep -qE " asmie_nano_gemv_tq2_cm(0plus|4)$$" || { echo "ERROR: Missing TQ2 ASM kernel in $$elf!"; exit 1; }; \
		$(ARM_NM) $$elf | grep -qE " asmie_nano_dot_i8_cm(0plus|4)$$" || { echo "ERROR: Missing dot_i8 ASM kernel in $$elf!"; exit 1; }; \
		if $(ARM_NM) $$elf | grep -qE " (malloc|calloc|realloc|free|printf|fprintf|fopen|__aeabi_f|__aeabi_d|__aeabi_uidiv|__aeabi_idiv)$$"; then \
			echo "ERROR: Forbidden float/libgcc/heap/libc symbol linked into $$elf!"; exit 1; \
		fi; \
		echo "  [PASS] Zero float/libgcc/malloc/libc symbols & ASM kernels present in $$elf"; \
	done

# ============================================================================
# Live Bare-Metal QEMU Execution Verification (Full-Float + ASMIE-NANO)
# ============================================================================

$(OUT_DIR)/qemu/mps2.ld: cortex_m4.ld
	@mkdir -p $(dir $@)
	sed 's/ORIGIN = 0x08000000/ORIGIN = 0x00000000/' $< > $@

$(OUT_DIR)/qemu/microbit.ld: cortex_m0plus.ld
	@mkdir -p $(dir $@)
	sed -e 's/ORIGIN = 0x08000000/ORIGIN = 0x00000000/' \
	    -e 's/LENGTH = 32K/LENGTH = 16K/' \
	    -e 's/_Min_Stack_Size = 0x800/_Min_Stack_Size = 0x400/' $< > $@

# Full-float QEMU images
$(ELF_CM4_QEMU): $(OUT_DIR)/cm4/startup_cm4.o mcu_runtime_shims.c main_mcu.c mcu_hal.h micro_llm_flash.h $(OUT_DIR)/qemu/mps2.ld build-lib-cm4
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(STRICT_WARN) -Os $(CM4_CPU_FLAGS) -ffunction-sections -fdata-sections -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 -DASMIE_MCU_OUT_SEMIHOST=1 $(SHIM_EXTRA_FLAGS) -c mcu_runtime_shims.c -o $(OUT_DIR)/qemu/shims_cm4.o
	$(ARM_CC) $(COMMON_CPPFLAGS) $(STRICT_WARN) -Os $(CM4_CPU_FLAGS) -ffunction-sections -fdata-sections -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 -DASMIE_MCU_OUT_SEMIHOST=1 -c main_mcu.c -o $(OUT_DIR)/qemu/main_cm4.o
	$(ARM_CC) $(CM4_CPU_FLAGS) -T $(OUT_DIR)/qemu/mps2.ld -nostdlib -Wl,--gc-sections -Wl,-z,noexecstack -Wl,--strip-debug $(OUT_DIR)/cm4/startup_cm4.o $(OUT_DIR)/qemu/shims_cm4.o $(OUT_DIR)/qemu/main_cm4.o -Wl,--start-group $(LIB_CM4) $(CM4_LIBGCC) -Wl,--end-group -o $@

$(ELF_CM4F_QEMU): $(OUT_DIR)/cm4f/startup_cm4.o mcu_runtime_shims.c main_mcu.c mcu_hal.h micro_llm_flash.h $(OUT_DIR)/qemu/mps2.ld build-lib-cm4f
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(STRICT_WARN) -Os $(CM4F_CPU_FLAGS) -ffunction-sections -fdata-sections -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 -DASMIE_MCU_OUT_SEMIHOST=1 $(SHIM_EXTRA_FLAGS) -c mcu_runtime_shims.c -o $(OUT_DIR)/qemu/shims_cm4f.o
	$(ARM_CC) $(COMMON_CPPFLAGS) $(STRICT_WARN) -Os $(CM4F_CPU_FLAGS) -ffunction-sections -fdata-sections -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 -DASMIE_MCU_OUT_SEMIHOST=1 -c main_mcu.c -o $(OUT_DIR)/qemu/main_cm4f.o
	$(ARM_CC) $(CM4F_CPU_FLAGS) -T $(OUT_DIR)/qemu/mps2.ld -nostdlib -Wl,--gc-sections -Wl,-z,noexecstack -Wl,--strip-debug $(OUT_DIR)/cm4f/startup_cm4.o $(OUT_DIR)/qemu/shims_cm4f.o $(OUT_DIR)/qemu/main_cm4f.o -Wl,--start-group $(LIB_CM4F) $(CM4F_LIBGCC) -Wl,--end-group -o $@

$(ELF_CM0_QEMU): $(OUT_DIR)/cm0/startup_cm0plus.o mcu_runtime_shims.c main_mcu.c mcu_hal.h micro_llm_flash.h $(OUT_DIR)/qemu/microbit.ld build-lib-cm0
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(STRICT_WARN) -Os $(CM0_CPU_FLAGS) -ffunction-sections -fdata-sections -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 -DASMIE_MCU_OUT_SEMIHOST=1 $(SHIM_EXTRA_FLAGS) -c mcu_runtime_shims.c -o $(OUT_DIR)/qemu/shims_cm0.o
	$(ARM_CC) $(COMMON_CPPFLAGS) $(STRICT_WARN) -Os $(CM0_CPU_FLAGS) -ffunction-sections -fdata-sections -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 -DASMIE_MCU_OUT_SEMIHOST=1 -c main_mcu.c -o $(OUT_DIR)/qemu/main_cm0.o
	$(ARM_CC) $(CM0_CPU_FLAGS) -T $(OUT_DIR)/qemu/microbit.ld -nostdlib -Wl,--gc-sections -Wl,-z,noexecstack -Wl,--strip-debug $(OUT_DIR)/cm0/startup_cm0plus.o $(OUT_DIR)/qemu/shims_cm0.o $(OUT_DIR)/qemu/main_cm0.o -Wl,--start-group $(LIB_CM0) $(CM0_LIBGCC) -Wl,--end-group -o $@

verify-qemu: $(ELF_CM4_QEMU) $(ELF_CM4F_QEMU) $(ELF_CM0_QEMU)
	@set -e; \
	echo "========================================================================"; \
	echo " Live Bare-Metal QEMU Verification (CM4, CM4F on mps2-an386; CM0+ on 16KB microbit)"; \
	echo "========================================================================"; \
	for spec in \
		"Cortex-M4|mps2-an386|$(ELF_CM4_QEMU)|arm-cortex-m4" \
		"Cortex-M4F|mps2-an386|$(ELF_CM4F_QEMU)|arm-cortex-m4" \
		"Cortex-M0+ (16KB microbit)|microbit|$(ELF_CM0_QEMU)|arm-cortex-m0plus-thumb1"; do \
		LABEL=$$(echo "$$spec" | cut -d'|' -f1); \
		MACH=$$(echo "$$spec"  | cut -d'|' -f2); \
		ELF=$$(echo "$$spec"   | cut -d'|' -f3); \
		ISA=$$(echo "$$spec"   | cut -d'|' -f4); \
		LOG="$(OUT_DIR)/qemu/$$(basename $$ELF).log"; \
		echo "--- Running $$LABEL on qemu-system-arm -M $$MACH ---"; \
		timeout 15 $(QEMU_ARM) -M "$$MACH" -nographic -monitor none \
			-semihosting-config enable=on,target=native \
			-kernel "$$ELF" </dev/null >"$$LOG" 2>&1; \
		cat "$$LOG"; \
		grep -q "$$ISA" "$$LOG" || { echo "FAIL: Missing ISA '$$ISA' in $$LABEL"; exit 1; }; \
		grep -q "hash=0x055A04D5" "$$LOG" || { echo "FAIL: Token hash mismatch in $$LABEL"; exit 1; }; \
		grep -q "\[DONE\] ASMIE MCU OK" "$$LOG" || { echo "FAIL: Missing [DONE] in $$LABEL"; exit 1; }; \
		echo "  [PASS] $$LABEL live QEMU bit-exact (hash=0x055A04D5, [DONE] ASMIE MCU OK)"; \
	done

# ASMIE-NANO QEMU images (calibrated -icount shift=0 instruction cycle ratios)
$(ELF_NANO_CM0_QEMU): $(OUT_DIR)/nano_cm0/startup_cm0plus.o $(OUT_DIR)/nano_cm0/arm_cm0plus_nano.o \
                      $(NANO_SRC) mcu_runtime_shims.c nano_main.c mcu_hal.h nano_model_flash.h \
                      $(OUT_DIR)/qemu/microbit.ld
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM0_CPU_FLAGS) $(NANO_BASE_CFLAGS) -DASMIE_MCU_OUT_SEMIHOST=1 -c $(NANO_SRC) -o $(OUT_DIR)/qemu/nano_eng_cm0.o
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM0_CPU_FLAGS) $(NANO_BASE_CFLAGS) -DASMIE_MCU_OUT_SEMIHOST=1 $(SHIM_EXTRA_FLAGS) -c mcu_runtime_shims.c -o $(OUT_DIR)/qemu/nano_shim_cm0.o
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM0_CPU_FLAGS) $(NANO_BASE_CFLAGS) -DASMIE_MCU_OUT_SEMIHOST=1 -DASMIE_MCU_CYCLE_NUM=125U -DASMIE_MCU_CYCLE_DEN_SHIFT=5U -c nano_main.c -o $(OUT_DIR)/qemu/nano_main_cm0.o
	$(ARM_CC) $(CM0_CPU_FLAGS) $(NANO_BASE_LD) -T $(OUT_DIR)/qemu/microbit.ld $(OUT_DIR)/nano_cm0/startup_cm0plus.o $(OUT_DIR)/nano_cm0/arm_cm0plus_nano.o $(OUT_DIR)/qemu/nano_eng_cm0.o $(OUT_DIR)/qemu/nano_shim_cm0.o $(OUT_DIR)/qemu/nano_main_cm0.o -o $@

$(ELF_NANO_CM3_QEMU): $(OUT_DIR)/nano_cm3/startup_cm4.o $(OUT_DIR)/nano_cm3/arm_cm0plus_nano.o \
                      $(NANO_SRC) mcu_runtime_shims.c nano_main.c mcu_hal.h nano_model_flash.h \
                      linker_lm3s811_8k.ld
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM3_CPU_FLAGS) $(NANO_BASE_CFLAGS) -DASMIE_MCU_OUT_SEMIHOST=1 -c $(NANO_SRC) -o $(OUT_DIR)/qemu/nano_eng_cm3.o
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM3_CPU_FLAGS) $(NANO_BASE_CFLAGS) -DASMIE_MCU_OUT_SEMIHOST=1 $(SHIM_EXTRA_FLAGS) -c mcu_runtime_shims.c -o $(OUT_DIR)/qemu/nano_shim_cm3.o
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM3_CPU_FLAGS) $(NANO_BASE_CFLAGS) -DASMIE_MCU_OUT_SEMIHOST=1 -DASMIE_MCU_CYCLE_NUM=5U -DASMIE_MCU_CYCLE_DEN_SHIFT=0U -c nano_main.c -o $(OUT_DIR)/qemu/nano_main_cm3.o
	$(ARM_CC) $(CM3_CPU_FLAGS) $(NANO_BASE_LD) -T linker_lm3s811_8k.ld $(OUT_DIR)/nano_cm3/startup_cm4.o $(OUT_DIR)/nano_cm3/arm_cm0plus_nano.o $(OUT_DIR)/qemu/nano_eng_cm3.o $(OUT_DIR)/qemu/nano_shim_cm3.o $(OUT_DIR)/qemu/nano_main_cm3.o -o $@

$(ELF_NANO_CM4_QEMU): $(OUT_DIR)/nano_cm4/startup_cm4.o $(OUT_DIR)/nano_cm4/arm_cm4_nano.o \
                      $(NANO_SRC) mcu_runtime_shims.c nano_main.c mcu_hal.h nano_model_flash.h \
                      $(OUT_DIR)/qemu/mps2.ld
	@mkdir -p $(dir $@)
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4_CPU_FLAGS) $(NANO_BASE_CFLAGS) -DASMIE_MCU_OUT_SEMIHOST=1 -c $(NANO_SRC) -o $(OUT_DIR)/qemu/nano_eng_cm4.o
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4_CPU_FLAGS) $(NANO_BASE_CFLAGS) -DASMIE_MCU_OUT_SEMIHOST=1 $(SHIM_EXTRA_FLAGS) -c mcu_runtime_shims.c -o $(OUT_DIR)/qemu/nano_shim_cm4.o
	$(ARM_CC) $(COMMON_CPPFLAGS) $(CM4_CPU_FLAGS) $(NANO_BASE_CFLAGS) -DASMIE_MCU_OUT_SEMIHOST=1 -DASMIE_MCU_CYCLE_NUM=5U -DASMIE_MCU_CYCLE_DEN_SHIFT=1U -c nano_main.c -o $(OUT_DIR)/qemu/nano_main_cm4.o
	$(ARM_CC) $(CM4_CPU_FLAGS) $(NANO_BASE_LD) -T $(OUT_DIR)/qemu/mps2.ld $(OUT_DIR)/nano_cm4/startup_cm4.o $(OUT_DIR)/nano_cm4/arm_cm4_nano.o $(OUT_DIR)/qemu/nano_eng_cm4.o $(OUT_DIR)/qemu/nano_shim_cm4.o $(OUT_DIR)/qemu/nano_main_cm4.o -o $@

verify-nano-qemu: $(ELF_NANO_CM0_QEMU) $(ELF_NANO_CM3_QEMU) $(ELF_NANO_CM4_QEMU) $(BIN_NANO_HOST_SIM)
	@set -e; \
	echo "========================================================================"; \
	echo " Live ASMIE-NANO QEMU Verification (microbit, 8KB lm3s811evb, mps2-an386)"; \
	echo "========================================================================"; \
	HOST_OUT=$$($(BIN_NANO_HOST_SIM)); \
	echo "--- Host Oracle (x86_64 C99 int8) ---"; \
	echo "$$HOST_OUT"; \
	EXP_HASH=$$(echo "$$HOST_OUT" | tr -d '\r' | sed -n 's/.*hash=\(0x[0-9A-F]*\).*/\1/p'); \
	if [ -z "$$EXP_HASH" ]; then echo "FAIL: Could not extract host hash"; exit 1; fi; \
	for spec in \
		"Nano Cortex-M0+ (16KB microbit)|microbit|$(ELF_NANO_CM0_QEMU)|nano-cm0plus-thumb1-tq2" \
		"Nano Cortex-M3 (8KB lm3s811evb)|lm3s811evb|$(ELF_NANO_CM3_QEMU)|nano-cm3-thumb1-tq2" \
		"Nano Cortex-M4 DSP (mps2-an386)|mps2-an386|$(ELF_NANO_CM4_QEMU)|nano-cm4-dsp-tq2"; do \
		LABEL=$$(echo "$$spec" | cut -d'|' -f1); \
		MACH=$$(echo "$$spec"  | cut -d'|' -f2); \
		ELF=$$(echo "$$spec"   | cut -d'|' -f3); \
		ISA=$$(echo "$$spec"   | cut -d'|' -f4); \
		LOG="$(OUT_DIR)/qemu/$$(basename $$ELF).log"; \
		echo "--- Running $$LABEL on qemu-system-arm -M $$MACH -icount shift=0 ---"; \
		timeout 20 $(QEMU_ARM) -M "$$MACH" -icount shift=0 -nographic -monitor none \
			-semihosting-config enable=on,target=native \
			-kernel "$$ELF" </dev/null >"$$LOG" 2>&1; \
		cat "$$LOG"; \
		grep -q "$$ISA" "$$LOG" || { echo "FAIL: Missing ISA '$$ISA' in $$LABEL"; exit 1; }; \
		grep -q "hash=$$EXP_HASH" "$$LOG" || { echo "FAIL: Logit/token hash mismatch vs $$EXP_HASH in $$LABEL"; exit 1; }; \
		grep -qE "cyc=[1-9][0-9]*" "$$LOG" || { echo "FAIL: Zero cycle count in $$LABEL"; exit 1; }; \
		grep -q "\[DONE\] ASMIE NANO OK" "$$LOG" || { echo "FAIL: Missing [DONE] in $$LABEL"; exit 1; }; \
		echo "  [PASS] $$LABEL bit-exact vs host (hash=$$EXP_HASH, [DONE] ASMIE NANO OK)"; \
	done

clean:
	rm -rf $(OUT_DIR)
