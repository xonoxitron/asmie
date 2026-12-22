# ASMIE - Assembly Inference Engine
# Bare-Metal ARM Cortex-M4 / Cortex-M0+ Firmware & Host-Sim Makefile
#
# Targets:
#   make -C mcu                Build Cortex-M4 ELF, Cortex-M0+ ELF, and Host Sim
#   make -C mcu cm4            Build ../build/mcu/asmie_cm4.elf (Cortex-M4 Thumb-2+DSP)
#   make -C mcu cm0plus        Build ../build/mcu/asmie_cm0plus.elf (Cortex-M0+ Thumb-1)
#   make -C mcu host-sim       Build ../build/mcu/asmie_mcu_host_sim (live host verify)
#   make -C mcu run-sim        Build & execute asmie_mcu_host_sim
#   make -C mcu size           Print Flash (.text vs .rodata.asmie_model) & SRAM tables
#   make -C mcu clean          Remove ../build/mcu artifacts

ROOT_DIR  := ..
OUT_DIR   := $(ROOT_DIR)/build/mcu

ARM_CC      ?= arm-none-eabi-gcc
ARM_OBJCOPY ?= arm-none-eabi-objcopy
ARM_OBJDUMP ?= arm-none-eabi-objdump
ARM_READELF ?= arm-none-eabi-readelf
ARM_SIZE    ?= arm-none-eabi-size
ARM_NM      ?= arm-none-eabi-nm
HOST_CC     ?= gcc

# Optional output driver override for bare-metal UART/ITM/Semihosting:
#   MCU_OUT_FLAG=-DASMIE_MCU_OUT_UART_STM32=1 (default)
#   MCU_OUT_FLAG=-DASMIE_MCU_OUT_UART_CMSDK=1
#   MCU_OUT_FLAG=-DASMIE_MCU_OUT_ITM=1
#   MCU_OUT_FLAG=-DASMIE_MCU_OUT_SEMIHOST=1
MCU_OUT_FLAG ?= -DASMIE_MCU_OUT_UART_STM32=1

LIB_CM4      := $(ROOT_DIR)/build/cortex-m4/libasmie.a
LIB_CM0      := $(ROOT_DIR)/build/cortex-m0plus/libasmie.a
LIB_PORTABLE := $(ROOT_DIR)/build/portable/libasmie.a

ELF_CM4      := $(OUT_DIR)/asmie_cm4.elf
ELF_CM0      := $(OUT_DIR)/asmie_cm0plus.elf
BIN_HOST_SIM := $(OUT_DIR)/asmie_mcu_host_sim

COMMON_CPPFLAGS := -I$(ROOT_DIR)/include -I.
STRICT_WARN     := -std=c99 -Wall -Wextra -Werror -pedantic

# Bare-metal Cortex-M4 (matches root Makefile PROFILE=cortex-m4 ABI)
CM4_CPU_FLAGS := -mcpu=cortex-m4 -mthumb
CM4_CFLAGS    := $(STRICT_WARN) -Os $(CM4_CPU_FLAGS) -ffunction-sections -fdata-sections \
                 -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 $(MCU_OUT_FLAG)
CM4_ASFLAGS   := $(CM4_CPU_FLAGS) -DASMIE_FREESTANDING=1 -DASMIE_MCU=1
CM4_LIBGCC    := $(shell $(ARM_CC) $(CM4_CPU_FLAGS) -print-libgcc-file-name)
CM4_LDFLAGS   := $(CM4_CPU_FLAGS) -T cortex_m4.ld -nostdlib -Wl,--gc-sections \
                 -Wl,-z,noexecstack -Wl,--strip-debug -Wl,-Map=$(OUT_DIR)/asmie_cm4.map

# Bare-metal Cortex-M0+ (matches root Makefile PROFILE=cortex-m0plus ABI)
CM0_CPU_FLAGS := -mcpu=cortex-m0plus -mthumb
CM0_CFLAGS    := $(STRICT_WARN) -Os $(CM0_CPU_FLAGS) -ffunction-sections -fdata-sections \
                 -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1 $(MCU_OUT_FLAG)
CM0_ASFLAGS   := $(CM0_CPU_FLAGS) -DASMIE_FREESTANDING=1 -DASMIE_MCU=1
CM0_LIBGCC    := $(shell $(ARM_CC) $(CM0_CPU_FLAGS) -print-libgcc-file-name)
CM0_LDFLAGS   := $(CM0_CPU_FLAGS) -T cortex_m0plus.ld -nostdlib -Wl,--gc-sections \
                 -Wl,-z,noexecstack -Wl,--strip-debug -Wl,-Map=$(OUT_DIR)/asmie_cm0plus.map

# Prevent GCC from optimizing memcpy/memset loops into recursive libcalls
SHIM_EXTRA_FLAGS := -fno-builtin -fno-tree-loop-distribute-patterns

# Linux host simulation (links exact freestanding ASMIE_FREESTANDING=1 / ASMIE_MCU=1 library)
HOST_CFLAGS  := $(STRICT_WARN) -O2 -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 \
                -DASMIE_USE_ASM=0 -DASMIE_MCU_HOST_SIM=1

CM4_OBJS := $(OUT_DIR)/cm4/startup_cm4.o \
            $(OUT_DIR)/cm4/mcu_runtime_shims.o \
            $(OUT_DIR)/cm4/main_mcu.o

CM0_OBJS := $(OUT_DIR)/cm0/startup_cm0plus.o \
            $(OUT_DIR)/cm0/mcu_runtime_shims.o \
            $(OUT_DIR)/cm0/main_mcu.o

HOST_OBJS := $(OUT_DIR)/host/mcu_runtime_shims.o \
             $(OUT_DIR)/host/main_mcu.o

.PHONY: all cm4 cm0plus host-sim run-sim size bin verify-isa clean \
        build-lib-cm4 build-lib-cm0 build-lib-portable

all: cm4 cm0plus host-sim

cm4: $(ELF_CM4)
cm0plus: $(ELF_CM0)
host-sim: $(BIN_HOST_SIM)

# Automatically ensure upstream libasmie.a libraries are built & up-to-date
build-lib-cm4:
	@$(MAKE) -C $(ROOT_DIR) PROFILE=cortex-m4 lib

build-lib-cm0:
	@$(MAKE) -C $(ROOT_DIR) PROFILE=cortex-m0plus lib

build-lib-portable:
	@$(MAKE) -C $(ROOT_DIR) PROFILE=portable lib

# ---- Cortex-M4 build rules ----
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

# ---- Cortex-M0+ build rules ----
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

# ---- Host Simulation build rules ----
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

# ---- Detailed Flash (.text vs XIP .rodata.asmie_model) & SRAM Footprint ----
size: $(ELF_CM4) $(ELF_CM0)
	@echo "========================================================================"
	@echo " ASMIE Bare-Metal MCU Footprint Summary (Berkeley format)"
	@echo "========================================================================"
	$(ARM_SIZE) $(ELF_CM4) $(ELF_CM0)
	@echo ""
	@echo "========================================================================"
	@echo " Cortex-M4 Section Breakdown (Engine .text vs XIP Model .rodata)"
	@echo "========================================================================"
	$(ARM_SIZE) -A $(ELF_CM4)
	@echo ""
	@echo " Top 20 largest symbols in asmie_cm4.elf (bytes):"
	@$(ARM_NM) --size-sort --reverse-sort --radix=d $(ELF_CM4) | head -n 20
	@echo ""
	@echo "========================================================================"
	@echo " Cortex-M0+ Section Breakdown (Engine .text vs XIP Model .rodata)"
	@echo "========================================================================"
	$(ARM_SIZE) -A $(ELF_CM0)
	@echo ""
	@echo " Top 20 largest symbols in asmie_cm0plus.elf (bytes):"
	@$(ARM_NM) --size-sort --reverse-sort --radix=d $(ELF_CM0) | head -n 20
	@echo ""
	@echo "========================================================================"
	@echo " Footprint Budget Assertions (Engine .text < 24 KB, SRAM < 32 KB)"
	@echo "========================================================================"
	@for elf in $(ELF_CM4) $(ELF_CM0); do \
		TEXT_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".text" {print $$2}'); \
		MODEL_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".rodata.asmie_model" {print $$2}'); \
		RODATA_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".rodata" {print $$2}'); \
		DATA_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".data" {print $$2}'); \
		BSS_B=$$($(ARM_SIZE) -A $$elf | awk '$$1==".bss" {print $$2}'); \
		SRAM_B=$$((DATA_B + BSS_B)); \
		STATUS="PASS"; \
		if [ "$$TEXT_B" -ge 24576 ] || [ "$$SRAM_B" -ge 32768 ]; then STATUS="OVER"; fi; \
		printf "  [%-4s] %-22s | .text=%5d B (<24KB) | .rodata=%4d B | XIP_model=%5d B | SRAM=%5d B (<32KB)\n" \
			"$$STATUS" "$$(basename $$elf)" "$$TEXT_B" "$$RODATA_B" "$$MODEL_B" "$$SRAM_B"; \
		if [ "$$STATUS" != "PASS" ]; then exit 1; fi; \
	done

bin: $(ELF_CM4) $(ELF_CM0)
	$(ARM_OBJCOPY) -O binary $(ELF_CM4) $(OUT_DIR)/asmie_cm4.bin
	$(ARM_OBJCOPY) -O ihex   $(ELF_CM4) $(OUT_DIR)/asmie_cm4.hex
	$(ARM_OBJCOPY) -O binary $(ELF_CM0) $(OUT_DIR)/asmie_cm0plus.bin
	$(ARM_OBJCOPY) -O ihex   $(ELF_CM0) $(OUT_DIR)/asmie_cm0plus.hex
	@ls -lh $(OUT_DIR)/*.bin $(OUT_DIR)/*.hex

verify-isa: $(ELF_CM4) $(ELF_CM0)
	@echo "=== Verifying ARM Architecture Attributes, Linker Symbols & Zero Heap/Libc ==="
	@for elf in $(ELF_CM4) $(ELF_CM0); do \
		echo "--- $$elf ---"; \
		$(ARM_READELF) -A $$elf | grep -E "Tag_CPU_name|Tag_CPU_arch|Tag_THUMB_ISA_use"; \
		$(ARM_NM) $$elf | grep -E " (Reset_Handler|__flash_end|__sram_used)$$"; \
		if $(ARM_NM) $$elf | grep -qE " (malloc|calloc|realloc|free|printf|fprintf|fopen)$$"; then \
			echo "ERROR: Forbidden heap/libc symbol linked into $$elf!"; exit 1; \
		fi; \
		echo "  [PASS] Zero malloc/free/printf/libc symbols in $$elf"; \
	done

clean:
	rm -rf $(OUT_DIR)
