# ASMIE - Assembly Inference Engine
# Universal Cross-Platform Makefile
#
# Profiles:
#   make                         Host native optimized build (with arch assembly)
#   make PROFILE=portable        Pure freestanding ISO C99 fallback (no asm)
#   make PROFILE=sanitize        Host build with ASan + UBSan + debug symbols
#   make PROFILE=aarch64         Cross-build for AArch64 (NEON/DotProd/I8MM/SVE2)
#   make PROFILE=cortex-m4       Bare-metal ARM Cortex-M4F MCU static library
#   make PROFILE=cortex-m0plus   Bare-metal ARM Cortex-M0+ MCU static library
#   make check-headers           Verify all headers with -Wall -Wextra -Werror -pedantic
#                                across all 4 targets (host, freestanding, aarch64, mcu)
#   make test                    Build and run unit/numerical test suite
#   make bench                   Build and run performance benchmarks
#   make clean                   Remove build artifacts

PROFILE ?= native
BUILD_DIR := build/$(PROFILE)

# Toolchain defaults per profile
ifeq ($(PROFILE),native)
  CC       ?= gcc
  AR       ?= ar
  HOST_ARCH := $(shell uname -m)
  CFLAGS_OPT := -O3 -fno-omit-frame-pointer
  ifeq ($(HOST_ARCH),x86_64)
    ASM_ARCH := x86_64
  else ifeq ($(HOST_ARCH),aarch64)
    ASM_ARCH := aarch64
  else ifeq ($(HOST_ARCH),riscv64)
    ASM_ARCH := riscv
  else
    ASM_ARCH := portable
  endif
  CFLAGS_PROF := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -lm -lpthread
  BUILD_CLI := 1
else ifeq ($(PROFILE),portable)
  CC       ?= gcc
  AR       ?= ar
  ASM_ARCH := portable
  CFLAGS_OPT := -O2 -ffreestanding -fno-builtin
  CFLAGS_PROF := -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=0
  LDFLAGS_PROF :=
  BUILD_CLI := 0
else ifeq ($(PROFILE),sanitize)
  CC       ?= gcc
  AR       ?= ar
  HOST_ARCH := $(shell uname -m)
  ifeq ($(HOST_ARCH),x86_64)
    ASM_ARCH := x86_64
  else ifeq ($(HOST_ARCH),aarch64)
    ASM_ARCH := aarch64
  else
    ASM_ARCH := portable
  endif
  CFLAGS_OPT := -O1 -g3 -fsanitize=address,undefined -fno-omit-frame-pointer
  CFLAGS_PROF := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -fsanitize=address,undefined -lm -lpthread
  BUILD_CLI := 1
else ifeq ($(PROFILE),aarch64)
  CC       ?= aarch64-linux-gnu-gcc
  AR       ?= aarch64-linux-gnu-ar
  ASM_ARCH := aarch64
  CFLAGS_OPT := -O3 -march=armv8.2-a+dotprod+fp16
  CFLAGS_PROF := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -lm -lpthread
  BUILD_CLI := 1
else ifeq ($(PROFILE),cortex-m4)
  CC       ?= arm-none-eabi-gcc
  AR       ?= arm-none-eabi-ar
  ASM_ARCH := arm_mcu
  CFLAGS_OPT := -Os -mcpu=cortex-m4 -mthumb -ffunction-sections -fdata-sections -ffreestanding
  CFLAGS_PROF := -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -nostdlib -Wl,--gc-sections
  BUILD_CLI := 0
else ifeq ($(PROFILE),cortex-m0plus)
  CC       ?= arm-none-eabi-gcc
  AR       ?= arm-none-eabi-ar
  ASM_ARCH := arm_mcu
  CFLAGS_OPT := -Os -mcpu=cortex-m0plus -mthumb -ffunction-sections -fdata-sections -ffreestanding
  CFLAGS_PROF := -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -nostdlib -Wl,--gc-sections
  BUILD_CLI := 0
else
  $(error Unknown PROFILE '$(PROFILE)'. Expected: native, portable, sanitize, aarch64, cortex-m4, cortex-m0plus)
endif

CPPFLAGS := -Iinclude -Isrc/kernels/common
CFLAGS   := -std=c99 -Wall -Wextra -Werror -pedantic $(CFLAGS_OPT) $(CFLAGS_PROF)
ASFLAGS  := -Iinclude -Isrc/kernels/common $(CFLAGS_OPT) $(CFLAGS_PROF)

# Modular source discovery
CORE_SRCS := $(wildcard src/platform/*.c) \
             $(wildcard src/core/*.c) \
             $(wildcard src/formats/*.c) \
             $(wildcard src/runtime/*.c) \
             $(wildcard src/kernels/common/*.c) \
             $(wildcard src/kernels/portable/*.c)

ifeq ($(ASM_ARCH),x86_64)
  ARCH_C_SRCS := $(wildcard src/kernels/x86_64/*.c)
  ARCH_S_SRCS := $(wildcard src/kernels/x86_64/*.S)
else ifeq ($(ASM_ARCH),aarch64)
  ARCH_C_SRCS := $(wildcard src/kernels/aarch64/*.c)
  ARCH_S_SRCS := $(wildcard src/kernels/aarch64/*.S)
else ifeq ($(ASM_ARCH),arm_mcu)
  ARCH_C_SRCS := $(wildcard src/kernels/arm_mcu/*.c)
  ARCH_S_SRCS := $(wildcard src/kernels/arm_mcu/*.S)
else ifeq ($(ASM_ARCH),riscv)
  ARCH_C_SRCS := $(wildcard src/kernels/riscv/*.c)
  ARCH_S_SRCS := $(wildcard src/kernels/riscv/*.S)
else ifeq ($(ASM_ARCH),wasm)
  ARCH_C_SRCS := $(wildcard src/kernels/wasm/*.c)
  ARCH_S_SRCS := $(wildcard src/kernels/wasm/*.S)
else
  ARCH_C_SRCS :=
  ARCH_S_SRCS :=
endif

LIB_C_SRCS := $(CORE_SRCS) $(ARCH_C_SRCS)
LIB_S_SRCS := $(ARCH_S_SRCS)
LIB_OBJS   := $(patsubst %.c,$(BUILD_DIR)/%.o,$(LIB_C_SRCS)) \
              $(patsubst %.S,$(BUILD_DIR)/%.o,$(LIB_S_SRCS))

CLI_SRCS   := $(wildcard src/cli/*.c)
TEST_SRCS  := $(wildcard tests/test_*.c)
BENCH_SRCS := $(wildcard benchmarks/bench_*.c)

LIB_TARGET := $(BUILD_DIR)/libasmie.a
CLI_TARGET := $(BUILD_DIR)/asmie-cli
TEST_BINS  := $(patsubst tests/%.c,$(BUILD_DIR)/tests/%,$(TEST_SRCS))
BENCH_BINS := $(patsubst benchmarks/%.c,$(BUILD_DIR)/benchmarks/%,$(BENCH_SRCS))

.PHONY: all lib cli test bench check-headers clean help

all: lib $(if $(filter 1,$(BUILD_CLI)),$(if $(CLI_SRCS),cli))

lib: $(LIB_TARGET)

$(LIB_TARGET): $(LIB_OBJS)
	@mkdir -p $(dir $@)
	@if [ -n "$(LIB_OBJS)" ]; then \
		$(AR) rcs $@ $(LIB_OBJS); \
		echo "[AR]  $@"; \
	else \
		echo "[INFO] No library source files yet (Phase 1 headers-only tree)."; \
	fi

$(BUILD_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/%.o: %.S
	@mkdir -p $(dir $@)
	$(CC) $(ASFLAGS) -c $< -o $@

cli: $(CLI_TARGET)

$(CLI_TARGET): $(CLI_SRCS) $(LIB_TARGET)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(CLI_SRCS) $(LIB_TARGET) $(LDFLAGS_PROF) -o $@

$(BUILD_DIR)/tests/%: tests/%.c $(LIB_TARGET)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB_TARGET) $(LDFLAGS_PROF) -o $@

$(BUILD_DIR)/benchmarks/%: benchmarks/%.c $(LIB_TARGET)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB_TARGET) $(LDFLAGS_PROF) -o $@

test: $(TEST_BINS)
	@if [ -z "$(TEST_BINS)" ]; then \
		echo "[INFO] No test sources yet."; \
	else \
		for t in $(TEST_BINS); do \
			echo "[RUN] $$t"; \
			$$t || exit 1; \
		done; \
	fi

bench: $(BENCH_BINS)
	@if [ -z "$(BENCH_BINS)" ]; then \
		echo "[INFO] No benchmark sources yet."; \
	else \
		for b in $(BENCH_BINS); do \
			echo "[BENCH] $$b"; \
			$$b || exit 1; \
		done; \
	fi

# Strict multi-target ABI & header verification (zero temp files left in repo)
check-headers:
	@set -e; \
	TMP_C=$$(mktemp /tmp/asmie_hdr_check_XXXXXX.c); \
	TMP_O=$$(mktemp /tmp/asmie_hdr_check_XXXXXX.o); \
	trap 'rm -f "$$TMP_C" "$$TMP_O"' EXIT; \
	printf '#include "asmie/asmie.h"\nint asmie_hdr_ok(void) { return ASMIE_VERSION_MAJOR + (int)sizeof(asmie_kops_t); }\n' > "$$TMP_C"; \
	echo "[HDR] Host gcc -std=c99"; \
	gcc -std=c99 -Wall -Wextra -Werror -pedantic -Iinclude -c "$$TMP_C" -o "$$TMP_O"; \
	echo "[HDR] Freestanding gcc -std=c99 -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1"; \
	gcc -std=c99 -Wall -Wextra -Werror -pedantic -ffreestanding -nostdlib -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -Iinclude -c "$$TMP_C" -o "$$TMP_O"; \
	echo "[HDR] Cross aarch64-linux-gnu-gcc -std=c99"; \
	aarch64-linux-gnu-gcc -std=c99 -Wall -Wextra -Werror -pedantic -Iinclude -c "$$TMP_C" -o "$$TMP_O"; \
	echo "[HDR] Bare-metal MCU arm-none-eabi-gcc (cortex-m4)"; \
	arm-none-eabi-gcc -std=c99 -Wall -Wextra -Werror -pedantic -mcpu=cortex-m4 -mthumb -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -Iinclude -c "$$TMP_C" -o "$$TMP_O"; \
	echo "[HDR] Bare-metal MCU arm-none-eabi-gcc (cortex-m0plus)"; \
	arm-none-eabi-gcc -std=c99 -Wall -Wextra -Werror -pedantic -mcpu=cortex-m0plus -mthumb -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -Iinclude -c "$$TMP_C" -o "$$TMP_O"; \
	echo "[HDR] ALL 5 TARGETS PASSED WITH ZERO WARNINGS!"

clean:
	rm -rf build

help:
	@echo "ASMIE Build Targets:"
	@echo "  make [PROFILE=native|portable|sanitize|aarch64|cortex-m4|cortex-m0plus]"
	@echo "  make check-headers"
	@echo "  make test"
	@echo "  make bench"
	@echo "  make clean"

-include $(LIB_OBJS:.o=.d)
