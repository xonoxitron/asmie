# ASMIE - Assembly Inference Engine
# Universal Cross-Platform Makefile
#
# Quickstart & Profiles:
#   make                         Build static lib, shared lib, and asmie-cli (native)
#   make lib                     Build build/$(PROFILE)/libasmie.a
#   make shared                  Build build/$(PROFILE)/libasmie.{so,dylib,dll}
#   make cli                     Build build/$(PROFILE)/asmie-cli
#   make install [PREFIX=...]    Install libs, CLI, headers, and pkg-config file
#   make uninstall [PREFIX=...]  Remove installed ASMIE files from PREFIX
#   make mcu                     Build Cortex-M4/M0+ bare-metal firmware & print sizes
#   make demo                    Zero-stress 1-command build + live model demo
#   make PROFILE=portable        Pure freestanding ISO C99 fallback (no asm)
#   make PROFILE=sanitize        Host build with ASan + UBSan + debug symbols
#   make PROFILE=aarch64         Cross-build for AArch64 (NEON/DotProd/I8MM/SVE2)
#   make PROFILE=cortex-m4       Bare-metal ARM Cortex-M4F MCU static library
#   make PROFILE=cortex-m0plus   Bare-metal ARM Cortex-M0+ MCU static library
#   make check-headers           Verify all headers with -Wall -Wextra -Werror -pedantic
#                                across all 5 targets (host, freestanding, aarch64, m4, m0+)
#   make test                    Build and run unit/numerical test suite
#   make bench                   Build and run performance benchmarks
#   make clean                   Remove build artifacts

ASMIE_VERSION := 0.1.0
PROFILE       ?= native
PREFIX        ?= $(HOME)/.local
DESTDIR       ?=
BUILD_DIR     := build/$(PROFILE)

# Host OS detection for shared library & pkg-config conventions
UNAME_S := $(shell uname -s 2>/dev/null || echo Unknown)
ifeq ($(UNAME_S),Darwin)
  SHLIB_EXT     := dylib
  SHLIB_CFLAGS  := -fPIC -DASMIE_SHARED_BUILD=1
  SHLIB_LDFLAGS := -dynamiclib -Wl,-install_name,@rpath/libasmie.dylib
  PC_LIBS_PRIV  := -lpthread
else ifneq (,$(findstring MINGW,$(UNAME_S))$(findstring MSYS,$(UNAME_S))$(findstring CYGWIN,$(UNAME_S)))
  SHLIB_EXT     := dll
  SHLIB_CFLAGS  := -DASMIE_SHARED_BUILD=1
  SHLIB_LDFLAGS := -shared -Wl,--out-implib,$(BUILD_DIR)/libasmie.dll.a
  PC_LIBS_PRIV  :=
else
  SHLIB_EXT     := so
  SHLIB_CFLAGS  := -fPIC -DASMIE_SHARED_BUILD=1
  SHLIB_LDFLAGS := -shared -Wl,-soname,libasmie.so
  PC_LIBS_PRIV  := -lm -lpthread
endif

# Helper: allow explicit CC/AR overrides while replacing GNU Make's built-in defaults
CC_IS_DEFAULT := $(filter default,$(origin CC))
AR_IS_DEFAULT := $(filter default,$(origin AR))

# Toolchain defaults per profile
ifeq ($(PROFILE),native)
  ifneq ($(CC_IS_DEFAULT),)
    CC := gcc
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := ar
  endif
  HOST_ARCH := $(shell uname -m 2>/dev/null || echo unknown)
  CFLAGS_OPT := -O3 -fno-omit-frame-pointer
  ifeq ($(HOST_ARCH),x86_64)
    ASM_ARCH := x86_64
  else ifeq ($(HOST_ARCH),amd64)
    ASM_ARCH := x86_64
  else ifeq ($(HOST_ARCH),aarch64)
    ASM_ARCH := aarch64
  else ifeq ($(HOST_ARCH),arm64)
    ASM_ARCH := aarch64
  else ifeq ($(HOST_ARCH),riscv64)
    ASM_ARCH := riscv
  else
    ASM_ARCH := portable
  endif
  CFLAGS_PROF  := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := $(PC_LIBS_PRIV)
  BUILD_CLI    := 1
  BUILD_SHARED := 1
else ifeq ($(PROFILE),portable)
  ifneq ($(CC_IS_DEFAULT),)
    CC := gcc
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := ar
  endif
  ASM_ARCH := portable
  CFLAGS_OPT   := -O2 -ffreestanding -fno-builtin
  CFLAGS_PROF  := -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=0
  LDFLAGS_PROF :=
  BUILD_CLI    := 0
  BUILD_SHARED := 0
else ifeq ($(PROFILE),sanitize)
  ifneq ($(CC_IS_DEFAULT),)
    CC := gcc
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := ar
  endif
  HOST_ARCH := $(shell uname -m 2>/dev/null || echo unknown)
  ifeq ($(HOST_ARCH),x86_64)
    ASM_ARCH := x86_64
  else ifeq ($(HOST_ARCH),aarch64)
    ASM_ARCH := aarch64
  else ifeq ($(HOST_ARCH),arm64)
    ASM_ARCH := aarch64
  else
    ASM_ARCH := portable
  endif
  CFLAGS_OPT   := -O1 -g3 -fsanitize=address,undefined -fno-omit-frame-pointer
  CFLAGS_PROF  := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -fsanitize=address,undefined $(PC_LIBS_PRIV)
  BUILD_CLI    := 1
  BUILD_SHARED := 1
else ifeq ($(PROFILE),aarch64)
  ifneq ($(CC_IS_DEFAULT),)
    CC := aarch64-linux-gnu-gcc
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := aarch64-linux-gnu-ar
  endif
  ASM_ARCH := aarch64
  SHLIB_EXT     := so
  SHLIB_CFLAGS  := -fPIC -DASMIE_SHARED_BUILD=1
  SHLIB_LDFLAGS := -shared -Wl,-soname,libasmie.so
  PC_LIBS_PRIV  := -lm -lpthread
  CFLAGS_OPT   := -O3 -march=armv8.2-a+dotprod+fp16
  CFLAGS_PROF  := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -lm -lpthread
  BUILD_CLI    := 1
  BUILD_SHARED := 1
else ifeq ($(PROFILE),cortex-m4)
  ifneq ($(CC_IS_DEFAULT),)
    CC := arm-none-eabi-gcc
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := arm-none-eabi-ar
  endif
  ASM_ARCH := arm_mcu
  CFLAGS_OPT   := -Os -mcpu=cortex-m4 -mthumb -ffunction-sections -fdata-sections -ffreestanding
  CFLAGS_PROF  := -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -nostdlib -Wl,--gc-sections
  BUILD_CLI    := 0
  BUILD_SHARED := 0
else ifeq ($(PROFILE),cortex-m0plus)
  ifneq ($(CC_IS_DEFAULT),)
    CC := arm-none-eabi-gcc
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := arm-none-eabi-ar
  endif
  ASM_ARCH := arm_mcu
  CFLAGS_OPT   := -Os -mcpu=cortex-m0plus -mthumb -ffunction-sections -fdata-sections -ffreestanding
  CFLAGS_PROF  := -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -nostdlib -Wl,--gc-sections
  BUILD_CLI    := 0
  BUILD_SHARED := 0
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
SHLIB_OBJS := $(patsubst %.c,$(BUILD_DIR)/pic/%.o,$(LIB_C_SRCS)) \
              $(patsubst %.S,$(BUILD_DIR)/pic/%.o,$(LIB_S_SRCS))

CLI_SRCS   := $(wildcard src/cli/*.c)
TEST_SRCS  := $(wildcard tests/test_*.c)
BENCH_SRCS := $(wildcard benchmarks/bench_*.c)
HDR_FILES  := $(wildcard include/asmie/*.h)

LIB_TARGET   := $(BUILD_DIR)/libasmie.a
SHLIB_TARGET := $(BUILD_DIR)/libasmie.$(SHLIB_EXT)
PC_TARGET    := $(BUILD_DIR)/asmie.pc
CLI_TARGET   := $(BUILD_DIR)/asmie-cli
TEST_BINS    := $(patsubst tests/%.c,$(BUILD_DIR)/tests/%,$(TEST_SRCS))
BENCH_BINS   := $(patsubst benchmarks/%.c,$(BUILD_DIR)/benchmarks/%,$(BENCH_SRCS))

.PHONY: all lib shared cli pc install uninstall mcu demo test bench check-headers clean help FORCE

all: lib \
     $(if $(filter 1,$(BUILD_SHARED)),$(if $(LIB_OBJS),shared)) \
     $(if $(filter 1,$(BUILD_CLI)),$(if $(CLI_SRCS),cli))

lib: $(LIB_TARGET)

$(LIB_TARGET): $(LIB_OBJS)
	@mkdir -p $(dir $@)
	@if [ -n "$(LIB_OBJS)" ]; then \
		$(AR) rcs $@ $(LIB_OBJS); \
		echo "[AR]  $@"; \
	else \
		echo "[INFO] No library source files yet."; \
	fi

shared: $(SHLIB_TARGET)

$(SHLIB_TARGET): $(SHLIB_OBJS)
	@if [ "$(BUILD_SHARED)" != "1" ]; then \
		echo "[INFO] Shared library disabled for PROFILE=$(PROFILE) (bare-metal/freestanding)."; \
	elif [ -n "$(SHLIB_OBJS)" ]; then \
		mkdir -p $(dir $@); \
		$(CC) $(SHLIB_LDFLAGS) $(SHLIB_OBJS) $(LDFLAGS_PROF) -o $@; \
		echo "[LD]  $@"; \
	else \
		echo "[INFO] No library source files yet."; \
	fi

$(BUILD_DIR)/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/%.o: %.S
	@mkdir -p $(dir $@)
	$(CC) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/pic/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(SHLIB_CFLAGS) -MMD -MP -c $< -o $@

$(BUILD_DIR)/pic/%.o: %.S
	@mkdir -p $(dir $@)
	$(CC) $(ASFLAGS) $(SHLIB_CFLAGS) -c $< -o $@

cli: $(CLI_TARGET)

$(CLI_TARGET): $(CLI_SRCS) $(LIB_TARGET)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(CLI_SRCS) $(LIB_TARGET) $(LDFLAGS_PROF) -o $@
	@echo "[LD]  $@"

pc: $(PC_TARGET)

$(PC_TARGET): pkg/asmie.pc.in FORCE
	@mkdir -p $(dir $@)
	@sed -e 's|@ASMIE_PREFIX@|$(PREFIX)|g' \
	     -e 's|@ASMIE_VERSION@|$(ASMIE_VERSION)|g' \
	     -e 's|@ASMIE_LIBS_PRIVATE@|$(PC_LIBS_PRIV)|g' \
	     $< > $@
	@echo "[PC]  $@"

FORCE:

install: all pc
	@install -d "$(DESTDIR)$(PREFIX)/include/asmie" \
	            "$(DESTDIR)$(PREFIX)/lib/pkgconfig" \
	            "$(DESTDIR)$(PREFIX)/bin"
	@install -m 644 $(HDR_FILES) "$(DESTDIR)$(PREFIX)/include/asmie/"
	@if [ -f "$(LIB_TARGET)" ]; then \
		install -m 644 "$(LIB_TARGET)" "$(DESTDIR)$(PREFIX)/lib/libasmie.a"; \
	fi
	@if [ "$(BUILD_SHARED)" = "1" ] && [ -f "$(SHLIB_TARGET)" ]; then \
		install -m 755 "$(SHLIB_TARGET)" "$(DESTDIR)$(PREFIX)/lib/libasmie.$(SHLIB_EXT)"; \
		if [ -f "$(BUILD_DIR)/libasmie.dll.a" ]; then \
			install -m 644 "$(BUILD_DIR)/libasmie.dll.a" "$(DESTDIR)$(PREFIX)/lib/libasmie.dll.a"; \
		fi; \
	fi
	@if [ "$(BUILD_CLI)" = "1" ] && [ -f "$(CLI_TARGET)" ]; then \
		install -m 755 "$(CLI_TARGET)" "$(DESTDIR)$(PREFIX)/bin/asmie-cli"; \
	fi
	@install -m 644 "$(PC_TARGET)" "$(DESTDIR)$(PREFIX)/lib/pkgconfig/asmie.pc"
	@echo "[INSTALL] ASMIE v$(ASMIE_VERSION) installed to $(DESTDIR)$(PREFIX)"

uninstall:
	@rm -f "$(DESTDIR)$(PREFIX)/bin/asmie-cli" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.a" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.so" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.dylib" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.dll" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.dll.a" \
	       "$(DESTDIR)$(PREFIX)/lib/pkgconfig/asmie.pc"
	@rm -rf "$(DESTDIR)$(PREFIX)/include/asmie"
	@echo "[UNINSTALL] Removed ASMIE from $(DESTDIR)$(PREFIX)"

mcu:
	$(MAKE) -C mcu all size

# Zero-stress 1-command live showcase (generates temporary demo model & cleans up)
demo:
	@$(MAKE) PROFILE=native cli
	@set -e; \
	DEMO_DIR="/tmp/asmie_demo"; \
	rm -rf "$$DEMO_DIR"; \
	mkdir -p "$$DEMO_DIR"; \
	trap 'rm -rf "$$DEMO_DIR"' EXIT; \
	echo "=== [1/3] Generating zero-dependency demo micro-LLM ==="; \
	python3 tools/gen_test_models.py --out-dir "$$DEMO_DIR"; \
	DEMO_MODEL=$$(ls "$$DEMO_DIR"/*tq1_58*.asmie "$$DEMO_DIR"/*.asmie "$$DEMO_DIR"/*.gguf 2>/dev/null | head -n 1); \
	if [ -z "$$DEMO_MODEL" ]; then \
		echo "[ERROR] No demo model produced in $$DEMO_DIR"; \
		exit 1; \
	fi; \
	echo "=== [2/3] Inspecting CPU ISA & model metadata ($$DEMO_MODEL) ==="; \
	./build/native/asmie-cli --model "$$DEMO_MODEL" --info; \
	echo "=== [3/3] Running live bare-metal assembly generation ==="; \
	./build/native/asmie-cli --model "$$DEMO_MODEL" --prompt "Hello ASMIE" --max-tokens 32 --temp 0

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
	@echo "ASMIE v$(ASMIE_VERSION) Build Targets:"
	@echo "  make [PROFILE=native|portable|sanitize|aarch64|cortex-m4|cortex-m0plus]"
	@echo "  make lib             Static library (libasmie.a)"
	@echo "  make shared          Shared library (libasmie.$(SHLIB_EXT))"
	@echo "  make cli             Standalone CLI (asmie-cli)"
	@echo "  make install         Install to PREFIX (default: $(PREFIX))"
	@echo "  make uninstall       Uninstall from PREFIX"
	@echo "  make mcu             Build Cortex-M4/M0+ firmware & report Flash/SRAM"
	@echo "  make demo            1-command build + live micro-LLM inference demo"
	@echo "  make check-headers   Verify headers across all 5 targets"
	@echo "  make test            Build & run test suite"
	@echo "  make bench           Build & run benchmarks"
	@echo "  make clean           Remove build/"

-include $(LIB_OBJS:.o=.d) $(SHLIB_OBJS:.o=.d)
