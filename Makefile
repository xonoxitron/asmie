# ASMIE - Assembly Inference Engine
# Universal Cross-Platform Makefile
#
# Quickstart & Profiles:
#   make                         Build static lib, shared lib, and asmie-cli (native)
#   make lib                     Build build/$(PROFILE)/libasmie.a
#   make shared                  Build build/$(PROFILE)/libasmie.{so,dylib,dll}
#   make cli                     Build build/$(PROFILE)/asmie-cli
#   make examples                Build all C/C++ examples into build/$(PROFILE)/examples/
#   make test-examples           Build & live-verify all C/C++/Python/WASM examples
#   make install [PREFIX=...]    Install libs, CLI, headers, and pkg-config file
#   make uninstall [PREFIX=...]  Remove installed ASMIE files from PREFIX
#   make mcu                     Build Cortex-M4/M4F/M0+ bare-metal firmware & sizes
#   make demo                    Zero-stress 1-command build + live model demo
#   make audit                   Strict static analysis (headers, shellcheck, cppcheck,
#                                -fanalyzer, ELF symbol visibility / TEXTREL / NX)
#   make PROFILE=portable        Pure freestanding ISO C99 fallback (no asm)
#   make PROFILE=sanitize        Host build with ASan + UBSan + debug symbols
#   make PROFILE=tsan            Host build with ThreadSanitizer (-fsanitize=thread)
#   make PROFILE=aarch64         Cross-build for AArch64 (NEON/DotProd/I8MM/SVE2)
#   make PROFILE=armv7           Cross-build for ARMv7-A Linux hard-float (NEON/DSP)
#   make PROFILE=cortex-m4       Bare-metal ARM Cortex-M4 soft-float MCU static lib
#   make PROFILE=cortex-m4f      Bare-metal ARM Cortex-M4F hard-float MCU static lib
#   make PROFILE=cortex-m0plus   Bare-metal ARM Cortex-M0+ Thumb-1 MCU static lib
#   make check-headers           Verify all headers with -Wall -Wextra -Werror -pedantic
#                                across all 9 targets (C99/C11/C++17/freestanding/
#                                aarch64/armv7/cortex-m4/cortex-m4f/cortex-m0plus)
#   make test [QEMU=...]         Build and run unit/numerical test suite (optional QEMU)
#   make bench [QEMU=...]        Build and run performance benchmarks
#   make clean                   Remove build artifacts

ASMIE_VERSION   := 0.5.0
ASMIE_SOVERSION := 0
PROFILE         ?= native
PREFIX        ?= $(HOME)/.local
DESTDIR       ?=
QEMU          ?=
BUILD_DIR     := build/$(PROFILE)

# Host OS detection for shared library, binary hardening & pkg-config conventions
UNAME_S := $(shell uname -s 2>/dev/null || echo Unknown)
ifeq ($(UNAME_S),Darwin)
  SHLIB_EXT       := dylib
  SHLIB_CFLAGS    := -fPIC -fvisibility=hidden -DASMIE_SHARED_BUILD=1
  SHLIB_LDFLAGS   := -dynamiclib -Wl,-install_name,@rpath/libasmie.dylib
  SHLIB_DEPS      :=
  HOST_HARDEN_CC  := -fstack-protector-strong -fvisibility=hidden
  HOST_FORTIFY_CC := -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2
  HOST_HARDEN_LD  :=
  PC_LIBS_PRIV    := -lpthread
else ifneq (,$(findstring MINGW,$(UNAME_S))$(findstring MSYS,$(UNAME_S))$(findstring CYGWIN,$(UNAME_S)))
  SHLIB_EXT       := dll
  SHLIB_CFLAGS    := -DASMIE_SHARED_BUILD=1
  SHLIB_LDFLAGS   := -shared -Wl,--out-implib,$(BUILD_DIR)/libasmie.dll.a pkg/libasmie.def
  SHLIB_DEPS      := pkg/libasmie.def
  HOST_HARDEN_CC  := -fstack-protector-strong
  HOST_FORTIFY_CC := -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2
  HOST_HARDEN_LD  := -Wl,--nxcompat -Wl,--dynamicbase
  PC_LIBS_PRIV    :=
else
  SHLIB_EXT       := so
  SHLIB_CFLAGS    := -fPIC -fvisibility=hidden -DASMIE_SHARED_BUILD=1
  SHLIB_LDFLAGS   := -shared -Wl,-soname,libasmie.so.$(ASMIE_SOVERSION) -Wl,--version-script=pkg/libasmie.map -Wl,-z,relro,-z,now,-z,noexecstack
  SHLIB_DEPS      := pkg/libasmie.map
  HOST_HARDEN_CC  := -fPIE -fstack-protector-strong -fvisibility=hidden
  HOST_FORTIFY_CC := -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2
  HOST_HARDEN_LD  := -pie -Wl,-z,relro,-z,now,-z,noexecstack
  PC_LIBS_PRIV    := -lm -lpthread
endif

# Helper: allow explicit CC/CXX/AR overrides while replacing GNU Make's built-in defaults
CC_IS_DEFAULT  := $(filter default,$(origin CC))
CXX_IS_DEFAULT := $(filter default,$(origin CXX))
AR_IS_DEFAULT  := $(filter default,$(origin AR))
QEMU_SYSROOT   :=

# Toolchain defaults per profile
ifeq ($(PROFILE),native)
  ifneq ($(CC_IS_DEFAULT),)
    CC := gcc
  endif
  ifneq ($(CXX_IS_DEFAULT),)
    CXX := g++
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := ar
  endif
  HOST_ARCH := $(shell uname -m 2>/dev/null || echo unknown)
  CFLAGS_OPT := -O3 -DNDEBUG -falign-functions=32
  ifeq ($(HOST_ARCH),x86_64)
    ASM_ARCH := x86_64
  else ifeq ($(HOST_ARCH),amd64)
    ASM_ARCH := x86_64
  else ifeq ($(HOST_ARCH),aarch64)
    ASM_ARCH := aarch64
  else ifeq ($(HOST_ARCH),arm64)
    ASM_ARCH := aarch64
  else ifeq ($(HOST_ARCH),armv7l)
    ASM_ARCH := armv7
  else ifeq ($(HOST_ARCH),riscv64)
    ASM_ARCH := riscv
  else
    ASM_ARCH := portable
  endif
  CFLAGS_PROF  := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1 $(HOST_HARDEN_CC) $(HOST_FORTIFY_CC)
  LDFLAGS_PROF := $(PC_LIBS_PRIV)
  EXE_LDFLAGS  := $(HOST_HARDEN_LD)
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
  EXE_LDFLAGS  :=
  BUILD_CLI    := 0
  BUILD_SHARED := 0
else ifeq ($(PROFILE),sanitize)
  ifneq ($(CC_IS_DEFAULT),)
    CC := gcc
  endif
  ifneq ($(CXX_IS_DEFAULT),)
    CXX := g++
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
  CFLAGS_PROF  := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1 $(HOST_HARDEN_CC)
  LDFLAGS_PROF := -fsanitize=address,undefined $(PC_LIBS_PRIV)
  EXE_LDFLAGS  := $(HOST_HARDEN_LD)
  BUILD_CLI    := 1
  BUILD_SHARED := 1
else ifeq ($(PROFILE),tsan)
  ifneq ($(CC_IS_DEFAULT),)
    CC := gcc
  endif
  ifneq ($(CXX_IS_DEFAULT),)
    CXX := g++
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
  CFLAGS_OPT   := -O1 -g3 -fsanitize=thread -fno-omit-frame-pointer
  CFLAGS_PROF  := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1 $(HOST_HARDEN_CC)
  LDFLAGS_PROF := -fsanitize=thread $(PC_LIBS_PRIV)
  EXE_LDFLAGS  := $(HOST_HARDEN_LD)
  BUILD_CLI    := 1
  BUILD_SHARED := 1
else ifeq ($(PROFILE),aarch64)
  ifneq ($(CC_IS_DEFAULT),)
    CC := aarch64-linux-gnu-gcc
  endif
  ifneq ($(CXX_IS_DEFAULT),)
    CXX := aarch64-linux-gnu-g++
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := aarch64-linux-gnu-ar
  endif
  ASM_ARCH      := aarch64
  QEMU_SYSROOT  := /usr/aarch64-linux-gnu
  SHLIB_EXT     := so
  SHLIB_CFLAGS  := -fPIC -fvisibility=hidden -DASMIE_SHARED_BUILD=1
  SHLIB_LDFLAGS := -shared -Wl,-soname,libasmie.so.$(ASMIE_SOVERSION) -Wl,--version-script=pkg/libasmie.map -Wl,-z,relro,-z,now,-z,noexecstack
  SHLIB_DEPS    := pkg/libasmie.map
  PC_LIBS_PRIV  := -lm -lpthread
  CFLAGS_OPT    := -O3 -march=armv8-a
  CFLAGS_CFI    := -mbranch-protection=bti
  CFLAGS_PROF   := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1 -fPIE -fstack-protector-strong -fvisibility=hidden -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2
  LDFLAGS_PROF  := -lm -lpthread
  EXE_LDFLAGS   := -pie -Wl,-z,relro,-z,now,-z,noexecstack
  BUILD_CLI     := 1
  BUILD_SHARED  := 1
else ifeq ($(PROFILE),armv7)
  ifneq ($(CC_IS_DEFAULT),)
    CC := arm-linux-gnueabihf-gcc
  endif
  ifneq ($(CXX_IS_DEFAULT),)
    CXX := arm-linux-gnueabihf-g++
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := arm-linux-gnueabihf-ar
  endif
  ASM_ARCH      := armv7
  QEMU_SYSROOT  := /usr/arm-linux-gnueabihf
  SHLIB_EXT     := so
  SHLIB_CFLAGS  := -fPIC -fvisibility=hidden -DASMIE_SHARED_BUILD=1
  SHLIB_LDFLAGS := -shared -Wl,-soname,libasmie.so.$(ASMIE_SOVERSION) -Wl,--version-script=pkg/libasmie.map -Wl,-z,relro,-z,now,-z,noexecstack
  SHLIB_DEPS    := pkg/libasmie.map
  PC_LIBS_PRIV  := -lm -lpthread
  CFLAGS_OPT    := -O3 -march=armv7-a -mfpu=neon -mfloat-abi=hard
  CFLAGS_PROF   := -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1 -fPIE -fstack-protector-strong -fvisibility=hidden -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2
  LDFLAGS_PROF  := -lm -lpthread
  EXE_LDFLAGS   := -pie -Wl,-z,relro,-z,now,-z,noexecstack
  BUILD_CLI     := 1
  BUILD_SHARED  := 1
else ifeq ($(PROFILE),cortex-m4)
  ifneq ($(CC_IS_DEFAULT),)
    CC := arm-none-eabi-gcc
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := arm-none-eabi-ar
  endif
  ASM_ARCH     := arm_mcu
  CFLAGS_OPT   := -Os -mcpu=cortex-m4 -mthumb -ffunction-sections -fdata-sections -ffreestanding
  CFLAGS_PROF  := -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -nostdlib -Wl,--gc-sections
  BUILD_CLI    := 0
  BUILD_SHARED := 0
else ifeq ($(PROFILE),cortex-m4f)
  ifneq ($(CC_IS_DEFAULT),)
    CC := arm-none-eabi-gcc
  endif
  ifneq ($(AR_IS_DEFAULT),)
    AR := arm-none-eabi-ar
  endif
  ASM_ARCH     := arm_mcu
  CFLAGS_OPT   := -Os -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -ffunction-sections -fdata-sections -ffreestanding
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
  ASM_ARCH     := arm_mcu
  CFLAGS_OPT   := -Os -mcpu=cortex-m0plus -mthumb -ffunction-sections -fdata-sections -ffreestanding
  CFLAGS_PROF  := -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -DASMIE_USE_ASM=1
  LDFLAGS_PROF := -nostdlib -Wl,--gc-sections
  BUILD_CLI    := 0
  BUILD_SHARED := 0
else
  $(error Unknown PROFILE '$(PROFILE)'. Expected: native, portable, sanitize, tsan, aarch64, armv7, cortex-m4, cortex-m4f, cortex-m0plus)
endif

# Automatically pass cross sysroot via QEMU_LD_PREFIX when QEMU is set on cross profiles,
# and disable high-entropy ASLR via setarch -R for Linux TSan runs (kernel 6.6+ libtsan fix).
QEMU_RUN := $(QEMU)
ifneq ($(strip $(QEMU)),)
  ifneq ($(strip $(QEMU_SYSROOT)),)
    ifeq ($(strip $(QEMU_LD_PREFIX)),)
      ifneq ($(wildcard $(QEMU_SYSROOT)/lib),)
        QEMU_RUN := QEMU_LD_PREFIX=$(QEMU_SYSROOT) $(QEMU)
      endif
    endif
  endif
else ifeq ($(PROFILE),tsan)
  ifeq ($(UNAME_S),Linux)
    ifneq ($(shell command -v setarch 2>/dev/null),)
      QEMU_RUN := setarch $(HOST_ARCH) -R
    endif
  endif
endif

# Hardware CFI compiler flags (strictly hosted ELF x86_64 CET / AArch64 BTI;
# never applied to freestanding, MCU, Win64 COFF, macOS Mach-O, ARMv7, or RISC-V).
ifndef CFLAGS_CFI
  CFLAGS_CFI :=
  ifeq ($(UNAME_S),Linux)
    ifneq ($(filter native sanitize tsan,$(PROFILE)),)
      ifeq ($(ASM_ARCH),x86_64)
        CFLAGS_CFI := -fcf-protection=full
      else ifeq ($(ASM_ARCH),aarch64)
        CFLAGS_CFI := -mbranch-protection=bti
      endif
    endif
  endif
endif

CPPFLAGS := -Iinclude -Isrc/kernels/common
CFLAGS   := -std=c99 -Wall -Wextra -Werror -pedantic $(CFLAGS_OPT) $(CFLAGS_PROF) $(CFLAGS_CFI)
CXXFLAGS := -Iinclude -Ibindings/cpp -std=c++17 -Wall -Wextra -Werror -pedantic -Wshadow $(CFLAGS_OPT) $(CFLAGS_PROF) $(CFLAGS_CFI)
ASFLAGS  := -Iinclude -Isrc/kernels/common $(CFLAGS_OPT) $(CFLAGS_PROF)

# Modular source discovery
CORE_SRCS := $(wildcard src/platform/*.c) \
             $(wildcard src/core/*.c) \
             $(wildcard src/formats/*.c) \
             $(wildcard src/runtime/*.c) \
             $(wildcard src/nano/*.c) \
             $(wildcard src/frontier/*.c) \
             $(wildcard src/accel/*.c) \
             $(wildcard src/multimodal/*.c) \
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
else ifeq ($(ASM_ARCH),armv7)
  ARCH_C_SRCS := $(wildcard src/kernels/arm_mcu/*.c) $(wildcard src/kernels/armv7/*.c)
  ARCH_S_SRCS := $(wildcard src/kernels/arm_mcu/*.S) $(wildcard src/kernels/armv7/*.S)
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

CLI_SRCS       := $(wildcard src/cli/*.c)
TEST_SRCS      := $(wildcard tests/test_*.c)
BENCH_SRCS     := $(wildcard benchmarks/bench_*.c)
EXAMPLE_C_SRCS := $(sort $(wildcard examples/*/*.c))
ifeq ($(SHLIB_EXT),dll)
  EXAMPLE_C_SRCS := $(filter-out %/http_server.c,$(EXAMPLE_C_SRCS))
endif
EXAMPLE_CPP_SRCS := $(sort $(wildcard examples/*/*.cpp))
HDR_FILES      := $(wildcard include/asmie/*.h)

LIB_TARGET   := $(BUILD_DIR)/libasmie.a
SHLIB_TARGET := $(BUILD_DIR)/libasmie.$(SHLIB_EXT)
PC_TARGET    := $(BUILD_DIR)/asmie.pc
CLI_TARGET   := $(BUILD_DIR)/asmie-cli
TEST_BINS    := $(patsubst tests/%.c,$(BUILD_DIR)/tests/%,$(TEST_SRCS))
BENCH_BINS   := $(patsubst benchmarks/%.c,$(BUILD_DIR)/benchmarks/%,$(BENCH_SRCS))
EXAMPLE_C_BINS   := $(foreach s,$(EXAMPLE_C_SRCS),$(BUILD_DIR)/examples/$(basename $(notdir $(s))))
EXAMPLE_CPP_BINS := $(foreach s,$(EXAMPLE_CPP_SRCS),$(BUILD_DIR)/examples/$(basename $(notdir $(s))))
EXAMPLE_BINS     := $(EXAMPLE_C_BINS) $(EXAMPLE_CPP_BINS)

.PHONY: all lib shared cli examples test-examples pc install uninstall mcu mcu-nano demo doctor recommend serve audit test bench bench-prove check-headers clean help FORCE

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

$(SHLIB_TARGET): $(SHLIB_OBJS) $(SHLIB_DEPS)
	@if [ "$(BUILD_SHARED)" != "1" ]; then \
		echo "[INFO] Shared library disabled for PROFILE=$(PROFILE) (bare-metal/freestanding)."; \
	elif [ -n "$(SHLIB_OBJS)" ]; then \
		mkdir -p $(dir $@); \
		if [ "$(SHLIB_EXT)" = "so" ]; then \
			$(CC) $(SHLIB_LDFLAGS) $(SHLIB_OBJS) $(LDFLAGS_PROF) -o $(BUILD_DIR)/libasmie.so.$(ASMIE_VERSION); \
			ln -sf libasmie.so.$(ASMIE_VERSION) $(BUILD_DIR)/libasmie.so.$(ASMIE_SOVERSION); \
			ln -sf libasmie.so.$(ASMIE_SOVERSION) $@; \
			echo "[LD]  $(BUILD_DIR)/libasmie.so.$(ASMIE_VERSION) (SONAME libasmie.so.$(ASMIE_SOVERSION))"; \
		else \
			$(CC) $(SHLIB_LDFLAGS) $(SHLIB_OBJS) $(LDFLAGS_PROF) -o $@; \
			echo "[LD]  $@"; \
		fi; \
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
	$(CC) $(CPPFLAGS) $(CFLAGS) $(CLI_SRCS) $(LIB_TARGET) $(EXE_LDFLAGS) $(LDFLAGS_PROF) -o $@
	@echo "[LD]  $@"

# ---- Examples (C99 & C++17) ----
define EXAMPLE_C_RULE
$(BUILD_DIR)/examples/$(basename $(notdir $(1))): $(1) $(LIB_TARGET)
	@mkdir -p $$(dir $$@)
	$$(CC) $$(CPPFLAGS) $$(CFLAGS) -Wshadow $$< $$(LIB_TARGET) $$(EXE_LDFLAGS) $$(LDFLAGS_PROF) -o $$@
	@echo "[EX]  $$@"
endef

define EXAMPLE_CPP_RULE
$(BUILD_DIR)/examples/$(basename $(notdir $(1))): $(1) $(LIB_TARGET)
	@mkdir -p $$(dir $$@)
	$$(CXX) $$(CXXFLAGS) $$< $$(LIB_TARGET) $$(EXE_LDFLAGS) $$(LDFLAGS_PROF) -o $$@
	@echo "[EX]  $$@"
endef

$(foreach s,$(EXAMPLE_C_SRCS),$(eval $(call EXAMPLE_C_RULE,$(s))))
$(foreach s,$(EXAMPLE_CPP_SRCS),$(eval $(call EXAMPLE_CPP_RULE,$(s))))

examples: $(if $(filter 1,$(BUILD_CLI)),$(EXAMPLE_BINS))
	@if [ "$(BUILD_CLI)" != "1" ]; then \
		echo "[INFO] Examples disabled for PROFILE=$(PROFILE) (bare-metal/freestanding)."; \
	elif [ -z "$(EXAMPLE_BINS)" ]; then \
		echo "[INFO] No C/C++ example sources found in examples/."; \
	else \
		echo "[EX]  Built $(words $(EXAMPLE_BINS)) examples into $(BUILD_DIR)/examples/"; \
	fi

# Run all built C/C++, Python, and Node.js WASM examples against temporary models
test-examples: examples $(if $(filter 1,$(BUILD_SHARED)),shared)
	@if [ "$(BUILD_CLI)" != "1" ]; then \
		echo "[INFO] test-examples skipped for PROFILE=$(PROFILE)."; \
		exit 0; \
	fi; \
	set -e; \
	EX_DIR=$$(mktemp -d /tmp/asmie_ex_run_XXXXXX); \
	trap 'rm -rf "$$EX_DIR"' EXIT; \
	echo "=== [EXAMPLES] Generating temporary multi-format models in $$EX_DIR ==="; \
	python3 tools/gen_test_models.py --out-dir "$$EX_DIR" >/dev/null; \
	M_F32="$$EX_DIR/tiny_llama_f32.asmie"; \
	M_Q4="$$EX_DIR/tiny_llama_q4_0.asmie"; \
	M_GGUF="$$EX_DIR/tiny_llama.gguf"; \
	M_TQ="$$EX_DIR/bitnet_tq1_58.asmie"; \
	M_MCU="$$EX_DIR/mcu_micro_llm.asmie"; \
	if [ -x "$(BUILD_DIR)/examples/quickstart" ]; then \
		echo "[EX 01] quickstart"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/quickstart" --model "$$M_GGUF" --prompt "Hello ASMIE" --max-tokens 16 --temp 0; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/chat_repl" ]; then \
		echo "[EX 02] chat_repl (--script)"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/chat_repl" --model "$$M_F32" --sink-len 4 --ring-cap 32 --max-tokens 12 --script "Hello|/stats|Tell me more|/reset|Hi"; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/http_server" ]; then \
		echo "[EX 03] http_server (--selftest)"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/http_server" --model "$$M_F32" --selftest; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/batch_rag" ]; then \
		echo "[EX 04] batch_rag"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/batch_rag" --model "$$M_F32" --query "microcontrollers" --top-k 2 --max-tokens 16; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/speculative_demo" ]; then \
		echo "[EX 05] speculative_demo"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/speculative_demo" --model "$$M_F32" --draft-model "$$M_Q4" --max-tokens 20; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/format_pipeline" ]; then \
		echo "[EX 06] format_pipeline"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/format_pipeline" --model "$$M_GGUF" --compare "$$M_F32"; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/zero_malloc_static" ]; then \
		echo "[EX 07] zero_malloc_static"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/zero_malloc_static" --model "$$M_MCU" --max-tokens 40 --ring-cap 32 --sink-len 4; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/out_of_core_streaming" ]; then \
		echo "[EX 08] out_of_core_streaming"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/out_of_core_streaming" --model "$$M_F32" --max-tokens 16; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/direct_kernels" ]; then \
		echo "[EX 09] direct_kernels"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/direct_kernels" --iters 100; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/concurrent_workers" ]; then \
		echo "[EX 10] concurrent_workers (C++17 RAII)"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/concurrent_workers" --model "$$M_TQ" --workers 4 --max-tokens 16; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/mcp_server" ]; then \
		echo "[EX 13] mcp_server (--selftest)"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/mcp_server" --selftest; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/structured_json" ]; then \
		echo "[EX 14] structured_json"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/structured_json" --model "$$M_F32" --max-tokens 24; \
	fi; \
	for ex_dir in examples/15_* examples/16_* examples/17_* examples/18_*; do \
		[ -d "$$ex_dir" ] || continue; \
		for ex_c in "$$ex_dir"/*.c; do \
			[ -f "$$ex_c" ] || continue; \
			ex_bin="$(BUILD_DIR)/examples/$$(basename "$$ex_c" .c)"; \
			if [ -x "$$ex_bin" ]; then \
				echo "[EX $$(basename "$$ex_dir")] $$(basename "$$ex_bin") (--selftest)"; \
				$(QEMU_RUN) "$$ex_bin" --selftest; \
			fi; \
		done; \
	done; \
	if [ -x "$(BUILD_DIR)/examples/local_rag" ]; then \
		echo "[EX 19] local_rag"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/local_rag" --model "$$M_F32" --selftest; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/multi_tenant_router" ]; then \
		echo "[EX 20] multi_tenant_router"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/multi_tenant_router" --model "$$M_F32" --selftest; \
	fi; \
	if [ -x "$(BUILD_DIR)/examples/edge_cloud_hybrid" ]; then \
		echo "[EX 21] edge_cloud_hybrid"; \
		$(QEMU_RUN) "$(BUILD_DIR)/examples/edge_cloud_hybrid" --model "$$M_F32" --selftest; \
	fi; \
	for ex_dir in examples/23_* examples/24_* examples/25_* examples/26_* examples/27_* examples/28_*; do \
		[ -d "$$ex_dir" ] || continue; \
		for ex_c in "$$ex_dir"/*.c; do \
			[ -f "$$ex_c" ] || continue; \
			ex_bin="$(BUILD_DIR)/examples/$$(basename "$$ex_c" .c)"; \
			if [ -x "$$ex_bin" ]; then \
				echo "[EX $$(basename "$$ex_dir")] $$(basename "$$ex_bin") (--selftest)"; \
				$(QEMU_RUN) "$$ex_bin" --selftest; \
			fi; \
		done; \
	done; \
	if [ -z "$(QEMU)" ] && [ -f "$(SHLIB_TARGET)" ]; then \
		if [ -f examples/11_python_agent_pipeline/quickstart.py ]; then \
			echo "[EX 11a] quickstart.py"; \
			ASMIE_LIB_PATH="$(CURDIR)/$(SHLIB_TARGET)" PYTHONPATH="$(CURDIR)/bindings/python" python3 examples/11_python_agent_pipeline/quickstart.py --model "$$M_F32"; \
		fi; \
		if [ -f examples/11_python_agent_pipeline/streaming_chat.py ]; then \
			echo "[EX 11b] streaming_chat.py"; \
			ASMIE_LIB_PATH="$(CURDIR)/$(SHLIB_TARGET)" PYTHONPATH="$(CURDIR)/bindings/python" python3 examples/11_python_agent_pipeline/streaming_chat.py --model "$$M_F32" --script "Hello|Again"; \
		fi; \
		if [ -f examples/11_python_agent_pipeline/batch_eval_and_export.py ]; then \
			echo "[EX 11c] batch_eval_and_export.py"; \
			ASMIE_LIB_PATH="$(CURDIR)/$(SHLIB_TARGET)" PYTHONPATH="$(CURDIR)/bindings/python" python3 examples/11_python_agent_pipeline/batch_eval_and_export.py --model "$$M_F32" --compare "$$M_GGUF"; \
		fi; \
		if [ -f examples/12_wasm_browser_node/run_wasm_simd.mjs ] && command -v node >/dev/null 2>&1; then \
			echo "[EX 12] run_wasm_simd.mjs (Node.js V8 WASM SIMD128)"; \
			node examples/12_wasm_browser_node/run_wasm_simd.mjs; \
		fi; \
		if [ -f examples/22_ollama_openai_sidecar/asmie_sidecar.py ]; then \
			echo "[EX 22] asmie_sidecar.py (--selftest)"; \
			ASMIE_LIB_PATH="$(CURDIR)/$(SHLIB_TARGET)" ASMIE_CLI_PATH="$(CURDIR)/$(CLI_TARGET)" PYTHONPATH="$(CURDIR)/bindings/python" python3 examples/22_ollama_openai_sidecar/asmie_sidecar.py --model "$$M_F32" --selftest; \
		fi; \
	fi; \
	echo "=== [EXAMPLES] ALL AVAILABLE EXAMPLES PASSED! ==="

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
	            "$(DESTDIR)$(PREFIX)/bin" \
	            "$(DESTDIR)$(PREFIX)/share/asmie"
	@install -m 644 $(HDR_FILES) "$(DESTDIR)$(PREFIX)/include/asmie/"
	@if [ -f "$(LIB_TARGET)" ]; then \
		install -m 644 "$(LIB_TARGET)" "$(DESTDIR)$(PREFIX)/lib/libasmie.a"; \
	fi
	@if [ "$(BUILD_SHARED)" = "1" ] && [ -f "$(SHLIB_TARGET)" ]; then \
		if [ "$(SHLIB_EXT)" = "so" ] && [ -f "$(BUILD_DIR)/libasmie.so.$(ASMIE_VERSION)" ]; then \
			install -m 755 "$(BUILD_DIR)/libasmie.so.$(ASMIE_VERSION)" "$(DESTDIR)$(PREFIX)/lib/libasmie.so.$(ASMIE_VERSION)"; \
			ln -sf "libasmie.so.$(ASMIE_VERSION)" "$(DESTDIR)$(PREFIX)/lib/libasmie.so.$(ASMIE_SOVERSION)"; \
			ln -sf "libasmie.so.$(ASMIE_SOVERSION)" "$(DESTDIR)$(PREFIX)/lib/libasmie.so"; \
		else \
			install -m 755 "$(SHLIB_TARGET)" "$(DESTDIR)$(PREFIX)/lib/libasmie.$(SHLIB_EXT)"; \
		fi; \
		if [ -f "$(BUILD_DIR)/libasmie.dll.a" ]; then \
			install -m 644 "$(BUILD_DIR)/libasmie.dll.a" "$(DESTDIR)$(PREFIX)/lib/libasmie.dll.a"; \
		fi; \
	fi
	@if [ "$(BUILD_CLI)" = "1" ] && [ -f "$(CLI_TARGET)" ]; then \
		install -m 755 "$(CLI_TARGET)" "$(DESTDIR)$(PREFIX)/bin/asmie-cli"; \
	fi
	@if [ -f "examples/22_ollama_openai_sidecar/asmie_sidecar.py" ]; then \
		install -m 755 "examples/22_ollama_openai_sidecar/asmie_sidecar.py" "$(DESTDIR)$(PREFIX)/share/asmie/asmie_sidecar.py"; \
	fi
	@if [ -f "bindings/python/asmie.py" ]; then \
		install -m 644 "bindings/python/asmie.py" "$(DESTDIR)$(PREFIX)/share/asmie/asmie.py"; \
	fi
	@install -m 644 "$(PC_TARGET)" "$(DESTDIR)$(PREFIX)/lib/pkgconfig/asmie.pc"
	@echo "[INSTALL] ASMIE v$(ASMIE_VERSION) installed to $(DESTDIR)$(PREFIX)"

uninstall:
	@rm -f "$(DESTDIR)$(PREFIX)/bin/asmie-cli" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.a" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.so" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.so."* \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.dylib" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.dll" \
	       "$(DESTDIR)$(PREFIX)/lib/libasmie.dll.a" \
	       "$(DESTDIR)$(PREFIX)/lib/pkgconfig/asmie.pc"
	@rm -rf "$(DESTDIR)$(PREFIX)/include/asmie" \
	        "$(DESTDIR)$(PREFIX)/share/asmie"
	@echo "[UNINSTALL] Removed ASMIE from $(DESTDIR)$(PREFIX)"

mcu:
	$(MAKE) -C mcu all size

mcu-nano:
	$(MAKE) -C mcu nano

doctor:
	@if [ -f tools/asmie_up.py ]; then \
		python3 tools/asmie_up.py doctor; \
	else \
		$(MAKE) PROFILE=native cli && ./build/native/asmie-cli --host-features; \
	fi

recommend:
	@if [ -f tools/asmie_up.py ]; then \
		python3 tools/asmie_up.py recommend; \
	else \
		echo "[INFO] tools/asmie_up.py not yet installed."; \
	fi

serve: all
	@if [ -f tools/asmie_up.py ]; then \
		ASMIE_LIB_PATH="$(CURDIR)/$(SHLIB_TARGET)" ASMIE_CLI_PATH="$(CURDIR)/$(CLI_TARGET)" PYTHONPATH="$(CURDIR)/bindings/python" python3 tools/asmie_up.py serve demo-micro; \
	elif [ -f examples/22_ollama_openai_sidecar/asmie_sidecar.py ]; then \
		ASMIE_LIB_PATH="$(CURDIR)/$(SHLIB_TARGET)" ASMIE_CLI_PATH="$(CURDIR)/$(CLI_TARGET)" PYTHONPATH="$(CURDIR)/bindings/python" python3 examples/22_ollama_openai_sidecar/asmie_sidecar.py --selftest; \
	else \
		echo "[INFO] Sidecar server not yet installed."; \
	fi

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

# Deep static & ABI hygiene audit (headers, shellcheck, cppcheck, -fanalyzer, ELF symbols)
audit: check-headers all
	@set -e; \
	AUD_DIR=$$(mktemp -d /tmp/asmie_audit_XXXXXX); \
	trap 'rm -rf "$$AUD_DIR"' EXIT; \
	echo "=== [AUDIT 1/5] Standalone brutal header check (C99 + C++20) ==="; \
	for h in $(notdir $(HDR_FILES)); do \
		printf '#include "asmie/%s"\nint asmie_h_ok(void) { return 0; }\n' "$$h" > "$$AUD_DIR/t.c"; \
		gcc -std=c99 -Wall -Wextra -Werror -pedantic -Wundef -Wshadow -Wconversion -Wsign-conversion -Wstrict-prototypes -Wcast-qual -Iinclude -c "$$AUD_DIR/t.c" -o "$$AUD_DIR/t.o"; \
		g++ -std=c++20 -Wall -Wextra -Werror -pedantic -Wundef -Wshadow -Wconversion -Wsign-conversion -Wcast-qual -Iinclude -x c++ -c "$$AUD_DIR/t.c" -o "$$AUD_DIR/t.o"; \
	done; \
	echo "  [OK] All $(words $(HDR_FILES)) headers passed standalone C99 + C++20 brutal checks"; \
	echo "=== [AUDIT 2/5] ELF binary hardening (RELRO, BIND_NOW, NX, PIE, CFI CET/BTI, 0 TEXTREL, symbols) ==="; \
	if [ "$(UNAME_S)" = "Linux" ] && [ -f "$(SHLIB_TARGET)" ]; then \
		BAD_SYMS=$$(nm -D --defined-only "$(SHLIB_TARGET)" | awk '{print $$3}' | grep -v '^asmie_' | grep -v '^ASMIE_' | grep -v '^$$' || true); \
		if [ -n "$$BAD_SYMS" ]; then \
			echo "[FAIL] Leaked non-ASMIE symbols in $(SHLIB_TARGET): $$BAD_SYMS"; \
			exit 1; \
		fi; \
		readelf -d "$(SHLIB_TARGET)" | grep -q TEXTREL && { echo "[FAIL] TEXTREL in $(SHLIB_TARGET)"; exit 1; } || true; \
		readelf -d "$(SHLIB_TARGET)" | grep -q BIND_NOW || { echo "[FAIL] Missing BIND_NOW in $(SHLIB_TARGET)"; exit 1; }; \
		readelf -Wl "$(SHLIB_TARGET)" | grep -q GNU_RELRO || { echo "[FAIL] Missing GNU_RELRO in $(SHLIB_TARGET)"; exit 1; }; \
		readelf -Wl "$(SHLIB_TARGET)" | awk '/GNU_STACK/{if ($$7 != "RW") exit 1}'; \
		if [ "$(ASM_ARCH)" = "x86_64" ]; then \
			readelf -n "$(SHLIB_TARGET)" | grep -q 'x86 feature:.*IBT.*SHSTK' || { echo "[FAIL] Missing x86-64 CET (IBT, SHSTK) note in $(SHLIB_TARGET)"; exit 1; }; \
		elif [ "$(ASM_ARCH)" = "aarch64" ]; then \
			for obj in $(SHLIB_OBJS); do \
				readelf -n "$$obj" | grep -q 'AArch64 feature:.*BTI' || { echo "[FAIL] Missing AArch64 BTI note in $$obj"; exit 1; }; \
			done; \
		fi; \
		echo "  [OK] $(SHLIB_TARGET): $$(nm -D --defined-only "$(SHLIB_TARGET)" | grep -c ' T ') ASMIE_API symbols, FULL RELRO, NX, CFI, 0 TEXTREL"; \
	fi; \
	if [ "$(UNAME_S)" = "Linux" ] && [ -f "$(CLI_TARGET)" ]; then \
		readelf -h "$(CLI_TARGET)" | grep -q 'Type:[[:space:]]*DYN' || { echo "[FAIL] $(CLI_TARGET) is not PIE (DYN)"; exit 1; }; \
		readelf -d "$(CLI_TARGET)" | grep -q BIND_NOW || { echo "[FAIL] Missing BIND_NOW in $(CLI_TARGET)"; exit 1; }; \
		readelf -Wl "$(CLI_TARGET)" | grep -q GNU_RELRO || { echo "[FAIL] Missing GNU_RELRO in $(CLI_TARGET)"; exit 1; }; \
		readelf -Wl "$(CLI_TARGET)" | awk '/GNU_STACK/{if ($$7 != "RW") exit 1}'; \
		if [ "$(ASM_ARCH)" = "x86_64" ]; then \
			readelf -n "$(CLI_TARGET)" | grep -q 'x86 feature:.*IBT.*SHSTK' || { echo "[FAIL] Missing x86-64 CET (IBT, SHSTK) note in $(CLI_TARGET)"; exit 1; }; \
		elif [ "$(ASM_ARCH)" = "aarch64" ]; then \
			for obj in $(LIB_OBJS); do \
				readelf -n "$$obj" | grep -q 'AArch64 feature:.*BTI' || { echo "[FAIL] Missing AArch64 BTI note in $$obj"; exit 1; }; \
			done; \
		fi; \
		echo "  [OK] $(CLI_TARGET): PIE (DYN), FULL RELRO, BIND_NOW, NX stack, hardware CFI"; \
	fi; \
	echo "=== [AUDIT 3/5] shellcheck ==="; \
	if command -v shellcheck >/dev/null 2>&1; then \
		shellcheck scripts/install.sh scripts/asmie-up tests/test_e2e_dx.sh; \
		echo "  [OK] shellcheck passed"; \
	else \
		echo "  [SKIP] shellcheck not installed"; \
	fi; \
	echo "=== [AUDIT 4/5] cppcheck ==="; \
	if command -v cppcheck >/dev/null 2>&1; then \
		cppcheck -j$$(nproc 2>/dev/null || echo 4) --max-configs=1 --language=c --enable=warning,performance,portability --std=c99 --inline-suppr --error-exitcode=1 --suppress=missingIncludeSystem --suppress=toomanyconfigs -Iinclude -Isrc/kernels/common --quiet src/; \
		echo "  [OK] cppcheck passed"; \
	else \
		echo "  [SKIP] cppcheck not installed"; \
	fi; \
	echo "=== [AUDIT 5/5] gcc -fanalyzer on core/formats/platform/runtime/nano/frontier/accel/multimodal ==="; \
	for f in src/platform/*.c src/core/*.c src/formats/*.c src/runtime/*.c src/nano/*.c src/frontier/*.c src/accel/*.c src/multimodal/*.c; do \
		[ -f "$$f" ] || continue; \
		gcc -std=c99 -O2 -Wall -Wextra -Werror -pedantic -fanalyzer -Iinclude -Isrc/kernels/common -DASMIE_FREESTANDING=0 -DASMIE_MCU=0 -DASMIE_USE_ASM=1 -c "$$f" -o "$$AUD_DIR/a.o"; \
	done; \
	echo "  [OK] gcc -fanalyzer clean across all platform/core/formats/runtime/nano/frontier/accel/multimodal C files"; \
	echo "=== [AUDIT] ALL CHECKS PASSED ==="

$(BUILD_DIR)/tests/%: tests/%.c $(LIB_TARGET)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB_TARGET) $(EXE_LDFLAGS) $(LDFLAGS_PROF) -o $@

$(BUILD_DIR)/benchmarks/%: benchmarks/%.c $(LIB_TARGET)
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(LIB_TARGET) $(EXE_LDFLAGS) $(LDFLAGS_PROF) -o $@

test: $(TEST_BINS)
	@if [ -z "$(TEST_BINS)" ]; then \
		echo "[INFO] No test sources yet."; \
	else \
		for t in $(TEST_BINS); do \
			echo "[RUN] $(QEMU_RUN) $$t"; \
			$(QEMU_RUN) $$t || exit 1; \
		done; \
	fi

bench: $(BENCH_BINS)
	@if [ -z "$(BENCH_BINS)" ]; then \
		echo "[INFO] No benchmark sources yet."; \
	else \
		for b in $(BENCH_BINS); do \
			echo "[BENCH] $(QEMU_RUN) $$b"; \
			$(QEMU_RUN) $$b || exit 1; \
		done; \
	fi

bench-prove: $(BENCH_BINS)
	@if [ ! -f benchmarks/bench_prove.py ]; then \
		echo "[INFO] benchmarks/bench_prove.py not yet installed."; \
		exit 1; \
	fi; \
	python3 benchmarks/bench_prove.py --bench-bin "$(BUILD_DIR)/benchmarks/bench_asmie"

# Strict multi-target ABI & header verification across 9 language/ISA targets (zero repo clutter)
check-headers:
	@set -e; \
	TMP_C=$$(mktemp /tmp/asmie_hdr_check_XXXXXX.c); \
	TMP_N=$$(mktemp /tmp/asmie_nano_hdr_check_XXXXXX.c); \
	TMP_F=$$(mktemp /tmp/asmie_frontier_hdr_check_XXXXXX.c); \
	TMP_A=$$(mktemp /tmp/asmie_accel_hdr_check_XXXXXX.c); \
	TMP_M=$$(mktemp /tmp/asmie_mm_hdr_check_XXXXXX.c); \
	TMP_O=$$(mktemp /tmp/asmie_hdr_check_XXXXXX.o); \
	trap 'rm -f "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M" "$$TMP_O"' EXIT; \
	printf '#include "asmie/asmie.h"\nint asmie_hdr_ok(void) { return ASMIE_VERSION_MAJOR + ASMIE_VERSION_MINOR + (int)sizeof(asmie_kops_t) + (int)sizeof(asmie_nano_hdr_t) + (int)sizeof(asmie_block_mxfp4_t) + (int)sizeof(asmie_lora_file_hdr_t) + (int)sizeof(asmie_sampler_ext_t) + (int)sizeof(asmie_mel_config_t) + (int)asmie_align_up(33U, 64U); }\n' > "$$TMP_C"; \
	printf '#include "asmie/asmie_nano.h"\nint asmie_nano_hdr_ok(void) { return (int)sizeof(asmie_nano_hdr_t) + (int)sizeof(asmie_nano_ctx_t) + (int)asmie_nano_row_bytes(16U, ASMIE_NANO_FMT_TQ2); }\n' > "$$TMP_N"; \
	printf '#include "asmie/asmie_frontier.h"\nint asmie_frontier_hdr_ok(void) { return (int)sizeof(asmie_lora_t) + (int)sizeof(asmie_spec_stats_t) + (int)asmie_dtype_block_bytes(ASMIE_DTYPE_MXFP4); }\n' > "$$TMP_F"; \
	printf '#include "asmie/asmie_accel.h"\nint asmie_accel_hdr_ok(void) { return (int)sizeof(asmie_radix_cfg_t) + (int)sizeof(asmie_adaptive_kv_cfg_t) + (int)sizeof(asmie_sampler_ext_t) + (int)sizeof(asmie_fa2_params_t); }\n' > "$$TMP_A"; \
	printf '#include "asmie/asmie_multimodal.h"\nint asmie_mm_hdr_ok(void) { return (int)sizeof(asmie_mel_config_t) + (int)sizeof(asmie_vision_config_t); }\n' > "$$TMP_M"; \
	echo "[HDR 1/9] Host gcc -std=c99"; \
	for f in "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M"; do gcc -std=c99 -Wall -Wextra -Werror -pedantic -Iinclude -c "$$f" -o "$$TMP_O"; done; \
	echo "[HDR 2/9] Host gcc -std=c11"; \
	for f in "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M"; do gcc -std=c11 -Wall -Wextra -Werror -pedantic -Iinclude -c "$$f" -o "$$TMP_O"; done; \
	echo "[HDR 3/9] Host g++ -std=c++17"; \
	for f in "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M"; do g++ -std=c++17 -Wall -Wextra -Werror -pedantic -Iinclude -x c++ -c "$$f" -o "$$TMP_O"; done; \
	echo "[HDR 4/9] Freestanding gcc -std=c99 -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1"; \
	for f in "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M"; do gcc -std=c99 -Wall -Wextra -Werror -pedantic -ffreestanding -nostdlib -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -Iinclude -c "$$f" -o "$$TMP_O"; done; \
	echo "[HDR 5/9] Cross aarch64-linux-gnu-gcc -std=c99"; \
	for f in "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M"; do aarch64-linux-gnu-gcc -std=c99 -Wall -Wextra -Werror -pedantic -Iinclude -c "$$f" -o "$$TMP_O"; done; \
	echo "[HDR 6/9] Cross arm-linux-gnueabihf-gcc -std=c99 (armv7-a NEON hard-float)"; \
	for f in "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M"; do arm-linux-gnueabihf-gcc -std=c99 -Wall -Wextra -Werror -pedantic -march=armv7-a -mfpu=neon -mfloat-abi=hard -Iinclude -c "$$f" -o "$$TMP_O"; done; \
	echo "[HDR 7/9] Bare-metal MCU arm-none-eabi-gcc (cortex-m4 soft-float)"; \
	for f in "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M"; do arm-none-eabi-gcc -std=c99 -Wall -Wextra -Werror -pedantic -mcpu=cortex-m4 -mthumb -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -Iinclude -c "$$f" -o "$$TMP_O"; done; \
	echo "[HDR 8/9] Bare-metal MCU arm-none-eabi-gcc (cortex-m4f hard-float FPv4-SP)"; \
	for f in "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M"; do arm-none-eabi-gcc -std=c99 -Wall -Wextra -Werror -pedantic -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -Iinclude -c "$$f" -o "$$TMP_O"; done; \
	echo "[HDR 9/9] Bare-metal MCU arm-none-eabi-gcc (cortex-m0plus Thumb-1)"; \
	for f in "$$TMP_C" "$$TMP_N" "$$TMP_F" "$$TMP_A" "$$TMP_M"; do arm-none-eabi-gcc -std=c99 -Wall -Wextra -Werror -pedantic -mcpu=cortex-m0plus -mthumb -ffreestanding -DASMIE_FREESTANDING=1 -DASMIE_MCU=1 -Iinclude -c "$$f" -o "$$TMP_O"; done; \
	echo "[HDR] ALL 9 TARGETS (11 HEADERS) PASSED WITH ZERO WARNINGS!"

clean:
	rm -rf build bindings/rust/target

help:
	@echo "ASMIE v$(ASMIE_VERSION) Build Targets:"
	@echo "  make [PROFILE=native|portable|sanitize|tsan|aarch64|armv7|cortex-m4|cortex-m4f|cortex-m0plus]"
	@echo "  make lib             Static library (libasmie.a)"
	@echo "  make shared          Shared library (libasmie.$(SHLIB_EXT))"
	@echo "  make cli             Standalone CLI (asmie-cli)"
	@echo "  make examples        Build C/C++ examples into $(BUILD_DIR)/examples/"
	@echo "  make test-examples   Run all C/C++/Python/WASM examples live"
	@echo "  make install         Install to PREFIX (default: $(PREFIX))"
	@echo "  make uninstall       Uninstall from PREFIX"
	@echo "  make mcu             Build Cortex-M4/M4F/M0+ firmware & report Flash/SRAM"
	@echo "  make mcu-nano        Build ASMIE-NANO (<2 KB SRAM / <3 KB Flash) firmware"
	@echo "  make doctor          Detect host CPU ISA, RAM, toolchains & health"
	@echo "  make recommend       Recommend best LLM models for this hardware"
	@echo "  make serve           Start OpenAI + Ollama compatible local sidecar"
	@echo "  make demo            1-command build + live micro-LLM inference demo"
	@echo "  make audit           Static analysis + ELF visibility + -fanalyzer"
	@echo "  make check-headers   Verify headers across all 9 language/ISA targets"
	@echo "  make test [QEMU=...] Build & run test suite (supports QEMU runner)"
	@echo "  make bench [QEMU=..] Build & run benchmarks"
	@echo "  make bench-prove     Run live hardware roofline & head-to-head proof suite"
	@echo "  make clean           Remove build/"

-include $(LIB_OBJS:.o=.d) $(SHLIB_OBJS:.o=.d)
