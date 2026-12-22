cmake_minimum_required(VERSION 3.18)

project(asmie
    VERSION 0.1.0
    DESCRIPTION "ASMIE - Pure Cross-Platform Assembly LLM Inference Engine"
    LANGUAGES C ASM
)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# ============================================================================
# Build Profile & Feature Options
# ============================================================================

option(ASMIE_USE_ASM        "Enable hand-written assembly microkernels" ON)
option(ASMIE_FREESTANDING   "Build in freestanding mode (no libc dependencies)" OFF)
option(ASMIE_MCU            "Build for bare-metal microcontroller SRAM/Flash profile" OFF)
option(ASMIE_BUILD_CLI      "Build asmie-cli executable" ON)
option(ASMIE_BUILD_TESTS    "Build unit & numerical verification tests" ON)
option(ASMIE_BUILD_BENCHES  "Build microkernel & throughput benchmarks" ON)
option(ASMIE_SANITIZE       "Enable AddressSanitizer + UndefinedBehaviorSanitizer" OFF)

if(ASMIE_MCU)
    set(ASMIE_FREESTANDING ON CACHE BOOL "" FORCE)
    set(ASMIE_BUILD_CLI OFF CACHE BOOL "" FORCE)
    set(ASMIE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(ASMIE_BUILD_BENCHES OFF CACHE BOOL "" FORCE)
endif()

# ============================================================================
# Target Architecture Resolution
# ============================================================================

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" ASMIE_PROC_LOWER)

if(NOT ASMIE_USE_ASM)
    set(ASMIE_ARCH_DIR "portable")
elseif(ASMIE_MCU OR ASMIE_PROC_LOWER MATCHES "^(cortex-m|arm)$")
    set(ASMIE_ARCH_DIR "arm_mcu")
elseif(ASMIE_PROC_LOWER MATCHES "^(x86_64|amd64)$")
    set(ASMIE_ARCH_DIR "x86_64")
elseif(ASMIE_PROC_LOWER MATCHES "^(aarch64|arm64)$")
    set(ASMIE_ARCH_DIR "aarch64")
elseif(ASMIE_PROC_LOWER MATCHES "^riscv")
    set(ASMIE_ARCH_DIR "riscv")
elseif(ASMIE_PROC_LOWER MATCHES "^wasm")
    set(ASMIE_ARCH_DIR "wasm")
else()
    set(ASMIE_ARCH_DIR "portable")
endif()

message(STATUS "ASMIE v${PROJECT_VERSION} | arch=${ASMIE_ARCH_DIR} | asm=${ASMIE_USE_ASM} | freestanding=${ASMIE_FREESTANDING} | mcu=${ASMIE_MCU}")

# ============================================================================
# Public Headers Interface Target (Always Available, Even Before Phase 2 Sources)
# ============================================================================

add_library(asmie_headers INTERFACE)
target_include_directories(asmie_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_definitions(asmie_headers INTERFACE
    ASMIE_USE_ASM=$<BOOL:${ASMIE_USE_ASM}>
    ASMIE_FREESTANDING=$<BOOL:${ASMIE_FREESTANDING}>
    ASMIE_MCU=$<BOOL:${ASMIE_MCU}>
)

# ============================================================================
# Core Static Library (`asmie`)
# ============================================================================

file(GLOB ASMIE_CORE_SRCS CONFIGURE_DEPENDS
    "src/platform/*.c"
    "src/core/*.c"
    "src/formats/*.c"
    "src/runtime/*.c"
    "src/kernels/common/*.c"
    "src/kernels/portable/*.c"
)

set(ASMIE_ARCH_SRCS "")
if(NOT ASMIE_ARCH_DIR STREQUAL "portable")
    file(GLOB ASMIE_ARCH_C_SRCS CONFIGURE_DEPENDS "src/kernels/${ASMIE_ARCH_DIR}/*.c")
    file(GLOB ASMIE_ARCH_S_SRCS CONFIGURE_DEPENDS "src/kernels/${ASMIE_ARCH_DIR}/*.S")
    list(APPEND ASMIE_ARCH_SRCS ${ASMIE_ARCH_C_SRCS} ${ASMIE_ARCH_S_SRCS})
endif()

set(ASMIE_LIB_SRCS ${ASMIE_CORE_SRCS} ${ASMIE_ARCH_SRCS})

if(ASMIE_LIB_SRCS)
    add_library(asmie STATIC ${ASMIE_LIB_SRCS})
    target_link_libraries(asmie PUBLIC asmie_headers)
    target_include_directories(asmie PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common")

    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(asmie PRIVATE
            $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -Werror -pedantic>
        )
        if(ASMIE_FREESTANDING)
            target_compile_options(asmie PRIVATE
                $<$<COMPILE_LANGUAGE:C>:-ffreestanding -fno-builtin>
            )
        endif()
        if(ASMIE_MCU)
            target_compile_options(asmie PRIVATE -Os -ffunction-sections -fdata-sections)
        elseif(ASMIE_SANITIZE)
            target_compile_options(asmie PRIVATE -O1 -g3 -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(asmie PUBLIC -fsanitize=address,undefined)
        else()
            target_compile_options(asmie PRIVATE -O3)
        endif()
    endif()

    if(NOT ASMIE_FREESTANDING)
        find_package(Threads QUIET)
        if(Threads_FOUND)
            target_link_libraries(asmie PUBLIC Threads::Threads)
        endif()
        if(UNIX AND NOT APPLE)
            target_link_libraries(asmie PUBLIC m)
        endif()
    endif()

    # CLI Executable
    file(GLOB ASMIE_CLI_SRCS CONFIGURE_DEPENDS "src/cli/*.c")
    if(ASMIE_BUILD_CLI AND ASMIE_CLI_SRCS)
        add_executable(asmie-cli ${ASMIE_CLI_SRCS})
        target_link_libraries(asmie-cli PRIVATE asmie)
    endif()

    # Unit & Numerical Verification Tests
    if(ASMIE_BUILD_TESTS)
        enable_testing()
        file(GLOB ASMIE_TEST_SRCS CONFIGURE_DEPENDS "tests/test_*.c")
        foreach(test_src ${ASMIE_TEST_SRCS})
            get_filename_component(test_name ${test_src} NAME_WE)
            add_executable(${test_name} ${test_src})
            target_link_libraries(${test_name} PRIVATE asmie)
            add_test(NAME ${test_name} COMMAND ${test_name})
        endforeach()
    endif()

    # Benchmarks
    if(ASMIE_BUILD_BENCHES)
        file(GLOB ASMIE_BENCH_SRCS CONFIGURE_DEPENDS "benchmarks/bench_*.c")
        foreach(bench_src ${ASMIE_BENCH_SRCS})
            get_filename_component(bench_name ${bench_src} NAME_WE)
            add_executable(${bench_name} ${bench_src})
            target_link_libraries(${bench_name} PRIVATE asmie)
        endforeach()
    endif()
else()
    message(STATUS "ASMIE: headers-only tree detected; `asmie_headers` INTERFACE target configured.")
endif()
