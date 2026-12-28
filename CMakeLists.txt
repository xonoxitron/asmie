cmake_minimum_required(VERSION 3.18)

project(asmie
    VERSION 0.5.0
    DESCRIPTION "ASMIE - Pure Cross-Platform Assembly LLM Inference Engine"
    LANGUAGES C ASM
)

include(GNUInstallDirs)
include(CheckLanguage)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# ============================================================================
# Build Profile & Feature Options
# ============================================================================

option(ASMIE_USE_ASM        "Enable hand-written assembly microkernels" ON)
option(ASMIE_FREESTANDING   "Build in freestanding mode (no libc dependencies)" OFF)
option(ASMIE_MCU            "Build for bare-metal microcontroller SRAM/Flash profile" OFF)
option(ASMIE_CORTEX_M4F     "Enable Cortex-M4F hard-float FPv4-SP flags (requires ASMIE_MCU)" OFF)
option(ASMIE_BUILD_SHARED   "Build shared library (libasmie.so/.dylib/.dll)" ON)
option(ASMIE_BUILD_CLI      "Build asmie-cli executable" ON)
option(ASMIE_BUILD_EXAMPLES "Build C and C++ examples in examples/" ON)
option(ASMIE_BUILD_TESTS    "Build unit & numerical verification tests" ON)
option(ASMIE_BUILD_BENCHES  "Build microkernel & throughput benchmarks" ON)
option(ASMIE_SANITIZE       "Enable AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
option(ASMIE_TSAN           "Enable ThreadSanitizer (-fsanitize=thread)" OFF)

if(ASMIE_SANITIZE AND ASMIE_TSAN)
    message(FATAL_ERROR "ASMIE_SANITIZE and ASMIE_TSAN cannot be enabled simultaneously.")
endif()

if(ASMIE_CORTEX_M4F)
    set(ASMIE_MCU ON CACHE BOOL "" FORCE)
endif()

if(ASMIE_MCU OR ASMIE_FREESTANDING)
    set(ASMIE_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(ASMIE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
endif()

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
elseif(ASMIE_MCU OR ASMIE_PROC_LOWER MATCHES "^cortex-m")
    set(ASMIE_ARCH_DIR "arm_mcu")
elseif(ASMIE_PROC_LOWER MATCHES "^(x86_64|amd64)$")
    set(ASMIE_ARCH_DIR "x86_64")
elseif(ASMIE_PROC_LOWER MATCHES "^(aarch64|arm64)$")
    set(ASMIE_ARCH_DIR "aarch64")
elseif(ASMIE_PROC_LOWER MATCHES "^(armv7|armhf|arm)")
    set(ASMIE_ARCH_DIR "armv7")
elseif(ASMIE_PROC_LOWER MATCHES "^riscv")
    set(ASMIE_ARCH_DIR "riscv")
elseif(ASMIE_PROC_LOWER MATCHES "^wasm")
    set(ASMIE_ARCH_DIR "wasm")
else()
    set(ASMIE_ARCH_DIR "portable")
endif()

# Hardware CFI compiler flag (strictly hosted ELF x86_64 CET / AArch64 BTI;
# never applied to freestanding, MCU, Win64, macOS, ARMv7, or RISC-V).
set(ASMIE_ELF_CFI_FLAG "")
if(UNIX AND NOT APPLE AND NOT ASMIE_FREESTANDING AND NOT ASMIE_MCU)
    if(ASMIE_PROC_LOWER MATCHES "^(x86_64|amd64)$")
        set(ASMIE_ELF_CFI_FLAG "-fcf-protection=full")
    elseif(ASMIE_PROC_LOWER MATCHES "^(aarch64|arm64)$")
        set(ASMIE_ELF_CFI_FLAG "-mbranch-protection=bti")
    endif()
endif()

message(STATUS "ASMIE v${PROJECT_VERSION} | arch=${ASMIE_ARCH_DIR} | asm=${ASMIE_USE_ASM} | shared=${ASMIE_BUILD_SHARED} | examples=${ASMIE_BUILD_EXAMPLES} | freestanding=${ASMIE_FREESTANDING} | mcu=${ASMIE_MCU}")

# ============================================================================
# Public Headers Interface Target (Always Available)
# ============================================================================

add_library(asmie_headers INTERFACE)
target_include_directories(asmie_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_definitions(asmie_headers INTERFACE
    ASMIE_USE_ASM=$<BOOL:${ASMIE_USE_ASM}>
    ASMIE_FREESTANDING=$<BOOL:${ASMIE_FREESTANDING}>
    ASMIE_MCU=$<BOOL:${ASMIE_MCU}>
)

# ============================================================================
# Helper Function: Apply Uniform Flags & Dependencies to Static/Shared Targets
# ============================================================================

function(asmie_configure_lib_target target_name)
    target_link_libraries(${target_name} PUBLIC asmie_headers)
    target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/common")

    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target_name} PRIVATE
            $<$<COMPILE_LANGUAGE:C>:-Wall -Wextra -Werror -pedantic>
        )
        if(ASMIE_FREESTANDING)
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:C>:-ffreestanding -fno-builtin>
            )
        endif()
        if(ASMIE_CORTEX_M4F)
            target_compile_options(${target_name} PRIVATE
                -Os -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard
                -ffunction-sections -fdata-sections
            )
        elseif(ASMIE_MCU)
            target_compile_options(${target_name} PRIVATE -Os -ffunction-sections -fdata-sections)
        elseif(ASMIE_SANITIZE)
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:C>:-O1 -g3 -fsanitize=address,undefined -fno-omit-frame-pointer -fstack-protector-strong -fvisibility=hidden>
                $<$<COMPILE_LANGUAGE:ASM>:-O1 -g3>
            )
            target_link_options(${target_name} PUBLIC -fsanitize=address,undefined)
        elseif(ASMIE_TSAN)
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:C>:-O1 -g3 -fsanitize=thread -fno-omit-frame-pointer -fstack-protector-strong -fvisibility=hidden>
                $<$<COMPILE_LANGUAGE:ASM>:-O1 -g3>
            )
            target_link_options(${target_name} PUBLIC -fsanitize=thread)
        else()
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:C>:-O3 -fstack-protector-strong -fvisibility=hidden -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2>
                $<$<COMPILE_LANGUAGE:ASM>:-O3>
            )
        endif()
        if(ASMIE_ELF_CFI_FLAG)
            target_compile_options(${target_name} PRIVATE
                $<$<COMPILE_LANGUAGE:C>:${ASMIE_ELF_CFI_FLAG}>
            )
        endif()
    elseif(MSVC)
        target_compile_options(${target_name} PRIVATE /W4)
    endif()

    if(NOT ASMIE_FREESTANDING)
        find_package(Threads QUIET)
        if(Threads_FOUND)
            target_link_libraries(${target_name} PUBLIC Threads::Threads)
        endif()
        if(UNIX AND NOT APPLE)
            target_link_libraries(${target_name} PUBLIC m)
        endif()
    endif()
endfunction()

# ============================================================================
# Core Static (`asmie`) & Optional Shared (`asmie_shared`) Libraries
# ============================================================================

file(GLOB ASMIE_CORE_SRCS CONFIGURE_DEPENDS
    "src/platform/*.c"
    "src/core/*.c"
    "src/formats/*.c"
    "src/runtime/*.c"
    "src/nano/*.c"
    "src/frontier/*.c"
    "src/accel/*.c"
    "src/multimodal/*.c"
    "src/kernels/common/*.c"
    "src/kernels/portable/*.c"
)

set(ASMIE_ARCH_SRCS "")
if(ASMIE_ARCH_DIR STREQUAL "armv7")
    file(GLOB ASMIE_ARM_MCU_C CONFIGURE_DEPENDS "src/kernels/arm_mcu/*.c")
    file(GLOB ASMIE_ARM_MCU_S CONFIGURE_DEPENDS "src/kernels/arm_mcu/*.S")
    file(GLOB ASMIE_ARMV7_C   CONFIGURE_DEPENDS "src/kernels/armv7/*.c")
    file(GLOB ASMIE_ARMV7_S   CONFIGURE_DEPENDS "src/kernels/armv7/*.S")
    list(APPEND ASMIE_ARCH_SRCS ${ASMIE_ARM_MCU_C} ${ASMIE_ARM_MCU_S} ${ASMIE_ARMV7_C} ${ASMIE_ARMV7_S})
elseif(NOT ASMIE_ARCH_DIR STREQUAL "portable")
    file(GLOB ASMIE_ARCH_C_SRCS CONFIGURE_DEPENDS "src/kernels/${ASMIE_ARCH_DIR}/*.c")
    file(GLOB ASMIE_ARCH_S_SRCS CONFIGURE_DEPENDS "src/kernels/${ASMIE_ARCH_DIR}/*.S")
    list(APPEND ASMIE_ARCH_SRCS ${ASMIE_ARCH_C_SRCS} ${ASMIE_ARCH_S_SRCS})
endif()

set(ASMIE_LIB_SRCS ${ASMIE_CORE_SRCS} ${ASMIE_ARCH_SRCS})
set(ASMIE_INSTALL_TARGETS "")

if(ASMIE_LIB_SRCS)
    add_library(asmie STATIC ${ASMIE_LIB_SRCS})
    asmie_configure_lib_target(asmie)
    if(NOT ASMIE_FREESTANDING AND NOT ASMIE_MCU)
        set_target_properties(asmie PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endif()
    list(APPEND ASMIE_INSTALL_TARGETS asmie)

    if(ASMIE_BUILD_SHARED)
        add_library(asmie_shared SHARED ${ASMIE_LIB_SRCS})
        asmie_configure_lib_target(asmie_shared)
        target_compile_definitions(asmie_shared PRIVATE ASMIE_SHARED_BUILD=1)
        set_target_properties(asmie_shared PROPERTIES
            OUTPUT_NAME asmie
            VERSION ${PROJECT_VERSION}
            SOVERSION 0
            POSITION_INDEPENDENT_CODE ON
            C_VISIBILITY_PRESET hidden
            VISIBILITY_INLINES_HIDDEN ON
        )
        if(UNIX AND NOT APPLE)
            target_link_options(asmie_shared PRIVATE
                -Wl,-z,relro,-z,now,-z,noexecstack
            )
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pkg/libasmie.map")
                target_link_options(asmie_shared PRIVATE
                    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/pkg/libasmie.map"
                )
                set_target_properties(asmie_shared PROPERTIES
                    LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/pkg/libasmie.map"
                )
            endif()
        endif()
        if(WIN32 AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pkg/libasmie.def")
            target_sources(asmie_shared PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/pkg/libasmie.def")
        endif()
        list(APPEND ASMIE_INSTALL_TARGETS asmie_shared)
    endif()

    # Helper to apply ELF PIE + Full RELRO + NX stack + hardware CFI to hosted executables
    function(asmie_harden_exe target_name)
        set_target_properties(${target_name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
        if(UNIX AND NOT APPLE AND CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
            target_link_options(${target_name} PRIVATE -pie -Wl,-z,relro,-z,now,-z,noexecstack)
            if(ASMIE_ELF_CFI_FLAG)
                target_compile_options(${target_name} PRIVATE
                    $<$<COMPILE_LANGUAGE:C>:${ASMIE_ELF_CFI_FLAG}>
                    $<$<COMPILE_LANGUAGE:CXX>:${ASMIE_ELF_CFI_FLAG}>
                )
            endif()
        endif()
    endfunction()

    # CLI Executable (links static libasmie for zero runtime path issues)
    file(GLOB ASMIE_CLI_SRCS CONFIGURE_DEPENDS "src/cli/*.c")
    if(ASMIE_BUILD_CLI AND ASMIE_CLI_SRCS)
        add_executable(asmie-cli ${ASMIE_CLI_SRCS})
        target_link_libraries(asmie-cli PRIVATE asmie)
        asmie_harden_exe(asmie-cli)
        list(APPEND ASMIE_INSTALL_TARGETS asmie-cli)
    endif()

    # Examples (C99 & C++17)
    if(ASMIE_BUILD_EXAMPLES)
        file(GLOB ASMIE_EXAMPLE_C_SRCS CONFIGURE_DEPENDS "examples/*/*.c")
        foreach(ex_src ${ASMIE_EXAMPLE_C_SRCS})
            get_filename_component(ex_name ${ex_src} NAME_WE)
            if(WIN32 AND ex_name STREQUAL "http_server")
                message(STATUS "ASMIE: skipping POSIX-only http_server example on Windows.")
                continue()
            endif()
            add_executable(asmie_ex_${ex_name} ${ex_src})
            set_target_properties(asmie_ex_${ex_name} PROPERTIES
                OUTPUT_NAME ${ex_name}
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/examples"
            )
            target_link_libraries(asmie_ex_${ex_name} PRIVATE asmie)
            asmie_harden_exe(asmie_ex_${ex_name})
            if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(asmie_ex_${ex_name} PRIVATE -Wall -Wextra -Werror -pedantic -Wshadow)
            endif()
        endforeach()

        file(GLOB ASMIE_EXAMPLE_CPP_SRCS CONFIGURE_DEPENDS "examples/*/*.cpp")
        if(ASMIE_EXAMPLE_CPP_SRCS)
            check_language(CXX)
            if(CMAKE_CXX_COMPILER)
                enable_language(CXX)
                foreach(ex_src ${ASMIE_EXAMPLE_CPP_SRCS})
                    get_filename_component(ex_name ${ex_src} NAME_WE)
                    add_executable(asmie_ex_${ex_name} ${ex_src})
                    set_target_properties(asmie_ex_${ex_name} PROPERTIES
                        OUTPUT_NAME ${ex_name}
                        CXX_STANDARD 17
                        CXX_STANDARD_REQUIRED ON
                        CXX_EXTENSIONS OFF
                        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/examples"
                    )
                    target_include_directories(asmie_ex_${ex_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/bindings/cpp")
                    target_link_libraries(asmie_ex_${ex_name} PRIVATE asmie)
                    asmie_harden_exe(asmie_ex_${ex_name})
                    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                        target_compile_options(asmie_ex_${ex_name} PRIVATE -Wall -Wextra -Werror -pedantic -Wshadow)
                    endif()
                endforeach()
            else()
                message(STATUS "ASMIE: CXX compiler not available; skipping C++ examples.")
            endif()
        endif()
    endif()

    # Unit & Numerical Verification Tests
    if(ASMIE_BUILD_TESTS)
        enable_testing()
        file(GLOB ASMIE_TEST_SRCS CONFIGURE_DEPENDS "tests/test_*.c")
        foreach(test_src ${ASMIE_TEST_SRCS})
            get_filename_component(test_name ${test_src} NAME_WE)
            add_executable(${test_name} ${test_src})
            target_link_libraries(${test_name} PRIVATE asmie)
            asmie_harden_exe(${test_name})
            add_test(NAME ${test_name}
                COMMAND ${test_name}
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            )
        endforeach()
    endif()

    # Benchmarks
    if(ASMIE_BUILD_BENCHES)
        file(GLOB ASMIE_BENCH_SRCS CONFIGURE_DEPENDS "benchmarks/bench_*.c")
        foreach(bench_src ${ASMIE_BENCH_SRCS})
            get_filename_component(bench_name ${bench_src} NAME_WE)
            add_executable(${bench_name} ${bench_src})
            target_link_libraries(${bench_name} PRIVATE asmie)
            asmie_harden_exe(${bench_name})
        endforeach()
    endif()
else()
    message(STATUS "ASMIE: headers-only tree detected; `asmie_headers` INTERFACE target configured.")
endif()

# ============================================================================
# pkg-config Generation & Install Rules
# ============================================================================

set(ASMIE_PREFIX "${CMAKE_INSTALL_PREFIX}")
set(ASMIE_VERSION "${PROJECT_VERSION}")
if(ASMIE_FREESTANDING OR WIN32)
    set(ASMIE_LIBS_PRIVATE "")
elseif(APPLE)
    set(ASMIE_LIBS_PRIVATE "-lpthread")
else()
    set(ASMIE_LIBS_PRIVATE "-lm -lpthread")
endif()

configure_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/pkg/asmie.pc.in"
    "${CMAKE_CURRENT_BINARY_DIR}/asmie.pc"
    @ONLY
)

if(ASMIE_INSTALL_TARGETS)
    install(TARGETS ${ASMIE_INSTALL_TARGETS}
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    )
endif()

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/asmie"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    FILES_MATCHING PATTERN "*.h"
)

install(FILES "${CMAKE_CURRENT_BINARY_DIR}/asmie.pc"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
)

if(NOT ASMIE_MCU AND NOT ASMIE_FREESTANDING)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/22_ollama_openai_sidecar/asmie_sidecar.py")
        install(PROGRAMS "${CMAKE_CURRENT_SOURCE_DIR}/examples/22_ollama_openai_sidecar/asmie_sidecar.py"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/asmie"
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/asmie.py")
        install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/bindings/python/asmie.py"
            DESTINATION "${CMAKE_INSTALL_DATADIR}/asmie"
        )
    endif()
endif()
