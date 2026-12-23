/* ============================================================================
 * ASMIE (Assembly Inference Engine) - Universal Cross-Platform Assembly Macros
 * File: src/kernels/common/asm_macros.inc
 *
 * Portable GAS / Clang-IAS preprocessor + macro header for:
 *   - Object formats : ELF (Linux/*BSD/Android/bare-metal), Mach-O (macOS/iOS),
 *                      PE-COFF (Windows x64 / MinGW / Clang-CL)
 *   - Architectures  : x86_64 (SysV AMD64 + Win64, SSE2/AVX2/FMA/F16C/AVX-512)
 *                      AArch64 (AAPCS64, NEON/DotProd/I8MM/FP16/SVE2, BTI)
 *                      ARM32 / Cortex-M (ARMv6-M M0+, ARMv7E-M M4/M7 DSP,
 *                                        ARMv8.1-M M55/M85 MVE Helium)
 *                      RISC-V (RV64GC / RV32IM + RVV 1.0 VLA)
 *
 * Usage in every .S kernel file:
 *   #include "../common/asm_macros.inc"
 *   ASMIE_FILE_HEADER
 *   ...
 *   ASMIE_FUNC_BEGIN asmie_gemv_f32_avx2
 *       ASMIE_X64_PROLOGUE 5, 2, 10, 1, 0
 *       ...
 *       ASMIE_X64_EPILOGUE 2, 10, 1, 0
 *   ASMIE_FUNC_END asmie_gemv_f32_avx2
 *   ASMIE_FILE_FOOTER
 * ============================================================================ */

#ifndef ASMIE_ASM_MACROS_INC
#define ASMIE_ASM_MACROS_INC

/* ----------------------------------------------------------------------------
 * 1. Binary Format, OS, ABI, and Pointer Width Detection
 * ---------------------------------------------------------------------------- */

#if defined(__APPLE__)
#  define ASMIE_OBJ_MACHO 1
#  define ASMIE_OBJ_COFF  0
#  define ASMIE_OBJ_ELF   0
#elif defined(_WIN32) || defined(__CYGWIN__) || defined(__MINGW32__) || defined(__MINGW64__)
#  define ASMIE_OBJ_MACHO 0
#  define ASMIE_OBJ_COFF  1
#  define ASMIE_OBJ_ELF   0
#else
#  define ASMIE_OBJ_MACHO 0
#  define ASMIE_OBJ_COFF  0
#  define ASMIE_OBJ_ELF   1
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
#  define ASMIE_ARCH_X86_64  1
#  define ASMIE_ARCH_AARCH64 0
#  define ASMIE_ARCH_ARM32   0
#  define ASMIE_ARCH_RISCV   0
#  define ASMIE_PTR_SIZE     8
#  if ASMIE_OBJ_COFF
#    define ASMIE_ABI_WIN64  1
#    define ASMIE_ABI_SYSV   0
#  else
#    define ASMIE_ABI_WIN64  0
#    define ASMIE_ABI_SYSV   1
#  endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#  define ASMIE_ARCH_X86_64  0
#  define ASMIE_ARCH_AARCH64 1
#  define ASMIE_ARCH_ARM32   0
#  define ASMIE_ARCH_RISCV   0
#  define ASMIE_PTR_SIZE     8
#elif defined(__arm__) || defined(__thumb__) || defined(_M_ARM)
#  define ASMIE_ARCH_X86_64  0
#  define ASMIE_ARCH_AARCH64 0
#  define ASMIE_ARCH_ARM32   1
#  define ASMIE_ARCH_RISCV   0
#  define ASMIE_PTR_SIZE     4
#elif defined(__riscv)
#  define ASMIE_ARCH_X86_64  0
#  define ASMIE_ARCH_AARCH64 0
#  define ASMIE_ARCH_ARM32   0
#  define ASMIE_ARCH_RISCV   1
#  if defined(__riscv_xlen) && (__riscv_xlen == 64)
#    define ASMIE_PTR_SIZE   8
#  else
#    define ASMIE_PTR_SIZE   4
#  endif
#else
#  define ASMIE_ARCH_X86_64  0
#  define ASMIE_ARCH_AARCH64 0
#  define ASMIE_ARCH_ARM32   0
#  define ASMIE_ARCH_RISCV   0
#  if defined(__LP64__) || defined(_WIN64)
#    define ASMIE_PTR_SIZE   8
#  else
#    define ASMIE_PTR_SIZE   4
#  endif
#endif

/* ----------------------------------------------------------------------------
 * 2. Compile-Time ISA Feature Guards
 *    Note: On x86_64 and AArch64, multi-ISA kernel files are compiled once and
 *    runtime-dispatched via CPUID / HWCAP; these macros reflect compiler flags
 *    or explicit overrides (e.g. -DASMIE_BUILD_AVX512=1).
 * ---------------------------------------------------------------------------- */

#if ASMIE_ARCH_X86_64
#  ifdef __SSE2__
#    define ASMIE_HAVE_SSE2 1
#  else
#    define ASMIE_HAVE_SSE2 1 /* Mandatory on x86_64 */
#  endif
#  ifdef __SSSE3__
#    define ASMIE_HAVE_SSSE3 1
#  else
#    define ASMIE_HAVE_SSSE3 0
#  endif
#  ifdef __SSE4_1__
#    define ASMIE_HAVE_SSE41 1
#  else
#    define ASMIE_HAVE_SSE41 0
#  endif
#  ifdef __AVX__
#    define ASMIE_HAVE_AVX 1
#  else
#    define ASMIE_HAVE_AVX 0
#  endif
#  ifdef __AVX2__
#    define ASMIE_HAVE_AVX2 1
#  else
#    define ASMIE_HAVE_AVX2 0
#  endif
#  ifdef __FMA__
#    define ASMIE_HAVE_FMA 1
#  else
#    define ASMIE_HAVE_FMA 0
#  endif
#  ifdef __F16C__
#    define ASMIE_HAVE_F16C 1
#  else
#    define ASMIE_HAVE_F16C 0
#  endif
#  if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#    define ASMIE_HAVE_AVX512 1
#  else
#    define ASMIE_HAVE_AVX512 0
#  endif
#  ifdef __AVX512VNNI__
#    define ASMIE_HAVE_AVX512VNNI 1
#  else
#    define ASMIE_HAVE_AVX512VNNI 0
#  endif
#  ifdef __AVX512BF16__
#    define ASMIE_HAVE_AVX512BF16 1
#  else
#    define ASMIE_HAVE_AVX512BF16 0
#  endif
#  ifdef __AVX512FP16__
#    define ASMIE_HAVE_AVX512FP16 1
#  else
#    define ASMIE_HAVE_AVX512FP16 0
#  endif
#endif

#if ASMIE_ARCH_AARCH64
#  define ASMIE_HAVE_NEON 1 /* Mandatory on AArch64 */
#  ifdef __ARM_FEATURE_DOTPROD
#    define ASMIE_HAVE_DOTPROD 1
#  else
#    define ASMIE_HAVE_DOTPROD 0
#  endif
#  ifdef __ARM_FEATURE_MATMUL_INT8
#    define ASMIE_HAVE_I8MM 1
#  else
#    define ASMIE_HAVE_I8MM 0
#  endif
#  ifdef __ARM_FEATURE_FP16_VECTOR_ARITHMETIC
#    define ASMIE_HAVE_FP16 1
#  else
#    define ASMIE_HAVE_FP16 0
#  endif
#  ifdef __ARM_FEATURE_SVE2
#    define ASMIE_HAVE_SVE2 1
#  else
#    define ASMIE_HAVE_SVE2 0
#  endif
#  ifdef __ARM_FEATURE_BTI_DEFAULT
#    define ASMIE_HAVE_BTI 1
#  else
#    define ASMIE_HAVE_BTI 0
#  endif
#endif

#if ASMIE_ARCH_ARM32
#  if defined(__ARM_ARCH_6M__) || (defined(__ARM_ARCH) && (__ARM_ARCH == 6) && !defined(__thumb2__))
#    define ASMIE_HAVE_ARM_V6M 1
#  else
#    define ASMIE_HAVE_ARM_V6M 0
#  endif
#  ifdef __thumb2__
#    define ASMIE_HAVE_THUMB2 1
#  else
#    define ASMIE_HAVE_THUMB2 0
#  endif
#  if defined(__ARM_FEATURE_DSP) || defined(__ARM_FEATURE_SIMD32)
#    define ASMIE_HAVE_ARM_DSP 1
#  else
#    define ASMIE_HAVE_ARM_DSP 0
#  endif
#  if defined(__VFP_FP__) && !defined(__SOFTFP__)
#    define ASMIE_HAVE_ARM_FPU 1
#  else
#    define ASMIE_HAVE_ARM_FPU 0
#  endif
#  ifdef __ARM_PCS_VFP
#    define ASMIE_HAVE_ARM_HARDFP 1
#  else
#    define ASMIE_HAVE_ARM_HARDFP 0
#  endif
#  if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE > 0)
#    define ASMIE_HAVE_ARM_MVE 1
#  else
#    define ASMIE_HAVE_ARM_MVE 0
#  endif
#endif

#if ASMIE_ARCH_RISCV
#  if defined(__riscv_xlen) && (__riscv_xlen == 64)
#    define ASMIE_HAVE_RV64 1
#    define ASMIE_HAVE_RV32 0
#  else
#    define ASMIE_HAVE_RV64 0
#    define ASMIE_HAVE_RV32 1
#  endif
#  if defined(__riscv_flen) && (__riscv_flen >= 32)
#    define ASMIE_HAVE_RV_F 1
#  else
#    define ASMIE_HAVE_RV_F 0
#  endif
#  if defined(__riscv_float_abi_single) || defined(__riscv_float_abi_double)
#    define ASMIE_HAVE_RV_HARDFP 1
#  else
#    define ASMIE_HAVE_RV_HARDFP 0
#  endif
#  ifdef __riscv_vector
#    define ASMIE_HAVE_RVV 1
#  else
#    define ASMIE_HAVE_RVV 0
#  endif
#endif

/* ----------------------------------------------------------------------------
 * 3. Symbol Decoration, Local Labels, Sections, Alignment & Non-Exec Stack
 * ---------------------------------------------------------------------------- */

#if ASMIE_OBJ_MACHO
#  define ASMIE_SYM(name)  _##name
#  define ASMIE_L(name)    L_##name
#  define ASMIE_SECTION_RODATA .section __TEXT,__const
#elif ASMIE_OBJ_COFF
#  define ASMIE_SYM(name)  name
#  define ASMIE_L(name)    .L_##name
#  define ASMIE_SECTION_RODATA .section .rdata,"dr"
#else /* ELF */
#  define ASMIE_SYM(name)  name
#  define ASMIE_L(name)    .L_##name
#  define ASMIE_SECTION_RODATA .section .rodata
#endif

#if ASMIE_ARCH_X86_64
#  define ASMIE_ALIGN_CODE .p2align 5
#  define ASMIE_ALIGN_LOOP .p2align 4
#elif ASMIE_ARCH_AARCH64
#  define ASMIE_ALIGN_CODE .p2align 6
#  define ASMIE_ALIGN_LOOP .p2align 4
#elif ASMIE_ARCH_ARM32
#  define ASMIE_ALIGN_CODE .p2align 2
#  define ASMIE_ALIGN_LOOP .p2align 2
#else /* RISC-V & others */
#  define ASMIE_ALIGN_CODE .p2align 2
#  define ASMIE_ALIGN_LOOP .p2align 2
#endif

#define ASMIE_ALIGN_16 .p2align 4
#define ASMIE_ALIGN_32 .p2align 5
#define ASMIE_ALIGN_64 .p2align 6

/* Non-executable stack ELF note.
 * IMPORTANT: Uses %progbits (not @progbits) because '@' starts a line comment
 * in ARM32 GNU assembler! %progbits works across x86_64, AArch64, ARM32, RV. */
#if ASMIE_OBJ_ELF
#  define ASMIE_GNU_STACK_NOTE .section .note.GNU-stack,"",%progbits
#else
#  define ASMIE_GNU_STACK_NOTE
#endif

/* Hardware CFI PT_GNU_PROPERTY ELF note (.note.gnu.property):
 *   - x86_64 ELF  : GNU_PROPERTY_X86_FEATURE_1_AND = IBT (1) | SHSTK (2)
 *   - AArch64 ELF : GNU_PROPERTY_AARCH64_FEATURE_1_AND = BTI (1)
 *   - All other targets (Mach-O, COFF/Win64, ARM32/Cortex-M, RISC-V): empty
 * Strictly 8-byte aligned (.p2align 3) per ELF64 gABI so `ld` preserves
 * CET/BTI properties across all linked DSOs and PIE executables. */
.macro ASMIE_GNU_PROPERTY_NOTE
#if ASMIE_OBJ_ELF && ASMIE_ARCH_X86_64
    .pushsection .note.gnu.property,"a",%note
    .p2align 3
    .long 4          /* n_namesz: sizeof("GNU") */
    .long 16         /* n_descsz: 16-byte ELF64 property descriptor */
    .long 5          /* n_type:   NT_GNU_PROPERTY_TYPE_0 */
    .asciz "GNU"
    .p2align 3
    .long 0xc0000002 /* GNU_PROPERTY_X86_FEATURE_1_AND */
    .long 4          /* pr_datasz */
    .long 0x3        /* GNU_PROPERTY_X86_FEATURE_1_IBT | SHSTK */
    .long 0          /* 8-byte ELF64 descriptor alignment padding */
    .p2align 3
    .popsection
#elif ASMIE_OBJ_ELF && ASMIE_ARCH_AARCH64
    .pushsection .note.gnu.property,"a",%note
    .p2align 3
    .long 4          /* n_namesz: sizeof("GNU") */
    .long 16         /* n_descsz: 16-byte ELF64 property descriptor */
    .long 5          /* n_type:   NT_GNU_PROPERTY_TYPE_0 */
    .asciz "GNU"
    .p2align 3
    .long 0xc0000000 /* GNU_PROPERTY_AARCH64_FEATURE_1_AND */
    .long 4          /* pr_datasz */
    .long 0x1        /* GNU_PROPERTY_AARCH64_FEATURE_1_BTI */
    .long 0          /* 8-byte ELF64 descriptor alignment padding */
    .p2align 3
    .popsection
#endif
.endm

/* Per-file prologue / epilogue boilerplate */
#if ASMIE_ARCH_X86_64
.macro ASMIE_FILE_HEADER
    .intel_syntax noprefix
    .text
.endm
#elif ASMIE_ARCH_ARM32
.macro ASMIE_FILE_HEADER
    .syntax unified
    .thumb
    .text
.endm
#else
.macro ASMIE_FILE_HEADER
    .text
.endm
#endif

.macro ASMIE_FILE_FOOTER
    ASMIE_GNU_STACK_NOTE
    ASMIE_GNU_PROPERTY_NOTE
.endm

/* Optional CFI directives (enabled on ELF & Mach-O; omitted on COFF/Win64) */
#if ASMIE_OBJ_ELF || ASMIE_OBJ_MACHO
#  define ASMIE_CFI_START .cfi_startproc
#  define ASMIE_CFI_END   .cfi_endproc
#else
#  define ASMIE_CFI_START
#  define ASMIE_CFI_END
#endif

/* Architecture-specific hardware CFI entry landing pads:
 *   - x86_64 ELF  : endbr64 (CET IBT landing pad; architectural NOP on pre-CET)
 *   - AArch64 ELF : hint #34 (bti c landing pad; architectural NOP on ARMv8.0-8.4)
 *   - All other targets (Mach-O, COFF/Win64, ARM32/Cortex-M, RISC-V): empty */
#if ASMIE_OBJ_ELF && ASMIE_ARCH_X86_64
#  define ASMIE_ENTRY_HOOK endbr64
#elif ASMIE_OBJ_ELF && ASMIE_ARCH_AARCH64
#  define ASMIE_ENTRY_HOOK hint #34
#else
#  define ASMIE_ENTRY_HOOK
#endif

/* ----------------------------------------------------------------------------
 * 4. Portable Function Definition Macros
 *    - ASMIE_FUNC_BEGIN  name : global exported C-callable symbol
 *    - ASMIE_FUNC_HIDDEN name : internal cross-TU symbol (hidden in DSOs)
 *    - ASMIE_FUNC_LOCAL  name : file-local helper symbol
 *    - ASMIE_FUNC_END    name : closes CFI & ELF .size directive
 *
 *    NOTE: Avoids C preprocessor ## with GAS \name (which fails under gcc -E).
 *    NOTE: On ARM32, .thumb_func MUST precede the symbol label so bit 0 is set.
 *    NOTE: On ELF, %function is used instead of @function (ARM32 '@' comment).
 * ---------------------------------------------------------------------------- */

#if ASMIE_OBJ_MACHO

.macro ASMIE_FUNC_BEGIN name
    .text
    ASMIE_ALIGN_CODE
    .globl _\name
_\name:
    ASMIE_CFI_START
    ASMIE_ENTRY_HOOK
.endm

.macro ASMIE_FUNC_HIDDEN name
    .text
    ASMIE_ALIGN_CODE
    .globl _\name
    .private_extern _\name
_\name:
    ASMIE_CFI_START
    ASMIE_ENTRY_HOOK
.endm

.macro ASMIE_FUNC_LOCAL name
    .text
    ASMIE_ALIGN_CODE
L_\name:
    ASMIE_CFI_START
    ASMIE_ENTRY_HOOK
.endm

.macro ASMIE_FUNC_END name
    ASMIE_CFI_END
.endm

#elif ASMIE_OBJ_COFF

.macro ASMIE_FUNC_BEGIN name
    .text
    ASMIE_ALIGN_CODE
    .globl \name
    .def \name; .scl 2; .type 32; .endef
\name:
    ASMIE_ENTRY_HOOK
.endm

.macro ASMIE_FUNC_HIDDEN name
    .text
    ASMIE_ALIGN_CODE
    .globl \name
    .def \name; .scl 2; .type 32; .endef
\name:
    ASMIE_ENTRY_HOOK
.endm

.macro ASMIE_FUNC_LOCAL name
    .text
    ASMIE_ALIGN_CODE
    .def \name; .scl 3; .type 32; .endef
\name:
    ASMIE_ENTRY_HOOK
.endm

.macro ASMIE_FUNC_END name
.endm

#else /* ELF */

.macro ASMIE_FUNC_BEGIN name
    .text
    ASMIE_ALIGN_CODE
    .globl \name
    .type \name, %function
#if ASMIE_ARCH_ARM32
    .thumb_func
#endif
\name:
    ASMIE_CFI_START
    ASMIE_ENTRY_HOOK
.endm

.macro ASMIE_FUNC_HIDDEN name
    .text
    ASMIE_ALIGN_CODE
    .globl \name
    .hidden \name
    .type \name, %function
#if ASMIE_ARCH_ARM32
    .thumb_func
#endif
\name:
    ASMIE_CFI_START
    ASMIE_ENTRY_HOOK
.endm

.macro ASMIE_FUNC_LOCAL name
    .text
    ASMIE_ALIGN_CODE
    .type \name, %function
#if ASMIE_ARCH_ARM32
    .thumb_func
#endif
\name:
    ASMIE_CFI_START
    ASMIE_ENTRY_HOOK
.endm

.macro ASMIE_FUNC_END name
    ASMIE_CFI_END
    .size \name, .-\name
.endm

#endif /* Object format */

/* ----------------------------------------------------------------------------
 * 5. x86_64 Calling Convention Unification (SysV AMD64 + Microsoft Win64)
 *
 *    Canonical internal register contract inside every x86_64 kernel body:
 *      ARG1=rdi, ARG2=rsi, ARG3=rdx, ARG4=rcx, ARG5=r8, ARG6=r9
 *      (32-bit aliases: ARG1D=edi .. ARG6D=r9d)
 *      Volatile scratch: rax, r10, r11, xmm0..xmm5 (ymm0..ymm15 / zmm0..zmm31)
 *      Optional callee-saved GPRs requested via n_gpr (0..6):
 *        1: rbx  | 2: +rbp | 3: +r12 | 4: +r13 | 5: +r14 | 6: +r15
 *      Optional Win64 callee-saved XMMs requested via n_xmm (0..10):
 *        saves xmm6 .. xmm(5 + n_xmm) (zero cost on SysV!)
 *      Optional 16B-aligned local stack frame: local_bytes (multiple of 16)
 *        accessible at [rsp + 0 .. local_bytes - 1] on BOTH SysV and Win64!
 *
 *    On SysV AMD64 (Linux / macOS / *BSD):
 *      - Args 1..6 are ALREADY in rdi, rsi, rdx, rcx, r8, r9 (0 moves!)
 *      - XMM6..XMM15 need NO save/restore (0 spills!)
 *    On Microsoft Win64 (Windows PE-COFF):
 *      - Automatically saves/restores rdi, rsi, requested GPRs, and
 *        xmm6..xmm(5 + n_xmm) using vmovaps (AVX) or movaps (SSE2) with
 *        strict 16-byte stack alignment!
 *      - Shuffles rcx, rdx, r8, r9 -> rdi, rsi, rdx, rcx and loads stack
 *        args 5 & 6 from [rsp_entry + 40] / [rsp_entry + 48] into r8 / r9!
 *    On AVX/AVX2/AVX-512 kernels (use_avx=1):
 *      - Restores xmm6..xmm(5+n_xmm) via VEX vmovaps BEFORE vzeroupper so
 *        there is ZERO AVX-SSE transition penalty on Intel Haswell/Skylake/
 *        Coffee Lake CPUs!
 * ---------------------------------------------------------------------------- */

#if ASMIE_ARCH_X86_64

#define ARG1   rdi
#define ARG2   rsi
#define ARG3   rdx
#define ARG4   rcx
#define ARG5   r8
#define ARG6   r9

#define ARG1D  edi
#define ARG2D  esi
#define ARG3D  edx
#define ARG4D  ecx
#define ARG5D  r8d
#define ARG6D  r9d

.macro _ASMIE_X64_PUSH_GPRS n_gpr
    .if \n_gpr >= 1
        push rbx
    .endif
    .if \n_gpr >= 2
        push rbp
    .endif
    .if \n_gpr >= 3
        push r12
    .endif
    .if \n_gpr >= 4
        push r13
    .endif
    .if \n_gpr >= 5
        push r14
    .endif
    .if \n_gpr >= 6
        push r15
    .endif
.endm

.macro _ASMIE_X64_POP_GPRS n_gpr
    .if \n_gpr >= 6
        pop r15
    .endif
    .if \n_gpr >= 5
        pop r14
    .endif
    .if \n_gpr >= 4
        pop r13
    .endif
    .if \n_gpr >= 3
        pop r12
    .endif
    .if \n_gpr >= 2
        pop rbp
    .endif
    .if \n_gpr >= 1
        pop rbx
    .endif
.endm

#if ASMIE_ABI_WIN64

.macro _ASMIE_X64_SAVE_XMMS n_xmm, use_avx, base_off
    .if \use_avx
        .if \n_xmm >= 1
            vmovaps xmmword ptr [rsp + (\base_off) +   0], xmm6
        .endif
        .if \n_xmm >= 2
            vmovaps xmmword ptr [rsp + (\base_off) +  16], xmm7
        .endif
        .if \n_xmm >= 3
            vmovaps xmmword ptr [rsp + (\base_off) +  32], xmm8
        .endif
        .if \n_xmm >= 4
            vmovaps xmmword ptr [rsp + (\base_off) +  48], xmm9
        .endif
        .if \n_xmm >= 5
            vmovaps xmmword ptr [rsp + (\base_off) +  64], xmm10
        .endif
        .if \n_xmm >= 6
            vmovaps xmmword ptr [rsp + (\base_off) +  80], xmm11
        .endif
        .if \n_xmm >= 7
            vmovaps xmmword ptr [rsp + (\base_off) +  96], xmm12
        .endif
        .if \n_xmm >= 8
            vmovaps xmmword ptr [rsp + (\base_off) + 112], xmm13
        .endif
        .if \n_xmm >= 9
            vmovaps xmmword ptr [rsp + (\base_off) + 128], xmm14
        .endif
        .if \n_xmm >= 10
            vmovaps xmmword ptr [rsp + (\base_off) + 144], xmm15
        .endif
    .else
        .if \n_xmm >= 1
            movaps xmmword ptr [rsp + (\base_off) +   0], xmm6
        .endif
        .if \n_xmm >= 2
            movaps xmmword ptr [rsp + (\base_off) +  16], xmm7
        .endif
        .if \n_xmm >= 3
            movaps xmmword ptr [rsp + (\base_off) +  32], xmm8
        .endif
        .if \n_xmm >= 4
            movaps xmmword ptr [rsp + (\base_off) +  48], xmm9
        .endif
        .if \n_xmm >= 5
            movaps xmmword ptr [rsp + (\base_off) +  64], xmm10
        .endif
        .if \n_xmm >= 6
            movaps xmmword ptr [rsp + (\base_off) +  80], xmm11
        .endif
        .if \n_xmm >= 7
            movaps xmmword ptr [rsp + (\base_off) +  96], xmm12
        .endif
        .if \n_xmm >= 8
            movaps xmmword ptr [rsp + (\base_off) + 112], xmm13
        .endif
        .if \n_xmm >= 9
            movaps xmmword ptr [rsp + (\base_off) + 128], xmm14
        .endif
        .if \n_xmm >= 10
            movaps xmmword ptr [rsp + (\base_off) + 144], xmm15
        .endif
    .endif
.endm

.macro _ASMIE_X64_RESTORE_XMMS n_xmm, use_avx, base_off
    .if \use_avx
        .if \n_xmm >= 1
            vmovaps xmm6,  xmmword ptr [rsp + (\base_off) +   0]
        .endif
        .if \n_xmm >= 2
            vmovaps xmm7,  xmmword ptr [rsp + (\base_off) +  16]
        .endif
        .if \n_xmm >= 3
            vmovaps xmm8,  xmmword ptr [rsp + (\base_off) +  32]
        .endif
        .if \n_xmm >= 4
            vmovaps xmm9,  xmmword ptr [rsp + (\base_off) +  48]
        .endif
        .if \n_xmm >= 5
            vmovaps xmm10, xmmword ptr [rsp + (\base_off) +  64]
        .endif
        .if \n_xmm >= 6
            vmovaps xmm11, xmmword ptr [rsp + (\base_off) +  80]
        .endif
        .if \n_xmm >= 7
            vmovaps xmm12, xmmword ptr [rsp + (\base_off) +  96]
        .endif
        .if \n_xmm >= 8
            vmovaps xmm13, xmmword ptr [rsp + (\base_off) + 112]
        .endif
        .if \n_xmm >= 9
            vmovaps xmm14, xmmword ptr [rsp + (\base_off) + 128]
        .endif
        .if \n_xmm >= 10
            vmovaps xmm15, xmmword ptr [rsp + (\base_off) + 144]
        .endif
    .else
        .if \n_xmm >= 1
            movaps xmm6,  xmmword ptr [rsp + (\base_off) +   0]
        .endif
        .if \n_xmm >= 2
            movaps xmm7,  xmmword ptr [rsp + (\base_off) +  16]
        .endif
        .if \n_xmm >= 3
            movaps xmm8,  xmmword ptr [rsp + (\base_off) +  32]
        .endif
        .if \n_xmm >= 4
            movaps xmm9,  xmmword ptr [rsp + (\base_off) +  48]
        .endif
        .if \n_xmm >= 5
            movaps xmm10, xmmword ptr [rsp + (\base_off) +  64]
        .endif
        .if \n_xmm >= 6
            movaps xmm11, xmmword ptr [rsp + (\base_off) +  80]
        .endif
        .if \n_xmm >= 7
            movaps xmm12, xmmword ptr [rsp + (\base_off) +  96]
        .endif
        .if \n_xmm >= 8
            movaps xmm13, xmmword ptr [rsp + (\base_off) + 112]
        .endif
        .if \n_xmm >= 9
            movaps xmm14, xmmword ptr [rsp + (\base_off) + 128]
        .endif
        .if \n_xmm >= 10
            movaps xmm15, xmmword ptr [rsp + (\base_off) + 144]
        .endif
    .endif
.endm

/* Win64 prologue: n_args pure integer/pointer arguments (1..6) */
.macro ASMIE_X64_PROLOGUE n_args=4, n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    push rdi
    push rsi
    _ASMIE_X64_PUSH_GPRS \n_gpr
    .set _asmie_pushes, (2 + (\n_gpr))
    .set _asmie_need_sub, ((\local_bytes) + (16 * (\n_xmm)))
    .if _asmie_need_sub > 0
        .set _asmie_pad, ((1 - (_asmie_pushes & 1)) * 8)
        .set _asmie_sub, (_asmie_need_sub + _asmie_pad)
        sub rsp, _asmie_sub
        _ASMIE_X64_SAVE_XMMS \n_xmm, \use_avx, \local_bytes
    .else
        .set _asmie_sub, 0
    .endif
    .set _asmie_frame, (8 * _asmie_pushes + _asmie_sub)
    mov rdi, rcx
    .if \n_args >= 2
        mov rsi, rdx
    .endif
    .if \n_args >= 3
        mov rdx, r8
    .endif
    .if \n_args >= 4
        mov rcx, r9
    .endif
    .if \n_args >= 5
        mov r8, qword ptr [rsp + _asmie_frame + 40]
    .endif
    .if \n_args >= 6
        mov r9, qword ptr [rsp + _asmie_frame + 48]
    .endif
.endm

/* Win64 prologue: 3 ptr/int args (rdi..rdx) + 4th float arg (Win64 xmm3 -> xmm0)
 * Used by vec_fma_scale_f32(float *dst, const float *x, size_t n, float scale). */
.macro ASMIE_X64_PROLOGUE_3P_1F n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    ASMIE_X64_PROLOGUE 3, \n_gpr, \n_xmm, \use_avx, \local_bytes
    .if \use_avx
        vmovss xmm0, xmm0, xmm3
    .else
        movss  xmm0, xmm3
    .endif
.endm

/* Win64 prologue: 4 ptr/int args (rdi..rcx) + 5th float arg loaded into xmm0
 * Used by rmsnorm_f32 and rmsnorm_quant_q8_0. */
.macro ASMIE_X64_PROLOGUE_4P_1F n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    ASMIE_X64_PROLOGUE 4, \n_gpr, \n_xmm, \use_avx, \local_bytes
    .if \use_avx
        vmovss xmm0, dword ptr [rsp + _asmie_frame + 40]
    .else
        movss  xmm0, dword ptr [rsp + _asmie_frame + 40]
    .endif
.endm

/* Win64 prologue: 5 ptr/int args (rdi..r8) + 6th float arg loaded into xmm0
 * Used by layernorm_f32(out, x, weight, bias, n, eps). */
.macro ASMIE_X64_PROLOGUE_5P_1F n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    ASMIE_X64_PROLOGUE 5, \n_gpr, \n_xmm, \use_avx, \local_bytes
    .if \use_avx
        vmovss xmm0, dword ptr [rsp + _asmie_frame + 48]
    .else
        movss  xmm0, dword ptr [rsp + _asmie_frame + 48]
    .endif
.endm

.macro ASMIE_X64_EPILOGUE n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    .set _asmie_ep_pushes, (2 + (\n_gpr))
    .set _asmie_ep_need_sub, ((\local_bytes) + (16 * (\n_xmm)))
    .if _asmie_ep_need_sub > 0
        .set _asmie_ep_pad, ((1 - (_asmie_ep_pushes & 1)) * 8)
        .set _asmie_ep_sub, (_asmie_ep_need_sub + _asmie_ep_pad)
        _ASMIE_X64_RESTORE_XMMS \n_xmm, \use_avx, \local_bytes
        add rsp, _asmie_ep_sub
    .endif
    .if \use_avx
        vzeroupper
    .endif
    _ASMIE_X64_POP_GPRS \n_gpr
    pop rsi
    pop rdi
    ret
.endm

#else /* SysV AMD64 (Linux / macOS / *BSD) */

.macro ASMIE_X64_PROLOGUE n_args=4, n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    _ASMIE_X64_PUSH_GPRS \n_gpr
    .if (\local_bytes) > 0
        .set _asmie_pad, ((1 - ((\n_gpr) & 1)) * 8)
        .set _asmie_sub, ((\local_bytes) + _asmie_pad)
        sub rsp, _asmie_sub
    .endif
.endm

/* On SysV AMD64, float arg is ALREADY in xmm0 (0 extra instructions!) */
.macro ASMIE_X64_PROLOGUE_3P_1F n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    ASMIE_X64_PROLOGUE 3, \n_gpr, \n_xmm, \use_avx, \local_bytes
.endm

.macro ASMIE_X64_PROLOGUE_4P_1F n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    ASMIE_X64_PROLOGUE 4, \n_gpr, \n_xmm, \use_avx, \local_bytes
.endm

.macro ASMIE_X64_PROLOGUE_5P_1F n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    ASMIE_X64_PROLOGUE 5, \n_gpr, \n_xmm, \use_avx, \local_bytes
.endm

.macro ASMIE_X64_EPILOGUE n_gpr=0, n_xmm=0, use_avx=1, local_bytes=0
    .if (\local_bytes) > 0
        .set _asmie_ep_pad, ((1 - ((\n_gpr) & 1)) * 8)
        .set _asmie_ep_sub, ((\local_bytes) + _asmie_ep_pad)
        add rsp, _asmie_ep_sub
    .endif
    .if \use_avx
        vzeroupper
    .endif
    _ASMIE_X64_POP_GPRS \n_gpr
    ret
.endm

#endif /* ASMIE_ABI_WIN64 */

/* x86_64 utility macros */
.macro ASMIE_X64_PREFETCH_T0 mem
    prefetcht0 [\mem]
.endm

.macro ASMIE_X64_PREFETCH_NTA mem
    prefetchnta [\mem]
.endm

.macro ASMIE_X64_PAUSE
    pause
.endm

#endif /* ASMIE_ARCH_X86_64 */

/* ----------------------------------------------------------------------------
 * 6. AArch64 (AAPCS64) Portability Macros (Linux ELF & Apple Silicon Mach-O)
 *
 *    Register contract:
 *      Args 1..6 : x0..x5 (float arg 5 -> s0 on both Linux & macOS!)
 *      Scratch   : x9..x15, v0..v7, v16..v31 (24 scratch 128-bit NEON regs!)
 *      Saved     : x19..x28, x29/x30, d8..d15 (lower 64b of v8..v15)
 *      FORBIDDEN : x18 (reserved platform register on Apple Silicon & WinARM64)
 * ---------------------------------------------------------------------------- */

#if ASMIE_ARCH_AARCH64

/* ISA extension directives (allows universal single-binary runtime dispatch) */
#define ASMIE_A64_EXT_DOTPROD .arch_extension dotprod
#define ASMIE_A64_EXT_I8MM    .arch_extension i8mm
#define ASMIE_A64_EXT_FP16    .arch_extension fp16
#if !ASMIE_OBJ_MACHO
#  define ASMIE_A64_EXT_SVE2  .arch_extension sve2
#else
#  define ASMIE_A64_EXT_SVE2
#endif

/* Portable PC-relative address load (ELF :lo12: vs Apple Mach-O @PAGE/@PAGEOFF) */
#if ASMIE_OBJ_MACHO
.macro ASMIE_A64_ADR reg, sym
    adrp \reg, \sym@PAGE
    add  \reg, \reg, \sym@PAGEOFF
.endm
#else
.macro ASMIE_A64_ADR reg, sym
    adrp \reg, \sym
    add  \reg, \reg, :lo12:\sym
.endm
#endif

/* AArch64 prologue / epilogue:
 *   n_gp_pairs : 0..5 pairs of callee-saved GPRs:
 *                  1:(x19,x20) 2:+(x21,x22) 3:+(x23,x24) 4:+(x25,x26) 5:+(x27,x28)
 *   n_fp_pairs : 0..4 pairs of callee-saved d8..d15:
 *                  1:(d8,d9)   2:+(d10,d11) 3:+(d12,d13) 4:+(d14,d15)
 *   save_lr    : 0 (leaf) or 1 (saves x29, x30)
 *   local_bytes: multiple of 16, accessible at [sp, #0 .. local_bytes-1]
 *   All stack adjustments remain strictly 16-byte aligned! */
.macro ASMIE_A64_PROLOGUE n_gp_pairs=0, n_fp_pairs=0, save_lr=0, local_bytes=0
    .set _a64_frame, (((\n_gp_pairs) + (\n_fp_pairs) + (\save_lr)) * 16 + (\local_bytes))
    .if _a64_frame > 0
        sub sp, sp, #_a64_frame
        .set _a64_off, (\local_bytes)
        .if \save_lr
            stp x29, x30, [sp, #_a64_off]
            add x29, sp, #_a64_off
            .set _a64_off, (_a64_off + 16)
        .endif
        .if \n_gp_pairs >= 1
            stp x19, x20, [sp, #_a64_off]
            .set _a64_off, (_a64_off + 16)
        .endif
        .if \n_gp_pairs >= 2
            stp x21, x22, [sp, #_a64_off]
            .set _a64_off, (_a64_off + 16)
        .endif
        .if \n_gp_pairs >= 3
            stp x23, x24, [sp, #_a64_off]
            .set _a64_off, (_a64_off + 16)
        .endif
        .if \n_gp_pairs >= 4
            stp x25, x26, [sp, #_a64_off]
            .set _a64_off, (_a64_off + 16)
        .endif
        .if \n_gp_pairs >= 5
            stp x27, x28, [sp, #_a64_off]
            .set _a64_off, (_a64_off + 16)
        .endif
        .if \n_fp_pairs >= 1
            stp d8, d9, [sp, #_a64_off]
            .set _a64_off, (_a64_off + 16)
        .endif
        .if \n_fp_pairs >= 2
            stp d10, d11, [sp, #_a64_off]
            .set _a64_off, (_a64_off + 16)
        .endif
        .if \n_fp_pairs >= 3
            stp d12, d13, [sp, #_a64_off]
            .set _a64_off, (_a64_off + 16)
        .endif
        .if \n_fp_pairs >= 4
            stp d14, d15, [sp, #_a64_off]
            .set _a64_off, (_a64_off + 16)
        .endif
    .endif
.endm

.macro ASMIE_A64_EPILOGUE n_gp_pairs=0, n_fp_pairs=0, save_lr=0, local_bytes=0
    .set _a64_eframe, (((\n_gp_pairs) + (\n_fp_pairs) + (\save_lr)) * 16 + (\local_bytes))
    .if _a64_eframe > 0
        .set _a64_eoff, (\local_bytes)
        .if \save_lr
            ldp x29, x30, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        .if \n_gp_pairs >= 1
            ldp x19, x20, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        .if \n_gp_pairs >= 2
            ldp x21, x22, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        .if \n_gp_pairs >= 3
            ldp x23, x24, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        .if \n_gp_pairs >= 4
            ldp x25, x26, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        .if \n_gp_pairs >= 5
            ldp x27, x28, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        .if \n_fp_pairs >= 1
            ldp d8, d9, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        .if \n_fp_pairs >= 2
            ldp d10, d11, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        .if \n_fp_pairs >= 3
            ldp d12, d13, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        .if \n_fp_pairs >= 4
            ldp d14, d15, [sp, #_a64_eoff]
            .set _a64_eoff, (_a64_eoff + 16)
        .endif
        add sp, sp, #_a64_eframe
    .endif
    ret
.endm

.macro ASMIE_A64_PREFETCH_L1 reg, off=0
    prfm pldl1keep, [\reg, #\off]
.endm

.macro ASMIE_A64_PREFETCH_STRM reg, off=0
    prfm pldl1strm, [\reg, #\off]
.endm

.macro ASMIE_A64_YIELD
    yield
.endm

#endif /* ASMIE_ARCH_AARCH64 */

/* ----------------------------------------------------------------------------
 * 7. ARM32 / Cortex-M (AAPCS32 + Thumb-1 / Thumb-2 / DSP / MVE Helium)
 *
 *    Register contract:
 *      Args 1..4 : r0..r3
 *      Arg 5     : [sp_entry + 0]
 *      Arg 6     : [sp_entry + 4]
 *      Float arg5: s0 (when __ARM_PCS_VFP hard-float), else [sp_entry + 0]
 *      Saved     : r4..r11, lr (and s16..s31 / d8..d15 when VFP/MVE used)
 *      Stack     : 8-byte aligned across public call boundaries
 *
 *    Cortex-M0+ (ARMv6-M) note:
 *      push/pop ONLY encode low registers r0..r7 + lr/pc. ASMIE_M0_PROLOGUE
 *      stages high registers r8..r11 through r4..r7 cleanly in 16-bit Thumb!
 * ---------------------------------------------------------------------------- */

#if ASMIE_ARCH_ARM32

/* Pure ARMv6-M (Cortex-M0/M0+) safe prologue/epilogue.
 *   save_hi=0 : saves {r4-r7, lr} (20B; pass pad_align=1 for 24B 8B-aligned)
 *   save_hi=1 : saves {r4-r7, r8-r11, lr} (36B; total 40B with pad_align=1)
 *   Sets _arm_frame_bytes for ASMIE_ARM32_LOAD_ARG5 / ARG6! */
.macro ASMIE_M0_PROLOGUE save_hi=0, pad_align=1
    push {r4-r7, lr}
    .set _arm_frame_bytes, 20
    .if \save_hi
        mov r4, r8
        mov r5, r9
        mov r6, r10
        mov r7, r11
        push {r4-r7}
        .set _arm_frame_bytes, (_arm_frame_bytes + 16)
    .endif
    .if \pad_align
        sub sp, sp, #4
        .set _arm_frame_bytes, (_arm_frame_bytes + 4)
    .endif
.endm

.macro ASMIE_M0_EPILOGUE save_hi=0, pad_align=1
    .if \pad_align
        add sp, sp, #4
    .endif
    .if \save_hi
        pop {r4-r7}
        mov r8,  r4
        mov r9,  r5
        mov r10, r6
        mov r11, r7
    .endif
    pop {r4-r7, pc}
.endm

#if ASMIE_HAVE_THUMB2
/* Thumb-2 (Cortex-M4/M7/M33/M55) prologue/epilogue:
 *   save_hi    : 0 -> push {r4-r7, lr} (20B); 1 -> push {r4-r11, lr} (36B)
 *   n_d_saved  : 0..8 saves d8..d(7+n_d_saved) (VFP s16-s31 / MVE q4-q7)
 *   local_bytes: multiple of 8; auto-pads +4B for 8-byte SP alignment!
 *   Sets _arm_frame_bytes for ASMIE_ARM32_LOAD_ARG5 / ARG6! */
.macro ASMIE_THUMB2_PROLOGUE save_hi=1, n_d_saved=0, local_bytes=0
    .if \save_hi
        push {r4-r11, lr}
        .set _arm_frame_bytes, 36
    .else
        push {r4-r7, lr}
        .set _arm_frame_bytes, 20
    .endif
#if ASMIE_HAVE_ARM_FPU || ASMIE_HAVE_ARM_MVE
    .if \n_d_saved == 1
        vpush {d8}
        .set _arm_frame_bytes, (_arm_frame_bytes + 8)
    .elseif \n_d_saved == 2
        vpush {d8-d9}
        .set _arm_frame_bytes, (_arm_frame_bytes + 16)
    .elseif \n_d_saved == 3
        vpush {d8-d10}
        .set _arm_frame_bytes, (_arm_frame_bytes + 24)
    .elseif \n_d_saved == 4
        vpush {d8-d11}
        .set _arm_frame_bytes, (_arm_frame_bytes + 32)
    .elseif \n_d_saved == 5
        vpush {d8-d12}
        .set _arm_frame_bytes, (_arm_frame_bytes + 40)
    .elseif \n_d_saved == 6
        vpush {d8-d13}
        .set _arm_frame_bytes, (_arm_frame_bytes + 48)
    .elseif \n_d_saved == 7
        vpush {d8-d14}
        .set _arm_frame_bytes, (_arm_frame_bytes + 56)
    .elseif \n_d_saved >= 8
        vpush {d8-d15}
        .set _arm_frame_bytes, (_arm_frame_bytes + 64)
    .endif
#endif
    /* Both 20 and 36 are 4 mod 8; add 4B pad so SP is 8B-aligned */
    .set _arm_sub, ((\local_bytes) + 4)
    sub sp, sp, #_arm_sub
    .set _arm_frame_bytes, (_arm_frame_bytes + _arm_sub)
.endm

.macro ASMIE_THUMB2_EPILOGUE save_hi=1, n_d_saved=0, local_bytes=0
    .set _arm_esub, ((\local_bytes) + 4)
    add sp, sp, #_arm_esub
#if ASMIE_HAVE_ARM_FPU || ASMIE_HAVE_ARM_MVE
    .if \n_d_saved == 1
        vpop {d8}
    .elseif \n_d_saved == 2
        vpop {d8-d9}
    .elseif \n_d_saved == 3
        vpop {d8-d10}
    .elseif \n_d_saved == 4
        vpop {d8-d11}
    .elseif \n_d_saved == 5
        vpop {d8-d12}
    .elseif \n_d_saved == 6
        vpop {d8-d13}
    .elseif \n_d_saved == 7
        vpop {d8-d14}
    .elseif \n_d_saved >= 8
        vpop {d8-d15}
    .endif
#endif
    .if \save_hi
        pop {r4-r11, pc}
    .else
        pop {r4-r7, pc}
    .endif
.endm
#endif /* ASMIE_HAVE_THUMB2 */

/* Load 5th and 6th integer/pointer arguments from caller stack */
.macro ASMIE_ARM32_LOAD_ARG5 reg
    ldr \reg, [sp, #(_arm_frame_bytes + 0)]
.endm

.macro ASMIE_ARM32_LOAD_ARG6 reg
    ldr \reg, [sp, #(_arm_frame_bytes + 4)]
.endm

/* Load 4th / 5th / 6th float argument (vec_fma_scale_f32 / rmsnorm / layernorm):
 *   - Hard-float (__ARM_PCS_VFP): always arrives in s0!
 *   - Softfp with VFP           : r3 (arg4) or stack [sp + _arm_frame_bytes + 0/4]
 *   - Soft-float (Cortex-M0+)   : r3 (arg4) or ldr bit-pattern into \rtmp */
#if ASMIE_HAVE_ARM_HARDFP
.macro ASMIE_ARM32_LOAD_F32_ARG4 sreg, rtmp
    .ifnc \sreg, s0
        vmov.f32 \sreg, s0
    .endif
.endm
.macro ASMIE_ARM32_LOAD_F32_ARG5 sreg, rtmp
    .ifnc \sreg, s0
        vmov.f32 \sreg, s0
    .endif
.endm
.macro ASMIE_ARM32_LOAD_F32_ARG6 sreg, rtmp
    .ifnc \sreg, s0
        vmov.f32 \sreg, s0
    .endif
.endm
#elif ASMIE_HAVE_ARM_FPU
.macro ASMIE_ARM32_LOAD_F32_ARG4 sreg, rtmp
    vmov \sreg, r3
.endm
.macro ASMIE_ARM32_LOAD_F32_ARG5 sreg, rtmp
    vldr.32 \sreg, [sp, #(_arm_frame_bytes + 0)]
.endm
.macro ASMIE_ARM32_LOAD_F32_ARG6 sreg, rtmp
    vldr.32 \sreg, [sp, #(_arm_frame_bytes + 4)]
.endm
#else
.macro ASMIE_ARM32_LOAD_F32_ARG4 sreg, rtmp
    mov \rtmp, r3
.endm
.macro ASMIE_ARM32_LOAD_F32_ARG5 sreg, rtmp
    ldr \rtmp, [sp, #(_arm_frame_bytes + 0)]
.endm
.macro ASMIE_ARM32_LOAD_F32_ARG6 sreg, rtmp
    ldr \rtmp, [sp, #(_arm_frame_bytes + 4)]
.endm
#endif

#endif /* ASMIE_ARCH_ARM32 */

/* ----------------------------------------------------------------------------
 * 8. RISC-V (RV64GC / RV32IM + RVV 1.0 VLA) Portability Macros
 *
 *    Register contract:
 *      Args 1..6 : a0..a5 (float arg 5 -> fa0 on hard-float, a4 on soft-float)
 *      Scratch   : t0..t6, a0..a7, ft0..ft11, fa0..fa7, v0..v31 (ALL RVV!)
 *      Saved     : s0..s11, ra, fs0..fs11
 *      Stack     : 16-byte aligned
 * ---------------------------------------------------------------------------- */

#if ASMIE_ARCH_RISCV

#if ASMIE_HAVE_RV64
#  define ASMIE_RV_LD      ld
#  define ASMIE_RV_SD      sd
#  define ASMIE_RV_REGSZ   8
#else
#  define ASMIE_RV_LD      lw
#  define ASMIE_RV_SD      sw
#  define ASMIE_RV_REGSZ   4
#endif

/* Zihintpause 'pause' encoded raw so base RV64I/RV32I assemblers accept it
 * (architecturally executes as a benign FENCE NOP when Zihintpause absent). */
.macro ASMIE_RV_PAUSE
    .insn i 0x0f, 0, x0, x0, 0x010
.endm

/* Prologue saving n_sregs in 0..8 (s0..s7) + optional ra, 16-byte aligned */
.macro ASMIE_RV_PROLOGUE n_sregs=0, save_ra=0, local_bytes=0
    .set _rv_raw, (((\n_sregs) + (\save_ra)) * ASMIE_RV_REGSZ + (\local_bytes))
    .set _rv_frame, ((_rv_raw + 15) & ~15)
    .if _rv_frame > 0
        addi sp, sp, -_rv_frame
        .set _rv_off, (\local_bytes)
        .if \save_ra
            ASMIE_RV_SD ra, _rv_off(sp)
            .set _rv_off, (_rv_off + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 1
            ASMIE_RV_SD s0, _rv_off(sp)
            .set _rv_off, (_rv_off + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 2
            ASMIE_RV_SD s1, _rv_off(sp)
            .set _rv_off, (_rv_off + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 3
            ASMIE_RV_SD s2, _rv_off(sp)
            .set _rv_off, (_rv_off + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 4
            ASMIE_RV_SD s3, _rv_off(sp)
            .set _rv_off, (_rv_off + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 5
            ASMIE_RV_SD s4, _rv_off(sp)
            .set _rv_off, (_rv_off + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 6
            ASMIE_RV_SD s5, _rv_off(sp)
            .set _rv_off, (_rv_off + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 7
            ASMIE_RV_SD s6, _rv_off(sp)
            .set _rv_off, (_rv_off + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 8
            ASMIE_RV_SD s7, _rv_off(sp)
            .set _rv_off, (_rv_off + ASMIE_RV_REGSZ)
        .endif
    .endif
.endm

.macro ASMIE_RV_EPILOGUE n_sregs=0, save_ra=0, local_bytes=0
    .set _rv_eraw, (((\n_sregs) + (\save_ra)) * ASMIE_RV_REGSZ + (\local_bytes))
    .set _rv_eframe, ((_rv_eraw + 15) & ~15)
    .if _rv_eframe > 0
        .set _rv_eoff, (\local_bytes)
        .if \save_ra
            ASMIE_RV_LD ra, _rv_eoff(sp)
            .set _rv_eoff, (_rv_eoff + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 1
            ASMIE_RV_LD s0, _rv_eoff(sp)
            .set _rv_eoff, (_rv_eoff + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 2
            ASMIE_RV_LD s1, _rv_eoff(sp)
            .set _rv_eoff, (_rv_eoff + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 3
            ASMIE_RV_LD s2, _rv_eoff(sp)
            .set _rv_eoff, (_rv_eoff + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 4
            ASMIE_RV_LD s3, _rv_eoff(sp)
            .set _rv_eoff, (_rv_eoff + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 5
            ASMIE_RV_LD s4, _rv_eoff(sp)
            .set _rv_eoff, (_rv_eoff + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 6
            ASMIE_RV_LD s5, _rv_eoff(sp)
            .set _rv_eoff, (_rv_eoff + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 7
            ASMIE_RV_LD s6, _rv_eoff(sp)
            .set _rv_eoff, (_rv_eoff + ASMIE_RV_REGSZ)
        .endif
        .if \n_sregs >= 8
            ASMIE_RV_LD s7, _rv_eoff(sp)
            .set _rv_eoff, (_rv_eoff + ASMIE_RV_REGSZ)
        .endif
        addi sp, sp, _rv_eframe
    .endif
    ret
.endm

/* Load 4th / 5th / 6th float arg into FP register \freg */
#if ASMIE_HAVE_RV_HARDFP
.macro ASMIE_RV_LOAD_F32_ARG4 freg
    .ifnc \freg, fa0
        fmv.s \freg, fa0
    .endif
.endm
.macro ASMIE_RV_LOAD_F32_ARG5 freg
    .ifnc \freg, fa0
        fmv.s \freg, fa0
    .endif
.endm
.macro ASMIE_RV_LOAD_F32_ARG6 freg
    .ifnc \freg, fa0
        fmv.s \freg, fa0
    .endif
.endm
#elif ASMIE_HAVE_RV_F
.macro ASMIE_RV_LOAD_F32_ARG4 freg
    fmv.w.x \freg, a3
.endm
.macro ASMIE_RV_LOAD_F32_ARG5 freg
    fmv.w.x \freg, a4
.endm
.macro ASMIE_RV_LOAD_F32_ARG6 freg
    fmv.w.x \freg, a5
.endm
#endif

/* RVV 1.0 Vector-Length-Agnostic vsetvli convenience wrappers (ta, ma) */
#if ASMIE_HAVE_RVV
.macro ASMIE_RVV_SETVL vl, avl, sew, lmul
    vsetvli \vl, \avl, \sew, \lmul, ta, ma
.endm
#endif

#endif /* ASMIE_ARCH_RISCV */

/* ----------------------------------------------------------------------------
 * 9. Frozen ABI Struct Sizes & Byte Offsets
 *    MUST stay 100% bit-exact with _Static_assert checks in:
 *      - include/asmie/asmie_types.h
 *      - include/asmie/asmie_kernels.h
 * ---------------------------------------------------------------------------- */

/* --- Quantized Weight & Activation Block Layouts --- */
#define ASMIE_QK_Q8_0                  32
#define ASMIE_SIZEOF_BLOCK_Q8_0        34
#define ASMIE_OFF_Q8_0_D                0
#define ASMIE_OFF_Q8_0_QS               2

#define ASMIE_QK_Q4_0                  32
#define ASMIE_SIZEOF_BLOCK_Q4_0        18
#define ASMIE_OFF_Q4_0_D                0
#define ASMIE_OFF_Q4_0_QS               2

#define ASMIE_QK_Q4_1                  32
#define ASMIE_SIZEOF_BLOCK_Q4_1        20
#define ASMIE_OFF_Q4_1_D                0
#define ASMIE_OFF_Q4_1_M                2
#define ASMIE_OFF_Q4_1_QS               4

#define ASMIE_QK_Q4_K                 256
#define ASMIE_SIZEOF_BLOCK_Q4_K       144
#define ASMIE_OFF_Q4_K_D                0
#define ASMIE_OFF_Q4_K_DMIN             2
#define ASMIE_OFF_Q4_K_SCALES           4
#define ASMIE_OFF_Q4_K_QS              16

#define ASMIE_QK_Q6_K                 256
#define ASMIE_SIZEOF_BLOCK_Q6_K       210
#define ASMIE_OFF_Q6_K_QL               0
#define ASMIE_OFF_Q6_K_QH             128
#define ASMIE_OFF_Q6_K_SCALES         192
#define ASMIE_OFF_Q6_K_D              208

#define ASMIE_QK_Q8_K                 256
#define ASMIE_SIZEOF_BLOCK_Q8_K       292
#define ASMIE_OFF_Q8_K_D                0
#define ASMIE_OFF_Q8_K_QS               4
#define ASMIE_OFF_Q8_K_BSUMS          260

/* --- T-MAC / BitNet 1.58-bit Pair-Ternary Layouts (TQ1_58) --- */
#define ASMIE_QK_TQ1_58               128
#define ASMIE_SIZEOF_BLOCK_TQ1_58      34
#define ASMIE_OFF_TQ1_58_D              0
#define ASMIE_OFF_TQ1_58_QS             2

#define ASMIE_TQ1_58_TILE_ROWS         16
#define ASMIE_TQ1_58_TILE_COLS        128
#define ASMIE_SIZEOF_TILE_TQ1_58      544
#define ASMIE_OFF_TQ1_58_TILE_D         0
#define ASMIE_OFF_TQ1_58_TILE_QS       32

#define ASMIE_TQ1_58_LUT_PAIRS         64
#define ASMIE_SIZEOF_LUT_TQ1_58      1056
#define ASMIE_OFF_TQ1_58_LUT_DATA       0
#define ASMIE_OFF_TQ1_58_LUT_D       1024
#define ASMIE_OFF_TQ1_58_LUT_SUM_X   1028

/* Optional GGUF ternary interop blocks */
#define ASMIE_QK_TQ1_0                256
#define ASMIE_SIZEOF_BLOCK_TQ1_0       54
#define ASMIE_OFF_TQ1_0_QS              0
#define ASMIE_OFF_TQ1_0_QH             48
#define ASMIE_OFF_TQ1_0_D              52

#define ASMIE_QK_TQ2_0                256
#define ASMIE_SIZEOF_BLOCK_TQ2_0       66
#define ASMIE_OFF_TQ2_0_QS              0
#define ASMIE_OFF_TQ2_0_D              64

/* OCP MX v1.0 MXFP4 microscaling block (32 weights, 17 bytes) */
#define ASMIE_QK_MXFP4                 32
#define ASMIE_SIZEOF_BLOCK_MXFP4       17
#define ASMIE_OFF_MXFP4_E               0
#define ASMIE_OFF_MXFP4_QS              1

/* --- Enum Constants (synchronized with asmie_types.h & asmie_kernels.h) --- */
#define ASMIE_DTYPE_VAL_F32            0
#define ASMIE_DTYPE_VAL_F16            1
#define ASMIE_DTYPE_VAL_BF16           2
#define ASMIE_DTYPE_VAL_Q8_0           3
#define ASMIE_DTYPE_VAL_Q4_0           4
#define ASMIE_DTYPE_VAL_Q4_1           5
#define ASMIE_DTYPE_VAL_Q4_K           6
#define ASMIE_DTYPE_VAL_Q6_K           7
#define ASMIE_DTYPE_VAL_Q8_K           8
#define ASMIE_DTYPE_VAL_TQ1_58         9
#define ASMIE_DTYPE_VAL_TQ1_58_TILE   10
#define ASMIE_DTYPE_VAL_TQ1_0         11
#define ASMIE_DTYPE_VAL_TQ2_0         12
#define ASMIE_DTYPE_VAL_I8            13
#define ASMIE_DTYPE_VAL_MXFP4         17

#define ASMIE_ROPE_MODE_LLAMA          0 /* Interleaved pairs (2i, 2i+1) */
#define ASMIE_ROPE_MODE_NEOX           1 /* Split-half pairs (i, i + rot_dim/2) */

/* --- Kernel Parameter Struct Offsets (pointer-width aware) --- */

/* asmie_gemm_params_t (48B identical on 32-bit & 64-bit) */
#define ASMIE_SIZEOF_GEMM_PARAMS       48
#define ASMIE_OFF_GEMM_M                0
#define ASMIE_OFF_GEMM_N                4
#define ASMIE_OFF_GEMM_K                8
#define ASMIE_OFF_GEMM_FLAGS           12
#define ASMIE_OFF_GEMM_LDC             16 /* ldc_bytes (uint64_t) */
#define ASMIE_OFF_GEMM_LDA             24 /* lda_bytes (uint64_t) */
#define ASMIE_OFF_GEMM_LDB             32 /* ldb_bytes (uint64_t) */
#define ASMIE_OFF_GEMM_DTYPE_A         40
#define ASMIE_OFF_GEMM_DTYPE_B         44

/* asmie_rope_params_t (48B on 64-bit, 40B on 32-bit) */
#define ASMIE_OFF_ROPE_COS_ROW          0
#define ASMIE_OFF_ROPE_SIN_ROW         (1 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_ROPE_N_HEADS         (2 * ASMIE_PTR_SIZE +  0)
#define ASMIE_OFF_ROPE_HEAD_DIM        (2 * ASMIE_PTR_SIZE +  4)
#define ASMIE_OFF_ROPE_ROT_DIM         (2 * ASMIE_PTR_SIZE +  8)
#define ASMIE_OFF_ROPE_HEAD_STRIDE     (2 * ASMIE_PTR_SIZE + 12)
#define ASMIE_OFF_ROPE_MODE            (2 * ASMIE_PTR_SIZE + 16)
#define ASMIE_OFF_ROPE_POS             (2 * ASMIE_PTR_SIZE + 20)
#define ASMIE_OFF_ROPE_FREQ_BASE       (2 * ASMIE_PTR_SIZE + 24)
#define ASMIE_OFF_ROPE_FREQ_SCALE      (2 * ASMIE_PTR_SIZE + 28)
#define ASMIE_SIZEOF_ROPE_PARAMS       (2 * ASMIE_PTR_SIZE + 32)

/* asmie_attn_params_t (80B on 64-bit, 60B on 32-bit) */
#define ASMIE_OFF_ATTN_K_CACHE          0
#define ASMIE_OFF_ATTN_V_CACHE         (1 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_ATTN_K_SCALES        (2 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_ATTN_V_SCALES        (3 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_ATTN_SCRATCH         (4 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_ATTN_KV_LEN          (5 * ASMIE_PTR_SIZE +  0)
#define ASMIE_OFF_ATTN_HEAD_DIM        (5 * ASMIE_PTR_SIZE +  4)
#define ASMIE_OFF_ATTN_V_HEAD_DIM      (5 * ASMIE_PTR_SIZE +  8)
#define ASMIE_OFF_ATTN_KV_STRIDE_BYTES (5 * ASMIE_PTR_SIZE + 12)
#define ASMIE_OFF_ATTN_KV_DTYPE        (5 * ASMIE_PTR_SIZE + 16)
#define ASMIE_OFF_ATTN_SINK_LEN        (5 * ASMIE_PTR_SIZE + 20)
#define ASMIE_OFF_ATTN_RING_START      (5 * ASMIE_PTR_SIZE + 24)
#define ASMIE_OFF_ATTN_RING_CAP        (5 * ASMIE_PTR_SIZE + 28)
#define ASMIE_OFF_ATTN_SCALE           (5 * ASMIE_PTR_SIZE + 32)
#define ASMIE_OFF_ATTN_SOFTCAP         (5 * ASMIE_PTR_SIZE + 36)
#define ASMIE_SIZEOF_ATTN_PARAMS       (5 * ASMIE_PTR_SIZE + 40)

/* asmie_ssm_params_t (72B on 64-bit, 44B on 32-bit) */
#define ASMIE_OFF_SSM_STATE             0
#define ASMIE_OFF_SSM_X                (1 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_SSM_DT               (2 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_SSM_A_PARAM          (3 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_SSM_B_PARAM          (4 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_SSM_C_PARAM          (5 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_SSM_D_SKIP           (6 * ASMIE_PTR_SIZE)
#define ASMIE_OFF_SSM_D_INNER          (7 * ASMIE_PTR_SIZE +  0)
#define ASMIE_OFF_SSM_D_STATE          (7 * ASMIE_PTR_SIZE +  4)
#define ASMIE_OFF_SSM_MODE             (7 * ASMIE_PTR_SIZE +  8)
#define ASMIE_SIZEOF_SSM_PARAMS        (7 * ASMIE_PTR_SIZE + 16)

/* asmie_barrier_t (128B cacheline-padded on all platforms) */
#define ASMIE_SIZEOF_BARRIER          128
#define ASMIE_OFF_BARRIER_COUNT         0
#define ASMIE_OFF_BARRIER_GEN          64

/* --- Verified Fast Minimax expf(x) Constants (IEEE-754 hex bit patterns) --- */
#define ASMIE_EXPF_LO_HEX      0xC2AEAC50 /* -87.33654475f (flush-below-min-normal) */
#define ASMIE_EXPF_HI_HEX      0x42B0C0A5 /* +88.37626266f (below +inf overflow)    */
#define ASMIE_EXPF_LOG2E_HEX   0x3FB8AA3B /*  1.442695022f = 1 / ln(2)              */
#define ASMIE_EXPF_MAGIC_HEX   0x4B400000 /*  12582912.0f  = 1.5 * 2^23             */
#define ASMIE_EXPF_LN2_HI_HEX  0x3F317200 /*  0.693145752f (15 exact mantissa bits) */
#define ASMIE_EXPF_LN2_LO_HEX  0x35BFBE8E /*  1.428606765e-6f                       */
#define ASMIE_EXPF_C6_HEX      0x3AB60B61 /*  1.3888889e-3f (~1/720)                */
#define ASMIE_EXPF_C5_HEX      0x3C088889 /*  8.3333338e-3f (~1/120)                */
#define ASMIE_EXPF_C4_HEX      0x3D2AAAAB /*  4.1666668e-2f (~1/24)                 */
#define ASMIE_EXPF_C3_HEX      0x3E2AAAAB /*  1.6666667e-1f (~1/6)                  */
#define ASMIE_EXPF_C2_HEX      0x3F000000 /*  0.5000000f    (exact 1/2)             */
#define ASMIE_EXPF_ONE_HEX     0x3F800000 /*  1.0000000f    (exact 1)               */
#define ASMIE_EXPF_BIAS_INT           127 /*  IEEE-754 exponent bias                */

#endif /* ASMIE_ASM_MACROS_INC */
