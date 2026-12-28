/*
 * ASMIE - Assembly Inference Engine
 * asmie_platform.h - Platform, ISA, Compiler, IO/XIP & Threading Primitives
 *
 * Strictly freestanding ISO C99 compatible (no libc headers required).
 * Supports x86_64, AArch64, ARM Cortex-M (M0+/M4/M7/M55), RISC-V, WebAssembly,
 * and universal freestanding C99 fallback.
 */

#ifndef ASMIE_PLATFORM_H
#define ASMIE_PLATFORM_H

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* ============================================================================
 * 1. Version & C++ Linkage
 * ============================================================================ */

#define ASMIE_VERSION_MAJOR 0
#define ASMIE_VERSION_MINOR 5
#define ASMIE_VERSION_PATCH 0
#define ASMIE_VERSION_STRING "0.5.0"

#ifdef __cplusplus
#  define ASMIE_EXTERN_C_BEGIN extern "C" {
#  define ASMIE_EXTERN_C_END   }
#else
#  define ASMIE_EXTERN_C_BEGIN
#  define ASMIE_EXTERN_C_END
#endif

ASMIE_EXTERN_C_BEGIN

/* ============================================================================
 * 2. Compiler Detection
 * ============================================================================ */

#if defined(__clang__)
#  define ASMIE_CC_CLANG 1
#  define ASMIE_CC_GCC   0
#  define ASMIE_CC_MSVC  0
#elif defined(__GNUC__)
#  define ASMIE_CC_CLANG 0
#  define ASMIE_CC_GCC   1
#  define ASMIE_CC_MSVC  0
#elif defined(_MSC_VER)
#  define ASMIE_CC_CLANG 0
#  define ASMIE_CC_GCC   0
#  define ASMIE_CC_MSVC  1
#else
#  define ASMIE_CC_CLANG 0
#  define ASMIE_CC_GCC   0
#  define ASMIE_CC_MSVC  0
#endif

/* ============================================================================
 * 3. Architecture Detection
 * ============================================================================ */

#if defined(__x86_64__) || defined(_M_X64) || defined(__amd64__)
#  define ASMIE_ARCH_X86_64       1
#else
#  define ASMIE_ARCH_X86_64       0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#  define ASMIE_ARCH_AARCH64      1
#else
#  define ASMIE_ARCH_AARCH64      0
#endif

#if defined(__arm__) || defined(_M_ARM) || defined(__thumb__)
#  if defined(__ARM_ARCH_6M__) || defined(__ARM_ARCH_7M__) || \
      defined(__ARM_ARCH_7EM__) || defined(__ARM_ARCH_8M_BASE__) || \
      defined(__ARM_ARCH_8M_MAIN__) || defined(__ARM_ARCH_8_1M_MAIN__) || \
      (defined(__ARM_ARCH_PROFILE) && (__ARM_ARCH_PROFILE == 'M'))
#    define ASMIE_ARCH_ARM_CORTEX_M 1
#    define ASMIE_ARCH_ARM32        1
#  else
#    define ASMIE_ARCH_ARM_CORTEX_M 0
#    define ASMIE_ARCH_ARM32        1
#  endif
#else
#  define ASMIE_ARCH_ARM_CORTEX_M 0
#  define ASMIE_ARCH_ARM32        0
#endif

#if defined(__riscv)
#  if defined(__riscv_xlen) && (__riscv_xlen == 64)
#    define ASMIE_ARCH_RISCV64    1
#    define ASMIE_ARCH_RISCV32    0
#  else
#    define ASMIE_ARCH_RISCV64    0
#    define ASMIE_ARCH_RISCV32    1
#  endif
#else
#  define ASMIE_ARCH_RISCV64      0
#  define ASMIE_ARCH_RISCV32      0
#endif

#if defined(__wasm64__)
#  define ASMIE_ARCH_WASM64       1
#  define ASMIE_ARCH_WASM32       0
#elif defined(__wasm32__) || defined(__wasm__)
#  define ASMIE_ARCH_WASM64       0
#  define ASMIE_ARCH_WASM32       1
#else
#  define ASMIE_ARCH_WASM64       0
#  define ASMIE_ARCH_WASM32       0
#endif

#if !(ASMIE_ARCH_X86_64 || ASMIE_ARCH_AARCH64 || ASMIE_ARCH_ARM32 || \
      ASMIE_ARCH_RISCV64 || ASMIE_ARCH_RISCV32 || ASMIE_ARCH_WASM32 || \
      ASMIE_ARCH_WASM64)
#  define ASMIE_ARCH_GENERIC      1
#else
#  define ASMIE_ARCH_GENERIC      0
#endif

#if defined(__SIZEOF_POINTER__)
#  if __SIZEOF_POINTER__ == 8
#    define ASMIE_PTR_SIZE 8
#  else
#    define ASMIE_PTR_SIZE 4
#  endif
#elif ASMIE_ARCH_X86_64 || ASMIE_ARCH_AARCH64 || ASMIE_ARCH_RISCV64 || ASMIE_ARCH_WASM64
#  define ASMIE_PTR_SIZE 8
#else
#  define ASMIE_PTR_SIZE 4
#endif

/* ============================================================================
 * 4. OS & Execution Profile Detection
 * ============================================================================ */

#if defined(_WIN32) || defined(_WIN64)
#  define ASMIE_OS_WINDOWS   1
#  define ASMIE_OS_LINUX     0
#  define ASMIE_OS_MACOS     0
#  define ASMIE_OS_BSD       0
#  define ASMIE_OS_WASM      0
#  define ASMIE_OS_BAREMETAL 0
#elif defined(__APPLE__) && defined(__MACH__)
#  define ASMIE_OS_WINDOWS   0
#  define ASMIE_OS_LINUX     0
#  define ASMIE_OS_MACOS     1
#  define ASMIE_OS_BSD       0
#  define ASMIE_OS_WASM      0
#  define ASMIE_OS_BAREMETAL 0
#elif defined(__linux__)
#  define ASMIE_OS_WINDOWS   0
#  define ASMIE_OS_LINUX     1
#  define ASMIE_OS_MACOS     0
#  define ASMIE_OS_BSD       0
#  define ASMIE_OS_WASM      0
#  define ASMIE_OS_BAREMETAL 0
#elif defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__)
#  define ASMIE_OS_WINDOWS   0
#  define ASMIE_OS_LINUX     0
#  define ASMIE_OS_MACOS     0
#  define ASMIE_OS_BSD       1
#  define ASMIE_OS_WASM      0
#  define ASMIE_OS_BAREMETAL 0
#elif ASMIE_ARCH_WASM32 || ASMIE_ARCH_WASM64
#  define ASMIE_OS_WINDOWS   0
#  define ASMIE_OS_LINUX     0
#  define ASMIE_OS_MACOS     0
#  define ASMIE_OS_BSD       0
#  define ASMIE_OS_WASM      1
#  define ASMIE_OS_BAREMETAL 0
#else
#  define ASMIE_OS_WINDOWS   0
#  define ASMIE_OS_LINUX     0
#  define ASMIE_OS_MACOS     0
#  define ASMIE_OS_BSD       0
#  define ASMIE_OS_WASM      0
#  define ASMIE_OS_BAREMETAL 1
#endif

/* Freestanding & MCU profile defaults */
#ifndef ASMIE_FREESTANDING
#  if (!defined(__STDC_HOSTED__) || (__STDC_HOSTED__ == 0)) || \
      ASMIE_OS_BAREMETAL || ASMIE_ARCH_ARM_CORTEX_M
#    define ASMIE_FREESTANDING 1
#  else
#    define ASMIE_FREESTANDING 0
#  endif
#endif

#ifndef ASMIE_MCU
#  if ASMIE_ARCH_ARM_CORTEX_M || ASMIE_OS_BAREMETAL
#    define ASMIE_MCU 1
#  else
#    define ASMIE_MCU 0
#  endif
#endif

#ifndef ASMIE_NO_THREADS
#  if ASMIE_MCU || ASMIE_FREESTANDING || ASMIE_OS_WASM
#    define ASMIE_NO_THREADS 1
#  else
#    define ASMIE_NO_THREADS 0
#  endif
#endif

#ifndef ASMIE_NO_MMAP
#  if ASMIE_MCU || ASMIE_FREESTANDING || ASMIE_OS_WASM
#    define ASMIE_NO_MMAP 1
#  else
#    define ASMIE_NO_MMAP 0
#  endif
#endif

#ifndef ASMIE_USE_ASM
#  if ASMIE_ARCH_GENERIC
#    define ASMIE_USE_ASM 0
#  else
#    define ASMIE_USE_ASM 1
#  endif
#endif

/* Endianness */
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && \
    (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#  define ASMIE_BIG_ENDIAN    1
#  define ASMIE_LITTLE_ENDIAN 0
#else
#  define ASMIE_BIG_ENDIAN    0
#  define ASMIE_LITTLE_ENDIAN 1
#endif

/* ============================================================================
 * 5. Compiler Attributes, Alignment, Static Assert & Hints
 * ============================================================================ */

#ifndef ASMIE_API
#  if ASMIE_OS_WINDOWS && defined(ASMIE_SHARED_BUILD) && (ASMIE_SHARED_BUILD)
#    define ASMIE_API __declspec(dllexport)
#  elif ASMIE_OS_WINDOWS && defined(ASMIE_SHARED_USE) && (ASMIE_SHARED_USE)
#    define ASMIE_API __declspec(dllimport)
#  elif (ASMIE_CC_GCC || ASMIE_CC_CLANG) && defined(ASMIE_SHARED_BUILD) && (ASMIE_SHARED_BUILD)
#    define ASMIE_API __attribute__((visibility("default")))
#  else
#    define ASMIE_API
#  endif
#endif

#if ASMIE_CC_MSVC
#  define ASMIE_INLINE    static __inline
#  define ASMIE_NOINLINE  __declspec(noinline)
#  define ASMIE_RESTRICT  __restrict
#  define ASMIE_ALIGN(n)  __declspec(align(n))
#elif ASMIE_CC_GCC || ASMIE_CC_CLANG
#  define ASMIE_INLINE    static inline
#  define ASMIE_NOINLINE  __attribute__((noinline))
#  if defined(__cplusplus)
#    define ASMIE_RESTRICT __restrict__
#  else
#    define ASMIE_RESTRICT restrict
#  endif
#  define ASMIE_ALIGN(n)  __attribute__((aligned(n)))
#else
#  define ASMIE_INLINE    static inline
#  define ASMIE_NOINLINE
#  if defined(__cplusplus)
#    define ASMIE_RESTRICT
#  else
#    define ASMIE_RESTRICT restrict
#  endif
#  define ASMIE_ALIGN(n)
#endif

#define ASMIE_CACHELINE_SIZE 64U
#define ASMIE_ALIGN_CACHE    ASMIE_ALIGN(64)

#if ASMIE_CC_GCC || ASMIE_CC_CLANG
#  define ASMIE_LIKELY(x)     __builtin_expect(!!(x), 1)
#  define ASMIE_UNLIKELY(x)   __builtin_expect(!!(x), 0)
#  define ASMIE_PREFETCH_R(p) __builtin_prefetch((const void *)(p), 0, 3)
#  define ASMIE_PREFETCH_W(p) __builtin_prefetch((const void *)(p), 1, 3)
#else
#  define ASMIE_LIKELY(x)     (!!(x))
#  define ASMIE_UNLIKELY(x)   (!!(x))
#  define ASMIE_PREFETCH_R(p) ((void)(p))
#  define ASMIE_PREFETCH_W(p) ((void)(p))
#endif

#define ASMIE_UNUSED(x) ((void)(x))

/*
 * Pure ISO C99 -pedantic -Werror clean compile-time assertion.
 * Must be placed at file scope with a unique identifier token `id`.
 */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
#  define ASMIE_STATIC_ASSERT(cond, id) static_assert((cond), #id)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#  define ASMIE_STATIC_ASSERT(cond, id) _Static_assert((cond), #id)
#else
#  define ASMIE_STATIC_ASSERT(cond, id) \
     extern int asmie_static_assert_##id[(cond) ? 1 : -1]
#endif

ASMIE_STATIC_ASSERT(sizeof(void *) == ASMIE_PTR_SIZE, ptr_size_matches);

/* ============================================================================
 * 6. ISA Capability Bitmask (uint64_t)
 * ============================================================================ */

/* Universal fallback */
#define ASMIE_ISA_NONE             UINT64_C(0)
#define ASMIE_ISA_PORTABLE         (UINT64_C(1) << 0)

/* x86_64 (bits 1..15) */
#define ASMIE_ISA_X86_SSE2         (UINT64_C(1) << 1)
#define ASMIE_ISA_X86_SSSE3        (UINT64_C(1) << 2)
#define ASMIE_ISA_X86_SSE4_1       (UINT64_C(1) << 3)
#define ASMIE_ISA_X86_AVX          (UINT64_C(1) << 4)
#define ASMIE_ISA_X86_F16C         (UINT64_C(1) << 5)
#define ASMIE_ISA_X86_FMA          (UINT64_C(1) << 6)
#define ASMIE_ISA_X86_AVX2         (UINT64_C(1) << 7)
#define ASMIE_ISA_X86_AVX512F      (UINT64_C(1) << 8)
#define ASMIE_ISA_X86_AVX512BW     (UINT64_C(1) << 9)
#define ASMIE_ISA_X86_AVX512VL     (UINT64_C(1) << 10)
#define ASMIE_ISA_X86_AVX512_VNNI  (UINT64_C(1) << 11)
#define ASMIE_ISA_X86_AVX512_BF16  (UINT64_C(1) << 12)
#define ASMIE_ISA_X86_AVX512_FP16  (UINT64_C(1) << 13)
#define ASMIE_ISA_X86_AMX_INT8     (UINT64_C(1) << 14)
#define ASMIE_ISA_X86_AVX_VNNI     (UINT64_C(1) << 15)

/* AArch64 (bits 16..23) */
#define ASMIE_ISA_ARM64_NEON       (UINT64_C(1) << 16)
#define ASMIE_ISA_ARM64_FP16       (UINT64_C(1) << 17)
#define ASMIE_ISA_ARM64_DOTPROD    (UINT64_C(1) << 18)
#define ASMIE_ISA_ARM64_I8MM       (UINT64_C(1) << 19)
#define ASMIE_ISA_ARM64_BF16       (UINT64_C(1) << 20)
#define ASMIE_ISA_ARM64_SVE        (UINT64_C(1) << 21)
#define ASMIE_ISA_ARM64_SVE2       (UINT64_C(1) << 22)
#define ASMIE_ISA_ARM64_SME        (UINT64_C(1) << 23)

/* ARM32 / Cortex-M (bits 24..29) */
#define ASMIE_ISA_ARM_THUMB        (UINT64_C(1) << 24)
#define ASMIE_ISA_ARM_DSP          (UINT64_C(1) << 25) /* ARMv7E-M smlad/pkhtb */
#define ASMIE_ISA_ARM_VFP_F32      (UINT64_C(1) << 26) /* FPv4-SP / VFPv3 */
#define ASMIE_ISA_ARM_MVE          (UINT64_C(1) << 27) /* ARMv8.1-M Helium */
#define ASMIE_ISA_ARM_NEON32       (UINT64_C(1) << 28)

/* RISC-V (bits 30..35) */
#define ASMIE_ISA_RV_GC            (UINT64_C(1) << 30)
#define ASMIE_ISA_RV_RVV_1_0       (UINT64_C(1) << 31)
#define ASMIE_ISA_RV_ZFH           (UINT64_C(1) << 32)
#define ASMIE_ISA_RV_ZVFH          (UINT64_C(1) << 33)
#define ASMIE_ISA_RV_ZBB           (UINT64_C(1) << 34)

/* WebAssembly (bits 36..39) */
#define ASMIE_ISA_WASM_SIMD128     (UINT64_C(1) << 36)
#define ASMIE_ISA_WASM_RELAXED     (UINT64_C(1) << 37)

typedef struct asmie_cpu_info_s {
    uint64_t isa_flags;       /* Bitmask of ASMIE_ISA_* features */
    uint32_t num_cores;       /* Logical hardware threads (>= 1) */
    uint32_t l1d_bytes;       /* Per-core L1 data cache size (0 if unknown/MCU) */
    uint32_t l2_bytes;        /* Per-core L2 cache size */
    uint32_t l3_bytes;        /* Shared L3 cache size */
    uint32_t cacheline_bytes; /* Typically 64 (or 32 on Cortex-M7) */
    uint32_t vlen_bytes;      /* Active SIMD vector register width in bytes */
    char     arch_name[32];   /* Human-readable architecture/ISA tier name */
} asmie_cpu_info_t;

ASMIE_API uint64_t    asmie_cpu_detect_isa(void);
ASMIE_API void        asmie_cpu_get_info(asmie_cpu_info_t *out);
ASMIE_API const char *asmie_isa_name(uint64_t isa_bit);

/* ============================================================================
 * 7. Unified Status / Error Codes
 * ============================================================================ */

typedef enum asmie_status_e {
    ASMIE_OK                 =  0,
    ASMIE_ERR_INVALID_ARG    = -1,
    ASMIE_ERR_OOM            = -2,
    ASMIE_ERR_IO             = -3,
    ASMIE_ERR_FORMAT         = -4,
    ASMIE_ERR_UNSUPPORTED    = -5,
    ASMIE_ERR_CORRUPT        = -6,
    ASMIE_ERR_ALIGN          = -7,
    ASMIE_ERR_BOUNDS         = -8,
    ASMIE_ERR_NOT_FOUND      = -9,
    ASMIE_ERR_STATE          = -10,
    ASMIE_ERR_OVERFLOW       = -11,
    ASMIE_ERR_INTERNAL       = -12
} asmie_status_t;

ASMIE_API const char *asmie_status_str(asmie_status_t status);

/*
 * Fail-closed ISA validation against host CPU capabilities:
 *   - `requested_isa == 0` or `ASMIE_ISA_PORTABLE`: always returns ASMIE_OK.
 *   - Any subset of `asmie_cpu_detect_isa()`: returns ASMIE_OK (safe downgrade).
 *   - Any requested feature absent on the host: stores the missing bitmask into
 *     `*missing_out` (if non-NULL) and returns ASMIE_ERR_UNSUPPORTED.
 */
ASMIE_API asmie_status_t asmie_cpu_check_isa(uint64_t requested_isa,
                                             uint64_t *missing_out);

/* ============================================================================
 * 8. Zero-Dependency IO / Mmap / Flash-XIP Streaming Interface
 * ============================================================================ */

#define ASMIE_IO_FLAG_READONLY  (UINT32_C(1) << 0)
#define ASMIE_IO_FLAG_XIP       (UINT32_C(1) << 1) /* Directly addressable ROM/Flash */
#define ASMIE_IO_FLAG_MMAP      (UINT32_C(1) << 2) /* OS virtual memory mapping */
#define ASMIE_IO_FLAG_STREAM    (UINT32_C(1) << 3) /* Out-of-core / paged read_at */

typedef enum asmie_io_advice_e {
    ASMIE_IO_ADVICE_NORMAL     = 0,
    ASMIE_IO_ADVICE_SEQUENTIAL = 1,
    ASMIE_IO_ADVICE_RANDOM     = 2,
    ASMIE_IO_ADVICE_WILLNEED   = 3,
    ASMIE_IO_ADVICE_DONTNEED   = 4
} asmie_io_advice_t;

typedef struct asmie_io_s asmie_io_t;

/*
 * Read `len` bytes starting at `offset` into `dst`.
 * Returns number of bytes read, or < 0 (asmie_status_t) on error.
 */
typedef int64_t (*asmie_io_read_at_fn)(void *ctx, uint64_t offset, void *dst, size_t len);

/*
 * Optional zero-copy direct pointer into Flash XIP or mmap backing store.
 * Returns pointer valid for `[offset, offset + len)`, or NULL if streaming-only.
 */
typedef const void *(*asmie_io_map_ptr_fn)(void *ctx, uint64_t offset, size_t len);

/*
 * Optional access-pattern hint (e.g., madvise MADV_WILLNEED / MADV_DONTNEED
 * for streaming 671B+ MoE models without thrashing OS page cache).
 */
typedef asmie_status_t (*asmie_io_advise_fn)(void *ctx, uint64_t offset, size_t len,
                                             asmie_io_advice_t advice);

/* Optional cleanup callback invoked by asmie_io_close(). */
typedef void (*asmie_io_close_fn)(void *ctx);

struct asmie_io_s {
    void               *ctx;
    uint64_t            size;
    uint32_t            flags;
    uint32_t            align_guarantee; /* Guaranteed base pointer alignment in bytes */
    asmie_io_read_at_fn read_at;
    asmie_io_map_ptr_fn map_ptr;         /* May be NULL if not XIP/mmap capable */
    asmie_io_advise_fn  advise;          /* May be NULL */
    asmie_io_close_fn   close;           /* May be NULL */
};

/*
 * Initialize an XIP / in-memory zero-copy IO stream over a caller buffer
 * (e.g. const uint8_t flash_model[] in MCU Flash or RAM buffer).
 * Zero dynamic allocation; safe in freestanding / MCU profiles.
 */
ASMIE_API asmie_status_t asmie_io_from_memory(asmie_io_t *io, const void *base,
                                              size_t size, uint32_t flags);

#if !ASMIE_FREESTANDING
/* Open a host file using OS file descriptors (streamed pread/fseek). */
ASMIE_API asmie_status_t asmie_io_open_file(asmie_io_t *io, const char *path);

/* Open a host file using OS mmap (falls back to file IO if mmap unavailable). */
ASMIE_API asmie_status_t asmie_io_open_mmap(asmie_io_t *io, const char *path);
#endif

ASMIE_API void asmie_io_close(asmie_io_t *io);

/* ============================================================================
 * 9. Cacheline-Padded Assembly Barrier & Threadpool Abstraction
 * ============================================================================ */

/*
 * Cacheline-isolated spinning barrier shared between C runtime and assembly
 * `spin_barrier_wait(asmie_barrier_t *b, uint32_t n_threads)`.
 *
 * Fixed ABI byte offsets (identical on 32-bit and 64-bit):
 *   +0  : volatile uint32_t count
 *   +64 : volatile uint32_t gen
 * Total size: 128 bytes.
 */
typedef struct asmie_barrier_s {
    volatile uint32_t count;
    uint8_t           pad0[60];
    volatile uint32_t gen;
    uint8_t           pad1[60];
} asmie_barrier_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_barrier_t) == 128, barrier_size_128);
ASMIE_STATIC_ASSERT(offsetof(asmie_barrier_t, count) == 0, barrier_count_off_0);
ASMIE_STATIC_ASSERT(offsetof(asmie_barrier_t, gen) == 64, barrier_gen_off_64);

typedef struct asmie_threadpool_s asmie_threadpool_t;

/* Parallel-for worker callback: executes iteration range [start, end). */
typedef void (*asmie_parallel_fn)(uint32_t thread_idx, uint32_t n_threads,
                                  size_t start, size_t end, void *user_ctx);

ASMIE_API asmie_threadpool_t *asmie_threadpool_create(uint32_t n_threads);
ASMIE_API void                asmie_threadpool_destroy(asmie_threadpool_t *tp);
ASMIE_API uint32_t            asmie_threadpool_num_threads(const asmie_threadpool_t *tp);

/*
 * Execute `fn` over [0, total_items) split across `tp` worker threads.
 * When `tp == NULL` or `ASMIE_NO_THREADS == 1`, executes inline on caller thread.
 */
ASMIE_API void asmie_parallel_for(asmie_threadpool_t *tp, size_t total_items,
                                  size_t grain_size, asmie_parallel_fn fn,
                                  void *user_ctx);

/* ============================================================================
 * 10. High-Resolution Timing & Cycle Counter Hooks
 * ============================================================================ */

/* Monotonic wall time in nanoseconds (returns 0 on bare-metal unless overridden). */
ASMIE_API uint64_t asmie_time_ns(void);

/* Architecture cycle counter (rdtsc / cntvct_el0 / DWT->CYCCNT / rdcycle). */
ASMIE_API uint64_t asmie_cycle_count(void);

/* ============================================================================
 * 11. Cryptographic Digests, Secret Zeroization & Opt-In OS Sandboxing
 * ============================================================================ */

/*
 * Compiler-barrier-protected memory zeroization. Guaranteed not to be elided
 * by dead-store elimination when scrubbing sensitive prompts, KV caches, or keys.
 */
ASMIE_API void asmie_secure_zero(void *ptr, size_t n);

/* Constant-time byte comparison for cryptographic digests and MACs. */
ASMIE_API bool asmie_ct_memeq(const void *a, const void *b, size_t n);

/* Zero-dependency freestanding SHA-256 & HMAC-SHA256 (FIPS 180-4 / RFC 2104). */
ASMIE_API void           asmie_sha256(const void *data, size_t len,
                                      uint8_t out_digest[32]);
ASMIE_API void           asmie_hmac_sha256(const void *key, size_t key_len,
                                           const void *data, size_t data_len,
                                           uint8_t out_mac[32]);
ASMIE_API asmie_status_t asmie_io_sha256(const asmie_io_t *io,
                                         uint64_t offset, uint64_t len,
                                         uint8_t out_digest[32]);
ASMIE_API void           asmie_sha256_hex(const uint8_t digest[32],
                                          char out_hex[65]);

/* Opt-in OS process sandbox configuration flags */
#define ASMIE_SANDBOX_ALLOW_STDOUT     (UINT32_C(1) << 0) /* Permit stdout/stderr writes */
#define ASMIE_SANDBOX_ALLOW_NET_CLIENT (UINT32_C(1) << 1) /* Permit outbound network sockets */
#define ASMIE_SANDBOX_ALLOW_NET_SERVER (UINT32_C(1) << 2) /* Permit accept/recv/send on bound sockets */
#define ASMIE_SANDBOX_ALLOW_FS_READ    (UINT32_C(1) << 3) /* Permit read-only access under readonly_path */
#define ASMIE_SANDBOX_STRICT           (UINT32_C(1) << 4) /* Fail if kernel lacks seccomp/Landlock */

/* Active sandbox enforcement layers bitmask (asmie_sandbox_status_t.active_layers) */
#define ASMIE_SANDBOX_LAYER_NO_NEW_PRIVS (UINT32_C(1) << 0)
#define ASMIE_SANDBOX_LAYER_RLIMIT       (UINT32_C(1) << 1)
#define ASMIE_SANDBOX_LAYER_SECCOMP      (UINT32_C(1) << 2)
#define ASMIE_SANDBOX_LAYER_LANDLOCK     (UINT32_C(1) << 3)

typedef struct asmie_sandbox_cfg_s {
    uint32_t    flags;           /* Bitmask of ASMIE_SANDBOX_ALLOW_* / STRICT */
    uint32_t    rlimit_cpu_secs; /* Optional CPU time cap in seconds (0 = unlimited) */
    uint64_t    rlimit_as_bytes; /* Optional virtual address space cap (0 = unlimited) */
    const char *readonly_path;   /* Optional read-only root path for Landlock (or NULL) */
} asmie_sandbox_cfg_t;

typedef struct asmie_sandbox_status_s {
    uint32_t active_layers; /* Bitmask of ASMIE_SANDBOX_LAYER_* active */
    uint32_t reserved;
} asmie_sandbox_status_t;

/*
 * Apply irreversible OS process confinement (Linux: PR_SET_NO_NEW_PRIVS +
 * RLIMIT_* + seccomp-bpf syscall allowlist + Landlock read-only FS).
 * Returns ASMIE_ERR_UNSUPPORTED on non-Linux or freestanding/MCU targets.
 */
ASMIE_API asmie_status_t asmie_sandbox_lock(const asmie_sandbox_cfg_t *cfg,
                                            asmie_sandbox_status_t *status_out);

ASMIE_EXTERN_C_END

#endif /* ASMIE_PLATFORM_H */
