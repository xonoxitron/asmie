/*
 * ASMIE - Assembly Inference Engine
 * src/platform/platform_thread.c - Ultra-Low-Latency Single-Latch Threadpool & Timers
 *
 * Architecture (hosted multi-threaded builds, ASMIE_NO_THREADS == 0):
 *   - Cacheline 0 (64B-aligned): Packs ALL job parameters (fn, ctx, precomputed
 *     chunk counts) together with `job_gen` into ONE single 64-byte cacheline,
 *     so waking workers receive the trigger AND full job descriptor in one L3->L1
 *     transfer with ZERO atomic RMW (`lock xadd`) contention on dispatch.
 *   - Per-worker cacheline-padded completion slots (`done_slots[tid-1].done_gen`):
 *     Each worker signals completion with a plain release store to its own
 *     exclusive 64B cacheline: ZERO false sharing, ZERO `lock` contention!
 *   - Hybrid spin-before-park: ultra-tight spin -> architecture pause (~440 us,
 *     zero mutex/futex during active token generation) -> OS condvar park
 *     (0% idle CPU between prompts), protected by a SeqCst Dekker wakeup check.
 *   - Bare-metal / MCU / freestanding (`ASMIE_NO_THREADS == 1`): compiles to
 *     zero-overhead inline execution (58 bytes on Cortex-M4, zero malloc/OS).
 */

#if !defined(ASMIE_FREESTANDING) || (ASMIE_FREESTANDING == 0)
#  if defined(__linux__) && !defined(_GNU_SOURCE)
#    define _GNU_SOURCE
#  endif
#  ifndef _DEFAULT_SOURCE
#    define _DEFAULT_SOURCE
#  endif
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "asmie/asmie_platform.h"

#if !ASMIE_FREESTANDING
#  if ASMIE_OS_WINDOWS
#    ifndef WIN32_LEAN_AND_MEAN
#      define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#    include <stdlib.h>
#    if ASMIE_ARCH_X86_64 && ASMIE_CC_MSVC
#      include <intrin.h>
#    endif
#  else
#    include <stdio.h>
#    include <stdlib.h>
#    include <time.h>
#    include <unistd.h>
#    if !ASMIE_NO_THREADS
#      include <pthread.h>
#      include <sched.h>
#    endif
#  endif
#endif

#if !ASMIE_ARCH_ARM_CORTEX_M && !ASMIE_NO_THREADS
extern uint32_t asmie_cpu_physical_cores(void);
#endif

/* ============================================================================
 * 1. Ultra-Low-Latency Single-Latch Cacheline-Isolated Threadpool
 * ============================================================================ */

#if ASMIE_NO_THREADS

asmie_threadpool_t *asmie_threadpool_create(uint32_t n_threads) {
    ASMIE_UNUSED(n_threads);
    return NULL;
}

void asmie_threadpool_destroy(asmie_threadpool_t *tp) {
    ASMIE_UNUSED(tp);
}

uint32_t asmie_threadpool_num_threads(const asmie_threadpool_t *tp) {
    ASMIE_UNUSED(tp);
    return 1U;
}

void asmie_parallel_for(asmie_threadpool_t *tp, size_t total_items,
                        size_t grain_size, asmie_parallel_fn fn,
                        void *user_ctx) {
    ASMIE_UNUSED(tp);
    ASMIE_UNUSED(grain_size);
    if (fn == NULL || total_items == 0U) {
        return;
    }
    fn(0U, 1U, 0U, total_items, user_ctx);
}

#else /* !ASMIE_NO_THREADS */

/* Tuning thresholds for hybrid spin-before-park:
 *   [0 .. TIGHT_SPINS) : compiler-barrier spin (~100 ns; avoids 140-cycle Coffee
 *                        Lake PAUSE penalty on immediate back-to-back dispatches)
 *   [TIGHT .. PARK)    : hardware PAUSE/YIELD spin (~440 us on Skylake/Coffee Lake;
 *                        stays 100% hot across all layers of token decode/prefill)
 *   [>= PARK)          : condvar park (0% idle CPU when pool is quiescent) */
#define ASMIE_TP_TIGHT_SPINS  64U
#define ASMIE_TP_PARK_SPINS   8192U
#define ASMIE_TP_JOIN_YIELD   8192U

typedef struct asmie_tp_done_slot_s {
    volatile uint32_t done_gen;
    uint8_t           pad[ASMIE_CACHELINE_SIZE - sizeof(uint32_t)];
} asmie_tp_done_slot_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_tp_done_slot_t) == ASMIE_CACHELINE_SIZE,
                    tp_done_slot_cacheline_64);

typedef struct asmie_tp_job_s {
    asmie_parallel_fn fn;
    void             *user_ctx;
    size_t            total_items;
    size_t            grain_size;
    size_t            base_chunks;
    uint32_t          rem_chunks;
    uint32_t          n_threads;
    uint32_t          shutdown;
    volatile uint32_t job_gen;
} asmie_tp_job_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_tp_job_t) <= ASMIE_CACHELINE_SIZE,
                    tp_job_fits_single_cacheline);

typedef union asmie_tp_job_cl_u {
    asmie_tp_job_t job;
    uint8_t        cl_pad[ASMIE_CACHELINE_SIZE];
} asmie_tp_job_cl_t;

ASMIE_STATIC_ASSERT(sizeof(asmie_tp_job_cl_t) == ASMIE_CACHELINE_SIZE,
                    tp_job_cl_exact_64);

typedef struct asmie_worker_arg_s {
    asmie_threadpool_t *tp;
    uint32_t            tid;
} asmie_worker_arg_t;

struct asmie_threadpool_s {
    /* Cacheline 0 (64B): Hot job descriptor + generation trigger */
    asmie_tp_job_cl_t     hot;

    /* Cacheline 1+ (64B-isolated from hot): Cold park/control state */
    volatile uint32_t     n_parked;
    uint32_t              n_threads;
    asmie_tp_done_slot_t *done_slots;
    void                 *done_raw;
    asmie_worker_arg_t   *worker_args;
    void                 *raw_alloc;
#if ASMIE_OS_WINDOWS
    CRITICAL_SECTION      park_cs;
    CONDITION_VARIABLE    park_cv;
    HANDLE               *workers;
#else
    pthread_mutex_t       park_mtx;
    pthread_cond_t        park_cv;
    pthread_t            *workers;
#  if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
    cpu_set_t             orig_aff;
    pthread_t             creator_tid;
    uint32_t              has_orig_aff;
#  endif
#endif
};

ASMIE_INLINE void asmie_tp_pause(void) {
#if ASMIE_ARCH_X86_64 && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    __asm__ __volatile__("pause" ::: "memory");
#elif ASMIE_ARCH_AARCH64 && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    __asm__ __volatile__("yield" ::: "memory");
#elif ASMIE_OS_WINDOWS && ASMIE_ARCH_X86_64
    YieldProcessor();
#elif ASMIE_CC_GCC || ASMIE_CC_CLANG
    __asm__ __volatile__("" ::: "memory");
#endif
}

ASMIE_INLINE void asmie_tp_compiler_barrier(void) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    __asm__ __volatile__("" ::: "memory");
#elif ASMIE_OS_WINDOWS && ASMIE_CC_MSVC
    _ReadWriteBarrier();
#endif
}

ASMIE_INLINE uint32_t asmie_atomic_load_acq(const volatile uint32_t *p) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#elif ASMIE_OS_WINDOWS
    LONG v = InterlockedCompareExchange((volatile LONG *)p, 0L, 0L);
    return (uint32_t)v;
#else
    return *p;
#endif
}

ASMIE_INLINE uint32_t asmie_atomic_load_seq(const volatile uint32_t *p) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    return __atomic_load_n(p, __ATOMIC_SEQ_CST);
#elif ASMIE_OS_WINDOWS
    LONG v = InterlockedCompareExchange((volatile LONG *)p, 0L, 0L);
    return (uint32_t)v;
#else
    return *p;
#endif
}

ASMIE_INLINE void asmie_atomic_store_rel(volatile uint32_t *p, uint32_t v) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#elif ASMIE_OS_WINDOWS
    InterlockedExchange((volatile LONG *)p, (LONG)v);
#else
    *p = v;
#endif
}

ASMIE_INLINE void asmie_atomic_store_seq(volatile uint32_t *p, uint32_t v) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
#elif ASMIE_OS_WINDOWS
    InterlockedExchange((volatile LONG *)p, (LONG)v);
#else
    *p = v;
#endif
}

ASMIE_INLINE void asmie_atomic_inc_seq(volatile uint32_t *p) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    (void)__atomic_fetch_add(p, 1U, __ATOMIC_SEQ_CST);
#elif ASMIE_OS_WINDOWS
    (void)InterlockedIncrement((volatile LONG *)p);
#else
    (*p)++;
#endif
}

ASMIE_INLINE void asmie_atomic_dec_rel(volatile uint32_t *p) {
#if ASMIE_CC_GCC || ASMIE_CC_CLANG
    (void)__atomic_fetch_sub(p, 1U, __ATOMIC_RELEASE);
#elif ASMIE_OS_WINDOWS
    (void)InterlockedDecrement((volatile LONG *)p);
#else
    (*p)--;
#endif
}

ASMIE_INLINE void asmie_tp_run_slice(const asmie_tp_job_t *job, uint32_t tid) {
    size_t total = job->total_items;
    size_t grain = job->grain_size;
    size_t base  = job->base_chunks;
    size_t rem   = (size_t)job->rem_chunks;
    size_t t     = (size_t)tid;
    size_t c0    = t * base + (t < rem ? t : rem);
    size_t c1    = c0 + base + (t < rem ? 1U : 0U);
    size_t max_c = total / grain;
    size_t start;
    size_t end;

    if (c0 > max_c) {
        return;
    }
    start = c0 * grain;
    end   = (c1 > max_c) ? total : (c1 * grain);
    if (start < end) {
        job->fn(tid, job->n_threads, start, end, job->user_ctx);
    }
}

#if ASMIE_OS_WINDOWS
static DWORD WINAPI asmie_worker_main(LPVOID arg) {
#else
static void *asmie_worker_main(void *arg) {
#endif
    asmie_worker_arg_t   *wa      = (asmie_worker_arg_t *)arg;
    asmie_threadpool_t   *tp      = wa->tp;
    uint32_t              tid     = wa->tid;
    asmie_tp_done_slot_t *my_done = &tp->done_slots[tid - 1U];
    uint32_t              expected_gen = 1U;

    for (;;) {
        uint32_t spins = 0U;
        while (asmie_atomic_load_acq(&tp->hot.job.job_gen) != expected_gen) {
            if (spins < ASMIE_TP_TIGHT_SPINS) {
                asmie_tp_compiler_barrier();
            } else if (spins < ASMIE_TP_PARK_SPINS) {
                asmie_tp_pause();
            } else {
                /* Hybrid park: Dekker SeqCst protocol guarantees zero lost wakeups */
#if ASMIE_OS_WINDOWS
                EnterCriticalSection(&tp->park_cs);
                asmie_atomic_inc_seq(&tp->n_parked);
                while (asmie_atomic_load_seq(&tp->hot.job.job_gen) != expected_gen) {
                    SleepConditionVariableCS(&tp->park_cv, &tp->park_cs, INFINITE);
                }
                asmie_atomic_dec_rel(&tp->n_parked);
                LeaveCriticalSection(&tp->park_cs);
#else
                (void)pthread_mutex_lock(&tp->park_mtx);
                asmie_atomic_inc_seq(&tp->n_parked);
                while (asmie_atomic_load_seq(&tp->hot.job.job_gen) != expected_gen) {
                    (void)pthread_cond_wait(&tp->park_cv, &tp->park_mtx);
                }
                asmie_atomic_dec_rel(&tp->n_parked);
                (void)pthread_mutex_unlock(&tp->park_mtx);
#endif
                break;
            }
            spins++;
        }

        if (ASMIE_UNLIKELY(tp->hot.job.shutdown != 0U)) {
            break;
        }
        asmie_tp_run_slice(&tp->hot.job, tid);
        asmie_atomic_store_rel(&my_done->done_gen, expected_gen);
        expected_gen++;
    }

#if ASMIE_OS_WINDOWS
    return 0;
#else
    return NULL;
#endif
}

static void asmie_zero_bytes(void *ptr, size_t n) {
    uint8_t *p = (uint8_t *)ptr;
    size_t i;
    for (i = 0U; i < n; ++i) {
        p[i] = 0U;
    }
}

#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
static int asmie_tp_read_sysfs_int(const char *path, int *out_val) {
    FILE *fp = fopen(path, "r");
    int v = 0;
    if (fp == NULL) {
        return 0;
    }
    if (fscanf(fp, "%d", &v) != 1) {
        fclose(fp);
        return 0;
    }
    fclose(fp);
    *out_val = v;
    return 1;
}

static int asmie_tp_parse_pcore_list(uint8_t *bitmap, size_t max_cpus) {
    FILE *fp = fopen("/sys/devices/cpu_core/cpus", "r");
    char buf[512];
    const char *p;
    int any = 0;

    if (fp == NULL) {
        return 0;
    }
    if (fgets(buf, (int)sizeof(buf), fp) == NULL) {
        fclose(fp);
        return 0;
    }
    fclose(fp);

    p = buf;
    while (*p != '\0') {
        unsigned long a = 0UL;
        unsigned long b = 0UL;
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\n' || *p == '\r') {
            p++;
        }
        if (*p < '0' || *p > '9') {
            break;
        }
        while (*p >= '0' && *p <= '9') {
            a = a * 10UL + (unsigned long)(*p - '0');
            p++;
        }
        b = a;
        if (*p == '-') {
            p++;
            b = 0UL;
            while (*p >= '0' && *p <= '9') {
                b = b * 10UL + (unsigned long)(*p - '0');
                p++;
            }
        }
        if (b >= a) {
            unsigned long c;
            for (c = a; c <= b && c < (unsigned long)max_cpus; c++) {
                bitmap[c] = 1U;
                any = 1;
            }
        }
    }
    return any;
}

/* Build ordered list of allowed logical CPUs placing distinct physical P-cores
 * first, then distinct physical E-cores, then SMT siblings -- strictly within
 * the process's current sched_getaffinity mask. */
static uint32_t asmie_tp_build_cpu_order(uint32_t *order_out, uint32_t cap,
                                         uint32_t *n_phys_out) {
    cpu_set_t aff;
    uint8_t is_pcore[1024];
    int have_pcore = 0;
    struct {
        uint32_t cpu;
        int      pkg;
        int      core;
        uint8_t  pcore;
        uint8_t  used;
    } avail[256];
    struct {
        int pkg;
        int core;
    } seen_core[256];
    uint32_t n_avail = 0U;
    uint32_t n_seen  = 0U;
    uint32_t n_out   = 0U;
    uint32_t limit   = (uint32_t)CPU_SETSIZE;
    uint32_t c, i, k;
    int pass;

    *n_phys_out = 0U;
    if (limit > 1024U) {
        limit = 1024U;
    }
    CPU_ZERO(&aff);
    if (sched_getaffinity(0, sizeof(aff), &aff) != 0) {
        return 0U;
    }

    for (c = 0U; c < 1024U; c++) {
        is_pcore[c] = 0U;
    }
    have_pcore = asmie_tp_parse_pcore_list(is_pcore, 1024U);

    for (c = 0U; c < limit && n_avail < 256U; c++) {
        char path[96];
        int pkg = 0;
        int core = (int)c;
        if (!CPU_ISSET((int)c, &aff)) {
            continue;
        }
        (void)snprintf(path, sizeof(path),
                       "/sys/devices/system/cpu/cpu%u/topology/core_id", c);
        (void)asmie_tp_read_sysfs_int(path, &core);
        (void)snprintf(path, sizeof(path),
                       "/sys/devices/system/cpu/cpu%u/topology/physical_package_id", c);
        (void)asmie_tp_read_sysfs_int(path, &pkg);

        avail[n_avail].cpu   = c;
        avail[n_avail].pkg   = pkg;
        avail[n_avail].core  = core;
        avail[n_avail].pcore = (have_pcore && is_pcore[c]) ? 1U : 0U;
        avail[n_avail].used  = 0U;
        n_avail++;
    }

    /* Pass 0: distinct physical P-cores (if hybrid); Pass 1: all other distinct physical cores */
    for (pass = (have_pcore ? 0 : 1); pass <= 1; pass++) {
        for (i = 0U; i < n_avail && n_out < cap; i++) {
            int dup = 0;
            if (avail[i].used) {
                continue;
            }
            if (pass == 0 && !avail[i].pcore) {
                continue;
            }
            for (k = 0U; k < n_seen; k++) {
                if (seen_core[k].pkg == avail[i].pkg && seen_core[k].core == avail[i].core) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) {
                seen_core[n_seen].pkg  = avail[i].pkg;
                seen_core[n_seen].core = avail[i].core;
                n_seen++;
                avail[i].used = 1U;
                order_out[n_out++] = avail[i].cpu;
            }
        }
    }
    *n_phys_out = n_out;

    /* Pass 2: remaining allowed logical CPUs (SMT siblings) */
    for (i = 0U; i < n_avail && n_out < cap; i++) {
        if (!avail[i].used) {
            avail[i].used = 1U;
            order_out[n_out++] = avail[i].cpu;
        }
    }
    return n_out;
}
#endif /* ASMIE_OS_LINUX && !ASMIE_FREESTANDING */

asmie_threadpool_t *asmie_threadpool_create(uint32_t n_threads) {
    uint32_t nt = n_threads;
    void *raw;
    size_t mis;
    size_t pad;
    asmie_threadpool_t *tp;
    uint32_t i;
#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
    uint32_t cpu_order[256];
    uint32_t n_cpus_avail = 0U;
    uint32_t n_phys_avail = 0U;
#endif

    if (nt == 0U) {
#if !ASMIE_ARCH_ARM_CORTEX_M
        nt = asmie_cpu_physical_cores();
#else
        asmie_cpu_info_t info;
        asmie_cpu_get_info(&info);
        nt = (info.num_cores >= 1U) ? info.num_cores : 1U;
#endif
    }

    raw = malloc(sizeof(asmie_threadpool_t) + ASMIE_CACHELINE_SIZE);
    if (raw == NULL) {
        return NULL;
    }
    mis = (size_t)((uintptr_t)raw & (uintptr_t)(ASMIE_CACHELINE_SIZE - 1U));
    pad = (mis != 0U) ? (ASMIE_CACHELINE_SIZE - mis) : 0U;
    tp = (asmie_threadpool_t *)(void *)((uint8_t *)raw + pad);
    asmie_zero_bytes(tp, sizeof(*tp));
    tp->raw_alloc         = raw;
    tp->n_threads         = nt;
    tp->hot.job.n_threads = nt;

    if (nt <= 1U) {
        return tp;
    }
    if (nt > 4096U) {
        free(raw);
        return NULL;
    }

    tp->done_raw = malloc(sizeof(asmie_tp_done_slot_t) * (size_t)(nt - 1U) +
                          ASMIE_CACHELINE_SIZE);
    tp->worker_args = (asmie_worker_arg_t *)malloc(sizeof(asmie_worker_arg_t) * (size_t)(nt - 1U));
#if ASMIE_OS_WINDOWS
    tp->workers = (HANDLE *)malloc(sizeof(HANDLE) * (size_t)(nt - 1U));
#else
    tp->workers = (pthread_t *)malloc(sizeof(pthread_t) * (size_t)(nt - 1U));
#endif
    if (tp->done_raw == NULL || tp->worker_args == NULL || tp->workers == NULL) {
        free(tp->done_raw);
        free(tp->worker_args);
        free(tp->workers);
        free(raw);
        return NULL;
    }

    {
        size_t done_mis = (size_t)((uintptr_t)tp->done_raw & (uintptr_t)(ASMIE_CACHELINE_SIZE - 1U));
        size_t done_pad = (done_mis != 0U) ? (ASMIE_CACHELINE_SIZE - done_mis) : 0U;
        tp->done_slots = (asmie_tp_done_slot_t *)(void *)((uint8_t *)tp->done_raw + done_pad);
    }
    asmie_zero_bytes(tp->done_slots, sizeof(asmie_tp_done_slot_t) * (size_t)(nt - 1U));

#if ASMIE_OS_WINDOWS
    InitializeCriticalSection(&tp->park_cs);
    InitializeConditionVariable(&tp->park_cv);
#else
    if (pthread_mutex_init(&tp->park_mtx, NULL) != 0) {
        free(tp->done_raw);
        free(tp->worker_args);
        free(tp->workers);
        free(raw);
        return NULL;
    }
    if (pthread_cond_init(&tp->park_cv, NULL) != 0) {
        (void)pthread_mutex_destroy(&tp->park_mtx);
        free(tp->done_raw);
        free(tp->worker_args);
        free(tp->workers);
        free(raw);
        return NULL;
    }
#endif

#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
    n_cpus_avail = asmie_tp_build_cpu_order(cpu_order, 256U, &n_phys_avail);
    if (n_cpus_avail >= 2U) {
        int cur_cpu = sched_getcpu();
        if (cur_cpu >= 0 && n_phys_avail >= 1U) {
            uint32_t j;
            for (j = 1U; j < n_phys_avail; j++) {
                if (cpu_order[j] == (uint32_t)cur_cpu) {
                    uint32_t tmp = cpu_order[0];
                    cpu_order[0] = cpu_order[j];
                    cpu_order[j] = tmp;
                    break;
                }
            }
        }
        CPU_ZERO(&tp->orig_aff);
        if (pthread_getaffinity_np(pthread_self(), sizeof(tp->orig_aff), &tp->orig_aff) == 0) {
            cpu_set_t set0;
            tp->creator_tid  = pthread_self();
            tp->has_orig_aff = 1U;
            CPU_ZERO(&set0);
            CPU_SET((int)cpu_order[0], &set0);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(set0), &set0);
        }
    }
#endif

    for (i = 1U; i < nt; ++i) {
        tp->worker_args[i - 1U].tp  = tp;
        tp->worker_args[i - 1U].tid = i;
#if ASMIE_OS_WINDOWS
        tp->workers[i - 1U] = CreateThread(NULL, 0, asmie_worker_main,
                                           &tp->worker_args[i - 1U], 0, NULL);
        if (tp->workers[i - 1U] == NULL) {
            uint32_t k;
            tp->hot.job.shutdown = 1U;
            asmie_atomic_store_seq(&tp->hot.job.job_gen, 1U);
            EnterCriticalSection(&tp->park_cs);
            WakeAllConditionVariable(&tp->park_cv);
            LeaveCriticalSection(&tp->park_cs);
            for (k = 1U; k < i; ++k) {
                WaitForSingleObject(tp->workers[k - 1U], INFINITE);
                CloseHandle(tp->workers[k - 1U]);
            }
            DeleteCriticalSection(&tp->park_cs);
            free(tp->done_raw);
            free(tp->worker_args);
            free(tp->workers);
            free(raw);
            return NULL;
        }
#else
        if (pthread_create(&tp->workers[i - 1U], NULL, asmie_worker_main,
                           &tp->worker_args[i - 1U]) != 0) {
            uint32_t k;
            tp->hot.job.shutdown = 1U;
            asmie_atomic_store_seq(&tp->hot.job.job_gen, 1U);
            (void)pthread_mutex_lock(&tp->park_mtx);
            (void)pthread_cond_broadcast(&tp->park_cv);
            (void)pthread_mutex_unlock(&tp->park_mtx);
            for (k = 1U; k < i; ++k) {
                (void)pthread_join(tp->workers[k - 1U], NULL);
            }
#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
            if (tp->has_orig_aff != 0U) {
                (void)pthread_setaffinity_np(pthread_self(), sizeof(tp->orig_aff), &tp->orig_aff);
            }
#endif
            (void)pthread_cond_destroy(&tp->park_cv);
            (void)pthread_mutex_destroy(&tp->park_mtx);
            free(tp->done_raw);
            free(tp->worker_args);
            free(tp->workers);
            free(raw);
            return NULL;
        }
#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
        if (n_cpus_avail >= 2U) {
            cpu_set_t wset;
            CPU_ZERO(&wset);
            CPU_SET((int)cpu_order[i % n_cpus_avail], &wset);
            (void)pthread_setaffinity_np(tp->workers[i - 1U], sizeof(wset), &wset);
        }
#endif
#endif
    }

    return tp;
}

void asmie_threadpool_destroy(asmie_threadpool_t *tp) {
    uint32_t i;
    void *raw;

    if (tp == NULL) {
        return;
    }
    if (tp->n_threads > 1U && tp->workers != NULL) {
        uint32_t next_gen = tp->hot.job.job_gen + 1U;
        tp->hot.job.shutdown = 1U;
        asmie_atomic_store_seq(&tp->hot.job.job_gen, next_gen);
#if ASMIE_OS_WINDOWS
        EnterCriticalSection(&tp->park_cs);
        WakeAllConditionVariable(&tp->park_cv);
        LeaveCriticalSection(&tp->park_cs);
        for (i = 1U; i < tp->n_threads; ++i) {
            WaitForSingleObject(tp->workers[i - 1U], INFINITE);
            CloseHandle(tp->workers[i - 1U]);
        }
        DeleteCriticalSection(&tp->park_cs);
#else
        (void)pthread_mutex_lock(&tp->park_mtx);
        (void)pthread_cond_broadcast(&tp->park_cv);
        (void)pthread_mutex_unlock(&tp->park_mtx);
        for (i = 1U; i < tp->n_threads; ++i) {
            (void)pthread_join(tp->workers[i - 1U], NULL);
        }
        (void)pthread_cond_destroy(&tp->park_cv);
        (void)pthread_mutex_destroy(&tp->park_mtx);
#if ASMIE_OS_LINUX && !ASMIE_FREESTANDING
        if (tp->has_orig_aff != 0U && pthread_equal(pthread_self(), tp->creator_tid)) {
            (void)pthread_setaffinity_np(pthread_self(), sizeof(tp->orig_aff), &tp->orig_aff);
        }
#endif
#endif
    }
    free(tp->done_raw);
    free(tp->worker_args);
    free(tp->workers);
    raw = tp->raw_alloc;
    free(raw);
}

uint32_t asmie_threadpool_num_threads(const asmie_threadpool_t *tp) {
    if (tp == NULL || tp->n_threads == 0U) {
        return 1U;
    }
    return tp->n_threads;
}

void asmie_parallel_for(asmie_threadpool_t *tp, size_t total_items,
                        size_t grain_size, asmie_parallel_fn fn,
                        void *user_ctx) {
    size_t eff_grain;
    size_t total_chunks;
    uint32_t nt;
    uint32_t next_gen;
    uint32_t i;

    if (fn == NULL || total_items == 0U) {
        return;
    }
    eff_grain = (grain_size > 0U) ? grain_size : 1U;
    if (tp == NULL || tp->n_threads <= 1U || total_items <= eff_grain) {
        fn(0U, 1U, 0U, total_items, user_ctx);
        return;
    }

    nt           = tp->n_threads;
    total_chunks = (total_items - 1U) / eff_grain + 1U;
    next_gen     = tp->hot.job.job_gen + 1U;

    /* Populate single 64B job cacheline (zero contention while workers wait) */
    tp->hot.job.fn          = fn;
    tp->hot.job.user_ctx    = user_ctx;
    tp->hot.job.total_items = total_items;
    tp->hot.job.grain_size  = eff_grain;
    tp->hot.job.base_chunks = total_chunks / (size_t)nt;
    tp->hot.job.rem_chunks  = (uint32_t)(total_chunks % (size_t)nt);
    tp->hot.job.shutdown    = 0U;

    /* SeqCst release publish + Dekker check for any parked workers */
    asmie_atomic_store_seq(&tp->hot.job.job_gen, next_gen);
    if (ASMIE_UNLIKELY(asmie_atomic_load_seq(&tp->n_parked) != 0U)) {
#if ASMIE_OS_WINDOWS
        EnterCriticalSection(&tp->park_cs);
        WakeAllConditionVariable(&tp->park_cv);
        LeaveCriticalSection(&tp->park_cs);
#else
        (void)pthread_mutex_lock(&tp->park_mtx);
        (void)pthread_cond_broadcast(&tp->park_cv);
        (void)pthread_mutex_unlock(&tp->park_mtx);
#endif
    }

    /* Execute main thread's slice (tid = 0) concurrently with workers */
    asmie_tp_run_slice(&tp->hot.job, 0U);

    /* Wait for each worker's cacheline-isolated completion generation */
    for (i = 0U; i < nt - 1U; ++i) {
        uint32_t spins = 0U;
        while (asmie_atomic_load_acq(&tp->done_slots[i].done_gen) != next_gen) {
            if (spins < ASMIE_TP_TIGHT_SPINS) {
                asmie_tp_compiler_barrier();
            } else {
                asmie_tp_pause();
#if !ASMIE_OS_WINDOWS
                if (ASMIE_UNLIKELY(spins >= ASMIE_TP_JOIN_YIELD &&
                                   (spins & UINT32_C(4095)) == 0U)) {
                    (void)sched_yield();
                }
#endif
            }
            spins++;
        }
    }
}

#endif /* ASMIE_NO_THREADS */

/* ============================================================================
 * 2. High-Resolution Timing & Hardware Cycle Counter
 * ============================================================================ */

uint64_t asmie_time_ns(void) {
#if !ASMIE_FREESTANDING
#  if ASMIE_OS_WINDOWS
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
    }
    QueryPerformanceCounter(&now);
    if (freq.QuadPart <= 0) {
        return 0U;
    }
    return (uint64_t)(((double)now.QuadPart * 1e9) / (double)freq.QuadPart);
#  elif ASMIE_OS_LINUX || ASMIE_OS_MACOS || ASMIE_OS_BSD
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
    }
#  endif
#endif
    return UINT64_C(0);
}

uint64_t asmie_cycle_count(void) {
#if ASMIE_ARCH_X86_64
#  if ASMIE_CC_GCC || ASMIE_CC_CLANG
    uint32_t lo = 0U, hi = 0U;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#  elif ASMIE_CC_MSVC
    return (uint64_t)__rdtsc();
#  else
    return UINT64_C(0);
#  endif
#elif ASMIE_ARCH_AARCH64 && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    uint64_t val = 0U;
    __asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(val));
    return val;
#elif ASMIE_ARCH_ARM_CORTEX_M && \
      (defined(__ARM_ARCH_7M__) || defined(__ARM_ARCH_7EM__) || \
       defined(__ARM_ARCH_8M_MAIN__) || defined(__ARM_ARCH_8_1M_MAIN__))
    /* ARM Cortex-M3/M4/M7/M33/M55 DWT->CYCCNT register */
    return (uint64_t)(*(const volatile uint32_t *)UINT32_C(0xE0001004));
#elif ASMIE_ARCH_RISCV64 && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    uint64_t val = 0U;
    __asm__ __volatile__("rdcycle %0" : "=r"(val));
    return val;
#elif ASMIE_ARCH_RISCV32 && (ASMIE_CC_GCC || ASMIE_CC_CLANG)
    uint32_t hi0 = 0U, lo = 0U, hi1 = 0U;
    do {
        __asm__ __volatile__("rdcycleh %0" : "=r"(hi0));
        __asm__ __volatile__("rdcycle  %0" : "=r"(lo));
        __asm__ __volatile__("rdcycleh %0" : "=r"(hi1));
    } while (hi0 != hi1);
    return ((uint64_t)hi0 << 32) | (uint64_t)lo;
#else
    return UINT64_C(0);
#endif
}
